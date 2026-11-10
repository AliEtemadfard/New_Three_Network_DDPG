"""Notebook-centered, sequential hyperparameter grid search."""

from __future__ import annotations

import csv
import gc
import html
import json
import math
import os
import statistics
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import ExperimentConfig
from .persistence import atomic_json
from .trainer import Trainer


@dataclass(frozen=True)
class GridTrial:
    """One fully resolved training run in a grid-search plan."""

    combo_id: str
    trial_id: str
    config: ExperimentConfig


@dataclass(frozen=True)
class GridSearchPlan:
    """Immutable grid-search plan used by the notebook and runner."""

    search_name: str
    search_directory: Path
    trials: tuple[GridTrial, ...]

    @property
    def combination_count(self) -> int:
        return len({trial.combo_id for trial in self.trials})

    @property
    def seed_count(self) -> int:
        return len({trial.config.training_seed for trial in self.trials})


@dataclass(frozen=True)
class GridSearchResult:
    """Paths and final counts returned after running or refreshing a search."""

    search_directory: Path
    manifest_path: Path
    trial_results_path: Path
    leaderboard_path: Path
    planned_trials: int
    complete_trials: int
    failed_trials: int
    skipped_trials: int


DESIGN_FIELDS = (
    "algorithm_variant",
    "actor_initial_std",
    "actor_log_std_min",
    "actor_log_std_max",
    "actor_disagreement_penalty",
    "q_regularizer_coefficient",
    "q_regularizer_schedule",
    "q_regularizer_floor",
    "q_regularizer_decay_end_step",
)

TRIAL_FIELDS = (
    "trial_id",
    "combo_id",
    "training_seed",
    "status",
    *DESIGN_FIELDS,
    "environment_steps",
    "score_last_k",
    "final_evaluation_return",
    "evaluation_auc",
    "runtime_seconds",
    "actor_learning_rate",
    "actor_update_frequency",
    "critic_learning_rate",
    # REMOVED CRITIC AGREEMENT TERM:
    # "critic_agreement_coefficient",
    "critic_value_coefficient",
    "target_critic_learning_rate",
    "target_consistency_coefficient",
    "target_consistency_coefficient_schedule",
    "target_consistency_coefficient_floor",
    "target_consistency_decay_end_step",
    "run_directory",
    "failure",
)

LEADERBOARD_FIELDS = (
    "rank",
    "combo_id",
    "status",
    *DESIGN_FIELDS,
    "complete_seeds",
    "planned_seeds",
    "score_mean",
    "score_std",
    "final_evaluation_return_mean",
    "evaluation_auc_mean",
    "actor_learning_rate",
    "actor_update_frequency",
    "critic_learning_rate",
    # REMOVED CRITIC AGREEMENT TERM:
    # "critic_agreement_coefficient",
    "critic_value_coefficient",
    "target_critic_learning_rate",
    "target_consistency_coefficient",
    "target_consistency_coefficient_schedule",
    "target_consistency_coefficient_floor",
    "target_consistency_decay_end_step",
)


def _json_normalized(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _validate_search_name(search_name: str) -> None:
    if not search_name or Path(search_name).name != search_name:
        raise ValueError("search_name must be one non-empty path segment")


def _unique_floats(values: Sequence[float], name: str) -> tuple[float, ...]:
    normalized = tuple(float(value) for value in values)
    if not normalized:
        raise ValueError(f"{name} cannot be empty")
    if any(value <= 0 for value in normalized):
        raise ValueError(f"{name} values must be positive")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} values must be unique")
    return normalized


def _unique_pairs(
    values: Sequence[Sequence[float]],
    name: str,
) -> tuple[tuple[float, float], ...]:
    normalized = tuple((float(pair[0]), float(pair[1])) for pair in values)
    if not normalized:
        raise ValueError(f"{name} cannot be empty")
    if any(learning_rate <= 0 or coefficient < 0 for learning_rate, coefficient in normalized):
        raise ValueError(f"{name} requires positive learning rates and non-negative coefficients")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} entries must be unique")
    return normalized


def build_grid_plan(
    *,
    search_name: str,
    base_experiment: Mapping[str, Any],
    actor_learning_rates: Sequence[float],
    training_seeds: Sequence[int],
    critic_lr_coefficient_pairs: Sequence[Sequence[float]] | None = None,
    target_lr_coefficient_pairs: Sequence[Sequence[float]] | None = None,
    shared_critic_learning_rates: Sequence[float] | None = None,
) -> GridSearchPlan:
    """Expand a validated grid into deterministic trials.

    ``shared_critic_learning_rates`` is the strict shared-rate mode used by the
    team beta_c search: every trial assigns the same learning rate to the
    Critic and Target Critic. It cannot be mixed with the independent paired
    axes. The coefficient member of legacy ``critic_lr_coefficient_pairs`` is
    accepted only for manifest compatibility and no longer affects the loss.
    """
    _validate_search_name(search_name)
    actor_rates = _unique_floats(actor_learning_rates, "actor learning rates")
    seeds = tuple(int(seed) for seed in training_seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("training_seeds must be non-empty and unique")
    if any(seed < 0 for seed in seeds):
        raise ValueError("training_seeds cannot be negative")

    base = dict(base_experiment)
    base.pop("resolved_device", None)
    output_root = Path(base.pop("output_root", "outputs")).expanduser().resolve()
    base.pop("experiment_name", None)
    base.pop("training_seed", None)
    search_directory = output_root / "grid_searches" / search_name
    runs_root = search_directory / "runs"

    if shared_critic_learning_rates is not None:
        if critic_lr_coefficient_pairs is not None or target_lr_coefficient_pairs is not None:
            raise ValueError(
                "shared_critic_learning_rates cannot be combined with independent critic axes"
            )
        shared_rates = _unique_floats(
            shared_critic_learning_rates,
            "shared critic learning rates",
        )
        critic_coefficient = float(
            base.get(
                "critic_agreement_coefficient",
                ExperimentConfig.critic_agreement_coefficient,
            )
        )
        target_coefficient = float(
            base.get(
                "target_consistency_coefficient",
                ExperimentConfig.target_consistency_coefficient,
            )
        )
        combinations = (
            ((rate, critic_coefficient), actor_rate, (rate, target_coefficient))
            for rate, actor_rate in product(shared_rates, actor_rates)
        )
    else:
        if critic_lr_coefficient_pairs is None or target_lr_coefficient_pairs is None:
            raise ValueError("provide shared_critic_learning_rates or both independent critic axes")
        critic_pairs = _unique_pairs(critic_lr_coefficient_pairs, "critic pairs")
        target_pairs = _unique_pairs(target_lr_coefficient_pairs, "target critic pairs")
        combinations = product(critic_pairs, actor_rates, target_pairs)

    trials: list[GridTrial] = []
    for combo_index, (critic_pair, actor_rate, target_pair) in enumerate(combinations, start=1):
        combo_id = f"combo-{combo_index:03d}"
        critic_rate, critic_coefficient = critic_pair
        target_rate, target_coefficient = target_pair
        for seed in seeds:
            trial_id = f"{combo_id}_seed-{seed}"
            values = {
                **base,
                "experiment_name": trial_id,
                "output_root": str(runs_root),
                "training_seed": seed,
                "actor_learning_rate": actor_rate,
                "critic_learning_rate": critic_rate,
                "critic_agreement_coefficient": critic_coefficient,
                "target_critic_learning_rate": target_rate,
                "target_consistency_coefficient": target_coefficient,
            }
            trials.append(
                GridTrial(
                    combo_id=combo_id,
                    trial_id=trial_id,
                    config=ExperimentConfig.from_mapping(values),
                )
            )
    return GridSearchPlan(search_name, search_directory, tuple(trials))


def build_explicit_grid_plan(
    *,
    search_name: str,
    base_experiment: Mapping[str, Any],
    trial_overrides: Sequence[Mapping[str, Any]],
    training_seeds: Sequence[int],
) -> GridSearchPlan:
    """Build a curated grid where each combination is an explicit override map.

    This is useful for controlled grids whose axes are intentionally coupled,
    such as selecting a target-critic learning rate for each distance
    coefficient while independently comparing actor update frequencies.
    """
    _validate_search_name(search_name)
    if not trial_overrides:
        raise ValueError("trial_overrides cannot be empty")

    seeds = tuple(int(seed) for seed in training_seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("training_seeds must be non-empty and unique")
    if any(seed < 0 for seed in seeds):
        raise ValueError("training_seeds cannot be negative")

    base = dict(base_experiment)
    base.pop("resolved_device", None)
    output_root = Path(base.pop("output_root", "outputs")).expanduser().resolve()
    base.pop("experiment_name", None)
    base.pop("training_seed", None)
    search_directory = output_root / "grid_searches" / search_name
    runs_root = search_directory / "runs"

    reserved = {"experiment_name", "output_root", "resolved_device", "training_seed"}
    seen_combinations: set[str] = set()
    trials: list[GridTrial] = []
    for combo_index, raw_overrides in enumerate(trial_overrides, start=1):
        overrides = dict(raw_overrides)
        invalid = sorted(reserved.intersection(overrides))
        if invalid:
            raise ValueError(
                "trial overrides cannot set runner-managed fields: " + ", ".join(invalid)
            )

        resolved_combination = {**base, **overrides}
        combination_key = json.dumps(
            _json_normalized(resolved_combination), sort_keys=True, separators=(",", ":")
        )
        if combination_key in seen_combinations:
            raise ValueError("trial_overrides must resolve to unique combinations")
        seen_combinations.add(combination_key)

        combo_id = f"combo-{combo_index:03d}"
        for seed in seeds:
            trial_id = f"{combo_id}_seed-{seed}"
            values = {
                **resolved_combination,
                "experiment_name": trial_id,
                "output_root": str(runs_root),
                "training_seed": seed,
            }
            trials.append(
                GridTrial(
                    combo_id=combo_id,
                    trial_id=trial_id,
                    config=ExperimentConfig.from_mapping(values),
                )
            )

    return GridSearchPlan(search_name, search_directory, tuple(trials))


def _manifest_payload(plan: GridSearchPlan) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "search_name": plan.search_name,
        "trials": [
            {
                "combo_id": trial.combo_id,
                "trial_id": trial.trial_id,
                # Exclude resolved_device so device='auto' remains portable.
                "config": _json_normalized(asdict(trial.config)),
            }
            for trial in plan.trials
        ],
    }


def _write_or_validate_manifest(plan: GridSearchPlan) -> Path:
    path = plan.search_directory / "manifest.json"
    expected = _manifest_payload(plan)
    if path.is_file():
        with path.open(encoding="utf-8") as file:
            existing = json.load(file)
        if existing != expected:
            raise ValueError(
                f"Grid definition differs from the existing manifest at {path}. "
                "Use a new search_name for a changed grid."
            )
    else:
        atomic_json(path, expected)
    return path


def _atomic_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _run_records(trial: GridTrial) -> list[tuple[Path, dict[str, Any]]]:
    experiment_directory = Path(trial.config.output_root) / trial.config.experiment_name
    records: list[tuple[Path, dict[str, Any]]] = []
    if not experiment_directory.is_dir():
        return records
    for run_directory in sorted(path for path in experiment_directory.iterdir() if path.is_dir()):
        summary_path = run_directory / "summary.json"
        if not summary_path.is_file():
            records.append((run_directory, {}))
            continue
        try:
            with summary_path.open(encoding="utf-8") as file:
                records.append((run_directory, json.load(file)))
        except (OSError, json.JSONDecodeError):
            records.append((run_directory, {}))
    return records


def _selected_record(trial: GridTrial) -> tuple[Path, dict[str, Any]] | None:
    records = _run_records(trial)
    complete = [record for record in records if record[1].get("status") == "complete"]
    if complete:
        return complete[-1]
    return records[-1] if records else None


def _resumable_directory(trial: GridTrial) -> Path | None:
    for run_directory, summary in reversed(_run_records(trial)):
        status = summary.get("status")
        checkpoint = run_directory / "checkpoints" / "last.pt"
        if checkpoint.is_file() and status in {None, "interrupted", "running"}:
            return run_directory
    return None


def _float_or_none(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _evaluation_metrics(metrics_path: Path, last_k: int) -> dict[str, float | None]:
    evaluations: list[tuple[int, float]] = []
    config_path = metrics_path.with_name("config.json")
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    frequency = config.get("evaluation_frequency")
    total_steps = config.get("total_environment_steps")
    if metrics_path.is_file():
        with metrics_path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                value = _float_or_none(row.get("evaluation_return_mean"))
                step = _float_or_none(row.get("environment_step"))
                if value is not None and step is not None:
                    # Training rows carry the last evaluation forward. Count only
                    # scheduled/final evaluations, not repeated stale values.
                    if frequency and int(step) % int(frequency) != 0 and int(step) != total_steps:
                        continue
                    evaluations.append((int(step), value))
    if not evaluations:
        return {"score_last_k": None, "final_evaluation_return": None, "evaluation_auc": None}

    # Keep the last row for duplicate steps, which can occur after resume.
    evaluations = sorted(dict(evaluations).items())
    steps = np.asarray([step for step, _ in evaluations], dtype=np.float64)
    returns = np.asarray([value for _, value in evaluations], dtype=np.float64)
    auc = (
        float(np.trapezoid(returns, steps) / (steps[-1] - steps[0]))
        if len(steps) > 1 and steps[-1] > steps[0]
        else float(returns[-1])
    )
    return {
        "score_last_k": float(np.mean(returns[-last_k:])),
        "final_evaluation_return": float(returns[-1]),
        "evaluation_auc": auc,
    }


def _trial_rows(plan: GridSearchPlan, last_k: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for trial in plan.trials:
        selected = _selected_record(trial)
        run_directory, summary = selected if selected is not None else (None, {})
        metrics = (
            _evaluation_metrics(run_directory / "metrics.csv", last_k)
            if run_directory is not None
            else {
                "score_last_k": None,
                "final_evaluation_return": None,
                "evaluation_auc": None,
            }
        )
        config = trial.config
        rows.append(
            {
                "trial_id": trial.trial_id,
                "combo_id": trial.combo_id,
                "training_seed": config.training_seed,
                "status": summary.get("status", "pending"),
                **{field: getattr(config, field) for field in DESIGN_FIELDS},
                "environment_steps": summary.get("environment_steps", 0),
                **metrics,
                "runtime_seconds": summary.get("runtime_seconds"),
                "actor_learning_rate": config.actor_learning_rate,
                "actor_update_frequency": config.actor_update_frequency,
                "critic_learning_rate": config.critic_learning_rate,
                # REMOVED CRITIC AGREEMENT TERM:
                # "critic_agreement_coefficient": config.critic_agreement_coefficient,
                "critic_value_coefficient": config.critic_value_coefficient,
                "target_critic_learning_rate": config.target_critic_learning_rate,
                "target_consistency_coefficient": config.target_consistency_coefficient,
                "target_consistency_coefficient_schedule": (
                    config.target_consistency_coefficient_schedule
                ),
                "target_consistency_coefficient_floor": (
                    config.target_consistency_coefficient_floor
                ),
                "target_consistency_decay_end_step": config.target_consistency_decay_end_step,
                "run_directory": str(run_directory) if run_directory is not None else "",
                "failure": summary.get("failure") or "",
            }
        )
    return rows


def _mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _leaderboard_rows(
    plan: GridSearchPlan,
    trial_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows_by_combo: dict[str, list[Mapping[str, Any]]] = {}
    for row in trial_rows:
        rows_by_combo.setdefault(str(row["combo_id"]), []).append(row)

    leaderboard: list[dict[str, Any]] = []
    for combo_id in sorted(rows_by_combo):
        rows = rows_by_combo[combo_id]
        complete = [row for row in rows if row["status"] == "complete"]
        scores = [float(row["score_last_k"]) for row in complete if row["score_last_k"] is not None]
        finals = [
            float(row["final_evaluation_return"])
            for row in complete
            if row["final_evaluation_return"] is not None
        ]
        aucs = [
            float(row["evaluation_auc"]) for row in complete if row["evaluation_auc"] is not None
        ]
        first = rows[0]
        eligible = len(complete) == len(rows) and len(scores) == len(rows)
        leaderboard.append(
            {
                "rank": "",
                "combo_id": combo_id,
                "status": "complete" if eligible else f"{len(complete)}/{len(rows)} complete",
                **{field: first[field] for field in DESIGN_FIELDS},
                "complete_seeds": len(complete),
                "planned_seeds": len(rows),
                "score_mean": _mean(scores),
                "score_std": (
                    statistics.pstdev(scores) if len(scores) > 1 else (0.0 if scores else None)
                ),
                "final_evaluation_return_mean": _mean(finals),
                "evaluation_auc_mean": _mean(aucs),
                "actor_learning_rate": first["actor_learning_rate"],
                "actor_update_frequency": first["actor_update_frequency"],
                "critic_learning_rate": first["critic_learning_rate"],
                # REMOVED CRITIC AGREEMENT TERM:
                # "critic_agreement_coefficient": first["critic_agreement_coefficient"],
                "critic_value_coefficient": first["critic_value_coefficient"],
                "target_critic_learning_rate": first["target_critic_learning_rate"],
                "target_consistency_coefficient": first["target_consistency_coefficient"],
                "target_consistency_coefficient_schedule": first[
                    "target_consistency_coefficient_schedule"
                ],
                "target_consistency_coefficient_floor": first[
                    "target_consistency_coefficient_floor"
                ],
                "target_consistency_decay_end_step": first["target_consistency_decay_end_step"],
            }
        )

    leaderboard.sort(
        key=lambda row: (
            row["status"] != "complete",
            -(float(row["score_mean"]) if row["score_mean"] is not None else -math.inf),
            str(row["combo_id"]),
        )
    )
    rank = 0
    for row in leaderboard:
        if row["status"] == "complete":
            rank += 1
            row["rank"] = rank
    return leaderboard


def refresh_grid_reports(
    plan: GridSearchPlan,
    *,
    last_k_evaluations: int = 5,
) -> tuple[Path, Path]:
    """Rebuild compact trial and aggregate CSV reports from run artifacts."""
    if last_k_evaluations <= 0:
        raise ValueError("last_k_evaluations must be positive")
    trial_rows = _trial_rows(plan, last_k_evaluations)
    leaderboard = _leaderboard_rows(plan, trial_rows)
    trial_path = plan.search_directory / "trial_results.csv"
    leaderboard_path = plan.search_directory / "leaderboard.csv"
    _atomic_csv(trial_path, TRIAL_FIELDS, trial_rows)
    _atomic_csv(leaderboard_path, LEADERBOARD_FIELDS, leaderboard)
    return trial_path, leaderboard_path


def run_grid_search(
    plan: GridSearchPlan,
    *,
    last_k_evaluations: int = 5,
    resume_incomplete: bool = False,
    continue_on_error: bool = True,
    show_training_progress: bool = True,
    only_combo_ids: Sequence[str] | None = None,
) -> GridSearchResult:
    """Run selected combinations; retain the full plan in the shared manifest/reports."""
    selected_trials = plan.trials
    if only_combo_ids is not None:
        selected_ids = tuple(only_combo_ids)
        known_ids = {trial.combo_id for trial in plan.trials}
        if (
            not selected_ids
            or len(set(selected_ids)) != len(selected_ids)
            or not set(selected_ids) <= known_ids
        ):
            raise ValueError("only_combo_ids must contain unique, existing combination IDs")
        selected_trials = tuple(t for t in plan.trials if t.combo_id in selected_ids)
    plan.search_directory.mkdir(parents=True, exist_ok=True)
    manifest_path = _write_or_validate_manifest(plan)
    skipped = 0

    if resume_incomplete:
        print(
            "WARNING: resumed runs restore networks and optimizers but not replay contents; "
            "use fresh restarts for strict scientific comparisons."
        )

    for index, trial in enumerate(selected_trials, start=1):
        selected = _selected_record(trial)
        if selected is not None and selected[1].get("status") == "complete":
            skipped += 1
            print(f"[{index}/{len(selected_trials)}] {trial.trial_id}: complete, skipped")
            continue

        resolved_device = trial.config.resolved_device()
        print(
            f"[{index}/{len(selected_trials)}] {trial.trial_id}: starting on {resolved_device} | "
            f"actor_lr={trial.config.actor_learning_rate:g} | "
            f"actor_frequency={trial.config.actor_update_frequency} | "
            f"actor_penalty={trial.config.actor_disagreement_penalty:g} | "
            f"q_rms_beta={trial.config.q_regularizer_coefficient:g}, "
            f"schedule={trial.config.q_regularizer_schedule} | "
            f"critic_lr={trial.config.critic_learning_rate:g} | "
            f"target_lr/lambda={trial.config.target_critic_learning_rate:g}/"
            f"{trial.config.target_consistency_coefficient:g} | "
            f"lambda_schedule={trial.config.target_consistency_coefficient_schedule} | "
            f"lambda_floor={trial.config.target_consistency_coefficient_floor:g}"
        )
        trainer: Trainer | None = None
        try:
            trainer = Trainer(trial.config).build()
            resume_directory = _resumable_directory(trial) if resume_incomplete else None
            if resume_directory is None:
                trainer.train(show_progress=show_training_progress)
            else:
                print(f"Resuming from {resume_directory}")
                trainer.resume(resume_directory, show_progress=show_training_progress)
        except KeyboardInterrupt:
            refresh_grid_reports(plan, last_k_evaluations=last_k_evaluations)
            print("Grid search interrupted by the user; rerun this cell to continue.")
            raise
        except Exception as error:
            print(f"{trial.trial_id} failed: {type(error).__name__}: {error}")
            if not continue_on_error:
                refresh_grid_reports(plan, last_k_evaluations=last_k_evaluations)
                raise
        finally:
            del trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        refresh_grid_reports(plan, last_k_evaluations=last_k_evaluations)

    trial_path, leaderboard_path = refresh_grid_reports(plan, last_k_evaluations=last_k_evaluations)
    rows = _trial_rows(plan, last_k_evaluations)
    complete = sum(row["status"] == "complete" for row in rows)
    failed = sum(row["status"] in {"failed", "non_finite"} for row in rows)
    return GridSearchResult(
        search_directory=plan.search_directory,
        manifest_path=manifest_path,
        trial_results_path=trial_path,
        leaderboard_path=leaderboard_path,
        planned_trials=len(plan.trials),
        complete_trials=complete,
        failed_trials=failed,
        skipped_trials=skipped,
    )


def read_grid_leaderboard(search_directory: str | Path) -> list[dict[str, str]]:
    """Read an existing leaderboard without rerunning any experiment."""
    path = Path(search_directory).expanduser().resolve() / "leaderboard.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Grid leaderboard does not exist: {path}")
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def leaderboard_html(search_directory: str | Path, *, limit: int = 20) -> str:
    """Return a compact HTML table suitable for display in Jupyter."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    rows = read_grid_leaderboard(search_directory)[:limit]
    columns = (
        "rank",
        "combo_id",
        "status",
        *DESIGN_FIELDS,
        "score_mean",
        "score_std",
        "actor_learning_rate",
        "actor_update_frequency",
        "critic_learning_rate",
        # REMOVED CRITIC AGREEMENT TERM:
        # "critic_agreement_coefficient",
        "critic_value_coefficient",
        "target_critic_learning_rate",
        "target_consistency_coefficient",
        "target_consistency_coefficient_schedule",
        "target_consistency_coefficient_floor",
        "target_consistency_decay_end_step",
    )
    header = "".join(f"<th>{html.escape(column)}</th>" for column in columns)
    body = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(str(row.get(column, '')))}</td>" for column in columns)
        + "</tr>"
        for row in rows
    )
    return "<table><thead><tr>" + header + "</tr></thead><tbody>" + body + "</tbody></table>"
