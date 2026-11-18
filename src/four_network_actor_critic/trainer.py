"""Fresh runs and explicit continuation of the independent four-network variant."""

from __future__ import annotations

import copy
import csv
import json
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from three_network_ddpg.environments import inspect_environment, make_environment
from three_network_ddpg.evaluation import (
    PolicyPreview,
    evaluate_policy,
    preview_policy_episode,
    summarize_returns,
)
from three_network_ddpg.networks import Critic, SquashedGaussianActor
from three_network_ddpg.persistence import atomic_checkpoint, atomic_json, create_run_directory

from .algorithm import FourNetworkAlgorithm
from .config import ExperimentConfig
from .plotting import generate_figures
from .replay import PersistentReplayBuffer

NETWORKS = ("critic", "target_critic", "actor", "target_actor")
COLLECTION_FIELDS = (
    "collection_warmup_steps",
    "collection_actor_steps",
    "collection_target_actor_steps",
    "collection_target_actor_fraction",
)
METRIC_FIELDS = (
    "environment_step",
    "update_step",
    *(f"{n}_updates" for n in NETWORKS),
    "evaluation_return_mean",
    "evaluation_return_std",
    "target_actor_evaluation_return_mean",
    "target_actor_evaluation_return_std",
    *(f"{n}_{key}" for n in NETWORKS for key in ("loss", "gradient_norm")),
    *(
        f"{n}_{key}"
        for n in ("actor", "target_actor")
        for key in (
            "policy_std_mean",
            "policy_std_min",
            "policy_log_std_mean",
            "policy_entropy_mc",
            "action_saturation_fraction",
            "sample_saturation_fraction",
            "mean_tanh_slope",
            "q_critic_mean",
            "q_target_mean",
            "q_gap_abs_mean",
        )
    ),
    *(
        f"{n}_{key}"
        for n in ("critic", "target_critic")
        for key in ("q_mean", "q_abs_mean", "td_rms")
    ),
    "residual_diagnostic_before",
    "residual_diagnostic_after",
    "residual_diagnostic_delta",
)


@dataclass(frozen=True)
class TrainingResult:
    run_directory: Path
    metrics_path: Path
    figure_paths: tuple[Path, ...]
    summary: dict[str, Any]


def load_run_config(run_directory: str | Path, *, device: str | None = None) -> ExperimentConfig:
    values = json.loads((Path(run_directory) / "config.json").read_text(encoding="utf-8"))
    if device is not None:
        values["device"] = device
    return ExperimentConfig.from_mapping(values)


class Trainer:
    """Main-only or per-step mixed behavior; both policies are evaluated separately."""

    def __init__(self, config: ExperimentConfig) -> None:
        config.validate()
        self.config = config
        self.device = config.resolved_device()
        self.algorithm: FourNetworkAlgorithm | None = None
        self.replay_buffer: PersistentReplayBuffer | None = None
        self.environment_spec = None
        self._fresh = False
        self._action_rng = np.random.default_rng(config.training_seed)
        self._collection_rng = np.random.default_rng(config.collection_selection_seed)
        self._pending_collection_source: str | None = None

    def build(self) -> Trainer:
        random.seed(self.config.training_seed)
        np.random.seed(self.config.training_seed)
        torch.manual_seed(self.config.training_seed)
        torch.backends.cudnn.deterministic = self.config.torch_deterministic
        torch.backends.cudnn.benchmark = self.config.cudnn_benchmark
        env = make_environment(self.config)
        try:
            spec = inspect_environment(env)
        finally:
            env.close()
        self.environment_spec = spec
        actor_seed, critic_seed, target_seed, target_actor_seed = (
            self.config.network_initialization_seeds
        )

        def policy(seed: int, prefix: str) -> SquashedGaussianActor:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                return SquashedGaussianActor(
                    spec.observation_dim,
                    spec.action_low,
                    spec.action_high,
                    self.config.hidden_layers,
                    initial_std=getattr(self.config, f"{prefix}_initial_std"),
                    log_std_min=getattr(self.config, f"{prefix}_log_std_min"),
                    log_std_max=getattr(self.config, f"{prefix}_log_std_max"),
                ).to(self.device)

        def critic(seed: int) -> Critic:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                return Critic(spec.observation_dim, spec.action_dim, self.config.hidden_layers).to(
                    self.device
                )

        self.algorithm = FourNetworkAlgorithm(
            policy(actor_seed, "actor"),
            critic(critic_seed),
            critic(target_seed),
            policy(target_actor_seed, "target_actor"),
            self.config,
        )
        self.replay_buffer = PersistentReplayBuffer(
            self.config.replay_capacity,
            spec.observation_dim,
            spec.action_dim,
            self.device,
            self.config.training_seed,
            self.config.bootstrap_on_truncation,
        )
        self._action_rng = np.random.default_rng(self.config.training_seed)
        self._collection_rng = np.random.default_rng(self.config.collection_selection_seed)
        self._pending_collection_source = None
        self._fresh = True
        return self

    def _require_build(self) -> tuple[FourNetworkAlgorithm, PersistentReplayBuffer]:
        if self.algorithm is None or self.replay_buffer is None:
            raise RuntimeError("Call Trainer(config).build() first")
        return self.algorithm, self.replay_buffer

    def evaluate(self, *, target_actor: bool = False) -> list[float]:
        algorithm, _ = self._require_build()
        policy = algorithm.target_actor if target_actor else algorithm.actor
        return evaluate_policy(policy, self.config)

    def preview(
        self,
        *,
        seed: int = 101,
        max_steps: int = 1000,
        frame_stride: int = 5,
        target_actor: bool = False,
    ) -> PolicyPreview:
        """Render a deterministic episode without advancing policy sampling RNGs."""
        algorithm, _ = self._require_build()
        return preview_policy_episode(
            algorithm.target_actor if target_actor else algorithm.actor,
            self.config,
            seed=seed,
            max_steps=max_steps,
            frame_stride=frame_stride,
        )

    def assert_fresh_run(self) -> None:
        algorithm, replay = self._require_build()
        if (
            not self._fresh
            or len(replay)
            or any(getattr(algorithm, f"{name}_optimizer").state for name in NETWORKS)
        ):
            raise RuntimeError("Fresh training requires a newly built, unused Trainer")

    def train(
        self,
        *,
        show_progress: bool = True,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> TrainingResult:
        self.assert_fresh_run()
        self._fresh = False
        run = create_run_directory(self.config).resolve()
        atomic_json(run / "config.json", self.config.to_dict())
        state = {
            "environment_step": 0,
            "update_step": 0,
            **{f"{n}_updates": 0 for n in NETWORKS},
            "best_evaluation_return_mean": None,
            "best_evaluation_step": None,
            "last_evaluation_step": None,
            "last_evaluation_returns": [],
            "last_target_actor_evaluation_returns": [],
            "resume_count": 0,
            "main_actor_saturation_streak": 0,
            "runtime_seconds": 0.0,
            "collection_warmup_steps": 0,
            "collection_actor_steps": 0,
            "collection_target_actor_steps": 0,
        }
        return self._run(
            run,
            state,
            append=False,
            show_progress=show_progress,
            on_progress=on_progress,
        )

    def _save(self, path: Path, state: dict[str, Any]) -> None:
        algorithm, replay = self._require_build()
        atomic_checkpoint(
            path,
            {
                "checkpoint_format": "four_network_actor_critic_v1",
                "config": self.config.to_dict(),
                "algorithm": algorithm.state_dict(),
                "replay": replay.state_dict(),
                "run_state": dict(state),
                "action_rng": self._action_rng.bit_generator.state,
                "collection_rng": self._collection_rng.bit_generator.state,
                # Behavior actions are selected before each update. Preserve the
                # unexecuted selector decision instead of skipping it on resume.
                "pending_collection_source": self._pending_collection_source,
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            },
        )

    def resume(
        self,
        run_directory: str | Path,
        *,
        checkpoint: str | Path = "checkpoints/last.pt",
        show_progress: bool = True,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> TrainingResult:
        """Restore replay/optimizers/RNG; restart the environment in a new episode.

        Only resume trusted local checkpoints. Environment simulator state is not saved,
        so this continuation is not an uninterrupted-trajectory reproduction.
        """
        self.assert_fresh_run()
        run = Path(run_directory).resolve()
        selected = Path(checkpoint)
        checkpoint_path = selected if selected.is_absolute() else run / selected
        # Appending from an older best checkpoint would duplicate/corrupt the timeline.
        if checkpoint_path.resolve() != (run / "checkpoints/last.pt").resolve():
            raise ValueError("In-place continuation requires checkpoints/last.pt")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if payload.get("checkpoint_format") != "four_network_actor_critic_v1":
            raise ValueError("Not a four-network checkpoint")
        previous_config = ExperimentConfig.from_mapping(payload["config"])
        allowed = {
            "device",
            "resolved_device",
            "output_root",
            "total_environment_steps",
            "progress_frequency",
            "metrics_frequency",
            "checkpoint_frequency",
            "compact_training_metrics",
            "intermediate_figures",
            "keep_periodic_checkpoints",
            "save_checkpoint",
            "save_best_checkpoint",
        }
        current_dict = self.config.to_dict()
        # Fill new defaults without resolving the historical device: a saved CUDA
        # run may legitimately be continued on CPU by explicitly overriding it.
        previous_dict = {
            **payload["config"],
            "collection_policy": previous_config.collection_policy,
            "collection_selection_seed": previous_config.collection_selection_seed,
        }
        for key, value in previous_dict.items():
            if key not in allowed and current_dict.get(key) != value:
                raise ValueError(f"Resume setting differs: {key}")
        state = payload["run_state"]
        mixed = self.config.collection_policy == "step_mixture_50_50"
        if mixed and (
            "collection_rng" not in payload
            or "pending_collection_source" not in payload
            or any(key not in state for key in COLLECTION_FIELDS[:3])
            or "collection_sources" not in payload["replay"]
        ):
            raise ValueError("Mixed collection checkpoint lacks provenance/selector state")
        if payload.get("pending_collection_source") not in (None, "actor", "target_actor"):
            raise ValueError("Invalid pending collection source")
        if self.config.total_environment_steps <= state["environment_step"]:
            raise ValueError("Continuation budget must exceed the saved environment step")
        metrics_path = run / "metrics.csv"
        with metrics_path.open(encoding="utf-8", newline="") as file:
            steps = [int(row["environment_step"]) for row in csv.DictReader(file)]
        if steps and max(steps) > state["environment_step"]:
            raise ValueError("Metrics extend beyond last.pt; use a new run instead of appending")
        algorithm, replay = self._require_build()
        algorithm.load_state_dict(payload["algorithm"])
        replay.load_state_dict(payload["replay"])
        self._action_rng.bit_generator.state = payload["action_rng"]
        if "collection_rng" in payload:
            self._collection_rng.bit_generator.state = payload["collection_rng"]
        self._pending_collection_source = payload.get("pending_collection_source")
        # Historical main-only runs did not persist collection counters.
        state.setdefault(
            "collection_warmup_steps", min(state["environment_step"], self.config.warmup_steps)
        )
        state.setdefault(
            "collection_actor_steps", max(0, state["environment_step"] - self.config.warmup_steps)
        )
        state.setdefault("collection_target_actor_steps", 0)
        torch.set_rng_state(payload["torch_rng"].cpu())
        random.setstate(payload["python_rng"])
        np.random.set_state(payload["numpy_rng"])
        if self.device.type == "cuda" and payload["cuda_rng"]:
            torch.cuda.set_rng_state_all(payload["cuda_rng"])
        state["resume_count"] += 1
        self._fresh = False
        atomic_json(run / "continuation_config.json", self.config.to_dict())
        return self._run(
            run,
            state,
            append=True,
            show_progress=show_progress,
            on_progress=on_progress,
        )

    def _select_collection_action(
        self,
        observation: np.ndarray,
        next_step: int,
        low: np.ndarray,
        high: np.ndarray,
    ) -> tuple[np.ndarray, str]:
        algorithm, _ = self._require_build()
        if next_step <= self.config.warmup_steps:
            return self._action_rng.uniform(low, high).astype(np.float32), "warmup"
        policy = "actor"
        if self.config.collection_policy == "step_mixture_50_50":
            if self._pending_collection_source is None:
                self._pending_collection_source = (
                    "actor" if self._collection_rng.random() < 0.5 else "target_actor"
                )
            policy = self._pending_collection_source
        with torch.no_grad():
            tensor = torch.as_tensor(
                np.asarray(observation, dtype=np.float32).reshape(1, -1),
                device=self.device,
            )
            action = algorithm.sample_policy_action(tensor, policy=policy, stream="collection")
        return action[0].cpu().numpy(), policy

    def _run(
        self,
        run: Path,
        state: dict[str, Any],
        *,
        append: bool,
        show_progress: bool,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> TrainingResult:
        algorithm, replay = self._require_build()
        cfg = self.config
        env = make_environment(cfg)
        started = time.perf_counter()
        prior_runtime = state["runtime_seconds"]
        status, reason = "completed", None
        figure_paths: tuple[Path, ...] = ()
        latest_metrics: dict[str, Any] = {}

        def notify(*, finished: bool = False) -> None:
            nonlocal on_progress
            if on_progress is None:
                return
            event = copy.deepcopy(
                {
                    **state,
                    "run_directory": run,
                    "total_environment_steps": cfg.total_environment_steps,
                    "latest_metrics": latest_metrics,
                    "finished": finished,
                    "status": status if finished else "running",
                }
            )
            try:
                on_progress(event)
            except Exception as error:
                # Display failures must not discard a long training run.
                print(f"Live display disabled: {error}. Training metrics continue in {run}.")
                on_progress = None

        try:
            with (run / "metrics.csv").open(
                "a" if append else "w", newline="", encoding="utf-8"
            ) as file:
                mixed = cfg.collection_policy == "step_mixture_50_50"
                fields = (*METRIC_FIELDS, *COLLECTION_FIELDS) if mixed else METRIC_FIELDS
                writer = csv.DictWriter(file, fieldnames=fields)
                if not append:
                    writer.writeheader()

                def write(metrics: dict[str, Any]) -> None:
                    if any(isinstance(v, float) and not math.isfinite(v) for v in metrics.values()):
                        raise FloatingPointError("Non-finite training/evaluation metric")
                    writer.writerow(
                        {
                            **{
                                k: state[k]
                                for k in (
                                    "environment_step",
                                    "update_step",
                                    *(f"{n}_updates" for n in NETWORKS),
                                )
                            },
                            **metrics,
                            **(
                                {
                                    **{key: state[key] for key in COLLECTION_FIELDS[:3]},
                                    "collection_target_actor_fraction": (
                                        state["collection_target_actor_steps"]
                                        / max(
                                            1,
                                            state["collection_actor_steps"]
                                            + state["collection_target_actor_steps"],
                                        )
                                    ),
                                }
                                if mixed
                                else {}
                            ),
                        }
                    )
                    file.flush()

                def evaluation() -> dict[str, float]:
                    main_returns, target_returns = self.evaluate(), self.evaluate(target_actor=True)
                    mean, std = summarize_returns(main_returns)
                    target_mean, target_std = summarize_returns(target_returns)
                    state.update(
                        last_evaluation_step=state["environment_step"],
                        last_evaluation_returns=main_returns,
                        last_target_actor_evaluation_returns=target_returns,
                    )
                    if not all(math.isfinite(v) for v in (mean, std, target_mean, target_std)):
                        raise FloatingPointError("Non-finite evaluation return")
                    if (
                        state["best_evaluation_return_mean"] is None
                        or mean > (state["best_evaluation_return_mean"])
                    ):
                        state.update(
                            best_evaluation_return_mean=mean,
                            best_evaluation_step=state["environment_step"],
                        )
                        if cfg.save_checkpoint and cfg.save_best_checkpoint:
                            self._save(run / "checkpoints/best.pt", state)
                    return dict(
                        evaluation_return_mean=mean,
                        evaluation_return_std=std,
                        target_actor_evaluation_return_mean=target_mean,
                        target_actor_evaluation_return_std=target_std,
                    )

                if not append:
                    write(evaluation())
                notify()
                observation, _ = env.reset(seed=cfg.training_seed + state["environment_step"])

                def select_action(obs: np.ndarray, next_step: int) -> tuple[np.ndarray, str]:
                    return self._select_collection_action(
                        obs,
                        next_step,
                        env.action_space.low,
                        env.action_space.high,
                    )

                action, source = select_action(observation, state["environment_step"] + 1)
                for step in range(state["environment_step"] + 1, cfg.total_environment_steps + 1):
                    next_obs, reward, terminated, truncated, _ = env.step(action)
                    replay.add(
                        observation, action, reward, next_obs, terminated, truncated, source=source
                    )
                    state[f"collection_{source}_steps"] += 1
                    self._pending_collection_source = None
                    state["environment_step"] = step
                    observation = env.reset()[0] if terminated or truncated else next_obs
                    # Preserve B's behavior-action selection before the current update.
                    action, source = select_action(observation, step + 1)
                    evaluate_now = step % cfg.evaluation_frequency == 0 or step == (
                        cfg.total_environment_steps
                    )
                    log_now = step % cfg.metrics_frequency == 0 or evaluate_now
                    metrics: dict[str, Any] = {}
                    if step > cfg.warmup_steps and len(replay) >= cfg.batch_size:
                        update = state["update_step"] + 1
                        due = {
                            n: update % getattr(cfg, f"{n}_update_frequency") == 0 for n in NETWORKS
                        }
                        bc, bt = replay.sample(cfg.batch_size), replay.sample(cfg.batch_size)
                        diagnostic = (
                            replay.sample(cfg.batch_size)
                            if cfg.stability_diagnostic_frequency
                            and step % cfg.stability_diagnostic_frequency == 0
                            else None
                        )
                        metrics = algorithm.update(
                            bc,
                            bt,
                            **{f"update_{n}": flag for n, flag in due.items()},
                            collect_metrics=log_now or not cfg.compact_training_metrics,
                            diagnostic_batch=diagnostic,
                        )
                        state["update_step"] = update
                        for n, flag in due.items():
                            state[f"{n}_updates"] += int(flag)
                    if evaluate_now:
                        metrics.update(evaluation())
                        fraction = metrics.get("actor_action_saturation_fraction")
                        if (
                            fraction is not None
                            and cfg.actor_saturation_stop_threshold is not None
                            and step >= cfg.actor_saturation_stop_minimum_step
                        ):
                            state["main_actor_saturation_streak"] = (
                                state["main_actor_saturation_streak"] + 1
                                if fraction >= cfg.actor_saturation_stop_threshold
                                else 0
                            )
                            if state["main_actor_saturation_streak"] >= (
                                cfg.actor_saturation_stop_patience
                            ):
                                status, reason = "actor_saturated", "Main Actor saturation guard"
                    if log_now or metrics:
                        write(metrics)
                    state["runtime_seconds"] = prior_runtime + time.perf_counter() - started
                    latest_metrics.update(metrics)
                    if cfg.save_checkpoint and step % cfg.checkpoint_frequency == 0:
                        self._save(run / "checkpoints/last.pt", state)
                        if cfg.keep_periodic_checkpoints:
                            self._save(run / f"checkpoints/step_{step:09d}.pt", state)
                    if cfg.intermediate_figures and evaluate_now:
                        generate_figures(run)
                    if show_progress and (step % cfg.progress_frequency == 0 or evaluate_now):
                        print(
                            f"step {step:,}/{cfg.total_environment_steps:,} | "
                            f"updates {state['update_step']:,} | "
                            f"main return {state['last_evaluation_returns']}"
                        )
                    if step % cfg.progress_frequency == 0 or evaluate_now:
                        notify()
                    if status != "completed":
                        break
        except KeyboardInterrupt:
            status, reason = "interrupted", "KeyboardInterrupt"
        except FloatingPointError as error:
            status, reason = "non_finite", str(error)
        finally:
            env.close()
        state["runtime_seconds"] = prior_runtime + time.perf_counter() - started
        if cfg.save_checkpoint:
            self._save(run / "checkpoints/last.pt", state)
        summary = {
            **state,
            "status": status,
            "stop_reason": reason,
            "algorithm_variant": cfg.algorithm_variant,
            "q_objective": cfg.q_objective,
            "actor_objective": cfg.actor_objective,
            "replay_size": len(replay),
            "replay_saved_in_checkpoint": cfg.save_checkpoint,
            "environment_state_saved": False,
            "continuation_note": (
                "Replay/weights/optimizers/RNG restored; environment resets on resume"
            ),
            "best_checkpoint_selection": "main Actor deterministic evaluation return",
            "collection_policy": cfg.collection_policy,
            "collection_selection_seed": cfg.collection_selection_seed,
            "collection_target_actor_fraction": state["collection_target_actor_steps"]
            / max(1, state["collection_actor_steps"] + state["collection_target_actor_steps"]),
            "collection_source_codes": dict(replay.source_codes),
            "critic_bootstrap_policy": "actor",
            "target_critic_bootstrap_policy": cfg.target_critic_bootstrap_policy,
            "resolved_device": str(self.device),
        }
        atomic_json(run / "summary.json", summary)
        figure_paths = generate_figures(run)
        notify(finished=True)
        return TrainingResult(run, run / "metrics.csv", figure_paths, summary)
