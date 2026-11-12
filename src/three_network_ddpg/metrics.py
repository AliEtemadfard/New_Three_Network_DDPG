"""Incremental scalar-metric storage."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Any

METRIC_FIELDS = (
    "environment_step",
    "update_step",
    "critic_updates",
    "target_critic_updates",
    "actor_updates",
    "evaluation_return_mean",
    "evaluation_return_std",
    "stochastic_evaluation_return_mean",
    "stochastic_evaluation_return_std",
    "policy_entropy_alpha",
    "policy_entropy_alpha_after",
    "policy_entropy_alpha_loss",
    "policy_entropy_target",
    "actor_policy_entropy_component",
    "critic_bootstrap_entropy_mean",
    "target_bootstrap_entropy_mean",
    "actor_policy_raw_log_std_mean",
    "actor_policy_lower_clamp_fraction",
    "actor_policy_upper_clamp_fraction",
    "actor_std_head_gradient_norm",
    "actor_loss",
    "critic_loss",
    "target_critic_loss",
    "critic_bellman_component",
    "target_bellman_component",
    "q_regularizer_coefficient_effective",
    "critic_q_rms",
    "target_q_rms",
    "critic_q_regularizer_component",
    "target_q_regularizer_component",
    "critic_q_entropy",
    "target_q_entropy",
    "critic_q_entropy_normalized",
    "target_q_entropy_normalized",
    "critic_q_entropy_component",
    "target_q_entropy_component",
    "critic_d_component",
    "critic_d_prime_component",
    "critic_d_mean",
    "critic_d_abs_mean",
    "critic_d_rms",
    "critic_d_prime_mean",
    "critic_d_prime_abs_mean",
    "critic_d_prime_rms",
    "target_d_component",
    "target_d_prime_component",
    "target_d_mean",
    "target_d_abs_mean",
    "target_d_rms",
    "target_d_prime_mean",
    "target_d_prime_abs_mean",
    "target_d_prime_rms",
    "critic_reward_mean",
    "target_reward_mean",
    "critic_q_critic_current_mean",
    "critic_q_target_current_mean",
    "critic_q_critic_next_mean",
    "critic_q_target_next_mean",
    "critic_q_critic_current_abs_mean",
    "critic_q_target_current_abs_mean",
    "critic_q_critic_next_abs_mean",
    "critic_q_target_next_abs_mean",
    "target_q_critic_current_mean",
    "target_q_target_current_mean",
    "target_q_critic_next_mean",
    "target_q_target_next_mean",
    "target_q_critic_current_abs_mean",
    "target_q_target_current_abs_mean",
    "target_q_critic_next_abs_mean",
    "target_q_target_next_abs_mean",
    "actor_q_critic_mean",
    "actor_q_target_mean",
    "actor_q_average_mean",
    "actor_q_gap_abs_mean",
    "actor_disagreement_penalty",
    "actor_objective_drive",
    "actor_d_mean",
    "actor_d_prime_mean",
    "actor_residual_mean",
    "actor_q_critic_next_mean",
    "actor_q_target_next_mean",
    "actor_q_next_average_mean",
    "actor_action_abs_mean",
    "actor_action_saturation_fraction",
    "actor_action_dimension_std_min",
    "actor_saturation_evaluation_streak",
    "actor_sample_saturation_fraction",
    "actor_policy_std_mean",
    "actor_policy_std_min",
    "actor_policy_std_max",
    "actor_policy_log_std_mean",
    "actor_policy_entropy_mc",
    "actor_mean_tanh_slope",
    "actor_mean_abs_logit",
    "actor_gradient_norm",
    "critic_gradient_norm",
    "target_critic_gradient_norm",
    "stability_objective_before",
    "stability_objective_after",
    "stability_bellman_objective_before",
    "stability_bellman_objective_after",
    "stability_q_entropy_component_before",
    "stability_q_entropy_component_after",
    "stability_q_regularizer_component_before",
    "stability_q_regularizer_component_after",
    "stability_critic_alignment",
    "stability_target_alignment",
    "stability_actor_alignment",
    "stability_critic_cosine",
    "stability_target_cosine",
    "stability_actor_cosine",
    "stability_critic_cosine_valid",
    "stability_target_cosine_valid",
    "stability_actor_cosine_valid",
    "stability_critic_descent",
    "stability_target_descent",
    "stability_actor_pressure",
    "stability_predicted_sgd_delta",
    "stability_sgd_margin",
    "stability_sgd_condition_satisfied",
    "stability_required_shared_q_to_actor_ratio",
    "stability_required_ratio_valid",
    "stability_actor_lr_upper_bound",
    "stability_actor_lr_bound_valid",
    "stability_current_critic_to_actor_ratio",
    "stability_current_target_to_actor_ratio",
    "stability_adam_critic_contribution",
    "stability_adam_target_contribution",
    "stability_adam_actor_contribution",
    "stability_predicted_adam_delta",
    "stability_adam_margin",
    "stability_adam_condition_satisfied",
    "stability_actual_delta",
    "stability_actual_margin",
    "stability_actual_condition_satisfied",
    # Standard-DDPG baseline fields. They are intentionally absent from the
    # symmetric algorithm's notebook and plots, but remain part of the shared
    # storage schema so baseline runs keep their own diagnostics intact.
    "reward_mean",
    "critic_td_component",
    "q_current_mean",
    "q_current_abs_mean",
    "q_target_current_mean",
    "q_current_next_mean",
    "q_target_next_mean",
    "replay_size",
    "status",
)


class MetricsWriter:
    """Append and flush each row so interrupted runs retain valid CSV data."""

    def __init__(self, path: Path, *, append: bool = False) -> None:
        self.path = path
        if append and path.exists() and path.stat().st_size > 0:
            self._upgrade_schema(path)
        needs_header = not append or not path.exists() or path.stat().st_size == 0
        self._file = path.open("a" if append else "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=METRIC_FIELDS)
        if needs_header:
            self._writer.writeheader()
        self._file.flush()

    @staticmethod
    def _upgrade_schema(path: Path) -> None:
        """Atomically add newly introduced metric columns to an older CSV."""
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            existing_fields = tuple(reader.fieldnames or ())
            if existing_fields == METRIC_FIELDS:
                return
            retired_fields: set[str] = set()
            unknown_fields = set(existing_fields).difference(METRIC_FIELDS, retired_fields)
            if unknown_fields:
                names = ", ".join(sorted(unknown_fields))
                raise ValueError(f"Cannot migrate metrics.csv with unknown fields: {names}")
            rows = list(reader)

        temporary_path = path.with_name(f".{path.name}.schema.tmp")
        try:
            with temporary_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=METRIC_FIELDS)
                writer.writeheader()
                for row in rows:
                    writer.writerow({field: row.get(field, "") for field in METRIC_FIELDS})
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def append(self, values: dict[str, Any]) -> None:
        row = {field: values.get(field, "") for field in METRIC_FIELDS}
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> MetricsWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def all_finite(values: dict[str, Any]) -> bool:
    for value in values.values():
        if isinstance(value, float) and not math.isfinite(value):
            return False
    return True


def read_metrics(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def append_metric_row(path: str | Path, values: dict[str, Any]) -> None:
    """Append one row to an existing metrics file, primarily for failure status."""
    path = Path(path)
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=METRIC_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow({field: values.get(field, "") for field in METRIC_FIELDS})
        file.flush()
