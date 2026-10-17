"""Notebook-facing trainer for the standard DDPG baseline."""

from __future__ import annotations

import json
from pathlib import Path

from ..environments import EnvironmentSpec
from ..networks import Actor, Critic
from ..trainer import Trainer
from .algorithm import DDPGAlgorithm
from .config import DDPGConfig


class DDPGTrainer(Trainer):
    """Reuse environment, replay, evaluation, checkpoint, and metric infrastructure."""

    def __init__(self, config: DDPGConfig) -> None:
        super().__init__(config)  # type: ignore[arg-type]
        self.config = config

    def _build_algorithm(self, spec: EnvironmentSpec) -> DDPGAlgorithm:
        actor = Actor(
            spec.observation_dim,
            spec.action_low,
            spec.action_high,
            self.config.hidden_layers,
        ).to(self.device)
        critic = Critic(
            spec.observation_dim,
            spec.action_dim,
            self.config.hidden_layers,
        ).to(self.device)
        target_actor = Actor(
            spec.observation_dim,
            spec.action_low,
            spec.action_high,
            self.config.hidden_layers,
        ).to(self.device)
        target_critic = Critic(
            spec.observation_dim,
            spec.action_dim,
            self.config.hidden_layers,
        ).to(self.device)
        return DDPGAlgorithm(actor, critic, target_actor, target_critic, self.config)

    def _select_next_action_before_update(self) -> bool:
        # Spinning Up selects each behavior action with parameters from all prior updates.
        return False

    def _update_plan(
        self,
        collection_index: int,
        environment_step: int,
        replay_size: int,
    ) -> tuple[tuple[bool, bool, bool], ...]:
        del environment_step
        if (
            collection_index < self.config.update_after
            or collection_index % self.config.update_every != 0
            or replay_size < self.config.batch_size
        ):
            return ()
        return ((True, True, True),) * self.config.gradient_updates_per_cycle

    def _validate_resume_config(self, saved_config: dict[str, object]) -> None:
        allowed_changes = {
            "checkpoint_frequency",
            "device",
            "evaluation_frequency",
            "metrics_frequency",
            "output_root",
            "progress_frequency",
            "resolved_device",
            "save_checkpoint",
            "total_environment_steps",
        }
        current = self.config.to_dict()
        mismatches = {
            key: (saved_config.get(key), current.get(key))
            for key in sorted((set(saved_config) | set(current)) - allowed_changes)
            if saved_config.get(key) != current.get(key)
        }
        if mismatches:
            details = ", ".join(
                f"{key}: saved={before!r}, current={after!r}"
                for key, (before, after) in mismatches.items()
            )
            raise ValueError(f"Resume configuration is incompatible: {details}")


def load_ddpg_run_config(
    run_directory: str | Path,
    *,
    device: str | None = None,
) -> DDPGConfig:
    path = Path(run_directory).expanduser().resolve() / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Run configuration does not exist: {path}")
    with path.open(encoding="utf-8") as file:
        values = json.load(file)
    algorithm = values.pop("algorithm", None)
    if algorithm not in (None, "standard_ddpg"):
        raise ValueError(f"Run is not a standard DDPG run: algorithm={algorithm!r}")
    if device is not None:
        values["device"] = device
    return DDPGConfig.from_mapping(values)
