"""Environment interaction, ordered updates, evaluation, and persistence."""

from __future__ import annotations

import copy
import platform
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
import torch

from .algorithm import ThreeNetworkAlgorithm
from .config import ExperimentConfig
from .environments import EnvironmentSpec, inspect_environment, make_environment
from .evaluation import PolicyPreview, evaluate_policy, preview_policy_episode, summarize_returns
from .metrics import MetricsWriter, all_finite, append_metric_row
from .networks import Actor, Critic, SquashedGaussianActor
from .persistence import (
    atomic_checkpoint,
    atomic_json,
    create_run_directory,
    resolve_resume_paths,
)
from .plotting import generate_figures
from .replay_buffer import ReplayBuffer


@dataclass(frozen=True)
class TrainingResult:
    run_directory: Path
    metrics_path: Path
    figure_paths: tuple[Path, ...]
    summary: dict[str, Any]


@dataclass
class _RunState:
    environment_step: int = 0
    update_step: int = 0
    critic_updates: int = 0
    target_critic_updates: int = 0
    actor_updates: int = 0
    actor_saturation_evaluation_streak: int = 0
    latest: dict[str, Any] = field(default_factory=dict)
    last_evaluation_returns: list[float] = field(default_factory=list)
    prior_runtime_seconds: float = 0.0
    resume_count: int = 0
    resumed_from: str | None = None
    best_evaluation_return_mean: float | None = None
    best_evaluation_step: int | None = None
    last_stochastic_evaluation_returns: list[float] = field(default_factory=list)


def _intermediate_figure_steps(total_environment_steps: int) -> frozenset[int]:
    """Return the 10%-through-90% refresh steps, rounded upward."""
    return frozenset(
        step
        for part in range(1, 10)
        if (step := (total_environment_steps * part + 9) // 10) < total_environment_steps
    )


class _ProgressReporter:
    """A throttled, single-line progress report suitable for notebooks."""

    def __init__(
        self,
        total_steps: int,
        start_step: int,
        prior_runtime_seconds: float,
        frequency: int,
        enabled: bool,
    ) -> None:
        self.total_steps = total_steps
        self.start_step = start_step
        self.prior_runtime_seconds = prior_runtime_seconds
        self.frequency = frequency
        self.enabled = enabled
        self.started_at = time.perf_counter()
        self._width = 0

    @staticmethod
    def _duration(seconds: float | None) -> str:
        if seconds is None or not np.isfinite(seconds):
            return "--:--:--"
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def report(self, step: int, latest: dict[str, Any], *, force: bool = False) -> None:
        if not self.enabled:
            return
        if not force and step % self.frequency != 0 and step != self.total_steps:
            return
        session_elapsed = time.perf_counter() - self.started_at
        session_steps = step - self.start_step
        rate = session_steps / session_elapsed if session_elapsed > 0 and session_steps > 0 else 0.0
        eta = (self.total_steps - step) / rate if rate > 0 else None
        percent = 100.0 * step / self.total_steps
        details = []
        for key, label in (
            ("actor_loss", "actor"),
            ("critic_loss", "critic"),
            ("target_critic_loss", "target"),
            ("evaluation_return_mean", "eval"),
        ):
            value = latest.get(key)
            if isinstance(value, int | float) and np.isfinite(value):
                details.append(f"{label}={value:.4g}")
        total_elapsed = self.prior_runtime_seconds + session_elapsed
        line = (
            f"Train {percent:6.2f}% | step {step:,}/{self.total_steps:,} | "
            f"elapsed {self._duration(total_elapsed)} | ETA {self._duration(eta)}"
        )
        if details:
            line += " | " + " ".join(details)
        self._width = max(self._width, len(line))
        end = "\n" if step >= self.total_steps else "\r"
        print(line.ljust(self._width), end=end, flush=True)

    def finish_line(self) -> None:
        if self.enabled:
            print(flush=True)


class Trainer:
    """Notebook-facing interface for constructing and training the algorithm."""

    def __init__(self, config: ExperimentConfig) -> None:
        config.validate()
        self.config = config
        self.device = config.resolved_device()
        self.environment_spec: EnvironmentSpec | None = None
        self.algorithm: ThreeNetworkAlgorithm | None = None
        self.replay_buffer: ReplayBuffer | None = None
        self._action_rng = np.random.default_rng(config.training_seed)
        self._fresh_run_available = False

    def build(self) -> Trainer:
        """Create environments' dimensions, networks, optimizers, and replay storage."""
        random.seed(self.config.training_seed)
        np.random.seed(self.config.training_seed)
        torch.manual_seed(self.config.training_seed)
        torch.backends.cudnn.deterministic = self.config.torch_deterministic
        torch.backends.cudnn.benchmark = self.config.cudnn_benchmark
        self._action_rng = np.random.default_rng(self.config.training_seed)

        env = make_environment(self.config)
        try:
            spec = inspect_environment(env)
        finally:
            env.close()
        self.environment_spec = spec
        self.algorithm = self._build_algorithm(spec)
        self.replay_buffer = ReplayBuffer(
            self.config.replay_capacity,
            spec.observation_dim,
            spec.action_dim,
            self.device,
            seed=self.config.training_seed,
            bootstrap_on_truncation=self.config.bootstrap_on_truncation,
        )
        self._fresh_run_available = True
        return self

    def _build_algorithm(self, spec: EnvironmentSpec) -> ThreeNetworkAlgorithm:
        """Construct independently initialized Actor, Critic, and Target Critic."""
        actor_seed, critic_seed, target_seed = self.config.network_initialization_seeds
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(actor_seed)
            actor_class = (
                SquashedGaussianActor
                if self.config.algorithm_variant
                in {
                    "symmetric_semi_gradient_stochastic_actor_v1",
                    "symmetric_semi_gradient_policy_entropy_v1",
                }
                else Actor
            )
            actor_options = (
                {
                    "initial_std": self.config.actor_initial_std,
                    "log_std_min": self.config.actor_log_std_min,
                    "log_std_max": self.config.actor_log_std_max,
                }
                if actor_class is SquashedGaussianActor
                else {}
            )
            actor = actor_class(
                spec.observation_dim,
                spec.action_low,
                spec.action_high,
                self.config.hidden_layers,
                **actor_options,
            ).to(self.device)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(critic_seed)
            critic = Critic(
                spec.observation_dim,
                spec.action_dim,
                self.config.hidden_layers,
            ).to(self.device)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(target_seed)
            target_critic = Critic(
                spec.observation_dim,
                spec.action_dim,
                self.config.hidden_layers,
            ).to(self.device)
        return ThreeNetworkAlgorithm(actor, critic, target_critic, self.config)

    def _require_build(self) -> tuple[EnvironmentSpec, ThreeNetworkAlgorithm, ReplayBuffer]:
        if self.environment_spec is None or self.algorithm is None or self.replay_buffer is None:
            raise RuntimeError("Call trainer.build() before training or evaluation")
        return self.environment_spec, self.algorithm, self.replay_buffer

    def _select_action(self, observation: np.ndarray, collection_index: int) -> np.ndarray:
        spec, algorithm, _ = self._require_build()
        if collection_index < self._random_action_steps():
            return self._action_rng.uniform(spec.action_low, spec.action_high).astype(np.float32)
        with torch.inference_mode():
            tensor = torch.as_tensor(
                np.asarray(observation, dtype=np.float32).reshape(1, -1), device=self.device
            )
            if isinstance(algorithm.actor, SquashedGaussianActor):
                action = (
                    algorithm.sample_policy_action(tensor, stream="collection")
                    .squeeze(0)
                    .cpu()
                    .numpy()
                )
                return action.astype(np.float32)
            action = algorithm.actor(tensor).squeeze(0).cpu().numpy()
        noise_scale = float(self.config.exploration_noise["std_fraction_of_action_scale"]) * (
            (spec.action_high - spec.action_low) / 2.0
        )
        action = action + self._action_rng.normal(0.0, noise_scale, size=spec.action_dim)
        return np.clip(action, spec.action_low, spec.action_high).astype(np.float32)

    def _random_action_steps(self) -> int:
        return self.config.warmup_steps

    def _select_next_action_before_update(self) -> bool:
        """Preserve the optimized notebook's confirmed behavior-action timing."""
        return True

    def _update_plan(
        self,
        collection_index: int,
        environment_step: int,
        replay_size: int,
    ) -> tuple[tuple[bool, bool, bool], ...]:
        """Return (critic, target, actor) phases due after this environment step."""
        can_update = (
            environment_step > self.config.warmup_steps and replay_size >= self.config.batch_size
        )
        due_critic = can_update and (collection_index % self.config.critic_update_frequency == 0)
        due_target = can_update and (
            collection_index % self.config.target_critic_update_frequency == 0
        )
        due_actor = can_update and (collection_index % self.config.actor_update_frequency == 0)
        return (
            ((due_critic, due_target, due_actor),)
            if any((due_critic, due_target, due_actor))
            else ()
        )

    def evaluate(self, seeds: tuple[int, ...] | None = None) -> list[float]:
        """Evaluate without exploration or changes to training-owned state."""
        _, algorithm, _ = self._require_build()
        return evaluate_policy(algorithm.actor, self.config, seeds=seeds)

    def preview(
        self,
        *,
        seed: int,
        max_steps: int = 500,
        frame_stride: int = 4,
    ) -> PolicyPreview:
        """Collect an in-memory deterministic render without changing training state."""
        _, algorithm, _ = self._require_build()
        return preview_policy_episode(
            algorithm.actor,
            self.config,
            seed=seed,
            max_steps=max_steps,
            frame_stride=frame_stride,
        )

    def load_checkpoint(
        self,
        run_directory: str | Path | None = None,
        checkpoint: str | Path | None = None,
    ) -> dict[str, Any]:
        """Load a trusted checkpoint for evaluation or preview, without starting training."""
        resolved_run, checkpoint_path, payload = self._load_checkpoint(run_directory, checkpoint)
        return {
            "run_directory": resolved_run,
            "checkpoint_path": checkpoint_path,
            "environment_step": int(payload["environment_step"]),
            "update_step": int(payload["update_step"]),
        }

    def train(self, *, show_progress: bool = True) -> TrainingResult:
        """Start a new run with throttled notebook progress reporting."""
        self.assert_fresh_run()
        # Consume before starting: even an interrupted run cannot silently reuse this state.
        self._fresh_run_available = False
        run_directory = create_run_directory(self.config).resolve()
        atomic_json(run_directory / "config.json", self.config.to_dict())
        return self._run(
            run_directory,
            _RunState(),
            append_metrics=False,
            show_progress=show_progress,
        )

    def assert_fresh_run(self) -> None:
        """Reject reused weights/replay before creating any new run artifacts."""
        _, _, replay = self._require_build()
        if not self._fresh_run_available or len(replay):
            raise RuntimeError(
                "Fresh training requires a newly built Trainer with empty replay. "
                "Use Trainer(config).build() before train(); use resume() for continuation."
            )

    def resume(
        self,
        run_directory: str | Path | None = None,
        checkpoint: str | Path | None = None,
        *,
        show_progress: bool = True,
    ) -> TrainingResult:
        """Continue one existing run from its rotating last checkpoint.

        Replay contents and generic environment state are intentionally not checkpointed.
        The resumed session resets the environment and refills replay before updating again.
        """
        _, _, replay = self._require_build()
        if len(replay):
            raise RuntimeError("Resume requires a newly built Trainer with empty replay")
        resolved_run, checkpoint_path, payload = self._load_checkpoint(run_directory, checkpoint)
        self._restore_rng_state(payload["rng_state"])
        self._action_rng.bit_generator.state = copy.deepcopy(payload["action_rng_state"])
        replay.load_rng_state(payload["replay_rng_state"])

        state = _RunState(
            environment_step=int(payload["environment_step"]),
            update_step=int(payload["update_step"]),
            critic_updates=int(payload["critic_updates"]),
            target_critic_updates=int(payload["target_critic_updates"]),
            actor_updates=int(payload["actor_updates"]),
            actor_saturation_evaluation_streak=int(
                payload.get("actor_saturation_evaluation_streak", 0)
            ),
            # Do not write pre-resume losses against new environment steps.
            latest={},
            last_evaluation_returns=list(payload.get("last_evaluation_returns", [])),
            last_stochastic_evaluation_returns=list(
                payload.get("last_stochastic_evaluation_returns", [])
            ),
            best_evaluation_return_mean=payload.get("best_evaluation_return_mean"),
            best_evaluation_step=payload.get("best_evaluation_step"),
            prior_runtime_seconds=float(payload.get("runtime_seconds", 0.0)),
            resume_count=int(payload.get("resume_count", 0)) + 1,
            resumed_from=str(checkpoint_path),
        )
        if state.environment_step >= self.config.total_environment_steps:
            raise ValueError(
                "The checkpoint already reached total_environment_steps. Increase that target "
                "in EXPERIMENT before resuming."
            )
        atomic_json(resolved_run / "config.json", self.config.to_dict())
        return self._run(
            resolved_run,
            state,
            append_metrics=True,
            show_progress=show_progress,
        )

    def _load_checkpoint(
        self,
        run_directory: str | Path | None,
        checkpoint: str | Path | None,
    ) -> tuple[Path, Path, dict[str, Any]]:
        _, algorithm, _ = self._require_build()
        resolved_run, checkpoint_path = resolve_resume_paths(self.config, run_directory, checkpoint)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("checkpoint_version") != 1:
            raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")
        self._validate_resume_config(payload["config"])
        algorithm.load_state_dict(payload["algorithm"])
        self._fresh_run_available = False
        return resolved_run, checkpoint_path, payload

    def _run(
        self,
        run_directory: Path,
        state: _RunState,
        *,
        append_metrics: bool,
        show_progress: bool,
    ) -> TrainingResult:
        _, algorithm, replay = self._require_build()
        metrics_path = run_directory / "metrics.csv"
        checkpoint_path = run_directory / "checkpoints" / "last.pt"
        env = make_environment(self.config)
        session_start = time.perf_counter()
        status = "running"
        failure: str | None = None
        summary: dict[str, Any] = {}
        reporter = _ProgressReporter(
            self.config.total_environment_steps,
            state.environment_step,
            state.prior_runtime_seconds,
            self.config.progress_frequency,
            show_progress,
        )
        reporter.report(state.environment_step, state.latest, force=True)
        figure_refresh_steps = (
            _intermediate_figure_steps(self.config.total_environment_steps)
            if getattr(self.config, "intermediate_figures", True)
            else frozenset()
        )

        try:
            observation, _ = env.reset(seed=self.config.training_seed)
            observation = np.asarray(observation, dtype=np.float32).reshape(-1)
            action = self._select_action(observation, state.environment_step)
            with MetricsWriter(metrics_path, append=append_metrics) as writer:
                for environment_step in range(
                    state.environment_step + 1, self.config.total_environment_steps + 1
                ):
                    state.environment_step = environment_step
                    next_observation, reward, terminated, truncated, _ = env.step(action)
                    next_observation = np.asarray(next_observation, dtype=np.float32).reshape(-1)

                    # The optimized notebook precomputes this action; baselines may override.
                    replay_next_action = (
                        self._select_action(next_observation, environment_step)
                        if self._select_next_action_before_update()
                        else None
                    )
                    replay.add(
                        observation,
                        action,
                        float(reward),
                        next_observation,
                        bool(terminated),
                        bool(truncated),
                    )

                    collection_index = environment_step - 1
                    update_plan = self._update_plan(
                        collection_index,
                        environment_step,
                        len(replay),
                    )
                    diagnostic_recorded = False
                    for due_critic, due_target, due_actor in update_plan:
                        state.update_step += 1
                        if hasattr(self.config, "stability_diagnostic_frequency"):
                            critic_batch = replay.sample(self.config.batch_size)
                            target_batch = replay.sample(self.config.batch_size)
                            diagnostic_due = (
                                self.config.stability_diagnostic_frequency > 0
                                and environment_step % self.config.stability_diagnostic_frequency
                                == 0
                                and due_critic
                                and due_target
                                and due_actor
                            )
                            update_metrics = algorithm.update(
                                critic_batch,
                                target_batch,
                                environment_step=environment_step,
                                diagnostic_batch=(
                                    replay.sample(self.config.batch_size)
                                    if diagnostic_due
                                    else None
                                ),
                                update_critic=due_critic,
                                update_target_critic=due_target,
                                update_actor=due_actor,
                                collect_metrics=(
                                    not self.config.compact_training_metrics
                                    or diagnostic_due
                                    or environment_step % self.config.metrics_frequency == 0
                                    or environment_step % self.config.progress_frequency == 0
                                    or environment_step % self.config.evaluation_frequency == 0
                                    or environment_step in figure_refresh_steps
                                    or environment_step == self.config.total_environment_steps
                                ),
                            )
                        else:
                            update_metrics = algorithm.update(
                                replay.sample(self.config.batch_size),
                                environment_step=environment_step,
                                update_critic=due_critic,
                                update_target_critic=due_target,
                                update_actor=due_actor,
                            )
                        if due_critic:
                            state.critic_updates += 1
                        if due_target:
                            state.target_critic_updates += 1
                        if due_actor:
                            state.actor_updates += 1
                        diagnostic_recorded = diagnostic_recorded or any(
                            name.startswith("stability_") for name in update_metrics
                        )
                        for name in tuple(state.latest):
                            if name.startswith("stability_"):
                                state.latest.pop(name)
                        state.latest.update(update_metrics)
                        if not all_finite(update_metrics):
                            status = "non_finite"
                            writer.append(self._metric_row_from_state(state, len(replay), status))
                            raise FloatingPointError("A non-finite training metric was detected")

                    should_evaluate = (
                        environment_step % self.config.evaluation_frequency == 0
                        or environment_step == self.config.total_environment_steps
                    )
                    if should_evaluate:
                        state.last_evaluation_returns = self.evaluate()
                        mean_return, std_return = summarize_returns(state.last_evaluation_returns)
                        state.latest["evaluation_return_mean"] = mean_return
                        state.latest["evaluation_return_std"] = std_return
                        if (
                            getattr(self.config, "algorithm_variant", None)
                            == "symmetric_semi_gradient_policy_entropy_v1"
                        ):
                            state.last_stochastic_evaluation_returns = evaluate_policy(
                                algorithm.actor,
                                self.config,
                                stochastic=True,
                                sampling_seed=self.config.stochastic_evaluation_seed,
                            )
                            stochastic_mean, stochastic_std = summarize_returns(
                                state.last_stochastic_evaluation_returns
                            )
                            state.latest["stochastic_evaluation_return_mean"] = stochastic_mean
                            state.latest["stochastic_evaluation_return_std"] = stochastic_std
                        if (
                            state.best_evaluation_return_mean is None
                            or mean_return > state.best_evaluation_return_mean
                        ):
                            state.best_evaluation_return_mean = mean_return
                            state.best_evaluation_step = environment_step
                            if self.config.save_checkpoint and getattr(
                                self.config, "save_best_checkpoint", False
                            ):
                                self._save_last_checkpoint(
                                    checkpoint_path.with_name("best.pt"),
                                    state,
                                    replay,
                                    state.prior_runtime_seconds
                                    + time.perf_counter()
                                    - session_start,
                                )
                        saturation = float(
                            state.latest.get("actor_action_saturation_fraction", 0.0)
                        )
                        threshold = getattr(self.config, "actor_saturation_stop_threshold", None)
                        if (
                            threshold is not None
                            and environment_step
                            >= getattr(self.config, "actor_saturation_stop_minimum_step", 0)
                            and saturation >= threshold
                        ):
                            state.actor_saturation_evaluation_streak += 1
                        else:
                            state.actor_saturation_evaluation_streak = 0
                        state.latest["actor_saturation_evaluation_streak"] = float(
                            state.actor_saturation_evaluation_streak
                        )
                        if (
                            threshold is not None
                            and state.actor_saturation_evaluation_streak
                            >= getattr(self.config, "actor_saturation_stop_patience", 1)
                        ):
                            status = "actor_saturated"
                            failure = (
                                "Actor saturation early stop: "
                                f"fraction={saturation:.3f} >= {threshold:.3f} for "
                                f"{state.actor_saturation_evaluation_streak} evaluations"
                            )

                    should_refresh_figures = environment_step in figure_refresh_steps and (
                        "q_current_mean" in state.latest or "critic_d_component" in state.latest
                    )

                    should_record = bool(state.latest) and (
                        environment_step % self.config.metrics_frequency == 0
                        or should_evaluate
                        or should_refresh_figures
                        or diagnostic_recorded
                        or environment_step == self.config.total_environment_steps
                    )
                    if should_record:
                        writer.append(
                            self._metric_row_from_state(
                                state,
                                len(replay),
                                "actor_saturated" if status == "actor_saturated" else "ok",
                            )
                        )

                    if should_refresh_figures:
                        generate_figures(metrics_path, run_directory / "figures")

                    reporter.report(environment_step, state.latest)

                    if should_record:
                        # Evaluation values belong only to the evaluation row and progress report.
                        state.latest.pop("evaluation_return_mean", None)
                        state.latest.pop("evaluation_return_std", None)
                        state.latest.pop("stochastic_evaluation_return_mean", None)
                        state.latest.pop("stochastic_evaluation_return_std", None)

                    if status == "actor_saturated":
                        break

                    if terminated or truncated:
                        observation, _ = env.reset()
                        observation = np.asarray(observation, dtype=np.float32).reshape(-1)
                        action = self._select_action(observation, environment_step)
                    else:
                        observation = next_observation
                        action = (
                            replay_next_action
                            if replay_next_action is not None
                            else self._select_action(next_observation, environment_step)
                        )

                    if (
                        self.config.save_checkpoint
                        and environment_step % self.config.checkpoint_frequency == 0
                    ):
                        self._save_last_checkpoint(
                            checkpoint_path,
                            state,
                            replay,
                            state.prior_runtime_seconds + time.perf_counter() - session_start,
                        )

            if status == "running":
                status = "complete"
        except BaseException as error:
            if status != "non_finite":
                status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
                append_metric_row(
                    metrics_path,
                    self._metric_row_from_state(state, len(replay), status),
                )
            failure = f"{type(error).__name__}: {error}"
            raise
        finally:
            env.close()
            runtime = state.prior_runtime_seconds + time.perf_counter() - session_start
            if self.config.save_checkpoint and status != "non_finite":
                self._save_last_checkpoint(checkpoint_path, state, replay, runtime)
            summary = self._summary(
                status,
                runtime,
                state.update_step,
                state.critic_updates,
                state.target_critic_updates,
                state.actor_updates,
                state.last_evaluation_returns,
                failure,
                state.environment_step,
                state.resume_count,
                state.resumed_from,
            )
            if getattr(self.config, "save_best_checkpoint", False):
                summary["best_evaluation_return_mean"] = state.best_evaluation_return_mean
                summary["best_evaluation_step"] = state.best_evaluation_step
                summary["best_checkpoint"] = (
                    "checkpoints/best.pt"
                    if (run_directory / "checkpoints" / "best.pt").is_file()
                    else None
                )
            if state.last_stochastic_evaluation_returns:
                sm, ss = summarize_returns(state.last_stochastic_evaluation_returns)
                summary["final_stochastic_evaluation_returns"] = (
                    state.last_stochastic_evaluation_returns
                )
                summary["final_stochastic_evaluation_return_mean"] = sm
                summary["final_stochastic_evaluation_return_std"] = ss
            atomic_json(run_directory / "summary.json", summary)
            if status != "complete":
                reporter.finish_line()

        figure_paths = tuple(generate_figures(metrics_path, run_directory / "figures"))
        return TrainingResult(run_directory, metrics_path, figure_paths, summary)

    def _save_last_checkpoint(
        self,
        path: Path,
        state: _RunState,
        replay: ReplayBuffer,
        runtime_seconds: float,
    ) -> None:
        _, algorithm, _ = self._require_build()
        atomic_checkpoint(
            path,
            {
                "checkpoint_version": 1,
                "config": self.config.to_dict(),
                "algorithm": algorithm.state_dict(),
                "environment_step": state.environment_step,
                "update_step": state.update_step,
                "critic_updates": state.critic_updates,
                "target_critic_updates": state.target_critic_updates,
                "actor_updates": state.actor_updates,
                "actor_saturation_evaluation_streak": state.actor_saturation_evaluation_streak,
                "latest": state.latest,
                "last_evaluation_returns": state.last_evaluation_returns,
                "last_stochastic_evaluation_returns": state.last_stochastic_evaluation_returns,
                "best_evaluation_return_mean": state.best_evaluation_return_mean,
                "best_evaluation_step": state.best_evaluation_step,
                "runtime_seconds": runtime_seconds,
                "resume_count": state.resume_count,
                "rng_state": self._capture_rng_state(),
                "action_rng_state": copy.deepcopy(self._action_rng.bit_generator.state),
                "replay_rng_state": replay.rng_state(),
                "replay_buffer_saved": False,
            },
        )

    @staticmethod
    def _capture_rng_state() -> dict[str, Any]:
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.random.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }

    @staticmethod
    def _restore_rng_state(state: dict[str, Any]) -> None:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.random.set_rng_state(state["torch_cpu"])
        if torch.cuda.is_available() and state.get("torch_cuda"):
            torch.cuda.set_rng_state_all(state["torch_cuda"])

    def _validate_resume_config(self, saved_config: dict[str, Any]) -> None:
        saved_config = dict(saved_config)
        # Checkpoints created before beta was restored are exactly beta=0 runs.
        saved_config.setdefault("target_value_coefficient", 0.0)
        # Checkpoints created before beta_c was added are exactly beta_c=0 runs.
        saved_config.setdefault("critic_value_coefficient", 0.0)
        # Checkpoints created before scheduling used a constant beta_c.
        saved_config.setdefault("critic_value_coefficient_schedule", "constant")
        # Older checkpoints did not support a positive floor or independent decay horizon.
        saved_config.setdefault("critic_value_coefficient_floor", 0.0)
        saved_config.setdefault("critic_value_decay_end_step", None)
        # Older checkpoints used a constant target-consistency coefficient.
        saved_config.setdefault("target_consistency_coefficient_schedule", "constant")
        saved_config.setdefault("target_consistency_coefficient_floor", 0.0)
        saved_config.setdefault("target_consistency_decay_end_step", None)
        saved_config.setdefault("stability_diagnostic_frequency", 0)
        # Pre-entropy baseline checkpoints remain usable with entropy disabled.
        saved_config.setdefault("critic_q_entropy_coefficient", 0.0)
        saved_config.setdefault("target_q_entropy_coefficient", 0.0)
        saved_config.setdefault("q_entropy_temperature", 1.0)
        saved_config.setdefault("q_entropy_num_actions", 16)
        saved_config.setdefault("q_entropy_seed", 4_001)
        saved_config.setdefault("q_regularizer_coefficient", 0.0)
        saved_config.setdefault("q_regularizer_schedule", "constant")
        saved_config.setdefault("q_regularizer_floor", 0.0)
        saved_config.setdefault("q_regularizer_decay_end_step", None)
        saved_config.setdefault("actor_initial_std", 0.1)
        saved_config.setdefault("actor_log_std_min", -5.0)
        saved_config.setdefault("actor_log_std_max", 2.0)
        saved_config.setdefault("actor_sampling_seed", 5_001)
        saved_config.setdefault("policy_entropy_initial_alpha", 0.1)
        saved_config.setdefault("policy_entropy_learning_rate", 1e-4)
        saved_config.setdefault("policy_entropy_target", None)
        saved_config.setdefault("stochastic_evaluation_seed", 6_001)
        saved_config.setdefault("save_best_checkpoint", False)
        saved_config.setdefault("compact_training_metrics", False)
        saved_config.setdefault("intermediate_figures", True)
        allowed_changes = {
            "checkpoint_frequency",
            "compact_training_metrics",
            "intermediate_figures",
            "device",
            "evaluation_frequency",
            "metrics_frequency",
            "stability_diagnostic_frequency",
            "output_root",
            "progress_frequency",
            "resolved_device",
            "save_checkpoint",
            "total_environment_steps",
        }
        beta_uses_total_horizon = (
            self.config.critic_value_coefficient_schedule != "constant"
            and self.config.critic_value_decay_end_step is None
        )
        lambda_uses_total_horizon = (
            self.config.target_consistency_coefficient_schedule != "constant"
            and self.config.target_consistency_decay_end_step is None
        )
        rms_uses_total_horizon = (
            self.config.q_regularizer_schedule != "constant"
            and self.config.q_regularizer_decay_end_step is None
        )
        if beta_uses_total_horizon or lambda_uses_total_horizon or rms_uses_total_horizon:
            # Without explicit decay ends, T defines a curve; changing it would jump a coefficient.
            allowed_changes.remove("total_environment_steps")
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

    @classmethod
    def _metric_row_from_state(
        cls,
        state: _RunState,
        replay_size: int,
        status: str,
    ) -> dict[str, Any]:
        return cls._metric_row(
            state.environment_step,
            state.update_step,
            state.critic_updates,
            state.target_critic_updates,
            state.actor_updates,
            replay_size,
            state.latest,
            status,
        )

    @staticmethod
    def _metric_row(
        environment_step: int,
        update_step: int,
        critic_updates: int,
        target_critic_updates: int,
        actor_updates: int,
        replay_size: int,
        latest: dict[str, Any],
        status: str,
    ) -> dict[str, Any]:
        return {
            **latest,
            "environment_step": environment_step,
            "update_step": update_step,
            "critic_updates": critic_updates,
            "target_critic_updates": target_critic_updates,
            "actor_updates": actor_updates,
            "replay_size": replay_size,
            "status": status,
        }

    def _summary(
        self,
        status: str,
        runtime_seconds: float,
        update_step: int,
        critic_updates: int,
        target_critic_updates: int,
        actor_updates: int,
        evaluation_returns: list[float],
        failure: str | None,
        environment_steps: int,
        resume_count: int,
        resumed_from: str | None,
    ) -> dict[str, Any]:
        mean, std = summarize_returns(evaluation_returns) if evaluation_returns else (None, None)
        return {
            "status": status,
            "failure": failure,
            "runtime_seconds": runtime_seconds,
            "environment_steps": environment_steps,
            "update_steps": update_step,
            "critic_updates": critic_updates,
            "target_critic_updates": target_critic_updates,
            "actor_updates": actor_updates,
            "resume_count": resume_count,
            "resumed_from": resumed_from,
            "replay_buffer_restored": False,
            "final_evaluation_returns": evaluation_returns,
            "final_evaluation_return_mean": mean,
            "final_evaluation_return_std": std,
            "software": {
                "python": sys.version,
                "platform": platform.platform(),
                "torch": torch.__version__,
                "gymnasium": gymnasium.__version__,
                "numpy": np.__version__,
            },
        }


def clone_optimizer_state(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    """Testing helper for side-effect assertions."""
    return copy.deepcopy(optimizer.state_dict())
