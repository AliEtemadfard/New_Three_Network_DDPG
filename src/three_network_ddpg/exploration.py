"""Exploration policies that do not alter training objectives or replay tuples."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch

from .networks import Actor


class AdaptiveParameterNoise:
    """Episode-coherent actor perturbations with action-space scale adaptation."""

    def __init__(
        self,
        actor: Actor,
        settings: dict[str, Any],
        *,
        seed: int,
    ) -> None:
        self.actor = actor
        self.reference_actor = copy.deepcopy(actor).eval()
        self.behavior_actor = copy.deepcopy(actor).eval()
        for module in (self.reference_actor, self.behavior_actor):
            for parameter in module.parameters():
                parameter.requires_grad_(False)

        self.desired_action_std_fraction = float(settings.get("desired_action_std_fraction", 0.1))
        self.adaptation_coefficient = float(settings.get("adaptation_coefficient", 1.01))
        self.minimum_std = float(settings.get("minimum_std", 1e-5))
        self.maximum_std = float(settings.get("maximum_std", 0.5))
        self.observation_sample_size = int(settings.get("observation_sample_size", 256))
        self.parameter_std = float(settings.get("initial_std", 0.01))
        self.resample_attempts = int(settings.get("resample_attempts", 1))
        self.minimum_action_distance_fraction = settings.get("minimum_action_distance_fraction")
        self.maximum_action_distance_fraction = settings.get("maximum_action_distance_fraction")
        if self.minimum_action_distance_fraction is not None:
            self.minimum_action_distance_fraction = float(self.minimum_action_distance_fraction)
        if self.maximum_action_distance_fraction is not None:
            self.maximum_action_distance_fraction = float(self.maximum_action_distance_fraction)

        self._rng = np.random.default_rng(seed)
        self._active = False
        self._episode_observations: list[np.ndarray] = []
        self._episode_observations_seen = 0
        self._calibration_observations: list[np.ndarray] = []
        self._calibration_observations_seen = 0
        self.last_action_distance: float | None = None
        self.last_calibration_action_distance: float | None = None
        self.last_resample_attempts = 0

    @property
    def active(self) -> bool:
        return self._active

    def _perturb_behavior_actor(self, state: dict[str, torch.Tensor]) -> None:
        self.behavior_actor.load_state_dict(state)
        with torch.no_grad():
            for parameter in self.behavior_actor.parameters():
                noise = self._rng.normal(
                    0.0,
                    self.parameter_std,
                    size=tuple(parameter.shape),
                ).astype(np.float32)
                parameter.add_(
                    torch.as_tensor(noise, device=parameter.device, dtype=parameter.dtype)
                )

    def _action_distance(self, observations: list[np.ndarray]) -> float:
        device = next(self.behavior_actor.parameters()).device
        tensor = torch.as_tensor(np.stack(observations), device=device)
        with torch.inference_mode():
            reference_actions = self.reference_actor(tensor)
            behavior_actions = self.behavior_actor(tensor)
            scale = self.reference_actor.action_scale.abs().clamp_min(
                torch.finfo(reference_actions.dtype).eps
            )
            normalized_difference = (reference_actions - behavior_actions) / scale
            distance = torch.sqrt(torch.mean(normalized_difference.square()))
        return float(distance.cpu())

    def _bounded_resampling_enabled(self) -> bool:
        return (
            self.resample_attempts > 1
            and self.minimum_action_distance_fraction is not None
            and self.maximum_action_distance_fraction is not None
        )

    def _begin_episode(self, first_observation: np.ndarray) -> None:
        state = self.actor.state_dict()
        self.reference_actor.load_state_dict(state)
        calibration = [*self._calibration_observations, first_observation.copy()]
        best_state: dict[str, torch.Tensor] | None = None
        best_distance: float | None = None
        best_error = float("inf")
        attempts = self.resample_attempts if self._bounded_resampling_enabled() else 1
        for attempt in range(1, attempts + 1):
            self._perturb_behavior_actor(state)
            distance = self._action_distance(calibration)
            error = abs(distance - self.desired_action_std_fraction)
            if error < best_error:
                best_error = error
                best_distance = distance
                best_state = {
                    name: value.detach().clone()
                    for name, value in self.behavior_actor.state_dict().items()
                }
            self.last_resample_attempts = attempt
            if not self._bounded_resampling_enabled() or (
                self.minimum_action_distance_fraction
                <= distance
                <= self.maximum_action_distance_fraction
            ):
                break
        else:
            assert best_state is not None
            self.behavior_actor.load_state_dict(best_state)
            distance = best_distance
        self.last_calibration_action_distance = distance
        self._episode_observations.clear()
        self._episode_observations_seen = 0
        self._active = True

    def _remember_calibration_observation(self, observation: np.ndarray) -> None:
        item = np.asarray(observation, dtype=np.float32).reshape(-1).copy()
        self._calibration_observations_seen += 1
        if len(self._calibration_observations) < self.observation_sample_size:
            self._calibration_observations.append(item)
            return
        replacement = int(self._rng.integers(0, self._calibration_observations_seen))
        if replacement < self.observation_sample_size:
            self._calibration_observations[replacement] = item

    def observe(self, observation: np.ndarray) -> None:
        """Collect calibration states before parameter noise becomes active."""
        if not self._active:
            self._remember_calibration_observation(observation)

    def _remember_observation(self, observation: np.ndarray) -> None:
        item = np.asarray(observation, dtype=np.float32).reshape(-1).copy()
        self._episode_observations_seen += 1
        if len(self._episode_observations) < self.observation_sample_size:
            self._episode_observations.append(item)
            return
        replacement = int(self._rng.integers(0, self._episode_observations_seen))
        if replacement < self.observation_sample_size:
            self._episode_observations[replacement] = item

    def select_action(self, observation: np.ndarray) -> np.ndarray:
        """Return one bounded action from the fixed perturbed actor for this episode."""
        if not self._active:
            first_observation = np.asarray(observation, dtype=np.float32).reshape(-1)
            self._begin_episode(first_observation)
        self._remember_observation(observation)
        device = next(self.behavior_actor.parameters()).device
        with torch.inference_mode():
            tensor = torch.as_tensor(
                np.asarray(observation, dtype=np.float32).reshape(1, -1),
                device=device,
            )
            action = self.behavior_actor(tensor).squeeze(0).cpu().numpy()
        return action.astype(np.float32, copy=False)

    def end_episode(self) -> None:
        """Measure the perturbation in action space, adapt its scale, and reset."""
        if self._active and self._episode_observations:
            self.last_action_distance = self._action_distance(self._episode_observations)
            if self.last_action_distance < self.desired_action_std_fraction:
                self.parameter_std *= self.adaptation_coefficient
            else:
                self.parameter_std /= self.adaptation_coefficient
            self.parameter_std = float(
                np.clip(self.parameter_std, self.minimum_std, self.maximum_std)
            )
            self._calibration_observations = [
                observation.copy() for observation in self._episode_observations
            ]
            self._calibration_observations_seen = len(self._calibration_observations)
        self._active = False
        self._episode_observations.clear()
        self._episode_observations_seen = 0

    def metrics(self) -> dict[str, float]:
        result = {
            "exploration_parameter_noise_std": self.parameter_std,
            "exploration_action_distance_target": self.desired_action_std_fraction,
        }
        if self.last_action_distance is not None:
            result["exploration_action_distance"] = self.last_action_distance
        if self.last_calibration_action_distance is not None:
            result["exploration_calibration_action_distance"] = (
                self.last_calibration_action_distance
            )
            result["exploration_resample_attempts"] = float(self.last_resample_attempts)
        return result

    def state_dict(self) -> dict[str, Any]:
        """Persist adaptive state; the per-episode actor is intentionally disposable."""
        return {
            "parameter_std": self.parameter_std,
            "last_action_distance": self.last_action_distance,
            "last_calibration_action_distance": self.last_calibration_action_distance,
            "last_resample_attempts": self.last_resample_attempts,
            "calibration_observations": [
                observation.copy() for observation in self._calibration_observations
            ],
            "calibration_observations_seen": self._calibration_observations_seen,
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.parameter_std = float(
            np.clip(float(state["parameter_std"]), self.minimum_std, self.maximum_std)
        )
        last_distance = state.get("last_action_distance")
        self.last_action_distance = None if last_distance is None else float(last_distance)
        last_calibration_distance = state.get("last_calibration_action_distance")
        self.last_calibration_action_distance = (
            None if last_calibration_distance is None else float(last_calibration_distance)
        )
        self.last_resample_attempts = int(state.get("last_resample_attempts", 0))
        self._calibration_observations = [
            np.asarray(observation, dtype=np.float32).reshape(-1).copy()
            for observation in state.get("calibration_observations", [])
        ]
        self._calibration_observations_seen = int(
            state.get(
                "calibration_observations_seen",
                len(self._calibration_observations),
            )
        )
        self._rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        self._active = False
        self._episode_observations.clear()
        self._episode_observations_seen = 0
