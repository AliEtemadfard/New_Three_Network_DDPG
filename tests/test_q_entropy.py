from __future__ import annotations

import copy
import math
from dataclasses import replace

import pytest
import torch

from three_network_ddpg.algorithm import ThreeNetworkAlgorithm
from three_network_ddpg.config import ExperimentConfig
from three_network_ddpg.q_entropy import q_action_entropy
from three_network_ddpg.replay_buffer import ReplayBatch
from three_network_ddpg.trainer import Trainer


@pytest.fixture
def entropy_algorithm(algorithm: ThreeNetworkAlgorithm) -> ThreeNetworkAlgorithm:
    algorithm.config = replace(
        algorithm.config,
        algorithm_variant="symmetric_semi_gradient_q_action_entropy_v1",
        critic_q_entropy_coefficient=0.3,
        target_q_entropy_coefficient=0.2,
        q_entropy_num_actions=4,
    )
    algorithm.config.validate()
    return algorithm


def test_uniform_entropy_is_log_k_and_is_invariant_to_q_offset() -> None:
    values = torch.tensor([[0.0, 0.0, 0.0], [-5.0, -5.0, -5.0]], requires_grad=True)
    entropy = q_action_entropy(values, 0.7)
    torch.testing.assert_close(entropy, torch.full((2,), math.log(3)))
    torch.testing.assert_close(
        torch.autograd.grad(entropy.sum(), values)[0], torch.zeros_like(values)
    )
    mixed = torch.tensor([[-2.0, 0.0, 3.0]], dtype=torch.float64)
    torch.testing.assert_close(q_action_entropy(mixed, 0.7), q_action_entropy(mixed + 1000, 0.7))


def test_entropy_axis_is_candidate_actions_within_each_state() -> None:
    values = torch.tensor([[0.0, 0.0, 0.0], [-1000.0, 0.0, 1000.0]], requires_grad=True)
    entropy = q_action_entropy(values, 1.0)
    assert entropy[0].item() == pytest.approx(math.log(3))
    assert entropy[1].item() == pytest.approx(0.0, abs=1e-6)
    torch.testing.assert_close(entropy[:1], q_action_entropy(values[:1], 1.0))
    assert torch.isfinite(torch.autograd.grad(entropy.sum(), values)[0]).all()


def test_entropy_gradient_and_loss_sign_match_analytic_equations() -> None:
    values = torch.tensor([[-2.0, 0.3, 1.1]], dtype=torch.float64, requires_grad=True)
    temperature = 0.8
    entropy = q_action_entropy(values, temperature)
    probabilities = torch.softmax(values.detach() / temperature, dim=-1)
    expected = -probabilities * (probabilities.log() + entropy.detach()[:, None]) / temperature
    gradient = torch.autograd.grad(entropy.sum(), values)[0]
    torch.testing.assert_close(gradient, expected)
    # Descending -beta H ascends H.
    updated = values.detach() + 0.1 * 0.3 * gradient
    assert q_action_entropy(updated, temperature).item() > entropy.item()
    assert torch.autograd.gradcheck(lambda q: q_action_entropy(q, temperature), (values,))


def test_temperature_controls_flatness_and_large_logits_remain_finite() -> None:
    values = torch.tensor([[-10000.0, 0.0, 10000.0]], requires_grad=True)
    low = q_action_entropy(values, 0.001)
    high = q_action_entropy(values, 10000.0)
    assert low.item() < high.item() <= math.log(3)
    assert torch.isfinite(torch.autograd.grad(low.sum(), values)[0]).all()


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("inf"), float("nan")])
def test_entropy_rejects_invalid_temperature(temperature: float) -> None:
    with pytest.raises(ValueError, match="temperature"):
        q_action_entropy(torch.zeros(2, 3), temperature)


@pytest.mark.parametrize("shape", [(3,), (2, 1), (0, 3), (2, 3, 4)])
def test_entropy_rejects_invalid_candidate_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="shape"):
        q_action_entropy(torch.zeros(shape), 1.0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("critic_q_entropy_coefficient", -0.1),
        ("critic_q_entropy_coefficient", float("nan")),
        ("target_q_entropy_coefficient", float("inf")),
        ("q_entropy_temperature", 0.0),
        ("q_entropy_temperature", float("nan")),
        ("q_entropy_num_actions", 1),
        ("q_entropy_num_actions", 2.5),
        ("q_entropy_num_actions", True),
        ("q_entropy_seed", -1),
        ("q_entropy_seed", 2**63),
        ("q_entropy_seed", 1.5),
    ],
)
def test_config_rejects_invalid_entropy_settings(field: str, value: object) -> None:
    config = replace(
        ExperimentConfig(),
        algorithm_variant="symmetric_semi_gradient_q_action_entropy_v1",
        **{field: value},
    )
    with pytest.raises(ValueError, match=field):
        config.validate()


def test_nonzero_entropy_requires_distinct_variant() -> None:
    with pytest.raises(ValueError, match="algorithm_variant"):
        replace(ExperimentConfig(), critic_q_entropy_coefficient=0.01).validate()


def test_candidates_are_bounded_per_state_and_use_only_private_rng(
    entropy_algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch
) -> None:
    algorithm = entropy_algorithm
    global_state = torch.random.get_rng_state().clone()
    actions = algorithm._sample_q_entropy_actions(batch.observations)
    assert actions.shape == (4, 4, 1)
    assert ((actions >= -1.0) & (actions <= 1.0)).all()
    assert not torch.equal(actions[0], actions[1])
    assert not actions.requires_grad
    assert torch.equal(global_state, torch.random.get_rng_state())


def test_entropy_term_only_differentiates_its_own_q_network(
    entropy_algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch
) -> None:
    algorithm = entropy_algorithm
    entropy, term = algorithm._q_entropy_term(algorithm.critic, batch.observations, 0.3)
    torch.testing.assert_close(term, -0.3 * entropy)
    own = tuple(algorithm.critic.parameters())
    others = tuple(algorithm.actor.parameters()) + tuple(algorithm.target_critic.parameters())
    gradients = torch.autograd.grad(term, own + others, allow_unused=True)
    assert any(g is not None and torch.count_nonzero(g) for g in gradients[: len(own)])
    assert all(g is None for g in gradients[len(own) :])


def test_disabled_entropy_does_no_extra_sampling_or_forward_passes(
    algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch, monkeypatch
) -> None:
    def forbidden(*_args):
        raise AssertionError("Disabled entropy sampled candidate actions")

    monkeypatch.setattr(algorithm, "_sample_q_entropy_actions", forbidden)
    rng_before = algorithm._q_entropy_rng.get_state().clone()
    metrics = algorithm.update(batch, batch, diagnostic_batch=batch)
    assert metrics["critic_loss"] == metrics["critic_bellman_component"]
    assert metrics["target_critic_loss"] == metrics["target_bellman_component"]
    assert metrics["critic_q_entropy_component"] == 0.0
    assert "critic_q_entropy" not in metrics
    assert torch.equal(rng_before, algorithm._q_entropy_rng.get_state())


def test_loss_decomposition_and_actor_update_are_preserved(
    entropy_algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch
) -> None:
    algorithm = entropy_algorithm
    baseline = copy.deepcopy(algorithm)
    baseline.config = replace(
        baseline.config, critic_q_entropy_coefficient=0.0, target_q_entropy_coefficient=0.0
    )
    metrics = algorithm.update(batch, batch)
    baseline_metrics = baseline.update(batch, batch)
    for prefix, loss in (("critic", "critic_loss"), ("target", "target_critic_loss")):
        assert metrics[loss] == pytest.approx(
            metrics[f"{prefix}_bellman_component"] + metrics[f"{prefix}_q_entropy_component"]
        )
        assert 0.0 <= metrics[f"{prefix}_q_entropy_normalized"] <= 1.0 + 1e-6
    assert metrics["actor_loss"] == baseline_metrics["actor_loss"]
    for actual, expected in zip(
        algorithm.actor.parameters(), baseline.actor.parameters(), strict=True
    ):
        assert torch.equal(actual, expected)


def test_diagnostic_uses_same_candidates_before_and_after_update(
    entropy_algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch, monkeypatch
) -> None:
    algorithm = entropy_algorithm
    before = copy.deepcopy(algorithm)
    sampled: list[torch.Tensor] = []
    original = algorithm._sample_q_entropy_actions

    def capture(observations: torch.Tensor) -> torch.Tensor:
        actions = original(observations)
        sampled.append(actions.clone())
        return actions

    monkeypatch.setattr(algorithm, "_sample_q_entropy_actions", capture)
    metrics = algorithm.update(batch, batch, diagnostic_batch=batch)
    # Critic training, Target training, and one shared validation candidate set.
    assert len(sampled) == 3
    with torch.no_grad():
        expected_before = before._diagnostic_objective(batch, sampled[-1])[0].item()
        expected_after = algorithm._diagnostic_objective(batch, sampled[-1])[0].item()
    assert metrics["stability_objective_before"] == expected_before
    assert metrics["stability_objective_after"] == expected_after
    assert metrics["stability_actual_delta"] == pytest.approx(expected_after - expected_before)
    for suffix in ("before", "after"):
        assert metrics[f"stability_objective_{suffix}"] == pytest.approx(
            metrics[f"stability_bellman_objective_{suffix}"]
            + metrics[f"stability_q_entropy_component_{suffix}"]
        )


def test_checkpoint_restores_candidate_rng_and_subsequent_updates(
    entropy_algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch
) -> None:
    algorithm = entropy_algorithm
    algorithm.update(batch, batch)
    saved = copy.deepcopy(algorithm.state_dict())
    restored = copy.deepcopy(algorithm)
    restored._sample_q_entropy_actions(batch.observations)
    restored.load_state_dict(saved)
    first = algorithm.update(batch, batch, diagnostic_batch=batch)
    second = restored.update(batch, batch, diagnostic_batch=batch)
    assert first == second
    assert torch.equal(algorithm._q_entropy_rng.get_state(), restored._q_entropy_rng.get_state())


def test_baseline_config_and_checkpoint_load_with_entropy_disabled(
    algorithm: ThreeNetworkAlgorithm,
) -> None:
    saved = copy.deepcopy(algorithm.state_dict())
    saved.pop("q_entropy_rng_state")
    algorithm.load_state_dict(saved)
    old_config = algorithm.config.to_dict()
    for name in tuple(old_config):
        if name.startswith("q_entropy_") or name.endswith("_q_entropy_coefficient"):
            old_config.pop(name)
    Trainer(algorithm.config)._validate_resume_config(old_config)


def test_entropy_checkpoint_requires_candidate_rng_and_rejects_setting_changes(
    entropy_algorithm: ThreeNetworkAlgorithm,
) -> None:
    algorithm = entropy_algorithm
    saved = copy.deepcopy(algorithm.state_dict())
    saved.pop("q_entropy_rng_state")
    with pytest.raises(ValueError, match="q_entropy_rng_state"):
        algorithm.load_state_dict(saved)
    changed = replace(algorithm.config, q_entropy_temperature=2.0)
    with pytest.raises(ValueError, match="q_entropy_temperature"):
        Trainer(changed)._validate_resume_config(algorithm.config.to_dict())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_update_and_checkpoint_map_location_restore_private_cpu_rng(
    entropy_algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch, tmp_path
) -> None:
    algorithm = entropy_algorithm
    for network in (algorithm.actor, algorithm.critic, algorithm.target_critic):
        network.to("cuda")
    cuda_batch = ReplayBatch(
        *(getattr(batch, field).to("cuda") for field in batch.__dataclass_fields__)
    )
    metrics = algorithm.update(cuda_batch, cuda_batch, diagnostic_batch=cuda_batch)
    assert all(math.isfinite(value) for value in metrics.values())
    path = tmp_path / "entropy_cuda.pt"
    torch.save(algorithm.state_dict(), path)
    state = torch.load(path, map_location="cuda", weights_only=False)
    expected = algorithm._sample_q_entropy_actions(cuda_batch.observations)
    algorithm.load_state_dict(state)
    actual = algorithm._sample_q_entropy_actions(cuda_batch.observations)
    assert torch.equal(actual, expected)
