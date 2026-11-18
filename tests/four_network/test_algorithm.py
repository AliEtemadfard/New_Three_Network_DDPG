from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch

from four_network_actor_critic import Trainer
from four_network_actor_critic.algorithm import FourNetworkAlgorithm, minimum_q

from .conftest import assert_nested_equal

NAMES = ("critic", "target_critic", "actor", "target_actor")


def params(algorithm):
    return [tuple(getattr(algorithm, n).parameters()) for n in NAMES]


def test_targets_losses_and_current_state_actor_inputs(four_trainer, four_batches, monkeypatch):
    a = four_trainer.algorithm
    bc, bt = four_batches
    monkeypatch.setattr(a, "_noise", lambda obs, *args: torch.zeros((len(obs), 1)))
    with torch.no_grad():
        yc = bc.rewards.flatten() + a.config.gamma * bc.bootstrap_mask.flatten() * (
            a.target_critic(bc.next_observations, a.actor(bc.next_observations)).flatten()
        )
        yt = bt.rewards.flatten() + a.config.gamma * bt.bootstrap_mask.flatten() * (
            a.critic(bt.next_observations, a.target_actor(bt.next_observations)).flatten()
        )
        lc = 0.5 * (a.critic(bc.observations, bc.actions).flatten() - yc).square().mean()
        lt = 0.5 * (a.target_critic(bt.observations, bt.actions).flatten() - yt).square().mean()
        ac, at = a.actor(bc.observations), a.target_actor(bt.observations)
        la = -torch.minimum(
            a.critic(bc.observations, ac), a.target_critic(bc.observations, ac)
        ).mean()
        lta = -torch.minimum(
            a.critic(bt.observations, at), a.target_critic(bt.observations, at)
        ).mean()
    losses = a.compute_losses(bc, bt)
    for actual, expected in zip(
        (losses.critic, losses.target_critic, losses.actor, losses.target_actor),
        (lc, lt, la, lta),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(losses.critic_target, yc)
    torch.testing.assert_close(losses.target_critic_target, yt)
    assert not losses.critic_target.requires_grad
    assert not losses.target_critic_target.requires_grad
    # A true terminal has no bootstrap; a time-limit truncation does.
    assert yc[1] == bc.rewards.flatten()[1]
    assert yc[2] != bc.rewards.flatten()[2]
    torch.testing.assert_close(losses.actor_actions, ac)
    torch.testing.assert_close(losses.target_actor_actions, at)


def test_each_loss_has_only_its_own_parameter_gradient(four_trainer, four_batches):
    a = four_trainer.algorithm
    groups = params(a)
    all_params = sum(groups, ())
    losses = a.compute_losses(*four_batches)
    for owner, loss in enumerate(
        (losses.critic, losses.target_critic, losses.actor, losses.target_actor)
    ):
        grads = torch.autograd.grad(loss, all_params, allow_unused=True, retain_graph=True)
        offset = 0
        for i, group in enumerate(groups):
            chunk = grads[offset : offset + len(group)]
            if i == owner:
                assert all(g is not None and torch.isfinite(g).all() for g in chunk)
                assert sum(float(g.abs().sum()) for g in chunk) > 0
            else:
                assert all(g is None for g in chunk)
            offset += len(group)
    for loss, actor in ((losses.actor, a.actor), (losses.target_actor, a.target_actor)):
        mean_grad = torch.autograd.grad(loss, actor.network[-1].weight, retain_graph=True)[0]
        std_grad = torch.autograd.grad(loss, actor.log_std_head.weight, retain_graph=True)[0]
        assert mean_grad.abs().sum() > 0
        assert std_grad.abs().sum() > 0


@pytest.mark.parametrize(
    "policy,affected", [("actor", "critic_target"), ("target_actor", "target_critic_target")]
)
def test_bootstrap_uses_the_assigned_actor_only(
    four_trainer,
    four_batches,
    monkeypatch,
    policy,
    affected,
):
    a = four_trainer.algorithm
    monkeypatch.setattr(a, "_noise", lambda obs, *args: torch.zeros((len(obs), 1)))
    before = a.compute_losses(*four_batches)
    with torch.no_grad():
        getattr(a, policy).network[-1].bias.add_(2)
    after = a.compute_losses(*four_batches)
    other = "target_critic_target" if affected == "critic_target" else "critic_target"
    assert not torch.equal(getattr(before, affected), getattr(after, affected))
    torch.testing.assert_close(getattr(before, other), getattr(after, other), rtol=0, atol=0)


def test_actual_optimizer_gradients_and_all_directions_before_first_step(
    four_trainer,
    four_batches,
    monkeypatch,
):
    a = four_trainer.algorithm
    snapshot = a.state_dict()
    groups = params(a)
    losses = a.compute_losses(*four_batches)
    expected = [
        torch.autograd.grad(loss, group)
        for loss, group in zip(
            (losses.critic, losses.target_critic, losses.actor, losses.target_actor),
            groups,
            strict=True,
        )
    ]
    a.load_state_dict(snapshot)
    events = []
    original_grad = torch.autograd.grad

    def grad(*args, **kwargs):
        events.append("grad")
        return original_grad(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", grad)
    for index, name in enumerate(NAMES):
        optimizer = getattr(a, f"{name}_optimizer")
        original_step = optimizer.step

        def step(index=index, name=name, original_step=original_step):
            assert events[:4] == ["grad"] * 4
            assert all(p.grad is not None for group in groups for p in group)
            for p, wanted in zip(groups[index], expected[index], strict=True):
                torch.testing.assert_close(p.grad, wanted, rtol=0, atol=0)
            events.append(name)
            return original_step()

        monkeypatch.setattr(optimizer, "step", step)
    a.update(*four_batches)
    assert events == ["grad"] * 4 + list(NAMES)


@pytest.mark.parametrize("owner", NAMES)
def test_individual_adam_steps_change_only_the_selected_network(four_trainer, four_batches, owner):
    a = four_trainer.algorithm
    before = a.state_dict()
    a.update(*four_batches, **{f"update_{n}": n == owner for n in NAMES})
    after = a.state_dict()
    for name in NAMES:
        if name == owner:
            assert any(
                not torch.equal(v, after["networks"][name][key])
                for key, v in before["networks"][name].items()
            )
            assert getattr(a, f"{name}_optimizer").state
        else:
            assert_nested_equal(before["networks"][name], after["networks"][name])
            assert_nested_equal(before["optimizers"][name], after["optimizers"][name])


def test_full_compact_and_diagnostics_have_identical_updates(four_config, four_batches):
    a, b = Trainer(four_config).build().algorithm, Trainer(four_config).build().algorithm
    for i in range(5):
        diagnostic = four_batches[0] if i % 2 == 0 else None
        a.update(*four_batches, collect_metrics=True, diagnostic_batch=diagnostic)
        b.update(*four_batches, collect_metrics=False, diagnostic_batch=diagnostic)
    assert_nested_equal(a.state_dict(), b.state_dict())


def test_diagnostic_does_not_consume_training_or_collection_rng(four_trainer, four_batches):
    a = four_trainer.algorithm
    state = a.state_dict()
    a.update(*four_batches, diagnostic_batch=four_batches[0])
    with_diagnostic = a.state_dict()
    a.load_state_dict(state)
    a.update(*four_batches)
    plain = a.state_dict()
    for key in ("networks", "optimizers"):
        assert_nested_equal(with_diagnostic[key], plain[key])
    for name in a._rngs:
        if not name.endswith("diagnostic"):
            assert_nested_equal(with_diagnostic["policy_rngs"][name], plain["policy_rngs"][name])


def test_evaluation_of_both_policies_has_no_training_side_effect(four_trainer):
    before = four_trainer.algorithm.state_dict()
    first = four_trainer.evaluate()
    target = four_trainer.evaluate(target_actor=True)
    assert first == four_trainer.evaluate()
    assert target == four_trainer.evaluate(target_actor=True)
    assert_nested_equal(before, four_trainer.algorithm.state_dict())


def test_checkpoint_roundtrip_reproduces_next_update(four_config, four_batches, tmp_path):
    a = Trainer(four_config).build().algorithm
    a.update(*four_batches)
    path = tmp_path / "four.pt"
    torch.save(a.state_dict(), path)
    b = Trainer(four_config).build().algorithm
    b.load_state_dict(torch.load(path, weights_only=True))
    a.update(*four_batches, diagnostic_batch=four_batches[0])
    b.update(*four_batches, diagnostic_batch=four_batches[0])
    assert_nested_equal(a.state_dict(), b.state_dict())


def test_nonfinite_direction_prevents_all_four_steps(four_trainer, four_batches):
    a = four_trainer.algorithm
    state = a.state_dict()
    bc, bt = four_batches
    bad = replace(bc, rewards=torch.full_like(bc.rewards, float("nan")))
    with pytest.raises(FloatingPointError, match="no optimizer"):
        a.update(bad, bt)
    for key in ("networks", "optimizers"):
        assert_nested_equal(state[key], a.state_dict()[key])


def test_network_parameter_sharing_is_rejected(four_trainer):
    a = four_trainer.algorithm
    with pytest.raises(ValueError, match="independent"):
        FourNetworkAlgorithm(a.actor, a.critic, a.target_critic, a.actor, a.config)


def test_minimum_q_preserves_reference_equal_value_subgradient():
    qc, qt = torch.tensor([2.0], requires_grad=True), torch.tensor([2.0], requires_grad=True)
    assert minimum_q(qc, qt).item() == 2
    left, right = torch.autograd.grad(minimum_q(qc, qt).sum(), (qc, qt))
    assert left.item() == right.item() == 0.5


def test_checkpoint_identity_is_enforced(four_trainer):
    state = copy.deepcopy(four_trainer.algorithm.state_dict())
    state["algorithm_variant"] = "symmetric_semi_gradient_stochastic_actor_v1"
    with pytest.raises(ValueError, match="Incompatible"):
        four_trainer.algorithm.load_state_dict(state)


def test_gradient_clipping_applies_to_all_four_networks(four_config, four_batches):
    algorithm = Trainer(replace(four_config, gradient_clipping=1e-4)).build().algorithm
    metrics = algorithm.update(*four_batches)
    assert all(metrics[f"{name}_gradient_norm"] <= 1.001e-4 for name in NAMES)
