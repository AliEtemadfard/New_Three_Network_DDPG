from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from four_network_actor_critic import ExperimentConfig, Trainer
from four_network_actor_critic.value_memory_replay import ValueMemoryReplayBuffer
from three_network_ddpg.networks import Actor, Critic

NAMES = ("critic", "target_critic", "actor", "target_actor")


def equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, tuple | list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            equal(x, y)
    else:
        assert a == b


@pytest.fixture
def memory_config(four_config):
    return replace(
        four_config,
        algorithm_variant="four_network_value_memory_ddpg_v1",
        q_objective="own_policy_replay_value_memory_v1",
        actor_objective="deterministic_own_q_logit_regularized_v1",
        actor_disagreement_penalty=0.0,
        collection_policy="step_mixture_50_50",
        actor_learning_starts=2,
        actor_update_frequency=2,
        target_actor_update_frequency=2,
        replay_capacity=64,
        batch_size=2,
        warmup_steps=8,
        total_environment_steps=24,
    )


def fill(trainer, batches):
    for buffer, b, source in zip(
        (trainer.replay_buffer, trainer.target_replay_buffer),
        batches,
        ("actor", "target_actor"),
        strict=True,
    ):
        for i in range(len(b.observations)):
            buffer.add(
                b.observations[i].cpu(),
                b.actions[i].cpu(),
                b.rewards[i].item(),
                b.next_observations[i].cpu(),
                bool(b.terminated[i]),
                bool(b.truncated[i]),
                source=source,
                reference_value=2.0 + i,
            )
    return trainer


def samples(trainer, count=4):
    return trainer.replay_buffer.sample(count), trainer.target_replay_buffer.sample(count)


@pytest.fixture
def trained(memory_config, four_batches):
    return fill(Trainer(memory_config).build(), four_batches)


def test_exactly_four_independent_networks_no_hidden_targets(trained):
    a = trained.algorithm
    modules = {name: value for name, value in vars(a).items() if isinstance(value, torch.nn.Module)}
    assert set(modules) == set(NAMES)
    assert not hasattr(a, "soft_targets") and not hasattr(a, "log_alphas")
    for pn in ("actor", "target_actor"):
        assert type(getattr(a, pn)) is Actor
    for qn in ("critic", "target_critic"):
        assert type(getattr(a, qn)) is Critic
    storage = [{p.data_ptr() for p in module.parameters()} for module in modules.values()]
    for i, group in enumerate(storage):
        assert all(not group & other for other in storage[:i])
    assert set(a.state_dict()["networks"]) == set(NAMES)


def test_exact_losses_ownership_and_masks(trained, four_batches):
    for _ in range(3):
        fill(trained, four_batches)
    a = trained.algorithm
    bc, bt = samples(trained, 16)
    losses = a.compute_losses(bc, bt)
    for pn, qn, b, y in (
        ("actor", "critic", bc, losses.critic_target),
        ("target_actor", "target_critic", bt, losses.target_critic_target),
    ):
        policy, q = getattr(a, pn), getattr(a, qn)
        expected_y = (
            b.rewards.flatten() + a.config.gamma * b.bootstrap_mask.flatten() * b.reference_values
        )
        torch.testing.assert_close(y, expected_y)
        assert y.grad_fn is None and not y.requires_grad
        logits = policy.network(b.observations)
        expected_actor = (
            -q(b.observations, policy(b.observations)).mean()
            + a.config.actor_logit_penalty * logits.square().mean()
        )
        torch.testing.assert_close(getattr(losses, pn), expected_actor)
        torch.testing.assert_close(
            getattr(losses, qn), 0.5 * (q(b.observations, b.actions).flatten() - y).square().mean()
        )
        assert torch.all(
            y[b.terminated.flatten().bool()] == b.rewards.flatten()[b.terminated.flatten().bool()]
        )
        assert torch.all(
            y[b.truncated.flatten().bool()] != b.rewards.flatten()[b.truncated.flatten().bool()]
        )
    for name in NAMES:
        for other in NAMES:
            grads = torch.autograd.grad(
                getattr(losses, name),
                tuple(getattr(a, other).parameters()),
                allow_unused=True,
                retain_graph=True,
            )
            if name == other:
                assert all(g is not None and torch.isfinite(g).all() for g in grads)
                assert sum(float(g.abs().sum()) for g in grads) > 0
            else:
                assert all(g is None for g in grads)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_actual_optimizer_gradients_independent_reference(
    memory_config, four_batches, monkeypatch, device
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    trainer = fill(Trainer(replace(memory_config, device=device)).build(), four_batches)
    a = trainer.algorithm
    batches = samples(trainer)
    expected = {}
    for pn, qn, b in zip(
        ("actor", "target_actor"), ("critic", "target_critic"), batches, strict=True
    ):
        policy, q = copy.deepcopy(getattr(a, pn)), copy.deepcopy(getattr(a, qn))
        y = (
            b.rewards.flatten() + a.config.gamma * b.bootstrap_mask.flatten() * b.reference_values
        ).detach()
        lq = 0.5 * (q(b.observations, b.actions).flatten() - y).square().mean()
        expected[qn] = torch.autograd.grad(lq, tuple(q.parameters()))
        q.requires_grad_(False)
        logits = policy.network(b.observations)
        action = logits.tanh() * policy.action_scale + policy.action_bias
        lp = (
            -q(b.observations, action).mean()
            + a.config.actor_logit_penalty * logits.square().mean()
        )
        expected[pn] = torch.autograd.grad(lp, tuple(policy.parameters()))
    before = a.state_dict()
    for name in NAMES:

        def check(n=name):
            equal(before, a.state_dict())
            for p, grad in zip(getattr(a, n).parameters(), expected[n], strict=True):
                torch.testing.assert_close(p.grad, grad)

        monkeypatch.setattr(getattr(a, name + "_optimizer"), "step", check)
    a.update(*batches)


def test_memory_uses_old_label_then_commits_pre_step_own_value(trained, four_batches):
    for _ in range(3):
        fill(trained, four_batches)
    a = trained.algorithm
    batches = samples(trained, 16)
    proposals = [
        a.memory_proposal(b, pn, qn)
        for b, pn, qn in zip(
            batches, ("actor", "target_actor"), ("critic", "target_critic"), strict=True
        )
    ]
    ys = [a.compute_losses(*batches).critic_target, a.compute_losses(*batches).target_critic_target]
    a.update(*batches)
    for b, (proposal, _live, mix), y in zip(batches, proposals, ys, strict=True):
        ids, first = np.unique(b.indices, return_index=True)
        assert len(ids) < len(b.indices)
        np.testing.assert_allclose(
            b.owner.reference_values[ids], proposal.cpu().numpy()[first], rtol=0, atol=0
        )
        expected_mix = min(
            -np.expm1(-1 / a.config.value_memory_time_constant), a.config.value_memory_max_mix
        )
        torch.testing.assert_close(mix, torch.full_like(mix, expected_mix))
        torch.testing.assert_close(
            y,
            b.rewards.flatten() + a.config.gamma * b.bootstrap_mask.flatten() * b.reference_values,
        )
        with pytest.raises(ValueError, match="stale"):
            b.validate_memory()


def test_reference_age_cap_and_each_own_policy(trained):
    a = trained.algorithm
    bc, bt = samples(trained)
    a.update_round = 10000
    original = [
        a.memory_proposal(b, p, q)[1]
        for b, p, q in zip(
            (bc, bt), ("actor", "target_actor"), ("critic", "target_critic"), strict=True
        )
    ]
    with torch.no_grad():
        a.target_actor.network[-1].bias.add_(2)
    torch.testing.assert_close(a.memory_proposal(bc, "actor", "critic")[1], original[0])
    assert not torch.equal(a.memory_proposal(bt, "target_actor", "target_critic")[1], original[1])
    assert torch.all(a.memory_proposal(bc, "actor", "critic")[2] == a.config.value_memory_max_mix)


def test_memory_ring_overwrite_and_persistence(trained):
    replay = trained.replay_buffer
    b = replay.sample(4)
    for _ in range(replay.capacity):
        replay.add([0, 0, 0], [0], 1, [0, 0, 0], False, True, reference_value=7, update_round=4)
    with pytest.raises(ValueError, match="overwritten"):
        b.validate_memory()
    assert np.all(replay.reference_values == 7) and np.all(replay.reference_steps == 4)
    restored = ValueMemoryReplayBuffer(replay.capacity, 3, 1, torch.device("cpu"), 19, True)
    restored.load_state_dict(replay.state_dict())
    equal(replay.state_dict(), restored.state_dict())
    equal(replay.sample(4).indices, restored.sample(4).indices)
    bad = copy.deepcopy(replay.state_dict())
    bad.pop("value_memory")
    with pytest.raises(ValueError, match="lacks value-memory"):
        restored.load_state_dict(bad)


@pytest.mark.parametrize("owner", NAMES)
def test_only_selected_network_and_corresponding_memory_change(trained, owner):
    a = trained.algorithm
    batches = samples(trained)
    before = a.state_dict()
    memories = [b.owner.state_dict()["value_memory"] for b in batches]
    a.update(*batches, **{"update_" + n: n == owner for n in NAMES})
    for n in NAMES:
        if n != owner:
            equal(before["networks"][n], a.state_dict()["networks"][n])
        else:
            assert any(
                not torch.equal(v, a.state_dict()["networks"][n][k])
                for k, v in before["networks"][n].items()
            )
    for qn, b, memory in zip(("critic", "target_critic"), batches, memories, strict=True):
        if qn != owner:
            equal(memory, b.owner.state_dict()["value_memory"])


def test_failed_update_does_not_commit_memory_or_parameters(trained):
    a = trained.algorithm
    bc, bt = samples(trained)
    before = a.state_dict()
    memories = [b.owner.state_dict() for b in (bc, bt)]
    bt = replace(bt, rewards=torch.full_like(bt.rewards, float("nan")))
    with pytest.raises(FloatingPointError):
        a.update(bc, bt)
    equal(before, a.state_dict())
    for b, m in zip((bc, bt), memories, strict=True):
        equal(m, b.owner.state_dict())


def test_logit_penalty_keeps_a_recovery_gradient_after_exact_tanh_saturation(trained):
    a = trained.algorithm
    with torch.no_grad():
        for p in a.actor.parameters():
            p.zero_()
        a.actor.network[-1].bias.fill_(20.0)
    bc, bt = samples(trained)
    assert torch.all(a.actor.network(bc.observations).tanh() == 1)
    loss = a.compute_losses(bc, bt).actor
    gradient = torch.autograd.grad(loss, a.actor.network[-1].bias)[0]
    assert torch.all(gradient > 0)  # Gradient descent pulls positive saturated logits inward.


def test_action_step_bound_and_deterministic_exploration(memory_config, four_batches):
    trainer = fill(
        Trainer(
            replace(
                memory_config,
                actor_learning_rate=10.0,
                target_actor_learning_rate=10.0,
                actor_action_step_limit=1e-4,
            )
        ).build(),
        four_batches,
    )
    a = trainer.algorithm
    batches = samples(trainer)
    before = [
        getattr(a, p)(b.observations).detach()
        for p, b in zip(("actor", "target_actor"), batches, strict=True)
    ]
    metrics = a.update(*batches)
    for pn, b, old in zip(("actor", "target_actor"), batches, before, strict=True):
        policy = getattr(a, pn)
        rms = (((policy(b.observations) - old) / policy.action_scale).square().mean()).sqrt()
        assert float(rms) <= 1.001e-4 and metrics[pn + "_step_scale"] < 1
        torch.testing.assert_close(
            a.sample_policy_action(b.observations, policy=pn), policy(b.observations)
        )
        noisy = a.sample_policy_action(
            b.observations, policy=pn, stream="collection", noise=torch.full_like(old, 100.0)
        )
        torch.testing.assert_close(noisy, policy.action_bias + policy.action_scale.expand_as(noisy))


def test_diagnostic_isolation_and_exact_resume(memory_config, four_batches):
    first = fill(Trainer(memory_config).build(), four_batches)
    second = fill(Trainer(memory_config).build(), four_batches)
    a, b = first.algorithm, second.algorithm
    diag = (
        first.replay_buffer.sample_diagnostic(4),
        first.target_replay_buffer.sample_diagnostic(4),
    )
    a.update(*samples(first), diagnostic_batch=diag)
    b.update(*samples(second))
    equal(a.state_dict()["networks"], b.state_dict()["networks"])
    equal(first.replay_buffer.rng_state(), second.replay_buffer.rng_state())
    restored = Trainer(memory_config).build()
    restored.algorithm.load_state_dict(a.state_dict())
    restored.replay_buffer.load_state_dict(first.replay_buffer.state_dict())
    restored.target_replay_buffer.load_state_dict(first.target_replay_buffer.state_dict())
    equal(a.update(*samples(first)), restored.algorithm.update(*samples(restored)))
    equal(a.state_dict(), restored.algorithm.state_dict())
    equal(first.replay_buffer.state_dict(), restored.replay_buffer.state_dict())


def test_fixed_policy_one_state_bellman_value_converges(memory_config):
    # Known value 1/(1-.5)=2. This tests lagged references against a real value,
    # rather than accepting decreasing residual as evidence of calibration.
    trainer = Trainer(
        replace(
            memory_config,
            batch_size=1,
            gamma=0.5,
            critic_learning_rate=0.05,
            target_critic_learning_rate=0.05,
            value_memory_time_constant=5.0,
            value_memory_max_mix=0.25,
        )
    ).build()
    a = trainer.algorithm
    with torch.no_grad():
        for name in NAMES:
            for p in getattr(a, name).parameters():
                p.zero_()
    for buffer in (trainer.replay_buffer, trainer.target_replay_buffer):
        buffer.add([0, 0, 0], [0], 1, [0, 0, 0], False, False, reference_value=0)
    for _ in range(250):
        a.update(
            *samples(trainer, 1),
            update_actor=False,
            update_target_actor=False,
            collect_metrics=False,
        )
    for qn, buffer in zip(
        ("critic", "target_critic"),
        (trainer.replay_buffer, trainer.target_replay_buffer),
        strict=True,
    ):
        q = float(getattr(a, qn)(torch.zeros(1, 3), torch.zeros(1, 1)).item())
        assert q == pytest.approx(2, abs=0.03)
        assert buffer.reference_values[0] == pytest.approx(2, abs=0.03)


def test_training_schedule_saved_buffers_and_playback(memory_config, tmp_path):
    from four_network_actor_critic.notebook import load_trained_run

    cfg = replace(memory_config, output_root=str(tmp_path), experiment_name="memory-smoke")
    trainer = Trainer(cfg).build()
    run = trainer.train(show_progress=False)
    assert run.summary["status"] == "completed"
    assert (
        run.summary["trainable_network_count"] == 4
        and run.summary["frozen_target_network_count"] == 0
    )
    count = run.summary["update_step"]
    assert trainer.algorithm.update_round == count
    assert run.summary["actor_updates"] == sum(i > 2 and i % 2 == 0 for i in range(1, count + 1))
    loaded, _ = load_trained_run(run.run_directory, checkpoint="checkpoints/last.pt")
    equal(trainer.algorithm.state_dict(), loaded.algorithm.state_dict())
    resumed = Trainer(replace(cfg, total_environment_steps=28)).build()
    result = resumed.resume(run.run_directory, show_progress=False)
    assert result.summary["status"] == "completed"
    assert resumed.algorithm.update_round == result.summary["update_step"]
    assert len(resumed.replay_buffer) + len(resumed.target_replay_buffer) == 28


@pytest.mark.parametrize("terminal", [True, False])
def test_own_deterministic_mc_discount_and_no_training_mutation(trained, monkeypatch, terminal):
    from four_network_actor_critic import value_check

    class Env:
        def reset(self, seed):
            self.step_count = 0
            return np.zeros(3, dtype=np.float32), {}

        def step(self, action):
            self.step_count += 1
            done = self.step_count == 2
            return (
                np.zeros(3, dtype=np.float32),
                float(self.step_count),
                done and terminal,
                done and not terminal,
                {},
            )

        def close(self):
            pass

    monkeypatch.setattr(value_check, "make_environment", lambda *args, **kwargs: Env())
    before = trained.algorithm.state_dict()
    report = value_check.check_deterministic_values(trained, seeds=(15101, 15102))
    for pn in ("actor", "target_actor"):
        for episode in report[pn]["episodes"]:
            assert episode["discounted_mc"] == pytest.approx(1 + 2 * trained.config.gamma)
            assert episode["return_sum"] == 3
            assert episode["omitted_tail_weight"] == (0 if terminal else trained.config.gamma**2)
    equal(before, trained.algorithm.state_dict())


@pytest.mark.parametrize(
    "key,value",
    [
        ("value_memory_max_mix", 0),
        ("value_memory_time_constant", 0),
        ("actor_action_step_limit", -1),
        ("actor_logit_penalty", -1),
        ("deterministic_exploration_std", float("nan")),
    ],
)
def test_invalid_config(memory_config, key, value):
    with pytest.raises(ValueError):
        replace(memory_config, **{key: value}).validate()


def test_fresh_preset_and_notebook():
    root = Path(__file__).resolve().parents[2]
    config = ExperimentConfig.from_mapping(
        json.loads((root / "configs/four_network/halfcheetah_value_memory_ddpg.json").read_text())
    )
    assert config.value_memory and config.actor_training_states == "observations"
    nb = json.loads((root / "notebooks/four_network_value_memory_ddpg.ipynb").read_text())
    source = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "RUN_TRAINING = False" in source
    assert "halfcheetah_value_memory_ddpg.json" in source
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert not cell["outputs"] and cell["execution_count"] is None
            compile("".join(cell["source"]), "memory-notebook", "exec")
