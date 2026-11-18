from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from four_network_actor_critic import ExperimentConfig, Trainer

from .conftest import assert_nested_equal

VARIANT = "four_network_single_policy_bootstrap_min_q_v1"
OBJECTIVE = "main_policy_cross_bootstrap_semi_gradient_v1"
NAMES = ("critic", "target_critic", "actor", "target_actor")


@pytest.fixture
def single_config(four_config):
    return replace(four_config, algorithm_variant=VARIANT, q_objective=OBJECTIVE)


def test_both_targets_use_main_actor_and_remain_detached(single_config, four_batches, monkeypatch):
    a = Trainer(single_config).build().algorithm
    monkeypatch.setattr(a, "_noise", lambda obs, *args: torch.zeros((len(obs), 1)))
    bc, bt = four_batches
    losses = a.compute_losses(bc, bt)
    with torch.no_grad():
        yc = bc.rewards.flatten() + a.config.gamma * bc.bootstrap_mask.flatten() * (
            a.target_critic(bc.next_observations, a.actor(bc.next_observations)).flatten()
        )
        yt = bt.rewards.flatten() + a.config.gamma * bt.bootstrap_mask.flatten() * (
            a.critic(bt.next_observations, a.actor(bt.next_observations)).flatten()
        )
    torch.testing.assert_close(losses.critic_target, yc, rtol=0, atol=0)
    torch.testing.assert_close(losses.target_critic_target, yt, rtol=0, atol=0)
    assert not losses.critic_target.requires_grad
    assert not losses.target_critic_target.requires_grad
    assert yt[1] == bt.rewards.flatten()[1]
    assert yt[2] != bt.rewards.flatten()[2]


def test_only_target_side_bootstrap_changes_and_noise_schedule_is_preserved(
    four_config,
    single_config,
    four_batches,
):
    old = Trainer(four_config).build().algorithm
    new = Trainer(single_config).build().algorithm
    lo, ln = old.compute_losses(*four_batches), new.compute_losses(*four_batches)
    for field in lo.__dataclass_fields__:
        if field in ("target_critic", "target_critic_target"):
            assert not torch.equal(getattr(lo, field), getattr(ln, field))
        else:
            torch.testing.assert_close(getattr(lo, field), getattr(ln, field), rtol=0, atol=0)
    assert_nested_equal(old.state_dict()["policy_rngs"], new.state_dict()["policy_rngs"])


def test_target_actor_perturbation_cannot_change_either_backup(
    single_config,
    four_batches,
    monkeypatch,
):
    a = Trainer(single_config).build().algorithm
    monkeypatch.setattr(a, "_noise", lambda obs, *args: torch.zeros((len(obs), 1)))
    before = a.compute_losses(*four_batches)
    with torch.no_grad():
        a.target_actor.network[-1].bias.add_(2)
    after = a.compute_losses(*four_batches)
    for key in ("critic_target", "target_critic_target", "critic", "target_critic", "actor"):
        torch.testing.assert_close(getattr(before, key), getattr(after, key), rtol=0, atol=0)
    assert not torch.equal(before.target_actor_actions, after.target_actor_actions)


def test_target_actor_is_still_trained_on_current_target_batch(single_config, four_batches):
    a = Trainer(single_config).build().algorithm
    before = a.state_dict()
    metrics = a.update(
        *four_batches, update_actor=False, update_critic=False, update_target_critic=False
    )
    assert metrics["target_actor_gradient_norm"] > 0
    assert a.target_actor_optimizer.state
    for name in ("actor", "critic", "target_critic"):
        assert_nested_equal(before["networks"][name], a.state_dict()["networks"][name])
        assert not getattr(a, f"{name}_optimizer").state
    assert any(
        not torch.equal(v, a.target_actor.state_dict()[key])
        for key, v in before["networks"]["target_actor"].items()
    )


def test_reference_formula_matches_actual_four_optimizer_directions(single_config, four_batches):
    a = Trainer(single_config).build().algorithm
    bc, bt = four_batches
    snapshot = a.state_dict()
    with torch.no_grad():
        ac = a.actor.rsample(
            bc.next_observations, a._noise(bc.next_observations, "actor", "training")
        )[0]
        at = a.actor.rsample(
            bt.next_observations, a._noise(bt.next_observations, "target_actor", "training")
        )[0]
        yc = bc.rewards.flatten() + a.config.gamma * bc.bootstrap_mask.flatten() * (
            a.target_critic(bc.next_observations, ac).flatten()
        )
        yt = bt.rewards.flatten() + a.config.gamma * bt.bootstrap_mask.flatten() * (
            a.critic(bt.next_observations, at).flatten()
        )
    ac = a.actor.rsample(bc.observations, a._noise(bc.observations, "actor", "training"))[0]
    at = a.target_actor.rsample(
        bt.observations, a._noise(bt.observations, "target_actor", "training")
    )[0]
    losses = (
        0.5 * (a.critic(bc.observations, bc.actions).flatten() - yc).square().mean(),
        0.5 * (a.target_critic(bt.observations, bt.actions).flatten() - yt).square().mean(),
        -torch.minimum(a.critic(bc.observations, ac), a.target_critic(bc.observations, ac)).mean(),
        -torch.minimum(a.critic(bt.observations, at), a.target_critic(bt.observations, at)).mean(),
    )
    expected = {
        n: torch.autograd.grad(loss, tuple(getattr(a, n).parameters()))
        for n, loss in zip(NAMES, losses, strict=True)
    }
    a.load_state_dict(snapshot)
    methods = {}
    order = []
    for name in NAMES:
        optimizer = getattr(a, f"{name}_optimizer")
        methods[name] = optimizer.step

        def capture(name=name):
            assert all(p.grad is not None for n in NAMES for p in getattr(a, n).parameters())
            for p, wanted in zip(getattr(a, name).parameters(), expected[name], strict=True):
                torch.testing.assert_close(p.grad, wanted, rtol=0, atol=0)
            order.append(name)

        optimizer.step = capture
    try:
        a.update(bc, bt)
    finally:
        for name, method in methods.items():
            getattr(a, f"{name}_optimizer").step = method
    assert order == list(NAMES)


def test_diagnostic_uses_main_actor_for_both_continuations(single_config, four_batches):
    a = Trainer(single_config).build().algorithm
    b = four_batches[0]
    zeros = torch.zeros((len(b.observations), 1))
    actual = a._residual_diagnostic(b, zeros, zeros)
    with torch.no_grad():
        nxt = a.actor(b.next_observations)
        d = (
            b.rewards.flatten()
            + a.config.gamma
            * b.bootstrap_mask.flatten()
            * a.target_critic(b.next_observations, nxt).flatten()
            - a.critic(b.observations, b.actions).flatten()
        )
        dp = (
            b.rewards.flatten()
            + a.config.gamma
            * b.bootstrap_mask.flatten()
            * a.critic(b.next_observations, nxt).flatten()
            - a.target_critic(b.observations, b.actions).flatten()
        )
        wanted = float(0.5 * (d.square() + dp.square()).mean())
        a.target_actor.network[-1].bias.add_(3)
    assert actual == wanted == a._residual_diagnostic(b, zeros, zeros)


def test_full_compact_and_checkpoint_roundtrip(single_config, four_batches):
    a, b = Trainer(single_config).build().algorithm, Trainer(single_config).build().algorithm
    for _ in range(3):
        a.update(*four_batches, collect_metrics=True, diagnostic_batch=four_batches[0])
        b.update(*four_batches, collect_metrics=False, diagnostic_batch=four_batches[0])
    assert_nested_equal(a.state_dict(), b.state_dict())
    c = Trainer(single_config).build().algorithm
    c.load_state_dict(a.state_dict())
    a.update(*four_batches)
    c.update(*four_batches)
    assert_nested_equal(a.state_dict(), c.state_dict())


def test_variants_cannot_load_each_others_checkpoints(four_config, single_config):
    old, new = Trainer(four_config).build().algorithm, Trainer(single_config).build().algorithm
    for left, right in ((old, new), (new, old)):
        with pytest.raises(ValueError, match="Incompatible"):
            left.load_state_dict(right.state_dict())
    with pytest.raises(ValueError, match="must match"):
        replace(four_config, q_objective=OBJECTIVE).validate()
    with pytest.raises(ValueError, match="must match"):
        replace(single_config, q_objective=four_config.q_objective).validate()


def test_control_preset_only_changes_identity_and_run_metadata():
    root = Path(__file__).resolve().parents[2]
    folder = root / "configs/four_network"
    original = ExperimentConfig.from_mapping(
        json.loads((folder / "halfcheetah_independent_actors.json").read_text("utf-8"))
    )
    control = ExperimentConfig.from_mapping(
        json.loads((folder / "halfcheetah_single_policy_bootstrap.json").read_text("utf-8"))
    )
    allowed = {
        "algorithm_variant",
        "q_objective",
        "experiment_name",
        "total_environment_steps",
        "device",
        "output_root",
    }
    assert control.total_environment_steps == 100_000
    assert control.target_critic_bootstrap_policy == "actor"
    assert control.experiment_name != original.experiment_name
    left, right = asdict(original), asdict(control)
    assert all(value == right[key] for key, value in left.items() if key not in allowed)


def test_control_notebook_is_fresh_and_training_disabled():
    root = Path(__file__).resolve().parents[2]
    nb = json.loads(
        (root / "notebooks/four_network_single_policy_bootstrap.ipynb").read_text("utf-8")
    )
    sources = []
    for i, cell in enumerate(nb["cells"]):
        assert not cell.get("outputs")
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, f"cell-{i}", "exec")
            sources.append(source)
    code = "\n".join(sources)
    assert "RUN_TRAINING = False" in code
    assert "RUN_TRAINING = True" not in code
    assert "halfcheetah_single_policy_bootstrap.json" in code
    assert ".resume(" not in code


def test_control_trainer_saves_four_updates_and_rejects_dual_policy_resume(
    single_config,
    four_config,
    tmp_path,
):
    cfg = replace(single_config, output_root=str(tmp_path))
    result = Trainer(cfg).build().train(show_progress=False)
    assert result.summary["status"] == "completed"
    assert result.summary["critic_bootstrap_policy"] == "actor"
    assert result.summary["target_critic_bootstrap_policy"] == "actor"
    for name in NAMES:
        assert result.summary[f"{name}_updates"] == 12
    payload = torch.load(result.run_directory / "checkpoints/last.pt", weights_only=False)
    assert payload["algorithm"]["q_objective"] == OBJECTIVE
    assert len(payload["algorithm"]["optimizers"]) == 4
    old = Trainer(
        replace(four_config, output_root=str(tmp_path), total_environment_steps=20)
    ).build()
    with pytest.raises(ValueError, match="Resume setting differs"):
        old.resume(result.run_directory, show_progress=False)
