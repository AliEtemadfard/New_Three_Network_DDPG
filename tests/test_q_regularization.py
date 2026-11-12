from __future__ import annotations

import copy
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from three_network_ddpg.algorithm import (
    ThreeNetworkAlgorithm,
    actor_objective_values,
    effective_q_regularizer_coefficient,
    rms_q,
)
from three_network_ddpg.config import ExperimentConfig
from three_network_ddpg.grid_search import build_explicit_grid_plan, run_grid_search
from three_network_ddpg.replay_buffer import ReplayBatch
from three_network_ddpg.trainer import Trainer

VARIANT = "symmetric_semi_gradient_conservative_q_rms_v1"


def test_rms_gradient_matches_equation_is_batch_invariant_and_finite_at_zero() -> None:
    q = torch.tensor([3.0, -4.0], dtype=torch.float64, requires_grad=True)
    value = rms_q(q)
    torch.testing.assert_close(value, (q.square().mean()).sqrt())
    torch.testing.assert_close(torch.autograd.grad(value, q)[0], q.detach() / (2 * value.detach()))
    torch.testing.assert_close(rms_q(q.repeat(3)), value)
    zeros = torch.zeros(4, requires_grad=True)
    torch.testing.assert_close(torch.autograd.grad(rms_q(zeros), zeros)[0], torch.zeros(4))
    assert torch.autograd.gradcheck(rms_q, (q,))


@pytest.mark.parametrize(
    ("step", "expected"), [(0, 0.01), (25_000, 0.01), (262_500, 0.005), (500_000, 0), (600_000, 0)]
)
def test_schedule_matches_verified_successful_reference(step: int, expected: float) -> None:
    config = replace(
        ExperimentConfig(evaluation_episodes=5),
        algorithm_variant=VARIANT,
        total_environment_steps=500_000,
        q_regularizer_coefficient=0.01,
        q_regularizer_schedule="linear_to_zero",
        q_regularizer_decay_end_step=500_000,
    )
    config.validate()
    assert effective_q_regularizer_coefficient(config, step) == pytest.approx(expected)


def test_positive_floor_and_explicit_horizon_are_preserved() -> None:
    config = replace(
        ExperimentConfig(evaluation_episodes=5),
        algorithm_variant=VARIANT,
        total_environment_steps=500_000,
        q_regularizer_coefficient=0.01,
        q_regularizer_schedule="linear_to_floor",
        q_regularizer_floor=0.001,
        q_regularizer_decay_end_step=400_000,
    )
    config.validate()
    assert effective_q_regularizer_coefficient(config, 400_000) == pytest.approx(0.001)
    assert effective_q_regularizer_coefficient(config, 500_000) == pytest.approx(0.001)
    longer = replace(config, total_environment_steps=1_000_000)
    assert effective_q_regularizer_coefficient(config, 200_000) == (
        effective_q_regularizer_coefficient(longer, 200_000)
    )


@pytest.mark.parametrize("penalty", [0.0, 0.5])
def test_actor_goals_match_mean_and_minimum_and_keep_qs_fixed(penalty: float) -> None:
    qc = torch.tensor([1.0, 4.0, 2.0], requires_grad=True)
    qt = torch.tensor([3.0, 2.0, 2.0], requires_grad=True)
    objective = actor_objective_values(qc, qt, disagreement_penalty=penalty)
    expected = torch.minimum(qc, qt).mean() if penalty == 0.5 else (0.5 * (qc + qt)).mean()
    torch.testing.assert_close(objective.drive, expected)
    gradients = torch.autograd.grad(objective.drive, (qc, qt), retain_graph=True)
    for actual, wanted in zip(gradients, torch.autograd.grad(expected, (qc, qt)), strict=True):
        torch.testing.assert_close(actual, wanted)


def test_optimizer_q_gradients_include_only_own_rms_and_actor_is_unaffected(
    algorithm: ThreeNetworkAlgorithm, batch: ReplayBatch, monkeypatch
) -> None:
    algorithm.config = replace(
        algorithm.config, algorithm_variant=VARIANT, q_regularizer_coefficient=0.3
    )
    manual = copy.deepcopy(algorithm)
    baseline = copy.deepcopy(algorithm)
    baseline.config = replace(baseline.config, q_regularizer_coefficient=0)
    co = manual._shared_objective(batch, actor_requires_grad=False)
    to = manual._shared_objective(batch, actor_requires_grad=False)
    cb, tb = manual._q_losses(batch, co, batch, to)
    expected = {
        "critic": torch.autograd.grad(
            cb + 0.3 * rms_q(co.q_critic_current), tuple(manual.critic.parameters())
        ),
        "target_critic": torch.autograd.grad(
            tb + 0.3 * rms_q(to.q_target_current), tuple(manual.target_critic.parameters())
        ),
    }
    captured = {}
    for name in expected:
        network = getattr(algorithm, name)
        optimizer = getattr(algorithm, name + "_optimizer")
        original = optimizer.step

        def capture(*args, name=name, network=network, original=original, **kwargs):
            captured[name] = [p.grad.detach().clone() for p in network.parameters()]
            return original(*args, **kwargs)

        monkeypatch.setattr(optimizer, "step", capture)
    metrics = algorithm.update(batch, batch, diagnostic_batch=batch)
    baseline.update(batch, batch)
    for name, wanted in expected.items():
        for actual, reference in zip(captured[name], wanted, strict=True):
            torch.testing.assert_close(actual, reference)
    for actual, old in zip(algorithm.actor.parameters(), baseline.actor.parameters(), strict=True):
        assert torch.equal(actual, old)
    for prefix, loss in [("critic", "critic_loss"), ("target", "target_critic_loss")]:
        assert metrics[loss] == pytest.approx(
            metrics[prefix + "_bellman_component"] + metrics[prefix + "_q_regularizer_component"]
        )
    for suffix in ["before", "after"]:
        assert metrics["stability_objective_" + suffix] == pytest.approx(
            metrics["stability_bellman_objective_" + suffix]
            + metrics["stability_q_regularizer_component_" + suffix]
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("q_regularizer_coefficient", -0.1),
        ("q_regularizer_coefficient", float("nan")),
        ("q_regularizer_floor", float("inf")),
        ("q_regularizer_schedule", "unknown"),
        ("q_regularizer_decay_end_step", 1),
        ("q_regularizer_decay_end_step", 2.5),
    ],
)
def test_invalid_rms_settings_are_rejected(field: str, value: object) -> None:
    config = (
        replace(
            ExperimentConfig(evaluation_episodes=5),
            algorithm_variant=VARIANT,
            q_regularizer_coefficient=0.01,
            q_regularizer_schedule="linear_to_zero",
            **{field: value},
        )
        if field not in {"q_regularizer_coefficient", "q_regularizer_schedule"}
        else (
            replace(
                ExperimentConfig(evaluation_episodes=5), algorithm_variant=VARIANT, **{field: value}
            )
        )
    )
    with pytest.raises(ValueError, match="regulariz|decay"):
        config.validate()


def test_old_variant_cannot_silently_enable_rms_and_resume_schedule_is_checked() -> None:
    with pytest.raises(ValueError, match="algorithm_variant"):
        replace(ExperimentConfig(evaluation_episodes=5), q_regularizer_coefficient=0.01).validate()
    config = replace(
        ExperimentConfig(evaluation_episodes=5),
        algorithm_variant=VARIANT,
        q_regularizer_coefficient=0.01,
        q_regularizer_schedule="linear_to_zero",
    )
    with pytest.raises(ValueError, match="total_environment_steps"):
        Trainer(replace(config, total_environment_steps=2_000_000))._validate_resume_config(
            config.to_dict()
        )
    config = replace(config, q_regularizer_decay_end_step=500_000)
    Trainer(replace(config, total_environment_steps=2_000_000))._validate_resume_config(
        config.to_dict()
    )


def test_grid_notebook_runs_exact_three_controlled_trials_and_reports_rms(
    tmp_path: Path, monkeypatch
) -> None:
    notebook = json.loads(
        Path("notebooks/conservative_q_regularizer_grid_search.ipynb").read_text(encoding="utf-8")
    )
    namespace = {}
    for index in (1, 3):
        exec(
            compile("".join(notebook["cells"][index]["source"]), f"grid:cell-{index}", "exec"),
            namespace,
        )
    designs = namespace["DESIGNS"]
    original = namespace["PLAN"]
    assert len(original.trials) == 3
    assert [
        (t.config.actor_disagreement_penalty, t.config.q_regularizer_coefficient)
        for t in original.trials
    ] == [(0.5, 0.01), (0, 0.01), (0.5, 0)]
    reference = asdict(original.trials[0].config)
    for trial in original.trials:
        for k, v in asdict(trial.config).items():
            if k not in {
                "experiment_name",
                "actor_disagreement_penalty",
                "q_regularizer_coefficient",
            }:
                assert v == reference[k]
    base = dict(namespace["BASE_EXPERIMENT"])
    base.update(
        environment_id="Pendulum-v1",
        evaluation_seeds=[101],
        evaluation_episodes=1,
        total_environment_steps=8,
        warmup_steps=2,
        batch_size=4,
        replay_capacity=32,
        hidden_layers=[8],
        evaluation_frequency=4,
        metrics_frequency=1,
        checkpoint_frequency=4,
        max_episode_steps=3,
        device="cpu",
        q_regularizer_decay_end_step=8,
        output_root=str(tmp_path),
        stability_diagnostic_frequency=4,
    )
    plan = build_explicit_grid_plan(
        search_name="three-case-smoke",
        base_experiment=base,
        trial_overrides=[d["overrides"] for d in designs],
        training_seeds=[1],
    )
    order = []
    original_train = Trainer.train

    def record(self, **kwargs):
        order.append(self.config.experiment_name)
        return original_train(self, **kwargs)

    monkeypatch.setattr(Trainer, "train", record)
    result = run_grid_search(plan, show_training_progress=False, continue_on_error=False)
    assert result.complete_trials == 3
    assert order == [t.trial_id for t in plan.trials]
    for index, trial in enumerate(plan.trials):
        path = next((Path(trial.config.output_root) / trial.trial_id).glob("*/metrics.csv"))
        rows = list(csv.DictReader(path.open()))
        active = [r for r in rows if r["critic_q_rms"]]
        for r in active:
            beta = effective_q_regularizer_coefficient(trial.config, int(r["environment_step"]))
            assert float(r["q_regularizer_coefficient_effective"]) == pytest.approx(beta)
            for prefix, loss in [("critic", "critic_loss"), ("target", "target_critic_loss")]:
                assert float(r[prefix + "_q_regularizer_component"]) == pytest.approx(
                    beta * float(r[prefix + "_q_rms"])
                )
                assert float(r[loss]) == pytest.approx(
                    float(r[prefix + "_bellman_component"])
                    + float(r[prefix + "_q_regularizer_component"])
                )
            assert float(r["actor_disagreement_penalty"]) == pytest.approx(
                trial.config.actor_disagreement_penalty * float(r["actor_q_gap_abs_mean"])
            )
        if index < 2:
            assert (path.parent / "figures/q_rms_regularization.png").is_file()
        assert float(active[-1]["q_regularizer_coefficient_effective"]) == 0
    with result.trial_results_path.open() as f:
        report = list(csv.DictReader(f))
    assert [float(r["q_regularizer_coefficient"]) for r in report] == [0.01, 0.01, 0]
