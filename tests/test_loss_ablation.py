from __future__ import annotations

import copy
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from three_network_ddpg.ablation import MODES, VARIANTS, build_loss_ablation_plan
from three_network_ddpg.algorithm import ThreeNetworkAlgorithm, rms_q
from three_network_ddpg.config import ExperimentConfig
from three_network_ddpg.grid_search import run_grid_search
from three_network_ddpg.networks import Critic, SquashedGaussianActor
from three_network_ddpg.trainer import Trainer


def saved_plan(**overrides):
    base = json.loads(Path("configs/shared_full_residual_reference.json").read_text())
    base.update(overrides)
    settings = json.loads(Path("configs/loss_ablation_grid.json").read_text())
    return build_loss_ablation_plan(base_experiment=base, **settings)


def assert_same(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_same(left[key], right[key])
    elif isinstance(left, list | tuple):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            assert_same(a, b)
    else:
        assert left == right


def test_plan_has_three_controlled_modes_and_six_q_rates_without_creating_runs(tmp_path):
    plan = saved_plan(output_root=str(tmp_path), device="cpu")
    assert plan.combination_count == len(plan.trials) == 18
    assert not plan.search_directory.exists()
    variable = {
        "experiment_name",
        "algorithm_variant",
        "critic_learning_rate",
        "target_critic_learning_rate",
        "critic_q_entropy_coefficient",
        "target_q_entropy_coefficient",
        "q_regularizer_coefficient",
        "q_regularizer_schedule",
        "q_regularizer_decay_end_step",
    }
    reference = asdict(plan.trials[0].config)
    for index, trial in enumerate(plan.trials):
        c = trial.config
        assert c.stochastic_actor and c.q_objective == "shared_full_residual_v1"
        assert c.critic_learning_rate == c.target_critic_learning_rate
        assert c.actor_learning_rate == 2.5e-6
        assert c.algorithm_variant == VARIANTS[MODES[index // 6]]
        for key, value in asdict(c).items():
            if key not in variable:
                assert value == reference[key], key
    for start in (0, 6, 12):
        assert len({t.config.critic_learning_rate for t in plan.trials[start : start + 6]}) == 6
    assert all(t.config.q_regularizer_coefficient == 0 for t in plan.trials[:12])
    assert all(t.config.critic_q_entropy_coefficient == 0.01 for t in plan.trials[6:12])
    assert all(t.config.q_regularizer_coefficient == 0.01 for t in plan.trials[12:])
    assert all(t.config.critic_q_entropy_coefficient == 0 for t in plan.trials[12:])


def test_multiple_seeds_are_distinct_and_paired_across_combinations(tmp_path):
    base = asdict(saved_plan(device="cpu").trials[0].config)
    base["output_root"] = str(tmp_path)
    plan = build_loss_ablation_plan(
        search_name="paired-seeds", base_experiment=base, training_seeds=[0, 1, 2]
    )
    assert len(plan.trials) == 54
    for seed in (0, 1, 2):
        configs = [t.config for t in plan.trials if t.config.training_seed == seed]
        for key in ("network_initialization_seeds", "actor_sampling_seed", "q_entropy_seed"):
            assert len({getattr(c, key) for c in configs}) == 1
    assert len({t.config.actor_sampling_seed for t in plan.trials[:3]}) == 3


@pytest.mark.parametrize("rates", [[], [1e-4] * 6, [1e-4, 2e-4, 3e-4, 4e-4, 5e-4, float("nan")]])
def test_invalid_lr_axis_rejected(rates):
    base = asdict(saved_plan(device="cpu").trials[0].config)
    with pytest.raises(ValueError, match="six"):
        build_loss_ablation_plan(
            search_name="invalid", base_experiment=base, shared_q_learning_rates=rates
        )


def make_algorithm(mode, small_config, device="cpu", clipping=None):
    config = replace(
        small_config,
        algorithm_variant=VARIANTS[mode],
        exploration_noise={
            "type": "gaussian",
            "std_fraction_of_action_scale": 0.0,
            "clip_to_action_bounds": True,
        },
        q_regularizer_coefficient=0.01 if mode == "q_rms" else 0,
        q_regularizer_schedule="linear_to_zero" if mode == "q_rms" else "constant",
        q_regularizer_decay_end_step=100 if mode == "q_rms" else None,
        warmup_steps=2,
        critic_q_entropy_coefficient=0.01 if mode == "q_entropy" else 0,
        target_q_entropy_coefficient=0.01 if mode == "q_entropy" else 0,
        q_entropy_num_actions=4,
        device=device,
        gradient_clipping=clipping,
    )
    config.validate()
    return ThreeNetworkAlgorithm(
        SquashedGaussianActor(2, np.array([-1.0]), np.array([1.0]), (8,)).to(device),
        Critic(2, 1, (8,)).to(device),
        Critic(2, 1, (8,)).to(device),
        config,
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_compact_matches_full_weights_adam_and_rng_for_all_modes(mode, device, small_config, batch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    batch = replace(batch, **{k: v.to(device) for k, v in vars(batch).items()})
    full = make_algorithm(mode, small_config, device, clipping=0.1)
    compact = copy.deepcopy(full)
    for step in (1, 2, 20, 50, 100, 101):
        diagnostic = batch if step in (20, 100) else None
        full.update(batch, batch, environment_step=step, diagnostic_batch=diagnostic)
        compact.update(
            batch,
            batch,
            environment_step=step,
            diagnostic_batch=diagnostic,
            collect_metrics=False,
        )
        assert_same(full.state_dict(), compact.state_dict())


@pytest.mark.parametrize("mode", MODES)
def test_q_penalties_have_no_direct_actor_gradient_and_match_own_q_loss(mode, small_config, batch):
    algorithm = make_algorithm(mode, small_config)
    manual = copy.deepcopy(algorithm)
    control = copy.deepcopy(algorithm)
    control.config = replace(
        control.config,
        critic_q_entropy_coefficient=0,
        target_q_entropy_coefficient=0,
        q_regularizer_coefficient=0,
    )
    co = manual._shared_objective(batch, actor_requires_grad=False)
    to = manual._shared_objective(batch, actor_requires_grad=False)
    manual._actor_objective(batch)  # Same training RNG order as update().
    cb, tb = manual._q_losses(batch, co, batch, to)
    beta = manual.config.q_regularizer_coefficient
    _, ce = manual._q_entropy_term(
        manual.critic, batch.observations, manual.config.critic_q_entropy_coefficient
    )
    _, te = manual._q_entropy_term(
        manual.target_critic, batch.observations, manual.config.target_q_entropy_coefficient
    )
    expected_c = torch.autograd.grad(
        cb + beta * rms_q(co.q_critic_current) + ce, tuple(manual.critic.parameters())
    )
    expected_t = torch.autograd.grad(
        tb + beta * rms_q(to.q_target_current) + te, tuple(manual.target_critic.parameters())
    )
    metrics = algorithm.update(batch, batch, environment_step=1, diagnostic_batch=batch)
    control.update(batch, batch, environment_step=1, diagnostic_batch=batch)
    for module, expected in ((algorithm.critic, expected_c), (algorithm.target_critic, expected_t)):
        for parameter, wanted in zip(module.parameters(), expected, strict=True):
            torch.testing.assert_close(parameter.grad, wanted)
    for actual, expected in zip(
        algorithm.actor.parameters(), control.actor.parameters(), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for prefix, loss in (("critic", "critic_loss"), ("target", "target_critic_loss")):
        assert metrics[loss] == pytest.approx(
            metrics[prefix + "_bellman_component"]
            + metrics[prefix + "_q_regularizer_component"]
            + metrics[prefix + "_q_entropy_component"]
        )


def test_new_notebook_has_18_independent_guarded_cells_and_valid_schema(tmp_path, monkeypatch):
    notebook = json.loads(
        Path("notebooks/loss_ablation_grid_search.ipynb").read_text(encoding="utf-8")
    )
    assert notebook["nbformat"] == 4
    cells = notebook["cells"]
    for cell in cells:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
    namespace = {}
    for index in (1, 3):
        exec("".join(cells[index]["source"]), namespace)
    namespace["BASE_EXPERIMENT"].update(output_root=str(tmp_path), device="cpu")
    exec("".join(cells[5]["source"]), namespace)
    exec("".join(cells[9]["source"]), namespace)
    assert namespace["ENABLE_TRAINING"] is False
    with pytest.raises(RuntimeError, match="ENABLE_TRAINING"):
        namespace["run_selected_trial"](1)
    calls = []
    monkeypatch.setitem(namespace, "run_grid_search", lambda plan, **kw: calls.append(kw))
    namespace["ENABLE_TRAINING"] = True
    execution = [
        "".join(c["source"])
        for c in cells
        if c["cell_type"] == "code" and "".join(c["source"]).startswith("RESULT_")
    ]
    assert len(execution) == 18
    for number, source in enumerate(execution, 1):
        exec(source, namespace)
        assert calls[-1]["only_combo_ids"] == [f"combo-{number:03d}"]
        assert calls[-1]["resume_incomplete"] is False
    assert not namespace["PLAN"].search_directory.exists()


def test_short_actual_grid_trains_each_mode_and_reports_settings(tmp_path, monkeypatch):
    import three_network_ddpg.trainer as trainer_module

    monkeypatch.setattr(trainer_module, "generate_figures", lambda *args: [])
    plan = saved_plan(
        output_root=str(tmp_path),
        device="cpu",
        environment_id="Pendulum-v1",
        evaluation_seeds=[101],
        evaluation_episodes=1,
        total_environment_steps=8,
        warmup_steps=2,
        batch_size=4,
        replay_capacity=32,
        hidden_layers=[8],
        evaluation_frequency=4,
        metrics_frequency=2,
        checkpoint_frequency=4,
        max_episode_steps=3,
        stability_diagnostic_frequency=4,
    )
    result = run_grid_search(
        plan,
        only_combo_ids=["combo-001", "combo-007", "combo-013"],
        show_training_progress=False,
        continue_on_error=False,
    )
    assert result.complete_trials == 3
    with result.trial_results_path.open() as file:
        reports = list(csv.DictReader(file))
    assert len(reports) == 18
    for number in (1, 7, 13):
        trial = plan.trials[number - 1]
        directory = next((Path(trial.config.output_root) / trial.trial_id).iterdir())
        rows = list(csv.DictReader((directory / "metrics.csv").open()))
        assert float(rows[-1]["q_regularizer_coefficient_effective"]) == 0.0
        checkpoint = directory / "checkpoints/last.pt"
        loaded = Trainer(trial.config).build()
        loaded.load_checkpoint(directory)
        assert checkpoint.is_file()
        report = reports[number - 1]
        assert report["q_objective"] == "shared_full_residual_v1"
        assert report["algorithm_variant"] == trial.config.algorithm_variant
        assert (
            float(report["critic_q_entropy_coefficient"])
            == trial.config.critic_q_entropy_coefficient
        )
        if number == 7:
            assert float(rows[-1]["critic_q_entropy"]) > 0
            assert float(rows[-1]["critic_q_entropy_component"]) < 0
        if number == 13:
            assert any(float(row["critic_q_regularizer_component"] or 0) > 0 for row in rows)
    changed = replace(plan.trials[6].config, q_entropy_temperature=2)
    with pytest.raises(ValueError, match="q_entropy_temperature"):
        Trainer(changed)._validate_resume_config(plan.trials[6].config.to_dict())


def test_main_notebook_uses_current_reference_without_starting_training():
    notebook = json.loads(Path("notebooks/main_experiment.ipynb").read_text(encoding="utf-8"))
    namespace = {}
    exec("".join(notebook["cells"][2]["source"]), namespace)
    config = ExperimentConfig.from_mapping(namespace["EXPERIMENT"])
    assert not namespace["RUN_TRAINING"]
    assert config.q_objective == "shared_full_residual_v1"
    assert config.stochastic_actor
    assert config.q_regularizer_coefficient == config.critic_q_entropy_coefficient == 0
