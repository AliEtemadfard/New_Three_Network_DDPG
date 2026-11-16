import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from three_network_ddpg.algorithm import symmetric_objective_values
from three_network_ddpg.config import ExperimentConfig
from three_network_ddpg.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "configs/semi_gradient_reference.json"


def test_bootstrap_and_cross_residual_paths_are_detached(algorithm, batch):
    def values(b):
        leaves = [torch.randn(4, requires_grad=True) for _ in range(4)]
        return symmetric_objective_values(b, *leaves, gamma=algorithm.config.gamma), leaves

    target_batch = replace(batch, rewards=batch.rewards + 2)
    critic, c = values(batch)
    target, t = values(target_batch)
    lc, lt = algorithm._q_losses(batch, critic, target_batch, target)
    dc = torch.autograd.grad(lc, c + t, allow_unused=True, retain_graph=True)
    dt = torch.autograd.grad(lt, c + t, allow_unused=True)
    torch.testing.assert_close(dc[0], -critic.residual_d.detach() / 4)
    torch.testing.assert_close(dt[5], -target.residual_d_prime.detach() / 4)
    assert all(g is None for g in dc[1:])
    assert all(g is None for i, g in enumerate(dt) if i != 5)
    torch.testing.assert_close(lc, critic.d_component)
    torch.testing.assert_close(lt, target.d_prime_component)


def test_reference_and_default_training_settings_agree():
    reference = ExperimentConfig.from_mapping(json.loads(REFERENCE.read_text()))
    default = ExperimentConfig()
    for key, value in vars(default).items():
        if key != "device":
            assert value == getattr(reference, key), key


@pytest.mark.parametrize("objective", ["shared_full_residual_v1", "shared_batch_full_residual_v1"])
def test_other_objectives_rejected_on_build_and_resume(small_config, objective):
    with pytest.raises(ValueError, match="q_objective"):
        Trainer(replace(small_config, q_objective=objective))
    with pytest.raises(ValueError, match="q_objective"):
        Trainer(small_config)._validate_resume_config(
            {**small_config.to_dict(), "q_objective": objective}
        )


def test_inactive_historical_fields_load_but_enabled_variants_are_rejected():
    assert ExperimentConfig.from_mapping({"critic_q_entropy_coefficient": 0.0})
    with pytest.raises(ValueError, match="critic_q_entropy_coefficient"):
        ExperimentConfig.from_mapping({"critic_q_entropy_coefficient": 0.1})
    with pytest.raises(ValueError, match="q_regularizer_coefficient"):
        ExperimentConfig.from_mapping({"q_regularizer_coefficient": 0.1})


def test_notebook_uses_reference_and_disables_training():
    notebook = json.loads((ROOT / "notebooks/main_experiment.ipynb").read_text(encoding="utf-8"))
    sources = "".join("".join(c["source"]) for c in notebook["cells"])
    assert "RUN_TRAINING = False" in sources
    assert "configs/semi_gradient_reference.json" in sources
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            compile("".join(cell["source"]), "<notebook>", "exec")
