"""Check the published grid's fixed-settings and fresh-run contract."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from four_network_actor_critic import ExperimentConfig

ROOT = Path(__file__).resolve().parents[2]


def grid_namespace():
    notebook = json.loads(
        (ROOT / "notebooks/four_network_value_memory_5env_grid.ipynb").read_text(encoding="utf-8")
    )
    namespace = {}
    for marker in ("import csv", "RUN_TRAINING = False"):
        cell = next(c for c in notebook["cells"] if marker in "".join(c["source"]))
        exec(compile("".join(cell["source"]), marker, "exec"), namespace)
    return namespace


def test_grid_changes_only_environment_identity_and_rng_bundle():
    ns = grid_namespace()
    assert not ns["RUN_TRAINING"]
    assert set(ns["ENVIRONMENT_IDS"]) == {
        "Hopper-v5",
        "Walker2d-v5",
        "Ant-v5",
        "Humanoid-v5",
        "HumanoidStandup-v5",
    }
    assert ns["TRAINING_SEEDS"] == (1, 2, 3)
    assert len(ns["CONFIGS"]) == 15
    for (_, seed), config in ns["CONFIGS"].items():
        assert config.total_environment_steps == 500000
        assert set(ns["HELDOUT_SEEDS"]).isdisjoint(config.evaluation_seeds)
        values = config.to_dict()
        for key, value in ns["REFERENCE"].items():
            if key not in ns["ALLOWED_CHANGES"]:
                assert values[key] == value, key
        if seed == 1:
            assert (
                list(config.network_initialization_seeds)
                == ns["REFERENCE"]["network_initialization_seeds"]
            )
            assert all(getattr(config, k) == ns["REFERENCE"][k] for k in ns["SEED_FIELDS"])
    for env in ns["ENVIRONMENT_IDS"]:
        configs = [ns["CONFIGS"][env, seed] for seed in ns["TRAINING_SEEDS"]]
        assert len({c.network_initialization_seeds for c in configs}) == 3
        for key in ns["SEED_FIELDS"]:
            assert len({getattr(c, key) for c in configs}) == 3


def test_both_published_notebooks_are_fresh_and_disabled():
    for path in (ROOT / "notebooks").glob("*.ipynb"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        codes = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        source = "\n".join("".join(c["source"]) for c in codes)
        assert "RUN_TRAINING = False" in source
        assert "RUN_TRAINING = True" not in source
        for cell in codes:
            assert not cell["outputs"] and cell["execution_count"] is None
            compile("".join(cell["source"]), str(path), "exec")


@pytest.mark.parametrize(
    "variant",
    [
        "dual_policy_sac_v1",
        "four_network_independent_actors_min_q_v1",
        "four_network_single_policy_bootstrap_min_q_v1",
        "four_network_dual_replay_next_state_own_q_v1",
        "four_network_dual_replay_aligned_bootstrap_v1",
    ],
)
def test_historical_algorithm_identities_are_rejected(variant):
    with pytest.raises(ValueError, match="algorithm_variant"):
        replace(ExperimentConfig(), algorithm_variant=variant).validate()
