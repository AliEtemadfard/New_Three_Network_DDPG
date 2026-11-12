import json
from dataclasses import asdict

import pytest

from three_network_ddpg.grid_search import build_explicit_grid_plan, run_grid_search


def test_independent_cells_share_manifest_and_run_only_selected_combo(
    small_config, tmp_path, monkeypatch
):
    import three_network_ddpg.trainer as module

    monkeypatch.setattr(module, "generate_figures", lambda *args: [])
    base = {
        **asdict(small_config),
        "output_root": str(tmp_path),
        "total_environment_steps": 8,
        "warmup_steps": 2,
        "evaluation_frequency": 4,
        "metrics_frequency": 2,
        "max_episode_steps": 3,
        "save_checkpoint": False,
        "device": "cpu",
    }
    plan = build_explicit_grid_plan(
        search_name="selected",
        base_experiment=base,
        trial_overrides=[{}, {"actor_learning_rate": 2e-6}, {"actor_learning_rate": 3e-6}],
        training_seeds=[1],
    )
    result = run_grid_search(
        plan, only_combo_ids=["combo-003"], show_training_progress=False, continue_on_error=False
    )
    runs = plan.search_directory / "runs"
    assert sorted(p.name for p in runs.iterdir()) == ["combo-003_seed-1"]
    manifest = (plan.search_directory / "manifest.json").read_bytes()
    assert len(json.loads(manifest)["trials"]) == 3
    third = next((runs / "combo-003_seed-1").glob("*/summary.json")).read_bytes()
    run_grid_search(
        plan, only_combo_ids=["combo-001"], show_training_progress=False, continue_on_error=False
    )
    assert (plan.search_directory / "manifest.json").read_bytes() == manifest
    assert next((runs / "combo-003_seed-1").glob("*/summary.json")).read_bytes() == third
    assert not (runs / "combo-002_seed-1").exists()
    result = run_grid_search(plan, only_combo_ids=["combo-003"], show_training_progress=False)
    assert result.skipped_trials == 1
    with pytest.raises(ValueError, match="only_combo_ids"):
        run_grid_search(plan, only_combo_ids=["combo-999"])
