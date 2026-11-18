from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from matplotlib.figure import Figure

from four_network_actor_critic import ExperimentConfig, Trainer
from four_network_actor_critic.notebook import (
    NotebookTrainingMonitor,
    load_trained_run,
    preview_animation,
    training_dashboard,
)
from three_network_ddpg.evaluation import PolicyPreview

from .conftest import assert_nested_equal


@pytest.fixture
def notebook_config(four_config):
    return replace(
        four_config,
        algorithm_variant="four_network_single_policy_bootstrap_min_q_v1",
        q_objective="main_policy_cross_bootstrap_semi_gradient_v1",
        collection_policy="actor",
        critic_learning_rate=2.5e-4,
        target_critic_learning_rate=2.5e-4,
    )


def fake_display(monkeypatch):
    seen = []

    class Handle:
        def update(self, obj):
            if isinstance(obj, Figure):
                obj.canvas.draw()
                seen.append(("plot", len(obj.axes)))
            else:
                seen.append(("html", obj.data))

    def display(obj, **kwargs):
        handle = Handle()
        handle.update(obj)
        return handle

    monkeypatch.setattr("IPython.display.display", display)
    return seen


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_live_dashboard_preserves_exact_training_trajectory(
    notebook_config,
    tmp_path,
    monkeypatch,
    device,
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    seen = fake_display(monkeypatch)
    cfg = replace(
        notebook_config,
        device=device,
        output_root=str(tmp_path),
        progress_frequency=4,
        stability_diagnostic_frequency=4,
    )
    plain = Trainer(cfg).build()
    plain.train(show_progress=False)
    watched = Trainer(cfg).build()
    result = watched.train(
        show_progress=False,
        on_progress=NotebookTrainingMonitor(plot_frequency=8),
    )
    assert_nested_equal(plain.algorithm.state_dict(), watched.algorithm.state_dict())
    for name in plain.replay_buffer._fields:
        np.testing.assert_array_equal(
            getattr(plain.replay_buffer, name)[:16],
            getattr(watched.replay_buffer, name)[:16],
        )
    assert plain.replay_buffer.rng_state() == watched.replay_buffer.rng_state()
    assert result.summary["collection_policy"] == "actor"
    assert [n for kind, n in seen if kind == "plot"] == [6, 6, 6, 6]
    assert any("completed" in text for kind, text in seen if kind == "html")
    assert not any("target_actor_fraction" in text for kind, text in seen if kind == "html")


def test_display_failure_does_not_discard_training(notebook_config, tmp_path, capsys):
    def broken_display(event):
        raise RuntimeError("display unavailable")

    cfg = replace(notebook_config, output_root=str(tmp_path))
    result = Trainer(cfg).build().train(show_progress=False, on_progress=broken_display)
    assert result.summary["status"] == "completed"
    assert result.summary["actor_updates"] == 12
    assert "Live display disabled" in capsys.readouterr().out
    assert (result.run_directory / "checkpoints/last.pt").is_file()


def test_progress_snapshots_cannot_mutate_run_state(notebook_config, tmp_path):
    def mutate(event):
        event["last_evaluation_returns"].clear()
        event["environment_step"] = -1
        event["latest_metrics"]["critic_loss"] = float("nan")

    cfg = replace(notebook_config, output_root=str(tmp_path), progress_frequency=4)
    result = Trainer(cfg).build().train(show_progress=False, on_progress=mutate)
    assert result.summary["environment_step"] == 16
    assert len(result.summary["last_evaluation_returns"]) == 1


def test_saved_model_load_uses_checkpoint_config_without_resume(notebook_config, tmp_path):
    cfg = replace(notebook_config, output_root=str(tmp_path))
    original = Trainer(cfg).build()
    result = original.train(show_progress=False)
    path = result.run_directory / "checkpoints/last.pt"
    before_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    viewer, info = load_trained_run(result.run_directory, checkpoint="checkpoints/last.pt")
    assert viewer.config == cfg
    assert info["environment_step"] == 16
    assert len(viewer.replay_buffer) == 0
    assert not viewer._fresh
    for name in ("actor", "target_actor", "critic", "target_critic"):
        assert_nested_equal(
            getattr(original.algorithm, name).state_dict(),
            getattr(viewer.algorithm, name).state_dict(),
        )
        assert not getattr(viewer.algorithm, name + "_optimizer").state
    assert original.evaluate() == viewer.evaluate()
    with pytest.raises(RuntimeError, match="newly built"):
        viewer.train(show_progress=False)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before_hash


def test_preview_does_not_advance_sampling_rngs(notebook_config, monkeypatch):
    trainer = Trainer(notebook_config).build()
    import four_network_actor_critic.trainer as module

    def render(actor, config, **kwargs):
        assert actor is trainer.algorithm.actor
        assert kwargs == {"seed": 101, "max_steps": 20, "frame_stride": 2}
        return "preview"

    monkeypatch.setattr(module, "preview_policy_episode", render)
    before = trainer.algorithm.state_dict()
    assert trainer.preview(max_steps=20, frame_stride=2) == "preview"
    assert_nested_equal(before, trainer.algorithm.state_dict())


def test_embedded_animation_and_dashboard(notebook_config, tmp_path):
    from matplotlib import pyplot as plt

    preview = PolicyPreview(
        frames=(np.zeros((20, 30, 3), dtype=np.uint8), np.full((20, 30, 3), 200, dtype=np.uint8)),
        episode_return=1,
        environment_steps=5,
        terminated=False,
        truncated=True,
        suggested_fps=30,
    )
    html = preview_animation(preview, frame_stride=5).data
    assert "Animation" in html and "<script" in html
    run = (
        Trainer(replace(notebook_config, output_root=str(tmp_path)))
        .build()
        .train(
            show_progress=False,
        )
        .run_directory
    )
    fig = training_dashboard(run)
    assert len(fig.axes) == 6
    assert all(ax.lines for ax in fig.axes)
    plt.close(fig)


def test_lower_lr_preset_changes_only_two_rates_and_run_name():
    root = Path(__file__).resolve().parents[2]
    folder = root / "configs/four_network"
    previous = ExperimentConfig.from_mapping(
        json.loads(
            (folder / "halfcheetah_single_policy_bootstrap.json").read_text("utf-8"),
        )
    )
    candidate = ExperimentConfig.from_mapping(
        json.loads(
            (folder / "halfcheetah_lower_critic_lr.json").read_text("utf-8"),
        )
    )
    left, right = asdict(previous), asdict(candidate)
    assert {key for key in left if left[key] != right[key]} == {
        "experiment_name",
        "critic_learning_rate",
        "target_critic_learning_rate",
    }
    assert candidate.collection_policy == "actor"
    assert candidate.target_critic_bootstrap_policy == "actor"
    assert candidate.critic_learning_rate == candidate.target_critic_learning_rate == 2.5e-4
    assert candidate.total_environment_steps == 500_000


def test_new_notebook_is_ready_and_has_no_training_or_playback_outputs():
    root = Path(__file__).resolve().parents[2]
    nb = json.loads((root / "notebooks/four_network_lower_critic_lr.ipynb").read_text("utf-8"))
    sources = []
    for i, cell in enumerate(nb["cells"]):
        assert not cell.get("outputs")
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, f"cell-{i}", "exec")
            sources.append(source)
    code = "\n".join(sources)
    for expected in (
        "RUN_TRAINING = False",
        "RUN_PREVIEW = False",
        "on_progress=monitor",
        "load_trained_run(",
        "preview_animation(",
        "checkpoints/best.pt",
    ):
        assert expected in code
    assert ".resume(" not in code
