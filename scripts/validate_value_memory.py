"""128-step real-environment integration check; no learning-performance claim."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from four_network_actor_critic import ExperimentConfig, Trainer  # noqa: E402
from three_network_ddpg.persistence import atomic_json  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument(
        "--output-root", type=Path, default=ROOT / "outputs/validation_value_memory_20261120"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = ExperimentConfig.from_mapping(
        json.loads((ROOT / "configs/four_network/halfcheetah_value_memory_ddpg.json").read_text())
    )
    cfg = replace(
        cfg,
        device=args.device,
        total_environment_steps=128,
        warmup_steps=16,
        actor_learning_starts=4,
        batch_size=8,
        replay_capacity=256,
        evaluation_episodes=1,
        evaluation_seeds=(101,),
        max_episode_steps=12,
        evaluation_frequency=32,
        metrics_frequency=8,
        checkpoint_frequency=64,
        stability_diagnostic_frequency=32,
        output_root=str(args.output_root),
        experiment_name=f"value-memory-{args.device}-smoke",
    )
    trainer = Trainer(cfg).build()
    before = trainer.algorithm.state_dict()
    result = trainer.train(show_progress=False)
    assert result.summary["status"] == "completed", result.summary
    rounds = result.summary["update_step"]
    actor_updates = sum(i > 4 and i % 2 == 0 for i in range(1, rounds + 1))
    assert trainer.algorithm.update_round == rounds
    assert result.summary["trainable_network_count"] == 4
    assert result.summary["frozen_target_network_count"] == 0
    for name in ("actor", "target_actor", "critic", "target_critic"):
        expected = actor_updates if "actor" in name else rounds
        assert result.summary[name + "_updates"] == expected > 0
        module = getattr(trainer.algorithm, name)
        assert all(torch.isfinite(p).all() for p in module.parameters())
        assert any(
            not torch.equal(v, module.state_dict()[k]) for k, v in before["networks"][name].items()
        )
    assert len(trainer.replay_buffer) + len(trainer.target_replay_buffer) == 128
    for replay, allowed in (
        (trainer.replay_buffer, (0, 1)),
        (trainer.target_replay_buffer, (0, 2)),
    ):
        assert set(replay.collection_sources[: len(replay)]).issubset(allowed)
        assert (replay.reference_steps[: len(replay)] > 0).any()
    with result.metrics_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for pn in ("actor", "target_actor"):
        steps = [float(r[pn + "_action_step_rms"]) for r in rows if r[pn + "_action_step_rms"]]
        assert steps and max(steps) <= cfg.actor_action_step_limit
    report = dict(
        purpose="128-step integration smoke, not learning evidence",
        device=args.device,
        python=sys.executable,
        torch=torch.__version__,
        run_directory=str(result.run_directory),
        summary=result.summary,
    )
    atomic_json(args.output_root / f"report_{args.device}.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
