"""Bounded HalfCheetah smoke, never a long training or performance benchmark."""

from __future__ import annotations

import argparse
import csv
import hashlib
import platform
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gymnasium  # noqa: E402
import torch  # noqa: E402

from four_network_actor_critic import ExperimentConfig, Trainer  # noqa: E402
from three_network_ddpg.persistence import atomic_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument(
        "--single-policy-bootstrap",
        action="store_true",
        help="Smoke experiment 1, using the main Actor in both critic backups",
    )
    parser.add_argument(
        "--mixed-collection",
        action="store_true",
        help="Smoke experiment 2: per-step 50/50 collection, main-policy backups",
    )
    parser.add_argument(
        "--output-root", type=Path, default=ROOT / "outputs/four_network_validation_20261116"
    )
    args = parser.parse_args()
    if not 32 <= args.steps <= 512:
        parser.error("This bounded smoke requires 32 <= steps <= 512")
    torch.set_num_threads(1)
    config = replace(
        ExperimentConfig(),
        device=args.device,
        total_environment_steps=args.steps,
        warmup_steps=16,
        batch_size=16,
        replay_capacity=1024,
        evaluation_episodes=1,
        evaluation_seeds=(101,),
        max_episode_steps=12,
        evaluation_frequency=24,
        metrics_frequency=8,
        checkpoint_frequency=24,
        stability_diagnostic_frequency=16,
        actor_saturation_stop_threshold=None,
        output_root=str(args.output_root),
        experiment_name=f"halfcheetah_four-network_{args.device}_smoke",
    )
    if args.single_policy_bootstrap or args.mixed_collection:
        config = replace(
            config,
            algorithm_variant="four_network_single_policy_bootstrap_min_q_v1",
            q_objective="main_policy_cross_bootstrap_semi_gradient_v1",
            experiment_name=f"halfcheetah_four-network_single-policy_{args.device}_smoke",
        )
    if args.mixed_collection:
        config = replace(
            config,
            collection_policy="step_mixture_50_50",
            experiment_name=f"halfcheetah_four-network_mixed-collection_{args.device}_smoke",
        )
    trainer = Trainer(config).build()
    before = trainer.algorithm.state_dict()
    result = trainer.train(show_progress=False)
    assert result.summary["status"] == "completed", result.summary
    if args.mixed_collection:
        assert result.summary["collection_warmup_steps"] == config.warmup_steps
        assert result.summary["collection_actor_steps"] > 0
        assert result.summary["collection_target_actor_steps"] > 0
        assert (
            sum(
                result.summary[key]
                for key in (
                    "collection_warmup_steps",
                    "collection_actor_steps",
                    "collection_target_actor_steps",
                )
            )
            == args.steps
        )
        assert result.summary["target_critic_bootstrap_policy"] == "actor"
    expected = args.steps - config.warmup_steps
    changed = {}
    for name in ("critic", "target_critic", "actor", "target_actor"):
        model = getattr(trainer.algorithm, name)
        assert result.summary[f"{name}_updates"] == expected
        assert all(torch.isfinite(p).all() for p in model.parameters())
        changed[name] = any(
            not torch.equal(value, model.state_dict()[key])
            for key, value in before["networks"][name].items()
        )
        assert changed[name]
        optimizer = getattr(trainer.algorithm, f"{name}_optimizer")
        assert {int(state["step"].item()) for state in optimizer.state.values()} == {expected}
    with result.metrics_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    gradients = {
        name: max(
            float(row[f"{name}_gradient_norm"]) for row in rows if row[f"{name}_gradient_norm"]
        )
        for name in changed
    }
    assert all(value > 0 for value in gradients.values())
    source_files = list((ROOT / "src/four_network_actor_critic").glob("*.py")) + [
        ROOT / "src/three_network_ddpg" / f"{name}.py"
        for name in ("networks", "replay_buffer", "environments", "evaluation", "persistence")
    ]
    report = {
        "purpose": "Implementation smoke only; no long-run performance claim",
        "python": sys.executable,
        "python_version": platform.python_version(),
        "torch": torch.__version__,
        "gymnasium": gymnasium.__version__,
        "device": args.device,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "run_directory": str(result.run_directory),
        "summary": result.summary,
        "all_four_networks_changed": changed,
        "max_logged_gradient_norm": gradients,
        "source_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(source_files)
        },
    }
    suffix = "_single_policy" if args.single_policy_bootstrap else ""
    if args.mixed_collection:
        suffix = "_mixed_collection"
    destination = args.output_root / f"{args.device}{suffix}_smoke.json"
    atomic_json(destination, report)
    print(
        f"PASS: {args.device} HalfCheetah, {args.steps} environment steps, "
        f"{expected} updates per network; report={destination}"
    )


if __name__ == "__main__":
    main()
