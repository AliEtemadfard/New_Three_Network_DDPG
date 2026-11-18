from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from four_network_actor_critic import Trainer

from .conftest import assert_nested_equal


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable in this interpreter")
@pytest.mark.parametrize("mode", ["dual_policy", "single_policy", "mixed_collection"])
def test_cuda_four_optimizers_compact_equivalence_and_checkpoint(
    four_config,
    four_batches,
    tmp_path,
    mode,
):
    config = replace(four_config, device="cuda")
    if mode != "dual_policy":
        config = replace(
            config,
            algorithm_variant="four_network_single_policy_bootstrap_min_q_v1",
            q_objective="main_policy_cross_bootstrap_semi_gradient_v1",
        )
    if mode == "mixed_collection":
        config = replace(config, collection_policy="step_mixture_50_50")
    a, b = Trainer(config).build().algorithm, Trainer(config).build().algorithm
    batches = tuple(
        replace(batch, **{name: getattr(batch, name).cuda() for name in batch.__dataclass_fields__})
        for batch in four_batches
    )
    before = a.state_dict()
    for _ in range(3):
        metrics = a.update(*batches, diagnostic_batch=batches[0], collect_metrics=True)
        b.update(*batches, diagnostic_batch=batches[0], collect_metrics=False)
    assert_nested_equal(a.state_dict(), b.state_dict())
    for name in ("critic", "target_critic", "actor", "target_actor"):
        assert metrics[f"{name}_gradient_norm"] > 0
        assert any(
            not torch.equal(v, a.state_dict()["networks"][name][k])
            for k, v in before["networks"][name].items()
        )
    destination = tmp_path / "cuda.pt"
    torch.save(a.state_dict(), destination)
    c = Trainer(config).build().algorithm
    c.load_state_dict(torch.load(destination, map_location="cpu", weights_only=True))
    a.update(*batches)
    c.update(*batches)
    assert_nested_equal(a.state_dict(), c.state_dict())
