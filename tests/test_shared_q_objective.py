from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from three_network_ddpg.algorithm import symmetric_objective_values
from three_network_ddpg.trainer import Trainer


def test_shared_loss_routes_both_q_paths_and_masks_only_bootstrap(algorithm, batch):
    qc = torch.tensor([0.2, -0.1, 0.4, 0.7], requires_grad=True)
    qt = torch.tensor([-0.3, 0.5, 0.1, 0.2], requires_grad=True)
    qc_next = torch.tensor([0.6, 0.2, -0.2, 0.8], requires_grad=True)
    qt_next = torch.tensor([0.1, 0.9, 0.3, -0.4], requires_grad=True)
    values = symmetric_objective_values(
        batch, qc, qt, qc_next, qt_next, gamma=algorithm.config.gamma
    )
    lc, lt = algorithm._q_losses(batch, values, batch, values)
    torch.testing.assert_close(lc, values.total)
    torch.testing.assert_close(lt, lc)
    c_grads = torch.autograd.grad(lc, (qc, qt, qc_next, qt_next), allow_unused=True)
    t_grads = torch.autograd.grad(lt, (qc, qt, qc_next, qt_next), allow_unused=True)
    discount = algorithm.config.gamma * batch.bootstrap_mask.flatten()
    d, dp = values.residual_d.detach(), values.residual_d_prime.detach()
    n = qc.numel()
    torch.testing.assert_close(c_grads[0], -d / n)
    torch.testing.assert_close(c_grads[2], discount * dp / n)
    assert c_grads[1] is None and c_grads[3] is None
    torch.testing.assert_close(t_grads[1], -dp / n)
    torch.testing.assert_close(t_grads[3], discount * d / n)
    assert t_grads[0] is None and t_grads[2] is None
    # The fixture includes termination (index 1) and truncation (index 2).
    assert c_grads[2][1] == t_grads[3][1] == 0
    assert c_grads[2][2] != 0 and t_grads[3][2] != 0


@pytest.mark.parametrize("network_name", ["critic", "target_critic"])
def test_optimizer_gradient_matches_finite_difference_and_updates_only_own_q(
    algorithm, batch, network_name
):
    for module in (algorithm.actor, algorithm.critic, algorithm.target_critic):
        module.double()
    batch = replace(
        batch, **{name: value.double() for name, value in vars(batch).items()}
    )
    target_batch = replace(
        batch,
        observations=batch.observations + 0.3,
        next_observations=batch.next_observations + 0.3,
        rewards=batch.rewards - 0.2,
    )
    own_batch = batch if network_name == "critic" else target_batch
    network = getattr(algorithm, network_name)
    parameters = tuple(network.parameters())
    frozen = [
        algorithm.actor,
        getattr(algorithm, "target_critic" if network_name == "critic" else "critic"),
    ]
    before_frozen = [p.detach().clone() for m in frozen for p in m.parameters()]
    before_own = [p.detach().clone() for p in parameters]
    numerical = []
    epsilon = 1e-6
    with torch.no_grad():
        expected_loss = algorithm._shared_objective(
            own_batch, actor_requires_grad=False
        ).total.item()
        for parameter in parameters:
            gradient = torch.empty_like(parameter)
            for i in range(parameter.numel()):
                flat = parameter.view(-1)
                old = flat[i].item()
                flat[i] = old + epsilon
                plus = algorithm._shared_objective(
                    own_batch, actor_requires_grad=False
                ).total.item()
                flat[i] = old - epsilon
                minus = algorithm._shared_objective(
                    own_batch, actor_requires_grad=False
                ).total.item()
                flat[i] = old
                gradient.view(-1)[i] = (plus - minus) / (2 * epsilon)
            numerical.append(gradient)
    metrics = algorithm.update(
        batch,
        target_batch,
        update_critic=network_name == "critic",
        update_target_critic=network_name == "target_critic",
        update_actor=False,
    )
    for parameter, expected in zip(parameters, numerical, strict=True):
        torch.testing.assert_close(parameter.grad, expected, atol=1e-7, rtol=1e-5)
    for module in frozen:
        assert all(p.grad is None for p in module.parameters())
    for previous, current in zip(
        before_frozen, (p for m in frozen for p in m.parameters()), strict=True
    ):
        torch.testing.assert_close(previous, current, atol=0, rtol=0)
    assert any(not torch.equal(old, new) for old, new in zip(before_own, parameters, strict=True))
    metric = "critic_loss" if network_name == "critic" else "target_critic_loss"
    assert metrics[metric] == pytest.approx(expected_loss)


def test_resume_rejects_old_q_objective_and_accepts_new_one(small_config):
    trainer = Trainer(small_config)
    saved = small_config.to_dict()
    trainer._validate_resume_config(saved)
    saved.pop("q_objective")
    with pytest.raises(ValueError, match="q_objective"):
        trainer._validate_resume_config(saved)
    with pytest.raises(ValueError, match="q_objective"):
        replace(small_config, q_objective="legacy_semi_gradient").validate()
