"""Entropy of a Boltzmann distribution over candidate actions, per state."""

from __future__ import annotations

import math

import torch


def q_action_entropy(q_values: torch.Tensor, temperature: float) -> torch.Tensor:
    """Return H(softmax(Q / tau)) for each row of a [states, actions] tensor.

    This is a discrete, sampled action-value regularizer, not policy entropy.
    Double precision in this small reduction protects very peaked logits and
    small positive temperatures without changing the Q network's precision.
    """
    if q_values.ndim != 2 or q_values.shape[0] == 0 or q_values.shape[1] < 2:
        raise ValueError("q_values must have shape [nonempty states, at least two actions]")
    if not q_values.is_floating_point():
        raise ValueError("q_values must be floating point")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be finite and positive")
    values = q_values.to(torch.float64)
    # Center before dividing: entropy is invariant to a state-wise Q offset.
    logits = (values - values.amax(dim=-1, keepdim=True)) / temperature
    # Saturate only beyond representable log probabilities, avoiding 0 * -inf.
    logits = logits.clamp_min(-torch.finfo(logits.dtype).max)
    log_probabilities = torch.log_softmax(logits, dim=-1)
    return -(log_probabilities.exp() * log_probabilities).sum(dim=-1).to(q_values.dtype)
