"""Secure low-rank critic fusion for strongly coupled VFL-SAC.

The two operators retain their raw observations and actions.  A local critic
emits a scalar local value ``q_i`` and a short bounded coordination vector
``z_i``.  The joint value is

    Q = q_pdn + q_tn + bias + sum_k weight_k z_pdn,k z_tn,k.

This form is deliberately arithmetic-only.  It can be evaluated with additive
secret sharing and Beaver triples, or with CKKS, without revealing either
party's local value or coordination factors.  The differentiable routine below
simulates all server roles in one process for RL experiments.  Cryptographic
latency and transcript tests must be run separately; this module must not be
described as a production MPC deployment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .secure_fusion import additive_share_fusion
from .secure_polynomial import beaver_product


def factorized_fusion_plain(
    local_q: torch.Tensor,
    pdn_factors: torch.Tensor,
    tn_factors: torch.Tensor,
    interaction_weights: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Plain reference implementation of the low-rank joint critic."""
    _validate_inputs(local_q, pdn_factors, tn_factors, interaction_weights)
    base = local_q.sum(dim=-1, keepdim=True)
    interaction = (
        pdn_factors * tn_factors * interaction_weights.unsqueeze(0)
    ).sum(dim=-1, keepdim=True)
    return base + interaction + bias


def factorized_fusion_smpc(
    local_q: torch.Tensor,
    pdn_factors: torch.Tensor,
    tn_factors: torch.Tensor,
    interaction_weights: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Differentiable arithmetic-sharing protocol simulator.

    Local scalar values are additively shared.  Each cross-domain factor
    product uses a Beaver triple.  Public interaction weights are applied to
    the resulting product shares.  No plaintext local value is an output of
    the conceptual protocol; reconstruction here exists only because PyTorch
    training runs in a single process.
    """
    _validate_inputs(local_q, pdn_factors, tn_factors, interaction_weights)
    base = additive_share_fusion(local_q)
    cross_products = beaver_product(pdn_factors, tn_factors)
    weighted_cross = cross_products * interaction_weights.unsqueeze(0)
    # Treat each rank component as a privately shared contribution.  The bias
    # and weights are public coordinator parameters in the current threat model.
    interaction = additive_share_fusion(weighted_cross)
    return base + interaction + bias


def _validate_inputs(
    local_q: torch.Tensor,
    pdn_factors: torch.Tensor,
    tn_factors: torch.Tensor,
    interaction_weights: torch.Tensor,
) -> None:
    if local_q.ndim != 2 or local_q.shape[-1] != 2:
        raise ValueError("local_q must have shape [batch, 2]")
    if pdn_factors.shape != tn_factors.shape:
        raise ValueError("PDN and TN factors must have identical shapes")
    if pdn_factors.ndim != 2:
        raise ValueError("coordination factors must have shape [batch, rank]")
    if pdn_factors.shape[0] != local_q.shape[0]:
        raise ValueError("Q values and factors must share the batch dimension")
    if interaction_weights.ndim != 1:
        raise ValueError("interaction_weights must be one-dimensional")
    if interaction_weights.numel() != pdn_factors.shape[-1]:
        raise ValueError("interaction rank does not match the factor width")


class _ProtectedInterface(torch.autograd.Function):
    """Identity forward with an optional protected backward message.

    In a split implementation the upstream derivative is the only value sent
    back to a data owner.  We clip every sample to a public L2 bound and can add
    Gaussian noise before it leaves the secure computation.  This protects the
    *interface message*, not the complete local record or final policy model.
    The caller is responsible for composition accounting.
    """

    @staticmethod
    def forward(ctx, values, clip_norm, noise_multiplier, batch_size, seed):
        ctx.clip_norm = float(clip_norm)
        ctx.noise_multiplier = float(noise_multiplier)
        ctx.batch_size = int(batch_size)
        ctx.seed = None if seed is None else int(seed)
        return values.clone()

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.clip_norm <= 0:
            return grad_output, None, None, None, None

        # Losses in this project are batch means.  Recover the per-example
        # upstream message, clip it, perturb it, then restore mean scaling.
        raw = grad_output * float(ctx.batch_size)
        flat = raw.reshape(raw.shape[0], -1)
        norms = torch.linalg.vector_norm(flat, ord=2, dim=1, keepdim=True)
        scale = torch.clamp(ctx.clip_norm / (norms + 1.0e-12), max=1.0)
        protected = (flat * scale).reshape_as(raw)

        if ctx.noise_multiplier > 0:
            generator = torch.Generator(device=grad_output.device)
            if ctx.seed is None:
                # torch.seed() uses system entropy and does not consume the
                # experiment's policy-exploration RNG stream.
                generator.manual_seed(torch.seed())
            else:
                generator.manual_seed(ctx.seed)
            # Replacement adjacency gives sensitivity at most 2C because both
            # possible messages lie in the radius-C ball.
            std = 2.0 * ctx.clip_norm * ctx.noise_multiplier
            noise = torch.randn(
                protected.shape,
                dtype=protected.dtype,
                device=protected.device,
                generator=generator,
            ) * std
            protected = protected + noise

        return (
            protected / float(ctx.batch_size),
            None, None, None, None,
        )


def protect_interface_backward(
    values: torch.Tensor,
    clip_norm: float,
    noise_multiplier: float = 0.0,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Attach clipping/noise to the backward-only split-learning message."""
    if values.ndim < 2:
        raise ValueError("protected interface requires an explicit batch axis")
    return _ProtectedInterface.apply(
        values,
        float(clip_norm),
        float(noise_multiplier),
        int(values.shape[0]),
        seed,
    )


@dataclass
class InterfacePrivacyState:
    """Serializable metadata for interface-message privacy accounting."""

    enabled: bool
    clip_norm: float
    noise_multiplier: float
    delta: float
    releases: int = 0
    epsilon: float = 0.0

