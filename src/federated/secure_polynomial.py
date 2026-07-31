"""Low-degree SMPC-compatible scalar-Q fusion primitives.

This module simulates two non-colluding aggregation-server roles in one process.
Linear and square terms are formed locally by each operator; the only
cross-party multiplication uses a Beaver triple.  Production deployment still
requires authenticated networking, finite-field fixed-point arithmetic, and a
secure truncation protocol.  Backward/optimizer privacy is outside this module.
"""

from __future__ import annotations

import secrets

import torch


def bounded_local_q(q_value: torch.Tensor, scale: float = 50.0) -> torch.Tensor:
    """Party-local bounded release transform ``tanh(Q / scale)``."""
    scale = float(scale)
    if scale <= 0:
        raise ValueError("local-Q scale must be positive")
    return torch.tanh(q_value / scale)


def affine_normalized_local_q(
    q_value: torch.Tensor,
    scale: float = 100.0,
    normalized_clip: float | None = 4.0,
) -> torch.Tensor:
    """Public affine normalization for crypto-compatible Q fusion.

    Unlike ``tanh(Q / scale)``, this map is exactly linear throughout its
    declared operating range.  That matters because local critic values have
    an arbitrary scale/offset during early SAC training: saturating them can
    silently remove the actor gradient.  Division by a public scalar and an
    optional party-local range check are both cheap before secret sharing or
    CKKS encryption.

    ``normalized_clip`` is a numerical overflow guard, not a privacy claim.
    The Gaussian comparator uses its own strict [-1, 1] release bound.
    """
    scale = float(scale)
    if scale <= 0:
        raise ValueError("local-Q scale must be positive")
    normalized = q_value / scale
    if normalized_clip is None:
        return normalized
    normalized_clip = float(normalized_clip)
    if normalized_clip <= 0:
        raise ValueError("normalized_clip must be positive or None")
    return torch.clamp(normalized, -normalized_clip, normalized_clip)


def _private_uniform(reference: torch.Tensor, low: float,
                     high: float) -> torch.Tensor:
    generator = torch.Generator(device=reference.device)
    generator.manual_seed(secrets.randbits(63))
    return torch.empty_like(reference).uniform_(
        float(low), float(high), generator=generator
    )


def _share(value: torch.Tensor, mask_scale: float = 8.0):
    mask = _private_uniform(value, -mask_scale, mask_scale)
    return value + mask, -mask


def beaver_product(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Differentiable two-server Beaver multiplication simulator.

    Each server observes only its input/triple shares and the opened masked
    differences ``left-a`` and ``right-b``.  The simulator reconstructs the
    final product because the surrounding PyTorch trainer is single-process.
    """
    if left.shape != right.shape:
        raise ValueError("Beaver factors must have identical shapes")
    dtype = left.dtype
    x = left.to(torch.float64)
    y = right.to(torch.float64)
    a = _private_uniform(x, -2.0, 2.0)
    b = _private_uniform(y, -2.0, 2.0)
    c = a * b
    x0, x1 = _share(x)
    y0, y1 = _share(y)
    a0, a1 = _share(a)
    b0, b1 = _share(b)
    c0, c1 = _share(c)
    opened_d = (x0 - a0) + (x1 - a1)
    opened_e = (y0 - b0) + (y1 - b1)
    product0 = (
        c0 + opened_d * b0 + opened_e * a0 + opened_d * opened_e
    )
    product1 = c1 + opened_d * b1 + opened_e * a1
    return (product0 + product1).to(dtype)


def polynomial_plain(local_values: torch.Tensor, bias: torch.Tensor,
                     linear: torch.Tensor, cross: torch.Tensor,
                     square: torch.Tensor,
                     output_scale: float = 50.0) -> torch.Tensor:
    """Plain reference for the bounded degree-two mixer."""
    pdn = local_values[..., 0:1]
    tn = local_values[..., 1:2]
    value = (
        bias + linear[0] * pdn + linear[1] * tn
        + cross * pdn * tn
        + square[0] * pdn.square() + square[1] * tn.square()
    )
    return float(output_scale) * value


def polynomial_smpc(local_values: torch.Tensor, bias: torch.Tensor,
                    linear: torch.Tensor, cross: torch.Tensor,
                    square: torch.Tensor,
                    output_scale: float = 50.0) -> torch.Tensor:
    """Two-server forward simulator for the same degree-two polynomial."""
    if local_values.ndim < 2 or local_values.shape[-1] != 2:
        raise ValueError("secure polynomial expects [..., 2] local values")
    pdn = local_values[..., 0:1]
    tn = local_values[..., 1:2]
    # Each operator can square its own bounded Q before secret sharing. Only
    # the cross-domain term requires interactive multiplication.
    cross_value = beaver_product(pdn, tn)
    pdn_contribution = linear[0] * pdn + square[0] * pdn.square()
    tn_contribution = linear[1] * tn + square[1] * tn.square()
    pdn0, pdn1 = _share(pdn_contribution.to(torch.float64))
    tn0, tn1 = _share(tn_contribution.to(torch.float64))
    cross0, cross1 = _share((cross * cross_value).to(torch.float64))
    server0 = pdn0 + tn0 + cross0 + bias.to(torch.float64)
    server1 = pdn1 + tn1 + cross1
    return (float(output_scale) * (server0 + server1)).to(local_values.dtype)
