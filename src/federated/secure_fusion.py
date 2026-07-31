"""Privacy-preserving scalar Q fusion primitives.

The differentiable functions in this module are *protocol simulators*: they
execute both non-colluding server roles in one process so RL can be trained and
tested locally.  A deployment must place the two shares on separate servers,
use authenticated channels, and replace the floating-point masks with a
fixed-point finite-field implementation such as :class:`FixedPointSMPC`.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


def _isolated_mask(reference: torch.Tensor, scale: float) -> torch.Tensor:
    """Generate a mask without consuming PyTorch's experiment RNG stream."""
    generator = torch.Generator(device=reference.device)
    generator.manual_seed(secrets.randbits(63))
    return torch.empty_like(reference).uniform_(
        -float(scale), float(scale), generator=generator
    )


def additive_share_fusion(
    local_values: torch.Tensor,
    public_weights: Optional[torch.Tensor] = None,
    mask_scale: float = 1024.0,
) -> torch.Tensor:
    """Differentiable two-server additive-share aggregation.

    Each party locally forms ``w_i q_i`` (or ``q_i``), samples a fresh mask
    ``r_i`` and sends ``w_i q_i + r_i`` to server A and ``-r_i`` to server B.
    The servers return only aggregate shares; reconstructing their sums yields
    the exact global scalar while neither server sees a local Q value.

    Security assumption: the two servers do not collude.  This simulator is
    numerically differentiable but is not itself a distributed cryptosystem.
    """
    if local_values.ndim < 2:
        raise ValueError("local_values must have shape [..., num_parties]")
    if public_weights is not None:
        if public_weights.shape[-1] != local_values.shape[-1]:
            raise ValueError("weight count must equal number of parties")
        contributions = local_values * public_weights
    else:
        contributions = local_values

    original_dtype = contributions.dtype
    # Aggregate shares in float64 inside the local simulator so cancellation
    # of large masks does not accidentally behave like DP noise in training.
    work = contributions.to(torch.float64)
    detached_scale = max(
        float(work.detach().abs().max().cpu()), 1.0
    ) * float(mask_scale)
    masks = _isolated_mask(work, detached_scale)
    server_a = (work + masks).sum(dim=-1, keepdim=True)
    server_b = (-masks).sum(dim=-1, keepdim=True)
    return (server_a + server_b).to(original_dtype)


@dataclass
class FixedPointSharePair:
    server_a: np.ndarray
    server_b: np.ndarray


class FixedPointSMPC:
    """Two-server additive sharing over a prime field for protocol tests.

    This implementation covers exact secure sums and public weighted sums. It
    intentionally does not claim secure nonlinear MLP evaluation; that requires
    comparison protocols/garbled circuits or polynomial approximations.
    """

    def __init__(self, scale: int = 1_000_000,
                 prime: int = 2_305_843_009_213_693_951):
        self.scale = int(scale)
        self.prime = int(prime)
        self._rng = np.random.default_rng(secrets.randbits(128))

    def encode(self, values: np.ndarray) -> np.ndarray:
        # Convert to int64 *before* entering object arithmetic. Keeping rounded
        # values as float while adding a 61-bit modulus loses hundreds of low
        # bits and defeats the purpose of fixed-point reconstruction.
        encoded = np.rint(
            np.asarray(values, dtype=np.float64) * self.scale
        ).astype(np.int64).astype(object)
        return np.mod(encoded, self.prime)

    def decode(self, encoded: np.ndarray) -> np.ndarray:
        values = np.asarray(encoded, dtype=object)
        signed = np.where(
            values > self.prime // 2, values - self.prime, values
        )
        return np.asarray(signed, dtype=np.float64) / self.scale

    def share(self, values: np.ndarray) -> FixedPointSharePair:
        encoded = self.encode(values)
        mask = self._rng.integers(
            0, self.prime, size=encoded.shape, dtype=np.int64
        ).astype(object)
        return FixedPointSharePair(
            server_a=np.mod(encoded + mask, self.prime),
            server_b=np.mod(-mask, self.prime),
        )

    def reconstruct(self, shares: FixedPointSharePair) -> np.ndarray:
        encoded = np.mod(shares.server_a + shares.server_b, self.prime)
        return self.decode(encoded)

    def secure_sum(self, party_values: np.ndarray) -> np.ndarray:
        values = np.asarray(party_values, dtype=np.float64)
        shares = self.share(values)
        aggregate = FixedPointSharePair(
            server_a=np.mod(shares.server_a.sum(axis=-1), self.prime),
            server_b=np.mod(shares.server_b.sum(axis=-1), self.prime),
        )
        return self.reconstruct(aggregate)

    def secure_weighted_sum(self, party_values: np.ndarray,
                            public_weights: np.ndarray) -> np.ndarray:
        """Securely aggregate values scaled locally by public weights."""
        values = np.asarray(party_values, dtype=np.float64)
        weights = np.asarray(public_weights, dtype=np.float64)
        if values.ndim < 1 or values.shape[-1] != weights.shape[-1]:
            raise ValueError("weight count must equal number of parties")
        return self.secure_sum(values * weights)
