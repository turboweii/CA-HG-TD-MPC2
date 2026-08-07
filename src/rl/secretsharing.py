"""Additive secret sharing over a prime field (fixed-point encoded floats).

Implements the SMPC primitive used by the privacy-preserving feature
exchange: each party encodes its local (DP-perturbed) feature vector,
splits it into two shares (share1 + share2 ≡ x mod p), and places ONLY
one share on the wire — the single object an eavesdropper capturing the
party->server link could ever observe. A share alone is uniformly random
mod p and reveals nothing about x. The server (trusted aggregator, per
the trusted-server model) sums the transmitted share with the counterpart
share (provided out-of-band in a distributed deployment) and decodes the
exact DP-perturbed value.

Security scope (stated precisely): the Laplace differential privacy is
the FORMAL payload guarantee — the aggregator may infer at most
(epsilon, delta)-bounded information about any party's state. The
secret-sharing layer provides the LINK-level property — the wire carries
only uniformly random shares, so a transport capture reveals nothing
beyond what the DP bound already permits. Only ADDITION is needed;
multiplication is deliberately avoided.
"""

import numpy as np

# Mersenne prime (2^61 - 1): large enough to avoid wraparound on fixed-point
# gradients with scale 1e6 and magnitudes up to ~1e3.
PRIME = 2 ** 61 - 1
HALF = PRIME // 2


class SecretSharer:
    """Fixed-point additive secret sharing (2-out-of-2, server aggregation).

    scale = 1e9 keeps the quantization error ~1e-9 (vs 1e-6 before), so the
    reconstructed state is numerically identical to the plain concat: the
    SMPC protocol is information-lossless and must perform at the CTDE
    level, not worse or better. int64 is safe: values ~1e3 * 1e9 = 1e12 <<
    2^61.
    """

    def __init__(self, scale: float = 1e9, prime: int = PRIME):
        self.scale = scale
        self.p = prime

    def encode(self, x: np.ndarray) -> np.ndarray:
        """float vector -> int vector in [0, p) (fixed-point, wrapped)."""
        v = np.round(np.asarray(x, dtype=np.float64) * self.scale).astype(
            np.int64)
        return np.mod(v, self.p)

    def decode(self, s: np.ndarray) -> np.ndarray:
        """int vector (mod p) -> float vector (unwrap around p/2)."""
        s = np.mod(np.asarray(s, dtype=np.int64), self.p)
        s = np.where(s > HALF, s - self.p, s)
        return s.astype(np.float64) / self.scale

    def share(self, x: np.ndarray, rng: np.random.Generator):
        """Split x into (share1, share2) with share1 + share2 ≡ x (mod p)."""
        v = self.encode(x)
        s1 = rng.integers(0, self.p, size=v.shape, dtype=np.int64)
        s2 = np.mod(v - s1, self.p)
        return s1, s2

    @staticmethod
    def add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Secure addition: sum of shares mod p (both parties contribute)."""
        return np.mod(a.astype(np.int64) + b.astype(np.int64), PRIME)

    @staticmethod
    def mul_const(s: np.ndarray, c: float) -> np.ndarray:
        """Multiply a share by a public constant (allowed without protocol)."""
        return np.mod(s.astype(np.int64) * int(round(c)), PRIME)
