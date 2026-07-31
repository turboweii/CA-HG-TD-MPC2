"""
Differential-privacy accountant for the coordination channel.

We protect each exchanged coordination message (a bounded-L2-sensitivity vector)
with the Gaussian mechanism and track the cumulative privacy loss using
zero-concentrated DP (zCDP), whose composition is simply additive.

For a Gaussian mechanism that releases a query with L2-sensitivity Delta using
noise std sigma, the noise multiplier is z = sigma / Delta, and the release
satisfies rho-zCDP with

    rho = 1 / (2 * z^2) = Delta^2 / (2 * sigma^2).

Composition over many releases:   rho_total = sum_t rho_t.
Conversion zCDP -> (eps, delta)-DP (Bun & Steinke, 2016):

    eps(delta) = rho_total + 2 * sqrt(rho_total * log(1/delta)).

This module is intentionally light-weight (numpy only) so it can be embedded in
the training loop and queried cheaply every step.
"""

from __future__ import annotations

import math
from typing import Optional


class ZCDPAccountant:
    """Tracks cumulative rho-zCDP across Gaussian-mechanism releases."""

    def __init__(self, delta: float = 1e-5):
        self.delta = delta
        self.rho_total: float = 0.0
        self.num_releases: int = 0

    @staticmethod
    def rho_per_release(sigma: float, sensitivity: float) -> float:
        """rho for one Gaussian release with given noise std and L2-sensitivity.

        sigma <= 0 means "no noise" -> infinite privacy cost (rho -> inf).
        """
        if sigma <= 0.0:
            return float("inf")
        z = sigma / max(sensitivity, 1e-12)
        return 1.0 / (2.0 * z * z)

    def spend(self, sigma: float, sensitivity: float) -> float:
        """Account for one release; returns the rho spent on it."""
        rho = self.rho_per_release(sigma, sensitivity)
        self.rho_total += rho
        self.num_releases += 1
        return rho

    def epsilon(self, delta: Optional[float] = None) -> float:
        """Current (eps, delta)-DP guarantee implied by accumulated zCDP."""
        d = self.delta if delta is None else delta
        rho = self.rho_total
        if rho == 0.0:
            return 0.0
        if math.isinf(rho):
            return float("inf")
        return rho + 2.0 * math.sqrt(rho * math.log(1.0 / d))

    def reset(self) -> None:
        self.rho_total = 0.0
        self.num_releases = 0

    @staticmethod
    def sigma_for_rho(target_rho: float, sensitivity: float) -> float:
        """Inverse: noise std needed for a single release to cost `target_rho`."""
        if target_rho <= 0.0:
            return float("inf")
        # rho = Delta^2 / (2 sigma^2)  ->  sigma = Delta / sqrt(2 rho)
        return sensitivity / math.sqrt(2.0 * target_rho)


def gaussian_release(value, sigma: float, sensitivity: float, rng=None):
    """Clip an array to L2-norm `sensitivity` and add isotropic Gaussian noise.

    Returns (noised_value, actual_sigma_used). Clipping bounds the L2 sensitivity
    of the released query so the zCDP guarantee above holds. With sigma<=0 the
    value is returned un-noised (used for the no-privacy ablation).
    """
    import numpy as np

    value = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm > sensitivity and norm > 0.0:
        value = value * (sensitivity / norm)
    if sigma <= 0.0:
        return value, 0.0
    if rng is None:
        noise = np.random.normal(0.0, sigma, size=value.shape)
    else:
        noise = rng.normal(0.0, sigma, size=value.shape)
    return value + noise, sigma
