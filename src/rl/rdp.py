"""Renyi Differential Privacy (RDP) accounting for DP-SGD-style gradient
noise on the secure-aggregated critic updates.

Each aggregation round adds Gaussian noise N(0, sigma^2) to the summed
gradient. Under RDP, one Gaussian-mechanism step has
    epsilon(alpha) = alpha / (2 sigma^2)
for every alpha >= 1, and RDP composes linearly over T steps:
    total_epsilon(alpha) = T * alpha / (2 sigma^2).
Converting to (epsilon, delta)-DP at order alpha:
    delta(alpha) = exp((alpha - 1) * (total_eps - log(1/delta0)) / (alpha - 1))
    (standard RDP-to-DP conversion for a target delta0).

We do NOT use subsampling amplification (all batches are used for the
aggregated update), so the accounting is exact and conservative.
"""

import numpy as np


def rdp_epsilon_per_step(alpha: float, sigma: float) -> float:
    """RDP epsilon of one Gaussian mechanism with std sigma at order alpha."""
    return alpha / (2.0 * sigma ** 2)


def rdp_total_epsilon(alpha: float, sigma: float, T: int) -> float:
    """Composed RDP epsilon over T aggregation rounds."""
    return T * rdp_epsilon_per_step(alpha, sigma)


def rdp_to_dp(alpha: float, sigma: float, T: int, delta0: float = 1e-5
              ) -> float:
    """Convert RDP at order alpha to (epsilon, delta0)-DP over T rounds.

    Standard conversion (Mironov 2017): for alpha > 1,
        epsilon = rdp_eps(alpha) - log(1/delta0) / (alpha - 1)
    """
    eps = rdp_total_epsilon(alpha, sigma, T)
    return eps - np.log(1.0 / delta0) / (alpha - 1)


def optimal_epsilon(sigma: float, T: int, delta0: float = 1e-5,
                    alpha_max: float = 64.0) -> float:
    """Smallest (epsilon, delta0)-DP guarantee over alpha in [2, alpha_max]."""
    best = np.inf
    best_alpha = None
    for alpha in np.linspace(2.0, alpha_max, 63):
        eps = rdp_to_dp(alpha, sigma, T, delta0)
        if eps < best:
            best = eps
            best_alpha = alpha
    return best


def sigma_for_epsilon(target_eps: float, T: int, delta0: float = 1e-5,
                      alpha: float = 16.0) -> float:
    """Find the per-step noise std sigma achieving (target_eps, delta0)-DP
    over T rounds at fixed order alpha (solve alpha/(2 sigma^2) * T
    - log(1/delta0)/(alpha-1) = target_eps)."""
    from math import sqrt, log
    # eps(alpha) = T*alpha/(2 sigma^2) - log(1/delta)/(alpha-1)
    # -> sigma^2 = T*alpha / (2 * (eps + log(1/delta)/(alpha-1)))
    denom = target_eps + log(1.0 / delta0) / (alpha - 1)
    return sqrt(T * alpha / (2.0 * denom))
