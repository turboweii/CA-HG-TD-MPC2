"""Reporting benchmarks: NEUTRAL (zero-control) reward and Δcost helpers.

The headline comparison is presented as the improvement over the no-control
(NEUTRAL) baseline, Δcost = R(method) − R(NEUTRAL), rather than the raw $/day
system cost. This (a) gives clean, small numbers for the paper and (b) is
invariant to the (large, mostly uncontrollable) reward offset. NEUTRAL is
MEASURED on the fly with the current reward formulation, so it stays correct
when the reward changes (the controllable-delay rewrite changed its magnitude).
"""

import numpy as np

from src.environment.coupled_env import CoupledEnvironment


def measure_neutral_reward(config: dict, data_dir: str = "data",
                           episodes: int = 5, seed: int = 42) -> float:
    """Mean per-day reward under zero (neutral) actions — the no-control
    baseline. Deterministic when the config disables uncertainty (the default
    for reproducibility)."""
    import copy
    env = CoupledEnvironment(data_dir, copy.deepcopy(config), seed=seed)
    pa = np.zeros(env.get_pdn_action_dim(), dtype=np.float32)
    ta = np.zeros(env.get_tn_action_dim(), dtype=np.float32)
    rewards = []
    for _ in range(episodes):
        env.reset()
        total, done = 0.0, False
        while not done:
            _, _, r, done, _ = env.step(pa, ta)
            total += r
        rewards.append(total)
    return float(np.mean(rewards))


def delta_cost_kpd(reward: float, neutral: float) -> float:
    """Improvement over NEUTRAL in k$/day (positive = better / less cost)."""
    return (reward - neutral) / 1000.0


def delta_cost_pct(reward: float, neutral: float) -> float:
    """Improvement over NEUTRAL as % of |NEUTRAL| (positive = better)."""
    return 100.0 * (reward - neutral) / max(abs(neutral), 1e-9)
