"""Episodic primal-dual constraint manager for safe SAC.

The manager converts the environment's voltage and feeder-overload measures
to normalized non-negative costs, removes their fixed reward penalties, and
applies learnable Lagrange multipliers instead.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


class LagrangianManager:
    """Manage voltage and branch-flow Lagrange multipliers."""

    def __init__(self,
                 lambda_v_init: float = 1.0,
                 lambda_b_init: float = 1.0,
                 dual_lr: float = 0.05,
                 lambda_max: float = 500.0,
                 c_v_scale: float = 10000.0,
                 c_b_scale: float = 10.0,
                 voltage_penalty_coef: float = 1.0,
                 branch_measure_scale: float = 100.0,
                 branch_reward_coef: float = 0.0,
                 budget_v: float = 0.0,
                 budget_b: float = 0.0):
        """Initialize the primal-dual state.

        ``voltage_penalty_coef`` and ``branch_measure_scale`` undo scaling
        already applied by the environment. ``c_v_scale`` and ``c_b_scale``
        then place the two costs on useful optimization scales. The enhanced
        configuration chooses these so ``lambda=1`` reproduces the original
        fixed reward penalties.
        """
        self.lambda_v = float(lambda_v_init)
        self.lambda_b = float(lambda_b_init)
        self.dual_lr = float(dual_lr)
        self.lambda_max = float(lambda_max)
        self.c_v_scale = float(c_v_scale)
        self.c_b_scale = float(c_b_scale)
        self.voltage_penalty_coef = float(voltage_penalty_coef)
        self.branch_measure_scale = float(branch_measure_scale)
        self.branch_reward_coef = float(branch_reward_coef)
        self.budget_v = float(budget_v)
        self.budget_b = float(budget_b)

        self._ep_c_v = 0.0
        self._ep_c_b = 0.0
        self._ep_steps = 0

    def compute_constraint_costs(
        self, voltage_violation: float, branch_violation: float
    ) -> Tuple[float, float]:
        """Convert penalty-scaled environment measures to constraint costs."""
        raw_v = (
            float(voltage_violation) / self.voltage_penalty_coef
            if self.voltage_penalty_coef > 0 else 0.0
        )
        raw_b = (
            float(branch_violation) / self.branch_measure_scale
            if self.branch_measure_scale > 0 else 0.0
        )
        return raw_v * self.c_v_scale, raw_b * self.c_b_scale

    def lagrangian_reward(self, r_env: float, voltage_violation: float,
                          branch_violation: float) -> float:
        """Replace fixed penalties with adaptive Lagrangian penalties."""
        r_base, c_v, c_b = self.transition_terms(
            r_env, voltage_violation, branch_violation, record=True
        )
        return self.apply_current_multipliers(r_base, c_v, c_b)

    def transition_terms(self, r_env: float, voltage_violation: float,
                         branch_violation: float,
                         record: bool = False) -> Tuple[float, float, float]:
        """Return ``(base_reward, c_v, c_b)`` for replay storage."""
        c_v, c_b = self.compute_constraint_costs(
            voltage_violation, branch_violation
        )
        r_base = (
            float(r_env) + float(voltage_violation)
            + self.branch_reward_coef * float(branch_violation)
        )
        if record:
            self._ep_c_v += c_v
            self._ep_c_b += c_b
            self._ep_steps += 1
        return float(r_base), float(c_v), float(c_b)

    def apply_current_multipliers(self, base_reward, c_v, c_b):
        """Apply current dual variables to scalars, NumPy arrays or tensors."""
        return base_reward - self.lambda_v * c_v - self.lambda_b * c_b

    def replay_reward(self, batch: dict, scale_factor: float = 1.0):
        """Recompute a replay batch with the current dual variables."""
        return self.apply_current_multipliers(
            batch['base_reward'], batch['constraint_v'], batch['constraint_b']
        ) / float(scale_factor)

    def end_episode(self, update_dual: bool = True) -> Dict[str, float]:
        """Close an episode and optionally perform projected dual ascent.

        Warmup rollouts call this with ``update_dual=False``. Statistics are
        still returned and accumulators are always reset.
        """
        if self._ep_steps > 0:
            avg_c_v = self._ep_c_v / self._ep_steps
            avg_c_b = self._ep_c_b / self._ep_steps
        else:
            avg_c_v = 0.0
            avg_c_b = 0.0

        if update_dual:
            self.lambda_v = float(np.clip(
                self.lambda_v
                + self.dual_lr * (avg_c_v - self.budget_v),
                0.0, self.lambda_max,
            ))
            self.lambda_b = float(np.clip(
                self.lambda_b
                + self.dual_lr * (avg_c_b - self.budget_b),
                0.0, self.lambda_max,
            ))

        stats = {
            'lambda_v': self.lambda_v,
            'lambda_b': self.lambda_b,
            'avg_c_v': avg_c_v,
            'avg_c_b': avg_c_b,
            'budget_v': self.budget_v,
            'budget_b': self.budget_b,
            'violation_v': avg_c_v - self.budget_v,
            'violation_b': avg_c_b - self.budget_b,
            'dual_updated': bool(update_dual),
        }
        self._ep_c_v = 0.0
        self._ep_c_b = 0.0
        self._ep_steps = 0
        return stats

    def state_dict(self) -> Dict[str, float]:
        """Return resumable dynamic state."""
        return {
            'lambda_v': self.lambda_v,
            'lambda_b': self.lambda_b,
            'ep_c_v': self._ep_c_v,
            'ep_c_b': self._ep_c_b,
            'ep_steps': self._ep_steps,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore dynamic state while retaining configuration values."""
        self.lambda_v = float(state.get('lambda_v', self.lambda_v))
        self.lambda_b = float(state.get('lambda_b', self.lambda_b))
        self._ep_c_v = float(state.get('ep_c_v', 0.0))
        self._ep_c_b = float(state.get('ep_c_b', 0.0))
        self._ep_steps = int(state.get('ep_steps', 0))
