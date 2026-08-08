"""Physics safety projection for the coupled power-traffic environment.

Shared by ALL trainers (CTDE, Independent) so that the only variable
that differs across methods is the information the critic sees — not the action
treatment. Projecting every method's actions by the same hard physical rules
removes a confound: a safety layer applied to only one method would
contaminate the comparison.

Two interfaces:
- ``physics_projection``: numpy, single action (used between actor and env.step).
- ``batch_projection``  : numpy, replay-batch (used to project the actor's
  sampled actions and the target actions so the critic only ever sees actions
  the environment could have executed).
- ``smooth_clamp_t``    : torch, differentiable smooth clamp (PI-TD3 style) for
  the actor update so gradients flow through the constraint boundary.

Extracted from the original coupled-env trainer (behaviour unchanged).
"""

import numpy as np
import torch


def physics_projection(a_pdn, obs_pdn, a_tn, obs_tn, n_stations=32,
                       feat_dim=5, n_ch=32, n_reg=160):
    """PHYSICS SAFETY PROJECTION: constrain the RL actions by grid/traffic
    physics before they reach the environment (safety-layer style).

    PDN physics (voltage / queue headroom):
      - a station whose voltage margin is below 0.95 pu must not be allowed
        to LOWER its price (that would attract more charging and deepen the
        undervoltage) -> clamp price offset >= 0.
      - a station with a long queue (> queue_thr) must not be allowed to
        lower its price either (attracting more arrivals worsens the queue).

    TN tolls are left unchanged.  The old rule raised *every* toll whenever
    *any* regular link was busy, although the action-to-link incidence was not
    available here.  That was an economic heuristic, not a valid projection.
    """
    ap = a_pdn.copy()
    at = a_tn.copy()
    st = np.asarray(obs_pdn[5:], dtype=np.float64).reshape(n_stations, feat_dim)
    v = st[:, 1]
    q = st[:, 4]
    low_v = v < 0.95
    long_q = q > 20.0
    ap[low_v | long_q] = np.maximum(ap[low_v | long_q], 0.0)

    return ap, at


def batch_projection(a_pdn, obs_pdn_batch, a_tn, obs_tn_batch,
                     n_stations=32, feat_dim=5, n_ch=32, n_reg=160):
    """Batch version of physics_projection (vectorized over the replay
    batch). Used to project the actor's sampled actions and the target
    actions so that every action the critic ever sees is an action the
    environment could have executed (safety-layer consistency)."""
    ap = a_pdn.copy()
    at = a_tn.copy()
    # station block starts at offset 5 in the observation ([t, Pdg, Pres,
    # Pev, Ph, 32 x (EV_load, V, price_off, margin, queue)])
    st = np.asarray(obs_pdn_batch, dtype=np.float64)[:, 5:].reshape(
        -1, n_stations, feat_dim)
    mask = (st[:, :, 1] < 0.95) | (st[:, :, 4] > 20.0)   # (B, n_stations)
    ap[mask] = np.maximum(ap[mask], 0.0)
    return ap, at


def smooth_clamp_t(x, lo, hi=None, eps=1e-6):
    """PI-TD3-style smooth clamp (Orfanoudakis et al. 2025): sqrt-based soft
    max with `lo`, then soft min with `hi`. Identity inside the feasible
    region; saturates smoothly at the boundary so gradients FLOW through
    the constraint instead of being zeroed by a hard clamp."""
    softmax = 0.5 * (x + lo + torch.sqrt((x - lo) ** 2 + eps))
    if hi is None:
        return softmax
    return 0.5 * (softmax + hi - torch.sqrt((softmax - hi) ** 2 + eps))


# physically plausible ranges of the exchanged features (per channel):
# base PDN [V pu, queue veh, P MW, P pu, normalized time]; base TN
# [flow veh/h, flow, queue, flow, reserved]
PHYS_BOUNDS_PDN = np.array([[0.90, 1.10], [0.0, 500.0], [0.0, 50.0],
                            [0.0, 1.0], [0.0, 1.0]])
PHYS_BOUNDS_TN = np.array([[0.0, 2000.0], [0.0, 2000.0], [0.0, 500.0],
                           [0.0, 2000.0], [0.0, 1.0]])
# rich PDN [V_low1, V_low2, V_low3, meanV, total_EV_load MW, total_queue veh,
#           max_queue veh, normalized time]; rich TN [total_ch_flow, total_reg_flow,
#           reg_top1, reg_top2, reg_top3, total_queue, max_queue] (veh/h, veh)
PHYS_BOUNDS_PDN_RICH = np.array([[0.90, 1.10], [0.90, 1.10], [0.90, 1.10],
                                 [0.90, 1.10], [0.0, 50.0], [0.0, 500.0],
                                 [0.0, 100.0], [0.0, 1.0]])
PHYS_BOUNDS_TN_RICH = np.array([[0.0, 2000.0], [0.0, 2000.0], [0.0, 2000.0],
                                [0.0, 2000.0], [0.0, 2000.0], [0.0, 500.0],
                                [0.0, 100.0]])
