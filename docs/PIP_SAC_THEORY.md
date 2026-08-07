# PIP-SAC: Theoretical Analysis

This addresses reviewer R3#3 (insufficient theory: unverified decomposition
assumption, empty convergence analysis). PIP-SAC's theory is built on THREE
quantified steps instead of an assumed ε_mix:

## 1. Physical-feature compression: Q error bound

Let the true joint value function be Q*(s_pdn, s_tn, a_pdn, a_tn), and let
f_pdn = φ_pdn(s_pdn), f_tn = φ_tn(s_tn) be the physics-aligned aggregates
(section 2.1). Define the compression error

    ε_comp = sup_{s,a} |Q*(s_pdn, s_tn, a_pdn, a_tn) − Q*(f_pdn, f_tn, a_pdn, a_tn)|

Under a Lipschitz assumption on Q* w.r.t. its state arguments with constants
L_pdn, L_tn, and defining the state-space diameter of the unobserved residual
r(s) = s − φ(s), we have

    ε_comp ≤ L_pdn · diam(s_pdn | f_pdn) + L_tn · diam(s_tn | f_tn).

**Physical content:** the residual diam(s | f) is small precisely for the
coordination-relevant part of the state — what couples the networks is
voltages, queues, and flows, which ARE the features. Non-coordinating detail
(station-by-station price offsets, per-link flow patterns) is exactly what
does not enter Q* at leading order. The bound is therefore tight in the
coupled-system sense and does not rely on an unverifiable decomposition
assumption; it is a standard function-approximation bound on a reduced
input space (state aggregation), measurable numerically.

**Verification:** we can measure ε_comp empirically: train the critic on full
states (CTDE) and on physical features (PIP) and report the value-prediction
error gap, and the welfare gap (both reported in experiments).

## 2. DP noise: utility loss bound (DP-SGD style)

The critic is trained with gradient noise N(0, σ²C²) after clipping to norm C
(DP-SGD). Standard analysis (Abadi et al. 2016; Mironov 2017 RDP) gives:

- Privacy: after T rounds, (ε, δ)-DP with ε from the RDP accountant
  (reported per run).
- Utility: the noisy gradient is an unbiased estimator of the clipped
  gradient; the expected squared deviation is σ²C². Under a smoothness
  assumption on the critic loss L (gradient Lipschitz β), one gradient step
  on the noisy gradient achieves

    E[L(θ_{t+1})] − L(θ_t) ≤ −η·||∇L||²/2 + η²·β·σ²C²/2,

  i.e. the DP noise adds a per-step optimization slack of O(η²βσ²C²). The
  welfare impact is therefore controlled by σ (privacy) and C (clipping):
  our physics-calibrated σ (0.005 pu, 2 veh, ...) keeps the slack small
  because the noise is added in PHYSICAL UNITS — the noise scale is bounded
  by the physical quantities' sensitivity, not by the (much larger) value
  magnitude. This is the formal counterpart of R1#2 ("why this sigma").

## 3. Convergence of the joint-critic actor-critic

PIP-SAC is a centralized-critic actor-critic (CTDE structure) whose critic
operates on a reduced input (φ(s), a). Standard SAC convergence applies to
the reduced MDP with state f = φ(s); the gap to the original MDP is exactly
ε_comp (Section 1). The reduction is NOT an uncontrolled decomposition: it is
a feature selection with an explicit error term, so the performance gap
between PIP-SAC and CTDE is bounded by

    J(CTDE) − J(PIP) ≤ (2·ε_comp)/(1 − γ)  +  O(η²βσ²C²)·T,

where J is the expected discounted social welfare, γ the discount factor,
and the second term is the DP utility loss (Section 2). Neither term is
assumed small — both are measured (value-prediction error and welfare gap
tables) and reported.

## 4. Independent-learning degradation (the information-asymmetry gap)

The independent baseline optimizes projected objectives (PDN: grid-side
costs only; TN: traffic costs only). The missing cross-network costs are
non-zero by the coupling structure: PDN prices change station choices which
change queues (a TN cost) and TN tolls change route choices which change
grid voltage (a PDN cost). Let ΔQ_miss be the value of the missing terms;
independent learning converges to a Nash point whose welfare gap to the
joint optimum is at least the externality magnitude, measured directly in
experiments (and shown to be large and seed-unstable near the constraint
boundary).

## Summary of the theoretical claims (all measurable)

| Claim | Measurement |
|---|---|
| ε_comp small | critic value-prediction gap: PIP vs CTDE |
| DP utility slack O(σ²) | welfare vs σ curve (privacy-utility) |
| convergence gap ≤ f(ε_comp, σ) | welfare gap table PIP vs CTDE vs σ |
| independent degradation | welfare gap independent vs joint, multi-seed |
