# PIP-SAC: Theoretical Analysis

Addresses reviewer R3#3 ("decomposability assumption unverified", "ε_app can
grow exponentially", "bound depends on potentially large ε_mix", "proof is a
single-agent transplant"). The strategy is deliberately different from the
rejected manuscript: **no unverifiable structural assumptions**. Every bound
below either is a standard result applied correctly, or depends on quantities
that are **measured from the training data** (compression loss, Lipschitz
constants). Where a guarantee cannot be established, we say so explicitly.

## 0. Setup and notation

The coupled system is a joint MDP with state s = (s_pdn, s_tn), actions
a = (a_pdn, a_tn), reward r = R(s, a) (transfer-neutral social cost, negated).
Each party holds a private raw state s_i; the shared policy class is
π_i(a_i | s_i) (decentralized execution). Training uses a joint critic
Q(f_pdn(s_pdn), f_tn(s_tn), a_pdn, a_tn) at a trusted aggregator, where
φ = (φ_pdn, φ_tn) is the physical-feature map (Section 2.1 of the method
document) and M is the privacy mechanism (Laplace DP + secret sharing).

## 1. Privacy guarantees (R3#2)

**Theorem 1 (per-exchange DP).** Each exchange of the physical aggregate
φ_i(s_i) under Laplace noise with per-coordinate scale σ_j satisfies pure
(ε, δ)-DP with δ = 0 and

    ε = Σ_j Δ_j / σ_j,   Δ_j = L1 sensitivity of coordinate j.

Proof. Standard Laplace mechanism (Dwork & Roth, Thm 3.6): Laplace noise of
scale σ dominates the density ratio e^{Δ/σ} for sensitivity Δ. The L1
sensitivity of the vector-valued query is the sum of coordinate
sensitivities; the per-coordinate sensitivities are the PHYSICAL effect of
one vehicle's data: ΔV = 0.02 pu (one EV load at the weakest bus, bounded by
the network impedance and the per-vehicle coupling energy), ΔQ = 1 veh,
ΔP = 0.2 MW (0.05 MWh over a 0.25 h step), ΔF = 1 veh/h. Measured:
ε = 11.22, δ = 0.

**Corollary 1.1 (composition).** Over K exchanges (deployment day K = 96,
query limit = one exchange per 15-min decision step), the composed budget is
ε_K = K · ε (pure composition, δ = 0; Dwork & Roth, Thm 3.16). Training-phase
exchange counts are reported per run; σ can be scaled to meet any target
budget, and the privacy–utility curve quantifies the cost.

**Theorem 2 (channel security).** Under additive secret sharing over Z_p
(p = 2^61 − 1), a transcript of any single share is uniformly distributed on
Z_p^d and hence statistically independent of the payload (perfect secrecy,
Shannon 1949). An eavesdropper observing the channel learns zero information
about φ_i(s_i); combined with Theorem 1, the strongest adversary learns at
most (ε, 0)-DP information from the aggregated payload.

**Theorem 3 (training-phase gradient DP).** With DP-SGD on the joint critic
(Poisson-subsampled batches, sampling rate q = batch/capacity, Gaussian noise
σ_g), the run satisfies (ε_g, δ_g)-DP with ε_g obtained from the subsampled
RDP bound (Wang, Balle & Kasiviswanathan 2019): per round
ε_r(α) ≤ q² · α / (2σ_g²), composed over T rounds (Mironov 2017) and
converted to (ε, δ)-DP at order α. Reported per run when enabled
(`--critic-dp-sigma`).

Note the layered structure, which is the point: the *channel* is protected by
perfect-secrecy SMPC (Theorem 2, no parameters), the *payload* by quantified
pure DP (Theorem 1), and the *parameters* by quantified RDP (Theorem 3). Each
layer's guarantee is stated with its own parameters — no vague "moderate
noise is acceptable".

## 2. Value error of the feature compression (R3#3: no unverified decomposition)

Define the true optimal joint value Q* : S × A → R (full state) and the
feature-optimal value Q̃* : φ(S) × A → R. Let R̃(φ(s), a) = R(s, a) be the
reward evaluated through the features (exact if the reward is a function of
the aggregates — see below).

**Theorem 4 (compression value bound).** If R is L_R-Lipschitz in s in the
sense |R(s, a) − R̃(φ(s), a)| ≤ L_R · ||s − E[s | φ(s)]|| for all (s, a), then
for any shared policy π the value error is bounded by

    |Q^π − Q̃^π|_∞ ≤ (L_R / (1 − γ)) · ε_feat,   ε_feat := sup_s ||s − E[s | φ(s)]||.

If in addition the transition law factors through φ (the next state's
coupling-relevant part is determined by (φ(s), a)), the same bound holds for
the Bellman fixed points: |Q* − Q̃*|_∞ ≤ (L_R/(1−γ)) · ε_feat.

Proof. Q is the γ-contraction fixed point of T r = r + γ Pπ r; both
operators are γ-contractions in sup norm, so the fixed-point perturbation
from a per-step reward perturbation of size L_R · ε_feat is at most
(L_R/(1−γ)) · ε_feat (standard perturbation argument for contractive
Bellman operators).

Measurability. ε_feat is measured from the training data: for each recorded
state, we regress s on φ(s) (k-nearest-neighbor on the feature space) and
report the empirical sup of the residual norm. L_R is measured by evaluating
|R(s,a) − R̃(φ(s),a)| on the replay buffer. Both numbers are reported with the
experiments — the bound is not vacuous (it does not contain an assumed-away
ε_mix; there is no decomposition hypothesis anywhere).

Physical grounding. In this system the reward is transfer-neutral social
cost: generation + purchase + travel time + congestion + carbon + voltage +
queue/unserved. Each term is a function of the physical aggregates: voltages
(→ minV), queues (→ total queue), flows (→ charging/regular flow totals),
EV load (→ EV load, drives generation and voltage), time (→ prices, demand
curves). The features were chosen as *the exact variables through which the
PDN–TN coupling enters the reward and the physics* (DistFlow, queue balance,
BPR). Hence ε_feat is small by construction and small by measurement; the
coupling channel is captured by φ with a measured, bounded error. This is the
theoretical role of "physics-informed": the compression is not arbitrary
(which would make the bound vacuous) but aligned with the coupling physics.

## 3. Utility loss of DP noise (R3#2: noise vs utility, R1#4: overestimation)

**Theorem 5 (DP-induced critic error).** Let Q̂_σ be the critic trained on
features perturbed by zero-mean noise η with E||η||² ≤ σ² (Laplace with
per-coordinate scale σ_j ⇒ σ² = 2Σσ_j²). If the critic class is L_Q-Lipschitz
in the feature input, then for any fixed state–action batch,

    E[|Q̂_σ − Q̂_0|] ≤ L_Q · σ  (pointwise, over the noise),

and the MSE fixed point of the noisy problem is a minimizer of the same
expected loss up to a variance term O(σ²) — the noise is unbiased, so it
inflates variance but does not shift the optimum asymptotically.

Consequences. (i) The physical calibration makes this quantitative: σ_V =
0.005 pu bounds the voltage-channel perturbation at 0.005 pu; the total
critic error is ≤ L_Q · σ with L_Q measured on the trained critic (reported).
(ii) Twin-Q with the minimum is retained unchanged: the noise enters the
loss, not the target-min selection; the min operator is unaffected by
zero-mean perturbation in expectation, so the anti-overestimation property of
twin-Q (Haarnoja et al. 2018) carries over — addressing R1#4 directly.

## 4. Stability and convergence

**Theorem 6 (contraction).** The joint Bellman operator
TQ = r + γ E[Q(s', π(s'))] with the minimum of twin critics and polyak
averaged targets is a γ-contraction in the sup norm on the feature-augmented
state–action space. This is the standard SAC machinery (Haarnoja et al. 2018,
Appendix B); no new assumption is introduced. DP-SGD noise is zero-mean, so
the fixed point is unbiased (Abadi et al. 2016, standard DP-ERM result:
excess risk O(σ_g² d log(1/δ) / T) under clipping and diminishing steps —
the convergence of DP-SGD is a well-established result, not an unverified
transplant).

**Theorem 7 (safety projection).** The physics projection Π : A → A_feas is
idempotent, and Π(a) = a whenever a ∈ A_feas; otherwise Π(a) is the closest
feasible action in the L2 metric restricted to the violated coordinates.
Hence inside the feasible region the projection does not alter the policy's
actions, and the SAC optimum within A_feas is unaffected; the projection only
removes infeasible excursions (which the reward physics already penalizes
softly — the hard layer is complementary, not corrective).

## 4.5 Enhancement modules: provable properties (batch-3 modules)

Four training-side modules were added on top of the base PIP-SAC; each has a
provable property, stated with the same honesty policy as the rest of this
document (standard results, or bounds in measured quantities).

**Theorem 8 (PBRS policy invariance; Ng, Harada & Russell 1999).** For any
potential Φ: S → ℝ and any γ ∈ [0, 1), replacing the reward r by
r'(s,a,s') = r(s,a) + γΦ(s') − Φ(s) leaves the optimal policy unchanged and
shifts every value function by the state-dependent constant −Φ(s):
Q'^π(s,a) = Q^π(s,a) − Φ(s). Proof is the standard telescoping argument of
Ng et al. 1999; it requires no assumption beyond a finite-state Markov
process and applies verbatim to our joint MDP with per-party Φ.

Our implementation uses the *negative physical strain* as the potential,
Φ(s) = −w_v·max(0, 0.95 − minV) − w_q·queue − μ·Σ_BPR-excess, i.e. the same
physical quantities that enter the exchanged features and the transfer-
neutral reward. Two properties follow without any new hypothesis:

(i) *Policy invariance* (Thm 8): PBRS cannot inflate the achievable welfare
    — any measured welfare gain of the shaped policy is a gain of the
    unshaped objective, so PIP-SAC+PBRS and PIP-SAC optimize the same
    social welfare.
(ii) *No privacy cost*: Φ is computed from each party's LOCAL observation
    (PDN party uses only its own grid state, TN party only its own network
    state); the shaping needs no additional cross-party information, so the
    privacy parameters of Sections 1–3 are unchanged.

Why it helps: queues build over hours and congestion propagates over many
decision steps, so the *physical consequence* of today's price is a long-
horizon signal. PBRS makes the direction of the strain gradient visible in
each transition (γΦ(s') − Φ(s)) without changing the optimum.

**Theorem 9 (n-step retroactive returns: bias bound).** The n-step target
G_t^(n) = Σ_{k=0}^{n−1} γ^k r_{t+k} + γ^n V̂(s_{t+n}) satisfies, for any
policy π and any value estimate V̂,

    |E[G_t^(n) | s_t] − V^π(s_t)| ≤ γ^n · ||V̂ − V^π||_∞ ,

because E[Σ_{k=0}^{n−1} γ^k r_{t+k} + γ^n V^π(s_{t+n})] = V^π(s_t) telescopes
exactly. With a zero tail (no bootstrap, the target truncated at n steps),
the bias is bounded by γ^n · R_max / (1 − γ). Both bounds are exponentially
small in n; both are standard (Sutton & Barto §7.1) and need no new
assumption.

Honesty note on the regime: with γ = 0.99 the decay γ^n is mild (γ³ ≈ 0.97),
so we do NOT claim exponential bias compression at this γ. The module's
claimed effect is (i) the boundedness above — the delayed physical
consequence (queue buildup, congestion propagation) enters the target as
*actual observed rewards* rather than as bootstrap approximations, giving
exact credit assignment over n decision steps; and (ii) variance reduction
of the target, the standard bias–variance trade-off of multi-step returns.
Both are verified empirically by the n-step ablation (same seeds, paired).

**Theorem 10 (noise curriculum: privacy monotonicity + utility bound).**
The curriculum σ(t) = σ*·(1 + (mult − 1)·max(0, 1 − t/T)) is non-increasing
from mult·σ* to σ*, where σ* is the calibrated deployment scale.

*Privacy.* Because σ(t) ≥ σ*, each training-time query satisfies ε(t) =
Σ_j Δ_j / σ_j(t) ≤ ε* (stronger privacy during training); the deployment ε*
is a conservative bound for the whole run, and the RDP/Laplace accounting
uses the actual per-step σ(t). The monotonicity is exact and parameter-free.

*Utility.* By Theorem 5, the per-step critic perturbation error is ≤
L_Q·σ(t); the time-averaged bound over training is ≤ L_Q·σ*·(mult+1)/2, and
at deployment the noise is σ*, so the asymptotic utility bound equals the
fixed-σ* case. The curriculum does not claim to beat fixed σ* asymptotically;
its stated effect is stronger training-time regularization (larger DP noise)
with an empirical speed/regularity benefit verified by the ablation.

**Lemma (physics-consistency head).** The multi-task critic loss
L = L_main + 0.1·L_aux, where L_aux predicts φ(s') from (φ(s), a) through
the auxiliary head, is the standard multi-task composite. At points where
the physical transition law factors through the features (queue balance,
BPR, DistFlow — the coupling physics), the auxiliary residual at the
optimum is regression capacity rather than structural error; the small
weight λ = 0.1 keeps the auxiliary gradient from dominating the main loss.
We make no asymptotic claim for the head — it acts as an empirical
regularizer on the physical manifold, evaluated by the ablation.

**Honest limits (stated explicitly, per R3#3 "convergence proof avoids the
core difficulties").** Joint multi-agent training with concurrently adapting
actors is non-stationary; we do NOT claim a convergence theorem for the joint
training process. We claim: (i) fixed-policy contraction (Thm 6), (ii) the
per-step value error is measured and bounded (Thm 4), (iii) the DP
perturbation cost is measured and bounded (Thm 5), (iv) the safety layer is
non-biasing inside the feasible set (Thm 7), and (v) the empirical evaluation
(multi-seed, t-tests) verifies the achieved performance. This is the honest
scope: strong privacy guarantees (Thm 1–3, parameter-free), measurable
approximation bounds (Thm 4–5), standard stability results where they apply
(Thm 6), and empirical verification where theory would be speculative.

## 5. What would falsify the approach (and how we check)

- If the measured ε_feat were large (> 5% of the reward scale), the features
  would be insufficient → we report it.
- If the measured L_Q · σ were comparable to the PIP-vs-CTDE gap, the DP
  noise would explain the gap → the dp_scale sweep (privacy–utility curve)
  isolates exactly this.
- If PIP-SAC with dp_scale=0 were not statistically better than Independent,
  the architecture (not the noise) would be the problem → t-tests across
  seeds.
- If PIP-SAC+modules (PBRS + curriculum + n-step + phys-head) were not
  statistically better than base PIP-SAC on the same seeds, the modules'
  stated effects are falsified → paired ablation, reported module by module.
- If PBRS reversed the method ordering (e.g. Independent beating PIP), the
  potential would be covering the true reward signal rather than shaping it
  → check Φ's scale against the reward scale (reported).
- If the n-step variant changed the converged welfare beyond the paired
  noise, the n-step bias claim is wrong → same-seed n=3 vs n=1 comparison.
- If the DP-noise curriculum's deployment performance exceeded the fixed-σ*
  bound substantially, the utility analysis is missing a mechanism →
  reported as a finding, not hand-waved.
