# Round-2 options (contingency, only if round-1 results are insufficient)

Trigger conditions:
- R2-A if PIP (dp=0) is NOT statistically better than Independent (t-test p ≥ 0.05)
  → architecture problem → feature enrichment.
- R2-B if PIP (dp=1) degrades >3% vs PIP (dp=0) → noise too strong for the
  critic → noise schedule / fewer exchanged channels.
- R2-C if PIP-to-CTDE gap is large (>5%) → feature insufficiency → enrich.
- R2-D always: strengthen the Physics-Informed story for AE.

## Option 1: Physics-parameterized policies (first-best congestion pricing)

Theory: the marginal external cost of one extra vehicle on a BPR link is
dT/dv = t0·α·β·(v/c)^β = t0·0.6·(v/c)^4 (with α=0.15, β=4). First-best
congestion pricing sets toll = VOT × dT/dv — i.e. the physically correct toll
is PROPORTIONAL TO (v/c)^4.

Change: TN actor outputs only 8 coefficients k_j; the executed toll is
toll_j = k_j · (v_j/c_j)^4 · VOT · t0_j (clipped to [0, toll_max]). The policy
structure IS the pricing formula; the RL learns the coefficients. Same for
PDN: price offset_s = k_s · (1 − V_s/0.95) (price reacts to the voltage
deficit, shadow-price-like), plus a learned base offset. Physical meaning is
built into the action manifold; action space effectively shrinks; noise
sensitivity drops. Privacy unchanged (coefficients are public pricing
parameters). Implement as `--policy-physics` flag in train_pip_sac.py.

Risk: expressiveness loss if the true optimum deviates from the formula
(e.g., tolls needed for queue management, not just congestion). Mitigate:
keep the formula as the dominant term + learned residual.

## Option 2: Feature enrichment (physics-quantity features)

Extend 5-D features with physically meaningful aggregates (still lossy):
- PDN: per-station voltage margin top-3 worst (3 floats) + voltage
  sensitivity ∂V/∂P of the weakest station (1) + queue max/mean (2).
- TN: v/c ratio of the busiest 3 links (3) + total (v/c)^4 congestion
  externality (1) — the exact quantity in the congestion-pricing formula.
- Dims 5 → ~12. σ still physical units; ε accounting per channel.
Risk: more exchanged information; slight privacy cost. The ε report updates
automatically.

## Option 3: Noise curriculum / adaptive budget (fusion w/ adaptive DP)

Start dp_scale=0 (clean), anneal to target over the first 200 episodes
("privacy curriculum"): the critic learns the true coupling first, then
robustifies against noise. Physically framed: the operators trust each other
more as coordination stabilizes. Implementation: schedule dp_scale(ep).

## Option 4: COMA-style counterfactual advantage (MARL fusion)

Server computes per-party counterfactual advantage A_i = Q(shared) − E_{a_i}[Q]
(baseline = mean over the party's sampled actions); the actor loss uses A_i
instead of the raw Q. Reduces variance, addresses "which instrument did what"
credit assignment; privacy: the baseline is computed on features the server
already holds. Fusion: PIP-SAC + COMA advantage.

## Option 5: Environmental physics tuning (path 1)

If the coordination lever is too weak: raise `mu` (congestion weight) or
`ev_demand_scale` slightly, tighten `congestion_cap` — each with a physical
justification (heavier evening-peak EV travel, higher VOT). Only if the
working point turns out to be too easy (all methods ≈ NEUTRAL).

## Option 6: Smooth physics projection (PI-TD3-style, Orfanoudakis et al. 2025)

The current safety projection is a HARD clamp (torch.where + torch.clamp):
the gradient is 0 at the constraint boundary, so when the constraint binds
often (d22: voltage violated ~21 steps, toll floor active) the actor learns
nothing about boundary behavior. PI-TD3 replaces hard ops with smooth
surrogates so gradients flow THROUGH the boundary:

    smooth_step(x, a)   = 0.5 * (1 + tanh(a*x))
    smooth_min(a,b)     = 0.5 * (a + b - sqrt((a-b)^2 + eps))
    smooth_max(a,b)     = 0.5 * (a + b + sqrt((a-b)^2 + eps))
    smooth_clamp(x,l,h) = smooth_min(smooth_max(x,l), h)

Implement in batch_projection's tensor path: replace the torch.where clamp
with smooth_clamp applied under the physics mask (the mask itself stays
hard — it is a physical condition on the state, not on the action). The
projection remains exact inside the feasible region (smooth_max(x, lo) = x
for x > lo) and saturates smoothly at the boundary. Ablation: hard vs
smooth safety layer.

## Option 7: Physics-embedded critic (unrolled DistFlow in the Q network)

The joint critic currently LEARNS voltage behavior from data (needs
sufficient features). Instead, embed the actual grid physics: precompute the
network matrices (K, W) of the DistFlow fixed point from the static
topology and include an unrolled power-flow sub-layer inside JointCritic:

    v0 = 1+0j ; for _ in range(7): v = K @ conj(S/v0) + W ; v0 = v

    S_bus = base load (from features) + EV load per station (from the
    action/features), computed in complex pu. The computed minV / per-station
    voltages then feed the MLP heads (or an auxiliary physics-consistency
    loss: critic predicts Q AND the voltage residual).

Privacy: the aggregator holds only the STATIC network topology (public in
regulated systems), never operational states; the per-station EV load needed
to build S can either come from the existing features (extended) or from an
auxiliary exchange (σ calibrated per-station). This makes the critic's
voltage knowledge EXACT rather than learned — a strong AE "physics-informed
critic" story and a direct answer to feature-sufficiency concerns.

## Decision rule

Await round-1: pip_nc_s42/s7 + ctde + dp sweep. Then:
- Good ladder (Ind < PIP < CTDE, t-test p<0.05, dp gap <3%) → no round-2
  code; add Option-1 as an ablation if time permits (strengthens AE story).
- Weak PIP vs Ind → Options 2 + 4.
- Large PIP-CTDE gap → Option 2 (+ Option 7 if features are the bottleneck).
- Constraint-boundary behavior poor at d22 → Option 6 (smooth projection).
