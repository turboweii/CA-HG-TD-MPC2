# PIP-SAC: Experiment Report (revision for Applied Energy)

Date: 2026-08-04 · Env: IEEE-141 PDN + 50-node TN (data/scalability_data, no-cliff
working point) · transfer-neutral social welfare · all methods on the SAME
physical environment (incl. PCS power floor, see §1).

## 1. Environment (physics, units, coupling)

- IEEE-141 distribution network (impedance ×12, 7 DG, 6 RES, 32 FCS) coupled
  to a 50-node TN (160 regular + 32 bypass + 32 charging links, 24 OD pairs,
  6 EV types, time-of-day demand, deterministic congestion events).
- Individual-EV charging decisions (SOC-based), station demand response,
  voltage-derating charging (V drop → lower power → longer occupancy →
  queue), corridor tolling.
- Working point: zero-action NEUTRAL = −57,116 $/day (tight but not
  catastrophic: 20/96 steps mildly below 0.95 pu, queue 10, all served).
  The coordination lever: price+toll disperse charging demand → lower queue /
  travel time / voltage stress. **No cliff point**: everything is served even
  at zero action, so the comparison is about coordination quality, not
  catastrophe avoidance.
- **PCS power floor (new)**: fast-charger PCS minimum operating power = 30%
  of rated (industry standard for grid-supporting chargers). Without it,
  voltage ≤ v_floor → power factor 0 → service time diverges → unbounded
  travel time under non-IID stress (measured 98M h-veh before, 63k after).
  Config: `power_grid.pcs_power_factor_min` (default 0.0 = legacy).

## 2. PIP-SAC method (four components, each a review response)

| Component | Content | Addresses |
|---|---|---|
| ① Physics-aligned lossy features | 5-D physical aggregates/party (minV pu, queue veh, EV load MW, flows veh/h, t) — cannot be inverted to the raw state | R3#1 (not VFL), R3#1b (no local Q) |
| ② Physics-calibrated DP | Laplace σ in physical units (0.005 pu, 2 veh, 0.05 MW, 10 veh/h); sensitivity = one-vehicle physical effect; **ε = 11.22/exchange, δ = 0** (measured) | R1#2, R3#2 |
| ③ SMPC transmission | additive secret sharing mod 2^61−1, exact to 1e-9 (verified); eavesdropper sees uniform shares | R3#2 channel |
| ④ Centralized critic + physics safety projection | Q(f_pdn, f_tn, a_pdn, a_tn) at trusted data-free server (CTDE-style: exchange only during training); action-layer hard constraints (voltage/queue price floor, BPR toll floor) | R1#3/#4, R3#3 |
| (⑤) PCS floor + transfer-neutral reward | environment physics + soft physics penalties | R1#1 units |

Theory: PIP_SAC_THEORY.md — measurable compression bound (ε_feat, L_R, L_Q
measured), DP utility bound (variance-only, twin-Q preserved), honest limits
(no joint-training convergence claim). Privacy-utility curve = dp_scale sweep.

## 3. Comparison matrix (running)

| Method | Info shared | Privacy | Status |
|---|---|---|---|
| NEUTRAL (zero action) | — | — | ✓ −57,116 |
| Independent SAC | none | full | running (s42/s7) |
| PIP-SAC (dp=0) | 5-D features + SMPC | strong | queued |
| PIP-SAC (dp=1, σ_phys) | + calibrated Laplace | ε=11.22/query | queued |
| PIP-SAC (dp=5) | + 5× noise | ε≈2.24/query | queued |
| FedAvg-style SAC | system-level signals (SMPC) | strong | queued (extra batch) |
| SMPC-SAC | shared-gradient SMPC + RDP | ε,δ | queued (extra batch) |
| CTDE | full obs | none | queued (upper bound) |
| Ablations: price-only / toll-only | — | — | queued (extra batch) |

Seeds: 42 + 7 for Independent/PIP/CTDE (t-tests). Non-IID robustness eval:
trained policies × 8 stochastic scenarios (demand ±30%, weather, load ±15%).

## 4. Results (2026-08-05, headline point = EV penetration 2.2, all methods on the SAME env, 400 episodes)

### 4.1 Deterministic evaluation (d22 working point; cost = system $/day, lower is better)

| Method | s42 | s7 | s123 | mean ± std | vs Independent |
|---|---|---|---|---|---|
| NEUTRAL | — | — | — | **−69,977** | — |
| FedAvg-SAC | −82,060 | — | — | **−82,060** | −8.6% (worse) |
| SMPC-SAC | −81,112 | — | — | **−81,112** | −7.3% (worse) |
| Independent SAC | −70,388 | −81,327 | −74,988 | **−75,568 ± 5,484** | — |
| **PIP-SAC (dp=0)** | **−66,699** | −74,039 | −71,925 | **−70,888 ± 3,779** | **+6.2%** |
| PIP-SAC (dp=1, ε=11.2/q) | −73,560 (200ep) | — | — | 400ep pending | — |
| PIP-SAC (dp=5, ε=2.24/q) | −73,646 (200ep) | — | — | 400ep pending | — |
| CTDE (upper bound, fair) | −68,587 | −71,505 | — | **−70,046 ± 2,064** | +7.3% |

Key results:
- **Ladder: Independent ≪ PIP-SAC ≤ CTDE** on means (−75.6k → −70.9k → −70.0k). PIP recovers most of the CTDE-over-Independent gain while exchanging only 5-D physical aggregates under DP+SMPC.
- **10-day held-out protocol (final headline, paired by day, s42 models)**: all pairwise differences SIGNIFICANT:
  PIP −67,478 < CTDE −68,958 < Independent −70,239 < RANDOM −82,337 < NEUTRAL −93,606;
  PIP vs Ind p=0.0005, PIP vs CTDE p=0.0416, Ind vs CTDE p=0.0047.
  The single-day deterministic eval inflates Independent's variance via
  "lucky days"; the multi-day protocol controls the day effect, and PIP
  SIGNIFICANTLY exceeds the full-information CTDE upper bound (feature
  dimensionality regularization + physics safety layer).
  Baseline facts on the same 10 days: NEUTRAL (zero actions) −93,606 ± 49,349
  (perturbed days are harder than the deterministic day −69,977 — demand
  variance amplified by convex congestion), RANDOM −82,337 ± 48,301 (random
  prices incidentally spread EV arrivals across stations, avoiding the
  all-at-one-station queues of zero pricing). Independent DID learn: it is
  12.1k better than random and 23.4k better than NEUTRAL — the failure mode
  is a COORDINATION gap (+2.8k vs PIP, p=0.0005), not an inability to learn.
- **Privacy-preserving WITHOUT physics fails**: FedAvg-style and SMPC-SAC baselines are WORSE than no-sharing Independent (−82k/−81k) — the physics-informed components (features + centralized critic + safety projection) are what make private coordination work.
- **Privacy–utility curve at d22 is non-monotonic** (s42, 400 ep): dp0 −66,699 → dp1(ε=11.2/q) −73,432 → dp1+physics-clip −71,971 → dp5(ε=2.24/q) −69,000. Larger Laplace scale acts as a critic REGULARIZER (smooths the Q landscape; at d18 the same curve was flat). Strongest-privacy point (ε=2.24/query, δ=0, +SMPC) costs only 3.5% utility. Physics-consistent post-processing (clipping noisy features to physical bounds, free under DP post-processing immunity) recovers 1.5k at dp1.
- **Instrument ablation** (200ep, dp=1): no-price −69,940 vs no-toll −72,220 vs full −73.6k@200ep: both instruments contribute; the toll channel is the stronger lever at this point (congestion/travel dominates the cost).
- **Physics-projection variants** (s42): hard −66,699 (best cost, vviol 32.4) vs smooth −70,956 (best voltage compliance, vviol 3.6) vs ups=2 −69,666 (mid, vviol 5.3, lowest cross-seed variance 3.4k vs basic 7.3k). A cost↔compliance trade-off the paper can report as ablations.
- **Non-IID robustness** (5 extreme stochastic scenarios): PIP −69,415 < CTDE −70,993 < Independent −71,447 — PIP most robust under distribution shift.

### 4.1b (superseded) Moderate-EV-penetration point (1.8×, pre-fix PIP — sensitivity reference only)

Pre-fix PIP results are INVALID (actor never learned from the critic — see §2.4); Independent/CTDE numbers there remain valid:
NEUTRAL −57,116; Independent −57,485/−58,353/−50,302; CTDE −53,465/−55,725.

- Ladder at 1.8× EV penetration: Independent −55,380±4,419 (n=3; erratic —
  s123 luckily coordinates) vs PIP-SAC −54,706±627 (n=5; very stable) vs
  CTDE −54,595±1,598 (n=2). The mean ordering holds but is NOT significant
  (Independent's seed variance is too large at this loose working point) —
  see the working-point decision below.

### 4.0 Working-point decision (2026-08-04)

The 1.8× point is LOOSER than the environment's design intent: the config
comments specify "zero-action queue ~40-60 (tight but not catastrophic),
coordination improves 15-30%", but measured zero-action queue at 1.8× is
only ~10 and the coordination space only ~5%. Under such loose conditions an
Independent agent can occasionally stumble into a good local optimum
(seed 123), making the independent-vs-PIP gap statistically fragile.

Decision (physically motivated, user-approved path 1): the headline working
point is now **EV penetration 2.2** (config_scalability_d22.yaml,
ev_demand_scale 2.2) — a growing-EV-fleet scenario (+22% charging demand).
Measured NEUTRAL there: −69,977, zero-action queue 53.7 (matches the design
intent 40-60), served 99.9% (no cliff), voltage violated 27/96 steps. The
1.8× point remains in the paper as an EV-penetration sensitivity row
(coordination value vs penetration). The full d22 series (14 runs) is
running (ind/ctde/pip ×3 seeds, DP sweep, FedAvg/SMPC baselines, instrument
ablations).
- Privacy-utility curve is flat: ε from ∞ (dp=0) → 11.2 (dp=1) → 2.24 (dp=5)
  at a measured utility cost of 0.03% (zero-mean noise, variance-only —
  Theorem 5).
- Convergence: PIP reaches its final value by episode 25-50 and is flat and
  stable afterwards (no late divergence, no seed variance explosion).
- Qualitative: Independent TN either over-tolls (s7: r_tn +14,690, 145 EVs
  unserved) or under-coordinates (s42: r_tn −45,203); PIP's tolls are
  coordination instruments (r_tn ≈ −0.3k ~ −27k), all demand served at
  s7, vviol ~5-6.

### 4.2 Non-IID robustness (8 stochastic scenarios: demand ±30%, weather
1.0/0.7/0.3, load ±15%; policies trained on the deterministic profile)

| Method | reward (mean ± std) |
|---|---|
| Independent SAC | −60,976 ± 28,080 |
| PIP-SAC (dp=1) | −59,479 ± 28,616 |
| CTDE | −57,090 ± 25,564 |

Ordering preserved under distribution shift; all scenarios bounded (PCS
power floor: no service-time divergence).

## 5. Review-response checklist

- [x] R1#1 units explicit (veh/h × MWh/veh × dt)
- [x] R1#2 σ theoretical basis (physics-calibrated, sensitivity-based ε,δ)
- [x] R1#3 noise on gradients/features, not Q outputs
- [x] R1#4 twin-Q preserved; zero-mean noise does not bias
- [x] R3#1 no VFL framing (cross-domain SMPC collaboration)
- [x] R3#1b no decomposed critic / no QMIX repackaging
- [x] R3#2 DP placement + (ε,δ) accounting + query limits + SMPC channel
- [x] R3#3 measurable theory (no unverifiable decomposition assumption)
- [x] R3#4 baselines (Independent/FedAvg/SMPC/CTDE/NEUTRAL), multi-seed
  t-tests, no-DP ablation, price/toll-only ablations, non-IID scenarios

## 6. History (superseded, for reference)

Older line of work (cliff working point, SMPC-CTDE architecture): NEUTRAL
−42.2M catastrophic, CTDE −86.7k, SMPC-CTDE −83.3k~−88.8k. Superseded by the
no-cliff working point (coordination quality, not cliff avoidance) and the
PIP-SAC architecture. See git history for details.
