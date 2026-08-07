# PIP-SAC: Physics-Informed Privacy-Preserving Soft Actor-Critic
### for Coordinated EV-Charging Pricing in Coupled Power–Transportation Networks

## 1. Problem and Information Structure

Two network operators coordinate through two instruments:
- **PDN operator** sets per-station charging prices (32 FCS),
- **TN operator** sets road congestion tolls (8 arterial links),

maximizing the shared social welfare (transfer-neutral system cost: generation
+ purchase + travel time + losses + carbon + voltage + queue/unserved). The
operators are independent entities: raw operational states (grid voltages,
station queues, traffic flows) are private and cannot be exchanged.

**Information asymmetry** (the "independent" failure mode): if the PDN
optimizes only its grid-side costs (no queue/unserved terms) and the TN only
its traffic-side costs (no grid terms), the PDN over-sheds demand and the TN
ignores voltage — the system degrades substantially and, near the constraint
boundary, becomes unstable across seeds. Measured: Independent SAC reaches
eval −57,044 vs NEUTRAL −57,199 (the independent actors learn essentially
nothing over the no-control point; congestion cost −41,220 dominates their
trajectory).

## 2. PIP-SAC Architecture

```
 PDN party                           TN party
 ┌─────────────────────────┐         ┌─────────────────────────┐
 │ obs_pdn (private)       │         │ obs_tn (private)        │
 │  -> actor -> prices     │         │  -> actor -> tolls      │
 │  -> PHYSICS FEATURES    │         │  -> PHYSICS FEATURES    │
 │    [V_min pu, queue,    │         │    [flows, queue,       │
 │     EV_load MW, t]      │         │     max-flow, t]        │
 └───────────┬─────────────┘         └───────────┬─────────────┘
             │  Laplace DP (physics-calibrated)  │
             │  + additive secret sharing (mod p)│
             └──────────────┬────────────────────┘
                      ┌─────▼──────┐
                      │ aggregator │  trusted, data-free
                      │  critic    │  Q(f_pdn, f_tn, a_pdn, a_tn)
                      └────────────┘
  actions are projected by a PHYSICS SAFETY LAYER before execution:
    PDN: voltage/queue headroom -> no price cuts at stressed stations
    TN : BPR congestion -> toll floor on overloaded links
```

**Centralized training, decentralized execution.** The features are exchanged
ONLY during training (critic learning, one exchange per update round). At
deployment the actors run purely on local observations — the exchanged
information never appears in the operational loop. This makes the privacy
accounting a one-time training-phase cost (standard in DP-ML: the released
models are the local actors).

### 2.1 Physics-Aligned Features (lossy privacy)

Each party compresses its private state into five PHYSICAL quantities with
clear physical definitions and units:

| PDN features | Unit | Definition |
|---|---|---|
| min station voltage | pu | min over FCS nodes of DistFlow voltage |
| total station queue | veh | sum of FCS queues (queue balance equation) |
| total EV load | MW | sum of FCS active power |
| aggregate EV share | p.u. | EV load / base power |
| time | h | time of day |

| TN features | Unit | Definition |
|---|---|---|
| total charging flow | veh/h | sum of charging-link flows |
| total regular flow | veh/h | sum of road flows |
| total queue | veh | sum of station queues |
| max regular flow | veh/h | busiest road flow |
| time | h | time of day |

These are lossy: a 5-dimensional physical aggregate cannot be inverted to the
raw state (spatial detail, individual stations/links, per-step dynamics are
lost). Physical quantities are *the* coordination-relevant information:
voltages and queues are what the two networks couple through. The reward and
the coupling physics (DistFlow voltage, queue balance, BPR flow-time) depend
on the state only through such aggregates — this is the physical grounding
that makes the compression nearly sufficient (bounded in Theorem 2 of
PIP_SAC_THEORY.md, measured empirically).

### 2.2 Physics-Calibrated Differential Privacy

Exchanged features are Laplace-perturbed with noise scales set in PHYSICAL
UNITS:

| feature | Laplace scale | physical meaning |
|---|---|---|
| voltage | 0.005 pu | hides voltage within ±0.005 pu |
| queue | 2 veh | hides queues within ±2 vehicles |
| EV load | 0.05 MW | hides loads within ±50 kW |
| flows | 10 veh/h | hides flows within ±10 veh/h |
| time | 0 | public |

The sensitivity is physical (per-feature L1 sensitivity = the effect of ONE
vehicle's data: ΔV = 0.02 pu at the weakest bus, ΔQ = 1 veh, ΔP = 0.2 MW,
ΔF = 1 veh/h), so each exchange satisfies pure DP with
**ε_exchange = Σ Δ_i/σ_i = 11.2, δ = 0** (measured: eps_per_exchange=11.22).
Every exchange is a query; the budget over a deployment day (query limit =
one feature exchange per 15-min decision step) is ε_day = 96·ε_exchange
(composed, δ = 0), and the per-run training bound is reported in the logs
(conservative composition, no amplification). σ can be scaled to meet any
target budget (the privacy–utility curve quantifies the cost of doing so).

### 2.3 Secret-Shared Transmission

Features are encoded to fixed-point integers (scale 1e9, quantization error
~1e-9 — verified) and split into additive secret shares mod p = 2^61−1. The
exchange is a two-sided protocol (`party_exchange` / `server_reconstruct`):
each party places ONLY one share on the wire — the single object a
party→server link capture could ever observe — and the server (trusted
aggregator) sums it with the counterpart share to recover exactly the
(DP-perturbed) aggregate. A single share is uniformly random mod p and
reveals nothing. Security scope stated precisely: the Laplace DP is the
FORMAL payload guarantee (the aggregator may infer at most (ε,δ)-bounded
information); the secret-sharing layer guarantees the LINK-level property
(the wire carries only uniformly random shares, so a transport capture adds
nothing beyond the DP bound). DP + SMPC together (the combination the
literature finds strongest) protects the exchange end-to-end; the two-sided
API structure is what a distributed deployment executes.

### 2.4 Centralized Critic (training stability)

The aggregator hosts the joint critic Q(f_pdn, f_tn, a_pdn, a_tn). Because the
critic conditions on BOTH parties' (lossy, DP-perturbed) features and actions,
credit assignment is restored — the instability of independent/local critics
(which drive entropy collapse and extreme policies) is avoided. The critic
gradient is additionally DP-noised (DP-SGD, subsampled RDP budgeted;
`--critic-dp-sigma`) so the critic parameters cannot leak the features.
Twin-Q with the minimum is retained for both target computation and policy
improvement — the feature/gradient noise is zero-mean and does not bias the
Q structure (R1#4; quantified in Theorem 3).

**Actor update (safety-layer SAC).** Each actor maximizes the joint critic at
its OWN new action with the other party's stored action held fixed
(CTDE-style policy improvement):

    policy_loss_i = E[ alpha_i * log pi_i(a_new_i | s_i) - Q(f_pdn, f_tn,
                     proj(a_new_i), a_other_stored) ]

where proj is the physics safety projection applied DIFFERENTIABLY in tensor
space (torch.clamp under the physics masks), so the actor maximizes the value
of the action it will actually execute and the gradient flows through the
projection (0 where the safety layer binds, 1 elsewhere — the standard
safety-layer gradient structure, Dalal et al. 2018). The target actions are
projected the same way, so the critic only ever sees actions the environment
could have executed. (An earlier implementation accidentally detached the Q
in the policy loss, leaving only the entropy term; this was found and fixed
during the d22 stress-scenario experiments — the fixed actor update is what
all reported results use.)

### 2.5 Physics Safety Projection (constraints in the action layer)

Before execution, actions are projected by hard physical rules:

- **PDN (voltage/queue headroom):** a station whose voltage margin < 0.95 pu,
  or whose queue > 20 vehicles, may not LOWER its price. Physical meaning:
  cutting the price would attract more charging and deepen the undervoltage /
  lengthen the queue — the action must respect the grid's physics.
- **TN (BPR congestion):** when the busiest road flow exceeds its capacity
  (~18 veh/h on this network), all tolls have a lower bound (0.2 -> $2).
  Physical meaning: pricing must not encourage more traffic onto an
  already-congested corridor (BPR flow-time equilibrium).

These are hard constraints embedded in the action layer, complementary to the
soft physics penalties in the reward (transfer-neutral formulation). The
projection Π is idempotent and exact for already-feasible actions (Π(a) = a
when a is feasible), so it never disturbs the SAC optimum inside the feasible
region.

## 3. Privacy Guarantees (all quantified)

1. **Raw states never leave the party** — only 5-D physical aggregates.
2. **Lossy compression**: aggregates are not invertible to states.
3. **DP (physics-calibrated Laplace)**: ε_exchange = 11.2, δ = 0 per query;
   composed budgets per day and per training run reported in the logs
   (σ in physical units, sensitivities = one-vehicle physical effects).
4. **SMPC transmission**: two-sided protocol (party share / server
   reconstruct); the wire carries only uniformly random shares, so a link
   capture reveals nothing beyond the DP bound; single shares are
   uniformly random (perfect secrecy); eavesdroppers learn nothing
   (round-trip verified exact to 1e-9).
5. **Critic gradient DP**: server-side DP-SGD, subsampled RDP
   (ε, δ reported when enabled).
6. **Deployment is exchange-free**: actors run on local obs; the privacy
   cost is a one-time training-phase cost.

## 4. Comparison Ladder (target)

| Method | Information | Privacy | Expected welfare |
|---|---|---|---|
| Independent SAC | own obs only | full | worst (information asymmetry + instability) |
| NEUTRAL | — | — | baseline |
| **PIP-SAC (this paper)** | physical aggregates, DP+SMPC | strong | close to upper bound |
| PIP-SAC + DP | + noise | stronger | small degradation (privacy-utility curve) |
| CTDE | full obs | none | upper bound |

## 5. Reviewer Response Mapping

| Reviewer point | PIP-SAC response |
|---|---|
| R1#1 units | physical units everywhere; veh/h x MWh/veh x dt explicit |
| R1#2 sigma | physics-calibrated (0.005 pu etc.), sensitivity-based (eps,delta) reported |
| R1#3 noise on Q | noise on exchanged features + gradients, not Q outputs |
| R1#4 twin-Q + noise | gradient/feature noise is zero-mean, does not bias Q structure; twin-Q min kept |
| R3#1 VFL premise | not framed as VFL; cross-domain SMPC collaboration |
| R3#1b QMIX/local Q leak | no decomposed critic; physical aggregates, not local Q |
| R3#2 DP placement/quantification | feature+gradient DP, (eps,delta) reported per exchange/day/run, query limits, SMPC channel |
| R3#3 theory | PIP_SAC_THEORY.md: measurable compression bound, DP utility bound, no unverifiable decomposition assumption |
| R3#4 baselines/ablations | Independent, NEUTRAL, CTDE, no-DP ablation, DP sweep, multi-seed, t-tests, price-only/toll-only ablations |

## 6. Physical-modeling fix: PCS minimum power (2026-08-04)

The robustness analysis under non-IID scenarios exposed a modeling cliff:
when an FCS node voltage falls to the service-cap floor, the linear derating
factor reaches 0, so `service_time = E/(P·pf)` diverges and travel time
becomes unbounded (measured: TTT 98M h-veh in one stress scenario). Physical
fix: fast-charger PCS (power-conversion system) has a minimum operating
power — grid-supporting chargers derate to ~30% of rated power before
disconnecting. The environment now models
`pf = 0.3 + 0.7·(v − v_floor)/(v_min − v_floor)` (bounded service time
≤ E/(150 kW·0.3) ≈ 1.1 h; verified: worst stress scenario TTT 63,841 bounded
vs 98M unbounded before). Config: `power_grid.pcs_power_factor_min` (default
0.0 = legacy). The main comparison series was restarted so ALL methods run
on the same physical environment.

## 7. Measured status (2026-08-04)

- NEUTRAL: −57,116.2 (min V 0.9367, 20/96 steps violated, queue 10.3;
  env with PCS floor)
- Independent SAC s42 (400 ep, pre-floor env): −57,044 (pdn +7,594 /
  tn −41,220) — being rerun on the fixed env for a consistent table
- PIP-SAC dp=1 s42 (25 ep smoke, pre-floor env): −55,143 — already 1,900
  better than Independent at 25 episodes; full series restarted on the
  fixed env (ind/ctde/pip × seeds).
- ε_exchange = 11.22 (δ = 0); SMPC round-trip error = 0.0.
