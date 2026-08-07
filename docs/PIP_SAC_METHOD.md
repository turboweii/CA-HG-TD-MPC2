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
boundary, becomes unstable across seeds.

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
voltages and queues are what the two networks couple through.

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

The sensitivity is physical (L1 sensitivity of each aggregate), so sigma has
physical meaning — answering "why this sigma" (reviewer R1#2) — and the
Laplace mechanism gives a standard (epsilon, delta) guarantee. Each exchange
is a query; the privacy budget is accounted over the training rounds (RDP
composition), with a query limit = one feature exchange per decision step.

### 2.3 Secret-Shared Transmission

Features are encoded to fixed-point integers (scale 1e9, error 0.0) and split
into additive secret shares mod p = 2^61−1. Each party sends one share; the
aggregator sums the shares to recover only the (DP-perturbed) aggregate. A
single share is uniformly random and reveals nothing; an eavesdropper learns
nothing. DP + SMPC together (the combination the literature finds strongest)
protects the exchange end-to-end.

### 2.4 Centralized Critic (training stability)

The aggregator hosts the joint critic Q(f_pdn, f_tn, a_pdn, a_tn). Because the
critic conditions on BOTH parties' (lossy, DP-perturbed) features and actions,
credit assignment is restored — the instability of independent/local critics
(which drive entropy collapse and extreme policies) is avoided. The critic
gradient is additionally DP-noised (DP-SGD, RDP budgeted) so the critic
parameters cannot leak the features.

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
soft physics penalties in the reward (transfer-neutral formulation).

## 3. Privacy Guarantees

1. **Raw states never leave the party** — only 5-D physical aggregates.
2. **Lossy compression**: aggregates are not invertible to states.
3. **DP (physics-calibrated Laplace)**: each aggregate is epsilon-protected;
   epsilon, delta reported per run (RDP accountant over the training rounds).
4. **SMPC transmission**: additive secret sharing; single shares are
   uniformly random; eavesdroppers learn nothing.
5. **Critic gradient DP**: server-side DP-SGD protects the features from the
   critic parameters.

## 4. Comparison Ladder (intended)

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
| R1#2 sigma | physics-calibrated (0.005 pu etc.), (eps,delta) reported |
| R1#3 noise on Q | noise on exchanged features + gradients, not Q outputs |
| R1#4 twin-Q + noise | gradient/feature noise does not bias Q structure; twin-Q min kept |
| R3#1 VFL premise | not framed as VFL; cross-domain SMPC collaboration |
| R3#1b QMIX/local Q leak | no decomposed critic; physical aggregates, not local Q |
| R3#2 DP placement/quantification | feature+gradient DP, RDP (eps,delta) accounting, query limits |
| R3#3 theory | [theory: feature-compression Q error bound; DP utility loss bound] |
| R3#4 baselines/ablations | Independent, CTDE, no-DP ablation, DP sweep, multi-seed, t-tests |
