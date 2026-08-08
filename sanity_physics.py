"""Sanity check for Option 1 (physics-parameterized policies): can a FIXED-
coefficient physics-formula policy beat neutral by a healthy margin? If yes,
the formula family is expressive enough to build the RL around (actor learns k).

PDN (price offset per station): raise price where voltage is low / queue long.
    offset_s = K_v * ( max(0,(0.95 - V_s))/0.05  +  min(q_s/20, 1) )   [$]
TN (toll per toll-link): first-best BPR externality.
    toll_j   = K_t * (v_j/c_j)^4 * VOT * t0_j                         [$]
Both mapped back into the env's [-1,1] action space. Sweep (K_v, K_t)."""
import copy, sys, numpy as np, yaml
from src.environment.coupled_env import CoupledEnvironment

cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config/config_scalability_d22.yaml"
cfg = yaml.safe_load(open(cfg_path))
cfg["power_grid"]["station_observations"] = True
VOT = cfg["reward"].get("value_of_time", 5.0)

def make_env():
    return CoupledEnvironment("data/scalability_data", copy.deepcopy(cfg))

e0 = make_env(); tn0 = e0.traffic_network
TOLL_IDS = list(tn0.toll_link_ids)
PD = e0.get_pdn_action_dim(); TA = e0.get_tn_action_dim()
print(f"PD={PD} TA={TA} VOT={VOT} toll_links={TOLL_IDS}")

def physics_actions(obs_pdn, env, K_v, K_t):
    st = np.asarray(obs_pdn[5:], dtype=np.float64).reshape(PD, 5)
    V, q = st[:, 1], st[:, 4]
    v_def = np.maximum(0.0, 0.95 - V) / 0.05
    q_press = np.minimum(q / 20.0, 1.0)
    pa = np.clip(K_v * (v_def + q_press) / 20.0, -1.0, 1.0).astype(np.float32)
    tn = env.traffic_network
    ta = np.zeros(TA, dtype=np.float32)
    for j, lid in enumerate(TOLL_IDS):
        v = float(tn.current_flows.link_flows[lid])
        c = float(tn.links[lid].capacity) or 1.0
        t0 = float(tn.links[lid].free_flow_time)
        ta[j] = float(np.clip(K_t * (v / c) ** 4 * VOT * t0 / 5.0, 0.0, 1.0))
    return pa, ta

def run_day(K_v, K_t):
    env = make_env()
    obs_pdn, obs_tn = env.reset()
    tot = 0.0; info = None
    for _ in range(96):
        pa, ta = physics_actions(obs_pdn, env, K_v, K_t)
        obs_pdn, obs_tn, r, done, info = env.step(pa, ta)
        tot += r
        if done: break
    rc = info["reward_components"]; tq = info["traffic"]
    return tot, rc, tq

# neutral baseline
n_tot, _, _ = run_day(0.0, 0.0)
print(f"\n{'K_v':>5} {'K_t':>5} {'reward':>10} {'vs neutral':>11} {'travelCtrl':>10} {'vviol':>6} {'queue':>6}")
print(f"{'--':>5} {'--':>5} {n_tot:>10.0f} {'(neutral)':>11}")
best = (n_tot, 0, 0)
for K_v in [0.0, 5.0, 10.0, 20.0, 40.0]:
    for K_t in [0.0, 0.5, 1.0, 2.0, 4.0]:
        tot, rc, tq = run_day(K_v, K_t)
        d = tot - n_tot
        if tot > best[0]: best = (tot, K_v, K_t)
        print(f"{K_v:>5.0f} {K_t:>5.1f} {tot:>10.0f} {d:>+11.0f} "
              f"{rc['travel_cost']:>10.0f} {rc['voltage_violation']:>6.0f} "
              f"{tq.get('total_queue_vehicles',0):>6.0f}")
print(f"\nBEST: K_v={best[1]} K_t={best[2]} reward={best[0]:.0f} "
      f"(vs neutral {best[0]-n_tot:+.0f}; CTDE ref ~ +3650)")
