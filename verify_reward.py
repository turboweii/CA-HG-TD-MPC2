"""Verify P1 controllable-delay reward: print per-day component breakdown."""
import argparse, copy
import numpy as np, yaml
from src.environment.coupled_env import CoupledEnvironment

def load_cfg(p):
    with open(p) as f: return yaml.safe_load(f)

def run_day(env, pa_fn, ta_fn):
    env.reset()
    comps = {}; phys = {"min_v": 1.0, "queue": 0.0, "req": 0.0, "served": 0.0}
    total = 0.0
    for t in range(96):
        po, to, r, done, info = env.step(pa_fn(t), ta_fn(t))
        total += r
        rc = info["reward_components"]; tn = info["traffic"]
        for k, v in rc.items(): comps[k] = comps.get(k, 0.0) + float(v)
        phys["req"] += float(tn.get("required_charging_demand", 0.0))
        phys["served"] += float(tn.get("served_charging_demand", 0.0))
        phys["queue"] = max(phys["queue"], float(tn.get("total_queue_vehicles", 0.0)))
        mv = rc.get("min_voltage_raw", np.nan)
        if np.isfinite(mv): phys["min_v"] = min(phys["min_v"], float(mv))
        if done: break
    return total, comps, phys

def show(label, total, c, p):
    print(f"\n{'='*64}\n{label}\n{'='*64}")
    print(f"TOTAL transfer_neutral reward : {total:>12,.1f} $/day")
    print(f"real_social_cost              : {c.get('real_social_cost',0.0):>12,.1f}")
    print(f"served {p['served']:.0f}/{p['req']:.0f} veh-h | peak queue {p['queue']:.1f} | minV {p['min_v']:.4f}")
    print("  travel (NEW controllable):")
    print(f"    total_travel_time         : {c.get('total_travel_time',0.0):>12,.1f} veh-h")
    print(f"    total_free_flow_travel_time:{c.get('total_free_flow_travel_time',0.0):>11,.1f} veh-h")
    print(f"    controllable_travel_time  : {c.get('controllable_travel_time',0.0):>12,.1f} veh-h")
    print(f"    travel_cost (VOT*control) : {c.get('travel_cost',0.0):>12,.1f} $/day")
    print("  other costs:")
    for k in ["total_gen_cost", "power_loss_cost", "carbon_cost", "voltage_violation"]:
        print(f"    {k:26s}: {c.get(k,0.0):>12,.1f}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config_scalability_d22.yaml")
    ap.add_argument("--data", default="data/scalability_data")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    cfg = load_cfg(a.config); np.random.seed(a.seed)
    pa_dim = CoupledEnvironment(a.data, copy.deepcopy(cfg)).get_pdn_action_dim()
    ta_dim = CoupledEnvironment(a.data, copy.deepcopy(cfg)).get_tn_action_dim()
    env = CoupledEnvironment(a.data, copy.deepcopy(cfg))
    t0,c0,p0 = run_day(env, lambda t: np.zeros(pa_dim,np.float32), lambda t: np.zeros(ta_dim,np.float32))
    show("NEUTRAL", t0, c0, p0)
    rng = np.random.default_rng(7)
    env = CoupledEnvironment(a.data, copy.deepcopy(cfg))
    t1,c1,p1 = run_day(env, lambda t: rng.uniform(-1,1,pa_dim).astype(np.float32),
                            lambda t: rng.uniform(-1,1,ta_dim).astype(np.float32))
    show("RANDOM actions", t1, c1, p1)
    print(f"\nRANDOM - NEUTRAL reward = {t1-t0:>+,.1f}")

if __name__ == "__main__":
    main()
