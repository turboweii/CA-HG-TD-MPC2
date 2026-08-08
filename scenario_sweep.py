"""Scenario working-point sweep: measure the NEUTRAL cost structure under
candidate realistic stress variants (no RL, fast). Goal: pick a working point
where the coordination lever is BIG — high controllable-delay share, real
stress (queues, voltage) — but not exploding (BPR cap active).

Each variant = d22 + deltas:
  A: d22 as-is (reference)
  B: VOT 15
  C: B + ev_demand_scale 2.6
  D: C + capacity_scale 1.0
  E: D + evening peak 2.0 (demand_curve 17-20 segment)

Usage: python3 scenario_sweep.py
"""
import copy
import numpy as np
import yaml

from src.environment.coupled_env import CoupledEnvironment

BASE = "config/config_scalability_d22.yaml"
DATA = "data/scalability_data"

VARIANTS = {
    "A_d22_ref": {},
    "B_vot15": {"reward": {"value_of_time": 15.0}},
    "C_ev26": {"reward": {"value_of_time": 15.0},
               "traffic": {"ev_demand_scale": 2.6}},
    "D_cap10": {"reward": {"value_of_time": 15.0},
                "traffic": {"ev_demand_scale": 2.6, "capacity_scale": 1.0}},
    "E_peak20": {"reward": {"value_of_time": 15.0},
                 "traffic": {"ev_demand_scale": 2.6, "capacity_scale": 1.0,
                             "demand_curve": [[0, 0.35], [7, 1.8], [10, 1.0],
                                              [17, 2.0], [20, 0.6], [24, 0.35]]}},
}


def apply(cfg, deltas):
    c = copy.deepcopy(cfg)
    for sec, kv in deltas.items():
        for k, v in kv.items():
            c[sec][k] = v
    return c


def run_day(cfg):
    cfg["power_grid"]["station_observations"] = True
    env = CoupledEnvironment(DATA, cfg)
    obs_pdn, obs_tn = env.reset()
    tot = 0.0
    sums = {}
    max_q = 0
    for _ in range(96):
        a_pdn = np.zeros(env.get_pdn_action_dim(), dtype=np.float32)
        a_tn = np.zeros(env.get_tn_action_dim(), dtype=np.float32)
        obs_pdn, obs_tn, r, done, info = env.step(a_pdn, a_tn)
        tot += r
        rc = info["reward_components"]
        for k in ["travel_cost", "total_gen_cost", "power_loss_cost",
                  "carbon_cost", "voltage_violation", "toll_revenue",
                  "ev_charging_revenue", "controllable_travel_time"]:
            sums[k] = sums.get(k, 0.0) + rc[k]
        max_q = max(max_q, float(np.sum(env.traffic_network.station_queue_vehicles)))
        if done:
            break
    return tot, sums, max_q


def main():
    base = yaml.safe_load(open(BASE))
    print(f"{'variant':>12} {'total':>10} {'travel':>9} {'gen':>8} "
          f"{'loss':>7} {'carbon':>8} {'vviol':>7} {'maxQ':>6} {'ctrlTT':>8}")
    for name, deltas in VARIANTS.items():
        cfg = apply(base, deltas)
        tot, sums, max_q = run_day(cfg)
        real = (sums["travel_cost"] + sums["total_gen_cost"]
                + sums["power_loss_cost"] + sums["carbon_cost"]
                + sums["voltage_violation"])
        print(f"{name:>12} {tot:>10.0f} {sums['travel_cost']:>9.0f} "
              f"{sums['total_gen_cost']:>8.0f} {sums['power_loss_cost']:>7.1f} "
              f"{sums['carbon_cost']:>8.0f} {sums['voltage_violation']:>7.1f} "
              f"{max_q:>6.0f} {sums['controllable_travel_time']:>8.0f} "
              f"| travel share {100*sums['travel_cost']/max(real,1):.0f}%")


if __name__ == "__main__":
    main()
