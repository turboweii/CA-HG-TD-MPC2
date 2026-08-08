"""Pure-physics coupled traffic–power simulator (no RL).

Runs the CoupledEnvironment for a day (96 x 15-min steps) with a fixed action
profile and prints the physical trajectory + system objective. Use this to
verify the environment is physically self-consistent before any controller is
attached.

Usage:
    python simulate.py --config config/config_physical.yaml --action neutral
    python simulate.py --config config/config_scalability_d30.yaml \\
        --scenario train-id#0040          # replay one manifest scenario day
"""
import argparse
import json
import os

import numpy as np
import yaml

from src.environment.coupled_env import CoupledEnvironment


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def make_actions(env, mode, rng):
    pa_dim = env.get_pdn_action_dim()
    ta_dim = env.get_tn_action_dim()
    if mode == "neutral":
        return np.zeros(pa_dim, dtype=np.float32), np.zeros(ta_dim, dtype=np.float32)
    if mode == "random":
        return (rng.uniform(-1, 1, pa_dim).astype(np.float32),
                rng.uniform(-1, 1, ta_dim).astype(np.float32))
    raise ValueError(f"unknown action mode: {mode}")


def run(config, steps, mode, seed, data_dir="data", scenario=None):
    rng = np.random.default_rng(seed)
    env = CoupledEnvironment(data_dir, config, seed=seed, scenario=scenario)
    env.reset()

    traj = []
    total_reward = 0.0
    for t in range(steps):
        pa, ta = make_actions(env, mode, rng)
        po, to, reward, done, info = env.step(pa, ta)
        rc = info.get("reward_components", {})
        tn = info.get("traffic", {})
        # Mean charge energy per EV this step (SOC-dependent individual mean)
        # x station-level price-response factor.
        e_bar = info.get("avg_energy_mwh",
                         config.get("environment", {}).get("coupling_constant", 0.05))
        ev_demand = info.get("ev_demand", np.zeros(1))
        pf = info.get("station_price_factors",
                      np.ones(len(np.atleast_1d(ev_demand))))
        ev_load_mw = float(np.sum(np.asarray(ev_demand) * pf) * e_bar)
        traj.append({
            "t": t,
            # Unclipped worst-case voltage (min_voltage is clipped to 0.95).
            "min_voltage": float(rc.get("min_voltage_raw", np.nan)),
            "max_branch_flow_mva": float(rc.get("max_branch_p_flow", np.nan)),
            "required": float(tn.get("required_charging_demand", 0.0)),
            "served": float(tn.get("served_charging_demand", 0.0)),
            "queue": float(tn.get("total_queue_vehicles", 0.0)),
            "ev_load_mw": ev_load_mw,
            "gen_cost": float(rc.get("local_gen_cost", 0.0)) + float(rc.get("grid_purchase_cost", 0.0)),
            "voltage_violation": float(rc.get("voltage_violation", 0.0)),
            "branch_violation": float(rc.get("branch_violation", 0.0)),
            "reward": float(reward),
        })
        total_reward += reward
        if done:
            break

    return traj, total_reward


def summarize(traj, total_reward):
    import numpy as np
    mv = [s["min_voltage"] for s in traj if np.isfinite(s["min_voltage"])]
    vv = [s["voltage_violation"] for s in traj]
    bv = [s["branch_violation"] for s in traj]
    req = sum(s["required"] for s in traj)
    served = sum(s["served"] for s in traj)
    queue = max(s["queue"] for s in traj)
    print("=" * 64)
    print("Physical simulation summary (one day, 96 steps)")
    print("=" * 64)
    print(f"  total reward (social welfare proxy): {total_reward:.1f}")
    if mv:
        print(f"  min voltage over day: {min(mv):.4f}  (limit 0.95)")
        print(f"  voltage violation > 0 in {sum(1 for v in vv if v > 1e-6)}/{len(traj)} steps")
    print(f"  branch violation > 0 in {sum(1 for v in bv if v > 1e-6)}/{len(traj)} steps")
    print(f"  EV required charging (veh/h sum): {req:.1f}")
    print(f"  EV served charging   (veh/h sum): {served:.1f}  ({100*served/max(req,1e-9):.1f}%)")
    print(f"  peak queue vehicles: {queue:.2f}")
    print("=" * 64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/config_physical.yaml")
    p.add_argument("--data", default="data", help="data directory (data or data/scalability_data)")
    p.add_argument("--steps", type=int, default=96)
    p.add_argument("--action", default="neutral", choices=["neutral", "random"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scenario", default=None, metavar="SCENARIO_ID",
                   help="replay one manifest scenario by id, e.g. "
                        "train-id#0040 (implies --manifest)")
    p.add_argument("--manifest", default="data/scenarios/manifest_d30.jsonl",
                   help="manifest used by --scenario")
    p.add_argument("--save", default=None, help="save trajectory JSON to this path")
    args = p.parse_args()

    cfg = load_config(args.config)
    scenario = None
    if args.scenario:
        from src.environment.scenario import load_manifest
        manifest = load_manifest(args.manifest)
        for sc in manifest:
            if sc.scenario_id == args.scenario:
                scenario = sc
                break
        if scenario is None:
            raise SystemExit(f"scenario {args.scenario} not in {args.manifest}")
        print(f"scenario {scenario.scenario_id} [{scenario.split}] "
              f"day_seed={scenario.seed} events=")
        for ev in scenario.events:
            print(f"    {ev}")
        if not scenario.events:
            print("    (normal day, no events)")
    traj, total = run(cfg, args.steps, args.action, args.seed, args.data,
                      scenario=scenario)
    summarize(traj, total)
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w") as f:
            json.dump(traj, f, indent=2)
        print(f"trajectory saved to {args.save}")


if __name__ == "__main__":
    main()
