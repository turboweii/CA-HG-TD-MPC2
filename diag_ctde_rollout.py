"""Diagnostic: what did CTDE actually learn? Roll out the saved diag_ctde
policies step-by-step and record prices/tolls/queue/demand + cost breakdown.
Also rolls out the neutral baseline for comparison.

Usage: python3 diag_ctde_rollout.py [--out results/diag_ctde_rollout.txt]
"""
import argparse
import copy
import numpy as np
import torch
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.rl.sac_ctde import CTDESAC
from src.rl.physics_projection import physics_projection

CFG_PATH = "config/config_scalability_d22.yaml"
DATA = "data/scalability_data"
CTDE_DIR = "results/diag_ctde"


def load_env():
    cfg = yaml.safe_load(open(CFG_PATH))
    cfg["power_grid"]["station_observations"] = True
    return CoupledEnvironment(DATA, cfg)


def load_agent(env):
    full_dim = env.get_pdn_observation_dim() + env.get_tn_observation_dim()
    agent = CTDESAC(full_dim, env.get_pdn_action_dim(), env.get_tn_action_dim(),
                    device="cpu")
    agent.pdn_policy.load_state_dict(
        torch.load(f"{CTDE_DIR}/ctde_pdn_policy.pt", map_location="cpu"))
    agent.tn_policy.load_state_dict(
        torch.load(f"{CTDE_DIR}/ctde_tn_policy.pt", map_location="cpu"))
    agent.pdn_policy.eval(); agent.tn_policy.eval()
    nz = np.load(f"{CTDE_DIR}/norm.npz")
    return agent, nz


def norm_fn(nz, dim):
    m = nz["full_mean"]; v = nz["full_var"]
    def f(x):
        return ((np.asarray(x, dtype=np.float64) - m) / np.sqrt(v + 1e-5)).astype(np.float32)
    return f


def roll(env, agent=None, norm=None, n_episodes=1):
    recs = []
    for _ in range(n_episodes):
        obs_pdn, obs_tn = env.reset()
        done = False
        while not done:
            if agent is not None:
                full = np.concatenate([obs_pdn, obs_tn])
                a_pdn = agent.act_pdn(norm(full), deterministic=True)
                a_tn = agent.act_tn(norm(full), deterministic=True)
                a_pdn, a_tn = physics_projection(a_pdn, obs_pdn, a_tn, obs_tn)
            else:
                a_pdn = np.zeros(env.get_pdn_action_dim(), dtype=np.float32)
                a_tn = np.zeros(env.get_tn_action_dim(), dtype=np.float32)
            prices = env._process_pdn_action(a_pdn)
            tolls = env._process_tn_action(a_tn)
            obs_pdn2, obs_tn2, r, done, info = env.step(a_pdn, a_tn)
            rc = info["reward_components"]
            tn = info["traffic"]
            recs.append({
                "t": env.current_step,
                "r": r,
                "price_mean": float(prices.mean()), "price_min": float(prices.min()),
                "price_max": float(prices.max()),
                "toll_mean": float(tolls.mean()), "toll_max": float(tolls.max()),
                "toll_active": float((tolls > 0.1).mean()),
                "travel_cost": rc["travel_cost"], "gen_cost": rc["total_gen_cost"],
                "loss_cost": rc["power_loss_cost"], "carbon_cost": rc["carbon_cost"],
                "vviol": rc["voltage_violation"], "branch": rc["branch_violation"],
                "toll_rev": rc["toll_revenue"], "ev_rev": rc["ev_charging_revenue"],
                "served": float(np.sum(info["ev_demand"])),
                "required": tn.get("required_charging_demand", 0.0),
                "queue": float(np.sum(env.traffic_network.station_queue_vehicles)),
                "unserved": rc.get("unserved_charging_cost", 0.0),
                "minV": rc["min_voltage_raw"], "avgV": rc["avg_voltage"],
                "tt_ctrl": rc["controllable_travel_time"],
                "ctime": tn.get("congestion_time", 0.0),
            })
            obs_pdn, obs_tn = obs_pdn2, obs_tn2
    return recs


def summarize(name, recs, day_total):
    keys = ["travel_cost", "gen_cost", "loss_cost", "carbon_cost", "vviol",
            "branch", "toll_rev", "ev_rev", "unserved"]
    print(f"\n===== {name} | total reward {day_total:9.1f} =====")
    print(f"{'term':>12} {'sum $/day':>12} {'share%':>7}")
    # cost-side sums
    s = {k: sum(x[k] for x in recs) for k in keys}
    real_cost = (s["travel_cost"] + s["gen_cost"] + s["loss_cost"]
                 + s["carbon_cost"] + s["vviol"] + s["branch"] + s["unserved"])
    for k in keys:
        print(f"{k:>12} {s[k]:>12.1f} {100*s[k]/max(real_cost,1e-9):>7.1f}")
    print(f"{'REAL COST':>12} {real_cost:>12.1f}")
    # dynamics
    am, ax, amin = [], [], []
    tm, tx, ta = [], [], []
    sv, rq, qu, tt = [], [], [], []
    for x in recs:
        am.append(x["price_mean"]); ax.append(x["price_max"]); amin.append(x["price_min"])
        tm.append(x["toll_mean"]); tx.append(x["toll_max"]); ta.append(x["toll_active"])
        sv.append(x["served"]); rq.append(x["required"]); qu.append(x["queue"])
        tt.append(x["tt_ctrl"])
    def seg(a, lo, hi):
        return float(np.mean(a[lo:hi]))
    print(f"\n  prices $/MWh (mean/max):  morning{seg(am,0,24):6.1f}/{seg(ax,0,24):5.1f} "
          f"midday{seg(am,24,48):6.1f}/{seg(ax,24,48):5.1f} "
          f"evening{seg(am,48,72):6.1f}/{seg(ax,48,72):5.1f} "
          f"night{seg(am,72,96):6.1f}/{seg(ax,72,96):5.1f}")
    print(f"  tolls $ (mean/max/active%): m{seg(tm,0,24):5.2f}/{seg(tx,0,24):4.1f}/{100*seg(ta,0,24):4.0f} "
          f"mid{seg(tm,24,48):5.2f}/{seg(tx,24,48):4.1f}/{100*seg(ta,24,48):4.0f} "
          f"eve{seg(tm,48,72):5.2f}/{seg(tx,48,72):4.1f}/{100*seg(ta,48,72):4.0f} "
          f"nit{seg(tm,72,96):5.2f}/{seg(tx,72,96):4.1f}/{100*seg(ta,72,96):4.0f}")
    print(f"  served/required: total {sum(sv):.0f}/{sum(rq):.0f} "
          f"(eve {sum(sv[48:72]):.0f}/{sum(rq[48:72]):.0f}) | "
          f"queue max {max(qu):.0f} | ctrl-tt total {sum(tt):.0f} h")
    print(f"  minV day {min(x['minV'] for x in recs):.4f} | vviol peak-step {max(x['vviol'] for x in recs):.1f}")
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=None)
    args = p.parse_args()

    env = load_env()
    print(f"PDN obs={env.get_pdn_observation_dim()} act={env.get_pdn_action_dim()} | "
          f"TN obs={env.get_tn_observation_dim()} act={env.get_tn_action_dim()}")
    nz = np.load(f"{CTDE_DIR}/norm.npz")
    norm = norm_fn(nz, env.get_pdn_observation_dim() + env.get_tn_observation_dim())
    agent, _ = load_agent(env)

    out = []
    recs_neutral = roll(env, None)
    tot_neutral = sum(x["r"] for x in recs_neutral)
    out.append(f"NEUTRAL total = {tot_neutral:.1f}")
    summarize("NEUTRAL", recs_neutral, tot_neutral)

    recs_ctde = roll(env, agent, norm, 2)
    tot_ctde = sum(x["r"] for x in recs_ctde[:96])
    out.append(f"CTDE total = {tot_ctde:.1f} (dW vs neutral {tot_ctde-tot_neutral:+.1f})")
    s2 = summarize("CTDE", recs_ctde[:96], tot_ctde)

    if args.out:
        with open(args.out, "w") as f:
            for name, recs, tot in [("NEUTRAL", recs_neutral, tot_neutral),
                                    ("CTDE", recs_ctde[:96], tot_ctde)]:
                f.write(f"\n===== {name} total {tot:.1f} =====\n")
                f.write("t price_m price_x toll_m toll_x tl_act travel gen loss "
                        "carbon vviol branch tlrev evrev served req queue tt_ctrl minV\n")
                for x in recs:
                    f.write(f"{x['t']:3d} {x['price_mean']:7.1f} {x['price_max']:7.1f} "
                            f"{x['toll_mean']:6.2f} {x['toll_max']:5.1f} {x['toll_active']:5.2f} "
                            f"{x['travel_cost']:8.1f} {x['gen_cost']:8.1f} {x['loss_cost']:7.2f} "
                            f"{x['carbon_cost']:7.1f} {x['vviol']:6.1f} {x['branch']:6.1f} "
                            f"{x['toll_rev']:7.1f} {x['ev_rev']:8.1f} {x['served']:6.0f} "
                            f"{x['required']:6.0f} {x['queue']:6.0f} {x['tt_ctrl']:6.2f} "
                            f"{x['minV']:5.3f}\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
