"""Dump the CTDE policy's 24h toll schedule on one eval day (d30).

Answers "is the fast ep20 convergence real?": loads a trained CTDE agent,
runs one deterministic eval day, and prints the toll price on each toll link
every 8 steps (~2h resolution), plus the physics-projected power prices.
Also dumps the no-toll (K_t=0) toll baseline is not needed — the eval day
itself shows the learned schedule.

Usage: python3 dump_ctde_policy.py results/ctde_probe_d30
"""
import json
import os
import sys

import numpy as np
import torch
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.rl.sac_ctde import CTDESAC
from src.rl.physics_projection import physics_projection

out_dir = sys.argv[1] if len(sys.argv) > 1 else "results/ctde_probe_d30"

cfg = yaml.safe_load(open("config/config_scalability_d30.yaml"))
cfg["power_grid"]["station_observations"] = True
env = CoupledEnvironment("data/scalability_data", cfg)

norm = np.load(os.path.join(out_dir, "norm.npz"))
full_mean, full_var = norm["full_mean"], norm["full_var"]

agent = CTDESAC(env.get_pdn_observation_dim() + env.get_tn_observation_dim(),
                env.get_pdn_action_dim(), env.get_tn_action_dim(),
                device="cpu")
agent.load(os.path.join(out_dir, "ctde"))

pdn_act_dim = env.get_pdn_action_dim()
tn_act_dim = env.get_tn_action_dim()
ep_len = cfg["environment"].get("episode_length", 96)

print(f"pdn_act={pdn_act_dim} tn_act={tn_act_dim} ep_len={ep_len}")
obs_pdn, obs_tn = env.reset()
print("step  hour  tolls[links]      prices[stations]   (raw a_tn / a_pdn)")
for t in range(ep_len):
    full = np.concatenate([obs_pdn, obs_tn])
    x = (full - full_mean) / np.sqrt(full_var + 1e-5)
    a_pdn = agent.act_pdn(torch.as_tensor(x, dtype=torch.float32), deterministic=True)
    a_tn = agent.act_tn(torch.as_tensor(x, dtype=torch.float32), deterministic=True)
    a_pdn, a_tn = physics_projection(a_pdn, obs_pdn, a_tn, obs_tn)
    if t % 8 == 0:
        hour = t * (24.0 / ep_len)
        # environment's exact mappings:
        tolls = env.toll_min + np.maximum(a_tn, 0.0) * (env.toll_max - env.toll_min)
        prices = env._process_pdn_action(a_pdn)
        print(f"{t:4d} {hour:4.1f}  " +
              " ".join(f"{v:.2f}" for v in tolls[:8]) + "  " +
              " ".join(f"{v:.2f}" for v in prices[:6]))
    obs_pdn2, obs_tn2, r, done, info = env.step(a_pdn, a_tn)
    obs_pdn, obs_tn = obs_pdn2, obs_tn2
    if done:
        break
print("day end")
