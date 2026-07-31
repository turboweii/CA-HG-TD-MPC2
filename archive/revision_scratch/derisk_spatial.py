"""
Cheap supplementary check: can heterogeneous tolls re-route EVs and change the
SPATIAL distribution of charging across the 8 FCS? If the per-FCS charging vector
is (near) invariant to very different toll patterns, the TN->PDN coupling channel
is inert and there is no spatial coordination value either.
"""
import os, sys, yaml
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.environment.coupled_env import CoupledEnvironment

with open(os.path.join("config", "config.yaml"), "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)
env = CoupledEnvironment(data_dir="data", config=config)
pdn_dim, tn_dim = env.get_action_spaces()
t_probe = 30  # an evening peak-ish step

patterns = {
    "neutral":      np.zeros(tn_dim),
    "all_max_toll": np.full(tn_dim, 1.0),
    "alt_+/-":      np.array([1.0, -1.0] * tn_dim)[:tn_dim],
    "random1":      None,
    "random2":      None,
}
rng = np.random.default_rng(0)
patterns["random1"] = rng.uniform(-1, 1, tn_dim)
patterns["random2"] = rng.uniform(-1, 1, tn_dim)

price_neutral = np.zeros(pdn_dim, dtype=np.float32)
vecs = {}
for name, tn_act in patterns.items():
    np.random.seed(0)
    env.reset()
    env.current_step = t_probe
    _, _, r, _, info = env.step(price_neutral, np.asarray(tn_act, dtype=np.float32))
    evd = np.asarray(info["ev_demand"], dtype=float)
    vecs[name] = evd
    print(f"{name:12s} | total={evd.sum():8.3f} | per-FCS={np.array2string(evd, precision=2, max_line_width=200)}")

base = vecs["neutral"]
print("-" * 70)
for name, v in vecs.items():
    if name == "neutral":
        continue
    diff = np.abs(v - base)
    rel = diff.sum() / (base.sum() + 1e-9)
    print(f"{name:12s} | max|d FCS|={diff.max():.4f} | sum|d|/total={rel*100:.3f}%")
print("=" * 70)
print("If all rel% are ~0 -> tolls do NOT redistribute charging -> spatial coupling inert.")
