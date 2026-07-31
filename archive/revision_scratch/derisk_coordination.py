"""
De-risk experiment: does cross-domain coordination value have temporal/spatial structure?

For each of the 96 time steps we measure the *coordination headroom*:
    Delta_t = W_sys(t) - W_indep(t)
where W_indep(t) is social welfare at the neutral (no-coordination) charging price
and W_sys(t) is the best welfare over a uniform charging-price sweep at that step.
A positive, temporally-concentrated Delta_t is the precondition for the
privacy-budget-CMDP story (spend privacy only when coordination pays).
"""
import os, sys, yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.environment.coupled_env import CoupledEnvironment

CFG = os.path.join("config", "config.yaml")
with open(CFG, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# --- Restore cross-domain COUPLING that the current config has tuned away ---
# Toggle with env var DERISK_COUPLING=on/off to compare both regimes.
if os.environ.get("DERISK_COUPLING", "on").lower() == "on":
    config.setdefault("demand_elasticity", {})["enable"] = True   # price -> demand channel ON
    config.setdefault("reward", {})["carbon_price"] = 100.0        # was reduced 100 -> 5
    config["reward"]["mu"] = 15.0                                   # was reduced 15 -> 5
    config.setdefault("traffic", {})["capacity_scale"] = 1.0       # was 1.0 -> 1.5
    config.setdefault("action", {})["price_offset_min"] = -50.0    # widen price lever
    config["action"]["price_offset_max"] = 50.0
    print(">>> COUPLING-RESTORED regime: elasticity ON, carbon=100, mu=15, cap=1.0, price +-50")
else:
    print(">>> CURRENT-CONFIG regime (coupling tuned away)")

env = CoupledEnvironment(data_dir="data", config=config)
pdn_dim, tn_dim = env.get_action_spaces()
T = env.episode_length

# Exogenous signals (same source the env uses)
price = np.asarray(env.data_loader.market_price_data.price, dtype=float)[:T]
carbon = np.asarray(env.data_loader.main_grid_carbon_data.intensity, dtype=float)[:T]
ren = env.data_loader.renewable_data
pv = np.asarray(ren.profile, dtype=float) if hasattr(ren, "profile") else None
if pv is not None and pv.ndim == 2:
    pv = pv.sum(axis=0)[:T]
hh = env.data_loader.household_load_data
load = np.asarray(hh.active_power, dtype=float) if hasattr(hh, "active_power") else None
if load is not None and load.ndim == 2:
    load = load.sum(axis=0)[:T]

G = np.linspace(-1.0, 1.0, 9)   # joint sweep over (uniform price, uniform toll)
i0 = len(G) // 2                # index of the neutral (0.0) action
cp = env.carbon_price

def split(info):
    """Return (W_true, pdn_local, tn_local) using the ACTUAL misaligned local
    rewards from independent_trainer._compute_independent_rewards:
        PDN: total_revenue - gen - grid - 0.5*carbon   (only 50% carbon, ignores voltage)
        TN : -congestion                                (ignores grid/carbon/voltage)
    W_true is the real social welfare the env optimises."""
    c = info["reward_components"]
    W = (c["total_revenue"] - c["total_gen_cost"] - c["carbon_cost"]
         - c["congestion_cost"] - c["voltage_violation"])
    pdn_local = c["total_revenue"] - c["total_gen_cost"] - 0.5 * c["carbon_cost"]
    tn_local = -c["congestion_cost"]
    return W, pdn_local, tn_local

np.random.seed(0)
env.reset()
od = env.data_loader.od_pair_data

W_indep = np.zeros(T)   # each operator maximises ITS OWN payoff (ignores externality)
W_sys = np.zeros(T)     # joint optimum (maximises shared welfare)
ev_map = np.zeros((pdn_dim, T))
same_action = 0          # steps where independent action == joint action
ev_opt = np.zeros(T)     # total EV charging served at joint optimum
ev_neutral = np.zeros(T) # total EV charging at neutral action
pj_hist = np.zeros(T)    # joint price index (0=min .. last=max)

for t in range(T):
    snap = od.demand.copy()
    Wmat = np.full((len(G), len(G)), -np.inf)   # social welfare for each (p,tau)
    Updn_col = np.full(len(G), -np.inf)          # U_pdn over price, tau = neutral
    Utn_row = np.full(len(G), -np.inf)           # U_tn over toll, price = neutral
    for pi, p in enumerate(G):
        for ti, tau in enumerate(G):
            env.current_step = t
            od.demand = snap.copy()
            _, _, _, _, info = env.step(np.full(pdn_dim, p, dtype=np.float32),
                                        np.full(tn_dim, tau, dtype=np.float32))
            W, u_pdn, u_tn = split(info)
            Wmat[pi, ti] = W
            if ti == i0:
                Updn_col[pi] = u_pdn
            if pi == i0:
                Utn_row[ti] = u_tn

    p_ind = int(np.argmax(Updn_col))   # PDN best-responds (own payoff) to neutral toll
    tau_ind = int(np.argmax(Utn_row))  # TN best-responds (own payoff) to neutral price
    W_indep[t] = Wmat[p_ind, tau_ind]
    pj, tj = np.unravel_index(int(np.argmax(Wmat)), Wmat.shape)
    W_sys[t] = Wmat[pj, tj]
    if (p_ind, tau_ind) == (pj, tj):
        same_action += 1
    pj_hist[t] = pj

    # neutral-action EV charging served (reference)
    env.current_step = t
    od.demand = snap.copy()
    _, _, _, _, info_n = env.step(np.full(pdn_dim, G[i0], dtype=np.float32),
                                  np.full(tn_dim, G[i0], dtype=np.float32))
    ev_neutral[t] = np.asarray(info_n["ev_demand"], dtype=float).sum()

    # commit the joint optimum to advance the trajectory consistently
    env.current_step = t
    od.demand = snap.copy()
    _, _, _, _, info = env.step(np.full(pdn_dim, G[pj], dtype=np.float32),
                                np.full(tn_dim, G[tj], dtype=np.float32))
    evd = np.asarray(info["ev_demand"], dtype=float)
    ev_map[:len(evd), t] = evd[:pdn_dim]
    ev_opt[t] = evd.sum()

delta = np.maximum(W_sys - W_indep, 0.0)

# Heterogeneity metric: share of total headroom in the top-25% busiest steps
order = np.argsort(delta)[::-1]
k = max(1, T // 4)
top_share = delta[order[:k]].sum() / (delta.sum() + 1e-12)

coupling = ev_map * carbon[None, :]   # spatiotemporal coupling-intensity proxy

W_sys_tot, W_ind_tot = W_sys.sum(), W_indep.sum()
print("=" * 60)
print(f"steps={T}  pdn_action_dim(FCS)={pdn_dim}  tn_action_dim={tn_dim}")
print(f"W_independent(self-interested) total = {W_ind_tot:.2f}")
print(f"W_joint(coordinated)          total = {W_sys_tot:.2f}")
print(f"cross-domain coordination value sum(Delta_t) = {delta.sum():.2f}  "
      f"({100*delta.sum()/(abs(W_ind_tot)+1e-9):.2f}% of |W_indep|)")
print(f"mean Delta_t = {delta.mean():.3f}   max Delta_t = {delta.max():.3f} @t={int(np.argmax(delta))}")
print(f"share of value in busiest 25% steps = {top_share*100:.1f}%  "
      f"(>50% => heterogeneous => adaptive-budget story holds; ~25% => flat)")
print(f"steps where independent action == joint action: {same_action}/{T}")
print(f"joint price index (0=cheapest..{len(G)-1}=dearest): mean={pj_hist.mean():.2f} "
      f"min={int(pj_hist.min())} max={int(pj_hist.max())}")
print(f"EV charging served  neutral total={ev_neutral.sum():.2f}   "
      f"joint-opt total={ev_opt.sum():.2f}  (ratio={ev_opt.sum()/(ev_neutral.sum()+1e-9):.2f})")
print("=" * 60)

# ---- Figure ----
def z(x):
    x = np.asarray(x, dtype=float)
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else x * 0.0

fig, ax = plt.subplots(3, 1, figsize=(11, 11))

ax[0].plot(z(price), label="energy price", lw=2)
ax[0].plot(z(carbon), label="grid carbon intensity", lw=2)
if pv is not None: ax[0].plot(z(pv), label="PV output", lw=2)
if load is not None: ax[0].plot(z(load), label="household load", lw=2)
ax[0].set_title("(a) Exogenous signals (z-normalised): economic vs carbon optima are misaligned")
ax[0].set_xlabel("time step (15-min)"); ax[0].legend(loc="upper right"); ax[0].grid(alpha=0.3)

ax[1].fill_between(np.arange(T), 0, delta, alpha=0.4, color="tab:red")
ax[1].plot(delta, color="tab:red", lw=1.5)
ax[1].set_title(f"(b) Cross-domain coordination value Delta_t = W_joint - W_independent  "
                f"(top-25% steps hold {top_share*100:.0f}%)")
ax[1].set_xlabel("time step (15-min)"); ax[1].set_ylabel("welfare gain"); ax[1].grid(alpha=0.3)

im = ax[2].imshow(coupling, aspect="auto", cmap="hot", origin="lower")
ax[2].set_title("(c) Spatiotemporal coupling intensity = EV charging demand x carbon intensity")
ax[2].set_xlabel("time step (15-min)"); ax[2].set_ylabel("FCS index")
fig.colorbar(im, ax=ax[2], fraction=0.03)

fig.tight_layout()
out = "derisk_coordination.png"
fig.savefig(out, dpi=130)
print(f"saved figure -> {os.path.abspath(out)}")
