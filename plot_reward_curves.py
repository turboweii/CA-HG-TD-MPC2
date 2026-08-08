"""Quick reward-curve comparison: Independent vs CTDE (d30, seed 42).

Reads the eval_dW_cost (k$/day over NEUTRAL) trajectories from the val_*
log.jsonl files and plots them. Usage:
    python3 plot_reward_curves.py [out.png]
"""
import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Use the fine-grained CTDE probe (eval every 5 eps) to show the REAL learning
# ramp inside the coarse ep10->ep20 jump of the 10-eps-interval run.
RUNS = [
    ("Independent", "results/val_ind_s42/log.jsonl", "#c0392b", "--"),
    ("CTDE (fine, 5-eps eval)", "results/ctde_probe_d30/log.jsonl", "#27ae60", "-"),
]

out = sys.argv[1] if len(sys.argv) > 1 else "results/reward_curves_d30.png"

fig, ax = plt.subplots(figsize=(9, 5.5))
for label, path, color, ls in RUNS:
    eps, dw = [], []
    try:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("episode") is not None and r.get("eval_dW_cost") is not None:
                    eps.append(r["episode"])
                    dw.append(r["eval_dW_cost"])
    except FileNotFoundError:
        print(f"[warn] missing {path}")
        continue
    if not eps:
        print(f"[warn] empty {path}")
        continue
    ax.plot(eps, dw, label=label, color=color, ls=ls, lw=2, marker="o", ms=4)
    if label.startswith("CTDE"):
        # annotate the true learning window: warmup ends at step 1000 (~ep 10.4)
        ax.annotate("warmup ends\n(steps 1000)", xy=(10.4, 1.5), xytext=(12, 6),
                    fontsize=8, color="#27ae60",
                    arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1))

# reference lines
ax.axhline(0, color="gray", lw=1, ls=":", alpha=0.7)
ax.text(1.01, 0.0, "NEUTRAL (no toll)", transform=ax.get_yaxis_transform(),
        va="center", color="gray", fontsize=8)
ax.axhline(8.2, color="gray", lw=1, ls=":", alpha=0.5)
ax.text(1.01, 8.2, "formula K_v=40", transform=ax.get_yaxis_transform(),
        va="center", color="gray", fontsize=8)

ax.set_xlabel("training episode")
ax.set_ylabel("eval Δcost vs NEUTRAL [k$/day]  (higher = better)")
ax.set_title("Independent vs CTDE — d30, seed 42")
ax.legend(loc="lower right", framealpha=0.9)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(out, dpi=150)
print(f"saved {out}")
