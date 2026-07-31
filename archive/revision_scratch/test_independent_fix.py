"""Quick check: does the target_entropy sign fix let IndependentSACTrainer learn
(instead of diverging to alpha=1e20)? Uses the DEFAULT config (same as the figure)."""
import yaml, numpy as np
from src.environment.coupled_env import CoupledEnvironment
from src.training.independent_trainer import IndependentSACTrainer

with open("config/config.yaml") as f:
    config = yaml.safe_load(f)
config.setdefault("training", {})
config["training"]["episodes"] = 150
config["training"]["total_episodes"] = 150
config["training"]["warmup_steps"] = 2000      # ~21 episodes warmup
config["training"]["eval_interval"] = 1000

env = CoupledEnvironment("data", config)
trainer = IndependentSACTrainer(env, config, device="cpu", log_dir="experiments/_indep_fix")
hist = trainer.train(num_episodes=150)

rets = np.array([ep["episode_return"] for ep in hist])
pdn = np.array([ep["pdn_episode_return"] for ep in hist])
tn = np.array([ep["tn_episode_return"] for ep in hist])
idx = np.linspace(0, len(rets) - 1, 8).astype(int)
print("\n" + "=" * 60)
print("social return:  " + ", ".join(f"e{i}:{rets[i]:.1f}" for i in idx))
print(f"  first10={rets[:10].mean():.2f}  last20={rets[-20:].mean():.2f}  "
      f"improvement={rets[-20:].mean()-rets[:10].mean():+.2f}")
print(f"PDN local return: first10={pdn[:10].mean():.1f} last20={pdn[-20:].mean():.1f} "
      f"({pdn[-20:].mean()-pdn[:10].mean():+.1f})")
print(f"TN  local return: first10={tn[:10].mean():.1f} last20={tn[-20:].mean():.1f} "
      f"({tn[-20:].mean()-tn[:10].mean():+.1f})")
print(f"final alpha:  pdn={trainer.pdn_agent.alpha:.4g}   tn={trainer.tn_agent.alpha:.4g}  "
      f"(should be O(0.01-1), NOT 1e20)")
print("=" * 60)
