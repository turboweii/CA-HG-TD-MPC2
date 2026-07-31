"""Test time_resolution is correctly applied"""
import yaml
import numpy as np
from src.environment.coupled_env import CoupledEnvironment

config = yaml.safe_load(open('config/config.yaml'))
env = CoupledEnvironment('data', config)
env.reset()

print(f"\n{'='*50}")
print(f"time_resolution = {env.time_resolution}")
print(f"episode_length = {env.episode_length}")
print(f"{'='*50}\n")

# Run one step with zero action
pdn_action = np.zeros(env.get_pdn_action_dim())
tn_action = np.zeros(env.get_tn_action_dim())
_, _, reward, _, info = env.step(pdn_action, tn_action)

rc = info['reward_components']
print(f"Step 0 results:")
print(f"  Reward = {reward:.4f} $/step")
print(f"  EV charging revenue = {rc['ev_charging_revenue']:.4f}")
print(f"  Household revenue = {rc['household_revenue']:.4f}")
print(f"  Local gen cost = {rc['local_gen_cost']:.4f}")
print(f"  Congestion cost = {rc['congestion_cost']:.4f}")
print(f"  Carbon cost = {rc['carbon_cost']:.4f}")

# If time_resolution=0.25 is correct, these values should be 1/4 of hourly values
print(f"\n{'='*50}")
print("If time_resolution=0.25 is correctly applied:")
print(f"  Hourly equivalent reward = {reward / env.time_resolution:.4f} $/hour")
print(f"  Daily total (96 steps) = {reward * 96:.4f} $/day")
print(f"{'='*50}")
