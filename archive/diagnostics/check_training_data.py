"""Check training history data"""
import json

# Load VFL training history
with open('experiments/comparison_20260131_132601/vfl/training_history.json', 'r') as f:
    vfl_data = json.load(f)

print("=" * 60)
print("VFL-SAC Training Data Analysis")
print("=" * 60)

# Check last few episodes
print("\nLast 5 episodes:")
for ep in vfl_data[-5:]:
    print(f"\nEpisode {ep.get('episode', 'N/A')}:")
    print(f"  episode_return: {ep.get('episode_return', 'N/A'):.2f}")
    print(f"  total_charging_revenue: {ep.get('total_charging_revenue', 'N/A'):.2f}")
    print(f"  total_local_gen_cost: {ep.get('total_local_gen_cost', 'N/A'):.2f}")
    print(f"  total_grid_purchase_cost: {ep.get('total_grid_purchase_cost', 'N/A'):.2f}")
    print(f"  total_congestion_cost: {ep.get('total_congestion_cost', 'N/A'):.2f}")
    print(f"  total_carbon_cost: {ep.get('total_carbon_cost', 'N/A'):.2f}")

# Calculate averages over all episodes
print("\n" + "=" * 60)
print("Average over all episodes:")
print("=" * 60)

avg_return = sum(ep.get('episode_return', 0) for ep in vfl_data) / len(vfl_data)
avg_revenue = sum(ep.get('total_charging_revenue', 0) for ep in vfl_data) / len(vfl_data)
avg_local_gen = sum(ep.get('total_local_gen_cost', 0) for ep in vfl_data) / len(vfl_data)
avg_grid = sum(ep.get('total_grid_purchase_cost', 0) for ep in vfl_data) / len(vfl_data)
avg_congestion = sum(ep.get('total_congestion_cost', 0) for ep in vfl_data) / len(vfl_data)
avg_carbon = sum(ep.get('total_carbon_cost', 0) for ep in vfl_data) / len(vfl_data)

print(f"  avg_episode_return: {avg_return:.2f}")
print(f"  avg_total_charging_revenue: {avg_revenue:.2f}")
print(f"  avg_total_local_gen_cost: {avg_local_gen:.2f}")
print(f"  avg_total_grid_purchase_cost: {avg_grid:.2f}")
print(f"  avg_total_congestion_cost: {avg_congestion:.2f}")
print(f"  avg_total_carbon_cost: {avg_carbon:.2f}")

# Check first episode too
print("\n" + "=" * 60)
print("First episode (for comparison):")
print("=" * 60)
ep = vfl_data[0]
print(f"  episode_return: {ep.get('episode_return', 'N/A'):.2f}")
print(f"  total_charging_revenue: {ep.get('total_charging_revenue', 'N/A'):.2f}")
print(f"  total_local_gen_cost: {ep.get('total_local_gen_cost', 'N/A'):.2f}")
print(f"  total_grid_purchase_cost: {ep.get('total_grid_purchase_cost', 'N/A'):.2f}")
print(f"  total_congestion_cost: {ep.get('total_congestion_cost', 'N/A'):.2f}")
print(f"  total_carbon_cost: {ep.get('total_carbon_cost', 'N/A'):.2f}")
