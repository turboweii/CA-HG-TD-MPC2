"""
Debug script to investigate power balance and grid purchase issue.
"""
import sys
import numpy as np
sys.path.insert(0, '.')

from src.utils.data_loader import DataLoader, SystemConfig
from src.environment.power_grid import PowerGrid
from src.environment.traffic_network import TrafficNetwork
from src.environment.coupled_env import CoupledEnvironment
import yaml

def load_config():
    with open('config/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def debug_power_grid():
    """Debug power grid dispatch and power balance"""
    print("=" * 60)
    print("POWER GRID DEBUG")
    print("=" * 60)
    
    config = load_config()
    system_config = SystemConfig(
        base_mva=config['system']['base_mva'],
        base_kv=config['system']['base_kv'],
        base_price=config['system']['base_price']
    )
    
    data_loader = DataLoader('data', system_config)
    data_loader.load_all()
    
    # Print generator info
    gen_data = data_loader.generator_data
    print("\n[Generator Data]")
    print(f"  Number of generators: {gen_data.num_generators}")
    print(f"  p_max (p.u.): {gen_data.p_max}")
    print(f"  p_max (MW): {gen_data.p_max * system_config.base_mva}")
    print(f"  p_min (p.u.): {gen_data.p_min}")
    print(f"  p_min (MW): {gen_data.p_min * system_config.base_mva}")
    print(f"  Total capacity: {np.sum(gen_data.p_max) * system_config.base_mva} MW")
    print(f"  Cost coefficients ai: {gen_data.cost_a}")
    print(f"  Cost coefficients bi: {gen_data.cost_b}")
    
    # Print renewable info
    renewable_data = data_loader.renewable_data
    print("\n[Renewable (PV) Data]")
    print(f"  Number of PV: {renewable_data.num_sources}")
    print(f"  Peak generation: {np.max(renewable_data.generation, axis=1)} MW")
    print(f"  Average generation: {np.mean(renewable_data.generation, axis=1)} MW")
    
    # Print household load info
    household_data = data_loader.household_load_data
    print("\n[Household Load Data]")
    print(f"  Number of buses: {household_data.num_buses}")
    print(f"  Bus indices: {household_data.bus_indices}")
    total_household_per_hour = np.sum(household_data.p_load, axis=0)
    print(f"  Total household load per hour (MW): {total_household_per_hour}")
    print(f"  Peak household load: {np.max(total_household_per_hour):.3f} MW")
    print(f"  Average household load: {np.mean(total_household_per_hour):.3f} MW")
    
    # Print market price
    market_data = data_loader.market_price_data
    print("\n[Market Price Data]")
    print(f"  Prices ($/MWh): {market_data.price}")
    print(f"  Average price: {np.mean(market_data.price):.2f} $/MWh")
    
    # Initialize power grid
    power_grid = PowerGrid(data_loader, config)
    power_grid.reset()
    
    print("\n" + "=" * 60)
    print("SIMULATING 96 TIME STEPS (15-min resolution)")
    print("=" * 60)
    
    # Simulate 96 time steps (24 hours at 15-min resolution)
    total_gen_cost = 0
    total_grid_cost = 0
    total_household_revenue = 0
    time_resolution = 0.25  # 15 minutes = 0.25 hours
    
    for t in range(96):
        # Simulate some EV charging demand (vehicles/hour at each FCS)
        # Using approximate values from OD pair data
        ev_demand = np.array([5, 4, 3, 4, 3, 4, 5, 3], dtype=np.float32)  # 8 FCS
        
        # Default charging prices
        charging_prices = np.ones(8) * 150.0  # base_price
        
        obs, info = power_grid.step(
            charging_prices=charging_prices,
            ev_charging_demand=ev_demand,
            time_step=t
        )
        
        # Get detailed info
        p_loads, q_loads = power_grid._get_residential_load(t)
        renewable_gen = power_grid._get_renewable_generation()
        
        total_p_load = np.sum(p_loads) + np.sum(ev_demand) * power_grid.coupling_constant
        total_renewable = np.sum(renewable_gen)
        
        gen_data = data_loader.generator_data
        total_capacity = np.sum(gen_data.p_max) * system_config.base_mva
        
        # Note: total_gen is in p.u., need to convert to MW
        total_gen_mw = info['total_gen'] * system_config.base_mva
        
        # Only print every 4 steps (hourly summary) to reduce output
        if t % 4 == 0:
            hour = t // 4
            print(f"\n[Step {t:2d} (Hour {hour:2d})]")
            print(f"  Household load: {np.sum(p_loads):.3f} MW")
            print(f"  EV load: {np.sum(ev_demand) * power_grid.coupling_constant:.3f} MW")
            print(f"  Total load: {total_p_load:.3f} MW")
            print(f"  PV generation: {total_renewable:.3f} MW")
            print(f"  Local gen: {total_gen_mw:.3f} MW, Grid purchase: {info['grid_purchase']:.3f} MW")
            print(f"  Gen cost: {info['generation_cost']:.2f} $/hr, Grid cost: {info['grid_purchase_cost']:.2f} $/hr")
            print(f"  Market price: {info['market_price']:.2f} $/MWh")
        
        # Scale costs by time_resolution (15 min = 0.25 hr)
        total_gen_cost += info['generation_cost'] * time_resolution
        total_grid_cost += info['grid_purchase_cost'] * time_resolution
        total_household_revenue += np.sum(p_loads) * info['market_price'] * time_resolution
        
        # Check power balance (using MW)
        balance = total_gen_mw + info['grid_purchase'] + total_renewable - total_p_load
        if abs(balance) > 0.01 and t % 4 == 0:
            print(f"  [WARNING] Power imbalance: {balance:.3f} MW")
    
    print("\n" + "=" * 60)
    print("24-HOUR SUMMARY (96 steps at 15-min resolution)")
    print("=" * 60)
    print(f"Total local generation cost: {total_gen_cost:.2f} $")
    print(f"Total grid purchase cost: {total_grid_cost:.2f} $")
    print(f"Total household revenue: {total_household_revenue:.2f} $")
    print(f"Total generation cost: {total_gen_cost + total_grid_cost:.2f} $")

def debug_coupled_env():
    """Debug the full coupled environment"""
    print("\n\n" + "=" * 60)
    print("COUPLED ENVIRONMENT DEBUG")
    print("=" * 60)
    
    config = load_config()
    env = CoupledEnvironment(data_dir='data', config=config)
    
    pdn_obs, tn_obs = env.reset()
    
    print("\n[Environment Info]")
    print(f"  PDN observation shape: {pdn_obs.shape}")
    print(f"  TN observation shape: {tn_obs.shape}")
    print(f"  PDN action dim: {env.get_pdn_action_dim()}")
    print(f"  TN action dim: {env.get_tn_action_dim()}")
    
    total_reward = 0
    total_charging_revenue = 0
    total_household_revenue = 0
    total_gen_cost = 0
    total_grid_cost = 0
    
    print("\n" + "=" * 60)
    print("RUNNING ONE EPISODE (96 steps, 15-min resolution)")
    print("=" * 60)
    
    episode_length = env.episode_length  # Should be 96
    print(f"  Episode length: {episode_length} steps")
    print(f"  Time resolution: {env.time_resolution} hours/step")
    
    for step in range(episode_length):
        # Random actions (normalized to [-1, 1])
        pdn_action = np.zeros(env.get_pdn_action_dim())  # No price offset
        tn_action = np.zeros(env.get_tn_action_dim())    # No toll
        
        pdn_obs, tn_obs, reward, done, info = env.step(pdn_action, tn_action)
        
        rc = info['reward_components']
        
        # Only print every 4 steps (hourly)
        if step % 4 == 0:
            hour = step // 4
            print(f"\n[Step {step:2d} (Hour {hour:2d})]")
            print(f"  Total EV demand: {np.sum(info['ev_demand']):.1f} veh/hr")
            print(f"  Revenue: {rc['total_revenue']:.2f} $/step, Gen cost: {rc['local_gen_cost']:.2f} $/step")
            print(f"  Grid cost: {rc['grid_purchase_cost']:.2f} $, Congestion: {rc['congestion_cost']:.2f} $")
            print(f"  Step reward: {reward:.2f} $")
        
        total_reward += reward
        total_charging_revenue += rc['ev_charging_revenue']
        total_household_revenue += rc['household_revenue']
        total_gen_cost += rc['local_gen_cost']
        total_grid_cost += rc['grid_purchase_cost']
        
        if done:
            break
    
    print("\n" + "=" * 60)
    print("EPISODE SUMMARY")
    print("=" * 60)
    print(f"Total episode reward: {total_reward:.2f} $")
    print(f"Total EV charging revenue: {total_charging_revenue:.2f} $")
    print(f"Total household revenue: {total_household_revenue:.2f} $")
    print(f"Total revenue: {total_charging_revenue + total_household_revenue:.2f} $")
    print(f"Total local gen cost: {total_gen_cost:.2f} $")
    print(f"Total grid purchase cost: {total_grid_cost:.2f} $")
    print(f"Total generation cost: {total_gen_cost + total_grid_cost:.2f} $")

if __name__ == '__main__':
    debug_power_grid()
    debug_coupled_env()
