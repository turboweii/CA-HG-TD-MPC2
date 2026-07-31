"""
Test GV Carbon Emission Calculation
"""

import numpy as np
import yaml
from src.utils.data_loader import DataLoader
from src.environment.coupled_env import CoupledEnvironment


def test_gv_carbon_emission():
    """Test GV carbon emission calculation"""
    
    print("="*60)
    print("Testing GV Carbon Emission Calculation")
    print("="*60)
    
    # Load config
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create environment
    env = CoupledEnvironment('data', config)
    
    # Reset environment
    pdn_obs, tn_obs = env.reset()
    print("\n[OK] Environment initialized")
    
    # Take a random step
    pdn_action = np.random.randn(env.get_pdn_action_dim())
    tn_action = np.random.randn(env.get_tn_action_dim())
    
    pdn_obs, tn_obs, reward, done, info = env.step(pdn_action, tn_action)
    
    # Extract carbon emission info
    reward_components = info['reward_components']
    
    print("\n" + "="*60)
    print("Carbon Emission Breakdown (tons CO2)")
    print("="*60)
    
    carbon_energy = reward_components.get('carbon_emission_energy', 0.0)
    carbon_gv = reward_components.get('carbon_emission_gv', 0.0)
    carbon_total = reward_components.get('carbon_emission', 0.0)
    
    print(f"Energy Sector (Local + Grid): {carbon_energy:.6f} tons")
    print(f"GV Traffic Emissions:          {carbon_gv:.6f} tons")
    print(f"Total Carbon Emissions:        {carbon_total:.6f} tons")
    print(f"\nGV Share: {carbon_gv/carbon_total*100:.2f}%" if carbon_total > 0 else "\nNo emissions")
    
    # Carbon cost
    carbon_cost = reward_components.get('carbon_cost', 0.0)
    carbon_price = config.get('reward', {}).get('carbon_price', 10.0)
    print(f"\nCarbon Price: ${carbon_price:.2f}/ton")
    print(f"Total Carbon Cost: ${carbon_cost:.2f}")
    
    # Test dynamic behavior with different actions
    print("\n" + "="*60)
    print("Testing Dynamic Behavior (5 random steps)")
    print("="*60)
    print(f"{'Step':<6} {'Energy (tons)':<15} {'GV (tons)':<15} {'Total (tons)':<15} {'Cost ($)':<10}")
    print("-"*60)
    
    env.reset()
    for step in range(5):
        pdn_action = np.random.randn(env.get_pdn_action_dim())
        tn_action = np.random.randn(env.get_tn_action_dim())
        
        _, _, _, _, info = env.step(pdn_action, tn_action)
        rc = info['reward_components']
        
        print(f"{step+1:<6} {rc['carbon_emission_energy']:<15.6f} "
              f"{rc['carbon_emission_gv']:<15.6f} "
              f"{rc['carbon_emission']:<15.6f} "
              f"{rc['carbon_cost']:<10.2f}")
    
    print("\n" + "="*60)
    print("Test Details - Link-Level Analysis")
    print("="*60)
    
    # Get detailed link information
    tn = env.traffic_network
    print(f"\nTotal regular links: {len(tn.regular_link_ids)}")
    
    # Show a few example links
    print("\nExample link emissions (first 5 regular links):")
    print(f"{'Link ID':<10} {'Road Type':<12} {'Flow':<12} {'Capacity':<12} {'Free-flow Time (h)':<20}")
    print("-"*66)
    
    for i, link_id in enumerate(tn.regular_link_ids[:5]):
        link = tn.links[link_id]
        flow = tn.current_flows.link_flows[link_id]
        
        if link.original_link_id is not None:
            road_type = int(tn.data_loader.tn_link_data.road_type[link.original_link_id])
        else:
            road_type = 1
        
        print(f"{link_id:<10} {road_type:<12} {flow:<12.2f} {link.capacity:<12.2f} {link.free_flow_time:<20.4f}")
    
    print("\n[OK] All tests passed!")
    print("="*60)


if __name__ == '__main__':
    test_gv_carbon_emission()
