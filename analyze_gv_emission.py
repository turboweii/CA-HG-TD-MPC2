"""
Analyze GV Carbon Emission Scale
"""

import numpy as np
import yaml
from src.utils.data_loader import DataLoader
from src.environment.coupled_env import CoupledEnvironment


def analyze_emission_factor():
    """Analyze emission factor values at different speeds"""
    
    print("="*70)
    print("Emission Factor Analysis")
    print("="*70)
    print(f"Formula: EF = (-0.3*v + 17.9) / (0.1*v + 3.7)")
    print()
    print(f"{'Speed (km/h)':<15} {'EF (g/km)':<15} {'EF (kg/km)':<15} {'Typical (g/km)':<15}")
    print("-"*70)
    
    for v in [10, 20, 30, 40, 50, 60, 70, 80]:
        ef_g = (-0.3*v + 17.9) / (0.1*v + 3.7)
        ef_kg = ef_g  # If we interpret it as kg/km
        typical = 250  # Typical car emission
        print(f"{v:<15} {ef_g:<15.4f} {ef_kg*1000:<15.2f} {typical:<15}")
    
    print("\nConclusion: If EF formula unit is kg/km, then values are reasonable!")
    print("           If EF formula unit is g/km, then values are TOO SMALL (1000x)!")


def analyze_actual_emissions():
    """Analyze actual emission values in the simulation"""
    
    print("\n" + "="*70)
    print("Actual Emission Scale Analysis")
    print("="*70)
    
    # Load config
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create environment
    env = CoupledEnvironment('data', config)
    env.reset()
    
    # Take a step
    pdn_action = np.zeros(env.get_pdn_action_dim())
    tn_action = np.zeros(env.get_tn_action_dim())
    _, _, _, _, info = env.step(pdn_action, tn_action)
    
    rc = info['reward_components']
    
    # Detailed breakdown
    tn = env.traffic_network
    
    total_emission_g = 0.0
    total_flow = 0.0
    total_vehicle_km = 0.0
    
    free_flow_speeds = {1: 50.0, 2: 50.0, 3: 50.0, 4: 35.0}
    
    print(f"\nLink-level analysis (first 10 regular links):")
    print(f"{'Link':<6} {'Type':<6} {'Flow':<8} {'Speed':<10} {'EF(g/km)':<12} {'Dist(km)':<10} {'Emission(g)':<15}")
    print("-"*70)
    
    for i, link_id in enumerate(tn.regular_link_ids[:10]):
        link = tn.links[link_id]
        flow = tn.current_flows.link_flows[link_id]
        
        if link.original_link_id is not None:
            road_type = int(tn.data_loader.tn_link_data.road_type[link.original_link_id])
        else:
            road_type = 1
        
        v0 = free_flow_speeds.get(road_type, 50.0)
        
        if link.capacity > 0:
            cl = 1.0 + 0.15 * (flow / link.capacity) ** 4
        else:
            cl = 1.0
        
        v = v0 / cl
        ef = (-0.3 * v + 17.9) / (0.1 * v + 3.7)
        distance = v0 * link.free_flow_time
        emission = flow * ef * distance
        
        total_emission_g += emission
        total_flow += flow
        total_vehicle_km += flow * distance
        
        print(f"{link_id:<6} {road_type:<6} {flow:<8.1f} {v:<10.2f} {ef:<12.4f} {distance:<10.2f} {emission:<15.2f}")
    
    print(f"\nAggregated statistics (first 10 links):")
    print(f"  Total flow: {total_flow:.1f} vehicles")
    print(f"  Total vehicle-km: {total_vehicle_km:.1f} veh-km")
    print(f"  Total emission: {total_emission_g:.2f} g = {total_emission_g/1e6:.6f} tons")
    print(f"  Average emission: {total_emission_g/total_vehicle_km:.4f} g/km per vehicle")
    
    print(f"\nComparison with typical values:")
    print(f"  Current avg: {total_emission_g/total_vehicle_km:.4f} g/km")
    print(f"  Typical car: 200-300 g/km")
    print(f"  Ratio: {(total_emission_g/total_vehicle_km)/250*100:.1f}% of typical")
    
    print(f"\nTotal system GV emission from test:")
    print(f"  Current: {rc['carbon_emission_gv']:.6f} tons")
    print(f"  Energy:  {rc['carbon_emission_energy']:.6f} tons")
    print(f"  Ratio:   {rc['carbon_emission_gv']/rc['carbon_emission_energy']*100:.2f}%")
    
    # Calculate what it would be if EF is in kg/km
    print(f"\nIf EF formula unit is kg/km (multiply by 1000):")
    print(f"  GV emission would be: {rc['carbon_emission_gv']*1000:.6f} tons")
    print(f"  GV/Energy ratio: {rc['carbon_emission_gv']*1000/rc['carbon_emission_energy']*100:.2f}%")
    print(f"  Average: {(total_emission_g*1000)/total_vehicle_km:.2f} g/km (REASONABLE!)")


if __name__ == '__main__':
    analyze_emission_factor()
    analyze_actual_emissions()
    
    print("\n" + "="*70)
    print("RECOMMENDATION")
    print("="*70)
    print("The emission factor formula likely has unit kg/km, not g/km.")
    print("Multiply the result by 1000 to get correct g/km values.")
    print("This will make GV emissions comparable to energy emissions.")
    print("="*70)
