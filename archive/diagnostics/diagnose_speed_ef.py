"""
Comprehensive diagnostic: speed, EF, and carbon emission distribution
across all regular links, for understanding why carbon emissions differ
little between methods.

Now supports GV/EV flow separation and capacity scaling.
"""

import numpy as np
import yaml
from src.utils.data_loader import DataLoader
from src.environment.coupled_env import CoupledEnvironment


def ef_function(v):
    """Emission Factor: EF = (-0.3*v + 17.9) / (0.1*v + 3.7)  (kg CO2/km)"""
    return (-0.3 * v + 17.9) / (0.1 * v + 3.7)


def analyze_all_links(env):
    """Analyze speed, EF, flow/cap for ALL regular links with GV/EV breakdown"""
    tn = env.traffic_network
    free_flow_speeds = {1: 50.0, 2: 50.0, 3: 50.0, 4: 35.0}
    
    results = []
    
    for link_id in tn.regular_link_ids:
        link = tn.links[link_id]
        total_flow = tn.current_flows.link_flows[link_id]
        gv_flow = tn.current_flows.gv_link_flows[link_id]
        ev_flow = total_flow - gv_flow
        
        if link.original_link_id is not None:
            road_type = int(tn.data_loader.tn_link_data.road_type[link.original_link_id])
        else:
            road_type = 1
        
        v0 = free_flow_speeds.get(road_type, 50.0)
        
        if link.capacity > 0 and total_flow > 0:
            ratio = total_flow / link.capacity
            cl = 1.0 + 0.15 * (ratio ** 4)
        else:
            ratio = 0.0
            cl = 1.0
        
        v = v0 / cl
        ef = ef_function(v)
        distance = v0 * link.free_flow_time  # km
        
        # OLD: emission from ALL flow (incorrect)
        emission_all_kg = total_flow * ef * distance
        # NEW: emission from GV flow only (correct)
        emission_gv_kg = gv_flow * ef * distance
        
        results.append({
            'link_id': link_id,
            'road_type': road_type,
            'v0': v0,
            'capacity': link.capacity,
            'total_flow': total_flow,
            'gv_flow': gv_flow,
            'ev_flow': ev_flow,
            'gv_fraction': gv_flow / total_flow if total_flow > 0 else 0,
            'flow_cap_ratio': ratio,
            'cl': cl,
            'speed': v,
            'ef_kg_km': ef,
            'distance_km': distance,
            'emission_all_kg': emission_all_kg,
            'emission_gv_kg': emission_gv_kg,
        })
    
    return results


def print_link_table(results):
    """Print detailed link-level table with GV/EV breakdown"""
    print(f"\n{'='*140}")
    print(f"{'Link':>4} {'Type':>4} {'Cap':>6} {'Total':>7} {'GV':>7} {'EV':>7} {'GV%':>5} "
          f"{'f/c':>6} {'Speed':>8} {'EF(kg/km)':>10} {'Emis_ALL':>10} {'Emis_GV':>10} {'Diff%':>6}")
    print(f"{'-'*140}")
    
    for r in sorted(results, key=lambda x: x['flow_cap_ratio'], reverse=True):
        if r['total_flow'] <= 0:
            continue
        diff_pct = (r['emission_all_kg'] - r['emission_gv_kg']) / r['emission_all_kg'] * 100 if r['emission_all_kg'] > 0 else 0
        print(f"{r['link_id']:>4} {r['road_type']:>4} {r['capacity']:>6.1f} "
              f"{r['total_flow']:>7.1f} {r['gv_flow']:>7.1f} {r['ev_flow']:>7.1f} "
              f"{r['gv_fraction']*100:>4.0f}% {r['flow_cap_ratio']:>6.2f} "
              f"{r['speed']:>8.2f} {r['ef_kg_km']:>10.4f} "
              f"{r['emission_all_kg']:>10.1f} {r['emission_gv_kg']:>10.1f} {diff_pct:>5.1f}%")


def print_speed_distribution(results):
    """Print speed distribution summary with GV/EV comparison"""
    active = [r for r in results if r['total_flow'] > 0]
    speeds = [r['speed'] for r in active]
    ratios = [r['flow_cap_ratio'] for r in active]
    
    total_em_all = sum(r['emission_all_kg'] for r in active)
    total_em_gv = sum(r['emission_gv_kg'] for r in active)
    
    print(f"\n{'='*70}")
    print("Speed Distribution (links with flow > 0)")
    print(f"{'='*70}")
    print(f"  Number of active links: {len(speeds)}")
    
    print(f"\n  Speed (km/h):")
    print(f"    Min:    {min(speeds):>8.2f}")
    print(f"    Max:    {max(speeds):>8.2f}")
    print(f"    Mean:   {np.mean(speeds):>8.2f}")
    print(f"    Median: {np.median(speeds):>8.2f}")
    
    print(f"\n  Flow/Capacity ratio:")
    print(f"    Min:    {min(ratios):>8.3f}")
    print(f"    Max:    {max(ratios):>8.3f}")
    print(f"    Mean:   {np.mean(ratios):>8.3f}")
    
    print(f"\n  Emission Comparison (OLD vs NEW):")
    print(f"    OLD (all flow): {total_em_all:.1f} kg")
    print(f"    NEW (GV only):  {total_em_gv:.1f} kg")
    print(f"    Reduction:      {(total_em_all-total_em_gv)/total_em_all*100:.1f}%")
    
    # GV fraction distribution
    gv_fracs = [r['gv_fraction'] for r in active]
    print(f"\n  GV Fraction on active links:")
    print(f"    Min:    {min(gv_fracs)*100:>5.1f}%")
    print(f"    Max:    {max(gv_fracs)*100:>5.1f}%")
    print(f"    Mean:   {np.mean(gv_fracs)*100:>5.1f}%")
    
    # Congestion categories
    print(f"\n  Congestion Categories (GV-only emission):")
    categories = [
        ("Free flow (f/c < 0.5)", 0.0, 0.5),
        ("Light (0.5 <= f/c < 0.8)", 0.5, 0.8),
        ("Moderate (0.8 <= f/c < 1.0)", 0.8, 1.0),
        ("Heavy (1.0 <= f/c < 1.5)", 1.0, 1.5),
        ("Severe (1.5 <= f/c < 2.0)", 1.5, 2.0),
        ("Gridlock (f/c >= 2.0)", 2.0, 100.0),
    ]
    for label, lo, hi in categories:
        links = [r for r in active if lo <= r['flow_cap_ratio'] < hi]
        if links:
            em_gv = sum(r['emission_gv_kg'] for r in links)
            avg_speed = np.mean([r['speed'] for r in links])
            avg_gv_frac = np.mean([r['gv_fraction'] for r in links])
            print(f"    {label}: {len(links):>3} links, "
                  f"avg speed={avg_speed:.1f} km/h, "
                  f"GV emission={em_gv:.1f} kg ({em_gv/total_em_gv*100:.1f}%), "
                  f"avg GV%={avg_gv_frac*100:.0f}%")


def analyze_ef_sensitivity(results):
    """Analyze how sensitive EF is to small flow changes at current operating points"""
    print(f"\n{'='*70}")
    print("EF Sensitivity Analysis")
    print("(How much does EF change if flow changes by ±1 veh/h?)")
    print(f"{'='*70}")
    
    print(f"\n{'Link':>4} {'f/c':>6} {'Speed':>8} {'EF':>8} "
          f"{'EF(+1v)':>8} {'EF(-1v)':>8} {'ΔEF':>8} {'ΔEF%':>7}")
    print(f"{'-'*70}")
    
    free_flow_speeds = {1: 50.0, 2: 50.0, 3: 50.0, 4: 35.0}
    
    # Only show links with significant flow
    significant = [r for r in results if r['flow'] > 1.0]
    significant.sort(key=lambda x: x['flow_cap_ratio'], reverse=True)
    
    for r in significant[:20]:
        v0 = r['v0']
        cap = r['capacity']
        flow = r['flow']
        
        # Current
        ef_current = r['ef_kg_km']
        
        # +1 vehicle
        ratio_plus = (flow + 1) / cap
        cl_plus = 1.0 + 0.15 * (ratio_plus ** 4)
        v_plus = v0 / cl_plus
        ef_plus = ef_function(v_plus)
        
        # -1 vehicle
        ratio_minus = max(0, (flow - 1)) / cap
        cl_minus = 1.0 + 0.15 * (ratio_minus ** 4)
        v_minus = v0 / cl_minus
        ef_minus = ef_function(v_minus)
        
        delta = ef_plus - ef_minus
        delta_pct = delta / ef_current * 100 if ef_current > 0 else 0
        
        print(f"{r['link_id']:>4} {r['flow_cap_ratio']:>6.2f} {r['speed']:>8.2f} "
              f"{ef_current:>8.4f} {ef_plus:>8.4f} {ef_minus:>8.4f} "
              f"{delta:>8.4f} {delta_pct:>6.1f}%")


def analyze_carbon_breakdown(env, num_steps=10):
    """Run multiple steps and show GV vs Energy carbon breakdown"""
    print(f"\n{'='*70}")
    print(f"Carbon Emission Breakdown Over {num_steps} Steps")
    print(f"{'='*70}")
    
    env.reset()
    
    gv_emissions = []
    energy_emissions = []
    total_emissions = []
    
    print(f"\n{'Step':>4} {'Energy(ton)':>12} {'GV(ton)':>12} {'Total(ton)':>12} "
          f"{'GV%':>6} {'Cost($)':>8}")
    print(f"{'-'*60}")
    
    for step in range(num_steps):
        pdn_action = np.zeros(env.get_pdn_action_dim())
        tn_action = np.zeros(env.get_tn_action_dim())
        
        _, _, _, _, info = env.step(pdn_action, tn_action)
        rc = info['reward_components']
        
        e_energy = rc['carbon_emission_energy']
        e_gv = rc['carbon_emission_gv']
        e_total = rc['carbon_emission']
        cost = rc['carbon_cost']
        
        gv_emissions.append(e_gv)
        energy_emissions.append(e_energy)
        total_emissions.append(e_total)
        
        gv_pct = e_gv / e_total * 100 if e_total > 0 else 0
        print(f"{step+1:>4} {e_energy:>12.6f} {e_gv:>12.6f} {e_total:>12.6f} "
              f"{gv_pct:>5.1f}% {cost:>8.2f}")
    
    print(f"\n  Average Energy carbon: {np.mean(energy_emissions):.6f} tons/step")
    print(f"  Average GV carbon:     {np.mean(gv_emissions):.6f} tons/step")
    print(f"  Average Total carbon:  {np.mean(total_emissions):.6f} tons/step")
    print(f"  GV Share:              {np.mean(gv_emissions)/np.mean(total_emissions)*100:.1f}%")
    print(f"  GV Std/Mean:           {np.std(gv_emissions)/np.mean(gv_emissions)*100:.2f}%")
    print(f"  Energy Std/Mean:       {np.std(energy_emissions)/np.mean(energy_emissions)*100:.2f}%")


def analyze_ef_saturation():
    """Show that EF saturates at low speeds"""
    print(f"\n{'='*70}")
    print("EF Saturation Analysis")
    print("(EF approaches 17.9/3.7 = 4.838 as v → 0)")
    print(f"{'='*70}")
    
    ef_limit = 17.9 / 3.7
    print(f"\n  EF limit as v→0: {ef_limit:.4f} kg/km")
    print(f"\n  {'v (km/h)':>10} {'EF (kg/km)':>12} {'% of limit':>12} {'dEF/dv':>12}")
    print(f"  {'-'*50}")
    
    for v in [0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0]:
        ef = ef_function(v)
        pct = ef / ef_limit * 100
        # Derivative: dEF/dv = -2.9 / (0.1v + 3.7)^2
        dEF_dv = -2.9 / (0.1 * v + 3.7) ** 2
        print(f"  {v:>10.1f} {ef:>12.4f} {pct:>11.1f}% {dEF_dv:>12.4f}")


def run_single_scenario(config, label):
    """Run diagnostic for a single capacity scenario"""
    print(f"\n{'#'*70}")
    print(f"# SCENARIO: {label}")
    print(f"{'#'*70}")
    
    env = CoupledEnvironment('data', config)
    env.reset()
    
    # Take one step with zero action (baseline)
    pdn_action = np.zeros(env.get_pdn_action_dim())
    tn_action = np.zeros(env.get_tn_action_dim())
    env.step(pdn_action, tn_action)
    
    # 1. Analyze all links
    results = analyze_all_links(env)
    print_link_table(results)
    
    # 2. Speed distribution
    print_speed_distribution(results)
    
    # 3. Carbon breakdown
    analyze_carbon_breakdown(env, num_steps=10)
    
    # Summary
    active = [r for r in results if r['total_flow'] > 0]
    total_em_all = sum(r['emission_all_kg'] for r in active)
    total_em_gv = sum(r['emission_gv_kg'] for r in active)
    
    print(f"\n{'='*70}")
    print(f"SUMMARY: {label}")
    print(f"{'='*70}")
    print(f"  Total emission (OLD, all flow): {total_em_all:.1f} kg")
    print(f"  Total emission (NEW, GV only):  {total_em_gv:.1f} kg")
    print(f"  Reduction from GV-only fix:     {(total_em_all-total_em_gv)/total_em_all*100:.1f}%")
    
    speeds = [r['speed'] for r in active]
    ratios = [r['flow_cap_ratio'] for r in active]
    print(f"  Speed range: {min(speeds):.1f} - {max(speeds):.1f} km/h (mean {np.mean(speeds):.1f})")
    print(f"  f/c range:   {min(ratios):.2f} - {max(ratios):.2f} (mean {np.mean(ratios):.2f})")
    
    congested = [r for r in active if r['flow_cap_ratio'] >= 1.0]
    print(f"  Congested links (f/c>=1): {len(congested)}/{len(active)}")
    gridlock = [r for r in active if r['speed'] < 5.0]
    print(f"  Gridlock links (v<5):     {len(gridlock)}/{len(active)}")
    print(f"{'='*70}")
    
    return results


def main():
    print("=" * 70)
    print("COMPREHENSIVE SPEED / EF DIAGNOSTIC")
    print("With GV/EV flow separation & capacity scaling")
    print("=" * 70)
    
    # Load base config
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Scenario 1: Original capacity (scale=1.0)
    config1 = yaml.safe_load(yaml.dump(config))  # deep copy
    config1.setdefault('traffic', {})['capacity_scale'] = 1.0
    results1 = run_single_scenario(config1, "Original capacity (scale=1.0)")
    
    # Scenario 2: Doubled capacity (scale=2.0)
    config2 = yaml.safe_load(yaml.dump(config))
    config2.setdefault('traffic', {})['capacity_scale'] = 2.0
    results2 = run_single_scenario(config2, "Doubled capacity (scale=2.0)")
    
    # Scenario 3: Tripled capacity (scale=3.0)
    config3 = yaml.safe_load(yaml.dump(config))
    config3.setdefault('traffic', {})['capacity_scale'] = 3.0
    results3 = run_single_scenario(config3, "Tripled capacity (scale=3.0)")
    
    # Final comparison
    print(f"\n{'='*70}")
    print("CROSS-SCENARIO COMPARISON")
    print(f"{'='*70}")
    for label, results in [("scale=1.0", results1), ("scale=2.0", results2), ("scale=3.0", results3)]:
        active = [r for r in results if r['total_flow'] > 0]
        em_gv = sum(r['emission_gv_kg'] for r in active)
        em_all = sum(r['emission_all_kg'] for r in active)
        speeds = [r['speed'] for r in active]
        ratios = [r['flow_cap_ratio'] for r in active]
        print(f"\n  {label}:")
        print(f"    GV emission:   {em_gv:.1f} kg  (OLD all-flow: {em_all:.1f} kg)")
        print(f"    Speed range:   {min(speeds):.1f} - {max(speeds):.1f} km/h")
        print(f"    f/c range:     {min(ratios):.2f} - {max(ratios):.2f}")
        print(f"    Gridlock (v<5): {sum(1 for v in speeds if v < 5)}/{len(speeds)} links")


if __name__ == '__main__':
    main()
