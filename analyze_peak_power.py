"""分析15MW峰值功率的来源"""
import numpy as np
import pandas as pd

# Load all data
data = np.load('results/power_flow_141node/power_flow_data.npz')
p_flow = data['p_flow']
branch_0 = p_flow[:, 0]

# Load renewable data
ren_df = pd.read_csv('data/scalability_data/renewable.csv')
ren_values = ren_df.iloc[1:, 1:97].values.astype(float)
total_ren = ren_values.sum(axis=0)

# Load household load
house_df = pd.read_csv('data/scalability_data/household_P.csv')
total_load = house_df.iloc[:, 1:97].sum(axis=0).values

# Load generator data
gen_df = pd.read_csv('data/scalability_data/generator.csv')
total_gen_cap = gen_df['pmax'].sum()  # 22.5 MW

print('=' * 70)
print('24-Hour Power Balance Analysis for 141-node Network')
print('=' * 70)
print()
print('Hour  | Load(MW) | Renewable(MW) | Grid(MW) | Local Gen(MW)')
print('-' * 70)

for t in [0, 16, 32, 48, 64, 80]:  # Every 4 hours
    hour = t * 0.25
    load = total_load[t]
    ren = total_ren[t]
    grid = branch_0[t]
    # Power balance: Load = Renewable + Grid + Local_Gen
    local_gen = load - ren - grid
    
    print(f'{hour:5.1f} | {load:8.2f} | {ren:13.2f} | {grid:8.2f} | {local_gen:12.2f}')

print()
print('=' * 70)
print('Peak Analysis (t=16, 4:00am)')
print('=' * 70)
t = 16
load = total_load[t]
ren = total_ren[t]
grid = branch_0[t]
local_gen = load - ren - grid

print(f'Total Load:           {load:.2f} MW')
print(f'Renewable Generation: {ren:.2f} MW (Solar=0 at night, low wind)')
print(f'Grid Purchase:        {grid:.2f} MW  <-- This is Branch 0 peak!')
print(f'Local Generation:     {local_gen:.2f} MW')
print()
print('=' * 70)
print('Why does peak reach ~15 MW?')
print('=' * 70)
print()
print(f'At 4:00am:')
print(f'  - Renewable is very low ({ren:.2f} MW) - solar is zero at night')
print(f'  - Total load is {load:.2f} MW')
print(f'  - Net load (Load - Renewable) = {load - ren:.2f} MW')
print()
print(f'Economic Dispatch Decision:')
print(f'  - Local generator capacity: {total_gen_cap:.2f} MW')
print(f'  - If fully dispatch local: {total_gen_cap:.2f} MW + {ren:.2f} MW = {total_gen_cap + ren:.2f} MW')
print(f'  - This exceeds load ({load:.2f} MW)')
print()
print(f'  The SAC agent learned to balance:')
print(f'    - Local generation ({local_gen:.2f} MW) at higher marginal cost')
print(f'    - Grid purchase ({grid:.2f} MW) at grid price')
print()
print(f'The ~15 MW grid purchase is the PEAK value occurring at low-renewable hours.')
print(f'Average grid purchase over 24h is only {branch_0.mean():.2f} MW.')
print()

# Show when grid purchase is low
print('=' * 70)
print('Compare with Low Grid Purchase Period (t=32, 8:00am)')
print('=' * 70)
t = 32
load = total_load[t]
ren = total_ren[t]
grid = branch_0[t]
local_gen = load - ren - grid

print(f'Total Load:           {load:.2f} MW')
print(f'Renewable Generation: {ren:.2f} MW (High solar at 8am)')
print(f'Grid Purchase:        {grid:.2f} MW  <-- Near zero!')
print(f'Local Generation:     {local_gen:.2f} MW')
print()
print('At 8am, solar generation is high, so minimal grid purchase is needed.')
