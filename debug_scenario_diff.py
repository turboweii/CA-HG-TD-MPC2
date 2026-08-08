"""Debug: which channel actually differs between scenario env and baseline."""
import numpy as np
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.environment.scenario import EpisodeScenario, load_manifest

STATION_FEAT_DIM = 5

def pick(manifest, family):
    for sc in manifest:
        if len(sc.events) == 1 and sc.events[0].event_type == family:
            ev = sc.events[0]
            if ev.start_step < 15 or ev.start_step > 50:
                continue
            if ev.start_step + ev.duration + ev.recovery_steps > 62:
                continue
            return sc, ev
    return None, None

def main():
    cfg = yaml.safe_load(open('config/config_scalability_d30.yaml'))
    manifest = load_manifest('data/scenarios/manifest_d30.jsonl')
    for fam in ['road_capacity', 'od_surge', 'station_derate', 'station_outage',
                'pv_drop', 'load_spike', 'branch_derate']:
        sc, ev = pick(manifest, fam)
        if sc is None:
            print(f"== {fam}: no pick")
            continue
        base = EpisodeScenario(scenario_id='b', seed=sc.seed, split=sc.split,
                               day_factors=sc.day_factors, events=[])
        env = CoupledEnvironment('data/scalability_data', cfg, seed=42,
                                 scenario=sc)
        benv = CoupledEnvironment('data/scalability_data', cfg, seed=42,
                                  scenario=base)
        env.reset(); benv.reset()
        start, rec_end = ev.start_step, ev.start_step + ev.duration + ev.recovery_steps
        print(f"== {fam} {sc.scenario_id}: target={ev.target_id} sev={ev.severity:.3f} "
              f"win=[{start},{rec_end})")
        a_p = np.zeros(env.get_pdn_action_dim())
        a_t = np.zeros(env.get_tn_action_dim())
        for t in range(96):
            po1, to1, r1, _, i1 = env.step(a_p, a_t)
            po2, to2, r2, _, i2 = benv.step(a_p, a_t)
            dp = np.abs(np.asarray(po1) - np.asarray(po2))
            dt = np.abs(np.asarray(to1) - np.asarray(to2))
            dq = np.abs(i1['traffic']['station_queue_vehicles']
                        - i2['traffic']['station_queue_vehicles'])
            if dp.max() > 0 or dt.max() > 0 or r1 != r2:
                # locate the pdn obs channel
                ch = ''
                if dp.max() > 0:
                    idx = int(np.argmax(dp))
                    if idx >= 5:
                        row, col = divmod(idx - 5, STATION_FEAT_DIM)
                        ch = f"station{row}.feat{col} (d={dp[idx]:.4g})"
                    else:
                        ch = f"scalar[{idx}] (d={dp[idx]:.4g})"
                tag = 'WIN' if start <= t < rec_end else 'OUT'
                print(f"  t={t:3d} [{tag}] dp_max={dp.max():.3g} {ch} "
                      f"dt_max={dt.max():.3g} dr={r1-r2:+.4g} dq_max={dq.max():.3g} "
                      f"q15={dq[15] if dq.size > 15 else 0:.3g}")
        # mechanism sanity
        print(f"  mods at t=95: link={env.traffic_network._scenario_link_factors} "
              f"od={env.traffic_network._scenario_od_factors} "
              f"st={env.traffic_network._scenario_station_power} "
              f"branch={env.power_grid._branch_derate}")

if __name__ == '__main__':
    main()
