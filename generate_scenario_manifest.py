"""Generate the scenario manifest (plan §3.3 / §3.4).

A manifest is a JSONL file of EpisodeScenario objects; every episode of every
split is fully described (day_factors + events), so replaying it is exact and
requires NO resampling.  The stochastic environment path draws days from the
SAME UncertaintyManager.sample_day_factors, so a manifest day is exactly the
day the environment would have sampled for the same seed.

Splits (plan §3.4):
  train-id               event locations from the train pool (70% of each
                         target space), severities within the train range
  val-id / test-id       same locations and range, different days
  test-ood-severity      severities outside the train range
  test-ood-location      events ONLY on the held-out 20% pool
  test-ood-combination   2-3 events from DIFFERENT scenario families

test-ood-topology (N-1 reconfiguration) and stress-adversarial are reserved
for later phases.  train-id also contains normal (event-free) days so the
world model learns the no-event baseline too.

Usage:
  python generate_scenario_manifest.py \
      --manifest-config config/scenario_manifest_d30.yaml
"""

import argparse
import hashlib
import sys

import numpy as np
import yaml

from src.environment.scenario import (
    EpisodeScenario, ScenarioEvent, SPLITS, write_manifest, manifest_stats,
    SCENARIO_FAMILIES,
)
from src.utils.data_loader import DataLoader
from src.utils.uncertainty import UncertaintyManager

# ---------------------------------------------------------------------------
# Severity / timing sampling
# ---------------------------------------------------------------------------

# family -> (severity kind, train range, ood-severity range)
# factor: lower = more severe (remaining fraction).  Train floor 0.5 ensures
# events are visible ABOVE the daily noise floor (weather 0.45..1.0, per-OD
# demand +/-0.12, load +/-0.08) — the context GRU must be able to detect them.
FAMILY_SEVERITY = {
    'road_capacity': ('factor', (0.50, 0.80), (0.20, 0.45)),
    'od_surge': ('multiplier', (1.30, 2.20), (2.40, 3.00)),
    'station_derate': ('factor', (0.50, 0.80), (0.20, 0.45)),
    'station_outage': ('binary', None, None),
    'pv_drop': ('factor', (0.50, 0.80), (0.20, 0.45)),
    'load_spike': ('multiplier', (1.30, 2.20), (2.40, 3.00)),
    'branch_derate': ('factor', (0.50, 0.80), (0.20, 0.45)),
}

# Family sampling weights per split.  train/val/test-id share the same
# distribution; ood-location mirrors it (on the held-out pool); the
# severity/combination splits put more weight on the grid + station side.
SPLIT_FAMILY_WEIGHTS = {
    'train-id': {'road_capacity': 2, 'od_surge': 2, 'station_derate': 2,
                 'station_outage': 1, 'pv_drop': 1, 'load_spike': 1,
                 'branch_derate': 1},
    'val-id': {'road_capacity': 2, 'od_surge': 2, 'station_derate': 2,
               'station_outage': 1, 'pv_drop': 1, 'load_spike': 1,
               'branch_derate': 1},
    'test-id': {'road_capacity': 2, 'od_surge': 2, 'station_derate': 2,
                'station_outage': 1, 'pv_drop': 1, 'load_spike': 1,
                'branch_derate': 1},
    'test-ood-severity': {'road_capacity': 1, 'od_surge': 1,
                          'station_derate': 2, 'station_outage': 2,
                          'pv_drop': 1, 'load_spike': 2, 'branch_derate': 2},
    'test-ood-location': {'road_capacity': 2, 'od_surge': 2,
                          'station_derate': 2, 'station_outage': 1,
                          'pv_drop': 1, 'load_spike': 1, 'branch_derate': 1},
    'test-ood-combination': {'road_capacity': 1, 'od_surge': 1,
                             'station_derate': 2, 'station_outage': 2,
                             'pv_drop': 2, 'load_spike': 2, 'branch_derate': 2},
    'test-ood-sequential': {'road_capacity': 1, 'od_surge': 1,
                            'station_derate': 2, 'station_outage': 2,
                            'pv_drop': 2, 'load_spike': 2, 'branch_derate': 2},
}


def sample_severity(rng, event_type: str, ood_severity: bool) -> float:
    kind, train_range, ood_range = FAMILY_SEVERITY[event_type]
    if kind == 'binary':
        return 0.0
    lo, hi = ood_range if ood_severity else train_range
    return float(rng.uniform(lo, hi))


def _sample_recovery(rng, event_type: str, cfg: dict) -> tuple:
    """(recovery, recovery_steps).  Outages are binary (the station is back at
    full power at once); everything else ramps with probability
    ramp_probability."""
    if event_type == 'station_outage':
        return 'step', 0
    if rng.random() < cfg['ramp_probability']:
        rec_lo, rec_hi = cfg['recovery_steps']
        return 'ramp', int(rng.integers(rec_lo, rec_hi + 1))
    return 'step', 0


def sample_timing(rng, event_type: str, episode_length: int,
                  cfg: dict) -> dict:
    """Sample start/duration/recovery for an event.

    pv_drop is biased into daylight hours (PV output is 0 at night).
    """
    if event_type == 'pv_drop':
        start_lo, start_hi = 28, 60   # ~10:00-15:00
        dur_lo, dur_hi = 4, 12
    else:
        start_lo, start_hi = cfg['start_window']
        dur_lo, dur_hi = cfg['duration']
    start = int(rng.integers(start_lo, start_hi + 1))
    duration = int(rng.integers(dur_lo, dur_hi + 1))
    recovery, recovery_steps = _sample_recovery(rng, event_type, cfg)
    # Keep the WHOLE event (active window + ramp recovery) inside the
    # episode, so every event has a clean post-event window for comparison.
    start = min(start, max(0, episode_length - duration - recovery_steps - 2))
    return {'start_step': start, 'duration': duration,
            'recovery': recovery, 'recovery_steps': recovery_steps}


def sample_combination_timing(rng, event_types: list, episode_length: int,
                              cfg: dict) -> list:
    """Timing for a COMPOUND shock: every event's active window shares a
    common intersection, so the day has a step where all events are
    simultaneously active.

    offset in [0, 4), duration in [4, 9)  =>  common intersection
    [anchor + max(offset), anchor + min(offset+duration)) is always non-empty.
    """
    lo, hi = cfg['start_window']
    anchor = int(rng.integers(lo, min(hi, episode_length - 24) + 1))
    timings = []
    for et in event_types:
        duration = int(rng.integers(4, 9))
        offset = int(rng.integers(0, 4))
        recovery, recovery_steps = _sample_recovery(rng, et, cfg)
        timings.append({'start_step': anchor + offset, 'duration': duration,
                        'recovery': recovery, 'recovery_steps': recovery_steps})
    return timings


def sample_sequential_timing(rng, event_types: list, episode_length: int,
                             cfg: dict) -> list:
    """Timing for SEQUENTIAL incidents: ordered, pairwise disjoint active
    windows (including recovery) with a gap between them.  Returns fewer
    events than requested if the episode runs out of space."""
    lo, _ = cfg['start_window']
    cursor = int(rng.integers(lo, min(lo + 18, episode_length - 40)))
    timings = []
    for et in event_types:
        duration = int(rng.integers(cfg['duration'][0], cfg['duration'][1] + 1))
        recovery, recovery_steps = _sample_recovery(rng, et, cfg)
        timings.append({'start_step': cursor, 'duration': duration,
                        'recovery': recovery, 'recovery_steps': recovery_steps})
        cursor = cursor + duration + recovery_steps + int(rng.integers(4, 12))
        if cursor > episode_length - 20:
            break
    return timings


# ---------------------------------------------------------------------------
# Location pools
# ---------------------------------------------------------------------------

def build_pools(data_loader, env_config: dict) -> dict:
    """Per-family target id pools, split into train (70%) / held-out (20%).

    The remaining 10% is unused (buffer).  Pools are carved with a fixed
    seed so they are stable across regenerations.
    """
    od = data_loader.od_pair_data
    fcs = data_loader.fcs_data
    branch = data_loader.branch_data
    tn = data_loader.tn_link_data
    renewable = data_loader.renewable_data
    household = data_loader.household_load_data

    pv_nodes = env_config.get('power_grid', {}).get('pv_nodes', [9, 12])
    # Renewable sources actually consumed by the grid: the first
    # len(pv_nodes) columns of the generation matrix; only PV-named ones.
    pv_pool = [i for i in (renewable.pv_indices if renewable else [])
               if i < len(pv_nodes)]

    raw = {
        'road_capacity': list(range(tn.num_links)),
        'od_surge': list(range(od.num_pairs)) if od else [],
        'station_derate': list(range(fcs.num_stations)) if fcs else [],
        'station_outage': list(range(fcs.num_stations)) if fcs else [],
        'pv_drop': pv_pool,
        'load_spike': [int(b) for b in household.bus_indices] if household else [],
        'branch_derate': list(range(branch.num_branches)),
    }
    pools = {}
    rng = np.random.default_rng(12345)
    for family, ids in raw.items():
        ids = sorted(ids)
        rng.shuffle(ids)
        n_train = int(round(0.7 * len(ids)))
        n_heldout = int(round(0.2 * len(ids)))
        pools[family] = {
            'train': ids[:n_train],
            'held_out': ids[n_train:n_train + n_heldout],
        }
    return pools


# ---------------------------------------------------------------------------
# Scenario generation
# ---------------------------------------------------------------------------

def _pick_target(rng, pool: list) -> int:
    return int(rng.choice(pool))


def _make_event(rng, event_type: str, pool: list, ood_severity: bool,
                episode_length: int, timing_cfg: dict,
                family_spec: tuple) -> ScenarioEvent:
    target_type, _, _ = family_spec
    timing = sample_timing(rng, event_type, episode_length, timing_cfg)
    return ScenarioEvent(
        event_type=event_type,
        target_type=target_type,
        target_id=_pick_target(rng, pool),
        severity=sample_severity(rng, event_type, ood_severity),
        **timing,
    )


def _generate_split(scenarios: list, split: str, num_days: int, cfg: dict,
                    pools: dict, num_od_pairs: int, num_nodes: int,
                    env_config: dict, rng) -> list:
    """Generate ``num_days`` scenarios for one split and append to ``scenarios``."""
    from src.environment.scenario import FAMILY_SPECS
    episode_length = cfg['episode_length']
    normal_fraction = cfg.get('normal_fraction', {}).get(split, 0.0)
    weights = SPLIT_FAMILY_WEIGHTS[split]
    family_names = list(weights.keys())

    # Exact normal-day count, not per-day Bernoulli: the split's composition
    # is part of the dataset definition (e.g. train-id is exactly 35% normal).
    normal_count = int(round(normal_fraction * num_days))
    normal_flags = [False] * num_days
    normal_flags[:normal_count] = [True] * normal_count
    rng.shuffle(normal_flags)

    # test-ood-severity draws every eligible family with OOD severity; binary
    # outages are excluded (their severity is fixed at 0.0 in train AND test,
    # so they are not a severity-OOD dimension).
    eligible = ([f for f in family_names if FAMILY_SEVERITY[f][0] != 'binary']
                if split == 'test-ood-severity' else family_names)
    family_weights = np.array([weights[f] for f in eligible], dtype=float)
    family_weights /= family_weights.sum()

    # Deterministic background incidents (the base config's fixed congestion
    # events) are written into every manifest day so the manifest is fully
    # self-contained and replay does not depend on the replaying config.
    # Always an explicit list (config null/absent -> []): manifest-written
    # days never carry None ("not provided" is reserved for hand-built
    # scenarios that genuinely want the config fallback).
    background_events = (env_config.get('traffic', {})
                         .get('congestion_events') or [])

    for i in range(num_days):
        day_seed = int(rng.integers(0, 2**31 - 1))
        um = UncertaintyManager(env_config, seed=day_seed)
        day_factors = um.sample_day_factors(num_od_pairs, num_nodes)

        events = []
        if not normal_flags[i]:
            if split in ('test-ood-combination', 'test-ood-sequential'):
                # 2-3 events, each from a DIFFERENT scenario family
                # (Traffic/Station/Renewable/Grid), so compounds never
                # double-count the same physical channel.
                n_events = int(rng.integers(2, 4))
                scen_fams = ['Traffic', 'Station', 'Renewable', 'Grid']
                rng.shuffle(scen_fams)
                chosen = []
                for fam in scen_fams[:n_events]:
                    members = [f for f in SCENARIO_FAMILIES[fam]
                               if pools.get(f)]
                    if members:
                        chosen.append(rng.choice(members))
            else:
                chosen = [eligible[int(rng.choice(len(eligible),
                                                  p=family_weights))]]
            if split == 'test-ood-combination':
                timings = sample_combination_timing(
                    rng, chosen, episode_length, cfg)
            elif split == 'test-ood-sequential':
                timings = sample_sequential_timing(
                    rng, chosen, episode_length, cfg)
            else:
                timings = [sample_timing(rng, et, episode_length, cfg)
                           for et in chosen]
            used_targets = set()
            for event_type, timing in zip(chosen, timings):
                pool = pools[event_type][
                    'held_out' if split == 'test-ood-location' else 'train']
                if not pool:
                    continue
                # Retry on target collision (compound scenarios may share a
                # target space across families).
                target_id = None
                for _ in range(20):
                    cand = _pick_target(rng, pool)
                    if cand not in used_targets:
                        target_id = cand
                        break
                if target_id is None:
                    continue
                used_targets.add(target_id)
                events.append(ScenarioEvent(
                    event_type=event_type,
                    target_type=FAMILY_SPECS[event_type][0],
                    target_id=target_id,
                    severity=sample_severity(
                        rng, event_type,
                        ood_severity=(split == 'test-ood-severity')),
                    **timing,
                ))

        scenarios.append(EpisodeScenario(
            scenario_id=f"{split}#{i:04d}",
            seed=day_seed,
            split=split,
            day_factors=day_factors,
            events=events,
            background_events=background_events,
        ))
    return scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-config', required=True,
                        help='manifest generation config YAML')
    args = parser.parse_args()

    mcfg = yaml.safe_load(open(args.manifest_config))
    cfg = mcfg['manifest']
    env_config = yaml.safe_load(open(cfg['base_config']))

    data_loader = DataLoader(cfg.get('data_dir', 'data'), env_config=env_config)
    data_loader.load_all()

    od = data_loader.od_pair_data
    branch = data_loader.branch_data
    num_od_pairs = od.num_pairs if od else 0
    num_nodes = len(set(branch.from_node) | set(branch.to_node))

    pools = build_pools(data_loader, env_config)

    scenarios = []
    for split in SPLITS:
        num_days = int(cfg['num_days'].get(split, 0))
        if num_days <= 0:
            continue
        split_rng = np.random.default_rng(
            int(cfg['seed']) + int(hashlib.sha256(split.encode()).hexdigest()[:8], 16))
        scenarios = _generate_split(
            scenarios, split, num_days, cfg, pools, num_od_pairs, num_nodes,
            env_config, split_rng)

    write_manifest(scenarios, cfg['output'])
    stats = manifest_stats(scenarios)
    print(f"wrote {stats['total']} scenarios -> {cfg['output']}")
    print("by split:", stats['by_split'])
    print("event counts:", stats['event_counts'])


if __name__ == '__main__':
    main()
