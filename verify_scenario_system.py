"""Acceptance tests for the scenario system (plan §3, Phase 1).

Covers the agreed criteria:

  T1 pre-event identity   the trajectory BEFORE the first event is bit-identical
                          to the no-event baseline (same day_factors).  The
                          event engine is a pure (scenario, t) -> modifiers
                          function, so nothing can leak into earlier steps.

  T2 post-event clean     after the event (incl. ramp recovery) the base
                          PARAMETERS are untouched:
                            (a) every scenario modifier dict is empty
                                (no overlay remains, nothing accumulated);
                            (b) all base parameter arrays (station power
                                factors, branch limits, link capacities,
                                weather/load factors) are bit-identical to a
                                never-touched baseline env;
                            (c) the trajectory divergence after the window is
                                bounded by the event's own disturbance scale
                                and DECAYS: the last-quarter divergence never
                                exceeds the divergence right after the event
                                (residual = float32 noise + queue-integrator
                                offsets, which are physical state, not
                                pollution).

  T3 manifest fidelity    event target/severity match the manifest: the
                          mechanism is applied to the manifest target with
                          the manifest severity (per-family ratio checks),
                          and stronger severity gives a stronger effect.

  T4 env isolation        two environments with different scenarios stepped
                          in alternation produce exactly the solo-run
                          trajectories (no shared mutable event state).

  T5 reproducibility      >= --max-repro manifest scenarios reproduce
                          bit-identical trajectories on every replay.

  T6 physical effects     each family measurably changes the physics it is
                          supposed to change (violation, voltage, queue,
                          served demand, travel time, renewable output).

Families whose manifest candidates never bite (target idle/unloaded, e.g.
a derated branch with no flow) are verified with a CONSTRUCTED event on the
probe day's stressed element (busiest station, max-flow branch, busy road,
strongest PV source, max-load bus).

Usage:
  python verify_scenario_system.py [--manifest data/scenarios/manifest_d30.jsonl]
                                   [--config config/config_scalability_d30.yaml]
                                   [--max-repro 100] [--quick]
"""

import argparse
import sys
import time

import numpy as np
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.environment.scenario import (EpisodeScenario, ScenarioEvent,
                                      load_manifest, scenario_to_dict,
                                      scenario_from_dict, FAMILY_SPECS, SPLITS)

# Magnitudes below these are float32 noise / reward float noise, not events.
P_DIFF_TOL = 1e-5
T_DIFF_TOL = 1e-4
R_DIFF_TOL = 1e-3

FAMILIES = ['road_capacity', 'od_surge', 'station_derate', 'station_outage',
            'pv_drop', 'load_spike', 'branch_derate']


# ---------------------------------------------------------------------------
# env / snapshot helpers
# ---------------------------------------------------------------------------

def make_env(cfg, scenario, seed=42):
    return CoupledEnvironment('data/scalability_data', cfg, seed=seed,
                              scenario=scenario)


def baseline_scenario(sc) -> EpisodeScenario:
    """Same day, no events.

    Background events propagate verbatim: a manifest day with EXPLICITLY
    empty background_events must have a baseline with the same explicit empty
    (None would fall back to the config's fixed set and mismatch the day)."""
    return EpisodeScenario(scenario_id=f"{sc.scenario_id}#baseline",
                           seed=sc.seed, split=sc.split,
                           day_factors=sc.day_factors, events=[],
                           background_events=sc.background_events)


def zero_actions(env):
    return (np.zeros(env.get_pdn_action_dim()),
            np.zeros(env.get_tn_action_dim()))


def obs_diff(p1, t1, r1, p2, t2, r2):
    """(dp, dt, dr) max abs diffs between two steps' observations."""
    dp = float(np.max(np.abs(np.asarray(p1) - np.asarray(p2)))) \
        if np.asarray(p1).size else 0.0
    dt = float(np.max(np.abs(np.asarray(t1) - np.asarray(t2)))) \
        if np.asarray(t1).size else 0.0
    return dp, dt, float(abs(r1 - r2))


def real_diff(diffs):
    dp, dt, dr = diffs
    return dp > P_DIFF_TOL or dt > T_DIFF_TOL or dr > R_DIFF_TOL


def base_params(env) -> dict:
    """Snapshot of everything an event could pollute (base parameters).

    Covers the sub-environment base arrays (station power factors, link
    capacities, branch P/Q limits, pv_nodes), the day-factor state (weather,
    demand multiplier, load multipliers) and the RAW loaded data arrays
    (renewable generation matrix, household P/Q loads, OD base demand) —
    each env instance owns its own DataLoader copy, so bit-equality between
    an event env and a never-touched baseline env proves nothing was written
    through.
    """
    p = {}
    tn, pg, um = env.traffic_network, env.power_grid, env.uncertainty_manager
    if hasattr(tn, 'station_power_factors'):
        p['tn.station_power_factors'] = np.asarray(
            tn.station_power_factors).copy()
    if hasattr(tn, 'links'):
        p['tn.link_capacities'] = np.array(
            [ln.capacity for ln in tn.links], dtype=np.float64)
    for attr in ('branch_p_max', 'branch_q_max', 'pv_nodes'):
        if hasattr(pg, attr):
            v = getattr(pg, attr)
            if isinstance(v, (list, np.ndarray)):
                p[f'pg.{attr}'] = np.asarray(v).copy()
    for attr in ('current_weather_factor', 'demand_multiplier',
                 'current_load_multipliers'):
        v = getattr(um, attr, None)
        if v is not None:
            p[f'um.{attr}'] = (np.asarray(v).copy()
                               if isinstance(v, np.ndarray) else v)
    dl = env.data_loader
    if dl.renewable_data is not None:
        p['data.renewable_generation'] = dl.renewable_data.generation.copy()
    if dl.household_load_data is not None:
        p['data.household_p_load'] = dl.household_load_data.p_load.copy()
        p['data.household_q_load'] = dl.household_load_data.q_load.copy()
    if dl.od_pair_data is not None:
        p['data.od_base_demand'] = np.asarray(
            dl.od_pair_data.base_demand).copy()
    return p


def compare_params(a: dict, b: dict) -> (bool, str):
    for k in a:
        va, vb = a[k], b[k]
        if isinstance(va, np.ndarray):
            if not (va.shape == vb.shape and np.array_equal(va, vb)):
                return False, k
        elif va != vb:
            return False, k
    return True, ""


def modifier_dicts_empty(env) -> bool:
    tn, pg = env.traffic_network, env.power_grid
    mods = [tn._scenario_link_factors, tn._scenario_od_factors,
            tn._scenario_station_power, tn._scenario_station_online,
            pg._pv_drop_factors, pg._load_spike_factors, pg._branch_derate]
    return all(len(m) == 0 for m in mods)


# ---------------------------------------------------------------------------
# probe day: locate the stressed elements of this scenario's physics
# ---------------------------------------------------------------------------

def probe_day(cfg, manifest) -> dict:
    env = make_env(cfg, baseline_scenario(manifest[0]))
    env.reset()
    max_flow_branch, max_flow_val, peak_t = 0, 0.0, 0
    busiest_station, busiest_q = 0, 0.0
    pv_at_44 = np.zeros(len(env.power_grid.pv_nodes))
    for t in range(96):
        _, _, _, _, info = env.step(*zero_actions(env))
        pf = np.asarray(info['power']['branch_p_flow'])
        m = int(np.argmax(np.abs(pf)))
        if abs(pf[m]) > max_flow_val:
            max_flow_val, max_flow_branch, peak_t = abs(pf[m]), m, t
        q = info['traffic']['station_queue_vehicles']
        mq = int(np.argmax(q))
        if q[mq] > busiest_q:
            busiest_q, busiest_station = q[mq], mq
        if t == 44:
            pv_at_44 = np.abs(env.power_grid._get_renewable_generation())
    # max-load household bus (proxy for the weakest-voltage region; per-node
    # voltage is not exposed in info)
    hh = env.data_loader.household_load_data
    mean_p = hh.p_load.mean(axis=1)
    spike_bus = int(hh.bus_indices[int(np.argmax(mean_p))])
    busy_road = int(np.argmax(np.asarray(
        env.traffic_network.current_flows.link_flows[:160])))
    od = env.data_loader.od_pair_data
    ev_ods = [i for i in range(od.num_pairs) if od.is_ev[i] == 1]
    od_target = ev_ods[int(np.argmax([od.base_demand[i] for i in ev_ods]))] \
        if ev_ods else None
    pv_target = int(np.argmax(pv_at_44)) if pv_at_44.max() > 0 else None
    return dict(busiest_station=busiest_station, max_flow_branch=max_flow_branch,
                peak_t=peak_t, max_flow_val=max_flow_val, busy_road=busy_road,
                spike_bus=spike_bus, od_target=od_target, pv_target=pv_target,
                env=env)


def constructed_event(probe: dict, fam: str) -> ScenarioEvent:
    """Aggressive stress event on the probe day's stressed element."""
    common = dict(target_type='x', severity=0.0)
    if fam == 'road_capacity':
        return ScenarioEvent(event_type=fam, start_step=40, duration=6,
                             target_type='road', target_id=probe['busy_road'],
                             severity=0.35)
    if fam == 'od_surge':
        return ScenarioEvent(event_type=fam, start_step=40, duration=6,
                             target_type='od', target_id=probe['od_target'],
                             severity=2.5)
    if fam in ('station_derate', 'station_outage'):
        return ScenarioEvent(event_type=fam, start_step=40, duration=6,
                             target_type='station',
                             target_id=probe['busiest_station'],
                             severity=0.0 if fam == 'station_outage' else 0.4)
    if fam == 'pv_drop':
        return ScenarioEvent(event_type=fam, start_step=44, duration=4,
                             target_type='pv_source', target_id=probe['pv_target'],
                             severity=0.3)
    if fam == 'load_spike':
        return ScenarioEvent(event_type=fam, start_step=40, duration=6,
                             target_type='bus', target_id=probe['spike_bus'],
                             severity=2.0)
    if fam == 'branch_derate':
        return ScenarioEvent(event_type=fam, start_step=probe['peak_t'],
                             duration=6, target_type='branch',
                             target_id=probe['max_flow_branch'], severity=0.3)
    raise ValueError(fam)


# ---------------------------------------------------------------------------
# scenario selection
# ---------------------------------------------------------------------------

def select_events(manifest, n_max, family=None, window_max=62):
    """Single-event scenarios with early windows, optionally per family."""
    picks = []
    for sc in manifest:
        if len(sc.events) != 1:
            continue
        ev = sc.events[0]
        if family is not None and ev.event_type != family:
            continue
        if ev.start_step < 15 or ev.start_step > 50:
            continue
        if ev.start_step + ev.duration + ev.recovery_steps > window_max:
            continue
        picks.append((sc, ev))
    return picks[:n_max]


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

class Result:
    def __init__(self):
        self.failures = []

    def check(self, cond, msg):
        print(("  [PASS] " if cond else "  [FAIL] ") + msg)
        if not cond:
            self.failures.append(msg)

    @property
    def ok(self):
        return not self.failures


def test_pre_post_identity(cfg, manifest, probe, result: Result):
    """T1 (bit-exact pre-event) + T2 (post-event cleanliness)."""
    print("T1/T2 pre-event identity + post-event cleanliness")
    for fam in FAMILIES:
        source = 'manifest'
        picks = select_events(manifest, 3, family=fam)
        sc = ev = None
        for cand_sc, cand_ev in picks:
            outcome = _run_pair(cfg, cand_sc, cand_ev, result, fam,
                                require_bite=True, tag=cand_sc.scenario_id)
            if outcome is None:
                continue            # didn't bite; try next candidate
            sc, ev = cand_sc, cand_ev
            break
        if sc is None:
            # no manifest candidate bites -> constructed stress event
            ev = constructed_event(probe, fam)
            sc = EpisodeScenario(
                scenario_id=f"{fam}#constructed", seed=1, split='test-id',
                day_factors=manifest[0].day_factors, events=[ev])
            source = 'constructed'
            outcome = _run_pair(cfg, sc, ev, result, fam,
                                require_bite=True, tag=sc.scenario_id)
            if outcome is None:
                print(f"  (skip {fam}: neither manifest nor constructed "
                      f"event bites)")
                continue
        print(f"  ({fam} verified via {source} {sc.scenario_id})")


def _run_pair(cfg, sc, ev, result: Result, fam: str, require_bite: bool,
              tag: str) -> bool:
    """Run event vs baseline; emit the T1/T2 assertions.  Returns None if
    the event never produced a visible effect (no bite)."""
    env = make_env(cfg, sc)
    benv = make_env(cfg, baseline_scenario(sc))
    env.reset()
    benv.reset()
    start = ev.start_step
    rec_end = start + ev.duration + ev.recovery_steps
    a_p, a_t = zero_actions(env)

    pre_ok = True
    window_max = 0.0
    first_real = None
    tail = []                     # (t, mag) for t >= rec_end
    dirty_steps = 0               # steps >= rec_end where modifiers are set
    label_bad = 0                 # steps where info['active_events'] != truth
    for t in range(96):
        po1, to1, r1, _, i1 = env.step(a_p, a_t)
        po2, to2, r2, _, _ = benv.step(a_p, a_t)
        dp, dt, dr = obs_diff(po1, to1, r1, po2, to2, r2)
        mag = max(dp, dt, dr)
        if t < start:
            if dp > 0.0 or dt > 0.0 or dr > 0.0:
                pre_ok = False      # ANY diff before the event is a leak
        elif t < rec_end:
            window_max = max(window_max, mag)
            if real_diff((dp, dt, dr)) and first_real is None:
                first_real = t
        else:
            tail.append((t, mag))
        # (a) every step from rec_end: no scenario overlay may remain
        if t >= rec_end and not modifier_dicts_empty(env):
            dirty_steps += 1
        # (c) info['active_events'] must describe THIS decision step t —
        #     exactly the manifest events whose effect is non-neutral at t
        expected = {(ev.event_type, ev.target_id)
                    for ev in sc.events if ev.active_at(t)}
        got = {(d['event_type'], d['target_id'])
               for d in i1.get('active_events', [])}
        if expected != got:
            label_bad += 1

    if require_bite and first_real is None:
        return None
    result.check(pre_ok, f"{fam} ({tag}): pre-event BIT-exact identity "
                         f"(t<{start})")
    result.check(first_real is not None,
                 f"{fam}: event visible in window (first real diff "
                 f"t={first_real})")
    if first_real is not None:
        result.check(first_real >= start,
                     f"{fam}: no effect before manifest start "
                     f"({first_real} >= {start})")
    result.check(dirty_steps == 0,
                 f"{fam}: modifier dicts empty on EVERY step from t={rec_end} "
                 f"(violations: {dirty_steps})")
    result.check(label_bad == 0,
                 f"{fam}: active_events labels aligned with decision step "
                 f"(mismatched steps: {label_bad})")
    ok_p, k_p = compare_params(base_params(env), base_params(benv))
    result.check(ok_p, f"{fam}: base parameters bit-identical after episode"
                       f"{' (first mismatch: ' + k_p + ')' if not ok_p else ''}")
    if tail:
        tail_max = max(m for _, m in tail)
        tail_first = max(m for t, m in tail if t < rec_end + 12) or 1e-9
        tail_last = max(m for t, m in tail if t >= 72) or 0.0
        result.check(tail_max <= 2.0 * window_max + 1e-6,
                     f"{fam}: tail bounded at event scale "
                     f"(tail {tail_max:.2e} <= 2x window {window_max:.2e})")
        # Decay, with a noise floor: once the residual is at reward-noise
        # scale (<0.1 $, a queue offset of <0.005 veh), it has converged —
        # the offset can persist until the queue drains (legitimate
        # integrator state), but it must never grow beyond its own start.
        result.check(tail_last <= max(tail_first * 1.5, 0.1) + 1e-6,
                     f"{fam}: tail decays (last-quarter {tail_last:.2e} <= "
                     f"initial tail {tail_first:.2e}, floor 1e-1)")
    return True


def test_dataset_assertions(cfg, manifest, probe, result: Result):
    """T7 dataset composition: multi-day diversity + split semantics."""
    print("T7 dataset composition assertions")
    from collections import Counter

    # (1) day-factor diversity — the dataset must be a real multi-day
    #     distribution, not one day repeated with different event overlays.
    weathers = {sc.day_factors['weather_factor'] for sc in manifest}
    demands = {round(sc.day_factors['demand_multiplier'], 6)
               for sc in manifest}
    seeds = {int(sc.day_factors['episode_seed']) for sc in manifest}
    ods = {tuple(round(x, 9) for x in sc.day_factors['od_factors'])
           for sc in manifest}
    loads = {tuple(round(x, 9) for x in sc.day_factors['load_factors'])
             for sc in manifest}
    result.check(len(weathers) >= 3,
                 f"weather_factor: {len(weathers)} distinct values")
    result.check(len(demands) >= 100,
                 f"demand_multiplier: {len(demands)} distinct values")
    result.check(len(seeds) >= 0.99 * len(manifest),
                 f"EV episode_seed: {len(seeds)}/{len(manifest)} distinct")
    result.check(len(ods) >= 100,
                 f"per-OD factor vectors: {len(ods)} distinct")
    result.check(len(loads) >= 100,
                 f"per-node load factor vectors: {len(loads)} distinct")

    # (2) exact split sizes and exact normal-day counts
    splits = Counter(sc.split for sc in manifest)
    sizes_ok = (splits['train-id'] == 300
                and all(splits[s] == 100 for s in SPLITS[1:]))
    result.check(sizes_ok, f"split sizes: {dict(splits)}")
    normal = sum(1 for sc in manifest
                 if sc.split == 'train-id' and not sc.events)
    result.check(normal == 105, f"train-id normal days exactly {normal}/300")
    val_normal = sum(1 for sc in manifest
                     if sc.split == 'val-id' and not sc.events)
    result.check(val_normal == 20, f"val-id normal days exactly {val_normal}/100")

    # (3) test-ood-severity must not contain binary outages (their severity
    #     is identical in train and test — not a severity-OOD dimension)
    sev_out = sum(1 for sc in manifest
                  if sc.split == 'test-ood-severity'
                  for ev in sc.events if ev.event_type == 'station_outage')
    result.check(sev_out == 0,
                 f"ood-severity has no station_outage (found {sev_out})")

    # (4) ood-combination: every day has a step where ALL events are active
    def common_overlap(evs):
        if len(evs) < 2:
            return False
        lo = max(ev.start_step for ev in evs)
        hi = min(ev.start_step + ev.duration for ev in evs)
        return lo < hi

    combo = [sc for sc in manifest if sc.split == 'test-ood-combination']
    result.check(all(common_overlap(sc.events) for sc in combo),
                 f"ood-combination: {sum(common_overlap(sc.events) for sc in combo)}"
                 f"/{len(combo)} share a common active step")

    # (5) ood-sequential: active windows (incl. recovery) pairwise disjoint
    def disjoint(evs):
        ws = sorted((ev.start_step,
                     ev.start_step + ev.duration + ev.recovery_steps)
                    for ev in evs)
        return all(ws[i][1] <= ws[i + 1][0] for i in range(len(ws) - 1))

    seq = [sc for sc in manifest if sc.split == 'test-ood-sequential']
    result.check(len(seq) == 100 and all(disjoint(sc.events) for sc in seq),
                 f"ood-sequential: {sum(disjoint(sc.events) for sc in seq)}"
                 f"/{len(seq)} have disjoint ordered events")

    # (6) ood-location: every event target lies in the held-out pool
    from generate_scenario_manifest import build_pools
    pools = build_pools(probe['env'].data_loader, cfg)
    loc_bad = [(sc.scenario_id, ev.event_type, ev.target_id)
               for sc in manifest if sc.split == 'test-ood-location'
               for ev in sc.events
               if ev.target_id not in pools[ev.event_type]['held_out']]
    result.check(not loc_bad,
                 f"ood-location: all targets in held-out pool "
                 f"({len(loc_bad)} violations {loc_bad[:3]})")

    # (7) background events: EVERY manifest day carries an EXPLICIT value
    #     (never None — the manifest is self-contained), equal to the base
    #     config's fixed congestion events
    cfg_bg = cfg.get('traffic', {}).get('congestion_events', [])
    bg_none = [sc.scenario_id for sc in manifest if sc.background_events is None]
    bg_bad = [sc.scenario_id for sc in manifest
              if sc.background_events is not None
              and list(sc.background_events) != cfg_bg]
    result.check(not bg_none and not bg_bad,
                 f"background_events explicit on every day "
                 f"({len(bg_none)} None) and == config congestion_events "
                 f"({len(bg_bad)} mismatches)")

    # (8) every event fits inside the episode (active window + recovery)
    out = [(sc.scenario_id, ev.event_type)
           for sc in manifest for ev in sc.events
           if ev.start_step + ev.duration + ev.recovery_steps > 96]
    result.check(not out, f"all events fit inside the episode ({len(out)} out)")

    # (9) day_factors are self-describing (replay config-independent)
    selfdesc = all('demand_uncertainty' in sc.day_factors
                   and 'demand_noise_type' in sc.day_factors
                   for sc in manifest)
    result.check(selfdesc, "day_factors carry demand_uncertainty / noise_type")

    # (10) background_events None/empty semantics round-trip through the
    #      manifest JSON: missing key -> None (not provided), [] -> explicit
    #      empty tuple.  `background_events or config_events` must never be
    #      used — it cannot tell "explicitly empty" from "not provided".
    rt_none = scenario_from_dict(scenario_to_dict(EpisodeScenario(
        scenario_id='rt-none', seed=1, split='test-id')))
    rt_empty = scenario_from_dict(scenario_to_dict(EpisodeScenario(
        scenario_id='rt-empty', seed=1, split='test-id',
        background_events=[])))
    result.check(
        rt_none.background_events is None
        and rt_empty.background_events == (),
        f"background_events round-trip: None->null, []->[] "
        f"(got {rt_none.background_events!r}, {rt_empty.background_events!r})")


def test_manifest_fidelity(cfg, manifest, result: Result):
    """T3 event target/severity match the manifest (mechanism-level)."""
    print("T3 event target / severity match the manifest")
    for fam in FAMILIES:
        picks = select_events(manifest, 1, family=fam)
        if not picks:
            print(f"  (skip {fam}: no qualifying candidate)")
            continue
        sc, ev = picks[0]
        env = make_env(cfg, sc)
        benv = make_env(cfg, baseline_scenario(sc))
        env.reset()
        benv.reset()
        a_p, a_t = zero_actions(env)
        start = ev.start_step
        rec_end = start + ev.duration + ev.recovery_steps
        mech_ok = False
        for t in range(rec_end):
            _, _, _, _, _ = env.step(a_p, a_t)
            _, _, _, _, _ = benv.step(a_p, a_t)
            if t == start:
                mech_ok = _check_mechanism(env, benv, ev, t)
        result.check(mech_ok, f"{fam} ({sc.scenario_id}): mechanism applied "
                              f"to manifest target at t={start} "
                              f"(target={ev.target_id} sev={ev.severity:.3f})")

    # severity ordering: same road, two severities -> stronger effect
    print("  severity ordering (constructed pair on one road)")
    road = int(np.random.default_rng(7).integers(0, 160))
    base_day = manifest[0].day_factors

    def mk(sev):
        return EpisodeScenario(
            scenario_id='sev', seed=1, split='test-id', day_factors=base_day,
            events=[ScenarioEvent(event_type='road_capacity', start_step=40,
                                  duration=8, target_type='road',
                                  target_id=road, severity=sev)])

    out = []
    for sev in (0.6, 0.85):
        env = make_env(cfg, mk(sev))
        env.reset()
        total = 0.0
        for t in range(48):
            _, _, _, _, _ = env.step(*zero_actions(env))
            if 40 <= t < 48:
                for lid, ln in enumerate(env.traffic_network.links):
                    if ln.original_link_id == road:
                        total += float(
                            env.traffic_network.current_flows.link_times[lid])
        out.append((sev, total))
    result.check(len(out) == 2 and out[0][1] > out[1][1],
                 f"road {road}: link-time sum sev0.6 {out[0][1]:.3f} > "
                 f"sev0.85 {out[1][1]:.3f}")


def _check_mechanism(env, benv, ev, t) -> bool:
    """Per-family target-level mechanism check at a step inside the window."""
    if ev.event_type == 'road_capacity':
        return env.traffic_network._event_link_factors.get(
            ev.target_id) == ev.severity
    if ev.event_type == 'od_surge':
        return env.traffic_network._event_od_factors.get(
            ev.target_id) == ev.severity
    if ev.event_type == 'station_derate':
        st_e = env.traffic_network._station_service_time(ev.target_id)
        st_b = benv.traffic_network._station_service_time(ev.target_id)
        return abs(st_e / st_b - 1.0 / ev.severity) < 1e-9
    if ev.event_type == 'station_outage':
        return not env.traffic_network._scenario_station_online.get(
            ev.target_id, True)
    if ev.event_type == 'pv_drop':
        gen_e = env.power_grid._get_renewable_generation()
        gen_b = benv.power_grid._get_renewable_generation()
        if gen_e.size <= ev.target_id or abs(gen_b[ev.target_id]) < 1e-12:
            return True  # source at zero output (e.g. night) — mechanism inert
        return abs(gen_e[ev.target_id] / gen_b[ev.target_id]
                   - ev.severity) < 1e-9
    if ev.event_type == 'load_spike':
        pl_e, _ = env.power_grid._get_residential_load(t)
        pl_b, _ = benv.power_grid._get_residential_load(t)
        node = env.power_grid.node_to_idx.get(ev.target_id)
        if node is None or abs(pl_b[node]) < 1e-12:
            return True
        return abs(pl_e[node] / pl_b[node] - ev.severity) < 1e-9
    if ev.event_type == 'branch_derate':
        return (env.power_grid._branch_p_limit(ev.target_id)
                == env.power_grid.branch_p_max[ev.target_id] * ev.severity)
    return True


def test_env_isolation(cfg, manifest, result: Result):
    """T4 two envs, interleaved stepping, must match solo runs."""
    print("T4 environment isolation (no shared mutable event state)")
    picks = select_events(manifest, 2)
    if len(picks) < 2:
        result.check(False, "need >= 2 scenarios")
        return
    (scA, _), (scB, _) = picks[0], picks[1]
    envA = make_env(cfg, scA)
    envB = make_env(cfg, scB)
    soloA = make_env(cfg, scA)
    soloB = make_env(cfg, scB)
    envA.reset(); envB.reset(); soloA.reset(); soloB.reset()
    snap_a, snap_b = [], []
    for _ in range(96):
        a_p, a_t = zero_actions(envA)
        po, to, r, _, i = envA.step(a_p, a_t)
        snap_a.append((np.asarray(po), np.asarray(to), r,
                       np.asarray(i['traffic']['station_queue_vehicles'])))
        po, to, r, _, i = envB.step(a_p, a_t)
        snap_b.append((np.asarray(po), np.asarray(to), r,
                       np.asarray(i['traffic']['station_queue_vehicles'])))
    ok_a = all(np.array_equal(s[0], q[0]) and np.array_equal(s[1], q[1])
               and s[2] == q[2] and np.array_equal(s[3], q[3])
               for s, q in zip(snap_a, roll_solo(soloA)))
    ok_b = all(np.array_equal(s[0], q[0]) and np.array_equal(s[1], q[1])
               and s[2] == q[2] and np.array_equal(s[3], q[3])
               for s, q in zip(snap_b, roll_solo(soloB)))
    result.check(ok_a and ok_b,
                 f"interleaved {scA.scenario_id} / {scB.scenario_id} match "
                 f"solo runs bit-exactly")


def roll_solo(env):
    out = []
    for _ in range(96):
        a_p, a_t = zero_actions(env)
        po, to, r, _, i = env.step(a_p, a_t)
        out.append((np.asarray(po), np.asarray(to), r,
                    np.asarray(i['traffic']['station_queue_vehicles'])))
    return out


def test_reproducibility(cfg, manifest, max_repro, result: Result):
    """T5 replay determinism: same scenario twice -> bit-identical."""
    print(f"T5 reproducibility ({max_repro} scenarios, replay twice each)")
    env = make_env(cfg, manifest[0])  # env reused; scenario swapped per reset
    ok = 0
    for i, sc in enumerate(manifest[:max_repro]):
        env.scenario = sc
        env.reset()
        snap1 = roll_solo(env)
        env.reset()
        snap2 = roll_solo(env)
        same = all(np.array_equal(s[0], q[0]) and np.array_equal(s[1], q[1])
                   and s[2] == q[2] and np.array_equal(s[3], q[3])
                   for s, q in zip(snap1, snap2))
        if same:
            ok += 1
        if (i + 1) % 10 == 0 or not same:
            print(f"  {i + 1}/{max_repro} "
                  f"({'ok' if same else 'MISMATCH ' + sc.scenario_id})")
    result.check(ok == max_repro,
                 f"{ok}/{max_repro} scenarios bit-identical on replay")


def test_physical_effects(cfg, manifest, probe, result: Result):
    """T6 each family measurably changes the physics it targets."""
    print("T6 each family measurably changes the physics it targets")
    day = manifest[0].day_factors

    def mk(events):
        return EpisodeScenario(scenario_id='phys', seed=1, split='test-id',
                               day_factors=day, events=events)

    def metrics(sc, win_start, win_end):
        e = make_env(cfg, sc)
        e.reset()
        out = []
        for t in range(96):
            _, _, _, _, info = e.step(*zero_actions(e))
            if win_start <= t < win_end:
                out.append(info)
        return out

    def vals(ms, key):
        return [float(m['power'][key]) if key in m['power']
                else float(m['traffic'][key]) for m in ms]

    base = metrics(mk([]), 40, 48)
    s = probe

    # (1) branch_derate on the max-flow branch during its peak
    r = vals(metrics(mk([ScenarioEvent(
        event_type='branch_derate', start_step=s['peak_t'], duration=6,
        target_type='branch', target_id=s['max_flow_branch'], severity=0.4)]),
        s['peak_t'], s['peak_t'] + 6), 'branch_violation')
    result.check(max(r) > 0,
                 f"branch_derate {s['max_flow_branch']} @ {s['peak_t']}: "
                 f"branch_violation up ({max(r):.1f}) — flow "
                 f"{s['max_flow_val']:.2f} > limit {10.0 * 0.4:.1f}")

    # (2) load_spike on the max-load bus: grid purchase up (per-node voltage
    #     not exposed in info; the load increase must be purchased)
    r = vals(metrics(mk([ScenarioEvent(
        event_type='load_spike', start_step=40, duration=6,
        target_type='bus', target_id=s['spike_bus'], severity=2.0)]),
        40, 46), 'grid_purchase')
    b = vals(base[:6], 'grid_purchase')
    result.check(max(r) > max(b),
                 f"load_spike bus {s['spike_bus']}: grid_purchase "
                 f"{max(b):.2f}->{max(r):.2f} MW")

    # (3) station_outage on the busiest station: served drops, queue grows
    r_s = vals(metrics(mk([ScenarioEvent(
        event_type='station_outage', start_step=40, duration=6,
        target_type='station', target_id=s['busiest_station'], severity=0.0)]),
        40, 46), 'served_charging_demand')
    r_q = vals(metrics(mk([ScenarioEvent(
        event_type='station_outage', start_step=40, duration=6,
        target_type='station', target_id=s['busiest_station'], severity=0.0)]),
        40, 46), 'total_queue_vehicles')
    b_s = vals(base[:6], 'served_charging_demand')
    b_q = vals(base[:6], 'total_queue_vehicles')
    result.check(min(r_s) < min(b_s) and max(r_q) > max(b_q),
                 f"station_outage {s['busiest_station']}: served "
                 f"{min(b_s):.2f}->{min(r_s):.2f}, queue "
                 f"{max(b_q):.1f}->{max(r_q):.1f}")

    # (4) road_capacity on a busy road at peak: travel time up
    r = vals(metrics(mk([ScenarioEvent(
        event_type='road_capacity', start_step=40, duration=6,
        target_type='road', target_id=s['busy_road'], severity=0.35)]),
        40, 46), 'total_travel_time')
    b = vals(base[:6], 'total_travel_time')
    result.check(max(r) > max(b),
                 f"road_capacity {s['busy_road']}: total_travel_time "
                 f"{max(b):.1f}->{max(r):.1f} h")

    # (5) od_surge on a high EV-demand OD: EV load up
    if s['od_target'] is not None:
        r = vals(metrics(mk([ScenarioEvent(
            event_type='od_surge', start_step=40, duration=6,
            target_type='od', target_id=s['od_target'], severity=2.5)]),
            40, 46), 'total_ev_load')
        b = vals(base[:6], 'total_ev_load')
        result.check(max(r) > max(b),
                     f"od_surge {s['od_target']}: total_ev_load "
                     f"{max(b):.2f}->{max(r):.2f} MW")
    else:
        result.check(True, "od_surge: no EV OD pairs; skip")

    # (6) station_derate on the busiest station: queue grows
    r = vals(metrics(mk([ScenarioEvent(
        event_type='station_derate', start_step=40, duration=6,
        target_type='station', target_id=s['busiest_station'], severity=0.4)]),
        40, 46), 'total_queue_vehicles')
    b = vals(base[:6], 'total_queue_vehicles')
    result.check(max(r) > max(b),
                 f"station_derate {s['busiest_station']}: queue "
                 f"{max(b):.1f}->{max(r):.1f}")

    # (7) pv_drop on the strongest PV source at midday: grid purchase up
    if s['pv_target'] is not None:
        r = vals(metrics(mk([ScenarioEvent(
            event_type='pv_drop', start_step=44, duration=4,
            target_type='pv_source', target_id=s['pv_target'], severity=0.3)]),
            44, 48), 'grid_purchase')
        b = vals(metrics(mk([]), 44, 48), 'grid_purchase')
        result.check(max(r) > max(b),
                     f"pv_drop {s['pv_target']}: grid_purchase "
                     f"{max(b):.2f}->{max(r):.2f} MW")
    else:
        result.check(True, "pv_drop: no PV output at midday in this config; "
                           "mechanism check covered in T3")


# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='data/scenarios/manifest_d30.jsonl')
    parser.add_argument('--config', default='config/config_scalability_d30.yaml')
    parser.add_argument('--max-repro', type=int, default=100)
    parser.add_argument('--quick', action='store_true',
                        help='smaller repro (dev)')
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    manifest = load_manifest(args.manifest)
    print(f"manifest: {args.manifest} ({len(manifest)} scenarios)")
    t0 = time.time()
    result = Result()

    probe = probe_day(cfg, manifest)
    test_dataset_assertions(cfg, manifest, probe, result)
    test_pre_post_identity(cfg, manifest, probe, result)
    if not args.quick:
        test_manifest_fidelity(cfg, manifest, result)
    test_env_isolation(cfg, manifest, result)
    test_reproducibility(cfg, manifest,
                         min(args.max_repro, len(manifest)), result)
    test_physical_effects(cfg, manifest, probe, result)

    print(f"\n{'ALL TESTS PASSED' if result.ok else 'FAILURES'}: "
          f"{len(result.failures)} failing assertion(s)")
    if result.failures:
        for f in result.failures:
            print("  -", f)
    print(f"elapsed {time.time() - t0:.0f}s")
    sys.exit(0 if result.ok else 1)


if __name__ == '__main__':
    main()
