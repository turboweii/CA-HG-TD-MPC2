"""EventEngine: pure (scenario, t) -> modifiers, applied per step.

The engine never mutates any environment state — it only reduces the
scenario's events to THIS STEP's modifiers:

    road_capacity  {orig_link_id: capacity factor}
    od_demand      {od_index: demand multiplier}
    station_power  {station_id: power factor}
    station_online {station_id: bool}          (station_outage)
    pv_factor      {source_index: remaining factor}   (pv_drop)
    load_factor    {pdn_bus_id: multiplier}           (load_spike)
    branch_derate  {branch_index: capacity factor}

Because the environment applies these as per-step overlays on top of its
base state and the engine forgets everything except (scenario, t):

  * pre-event trajectory is identical to a no-event baseline (no state was
    touched before the event starts);
  * after the event ends (incl. ramp recovery) all factors return to 1.0 /
    empty dicts, so there is no post-event pollution by construction;
  * the same scenario+step always yields the same modifiers, so episodes are
    exactly reproducible from the manifest alone.

Events targeting the same id (e.g. a road capacity accident from the config
AND a scenario road_capacity event) are layered with the scenario winning,
as implemented at the consumption sites.
"""

from typing import Any, Dict, List

from .scenario import EpisodeScenario, ScenarioEvent


def compute_modifiers(scenario: EpisodeScenario,
                      time_step: int) -> Dict[str, Dict[Any, float]]:
    """Return this step's modifiers for the scenario's active events.

    Empty dicts mean "no event" — the environment must behave exactly as in
    the no-scenario baseline for that channel.
    """
    road_capacity: Dict[int, float] = {}
    od_demand: Dict[int, float] = {}
    station_power: Dict[int, float] = {}
    station_online: Dict[int, bool] = {}
    pv_factor: Dict[int, float] = {}
    load_factor: Dict[int, float] = {}
    branch_derate: Dict[int, float] = {}

    for ev in scenario.events:
        if not ev.active_at(time_step):
            continue
        effect = ev.effect_at(time_step)
        if ev.event_type == 'road_capacity':
            road_capacity[ev.target_id] = effect
        elif ev.event_type == 'od_surge':
            od_demand[ev.target_id] = effect
        elif ev.event_type == 'station_derate':
            station_power[ev.target_id] = effect
        elif ev.event_type == 'station_outage':
            station_online[ev.target_id] = ev.online_at(time_step)
        elif ev.event_type == 'pv_drop':
            pv_factor[ev.target_id] = effect
        elif ev.event_type == 'load_spike':
            load_factor[ev.target_id] = effect
        elif ev.event_type == 'branch_derate':
            branch_derate[ev.target_id] = effect

    return {
        'road_capacity': road_capacity,
        'od_demand': od_demand,
        'station_power': station_power,
        'station_online': station_online,
        'pv_factor': pv_factor,
        'load_factor': load_factor,
        'branch_derate': branch_derate,
    }


def active_events(scenario: EpisodeScenario,
                  time_step: int) -> List[Dict[str, Any]]:
    """Info-dict description of the events active at ``time_step``."""
    out = []
    for ev in scenario.events:
        if not ev.active_at(time_step):
            continue
        out.append({
            'event_type': ev.event_type,
            'target_id': ev.target_id,
            'effect': ev.effect_at(time_step),
        })
    return out
