"""Scenario system for the RiskSafe coupled power-traffic environment (plan §3).

Every episode is generated from an immutable ``EpisodeScenario``; the
environment applies the scenario's events step-by-step through the
``EventEngine`` (see ``event_engine.py``). The same scenario gives the same
exogenous trajectory to any policy, so neutral / RL / optimization baselines
are compared on identical scenario streams.

Event families (phase 1 — the plan's recommended first-experiment set, §3.3):

    family           target_type   severity meaning                    range
    road_capacity    road          effective capacity factor          [0.2, 1.0]
    od_surge         od            OD demand multiplier               [1.0, 3.0]
    station_derate   station       charging-power factor              [0.2, 1.0]
    station_outage   station       station offline (severity unused)  -
    pv_drop          pv_source     remaining renewable factor         [0.2, 1.0]
    load_spike       bus           nodal P/Q load multiplier          [1.0, 3.0]
    branch_derate    branch        thermal capacity factor            [0.2, 1.0]

Capacity-type factors are clamped >= 0.2 (not 0): a zero capacity would make
BPR travel times unbounded, and a zero charging power makes plug occupancy
diverge — both are modeling cliffs, not physics.

Information events (noise/delay/loss) and branch outage / N-1 are reserved for
later phases: they are observation-only or topology-changing, respectively.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Event definitions
# ---------------------------------------------------------------------------

# family -> (target_type, severity kind, (min, max))
#   kind 'factor': remaining fraction, lower = more severe (e.g. capacity 0.2)
#   kind 'multiplier': amplification, higher = more severe (e.g. demand 3.0)
FAMILY_SPECS: Dict[str, tuple] = {
    "road_capacity": ("road", "factor", (0.2, 1.0)),
    "od_surge": ("od", "multiplier", (1.0, 3.0)),
    "station_derate": ("station", "factor", (0.2, 1.0)),
    "station_outage": ("station", "factor", (0.0, 0.0)),
    "pv_drop": ("pv_source", "factor", (0.2, 1.0)),
    "load_spike": ("bus", "multiplier", (1.0, 3.0)),
    "branch_derate": ("branch", "factor", (0.2, 1.0)),
}

# Event families per scenario family (plan §3.2 table). Compound scenarios
# combine events from DIFFERENT scenario families.
SCENARIO_FAMILIES = {
    "Normal": [],
    "Traffic": ["road_capacity", "od_surge"],
    "Station": ["station_derate", "station_outage"],
    "Renewable": ["pv_drop"],
    "Grid": ["load_spike", "branch_derate"],
    "Information": [],  # reserved (observation-only), phase 2
    "Compound": [],  # composed at generation time from the families above
}


@dataclass(frozen=True)
class ScenarioEvent:
    """A single exogenous event inside an episode (immutable).

    active while  start_step <= t < start_step + duration.
    If recovery == "ramp", after the duration the effect linearly returns to
    neutral (factor 1.0 / multiplier 1.0) over ``recovery_steps``; with
    recovery == "step" the effect ends abruptly.
    """

    event_type: str  # one of FAMILY_SPECS
    start_step: int
    duration: int
    target_type: str  # must match FAMILY_SPECS[event_type][0]
    target_id: int
    severity: float  # semantics per FAMILY_SPECS
    recovery: str = "step"  # "step" | "ramp"
    recovery_steps: int = 0

    def __post_init__(self) -> None:
        if self.event_type not in FAMILY_SPECS:
            raise ValueError(f"unknown event_type {self.event_type!r}; "
                             f"known: {sorted(FAMILY_SPECS)}")
        spec_type, kind, (lo, hi) = FAMILY_SPECS[self.event_type]
        if self.target_type != spec_type:
            raise ValueError(
                f"{self.event_type} requires target_type {spec_type!r}, "
                f"got {self.target_type!r}")
        if self.duration < 1:
            raise ValueError(f"duration must be >= 1, got {self.duration}")
        if self.start_step < 0:
            raise ValueError(f"start_step must be >= 0, got {self.start_step}")
        if self.recovery not in ("step", "ramp"):
            raise ValueError(f"recovery must be 'step' or 'ramp', "
                             f"got {self.recovery!r}")
        if self.recovery == "ramp" and self.recovery_steps < 1:
            raise ValueError("ramp recovery requires recovery_steps >= 1")
        if self.event_type == "station_outage":
            # Outages are binary: the station is offline during the active
            # window and back at full power afterwards. Severity is unused
            # and recovery must be abrupt (no meaningful power ramp).
            if self.severity != 0.0:
                raise ValueError("station_outage severity must be 0.0")
            if self.recovery != "step":
                raise ValueError("station_outage recovery must be 'step'")
        elif not lo <= self.severity <= hi:
            raise ValueError(
                f"{self.event_type} severity must be in [{lo}, {hi}], "
                f"got {self.severity}")

    # -- effect helpers -----------------------------------------------------
    def ends_at(self) -> int:
        """First step AFTER the event duration (start of recovery)."""
        return self.start_step + self.duration

    def neutral_value(self) -> float:
        return 1.0  # every family's neutral effect is 1.0 (no change)

    def effect_at(self, time_step: int) -> float:
        """Effect factor at a given step: severity while active, linear ramp
        back to 1.0 during recovery, else 1.0 (no effect)."""
        t = time_step
        if t < self.start_step:
            return 1.0
        if t < self.ends_at():
            return self.severity
        if self.recovery == "ramp":
            end = self.ends_at()
            total = self.recovery_steps
            done = t - end
            if done < total:
                frac = done / total
                return self.severity + (1.0 - self.severity) * frac
        return 1.0

    def online_at(self, time_step: int) -> bool:
        """For outage events: True once the station can serve again."""
        return self.effect_at(time_step) >= 1.0

    def active_at(self, time_step: int) -> bool:
        return self.effect_at(time_step) != 1.0


# ---------------------------------------------------------------------------
# Episode scenario + manifest IO
# ---------------------------------------------------------------------------

# Splits per plan §3.4. test-ood-topology is reserved (derating only keeps the
# topology connected in phase 1); stress-adversarial is phase 2.
# test-ood-combination = compound shocks (all events share a common active
# step); test-ood-sequential = ordered, disjoint incidents on the same day.
SPLITS = [
    "train-id", "val-id", "test-id",
    "test-ood-severity", "test-ood-location",
    "test-ood-combination", "test-ood-sequential",
]
RESERVED_SPLITS = ["test-ood-topology", "stress-adversarial"]


@dataclass(frozen=True)
class EpisodeScenario:
    """Immutable description of one episode (a day).

    day_factors are the episode-level exogenous factors sampled by
    UncertaintyManager.sample_day_factors (weather, demand multiplier,
    per-OD factors, load multipliers, EV-population episode seed). Storing the
    sampled values (not just the seed) makes manifests self-contained and
    auditable; replaying a manifest must NOT resample anything.

    ``events`` is stored as a tuple of ScenarioEvent (frozen dataclass
    normalizes lists to tuples in ``__post_init__``); ``background_events`` is
    a tuple of event dicts, or None when the scenario does not provide any
    (see below).  ``day_factors`` stays a plain dict for JSON round-trips, but
    the environment takes a deep copy at the constructor boundary, so sharing
    a scenario object across environments/workers cannot mutate it.

    ``background_events`` semantics: None = NOT PROVIDED (the environment
    falls back to the base config's fixed congestion events); an empty tuple
    = EXPLICITLY no background events.  The distinction matters because
    ``background_events or config_events`` cannot tell "explicitly empty"
    from "legacy scenario without the field".  Manifest-written scenarios
    always carry an explicit value (self-contained); hand-built scenarios
    default to None.
    """

    scenario_id: str
    seed: int
    split: str
    day_factors: Dict[str, Any] = field(default_factory=dict)
    events: tuple = ()  # tuple[ScenarioEvent, ...]
    # Deterministic background incidents from the base config (road/OD events
    # fixed across days).  None = not provided (config fallback); empty tuple
    # = explicitly none.  Written into the manifest so it is fully
    # self-contained.
    background_events: Optional[tuple] = None

    def __post_init__(self) -> None:
        if self.split not in SPLITS and self.split not in RESERVED_SPLITS:
            raise ValueError(
                f"unknown split {self.split!r}; known: {SPLITS}"
                f"+ reserved {RESERVED_SPLITS}")
        # Normalize mutable containers to immutable ones (frozen dataclass:
        # attribute writes go through object.__setattr__).  None stays None
        # ("not provided"); lists become tuples of event dicts.
        if not isinstance(self.events, tuple):
            object.__setattr__(self, 'events', tuple(self.events))
        if self.background_events is not None \
                and not isinstance(self.background_events, tuple):
            object.__setattr__(self, 'background_events',
                               tuple(dict(ev) for ev in self.background_events))


# ---------------------------------------------------------------------------
# Manifest I/O (JSONL: one EpisodeScenario per line)
# ---------------------------------------------------------------------------

def event_to_dict(ev: ScenarioEvent) -> Dict[str, Any]:
    return {
        "event_type": ev.event_type,
        "start_step": ev.start_step,
        "duration": ev.duration,
        "target_type": ev.target_type,
        "target_id": ev.target_id,
        "severity": ev.severity,
        "recovery": ev.recovery,
        "recovery_steps": ev.recovery_steps,
    }


def event_from_dict(d: Dict[str, Any]) -> ScenarioEvent:
    return ScenarioEvent(
        event_type=d["event_type"],
        start_step=int(d["start_step"]),
        duration=int(d["duration"]),
        target_type=d["target_type"],
        target_id=int(d["target_id"]),
        severity=float(d["severity"]),
        recovery=d.get("recovery", "step"),
        recovery_steps=int(d.get("recovery_steps", 0)),
    )


def scenario_to_dict(sc: EpisodeScenario) -> Dict[str, Any]:
    return {
        "scenario_id": sc.scenario_id,
        "seed": sc.seed,
        "split": sc.split,
        "day_factors": sc.day_factors,
        "events": [event_to_dict(e) for e in sc.events],
        # None -> null (not provided); explicit [] survives as []
        "background_events": ([dict(ev) for ev in sc.background_events]
                              if sc.background_events is not None else None),
    }


def scenario_from_dict(d: Dict[str, Any]) -> EpisodeScenario:
    return EpisodeScenario(
        scenario_id=d["scenario_id"],
        seed=int(d["seed"]),
        split=d["split"],
        day_factors=dict(d.get("day_factors", {})),
        events=[event_from_dict(e) for e in d.get("events", [])],
        # Missing key -> None (not provided); [] -> explicitly empty
        background_events=d.get("background_events"),
    )


def write_manifest(scenarios: List[EpisodeScenario], path: str) -> None:
    """Write scenarios as JSONL (one per line) to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for sc in scenarios:
            f.write(json.dumps(scenario_to_dict(sc), sort_keys=True) + "\n")


def load_manifest(path: str) -> List[EpisodeScenario]:
    """Load a JSONL manifest."""
    scenarios = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            scenarios.append(scenario_from_dict(json.loads(line)))
    return scenarios


def manifest_stats(scenarios: List[EpisodeScenario]) -> Dict[str, Any]:
    """Summary stats used by the generator report and tests."""
    by_split: Dict[str, int] = {}
    event_counts: Dict[str, int] = {}
    for sc in scenarios:
        by_split[sc.split] = by_split.get(sc.split, 0) + 1
        for ev in sc.events:
            event_counts[ev.event_type] = event_counts.get(ev.event_type, 0) + 1
    return {
        "total": len(scenarios),
        "by_split": by_split,
        "event_counts": event_counts,
    }
