"""Independent plan checker.

:func:`replay` walks through each aircraft's flights and checks in time order and
updates its location and maintenance clocks. It records every rule the plan breaks.
Every planner's output goes through this same code, and the KPIs are computed from
its log, so a plan is never scored on numbers its own planner reported.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd

from tailwise.data.schema import MIN_PER_DAY, Scenario
from tailwise.plan.types import FleetState, Plan, TailState

_EPS = 1e-6


@dataclass(frozen=True)
class DaySnapshot:
    """A tail's state at the start of a day (00:00), as recorded by :func:`replay`."""

    day: int
    state: TailState
    in_c_check: bool


@dataclass(frozen=True)
class CheckRecord:
    """A check as executed, with the interval it used up early."""

    tail: str
    check: str
    day: int
    start_min: int
    end_min: int
    fh_before: float
    cycles_before: int
    days_since_c_before: int


@dataclass
class ReplayResult:
    """Outcome of replaying a plan."""

    violations: list[str]
    final_state: FleetState
    snapshots: dict[str, list[DaySnapshot]]
    flown: pd.DataFrame
    """Flights with their tail (assigned flights in the plan window)."""
    cancelled: pd.DataFrame
    """Flights in the plan window with no tail."""
    checks: list[CheckRecord] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when the plan breaks no rule."""
        return not self.violations


def plan_flights(scenario: Scenario, plan: Plan) -> pd.DataFrame:
    """Flights whose day lies in ``[plan.start_day, plan.end_day)``."""
    f = scenario.flights
    return f[(f["day"] >= plan.start_day) & (f["day"] < plan.end_day)]


def replay(scenario: Scenario, plan: Plan, state0: FleetState) -> ReplayResult:
    """Replay ``plan`` from ``state0`` and collect rule violations.

    Rules checked:
        * each assigned flight exists in the plan window and appears once;
        * the tail exists and has the flight's aircraft type;
        * per tail, activities do not overlap and respect the minimum turn time;
        * location continuity: a flight departs where the tail is, checks happen at
          the hub;
        * airworthiness: no flight pushes FH or cycles over the A-check limits, and no
          flight is flown with an expired C-check;
        * check durations, start-day consistency and hangar capacity per day.
    """
    cfg = scenario.config
    a_cfg, c_cfg = cfg.maintenance.a_check, cfg.maintenance.c_check
    hub = cfg.network.hub
    turn = {t.name: t.min_turn_min for t in cfg.fleet.types}
    violations: list[str] = []

    window = plan_flights(scenario, plan).set_index("flight_id")
    asg = plan.assignments
    dup = asg["flight_id"][asg["flight_id"].duplicated()]
    violations += [f"flight {fid} assigned more than once" for fid in dup.unique()]
    outside = set(asg["flight_id"]) - set(window.index)
    violations += [f"flight {fid} is not in the plan window" for fid in sorted(outside)]
    unknown = set(asg["tail"]) | set(plan.checks["tail"])
    violations += [f"unknown tail {t}" for t in sorted(unknown - set(state0))]

    asg = asg[asg["flight_id"].isin(window.index) & asg["tail"].isin(state0)]
    asg = asg.drop_duplicates("flight_id")
    flown = window.loc[asg["flight_id"]].reset_index()
    flown["tail"] = asg["tail"].to_numpy()
    cancelled = window.drop(index=asg["flight_id"]).reset_index()

    # Hangar capacity.
    cap = scenario.capacity.set_index("day")
    checks = plan.checks[plan.checks["tail"].isin(state0)]
    a_per_day = checks[checks["check"] == "A"].groupby("day").size()
    for day, n in a_per_day.items():
        slots = int(cap.at[day, "a_slots"]) if day in cap.index else 0
        if n > slots:
            violations.append(f"day {day}: {n} A-checks but {slots} line-hangar slots")
    c_load: dict[int, int] = defaultdict(int)
    for r in checks[checks["check"] == "C"].itertuples():
        for d in range(r.day, r.day + c_cfg.duration_days):
            c_load[d] += 1
    for day, n in sorted(c_load.items()):
        slots = int(cap.at[day, "c_slots"]) if day in cap.index else 0
        if n > slots:
            violations.append(f"day {day}: {n} aircraft in C-check but {slots} heavy slots")

    # Per-tail timeline.
    events: dict[str, list[tuple[int, int, str, object]]] = defaultdict(list)
    for r in flown.itertuples():
        events[r.tail].append((r.dep_min, 1, "F", r))
    for r in checks.itertuples():
        events[r.tail].append((r.start_min, 0, r.check, r))

    final: FleetState = {}
    snapshots: dict[str, list[DaySnapshot]] = {}
    records: list[CheckRecord] = []
    for tail, st in state0.items():
        evs = sorted(events.get(tail, []), key=lambda e: (e[0], e[1]))
        snaps: list[DaySnapshot] = []
        c_until = -1  # last day (exclusive) of a C-check in progress
        i = 0
        for day in range(plan.start_day, plan.end_day + 1):
            if day < plan.end_day:
                snaps.append(DaySnapshot(day, st, day < c_until))
            day_end = (day + 1) * MIN_PER_DAY if day < plan.end_day else None
            while i < len(evs) and (day_end is None or evs[i][0] < day_end):
                start, _, kind, r = evs[i]
                i += 1
                where = f"tail {tail}"
                if start < st.ready_min:
                    violations.append(
                        f"{where}: activity at {start} starts before ready time {st.ready_min}"
                    )
                if kind == "F":
                    if r.ac_type != st.ac_type:
                        violations.append(
                            f"{where}: flight {r.flight_id} needs {r.ac_type}, tail is {st.ac_type}"
                        )
                    if r.dep_station != st.location:
                        violations.append(
                            f"{where}: flight {r.flight_id} departs {r.dep_station} "
                            f"but tail is at {st.location}"
                        )
                    fh = st.fh + r.block_min / 60.0
                    if fh > a_cfg.fh_limit + _EPS or st.cycles + 1 > a_cfg.cycle_limit:
                        violations.append(
                            f"{where}: flight {r.flight_id} exceeds A-check limit "
                            f"({fh:.1f} FH, {st.cycles + 1} cycles)"
                        )
                    if st.days_since_c(r.day) >= c_cfg.day_limit:
                        violations.append(
                            f"{where}: flight {r.flight_id} flown with C-check overdue"
                        )
                    st = st.evolve(
                        location=r.arr_station,
                        ready_min=int(r.arr_min) + turn[st.ac_type],
                        fh=fh,
                        cycles=st.cycles + 1,
                    )
                    continue
                if st.location != hub:
                    violations.append(f"{where}: {kind}-check at {st.location}, not at hub")
                if r.start_min // MIN_PER_DAY != r.day:
                    violations.append(f"{where}: {kind}-check start is not on its day {r.day}")
                records.append(
                    CheckRecord(
                        tail,
                        kind,
                        int(r.day),
                        int(r.start_min),
                        int(r.end_min),
                        st.fh,
                        st.cycles,
                        st.days_since_c(int(r.day)),
                    )
                )
                if kind == "A":
                    if r.end_min - r.start_min < a_cfg.duration_min:
                        violations.append(f"{where}: A-check shorter than {a_cfg.duration_min}")
                    st = st.evolve(ready_min=int(r.end_min), fh=0.0, cycles=0)
                elif kind == "C":
                    want = (r.day * MIN_PER_DAY, (r.day + c_cfg.duration_days) * MIN_PER_DAY)
                    if (r.start_min, r.end_min) != want:
                        violations.append(f"{where}: C-check must span whole days {want}")
                    c_until = r.day + c_cfg.duration_days
                    st = st.evolve(ready_min=int(r.end_min), c_reset_day=c_until)
                else:
                    violations.append(f"{where}: unknown check type {kind!r}")
        final[tail] = st
        snapshots[tail] = snaps

    return ReplayResult(violations, final, snapshots, flown, cancelled, records)


def validate(scenario: Scenario, plan: Plan, state0: FleetState) -> list[str]:
    """Return all rule violations of ``plan`` (empty list = feasible plan)."""
    return replay(scenario, plan, state0).violations
