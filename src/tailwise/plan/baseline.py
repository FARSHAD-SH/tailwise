"""Greedy rule-based planner: the benchmark the optimiser has to beat.

It works the way a planner with a spreadsheet might, one day at a time:

1. **C-checks.** At 00:00, any tail with ``c_due_day_buffer`` or fewer days left before
   its C-check limit goes into the heavy hangar, if it is at the hub and a slot is
   free for the whole check.
2. **A-checks.** At 00:00, any tail close to its A-check limit (fewer than
   ``a_due_fh_buffer`` FH or ``a_due_cycle_buffer`` cycles left) that is at the hub
   and ready by 06:00 gets an A-check right away (it counts against the hangar slot of
   the night before), if a slot is free. It starts flying again once the check ends.
3. **Flights**, in departure order. Each flight gets a tail of the right type that is
   at the departure station, ready in time and legal for the flight. Among those,
   tails due for a check are kept off flights that night-stop at a spoke (so they end
   the day at the hub). After that, the tail with the most interval left wins. A hub
   departure is only given to a tail that can also legally fly back. A flight with no
   candidate is cancelled.

The planner never looks ahead more than one flight, and that is the point: it is
the "sensible rules, no optimisation" benchmark.
"""

from __future__ import annotations

from collections import defaultdict

import pandas as pd

from tailwise.data.schema import MIN_PER_DAY, Scenario
from tailwise.plan.types import FleetState, Plan, TailState


def _night_stop_flights(flights: pd.DataFrame, hub: str) -> set[int]:
    """Flights to a spoke after which no flight of that type leaves the spoke that day."""
    out = flights[flights["arr_station"] != hub]
    back = flights[flights["dep_station"] != hub]
    last_dep = back.groupby(["day", "ac_type", "dep_station"])["dep_min"].max()
    result = set()
    for r in out.itertuples():
        latest = last_dep.get((r.day, r.ac_type, r.arr_station))
        if latest is None or latest < r.arr_min:
            result.add(int(r.flight_id))
    return result


def greedy_plan(
    scenario: Scenario,
    state0: FleetState,
    start_day: int,
    end_day: int,
    a_used: dict[int, int] | None = None,
) -> tuple[Plan, FleetState]:
    """Plan days ``[start_day, end_day)`` greedily.

    Args:
        scenario: Scenario data.
        state0: Fleet state at the start of ``start_day``.
        start_day: First day to plan.
        end_day: Day after the last day to plan.
        a_used: Line-hangar slots already taken per night by checks planned elsewhere
            (e.g. committed earlier). Heavy-hangar places taken by C-checks still
            running are read from ``state0``.

    Returns:
        The plan and the fleet state after its last activity.

    """
    cfg = scenario.config
    hub = cfg.network.hub
    a_cfg, c_cfg, rules = cfg.maintenance.a_check, cfg.maintenance.c_check, cfg.baseline
    turn = {t.name: t.min_turn_min for t in cfg.fleet.types}
    c_slots = scenario.c_slots

    f = scenario.flights
    window = f[(f["day"] >= start_day) & (f["day"] < end_day)].sort_values("dep_min")
    night_stop = _night_stop_flights(window, hub)

    state: dict[str, TailState] = dict(state0)
    by_type: dict[str, list[str]] = defaultdict(list)
    for tail, st in state.items():
        by_type[st.ac_type].append(tail)

    def a_left(st: TailState) -> float:
        return min(
            (a_cfg.fh_limit - st.fh) / a_cfg.fh_limit,
            (a_cfg.cycle_limit - st.cycles) / a_cfg.cycle_limit,
        )

    def a_due(st: TailState) -> bool:
        return (
            a_cfg.fh_limit - st.fh < rules.a_due_fh_buffer
            or a_cfg.cycle_limit - st.cycles < rules.a_due_cycle_buffer
        )

    def c_due(st: TailState, day: int) -> bool:
        return c_cfg.day_limit - st.days_since_c(day) <= rules.c_due_day_buffer

    def legal(st: TailState, block_h: float, n_legs: int, last_day: int) -> bool:
        return (
            st.fh + block_h <= a_cfg.fh_limit
            and st.cycles + n_legs <= a_cfg.cycle_limit
            and st.days_since_c(last_day) < c_cfg.day_limit
        )

    assignments: dict[int, str] = {}
    checks: list[dict[str, object]] = []
    c_load: dict[int, int] = defaultdict(int)
    for st in state0.values():  # C-checks already running
        if st.ready_min > start_day * MIN_PER_DAY and st.c_reset_day * MIN_PER_DAY == st.ready_min:
            for d in range(start_day, st.c_reset_day):
                c_load[d] += 1
    a_taken = dict(a_used or {})
    by_day = {d: g for d, g in window.groupby("day")}

    for day in range(start_day, end_day):
        day0 = day * MIN_PER_DAY
        ready_cutoff = day0 + cfg.schedule.day_start_min

        # 1. C-checks, most urgent first.
        for tail in sorted(state, key=lambda t: state[t].c_reset_day):
            st = state[tail]
            days = range(day, day + c_cfg.duration_days)
            if (
                c_due(st, day)
                and st.location == hub
                and st.ready_min <= day0
                and all(c_load[d] < c_slots(d) for d in days)
            ):
                for d in days:
                    c_load[d] += 1
                end = (day + c_cfg.duration_days) * MIN_PER_DAY
                checks.append(
                    {"tail": tail, "check": "C", "day": day, "start_min": day0, "end_min": end}
                )
                state[tail] = st.evolve(ready_min=end, c_reset_day=day + c_cfg.duration_days)

        # 2. A-checks, least interval left first.
        # Checks start between 00:00 and 06:00, i.e. on the night before ``day``.
        night = day - 1
        used = a_taken.get(night, 0)
        for tail in sorted(state, key=lambda t: a_left(state[t])):
            st = state[tail]
            if used >= scenario.a_slots(night):
                break
            if a_due(st) and st.location == hub and st.ready_min <= ready_cutoff:
                start = max(st.ready_min, day0)
                end = start + a_cfg.duration_min
                checks.append(
                    {"tail": tail, "check": "A", "day": night, "start_min": start, "end_min": end}
                )
                state[tail] = st.evolve(ready_min=end, fh=0.0, cycles=0)
                used += 1

        # 3. Flights in departure order.
        if day not in by_day:
            continue
        for r in by_day[day].itertuples():
            fid = int(r.flight_id)
            block_h = r.block_min / 60.0
            from_hub = r.dep_station == hub
            stops = fid in night_stop
            # A hub departure must leave enough interval for the way back.
            need_h, need_legs = (2 * block_h, 2) if from_hub else (block_h, 1)
            last_day = day + 1 if stops else day
            cands = [
                t
                for t in by_type[r.ac_type]
                if state[t].location == r.dep_station
                and state[t].ready_min <= r.dep_min
                and legal(state[t], need_h, need_legs, last_day)
            ]
            if not cands:
                continue
            best = min(
                cands,
                key=lambda t: (
                    stops and (a_due(state[t]) or c_due(state[t], day + 1)),
                    -a_left(state[t]),
                    t,
                ),
            )
            st = state[best]
            state[best] = st.evolve(
                location=r.arr_station,
                ready_min=int(r.arr_min) + turn[r.ac_type],
                fh=st.fh + block_h,
                cycles=st.cycles + 1,
            )
            assignments[fid] = best

    plan = Plan.from_records(start_day, end_day, assignments, checks, planner="baseline")
    return plan, state
