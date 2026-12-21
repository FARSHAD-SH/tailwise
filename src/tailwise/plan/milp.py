"""Tail assignment + maintenance MILP over one planning window (Pyomo + HiGHS).

Formulation (full write-up in ``docs/formulation.md``)
------------------------------------------------------
Each tail gets its own **time-space network**. Its nodes are the moments the tail
could be somewhere: departures of its type at a station, and arrivals plus minimum
turn at a station. Arc types:

* *flight arcs* ``y[t,f]`` (binary): departure node to arrival-plus-turn node;
* *ground arcs* (continuous, 0..1): waiting at a station between consecutive nodes;
* *A-check arcs* ``a[t,k]`` (binary): from a hub node in a night's start range to
  the first hub node at least ``duration`` later;
* *C-check arcs* ``c[t,d]`` (binary): hub 00:00 on day d to hub 00:00 on day d+D;
* source and sink arcs.

One unit of flow per tail goes from its current position to the end of the window.
Flow conservation enforces continuity of location, no overlaps and minimum
turnaround. Flight coverage links the tails: ``sum_t y[t,f] + u[f] = 1``.

Airworthiness is tracked per tail per day. ``h[t,n]`` is the flight hours since the
last A-check at the end of day n:

    h[t,n] >= h[t,n-1] + FH[t,n] - L * A[t,n-1],   h[t,n] >= FH[t,n],   h[t,n] <= L

``A[t,n-1]`` is an A-check on night n-1 (start between 12:00 on day n-1 and 00:00 on
day n). Cycles work the same way. All flights on day n+1 leave after 06:00, so they come
after any check on night n. Day-n flights flown after an evening check are still
counted before the reset, which is conservative (never unsafe). C-checks: a tail may fly
on a day with an expired C-check only after a C-check has finished.

Objective (minimise):
    cancellations x cancel cost
  + A-checks x A cost + A rate x sum_t (h[t,end] - h[t,start])
                                       (= A rate x (FH flown + FH wasted by early checks))
  + C-checks x C cost - C rate x (calendar days added by C-checks)
  + terminal penalties for tails that end the window near a limit
  + tail swaps against a reference plan x swap cost

With the interval valuation, a check done when the interval is nearly used up costs
about nothing. A check done early costs the interval it throws away. Leaving a check
until after the window saves nothing.
"""

from __future__ import annotations

import time
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field

import pyomo.environ as pyo
from pyomo.contrib.appsi.base import TerminationCondition
from pyomo.contrib.appsi.solvers import Highs

from tailwise.data.schema import MIN_PER_DAY, NIGHT_OFFSET_MIN, Scenario
from tailwise.plan.kpis import a_rate_per_fh, c_rate_per_day
from tailwise.plan.types import FleetState, Plan


@dataclass(frozen=True)
class MILPOptions:
    """Solver options."""

    time_limit_s: float = 120.0
    mip_rel_gap: float = 0.005
    threads: int | None = None
    verbose: bool = False
    heuristic_effort: float = 0.05
    """HiGHS ``mip_heuristic_effort`` (its default is 0.05)."""
    turn_buffer_min: int = 0
    """Extra minutes added to every minimum turn (the "robust" variant uses this)."""


@dataclass
class _Net:
    """Time-space network of one tail."""

    nodes: dict[str, list[int]] = field(default_factory=dict)
    """Sorted node times per station."""
    source: tuple[str, int] = ("", 0)


def _node(st: str, tm: int) -> tuple[str, int]:
    return (st, tm)


def solve_window(
    scenario: Scenario,
    state0: FleetState,
    start_day: int,
    n_days: int,
    reference: Plan | None = None,
    options: MILPOptions | None = None,
    warm_start: Plan | None = None,
    a_used_prev_night: int = 0,
) -> Plan:
    """Build and solve the MILP for days ``[start_day, start_day + n_days)``.

    Args:
        scenario: Scenario data.
        state0: Fleet state at 00:00 on ``start_day`` (ready times may lie later).
        start_day: First day of the window.
        n_days: Window length in days.
        reference: Previous plan; flights it assigned are penalised if moved.
        options: Solver options.
        warm_start: A feasible plan (e.g. the greedy one) handed to HiGHS as a MIP
            start. Its discrete choices are set; HiGHS completes the rest. Parts that
            do not fit the model are dropped.
        a_used_prev_night: Line-hangar slots of night ``start_day - 1`` already taken by
            committed checks. Checks may still start at 00:00 on ``start_day`` in the
            slots that are left.

    Returns:
        The plan, with solver statistics in ``plan.info``.

    """
    opt = options or MILPOptions()
    cfg = scenario.config
    hub = cfg.network.hub
    a_cfg, c_cfg, costs = cfg.maintenance.a_check, cfg.maintenance.c_check, cfg.costs
    end_day = start_day + n_days
    w0, w1 = start_day * MIN_PER_DAY, end_day * MIN_PER_DAY
    turn = {t.name: t.min_turn_min + opt.turn_buffer_min for t in cfg.fleet.types}
    t_build = time.perf_counter()

    fl = scenario.flights
    fl = fl[(fl["day"] >= start_day) & (fl["day"] < end_day)]
    flights = {int(r.flight_id): r for r in fl.itertuples()}
    by_type: dict[str, list[int]] = defaultdict(list)
    for fid, r in flights.items():
        by_type[r.ac_type].append(fid)

    # ---- per-tail networks --------------------------------------------------------
    nets: dict[str, _Net] = {}
    y_keys: list[tuple[str, int]] = []
    for tail, st in state0.items():
        t0 = max(st.ready_min, w0)
        times: dict[str, set[int]] = defaultdict(set)
        times[st.location].add(t0)
        for fid in by_type[st.ac_type]:
            r = flights[fid]
            if r.dep_min < t0:
                continue
            times[r.dep_station].add(int(r.dep_min))
            times[r.arr_station].add(int(r.arr_min) + turn[st.ac_type])
            y_keys.append((tail, fid))
        for d in range(start_day, end_day + 1):
            if d * MIN_PER_DAY >= t0:
                times[hub].add(d * MIN_PER_DAY)
        net = _Net({s: sorted(v) for s, v in times.items()}, (st.location, t0))
        nets[tail] = net

    # Flights a tail cannot reach (departure station never visited before departure)
    # still get a variable; flow conservation forces it to 0. Fine for model size.

    # ---- maintenance arcs ---------------------------------------------------------
    def a_cap_of(night: int) -> int:
        used = a_used_prev_night if night == start_day - 1 else 0
        return scenario.a_slots(night) - used

    a_keys: list[tuple[str, int, int]] = []  # (tail, night, start_min)
    a_end: dict[tuple[str, int, int], int | None] = {}
    c_keys: list[tuple[str, int]] = []
    for tail, net in nets.items():
        hub_times = net.nodes.get(hub, [])
        for tm in hub_times:
            night = (tm - NIGHT_OFFSET_MIN) // MIN_PER_DAY
            in_range = tm <= (night + 1) * MIN_PER_DAY  # noon .. midnight
            first_midnight = night == start_day - 1 and tm == w0
            if not ((start_day <= night < end_day and in_range) or first_midnight):
                continue
            if a_cap_of(night) <= 0:
                continue
            j = bisect_left(hub_times, tm + a_cfg.duration_min)
            key = (tail, night, tm)
            a_keys.append(key)
            a_end[key] = hub_times[j] if j < len(hub_times) else None
        for d in range(start_day, end_day):
            if d * MIN_PER_DAY in hub_times and scenario.c_slots(d) > 0:
                c_keys.append((tail, d))

    # ---- model --------------------------------------------------------------------
    m = pyo.ConcreteModel("tailwise")
    m.Y = pyo.Set(initialize=y_keys, dimen=2)
    m.F = pyo.Set(initialize=list(flights))
    m.A = pyo.Set(initialize=a_keys, dimen=3)
    m.C = pyo.Set(initialize=c_keys, dimen=2)
    m.y = pyo.Var(m.Y, domain=pyo.Binary)
    m.u = pyo.Var(m.F, domain=pyo.Binary)
    m.a = pyo.Var(m.A, domain=pyo.Binary)
    m.c = pyo.Var(m.C, domain=pyo.Binary)

    g_keys, sink_keys = [], []
    for tail, net in nets.items():
        for s, tl in net.nodes.items():
            g_keys += [(tail, s, tl[i]) for i in range(len(tl) - 1)]
            sink_keys.append((tail, s))
    m.G = pyo.Set(initialize=g_keys, dimen=3)  # ground arc leaving node (tail, s, time)
    m.S = pyo.Set(initialize=sink_keys, dimen=2)
    m.g = pyo.Var(m.G, bounds=(0, 1))
    m.sink = pyo.Var(m.S, bounds=(0, 1))

    # Flow conservation: in == out at every node.
    inflow: dict[tuple, list] = defaultdict(list)
    outflow: dict[tuple, list] = defaultdict(list)
    for tail, fid in y_keys:
        r = flights[fid]
        outflow[(tail, r.dep_station, int(r.dep_min))].append(m.y[tail, fid])
        inflow[(tail, r.arr_station, int(r.arr_min) + turn[state0[tail].ac_type])].append(
            m.y[tail, fid]
        )
    for tail, s, tm in g_keys:
        tl = nets[tail].nodes[s]
        nxt = tl[bisect_left(tl, tm) + 1]
        outflow[(tail, s, tm)].append(m.g[tail, s, tm])
        inflow[(tail, s, nxt)].append(m.g[tail, s, tm])
    for tail, s in sink_keys:
        outflow[(tail, s, nets[tail].nodes[s][-1])].append(m.sink[tail, s])
    for key in a_keys:
        tail, _, tm = key
        outflow[(tail, hub, tm)].append(m.a[key])
        if a_end[key] is not None:
            inflow[(tail, hub, a_end[key])].append(m.a[key])
    c_out_of_window: dict[str, list] = defaultdict(list)
    for tail, d in c_keys:
        outflow[(tail, hub, d * MIN_PER_DAY)].append(m.c[tail, d])
        back = (d + c_cfg.duration_days) * MIN_PER_DAY
        if back <= w1:
            inflow[(tail, hub, back)].append(m.c[tail, d])
        else:
            c_out_of_window[tail].append(m.c[tail, d])
    # A-check arcs that run past the window end and C-checks returning after it leave
    # the network directly, like a sink arc.
    a_out_of_window: dict[str, list] = defaultdict(list)
    for key in a_keys:
        if a_end[key] is None:
            a_out_of_window[key[0]].append(m.a[key])

    node_keys = []
    for tail, net in nets.items():
        for s, tl in net.nodes.items():
            node_keys += [(tail, s, tm) for tm in tl]
    m.N = pyo.Set(initialize=node_keys, dimen=3)

    def flow_rule(m, tail, s, tm):
        supply = 1 if (s, tm) == nets[tail].source else 0
        ins, outs = inflow.get((tail, s, tm), []), outflow.get((tail, s, tm), [])
        if not ins and not outs and supply == 0:
            return pyo.Constraint.Skip
        return supply + sum(ins) == sum(outs)

    m.flow = pyo.Constraint(m.N, rule=flow_rule)

    def leave_rule(m, tail):
        sinks = [m.sink[tail, s] for s in nets[tail].nodes]
        return sum(sinks) + sum(a_out_of_window[tail]) + sum(c_out_of_window[tail]) == 1

    m.T = pyo.Set(initialize=list(state0))
    m.leave = pyo.Constraint(m.T, rule=leave_rule)

    # Coverage.
    y_by_flight: dict[int, list] = defaultdict(list)
    for tail, fid in y_keys:
        y_by_flight[fid].append(m.y[tail, fid])
    m.cover = pyo.Constraint(m.F, rule=lambda m, f: sum(y_by_flight[f]) + m.u[f] == 1)

    # Hangar capacity.
    a_by_night: dict[int, list] = defaultdict(list)
    a_by_tail_night: dict[tuple[str, int], list] = defaultdict(list)
    for key in a_keys:
        a_by_night[key[1]].append(m.a[key])
        a_by_tail_night[(key[0], key[1])].append(m.a[key])
    m.a_cap = pyo.Constraint(list(a_by_night), rule=lambda m, n: sum(a_by_night[n]) <= a_cap_of(n))
    c_load: dict[int, list] = defaultdict(list)
    for tail, d in c_keys:
        for dd in range(d, d + c_cfg.duration_days):
            if dd < end_day:
                c_load[dd].append(m.c[tail, d])
    busy_c = defaultdict(int)  # C-checks already running at window start
    for st in state0.values():
        if st.ready_min > w0 and st.c_reset_day * MIN_PER_DAY == st.ready_min:
            for dd in range(start_day, st.c_reset_day):
                busy_c[dd] += 1
    m.c_cap = pyo.Constraint(
        list(c_load),
        rule=lambda m, d: sum(c_load[d]) + busy_c[d] <= scenario.c_slots(d),
    )

    # Airworthiness: A-check clocks per tail per day.
    days = list(range(start_day, end_day))
    m.D = pyo.Set(initialize=days)
    m.h = pyo.Var(m.T, m.D, bounds=(0, a_cfg.fh_limit))
    m.k = pyo.Var(m.T, m.D, bounds=(0, a_cfg.cycle_limit))
    fh_day: dict[tuple[str, int], list] = defaultdict(list)
    cyc_day: dict[tuple[str, int], list] = defaultdict(list)
    for tail, fid in y_keys:
        r = flights[fid]
        fh_day[(tail, int(r.day))].append(r.block_min / 60.0 * m.y[tail, fid])
        cyc_day[(tail, int(r.day))].append(m.y[tail, fid])

    def a_on(tail, night):
        return sum(a_by_tail_night.get((tail, night), []))

    def h_rule(m, tail, n):
        prev = state0[tail].fh if n == start_day else m.h[tail, n - 1]
        reset = a_on(tail, n - 1)
        return m.h[tail, n] >= prev + sum(fh_day[(tail, n)]) - a_cfg.fh_limit * reset

    def k_rule(m, tail, n):
        prev = state0[tail].cycles if n == start_day else m.k[tail, n - 1]
        reset = a_on(tail, n - 1)
        return m.k[tail, n] >= prev + sum(cyc_day[(tail, n)]) - a_cfg.cycle_limit * reset

    m.h_acc = pyo.Constraint(m.T, m.D, rule=h_rule)
    m.k_acc = pyo.Constraint(m.T, m.D, rule=k_rule)
    m.h_day = pyo.Constraint(m.T, m.D, rule=lambda m, t, n: m.h[t, n] >= sum(fh_day[(t, n)]))
    m.k_day = pyo.Constraint(m.T, m.D, rule=lambda m, t, n: m.k[t, n] >= sum(cyc_day[(t, n)]))

    # Airworthiness: C-check calendar limit.
    c_by_tail: dict[str, list[tuple[int, object]]] = defaultdict(list)
    for tail, d in c_keys:
        c_by_tail[tail].append((d, m.c[tail, d]))
    m.c_limit = pyo.ConstraintList()
    for tail, fid in y_keys:
        r = flights[fid]
        if state0[tail].days_since_c(int(r.day)) >= c_cfg.day_limit:
            done = [v for d, v in c_by_tail[tail] if d + c_cfg.duration_days <= r.day]
            m.c_limit.add(m.y[tail, fid] <= sum(done))

    # ---- objective ----------------------------------------------------------------
    a_rate, c_rate = a_rate_per_fh(cfg), c_rate_per_day(cfg)
    last = end_day - 1
    # FH clock after the window: an A-check on the last night resets it.
    m.h_end = pyo.Var(m.T, bounds=(0, a_cfg.fh_limit))
    m.h_end_acc = pyo.Constraint(
        m.T, rule=lambda m, t: m.h_end[t] >= m.h[t, last] - a_cfg.fh_limit * a_on(t, last)
    )
    m.e_a = pyo.Var(m.T, bounds=(0, 1))
    m.term_a = pyo.Constraint(
        m.T,
        rule=lambda m, t: (
            m.e_a[t]
            >= (m.h_end[t] - (a_cfg.fh_limit - costs.terminal_a_buffer_fh))
            / costs.terminal_a_buffer_fh
        ),
    )
    c_terms = []
    for tail, st in state0.items():
        expiry = st.c_reset_day + c_cfg.day_limit  # first day it may not fly
        # Calendar interval a C-check on day d adds, valued at the C rate. Calendar
        # time passing is the same for every plan, so only this gain enters.
        gain = [
            min(d + c_cfg.duration_days + c_cfg.day_limit - expiry, c_cfg.day_limit) * v
            for d, v in c_by_tail[tail]
        ]
        c_terms.append(-c_rate * sum(gain))
        if expiry < end_day + costs.terminal_c_buffer_days:
            c_terms.append(costs.terminal_penalty * (1 - sum(v for _, v in c_by_tail[tail])))

    swap_terms = []
    if reference is not None:
        ref = reference.assignments
        ref = ref[ref["flight_id"].isin(flights)]
        for fid, tail in zip(ref["flight_id"], ref["tail"], strict=True):
            if (tail, int(fid)) in m.Y:
                swap_terms.append(costs.tail_swap * (1 - m.y[tail, int(fid)] - m.u[int(fid)]))

    m.obj = pyo.Objective(
        expr=costs.cancel_flight * sum(m.u[f] for f in m.F)
        + a_cfg.cost * sum(m.a[k] for k in m.A)
        + a_rate * sum(m.h_end[t] - state0[t].fh for t in m.T)
        + costs.terminal_penalty * sum(m.e_a[t] for t in m.T)
        + c_cfg.cost * sum(m.c[k] for k in m.C)
        + sum(c_terms)
        + sum(swap_terms),
        sense=pyo.minimize,
    )
    build_s = time.perf_counter() - t_build

    # ---- solve --------------------------------------------------------------------
    solver = Highs()
    solver.config.time_limit = opt.time_limit_s
    solver.config.mip_gap = opt.mip_rel_gap
    solver.config.stream_solver = opt.verbose
    solver.config.load_solution = False
    highs_options: dict[str, object] = {"mip_heuristic_effort": opt.heuristic_effort}
    if opt.threads:
        highs_options["threads"] = opt.threads
    solver.highs_options = highs_options
    if warm_start is not None:
        _set_warm_start(m, warm_start, flights)
        solver.config.warmstart = True
    t_solve = time.perf_counter()
    res = solver.solve(m)
    solve_s = time.perf_counter() - t_solve
    status = str(res.termination_condition)
    has_solution = res.best_feasible_objective is not None
    if not has_solution:
        raise RuntimeError(f"MILP found no feasible solution (status {status})")
    res.solution_loader.load_vars()
    best, bound = res.best_feasible_objective, res.best_objective_bound
    gap = abs(best - bound) / max(abs(best), 1e-9) if bound is not None else float("nan")

    # ---- extract ------------------------------------------------------------------
    assignments = {fid: tail for tail, fid in y_keys if pyo.value(m.y[tail, fid]) > 0.5}
    checks = []
    for key in a_keys:
        if pyo.value(m.a[key]) > 0.5:
            tail, night, tm = key
            checks.append(
                {
                    "tail": tail,
                    "check": "A",
                    "day": night,
                    "start_min": tm,
                    "end_min": tm + a_cfg.duration_min,
                }
            )
    for tail, d in c_keys:
        if pyo.value(m.c[tail, d]) > 0.5:
            checks.append(
                {
                    "tail": tail,
                    "check": "C",
                    "day": d,
                    "start_min": d * MIN_PER_DAY,
                    "end_min": (d + c_cfg.duration_days) * MIN_PER_DAY,
                }
            )
    info = {
        "status": status,
        "optimal": res.termination_condition == TerminationCondition.optimal,
        "objective": best,
        "bound": bound,
        "gap": gap,
        "build_s": build_s,
        "solve_s": solve_s,
        "n_vars": m.nvariables(),
        "n_binaries": len(y_keys) + len(flights) + len(a_keys) + len(c_keys),
        "n_constraints": m.nconstraints(),
    }
    return Plan.from_records(start_day, end_day, assignments, checks, planner="milp", info=info)


def _set_warm_start(m: pyo.ConcreteModel, plan: Plan, flights: dict[int, object]) -> None:
    """Set the discrete variables of ``m`` to the choices in ``plan``."""
    for v in (m.y, m.a, m.c):
        for idx in v:
            v[idx].set_value(0)
    flown = set()
    for fid, tail in zip(plan.assignments["flight_id"], plan.assignments["tail"], strict=True):
        if (tail, int(fid)) in m.Y:
            m.y[tail, int(fid)].set_value(1)
            flown.add(int(fid))
    for fid in flights:
        m.u[fid].set_value(0 if fid in flown else 1)
    for r in plan.checks.itertuples():
        if r.check == "A" and (r.tail, r.day, r.start_min) in m.A:
            m.a[r.tail, r.day, r.start_min].set_value(1)
        elif r.check == "C" and (r.tail, r.day) in m.C:
            m.c[r.tail, r.day].set_value(1)
