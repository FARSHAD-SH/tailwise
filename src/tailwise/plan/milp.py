"""Tail assignment + maintenance MILP over one planning window (Pyomo + HiGHS).

Formulation (full write-up in ``docs/formulation.md``)
------------------------------------------------------
Aircraft are split into two groups for each window:

* **Critical tails** could reach an A-check or C-check limit (or a terminal buffer)
  within the window, under a worst-case bound on how much a tail can fly in a day. Each
  one gets its own time-space network, maintenance arcs and clocks.
* **Healthy tails** cannot reach any limit within the window, whatever they fly. They
  are interchangeable, so the healthy tails of one type share a single **pooled**
  network with one unit of supply at each tail's starting position. After solving,
  the pooled flow is split back into individual routes.

Pooling is exact for coverage, location, turnarounds, capacity and airworthiness. The
one thing it loses is the identity of healthy tails inside the model, so swaps among
them are kept low when the flow is split back into routes, not optimised directly.

Each network's nodes are the times a tail could be somewhere: departures of its type
at a station, and arrivals plus minimum turn. Arcs:

* *flight arcs* ``x[c,f]`` (binary) for commodity c (a critical tail or a pool);
* *ground arcs* (continuous): waiting between consecutive nodes at a station;
* *A-check arcs* (binary, critical tails): from a hub node in a night's start range
  (12:00 to 00:00, plus 00:00 on the window's first day) to the first hub node at least
  ``duration`` later;
* *C-check arcs* (binary, critical tails): hub 00:00 on day d to hub 00:00 on day d+D;
* sink arcs at the last node of every station.

Coverage: ``sum_c x[c,f] + u[f] = 1``. Flow conservation enforces location continuity,
no overlaps and minimum turnaround.

Airworthiness (critical tails) is tracked per day. ``h[t,n]`` is the flight hours
since the last A-check at the end of day n:

    h[t,n] >= h[t,n-1] + FH[t,n] - L * A[t,n-1],   h[t,n] >= FH[t,n],   h[t,n] <= L

``A[t,n-1]`` is an A-check on night n-1. All flights on day n leave after 06:00, so
they come after any check on night n-1. Day-n flights flown after an evening check are
still counted before the reset, which is conservative (never unsafe). Cycles work the
same way. C-checks: a tail may fly on a day past its C-check expiry only after a
C-check has finished.

Objective (minimise):
    cancellations x cancel cost
  + A-checks x A cost + A rate x (FH clock at end - FH clock at start)   [critical]
  + A rate x FH flown                                                    [pools]
                                       (= A rate x (FH flown + FH wasted by early checks))
  + C-checks x C cost - C rate x (calendar days added by C-checks)
  + terminal penalties for tails that end the window near a limit
  + tail swaps against a reference plan x swap cost
  + (robust variant) missing standby aircraft at the hub x shortfall cost

A check done when the interval is nearly used up costs about nothing. A check done
early costs the interval it throws away. Leaving a check until after the window saves
nothing.
"""

from __future__ import annotations

import math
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
    pool_healthy: bool = True
    """Pool tails that cannot reach a limit in the window (see module docstring)."""
    hub_reserve: int = 0
    """Soft target: aircraft of each type on the ground at the hub at every hub
    departure time ("robust" variant). 0 switches it off."""
    reserve_shortfall_cost: float = 300.0
    """Penalty per missing reserve aircraft per hub departure time."""


@dataclass
class _Commodity:
    """A critical tail, or the pool of healthy tails of one type."""

    key: str
    ac_type: str
    critical: bool
    tails: list[str]
    supply: dict[tuple[str, int], int] = field(default_factory=dict)
    nodes: dict[str, list[int]] = field(default_factory=dict)


def _daily_bounds(scenario: Scenario, turn: dict[str, int]) -> dict[str, tuple[float, int]]:
    """Worst-case (block hours, cycles) one tail of each type can fly in a day."""
    sch = scenario.config.schedule
    span = sch.day_end_min - sch.day_start_min
    out = {}
    for ac, g in scenario.flights.groupby("ac_type"):
        shortest = int(g["block_min"].min())
        max_legs = math.floor((span + turn[ac]) / (shortest + turn[ac]))
        out[ac] = (span / 60.0, max_legs)
    return out


def critical_tails(scenario: Scenario, state0: FleetState, start_day: int, n_days: int) -> set[str]:
    """Tails that could reach a maintenance limit or terminal buffer in the window."""
    cfg = scenario.config
    a, c, costs = cfg.maintenance.a_check, cfg.maintenance.c_check, cfg.costs
    base_turn = {t.name: t.min_turn_min for t in cfg.fleet.types}
    bounds = _daily_bounds(scenario, base_turn)
    end_day = start_day + n_days
    out = set()
    for tail, st in state0.items():
        fh_day, legs_day = bounds.get(st.ac_type, (24.0, 99))
        if (
            st.fh + n_days * fh_day + costs.terminal_a_buffer_fh > a.fh_limit
            or st.cycles + n_days * legs_day > a.cycle_limit
            or st.c_reset_day + c.day_limit < end_day + costs.terminal_c_buffer_days
        ):
            out.add(tail)
    return out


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
        reference: Previous plan. Flights it assigned are penalised if moved.
        options: Solver options.
        warm_start: A feasible plan (e.g. the greedy one) handed to HiGHS as a MIP
            start. Parts that do not fit the model are dropped.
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

    # ---- commodities --------------------------------------------------------------
    crit = critical_tails(scenario, state0, start_day, n_days) if opt.pool_healthy else set(state0)
    comms: dict[str, _Commodity] = {}
    for tail, st in state0.items():
        key = tail if tail in crit else f"POOL:{st.ac_type}"
        if key not in comms:
            comms[key] = _Commodity(key, st.ac_type, tail in crit, [])
        cm = comms[key]
        cm.tails.append(tail)
        src = (st.location, max(st.ready_min, w0))
        cm.supply[src] = cm.supply.get(src, 0) + 1

    x_keys: list[tuple[str, int]] = []
    for cm in comms.values():
        t0 = min(tm for _, tm in cm.supply)
        times: dict[str, set[int]] = defaultdict(set)
        for s, tm in cm.supply:
            times[s].add(tm)
        for fid in by_type[cm.ac_type]:
            r = flights[fid]
            if r.dep_min < t0:
                continue
            times[r.dep_station].add(int(r.dep_min))
            times[r.arr_station].add(int(r.arr_min) + turn[cm.ac_type])
            x_keys.append((cm.key, fid))
        if cm.critical:
            for d in range(start_day, end_day + 1):
                if d * MIN_PER_DAY >= t0:
                    times[hub].add(d * MIN_PER_DAY)
        cm.nodes = {s: sorted(v) for s, v in times.items()}

    # ---- maintenance arcs (critical tails only) -----------------------------------
    def a_cap_of(night: int) -> int:
        used = a_used_prev_night if night == start_day - 1 else 0
        return scenario.a_slots(night) - used

    a_keys: list[tuple[str, int, int]] = []  # (tail, night, start_min)
    a_end: dict[tuple[str, int, int], int | None] = {}
    c_keys: list[tuple[str, int]] = []
    for cm in comms.values():
        if not cm.critical:
            continue
        hub_times = cm.nodes.get(hub, [])
        for tm in hub_times:
            night = (tm - NIGHT_OFFSET_MIN) // MIN_PER_DAY
            in_range = tm <= (night + 1) * MIN_PER_DAY  # noon .. midnight
            first_midnight = night == start_day - 1 and tm == w0
            if not ((start_day <= night < end_day and in_range) or first_midnight):
                continue
            if a_cap_of(night) <= 0:
                continue
            j = bisect_left(hub_times, tm + a_cfg.duration_min)
            key = (cm.key, night, tm)
            a_keys.append(key)
            a_end[key] = hub_times[j] if j < len(hub_times) else None
        for d in range(start_day, end_day):
            if d * MIN_PER_DAY in hub_times and scenario.c_slots(d) > 0:
                c_keys.append((cm.key, d))

    # ---- model --------------------------------------------------------------------
    m = pyo.ConcreteModel("tailwise")
    m.X = pyo.Set(initialize=x_keys, dimen=2)
    m.F = pyo.Set(initialize=list(flights))
    m.A = pyo.Set(initialize=a_keys, dimen=3)
    m.C = pyo.Set(initialize=c_keys, dimen=2)
    m.x = pyo.Var(m.X, domain=pyo.Binary)
    m.u = pyo.Var(m.F, domain=pyo.Binary)
    m.a = pyo.Var(m.A, domain=pyo.Binary)
    m.c = pyo.Var(m.C, domain=pyo.Binary)

    g_keys, sink_keys, node_keys = [], [], []
    for cm in comms.values():
        for s, tl in cm.nodes.items():
            g_keys += [(cm.key, s, tl[i]) for i in range(len(tl) - 1)]
            sink_keys.append((cm.key, s))
            node_keys += [(cm.key, s, tm) for tm in tl]
    m.G = pyo.Set(initialize=g_keys, dimen=3)
    m.S = pyo.Set(initialize=sink_keys, dimen=2)
    m.N = pyo.Set(initialize=node_keys, dimen=3)
    m.g = pyo.Var(m.G, domain=pyo.NonNegativeReals)
    m.sink = pyo.Var(m.S, domain=pyo.NonNegativeReals)

    inflow: dict[tuple, list] = defaultdict(list)
    outflow: dict[tuple, list] = defaultdict(list)
    for ck, fid in x_keys:
        r = flights[fid]
        outflow[(ck, r.dep_station, int(r.dep_min))].append(m.x[ck, fid])
        inflow[(ck, r.arr_station, int(r.arr_min) + turn[comms[ck].ac_type])].append(m.x[ck, fid])
    for ck, s, tm in g_keys:
        tl = comms[ck].nodes[s]
        nxt = tl[bisect_left(tl, tm) + 1]
        outflow[(ck, s, tm)].append(m.g[ck, s, tm])
        inflow[(ck, s, nxt)].append(m.g[ck, s, tm])
    for ck, s in sink_keys:
        outflow[(ck, s, comms[ck].nodes[s][-1])].append(m.sink[ck, s])
    for key in a_keys:
        ck, _, tm = key
        outflow[(ck, hub, tm)].append(m.a[key])
        if a_end[key] is not None:
            inflow[(ck, hub, a_end[key])].append(m.a[key])
    for ck, d in c_keys:
        outflow[(ck, hub, d * MIN_PER_DAY)].append(m.c[ck, d])
        back = (d + c_cfg.duration_days) * MIN_PER_DAY
        if back <= w1:
            inflow[(ck, hub, back)].append(m.c[ck, d])
    # A- and C-check arcs that end after the window leave the network like a sink arc.

    def flow_rule(m, ck, s, tm):
        supply = comms[ck].supply.get((s, tm), 0)
        ins, outs = inflow.get((ck, s, tm), []), outflow.get((ck, s, tm), [])
        if not ins and not outs and supply == 0:
            return pyo.Constraint.Skip
        return supply + sum(ins) == sum(outs)

    m.flow = pyo.Constraint(m.N, rule=flow_rule)

    x_by_flight: dict[int, list] = defaultdict(list)
    for ck, fid in x_keys:
        x_by_flight[fid].append(m.x[ck, fid])
    m.cover = pyo.Constraint(m.F, rule=lambda m, f: sum(x_by_flight[f]) + m.u[f] == 1)

    # Hangar capacity.
    a_by_night: dict[int, list] = defaultdict(list)
    a_by_tail_night: dict[tuple[str, int], list] = defaultdict(list)
    for key in a_keys:
        a_by_night[key[1]].append(m.a[key])
        a_by_tail_night[(key[0], key[1])].append(m.a[key])
    m.a_cap = pyo.Constraint(list(a_by_night), rule=lambda m, n: sum(a_by_night[n]) <= a_cap_of(n))
    c_load: dict[int, list] = defaultdict(list)
    for ck, d in c_keys:
        for dd in range(d, min(d + c_cfg.duration_days, end_day)):
            c_load[dd].append(m.c[ck, d])
    busy_c: dict[int, int] = defaultdict(int)  # C-checks already running at window start
    for st in state0.values():
        if st.ready_min > w0 and st.c_reset_day * MIN_PER_DAY == st.ready_min:
            for dd in range(start_day, st.c_reset_day):
                busy_c[dd] += 1
    m.c_cap = pyo.Constraint(
        list(c_load), rule=lambda m, d: sum(c_load[d]) + busy_c[d] <= scenario.c_slots(d)
    )

    # Airworthiness clocks (critical tails).
    crit_keys = [ck for ck, cm in comms.items() if cm.critical]
    days = list(range(start_day, end_day))
    m.T = pyo.Set(initialize=crit_keys)
    m.D = pyo.Set(initialize=days)
    m.h = pyo.Var(m.T, m.D, bounds=(0, a_cfg.fh_limit))
    m.k = pyo.Var(m.T, m.D, bounds=(0, a_cfg.cycle_limit))
    fh_day: dict[tuple[str, int], list] = defaultdict(list)
    cyc_day: dict[tuple[str, int], list] = defaultdict(list)
    for ck, fid in x_keys:
        if comms[ck].critical:
            r = flights[fid]
            fh_day[(ck, int(r.day))].append(r.block_min / 60.0 * m.x[ck, fid])
            cyc_day[(ck, int(r.day))].append(m.x[ck, fid])

    def a_on(tail, night):
        return sum(a_by_tail_night.get((tail, night), []))

    def h_rule(m, t, n):
        prev = state0[t].fh if n == start_day else m.h[t, n - 1]
        return m.h[t, n] >= prev + sum(fh_day[(t, n)]) - a_cfg.fh_limit * a_on(t, n - 1)

    def k_rule(m, t, n):
        prev = state0[t].cycles if n == start_day else m.k[t, n - 1]
        return m.k[t, n] >= prev + sum(cyc_day[(t, n)]) - a_cfg.cycle_limit * a_on(t, n - 1)

    m.h_acc = pyo.Constraint(m.T, m.D, rule=h_rule)
    m.k_acc = pyo.Constraint(m.T, m.D, rule=k_rule)
    m.h_day = pyo.Constraint(m.T, m.D, rule=lambda m, t, n: m.h[t, n] >= sum(fh_day[(t, n)]))
    m.k_day = pyo.Constraint(m.T, m.D, rule=lambda m, t, n: m.k[t, n] >= sum(cyc_day[(t, n)]))

    c_by_tail: dict[str, list[tuple[int, object]]] = defaultdict(list)
    for ck, d in c_keys:
        c_by_tail[ck].append((d, m.c[ck, d]))
    # At most one C-check per tail per window (a second one is never useful, and this
    # keeps the "C-check not scheduled" terminal penalty non-negative).
    m.one_c = pyo.Constraint(
        list(c_by_tail), rule=lambda m, t: sum(v for _, v in c_by_tail[t]) <= 1
    )
    m.c_limit = pyo.ConstraintList()
    for ck, fid in x_keys:
        if not comms[ck].critical:
            continue
        r = flights[fid]
        if state0[ck].days_since_c(int(r.day)) >= c_cfg.day_limit:
            done = [v for d, v in c_by_tail[ck] if d + c_cfg.duration_days <= r.day]
            m.c_limit.add(m.x[ck, fid] <= sum(done))

    # Robust variant: soft standby target at the hub. The aircraft on the ground at the
    # hub right after a departure at time tau are the flows on the hub ground (or sink)
    # arcs covering tau.
    reserve_terms = []
    if opt.hub_reserve > 0:
        m.R = pyo.Set(
            initialize=sorted(
                {(r.ac_type, int(r.dep_min)) for r in flights.values() if r.dep_station == hub}
            ),
            dimen=2,
        )
        m.short = pyo.Var(m.R, bounds=(0, opt.hub_reserve))

        def on_ground(ac_type: str, tau: int) -> list:
            terms = []
            for cm in comms.values():
                if cm.ac_type != ac_type or hub not in cm.nodes:
                    continue
                tl = cm.nodes[hub]
                i = bisect_left(tl, tau + 1) - 1  # last node at or before tau
                if i < 0:
                    continue
                terms.append(m.sink[cm.key, hub] if i == len(tl) - 1 else m.g[cm.key, hub, tl[i]])
            return terms

        m.reserve = pyo.Constraint(
            m.R, rule=lambda m, k, tau: m.short[k, tau] + sum(on_ground(k, tau)) >= opt.hub_reserve
        )
        reserve_terms = [opt.reserve_shortfall_cost * m.short[k] for k in m.R]

    # ---- objective ----------------------------------------------------------------
    a_rate, c_rate = a_rate_per_fh(cfg), c_rate_per_day(cfg)
    last = end_day - 1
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
    for ck in crit_keys:
        expiry = state0[ck].c_reset_day + c_cfg.day_limit  # first day it may not fly
        # Calendar interval a C-check on day d adds, valued at the C rate (capped at one
        # full interval). Calendar time passing is the same for every plan.
        gain = [
            min(d + c_cfg.duration_days + c_cfg.day_limit - expiry, c_cfg.day_limit) * v
            for d, v in c_by_tail[ck]
        ]
        c_terms.append(-c_rate * sum(gain))
        if expiry < end_day + costs.terminal_c_buffer_days:
            c_terms.append(costs.terminal_penalty * (1 - sum(v for _, v in c_by_tail[ck])))

    pool_fh = [
        a_rate * flights[fid].block_min / 60.0 * m.x[ck, fid]
        for ck, fid in x_keys
        if not comms[ck].critical
    ]

    owner = {t: ck for ck, cm in comms.items() for t in cm.tails}
    swap_terms = []
    if reference is not None:
        ref = reference.assignments
        ref = ref[ref["flight_id"].isin(flights) & ref["tail"].isin(owner)]
        for fid, tail in zip(ref["flight_id"], ref["tail"], strict=True):
            ck = owner[tail]
            if (ck, int(fid)) in m.X:
                swap_terms.append(costs.tail_swap * (1 - m.x[ck, int(fid)] - m.u[int(fid)]))

    m.obj = pyo.Objective(
        expr=costs.cancel_flight * sum(m.u[f] for f in m.F)
        + a_cfg.cost * sum(m.a[k] for k in m.A)
        + a_rate * sum(m.h_end[t] - state0[t].fh for t in m.T)
        + sum(pool_fh)
        + costs.terminal_penalty * sum(m.e_a[t] for t in m.T)
        + c_cfg.cost * sum(m.c[k] for k in m.C)
        + sum(c_terms)
        + sum(swap_terms)
        + sum(reserve_terms),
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
        _set_warm_start(m, warm_start, flights, owner)
        solver.config.warmstart = True
    t_solve = time.perf_counter()
    res = solver.solve(m)
    solve_s = time.perf_counter() - t_solve
    status = str(res.termination_condition)
    if res.best_feasible_objective is None:
        raise RuntimeError(f"MILP found no feasible solution (status {status})")
    res.solution_loader.load_vars()
    best, bound = res.best_feasible_objective, res.best_objective_bound
    gap = abs(best - bound) / max(abs(best), 1e-9) if bound is not None else float("nan")

    # ---- extract ------------------------------------------------------------------
    assignments: dict[int, str] = {}
    pooled: dict[str, list[int]] = defaultdict(list)
    for ck, fid in x_keys:
        if pyo.value(m.x[ck, fid]) > 0.5:
            if comms[ck].critical:
                assignments[fid] = ck
            else:
                pooled[ck].append(fid)
    ref_tail = {}
    if reference is not None:
        ref_tail = dict(
            zip(reference.assignments["flight_id"], reference.assignments["tail"], strict=True)
        )
    for ck, fids in pooled.items():
        assignments.update(
            _split_pool(comms[ck], fids, flights, state0, turn[comms[ck].ac_type], ref_tail, w0)
        )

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
        "n_binaries": len(x_keys) + len(flights) + len(a_keys) + len(c_keys),
        "n_constraints": m.nconstraints(),
        "n_critical": len(crit_keys),
    }
    return Plan.from_records(start_day, end_day, assignments, checks, planner="milp", info=info)


def _split_pool(
    cm: _Commodity,
    fids: list[int],
    flights: dict[int, object],
    state0: FleetState,
    turn: int,
    ref_tail: dict[int, str],
    w0: int,
) -> dict[int, str]:
    """Split a pool's flights into routes for its individual tails.

    Flights are taken in departure order. Each goes to a pooled tail that is at the
    departure station and ready. Flow conservation guarantees there always is one.
    The tail that flew the flight in the reference plan is preferred, then the tail
    ready longest. Healthy tails cannot reach a limit in the window, so any split is
    legal.
    """
    where = {t: state0[t].location for t in cm.tails}
    ready = {t: max(state0[t].ready_min, w0) for t in cm.tails}
    out: dict[int, str] = {}
    for fid in sorted(fids, key=lambda f: (flights[f].dep_min, f)):
        r = flights[fid]
        cands = [t for t in cm.tails if where[t] == r.dep_station and ready[t] <= r.dep_min]
        if not cands:  # pragma: no cover - would mean a modelling bug
            raise RuntimeError(f"pool {cm.key}: no tail available for flight {fid}")
        pref = ref_tail.get(fid)
        tail = pref if pref in cands else min(cands, key=lambda t: (ready[t], t))
        out[fid] = tail
        where[tail] = r.arr_station
        ready[tail] = int(r.arr_min) + turn
    return out


def _set_warm_start(
    m: pyo.ConcreteModel, plan: Plan, flights: dict[int, object], owner: dict[str, str]
) -> None:
    """Set the discrete variables of ``m`` to the choices in ``plan``."""
    for v in (m.x, m.a, m.c):
        for idx in v:
            v[idx].set_value(0)
    flown = set()
    for fid, tail in zip(plan.assignments["flight_id"], plan.assignments["tail"], strict=True):
        key = (owner.get(tail), int(fid))
        if key in m.X:
            m.x[key].set_value(1)
            flown.add(int(fid))
    for fid in flights:
        m.u[fid].set_value(0 if fid in flown else 1)
    for r in plan.checks.itertuples():
        if r.check == "A" and (r.tail, r.day, r.start_min) in m.A:
            m.a[r.tail, r.day, r.start_min].set_value(1)
        elif r.check == "C" and (r.tail, r.day) in m.C:
            m.c[r.tail, r.day].set_value(1)
