"""Plan KPIs, all computed from :func:`tailwise.plan.validator.replay`."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from tailwise.data.schema import Scenario
from tailwise.plan.types import FleetState, Plan
from tailwise.plan.validator import ReplayResult, replay


@dataclass(frozen=True)
class PlanKPIs:
    """Headline numbers for one plan.

    Costs use the weights in ``config.costs`` and ``config.maintenance``.
    """

    planner: str
    feasible: bool
    n_violations: int
    n_flights: int
    n_cancelled: int
    cancel_rate: float
    n_a_checks: int
    n_c_checks: int
    a_waste_fh: float
    """Flight hours left unused when A-checks were done (early-check waste)."""
    c_waste_days: int
    """Calendar days left unused when C-checks were done."""
    tail_days_grounded: int
    """Tail-days that began with the aircraft unable to fly because a limit was reached,
    while not in a C-check."""
    availability: float
    """Share of tail-days not spent in maintenance or grounded for limits (A-checks
    count as their duration over 24 h)."""
    block_h_per_tail_day: float
    """Average utilisation: block hours per aircraft per day."""
    tail_swaps: int
    """Flights given a different tail than in the reference plan (0 without one)."""
    cost_cancel: float
    """Cancelled flights x ``costs.cancel_flight``."""
    cost_maintenance: float
    """Interval used up: (FH flown + A waste) x A rate + C waste days x C rate. Calendar
    time passing is the same for every plan, so it is left out."""
    cost_waste: float
    """The early-check part of ``cost_maintenance``."""
    cost_swaps: float
    cost_total: float
    """``cost_cancel + cost_maintenance + cost_swaps``."""

    def as_dict(self) -> dict[str, object]:
        """Plain dict, e.g. for a DataFrame row."""
        return asdict(self)


def a_rate_per_fh(cfg) -> float:
    """Value of one flight hour of A-check interval."""
    return cfg.maintenance.a_check.cost / cfg.maintenance.a_check.fh_limit


def c_rate_per_day(cfg) -> float:
    """Value of one calendar day of C-check interval."""
    return cfg.maintenance.c_check.cost / cfg.maintenance.c_check.day_limit


def _grounded(snap_state, day: int, cfg, min_block_h: float) -> bool:
    a, c = cfg.maintenance.a_check, cfg.maintenance.c_check
    return (
        snap_state.days_since_c(day) >= c.day_limit
        or a.fh_limit - snap_state.fh < min_block_h
        or snap_state.cycles >= a.cycle_limit
    )


def count_swaps(plan: Plan, reference: Plan | None) -> int:
    """Flights flown in both plans by different tails."""
    if reference is None:
        return 0
    m = plan.assignments.merge(reference.assignments, on="flight_id", suffixes=("", "_ref"))
    return int((m["tail"] != m["tail_ref"]).sum())


def compute_kpis(
    scenario: Scenario,
    plan: Plan,
    state0: FleetState,
    reference: Plan | None = None,
    result: ReplayResult | None = None,
) -> PlanKPIs:
    """Compute :class:`PlanKPIs` for ``plan`` started from ``state0``."""
    cfg = scenario.config
    res = result or replay(scenario, plan, state0)
    a_cfg, c_cfg, costs = cfg.maintenance.a_check, cfg.maintenance.c_check, cfg.costs
    n_days = plan.end_day - plan.start_day
    n_tail_days = len(state0) * n_days

    window = scenario.flights[
        (scenario.flights["day"] >= plan.start_day) & (scenario.flights["day"] < plan.end_day)
    ]
    min_block = (window.groupby("ac_type")["block_min"].min() / 60.0).to_dict()

    a_recs = [r for r in res.checks if r.check == "A"]
    c_recs = [r for r in res.checks if r.check == "C"]
    a_waste = sum(max(0.0, a_cfg.fh_limit - r.fh_before) for r in a_recs)
    c_waste = sum(max(0, c_cfg.day_limit - r.days_since_c_before) for r in c_recs)

    grounded = 0
    c_days = 0
    for tail, snaps in res.snapshots.items():
        mb = min_block.get(state0[tail].ac_type, 0.0)
        for s in snaps:
            if s.in_c_check:
                c_days += 1
            elif _grounded(s.state, s.day, cfg, mb):
                grounded += 1
    a_days = len(a_recs) * a_cfg.duration_min / 1440.0
    availability = 1.0 - (c_days + a_days + grounded) / n_tail_days if n_tail_days else 0.0

    swaps = count_swaps(plan, reference)
    n_cancel = len(res.cancelled)
    cost_cancel = n_cancel * costs.cancel_flight
    a_rate, c_rate = a_rate_per_fh(cfg), c_rate_per_day(cfg)
    flown_fh = res.flown["block_min"].sum() / 60.0
    cost_waste = a_waste * a_rate + c_waste * c_rate
    cost_maintenance = flown_fh * a_rate + cost_waste
    cost_swaps = swaps * costs.tail_swap

    return PlanKPIs(
        planner=plan.planner,
        feasible=res.ok,
        n_violations=len(res.violations),
        n_flights=len(window),
        n_cancelled=n_cancel,
        cancel_rate=n_cancel / len(window) if len(window) else 0.0,
        n_a_checks=len(a_recs),
        n_c_checks=len(c_recs),
        a_waste_fh=round(a_waste, 1),
        c_waste_days=int(c_waste),
        tail_days_grounded=grounded,
        availability=availability,
        block_h_per_tail_day=flown_fh / n_tail_days if n_tail_days else 0.0,
        tail_swaps=swaps,
        cost_cancel=cost_cancel,
        cost_maintenance=cost_maintenance,
        cost_waste=cost_waste,
        cost_swaps=cost_swaps,
        cost_total=cost_cancel + cost_maintenance + cost_swaps,
    )


def kpi_table(rows: list[PlanKPIs]) -> pd.DataFrame:
    """Stack several plans' KPIs into one DataFrame indexed by planner."""
    return pd.DataFrame([r.as_dict() for r in rows]).set_index("planner")
