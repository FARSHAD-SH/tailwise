"""Rolling-horizon planning: plan a window, commit one day, move on, repeat.

Each day ``d``:

1. plan days ``[d, d + window)`` from the current fleet state;
2. commit every activity that starts on day ``d`` (its flights, C-checks starting
   that day and A-checks starting between 12:00 and 24:00 of that day);
3. replay the committed activities through the validator to get the fleet state for
   day ``d + 1``.

The committed activities over all days form the final plan, which is validated and
scored as a whole. Between consecutive windows the module also counts how many
flights that were already planned get a different tail (*plan changes*). This is the
stability cost of re-planning.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from tailwise.data.schema import MIN_PER_DAY, Scenario
from tailwise.plan.baseline import greedy_plan
from tailwise.plan.kpis import PlanKPIs, compute_kpis, count_swaps
from tailwise.plan.milp import MILPOptions, solve_window
from tailwise.plan.types import FleetState, Plan, initial_state
from tailwise.plan.validator import replay

PlannerName = Literal["baseline", "optimised", "robust"]


@dataclass
class RollingResult:
    """Outcome of a rolling-horizon run."""

    planner: str
    plan: Plan
    """All committed activities."""
    windows: pd.DataFrame
    """One row per window: solve statistics and plan changes."""
    kpis: PlanKPIs
    final_state: FleetState
    wall_s: float


def _slice(plan: Plan, day: int, flight_day: pd.Series) -> tuple[dict[int, str], list[dict]]:
    """Activities of ``plan`` that start on ``day``."""
    lo, hi = day * MIN_PER_DAY, (day + 1) * MIN_PER_DAY
    a = plan.assignments
    a = a[a["flight_id"].map(flight_day) == day]
    c = plan.checks
    c = c[(c["start_min"] >= lo) & (c["start_min"] < hi)]
    return dict(zip(a["flight_id"], a["tail"], strict=True)), c.to_dict("records")


def _a_used(checks: list[dict]) -> dict[int, int]:
    out: dict[int, int] = {}
    for c in checks:
        if c["check"] == "A":
            out[c["day"]] = out.get(c["day"], 0) + 1
    return out


def _warm_start(
    scenario: Scenario,
    state: FleetState,
    day: int,
    window: int,
    prev: Plan | None,
    flight_day: pd.Series,
    a_used: dict[int, int],
) -> Plan:
    """Previous window's plan for the overlapping days, greedy for the new last day.

    ``a_used`` holds line-hangar slots already committed per night. Falls back to a fresh
    greedy plan if the combined plan does not replay cleanly.
    """
    fresh, _ = greedy_plan(scenario, state, day, day + window, a_used=a_used)
    if prev is None or window < 2:
        return fresh
    asg: dict[int, str] = {}
    checks: list[dict] = []
    for d in range(day, day + window - 1):
        a, c = _slice(prev, d, flight_day)
        asg.update(a)
        checks += c
    head = Plan.from_records(day, day + window - 1, asg, checks, planner="warm")
    res = replay(scenario, head, state)
    if not res.ok:
        return fresh
    used = dict(a_used)
    for night, n in _a_used(checks).items():
        used[night] = used.get(night, 0) + n
    tail_plan, _ = greedy_plan(
        scenario, res.final_state, day + window - 1, day + window, a_used=used
    )
    asg.update(
        dict(zip(tail_plan.assignments["flight_id"], tail_plan.assignments["tail"], strict=True))
    )
    checks += tail_plan.checks.to_dict("records")
    warm = Plan.from_records(day, day + window, asg, checks, planner="warm")
    return warm if replay(scenario, warm, state).ok and _fits(scenario, warm, a_used) else fresh


def _fits(scenario: Scenario, plan: Plan, a_used: dict[int, int]) -> bool:
    """Return True if ``plan``'s A-checks plus committed ones respect every night's slots."""
    used = dict(a_used)
    for night, n in _a_used(plan.checks.to_dict("records")).items():
        used[night] = used.get(night, 0) + n
    return all(n <= scenario.a_slots(night) for night, n in used.items())


def _n_cancelled(scenario: Scenario, plan: Plan, state: FleetState) -> int:
    return len(replay(scenario, plan, state).cancelled)


def run_rolling(
    scenario: Scenario,
    planner: PlannerName,
    n_days: int | None = None,
    window: int | None = None,
    start_day: int = 0,
    time_limit_s: float | None = None,
    progress: bool = False,
) -> RollingResult:
    """Run the rolling horizon with one of the three planners.

    Args:
        scenario: Scenario data.
        planner: ``"baseline"`` (greedy), ``"optimised"`` (MILP) or ``"robust"`` (MILP
            that keeps ``planning.robust_reserve_per_type`` standby aircraft per type at
            the hub, as a soft constraint).
        n_days: Days to commit (default ``planning.n_days``).
        window: Window length (default ``planning.window_days``).
        start_day: First day.
        time_limit_s: MILP time limit per window (default ``planning.milp_time_limit_s``).
        progress: Print one line per window.

    """
    flight_day = scenario.flights.set_index("flight_id")["day"]
    cfg = scenario.config
    n_days = n_days or cfg.planning.n_days
    window = window or cfg.planning.window_days
    opts = MILPOptions(
        time_limit_s=time_limit_s or cfg.planning.milp_time_limit_s,
        mip_rel_gap=cfg.planning.milp_rel_gap,
        hub_reserve=cfg.planning.robust_reserve_per_type if planner == "robust" else 0,
        reserve_shortfall_cost=cfg.planning.robust_shortfall_cost,
    )
    state0 = initial_state(scenario)
    state = dict(state0)
    committed_asg: dict[int, str] = {}
    committed_checks: list[dict] = []
    prev: Plan | None = None
    rows = []
    t_all = time.perf_counter()

    for day in range(start_day, start_day + n_days):
        t0 = time.perf_counter()
        info: dict[str, object] = {}
        committed_a = {day - 1: _a_used(committed_checks).get(day - 1, 0)}
        if planner == "baseline":
            plan, _ = greedy_plan(scenario, state, day, day + window, a_used=committed_a)
        else:
            warm = _warm_start(scenario, state, day, window, prev, flight_day, committed_a)
            try:
                plan = solve_window(
                    scenario,
                    state,
                    day,
                    window,
                    reference=prev,
                    options=opts,
                    warm_start=warm,
                    a_used_prev_night=committed_a[day - 1],
                )
                info = dict(plan.info)
                # Safeguard: never commit a plan that cancels more than its start did
                # (e.g. if HiGHS rejected the starting plan and ran out of time).
                if _n_cancelled(scenario, plan, state) > _n_cancelled(scenario, warm, state):
                    info["status"] = f"kept warm start ({info['status']})"
                    plan = warm
            except RuntimeError as exc:  # no feasible solution in time: keep warm plan
                plan, info = warm, {"status": f"fallback: {exc}"}
        # Flights planned in both this window and the previous one, now on another tail.
        changes = count_swaps(plan, prev)

        a, c = _slice(plan, day, flight_day)
        committed_asg.update(a)
        committed_checks += c
        day_plan = Plan.from_records(day, day + 1, a, c, planner=planner)
        res = replay(scenario, day_plan, state)
        if not res.ok:
            raise RuntimeError(f"day {day}: committed plan invalid: {res.violations[:3]}")
        state = res.final_state
        prev = plan
        rows.append(
            {
                "day": day,
                "wall_s": time.perf_counter() - t0,
                "status": info.get("status", ""),
                "objective": info.get("objective"),
                "bound": info.get("bound"),
                "gap": info.get("gap"),
                "solve_s": info.get("solve_s"),
                "n_critical": info.get("n_critical"),
                "n_binaries": info.get("n_binaries"),
                "plan_changes": changes,
                "cancelled_today": len(res.cancelled),
            }
        )
        if progress:
            r = rows[-1]
            gap = f"{r['gap']:.3%}" if isinstance(r["gap"], float) else "-"
            print(
                f"[{planner}] day {day:2d}  {r['wall_s']:6.1f}s  gap {gap:>7}  "
                f"changes {changes:3d}  cancelled {r['cancelled_today']}",
                flush=True,
            )

    full = Plan.from_records(
        start_day, start_day + n_days, committed_asg, committed_checks, planner=planner
    )
    windows = pd.DataFrame(rows)
    result = replay(scenario, full, state0)
    kpis = compute_kpis(scenario, full, state0, result=result)
    kpis = PlanKPIs(
        **{
            **kpis.as_dict(),
            "tail_swaps": int(windows["plan_changes"].sum()),
            "cost_swaps": float(windows["plan_changes"].sum()) * cfg.costs.tail_swap,
            "cost_total": kpis.cost_total
            + float(windows["plan_changes"].sum()) * cfg.costs.tail_swap,
        }
    )
    return RollingResult(
        planner, full, windows, kpis, result.final_state, time.perf_counter() - t_all
    )
