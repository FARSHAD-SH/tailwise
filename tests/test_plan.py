import pandas as pd
import pytest

from tailwise.plan.baseline import greedy_plan
from tailwise.plan.kpis import compute_kpis
from tailwise.plan.types import Plan, initial_state
from tailwise.plan.validator import replay, validate

DAYS = 7


@pytest.fixture(scope="module")
def base(small_scenario):
    s0 = initial_state(small_scenario)
    plan, _ = greedy_plan(small_scenario, s0, 0, DAYS)
    return small_scenario, s0, plan


def _with(plan: Plan, assignments=None, checks=None) -> Plan:
    return Plan(
        plan.start_day,
        plan.end_day,
        plan.assignments if assignments is None else assignments,
        plan.checks if checks is None else checks,
        plan.planner,
    )


def test_baseline_is_valid_and_covers_everything(base):
    sc, s0, plan = base
    assert validate(sc, plan, s0) == []
    k = compute_kpis(sc, plan, s0)
    assert k.feasible and k.n_cancelled == 0
    assert k.n_flights == (sc.flights["day"] < DAYS).sum()


def test_dropping_one_leg_breaks_continuity(base):
    sc, s0, plan = base
    hub = sc.config.network.hub
    f = sc.flights.set_index("flight_id")
    out = next(fid for fid in plan.assignments["flight_id"] if f.at[fid, "dep_station"] == hub)
    v = validate(sc, _with(plan, plan.assignments[plan.assignments["flight_id"] != out]), s0)
    assert any("departs" in m for m in v)


def test_dropping_a_round_trip_is_a_valid_cancellation(base):
    sc, s0, plan = base
    f = sc.flights.set_index("flight_id")
    a = plan.assignments.merge(sc.flights, on="flight_id").sort_values("dep_min")
    # Find a hub->spoke->hub pair flown back-to-back by the same tail.
    for _tail, g in a.groupby("tail"):
        g = g.reset_index(drop=True)
        for i in range(len(g) - 1):
            out, back = g.iloc[i], g.iloc[i + 1]
            if out.dep_station == sc.config.network.hub and back.arr_station == out.dep_station:
                keep = ~plan.assignments["flight_id"].isin([out.flight_id, back.flight_id])
                p2 = _with(plan, plan.assignments[keep])
                k = compute_kpis(sc, p2, s0)
                assert k.feasible, replay(sc, p2, s0).violations
                assert k.n_cancelled == 2
                assert k.cost_cancel == 2 * sc.config.costs.cancel_flight
                assert f.at[out.flight_id, "day"] < DAYS
                return
    pytest.fail("no round trip found")


def test_wrong_type_and_overlap_detected(base):
    sc, s0, plan = base
    a = plan.assignments.copy()
    types = {t: st.ac_type for t, st in s0.items()}
    first = a.iloc[0]
    other = next(t for t in s0 if types[t] != types[first["tail"]])
    a.loc[a.index[0], "tail"] = other
    v = validate(sc, _with(plan, a), s0)
    assert any("needs" in m for m in v)
    # Same tail on two flights departing at the same time -> overlap / location issues.
    dup_time = sc.flights[sc.flights["day"] == 0].groupby("dep_min").filter(lambda g: len(g) > 1)
    if not dup_time.empty:
        f1, f2 = dup_time["flight_id"].iloc[:2]
        a2 = plan.assignments.copy()
        tail = a2.loc[a2["flight_id"] == f1, "tail"].iloc[0]
        a2.loc[a2["flight_id"] == f2, "tail"] = tail
        assert validate(sc, _with(plan, a2), s0)


def test_flying_past_a_limit_detected(base):
    sc, s0, plan = base
    tail = plan.assignments["tail"].iloc[0]
    lim = sc.config.maintenance.a_check.fh_limit
    s_bad = {**s0, tail: s0[tail].evolve(fh=lim - 0.1)}
    v = validate(sc, plan, s_bad)
    assert any("exceeds A-check limit" in m for m in v)


def test_check_rules_detected(base):
    sc, s0, plan = base
    cfg = sc.config
    spoke_tail = next((t for t, st in s0.items() if st.location != cfg.network.hub), None)
    hub_tails = [t for t, st in s0.items() if st.location == cfg.network.hub]
    rows = [
        {"tail": hub_tails[0], "check": "A", "day": 0, "start_min": 0, "end_min": 100},
        {"tail": hub_tails[1], "check": "A", "day": 0, "start_min": 0, "end_min": 480},
    ]
    if spoke_tail:
        rows.append({"tail": spoke_tail, "check": "A", "day": 0, "start_min": 0, "end_min": 480})
    v = validate(sc, _with(plan, checks=pd.DataFrame(rows)), s0)
    assert any("shorter than" in m for m in v)
    assert any("line-hangar slots" in m for m in v)
    if spoke_tail:
        assert any("not at hub" in m for m in v)


def test_baseline_schedules_due_checks(small_scenario):
    cfg = small_scenario.config
    s0 = initial_state(small_scenario)
    hub_tails = [t for t, st in s0.items() if st.location == cfg.network.hub]
    a_tail, c_tail = hub_tails[:2]
    s0[a_tail] = s0[a_tail].evolve(fh=cfg.maintenance.a_check.fh_limit - 5)
    s0[c_tail] = s0[c_tail].evolve(c_reset_day=-(cfg.maintenance.c_check.day_limit - 2))
    plan, final = greedy_plan(small_scenario, s0, 0, DAYS)
    res = replay(small_scenario, plan, s0)
    assert res.ok, res.violations
    got = {(r.tail, r.check, r.day) for r in res.checks}
    assert (a_tail, "A", -1) in got
    assert (c_tail, "C", 0) in got
    assert final[c_tail].c_reset_day == cfg.maintenance.c_check.duration_days
    k = compute_kpis(small_scenario, plan, s0, result=res)
    assert k.tail_days_grounded == 0
    assert k.a_waste_fh == pytest.approx(5.0)
    a, c = cfg.maintenance.a_check, cfg.maintenance.c_check
    c_waste = 2  # the C-check was done 2 days before its limit
    assert k.cost_waste == pytest.approx(5.0 * a.cost / a.fh_limit + c_waste * c.cost / c.day_limit)
    flown_h = res.flown["block_min"].sum() / 60
    assert k.cost_maintenance == pytest.approx(flown_h * a.cost / a.fh_limit + k.cost_waste)
    assert 0 < k.availability < 1
