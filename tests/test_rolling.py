from tailwise.plan.baseline import greedy_plan
from tailwise.plan.rolling import run_rolling
from tailwise.plan.types import initial_state


def test_rolling_baseline_equals_one_shot_greedy(small_scenario):
    """Greedy never looks ahead, so re-planning daily must change nothing."""
    res = run_rolling(small_scenario, "baseline", n_days=5, window=3)
    one, _ = greedy_plan(small_scenario, initial_state(small_scenario), 0, 5)
    assert res.kpis.feasible
    assert res.kpis.tail_swaps == 0
    merged = res.plan.assignments.merge(one.assignments, on="flight_id")
    assert len(merged) == len(one.assignments) == len(res.plan.assignments)
    assert (merged["tail_x"] == merged["tail_y"]).all()


def test_rolling_milp_is_valid_and_no_worse(small_scenario):
    base = run_rolling(small_scenario, "baseline", n_days=4, window=3)
    opt = run_rolling(small_scenario, "optimised", n_days=4, window=3, time_limit_s=30)
    rob = run_rolling(small_scenario, "robust", n_days=4, window=3, time_limit_s=30)
    for r in (opt, rob):
        assert r.kpis.feasible
        assert len(r.windows) == 4
        assert r.windows["status"].str.contains("optimal").all()
    assert opt.kpis.n_cancelled <= base.kpis.n_cancelled
