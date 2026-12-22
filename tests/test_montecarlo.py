import dataclasses

import pytest

from tailwise.plan.baseline import greedy_plan
from tailwise.plan.types import initial_state
from tailwise.sim.montecarlo import PlanSimulator, simulate, summarise


@pytest.fixture(scope="module")
def setup(small_scenario):
    s0 = initial_state(small_scenario)
    plan, _ = greedy_plan(small_scenario, s0, 0, 7)
    return small_scenario, s0, plan


def _with_sim(scenario, **kw):
    cfg = dataclasses.replace(
        scenario.config, simulation=dataclasses.replace(scenario.config.simulation, **kw)
    )
    return dataclasses.replace(scenario, config=cfg)


def test_no_disruption_means_plan_flies_perfectly(setup):
    sc, s0, plan = setup
    calm = _with_sim(sc, delay_prob=0.0, aog_prob_per_tail_day=0.0)
    r = PlanSimulator(calm, plan, s0).run(0)
    assert r["cancelled"] == 0
    assert r["otp"] == 1.0
    assert r["swapped_flights"] == 0
    assert r["stability"] == 1.0
    assert r["missed_checks"] == 0


def test_runs_are_reproducible_and_common_across_plans(setup):
    sc, s0, plan = setup
    a = simulate(sc, plan, s0, n_runs=5)
    b = simulate(sc, plan, s0, n_runs=5)
    assert a.equals(b)
    assert (a["n_aog"] > 0).any() or (a["avg_arr_delay_min"] > 0).all()


def test_more_disruption_hurts(setup):
    sc, s0, plan = setup
    mild = simulate(_with_sim(sc, aog_prob_per_tail_day=0.0), plan, s0, n_runs=20)
    harsh = simulate(_with_sim(sc, aog_prob_per_tail_day=0.2, delay_prob=0.6), plan, s0, n_runs=20)
    assert harsh["cancelled"].mean() > mild["cancelled"].mean()
    assert harsh["otp"].mean() < mild["otp"].mean()
    s = summarise(harsh)
    assert {"mean", "p05", "p95"} <= set(s.columns)
