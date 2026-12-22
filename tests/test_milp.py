import pytest

from tailwise.plan.baseline import greedy_plan
from tailwise.plan.kpis import compute_kpis
from tailwise.plan.milp import MILPOptions, solve_window
from tailwise.plan.types import initial_state
from tailwise.plan.validator import replay

DAYS = 3
OPTS = MILPOptions(time_limit_s=60, mip_rel_gap=1e-6)


def _stressed_state(scenario):
    """Two hub tails close to A-check limits and one close to its C-check limit."""
    cfg = scenario.config
    a, c = cfg.maintenance.a_check, cfg.maintenance.c_check
    s0 = initial_state(scenario)
    hub = [t for t, st in s0.items() if st.location == cfg.network.hub]
    s0[hub[0]] = s0[hub[0]].evolve(fh=a.fh_limit - 12)
    s0[hub[1]] = s0[hub[1]].evolve(cycles=a.cycle_limit - 5)
    s0[hub[2]] = s0[hub[2]].evolve(c_reset_day=-(c.day_limit - 1))
    return s0, hub[:3]


@pytest.fixture(scope="module")
def solved(small_scenario):
    s0, crit = _stressed_state(small_scenario)
    greedy, _ = greedy_plan(small_scenario, s0, 0, DAYS)
    milp = solve_window(small_scenario, s0, 0, DAYS, options=OPTS, warm_start=greedy)
    return small_scenario, s0, crit, greedy, milp


def test_milp_plan_passes_independent_validator(solved):
    sc, s0, _, _, milp = solved
    res = replay(sc, milp, s0)
    assert res.ok, res.violations[:5]
    assert milp.info["optimal"]


def test_milp_objective_matches_kpi_cost(solved):
    """No terminal penalties are active here, so the MILP objective must equal the
    validator's cost (cancellations + interval consumed)."""
    sc, s0, _, _, milp = solved
    k = compute_kpis(sc, milp, s0)
    assert k.cost_cancel + k.cost_maintenance == pytest.approx(milp.info["objective"], rel=1e-6)


def test_milp_no_worse_than_greedy(solved):
    sc, s0, _, greedy, milp = solved
    kg, km = compute_kpis(sc, greedy, s0), compute_kpis(sc, milp, s0)
    assert km.cost_total <= kg.cost_total + 1e-6
    assert km.n_cancelled <= kg.n_cancelled


def test_critical_tails_get_checked_in_time(solved):
    sc, s0, crit, _, milp = solved
    res = replay(sc, milp, s0)
    checked = {(r.tail, r.check) for r in res.checks}
    assert (crit[2], "C") in checked
    # The A-critical tails either get an A-check or are kept within limits (the
    # validator already guarantees the latter); at 12 FH / 5 cycles left over 3 days
    # an optimal plan checks them.
    assert (crit[0], "A") in checked
    assert (crit[1], "A") in checked


def test_cold_start_reaches_same_optimum(small_scenario):
    s0, _ = _stressed_state(small_scenario)
    greedy, _ = greedy_plan(small_scenario, s0, 0, 2)
    warm = solve_window(small_scenario, s0, 0, 2, options=OPTS, warm_start=greedy)
    cold = solve_window(small_scenario, s0, 0, 2, options=OPTS)
    assert cold.info["objective"] == pytest.approx(warm.info["objective"], rel=1e-6)


def test_pooling_is_exact(small_scenario):
    """Pooling healthy tails must not change the optimum (no reference plan)."""
    s0, _ = _stressed_state(small_scenario)
    greedy, _ = greedy_plan(small_scenario, s0, 0, DAYS)
    pooled = solve_window(small_scenario, s0, 0, DAYS, options=OPTS, warm_start=greedy)
    full = solve_window(
        small_scenario,
        s0,
        0,
        DAYS,
        options=MILPOptions(time_limit_s=60, mip_rel_gap=1e-6, pool_healthy=False),
        warm_start=greedy,
    )
    assert pooled.info["n_critical"] < full.info["n_critical"]
    assert pooled.info["objective"] == pytest.approx(full.info["objective"], rel=1e-6)
    assert replay(small_scenario, pooled, s0).ok
