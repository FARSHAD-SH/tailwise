import pandas as pd
import pytest

from tailwise.mcda.bwm import bwm_weights
from tailwise.mcda.promethee import Criterion, promethee_ii
from tailwise.mcda.sensitivity import dirichlet_rank_acceptability, one_at_a_time

CRIT = ["A", "B", "C"]


def test_bwm_perfectly_consistent_example():
    # A is 2x B and 4x C; B is 2x C -> weights 4/7, 2/7, 1/7 exactly.
    r = bwm_weights(CRIT, "A", "C", {"A": 1, "B": 2, "C": 4}, {"A": 4, "B": 2, "C": 1})
    assert r.weights["A"] == pytest.approx(4 / 7, abs=1e-9)
    assert r.weights["B"] == pytest.approx(2 / 7, abs=1e-9)
    assert r.weights["C"] == pytest.approx(1 / 7, abs=1e-9)
    assert r.xi == pytest.approx(0, abs=1e-9)
    assert r.consistency_ratio == pytest.approx(0)


def test_bwm_inconsistent_example_has_positive_xi():
    r = bwm_weights(CRIT, "A", "C", {"A": 1, "B": 2, "C": 4}, {"A": 4, "B": 4, "C": 1})
    assert r.xi > 0
    # CR_B = |2*4 - 4| / (16 - 4) = 1/3
    assert r.consistency_ratio == pytest.approx(1 / 3)
    assert sum(r.weights.values()) == pytest.approx(1)
    assert r.weights["A"] > r.weights["B"] > r.weights["C"]


def test_bwm_rejects_bad_vectors():
    with pytest.raises(ValueError):
        bwm_weights(CRIT, "A", "C", {"A": 1, "B": 2, "C": 4}, {"A": 5, "B": 2, "C": 1})


def test_promethee_hand_computed():
    table = pd.DataFrame({"x": [0.0, 5.0, 10.0]}, index=["lo", "mid", "hi"])
    r = promethee_ii(table, [Criterion("x", True, q=0, p=10)], {"x": 1.0})
    assert list(r.index) == ["hi", "mid", "lo"]
    assert r.loc["hi", "phi"] == pytest.approx(0.75)
    assert r.loc["mid", "phi"] == pytest.approx(0.0)
    assert r.loc["lo", "phi"] == pytest.approx(-0.75)
    assert r["phi"].sum() == pytest.approx(0)


def test_promethee_minimise_and_indifference():
    table = pd.DataFrame({"cost": [100.0, 101.0, 200.0]}, index=["a", "b", "c"])
    r = promethee_ii(table, [Criterion("cost", False, q=5, p=50)], {"cost": 1.0})
    assert r.loc["a", "phi"] == pytest.approx(r.loc["b", "phi"])  # within q
    assert r.loc["c", "rank"] == 3


def test_sensitivity_outputs():
    table = pd.DataFrame({"cost": [100.0, 150.0], "stab": [0.90, 0.99]}, index=["cheap", "stable"])
    crit = [Criterion("cost", False, 0, 100), Criterion("stab", True, 0, 0.1)]
    w = {"cost": 0.5, "stab": 0.5}
    oat = one_at_a_time(table, crit, w, steps=11)
    top_at_cost_1 = oat[(oat.criterion == "cost") & (oat.weight == 1.0) & (oat["rank"] == 1)]
    assert top_at_cost_1["alternative"].tolist() == ["cheap"]
    acc = dirichlet_rank_acceptability(table, crit, w, n_samples=200)
    assert acc.sum(axis=1).round(6).eq(1).all()
