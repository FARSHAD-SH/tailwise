import pyomo.environ as pyo

import tailwise


def test_package_imports():
    assert tailwise.__version__


def test_highs_solves_tiny_milp():
    m = pyo.ConcreteModel()
    m.x = pyo.Var(domain=pyo.Binary)
    m.y = pyo.Var(domain=pyo.Binary)
    m.c = pyo.Constraint(expr=m.x + m.y <= 1)
    m.o = pyo.Objective(expr=m.x + 2 * m.y, sense=pyo.maximize)
    pyo.SolverFactory("appsi_highs").solve(m)
    assert pyo.value(m.o) == 2
