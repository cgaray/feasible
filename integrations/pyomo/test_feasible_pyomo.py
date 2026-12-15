import pyomo.environ as p
import pytest
from pyomo.opt import TerminationCondition as TC

from feasible_pyomo import FeasibleSolver


def solver():
    adapter = p.SolverFactory("feasible")
    assert isinstance(adapter, FeasibleSolver)
    return adapter


def test_indexed_mip_and_deferred_loading():
    m = p.ConcreteModel()
    m.x = p.Var([1, 2], domain=p.Binary)
    m.n = p.Var(domain=p.NonNegativeIntegers)
    m.cost = p.Objective(expr=3*m.x[1] + m.x[2] + 2*m.n + 5, sense=p.maximize)
    m.cap = p.Constraint(expr=(2, m.x[1] + m.x[2] + 2*m.n + 1, 4.5))
    result = solver().solve(m, load_solutions=False, options={"threads": 1})
    p.assert_optimal_termination(result)
    assert m.n.value is None
    assert result.problem.upper_bound == 10
    m.solutions.load_from(result)
    assert p.value(m.cost) == 10


def test_mutable_parameter_fixed_variable_and_free_column():
    m = p.ConcreteModel()
    m.x = p.Var()
    m.y = p.Var()
    m.y.fix(2)
    m.a = p.Param(initialize=3, mutable=True)
    m.row = p.Constraint(expr=m.x + m.a*m.y >= 1)
    m.obj = p.Objective(expr=m.x)
    opt = solver()
    for a in [3, 5]:
        m.a.set_value(a)
        p.assert_optimal_termination(opt.solve(m))
        assert m.x.value == 1 - 2*a


def test_cross_terms():
    m = p.ConcreteModel()
    m.x = p.Var()
    m.y = p.Var()
    m.obj = p.Objective(expr=(m.x + m.y - 3)**2 + (m.y - 1)**2)
    p.assert_optimal_termination(solver().solve(m))
    assert (m.x.value, m.y.value) == pytest.approx((2, 1), abs=1e-5)


@pytest.mark.parametrize("sign", [1, -1])
def test_quadratic_constraint(sign):
    m = p.ConcreteModel()
    m.x = p.Var(bounds=(0, 5))
    m.obj = p.Objective(expr=-m.x)
    expr = sign*(m.x**2 + 1)
    m.row = p.Constraint(expr=expr <= 5 if sign == 1 else expr >= -5)
    p.assert_optimal_termination(solver().solve(m))
    assert m.x.value == pytest.approx(2, abs=1e-5)


def test_no_solution_preserves_values():
    m = p.ConcreteModel()
    m.x = p.Var(initialize=7)
    m.obj = p.Objective(expr=m.x)
    assert solver().solve(m).solver.termination_condition == TC.unbounded
    m.a = p.Constraint(expr=m.x >= 3)
    m.b = p.Constraint(expr=m.x <= 2)
    assert solver().solve(m).solver.termination_condition == TC.infeasible
    assert m.x.value == 7


def test_rejects_unsupported_models():
    m = p.ConcreteModel()
    m.x = p.Var()
    m.obj = p.Objective(expr=m.x**3)
    with pytest.raises(ValueError, match="nonlinear"):
        solver().solve(m)
    m.obj.deactivate()
    m.sos = p.SOSConstraint(var=m.x, sos=1)
    with pytest.raises(ValueError, match="SOSConstraint"):
        solver().solve(m)


def test_no_silent_relaxations():
    m = p.ConcreteModel()
    m.x = p.Var(domain=[0, 2, 4])
    m.obj = p.Objective(expr=m.x)
    with pytest.raises(ValueError, match="domain"):
        solver().solve(m)
    m.x.domain = p.Binary
    with pytest.raises(ValueError, match="Relax"):
        solver().solve(m, options={"relax_integrality": True})
    m.dual = p.Suffix(direction=p.Suffix.IMPORT)
    with pytest.raises(ValueError, match="suffix"):
        solver().solve(m)


def test_feasibility_and_inactive_rows():
    m = p.ConcreteModel()
    m.x = p.Var()
    m.need = p.Constraint(expr=m.x == 4)
    m.skip = p.Constraint(expr=m.x**3 <= 1)
    m.skip.deactivate()
    p.assert_optimal_termination(solver().solve(m))
    assert m.x.value == 4
