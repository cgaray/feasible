"""Import this module to register SolverFactory("feasible") with Pyomo."""

from math import inf

import feasible
import pyomo.environ as pyo
from pyomo.common.collections import ComponentMap
from pyomo.opt import OptSolver, SolverResults, SolverStatus, TerminationCondition
from pyomo.opt.results import SolutionStatus
from pyomo.repn import generate_standard_repn


def _translate(model):
    # Reject unsupported active components instead of solving a relaxation.
    supported = {pyo.Block, pyo.Var, pyo.Param, pyo.Set, pyo.RangeSet, pyo.Expression,
                 pyo.Constraint, pyo.Objective, pyo.Suffix}
    for kind in model.collect_ctypes(active=True) - supported:
        raise ValueError(f"Unsupported active Pyomo component: {kind.__name__}")
    for suffix in model.component_objects(pyo.Suffix, active=True):
        if suffix.import_enabled():
            raise ValueError(f"Cannot import solver suffix: {suffix.name}")
    objectives = list(model.component_data_objects(pyo.Objective, active=True))
    if len(objectives) > 1:
        raise ValueError("Expected at most one active objective")
    obj = objectives[0] if objectives else None
    sense = "maximize" if obj is not None and obj.sense == pyo.maximize else "minimize"
    target = feasible.Model(sense)
    columns = ComponentMap()

    def column(var):
        if var not in columns:
            if not (var.is_continuous() or var.is_integer() or var.is_binary()):
                raise ValueError(f"Unsupported domain for {var.name}")
            lo, hi = var.bounds
            columns[var] = target.add_var(
                lb=-inf if lo is None else lo, ub=inf if hi is None else hi,
                integer=var.is_integer() or var.is_binary(),
            ).index
        return columns[var]

    def terms(expr, name):
        rep = generate_standard_repn(expr, compute_values=True, quadratic=True)
        if rep.nonlinear_expr is not None:
            raise ValueError(f"Unsupported nonlinear expression in {name}")
        linear = [(column(v), float(c)) for v, c in zip(rep.linear_vars, rep.linear_coefs)]
        quad = [(column(x), column(y), float(c))
                for (x, y), c in zip(rep.quadratic_vars, rep.quadratic_coefs)]
        return feasible.LinExpr(linear, rep.constant), quad

    if obj is not None:
        linear, quad = terms(obj.expr, obj.name)
        target.set_obj_offset(linear.constant)
        for i, c in linear.terms:
            target.set_obj(i, c)
        for i, j, c in quad:
            target.add_quad_term(i, j, c)

    for row in model.component_data_objects(pyo.Constraint, active=True):
        lo, body, hi = row.to_bounded_expression(evaluate_bounds=True)
        linear, quad = terms(body, row.name)
        if not quad:
            target.add_constr(linear, lb=lo, ub=hi)
        elif lo is None and hi is not None:
            target.add_quad_constr(quad, linear, ub=hi)
        elif hi is None and lo is not None:
            target.add_quad_constr([(i, j, -c) for i, j, c in quad], -linear, ub=-lo)
        else:
            raise ValueError(f"Expected a one-sided quadratic constraint: {row.name}")
    return target, columns, obj


_CONDITIONS = {
    "optimal": TerminationCondition.optimal,
    "infeasible": TerminationCondition.infeasible,
    "unbounded": TerminationCondition.unbounded,
    "time_limit": TerminationCondition.maxTimeLimit,
    "iteration_limit": TerminationCondition.maxIterations,
    "node_limit": TerminationCondition.resourceInterrupt,
    "interrupted": TerminationCondition.userInterrupt,
}


@pyo.SolverFactory.register("feasible", doc="Direct feasible Python interface")
class FeasibleSolver(OptSolver):
    def __init__(self, **kwargs):
        super().__init__(type="feasible", **kwargs)

    def solve(self, model, *, options=None, tee=False, load_solutions=True):
        target, columns, obj = _translate(model)
        settings = dict(self.options)
        settings.update(options or {})
        if settings.get("relax_integrality"):
            raise ValueError("Relax integer domains in Pyomo before solving")
        if tee:
            settings["verbose"] = True
        result = target.solve(**settings)
        out = SolverResults()
        out.solver.name = "feasible"
        out.solver.message = result.status
        out.solver.termination_condition = _CONDITIONS.get(result.status, TerminationCondition.other)
        optimal = result.status == "optimal"
        out.solver.status = SolverStatus.ok if optimal else SolverStatus.warning
        out.problem.sense = obj.sense if obj is not None else pyo.minimize
        if optimal:
            out.problem.lower_bound = out.problem.upper_bound = result.objective
        values = result.values
        if values is not None:
            sol = out.solution.add()
            sol._cuid = False  # Pyomo keys below are component names.
            sol.status = SolutionStatus.optimal if optimal else SolutionStatus.feasible
            sol.variable = {v.name: {"Value": values[i]} for v, i in columns.items()}
            if obj is not None:
                sol.objective[obj.name] = {"Value": result.objective}
            if load_solutions:
                model.solutions.load_from(out)
                out.solution.clear()
        return out
