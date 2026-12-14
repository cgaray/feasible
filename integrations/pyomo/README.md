# Solve Pyomo models with feasible

Install the dependencies and copy [feasible_pyomo.py](feasible_pyomo.py) next
to your script, or put this directory on `PYTHONPATH`.

```sh
python -m pip install "pyomo>=6.11,<7" "feasible>=0.5.4"
```

Importing the adapter registers the solver. This example chooses how many
whole batches to produce with 11 hours of machine time.

```python
import pyomo.environ as pyo
import feasible_pyomo

model = pyo.ConcreteModel()
model.batches = pyo.Var(domain=pyo.NonNegativeIntegers)
model.capacity = pyo.Constraint(expr=3 * model.batches <= 11)
model.profit = pyo.Objective(expr=7 * model.batches, sense=pyo.maximize)

solver = pyo.SolverFactory("feasible")
result = solver.solve(model, options={"time_limit": 30})
pyo.assert_optimal_termination(result)
print(pyo.value(model.batches))  # 3
```

The adapter rebuilds the model in memory on every solve. It supports continuous,
integer and binary variables, ranged linear constraints, a single linear or
quadratic objective, and one-sided quadratic constraints subject to the
solver's convexity requirements. It also accepts feasibility problems.

Pass Python solver options such as `threads` and `mip_gap` through `options`.
Use `load_solutions=False` to inspect the result before calling
`model.solutions.load_from(result)`. When no solution is available, previous
variable values remain unchanged. Check the termination condition before
using them.

The adapter returns primal values only. Transform logical and SOS constraints
before solving. Nonlinear terms beyond degree two and imported suffixes such
as duals are unsupported.
