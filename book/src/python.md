# Python & Modeling Ecosystem

## Native `feasible` Package (PyO3)

Install the native Rust-backed Python package (`pip install feasible`) for direct modeling, SciPy sparse matrices, QCP/SOCP, indicators, SOS1/SOS2, LP sensitivity, MIP solution pools, exact rational solving, and VIPR certificate verification:

```python
import feasible

m = feasible.Model("minimize")
x = m.add_var(-10.0, 10.0, obj=-1.0, name="x")
y = m.add_var(-10.0, 10.0, obj=-2.0, name="y")
z = m.add_bin_var(obj=5.0, name="z")
m.add_quad_constr([x, y], [x, y], [2.0, 2.0], ub=4.0)  # x^2 + y^2 <= 4
m.add_indicator(z, True, x + y >= 2.5)
res = m.solve()
```

## CVXPY Custom Solver

[`integrations/cvxpy/feasible_cvxpy.py`](https://github.com/cgaray/feasible/tree/main/integrations/cvxpy) registers `FEASIBLE` as a custom CVXPY solver supporting LP, QP, SOCP (`cp.norm`, `cp.SOC`), and mixed-integer variants.

## PuLP Adapter

[PuLP](https://coin-or.github.io/pulp/) models can also be solved with `feasible`: copy [`integrations/pulp/feasible_pulp.py`](https://github.com/cgaray/feasible/tree/main/integrations/pulp) next to your code, make sure the `feasible` command is on your `PATH` (`cargo install feasible`, or a release archive), and pass the solver to `solve`:

```python
import pulp
from feasible_pulp import FEASIBLE

prob = pulp.LpProblem("plan", pulp.LpMaximize)
x = pulp.LpVariable("x", 0, 10, cat="Integer")
y = pulp.LpVariable("y", 0)
prob += 3 * x + 2 * y
prob += x + y <= 7.5
prob.solve(FEASIBLE(timeLimit=60, gapRel=1e-4))
print(pulp.LpStatus[prob.status], x.value(), y.value())
```

| Argument | Meaning |
|---|---|
| `timeLimit` | Seconds before stopping with the best solution found (status `Not Solved`, solution status `Integer Feasible`). |
| `gapRel` | Relative MIP gap at which to stop. |
| `threads` | Threads to use (default: all cores). |
| `mip=False` | Solve the LP relaxation. |
| `method` | LP method (`"barrier"` or `"pdlp"`). |
| `exact=True` | Solve LP or MIP in exact rational arithmetic (`--exact`). |
| `msg=False` | Hide the progress table. |
| `path` | The `feasible` executable, if it is not on the `PATH`. |
| `options` | Further command-line options, e.g. `["--no-presolve"]`. |

The adapter writes the model as MPS with neutral column names (so any PuLP variable name is fine, including ones longer than LP files allow or keywords such as `End`), runs `feasible`, and reads the solution back. It passes PuLP's own solver test suite except for the tests of PuLP's built-in solver registry, which only built-in solvers are part of.

`integrations/pulp/example.py` is a small production-planning model (setups, capacities, late deliveries) to start from.
