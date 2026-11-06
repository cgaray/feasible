# Python (PuLP)

[PuLP](https://coin-or.github.io/pulp/) models can be solved with `feasible`: copy [`integrations/pulp/feasible_pulp.py`](https://github.com/cgaray/feasible/tree/main/integrations/pulp) next to your code, make sure the `feasible` command is on your `PATH` (`cargo install feasible`, or a release archive), and pass the solver to `solve`:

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
| `msg=False` | Hide the progress table. |
| `path` | The `feasible` executable, if it is not on the `PATH`. |
| `options` | Further command-line options, e.g. `["--no-presolve"]`. |

The adapter writes the model as MPS with neutral column names (so any PuLP variable name is fine, including ones longer than LP files allow or keywords such as `End`), runs `feasible`, and reads the solution back. It passes PuLP's own solver test suite except for the tests of PuLP's built-in solver registry, which only built-in solvers are part of.

`integrations/pulp/example.py` is a small production-planning model (setups, capacities, late deliveries) to start from.
