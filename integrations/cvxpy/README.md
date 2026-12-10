# feasible for CVXPY

`feasible_cvxpy.py` connects [CVXPY](https://www.cvxpy.org/) (LP, convex QP, SOCP, QCP, MIP, MIQP, and MIQCP) to the `feasible` solver:

```python
import cvxpy as cp
from feasible_cvxpy import solve_cvxpy

x = cp.Variable(2, integer=True)
prob = cp.Problem(
    cp.Minimize(cp.sum_squares(x - [1.4, 2.6])),
    [cp.sum(x) <= 3, x >= 0],
)
solve_cvxpy(prob, time_limit=30.0)
print(prob.status, prob.value, x.value)
```

Copy `feasible_cvxpy.py` next to your code; it needs only `cvxpy` (optional for direct `MatrixProblem` solves) and the `feasible` binary on `PATH` (or `executable="/path/to/feasible"`).

Run the tests (the `solve_cvxpy` ones are skipped when `cvxpy` is not installed; CI installs it):

```sh
cargo build --release --bin feasible
python3 integrations/cvxpy/test_feasible_cvxpy.py
```
