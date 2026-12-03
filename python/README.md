# `feasible` Python Bindings

Native PyO3/maturin Python bindings for [`feasible`](https://github.com/cgaray/feasible), a fast pure-Rust LP, QP, MIP, and MIQP solver.

## Install

```bash
pip install feasible
```

## Build & Install Locally

```bash
cd python
uv venv && source .venv/bin/activate
uv pip install maturin pytest numpy scipy
maturin develop --release
pytest
```

## Quickstart

### Expression API

```python
import feasible

m = feasible.Model("maximize")
x = m.add_var(lb=0.0, obj=10.0, name="x")
y = m.add_var(lb=0.0, obj=6.0, name="y")
z = m.add_var(lb=0.0, obj=4.0, name="z")
p = m.add_constr(x + y + z <= 100.0)
m.add_constr(10.0 * x + 4.0 * y + 5.0 * z <= 600.0)
m.add_constr(2.0 * x + 2.0 * y + 6.0 * z <= 300.0)

res = m.solve()
print(res.status, res.objective, res.values, res.dual(p.index))
```

### Matrix / SciPy API

```python
import math
import scipy.sparse as sp
import feasible

A = sp.csc_matrix([[1.0, 1.0], [2.0, 1.0]])
m = feasible.Model.from_scipy(
    "maximize",
    c=[3.0, 2.0],
    A=A,
    row_lb=[-math.inf, -math.inf],
    row_ub=[4.0, 5.0],
)
res = m.solve(method="auto")  # or "primal", "barrier", "pdlp"
```

### One-Liner (`scipy.optimize.linprog`-like)

```python
res = feasible.solve_lp(
    c=[-3.0, -2.0],
    A_ub=[[1.0, 1.0], [2.0, 1.0]],
    b_ub=[4.0, 5.0],
    bounds=(0.0, None),
    integrality=[True, True],
)
```
