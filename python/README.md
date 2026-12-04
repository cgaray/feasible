# `feasible` Python Bindings

Native PyO3/maturin Python bindings for [`feasible`](https://github.com/cgaray/feasible), a fast pure-Rust LP, QP, QCP/SOCP, MIP, and MIQP solver.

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

### Advanced Modeling, Sensitivity, Exact & VIPR Certificates

- **Conic & discrete extensions**: `m.add_quad_constr(...)`, `m.add_soc_constr(...)`, `m.add_indicator(bin_var, active_val, constr)`, `m.add_sos1(vars, weights)`, `m.add_sos2(vars, weights)`.
- **LP sensitivity**: `sens = m.sensitivity(res)` returns allowable objective (`sens.obj_range(x)`) and RHS (`sens.constr_range(c)`) intervals.
- **MIP solution pool**: `res = m.solve(pool_limit=5)` populates `res.pool` with `(objective, values)` pairs.
- **Exact rational LP/MIP & VIPR**: `exact = m.solve_exact()`, `(res, vipr_text) = m.write_certificate()`, and `feasible.verify_vipr(vipr_text)`.
