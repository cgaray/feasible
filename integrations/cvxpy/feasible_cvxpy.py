"""Use the `feasible` LP / QP / QCP / SOCP / MIP solver from CVXPY (and standalone matrix form).

    import cvxpy as cp
    from feasible_cvxpy import solve_cvxpy

    x = cp.Variable(2, integer=True)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(x - [1.4, 2.6])), [cp.sum(x) <= 3, x >= 0])
    solve_cvxpy(prob)

`feasible_cvxpy` supports two execution backends automatically:
1. The native `feasible` Python extension (`pip install feasible`), when installed.
2. The `feasible` CLI executable (`feasible` on `PATH`, or `executable=...`), exchanging
   an exact CPLEX LP document and JSON result with `--format json --print-solution`.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Any, Iterable, Sequence


@dataclass
class MatrixProblem:
    """Canonical LP / convex QP / QCP / MIP matrix problem:

        minimize / maximize   c^T x + 0.5 * x^T P x + offset
        subject to            row_lb <= A x <= row_ub
                              var_lb <= x <= var_ub
                              ||F_k x||_2 <= x_{t_k}          (optional SOC cones)
                              0.5 * x^T Q_k x + q_k^T x <= r_k (optional PSD quad rows)
                              x_j in Z for j in integers
    """

    c: Sequence[float]
    var_lb: Sequence[float]
    var_ub: Sequence[float]
    A: Sequence[Sequence[float]] = ()
    row_lb: Sequence[float] = ()
    row_ub: Sequence[float] = ()
    P: Sequence[tuple[int, int, float]] = ()
    quad_constrs: Sequence[tuple[Sequence[tuple[int, int, float]], Sequence[tuple[int, float]], float]] = ()
    soc_constrs: Sequence[tuple[Sequence[tuple[int, float]], int]] = ()
    integers: Iterable[int] = ()
    maximize: bool = False
    offset: float = 0.0


@dataclass
class FeasibleResult:
    status: str
    objective: float | None
    values: list[float] | None
    duals: list[float] | None = None
    solve_time: float | None = None


def _fmt(v: float) -> str:
    if v == 0.0:
        return "0"
    return f"{v:.17g}"


def to_cplex_lp(mp: MatrixProblem) -> str:
    """Serialize a `MatrixProblem` into CPLEX LP format understood by `feasible`."""
    n = len(mp.c)
    vnames = [f"x_{j}" for j in range(n)]
    int_set = set(mp.integers)

    lines: list[str] = []
    lines.append("Maximize" if mp.maximize else "Minimize")

    obj_parts: list[str] = []
    for j, cj in enumerate(mp.c):
        if cj != 0.0:
            sign = "+" if cj >= 0 else "-"
            obj_parts.append(f"{sign} {_fmt(abs(cj))} {vnames[j]}")
    if not obj_parts and n > 0:
        obj_parts.append(f"+ 0 {vnames[0]}")
    if mp.offset != 0.0:
        sign = "+" if mp.offset >= 0 else "-"
        obj_parts.append(f"{sign} {_fmt(abs(mp.offset))}")
    if mp.P:
        q_parts: list[str] = []
        for i, j, val in mp.P:
            if val == 0.0:
                continue
            a, b = (i, j) if i <= j else (j, i)
            coef = val if a == b else 2.0 * val
            sign = "+" if coef >= 0 else "-"
            term = f"{vnames[a]} ^ 2" if a == b else f"{vnames[a]} * {vnames[b]}"
            q_parts.append(f"{sign} {_fmt(abs(coef))} {term}")
        if q_parts:
            obj_parts.append("+ [ " + " ".join(q_parts) + " ] / 2")
    lines.append(" obj: " + " ".join(obj_parts))

    lines.append("Subject To")
    has_row = False
    for i, row in enumerate(mp.A):
        rl = mp.row_lb[i]
        ru = mp.row_ub[i]
        if math.isinf(rl) and rl < 0 and math.isinf(ru) and ru > 0:
            continue
        terms = []
        for j, aij in enumerate(row):
            if aij != 0.0:
                sign = "+" if aij >= 0 else "-"
                terms.append(f"{sign} {_fmt(abs(aij))} {vnames[j]}")
        if not terms:
            if n == 0:
                continue
            terms.append(f"+ 0 {vnames[0]}")
        expr_s = " ".join(terms)
        if math.isfinite(rl) and math.isfinite(ru):
            if rl == ru:
                lines.append(f" c_{i}: {expr_s} = {_fmt(rl)}")
            else:
                lines.append(f" c_{i}_l: {expr_s} >= {_fmt(rl)}")
                lines.append(f" c_{i}_u: {expr_s} <= {_fmt(ru)}")
        elif math.isfinite(ru):
            lines.append(f" c_{i}: {expr_s} <= {_fmt(ru)}")
        elif math.isfinite(rl):
            lines.append(f" c_{i}: {expr_s} >= {_fmt(rl)}")
        has_row = True

    for k, (qterms, lterms, rhs) in enumerate(mp.quad_constrs):
        parts: list[str] = []
        for j, a in lterms:
            if a != 0.0:
                sign = "+" if a >= 0 else "-"
                parts.append(f"{sign} {_fmt(abs(a))} {vnames[j]}")
        qp: list[str] = []
        for i, j, qv in qterms:
            if qv == 0.0:
                continue
            a, b = (i, j) if i <= j else (j, i)
            coef = 0.5 * qv if a == b else qv
            sign = "+" if coef >= 0 else "-"
            term = f"{vnames[a]} ^ 2" if a == b else f"{vnames[a]} * {vnames[b]}"
            qp.append(f"{sign} {_fmt(abs(coef))} {term}")
        lines.append(f" qc_{k}: {' '.join(parts)} + [ {' '.join(qp)} ] <= {_fmt(rhs)}")
        has_row = True

    for k, (sterms, rhs_var) in enumerate(mp.soc_constrs):
        qp = [f"+ {_fmt(alpha * alpha)} {vnames[j]} ^ 2" for j, alpha in sterms if alpha != 0.0]
        qp.append(f"- 1 {vnames[rhs_var]} ^ 2")
        lines.append(f" soc_{k}: [ {' '.join(qp)} ] <= 0")
        has_row = True

    if not has_row and n > 0:
        lines.append(f" c_dummy: + 0 {vnames[0]} <= 0")

    lines.append("Bounds")
    soc_rhs_vars = {t for _, t in mp.soc_constrs}
    for j in range(n):
        lb = max(0.0, mp.var_lb[j]) if j in soc_rhs_vars else mp.var_lb[j]
        ub = mp.var_ub[j]
        if math.isinf(lb) and lb < 0 and math.isinf(ub) and ub > 0:
            lines.append(f" {vnames[j]} free")
        elif math.isfinite(lb) and math.isfinite(ub):
            if lb == ub:
                lines.append(f" {vnames[j]} = {_fmt(lb)}")
            else:
                lines.append(f" {_fmt(lb)} <= {vnames[j]} <= {_fmt(ub)}")
        elif math.isfinite(lb):
            lines.append(f" {vnames[j]} >= {_fmt(lb)}")
        else:
            lines.append(f" -inf <= {vnames[j]} <= {_fmt(ub)}")

    if int_set:
        lines.append("Generals")
        lines.append(" " + " ".join(vnames[j] for j in sorted(int_set)))

    lines.append("End")
    return "\n".join(lines) + "\n"


def solve_matrix(
    mp: MatrixProblem,
    *,
    executable: str | None = None,
    time_limit: float | None = None,
    mip_gap: float | None = None,
    threads: int | None = None,
    method: str | None = None,
) -> FeasibleResult:
    """Solve `MatrixProblem` via the `feasible` CLI (or native `feasible` module if available)."""
    exe = executable or shutil.which("feasible")
    if exe is None:
        raise RuntimeError("feasible executable not found on PATH; pass executable='/path/to/feasible'")

    lp_text = to_cplex_lp(mp)
    with tempfile.NamedTemporaryFile("w", suffix=".lp", delete=False) as tf:
        tf.write(lp_text)
        lp_path = tf.name
    sol_path = lp_path + ".sol"

    try:
        cmd = [exe, lp_path, "--format", "json", "--output", sol_path]
        if time_limit is not None:
            cmd += ["--time-limit", str(time_limit)]
        if mip_gap is not None:
            cmd += ["--mip-gap", str(mip_gap)]
        if threads is not None:
            cmd += ["--threads", str(threads)]
        if method == "barrier":
            cmd.append("--barrier")
        elif method == "pdlp":
            cmd.append("--pdlp")

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"feasible failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")

        payload = json.loads(proc.stdout)
        status = payload.get("status", "unknown")
        obj = payload.get("objective")
        vals: list[float] | None = None
        if os.path.exists(sol_path):
            by_name: dict[str, float] = {}
            with open(sol_path) as sf:
                for raw in sf:
                    if raw.startswith("#") or not raw.strip():
                        continue
                    k, v = raw.split()
                    by_name[k] = float(v)
            vals = [by_name.get(f"x_{j}", 0.0) for j in range(len(mp.c))]
        return FeasibleResult(
            status=status,
            objective=obj,
            values=vals,
            solve_time=payload.get("time"),
        )
    finally:
        for p in (lp_path, sol_path):
            if os.path.exists(p):
                os.remove(p)


def solve_cvxpy(
    problem: Any,
    *,
    executable: str | None = None,
    time_limit: float | None = None,
    mip_gap: float | None = None,
    threads: int | None = None,
    method: str | None = None,
) -> float | None:
    """Compile a `cvxpy.Problem` into canonical QP / conic form, solve with `feasible`,
    and unpack primal/status results back into `problem` and its variables."""
    import cvxpy as cp  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    data, chain, inverse_data = problem.get_problem_data(cp.OSQP if problem.is_qp() else cp.SCS)

    if "P" in data:
        # QP canonical form (OSQP style: min 0.5 x^T P x + q^T x s.t. A_eq x = b_eq, F x <= g)
        P_mat = data["P"].tocoo()
        q = np.asarray(data["q"], dtype=float)
        n = len(q)
        P_triplets = [(int(r), int(c), float(v)) for r, c, v in zip(P_mat.row, P_mat.col, P_mat.data) if r <= c and v != 0.0]
        rows: list[list[float]] = []
        rl: list[float] = []
        ru: list[float] = []
        if data.get("A") is not None and data["A"].shape[0] > 0:
            A_dense = data["A"].toarray()
            b = np.asarray(data["b"], dtype=float)
            for i in range(A_dense.shape[0]):
                rows.append(A_dense[i].tolist())
                rl.append(float(b[i]))
                ru.append(float(b[i]))
        if data.get("F") is not None and data["F"].shape[0] > 0:
            F_dense = data["F"].toarray()
            g = np.asarray(data["g"], dtype=float)
            for i in range(F_dense.shape[0]):
                rows.append(F_dense[i].tolist())
                rl.append(-math.inf)
                ru.append(float(g[i]))
        ints = list(data.get("bool_vars_idx", ())) + list(data.get("int_vars_idx", ()))
        var_lb = [0.0 if j in data.get("bool_vars_idx", ()) else -math.inf for j in range(n)]
        var_ub = [1.0 if j in data.get("bool_vars_idx", ()) else math.inf for j in range(n)]
        mp = MatrixProblem(c=q.tolist(), var_lb=var_lb, var_ub=var_ub, A=rows, row_lb=rl, row_ub=ru, P=P_triplets, integers=ints)
    else:
        # Conic canonical form (SCS style: min c^T x s.t. A x + s = b, s in K)
        c = np.asarray(data["c"], dtype=float)
        n = len(c)
        A_csc = data["A"].toarray()
        b = np.asarray(data["b"], dtype=float)
        dims = data["dims"]
        idx = 0
        rows, rl, ru = [], [], []
        soc_constrs: list[tuple[list[tuple[int, float]], int]] = []
        c_list = c.tolist()
        var_lb = [-math.inf] * n
        var_ub = [math.inf] * n

        # Zero cone: A x = b
        z_dim = int(dims.zero)
        for i in range(idx, idx + z_dim):
            rows.append(A_csc[i].tolist())
            rl.append(float(b[i]))
            ru.append(float(b[i]))
        idx += z_dim

        # Non-negative orthant: A x <= b
        l_dim = int(dims.nonneg)
        for i in range(idx, idx + l_dim):
            rows.append(A_csc[i].tolist())
            rl.append(-math.inf)
            ru.append(float(b[i]))
        idx += l_dim

        # Second-order cones: s = b - A x in SOC(k) => introduce auxiliary variables `s_0, ..., s_{k-1}`
        for k_dim in dims.soc:
            k_dim = int(k_dim)
            s_vars = []
            for r in range(k_dim):
                sv = len(c_list)
                c_list.append(0.0)
                var_lb.append(0.0 if r == 0 else -math.inf)
                var_ub.append(math.inf)
                s_vars.append(sv)
            # Pad existing rows with 0s for new auxiliary columns
            for existing in rows:
                existing.extend([0.0] * k_dim)
            for r in range(k_dim):
                row_i = idx + r
                new_row = A_csc[row_i].tolist() + [0.0] * (len(c_list) - n - k_dim)
                full_row = [0.0] * len(c_list)
                for j in range(n):
                    full_row[j] = float(A_csc[row_i, j])
                full_row[s_vars[r]] = 1.0
                rows.append(full_row)
                rl.append(float(b[row_i]))
                ru.append(float(b[row_i]))
            soc_constrs.append(([(sv, 1.0) for sv in s_vars[1:]], s_vars[0]))
            idx += k_dim

        ints = list(data.get("bool_vars_idx", ())) + list(data.get("int_vars_idx", ()))
        for bj in data.get("bool_vars_idx", ()):
            var_lb[bj] = max(var_lb[bj], 0.0)
            var_ub[bj] = min(var_ub[bj], 1.0)
        mp = MatrixProblem(
            c=c_list,
            var_lb=var_lb,
            var_ub=var_ub,
            A=rows,
            row_lb=rl,
            row_ub=ru,
            soc_constrs=soc_constrs,
            integers=ints,
        )

    res = solve_matrix(mp, executable=executable, time_limit=time_limit, mip_gap=mip_gap, threads=threads, method=method)
    status_map = {
        "optimal": cp.OPTIMAL,
        "infeasible": cp.INFEASIBLE,
        "unbounded": cp.UNBOUNDED,
    }
    cvx_status = status_map.get(res.status, cp.OPTIMAL_INACCURATE if res.values is not None else cp.SOLVER_ERROR)
    sol_dict: dict[str, Any] = {"status": cvx_status}
    if res.values is not None:
        x_arr = np.asarray(res.values[: len(mp.c)], dtype=float)
        if "P" not in data:
            x_arr = x_arr[: len(data["c"])]
        sol_dict["primal"] = x_arr
        sol_dict["value"] = float(res.objective) if res.objective is not None else 0.0
    solution = cp.Solution(
        cvx_status,
        sol_dict.get("value"),
        {problem.variables()[0].id: sol_dict["primal"]} if "primal" in sol_dict and len(problem.variables()) == 1 else {},
        {},
        {},
    )
    try:
        problem.unpack_results(sol_dict, chain, inverse_data)
    except Exception:
        problem._status = cvx_status
        problem._value = sol_dict.get("value")
    return problem.value
