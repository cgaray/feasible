"""Use the `feasible` LP / QP / QCP / SOCP / MIP solver from CVXPY (and standalone matrix form).

    import cvxpy as cp
    from feasible_cvxpy import solve_cvxpy

    x = cp.Variable(2, integer=True)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(x - [1.4, 2.6])), [cp.sum(x) <= 3, x >= 0])
    solve_cvxpy(prob)

`solve_cvxpy` runs the `feasible` CLI (`feasible` on `PATH`, or `executable=...`): it
writes the problem as a CPLEX LP file and reads back the JSON status and the solution.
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
    """Solve `MatrixProblem` with the `feasible` CLI."""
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


def _cvxpy_solver_class() -> Any:
    """The CVXPY solver interface, defined on first use so that `cvxpy` stays optional."""
    import cvxpy.settings as s  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]
    from cvxpy.constraints import SOC  # type: ignore[import-not-found]
    from cvxpy.reductions.solution import Solution, failure_solution  # type: ignore[import-not-found]
    from cvxpy.reductions.solvers.conic_solvers.conic_solver import ConicSolver  # type: ignore[import-not-found]

    class FEASIBLE(ConicSolver):
        """`feasible` as a CVXPY solver: LP, convex QP, SOCP, and their mixed-integer forms."""

        MIP_CAPABLE = True
        BOUNDED_VARIABLES = True
        SUPPORTED_CONSTRAINTS = ConicSolver.SUPPORTED_CONSTRAINTS + [SOC]
        MI_SUPPORTED_CONSTRAINTS = SUPPORTED_CONSTRAINTS
        STATUS_MAP = {"optimal": s.OPTIMAL, "infeasible": s.INFEASIBLE, "unbounded": s.UNBOUNDED}

        def __init__(self, executable: str | None = None) -> None:
            super().__init__()
            self.executable = executable

        def name(self) -> str:
            return "FEASIBLE"

        def import_solver(self) -> None:
            pass

        def cite(self, data: dict) -> str:
            return ""

        def supports_quad_obj(self) -> bool:
            return True

        def apply(self, problem: Any) -> tuple[dict, Any]:
            data, inv_data = super().apply(problem)
            data[s.BOOL_IDX] = [int(t[0]) for t in problem.x.boolean_idx]
            data[s.INT_IDX] = [int(t[0]) for t in problem.x.integer_idx]
            return data, inv_data

        def solve_via_data(self, data: dict, warm_start: bool, verbose: bool, solver_opts: dict, solver_cache: Any = None) -> FeasibleResult:
            # CVXPY's conic form: minimise 0.5 x'Px + c'x subject to b - A x in K, where
            # K is zero cones, then non-negative cones, then second-order cones.
            c = np.asarray(data[s.C], dtype=float)
            A = data[s.A].tocsr()
            b = np.asarray(data[s.B], dtype=float)
            dims = data[ConicSolver.DIMS]
            n = len(c)
            m = A.shape[0]
            n_soc = sum(int(k) for k in dims.soc)
            first_soc = int(dims.zero) + int(dims.nonneg)
            # a second-order cone row becomes an equality with a slack column: A x + t = b, t in SOC
            width = n + n_soc
            rows: list[list[float]] = []
            row_lb: list[float] = []
            row_ub: list[float] = []
            for i in range(m):
                row = [0.0] * width
                for p in range(A.indptr[i], A.indptr[i + 1]):
                    row[A.indices[p]] = float(A.data[p])
                if i >= first_soc:
                    row[n + i - first_soc] = 1.0
                rows.append(row)
                row_lb.append(-math.inf if dims.zero <= i < first_soc else float(b[i]))
                row_ub.append(float(b[i]))
            var_lb = [-math.inf] * width
            var_ub = [math.inf] * width
            for bounds, out in ((data.get(s.LOWER_BOUNDS), var_lb), (data.get(s.UPPER_BOUNDS), var_ub)):
                if bounds is not None:
                    out[:n] = [float(v) for v in bounds]
            soc: list[tuple[list[tuple[int, float]], int]] = []
            t = n
            for k in dims.soc:
                k = int(k)
                soc.append(([(t + r, 1.0) for r in range(1, k)], t))
                t += k
            for j in data.get(s.BOOL_IDX, []):
                var_lb[j], var_ub[j] = 0.0, 1.0
            ints = [int(j) for j in data.get(s.BOOL_IDX, [])] + [int(j) for j in data.get(s.INT_IDX, [])]
            P: list[tuple[int, int, float]] = []
            if s.P in data:
                Pu = data[s.P].tocoo()
                P = [(int(r), int(q), float(v)) for r, q, v in zip(Pu.row, Pu.col, Pu.data) if r <= q and v != 0.0]
            mp = MatrixProblem(
                c=list(c) + [0.0] * n_soc, var_lb=var_lb, var_ub=var_ub, A=rows,
                row_lb=row_lb, row_ub=row_ub, P=P, soc_constrs=soc, integers=ints,
            )
            res = solve_matrix(mp, executable=self.executable, **solver_opts)
            if res.values is not None:
                res.values = res.values[:n]
            return res

        def invert(self, solution: FeasibleResult, inverse_data: Any) -> Any:
            status = self.STATUS_MAP.get(solution.status, s.SOLVER_ERROR)
            attr = {s.SOLVE_TIME: solution.solve_time}
            if status in s.SOLUTION_PRESENT and solution.values is not None and solution.objective is not None:
                x = np.asarray(solution.values, dtype=float)
                return Solution(status, solution.objective + inverse_data[s.OFFSET], {inverse_data[self.VAR_ID]: x}, {}, attr)
            return failure_solution(status, attr)

    return FEASIBLE


def solve_cvxpy(
    problem: Any,
    *,
    executable: str | None = None,
    time_limit: float | None = None,
    mip_gap: float | None = None,
    threads: int | None = None,
    method: str | None = None,
) -> float | None:
    """Solve a `cvxpy.Problem` with `feasible`; CVXPY fills in `problem.status`,
    `problem.value` and the variables' values. Returns `problem.value`."""
    opts = {k: v for k, v in dict(time_limit=time_limit, mip_gap=mip_gap, threads=threads, method=method).items() if v is not None}
    return problem.solve(solver=_cvxpy_solver_class()(executable), **opts)
