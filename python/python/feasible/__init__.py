"""Python bindings for `feasible`, a fast pure-Rust LP, QP, MIP, and MIQP solver."""

from __future__ import annotations

import math
import numbers
from typing import Any, Iterable, Optional, Sequence, Tuple, Union

from ._core import (
    Basis,
    ExactResult,
    Iis,
    Sensitivity,
    SolveResult,
    ViprSummary,
    _Model,
    verify_vipr_path,
    verify_vipr_text,
)

__all__ = [
    "Basis",
    "Constr",
    "ExactResult",
    "Iis",
    "LinExpr",
    "Model",
    "Sensitivity",
    "SolveResult",
    "Var",
    "ViprSummary",
    "quicksum",
    "solve_lp",
    "verify_vipr",
]

INF = math.inf
Number = Union[int, float, numbers.Real]
_SCALAR_TYPES = (int, float, numbers.Real)


class Var:
    """Handle to a decision variable in a :class:`Model`."""

    __slots__ = ("index", "name")

    def __init__(self, index: int, name: Optional[str] = None) -> None:
        self.index = index
        self.name = name

    def __pos__(self) -> LinExpr:
        return LinExpr([(self.index, 1.0)])

    def __neg__(self) -> LinExpr:
        return LinExpr([(self.index, -1.0)])

    def __mul__(self, coef: Number) -> LinExpr:
        return LinExpr([(self.index, float(coef))])

    def __rmul__(self, coef: Number) -> LinExpr:
        return LinExpr([(self.index, float(coef))])

    def __truediv__(self, denom: Number) -> LinExpr:
        return LinExpr([(self.index, 1.0 / float(denom))])

    def __add__(self, other: Union[Var, LinExpr, Number]) -> LinExpr:
        return LinExpr([(self.index, 1.0)]) + other

    def __radd__(self, other: Number) -> LinExpr:
        return LinExpr([(self.index, 1.0)], float(other))

    def __sub__(self, other: Union[Var, LinExpr, Number]) -> LinExpr:
        return LinExpr([(self.index, 1.0)]) - other

    def __rsub__(self, other: Number) -> LinExpr:
        return LinExpr([(self.index, -1.0)], float(other))

    def __le__(self, rhs: Union[Var, LinExpr, Number]) -> _ConstrSpec:
        return (self - rhs) <= 0.0

    def __ge__(self, rhs: Union[Var, LinExpr, Number]) -> _ConstrSpec:
        return (self - rhs) >= 0.0

    def __eq__(self, rhs: Any) -> Any:
        if isinstance(rhs, (*_SCALAR_TYPES, Var, LinExpr)):
            return (self - rhs) == 0.0
        return NotImplemented

    def __hash__(self) -> int:
        return object.__hash__(self)

    def __repr__(self) -> str:
        if self.name:
            return f"Var({self.index}, {self.name!r})"
        return f"Var({self.index})"


class Constr:
    """Handle to a constraint (row) in a :class:`Model`."""

    __slots__ = ("index", "name")

    def __init__(self, index: int, name: Optional[str] = None) -> None:
        self.index = index
        self.name = name

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, Constr):
            return self.index == other.index
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.index)

    def __repr__(self) -> str:
        if self.name:
            return f"Constr({self.index}, {self.name!r})"
        return f"Constr({self.index})"


class _ConstrSpec:
    """Internal linear constraint specification `lb <= terms <= ub`."""

    __slots__ = ("terms", "lb", "ub")

    def __init__(self, terms: list[tuple[int, float]], lb: float, ub: float) -> None:
        self.terms = terms
        self.lb = lb
        self.ub = ub

    def __bool__(self) -> bool:
        raise TypeError(
            "Constraint expressions cannot be evaluated as booleans. "
            "Pass constraints directly to model.add_constr(...); for ranged bounds use "
            "model.add_constr(expr, lb=..., ub=...) instead of chained comparisons."
        )


class LinExpr:
    """A linear expression `sum(a_k * x_k) + constant`."""

    __slots__ = ("terms", "constant")

    def __init__(
        self,
        terms: Optional[Iterable[tuple[int, float]]] = None,
        constant: float = 0.0,
    ) -> None:
        self.terms: list[tuple[int, float]] = list(terms) if terms is not None else []
        self.constant: float = float(constant)

    def __pos__(self) -> LinExpr:
        return LinExpr(self.terms, self.constant)

    def __neg__(self) -> LinExpr:
        return LinExpr([(j, -a) for j, a in self.terms], -self.constant)

    def __mul__(self, coef: Number) -> LinExpr:
        c = float(coef)
        return LinExpr([(j, a * c) for j, a in self.terms], self.constant * c)

    def __rmul__(self, coef: Number) -> LinExpr:
        return self.__mul__(coef)

    def __truediv__(self, denom: Number) -> LinExpr:
        return self.__mul__(1.0 / float(denom))

    def __add__(self, other: Union[Var, LinExpr, Number]) -> LinExpr:
        if isinstance(other, Var):
            return LinExpr(self.terms + [(other.index, 1.0)], self.constant)
        if isinstance(other, LinExpr):
            return LinExpr(self.terms + other.terms, self.constant + other.constant)
        if isinstance(other, _SCALAR_TYPES):
            return LinExpr(self.terms, self.constant + float(other))
        return NotImplemented

    def __radd__(self, other: Number) -> LinExpr:
        if isinstance(other, _SCALAR_TYPES):
            return LinExpr(self.terms, self.constant + float(other))
        return NotImplemented

    def __sub__(self, other: Union[Var, LinExpr, Number]) -> LinExpr:
        if isinstance(other, Var):
            return LinExpr(self.terms + [(other.index, -1.0)], self.constant)
        if isinstance(other, LinExpr):
            return LinExpr(
                self.terms + [(j, -a) for j, a in other.terms],
                self.constant - other.constant,
            )
        if isinstance(other, _SCALAR_TYPES):
            return LinExpr(self.terms, self.constant - float(other))
        return NotImplemented

    def __rsub__(self, other: Number) -> LinExpr:
        if isinstance(other, _SCALAR_TYPES):
            return LinExpr([(j, -a) for j, a in self.terms], float(other) - self.constant)
        return NotImplemented

    def __le__(self, rhs: Union[Var, LinExpr, Number]) -> _ConstrSpec:
        diff = self - rhs
        ub = -diff.constant
        if math.isnan(ub) or ub == -INF:
            raise ValueError(f"invalid constraint upper bound: {ub}")
        return _ConstrSpec(diff.terms, -INF, ub)

    def __ge__(self, rhs: Union[Var, LinExpr, Number]) -> _ConstrSpec:
        diff = self - rhs
        lb = -diff.constant
        if math.isnan(lb) or lb == INF:
            raise ValueError(f"invalid constraint lower bound: {lb}")
        return _ConstrSpec(diff.terms, lb, INF)

    def __eq__(self, rhs: Any) -> Any:
        if isinstance(rhs, (*_SCALAR_TYPES, Var, LinExpr)):
            diff = self - rhs
            val = -diff.constant
            if not math.isfinite(val):
                raise ValueError(f"equality constraint right-hand side must be finite, got {val}")
            return _ConstrSpec(diff.terms, val, val)
        return NotImplemented


def _to_float_list(seq: Any, default_len: int, default_val: float) -> list[float]:
    if seq is None:
        return [default_val] * default_len
    if hasattr(seq, "tolist"):
        return [float(v) for v in seq.tolist()]
    return [float(v) for v in seq]


class Model:
    """Linear, quadratic, and mixed-integer optimization model."""

    def __init__(self, sense: str = "minimize", *, _raw: Optional[_Model] = None) -> None:
        self._m: _Model = _raw if _raw is not None else _Model(sense)

    # ----- constructors & I/O -------------------------------------------------------

    @classmethod
    def from_csc(
        cls,
        sense: str,
        c: Sequence[float],
        lb: Sequence[float],
        ub: Sequence[float],
        col_start: Sequence[int],
        row_idx: Sequence[int],
        vals: Sequence[float],
        row_lb: Sequence[float],
        row_ub: Sequence[float],
        integer: Optional[Sequence[bool]] = None,
    ) -> Model:
        """Build a model directly from a compressed-sparse-column (CSC) matrix."""
        c_list = [float(v) for v in (c.tolist() if hasattr(c, "tolist") else c)]
        n = len(c_list)
        lb_list = _to_float_list(lb, n, 0.0)
        ub_list = _to_float_list(ub, n, INF)
        cs_list = [int(v) for v in (col_start.tolist() if hasattr(col_start, "tolist") else col_start)]
        ri_list = [int(v) for v in (row_idx.tolist() if hasattr(row_idx, "tolist") else row_idx)]
        vl_list = [float(v) for v in (vals.tolist() if hasattr(vals, "tolist") else vals)]
        rl_list = [float(v) for v in (row_lb.tolist() if hasattr(row_lb, "tolist") else row_lb)]
        ru_list = [float(v) for v in (row_ub.tolist() if hasattr(row_ub, "tolist") else row_ub)]
        int_list = (
            [bool(v) for v in (integer.tolist() if hasattr(integer, "tolist") else integer)]
            if integer is not None
            else None
        )
        raw = _Model.from_csc(
            sense, c_list, lb_list, ub_list, cs_list, ri_list, vl_list, rl_list, ru_list, int_list
        )
        return cls(_raw=raw)

    @classmethod
    def from_scipy(
        cls,
        sense: str,
        c: Sequence[float],
        A: Any,
        row_lb: Sequence[float],
        row_ub: Sequence[float],
        lb: Optional[Sequence[float]] = None,
        ub: Optional[Sequence[float]] = None,
        integer: Optional[Sequence[bool]] = None,
        Q: Any = None,
    ) -> Model:
        """Build a model from a SciPy sparse matrix (`csc`, `csr`, `coo`, etc.) or dense array.

        Optional `Q` supplies the symmetric Hessian of `0.5 * x^T Q x` (upper
        triangle is read; entries with `i <= j` are added).
        """
        c_list = [float(v) for v in (c.tolist() if hasattr(c, "tolist") else c)]
        n = len(c_list)
        lb_list = _to_float_list(lb, n, 0.0)
        ub_list = _to_float_list(ub, n, INF)
        if hasattr(A, "tocsc"):
            csc = A.tocsc()
            rl_len = len(row_lb.tolist() if hasattr(row_lb, "tolist") else row_lb)
            if csc.shape != (rl_len, n):
                raise ValueError(f"matrix shape {csc.shape} does not match ({rl_len}, {n})")
            model = cls.from_csc(
                sense,
                c_list,
                lb_list,
                ub_list,
                csc.indptr,
                csc.indices,
                csc.data,
                row_lb,
                row_ub,
                integer=integer,
            )
        else:
            model = cls.from_dense(sense, c_list, A, row_lb, row_ub, lb=lb_list, ub=ub_list, integer=integer)
        if Q is not None:
            model._add_hessian_matrix(Q)
        return model

    @classmethod
    def from_dense(
        cls,
        sense: str,
        c: Sequence[float],
        A: Sequence[Sequence[float]],
        row_lb: Sequence[float],
        row_ub: Sequence[float],
        lb: Optional[Sequence[float]] = None,
        ub: Optional[Sequence[float]] = None,
        integer: Optional[Sequence[bool]] = None,
    ) -> Model:
        """Build a model from a dense 2D list or NumPy array `A`."""
        c_list = [float(v) for v in (c.tolist() if hasattr(c, "tolist") else c)]
        n = len(c_list)
        lb_list = _to_float_list(lb, n, 0.0)
        ub_list = _to_float_list(ub, n, INF)
        rows = A.tolist() if hasattr(A, "tolist") else [list(r) for r in A]
        m = len(rows)
        rl_len = len(row_lb.tolist() if hasattr(row_lb, "tolist") else row_lb)
        if m != rl_len:
            raise ValueError(f"row count {m} does not match row_lb length {rl_len}")
        for i, row in enumerate(rows):
            if len(row) != n:
                raise ValueError(f"row {i} has length {len(row)}, expected {n}")
        col_start = [0]
        row_idx: list[int] = []
        vals: list[float] = []
        for j in range(n):
            for i in range(m):
                v = float(rows[i][j])
                if v != 0.0:
                    row_idx.append(i)
                    vals.append(v)
            col_start.append(len(row_idx))
        return cls.from_csc(
            sense, c_list, lb_list, ub_list, col_start, row_idx, vals, row_lb, row_ub, integer=integer
        )

    @classmethod
    def from_lp(cls, text: str) -> Model:
        """Parse a model from CPLEX LP format text."""
        return cls(_raw=_Model.from_lp(text))

    @classmethod
    def from_mps(cls, text: str, *, fixed: bool = False) -> Model:
        """Parse a model from MPS format text (free-format by default)."""
        return cls(_raw=_Model.from_mps(text, fixed=fixed))

    @classmethod
    def read(cls, path: str) -> Model:
        """Read a model from an `.lp`, `.mps`, `.lp.gz`, or `.mps.gz` file."""
        return cls(_raw=_Model.read(str(path)))

    def to_lp(self) -> str:
        """Serialize the model to CPLEX LP format."""
        return self._m.to_lp()

    def to_mps(self, *, fixed: bool = False) -> str:
        """Serialize the model to MPS format."""
        return self._m.to_mps(fixed=fixed)

    # ----- variables & constraints --------------------------------------------------

    def add_var(
        self,
        *,
        lb: float = 0.0,
        ub: float = INF,
        obj: float = 0.0,
        integer: bool = False,
        name: Optional[str] = None,
    ) -> Var:
        idx = self._m.add_var(lb=lb, ub=ub, obj=obj, integer=integer, name=name)
        return Var(idx, name)

    def add_int_var(
        self,
        *,
        lb: float = 0.0,
        ub: float = INF,
        obj: float = 0.0,
        name: Optional[str] = None,
    ) -> Var:
        return self.add_var(lb=lb, ub=ub, obj=obj, integer=True, name=name)

    def add_bin_var(self, *, obj: float = 0.0, name: Optional[str] = None) -> Var:
        return self.add_var(lb=0.0, ub=1.0, obj=obj, integer=True, name=name)

    def add_constr(
        self,
        expr: Union[_ConstrSpec, LinExpr, Var],
        *,
        lb: Optional[float] = None,
        ub: Optional[float] = None,
        name: Optional[str] = None,
    ) -> Constr:
        if isinstance(expr, _ConstrSpec):
            if lb is not None or ub is not None:
                raise ValueError("cannot pass lb/ub together with a relational constraint (<=, >=, ==)")
            idx = self._m.add_constr(expr.terms, lb=expr.lb, ub=expr.ub, name=name)
            return Constr(idx, name)
        if isinstance(expr, Var):
            expr = LinExpr([(expr.index, 1.0)])
        if not isinstance(expr, LinExpr):
            raise TypeError(f"expected LinExpr, Var, or constraint comparison, got {type(expr).__name__}")
        lo = -INF if lb is None else float(lb) - expr.constant
        hi = INF if ub is None else float(ub) - expr.constant
        idx = self._m.add_constr(expr.terms, lb=lo, ub=hi, name=name)
        return Constr(idx, name)

    def set_bounds(self, var: Union[Var, int], lb: float, ub: float) -> None:
        self._m.set_bounds(var.index if isinstance(var, Var) else int(var), lb, ub)

    def set_obj(self, var: Union[Var, int], coef: float) -> None:
        self._m.set_obj(var.index if isinstance(var, Var) else int(var), coef)

    def set_obj_offset(self, offset: float) -> None:
        self._m.set_obj_offset(offset)

    def add_quad_term(self, u: Union[Var, int], v: Union[Var, int], coef: float) -> None:
        """Add `coef * u * v` to the quadratic objective."""
        iu = u.index if isinstance(u, Var) else int(u)
        iv = v.index if isinstance(v, Var) else int(v)
        self._m.add_quad_term(iu, iv, float(coef))

    def add_hessian_entry(self, u: Union[Var, int], v: Union[Var, int], q: float) -> None:
        """Add `q` to the symmetric Hessian entry `Q[u, v] = Q[v, u]` of `0.5 * x^T Q x`."""
        iu = u.index if isinstance(u, Var) else int(u)
        iv = v.index if isinstance(v, Var) else int(v)
        self._m.add_hessian_entry(iu, iv, float(q))

    def clear_quadratic(self) -> None:
        """Remove all quadratic objective terms."""
        self._m.clear_quadratic()

    @property
    def has_quadratic(self) -> bool:
        return self._m.has_quadratic

    def _add_hessian_matrix(self, Q: Any) -> None:
        n = self.num_vars
        diag: dict[int, float] = {}
        upper: dict[tuple[int, int], float] = {}
        lower: dict[tuple[int, int], float] = {}
        if hasattr(Q, "tocoo"):
            coo = Q.tocoo()
            if coo.shape != (n, n):
                raise ValueError(f"Hessian Q shape {coo.shape} does not match ({n}, {n})")
            for i, j, v in zip(coo.row, coo.col, coo.data):
                ii, jj, fv = int(i), int(j), float(v)
                if not math.isfinite(fv):
                    raise ValueError("quadratic objective coefficient must be finite")
                if fv == 0.0:
                    continue
                if ii == jj:
                    diag[ii] = diag.get(ii, 0.0) + fv
                elif ii < jj:
                    upper[(ii, jj)] = upper.get((ii, jj), 0.0) + fv
                else:
                    lower[(jj, ii)] = lower.get((jj, ii), 0.0) + fv
        else:
            rows = Q.tolist() if hasattr(Q, "tolist") else [list(r) for r in Q]
            if len(rows) != n or any(len(r) != n for r in rows):
                raise ValueError(f"Hessian Q must have shape ({n}, {n})")
            for i, row in enumerate(rows):
                for j, v in enumerate(row):
                    fv = float(v)
                    if not math.isfinite(fv):
                        raise ValueError("quadratic objective coefficient must be finite")
                    if fv == 0.0:
                        continue
                    if i == j:
                        diag[i] = diag.get(i, 0.0) + fv
                    elif i < j:
                        upper[(i, j)] = upper.get((i, j), 0.0) + fv
                    else:
                        lower[(j, i)] = lower.get((j, i), 0.0) + fv
        for i, fv in diag.items():
            if fv != 0.0:
                self._m.add_hessian_entry(i, i, fv)
        if not lower:
            off = upper
        elif not upper:
            off = lower
        else:
            off = {}
            for key in set(upper) | set(lower):
                u_val = upper.get(key, 0.0)
                l_val = lower.get(key, 0.0)
                if abs(u_val - l_val) > 1e-9 * max(1.0, abs(u_val), abs(l_val)):
                    raise ValueError(f"Hessian Q is not symmetric at {key}: {u_val} != {l_val}")
                off[key] = 0.5 * (u_val + l_val)
        for (i, j), fv in off.items():
            if fv != 0.0:
                self._m.add_hessian_entry(i, j, fv)

    def set_constr_bounds(self, constr: Union[Constr, int], lb: float, ub: float) -> None:
        self._m.set_constr_bounds(constr.index if isinstance(constr, Constr) else int(constr), lb, ub)

    @property
    def num_vars(self) -> int:
        return self._m.num_vars

    @property
    def num_constrs(self) -> int:
        return self._m.num_constrs

    @property
    def num_nonzeros(self) -> int:
        return self._m.num_nonzeros

    @property
    def num_indicators(self) -> int:
        return self._m.num_indicators

    @property
    def num_sos(self) -> int:
        return self._m.num_sos

    @property
    def num_quad_constrs(self) -> int:
        return self._m.num_quad_constrs

    def add_indicator(
        self,
        bin_var: Union[Var, int],
        active_val: Union[bool, int],
        expr: Union[_ConstrSpec, LinExpr, Var],
        *,
        lb: Optional[float] = None,
        ub: Optional[float] = None,
    ) -> None:
        """Add a big-M-free indicator constraint `bin_var == active_val ==> expr`."""
        b_idx = bin_var.index if isinstance(bin_var, Var) else int(bin_var)
        active = bool(active_val)
        if isinstance(expr, _ConstrSpec):
            if lb is not None or ub is not None:
                raise ValueError("cannot pass lb/ub together with a relational constraint")
            self._m.add_indicator(b_idx, active, expr.terms, lb=expr.lb, ub=expr.ub)
            return
        if isinstance(expr, Var):
            expr = LinExpr([(expr.index, 1.0)])
        if not isinstance(expr, LinExpr):
            raise TypeError(f"expected LinExpr, Var, or constraint comparison, got {type(expr).__name__}")
        lo = -INF if lb is None else float(lb) - expr.constant
        hi = INF if ub is None else float(ub) - expr.constant
        self._m.add_indicator(b_idx, active, expr.terms, lb=lo, ub=hi)

    def _normalize_sos_members(
        self, members: Sequence[Union[Var, int, Tuple[Union[Var, int], float]]]
    ) -> list[tuple[int, float]]:
        out: list[tuple[int, float]] = []
        for idx, item in enumerate(members):
            if isinstance(item, tuple):
                v, w = item
                vi = v.index if isinstance(v, Var) else int(v)
                out.append((vi, float(w)))
            else:
                vi = item.index if isinstance(item, Var) else int(item)
                out.append((vi, float(idx + 1)))
        return out

    def add_sos1(self, members: Sequence[Union[Var, int, Tuple[Union[Var, int], float]]]) -> None:
        """Add an SOS1 constraint (at most one variable in `members` non-zero)."""
        self._m.add_sos1(self._normalize_sos_members(members))

    def add_sos2(self, members: Sequence[Union[Var, int, Tuple[Union[Var, int], float]]]) -> None:
        """Add an SOS2 constraint (at most two adjacent variables in `members` non-zero)."""
        self._m.add_sos2(self._normalize_sos_members(members))

    def add_quad_constr(
        self,
        quad_terms: Sequence[Tuple[Union[Var, int], Union[Var, int], float]],
        lin: Optional[Union[LinExpr, Var]] = None,
        *,
        ub: float = 0.0,
    ) -> None:
        """Add a convex quadratic constraint `sum(coef * u * v) + lin <= ub`."""
        qt = [
            (
                u.index if isinstance(u, Var) else int(u),
                v.index if isinstance(v, Var) else int(v),
                float(c),
            )
            for u, v, c in quad_terms
        ]
        if lin is None:
            lin_expr = LinExpr()
        elif isinstance(lin, Var):
            lin_expr = LinExpr([(lin.index, 1.0)])
        elif isinstance(lin, LinExpr):
            lin_expr = lin
        else:
            raise TypeError(f"expected LinExpr, Var, or None for lin, got {type(lin).__name__}")
        self._m.add_quad_constr(qt, lin_expr.terms, float(ub) - lin_expr.constant)

    def add_soc_constr(
        self,
        terms: Sequence[Union[Var, int, Tuple[Union[Var, int], float]]],
        rhs: Union[Var, int],
    ) -> None:
        """Add a second-order cone constraint `||terms||_2 <= rhs` (`rhs >= 0`)."""
        norm_terms: list[tuple[int, float]] = []
        for item in terms:
            if isinstance(item, tuple):
                v, a = item
                vi = v.index if isinstance(v, Var) else int(v)
                norm_terms.append((vi, float(a)))
            else:
                vi = item.index if isinstance(item, Var) else int(item)
                norm_terms.append((vi, 1.0))
        rhs_idx = rhs.index if isinstance(rhs, Var) else int(rhs)
        self._m.add_soc_constr(norm_terms, rhs_idx)

    # ----- solving & diagnostics ----------------------------------------------------

    def solve(self, **options: Any) -> SolveResult:
        """Solve the model (releases the Python GIL during Rust execution)."""
        return self._m.solve(**options)

    def solve_exact(
        self,
        *,
        time_limit: Optional[float] = None,
        iteration_limit: Optional[int] = None,
        threads: Optional[int] = None,
    ) -> ExactResult:
        """Solve an LP or MIP in exact rational arithmetic."""
        return self._m.solve_exact(time_limit=time_limit, iteration_limit=iteration_limit, threads=threads)

    def sensitivity(self, result: SolveResult) -> Sensitivity:
        """Compute LP objective coefficient and constraint RHS basis stability ranges."""
        return self._m.sensitivity(result)

    def write_certificate(
        self,
        path: Optional[str] = None,
        *,
        time_limit: Optional[float] = None,
        threads: Optional[int] = None,
    ) -> Tuple[SolveResult, Optional[str]]:
        """Solve and emit a VIPR 1.0 proof certificate (to `path`, or returned as text when `path=None`)."""
        return self._m.write_certificate(path, time_limit=time_limit, threads=threads)

    def compute_iis(
        self,
        *,
        time_limit: Optional[float] = None,
        threads: Optional[int] = None,
    ) -> Optional[Iis]:
        """Compute an irreducible infeasible subsystem (returns `None` if feasible)."""
        return self._m.compute_iis(time_limit=time_limit, threads=threads)


def verify_vipr(vipr: Optional[str] = None, *, path: Optional[str] = None) -> ViprSummary:
    """Verify a VIPR 1.0 proof certificate in exact rational arithmetic (from inline text or `path`)."""
    if (vipr is None) == (path is None):
        raise ValueError("provide exactly one of `vipr` (certificate text) or `path`")
    if path is not None:
        return verify_vipr_path(str(path))
    assert vipr is not None
    return verify_vipr_text(vipr)


def quicksum(items: Iterable[Union[Var, LinExpr, Number]]) -> LinExpr:
    """Build a :class:`LinExpr` in O(n) time without quadratic intermediate copies."""
    terms: list[tuple[int, float]] = []
    constant = 0.0
    for item in items:
        if isinstance(item, Var):
            terms.append((item.index, 1.0))
        elif isinstance(item, LinExpr):
            terms.extend(item.terms)
            constant += item.constant
        elif isinstance(item, _SCALAR_TYPES):
            constant += float(item)
        else:
            raise TypeError(f"unsupported term in quicksum: {type(item).__name__}")
    return LinExpr(terms, constant)


def solve_lp(
    c: Sequence[float],
    A_ub: Any = None,
    b_ub: Optional[Sequence[float]] = None,
    A_eq: Any = None,
    b_eq: Optional[Sequence[float]] = None,
    bounds: Optional[Union[Tuple[Optional[float], Optional[float]], Sequence[Tuple[Optional[float], Optional[float]]]]] = None,
    *,
    sense: str = "minimize",
    integrality: Optional[Sequence[bool]] = None,
    **options: Any,
) -> SolveResult:
    """One-call LP/MIP solver with a `scipy.optimize.linprog`-like signature."""
    c_list = [float(v) for v in (c.tolist() if hasattr(c, "tolist") else c)]
    n = len(c_list)
    if bounds is None:
        lb = [0.0] * n
        ub = [INF] * n
    elif len(bounds) == 2 and not isinstance(bounds[0], Iterable):
        lo, hi = bounds
        if isinstance(lo, Iterable) or isinstance(hi, Iterable):
            raise ValueError("expected a single bound pair or one pair per variable")
        lb = [-INF if lo is None else float(lo)] * n
        ub = [INF if hi is None else float(hi)] * n
    else:
        lb, ub = [], []
        for pair in bounds:
            if not isinstance(pair, Iterable):
                raise ValueError("expected a bound pair per variable")
            lo, hi = pair
            lb.append(-INF if lo is None else float(lo))
            ub.append(INF if hi is None else float(hi))

    col_entries: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    row_lb: list[float] = []
    row_ub: list[float] = []

    def _append_block(A: Any, rhs: Sequence[float], is_eq: bool) -> None:
        rhs_list = [float(v) for v in (rhs.tolist() if hasattr(rhs, "tolist") else rhs)]
        base = len(row_lb)
        if hasattr(A, "tocsc"):
            csc = A.tocsc()
            if csc.shape != (len(rhs_list), n):
                raise ValueError(f"matrix shape {csc.shape} does not match ({len(rhs_list)}, {n})")
            for j in range(n):
                for p in range(csc.indptr[j], csc.indptr[j + 1]):
                    v = float(csc.data[p])
                    if v != 0.0:
                        col_entries[j].append((base + int(csc.indices[p]), v))
        else:
            rows = A.tolist() if hasattr(A, "tolist") else [list(r) for r in A]
            if len(rows) != len(rhs_list):
                raise ValueError(f"row count {len(rows)} does not match rhs length {len(rhs_list)}")
            for i, row in enumerate(rows):
                if len(row) != n:
                    raise ValueError(f"row {i} has length {len(row)}, expected {n}")
                for j, val in enumerate(row):
                    v = float(val)
                    if v != 0.0:
                        col_entries[j].append((base + i, v))
        for b in rhs_list:
            row_lb.append(b if is_eq else -INF)
            row_ub.append(b)

    if A_ub is not None:
        if b_ub is None:
            raise ValueError("b_ub is required when A_ub is provided")
        _append_block(A_ub, b_ub, is_eq=False)
    if A_eq is not None:
        if b_eq is None:
            raise ValueError("b_eq is required when A_eq is provided")
        _append_block(A_eq, b_eq, is_eq=True)

    col_start = [0]
    row_idx: list[int] = []
    vals: list[float] = []
    for entries in col_entries:
        for i, v in entries:
            row_idx.append(i)
            vals.append(v)
        col_start.append(len(row_idx))

    model = Model.from_csc(sense, c_list, lb, ub, col_start, row_idx, vals, row_lb, row_ub, integer=integrality)
    return model.solve(**options)
