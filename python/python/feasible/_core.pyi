from typing import Optional, Protocol, Sequence, Union

class _HasIndex(Protocol):
    @property
    def index(self) -> int: ...

class Basis: ...

class Iis:
    minimal: bool
    constrs: list[int]
    lower_bounds: list[int]
    upper_bounds: list[int]

class SolveResult:
    status: str
    is_optimal: bool
    objective: Optional[float]
    values: Optional[list[float]]
    activities: Optional[list[float]]
    duals: Optional[list[float]]
    reduced_costs: Optional[list[float]]
    certified_bound: Optional[float]
    best_bound: Optional[float]
    iterations: Optional[int]
    nodes: Optional[int]
    solve_time: Optional[float]
    basis: Optional[Basis]

    def value(self, index: Union[int, _HasIndex]) -> float: ...
    def dual(self, index: Union[int, _HasIndex]) -> Optional[float]: ...
    def reduced_cost(self, index: Union[int, _HasIndex]) -> Optional[float]: ...

class _Model:
    num_vars: int
    num_constrs: int
    num_nonzeros: int
    has_quadratic: bool

    def __init__(self, sense: str = "minimize") -> None: ...
    @staticmethod
    def from_csc(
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
    ) -> _Model: ...
    @staticmethod
    def from_lp(text: str) -> _Model: ...
    @staticmethod
    def from_mps(text: str, fixed: bool = False) -> _Model: ...
    @staticmethod
    def read(path: str) -> _Model: ...
    def to_lp(self) -> str: ...
    def to_mps(self, fixed: bool = False) -> str: ...
    def add_var(
        self,
        lb: float = 0.0,
        ub: float = ...,
        obj: float = 0.0,
        integer: bool = False,
        name: Optional[str] = None,
    ) -> int: ...
    def add_constr(
        self,
        terms: Sequence[tuple[int, float]],
        lb: float = ...,
        ub: float = ...,
        name: Optional[str] = None,
    ) -> int: ...
    def set_bounds(self, var: int, lb: float, ub: float) -> None: ...
    def set_obj(self, var: int, coef: float) -> None: ...
    def set_obj_offset(self, offset: float) -> None: ...
    def add_quad_term(self, u: int, v: int, coef: float) -> None: ...
    def add_hessian_entry(self, u: int, v: int, q: float) -> None: ...
    def clear_quadratic(self) -> None: ...
    def set_constr_bounds(self, constr: int, lb: float, ub: float) -> None: ...
    def solve(
        self,
        *,
        time_limit: Optional[float] = None,
        iteration_limit: Optional[int] = None,
        node_limit: Optional[int] = None,
        mip_gap: Optional[float] = None,
        int_tol: Optional[float] = None,
        primal_tol: Optional[float] = None,
        dual_tol: Optional[float] = None,
        method: Optional[str] = None,
        presolve: Optional[bool] = None,
        cuts: Optional[bool] = None,
        threads: Optional[int] = None,
        concurrent: Optional[bool] = None,
        symmetry: Optional[bool] = None,
        relax_integrality: Optional[bool] = None,
        seed: Optional[int] = None,
        verbose: Optional[bool] = None,
        mip_start: Optional[Sequence[float]] = None,
        objective_cutoff: Optional[float] = None,
        warm_start: Optional[Basis] = None,
    ) -> SolveResult: ...
    def compute_iis(
        self,
        *,
        time_limit: Optional[float] = None,
        threads: Optional[int] = None,
    ) -> Optional[Iis]: ...
