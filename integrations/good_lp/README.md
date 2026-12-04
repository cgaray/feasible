# feasible for `good_lp`

`feasible-good-lp` provides an in-process, pure-Rust (`#![forbid(unsafe_code)]`, zero C/FFI, zero temp files) backend for [`good_lp`](https://docs.rs/good_lp):

```rust
use feasible_good_lp::feasible_solver;
use good_lp::{Solution, SolverModel, constraint, variable, variables};

variables! {
    vars:
        0 <= x <= 10;
        0 <= y <= 10 (integer);
}

let solution = vars
    .maximise(3 * x + 2 * y)
    .using(feasible_solver)
    .with(constraint!(2 * x + y <= 10))
    .with(constraint!(x + 2 * y <= 8))
    .solve()
    .unwrap();
```

Supports continuous LPs, general integer & binary MIPs, `WithMipGap`, `WithTimeLimit`, `WithInitialSolution`, and selecting `Method::Pdlp` / `Method::Barrier` / `Method::Primal` via `LpSolver(FeasibleSolver::new().with_method(...))`.
