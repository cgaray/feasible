# Solving and options

```rust,noplayground
let outcome = model.solve(&Options::default())?;
```

`solve` takes the model by reference, so the same model can be solved again with other options, or after changes.

## Options

Start from `Options::default()` and chain the settings you need:

```rust,noplayground
use std::time::Duration;
use feasible::{Method, Options};

let opts = Options::default()
    .time_limit(Duration::from_secs(60))
    .threads(8)
    .mip_gap(1e-4);
```

Each setting has a method of the same name; settings that are optional (`time_limit`, `warm_start`, ...) accept a value or an `Option`. The fields are public too, so `opts.threads` reads a setting and `opts.threads = 8` changes it.

| Field | Default | Meaning |
|---|---|---|
| `time_limit` | none | Stop after this long and return the best solution found. |
| `iteration_limit` | none | Stop after this many simplex iterations (in total, for a MIP). |
| `node_limit` | none | Stop the MIP search after this many nodes. |
| `mip_gap` | `1e-6` | Relative gap between solution and bound at which a MIP counts as optimal. |
| `threads` | `0` (all cores) | Threads in total, for the MIP tree search and within one LP solve; `1` runs fully serially. |
| `method` | `Auto` | LP algorithm, see below. |
| `concurrent` | `true` | On multi-core machines, race the simplex against the barrier method on large LPs and use the first result. |
| `presolve` | `true` | Simplify the model before solving (skipped when warm starting). |
| `cuts` | `true` | Generate cutting planes for MIPs. |
| `symmetry` | `true` | Detect and exploit symmetric MIP formulations. |
| `relax_integrality` | `false` | Ignore integrality and solve the LP relaxation. |
| `warm_start` | none | Start the simplex from a basis (see below). |
| `mip_start` | none | A known MIP solution to start from ([Integer variables](integer.md#starting-solutions)). |
| `objective_cutoff` | none | Only look for solutions better than this objective value. |
| `seed` | fixed | Seed of the simplex's random perturbations; another seed gives another, equally valid, solution path. |
| `branching`, `node_selection` | pseudocost, hybrid | MIP search rules; the defaults are the fastest in general. |
| `primal_tol`, `dual_tol`, `int_tol` | `1e-7`, `1e-7`, `1e-6` | Feasibility and integrality tolerances (set together with `tolerances(primal, dual, int)`). |
| `verbose` | `false` | Print the solver's internal log to stderr. |
| `interrupt` | none | An `Interrupt` handle that stops the solve (see below). |
| `progress` | none | A callback for progress reports, set with `on_progress` (see below). |

## LP methods

| `Method` | Algorithm | Best for |
|---|---|---|
| `Auto` | Dual simplex (primal when the start basis calls for it) | Almost everything; the default. |
| `Primal` | Primal simplex | Re-solving after the objective changes. |
| `Barrier` | Interior point (Mehrotra predictor-corrector), then crossover | Very large, sparse LPs where the simplex needs many iterations. |
| `Pdlp` | First-order primal-dual method (restarted PDHG), then crossover | Huge LPs where the barrier's factorization is too large to store. |

All methods end with an optimal basis, so duals, reduced costs and warm starts work the same whichever you choose. With `concurrent` on (the default) and more than one core, large LPs run the simplex and the barrier in parallel and take the first to finish, which is usually the best choice; setting a `method` other than `Auto` and turning `concurrent` off forces one algorithm.

## Warm starts

After a solve, `sol.basis()` describes the optimal vertex. Passing it back in `Options::warm_start` lets the next solve start there, so a small change (a bound, a right-hand side, an objective coefficient) usually takes a handful of pivots instead of a full solve:

```rust,noplayground
{{#include ../../../examples/sensitivity.rs:warm}}
```

Presolve is skipped when warm starting, since the basis refers to the original model.

## Limits and the result

When a limit stops the solver, the outcome is `Outcome::Stopped { limit, best }`: `limit` says which one (`Limit::Time`, `Limit::Iterations`, `Limit::Nodes`, `Limit::Interrupted`), and `best` holds the best solution found, if any. For a MIP, `best.stats().best_bound` tells you how far from optimal it might be.

## Watching and stopping a solve

`on_progress` registers a callback that receives a `Progress` snapshot whenever a MIP solve finds a better solution, after the root node, and about once a second in between: elapsed time, nodes processed and open, the best objective so far, the proven bound and the gap between them. It runs on solver threads, so keep it quick (log, update a progress bar, send to a channel).

An `Interrupt` stops a solve from anywhere: create one, pass it with `Options::interrupt`, and call `trigger()` from another thread, a Ctrl-C handler or the progress callback itself (say, once the gap is small enough for your purpose). The solve returns `Outcome::Stopped` with `Limit::Interrupted` and the best solution found.

```rust,noplayground
use std::time::Duration;
use feasible::{Interrupt, Options};

let stop = Interrupt::new();
let watcher = stop.clone();
let opts = Options::default().interrupt(&stop).on_progress(move |p| {
    eprintln!("{:>6.1}s {:>9} nodes  best {:?}  gap {:?}", p.elapsed.as_secs_f64(), p.nodes, p.incumbent, p.gap());
    // good enough: stop at a 1% gap, or after a minute
    if p.gap().is_some_and(|g| g < 0.01) || p.elapsed > Duration::from_secs(60) {
        watcher.trigger();
    }
});
```

## Errors

`solve` returns `Err(Error::Numerical(..))` only when the solver cannot recover from numerical trouble after its fallbacks (re-solving without presolve, with another perturbation, with the barrier method). Badly scaled data (coefficients spanning many orders of magnitude) is the usual cause; rescaling units in the model helps.
