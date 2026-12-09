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
| `presolve_warm_start` | `false` | Presolve even when a warm basis is given, see below. |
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
| `Auto` | Dual simplex; primal simplex from a warm start basis that is primal feasible and only dual infeasible | Almost everything; the default. |
| `Primal` | Primal simplex from a feasible basis, which the dual simplex finds first if the start is not one (and which takes over if no feasible point is found and none can be proven absent) | Models the dual simplex struggles with. After a change of the objective alone, `Auto` already does this from a warm start. |
| `Barrier` | Interior point (Mehrotra predictor-corrector), then crossover | Very large, sparse LPs where the simplex needs many iterations. |
| `Pdlp` | First-order primal-dual method (restarted PDHG), then crossover | Huge LPs where the barrier's factorization is too large to store. |

All methods end with an optimal basis, so duals, reduced costs and warm starts work the same whichever you choose. With `concurrent` on (the default) and more than one core, large LPs run the simplex and the barrier in parallel and take the first to finish, which is usually the best choice; setting a `method` other than `Auto` and turning `concurrent` off forces one algorithm.

## Warm starts

After a solve, `sol.basis()` describes the optimal vertex. Passing it back in `Options::warm_start` lets the next solve start there, so a small change (a bound, a right-hand side, an objective coefficient) usually takes a handful of pivots instead of a full solve:

The basis has to fit the model it is given to: one status for each constraint and each variable. A solve given a basis of any other size returns `Error::InvalidModel` instead of quietly starting cold, since a basis that has stopped fitting (a row added after it was taken, a model read back from a file in another order) would otherwise show only as slower solves.

```rust,noplayground
{{#include ../../../examples/sensitivity.rs:warm}}
```

Presolve is skipped when warm starting, since the basis refers to the original model.

On a model the reductions cut down sharply, that is a trade worth reversing with
`presolve_warm_start`: the reduced model can be cheap enough to solve from scratch that it
beats solving the whole one from a good basis. The flux balance program of a genome scale
metabolic network is the clearest case. On a published *E. coli* model (`iJR904`, from the
BiGG database), presolve takes 762 rows and 1075 columns down to 163 and 391. Over repeated
solves of it, warm started from the first solve's basis with the objective held at its
optimum and one coefficient moved, the flag takes about 205 simplex iterations a solve,
against about 375 for presolve with no basis and about 535 for the basis with no presolve:

```rust,noplayground
let opts = Options::default().warm_start(basis).presolve_warm_start(true);
```

The flag pays off when presolve removes most of the rows and columns, which the `presolve:`
line of a solve with `verbose` on and no warm start shows.

The basis is projected onto the reduced model, which keeps a near-optimal basis worth
starting from, but it is a starting point rather than the optimal basis it was: the
reductions substitute columns out and merge rows, so no projection could be. A re-solve of
an unchanged model therefore costs a few pivots rather than none, which is why this is off by
default.

## Solving one model many times

A warm start carries a basis from one solve to the next, and nothing else: each `solve` still
builds and scales the program and factorizes the basis again. When one matrix is solved
hundreds or thousands of times with a small change in between, a `Solver` keeps all of that
alive. `Model::solver` makes one, the objective and the bounds of variables can be changed on
it, and each `resolve` continues from the basis and the factorization of the last:

```rust,noplayground
{{#include ../../../examples/resolve.rs:deletion}}
```

After a change of bounds the last basis is still dual feasible and the dual simplex repairs
it; after a change of the objective alone it is still primal feasible and the primal simplex
walks from it to the new optimum. Either way an unchanged program costs no iterations.

```rust,noplayground
{{#include ../../../examples/resolve.rs:variability}}
```

On the `iJR904` program above, removing each of the 1075 reactions in turn takes about half
the time per solve of a warm started `solve`, and a seventh of a cold one; the range of each
flux on the optimal face takes about a quarter of the warm started time.

What a `Solver` does not do:

- It never presolves, so that one solve's basis is the next one's. A program that presolve
  shrinks a great deal may still solve faster cold through `Model::solve`.
- It always uses the simplex; `method` and `concurrent` are not used. Tolerances, limits, the
  seed and the interrupt handle are, and limits count for each `resolve` on its own.
- It takes linear programs only, and the constraints and the sense are fixed when it is made.

Each `resolve` normally starts where the last one ended. When the solves are variations on
one reference point rather than a chain, `set_basis` starts the next one from a basis of your
choosing instead. If the simplex fails numerically on a solve, that solve is done again from
scratch as `Model::solve` would, and the solver carries on from its result.

## Limits and the result

When a limit stops the solver, the outcome is `Outcome::Stopped { limit, best }`: `limit` says which one (`Limit::Time`, `Limit::Iterations`, `Limit::Nodes`, `Limit::Interrupted`), and `best` holds the best solution found, if any. For a MIP, `best.stats().best_bound` tells you how far from optimal it might be.

## Watching and stopping a solve

`on_progress` registers a callback that receives a `Progress` snapshot whenever a MIP solve finds a better solution, after the root node, and about once a second in between: elapsed time, nodes processed and open, the best objective so far, the proven bound and the gap between them. It runs on solver threads, so keep it quick (log, update a progress bar, send to a channel).

An `Interrupt` stops a solve from anywhere: create one, pass it with `Options::interrupt`, and call `trigger()` from another thread, a Ctrl-C handler or the progress callback itself (say, once the gap is small enough for your purpose). The solve returns `Outcome::Stopped` with `Limit::Interrupted` and the best solution found.

```rust,noplayground
{{#include ../../../examples/progress.rs:progress}}
```

## Errors

`solve` returns `Err(Error::Numerical(..))` only when the solver cannot recover from numerical trouble after its fallbacks (re-solving without presolve, with another perturbation, with the barrier method). Badly scaled data (coefficients spanning many orders of magnitude) is the usual cause; rescaling units in the model helps.
