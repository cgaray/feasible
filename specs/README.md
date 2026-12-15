# Formal Concurrency & State-Machine Specifications (TLA+)

TLA+ models of `feasible`'s concurrent and iterative-refinement protocols, checked with [`everystate`](https://github.com/mattzcarey/everystate) (or TLC).

## Specifications

- **`ParallelBnB.tla`** (`ParallelBnB.cfg`): Parallel branch-and-bound worker coordination (`src/mip/mod.rs`, `src/mip/search.rs`, `src/mip/learn.rs`): shared node pool, `active` worker tracking, incumbent updates, plunging vs. pool returns, time/node limits, root/periodic restarts, and early error aborts.
  - **Safety**: `TypeOK`, `ActiveMatchesWorkers`, `NoPrematureDone`, `NoLostOptimum`, `ValidDualBoundOnStop`, `ExactOptimumOnDone`, and deadlock freedom.
  - **Liveness**: `EventuallyTerminates` under per-worker weak fairness.
- **`ConcurrentLP.tla`** (`ConcurrentLP.cfg`): Concurrent LP race (`solve_concurrent` in `src/solve.rs`): parallel LP variants racing over an `mpsc` channel with a shared `AtomicBool` interrupt flag, `IterLimit` fallback, and sequential retry on mutual `Err`.
  - **Safety**: `TypeOK`, `AlwaysHasResult`, `NeverDropsConclusiveWinner`, `NeverDropsOkForErr`, `FlagImpliesWinner`, `AllErrTriggersSeqRetry`, and deadlock freedom.
  - **Liveness**: `EventuallyDone`.
- **`LazyOaBnB.tla`** (`LazyOaBnB.cfg`): Single-tree Quesada–Grossmann MIQP outer approximation (`src/qp/miqp.rs`, `src/mip/search.rs`): epigraph master LP under-estimators, integer `LazyCutCallback` (`polished` true-QP incumbents, `leaf_resolved`, violated cut separation), and `pruned_bound` tracking.
  - **Safety**: `TypeOK`, `IncumbentIsTrueQpFeasible`, `ValidDualBound`, `ExactOptimumOnZeroGap`.
  - **Liveness**: `EventuallyDone`.
- **`ExactRefine.tla`** (`ExactRefine.cfg`): Iterative LP refinement and exact `BigRational` certification (`Refiner::run` in `src/exact/mod.rs`): `Hint::{Auto, Primal, Dual}` transitions, `known_feas_basis` preservation across Phase-I and ray subproblems, and stop limits.
  - **Safety**: `TypeOK`, `SoundnessInvariant`, `FeasBasisMonotonic`, `ConsistentFeasibility`.
  - **Liveness**: `EventuallyDecidesOrStops`.
- **`ParallelBnBTrace.tla`** (`ParallelBnBTrace.cfg`), **`ConcurrentLPTrace.tla`** (`ConcurrentLPTrace.cfg`), & **`ExactRefineTrace.tla`** (`ExactRefineTrace.cfg`): Abstracted protocol specs for `everystate conform` trace conformance checking of real `feasible` executions.

## Lazy outer approximation traces

`LazyOaBnBTrace.tla` checks the zero-gap, single-worker fixture in
`src/qp/miqp/trace.rs`. Its three integer assignments cost 6, 3 and 5.
Root rounding finds the optimum before the master proves it. The test
interrupts a second run at master entry to distinguish these outcomes.

```mermaid
stateDiagram-v2
    [*] --> Search
    Search --> Search : Separate cuts and evaluate candidates
    Search --> Cutoff : No improving assignment and bound closed
    Search --> Interrupted : Stop with gap open
    Cutoff --> Optimal : Publish 3
    Interrupted --> Stopped : Return incumbent 3
```

`target/verification/lazy-oa/` holds each trace and its checker result.
Candidate parameters are the assignment, polished cost, underestimated
epigraph flag, cut flag and resolved-leaf flag. Fractional parameters are
the polished, resolved and cut flags. Bounds within 1e-6 of 3 count as closed.
The test checks cuts against all three completions. It also requires rejection
at the altered observation for a missing cut, wrong cost and false optimum.
The abstract `LazyOaBnB.tla` separately explores branching and pruning.

## Running

```sh
cargo install everystate
everystate -workers auto specs/ParallelBnB.tla
everystate -workers auto specs/ConcurrentLP.tla
everystate -workers auto specs/LazyOaBnB.tla
everystate -workers auto specs/LazyOaBnBTrace.tla
everystate -workers auto specs/ExactRefine.tla
everystate -workers auto specs/ExactRefineTrace.tla
FEASIBLE_REQUIRE_EVERYSTATE=1 cargo test --release --lib lazy_oa_trace_conforms_to_tla_spec
cargo test --release --lib mip::tla_tests::parallel_bnb_trace_conforms_to_tla_spec
cargo test --release --lib solve::tests::concurrent_lp_trace_conforms_to_tla_spec
cargo test --release --features exact --lib exact::tla_tests::exact_refine_trace_conforms_to_tla_spec
```
