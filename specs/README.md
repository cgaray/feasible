# Formal Concurrency & State-Machine Specifications (TLA+)

TLA+ models of `feasible`'s concurrent and iterative-refinement protocols, checked with [`everystate`](https://github.com/mattzcarey/everystate) (or TLC).

## Specifications

- **`ParallelBnB.tla`** (`ParallelBnB.cfg`): Models the parallel branch-and-bound worker coordination protocol (`src/mip/mod.rs`, `src/mip/search.rs`, `src/mip/learn.rs`) — shared node pool, `active` worker tracking, incumbent updates, plunging vs. pool returns, time/node limits, root/periodic restarts, and early error aborts.
  - **Safety**: `TypeOK`, `ActiveMatchesWorkers`, `NoPrematureDone`, `NoLostOptimum`, `ValidDualBoundOnStop`, `ExactOptimumOnDone`, and deadlock freedom.
  - **Liveness**: `EventuallyTerminates` under per-worker weak fairness.
- **`ConcurrentLP.tla`** (`ConcurrentLP.cfg`): Models the concurrent LP race protocol (`solve_concurrent` in `src/solve.rs`) — parallel LP variants racing over an `mpsc` channel with a shared `AtomicBool` interrupt flag, `IterLimit` fallback, and sequential retry on mutual `Err`.
  - **Safety**: `TypeOK`, `AlwaysHasResult`, `NeverDropsConclusiveWinner`, `NeverDropsOkForErr`, `FlagImpliesWinner`, `AllErrTriggersSeqRetry`, and deadlock freedom.
  - **Liveness**: `EventuallyDone`.
- **`LazyOaBnB.tla`** (`LazyOaBnB.cfg`): Models single-tree Quesada–Grossmann MIQP outer approximation (`src/qp/miqp.rs`, `src/mip/search.rs`) — epigraph master LP under-estimators, integer `LazyCutCallback` (`polished` true-QP incumbents, `leaf_resolved`, violated cut separation), and `pruned_bound` tracking.
  - **Safety**: `TypeOK`, `IncumbentIsTrueQpFeasible`, `ValidDualBound`, `ExactOptimumOnZeroGap`.
  - **Liveness**: `EventuallyDone`.
- **`ExactRefine.tla`** (`ExactRefine.cfg`): Models iterative LP refinement and exact `BigRational` certification (`Refiner::run` in `src/exact/mod.rs`) — `Hint::{Auto, Primal, Dual}` transitions, `known_feas_basis` preservation across Phase-I and ray subproblems, and stop limits.
  - **Safety**: `TypeOK`, `SoundnessInvariant`, `FeasBasisMonotonic`, `ConsistentFeasibility`.
  - **Liveness**: `EventuallyDecidesOrStops`.
- **`ParallelBnBTrace.tla`** (`ParallelBnBTrace.cfg`), **`ConcurrentLPTrace.tla`** (`ConcurrentLPTrace.cfg`), & **`ExactRefineTrace.tla`** (`ExactRefineTrace.cfg`): Abstracted protocol specs for `everystate conform` trace conformance checking of real `feasible` executions.

## Running

```sh
cargo install everystate
everystate -workers auto specs/ParallelBnB.tla
everystate -workers auto specs/ConcurrentLP.tla
everystate -workers auto specs/LazyOaBnB.tla
everystate -workers auto specs/ExactRefine.tla
everystate -workers auto specs/ExactRefineTrace.tla
cargo test --release --lib mip::tla_tests::parallel_bnb_trace_conforms_to_tla_spec
cargo test --release --lib solve::tests::concurrent_lp_trace_conforms_to_tla_spec
cargo test --release --features exact --lib exact::tla_tests::exact_refine_trace_conforms_to_tla_spec
```
