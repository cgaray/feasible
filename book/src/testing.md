# Benchmarks and testing

Two separate questions are answered here. *Validation* asks whether feasible
gets the right answer on real models that people solve: the benchmarks compare
every result with a published optimum or verdict. *Verification* asks whether
the code does what its design says: the correctness tests check optimality
conditions, enumerate small models by brute force and check proofs
independently. Passing one does not show the other. What neither covers is
listed in [Scope and limitations](limitations.md).

## Validation: benchmarks

`bench/` contains a reproducible harness (`python3 -I bench/fetch.py`, then
`python3 -I bench/run.py --set lp|lp-large|lp-infeasible|qp|qp-large|mip`) for
Netlib LPs, Kennington/MIPLIB LP relaxations, Netlib's infeasible LPs,
Maros–Mészáros convex QPs, and MIPLIB 2017 instances, checked against known
optima (or, for the infeasible LPs, against the verdict infeasible).

Status (Apple Silicon `arm64`, wall time incl. process start, default all-core settings, 2026-12-04):

| set | solved | wrong | SGM |
|---|---:|---:|---:|
| Netlib LP (93, 15 s) | **93/93** | 0 | **0.049 s** |
| LP-large (29, 30 s) | **28/29** | 0 | **1.828 s** |
| Maros–Mészáros QP (55, 20 s) | **55/55** | 0 | **0.008 s** |
| Maros–Mészáros QP-large (15, 20 s) | **15/15** | 0 | **0.279 s** |
| MIPLIB 2017 subset (20, 30 s) | **19/20** | 0 | **1.645 s** |
| MIPLIB 2017 holdout (30, 30 s) | **3 opt + 1 INF** | 0 | **26.337 s** |

`bench/run.py --seeds K` repeats the runs with different random seeds to show
run-to-run variability. `mip-holdout` is a sample of MIPLIB 2017 never used for
tuning; report results on it alongside the tuning sets.

SGM = shifted geometric mean (shift 1 s for LP/QP, 10 s for MIP; unsolved
instances count as the time limit).

### Why LP-large stops at 28 of 29

The remaining instance is `irish-electricity-relax`. On Apple Silicon at
`2097739`, it reached the 30-second limit and still timed out at 60 seconds.
The other 28 instances matched their reference objectives in the 60-second run.

Presolve reduced the model from 104,259 rows and 61,728 columns to 62,205 rows
and 36,033 columns. The default solver races dual simplex against barrier.
On the dualized problem, barrier predicted 29,279,988 nonzeros in its factor.
That exceeds the concurrent solver's limit for this matrix (50 × 514,495 =
25,724,750), so barrier stopped before its first iteration. Dual simplex also
ran out of time when run alone with `--no-concurrent`.

Running `--barrier` alone bypasses that limit. In a 30-second run it completed
33 iterations and spent 24 seconds on factorization. The relative gap was
still 8.52 × 10⁻⁶ at timeout. A separate run with `--barrier` and a 90-second limit
also timed out. The first optimization to investigate is reducing fill in
the factorization, since even 33 iterations nearly exhausted the budget.

To reproduce the timeout after fetching the benchmark data, run these commands
from the repository root. Add `--barrier` to the last command to run barrier
alone without the concurrent factor size limit.

```sh
cargo build --release --bin feasible
python3 -I bench/run.py --set lp-large --solvers ours --time-limit 30 --filter '^irish-electricity-relax$'
FEASIBLE_IPM_DEBUG=1 target/release/feasible bench/data/miplib-relax/irish-electricity-relax.mps --verbose --time-limit 30
```

## Verification: correctness testing

`cargo test --release --features exact` runs, among others: shrinking
property-based tests (`tests/properties.rs`), KKT optimality certificates on
random LPs (also badly scaled ones), brute-force enumeration of random MIPs
(serial and parallel search), presolve on/off equivalence with dual and basis
checks over thousands of random models with planted reducible structure,
independent VIPR certificate verification (`tools/vipr_check.py`, plus upstream
`viprchk` in CI), Kani bounded model checking harnesses (`cargo kani`), and TLA+
trace conformance (`specs/`). CI publishes the live verification and benchmark
report at [cgaray.github.io/feasible/report.html](https://cgaray.github.io/feasible/report.html).
