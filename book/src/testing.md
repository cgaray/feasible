# Benchmarks and testing

## Benchmarks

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

## Correctness testing

`cargo test --release --features exact` runs, among others: shrinking
property-based tests (`tests/properties.rs`), KKT optimality certificates on
random LPs (also badly scaled ones), brute-force enumeration of random MIPs
(serial and parallel search), presolve on/off equivalence with dual and basis
checks over thousands of random models with planted reducible structure,
independent VIPR certificate verification (`tools/vipr_check.py`, plus upstream
`viprchk` in CI), Kani bounded model checking harnesses (`cargo kani`), and TLA+
trace conformance (`specs/`). CI publishes the live verification and benchmark
report at [cgaray.github.io/feasible/report.html](https://cgaray.github.io/feasible/report.html).
