# Review instructions

Failure in this repo means the solver returns a wrong answer: a wrong status (optimal, infeasible, unbounded), a wrong objective, or a solution that violates its constraints. That's always Important, whatever the change gains in speed.

- A claim about behavior needs a file and a line as evidence.
- If a bug is part of a pattern, say so, so every case gets fixed.
- When presolve, postsolve, tolerances, scaling or a pruning rule in the search changes, check that it can't turn a solvable model into "infeasible" or "unbounded", or accept a point that isn't optimal. Past bugs were of this kind: a bound tolerance applied in scaled space, reduced-cost fixing measured from the wrong bound, and false statuses on SOS2, indicator and quadratic constraints.
- A new test should fail on the code before the change. A test that only shows the code runs doesn't count.
- A performance claim needs the benchmark set, metric, time limit and seeds, with each set reported separately and `mip-holdout` not used for tuning (see `CONTRIBUTING.md`).
- New `unsafe`, a C dependency, or a new default dependency is Important.
- Check a cited paper or algorithm against what the code does.
- Skip `Cargo.lock`, generated files, and anything CI already checks: formatting, spelling, Clippy, MSRV, licenses.
- Style and naming are a Nit. Report five of those at most.
