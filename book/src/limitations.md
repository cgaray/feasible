# Scope and limitations

This page says what feasible claims, where it has been tested, what it does
not support, and who maintains it. Check it before you rely on a result in
published or production work.

## What feasible claims

For a model in a supported class (below), a result reported as optimal
satisfies the primal and dual feasibility tolerances in
[Solving and options](guide/solving.md) (`1e-7` by default), and a MIP result
is within `mip_gap` (`1e-6` relative by default) of the best bound. For a
model reported infeasible, `Model::compute_iis` finds a small set of
conflicting constraints that you can check by hand (see
[Reading results](guide/results.md#why-is-my-model-infeasible)). These claims
are tested as described in [Benchmarks and testing](testing.md).

Default results are computed in floating point. They are exact only when you
use [exact solving](guide/exact.md), and only certificate-checked when you ask
for [VIPR certificates](guide/certificates.md).

## Supported problems

| Class | Status |
|---|---|
| LP | Supported. Dual simplex, barrier, PDLP. |
| Convex QP, MIQP | Supported. A Hessian that is not positive semidefinite returns `Error::Unsupported`. |
| Convex QCP, SOCP, MIQCP | Supported. |
| MIP with indicator and SOS1/SOS2 constraints | Supported. |
| Non-convex quadratic objectives or constraints | Not supported. feasible does not find global optima of non-convex models. |
| Exact rational solving | LP and MIP only. Quadratic, conic, indicator and SOS models return `Error::Unsupported`. |
| VIPR certificates | LP and MIP only, for results proved optimal or infeasible before a limit is hit. 12 of the 19 solved MIPLIB subset instances certify; see [Coverage](guide/certificates.md#coverage-on-the-miplib-test-set). |
| Sensitivity ranges | LP only, and only for a solution that carries a simplex basis. |

## Where it is tested

- The full test suite runs on Linux x86_64 in CI on the stable toolchain. The minimum supported Rust version
  (`rust-version` in `Cargo.toml`) is checked to compile, not tested.
- Release binaries for Linux x86_64, Linux aarch64, macOS aarch64 and Windows
  x86_64 are built on their own platforms and pass a smoke test before
  publishing. The full test suite does not run on macOS or Windows in CI.
- There is no release binary for Intel macOS. Build it with `cargo install`.
- The benchmark table in [Benchmarks and testing](testing.md) was measured on
  Apple Silicon. Times on other hardware will differ, and parallel runs can
  take different search paths from one run to the next. Use
  `bench/run.py --seeds K` to see that spread.

## Known weak spots

- Large MIPs. On the MIPLIB 2017 holdout set, which was never used for tuning,
  feasible proves 3 of 30 instances optimal and 1 infeasible within 30 seconds.
  The other 26 stop at the time limit with the best solution and bound found.
  Treat a stopped MIP result as a bound, not an answer.
- Very large LPs with dense factors. `irish-electricity-relax` times out; see
  [why LP-large stops at 28 of 29](testing.md#why-lp-large-stops-at-28-of-29).
- Badly scaled models. Coefficients that span many orders of magnitude are the
  usual cause of `Error::Numerical`, and they make floating-point results less
  reliable. Rescale units in the model, check the residuals of the answer, or
  use exact solving for LP and MIP.

## Status and maintenance

feasible is maintained, but it is pre-1.0: under Cargo's version rules, a
minor release (for example 0.5 to 0.6) can change the public API. Patch
releases (0.5.3 to 0.5.4) do not.

Christopher Garay maintains the code, the releases, the dependencies and
security fixes. Report bugs and wrong answers on
[GitHub issues](https://github.com/cgaray/feasible/issues), with the model file
and the command or code that produced the result. Report security problems
privately as described in [SECURITY.md](https://github.com/cgaray/feasible/blob/main/SECURITY.md).
