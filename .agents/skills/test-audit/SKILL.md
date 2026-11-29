---
name: test-audit
description: >-
  Authoring gate and audit workflow for feasible's test suite. Use whenever
  adding, modifying, reviewing, or pruning tests under `tests/` or `#[cfg(test)]`
  modules to keep tests anchored to mathematical invariants and public contracts
  rather than brittle implementation details.
---

# Test Audit Skill (`feasible`)

Keep `feasible`'s test suite sharp, fast, and mathematically meaningful. Every
test should protect an independent solver invariant or public contract, not
mirror internal helper shapes.

## 1. Authoring Gate (Before Writing or Editing a Test)

Before adding or modifying a test, verify all four points:

1. **Protected invariant or contract**: What mathematical property or public API
   behavior does this test enforce?
   - Prefer independent oracles: KKT conditions (primal/dual feasibility +
     complementary slackness), brute-force integer enumeration (`brute_force`),
     exact VIPR certificate checking (`--features exact`), presolve vs.
     unpresolved objective/dual/basis agreement, and `everystate conform` TLA+
     trace conformance.
2. **Credible regression**: What realistic bug (unsound cut, wrong presolve
   bound, broken basis postsolve, rounding/scaling drift, concurrency race,
   parser edge case) would fail this test — and would it fail for that exact
   reason?
3. **Production owner**: Which subsystem (`lp/engine`, `lp/ipm`, `presolve`,
   `mip/cuts`, `mip/search`, `io`, `exact`) is being exercised?
4. **Gap check**: Does an existing randomized or integration suite
   (`tests/correctness.rs`, `tests/mip_structured.rs`, `tests/regressions.rs`,
   `tests/certificate.rs`, `src/mip/cuts/tests.rs`, `src/presolve/mip.rs`)
   already cover this risk? Extend an existing parameterized/randomized test
   instead of duplicating boilerplate when appropriate.

## 2. High-Value Contracts (Always Retain)

- **LP optimality & KKT**: primal/dual/reduced-cost/basis consistency across
  simplex, barrier+crossover, PDLP, warm-starts, and ill-scaled models.
- **MIP soundness**: randomized and structured MIPs checked against brute-force
  integer optima (`tests/mip_structured.rs`, `tests/correctness.rs`).
- **Cut validity**: every generated cut family verified not to cut off any
  integer-feasible solution (`src/mip/cuts/tests.rs`).
- **Presolve / postsolve soundness**: reduced model preserves feasibility,
  optimum, and (for LPs) KKT duals + valid basis.
- **Exact certification**: VIPR proofs verified by the independent checker
  (`tests/certificate.rs`, `--features exact`).
- **Concurrency & memory safety**: TLA+ specs + `everystate conform` traces
  (`specs/`, `mip::tla_tests`) and Miri-checked `unsafe` code.
- **Regression tests**: minimal reproducers in `tests/regressions.rs` for real
  bugs fixed in the past.

## 3. Anti-Patterns to Reject

- **Implementation-coupled assertions**: asserting exact internal pivot counts,
  node counts, cut ordering, or private helper call shapes when the contract is
  optimality/validity.
- **Tautological / self-comparing tests**: testing a formula against a copy of
  the same formula instead of an independent oracle (KKT, brute force, unpresolved
  solve, or exact checker).
- **Duplicate coverage**: adding a near-identical unit test for a case already
  exercised by a randomized brute-force suite without a distinct edge case.
- **Feature-gate leaks**: calling `#[cfg(feature = "exact")]` items from
  unconditional tests (always verify both default features and `--all-features`).
- **Production-code test seams**: avoid leaking `#[cfg(test)]` hooks into
  release builds or adding runtime overhead outside `#[cfg(test)]`.

## 4. Audit Mode (Sweeping Existing Tests)

When auditing a test file or subsystem:

1. Inventory each test by **(contract protected, oracle used, runtime, overlap)**.
2. Flag tests that match any anti-pattern in Section 3, and propose coherent
   consolidations or oracle upgrades (do not delete tests blindly).
3. Identify real blind spots (e.g., untested presolve postsolve duals, missing
   default-feature compilation checks, unhandled `Maximize` / nonzero
   `obj_offset` / infinite-bound edge cases).
4. Verify after any test edit:
   ```sh
   cargo check --all-targets
   cargo clippy --all-targets --all-features -- -D warnings
   cargo test --release --features exact
   ```
