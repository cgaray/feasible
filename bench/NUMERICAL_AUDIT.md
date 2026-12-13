# Feasible numerical audit

## Integration with [PR #181](https://github.com/cgaray/feasible/pull/181)

The integration base is `367946681fcfef0d338e94b0d43b3d3ce3510bc1`. The original audit below used its parent. The comparison here uses fresh builds of the merged commit and the numerical fixes on that same commit, with the exact feature enabled for both.

The overlap in `src/mip/learn.rs` was in candidate validation. The integrated code retains the caller's row count for both polished and unpolished points. This lets Feasibility Jump propose a symmetric copy excluded by the root cuts while still requiring the original model rows. Ordinary tree search continues to validate all its rows. A point that passes validation but fails to improve the incumbent remains distinct from a point that fails validation.

A new regression exercises the repair solver on a chain of 21 binary variables with only the first equality violated. The initial subproblem fixes the last binary to zero and is infeasible. Widening frees it and yields the unique all-ones solution. The test also checks single-threaded subsolves, no recursive early search, and no additional solve after cancellation.

Release tests passed with defaults (259 passed, 6 ignored) and exact arithmetic (315 passed, 7 ignored). The data-dependent dcmulti test passed separately. Both feature configurations passed Clippy with warnings denied, Rust 1.88 all-target checks and release library builds for wasm32-unknown-unknown. These are cross-build checks only.

### Five-second benchmark

The 271-model suite used one solver thread, three jobs and a five-second time limit. Background builds and other tests overlapped the benchmark. Timing is indicative only.

| Build | Checked optimal | Checked infeasible | Time limit | Wrong scored answers |
|---|---:|---:|---:|---:|
| Merged #181 | 196 | 30 | 45 | 0 |
| Integrated | 194 | 30 | 47 | 0 |

The two additional timeouts were ken-18 and misc07. The latter reached the reference objective 2810 within the limit but did not prove optimality. Both builds timed out on n5-3. Both proved dcmulti at 188182 and sp150x300d at 69. A timeout does not count as a correct solve.

### Independent enumeration

Both builds ran against the same 10,000 unique generated LPs. Regenerating the inputs confirmed 1,468,640 enumerated points and 1,302 infeasible instances. The baseline missed 424 ordinary cases with presolve and 577 without it. Exact mode missed 119 boundary cases in each configuration and timed out on five and two additional cases, respectively. The integrated build matched all 40,000 checks. This is an adversarial suite, not a population estimate.

| Solver mode | Merged #181 matched | Integrated matched |
|---|---:|---:|
| Ordinary with presolve | 9,576 | 10,000 |
| Ordinary without presolve | 9,423 | 10,000 |
| Exact with presolve | 9,876 | 10,000 |
| Exact without presolve | 9,879 | 10,000 |

### Two-thread repair checks

The two motivating instances were tested on both builds with two solver threads, seeds 0 and 1, and 30 seconds. Four more integrated runs used seed 0 with 6 and 12 seconds to exercise repair before a longer initial search found a feasible point. These runs tested interaction and correctness. They cannot establish the speed or hit-rate benefit of the heuristic because both builds include #181.

On radiationm18-12-05 the first integrated 30-second run started with 12 violated rows. Allowing 94 then 288 integer variables to move left the subproblem infeasible. Freeing 872 of 4,688 gave a solution of 35787. On neos-5107597-kakapo the six-second run repaired a candidate with 10 violated rows by freeing six integer variables. It returned 30033. This is an incumbent, not proof of optimality.

All twelve runs returned points. Six of eight integrated traces explicitly showed successful repair. A separate Python checker read the original MPS rows, coefficients, integer markers, bounds and objectives using rational arithmetic on the decimal data and printed solution values. It checked 6,498 rows and 3,114 variables per Kakapo point and 40,935 rows and 40,623 variables per radiation point. The objective, integrality and bound errors were zero throughout. The maximum row violation was 1.0999e−10 on Kakapo and zero on radiation. Kakapo's answers therefore satisfy ordinary tolerances but do not satisfy every source row exactly.

Both 30-second seeds gave 30240 for Kakapo and 35787 for radiation on both builds. Kakapo's shorter runs gave better incumbents in these trials. The time limit changes the initial search budget and when repair runs. More time did not guarantee a better solution across separate runs.

### Serial replay with a 30-second limit

| Instance | Merged #181 seconds | Integrated seconds | Optimal objective on both |
|---|---:|---:|---:|
| ken-18 | 3.76 | 3.83 | −52217025287.4 |
| misc07 | 3.49 | 4.05 | 2810 |
| n5-3 | 4.79 | 14.65 | 8105 |

The n5-3 slowdown also occurred in the previous audit. These single runs do not isolate its cause. Investigate it separately before release. No release, push or Fluxome changes were made.

## Original audit before #181

The following findings and timings refer to the original comparison on ce8faef. Use the integration results above for the current patch.

The same mathematical row gave two different exact optima on upstream main, commit `ce8faef49652a1f71f255b131a526300aee34d45`. The fix keeps all the bits of a group of binary64 contributions until the model stores its coefficient. It also checks decimal text before the original tokens disappear.

## Failures in order of impact

| Rank | Reproduction | Before | Changed result |
|---|---|---|---|
| 1 | Maximize x in [0,2] with (1e16 + 1 − 1e16)x ≤ 1. Pass the three terms separately. | Stored 0, exact optimum 2. Four of six permutations failed. The analogous power-of-two sweep failed 971/1024. | Stored 1, ordinary and exact optimum 1. Zero failures in either sweep. A verified proof contains the coefficient 1 and range [1,1]. |
| 2 | Integer x ≥ 1.00000000000000001 in an LP file | Reading binary64 first changed the minimum from 2 to 1. An exact solve of that model could not detect the change. | For supported one-sided integral rows, round the original rational side inward for optimization. Keep the stated bound and justify the rounding in the proof. Unsupported precision in checked decimal input returns an error. |
| 3 | Minimize integer x with 1.00000001 ≤ x ≤ 3 | Infeasible with presolve, 1 without. | 2 in both. Column and integral row endpoints are tightened before tolerance-based reductions. Empty integer intervals are infeasible. |
| 4 | Generated cases 237 and 5416 in `bench/differential.py` | Presolve returned 0 for both. Exhaustive optima are 1 and 2. | Both optima recovered. Avoid fractional elimination in integral sparsification and avoid introducing padding into exactly integral activity calculations. |
| 5 | Case 498, including 0.000002a − 0.000001b ≥ −0.000003 | 12 with a violated row, presolve on and off. | 9. Small MIP rows are scaled up by powers of two when safe. Report activities in original units. |
| 6 | −x/4 + y = −1.0000007, x ≤ 4, integer y | With presolve x exceeded its bound by 2.8e−6. Without it the row missed by 7e−7. The objective was zero either way. | Keep the equation when elimination needs a tolerance to cross an integer. Test the rounded point in model units. Also checked 24 combinations of units, distances and presolve for maximizing y, whose optimum is −1. |
| 7 | x + 1e16 a + b − 1e16 c ≤ 0 with a=b=c=1 | Sequential fixed-column elimination lost the unit, caught as a numerical error once independent activity checking was in place. | Maximal x is −1. Combine input fixings and shift the side once. |
| 8 | Objective constant 1e16 + 1 − 1e16, repeated Hessian entry with the same terms, or LP file with those terms on x and the constant at x=2 | 0, 0, 0 | 1, 1, 3. LP and MPS objective duplicates are grouped. MPS duplicate matrix entries remain explicit parse errors. |
| 9 | x − 1e308 ≤ 1e308. Separately, sum [1e308,1e308,−1e308]. | Accepted an unbounded side in the first case and rejected a finite sum in the second. | Reject the unrepresentable side without mutation. Store 1e308 in the second. |
| 10 | Dot [1e308,1,−1e308] with [2,1,2]. Also evaluate 1 + 2⁻⁵⁴ against equality 1. | NaN in the dot. Rounding the activity first hides the equality residual. Non-finite comparisons can also disappear in float maxima. | Dot 1. Activity rounds to 1 but reported violation is 2⁻⁵⁴. Non-finite values fail the relevant checks. |
| 11 | Product of point intervals MAX and 2 | The lower endpoint could be +∞ even though the real product is finite. No erroneous final certificate was established from this defect. | The inward endpoint is MAX. Tested both signs and 512 rational dual bounds. |
| 12 | Mixed-integer model with continuous lower bound 0.25 (HiGHS 3631) | Exact MIP rejected a representable continuous bound as an integer outside 2⁵³. | Continuous bounds must round-trip. The consecutive-integer limit applies to integer columns. |
| 13 | SCIP 305, requesting a zero-gap proof of 39/2 | The proof writer allowed a small interval for a mixed objective even with gap zero. | It first tries a zero-gap proof. The test checks both endpoints and the original row. Other problems may still yield an interval. Inspect the actual proof range. |

The first ten construction tests were run red before production edits. Further tests were developed during the audit. The table distinguishes an observed failure from a possible downstream consequence. The interval and residual changes do not demonstrate a false proof by themselves.

## What the arithmetic promises

1. A supplied finite float is a binary rational. Knuth's TwoSum retains the rounded value and the exact error. If adding the error to the second float would lose bits, or the addition overflows, replay that addition using an integer times a power of two. The integer path shares `Dy` with the exact solver. The final conversion uses [num-rational's integer division and rounding](https://docs.rs/crate/num-rational/0.4.2/source/src/lib.rs). Under IEEE round-to-nearest with gradual underflow this gives one rounding, ties to even, for a finite group of binary64 coefficients. A final non-finite coefficient is rejected. Exact zeros are removed. There is no small-coefficient cutoff in this step.
2. For finite products, a fused multiply-add recovers the residual when it fits. Products have at most 106 significant bits. Below the safe exponent range, or on overflow, multiply the integer representations directly. The public objective and linear activity evaluations accumulate these products before rounding. The same machinery improves residual evaluation, gradient evaluation, postsolve reconstruction and dual checks. A division after a rounded residual, an iterative linear solve or a sequence of model transformations is still approximate.
3. The exact solver's floating basis search and iterative refinement find candidates. Its rational checks apply to the model it was handed. Input loss cannot be repaired by more refinement. Binary `solve_exact` uses the stored floats. `exact_decimal(true)` interprets their shortest round-trip decimal strings. Checked LP/MPS text through `io::DecimalModel` retains access to source tokens and rejects unsupported losses. The CLI and MCP use this for exact solves and certificates. Ordinary `Model::read` and the raw format parsers remain binary64 interfaces.
4. No float API can recover a unit already lost in a caller's expression, or store 1e16 + 1 as a single binary64 coefficient. Scalar arithmetic on individual expression terms can round before grouping. Collect all contributions before calling a setter. A stateful Hessian update must leave a representable entry after each call. This differs from batch summation.
5. Ordinary feasibility and optimality use tolerances. Sparse factorization, pivot selection, repeated presolve substitutions and later fixings, cut selection, bound propagation, barrier, first-order and nonlinear algorithms still use floating-point arithmetic. The exact LP/MIP feature does not establish correctness of these methods on arbitrary inputs. Near-zero coefficients surviving construction can still be numerically insignificant in an ordinary solve.

## Other solver reports used as tests

These are issue reports used to select adversarial cases. They do not establish the status of any current upstream release. See `tests/numerical/solver_reports.rs` for the actual adaptations.

| Source | Failure class and check |
|---|---|
| HiGHS [3688](https://github.com/ERGO-Code/HiGHS/issues/3688), [3387](https://github.com/ERGO-Code/HiGHS/issues/3387) | Essential small coefficients under scaling, tiny linking equation. Check boundedness and objective. For 3688 the decimal result is −999999999. The float 0.00003 is slightly larger than 3/100000. The integer lower limit changes by one. Test the binary optimum against an independent fraction, separately from the decimal optimum. |
| HiGHS [3617](https://github.com/ERGO-Code/HiGHS/issues/3617), [3645](https://github.com/ERGO-Code/HiGHS/issues/3645), [3691](https://github.com/ERGO-Code/HiGHS/issues/3691) | Substitution, rounding and reconstruction of integer columns, including a bound above 1000. Check primal violations as well as objectives. |
| HiGHS [3631](https://github.com/ERGO-Code/HiGHS/issues/3631), [3641](https://github.com/ERGO-Code/HiGHS/issues/3641), [3644](https://github.com/ERGO-Code/HiGHS/issues/3644), [3647](https://github.com/ERGO-Code/HiGHS/issues/3647) | Dominance, sign errors and near-parallel costs amplified by large domains. |
| HiGHS [3622](https://github.com/ERGO-Code/HiGHS/issues/3622), [669](https://github.com/ERGO-Code/HiGHS/issues/669) | Equality fixing and repeated coefficient edits. The first case can miss its equality by 3e−8 under default tolerances with presolve off. Tested with 1e−10 tolerances and separately with exact arithmetic. The second is an API analogue. |
| SCIP [280](https://github.com/scipopt/scip/issues/280), [305](https://github.com/scipopt/scip/issues/305) | A linear analogue of an epsilon-width continuous domain with an amplified cost, and an independently checked source row plus VIPR proof. No general nonlinear reciprocal solver or external viprchk run. |
| OR-Tools GLOP [5710](https://github.com/google/or-tools/issues/5710), [5719](https://github.com/google/or-tools/issues/5719) | False infeasibility of small coupled LPs. Tested translated LPs in both presolve modes, not the GLOP-specific flags. |

Useful distinction from the issue survey: a solver can choose an infeasible point and still pass an objective-only oracle. In this audit each generated integer solution was checked against the original rows, integer bounds and score. Neither SCIP nor Feasible served as the reference.

## Why this implementation

- Plain running sums and pairwise summation lose information at intermediate roundings. Sorting by magnitude does not resolve every cancellation or overflow. [Ogita, Rump and Oishi](https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf) give error-free transformations for sums and products. Fixed compensation improves many inputs without guaranteeing the final rounding.
- A local release-mode comparison with [accurate 0.4.1](https://docs.rs/accurate/0.4.1/accurate/) gave Kahan 0, Sum2 1 and OnlineExactSum 1 on the three-term cancellation. All three returned NaN on the finite-result overflow example. These observations apply to these inputs and build. [fsum](https://docs.rs/fsum/latest/fsum/) and [Python's expansion approach](https://docs.python.org/3/library/math.html#math.fsum) were considered. A float expansion still needs explicit exponent-range handling.
- [Neal's superaccumulators](https://arxiv.org/abs/1505.05571) are a good fit for long reductions. A large fixed array per live row is unnecessary for most sparse groups here. Always using exact rationals incurs denominator reduction and allocation even for singletons. Retrying with progressively more precision needs a stopping proof. Two exact floats with promotion only on lost information reuse the existing integer machinery without custom limbs or a precision knob.
- [HiGHS options](https://ergo-code.github.io/HiGHS/stable/options/definitions/) distinguish coefficient thresholds from feasibility tolerances. [SCIP exact mode](https://scipopt.org/doc/html/EXACT.php) illustrates rational solving and proof logging. Neither practice replaces preserving the original input.

## Downstream use

Fluxome should pass duplicate terms directly into one expression or call `feasible::sum_coefficients` once per complete group. Partial sums rounded by Fluxome cannot be recovered. Use `feasible::validate_bounds` for general endpoint validation. Keep domain rules, units, reaction semantics and data provenance in Fluxome. Keep a raw-input regression there across the library boundary. For exact decimal files, retain the original text. No Fluxome files, release or remote refs were changed.

## Evidence and scope

The independent generator enumerated **1,468,640 points** across 10,000 distinct bounded integer models, including 1,302 infeasible cases. Each of five families contributed 2,000 instances. Integer comparisons on scaled decimal numerators determine whether each point satisfies each row. A positive normalized violation up to 1e−7 counts as a boundary mismatch, never as a pass. The checker validates returned variables, objective, constraints and optimum or infeasibility. The ordinary checker allows 1e−6 in variable integrality and reported score before testing the rounded integer point. It does not test uniqueness or require the same optimizer among ties.

| Feasible CLI | Baseline matched | Baseline mismatches | Final matched |
|---|---:|---|---:|
| Ordinary, presolve on | 9,577 | 364 boundary, 55 larger violations, 2 suboptimal, 2 errors | 10,000 |
| Ordinary, presolve off | 9,422 | 490 boundary, 88 larger violations | 10,000 |
| Exact, presolve on | 9,876 | 119 boundary, 5 timeouts | 10,000 |
| Exact, presolve off | 9,879 | 119 boundary, 2 timeouts | 10,000 |

There were 40,000 final Feasible invocations. The comparison run with SCIP exact matched 9,953 with presolve and 9,998 without. Those are results of this harness, not a count of distinct upstream defects. The generator's integer column endpoints missed the fractional-bound failure found separately. The dataset is intentionally adversarial and is not a random sample of production models.

Additional checks include 1,024 deterministic six-term bit-pattern groups in six rotations each, 1,024 exact-reference dots compared with both objectives and activities, 256 interval product checks, 512 dual-bound problems checked in two representations, and 36 LP/MPS decimal boundary solves and proofs. Reference sums and products use BigRational directly. The conversion library is shared, so the property test additionally compares the exact distances to adjacent finite floats, including ties. The proof tests inspect original rows as well as running Feasible's verifier.

A development build that applied stricter rounding tolerances to LP repair also returned a wrong optimum on dcmulti (188743.9 vs 188182). Restoring the existing repair allowance while checking rounding separately recovered 188182. Rejecting an invalid point now leaves a search obligation, or yields a numerical error at an unresolved fixed leaf. A valid non-improving point is distinct from a validation failure. Lazy callback handling retains its existing path. A data-dependent regression for dcmulti is run explicitly.

- Release tests passed 257 default (6 ignored) and 313 with exact (7 ignored). The separate dcmulti test passed. The two suites overlap.
- Formatting and Clippy with warnings denied passed. Rust 1.88 checked all targets with and without exact. Both release library builds for wasm32-unknown-unknown succeeded. No browser or WASM runtime validation.
- Ordinary dependencies gained num-bigint 0.4.8, num-integer 0.1.47 and num-rational 0.4.2 in this lockfile. num-traits was already transitive. The exact build uses the same packages as before. No new native dependency. On this arm64 Mac the default release CLI grew from 4,503,024 to 4,714,784 bytes (+4.7%). The exact CLI grew from 5,702,560 to 5,782,192 (+1.4%).

### Reproduction

Use the same lockfile, benchmark data and one solver thread. Run the comparison script with SCIP on PATH. It exits nonzero for any discrepancy, including a SCIP-only mismatch.

```sh
cargo test --locked --release
cargo test --locked --release --features exact
cargo test --release --test solver_reports dcmulti -- --ignored
cargo build --release --features exact --bin feasible
python3 bench/differential.py /tmp/fresh-results --solver target/release/feasible
cargo run --release --features exact --example bench_accumulation -- bench/data/netlib/{afiro,adlittle,25fv47,sc205}.mps
python3 bench/run.py --solvers ours --ours-bin target/release/feasible --set all --time-limit 5 --jobs 3 --ours-args='--threads 1' --out /tmp/benchmark.csv
```

### Performance

Median of five alternating process runs per version, each reporting the median of seven timed samples. Times below are microseconds. Construction creates 10,000 rows on one variable. The wide case is [1e308, 1, −1e308], a wide exponent range that still fits the two-float path. It does not time promotion on overflow. Parsing starts with decompressed text in memory. Solving starts with the parsed model.

| Workload | Upstream | Patched | Change |
|---|---:|---:|---:|
| unique | 199.54 | 290.18 | +45.4% |
| duplicates | 242.09 | 373.55 | +54.3% |
| cancellation | 232.98 | 369.56 | +58.6% |
| wide | 250.03 | 361.62 | +44.6% |
| afiro.mps parse | 19.50 | 21.50 | +10.3% |
| afiro.mps solve | 43.67 | 55.04 | +26.0% |
| adlittle.mps parse | 70.92 | 74.54 | +5.1% |
| adlittle.mps solve | 450.29 | 531.96 | +18.1% |
| 25fv47.mps parse | 1377.79 | 1443.71 | +4.8% |
| 25fv47.mps solve | 83503.71 | 85773.21 | +2.7% |
| sc205.mps parse | 95.42 | 99.29 | +4.1% |
| sc205.mps solve | 736.00 | 763.33 | +3.7% |

Geometric mean change over the four Netlib parse timings was +6.0%.

Geometric mean change over the four Netlib solve timings was +12.2%.

The 271-instance suite used a five-second limit per instance, three jobs, one thread per solver, and the benchmark runner's 1e−6 objective tolerance. Upstream produced 197 checked optima, 30 checked infeasibilities and 44 timeouts. This build produced 196 checked optima, 30 checked infeasibilities and 45 timeouts. Neither run had a wrong scored answer. Timeouts are unresolved and the suite's objective checks do not prove every primal point feasible.

The lost completion was n5-3. At five seconds the patched incumbent was 8343. In separate 30-second runs both returned the known 8105. The baseline took 5.55 seconds and 546 nodes, the patch 18.42 seconds and 912 nodes. These are single runs with time-dependent heuristics, not a stable slowdown estimate. Investigate search and repair costs before a release. The performance cost is real enough to measure again on Fluxome workloads. This audit did not run Fluxome.
