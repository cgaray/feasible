# feasible

[![CI](https://github.com/cgaray/feasible/actions/workflows/ci.yml/badge.svg)](https://github.com/cgaray/feasible/actions/workflows/ci.yml)
[![Python](https://github.com/cgaray/feasible/actions/workflows/python.yml/badge.svg)](https://github.com/cgaray/feasible/actions/workflows/python.yml)
[![crates.io](https://img.shields.io/crates/v/feasible.svg)](https://crates.io/crates/feasible)
[![docs.rs](https://docs.rs/feasible/badge.svg)](https://docs.rs/feasible)
[![Release](https://img.shields.io/github/v/release/cgaray/feasible)](https://github.com/cgaray/feasible/releases)
[![Playground](https://img.shields.io/badge/playground-try%20in%20browser-2ea44f.svg)](https://cgaray.github.io/feasible/)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-success.svg)](https://github.com/rust-secure-code/safety-dance/)

A fast, pure-Rust linear, quadratic, conic, and mixed-integer programming
solver (LP, QP, QCP/SOCP, MIP, MIQP, MIQCP). `#![forbid(unsafe_code)]` across
the library and CLI, no C/FFI, MIT OR Apache-2.0.

- **One binary, nothing to install around it**: no license server, no per-core
  fees, no native libraries to build; it runs the same in a container, on CI
  and on a laptop.
- **Parallel by default**: the branch-and-bound search and the LP methods use
  all cores.
- **Verifiable**: infeasible models come with a minimal conflicting set of
  constraints (`feasible iis`), LPs and MIPs can be solved in exact rational
  arithmetic (`--exact`), and MIP results emit VIPR 1.0 certificates that an
  independent checker verifies (`--certificate`, `feasible verify`, or
  `tools/vipr_check.py`; 12 of the 19 solved small-set MIPLIB instances certify
  within 30 minutes).
- **Easy to drive**: a [live browser playground](https://cgaray.github.io/feasible/)
  (pure-Rust WebAssembly), a Rust API with progress callbacks and interrupts,
  [`good_lp`](integrations/good_lp) backend, a command line with a live progress
  table, a built-in **MCP server** (`feasible mcp`) for AI agents, native
  [Python bindings](python/README.md), [CVXPY](integrations/cvxpy), and
  [PuLP](integrations/pulp).

It is a clean-room implementation built from the published literature
(references below), and contains no code from other solvers.

## Quick start

```sh
cargo add feasible
```

```rust
use feasible::{Model, Options, Outcome, Sense};

let mut m = Model::new(Sense::Maximize);
let x = m.add_var(0.0.., 10.0);            // bounds as ranges, objective coefficient
let y = m.add_int_var(0.0..=5.0, 6.0);
let c = m.add_constr(x + 2.0 * y, ..=100.0);

match m.solve(&Options::default())? {
    Outcome::Optimal(sol) => println!("{} {} {:?}", sol.objective(), sol[x], sol.dual(c)),
    Outcome::Infeasible => {}
    Outcome::Unbounded => {}
    Outcome::Stopped { limit, best } => {}
}
```

Models can also be read from and written to MPS (fixed/free) and CPLEX LP files
(`Model::read`, `read_mps`, `read_lp`, `write_mps`, `write_lp`). See the
[API documentation & Quick Start guide on docs.rs](https://docs.rs/feasible) for
LP, MIP, QP/MIQP, warm-start, and IIS examples.

## Command line

```
brew install cgaray/tap/feasible           # macOS / Linux (Homebrew, includes man page & completions)
cargo binstall feasible                    # prebuilt binary (Linux, macOS, Windows)
cargo install feasible                     # or build from source / download from GitHub Releases
feasible model.mps.gz --time-limit 60      # live progress table; Ctrl-C keeps the best solution
feasible model.lp --output model.sol       # write the solution
cat model.lp | feasible - --format json    # read LP or MPS (plain or gzipped) from stdin
feasible info model.mps                    # size, row types, coefficient ranges
feasible convert model.mps model.lp        # MPS <-> LP
feasible verify model.vipr                 # verify VIPR 1.0 proof certificate
feasible completions zsh                   # shell completions (bash, zsh, fish)
feasible mcp                               # Model Context Protocol (MCP) stdio server
```

`--check` reports primal/dual violations measured on the original (unscaled) model, `--sensitivity` prints LP objective and RHS stability intervals, and `--pool-limit N` collects multiple feasible MIP incumbents.

### MCP server

`feasible mcp` runs a built-in JSON-RPC 2.0 MCP server over stdio exposing `solve_lp_text`, `solve_file`, `model_info`, `sensitivity_analysis`, `explain_infeasible` (IIS), `convert_model`, and `verify_certificate`:

```json
{
  "mcpServers": {
    "feasible": {
      "command": "feasible",
      "args": ["mcp"]
    }
  }
}
```

## What is inside

**LP**
- Dual simplex with dual steepest-edge pricing, bound-flipping ratio test with
  Harris tolerances, cost perturbation, bound shifting, dual-feasibility repair,
  dual phase 1 on an auxiliary boxed problem, primal clean-up and a polishing
  pass with tightened dual tolerances (Koberstein 2005; Maros 2003).
- Infeasibility and unboundedness are only reported with verified certificates
  (Farkas proof / improving ray), not on a tolerance guess.
- Sparse LU: singleton passes, Markowitz threshold pivoting, Forrest–Tomlin
  updates, hypersparse triangular solves (Suhl & Suhl 1990; Forrest & Tomlin
  1972; Gilbert & Peierls 1988; Hall & McKinnon 2005).
- Power-of-two geometric/equilibration scaling; dual tolerances held in unscaled units.
- Interior point (barrier): Mehrotra predictor–corrector with Gondzio
  correctors on the bounded formulation (with automatic dualization for tall
  LPs), regularized normal equations with an AMD ordering and a supernodal
  left-looking Cholesky (register-blocked kernel, threaded dense updates),
  dense-column handling via Sherman–Morrison–Woodbury + PCG, and crossover
  (Megiddo; Bixby & Saltzman) to an optimal basis (Mehrotra 1992; Gondzio 1996;
  Altman & Gondzio 1999; Amestoy, Davis & Duff 1996; Ng & Peyton 1993;
  Andersen & Ye 1996).
- Presolve with full primal, dual and basis postsolve: empty/redundant/forcing
  rows, singleton rows, fixed/empty/dominated columns (incl. domination via
  implied dual bounds), implied-free column singletons, doubleton equations,
  aggregation, duplicate columns (Andersen & Andersen 1995).
- Restarted Halpern PDLP first-order solver (`Method::Pdlp` / `--pdlp`) with
  Ruiz + Pock–Chambolle diagonal preconditioning, adaptive primal weight, and
  simplex crossover, plus basis sensitivity analysis (`Model::sensitivity` /
  `--sensitivity`).
- Concurrent LP: dual simplex, barrier + crossover (with PDLP fallback on
  barrier numerical failure), and further simplex variants race in parallel
  threads; the first result wins.

**QP, QCP/SOCP & MIQP**
- General sparse convex quadratic programming (`min / max c^T x + 0.5 * x^T Q x`
  with symmetric PSD `Q`, `Model::add_quad_term` / `Model::add_hessian_entry`,
  CPLEX LP `[ ... ] / 2`, and MPS `QUADOBJ` / `QMATRIX`): Mehrotra
  predictor–corrector interior-point method with Gondzio multiple centrality
  correctors, Ruiz power-of-two equilibration, singleton/forcing-row presolve
  with dual postsolve, supernodal `faer`-accelerated quasi-definite `L D L^T`
  factorization (Vanderbei 1995; Altman & Gondzio 1999; Davis 2005) with
  unregularized iterative refinement, and automatic non-convexity detection.
- Convex quadratically constrained & second-order cone programming (QCP / SOCP
  / MIQCP via `Model::add_quad_constr`, `Model::add_soc_constr`, CPLEX LP
  quadratic rows, and MPS `QCMATRIX`/`QSECTION`/`CSECTION`): homogeneous
  self-dual interior-point method with Nesterov–Todd scaling (Goulart & Chen
  2024), each quadratic constraint written as a second-order cone with its
  square completed, cone scalings kept sparse by a rank-two expansion; plus native binary
  indicator implications (`Model::add_indicator`) and `SOS1`/`SOS2` sets
  (`Model::add_sos1`, `Model::add_sos2`).
- Convex mixed-integer quadratic programming (MIQP): single-tree Outer
  Approximation with disaggregated diagonal epigraphs, Frangioni–Gentile
  perspective cuts for semi-continuous variables (extended to non-diagonal
  Hessians via Gershgorin `Q = D + R` splitting), branch-and-bound over
  continuous convex QP relaxations with node-level bound propagation,
  pseudocost branching with diagonal Hessian curvature tie-breaking, and
  rounding + fixed-integer QP polishing heuristics.

**MIP**
- Parallel branch-and-bound (all cores): shared best-bound node heap with
  plunging, shared incumbent, global bounds, pseudocosts and conflicts; one LP
  engine per worker reused across nodes.
- Pseudocost branching initialized by strong branching; domain propagation;
  reduced-cost fixing; conflict analysis by dual proofs (Witzig, Berthold &
  Heinz 2017).
- MIP presolve: alternating MIP and LP presolve rounds with activity-based
  bound tightening, GCD row normalization, set-row subsumption, 2-SAT binary
  conflict probing, clique tightening, coefficient tightening, primal implied
  integers, dual fixing, and binary probing (Savelsbergh 1994).
- Root cutting planes: Gomory mixed-integer, complemented MIR with row
  aggregation and variable-bound substitution (Marchand & Wolsey 2001),
  lifted knapsack covers (Gu, Nemhauser & Savelsbergh 1998), clique cuts from
  a conflict graph (Atamtürk, Nemhauser & Savelsbergh 2000), zero-half cuts
  (Caprara & Fischetti 1996); parallelism filtering, purging of non-binding
  cuts (kept for propagation).
- MIP starts (`Options::mip_start`): a known solution is completed by an LP
  and used as the initial incumbent / cutoff; `Options::pool_limit` retains up
  to `N` distinct incumbents (`Solution::pool`); `Model::solve_exact` solves
  both LPs and MIPs in exact rational arithmetic.
- Primal heuristics: simple rounding, ZI-Round, fractional diving, Feasibility
  Pump 2.0 with constraint propagation and backtracking (Fischetti, Glover &
  Lodi 2005), RINS (Danna, Rothberg & Le Pape 2005), RENS (Berthold 2014).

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
run-to-run variability.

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

## Development

```sh
git config core.hooksPath .githooks   # once per clone: enable the git hooks
cargo test --release                  # the full test suite (use release mode)
cargo test --release --features exact
```

The hooks run the same commands as CI: `cargo fmt --check` and
[typos](https://github.com/crate-ci/typos) (if installed) before each commit,
and `cargo clippy -- -D warnings` before each push. CI
(`.github/workflows/ci.yml`, Linux only) runs lint, spelling and the tests on
every push; cargo-deny (licenses, advisories), the MSRV build (Rust 1.88) and
every Netlib LP against its published optimum run on manual dispatch, as do
the larger benchmark sets. `#![forbid(unsafe_code)]` is enforced across both
the library and the CLI.

Benchmarks: `python3 -I bench/fetch.py` downloads the instances, and
`python3 -I bench/run.py --set lp|lp-large|lp-infeasible|mip|mip-holdout` runs them (see the
script headers). `mip-holdout` is a sample of MIPLIB 2017 never used for
tuning; report results on it alongside the tuning sets.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option. Unless you explicitly state
otherwise, any contribution intentionally submitted for inclusion in this
crate by you, as defined in the Apache-2.0 license, shall be dual licensed as
above, without any additional terms or conditions.
