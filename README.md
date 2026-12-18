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

- **One binary**: no native libraries to build; it runs the same in a
  container, on CI and on a laptop.
- **Parallel by default**: the branch-and-bound search and the LP methods use
  all cores.
- **Verifiable**: a minimal conflicting set of constraints for infeasible
  models, exact rational solving, and MIP proof certificates that an
  independent checker verifies.
- **Easy to drive**: a Rust API, a command line, a
  [browser playground](https://cgaray.github.io/feasible/), an MCP server for AI
  agents, [Python](python/README.md), [CVXPY](integrations/cvxpy),
  [PuLP](integrations/pulp), [Pyomo](integrations/pyomo) and [`good_lp`](integrations/good_lp).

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

It reads and writes MPS and CPLEX LP files (`Model::read`, `write_mps`, `write_lp`).

## Command line

```sh
brew install cgaray/tap/feasible        # or: cargo binstall feasible / cargo install feasible
feasible model.mps.gz --time-limit 60   # live progress table; Ctrl-C keeps the best solution
feasible model.lp --output model.sol    # write the solution
```

## Documentation

- [The book](https://cgaray.github.io/feasible/book/): a guide to modeling, solving, the command line and Python, plus
  [how it works](https://cgaray.github.io/feasible/book/methods.html) and [benchmarks and testing](https://cgaray.github.io/feasible/book/testing.html).
- [Scope and limitations](https://cgaray.github.io/feasible/book/limitations.html): what is supported and tested,
  known weak spots, and who maintains it.
- [API reference](https://docs.rs/feasible) on docs.rs.
- [Contributing](CONTRIBUTING.md): building, testing and the git hooks.

## Use cases

The Rust examples show how to model three decisions.

- [Production planning](examples/recipes.rs) — Decide whether the profit from a production run covers the machine setup cost.
- [Job scheduling](examples/recipes.rs) — Schedule jobs on one machine in a fixed order to minimize late fees when early completion is forbidden.
- [Diet optimization](examples/sensitivity.rs) — Find the cheapest mix of foods that meets energy and protein requirements, then see how the cost changes when a requirement increases.

### Research use

[RunFROG](https://runfrog.de/) uses feasible for FROG reproducibility reports
in systems biology. See the [project source](https://github.com/matthiaskoenig/fbc_curation).

For citation information, see [CITATION.cff](CITATION.cff).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option. Unless you explicitly state
otherwise, any contribution intentionally submitted for inclusion in this
crate by you, as defined in the Apache-2.0 license, shall be dual licensed as
above, without any additional terms or conditions.
