//! A fast, pure-Rust linear, quadratic, and mixed-integer programming solver.
//!
//! `feasible` is written in safe Rust (`#![forbid(unsafe_code)]`, no C/FFI) and
//! supports:
//!
//! - **Linear programming (LP)**: dual simplex with steepest-edge pricing,
//!   bound-flipping ratio test, sparse LU with Forrest–Tomlin updates,
//!   interior-point (barrier) + crossover, and concurrent LP racing.
//! - **Convex quadratic programming (QP)**: Mehrotra predictor–corrector
//!   interior-point method with Gondzio correctors and supernodal `L D L^T`
//!   factorization.
//! - **Mixed-integer linear & quadratic programming (MIP / MIQP)**: parallel
//!   branch-and-bound, cutting planes (GMI, c-MIR, knapsack/flow covers,
//!   cliques, odd holes, zero-half), symmetry breaking, conflict learning,
//!   primal heuristics, and single-tree outer approximation with perspective
//!   cuts for convex MIQPs.
//! - **Diagnostics & verification**: Irreducible Inconsistent Subsystems
//!   ([`Model::compute_iis`]), outward-rounded proven dual bounds
//!   ([`Solution::certified_bound`]), and exact rational LP solving with
//!   certificates (`exact` feature).
//! - **File I/O**: fixed/free MPS and CPLEX LP readers/writers with transparent
//!   gzip decompression ([`Model::read`], [`io`]).
//! - **Portable**: pure Rust with no native build dependencies; compiles cleanly
//!   to native targets (multi-threaded) and `wasm32-unknown-unknown`
//!   (single-threaded).
//!
//! # Quick Start
//!
//! ## 1. Install
//!
//! Add `feasible` as a library dependency:
//!
//! ```text
//! cargo add feasible
//! ```
//!
//! The default `exact` feature lets [`Model::solve`] refine rejected LP
//! bases with rational arithmetic. Ordinary results are still floating point.
//! Use `Model::solve_exact` for a rational proof. For a smaller build without
//! recovery or exact APIs, set `default-features = false` on the dependency.
//!
//! To install the standalone CLI:
//!
//! ```text
//! brew install cgaray/tap/feasible   # macOS / Linux (includes man pages & completions)
//! cargo binstall feasible            # prebuilt binary (Linux, macOS, Windows)
//! cargo install feasible             # or build from source
//! ```
//!
//! ## 2. Build and solve a model
//!
//! Create a [`Model`] with a [`Sense`], add variables with bounds and objective
//! coefficients, add linear constraints using normal arithmetic (`+`, `-`, `*`),
//! and call [`Model::solve`]:
//!
//! ```
//! use feasible::{Model, Options, Outcome, Sense};
//!
//! // maximize    10x + 6y + 4z
//! // subject to   x +  y +  z <= 100
//! //            10x + 4y + 5z <= 600
//! //             2x + 2y + 6z <= 300
//! //             x, y, z >= 0
//! let mut m = Model::new(Sense::Maximize);
//! let x = m.add_var(0.0.., 10.0);
//! let y = m.add_var(0.0.., 6.0);
//! let z = m.add_var(0.0.., 4.0);
//!
//! let cap = m.add_constr(x + y + z, ..=100.0);
//! m.add_constr(10.0 * x + 4.0 * y + 5.0 * z, ..=600.0);
//! m.add_constr(2.0 * x + 2.0 * y + 6.0 * z, ..=300.0);
//!
//! match m.solve(&Options::default())? {
//!     Outcome::Optimal(sol) => {
//!         assert!((sol.objective() - 2200.0 / 3.0).abs() < 1e-9);
//!         assert!((sol[x] - 100.0 / 3.0).abs() < 1e-9);
//!         assert!((sol.dual(cap).unwrap() - 10.0 / 3.0).abs() < 1e-9);
//!         assert!(sol.reduced_cost(z).unwrap() < 0.0);
//!     }
//!     Outcome::Infeasible => panic!("unexpected infeasibility"),
//!     Outcome::Unbounded => panic!("unexpected unboundedness"),
//!     Outcome::Stopped { limit, best } => panic!("stopped on {limit:?}, best={best:?}"),
//! }
//! # Ok::<(), feasible::Error>(())
//! ```
//!
//! ## 3. Bounds and expressions
//!
//! Every bound argument accepts any [`IntoBounds`] value:
//!
//! | Rust syntax | Meaning | Example |
//! |---|---|---|
//! | `..` | Free (`-∞ .. +∞`) | `m.add_var(.., 1.0)` |
//! | `a..` | Lower-bounded (`>= a`) | `m.add_var(0.0.., 1.0)` |
//! | `..=b` | Upper-bounded (`<= b`) | `m.add_constr(x + y, ..=10.0)` |
//! | `a..=b` | Ranged (`a <= · <= b`) | `m.add_int_var(0.0..=5.0, 2.0)` |
//! | `v` (`f64`) | Fixed / equality (`== v`) | `m.add_constr(x + y, 1.0)` |
//! | `(lb, ub)` | Explicit pair (may be `±f64::INFINITY`) | `m.add_var((0.0, 10.0), 1.0)` |
//!
//! For constraints built programmatically in a loop, accumulate terms into a
//! [`LinExpr`] with [`LinExpr::add_term`] (or `+=`):
//!
//! ```
//! use feasible::{LinExpr, Model, Options, Sense};
//!
//! let mut m = Model::new(Sense::Minimize);
//! let vars: Vec<_> = (0..4).map(|i| m.add_var(0.0.., (i + 1) as f64)).collect();
//!
//! let mut sum = LinExpr::new();
//! for &v in &vars {
//!     sum.add_term(v, 1.0);
//! }
//! m.add_constr(sum, 10.0); // sum(vars) == 10
//!
//! let sol = m.solve(&Options::default())?.into_optimal().unwrap();
//! assert!((sol.objective() - 10.0).abs() < 1e-9);
//! # Ok::<(), feasible::Error>(())
//! ```
//!
//! ## 4. Configuring the solver
//!
//! Start from [`Options::default()`] and chain any settings you need:
//!
//! ```
//! use std::time::Duration;
//! use feasible::{Interrupt, Options};
//!
//! let stop = Interrupt::new();
//! let opts = Options::default()
//!     .time_limit(Duration::from_secs(30))
//!     .threads(4)
//!     .mip_gap(1e-4)
//!     .interrupt(&stop);
//! assert_eq!(opts.threads, 4);
//! ```
//!
//! See [`Options`] for all controls including [`Options::on_progress`],
//! [`Options::mip_start`], [`Options::warm_start`], and [`Options::method`].
//!
//! # Common Recipes
//!
//! ## Mixed-Integer Programming (MIP)
//!
//! Use [`Model::add_int_var`] and [`Model::add_bin_var`] to declare integer and
//! binary variables:
//!
//! ```
//! use std::time::Duration;
//! use feasible::{Model, Options, Outcome, Sense};
//!
//! let mut m = Model::new(Sense::Maximize);
//! let x = m.add_bin_var(8.0);
//! let y = m.add_bin_var(5.0);
//! let z = m.add_int_var(0.0..=3.0, 3.0);
//! m.add_constr(4.0 * x + 3.0 * y + 2.0 * z, ..=7.0);
//!
//! let opts = Options::default().time_limit(Duration::from_secs(10)).mip_gap(1e-6);
//! let Outcome::Optimal(sol) = m.solve(&opts)? else { panic!() };
//! assert!((sol.objective() - 13.0).abs() < 1e-6);
//! # Ok::<(), feasible::Error>(())
//! ```
//!
//! ## Convex Quadratic & Mixed-Integer Quadratic Programming (QP / MIQP)
//!
//! Add quadratic objective terms with [`Model::add_quad_term`] (adds `coef * u * v`)
//! or [`Model::add_hessian_entry`] (adds directly to `Q[u, v]` in `0.5 * x^T Q x`):
//!
//! ```
//! use feasible::{Model, Options, Outcome, Sense};
//!
//! // minimize (x - 2)^2 + (y - 3)^2 = x^2 + y^2 - 4x - 6y + 13
//! // subject to x + y <= 4,  x, y >= 0
//! let mut m = Model::new(Sense::Minimize);
//! let x = m.add_var(0.0.., -4.0);
//! let y = m.add_var(0.0.., -6.0);
//! m.add_quad_term(x, x, 1.0);
//! m.add_quad_term(y, y, 1.0);
//! m.set_obj_offset(13.0);
//! m.add_constr(x + y, ..=4.0);
//!
//! let Outcome::Optimal(sol) = m.solve(&Options::default())? else { panic!() };
//! assert!((sol[x] - 1.5).abs() < 1e-6);
//! assert!((sol[y] - 2.5).abs() < 1e-6);
//! assert!((sol.objective() - 0.5).abs() < 1e-6);
//! # Ok::<(), feasible::Error>(())
//! ```
//!
//! ## Warm-Starting a Modified LP
//!
//! Reuse an optimal [`Basis`] via [`Options::warm_start`] when re-solving after
//! changing bounds or objective coefficients:
//!
//! ```
//! use feasible::{Model, Options, Sense};
//!
//! let mut m = Model::new(Sense::Maximize);
//! let x = m.add_var(0.0.., 3.0);
//! let y = m.add_var(0.0.., 2.0);
//! let cap = m.add_constr(x + y, ..=10.0);
//!
//! let sol1 = m.solve(&Options::default())?.into_optimal().unwrap();
//! assert!((sol1.objective() - 30.0).abs() < 1e-9);
//!
//! m.set_constr_bounds(cap, ..=12.0);
//! let opts = Options::default().warm_start(sol1.basis().unwrap().clone());
//! let sol2 = m.solve(&opts)?.into_optimal().unwrap();
//! assert!((sol2.objective() - 36.0).abs() < 1e-9);
//! # Ok::<(), feasible::Error>(())
//! ```
//!
//! ## Explaining Infeasibility (IIS)
//!
//! When [`Model::solve`] returns [`Outcome::Infeasible`], [`Model::compute_iis`]
//! isolates a minimal conflicting subset of constraints and variable bounds:
//!
//! ```
//! use feasible::{Model, Options, Sense};
//!
//! let mut m = Model::new(Sense::Minimize);
//! let x = m.add_var(0.0..=10.0, 1.0);
//! m.add_constr(x, 6.0..);
//! m.add_constr(x, ..=4.0);
//!
//! let iis = m.compute_iis(&Options::default())?.unwrap();
//! assert!(iis.minimal);
//! assert_eq!(iis.members.len(), 2);
//! # Ok::<(), feasible::Error>(())
//! ```
//!
//! ## Reading and Writing Models
//!
//! Load or save MPS (fixed or free) and CPLEX LP files — including `.gz`
//! archives — with [`Model::read`], [`Model::read_mps`], [`Model::read_lp`],
//! [`Model::write_mps`], and [`Model::write_lp`], or parse directly from text
//! with [`io::lp::parse`] and [`io::mps::parse`]:
//!
//! ```
//! use feasible::{io, Options};
//!
//! let lp = "Maximize\n  3 x + 2 y\nSubject To\n  c1: x + y <= 4\nEnd\n";
//! let m = io::lp::parse(lp)?;
//! let sol = m.solve(&Options::default())?.into_optimal().unwrap();
//! assert!((sol.objective() - 12.0).abs() < 1e-9);
//! # Ok::<(), feasible::Error>(())
//! ```
//!
//! ## Exact Rational Solving & VIPR Certificates (`exact` feature)
//!
//! With `--features exact`, `Model::solve_exact` computes an exact rational LP
//! optimum (or exact Farkas / ray certificate) verified on the unscaled model,
//! and `Model::write_certificate` emits a VIPR proof for an optimal or
//! infeasible MIP:
//!
//! ```
//! # #[cfg(feature = "exact")]
//! # {
//! use feasible::{ExactOutcome, Model, Options, Sense};
//!
//! // Exact rational LP: maximize x subject to 3x <= 1
//! let mut lp = Model::new(Sense::Maximize);
//! let x = lp.add_var(0.0.., 1.0);
//! lp.add_constr(3.0 * x, ..=1.0);
//!
//! let ExactOutcome::Optimal(sol) = lp.solve_exact(&Options::default())? else { panic!() };
//! assert_eq!(sol.objective().to_string(), "1/3");
//!
//! // VIPR proof certificate for a MIP
//! let mut mip = Model::new(Sense::Maximize);
//! let y = mip.add_int_var(0.0.., 1.0);
//! mip.add_constr(2.0 * y, ..=3.0);
//! let mut vipr = Vec::new();
//! let (_outcome, stats) = mip.write_certificate(&Options::default(), &mut vipr)?;
//! assert!(stats.derivations > 0);
//! assert!(String::from_utf8(vipr).unwrap().contains("VER "));
//! # }
//! # Ok::<(), feasible::Error>(())
//! ```
//!
//! # CLI, MCP Server & Man Pages
//!
//! The `feasible` binary provides subcommands for solving (including piped
//! stdin via `feasible -`), inspecting models (`feasible info`), explaining
//! infeasibility (`feasible iis`), converting formats (`feasible convert`),
//! generating shell completions (`feasible completions bash|zsh|fish`), and
//! running a built-in JSON-RPC 2.0 Model Context Protocol stdio server
//! (`feasible mcp`).
//!
//! Homebrew and GitHub Release archives ship four Unix man pages:
//! `feasible(1)`, `feasible-mcp(1)`, `feasible-formats(5)`, and
//! `feasible-examples(7)`.
//!
//! # Cargo Features
//!
//! | Feature | Default | Description |
//! |---|---|---|
//! | `exact` | yes | Enables adaptive LP recovery, the `exact` module, `Model::solve_exact` (exact rational LP solving & certificates), and `Model::write_certificate` (VIPR MIP proofs). |
//!
//! # Key Types
//!
//! - **Modeling**: [`Model`], [`Var`], [`Constr`], [`LinExpr`], [`Sense`], [`IntoBounds`]
//! - **Solving & results**: [`Options`], [`Outcome`], [`Solution`], [`Stats`], [`Basis`], [`BasisStatus`], [`Error`]
//! - **Control & callbacks**: [`Interrupt`], [`Progress`], [`ProgressEvent`], [`Method`], [`Branching`], [`NodeSelection`], [`Limit`]
//! - **Infeasibility & I/O**: [`Iis`], [`IisMember`], [`io`]

#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]
// Lints that fight numerical code: index loops are the clearest form for
// the dense and sparse linear-algebra kernels (several arrays share an
// index), and `!(a < b)` is deliberately true when a value is NaN.
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord, clippy::type_complexity)]

mod accum;
mod decimal;
mod error;
#[cfg(feature = "exact")]
#[cfg_attr(docsrs, doc(cfg(feature = "exact")))]
pub mod exact;
mod iis;
pub mod io;
mod lp;
mod mip;
mod model;
mod presolve;
mod problem;
mod qp;
mod simd;
mod solution;
mod solve;

/// Platform-portable monotonic time and parallelism helpers.
///
/// On native targets `Instant` is a zero-cost re-export of `std::time::Instant`.
/// On `wasm32` targets `std::time::Instant::now()` panics at runtime, so we
/// provide a zero-panic stub backed by `Duration::ZERO` and force
/// single-threaded execution (`faer::Par::Seq`, 1 worker).
pub(crate) mod time {
    #[cfg(not(target_family = "wasm"))]
    pub(crate) use std::time::Instant;

    #[cfg(target_family = "wasm")]
    mod wasm_instant {
        use std::ops::{Add, Sub};
        use std::time::Duration;

        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub(crate) struct Instant(Duration);

        #[allow(dead_code)]
        impl Instant {
            pub(crate) fn now() -> Self {
                Instant(Duration::ZERO)
            }

            pub(crate) fn elapsed(&self) -> Duration {
                Duration::ZERO
            }

            pub(crate) fn duration_since(&self, earlier: Instant) -> Duration {
                self.0.saturating_sub(earlier.0)
            }

            pub(crate) fn saturating_duration_since(&self, earlier: Instant) -> Duration {
                self.0.saturating_sub(earlier.0)
            }

            pub(crate) fn checked_add(&self, duration: Duration) -> Option<Instant> {
                self.0.checked_add(duration).map(Instant)
            }
        }

        impl Add<Duration> for Instant {
            type Output = Instant;
            fn add(self, rhs: Duration) -> Instant {
                Instant(self.0.saturating_add(rhs))
            }
        }

        impl Sub<Instant> for Instant {
            type Output = Duration;
            fn sub(self, rhs: Instant) -> Duration {
                self.0.saturating_sub(rhs.0)
            }
        }
    }

    #[cfg(target_family = "wasm")]
    pub(crate) use wasm_instant::Instant;

    #[inline]
    pub(crate) fn worker_threads(requested: usize, max_auto: usize) -> usize {
        #[cfg(target_family = "wasm")]
        {
            let _ = (requested, max_auto);
            1
        }
        #[cfg(not(target_family = "wasm"))]
        {
            match requested {
                0 => std::thread::available_parallelism().map_or(1, |p| p.get()).min(max_auto),
                t => t,
            }
        }
    }

    #[inline]
    pub(crate) fn faer_par(nt: usize, work: u64, threshold: u64) -> faer::Par {
        #[cfg(target_family = "wasm")]
        {
            let _ = (nt, work, threshold);
            faer::Par::Seq
        }
        #[cfg(not(target_family = "wasm"))]
        {
            if nt > 1 && work >= threshold { faer::Par::rayon(nt) } else { faer::Par::Seq }
        }
    }
}

pub use accum::sum_coefficients;
pub use error::Error;
#[cfg(feature = "exact")]
#[cfg_attr(docsrs, doc(cfg(feature = "exact")))]
pub use exact::{
    BigInt, BigRational, CertificateStats, ExactOutcome, ExactSolution, ExactStats, InfeasibilityCertificate,
    UnboundedCertificate, ViprClaim, ViprVerifySummary, verify_vipr,
};
pub use iis::{Iis, IisMember};
pub use lp::sensitivity::Sensitivity;
pub use model::{Constr, IntoBounds, LinExpr, Model, Sense, SosKind, Var, validate_bounds};
pub use solution::{
    Basis, BasisStatus, Branching, Interrupt, Limit, Method, NodeSelection, Options, Outcome, Progress, ProgressCallback,
    ProgressEvent, Solution, Stats, Violations,
};
pub use solve::Solver;
