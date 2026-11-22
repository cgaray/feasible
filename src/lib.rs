//! A fast, pure-Rust linear and mixed-integer programming solver.
//!
//! ```
//! use feasible::{Model, Options, Outcome, Sense};
//!
//! // maximize 10x + 6y + 4z
//! // subject to  x +  y +  z <= 100
//! //            10x + 4y + 5z <= 600
//! //             2x + 2y + 6z <= 300,   x, y, z >= 0
//! let mut m = Model::new(Sense::Maximize);
//! let x = m.add_var(0.0.., 10.0);
//! let y = m.add_var(0.0.., 6.0);
//! let z = m.add_var(0.0.., 4.0);
//! let p = m.add_constr(x + y + z, ..=100.0);
//! m.add_constr(10.0 * x + 4.0 * y + 5.0 * z, ..=600.0);
//! m.add_constr(2.0 * x + 2.0 * y + 6.0 * z, ..=300.0);
//!
//! let Outcome::Optimal(sol) = m.solve(&Default::default()).unwrap() else { panic!() };
//! assert!((sol.objective() - 2200.0 / 3.0).abs() < 1e-9);
//! assert!((sol.dual(p).unwrap() - 10.0 / 3.0).abs() < 1e-9);
//! ```
//!
//! With the `exact` cargo feature, `Model::solve_exact` returns the exact
//! rational optimum of an LP (or exact infeasibility / unboundedness
//! certificates), taking every `f64` of the model as the rational it
//! represents.

// Lints that fight numerical code: index loops are the clearest form for
// the dense and sparse linear-algebra kernels (several arrays share an
// index), and `!(a < b)` is deliberately true when a value is NaN.
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord, clippy::type_complexity)]

mod basis;
mod certify;
mod cuts;
mod engine;
mod error;
#[cfg(feature = "exact")]
pub mod exact;
mod fj;
mod iis;
pub mod io;
mod ipm;
mod lattice;
mod lpdata;
#[allow(dead_code)]
mod lu;
pub mod mcp;
mod mip;
mod mip_presolve;
mod model;
mod pdlp;
mod presolve;
mod simd;
mod simplex;
mod solution;
mod solve;
mod symmetry;

pub use error::Error;
#[cfg(feature = "exact")]
pub use exact::{
    BigInt, BigRational, CertificateStats, ExactOutcome, ExactSolution, ExactStats, InfeasibilityCertificate,
    UnboundedCertificate,
};
pub use iis::{Iis, IisMember};
pub use model::{Constr, IntoBounds, LinExpr, Model, Sense, Var};
pub use solution::{
    Basis, BasisStatus, Branching, Interrupt, Limit, Method, NodeSelection, Options, Outcome, Progress, ProgressCallback,
    ProgressEvent, Solution, Stats,
};
