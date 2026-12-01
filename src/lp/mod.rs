//! LP solver stack: internal representation, LU factorization, dual/primal
//! simplex engines, barrier (IPM), PDLP, crossover, and dual bound certification.

mod basis;
pub(crate) mod certify;
mod crossover;
pub(crate) mod data;
pub(crate) mod engine;
mod ipm;
#[allow(dead_code)]
pub(crate) mod lu;
pub(crate) mod params;
mod pdlp;
mod primal;

pub(crate) use data::LpData;
pub(crate) use engine::{Engine, Stop};
pub(crate) use ipm::chol::{Symbolic, resolve_threads};
pub(crate) use lu::LuFactor;
pub(crate) use params::{LpParams, LpResult, LpStatus};

use crate::solution::{BasisStatus as VarStatus, Error, Method};

/// Solve an LP.
///
/// * `col_bounds` optionally overrides structural bounds (branch-and-bound).
/// * `basis` is an optional warm-start basis in internal order.
/// * `cutoff`: the dual simplex stops once it proves `c^T x > cutoff`.
pub(crate) fn solve_lp(
    data: &LpData,
    params: &LpParams,
    col_bounds: Option<(&[f64], &[f64])>,
    basis: Option<&[VarStatus]>,
    cutoff: f64,
) -> Result<LpResult, Error> {
    if params.method == Method::Barrier && basis.is_none() && cutoff == f64::INFINITY {
        return ipm::solve(data, params, col_bounds);
    }
    if params.method == Method::Pdlp && basis.is_none() && cutoff == f64::INFINITY {
        return pdlp::solve(data, params, col_bounds);
    }
    if matches!(params.method, Method::Auto | Method::Barrier | Method::Pdlp) {
        let mut e = Engine::new(data, params, LuFactor::new(), col_bounds, basis);
        let status = match e.run(cutoff) {
            Ok(s) => s,
            Err(Stop::IterationLimit) => LpStatus::IterationLimit,
            Err(Stop::TimeLimit) => LpStatus::TimeLimit,
            Err(Stop::Numerical) => {
                if std::env::var_os("FEASIBLE_DEBUG").is_some() {
                    eprintln!("engine: Numerical iterations={} {:?}", e.iterations(), e.diag);
                    eprintln!("final: {}", e.quality());
                }
                return Err(Error::Numerical("no acceptable pivot in the dual simplex".into()));
            }
        };
        if std::env::var_os("FEASIBLE_DEBUG").is_some() {
            eprintln!("engine: {status:?} iterations={} {:?}", e.iterations(), e.diag);
            eprintln!("final: {}", e.quality());
        }
        return Ok(e.into_result(status));
    }
    primal::solve_primal(data, params, col_bounds, basis, cutoff)
}
