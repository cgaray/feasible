//! Interior point (barrier) method with crossover.
//!
//! The scaled internal LP (`[I -A] x = 0`, `lb <= x <= ub`) is converted to
//!
//! ```text
//!     minimize c^T x   subject to   A x = b,   l <= x <= u
//! ```
//!
//! where fixed columns are substituted out, free and empty rows are dropped,
//! and every remaining inequality row `i` gets a slack column `-e_i` with
//! the row's bounds. That problem is solved with Mehrotra's
//! predictor–corrector method (Mehrotra, "On the implementation of a
//! primal-dual interior point method", SIAM J. Optim. 2, 1992) plus
//! Gondzio's multiple centrality correctors (Gondzio, "Multiple centrality
//! corrections in a primal-dual method for linear programming", Comput.
//! Optim. Appl. 6, 1996), using the bounded-variable formulation of Lustig,
//! Marsten & Shanno ("Computational experience with a primal-dual interior
//! point method for linear programming", Linear Algebra Appl. 152, 1991)
//! with primal–dual regularization (Altman & Gondzio, "Regularized
//! symmetric indefinite systems in interior point methods for linear and
//! quadratic optimization", Optim. Methods Softw. 11, 1999). The normal
//! equations are solved with a supernodal Cholesky factorization on an
//! approximate minimum degree ordering.
//!
//! The interior solution is then converted to an optimal basis by crossover
//! (Megiddo, "On finding primal- and dual-optimal bases", ORSA J. Comput. 3,
//! 1991; Bixby & Saltzman, "Recovering an optimal LP basis from an interior
//! point solution", Oper. Res. Lett. 15, 1994) and finished with the dual
//! simplex engine, so the result carries a valid basis.

#![allow(clippy::needless_range_loop)]

mod amd;
mod chol;
pub(crate) mod crossover;
#[allow(clippy::module_inception)] // the IPM iteration itself; mod.rs is the driver
mod ipm;
mod normal;

use std::time::Instant;

use crate::engine::{Engine, Stop as EStop};
use crate::lpdata::LpData;
use crate::simplex::{LpParams, LpResult, LpStatus};
use crate::solution::Error;

const NONE: usize = usize::MAX;

/// The LP in interior-point form `min c^T x, A x = b, l <= x <= u`.
pub(crate) struct Problem {
    pub m: usize,
    pub n: usize,
    // column-wise
    pub cp: Vec<usize>,
    pub ri: Vec<usize>,
    pub cv: Vec<f64>,
    // row-wise
    pub rp: Vec<usize>,
    pub ci: Vec<usize>,
    pub rv: Vec<f64>,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub l: Vec<f64>,
    pub u: Vec<f64>,
    /// Interior-point variable of each internal column (`NONE` if fixed).
    col_var: Vec<usize>,
    /// Interior-point row of each internal row (`NONE` if dropped).
    row_of: Vec<usize>,
}

impl Problem {
    /// Build from the internal LP; `None` if some bounds are inconsistent.
    fn new(data: &LpData, lb: &[f64], ub: &[f64]) -> Option<Problem> {
        let (m0, n0) = (data.m, data.n);
        if (0..m0 + n0).any(|k| !(lb[k] <= ub[k]) || lb[k] == f64::INFINITY || ub[k] == f64::NEG_INFINITY) {
            return None;
        }
        let mut contrib = vec![0.0; m0];
        let mut cnt = vec![0usize; m0];
        let mut col_var = vec![NONE; n0];
        let mut nv = 0;
        for j in 0..n0 {
            let (l, u) = (lb[m0 + j], ub[m0 + j]);
            if l == u {
                for p in data.col_start[j]..data.col_start[j + 1] {
                    contrib[data.row_idx[p]] += data.vals[p] * l;
                }
            } else {
                col_var[j] = nv;
                nv += 1;
                for p in data.col_start[j]..data.col_start[j + 1] {
                    if data.vals[p] != 0.0 {
                        cnt[data.row_idx[p]] += 1;
                    }
                }
            }
        }
        let mut row_of = vec![NONE; m0];
        let mut m = 0;
        for i in 0..m0 {
            let free = lb[i] == f64::NEG_INFINITY && ub[i] == f64::INFINITY;
            if cnt[i] > 0 && !free {
                row_of[i] = m;
                m += 1;
            }
        }
        let n_struct = nv;
        let mut b = vec![0.0; m];
        let mut l = Vec::new();
        let mut u = Vec::new();
        let mut c = Vec::new();
        for j in 0..n0 {
            if col_var[j] != NONE {
                l.push(lb[m0 + j]);
                u.push(ub[m0 + j]);
                c.push(data.c[m0 + j]);
            }
        }
        // columns
        let mut cp = vec![0usize];
        let mut ri = Vec::new();
        let mut cv = Vec::new();
        for j in 0..n0 {
            if col_var[j] == NONE {
                continue;
            }
            for p in data.col_start[j]..data.col_start[j + 1] {
                let r = row_of[data.row_idx[p]];
                if r != NONE && data.vals[p] != 0.0 {
                    ri.push(r);
                    cv.push(data.vals[p]);
                }
            }
            cp.push(ri.len());
        }
        let mut nslack = 0;
        for i in 0..m0 {
            let r = row_of[i];
            if r == NONE {
                continue;
            }
            if lb[i] == ub[i] {
                b[r] = lb[i] - contrib[i];
            } else {
                b[r] = -contrib[i];
                ri.push(r);
                cv.push(-1.0);
                cp.push(ri.len());
                l.push(lb[i]);
                u.push(ub[i]);
                c.push(0.0);
                nslack += 1;
            }
        }
        let n = n_struct + nslack;
        // row-wise copy
        let mut rp = vec![0usize; m + 1];
        for &r in &ri {
            rp[r + 1] += 1;
        }
        for i in 0..m {
            rp[i + 1] += rp[i];
        }
        let mut pos = rp.clone();
        let mut ci = vec![0; ri.len()];
        let mut rv = vec![0.0; ri.len()];
        for j in 0..n {
            for q in cp[j]..cp[j + 1] {
                let r = ri[q];
                ci[pos[r]] = j;
                rv[pos[r]] = cv[q];
                pos[r] += 1;
            }
        }
        Some(Problem { m, n, cp, ri, cv, rp, ci, rv, b, c, l, u, col_var, row_of })
    }
}

/// Solve an LP with the barrier method followed by crossover.
/// Compute an interior point of the optimal face (without crossover) in
/// model-column space, capped by a tight time/fill-in budget. Returns `None`
/// if the normal-equations factor is too large or IPM does not converge cleanly.
pub(crate) fn interior_point(
    data: &LpData,
    col_lb: &[f64],
    col_ub: &[f64],
    params: &LpParams,
    max_secs: f64,
) -> Option<Vec<f64>> {
    let (m0, n0) = (data.m, data.n);
    let mut lb = data.lb.clone();
    let mut ub = data.ub.clone();
    lb[m0..].copy_from_slice(col_lb);
    ub[m0..].copy_from_slice(col_ub);
    let prob = Problem::new(data, &lb, &ub)?;
    if prob.m == 0 || prob.n == 0 || !(0..prob.n).any(|j| prob.l[j].is_finite() || prob.u[j].is_finite()) {
        return None;
    }
    let dl = Instant::now() + std::time::Duration::from_secs_f64(max_secs);
    let dl = params.deadline.map_or(dl, |d| d.min(dl));
    let mut p = params.clone();
    p.deadline = Some(dl);
    // Set an interrupt flag so ipm::run aborts immediately if normal-equations fill is huge.
    let dummy_int = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    if p.interrupt.is_none() {
        p.interrupt = Some(dummy_int);
    }
    let res = ipm::run(&prob, &p, false);
    if !matches!(res.status, ipm::Status::Optimal | ipm::Status::Imprecise) {
        return None;
    }
    let mut x_model = vec![0.0; n0];
    for j in 0..n0 {
        let xv = if prob.col_var[j] != NONE { res.x[prob.col_var[j]] } else { lb[m0 + j] };
        if !xv.is_finite() {
            return None;
        }
        x_model[j] = xv * data.col_scale[j];
    }
    Some(x_model)
}

pub(crate) fn solve(data: &LpData, params: &LpParams, col_bounds: Option<(&[f64], &[f64])>) -> Result<LpResult, Error> {
    let start = Instant::now();
    let (m0, n0) = (data.m, data.n);
    let mut lb = data.lb.clone();
    let mut ub = data.ub.clone();
    if let Some((l, u)) = col_bounds {
        lb[m0..].copy_from_slice(l);
        ub[m0..].copy_from_slice(u);
    }
    let verbose = std::env::var_os("FEASIBLE_IPM_DEBUG").is_some();
    let prob = Problem::new(data, &lb, &ub);
    let run = match &prob {
        Some(p) if p.m > 0 && p.n > 0 && (0..p.n).any(|j| p.l[j].is_finite() || p.u[j].is_finite()) => {
            Some(ipm::run(p, params, verbose))
        }
        _ => None,
    };
    let Some(res) = run else {
        return simplex(data, params, col_bounds, None, 0);
    };
    let p = prob.as_ref().unwrap();
    if verbose {
        eprintln!("ipm: {:?} after {} iterations, {:.3}s", res.status, res.iterations, start.elapsed().as_secs_f64());
    }
    if res.status == ipm::Status::Abandoned {
        // Racing: step aside and leave memory bandwidth to simplex rather than
        // launching PDLP, which is also memory-bound and competes for bandwidth.
        return Err(crate::Error::Numerical("barrier abandoned: normal-equations factor too large".into()));
    }
    if res.status == ipm::Status::TimeLimit {
        return Ok(LpResult {
            status: LpStatus::TimeLimit,
            obj: f64::NAN,
            x: vec![0.0; m0 + n0],
            d: vec![0.0; m0 + n0],
            stat: (0..m0 + n0)
                .map(|k| {
                    if k < m0 {
                        crate::solution::BasisStatus::Basic
                    } else {
                        crate::simplex::nonbasic_status(lb[k], ub[k], crate::solution::BasisStatus::AtLower)
                    }
                })
                .collect(),
            iterations: res.iterations as u64,
        });
    }
    if res.status == ipm::Status::Failed {
        let r = simplex(data, params, col_bounds, None, res.iterations as u64);
        if verbose && let Ok(r) = &r {
            eprintln!("simplex fallback: {:?}", r.status);
        }
        return r;
    }
    // map to the internal space
    let mut x = vec![0.0; m0 + n0];
    for j in 0..n0 {
        x[m0 + j] = match p.col_var[j] {
            NONE => lb[m0 + j],
            v => res.x[v],
        };
    }
    for j in 0..n0 {
        let v = x[m0 + j];
        if v != 0.0 {
            for q in data.col_start[j]..data.col_start[j + 1] {
                x[data.row_idx[q]] += data.vals[q] * v;
            }
        }
    }
    let mut y = vec![0.0; m0];
    for i in 0..m0 {
        if p.row_of[i] != NONE {
            y[i] = res.y[p.row_of[i]];
        }
    }
    let mut d = vec![0.0; m0 + n0];
    d[..m0].copy_from_slice(&y);
    for j in 0..n0 {
        let mut s = data.c[m0 + j];
        for q in data.col_start[j]..data.col_start[j + 1] {
            s -= data.vals[q] * y[data.row_idx[q]];
        }
        d[m0 + j] = s;
    }
    let t1 = Instant::now();
    let basis = crossover::crossover(data, &lb, &ub, &x, &d, params, verbose);
    if verbose {
        eprintln!("crossover: {:.3}s", t1.elapsed().as_secs_f64());
    }
    let r = simplex(data, params, col_bounds, Some(&basis), res.iterations as u64);
    if verbose && let Ok(r) = &r {
        eprintln!("simplex clean-up: {:?}, {} iterations total, {:.3}s", r.status, r.iterations, start.elapsed().as_secs_f64());
    }
    r
}

/// Run the dual simplex engine, optionally from a starting basis.
fn simplex(
    data: &LpData,
    params: &LpParams,
    col_bounds: Option<(&[f64], &[f64])>,
    basis: Option<&[crate::solution::BasisStatus]>,
    extra_iterations: u64,
) -> Result<LpResult, Error> {
    let mut e = Engine::new(data, params, crate::lu::LuFactor::new(), col_bounds, basis);
    // From a crossover basis, cost perturbation (enabled by an infinite
    // cutoff) does more harm than good: the basis is nearly optimal.
    let cutoff = if basis.is_some() { f64::MAX } else { f64::INFINITY };
    let status = match e.run(cutoff) {
        Ok(LpStatus::Cutoff) => LpStatus::Optimal,
        Ok(s) => s,
        Err(EStop::IterationLimit) => LpStatus::IterationLimit,
        Err(EStop::TimeLimit) => LpStatus::TimeLimit,
        Err(EStop::Numerical) => {
            return Err(Error::Numerical("no acceptable pivot in the dual simplex".into()));
        }
    };
    if std::env::var_os("FEASIBLE_DEBUG").is_some() {
        eprintln!("engine: {status:?} iterations={} {:?}", e.iterations(), e.diag);
        eprintln!("final: {}", e.quality());
    }
    let mut r = e.into_result(status);
    r.iterations += extra_iterations;
    Ok(r)
}
