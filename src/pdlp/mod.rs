//! First-order LP solver: restarted Halpern PDHG ("PDLP") with crossover.
//!
//! The internal LP (`[I -A] x = 0`, `lb <= x <= ub`, see
//! [`crate::lpdata`]) is solved in the form
//! `min c^T x, lb_R <= A x <= ub_R, lb_S <= x <= ub_S` by the primal–dual
//! hybrid gradient method (Chambolle & Pock, "A first-order primal-dual
//! algorithm for convex problems with applications to imaging", J. Math.
//! Imaging Vis. 40, 2011) with the enhancements of PDLP (Applegate et al.,
//! "Practical large-scale linear programming using primal-dual hybrid
//! gradient", NeurIPS 2021): Ruiz and Pock–Chambolle diagonal
//! preconditioning, objective/bound rescaling (Lu & Yang, "cuPDLP.jl",
//! 2023), adaptive restarts (Applegate, Hinder, Lu & Lubin, "Faster
//! first-order primal-dual methods for linear programming using restarts
//! and sharpness", Math. Program. 201, 2023) and primal weight balancing.
//! The iteration is the reflected restarted Halpern scheme (Lu & Yang,
//! "Restarted Halpern PDHG for linear programming", 2024), which converges
//! linearly on LPs (sharpness) with a constant step `0.99 / ||K||_2`; the
//! restart metric is the fixed-point residual in the PDHG norm.
//! Infeasibility is read off the iterate differences (Applegate, Lu, Lubin
//! & Hinder, "Infeasibility detection with primal-dual hybrid gradient for
//! large-scale linear programming", SIAM J. Optim. 34, 2024).
//!
//! The approximate primal–dual point is handed to the barrier's crossover
//! and finished with the dual simplex, so the result is an exact optimal
//! basis; if PDHG stops early (iteration limit) the best point found is
//! crossed over anyway, and problems PDHG cannot handle go to the simplex.

#![allow(clippy::needless_range_loop)]

#[path = "../ipm/crossover.rs"]
mod crossover;
mod pdhg;
mod pool;

use std::time::Instant;

use crate::engine::{Engine, Stop as EStop};
use crate::lpdata::LpData;
use crate::simplex::{LpParams, LpResult, LpStatus};
use crate::solution::{BasisStatus, SolveError};

/// Matrix non-zeros per thread below which extra threads do not pay off.
const NNZ_PER_THREAD: usize = 50_000;
/// Default thread cap: the kernels are memory bound, and every iteration
/// has two fork–join barriers, which suffer badly from oversubscription.
const MAX_THREADS: usize = 8;
/// Relative KKT tolerance at which PDHG hands over to crossover. The
/// crossover and simplex clean-up make the final answer exact anyway; on
/// the Kennington / MIPLIB-relaxation set 1e-6 needed 15–80% fewer PDHG
/// iterations than 1e-8 without making the crossover noticeably longer.
const EPS: f64 = 1e-6;

fn env_f64(name: &str) -> Option<f64> {
    std::env::var(name).ok().and_then(|s| s.parse().ok())
}

/// Solve an LP with restarted PDHG followed by crossover.
pub(crate) fn solve(
    data: &LpData,
    params: &LpParams,
    col_bounds: Option<(&[f64], &[f64])>,
) -> Result<LpResult, SolveError> {
    let start = Instant::now();
    let (m, n) = (data.m, data.n);
    let mut lb = data.lb.clone();
    let mut ub = data.ub.clone();
    if let Some((l, u)) = col_bounds {
        lb[m..].copy_from_slice(l);
        ub[m..].copy_from_slice(u);
    }
    let verbose = params.verbose || std::env::var_os("GLPK_RS_PDLP_DEBUG").is_some();
    let nnz = data.vals.len();
    let unsupported = m == 0
        || n == 0
        || nnz == 0
        || (0..m + n).any(|k| lb[k] > ub[k] || lb[k] == f64::INFINITY || ub[k] == f64::NEG_INFINITY)
        || data.c[..m].iter().any(|&c| c != 0.0);
    if unsupported {
        return simplex(data, params, col_bounds, None, 0);
    }
    let prob = pdhg::Prob::new(
        m,
        n,
        &data.col_start,
        &data.row_idx,
        &data.vals,
        &data.c[m..],
        &lb[..m],
        &ub[..m],
        &lb[m..],
        &ub[m..],
        10,
    );
    let avail = match params.threads {
        0 => std::thread::available_parallelism().map_or(1, |p| p.get()).min(MAX_THREADS),
        t => t,
    };
    let threads = env_f64("GLPK_RS_PDLP_THREADS")
        .map(|t| t as usize)
        .unwrap_or_else(|| (nnz / NNZ_PER_THREAD).clamp(1, avail));
    let set = pdhg::Settings {
        eps: env_f64("GLPK_RS_PDLP_EPS").unwrap_or(EPS),
        eps_infeas: 1e-8,
        max_iter: env_f64("GLPK_RS_PDLP_MAX_ITER").map_or(params.iteration_limit.min(1_000_000), |v| v as u64),
        deadline: params.deadline,
        interrupt: params.interrupt.clone(),
        reflect: env_f64("GLPK_RS_PDLP_REFLECT").unwrap_or(1.0),
        check_every: 64,
        theta: env_f64("GLPK_RS_PDLP_THETA").unwrap_or(0.5),
        beta: [
            env_f64("GLPK_RS_PDLP_BSUF").unwrap_or(0.2),
            env_f64("GLPK_RS_PDLP_BNEC").unwrap_or(0.8),
            env_f64("GLPK_RS_PDLP_BART").unwrap_or(0.36),
        ],
        verbose,
    };
    if verbose {
        eprintln!("pdlp: {m} rows, {n} columns, {nnz} non-zeros, {threads} threads, setup {:.3}s", start.elapsed().as_secs_f64());
    }
    let out = pdhg::run(&prob, &set, threads);
    drop(prob);
    let iters = out.iterations;
    if verbose {
        eprintln!(
            "pdlp: {:?}, {iters} iterations, {} restarts, relative KKT {:.1e}/{:.1e}/{:.1e}, {:.3}s",
            out.status,
            out.restarts,
            out.kkt[0],
            out.kkt[1],
            out.kkt[2],
            start.elapsed().as_secs_f64()
        );
    }
    match out.status {
        pdhg::Status::TimeLimit => {
            return Ok(LpResult {
                status: LpStatus::TimeLimit,
                obj: f64::NAN,
                x: vec![0.0; m + n],
                d: vec![0.0; m + n],
                stat: slack_basis(m, &lb, &ub),
                iterations: iters,
            });
        }
        pdhg::Status::PrimalInfeasible | pdhg::Status::DualInfeasible => {
            let status =
                if out.status == pdhg::Status::PrimalInfeasible { LpStatus::Infeasible } else { LpStatus::Unbounded };
            return Ok(LpResult {
                status,
                obj: f64::NAN,
                x: vec![0.0; m + n],
                d: vec![0.0; m + n],
                stat: slack_basis(m, &lb, &ub),
                iterations: iters,
            });
        }
        pdhg::Status::Optimal | pdhg::Status::IterationLimit => {}
    }
    // map to the internal space: rows are the activities of the columns
    let mut x = vec![0.0; m + n];
    for j in 0..n {
        let v = out.x[j].clamp(lb[m + j], ub[m + j]);
        x[m + j] = v;
        if v != 0.0 {
            for q in data.col_start[j]..data.col_start[j + 1] {
                x[data.row_idx[q]] += data.vals[q] * v;
            }
        }
    }
    let mut d = vec![0.0; m + n];
    d[..m].copy_from_slice(&out.y);
    for j in 0..n {
        let mut s = data.c[m + j];
        for q in data.col_start[j]..data.col_start[j + 1] {
            s -= data.vals[q] * out.y[data.row_idx[q]];
        }
        d[m + j] = s;
    }
    let t1 = Instant::now();
    let basis = crossover::crossover(data, &lb, &ub, &x, &d, params, verbose);
    if verbose {
        eprintln!("pdlp: crossover {:.3}s", t1.elapsed().as_secs_f64());
    }
    let r = simplex(data, params, col_bounds, Some(&basis), iters);
    if verbose && let Ok(r) = &r {
        eprintln!(
            "pdlp: simplex clean-up {:?}, {} iterations total, {:.3}s",
            r.status,
            r.iterations,
            start.elapsed().as_secs_f64()
        );
    }
    r
}

fn slack_basis(m: usize, lb: &[f64], ub: &[f64]) -> Vec<BasisStatus> {
    (0..lb.len())
        .map(|k| {
            if k < m {
                BasisStatus::Basic
            } else {
                crate::simplex::nonbasic_status(lb[k], ub[k], BasisStatus::AtLower)
            }
        })
        .collect()
}

/// Run the dual simplex engine, optionally from a starting basis.
fn simplex(
    data: &LpData,
    params: &LpParams,
    col_bounds: Option<(&[f64], &[f64])>,
    basis: Option<&[BasisStatus]>,
    extra_iterations: u64,
) -> Result<LpResult, SolveError> {
    let mut e = Engine::new(data, params, crate::lu::LuFactor::new(), col_bounds, basis);
    // from a crossover basis, cost perturbation does more harm than good
    let cutoff = if basis.is_some() { f64::MAX } else { f64::INFINITY };
    let status = match e.run(cutoff) {
        Ok(LpStatus::Cutoff) => LpStatus::Optimal,
        Ok(s) => s,
        Err(EStop::IterationLimit) => LpStatus::IterationLimit,
        Err(EStop::TimeLimit) => LpStatus::TimeLimit,
        Err(EStop::Numerical) => {
            return Err(SolveError::Numerical("no acceptable pivot in the dual simplex".into()));
        }
    };
    let mut r = e.into_result(status);
    r.iterations += extra_iterations;
    Ok(r)
}
