//! General sparse convex quadratic programming (QP) solver.
//!
//! Solves
//!
//! ```text
//!     minimize / maximize   c^T x + 0.5 * x^T Q x + offset
//!     subject to            rl <= A x <= ru,   lb <= x <= ub
//! ```
//!
//! where `sign * Q` is positive semidefinite (`sign = +1` for minimization,
//! `-1` for maximization), using a Mehrotra predictor–corrector interior-point
//! method on the regularized symmetric quasi-definite KKT system factored with
//! sparse `L D L^T`.

mod ipm;
mod ldl;

use std::time::Instant;

use self::ipm::{QpData, QpStatus};
use crate::problem::{Problem, Sense};
use crate::solution::{Error, Options, Outcome, Solution, Stats};

const NONE: usize = usize::MAX;

/// Solve a continuous convex QP.
pub(crate) fn solve_qp(prob: &Problem, opts: &Options) -> Result<Outcome, Error> {
    if prob.has_integers() && !opts.relax_integrality {
        return Err(Error::Unsupported(
            "mixed-integer quadratic programming (MIQP) is not yet supported (set relax_integrality to solve the continuous QP relaxation)".into(),
        ));
    }
    let start = Instant::now();
    let sign = if prob.sense == Sense::Maximize { -1.0 } else { 1.0 };

    let n_orig = prob.num_vars();
    let m_orig = prob.num_constrs();

    // Map active (non-fixed) structural columns.
    let mut col_map = vec![NONE; n_orig];
    let mut n_act = 0usize;
    let mut fixed_val = vec![0.0; n_orig];
    for j in 0..n_orig {
        let col = &prob.cols[j];
        if col.lb > col.ub {
            return Ok(Outcome::Infeasible);
        }
        if col.lb == col.ub {
            fixed_val[j] = col.lb;
        } else {
            col_map[j] = n_act;
            n_act += 1;
        }
    }

    // Map active (non-free) rows; inequality/ranged rows receive a slack column.
    let mut row_map = vec![NONE; m_orig];
    let mut row_slack = vec![NONE; m_orig];
    let mut m_act = 0usize;
    let mut n_slacks = 0usize;
    for i in 0..m_orig {
        let r = &prob.rows[i];
        if r.lb > r.ub {
            return Ok(Outcome::Infeasible);
        }
        if !r.lb.is_finite() && !r.ub.is_finite() {
            continue;
        }
        row_map[i] = m_act;
        if r.lb != r.ub {
            row_slack[i] = n_act + n_slacks;
            n_slacks += 1;
        }
        m_act += 1;
    }

    let n_tot = n_act + n_slacks;
    let mut b = vec![0.0; m_act];
    let mut c = vec![0.0; n_tot];
    let mut lb = vec![f64::NEG_INFINITY; n_tot];
    let mut ub = vec![f64::INFINITY; n_tot];

    // Row RHS for equality rows and bounds for slack variables.
    for i in 0..m_orig {
        let ri = row_map[i];
        if ri == NONE {
            continue;
        }
        let r = &prob.rows[i];
        if r.lb == r.ub {
            b[ri] = r.lb;
        } else {
            let s = row_slack[i];
            lb[s] = r.lb;
            ub[s] = r.ub;
        }
    }

    // Substitute fixed variables into `b`, and build active columns of `A`.
    let mut cols_a: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_tot];
    for j in 0..n_orig {
        let col = &prob.cols[j];
        let mj = col_map[j];
        if mj == NONE {
            let fv = fixed_val[j];
            if fv != 0.0 {
                for &(i, a) in &col.coefs {
                    let ri = row_map[i];
                    if ri != NONE {
                        b[ri] -= a * fv;
                    }
                }
            }
        } else {
            c[mj] = sign * col.obj;
            lb[mj] = col.lb;
            ub[mj] = col.ub;
            for &(i, a) in &col.coefs {
                let ri = row_map[i];
                if ri != NONE && a != 0.0 {
                    cols_a[mj].push((ri, a));
                }
            }
        }
    }
    for i in 0..m_orig {
        let s = row_slack[i];
        if s != NONE {
            cols_a[s].push((row_map[i], -1.0));
        }
    }

    // Build active upper-triangular `Q` and fold fixed-variable cross-terms into `c`.
    let mut q_act: Vec<(usize, usize, f64)> = Vec::new();
    for &(i, j, qv) in &prob.quad {
        let sq = sign * qv;
        if sq == 0.0 {
            continue;
        }
        match (col_map[i], col_map[j]) {
            (mi, mj) if mi != NONE && mj != NONE => {
                let (a, b_idx) = if mi <= mj { (mi, mj) } else { (mj, mi) };
                q_act.push((a, b_idx, sq));
            }
            (mi, NONE) if mi != NONE => {
                c[mi] += sq * fixed_val[j];
            }
            (NONE, mj) if mj != NONE => {
                c[mj] += sq * fixed_val[i];
            }
            _ => {}
        }
    }

    // Verify convexity on the active (non-fixed) variable space: cross-terms
    // involving fixed variables were folded into the linear objective above.
    if !ldl::is_psd(n_act, &q_act, 1.0) {
        return Err(Error::Unsupported("quadratic objective is not convex (Hessian is not positive semidefinite)".into()));
    }

    // Pack `cols_a` into CSC.
    let mut cp = Vec::with_capacity(n_tot + 1);
    let mut ri = Vec::new();
    let mut cv = Vec::new();
    cp.push(0);
    for col in &cols_a {
        for &(r, a) in col {
            ri.push(r);
            cv.push(a);
        }
        cp.push(ri.len());
    }

    let data = QpData { m: m_act, n: n_tot, cp, ri, cv, b, c, q: q_act, lb, ub };
    let res = ipm::run(&data, opts.time_limit, opts.iteration_limit, opts.interrupt.as_ref(), opts.verbose);

    match res.status {
        QpStatus::Optimal => {
            let mut x = vec![0.0; n_orig];
            for j in 0..n_orig {
                let mj = col_map[j];
                x[j] = if mj == NONE { fixed_val[j] } else { res.x[mj].clamp(prob.cols[j].lb, prob.cols[j].ub) };
            }
            let mut duals = vec![0.0; m_orig];
            for i in 0..m_orig {
                let ri = row_map[i];
                if ri != NONE {
                    duals[i] = sign * res.y[ri];
                }
            }
            // Reduced costs: rc_j = (c + Q x - A^T y)_j in user sense.
            let grad = prob.eval_gradient(&x);
            let mut reduced_costs = vec![0.0; n_orig];
            for j in 0..n_orig {
                let mut rc = grad[j];
                for &(i, a) in &prob.cols[j].coefs {
                    rc -= a * duals[i];
                }
                reduced_costs[j] = rc;
            }
            let objective = prob.eval_objective(&x);
            let activities = prob.eval_activities(&x);
            let stats = Stats { iterations: res.iterations, nodes: 0, solve_time: start.elapsed(), best_bound: objective };
            Ok(Outcome::Optimal(Solution {
                objective,
                x,
                activities,
                duals: Some(duals),
                reduced_costs: Some(reduced_costs),
                basis: None,
                certified: None,
                stats,
            }))
        }
        QpStatus::Infeasible => Ok(Outcome::Infeasible),
        QpStatus::Unbounded => Ok(Outcome::Unbounded),
        QpStatus::Stopped(limit) => Ok(Outcome::Stopped { limit, best: None }),
        QpStatus::Numerical => Err(Error::Numerical("QP interior-point solver failed to converge".into())),
    }
}
