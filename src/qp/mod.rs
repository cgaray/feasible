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

/// Round a positive scale factor to the nearest power of two (clamped to
/// avoid overflow/underflow) so scaling introduces zero mantissa round-off.
fn pow2_scale(v: f64) -> f64 {
    if !v.is_finite() || v <= 0.0 {
        return 1.0;
    }
    let exp = v.log2().round().clamp(-30.0, 30.0) as i32;
    2.0_f64.powi(exp)
}

/// Ruiz power-of-two equilibration on `(A, b, c, Q, lb, ub)`:
///
/// Transforms `x = D_c x_hat`, `y = (D_r / gamma) y_hat` so that every row of
/// `A_hat = D_r A D_c`, every column of `[A_hat; Q_hat]`, and the objective
/// `[c_hat, Q_hat]` have infinity-norm near 1 while preserving `Q_hat >= 0`.
/// Returns `(dc, dr, gamma)`.
fn equilibrate(data: &mut QpData) -> (Vec<f64>, Vec<f64>, f64) {
    let (m, n) = (data.m, data.n);
    let mut dc = vec![1.0; n];
    let mut dr = vec![1.0; m];
    if n == 0 {
        return (dc, dr, 1.0);
    }
    let mut r_inf = vec![0.0f64; m];
    let mut c_inf = vec![0.0f64; n];
    for _ in 0..10 {
        r_inf.fill(0.0);
        c_inf.fill(0.0);
        for j in 0..n {
            for k in data.cp[j]..data.cp[j + 1] {
                let a = data.cv[k].abs();
                let i = data.ri[k];
                if a > r_inf[i] {
                    r_inf[i] = a;
                }
                if a > c_inf[j] {
                    c_inf[j] = a;
                }
            }
        }
        // Q scales quadratically with column scales (s_i * s_j * Q_ij), so its
        // linear-equivalent column norm is sqrt(|Q_ij|).
        for &(i, j, q) in &data.q {
            let qa = q.abs().sqrt();
            if qa > c_inf[i] {
                c_inf[i] = qa;
            }
            if qa > c_inf[j] {
                c_inf[j] = qa;
            }
        }
        let mut changed = false;
        for i in 0..m {
            if r_inf[i] > 0.0 {
                let s = pow2_scale(1.0 / r_inf[i].sqrt());
                if s != 1.0 {
                    dr[i] *= s;
                    data.b[i] *= s;
                    changed = true;
                }
                r_inf[i] = s;
            } else {
                r_inf[i] = 1.0;
            }
        }
        for j in 0..n {
            if c_inf[j] > 0.0 {
                let s = pow2_scale(1.0 / c_inf[j].sqrt());
                if s != 1.0 {
                    dc[j] *= s;
                    data.c[j] *= s;
                    if data.lb[j].is_finite() {
                        data.lb[j] /= s;
                    }
                    if data.ub[j].is_finite() {
                        data.ub[j] /= s;
                    }
                    changed = true;
                }
                c_inf[j] = s;
            } else {
                c_inf[j] = 1.0;
            }
        }
        if !changed {
            break;
        }
        for j in 0..n {
            let sj = c_inf[j];
            for k in data.cp[j]..data.cp[j + 1] {
                data.cv[k] *= r_inf[data.ri[k]] * sj;
            }
        }
        for &mut (i, j, ref mut q) in &mut data.q {
            *q *= c_inf[i] * c_inf[j];
        }
    }
    // Objective scaling `gamma`: bring max(|c|_inf, |Q|_inf) near 1 after equilibration.
    let mut obj_inf = 0.0f64;
    for &cj in &data.c {
        obj_inf = obj_inf.max(cj.abs());
    }
    for &(_, _, q) in &data.q {
        obj_inf = obj_inf.max(q.abs());
    }
    let gamma = if obj_inf > 0.0 { pow2_scale(1.0 / obj_inf) } else { 1.0 };
    if gamma != 1.0 {
        for cj in &mut data.c {
            *cj *= gamma;
        }
        for &mut (_, _, ref mut q) in &mut data.q {
            *q *= gamma;
        }
    }
    (dc, dr, gamma)
}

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

    let mut data = QpData { m: m_act, n: n_tot, cp, ri, cv, b, c, q: q_act, lb, ub };
    let (dc, dr, gamma) = equilibrate(&mut data);
    let res = ipm::run(&data, opts.time_limit, opts.iteration_limit, opts.interrupt.as_ref(), opts.verbose);

    match res.status {
        QpStatus::Optimal => {
            let mut x = vec![0.0; n_orig];
            for j in 0..n_orig {
                let mj = col_map[j];
                x[j] = if mj == NONE { fixed_val[j] } else { (dc[mj] * res.x[mj]).clamp(prob.cols[j].lb, prob.cols[j].ub) };
            }
            let mut duals = vec![0.0; m_orig];
            for i in 0..m_orig {
                let ri = row_map[i];
                if ri != NONE {
                    duals[i] = sign * (dr[ri] / gamma) * res.y[ri];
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
