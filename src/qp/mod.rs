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

pub(crate) mod conic;
mod ipm;
mod ldl;
mod miqp;
pub(crate) mod qcp;

use std::time::Duration;

use crate::time::Instant;

use self::ipm::{QpData, QpStatus};
use crate::lp::certify::verify_problem_farkas;
use crate::problem::{Problem, Sense};
use crate::solution::{Error, Interrupt, Options, Outcome, Solution, Stats};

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

#[derive(Clone, Copy)]
enum ElimKind {
    SingletonEq,
    MinForcing,
    MaxForcing,
}

/// Callback for solving linear MILP master subproblems during MIQP outer approximation.
pub(crate) type MipSolver<'a> = &'a dyn Fn(&Problem, &Options) -> Result<Outcome, Error>;

/// Solve a continuous convex QP or mixed-integer convex QP (MIQP).
/// Check whether the `n x n` symmetric matrix with upper-triangular entries `q`
/// (`i <= j`) is positive semidefinite within numerical tolerance.
pub(crate) fn is_psd_matrix(n: usize, q: &[(usize, usize, f64)]) -> bool {
    ldl::is_psd(n, q, 1.0)
}

pub(crate) fn solve_qp(prob: &Problem, opts: &Options, mip_solver: MipSolver<'_>) -> Result<Outcome, Error> {
    if prob.has_integers() && !opts.relax_integrality {
        return miqp::solve_miqp(prob, opts, mip_solver);
    }
    let lb: Vec<f64> = prob.cols.iter().map(|c| c.lb).collect();
    let ub: Vec<f64> = prob.cols.iter().map(|c| c.ub).collect();
    solve_qp_bounds(
        prob,
        &lb,
        &ub,
        true,
        opts.time_limit,
        opts.iteration_limit,
        opts.interrupt.as_ref(),
        opts.threads,
        opts.verbose,
    )
}

/// Solve the continuous convex QP relaxation of `prob` with custom variable bounds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_qp_bounds(
    prob: &Problem,
    init_lb: &[f64],
    init_ub: &[f64],
    check_psd: bool,
    time_limit: Option<Duration>,
    iter_limit: Option<u64>,
    interrupt: Option<&Interrupt>,
    threads: usize,
    verbose: bool,
) -> Result<Outcome, Error> {
    let start = Instant::now();
    let sign = if prob.sense == Sense::Maximize { -1.0 } else { 1.0 };

    let n_orig = prob.num_vars();
    let m_orig = prob.num_constrs();

    let mut var_lb = vec![0.0; n_orig];
    let mut var_ub = vec![0.0; n_orig];
    for j in 0..n_orig {
        if init_lb[j] > init_ub[j] {
            return Ok(Outcome::Infeasible);
        }
        var_lb[j] = init_lb[j];
        var_ub[j] = init_ub[j];
    }

    // Build row-wise view for lightweight singleton/forcing-row presolve
    // (eliminates primal-degenerate implied-fixed faces that violate Slater's condition).
    let mut row_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m_orig];
    for j in 0..n_orig {
        for &(i, a) in &prob.cols[j].coefs {
            if a != 0.0 {
                row_entries[i].push((j, a));
            }
        }
    }
    let mut row_elim = vec![false; m_orig];
    let mut elim_stack: Vec<(usize, ElimKind, Vec<(usize, f64)>)> = Vec::new();
    for i in 0..m_orig {
        let r = &prob.rows[i];
        if r.lb > r.ub {
            return Ok(Outcome::Infeasible);
        }
        if !r.lb.is_finite() && !r.ub.is_finite() {
            row_elim[i] = true;
        }
    }

    loop {
        let mut progress = false;
        for i in 0..m_orig {
            if row_elim[i] {
                continue;
            }
            let r = &prob.rows[i];
            let mut fixed_sum = 0.0;
            let mut unfixed = 0usize;
            let mut last_unfixed = (0usize, 0.0f64);
            let mut min_act = 0.0;
            let mut max_act = 0.0;
            let mut min_fin = true;
            let mut max_fin = true;
            for &(j, a) in &row_entries[i] {
                if var_lb[j] == var_ub[j] {
                    fixed_sum += a * var_lb[j];
                } else {
                    unfixed += 1;
                    last_unfixed = (j, a);
                    if a > 0.0 {
                        if var_lb[j].is_finite() {
                            min_act += a * var_lb[j];
                        } else {
                            min_fin = false;
                        }
                        if var_ub[j].is_finite() {
                            max_act += a * var_ub[j];
                        } else {
                            max_fin = false;
                        }
                    } else {
                        if var_ub[j].is_finite() {
                            min_act += a * var_ub[j];
                        } else {
                            min_fin = false;
                        }
                        if var_lb[j].is_finite() {
                            max_act += a * var_lb[j];
                        } else {
                            max_fin = false;
                        }
                    }
                }
            }
            if unfixed == 0 {
                let tol = 1e-7 * (1.0 + fixed_sum.abs());
                if (r.lb.is_finite() && fixed_sum < r.lb - tol) || (r.ub.is_finite() && fixed_sum > r.ub + tol) {
                    return Ok(Outcome::Infeasible);
                }
                row_elim[i] = true;
                continue;
            }
            if unfixed == 1 && r.lb == r.ub {
                let (j, a) = last_unfixed;
                let val = (r.lb - fixed_sum) / a;
                let tol = 1e-8 * (1.0 + val.abs());
                if val < var_lb[j] - tol || val > var_ub[j] + tol {
                    return Ok(Outcome::Infeasible);
                }
                let fv = val.clamp(var_lb[j], var_ub[j]);
                var_lb[j] = fv;
                var_ub[j] = fv;
                row_elim[i] = true;
                elim_stack.push((i, ElimKind::SingletonEq, vec![(j, a)]));
                progress = true;
                continue;
            }
            let min_tot = fixed_sum + min_act;
            let max_tot = fixed_sum + max_act;
            let tol_u = 1e-9 * (1.0 + r.ub.abs());
            let tol_l = 1e-9 * (1.0 + r.lb.abs());
            if min_fin && r.ub.is_finite() && min_tot > r.ub + tol_u {
                return Ok(Outcome::Infeasible);
            }
            if max_fin && r.lb.is_finite() && max_tot < r.lb - tol_l {
                return Ok(Outcome::Infeasible);
            }
            let ftol_u = 1e-12 * (1.0 + r.ub.abs());
            let ftol_l = 1e-12 * (1.0 + r.lb.abs());
            let slack_u = if r.ub.is_finite() { (r.ub - min_tot).max(0.0) } else { f64::INFINITY };
            let slack_l = if r.lb.is_finite() { (max_tot - r.lb).max(0.0) } else { f64::INFINITY };
            if min_fin
                && r.ub.is_finite()
                && min_tot >= r.ub - ftol_u
                && row_entries[i].iter().all(|&(j, a)| {
                    var_lb[j] == var_ub[j] || {
                        let fv = if a > 0.0 { var_lb[j] } else { var_ub[j] };
                        slack_u <= 1e-12 * a.abs() * (1.0 + fv.abs())
                    }
                })
            {
                let mut newly_fixed = Vec::with_capacity(unfixed);
                for &(j, a) in &row_entries[i] {
                    if var_lb[j] != var_ub[j] {
                        let fv = if a > 0.0 { var_lb[j] } else { var_ub[j] };
                        var_lb[j] = fv;
                        var_ub[j] = fv;
                        newly_fixed.push((j, a));
                    }
                }
                row_elim[i] = true;
                elim_stack.push((i, ElimKind::MinForcing, newly_fixed));
                progress = true;
            } else if max_fin
                && r.lb.is_finite()
                && max_tot <= r.lb + ftol_l
                && row_entries[i].iter().all(|&(j, a)| {
                    var_lb[j] == var_ub[j] || {
                        let fv = if a > 0.0 { var_ub[j] } else { var_lb[j] };
                        slack_l <= 1e-12 * a.abs() * (1.0 + fv.abs())
                    }
                })
            {
                let mut newly_fixed = Vec::with_capacity(unfixed);
                for &(j, a) in &row_entries[i] {
                    if var_lb[j] != var_ub[j] {
                        let fv = if a > 0.0 { var_ub[j] } else { var_lb[j] };
                        var_lb[j] = fv;
                        var_ub[j] = fv;
                        newly_fixed.push((j, a));
                    }
                }
                row_elim[i] = true;
                elim_stack.push((i, ElimKind::MaxForcing, newly_fixed));
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }

    // Map active (non-fixed) structural columns.
    let mut col_map = vec![NONE; n_orig];
    let mut n_act = 0usize;
    let mut fixed_val = vec![0.0; n_orig];
    for j in 0..n_orig {
        if var_lb[j] == var_ub[j] {
            fixed_val[j] = var_lb[j];
        } else {
            col_map[j] = n_act;
            n_act += 1;
        }
    }

    // Map active (non-eliminated) rows; inequality/ranged rows receive a slack column.
    let mut row_map = vec![NONE; m_orig];
    let mut row_slack = vec![NONE; m_orig];
    let mut m_act = 0usize;
    let mut n_slacks = 0usize;
    for i in 0..m_orig {
        if row_elim[i] {
            continue;
        }
        let r = &prob.rows[i];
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
            lb[mj] = var_lb[j];
            ub[mj] = var_ub[j];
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
    for (i, j, qv) in prob.hessian_entries() {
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
    if check_psd && !ldl::is_psd(n_act, &q_act, 1.0) {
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

    // Compute the constant objective term in minimization units (problem offset
    // plus linear and quadratic contributions of fixed variables) so the IPM
    // gap criterion measures relative error against the true objective value.
    let mut fixed_offset = sign * prob.obj_offset;
    for j in 0..n_orig {
        if col_map[j] == NONE {
            fixed_offset += sign * prob.cols[j].obj * fixed_val[j];
        }
    }
    for (i, j, qv) in prob.hessian_entries() {
        if col_map[i] == NONE && col_map[j] == NONE {
            let coef = if i == j { 0.5 } else { 1.0 };
            fixed_offset += coef * sign * qv * fixed_val[i] * fixed_val[j];
        }
    }

    let mut data = QpData { m: m_act, n: n_tot, cp, ri, cv, b, c, q: q_act, lb, ub, obj_scale: 1.0, obj_offset: 0.0 };
    let (dc, dr, gamma) = equilibrate(&mut data);
    data.obj_scale = gamma;
    data.obj_offset = gamma * fixed_offset;
    let res = ipm::run(&data, time_limit, iter_limit, interrupt, threads, verbose);

    match res.status {
        QpStatus::Optimal => {
            let mut x = vec![0.0; n_orig];
            for j in 0..n_orig {
                let mj = col_map[j];
                x[j] = if mj == NONE { fixed_val[j] } else { (dc[mj] * res.x[mj]).clamp(var_lb[j], var_ub[j]) };
            }
            let mut duals = vec![0.0; m_orig];
            for i in 0..m_orig {
                let ri = row_map[i];
                if ri != NONE {
                    duals[i] = sign * (dr[ri] / gamma) * res.y[ri];
                }
            }
            // Reduced costs: rc_j = (c + Q x - A^T y)_j in user sense.
            // First postsolve duals of rows eliminated by singleton/forcing presolve
            // in reverse elimination order so dual feasibility holds on fixed vars too.
            let grad = prob.eval_gradient(&x);
            let mut rc_min = vec![0.0; n_orig];
            for j in 0..n_orig {
                let mut rc = sign * grad[j];
                for &(i, a) in &prob.cols[j].coefs {
                    rc -= a * (sign * duals[i]);
                }
                rc_min[j] = rc;
            }
            for (i, kind, newly_fixed) in elim_stack.into_iter().rev() {
                let r = &prob.rows[i];
                let y_min = match kind {
                    ElimKind::SingletonEq => {
                        let (j, a) = newly_fixed[0];
                        rc_min[j] / a
                    }
                    ElimKind::MinForcing => {
                        let mut ym = if r.lb == r.ub { f64::INFINITY } else { 0.0 };
                        for &(j, a) in &newly_fixed {
                            ym = ym.min(rc_min[j] / a);
                        }
                        if ym.is_finite() { ym } else { 0.0 }
                    }
                    ElimKind::MaxForcing => {
                        let mut ym = if r.lb == r.ub { f64::NEG_INFINITY } else { 0.0 };
                        for &(j, a) in &newly_fixed {
                            ym = ym.max(rc_min[j] / a);
                        }
                        if ym.is_finite() { ym } else { 0.0 }
                    }
                };
                duals[i] = sign * y_min;
                for &(k, a) in &row_entries[i] {
                    rc_min[k] -= a * y_min;
                }
            }
            let reduced_costs: Vec<f64> = rc_min.into_iter().map(|v| sign * v).collect();
            let objective = prob.eval_objective(&x);
            let activities = prob.eval_activities(&x);
            let safe_min = crate::lp::certify::safe_qp_dual_bound_min(prob, &x, &duals, init_lb, init_ub);
            let certified = safe_min.is_finite().then_some(sign * safe_min);
            let stats = Stats { iterations: res.iterations, nodes: 0, solve_time: start.elapsed(), best_bound: objective };
            let pool = vec![(objective, x.clone())];
            Ok(Outcome::Optimal(Solution {
                objective,
                x,
                activities,
                duals: Some(duals),
                reduced_costs: Some(reduced_costs),
                basis: None,
                certified,
                stats,
                pool,
            }))
        }
        QpStatus::Infeasible => {
            let mut y_orig = vec![0.0; m_orig];
            for i in 0..m_orig {
                let ri = row_map[i];
                if ri != NONE {
                    y_orig[i] = dr[ri] * res.y[ri];
                }
            }
            if verify_problem_farkas(prob, &var_lb, &var_ub, &y_orig) {
                Ok(Outcome::Infeasible)
            } else {
                let rem = time_limit.map(|t| t.saturating_sub(start.elapsed()));
                classify_nonoptimal_qp(prob, &var_lb, &var_ub, sign, rem, interrupt, threads, false)
            }
        }
        QpStatus::Unbounded | QpStatus::Numerical => {
            let rem = time_limit.map(|t| t.saturating_sub(start.elapsed()));
            classify_nonoptimal_qp(prob, &var_lb, &var_ub, sign, rem, interrupt, threads, res.status == QpStatus::Unbounded)
        }
        QpStatus::Stopped(limit) => Ok(Outcome::Stopped { limit, best: None }),
    }
}

/// Certify infeasibility or unboundedness of a convex QP via its linear
/// feasibility problem and Frank-Wolfe recession cone (`Q r = 0, c^T r < 0`).
#[allow(clippy::too_many_arguments)]
fn classify_nonoptimal_qp(
    prob: &Problem,
    var_lb: &[f64],
    var_ub: &[f64],
    sign: f64,
    remaining: Option<Duration>,
    interrupt: Option<&Interrupt>,
    threads: usize,
    hint_unbounded: bool,
) -> Result<Outcome, Error> {
    use crate::lp::{LpData, LpParams, LpStatus, solve_lp};
    use crate::problem::LinExpr;

    let n = prob.num_vars();
    let m = prob.num_constrs();
    let make_params = || LpParams {
        deadline: remaining.and_then(|d| Instant::now().checked_add(d)),
        stop: interrupt.map(|i| i.0.clone()),
        threads,
        ..LpParams::default()
    };

    // 1. Check linear feasibility: `lr <= A x <= ur, var_lb <= x <= var_ub`.
    let mut feas = Problem::new(Sense::Minimize);
    for j in 0..n {
        feas.add_var((var_lb[j], var_ub[j]), 0.0);
    }
    for i in 0..m {
        feas.add_constr(LinExpr::new(), (prob.rows[i].lb, prob.rows[i].ub));
    }
    for j in 0..n {
        feas.cols[j].coefs.clone_from(&prob.cols[j].coefs);
    }
    let fdata = LpData::from_model_scaled(&feas);
    match solve_lp(&fdata, &make_params(), None, None, f64::INFINITY) {
        Ok(r) => match r.status {
            LpStatus::Infeasible => return Ok(Outcome::Infeasible),
            LpStatus::TimeLimit => return Ok(Outcome::Stopped { limit: crate::Limit::Time, best: None }),
            LpStatus::IterationLimit => return Ok(Outcome::Stopped { limit: crate::Limit::Iterations, best: None }),
            _ => {}
        },
        Err(_) if hint_unbounded => return Ok(Outcome::Unbounded),
        Err(_) => return Err(Error::Numerical("QP interior-point solver failed to converge".into())),
    }

    // 2. Polyhedron is non-empty: convex QP is unbounded iff there exists a
    //    recession ray `r in [-1, 1]^n` with `Q r = 0` and `(sign * c)^T r < 0`.
    let mut rec = Problem::new(Sense::Minimize);
    for j in 0..n {
        let rl = if var_lb[j].is_finite() { 0.0 } else { -1.0 };
        let ru = if var_ub[j].is_finite() { 0.0 } else { 1.0 };
        rec.add_var((rl, ru), sign * prob.cols[j].obj);
    }
    for i in 0..m {
        let rl = if prob.rows[i].lb.is_finite() { 0.0 } else { f64::NEG_INFINITY };
        let ru = if prob.rows[i].ub.is_finite() { 0.0 } else { f64::INFINITY };
        rec.add_constr(LinExpr::new(), (rl, ru));
    }
    for j in 0..n {
        rec.cols[j].coefs.clone_from(&prob.cols[j].coefs);
    }
    let mut q_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for (i, j, qv) in prob.hessian_entries() {
        let v = sign * qv;
        if v != 0.0 {
            q_rows[i].push((j, v));
            if i != j {
                q_rows[j].push((i, v));
            }
        }
    }
    for entries in q_rows {
        if !entries.is_empty() {
            let mut e = LinExpr::new();
            for (j, v) in entries {
                e.add_term(crate::Var(j), v);
            }
            rec.add_constr(e, 0.0);
        }
    }
    let rdata = LpData::from_model_scaled(&rec);
    if let Ok(r) = solve_lp(&rdata, &make_params(), None, None, f64::INFINITY)
        && r.status == LpStatus::Optimal
    {
        let (_, rx) = rdata.unscale_primal(&r.x);
        let cr: f64 = (0..n).map(|j| sign * prob.cols[j].obj * rx[j]).sum();
        if cr < -1e-7 {
            return Ok(Outcome::Unbounded);
        }
    }
    Err(Error::Numerical("QP interior-point solver failed to converge".into()))
}
