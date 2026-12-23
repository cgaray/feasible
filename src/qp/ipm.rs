//! Mehrotra predictor–corrector interior-point solver for sparse convex QPs:
//!
//! ```text
//!     minimize   c^T x + 0.5 * x^T Q x
//!     subject to A x = b,   l <= x <= u
//! ```
//!
//! Solves the regularized symmetric quasi-definite KKT system with sparse
//! `L D L^T` ([`super::ldl::Ldl`]).

use std::time::Duration;

use crate::time::Instant;

use super::ldl::Ldl;
use crate::lp::certify::{Iv, min_product};
use crate::simd;
use crate::solution::{Interrupt, Limit};

/// Standard-form convex QP passed to the IPM solver.
pub(crate) struct QpData {
    pub m: usize,
    pub n: usize,
    /// Equality constraint matrix `A` in CSC (`cp` len `n + 1`).
    pub cp: Vec<usize>,
    pub ri: Vec<usize>,
    pub cv: Vec<f64>,
    /// RHS `b` (len `m`).
    pub b: Vec<f64>,
    /// Linear objective `c` (len `n`).
    pub c: Vec<f64>,
    /// Upper-triangular symmetric PSD Hessian `Q`: `(i, j, q_ij)` with `i <= j`.
    pub q: Vec<(usize, usize, f64)>,
    /// Variable bounds (`NEG_INFINITY` / `INFINITY` when absent).
    pub lb: Vec<f64>,
    pub ub: Vec<f64>,
    /// Objective scaling factor `gamma` applied during equilibration (`obj_scaled = gamma * obj`).
    pub obj_scale: f64,
    /// Constant objective offset in scaled minimization units (`gamma * sign * offset_with_fixed`).
    pub obj_offset: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QpStatus {
    Optimal,
    Infeasible,
    Unbounded,
    Stopped(Limit),
    Numerical,
}

pub(crate) struct QpResult {
    pub status: QpStatus,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub iterations: u64,
}

/// After this many steps in which no residual measure has halved, the second-order terms are
/// left out and a step has to lower the complementarity gap: Mehrotra's method can cycle on
/// small models.
const CALM_AFTER: usize = 40;

const MAX_ITER: usize = 200;
const TOL_FEAS: f64 = 1e-8;
const TOL_GAP: f64 = 1e-8;

/// Multiply `out = A v` (`n -> m`).
fn mul_a(p: &QpData, v: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for j in 0..p.n {
        let vj = v[j];
        if vj != 0.0 {
            for k in p.cp[j]..p.cp[j + 1] {
                out[p.ri[k]] += p.cv[k] * vj;
            }
        }
    }
}

/// Multiply `out = A^T v` (`m -> n`).
fn mul_at(p: &QpData, v: &[f64], out: &mut [f64]) {
    for j in 0..p.n {
        let mut s = 0.0;
        for k in p.cp[j]..p.cp[j + 1] {
            s += p.cv[k] * v[p.ri[k]];
        }
        out[j] = s;
    }
}

/// Multiply `out = Q v` (`n -> n`, symmetric upper-triangular `Q`).
fn mul_q(p: &QpData, v: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for &(i, j, q) in &p.q {
        out[i] += q * v[j];
        if i != j {
            out[j] += q * v[i];
        }
    }
}

/// Compute `out = K u` where `K = [-(Q + diag(d_primal)), A^T; A, rho_d I]`.
fn mul_kkt(p: &QpData, d_primal: &[f64], rho_d: f64, u: &[f64], out: &mut [f64]) {
    let (n, m) = (p.n, p.m);
    let (ux, uy) = (&u[..n], &u[n..]);
    let (ox, oy) = out.split_at_mut(n);
    mul_q(p, ux, ox);
    for j in 0..n {
        ox[j] = -(ox[j] + d_primal[j] * ux[j]);
        let mut aty = 0.0;
        for k in p.cp[j]..p.cp[j + 1] {
            aty += p.cv[k] * uy[p.ri[k]];
        }
        ox[j] += aty;
    }
    mul_a(p, ux, oy);
    for i in 0..m {
        oy[i] += rho_d * uy[i];
    }
}

/// Solve `K u = rhs` with up to 2 steps of guarded iterative refinement.
/// Only accepts a refinement step when it is finite and strictly reduces the
/// infinity-norm residual, preventing divergence on ill-conditioned KKT systems.
#[allow(clippy::too_many_arguments)]
fn solve_kkt(
    ldl: &mut Ldl,
    p: &QpData,
    d_primal: &[f64],
    rho_d: f64,
    rhs: &[f64],
    u: &mut [f64],
    res: &mut [f64],
    du: &mut [f64],
) -> bool {
    let dim = p.n + p.m;
    ldl.solve(rhs, u);
    if !u.iter().all(|v| v.is_finite()) {
        return false;
    }
    let rhs_norm = simd::inf_norm(rhs);
    if rhs_norm == 0.0 {
        return true;
    }
    mul_kkt(p, d_primal, rho_d, u, res);
    for k in 0..dim {
        res[k] = rhs[k] - res[k];
    }
    let mut cur_err = simd::inf_norm(res);
    if !cur_err.is_finite() || cur_err <= 1e-13 * rhs_norm {
        return cur_err.is_finite();
    }
    for _ in 0..2 {
        ldl.solve(res, du);
        if !du.iter().all(|v| v.is_finite()) {
            break;
        }
        for k in 0..dim {
            u[k] += du[k];
        }
        mul_kkt(p, d_primal, rho_d, u, res);
        for k in 0..dim {
            res[k] = rhs[k] - res[k];
        }
        let next_err = simd::inf_norm(res);
        if !next_err.is_finite() || next_err >= cur_err {
            // Undo the step that did not improve accuracy.
            for k in 0..dim {
                u[k] -= du[k];
            }
            break;
        }
        cur_err = next_err;
        if cur_err <= 1e-13 * rhs_norm {
            break;
        }
    }
    true
}

/// Maximum fraction-to-the-boundary step in `[0, 1]`.
fn max_step(s: &[f64], ds: &[f64], has: &[bool], neg_dir: bool) -> f64 {
    let mut alpha = 1.0f64;
    for j in 0..s.len() {
        if !has[j] {
            continue;
        }
        let d = if neg_dir { -ds[j] } else { ds[j] };
        if d < 0.0 {
            let ratio = -s[j] / d;
            if ratio < alpha {
                alpha = ratio;
            }
        }
    }
    alpha.clamp(0.0, 1.0)
}

/// Solve a standard-form convex QP via Mehrotra predictor–corrector IPM.
pub(crate) fn run(
    p: &QpData,
    time_limit: Option<Duration>,
    iter_limit: Option<u64>,
    interrupt: Option<&Interrupt>,
    threads: usize,
    verbose: bool,
) -> QpResult {
    let start = Instant::now();
    let deadline = time_limit.and_then(|d| start.checked_add(d));
    let stop_limit = || {
        if interrupt.is_some_and(Interrupt::is_triggered) {
            Some(Limit::Interrupted)
        } else if deadline.is_some_and(|d| Instant::now() >= d) {
            Some(Limit::Time)
        } else {
            None
        }
    };
    let stop = || stop_limit().is_some();

    let (m, n) = (p.m, p.n);
    let dim = n + m;
    if n == 0 {
        let inf = p.b.iter().any(|&bi| bi.abs() > TOL_FEAS);
        return QpResult {
            status: if inf { QpStatus::Infeasible } else { QpStatus::Optimal },
            x: Vec::new(),
            y: vec![0.0; m],
            iterations: 0,
        };
    }

    // Build KKT sparsity pattern: upper triangle of -Q in [0..n, 0..n] and A^T in [0..n, n..n+m].
    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(p.q.len() + p.ri.len());
    for &(i, j, _) in &p.q {
        pairs.push((i, j));
    }
    for j in 0..n {
        for k in p.cp[j]..p.cp[j + 1] {
            pairs.push((j, n + p.ri[k]));
        }
    }
    let mut orig_sign = vec![-1.0; dim];
    orig_sign[n..].fill(1.0);
    let Some((mut ldl, map)) = Ldl::analyze(dim, &pairs, &orig_sign, &stop) else {
        let lim = stop_limit().unwrap_or(Limit::Time);
        return QpResult { status: QpStatus::Stopped(lim), x: vec![0.0; n], y: vec![0.0; m], iterations: 0 };
    };
    ldl.set_threads(threads);
    let q_slots = &map[..p.q.len()];
    let a_slots = &map[p.q.len()..];

    let has_l: Vec<bool> = p.lb.iter().map(|v| v.is_finite()).collect();
    let has_u: Vec<bool> = p.ub.iter().map(|v| v.is_finite()).collect();
    let n_bounds = has_l.iter().filter(|&&b| b).count() + has_u.iter().filter(|&&b| b).count();

    let mut x = vec![0.0; n];
    let mut y = vec![0.0; m];
    let mut zl = vec![0.0; n];
    let mut zu = vec![0.0; n];
    let mut sl = vec![0.0; n];
    let mut su = vec![0.0; n];
    let mut d_primal = vec![1.0; n];
    let mut d_unreg = vec![0.0; n];
    let mut theta_l = vec![0.0; n];
    let mut theta_u = vec![0.0; n];
    let mut rhs = vec![0.0; dim];
    let mut u_sol = vec![0.0; dim];
    let mut res = vec![0.0; dim];
    let mut du = vec![0.0; dim];

    let assemble = |ldl: &mut Ldl, d_p: &[f64], rho_d: f64| {
        ldl.clear_values();
        for (idx, &(_, _, q)) in p.q.iter().enumerate() {
            ldl.add_at(q_slots[idx], -q);
        }
        let mut a_pos = 0usize;
        for j in 0..n {
            for k in p.cp[j]..p.cp[j + 1] {
                ldl.add_at(a_slots[a_pos], p.cv[k]);
                a_pos += 1;
            }
        }
        for j in 0..n {
            ldl.add_diag(j, -d_p[j]);
        }
        for i in 0..m {
            ldl.add_diag(n + i, rho_d);
        }
    };

    // Mehrotra (1992) starting point: factor [-I, A^T; A, 1e-6 I] once and
    // solve separately for minimum-norm primal x (A x ≈ b) and least-squares
    // dual y (A^T y ≈ c + Q x) so ||b|| never pollutes the initial dual y.
    let init_rho = 1e-6;
    ldl.clear_values();
    let mut a_pos = 0usize;
    for j in 0..n {
        for k in p.cp[j]..p.cp[j + 1] {
            ldl.add_at(a_slots[a_pos], p.cv[k]);
            a_pos += 1;
        }
        ldl.add_diag(j, -1.0);
    }
    for i in 0..m {
        ldl.add_diag(n + i, init_rho);
    }
    ldl.factorize(1e-12, 1e-8);

    // 1. Minimum-norm primal: [-I, A^T; A, rho I] [x; w] = [0; b].
    rhs[..n].fill(0.0);
    rhs[n..].copy_from_slice(&p.b);
    ldl.solve(&rhs, &mut u_sol);
    if u_sol[..n].iter().all(|v| v.is_finite()) {
        x.copy_from_slice(&u_sol[..n]);
    }

    // Push x strictly inside [lb, ub].
    let mut qx = vec![0.0; n];
    let mut aty = vec![0.0; n];
    let mut max_viol = 0.0f64;
    for j in 0..n {
        if has_l[j] && !has_u[j] {
            max_viol = max_viol.max(p.lb[j] - x[j]);
        } else if !has_l[j] && has_u[j] {
            max_viol = max_viol.max(x[j] - p.ub[j]);
        }
    }
    let dx_shift = (1.5 * max_viol).clamp(1.0, 1e4);
    for j in 0..n {
        x[j] = match (has_l[j], has_u[j]) {
            (true, true) => {
                let mid = 0.5 * p.lb[j] + 0.5 * p.ub[j];
                let span = 0.25 * p.ub[j] - 0.25 * p.lb[j];
                let lo = (p.lb[j] + span).min(mid);
                let hi = (p.ub[j] - span).max(mid);
                x[j].clamp(lo, hi)
            }
            (true, false) => x[j].max(p.lb[j] + dx_shift),
            (false, true) => x[j].min(p.ub[j] - dx_shift),
            (false, false) => x[j],
        };
    }

    // 2. Least-squares dual: [-I, A^T; A, rho I] [r; y] = [c + Q x; 0].
    mul_q(p, &x, &mut qx);
    for j in 0..n {
        rhs[j] = p.c[j] + qx[j];
    }
    rhs[n..].fill(0.0);
    ldl.solve(&rhs, &mut u_sol);
    if u_sol[n..].iter().all(|v| v.is_finite()) {
        y.copy_from_slice(&u_sol[n..]);
    }
    mul_at(p, &y, &mut aty);
    for j in 0..n {
        let g = p.c[j] + qx[j] - aty[j];
        if has_l[j] {
            zl[j] = g.max(1.0);
        }
        if has_u[j] {
            zu[j] = (-g).max(1.0);
        }
    }

    let b_norm = simd::inf_norm(&p.b);
    let c_norm = simd::inf_norm(&p.c);
    let mut rb = vec![0.0; m];
    let mut rc = vec![0.0; n];
    let mut ax = vec![0.0; m];
    let mut dx_aff = vec![0.0; n];
    let mut dzl_aff = vec![0.0; n];
    let mut dzu_aff = vec![0.0; n];
    let mut dzl = vec![0.0; n];
    let mut dzu = vec![0.0; n];
    let mut dx_cur = vec![0.0; n];
    let mut dy_cur = vec![0.0; m];
    let mut dzl_try = vec![0.0; n];
    let mut dzu_try = vec![0.0; n];
    let mut dx_try = vec![0.0; n];
    let mut corr_l = vec![0.0; n];
    let mut corr_u = vec![0.0; n];

    let max_it = iter_limit.map_or(MAX_ITER, |l| l as usize);
    let mut it = 0usize;
    // the lowest residuals so far, each up to a factor of two, and when one last fell
    let mut lows = [f64::INFINITY; 4];
    let mut halved_at = 0;
    let mut calm = false;
    let mut best_merit = f64::INFINITY;
    let mut prev_mu = f64::INFINITY;
    let mut prev_p_rel = f64::INFINITY;
    let mut stall = 0usize;
    let mut reg_boost = 1.0f64;
    let mut last_alpha = 1.0f64;
    let mut last_reg = 0usize;

    while it < max_it {
        if let Some(lim) = stop_limit() {
            return QpResult { status: QpStatus::Stopped(lim), x, y, iterations: it as u64 };
        }

        // Compute residuals and complementarity gap.
        mul_a(p, &x, &mut ax);
        for i in 0..m {
            rb[i] = p.b[i] - ax[i];
        }
        mul_q(p, &x, &mut qx);
        mul_at(p, &y, &mut aty);
        for j in 0..n {
            rc[j] = aty[j] + zl[j] - zu[j] - p.c[j] - qx[j];
            if has_l[j] {
                sl[j] = (x[j] - p.lb[j]).max(1e-30);
            }
            if has_u[j] {
                su[j] = (p.ub[j] - x[j]).max(1e-30);
            }
        }

        let p_res = simd::inf_norm(&rb);
        let d_res = simd::inf_norm(&rc);
        let q_norm = simd::inf_norm(&qx);
        let x_norm = simd::inf_norm(&x);
        let y_norm = simd::inf_norm(&y);

        let mut xqx = 0.0;
        for j in 0..n {
            xqx += x[j] * qx[j];
        }
        let pobj = simd::dot(&p.c, &x) + 0.5 * xqx;
        let mut dobj = simd::dot(&p.b, &y) - 0.5 * xqx;
        for j in 0..n {
            if has_l[j] {
                dobj += p.lb[j] * zl[j];
            }
            if has_u[j] {
                dobj -= p.ub[j] * zu[j];
            }
        }

        let mu = if n_bounds > 0 {
            let mut comp = 0.0;
            for j in 0..n {
                if has_l[j] {
                    comp += sl[j] * zl[j];
                }
                if has_u[j] {
                    comp += su[j] * zu[j];
                }
            }
            comp / n_bounds as f64
        } else {
            0.0
        };

        let p_rel = p_res / (1.0 + b_norm + x_norm);
        let d_rel = d_res / (1.0 + c_norm + q_norm + y_norm);
        // Scale the constant term by `obj_scale` so `gap_rel <= TOL_GAP`
        // implies `|pobj - dobj| <= TOL_GAP * (1 + |pobj| + |dobj|)` in
        // unscaled objective units even when `gamma << 1`.
        let obj_floor = p.obj_scale.min(1.0);
        let pobj_full = pobj + p.obj_offset;
        let dobj_full = dobj + p.obj_offset;
        let gap_rel = (pobj - dobj).abs() / (obj_floor + pobj_full.abs() + dobj_full.abs());
        let mu_rel = mu / (obj_floor + c_norm + q_norm);

        if verbose && it.is_multiple_of(10) {
            eprintln!(
                "qp-ipm {it:>3}: pobj={pobj:+.8e} dobj={dobj:+.8e} p_rel={p_rel:.2e} d_rel={d_rel:.2e} mu={mu:.2e} a={last_alpha:.2e} reg={last_reg}"
            );
        }

        if !p_rel.is_finite() || !d_rel.is_finite() || !gap_rel.is_finite() || !mu_rel.is_finite() {
            return QpResult { status: QpStatus::Numerical, x, y, iterations: it as u64 };
        }

        if p_rel <= TOL_FEAS && d_rel <= TOL_FEAS && gap_rel <= TOL_GAP && mu_rel <= TOL_GAP {
            return QpResult { status: QpStatus::Optimal, x, y, iterations: it as u64 };
        }

        // Outward-rounded Farkas primal-infeasibility certificate check on `A x = b, lb <= x <= ub`:
        // proves infeasibility iff `b^T y + sum_j min_{x_j in [lb_j, ub_j]} (-(A^T y)_j) x_j > 0`.
        let is_farkas_infeasible = |y: &[f64], zl: &[f64], zu: &[f64], _aty: &[f64]| -> bool {
            let z_norm = simd::inf_norm(zl).max(simd::inf_norm(zu));
            let dual_scale = simd::inf_norm(y).max(z_norm);
            let min_scale = 1e6 * (1.0 + c_norm + q_norm);
            if dual_scale <= min_scale || !dual_scale.is_finite() {
                return false;
            }
            for sgn in [1.0f64, -1.0f64] {
                let mut total = Iv::point(0.0);
                for i in 0..m {
                    let yi = sgn * y[i];
                    if yi != 0.0 {
                        total = total.add(Iv::point(yi).mul_point(p.b[i]));
                    }
                }
                let mut ok = true;
                for j in 0..n {
                    let mut neg_aty = Iv::point(0.0);
                    for k in p.cp[j]..p.cp[j + 1] {
                        let yi = sgn * y[p.ri[k]];
                        if yi != 0.0 {
                            neg_aty = neg_aty.sub(Iv::point(yi).mul_point(p.cv[k]));
                        }
                    }
                    let t = min_product(neg_aty, p.lb[j], p.ub[j]);
                    if !t.is_finite() {
                        ok = false;
                        break;
                    }
                    total = total.add(Iv::point(t));
                }
                if ok && total.lo > 1e-5 * dual_scale * (1.0 + b_norm) {
                    return true;
                }
            }
            false
        };

        if it >= 5 {
            if x_norm > 1e9 * (1.0 + b_norm) && p_rel < 1e-4 && pobj < -1e8 * (1.0 + c_norm) * (1.0 + b_norm) {
                return QpResult { status: QpStatus::Unbounded, x, y, iterations: it as u64 };
            }
            if p_res > 1e-6 * (1.0 + b_norm) && is_farkas_infeasible(&y, &zl, &zu, &aty) {
                return QpResult { status: QpStatus::Infeasible, x, y, iterations: it as u64 };
            }
        }

        // Progress check: track combined feasibility + complementarity merit
        // and also count clear complementarity contraction (`mu < 0.95 * prev_mu`)
        // or primal feasibility reduction (`p_rel < 0.98 * prev_p_rel`) as progress.
        let merit = p_rel.max(d_rel).max(gap_rel).max(mu_rel);
        if merit < 0.99 * best_merit || mu < 0.95 * prev_mu || (p_rel > 1e-6 && p_rel < 0.98 * prev_p_rel) {
            if merit < best_merit {
                best_merit = merit;
            }
            stall = 0;
        } else {
            stall += 1;
            if stall >= 15
                && p_rel <= 1e-4
                && d_rel <= 1e-4
                && mu_rel <= 1e-4
                && (gap_rel <= 1e-4 || (p_rel <= 1e-6 && d_rel <= 1e-6 && mu_rel <= 1e-8))
            {
                return QpResult { status: QpStatus::Optimal, x, y, iterations: it as u64 };
            }
            if stall >= 35 {
                if p_res > 1e-6 * (1.0 + b_norm) && is_farkas_infeasible(&y, &zl, &zu, &aty) {
                    return QpResult { status: QpStatus::Infeasible, x, y, iterations: it as u64 };
                }
                return QpResult { status: QpStatus::Numerical, x, y, iterations: it as u64 };
            }
        }
        for (low, v) in lows.iter_mut().zip([p_rel, d_rel, gap_rel, mu_rel]) {
            if v < 0.5 * *low {
                *low = v;
                halved_at = it;
            }
        }
        calm |= it - halved_at >= CALM_AFTER;
        prev_mu = mu;
        prev_p_rel = p_rel;

        // Assemble and factorize the regularized KKT matrix.
        // Use the same capped `theta_l = min(zl/sl, 1e16)` and `theta_u = min(zu/su, 1e16)`
        // in the KKT diagonal, RHS elimination, and dual-slack recovery so the
        // Newton system remains algebraically consistent with `rc` even when
        // `sl` or `su` becomes tiny. Refine against the unregularized system
        // `(d_unreg, 0.0)` (Altman-Gondzio 1999) so `rho_d * y` does not stall `A x = b`.
        let reg_floor = if stall >= 5 { 1e-10 } else { 1e-12 };
        let rho_p = (1e-10 * mu.max(1e-4) * reg_boost).clamp(reg_floor, 1e-6);
        let rho_d = (1e-10 * mu.max(1e-4) * reg_boost).clamp(reg_floor, 1e-6);
        for j in 0..n {
            let tl = if has_l[j] { (zl[j] / sl[j]).min(1e16) } else { 0.0 };
            let tu = if has_u[j] { (zu[j] / su[j]).min(1e16) } else { 0.0 };
            theta_l[j] = tl;
            theta_u[j] = tu;
            d_unreg[j] = tl + tu;
            d_primal[j] = rho_p + tl + tu;
        }
        assemble(&mut ldl, &d_primal, rho_d);
        last_reg = ldl.factorize(1e-13, (1e-10 * reg_boost).min(1e-6));

        // 1. Predictor (affine-scaling) step: r_zl = -sl * zl, r_zu = -su * zu.
        for j in 0..n {
            let mut rx = -rc[j];
            if has_l[j] {
                rx += sl[j] * theta_l[j]; // -(-sl * zl / zl) * theta_l
            }
            if has_u[j] {
                rx -= su[j] * theta_u[j]; // +(-su * zu / zu) * theta_u
            }
            rhs[j] = rx;
        }
        rhs[n..].copy_from_slice(&rb);
        if !solve_kkt(&mut ldl, p, &d_unreg, 0.0, &rhs, &mut u_sol, &mut res, &mut du) {
            reg_boost = (reg_boost * 100.0).min(1e6);
            stall += 1;
            it += 1;
            continue;
        }
        dx_aff.copy_from_slice(&u_sol[..n]);
        for j in 0..n {
            dzl_aff[j] = if has_l[j] { (-sl[j] - dx_aff[j]) * theta_l[j] } else { 0.0 };
            dzu_aff[j] = if has_u[j] { (-su[j] + dx_aff[j]) * theta_u[j] } else { 0.0 };
        }

        if n_bounds == 0 {
            // Unconstrained / equality-only QP: one Newton step is exact!
            for j in 0..n {
                x[j] += dx_aff[j];
            }
            for i in 0..m {
                y[i] += u_sol[n + i];
            }
            it += 1;
            continue;
        }

        let a_aff = max_step(&sl, &dx_aff, &has_l, false)
            .min(max_step(&su, &dx_aff, &has_u, true))
            .min(max_step(&zl, &dzl_aff, &has_l, false))
            .min(max_step(&zu, &dzu_aff, &has_u, false));

        // Mehrotra centering parameter sigma = (mu_aff / mu)^3 using the
        // common QP affine step length.
        let mut comp_aff = 0.0;
        for j in 0..n {
            if has_l[j] {
                comp_aff += (sl[j] + a_aff * dx_aff[j]).max(0.0) * (zl[j] + a_aff * dzl_aff[j]).max(0.0);
            }
            if has_u[j] {
                comp_aff += (su[j] - a_aff * dx_aff[j]).max(0.0) * (zu[j] + a_aff * dzu_aff[j]).max(0.0);
            }
        }
        let mu_aff = comp_aff / n_bounds as f64;
        let sigma = if mu > 0.0 { (mu_aff / mu).clamp(0.0, 1.0).powi(3).clamp(1e-4, 0.99) } else { 0.0 };
        let target = sigma * mu;

        // 2. Corrector + centering step (reusing the exact same LDL^T factor!).
        // Mehrotra safeguard: when the affine step is heavily blocked (a_aff << 1),
        // the second-order cross-term dx_aff * dz_aff can overwhelm centering and
        // pin the iterate to the boundary; drop it to take a pure centering step.
        let corr_w = if a_aff >= 0.05 && !calm { 1.0 } else { 0.0 };
        for j in 0..n {
            let mut rx = -rc[j];
            if has_l[j] {
                let rzl = target - sl[j] * zl[j] - corr_w * dx_aff[j] * dzl_aff[j];
                rx -= (rzl / zl[j]) * theta_l[j];
            }
            if has_u[j] {
                let rzu = target - su[j] * zu[j] + corr_w * dx_aff[j] * dzu_aff[j];
                rx += (rzu / zu[j]) * theta_u[j];
            }
            rhs[j] = rx;
        }
        rhs[n..].copy_from_slice(&rb);
        if !solve_kkt(&mut ldl, p, &d_unreg, 0.0, &rhs, &mut u_sol, &mut res, &mut du) {
            reg_boost = (reg_boost * 100.0).min(1e6);
            stall += 1;
            it += 1;
            continue;
        }
        dx_cur.copy_from_slice(&u_sol[..n]);
        dy_cur.copy_from_slice(&u_sol[n..]);
        for j in 0..n {
            dzl[j] = if has_l[j] {
                let rzl = target - sl[j] * zl[j] - corr_w * dx_aff[j] * dzl_aff[j];
                (rzl / zl[j] - dx_cur[j]) * theta_l[j]
            } else {
                0.0
            };
            dzu[j] = if has_u[j] {
                let rzu = target - su[j] * zu[j] + corr_w * dx_aff[j] * dzu_aff[j];
                (rzu / zu[j] + dx_cur[j]) * theta_u[j]
            } else {
                0.0
            };
        }

        let tau = 0.995;
        // For QP (Q != 0), primal and dual residuals are coupled via Q x, so a
        // common step length alpha = min(ap, ad) guarantees exact linear
        // reduction of both primal and dual residuals without injecting
        // (ad - ap) Q dx into the dual residual.
        let mut alpha = (tau
            * max_step(&sl, &dx_cur, &has_l, false)
                .min(max_step(&su, &dx_cur, &has_u, true))
                .min(max_step(&zl, &dzl, &has_l, false))
                .min(max_step(&zu, &dzu, &has_u, false)))
        .min(1.0);

        // 3. Gondzio multiple centrality correctors (Gondzio 1996): when the
        //    Mehrotra step is blocked by outlier complementarity pairs, solve
        //    up to 2 cheap triangular solves reusing the same LDL^T factor.
        if alpha < 0.99 && target > 0.0 && !calm {
            let (blo, bhi) = (0.1 * target, 10.0 * target);
            for _ in 0..2 {
                if alpha >= 0.99 {
                    break;
                }
                let a_t = (alpha + 0.08).min(1.0);
                let mut any_out = false;
                for j in 0..n {
                    let mut rx = 0.0;
                    if has_l[j] {
                        let vt = (sl[j] + a_t * dx_cur[j]) * (zl[j] + a_t * dzl[j]);
                        let dv = (vt.clamp(blo, bhi) - vt).clamp(-bhi, bhi);
                        corr_l[j] = dv;
                        if dv != 0.0 {
                            any_out = true;
                            rx -= (dv / zl[j]) * theta_l[j];
                        }
                    } else {
                        corr_l[j] = 0.0;
                    }
                    if has_u[j] {
                        let vt = (su[j] - a_t * dx_cur[j]) * (zu[j] + a_t * dzu[j]);
                        let dv = (vt.clamp(blo, bhi) - vt).clamp(-bhi, bhi);
                        corr_u[j] = dv;
                        if dv != 0.0 {
                            any_out = true;
                            rx += (dv / zu[j]) * theta_u[j];
                        }
                    } else {
                        corr_u[j] = 0.0;
                    }
                    rhs[j] = rx;
                }
                if !any_out {
                    break;
                }
                rhs[n..].fill(0.0);
                if !solve_kkt(&mut ldl, p, &d_unreg, 0.0, &rhs, &mut u_sol, &mut res, &mut du) {
                    break;
                }
                for j in 0..n {
                    let dxc = u_sol[j];
                    dx_try[j] = dx_cur[j] + dxc;
                    dzl_try[j] = if has_l[j] { dzl[j] + (corr_l[j] / zl[j] - dxc) * theta_l[j] } else { 0.0 };
                    dzu_try[j] = if has_u[j] { dzu[j] + (corr_u[j] / zu[j] + dxc) * theta_u[j] } else { 0.0 };
                }
                let a_new = (tau
                    * max_step(&sl, &dx_try, &has_l, false)
                        .min(max_step(&su, &dx_try, &has_u, true))
                        .min(max_step(&zl, &dzl_try, &has_l, false))
                        .min(max_step(&zu, &dzu_try, &has_u, false)))
                .min(1.0);
                if a_new > alpha + 0.02 {
                    dx_cur.copy_from_slice(&dx_try);
                    for i in 0..m {
                        dy_cur[i] += u_sol[n + i];
                    }
                    dzl.copy_from_slice(&dzl_try);
                    dzu.copy_from_slice(&dzu_try);
                    alpha = a_new;
                } else {
                    break;
                }
            }
        }

        if calm {
            // Shorten the step until the mean complementarity product falls and no single
            // product falls far behind it.
            let products = |alpha: f64| {
                let (mut sum, mut least) = (0.0, f64::INFINITY);
                for j in 0..n {
                    if has_l[j] {
                        let v = (sl[j] + alpha * dx_cur[j]) * (zl[j] + alpha * dzl[j]);
                        sum += v;
                        least = v.min(least);
                    }
                    if has_u[j] {
                        let v = (su[j] - alpha * dx_cur[j]) * (zu[j] + alpha * dzu[j]);
                        sum += v;
                        least = v.min(least);
                    }
                }
                let mean = sum / n_bounds as f64;
                (mean, least / mean)
            };
            let even = products(0.0).1.min(1e-2);
            for _ in 0..12 {
                let (mean, least) = products(alpha);
                if mean <= (1.0 - 0.01 * alpha) * mu && least >= even {
                    break;
                }
                alpha *= 0.5;
            }
        }

        last_alpha = alpha;
        if alpha > 0.1 {
            reg_boost = (reg_boost * 0.5).max(1.0);
        } else if alpha < 1e-3 {
            reg_boost = (reg_boost * 10.0).min(1e6);
        }
        for j in 0..n {
            x[j] += alpha * dx_cur[j];
            if has_l[j] {
                zl[j] = (zl[j] + alpha * dzl[j]).max(1e-30);
            }
            if has_u[j] {
                zu[j] = (zu[j] + alpha * dzu[j]).max(1e-30);
            }
        }
        for i in 0..m {
            y[i] += alpha * dy_cur[i];
        }
        it += 1;
    }

    QpResult { status: QpStatus::Stopped(Limit::Iterations), x, y, iterations: it as u64 }
}
