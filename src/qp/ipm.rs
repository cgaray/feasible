//! Mehrotra predictor–corrector interior-point solver for sparse convex QPs:
//!
//! ```text
//!     minimize   c^T x + 0.5 * x^T Q x
//!     subject to A x = b,   l <= x <= u
//! ```
//!
//! Solves the regularized symmetric quasi-definite KKT system with sparse
//! `L D L^T` ([`super::ldl::Ldl`]).

use std::time::{Duration, Instant};

use super::ldl::Ldl;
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

/// Solve `K u = rhs` with up to 2 steps of iterative refinement.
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
) {
    let dim = p.n + p.m;
    ldl.solve(rhs, u);
    let rhs_norm = simd::inf_norm(rhs);
    if rhs_norm == 0.0 {
        return;
    }
    let mut best_err = f64::INFINITY;
    for _ in 0..2 {
        mul_kkt(p, d_primal, rho_d, u, res);
        for k in 0..dim {
            res[k] = rhs[k] - res[k];
        }
        let err = simd::inf_norm(res);
        if err <= 1e-13 * rhs_norm || err >= 0.5 * best_err {
            break;
        }
        best_err = err;
        ldl.solve(res, du);
        for k in 0..dim {
            u[k] += du[k];
        }
    }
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
    verbose: bool,
) -> QpResult {
    let start = Instant::now();
    let deadline = time_limit.map(|d| start + d);
    let stop = || interrupt.is_some_and(Interrupt::is_triggered) || deadline.is_some_and(|d| Instant::now() >= d);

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
        return QpResult { status: QpStatus::Stopped(Limit::Time), x: vec![0.0; n], y: vec![0.0; m], iterations: 0 };
    };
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

    // Initial point: solve regularized KKT with D = I, rhs = (c, b) to get a
    // well-centered starting point (Mehrotra 1992).
    assemble(&mut ldl, &d_primal, 1.0);
    ldl.factorize(1e-12, 1e-10);
    rhs[..n].copy_from_slice(&p.c[..n]);
    rhs[n..].copy_from_slice(&p.b);
    solve_kkt(&mut ldl, p, &d_primal, 1.0, &rhs, &mut u_sol, &mut res, &mut du);
    x.copy_from_slice(&u_sol[..n]);
    y.copy_from_slice(&u_sol[n..]);

    // Push x strictly inside [lb, ub] and initialize positive dual slacks zl, zu.
    let mut qx = vec![0.0; n];
    let mut aty = vec![0.0; n];
    for j in 0..n {
        x[j] = match (has_l[j], has_u[j]) {
            (true, true) => {
                let mid = 0.5 * (p.lb[j] + p.ub[j]);
                let span = 0.25 * (p.ub[j] - p.lb[j]);
                x[j].clamp(p.lb[j] + span, p.ub[j] - span).clamp(mid - span, mid + span)
            }
            (true, false) => x[j].max(p.lb[j] + 1.0),
            (false, true) => x[j].min(p.ub[j] - 1.0),
            (false, false) => x[j],
        };
    }
    mul_q(p, &x, &mut qx);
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

    let max_it = iter_limit.map_or(MAX_ITER, |l| (l as usize).min(MAX_ITER));
    let mut it = 0usize;
    let mut best_mu = f64::INFINITY;
    let mut stall = 0usize;

    while it < max_it {
        if stop() {
            return QpResult { status: QpStatus::Stopped(Limit::Time), x, y, iterations: it as u64 };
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
        let gap_rel = (pobj - dobj).abs() / (1.0 + pobj.abs() + dobj.abs());
        let mu_rel = mu / (1.0 + c_norm + q_norm);

        if verbose && it.is_multiple_of(10) {
            eprintln!("qp-ipm {it:>3}: pobj={pobj:+.8e} dobj={dobj:+.8e} p_rel={p_rel:.2e} d_rel={d_rel:.2e} mu={mu:.2e}");
        }

        if p_rel <= TOL_FEAS && d_rel <= TOL_FEAS && gap_rel <= TOL_GAP && mu_rel <= TOL_GAP {
            return QpResult { status: QpStatus::Optimal, x, y, iterations: it as u64 };
        }

        // Unboundedness / infeasibility detection on diverging iterates.
        if it >= 8 {
            if x_norm > 1e9 && p_rel < 1e-4 && pobj < -1e8 * (1.0 + c_norm) {
                return QpResult { status: QpStatus::Unbounded, x, y, iterations: it as u64 };
            }
            let z_norm = simd::inf_norm(&zl).max(simd::inf_norm(&zu));
            let dual_scale = y_norm.max(z_norm);
            if dual_scale > 1e9 && p_res > 1e-5 * (1.0 + b_norm) {
                let mut farkas = simd::dot(&p.b, &y);
                for j in 0..n {
                    if has_l[j] {
                        farkas += p.lb[j] * zl[j];
                    }
                    if has_u[j] {
                        farkas -= p.ub[j] * zu[j];
                    }
                }
                if farkas > 1e-4 * dual_scale {
                    return QpResult { status: QpStatus::Infeasible, x, y, iterations: it as u64 };
                }
            }
        }

        if mu < 0.99 * best_mu {
            best_mu = mu;
            stall = 0;
        } else {
            stall += 1;
            if stall >= 15 && p_rel <= 1e-4 && d_rel <= 1e-4 && gap_rel <= 1e-4 && mu_rel <= 1e-4 {
                return QpResult { status: QpStatus::Optimal, x, y, iterations: it as u64 };
            }
            if stall >= 35 {
                return QpResult { status: QpStatus::Numerical, x, y, iterations: it as u64 };
            }
        }

        // Assemble and factorize the regularized KKT matrix.
        let reg_floor = if stall >= 5 { 1e-10 } else { 1e-12 };
        let rho_p = (1e-10 * mu.max(1e-4)).clamp(reg_floor, 1e-8);
        let rho_d = (1e-10 * mu.max(1e-4)).clamp(reg_floor, 1e-8);
        for j in 0..n {
            let mut dj = rho_p;
            if has_l[j] {
                dj += (zl[j] / sl[j]).min(1e20);
            }
            if has_u[j] {
                dj += (zu[j] / su[j]).min(1e20);
            }
            d_primal[j] = dj;
        }
        assemble(&mut ldl, &d_primal, rho_d);
        ldl.factorize(1e-13, 1e-10);

        // 1. Predictor (affine-scaling) step: r_zl = -sl * zl, r_zu = -su * zu.
        for j in 0..n {
            let mut rx = -rc[j];
            if has_l[j] {
                rx += zl[j]; // -(-sl * zl) / sl
            }
            if has_u[j] {
                rx -= zu[j]; // +(-su * zu) / su
            }
            rhs[j] = rx;
        }
        rhs[n..].copy_from_slice(&rb);
        solve_kkt(&mut ldl, p, &d_primal, rho_d, &rhs, &mut u_sol, &mut res, &mut du);
        dx_aff.copy_from_slice(&u_sol[..n]);
        for j in 0..n {
            dzl_aff[j] = if has_l[j] { (-sl[j] * zl[j] - zl[j] * dx_aff[j]) / sl[j] } else { 0.0 };
            dzu_aff[j] = if has_u[j] { (-su[j] * zu[j] + zu[j] * dx_aff[j]) / su[j] } else { 0.0 };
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
        for j in 0..n {
            let mut rx = -rc[j];
            if has_l[j] {
                let rzl = target - sl[j] * zl[j] - dx_aff[j] * dzl_aff[j];
                rx -= rzl / sl[j];
            }
            if has_u[j] {
                let rzu = target - su[j] * zu[j] + dx_aff[j] * dzu_aff[j];
                rx += rzu / su[j];
            }
            rhs[j] = rx;
        }
        rhs[n..].copy_from_slice(&rb);
        solve_kkt(&mut ldl, p, &d_primal, rho_d, &rhs, &mut u_sol, &mut res, &mut du);
        dx_cur.copy_from_slice(&u_sol[..n]);
        dy_cur.copy_from_slice(&u_sol[n..]);
        for j in 0..n {
            dzl[j] = if has_l[j] { (target - sl[j] * zl[j] - dx_aff[j] * dzl_aff[j] - zl[j] * dx_cur[j]) / sl[j] } else { 0.0 };
            dzu[j] = if has_u[j] { (target - su[j] * zu[j] + dx_aff[j] * dzu_aff[j] + zu[j] * dx_cur[j]) / su[j] } else { 0.0 };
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
        if alpha < 0.99 && target > 0.0 {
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
                            rx -= dv / sl[j];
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
                            rx += dv / su[j];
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
                solve_kkt(&mut ldl, p, &d_primal, rho_d, &rhs, &mut u_sol, &mut res, &mut du);
                for j in 0..n {
                    let dxc = u_sol[j];
                    dx_try[j] = dx_cur[j] + dxc;
                    dzl_try[j] = if has_l[j] { dzl[j] + (corr_l[j] - zl[j] * dxc) / sl[j] } else { 0.0 };
                    dzu_try[j] = if has_u[j] { dzu[j] + (corr_u[j] + zu[j] * dxc) / su[j] } else { 0.0 };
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
