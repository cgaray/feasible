//! Matrix-free Restarted Primal–Dual Hybrid Gradient (PDLP) solver for LPs.
//!
//! Clean-room implementation of restarted PDHG (Chambolle & Pock 2011;
//! Applegate, Díaz, Hinder, Lu, Lubin, O'Donoghue & Schudy, "Practical
//! Large-Scale Linear Programming using Primal-Dual Hybrid Gradient",
//! NeurIPS 2021):
//!
//! * Pock–Chambolle (`alpha = 1`) + Ruiz power-of-two equilibration,
//! * Malitsky–Pock / Applegate adaptive step size `eta` and primal weight `omega`,
//! * Ergodic iterate averaging with normalized KKT merit restarts,
//! * Outward-rounded Farkas primal-infeasibility ray certification, and
//! * Andersen–Ye / Megiddo crossover + dual-simplex basis polish to return a
//!   full vertex basis and high-precision KKT duals.

use crate::time::Instant;

use super::certify::verify_lpdata_farkas;
use super::crossover;
use super::data::LpData;
use super::params::{LpParams, LpResult, LpStatus, nonbasic_status};
use crate::simd;
use crate::solution::{BasisStatus, Error};

#[derive(Clone, Copy, PartialEq, Eq)]
enum PdhgEnd {
    Converged,
    Infeasible,
    Fallback,
    IterationLimit,
    TimeLimit,
}

/// Solve `data` via restarted matrix-free PDHG followed by crossover + polish.
pub(crate) fn solve(data: &LpData, params: &LpParams, col_bounds: Option<(&[f64], &[f64])>) -> Result<LpResult, Error> {
    let start = Instant::now();
    let (m, n) = (data.m, data.n);
    let mut lb = data.lb.clone();
    let mut ub = data.ub.clone();
    if let Some((cl, cu)) = col_bounds {
        lb[m..].copy_from_slice(cl);
        ub[m..].copy_from_slice(cu);
    }

    for k in 0..m + n {
        let tol = params.tol_bnd * (1.0 + lb[k].abs().min(ub[k].abs()));
        if lb[k] > ub[k] + tol {
            return Ok(LpResult {
                status: LpStatus::Infeasible,
                obj: f64::NAN,
                x: vec![0.0; m + n],
                d: vec![0.0; m + n],
                stat: (0..m + n).map(|i| if i < m { BasisStatus::Basic } else { BasisStatus::AtLower }).collect(),
                iterations: 0,
            });
        }
        if lb[k] > ub[k] {
            let mid = 0.5 * (lb[k] + ub[k]);
            lb[k] = mid;
            ub[k] = mid;
        }
    }

    if m == 0 || n == 0 {
        return super::ipm::simplex_finish(data, params, col_bounds, None, 0);
    }
    if params.iteration_limit == 0 {
        return Ok(stopped_result(m, n, &lb, &ub, LpStatus::IterationLimit, 0));
    }

    // Power-of-two Pock-Chambolle + Ruiz scaling on `A` (`m x n`), guarded against overflow.
    let (dr, dc, a_col_vals, a_row_vals) = scale_pock_chambolle(data, &lb, &ub);

    let lr: Vec<f64> = (0..m).map(|i| lb[i] * dr[i]).collect();
    let ur: Vec<f64> = (0..m).map(|i| ub[i] * dr[i]).collect();
    let xl: Vec<f64> = (0..n).map(|j| lb[m + j] / dc[j]).collect();
    let xu: Vec<f64> = (0..n).map(|j| ub[m + j] / dc[j]).collect();
    let mut c: Vec<f64> = (0..n).map(|j| data.c[m + j] * dc[j]).collect();

    // Scale objective & RHS magnitudes separately to keep initial primal weight balanced
    // without overflowing on extreme bounds like `1e155`.
    let b_inf = (0..m)
        .map(|i| {
            let a = if lr[i].is_finite() { lr[i].abs() } else { 0.0 };
            let b = if ur[i].is_finite() { ur[i].abs() } else { 0.0 };
            a.max(b)
        })
        .fold(0.0f64, f64::max);
    let c_inf = simd::inf_norm(&c);
    let c_scale = if c_inf > 1e6 || (c_inf > 0.0 && c_inf < 1e-6) {
        let p = (1.0 / c_inf).log2().round().clamp(-500.0, 500.0).exp2();
        if c.iter().all(|&v| (v * p).is_finite()) {
            for v in &mut c {
                *v *= p;
            }
            p
        } else {
            1.0
        }
    } else {
        1.0
    };
    let c_norm = simd::inf_norm(&c);

    // Estimate `||A||_2` via 6 power-iteration steps (safe infinity-scaled normalization).
    let norm_a = estimate_spectral_norm(data, &a_col_vals, &a_row_vals).max(1e-6);
    let mut eta = 0.9 / norm_a;
    let mut omega =
        if b_inf > 1e-12 && c_norm > 1e-12 && (c_norm / b_inf).is_finite() { (c_norm / b_inf).clamp(1e-6, 1e6) } else { 1.0 };

    // Initial feasible box projection `x` and dual `y = 0`.
    let mut x: Vec<f64> = (0..n)
        .map(|j| match (xl[j].is_finite(), xu[j].is_finite()) {
            (true, true) => 0.5 * xl[j] + 0.5 * xu[j],
            (true, false) => xl[j].max(0.0),
            (false, true) => xu[j].min(0.0),
            (false, false) => 0.0,
        })
        .collect();
    let mut y = vec![0.0f64; m];

    let mut x_anc = x.clone();
    let mut y_anc = y.clone();
    let mut x_sum = vec![0.0f64; n];
    let mut y_sum = vec![0.0f64; m];
    let mut w_sum = 0.0f64;

    let mut ax = vec![0.0f64; m];
    let mut ax_next = vec![0.0f64; m];
    let mut aty = vec![0.0f64; n];
    let mut x_next = vec![0.0f64; n];
    let mut y_next = vec![0.0f64; m];
    let mut y_cand = vec![0.0f64; m];

    mul_a(data, &a_col_vals, &x, &mut ax);
    mul_at(data, &a_row_vals, &y, &mut aty);

    let max_pdlp_iters: u64 = params.iteration_limit.min(20_000);
    let check_every: u64 = 64;
    let mut anchor_merit = eval_kkt_merit(data, &a_col_vals, &a_row_vals, &c, &lr, &ur, &xl, &xu, &x, &y, b_inf, c_norm);
    let mut best_merit = anchor_merit;
    let mut best_x = x.clone();
    let mut best_y = y.clone();
    let mut epoch_len = 0u64;
    let mut stall_checks = 0u32;
    let mut iters_done = 0u64;
    let mut end = PdhgEnd::Fallback;

    while iters_done < max_pdlp_iters {
        if iters_done.is_multiple_of(32) && (params.interrupted() || params.deadline.is_some_and(|d| Instant::now() >= d)) {
            end = PdhgEnd::TimeLimit;
            break;
        }

        // One adaptive Chambolle-Pock primal-dual step with line search on `eta`.
        let mut accepted = false;
        for _bt in 0..8 {
            let sigma = eta / omega;
            let tau = eta * omega;
            if !sigma.is_finite() || !tau.is_finite() || sigma <= 0.0 || tau <= 0.0 {
                break;
            }
            for j in 0..n {
                x_next[j] = (x[j] - sigma * (c[j] - aty[j])).clamp(xl[j], xu[j]);
            }
            mul_a(data, &a_col_vals, &x_next, &mut ax_next);
            for i in 0..m {
                if !lr[i].is_finite() && !ur[i].is_finite() {
                    y_next[i] = 0.0;
                } else {
                    let ax_bar = 2.0 * ax_next[i] - ax[i];
                    let q = y[i] - tau * ax_bar;
                    let z = (-q / tau).clamp(lr[i], ur[i]);
                    y_next[i] = q + tau * z;
                }
            }
            // Check Malitsky-Pock / Applegate interaction condition using overflow-safe scaling.
            let dx_inf = max_abs_diff(&x_next, &x);
            let dy_inf = max_abs_diff(&y_next, &y);
            if !dx_inf.is_finite() || !dy_inf.is_finite() {
                eta *= 0.5;
                continue;
            }
            if dx_inf == 0.0 && dy_inf == 0.0 {
                accepted = true;
                break;
            }
            let scale = dx_inf.max(dy_inf).max(1e-300);
            let mut dx2 = 0.0f64;
            for j in 0..n {
                let d = (x_next[j] - x[j]) / scale;
                dx2 += d * d;
            }
            let mut dy2 = 0.0f64;
            let mut inter = 0.0f64;
            for i in 0..m {
                let dy = (y_next[i] - y[i]) / scale;
                let dax = (ax_next[i] - ax[i]) / scale;
                dy2 += dy * dy;
                inter += dy * dax;
            }
            let movement = 0.5 * (dx2 / sigma + dy2 / tau);
            if inter.abs() <= 0.95 * movement || movement == 0.0 {
                let ratio = if inter.abs() > 0.0 { (0.9 * movement / inter.abs()).min(1.15) } else { 1.1 };
                eta = (eta * ratio).clamp(1e-12 / norm_a, 1e6 / norm_a);
                accepted = true;
                break;
            }
            eta *= 0.5;
        }
        if !accepted {
            end = PdhgEnd::Fallback;
            break;
        }

        x.copy_from_slice(&x_next);
        y.copy_from_slice(&y_next);
        ax.copy_from_slice(&ax_next);
        mul_at(data, &a_row_vals, &y, &mut aty);

        let w = eta;
        for j in 0..n {
            x_sum[j] += w * x[j];
        }
        for i in 0..m {
            y_sum[i] += w * y[i];
        }
        w_sum += w;
        epoch_len += 1;
        iters_done += 1;

        if iters_done >= params.iteration_limit {
            let cur_m = eval_kkt_merit(data, &a_col_vals, &a_row_vals, &c, &lr, &ur, &xl, &xu, &x, &y, b_inf, c_norm);
            end = if cur_m <= 1e-7 { PdhgEnd::Converged } else { PdhgEnd::IterationLimit };
            if cur_m < best_merit {
                best_x.copy_from_slice(&x);
                best_y.copy_from_slice(&y);
            }
            break;
        }

        if epoch_len.is_multiple_of(check_every) {
            let cur_m = eval_kkt_merit(data, &a_col_vals, &a_row_vals, &c, &lr, &ur, &xl, &xu, &x, &y, b_inf, c_norm);
            let (cand_m, use_avg) = if w_sum > 0.0 {
                let inv_w = 1.0 / w_sum;
                for j in 0..n {
                    x_next[j] = (x_sum[j] * inv_w).clamp(xl[j], xu[j]);
                }
                for i in 0..m {
                    y_next[i] = y_sum[i] * inv_w;
                }
                let avg_m =
                    eval_kkt_merit(data, &a_col_vals, &a_row_vals, &c, &lr, &ur, &xl, &xu, &x_next, &y_next, b_inf, c_norm);
                if avg_m < cur_m { (avg_m, true) } else { (cur_m, false) }
            } else {
                (cur_m, false)
            };

            if cand_m < best_merit {
                if cand_m < 0.9 * best_merit {
                    stall_checks = 0;
                } else {
                    stall_checks += 1;
                }
                best_merit = cand_m;
                if use_avg {
                    best_x.copy_from_slice(&x_next);
                    best_y.copy_from_slice(&y_next);
                } else {
                    best_x.copy_from_slice(&x);
                    best_y.copy_from_slice(&y);
                }
            } else {
                stall_checks += 1;
            }

            if best_merit <= 1e-7 {
                end = PdhgEnd::Converged;
                break;
            }

            // Outward-rounded Farkas primal-infeasibility check on diverging duals.
            let y_inf = simd::inf_norm(&y);
            if y_inf > 1e5 * (1.0 + c_norm) {
                for i in 0..m {
                    y_cand[i] = y[i] * dr[i] / c_scale;
                }
                if verify_lpdata_farkas(data, &lb, &ub, &y_cand) {
                    end = PdhgEnd::Infeasible;
                    break;
                }
            }
            // Early handoff on diverging primal ray or prolonged first-order plateau.
            let x_inf = simd::inf_norm(&x);
            if (x_inf > 1e9 * (1.0 + b_inf) && iters_done >= 256) || stall_checks >= 25 {
                end = if best_merit <= 1e-3 { PdhgEnd::Converged } else { PdhgEnd::Fallback };
                break;
            }

            // Restart condition (Applegate et al.): sufficient decay `<= 0.5 * anchor_merit`
            // or artificial restart every 512 steps.
            if cand_m <= 0.5 * anchor_merit || epoch_len >= 512 {
                if use_avg {
                    x.copy_from_slice(&x_next);
                    y.copy_from_slice(&y_next);
                    mul_a(data, &a_col_vals, &x, &mut ax);
                    mul_at(data, &a_row_vals, &y, &mut aty);
                }
                // Primal weight update from anchor displacement.
                let dx = l2_diff_scaled(&x, &x_anc);
                let dy = l2_diff_scaled(&y, &y_anc);
                if dx > 1e-16 && dy > 1e-16 && (dy / dx).is_finite() {
                    omega = (0.5 * (dy / dx).ln() + 0.5 * omega.ln()).exp().clamp(1e-6, 1e6);
                }
                x_anc.copy_from_slice(&x);
                y_anc.copy_from_slice(&y);
                x_sum.fill(0.0);
                y_sum.fill(0.0);
                w_sum = 0.0;
                epoch_len = 0;
                anchor_merit = cand_m;
            }
        }
    }

    if params.verbose {
        eprintln!("pdlp: {} iterations, best_merit {:.2e}, {:.3}s", iters_done, best_merit, start.elapsed().as_secs_f64());
    }

    match end {
        PdhgEnd::TimeLimit => Ok(stopped_result(m, n, &lb, &ub, LpStatus::TimeLimit, iters_done)),
        PdhgEnd::IterationLimit => Ok(stopped_result(m, n, &lb, &ub, LpStatus::IterationLimit, iters_done)),
        PdhgEnd::Infeasible => Ok(LpResult {
            status: LpStatus::Infeasible,
            obj: f64::NAN,
            x: vec![0.0; m + n],
            d: vec![0.0; m + n],
            stat: (0..m + n)
                .map(|k| if k < m { BasisStatus::Basic } else { nonbasic_status(lb[k], ub[k], BasisStatus::AtLower) })
                .collect(),
            iterations: iters_done,
        }),
        PdhgEnd::Fallback => {
            let mut rem = params.clone();
            rem.iteration_limit = params.iteration_limit.saturating_sub(iters_done);
            super::ipm::simplex_finish(data, &rem, col_bounds, None, iters_done)
        }
        PdhgEnd::Converged => {
            // Map `(best_x, best_y)` back to `LpData` space, run crossover + simplex clean-up.
            let mut x_lp = vec![0.0; m + n];
            for j in 0..n {
                let v = (best_x[j] * dc[j]).clamp(lb[m + j], ub[m + j]);
                x_lp[m + j] = v;
                if v != 0.0 {
                    for p in data.col_start[j]..data.col_start[j + 1] {
                        x_lp[data.row_idx[p]] += data.vals[p] * v;
                    }
                }
            }
            let mut d_lp = vec![0.0; m + n];
            for i in 0..m {
                // `Engine` row reduced-cost convention: `d[i] = y_min[i]` where `c_j - sum A_ij d[i] = rc_j`.
                d_lp[i] = best_y[i] * dr[i] / c_scale;
            }
            for j in 0..n {
                let mut rc = data.c[m + j];
                for p in data.col_start[j]..data.col_start[j + 1] {
                    rc -= data.vals[p] * d_lp[data.row_idx[p]];
                }
                d_lp[m + j] = rc;
            }
            let mut rem = params.clone();
            rem.iteration_limit = params.iteration_limit.saturating_sub(iters_done);
            let basis = crossover::crossover(data, &lb, &ub, &x_lp, &d_lp, &rem, params.verbose);
            super::ipm::simplex_finish(data, &rem, col_bounds, Some(&basis), iters_done)
        }
    }
}

fn stopped_result(m: usize, n: usize, lb: &[f64], ub: &[f64], status: LpStatus, iterations: u64) -> LpResult {
    LpResult {
        status,
        obj: f64::NAN,
        x: vec![0.0; m + n],
        d: vec![0.0; m + n],
        stat: (0..m + n)
            .map(|k| if k < m { BasisStatus::Basic } else { nonbasic_status(lb[k], ub[k], BasisStatus::AtLower) })
            .collect(),
        iterations,
    }
}

fn mul_a(data: &LpData, a_col_vals: &[f64], x: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for (j, &xj) in x.iter().enumerate() {
        if xj != 0.0 {
            for p in data.col_start[j]..data.col_start[j + 1] {
                out[data.row_idx[p]] += a_col_vals[p] * xj;
            }
        }
    }
}

fn mul_at(data: &LpData, a_row_vals: &[f64], y: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for (i, &yi) in y.iter().enumerate() {
        if yi != 0.0 {
            for p in data.row_start[i]..data.row_start[i + 1] {
                out[data.col_idx[p]] += a_row_vals[p] * yi;
            }
        }
    }
}

fn scale_pock_chambolle(data: &LpData, lb: &[f64], ub: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let (m, n) = (data.m, data.n);
    let pow2 = |v: f64| if v.is_finite() && v > 0.0 { v.log2().round().clamp(-500.0, 500.0).exp2() } else { 1.0 };

    let mut dr = vec![1.0f64; m];
    let mut dc = vec![1.0f64; n];

    // 4 Ruiz l_inf passes + 1 Pock-Chambolle l_1 pass (`alpha = 1`).
    let mut rmax = vec![0.0f64; m];
    for _ in 0..4 {
        rmax.fill(0.0);
        for j in 0..n {
            for p in data.col_start[j]..data.col_start[j + 1] {
                let i = data.row_idx[p];
                rmax[i] = rmax[i].max((data.vals[p] * dr[i] * dc[j]).abs());
            }
        }
        for i in 0..m {
            if rmax[i] > 0.0 {
                dr[i] /= rmax[i].sqrt();
            }
        }
        for j in 0..n {
            let mut cmax = 0.0f64;
            for p in data.col_start[j]..data.col_start[j + 1] {
                cmax = cmax.max((data.vals[p] * dr[data.row_idx[p]] * dc[j]).abs());
            }
            if cmax > 0.0 {
                dc[j] /= cmax.sqrt();
            }
        }
    }
    // Pock-Chambolle pass (`dr_i /= sqrt(sum_j |A_ij|)`).
    rmax.fill(0.0);
    for j in 0..n {
        for p in data.col_start[j]..data.col_start[j + 1] {
            let i = data.row_idx[p];
            rmax[i] += (data.vals[p] * dr[i] * dc[j]).abs();
        }
    }
    for i in 0..m {
        if rmax[i] > 0.0 && rmax[i].is_finite() {
            dr[i] /= rmax[i].sqrt();
        }
    }
    for j in 0..n {
        let mut csum = 0.0f64;
        for p in data.col_start[j]..data.col_start[j + 1] {
            csum += (data.vals[p] * dr[data.row_idx[p]] * dc[j]).abs();
        }
        if csum > 0.0 && csum.is_finite() {
            dc[j] /= csum.sqrt();
        }
    }

    for v in &mut dr {
        *v = pow2(*v);
    }
    for v in &mut dc {
        *v = pow2(*v);
    }

    // Verify no finite bound, cost, or entry overflows under `(dr, dc)`.
    let finite_ok = |old: f64, new: f64| !old.is_finite() || new.is_finite();
    let mut ok = (0..m).all(|i| finite_ok(lb[i], lb[i] * dr[i]) && finite_ok(ub[i], ub[i] * dr[i]))
        && (0..n).all(|j| {
            finite_ok(lb[m + j], lb[m + j] / dc[j])
                && finite_ok(ub[m + j], ub[m + j] / dc[j])
                && finite_ok(data.c[m + j], data.c[m + j] * dc[j])
        });
    if ok {
        for j in 0..n {
            for p in data.col_start[j]..data.col_start[j + 1] {
                if !(data.vals[p] * dr[data.row_idx[p]] * dc[j]).is_finite() {
                    ok = false;
                    break;
                }
            }
        }
    }
    if !ok {
        dr.fill(1.0);
        dc.fill(1.0);
    }

    let mut a_col = data.vals.clone();
    for j in 0..n {
        for p in data.col_start[j]..data.col_start[j + 1] {
            a_col[p] *= dr[data.row_idx[p]] * dc[j];
        }
    }
    let mut a_row = data.row_vals.clone();
    for i in 0..m {
        for p in data.row_start[i]..data.row_start[i + 1] {
            a_row[p] *= dr[i] * dc[data.col_idx[p]];
        }
    }
    (dr, dc, a_col, a_row)
}

fn estimate_spectral_norm(data: &LpData, a_col_vals: &[f64], a_row_vals: &[f64]) -> f64 {
    let (m, n) = (data.m, data.n);
    let mut v: Vec<f64> = (0..n).map(|j| 1.0 / (1.0 + (j % 7) as f64)).collect();
    let mut u = vec![0.0f64; m];
    let mut norm = 1.0f64;
    for _ in 0..6 {
        let vn = l2_norm_safe(&v);
        if vn <= 0.0 {
            break;
        }
        for x in &mut v {
            *x /= vn;
        }
        mul_a(data, a_col_vals, &v, &mut u);
        norm = l2_norm_safe(&u);
        if norm <= 0.0 {
            break;
        }
        mul_at(data, a_row_vals, &u, &mut v);
    }
    norm
}

fn l2_norm_safe(v: &[f64]) -> f64 {
    let mx = simd::inf_norm(v);
    if mx == 0.0 || !mx.is_finite() {
        return mx;
    }
    let s: f64 = v.iter().map(|&x| (x / mx) * (x / mx)).sum();
    mx * s.sqrt()
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max)
}

fn l2_diff_scaled(a: &[f64], b: &[f64]) -> f64 {
    let mx = max_abs_diff(a, b);
    if mx == 0.0 || !mx.is_finite() {
        return mx;
    }
    let s: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) / mx).powi(2)).sum();
    mx * s.sqrt()
}

#[allow(clippy::too_many_arguments)]
fn eval_kkt_merit(
    data: &LpData,
    a_col_vals: &[f64],
    a_row_vals: &[f64],
    c: &[f64],
    lr: &[f64],
    ur: &[f64],
    xl: &[f64],
    xu: &[f64],
    x: &[f64],
    y: &[f64],
    b_inf: f64,
    c_norm: f64,
) -> f64 {
    let (m, n) = (data.m, data.n);
    let mut ax = vec![0.0f64; m];
    let mut aty = vec![0.0f64; n];
    mul_a(data, a_col_vals, x, &mut ax);
    mul_at(data, a_row_vals, y, &mut aty);

    let mut p_viol = 0.0f64;
    let mut dobj = 0.0f64;
    for i in 0..m {
        let pv = (lr[i] - ax[i]).max(ax[i] - ur[i]).max(0.0);
        p_viol = p_viol.max(pv);
        let yi = y[i];
        if yi > 0.0 {
            if lr[i].is_finite() {
                dobj += yi * lr[i];
            } else {
                p_viol = f64::INFINITY;
            }
        } else if yi < 0.0 {
            if ur[i].is_finite() {
                dobj += yi * ur[i];
            } else {
                p_viol = f64::INFINITY;
            }
        }
    }

    let mut d_viol = 0.0f64;
    let mut pobj = 0.0f64;
    for j in 0..n {
        pobj += c[j] * x[j];
        let rc = c[j] - aty[j];
        if rc > 0.0 {
            if xl[j].is_finite() {
                dobj += rc * xl[j];
            } else {
                d_viol = d_viol.max(rc);
            }
        } else if rc < 0.0 {
            if xu[j].is_finite() {
                dobj += rc * xu[j];
            } else {
                d_viol = d_viol.max(-rc);
            }
        }
    }

    let p_rel = p_viol / (1.0 + b_inf);
    let d_rel = d_viol / (1.0 + c_norm);
    let gap_rel = (pobj - dobj).abs() / (1.0 + pobj.abs() + dobj.abs());
    p_rel.max(d_rel).max(gap_rel)
}
