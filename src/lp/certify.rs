//! Rigorous (floating-point safe) dual bounds for LPs.
//!
//! Any dual vector `y` gives a valid bound on the optimal value of
//! `min c^T x s.t. lr <= A x <= ur, l <= x <= u`:
//!
//! ```text
//!   z* >= sum_i (y_i > 0 ? y_i lr_i : y_i ur_i)
//!        + sum_j min_{x_j in [l_j, u_j]} (c_j - (A^T y)_j) x_j
//! ```
//!
//! Evaluated with outward rounding (every operation widened by one ulp,
//! which encloses the exact result since round-to-nearest errs by at most
//! half an ulp), the result is a mathematically proven bound for the model
//! data as given, independent of the numerical accuracy of the solver that
//! produced `y` (Neumaier & Shcherbina 2004, "Safe bounds in linear and
//! mixed-integer linear programming", Math. Programming 99).

use super::data::LpData;
use crate::problem::{Problem, Sense};

/// Closed interval with outward-rounded IEEE-754 `f64` arithmetic.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Iv {
    pub(crate) lo: f64,
    pub(crate) hi: f64,
}

impl Iv {
    #[inline]
    pub(crate) fn point(v: f64) -> Iv {
        Iv { lo: v, hi: v }
    }

    #[inline]
    pub(crate) fn new(lo: f64, hi: f64) -> Iv {
        Iv { lo, hi }
    }

    #[inline]
    pub(crate) fn midpoint(self) -> f64 {
        0.5 * (self.lo + self.hi)
    }

    #[inline]
    pub(crate) fn add(self, o: Iv) -> Iv {
        Iv { lo: (self.lo + o.lo).next_down(), hi: (self.hi + o.hi).next_up() }
    }

    #[inline]
    pub(crate) fn sub(self, o: Iv) -> Iv {
        Iv { lo: (self.lo - o.hi).next_down(), hi: (self.hi - o.lo).next_up() }
    }

    #[inline]
    pub(crate) fn neg(self) -> Iv {
        Iv { lo: -self.hi, hi: -self.lo }
    }

    /// Product with a (finite) point value.
    #[inline]
    pub(crate) fn mul_point(self, b: f64) -> Iv {
        if b == 0.0 || (self.lo == 0.0 && self.hi == 0.0) {
            return Iv { lo: 0.0, hi: 0.0 };
        }
        let (p, q) = (self.lo * b, self.hi * b);
        let (lo, hi) = if p <= q { (p, q) } else { (q, p) };
        Iv { lo: lo.next_down(), hi: hi.next_up() }
    }

    /// Outward-rounded enclosure of `{ d * x : d in self, x in [l, u] }`.
    #[inline]
    pub(crate) fn mul_range(self, l: f64, u: f64) -> Iv {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for dv in [self.lo, self.hi] {
            for xv in [l, u] {
                let p = if dv == 0.0 || xv == 0.0 { 0.0 } else { dv * xv };
                if p.is_nan() {
                    return Iv { lo: f64::NEG_INFINITY, hi: f64::INFINITY };
                }
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        // Finite products can overflow. The inward neighbor of +inf (or
        // -inf) still bounds the exact product on the opposite side.
        Iv { lo: lo.next_down(), hi: hi.next_up() }
    }

    /// Upper bound of `num / den` for `num >= 0` and `den > 0` (rounded up).
    #[inline]
    pub(crate) fn div_nonneg_pos_hi(num: f64, den: f64) -> f64 {
        if num <= 0.0 { 0.0 } else { (num / den).next_up() }
    }
}

/// Lower bound of `d * x` over `d in [dlo, dhi]`, `x in [l, u]` (rounded down).
pub(crate) fn min_product(d: Iv, l: f64, u: f64) -> f64 {
    d.mul_range(l, u).lo
}

/// A proven bound on the optimal objective value of the LP relaxation of
/// `model` from row duals `y` (model sense, as reported by
/// [`Solution::dual`](crate::Solution::dual)): a lower bound for
/// minimization, an upper bound for maximization. May be infinite when `y`
/// is useless (e.g. infinite bounds with the wrong reduced-cost sign).
pub(crate) fn safe_dual_bound(model: &Problem, y: &[f64]) -> f64 {
    // work with min c^T x; for maximization negate costs and duals
    let s = if model.sense == Sense::Maximize { -1.0 } else { 1.0 };
    let m = model.rows.len();
    // dual entries that would multiply an infinite row bound are set to 0
    // (any y gives a valid bound; this one is just weaker)
    let y: Vec<f64> = (0..m)
        .map(|i| {
            let v = s * y[i];
            let r = &model.rows[i];
            if !v.is_finite() || (v > 0.0 && !r.lb.is_finite()) || (v < 0.0 && !r.ub.is_finite()) { 0.0 } else { v }
        })
        .collect();
    let mut total = Iv::point(s * model.obj_offset);
    for (i, &v) in y.iter().enumerate() {
        if v != 0.0 {
            let b = if v > 0.0 { model.rows[i].lb } else { model.rows[i].ub };
            total = total.add(Iv::point(v).mul_point(b));
        }
    }
    let mut boxed: Option<(Vec<f64>, Vec<f64>)> = None;
    for (j, col) in model.cols.iter().enumerate() {
        // d_j = c_j - sum_i a_ij y_i, enclosed
        let mut d = Iv::point(s * col.obj);
        for &(i, a) in &col.coefs {
            if y[i] != 0.0 {
                d = d.sub(Iv::point(y[i]).mul_point(a));
            }
        }
        let mut t = min_product(d, col.lb, col.ub);
        if t == f64::NEG_INFINITY {
            // An infinite bound meets a reduced cost of the wrong sign (often
            // just round-off on a basic column): use the rigorous box implied
            // by the constraints instead.
            let (bl, bu) = boxed.get_or_insert_with(|| rigorous_box(model));
            t = min_product(d, bl[j], bu[j]);
            if t == f64::NEG_INFINITY {
                return s * f64::NEG_INFINITY;
            }
        }
        total = total.add(Iv::point(t));
    }
    s * total.lo
}

/// Column bounds tightened by iterated activity-based propagation over all
/// rows, rounded outward, so the box contains every feasible point.
fn rigorous_box(model: &Problem) -> (Vec<f64>, Vec<f64>) {
    let m = model.rows.len();
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    for (j, col) in model.cols.iter().enumerate() {
        for &(i, a) in &col.coefs {
            if a != 0.0 {
                rows[i].push((j, a));
            }
        }
    }
    let mut lb: Vec<f64> = model.cols.iter().map(|c| c.lb).collect();
    let mut ub: Vec<f64> = model.cols.iter().map(|c| c.ub).collect();
    for _pass in 0..30 {
        let mut changed = false;
        for (i, row) in rows.iter().enumerate() {
            let (rl, ru) = (model.rows[i].lb, model.rows[i].ub);
            // activity bounds with counts of infinite contributions
            let (mut lo, mut hi) = (Iv::point(0.0), Iv::point(0.0));
            let (mut lo_inf, mut hi_inf) = (0usize, 0usize);
            let term = |a: f64, l: f64, u: f64| -> (f64, f64) {
                let (tl, th) = if a > 0.0 { (l, u) } else { (u, l) };
                let lo = if tl.is_finite() { Iv::point(tl).mul_point(a).lo } else { f64::NEG_INFINITY };
                let hi = if th.is_finite() { Iv::point(th).mul_point(a).hi } else { f64::INFINITY };
                (lo, hi)
            };
            for &(j, a) in row {
                let (tl, th) = term(a, lb[j], ub[j]);
                if tl.is_finite() {
                    lo = lo.add(Iv::point(tl))
                } else {
                    lo_inf += 1
                }
                if th.is_finite() { hi = hi.add(Iv::point(th)) } else { hi_inf += 1 }
            }
            for &(j, a) in row {
                let (tl, th) = term(a, lb[j], ub[j]);
                // a x_j <= ru - (min activity of the rest)
                let rest_lo = match (lo_inf, tl.is_finite()) {
                    (0, _) => Some(lo.sub(Iv::point(tl)).lo),
                    (1, false) => Some(lo.lo),
                    _ => None,
                };
                // a x_j >= rl - (max activity of the rest)
                let rest_hi = match (hi_inf, th.is_finite()) {
                    (0, _) => Some(hi.sub(Iv::point(th)).hi),
                    (1, false) => Some(hi.hi),
                    _ => None,
                };
                let up = rest_lo.filter(|_| ru.is_finite()).map(|r| (ru - r).next_up());
                let dn = rest_hi.filter(|_| rl.is_finite()).map(|r| (rl - r).next_down());
                // a x_j in [dn, up]
                let (xl, xu) = if a > 0.0 {
                    (dn.map(|v| (v / a).next_down()), up.map(|v| (v / a).next_up()))
                } else {
                    (up.map(|v| (v / a).next_down()), dn.map(|v| (v / a).next_up()))
                };
                if let Some(v) = xl {
                    // only accept meaningful tightenings (avoid endless creep)
                    if v > lb[j] + 1e-9 * (1.0 + v.abs()) {
                        lb[j] = v;
                        changed = true;
                    }
                }
                if let Some(v) = xu
                    && v < ub[j] - 1e-9 * (1.0 + v.abs())
                {
                    ub[j] = v;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    (lb, ub)
}

/// Rigorous outward-rounded lower bound on `sum_{j=0}^{n-1} c_{m+j} x_{m+j}`
/// in internal `LpData` minimization space from row duals `row_d` (`d[..m]`),
/// over row sides `data.lb[..m]..=data.ub[..m]` and column box `col_lb..=col_ub`.
/// Optionally also returns outward-rounded column reduced costs `rc_j`.
pub(crate) fn safe_dual_bound_lpdata(
    data: &LpData,
    row_d: &[f64],
    col_lb: &[f64],
    col_ub: &[f64],
    want_rc: bool,
) -> (f64, Vec<Iv>) {
    let (m, n) = (data.m, data.n);
    let mut w: Vec<f64> = (0..m)
        .map(|i| {
            let v = row_d[i];
            let (rl, ru) = (data.lb[i], data.ub[i]);
            if !v.is_finite() || (v > 0.0 && !rl.is_finite()) || (v < 0.0 && !ru.is_finite()) { 0.0 } else { v }
        })
        .collect();
    // Repair tiny wrong-sign reduced-cost intervals on unbounded columns
    // (such as epigraph or non-negative continuous flow variables) by nudging
    // an incident unrepaired row's dual so `d` has the sign required for a
    // finite lower bound without invoking full-matrix box propagation.
    let mut repaired_row = vec![false; m];
    for j in 0..n {
        if col_lb[j].is_finite() && col_ub[j].is_finite() {
            continue;
        }
        let mut d_iv = Iv::point(data.c[m + j]);
        for p in data.col_start[j]..data.col_start[j + 1] {
            let i = data.row_idx[p];
            if w[i] != 0.0 {
                d_iv = d_iv.sub(Iv::point(w[i]).mul_point(data.vals[p]));
            }
        }
        let need_nonneg = !col_ub[j].is_finite() && d_iv.lo < 0.0;
        let need_nonpos = !col_lb[j].is_finite() && d_iv.hi > 0.0;
        if !(need_nonneg || need_nonpos)
            || (!col_lb[j].is_finite() && !col_ub[j].is_finite() && data.col_start[j + 1] - data.col_start[j] != 1)
        {
            continue;
        }
        let viol = if need_nonneg { -d_iv.lo } else { d_iv.hi };
        if viol > 1e-4 * (1.0 + data.c[m + j].abs()) {
            continue;
        }
        for p in data.col_start[j]..data.col_start[j + 1] {
            let i = data.row_idx[p];
            let aij = data.vals[p];
            if repaired_row[i] || aij.abs() <= 1e-9 {
                continue;
            }
            // Want `new_d_j = d_j - (new_wi - wi) * aij` to clear the violation with a small safety margin.
            let target_shift = if !col_lb[j].is_finite() && !col_ub[j].is_finite() {
                d_iv.midpoint() / aij
            } else if need_nonneg {
                // Need `-(new_wi - wi) * aij >= viol * 1.05 + 1e-15`
                -(viol * 1.05 + 1e-15) / aij
            } else {
                // Need `-(new_wi - wi) * aij <= -(viol * 1.05 + 1e-15)`
                (viol * 1.05 + 1e-15) / aij
            };
            let new_wi = w[i] + target_shift;
            let (rl, ru) = (data.lb[i], data.ub[i]);
            if !new_wi.is_finite() || (new_wi > 0.0 && !rl.is_finite()) || (new_wi < 0.0 && !ru.is_finite()) {
                continue;
            }
            w[i] = new_wi;
            repaired_row[i] = true;
            break;
        }
    }

    let mut total = Iv::point(0.0);
    for (i, &wi) in w.iter().enumerate() {
        if wi != 0.0 {
            let b = if wi > 0.0 { data.lb[i] } else { data.ub[i] };
            total = total.add(Iv::point(wi).mul_point(b));
        }
    }
    let mut rcs = if want_rc { Vec::with_capacity(n) } else { Vec::new() };
    let mut boxed: Option<(Vec<f64>, Vec<f64>)> = None;
    for j in 0..n {
        let mut d = Iv::point(data.c[m + j]);
        for p in data.col_start[j]..data.col_start[j + 1] {
            let i = data.row_idx[p];
            if w[i] != 0.0 {
                d = d.sub(Iv::point(w[i]).mul_point(data.vals[p]));
            }
        }
        if want_rc {
            rcs.push(d);
        }
        let mut t = min_product(d, col_lb[j], col_ub[j]);
        if t == f64::NEG_INFINITY {
            let (bl, bu) = boxed.get_or_insert_with(|| rigorous_box_lpdata(data, col_lb, col_ub));
            t = min_product(d, bl[j], bu[j]);
            if t == f64::NEG_INFINITY {
                return (f64::NEG_INFINITY, rcs);
            }
        }
        total = total.add(Iv::point(t));
    }
    (total.lo, rcs)
}

fn rigorous_box_lpdata(data: &LpData, col_lb: &[f64], col_ub: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut lb = col_lb.to_vec();
    let mut ub = col_ub.to_vec();
    for _pass in 0..3 {
        let mut changed = false;
        for i in 0..data.m {
            let (rl, ru) = (data.lb[i], data.ub[i]);
            if !rl.is_finite() && !ru.is_finite() {
                continue;
            }
            let row = data.row_start[i]..data.row_start[i + 1];
            let (mut lo, mut hi) = (Iv::point(0.0), Iv::point(0.0));
            let (mut lo_inf, mut hi_inf) = (0usize, 0usize);
            for p in row.clone() {
                let (j, a) = (data.col_idx[p], data.row_vals[p]);
                let term = Iv::point(a).mul_range(lb[j], ub[j]);
                if term.lo.is_finite() {
                    lo = lo.add(Iv::point(term.lo))
                } else {
                    lo_inf += 1
                }
                if term.hi.is_finite() { hi = hi.add(Iv::point(term.hi)) } else { hi_inf += 1 }
            }
            for p in row {
                let (j, a) = (data.col_idx[p], data.row_vals[p]);
                if a == 0.0 {
                    continue;
                }
                let term = Iv::point(a).mul_range(lb[j], ub[j]);
                let rest_lo = match (lo_inf, term.lo.is_finite()) {
                    (0, _) => Some(lo.sub(Iv::point(term.lo)).lo),
                    (1, false) => Some(lo.lo),
                    _ => None,
                };
                let rest_hi = match (hi_inf, term.hi.is_finite()) {
                    (0, _) => Some(hi.sub(Iv::point(term.hi)).hi),
                    (1, false) => Some(hi.hi),
                    _ => None,
                };
                let up = rest_lo.filter(|_| ru.is_finite()).map(|r| (ru - r).next_up());
                let dn = rest_hi.filter(|_| rl.is_finite()).map(|r| (rl - r).next_down());
                let (xl, xu) = if a > 0.0 {
                    (dn.map(|v| (v / a).next_down()), up.map(|v| (v / a).next_up()))
                } else {
                    (up.map(|v| (v / a).next_down()), dn.map(|v| (v / a).next_up()))
                };
                if let Some(v) = xl
                    && v > lb[j] + 1e-9 * (1.0 + v.abs())
                {
                    lb[j] = v;
                    changed = true;
                }
                if let Some(v) = xu
                    && v < ub[j] - 1e-9 * (1.0 + v.abs())
                {
                    ub[j] = v;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    (lb, ub)
}

/// Rigorous outward-rounded lower bound on a convex QP in minimization sense
/// (`sign * (0.5 x^T Q x + c^T x + offset)`) over `col_lb..=col_ub` using
/// first-order convexity around `x_ref` and user-sense row duals `duals`.
pub(crate) fn safe_qp_dual_bound_min(model: &Problem, x_ref: &[f64], duals: &[f64], col_lb: &[f64], col_ub: &[f64]) -> f64 {
    safe_convex_dual_bound_min(model, x_ref, duals, &[], &[], col_lb, col_ub)
}

/// Rigorous outward-rounded lower bound on a convex QCP in minimization sense, from
/// user-sense row duals `duals` and multipliers `lambdas[k] >= 0` of the quadratic
/// and cone constraints `model.qconstrs[k]` (empty: all zero), over the box
/// `col_lb..=col_ub`, which must contain every feasible point. `cone_dirs[k]`, when
/// given, is the direction `u` for the cone `model.qconstrs[k]` (from the solver's
/// dual), else it is taken along `alpha x_ref`.
///
/// For a feasible `x`, `f(x) >= f(x) + sum_k lambdas[k] g_k(x)` with `g_k(x) <= 0` the
/// constraints. The right side is convex, so it lies above its tangent at `x_ref`:
/// a linear function, bounded below over the rows and the box as for an LP. A cone
/// constraint `||alpha x|| <= beta x_t` is replaced by the weaker linear one
/// `u'(alpha x) <= beta x_t` with `||u|| <= 1` (Cauchy–Schwarz), `u` pointing along
/// `alpha x_ref`. Any duals and any nonnegative multipliers give a valid bound; good
/// ones a tight bound. Every product is rounded outward.
pub(crate) fn safe_convex_dual_bound_min(
    model: &Problem,
    x_ref: &[f64],
    duals: &[f64],
    lambdas: &[f64],
    cone_dirs: &[Vec<f64>],
    col_lb: &[f64],
    col_ub: &[f64],
) -> f64 {
    let s = if model.sense == Sense::Maximize { -1.0 } else { 1.0 };
    let n = model.cols.len();
    let m = model.rows.len();
    if x_ref.len() != n
        || duals.len() != m
        || !(lambdas.is_empty() || lambdas.len() == model.qconstrs.len())
        || x_ref.iter().any(|v| !v.is_finite())
        || lambdas.iter().any(|l| !(l.is_finite() && *l >= 0.0))
    {
        return f64::NEG_INFINITY;
    }
    let mut grad: Vec<Iv> = (0..n).map(|j| Iv::point(s * model.cols[j].obj)).collect();
    // sum over the quadratic pieces of w * 0.5 x_ref' Q x_ref
    let mut quad_half = Iv::point(0.0);
    // the Hessian H of the Lagrangian, per column: its diagonal and the sum of the
    // absolute values off it (for the curvature kept below)
    let mut h_diag = vec![Iv::point(0.0); n];
    // kappa_j |x_j| terms the cones keep (below)
    let mut kappa = vec![0.0f64; n];
    let mut h_off = vec![Iv::point(0.0); n];
    let mut add_quadratic = |q: &[(usize, usize, f64)], w: f64, grad: &mut [Iv]| {
        for &(i, j, v) in q {
            let wq = Iv::point(w).mul_point(v);
            if i == j {
                h_diag[i] = h_diag[i].add(wq);
            } else {
                let abs = Iv::point(wq.lo.abs().max(wq.hi.abs()));
                h_off[i] = h_off[i].add(abs);
                h_off[j] = h_off[j].add(abs);
            }
            if i == j {
                let xi = x_ref[i];
                grad[i] = grad[i].add(wq.mul_point(xi));
                quad_half = quad_half.add(wq.mul_point(0.5).mul_point(xi).mul_point(xi));
            } else {
                let (xi, xj) = (x_ref[i], x_ref[j]);
                grad[i] = grad[i].add(wq.mul_point(xj));
                grad[j] = grad[j].add(wq.mul_point(xi));
                quad_half = quad_half.add(wq.mul_point(xi).mul_point(xj));
            }
        }
    };
    add_quadratic(&model.quad, s, &mut grad);
    let mut total = Iv::point(s * model.obj_offset);
    for (k, (qc, &lam)) in model.qconstrs.iter().zip(lambdas).enumerate() {
        if lam == 0.0 {
            continue;
        }
        match qc.soc_rhs {
            None => {
                // lam * (0.5 x'Qx + lin'x - ub)
                add_quadratic(&qc.q, lam, &mut grad);
                for &(j, a) in &qc.lin {
                    grad[j] = grad[j].add(Iv::point(lam).mul_point(a));
                }
                total = total.sub(Iv::point(lam).mul_point(qc.ub));
            }
            Some((t, beta)) => {
                // a cone is stored as the diagonal `q_kk = 2 alpha_k^2`
                if qc.q.iter().any(|&(i, j, _)| i != j) {
                    return f64::NEG_INFINITY;
                }
                // lam * (u'(alpha x) - beta x_t), alpha_k = sqrt(q_kk / 2) enclosed
                let alpha: Vec<Iv> =
                    qc.q.iter()
                        .map(|&(_, _, v)| {
                            let r = (0.5 * v).max(0.0).sqrt();
                            Iv::new(r.next_down().max(0.0), r.next_up())
                        })
                        .collect();
                let norm = qc.q.iter().zip(&alpha).map(|(&(j, _, _), a)| (a.midpoint() * x_ref[j]).powi(2)).sum::<f64>().sqrt();
                // For ||w|| <= 1 - eps: ||v|| >= w'v + eps ||v|| >= w'v + (eps / sqrt(K)) sum |v_k|.
                // The last terms absorb the rounding left in the gradient of a free
                // column. The multiplier is raised to lam / (1 - eps), so that its w'v
                // part is the solver's lam u'v.
                const EPS: f64 = 1e-9;
                let lam = lam / (1.0 - EPS);
                let share = EPS / (qc.q.len() as f64).sqrt() * (1.0 - 1e-12);
                for (&(j, _, _), a) in qc.q.iter().zip(&alpha) {
                    kappa[j] += (lam * share * a.lo).next_down().max(0.0);
                }
                let dir: Option<Vec<f64>> = match cone_dirs.get(k) {
                    Some(u) if u.len() == qc.q.len() && u.iter().all(|v| v.is_finite()) => Some(u.clone()),
                    _ if norm > 0.0 => {
                        Some(qc.q.iter().zip(&alpha).map(|(&(j, _, _), a)| a.midpoint() * x_ref[j] / norm).collect())
                    }
                    _ => None,
                };
                if let Some(u) = dir {
                    let mut w: Vec<f64> = u.iter().map(|v| (1.0 - EPS) * v).collect();
                    // shrink until ||w|| <= 1 - eps holds with the sum rounded up
                    let cap = (1.0 - EPS) * (1.0 - EPS);
                    let mut ok = false;
                    for _ in 0..4 {
                        let sq = w.iter().fold(Iv::point(0.0), |acc, &v| acc.add(Iv::point(v).mul_point(v)));
                        if sq.hi <= cap {
                            ok = true;
                            break;
                        }
                        w.iter_mut().for_each(|v| *v *= 1.0 - 1e-12);
                    }
                    if !ok {
                        return f64::NEG_INFINITY;
                    }
                    for ((&(j, _, _), a), &wk) in qc.q.iter().zip(&alpha).zip(&w) {
                        grad[j] = grad[j].add(a.mul_point(wk).mul_point(lam));
                    }
                }
                grad[t] = grad[t].sub(Iv::point(lam).mul_point(beta));
            }
        }
    }
    total = total.sub(quad_half);
    let y: Vec<f64> = (0..m)
        .map(|i| {
            let v = s * duals[i];
            let r = &model.rows[i];
            if !v.is_finite() || (v > 0.0 && !r.lb.is_finite()) || (v < 0.0 && !r.ub.is_finite()) { 0.0 } else { v }
        })
        .collect();
    for (i, &v) in y.iter().enumerate() {
        if v != 0.0 {
            let b = if v > 0.0 { model.rows[i].lb } else { model.rows[i].ub };
            total = total.add(Iv::point(v).mul_point(b));
        }
    }
    // The Lagrangian is its tangent at `x_ref` plus 0.5 (x - x_ref)' H (x - x_ref) >= 0.
    // Dropping that term leaves a linear function; keeping a diagonal D with H - D
    // positive semidefinite (Gershgorin: D_j = H_jj - sum_k |H_jk|) keeps a separable
    // convex one, which is finite over free columns too. Both are bounds; take the better.
    let curv: Option<Vec<f64>> = (0..n)
        .map(|j| {
            // (subtracting an exact 0 would still round below it)
            let dj = if h_off[j].hi == 0.0 { h_diag[j].lo } else { h_diag[j].sub(h_off[j]).lo };
            Some(dj).filter(|&d| d >= 0.0)
        })
        .collect();
    let (mut lin, mut curved) = (total, curv.as_ref().map(|_| total));
    for (j, col) in model.cols.iter().enumerate() {
        let mut d = grad[j];
        for &(i, a) in &col.coefs {
            if y[i] != 0.0 {
                d = d.sub(Iv::point(y[i]).mul_point(a));
            }
        }
        lin = lin.add(Iv::point(min_with_abs(d, kappa[j], col_lb[j], col_ub[j])));
        if let (Some(c), Some(dj)) = (curved.as_mut(), curv.as_ref().map(|v| v[j])) {
            *c = c.add(Iv::point(min_separable(d, dj, x_ref[j], col_lb[j], col_ub[j])));
        }
    }
    let best = lin.lo.max(curved.map_or(f64::NEG_INFINITY, |c| c.lo));
    if best.is_nan() { f64::NEG_INFINITY } else { best }
}

/// Lower bound of `d x + kappa |x|` over `d in [d.lo, d.hi]` and `x in [l, u]`, for
/// `kappa >= 0` (rounded down): on each side of 0 it is linear with slope `d +- kappa`.
fn min_with_abs(d: Iv, kappa: f64, l: f64, u: f64) -> f64 {
    if kappa == 0.0 {
        return min_product(d, l, u);
    }
    let up = d.add(Iv::point(kappa));
    let down = d.sub(Iv::point(kappa));
    if l >= 0.0 {
        min_product(up, l, u)
    } else if u <= 0.0 {
        min_product(down, l, u)
    } else {
        min_product(down, l, 0.0).min(min_product(up, 0.0, u))
    }
}

/// Lower bound of `d x + 0.5 h (x - c)^2` over `d in [d.lo, d.hi]` and `x in [l, u]`,
/// for `h >= 0` (rounded down).
fn min_separable(d: Iv, h: f64, c: f64, l: f64, u: f64) -> f64 {
    if h == 0.0 {
        return min_product(d, l, u);
    }
    // the function is linear in `d`: its minimum over `d` is at an end
    [d.lo, d.hi]
        .into_iter()
        .map(|dv| {
            // unconstrained minimizer c - dv / h; when it is surely beyond a bound, the
            // minimum over [l, u] is at that bound, else at least the unconstrained minimum
            let q = dv / h;
            let x_min = Iv::point(c).sub(Iv::new(q.next_down(), q.next_up()));
            let at = |x: f64| {
                let dx = Iv::point(x).sub(Iv::point(c));
                let sq_lo = if dx.lo <= 0.0 && dx.hi >= 0.0 { 0.0 } else { (dx.lo.abs().min(dx.hi.abs())).powi(2).next_down() };
                Iv::point(dv).mul_point(x).add(Iv::point(0.5 * h).mul_point(sq_lo.max(0.0))).lo
            };
            if l.is_finite() && x_min.hi <= l {
                at(l)
            } else if u.is_finite() && x_min.lo >= u {
                at(u)
            } else {
                // dv c - dv^2 / (2 h)
                let sq_hi = (dv * dv).next_up();
                Iv::point(dv).mul_point(c).sub(Iv::point(Iv::div_nonneg_pos_hi(sq_hi, 2.0 * h))).lo
            }
        })
        .fold(f64::INFINITY, f64::min)
}

/// Outward-rounded Farkas primal-infeasibility verifier on internal `LpData`
/// (`[I -A] x = 0`, `lb <= x <= ub` with `lb`/`ub` of length `m + n`).
pub(crate) fn verify_lpdata_farkas(data: &LpData, lb: &[f64], ub: &[f64], y: &[f64]) -> bool {
    let (m, n) = (data.m, data.n);
    if y.len() < m {
        return false;
    }
    let ymax = y[..m].iter().fold(0.0f64, |a, v| a.max(v.abs()));
    if ymax == 0.0 || !ymax.is_finite() {
        return false;
    }
    for sgn in [1.0f64, -1.0f64] {
        let mut yc = vec![0.0; m];
        let mut any_nz = false;
        for i in 0..m {
            let yi = sgn * y[i];
            if !yi.is_finite() || (yi > 0.0 && !lb[i].is_finite()) || (yi < 0.0 && !ub[i].is_finite()) {
                continue;
            }
            yc[i] = yi;
            any_nz |= yi != 0.0;
        }
        if !any_nz {
            continue;
        }
        let mut total = Iv::point(0.0);
        for (i, &yi) in yc.iter().enumerate() {
            if yi != 0.0 {
                let b = if yi > 0.0 { lb[i] } else { ub[i] };
                total = total.add(Iv::point(yi).mul_point(b));
            }
        }
        let mut ok = true;
        for j in 0..n {
            let mut neg_aty = Iv::point(0.0);
            for p in data.col_start[j]..data.col_start[j + 1] {
                let yi = yc[data.row_idx[p]];
                if yi != 0.0 {
                    neg_aty = neg_aty.sub(Iv::point(yi).mul_point(data.vals[p]));
                }
            }
            let t = min_product(neg_aty, lb[m + j], ub[m + j]);
            if !t.is_finite() {
                ok = false;
                break;
            }
            total = total.add(Iv::point(t));
        }
        if ok && total.lo > 1e-8 * ymax {
            return true;
        }
    }
    false
}

/// Outward-rounded Farkas primal-infeasibility verifier on unscaled `Problem`
/// with column bounds `col_lb..=col_ub`.
pub(crate) fn verify_problem_farkas(model: &Problem, col_lb: &[f64], col_ub: &[f64], y: &[f64]) -> bool {
    let m = model.rows.len();
    let n = model.cols.len();
    if y.len() < m || col_lb.len() < n || col_ub.len() < n {
        return false;
    }
    let ymax = y[..m].iter().fold(0.0f64, |a, v| a.max(v.abs()));
    if ymax == 0.0 || !ymax.is_finite() {
        return false;
    }
    for sgn in [1.0f64, -1.0f64] {
        let mut yc = vec![0.0; m];
        let mut any_nz = false;
        for i in 0..m {
            let yi = sgn * y[i];
            let r = &model.rows[i];
            if !yi.is_finite() || (yi > 0.0 && !r.lb.is_finite()) || (yi < 0.0 && !r.ub.is_finite()) {
                continue;
            }
            yc[i] = yi;
            any_nz |= yi != 0.0;
        }
        if !any_nz {
            continue;
        }
        let mut total = Iv::point(0.0);
        for (i, &yi) in yc.iter().enumerate() {
            if yi != 0.0 {
                let r = &model.rows[i];
                let b = if yi > 0.0 { r.lb } else { r.ub };
                total = total.add(Iv::point(yi).mul_point(b));
            }
        }
        let mut ok = true;
        for (j, col) in model.cols.iter().enumerate() {
            let mut neg_aty = Iv::point(0.0);
            for &(i, a) in &col.coefs {
                let yi = yc[i];
                if yi != 0.0 {
                    neg_aty = neg_aty.sub(Iv::point(yi).mul_point(a));
                }
            }
            let t = min_product(neg_aty, col_lb[j], col_ub[j]);
            if !t.is_finite() {
                ok = false;
                break;
            }
            total = total.add(Iv::point(t));
        }
        if ok && total.lo > 1e-8 * ymax {
            return true;
        }
    }
    false
}

#[cfg(all(test, feature = "exact"))]
#[test]
fn interval_products_enclose_exact_corners() {
    use num_rational::BigRational as Q;
    let values = [0., f64::from_bits(1), f64::MIN_POSITIVE, 0.1, 1., 2., 1e200, f64::MAX];
    for a in values {
        for b in values.into_iter().flat_map(|v| [v, -v]) {
            let product = Q::from_float(a).unwrap() * Q::from_float(b).unwrap();
            for iv in [Iv::point(a).mul_range(b, b), Iv::point(a).mul_point(b)] {
                assert!(iv.lo == f64::NEG_INFINITY || Q::from_float(iv.lo).is_some_and(|x| x <= product), "{a} * {b}: {iv:?}");
                assert!(iv.hi == f64::INFINITY || Q::from_float(iv.hi).is_some_and(|x| x >= product), "{a} * {b}: {iv:?}");
            }
        }
    }
}

#[cfg(all(test, feature = "exact"))]
#[test]
fn dual_bounds_are_conservative_against_rational_arithmetic() {
    use num_rational::BigRational as Q;
    let q = |v| Q::from_float(v).unwrap();
    let mut seed = 42u64;
    let mut draw = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) as i32 as f64) / 1e8
    };
    for sense in [Sense::Minimize, Sense::Maximize] {
        let sign = if sense == Sense::Minimize { 1. } else { -1. };
        for _ in 0..256 {
            let mut p = Problem::new(sense);
            let (a, b, c, d, y) = (draw(), draw(), draw(), draw(), draw());
            let x = p.add_var((-1., 3.), c);
            let z = p.add_var((-2., 4.), d);
            p.add_constr(a * x + b * z, (-5., 6.));
            // The minimum of the Lagrangian over a box is at a corner.
            let corner = |x: f64, z: f64| {
                q(sign) * (q(c) * q(x) + q(d) * q(z)) + q(y) * (q(if y >= 0. { -5. } else { 6. }) - q(a) * q(x) - q(b) * q(z))
            };
            let exact = [corner(-1., -2.), corner(-1., 4.), corner(3., -2.), corner(3., 4.)].into_iter().min().unwrap();
            let direct = sign * safe_dual_bound(&p, &[sign * y]);
            let data = LpData::from_model(&p);
            let (internal, _) = safe_dual_bound_lpdata(&data, &[y], &[-1., -2.], &[3., 4.], true);
            for bound in [direct, internal] {
                assert!(q(bound) <= exact);
                assert!(exact.clone() - q(bound) < q(1e-9));
            }
        }
    }
}
