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
        Iv { lo: if lo.is_finite() { lo.next_down() } else { lo }, hi: if hi.is_finite() { hi.next_up() } else { hi } }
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
    let s = if model.sense == Sense::Maximize { -1.0 } else { 1.0 };
    let n = model.cols.len();
    let m = model.rows.len();
    if x_ref.len() != n || duals.len() != m || x_ref.iter().any(|v| !v.is_finite()) {
        return f64::NEG_INFINITY;
    }
    // By convexity of `s * Q >= 0`:
    //   f_min(x) >= (s * offset - 0.5 * x_ref^T (s Q) x_ref) + (s c + (s Q) x_ref)^T x
    let mut grad: Vec<Iv> = (0..n).map(|j| Iv::point(s * model.cols[j].obj)).collect();
    let mut quad_half = Iv::point(0.0);
    for &(i, j, q) in &model.quad {
        let sq = Iv::point(s).mul_point(q);
        if i == j {
            let xi = x_ref[i];
            grad[i] = grad[i].add(sq.mul_point(xi));
            let term = sq.mul_point(0.5).mul_point(xi).mul_point(xi);
            quad_half = quad_half.add(term);
        } else {
            let (xi, xj) = (x_ref[i], x_ref[j]);
            grad[i] = grad[i].add(sq.mul_point(xj));
            grad[j] = grad[j].add(sq.mul_point(xi));
            let term = sq.mul_point(xi).mul_point(xj);
            quad_half = quad_half.add(term);
        }
    }
    let mut total = Iv::point(s * model.obj_offset).sub(quad_half);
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
    for (j, col) in model.cols.iter().enumerate() {
        let mut d = grad[j];
        for &(i, a) in &col.coefs {
            if y[i] != 0.0 {
                d = d.sub(Iv::point(y[i]).mul_point(a));
            }
        }
        let t = min_product(d, col_lb[j], col_ub[j]);
        if t == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        total = total.add(Iv::point(t));
    }
    total.lo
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
