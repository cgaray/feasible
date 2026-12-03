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

use crate::problem::{Problem, Sense};

/// Closed interval with outward-rounded arithmetic.
#[derive(Debug, Clone, Copy)]
struct Iv {
    lo: f64,
    hi: f64,
}

impl Iv {
    fn point(v: f64) -> Iv {
        Iv { lo: v, hi: v }
    }

    fn add(self, o: Iv) -> Iv {
        Iv { lo: (self.lo + o.lo).next_down(), hi: (self.hi + o.hi).next_up() }
    }

    fn sub(self, o: Iv) -> Iv {
        Iv { lo: (self.lo - o.hi).next_down(), hi: (self.hi - o.lo).next_up() }
    }

    /// Product with a (finite) point value.
    fn mul_point(self, b: f64) -> Iv {
        let (p, q) = (self.lo * b, self.hi * b);
        let (lo, hi) = if p <= q { (p, q) } else { (q, p) };
        Iv { lo: lo.next_down(), hi: hi.next_up() }
    }
}

/// Lower bound of `d * x` over `d in [dlo, dhi]`, `x in [l, u]` (rounded down).
fn min_product(d: Iv, l: f64, u: f64) -> f64 {
    let mut m = f64::INFINITY;
    for dv in [d.lo, d.hi] {
        for xv in [l, u] {
            let p = if dv == 0.0 { 0.0 } else { dv * xv };
            if p.is_nan() {
                return f64::NEG_INFINITY;
            }
            m = m.min(p);
        }
    }
    if m.is_finite() { m.next_down() } else { m }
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
