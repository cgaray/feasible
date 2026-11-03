//! Exact certificate checks on the (unscaled) internal form
//! `x_R = A x_S`, `lb <= x <= ub`, minimize `c^T x`. These recompute
//! everything from the model data and the candidate vectors and share no
//! code with the basis solves.

use num_bigint::BigInt;

use super::dy::Dy;
use crate::lpdata::LpData;

/// `A x_S` for numerators `x` (rows from columns), normalized.
fn row_activities(lp: &LpData, x: &[Dy]) -> Vec<Dy> {
    let m = lp.m;
    let mut act = vec![Dy::zero(); m];
    for j in 0..lp.n {
        let xj = &x[m + j];
        if xj.is_zero() {
            continue;
        }
        for p in lp.col_start[j]..lp.col_start[j + 1] {
            act[lp.row_idx[p]].add_assign(&Dy::from_f64(lp.vals[p]).mul(xj));
        }
    }
    act.into_iter().map(Dy::normalized).collect()
}

/// `lb_k * den <= x_k <= ub_k * den` for all `k`.
fn in_box(lp: &LpData, x: &[Dy], den: &BigInt) -> bool {
    (0..lp.m + lp.n).all(|k| {
        (!lp.lb[k].is_finite() || Dy::from_f64(lp.lb[k]).mul_int(den).cmp(&x[k]).is_le())
            && (!lp.ub[k].is_finite() || x[k].cmp(&Dy::from_f64(lp.ub[k]).mul_int(den)).is_le())
    })
}

/// Primal feasibility of `x / den`: `x_R = A x_S` and bounds.
pub(crate) fn primal_feasible(lp: &LpData, x: &[Dy], den: &BigInt) -> bool {
    if den.sign() != num_bigint::Sign::Plus {
        return false;
    }
    let act = row_activities(lp, x);
    act.iter().enumerate().all(|(i, a)| a.cmp(&x[i]).is_eq()) && in_box(lp, x, den)
}

/// Optimality of the primal-dual pair `(x / xden, y / yden)` (row duals
/// `y`): primal feasibility, and with `d = (y, c - A^T y)` complementary
/// slackness `d_k > 0 => x_k = lb_k`, `d_k < 0 => x_k = ub_k` (which also
/// implies dual feasibility and equal objective values).
pub(crate) fn optimal(lp: &LpData, x: &[Dy], xden: &BigInt, y: &[Dy], yden: &BigInt) -> bool {
    let m = lp.m;
    if !primal_feasible(lp, x, xden) || yden.sign() != num_bigint::Sign::Plus {
        return false;
    }
    let at = |k: usize, s: i32| -> bool {
        let b = if s > 0 { lp.lb[k] } else { lp.ub[k] };
        b.is_finite() && Dy::from_f64(b).mul_int(xden).cmp(&x[k]).is_eq()
    };
    for i in 0..m {
        let s = y[i].signum();
        if s != 0 && !at(i, s) {
            return false;
        }
    }
    for j in 0..lp.n {
        let mut d = Dy::from_f64(lp.c[m + j]).mul_int(yden);
        for p in lp.col_start[j]..lp.col_start[j + 1] {
            let yi = &y[lp.row_idx[p]];
            if !yi.is_zero() {
                d.sub_assign(&Dy::from_f64(lp.vals[p]).mul(yi));
            }
        }
        let s = d.signum();
        if s != 0 && !at(m + j, s) {
            return false;
        }
    }
    true
}

/// Farkas infeasibility proof: with `g = (y, -A^T y)`, every `x` in the
/// subspace has `g^T x = 0`, yet `min_{box} g^T x > 0`.
pub(crate) fn farkas(lp: &LpData, y: &[Dy]) -> bool {
    let m = lp.m;
    let mut total = Dy::zero();
    let mut term = |g: &Dy, k: usize| -> bool {
        let s = g.signum();
        if s == 0 {
            return true;
        }
        let b = if s > 0 { lp.lb[k] } else { lp.ub[k] };
        if !b.is_finite() {
            return false;
        }
        total.add_assign(&g.mul(&Dy::from_f64(b)));
        true
    };
    for i in 0..m {
        if !term(&y[i], i) {
            return false;
        }
    }
    for j in 0..lp.n {
        let mut g = Dy::zero();
        for p in lp.col_start[j]..lp.col_start[j + 1] {
            let yi = &y[lp.row_idx[p]];
            if !yi.is_zero() {
                g.sub_assign(&Dy::from_f64(lp.vals[p]).mul(yi));
            }
        }
        if !term(&g, m + j) {
            return false;
        }
    }
    total.signum() > 0
}

/// Unbounded ray `w`: `w_R = A w_S`, `w_k >= 0` where `lb_k` is finite,
/// `w_k <= 0` where `ub_k` is finite, and `c^T w < 0`.
pub(crate) fn ray(lp: &LpData, w: &[Dy]) -> bool {
    let act = row_activities(lp, w);
    if !act.iter().enumerate().all(|(i, a)| a.cmp(&w[i]).is_eq()) {
        return false;
    }
    let signs_ok = (0..lp.m + lp.n).all(|k| {
        let s = w[k].signum();
        !(s < 0 && lp.lb[k].is_finite()) && !(s > 0 && lp.ub[k].is_finite())
    });
    let mut obj = Dy::zero();
    for k in 0..lp.m + lp.n {
        if lp.c[k] != 0.0 && !w[k].is_zero() {
            obj.add_assign(&Dy::from_f64(lp.c[k]).mul(&w[k]));
        }
    }
    signs_ok && obj.signum() < 0
}
