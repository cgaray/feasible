//! Exact basic solutions and exact simplex pivots.
//!
//! For the internal form `x_R = A x_S`, `lb <= x <= ub`, a basis splits the
//! rows into `R_B` (row variable basic) and `R_N`, the columns into `S_B`
//! and `S_N`. With the non-basic variables at their bounds, the basic
//! structurals solve the *kernel* system
//!
//! ```text
//!   A[R_N, S_B] x_B = x_{R_N} - A[R_N, S_N] x_{S_N}
//! ```
//!
//! and the duals solve the transposed kernel system (`c` in minimization
//! sense; costs on row variables are supported for the shifted-cost phase
//! of the exact pivots). The kernel is
//! usually much smaller than the basis. It is scaled by powers of two to an
//! integer matrix, factored once modulo a prime, and every system with it is
//! solved by p-adic lifting.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_traits::One;

use super::dixon::{FactorOutcome, Factored, IntMat, factorize};
use super::dy::Dy;
use crate::lpdata::LpData;
use crate::solution::BasisStatus as St;

/// Exact primal-dual pair over common denominators: `x_k = x[k] / xden`,
/// `d_k = d[k] / dden` (all `m + n` variables; `d` on a row is its dual
/// `y_i`, on a column its reduced cost `c_j - a_j^T y`).
#[derive(Debug, Clone)]
pub(crate) struct ExactPoint {
    pub x: Vec<Dy>,
    pub xden: BigInt,
    pub d: Vec<Dy>,
    pub dden: BigInt,
}

#[allow(clippy::large_enum_variant)] // built once per refinement round
pub(crate) enum KernelOutcome {
    Ok(Kernel),
    /// The kernel is singular: these structurals should leave the basis and
    /// these row variables enter it.
    Singular {
        cols: Vec<usize>,
        rows: Vec<usize>,
    },
    /// The status vector does not describe a basis.
    Invalid,
}

/// Bring statuses to a canonical valid form for the bounds of `lp` and
/// return the value of each non-basic variable.
pub(crate) fn normalize_statuses(lp: &LpData, stat: &mut [St]) -> Vec<Option<f64>> {
    let nt = lp.m + lp.n;
    let mut val = vec![None; nt];
    for k in 0..nt {
        if stat[k] == St::Basic {
            continue;
        }
        let (l, u) = (lp.lb[k], lp.ub[k]);
        stat[k] = crate::simplex::nonbasic_status(l, u, stat[k]);
        val[k] = Some(match stat[k] {
            St::AtLower | St::Fixed => l,
            St::AtUpper => u,
            _ => 0.0,
        });
    }
    val
}

/// The factored kernel of a basis.
pub(crate) struct Kernel {
    m: usize,
    n: usize,
    /// Kernel row of each row (`usize::MAX` for basic rows).
    kr: Vec<usize>,
    /// Kernel column of each structural (`usize::MAX` for non-basic).
    kc: Vec<usize>,
    rows_n: Vec<usize>,
    cols_b: Vec<usize>,
    /// `K = diag(2^rho) K' diag(2^f)` with integer `K'`.
    rho: Vec<i64>,
    f: Vec<i64>,
    fac: Factored,
    /// Values of the non-basic variables.
    val: Vec<Option<f64>>,
}

/// `v` scaled to integers: `v = 2^g * ints`.
fn integerize(v: &[Dy]) -> (Vec<BigInt>, i64) {
    let g = v.iter().filter_map(Dy::low_exp).min().unwrap_or(0);
    (v.iter().map(|x| x.to_int_scaled(g)).collect(), g)
}

impl Kernel {
    #[allow(clippy::new_ret_no_self)] // construction can fail with repair information
    pub fn new(lp: &LpData, stat: &mut [St]) -> KernelOutcome {
        let (m, n) = (lp.m, lp.n);
        let val = normalize_statuses(lp, stat);
        let mut kr = vec![usize::MAX; m];
        let mut rows_n = Vec::new();
        for i in 0..m {
            if stat[i] != St::Basic {
                kr[i] = rows_n.len();
                rows_n.push(i);
            }
        }
        let mut kc = vec![usize::MAX; n];
        let mut cols_b = Vec::new();
        for j in 0..n {
            if stat[m + j] == St::Basic {
                kc[j] = cols_b.len();
                cols_b.push(j);
            }
        }
        if cols_b.len() != rows_n.len() {
            return KernelOutcome::Invalid;
        }
        let k = cols_b.len();
        let kcols: Vec<Vec<(usize, Dy)>> = cols_b
            .iter()
            .map(|&j| {
                (lp.col_start[j]..lp.col_start[j + 1])
                    .filter(|&p| kr[lp.row_idx[p]] != usize::MAX)
                    .map(|p| (kr[lp.row_idx[p]], Dy::from_f64(lp.vals[p])))
                    .collect()
            })
            .collect();
        let f: Vec<i64> = kcols.iter().map(|c| c.iter().map(|(_, v)| v.e).min().unwrap_or(0)).collect();
        let mut rho = vec![i64::MAX; k];
        for (jc, col) in kcols.iter().enumerate() {
            for (i, v) in col {
                rho[*i] = rho[*i].min(v.e - f[jc]);
            }
        }
        for r in rho.iter_mut() {
            if *r == i64::MAX {
                *r = 0;
            }
        }
        let int_cols: Vec<Vec<(usize, BigInt)>> = kcols
            .iter()
            .enumerate()
            .map(|(jc, col)| col.iter().map(|(i, v)| (*i, v.to_int_scaled(f[jc] + rho[*i]))).collect())
            .collect();
        match factorize(IntMat::new(k, int_cols)) {
            FactorOutcome::Ok(fac) => KernelOutcome::Ok(Kernel { m, n, kr, kc, rows_n, cols_b, rho, f, fac, val }),
            FactorOutcome::Singular { rows, cols } => KernelOutcome::Singular {
                cols: cols.into_iter().map(|c| cols_b[c]).collect(),
                rows: rows.into_iter().map(|r| rows_n[r]).collect(),
            },
        }
    }

    pub fn size(&self) -> usize {
        self.cols_b.len()
    }

    /// `K x = rhs` (`rhs` by kernel row): numerators by kernel column and
    /// the common denominator.
    fn solve_k(&self, rhs: &[Dy]) -> Result<(Vec<Dy>, BigInt), String> {
        // K' (C x) = R^-1 rhs = 2^g b'
        let scaled: Vec<Dy> = rhs.iter().enumerate().map(|(i, v)| v.shl(-self.rho[i])).collect();
        let (b, g) = integerize(&scaled);
        let s = self.fac.solve(&b, false)?;
        let x = s.num.into_iter().enumerate().map(|(jc, v)| Dy { m: v, e: g - self.f[jc] }.normalized()).collect();
        Ok((x, s.den))
    }

    /// `K^T y = rhs` (`rhs` by kernel column): numerators by kernel row.
    fn solve_kt(&self, rhs: &[Dy]) -> Result<(Vec<Dy>, BigInt), String> {
        // K'^T (R y) = C^-1 rhs = 2^h c'
        let scaled: Vec<Dy> = rhs.iter().enumerate().map(|(jc, v)| v.shl(-self.f[jc])).collect();
        let (c, h) = integerize(&scaled);
        let s = self.fac.solve(&c, true)?;
        let y = s.num.into_iter().enumerate().map(|(ic, v)| Dy { m: v, e: h - self.rho[ic] }.normalized()).collect();
        Ok((y, s.den))
    }

    /// Exact basic solution, primal and dual. `cost` overrides the costs of
    /// `lp` by numerators over a positive common denominator.
    pub fn basic_solution(&self, lp: &LpData, stat: &[St], cost: Option<(&[Dy], &BigInt)>) -> Result<ExactPoint, String> {
        let (m, n) = (self.m, self.n);
        let mut rhs: Vec<Dy> = self.rows_n.iter().map(|&i| Dy::from_f64(self.val[i].unwrap())).collect();
        for j in 0..n {
            let Some(v) = self.val[m + j] else { continue };
            if v == 0.0 {
                continue;
            }
            let xv = Dy::from_f64(v);
            for p in lp.col_start[j]..lp.col_start[j + 1] {
                let i = self.kr[lp.row_idx[p]];
                if i != usize::MAX {
                    rhs[i].sub_assign(&Dy::from_f64(lp.vals[p]).mul(&xv));
                }
            }
        }
        let rhs: Vec<Dy> = rhs.into_iter().map(Dy::normalized).collect();
        let (xb, xden) = self.solve_k(&rhs)?;
        let mut x: Vec<Dy> = vec![Dy::zero(); m + n];
        for k in 0..m + n {
            if let Some(v) = self.val[k] {
                x[k] = Dy::from_f64(v).mul_int(&xden);
            }
        }
        for (jc, &j) in self.cols_b.iter().enumerate() {
            x[m + j] = xb[jc].clone();
        }
        let mut act: Vec<Dy> = vec![Dy::zero(); m];
        for j in 0..n {
            if x[m + j].is_zero() {
                continue;
            }
            for p in lp.col_start[j]..lp.col_start[j + 1] {
                let i = lp.row_idx[p];
                if stat[i] == St::Basic {
                    act[i].add_assign(&Dy::from_f64(lp.vals[p]).mul(&x[m + j]));
                }
            }
        }
        for i in 0..m {
            if stat[i] == St::Basic {
                x[i] = std::mem::replace(&mut act[i], Dy::zero()).normalized();
            }
        }
        // dual: d = c - M^T pi with M = [I -A]; pi_i = c_i on basic rows,
        // K^T pi_N = -c_SB - A[R_B, S_B]^T c_RB; costs C / cden
        let one = BigInt::one();
        let owned: Vec<Dy>;
        let (cost, cden): (&[Dy], &BigInt) = match cost {
            Some((c, d)) => (c, d),
            None => {
                owned = lp.c.iter().map(|&v| Dy::from_f64(v)).collect();
                (&owned, &one)
            }
        };
        let mut rhs: Vec<Dy> = self.cols_b.iter().map(|&j| cost[m + j].neg()).collect();
        for i in 0..m {
            if stat[i] == St::Basic && !cost[i].is_zero() {
                for &(j, a) in row_entries(lp, i).iter() {
                    if self.kc[j] != usize::MAX {
                        rhs[self.kc[j]].sub_assign(&Dy::from_f64(a).mul(&cost[i]));
                    }
                }
            }
        }
        let (pn, sden) = self.solve_kt(&rhs)?;
        let sd = Dy::int(sden.clone());
        let mut pi: Vec<Dy> = vec![Dy::zero(); m];
        for i in 0..m {
            if stat[i] == St::Basic {
                pi[i] = cost[i].mul(&sd);
            }
        }
        for (ic, &i) in self.rows_n.iter().enumerate() {
            pi[i] = pn[ic].clone();
        }
        let mut d: Vec<Dy> = vec![Dy::zero(); m + n];
        for i in 0..m {
            if stat[i] != St::Basic {
                d[i] = cost[i].mul(&sd).sub(&pi[i]).normalized();
            }
        }
        for j in 0..n {
            if stat[m + j] != St::Basic {
                let mut acc = cost[m + j].mul(&sd);
                for p in lp.col_start[j]..lp.col_start[j + 1] {
                    let pv = &pi[lp.row_idx[p]];
                    if !pv.is_zero() {
                        acc.add_assign(&Dy::from_f64(lp.vals[p]).mul(pv));
                    }
                }
                d[m + j] = acc.normalized();
            }
        }
        let dden = sden * cden;
        Ok(ExactPoint { x, xden, d, dden })
    }

    /// Row `r` of the tableau `B^-1 M` for the basic variable `r`, as
    /// entries `alpha_k` (numerators over a common positive denominator) of
    /// all non-basic variables `k` (zero for basic ones).
    pub fn tableau_row(&self, lp: &LpData, stat: &[St], r: usize) -> Result<Vec<Dy>, String> {
        let (m, n) = (self.m, self.n);
        // B^T rho = e_r: rho_i = [i == r] on basic rows; on R_N,
        // K^T rho_N = -[j == r] - sum_{i in R_B} a_ij rho_i for j in S_B
        let mut rhs = vec![Dy::zero(); self.cols_b.len()];
        if r >= m {
            rhs[self.kc[r - m]] = Dy::int(-BigInt::one());
        } else {
            for &(jj, a) in row_entries(lp, r).iter() {
                if self.kc[jj] != usize::MAX {
                    rhs[self.kc[jj]].sub_assign(&Dy::from_f64(a));
                }
            }
        }
        let (rn, den) = self.solve_kt(&rhs)?;
        let mut rho = vec![Dy::zero(); m];
        for (ic, &i) in self.rows_n.iter().enumerate() {
            rho[i] = rn[ic].clone();
        }
        if r < m {
            rho[r] = Dy::int(den);
        }
        let mut alpha = vec![Dy::zero(); m + n];
        for i in 0..m {
            if stat[i] != St::Basic {
                alpha[i] = rho[i].clone();
            }
        }
        for j in 0..n {
            if stat[m + j] != St::Basic {
                let mut acc = Dy::zero();
                for p in lp.col_start[j]..lp.col_start[j + 1] {
                    let ri = &rho[lp.row_idx[p]];
                    if !ri.is_zero() {
                        acc.sub_assign(&Dy::from_f64(lp.vals[p]).mul(ri));
                    }
                }
                alpha[m + j] = acc.normalized();
            }
        }
        Ok(alpha)
    }

    /// Column `B^-1 M_q` of the non-basic variable `q`, indexed by basic
    /// variable (numerators over a common positive denominator; zero for
    /// non-basic variables).
    pub fn tableau_col(&self, lp: &LpData, stat: &[St], q: usize) -> Result<(Vec<Dy>, BigInt), String> {
        let (m, n) = (self.m, self.n);
        // M_q = e_q (row) or -a_q (column); B w = M_q gives
        // K w_SB = -(M_q)_RN and w_i = (M_q)_i + sum_j a_ij w_j on R_B
        let mut mq = vec![Dy::zero(); m];
        if q < m {
            mq[q] = Dy::int(BigInt::one());
        } else {
            let j = q - m;
            for p in lp.col_start[j]..lp.col_start[j + 1] {
                mq[lp.row_idx[p]] = Dy::from_f64(-lp.vals[p]);
            }
        }
        let rhs: Vec<Dy> = self.rows_n.iter().map(|&i| mq[i].neg()).collect();
        let (wb, den) = self.solve_k(&rhs)?;
        let mut w = vec![Dy::zero(); m + n];
        for (jc, &j) in self.cols_b.iter().enumerate() {
            w[m + j] = wb[jc].clone();
        }
        let denq = Dy::int(den.clone());
        for i in 0..m {
            if stat[i] == St::Basic {
                w[i] = mq[i].mul(&denq);
            }
        }
        for j in 0..n {
            if w[m + j].is_zero() {
                continue;
            }
            for p in lp.col_start[j]..lp.col_start[j + 1] {
                let i = lp.row_idx[p];
                if stat[i] == St::Basic {
                    let t = Dy::from_f64(lp.vals[p]).mul(&w[m + j]);
                    w[i].add_assign(&t);
                }
            }
        }
        Ok((w.into_iter().map(Dy::normalized).collect(), den))
    }
}

/// Entries `(column, value)` of row `i` (from the row-wise copy, which
/// [`LpData::from_model`] builds unscaled).
fn row_entries(lp: &LpData, i: usize) -> Vec<(usize, f64)> {
    (lp.row_start[i]..lp.row_start[i + 1]).map(|p| (lp.col_idx[p], lp.row_vals[p])).collect()
}

/// Largest primal and dual infeasibility of an exact basic solution, as
/// approximate magnitudes (0 means exactly feasible).
pub(crate) fn violations(lp: &LpData, stat: &[St], pt: &ExactPoint) -> (f64, f64) {
    let nt = lp.m + lp.n;
    let (mut pv, mut dv) = (0.0f64, 0.0f64);
    for k in 0..nt {
        if stat[k] == St::Basic {
            if let Some(v) = primal_violation(lp, pt, k) {
                pv = pv.max(v.to_f64_div(&pt.xden).abs().max(f64::MIN_POSITIVE));
            }
        } else if dual_violation(stat[k], &pt.d[k]) {
            dv = dv.max(pt.d[k].to_f64_div(&pt.dden).abs().max(f64::MIN_POSITIVE));
        }
    }
    (pv, dv)
}

/// Signed bound violation numerator (`lb - x > 0` or `x - ub > 0`, over
/// `xden`) of variable `k`; negative means below the lower bound.
fn primal_violation(lp: &LpData, pt: &ExactPoint, k: usize) -> Option<Dy> {
    let x = &pt.x[k];
    if lp.lb[k].is_finite() {
        let diff = x.sub(&Dy::from_f64(lp.lb[k]).mul_int(&pt.xden));
        if diff.signum() < 0 {
            return Some(diff);
        }
    }
    if lp.ub[k].is_finite() {
        let diff = x.sub(&Dy::from_f64(lp.ub[k]).mul_int(&pt.xden));
        if diff.signum() > 0 {
            return Some(diff);
        }
    }
    None
}

pub(crate) fn dual_violation(s: St, d: &Dy) -> bool {
    let sg = d.signum();
    match s {
        St::AtLower => sg < 0,
        St::AtUpper => sg > 0,
        St::Free => sg != 0,
        _ => false,
    }
}

/// Exact differences `bound - x` (for the corrected LP), approximated.
pub(crate) fn shifted(bound: f64, x: &Dy, den: &BigInt) -> f64 {
    if !bound.is_finite() {
        return bound;
    }
    let diff = Dy::from_f64(bound).mul_int(den).sub(x);
    diff.to_f64_div(den)
}

/// Result of one exact simplex pivot.
pub(crate) enum Step {
    /// The basis (statuses) changed.
    Moved,
    /// Dual feasible basis with a primal infeasibility that no pivot can
    /// repair: the LP is infeasible.
    Infeasible,
    /// Primal feasible basis with an unbounded improving edge.
    Unbounded,
    /// Neither primal nor dual feasible: no pure simplex step applies.
    NotApplicable,
}

/// `a / b` vs `c / e` for positive `b`, `e`.
fn cmp_frac(a: &Dy, b: &Dy, c: &Dy, e: &Dy) -> Ordering {
    a.mul(e).cmp(&c.mul(b))
}

fn leaving_status(lp: &LpData, k: usize, to_upper: bool) -> St {
    if lp.lb[k] == lp.ub[k] {
        St::Fixed
    } else if to_upper {
        St::AtUpper
    } else {
        St::AtLower
    }
}

/// One exact simplex pivot with Bland's rule (smallest indices), which
/// cannot cycle: a dual simplex step if the basis is dual feasible, a
/// primal one if it is primal feasible.
pub(crate) fn exact_pivot(lp: &LpData, stat: &mut [St], ker: &Kernel, pt: &ExactPoint) -> Result<Step, String> {
    let nt = lp.m + lp.n;
    let abs = |v: &Dy| Dy { m: v.m.magnitude().clone().into(), e: v.e };
    let dual_ok = (0..nt).all(|k| stat[k] == St::Basic || !dual_violation(stat[k], &pt.d[k]));
    let leave = (0..nt).find(|&k| stat[k] == St::Basic && primal_violation(lp, pt, k).is_some());
    if dual_ok {
        let Some(r) = leave else { return Ok(Step::NotApplicable) };
        let below = primal_violation(lp, pt, r).unwrap().signum() < 0;
        let alpha = ker.tableau_row(lp, stat, r)?;
        // x_r = -sum alpha_k x_k: to raise x_r, increase x_k with alpha_k < 0
        // or decrease one with alpha_k > 0
        let mut best: Option<(usize, Dy, Dy)> = None; // (k, |d_k|, |alpha_k|)
        for k in 0..nt {
            if stat[k] == St::Basic || stat[k] == St::Fixed || alpha[k].is_zero() {
                continue;
            }
            let s = alpha[k].signum() * if below { 1 } else { -1 };
            let ok = match stat[k] {
                St::AtLower => s < 0,
                St::AtUpper => s > 0,
                _ => true,
            };
            if !ok {
                continue;
            }
            let (dk, ak) = (abs(&pt.d[k]), abs(&alpha[k]));
            let better = match &best {
                None => true,
                Some((_, bd, ba)) => cmp_frac(&dk, &ak, bd, ba) == Ordering::Less,
            };
            if better {
                best = Some((k, dk, ak));
            }
        }
        let Some((q, _, _)) = best else { return Ok(Step::Infeasible) };
        stat[q] = St::Basic;
        stat[r] = leaving_status(lp, r, !below);
        return Ok(Step::Moved);
    }
    if leave.is_some() {
        return Ok(Step::NotApplicable);
    }
    // primal step: entering q with a dual violation (smallest index)
    let q = (0..nt).find(|&k| stat[k] != St::Basic && dual_violation(stat[k], &pt.d[k])).unwrap();
    let dir: i32 = -pt.d[q].signum(); // move against the reduced cost
    let (w, wden) = ker.tableau_col(lp, stat, q)?;
    // moving x_q by dir * t changes basic x_k by -dir * t * w_k / wden; the
    // step to the bound it approaches is |bound - x_k| wden / |w_k|
    let wd = Dy::int(wden);
    let xden = Dy::int(pt.xden.clone());
    let mut best: Option<(usize, Dy, Dy, bool)> = None; // (k, step numer, step denom, to_upper)
    if lp.lb[q].is_finite() && lp.ub[q].is_finite() {
        let range = Dy::from_f64(lp.ub[q]).sub(&Dy::from_f64(lp.lb[q]));
        best = Some((q, range, Dy::int(BigInt::one()), dir > 0));
    }
    for k in 0..nt {
        if stat[k] != St::Basic || w[k].is_zero() {
            continue;
        }
        let falling = (w[k].signum() > 0) == (dir > 0);
        let (bound, up) = if falling { (lp.lb[k], false) } else { (lp.ub[k], true) };
        if !bound.is_finite() {
            continue;
        }
        let gap = Dy::from_f64(bound).mul_int(&pt.xden).sub(&pt.x[k]);
        let num = abs(&gap).mul(&wd);
        let den = xden.mul(&abs(&w[k]));
        let better = match &best {
            None => true,
            Some((bk, bn, bd, _)) => match cmp_frac(&num, &den, bn, bd) {
                Ordering::Less => true,
                Ordering::Equal => k < *bk,
                Ordering::Greater => false,
            },
        };
        if better {
            best = Some((k, num, den, up));
        }
    }
    let Some((r, _, _, up)) = best else { return Ok(Step::Unbounded) };
    if r == q {
        stat[q] = if dir > 0 { St::AtUpper } else { St::AtLower };
    } else {
        stat[q] = St::Basic;
        stat[r] = leaving_status(lp, r, up);
    }
    Ok(Step::Moved)
}
