//! Gomory mixed-integer cuts from optimal simplex tableau rows.
//!
//! For a basic integer variable with fractional value, its tableau row is
//! written in terms of non-negative distances `s_k` of the non-basic
//! variables from their bounds, the mixed-integer rounding (GMI) inequality
//! `sum_k gamma_k s_k >= 1` is derived, and the result is expressed in the
//! original (unscaled) model variables, with row variables substituted out.

use crate::engine::Engine;
use crate::lpdata::LpData;
use crate::lu::LuFactor;
use crate::simplex::LpParams;
use crate::solution::BasisStatus as St;

/// A cut `sum_j coefs[j] * x_j >= rhs` over model columns.
#[derive(Debug, Clone)]
pub(crate) struct Cut {
    pub coefs: Vec<(usize, f64)>,
    pub rhs: f64,
    /// Violation by the current LP solution, relative to the coefficient norm.
    pub efficacy: f64,
}

/// Generate GMI cuts for the LP optimum given by `basis` under column bounds
/// `lb`/`ub` (internal, scaled). `x_model` is the LP solution in model space.
pub(crate) fn gomory_cuts(
    data: &LpData,
    params: &LpParams,
    lb: &[f64],
    ub: &[f64],
    basis: &[St],
    is_int: &[bool],
    x_model: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let (m, n) = (data.m, data.n);
    let nt = m + n;
    let mut eng = Engine::new(data, params, LuFactor::new(), Some((lb, ub)), Some(basis));
    eng.init_tableau();
    let mut all_lb = data.lb.clone();
    let mut all_ub = data.ub.clone();
    all_lb[m..].copy_from_slice(lb);
    all_ub[m..].copy_from_slice(ub);

    // candidate rows: fractional basic integer columns, most fractional first
    let mut cands: Vec<(usize, f64)> = (0..n)
        .filter(|&j| is_int[j] && eng.status(m + j) == St::Basic)
        .filter_map(|j| {
            let v = eng.value(m + j);
            let f = v - v.floor();
            (f > 0.01 && f < 0.99).then_some((j, (f - 0.5).abs()))
        })
        .collect();
    cands.sort_by(|a, b| a.1.total_cmp(&b.1));

    let mut cuts = Vec::new();
    let mut pi = vec![0.0; nt];
    let mut pi_struct = vec![0.0; n];
    'rows: for &(j, _) in cands.iter().take(4 * max_cuts) {
        let Some((xb, row)) = eng.tableau_row(m + j) else { continue };
        let f0 = xb - xb.floor();
        if !(0.01..=0.99).contains(&f0) {
            continue;
        }
        // x_b = xb + sum_k abar_k s_k with s_k >= 0 the distance from the bound
        pi.fill(0.0);
        let mut rhs = 1.0;
        for &(k, alpha) in &row {
            let st = eng.status(k);
            let (dir, bound) = match st {
                St::AtLower => (1.0, all_lb[k]),
                St::AtUpper => (-1.0, all_ub[k]),
                St::Fixed => continue,
                St::Free => {
                    if alpha.abs() > 1e-12 {
                        continue 'rows;
                    }
                    continue;
                }
                St::Basic => continue,
            };
            // x_b = -sum alpha_k x_k; with x_k = bound + dir * s_k the
            // coefficient of s_k in "x_b + sum a_k s_k = xb" is a_k = dir * alpha_k
            let a = dir * alpha;
            if a.abs() < 1e-11 {
                continue;
            }
            if a.abs() > 1e7 {
                continue 'rows;
            }
            let k_int = k >= m && is_int[k - m] && bound.fract() == 0.0;
            let gamma = if k_int {
                let fk = a - a.floor();
                if fk <= f0 { fk / f0 } else { (1.0 - fk) / (1.0 - f0) }
            } else if a > 0.0 {
                a / f0
            } else {
                -a / (1.0 - f0)
            };
            if gamma == 0.0 {
                continue;
            }
            // gamma * s_k with s_k = dir * (x_k - bound)
            pi[k] += gamma * dir;
            rhs += gamma * dir * bound;
        }
        // substitute row variables: x_i = sum_j a_ij x_j
        pi_struct.fill(0.0);
        for jj in 0..n {
            pi_struct[jj] = pi[m + jj];
        }
        for i in 0..m {
            if pi[i] != 0.0 {
                for p in data.row_start[i]..data.row_start[i + 1] {
                    pi_struct[data.col_idx[p]] += pi[i] * data.row_vals[p];
                }
            }
        }
        // to model space: x_scaled = x_model / s_j
        let mut coefs: Vec<(usize, f64)> = Vec::new();
        let mut cmax = 0.0f64;
        for jj in 0..n {
            let c = pi_struct[jj] / data.col_scale[jj];
            if c != 0.0 {
                coefs.push((jj, c));
                cmax = cmax.max(c.abs());
            }
        }
        if cmax == 0.0 {
            continue;
        }
        // drop tiny coefficients by relaxing them against the bounds
        let mut ok = true;
        coefs.retain(|&(jj, c)| {
            if c.abs() > 1e-9 * cmax {
                return true;
            }
            let (l, u) = (lb[jj] * data.col_scale[jj], ub[jj] * data.col_scale[jj]);
            // c x >= c * (u if c < 0 else l) is implied, so c x can be replaced
            // by its upper bound c * (u if c > 0 else l) in a ">=" cut
            let b = if c > 0.0 { u } else { l };
            if b.is_finite() {
                rhs -= c * b;
            } else {
                ok = false;
            }
            false
        });
        if !ok || coefs.is_empty() {
            continue;
        }
        let cmin = coefs.iter().fold(f64::INFINITY, |a, &(_, c)| a.min(c.abs()));
        if cmax / cmin > 1e6 {
            continue;
        }
        let norm = coefs.iter().map(|&(_, c)| c * c).sum::<f64>().sqrt();
        let act: f64 = coefs.iter().map(|&(jj, c)| c * x_model[jj]).sum();
        let efficacy = (rhs - act) / norm;
        if efficacy > 1e-4 {
            cuts.push(Cut { coefs, rhs, efficacy });
        }
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}
