//! Tableau cutting planes: Gomory mixed-integer (GMI) and tableau c-MIR cuts.

use super::mir::{MirScratch, mir_from};
use super::{Cut, VBound, family_enabled};
use crate::lp::{Engine, LpData, LpParams, LuFactor};
use crate::solution::BasisStatus as St;

/// Generate GMI cuts for the LP optimum given by `basis` under column bounds
/// `lb`/`ub` (internal, scaled). `x_model` is the LP solution in model space.
#[allow(clippy::too_many_arguments)]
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
    let m = data.m;
    let mut eng = Engine::new(data, params, LuFactor::new(), Some((lb, ub)), Some(basis));
    eng.init_tableau();
    let mut all_lb = data.lb.clone();
    let mut all_ub = data.ub.clone();
    all_lb[m..].copy_from_slice(lb);
    all_ub[m..].copy_from_slice(ub);
    let mut cuts = gmi_from_engine(&mut eng, data, &all_lb, &all_ub, is_int, x_model, max_cuts);
    // Opt-in tableau c-MIR: can strengthen bounds on some models at the cost
    // of denser cuts and slower LP re-solves.
    if family_enabled("tmir") && std::env::var("FEASIBLE_TABLEAU_MIR").is_ok_and(|v| v != "0") {
        cuts.extend(tmir_from_engine(&mut eng, data, &all_lb, &all_ub, is_int, x_model, max_cuts));
    }
    cuts
}

/// c-MIR on simplex tableau rows (Marchand & Wolsey 2001 apply their
/// procedure to tableau rows too): the row `x_b + sum alpha_k x_k = 0` of a
/// fractional basic integer column, over the structural columns and the row
/// activities (continuous, bounded by the row sides), goes through the same
/// bound substitution, complementation and divisor search as the
/// aggregated model rows; the row activities are then replaced by their
/// rows. Stronger than the GMI cut of the same row when complementing or
/// another divisor pays off. Works in the scaled space (integer columns are
/// never scaled), the cuts are returned in model space.
pub(crate) fn tmir_from_engine(
    eng: &mut Engine<'_, LuFactor>,
    data: &LpData,
    clb: &[f64],
    cub: &[f64],
    is_int: &[bool],
    x_model: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let (m, n) = (data.m, data.n);
    let nt = m + n;
    let mut cands: Vec<(usize, f64)> = (0..n)
        .filter(|&j| is_int[j] && eng.status(m + j) == St::Basic)
        .filter_map(|j| {
            let v = eng.value(m + j);
            let f = v - v.floor();
            (f > 0.01 && f < 0.99).then_some((j, (f - 0.5).abs()))
        })
        .collect();
    cands.sort_by(|a, b| a.1.total_cmp(&b.1));
    // the extended column space: row activities first, then the columns
    let x_ext: Vec<f64> = (0..nt).map(|k| eng.value(k)).collect();
    let int_ext: Vec<bool> = (0..nt).map(|k| k >= m && is_int[k - m]).collect();
    let none: Vec<Option<VBound>> = vec![None; nt];
    let mut scratch = MirScratch { extra: Vec::new(), coef: vec![0.0; nt], mark: vec![false; nt], list: Vec::new() };
    let mut agg = vec![0.0; nt];
    let mut touched: Vec<usize> = Vec::new();
    let mut structural = vec![0.0; n];
    let mut cuts = Vec::new();
    for &(j, _) in cands.iter().take(2 * max_cuts) {
        let Some((_, row)) = eng.tableau_row(m + j) else { continue };
        for sign in [1.0, -1.0] {
            for &k in &touched {
                agg[k] = 0.0;
            }
            touched.clear();
            agg[m + j] = sign;
            touched.push(m + j);
            for &(k, alpha) in &row {
                if alpha != 0.0 && k != m + j {
                    agg[k] += sign * alpha;
                    touched.push(k);
                }
            }
            scratch.extra.clear();
            let Some(cut) = mir_from(&agg, &touched, 0.0, &x_ext, clb, cub, &int_ext, &none, &none, &mut scratch) else {
                continue;
            };
            // row activities -> their rows; scaled -> model space
            structural.fill(0.0);
            for &(k, c) in &cut.coefs {
                if k < m {
                    for p in data.row_start[k]..data.row_start[k + 1] {
                        structural[data.col_idx[p]] += c * data.row_vals[p];
                    }
                } else {
                    structural[k - m] += c;
                }
            }
            let mut coefs: Vec<(usize, f64)> = Vec::new();
            let mut cmax = 0.0f64;
            for (jj, &c) in structural.iter().enumerate() {
                let c = c / data.col_scale[jj];
                if c != 0.0 {
                    coefs.push((jj, c));
                    cmax = cmax.max(c.abs());
                }
            }
            if cmax == 0.0 {
                continue;
            }
            // drop tiny coefficients by relaxing them against the bounds
            let mut rhs = cut.rhs;
            let mut ok = true;
            coefs.retain(|&(jj, c)| {
                if c.abs() > 1e-9 * cmax {
                    return true;
                }
                let (l, u) = (clb[m + jj] * data.col_scale[jj], cub[m + jj] * data.col_scale[jj]);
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
                cuts.push(Cut { coefs, rhs, efficacy, split: None });
            }
        }
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}

/// GMI cuts from the tableau rows of an engine at an LP optimum of `data`.
/// The non-basic variables are complemented with the bounds `clb`/`cub`
/// (all `m + n` variables, internal) rather than with the bounds of the LP
/// that was solved: with global bounds, the cuts from a tree node's tableau
/// are globally valid (a tableau row is a linear combination of the rows;
/// the GMI derivation then only needs `clb <= x <= cub` and integrality).
pub(crate) fn gmi_from_engine(
    eng: &mut Engine<'_, LuFactor>,
    data: &LpData,
    clb: &[f64],
    cub: &[f64],
    is_int: &[bool],
    x_model: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    gmi_splits_from_engine(eng, data, clb, cub, is_int, x_model, max_cuts).into_iter().map(|(c, _)| c).collect()
}

/// As [`gmi_from_engine`], with the column whose split (`x_j <= floor`,
/// `x_j >= ceil` of its LP value) each cut comes from.
pub(crate) fn gmi_splits_from_engine(
    eng: &mut Engine<'_, LuFactor>,
    data: &LpData,
    clb: &[f64],
    cub: &[f64],
    is_int: &[bool],
    x_model: &[f64],
    max_cuts: usize,
) -> Vec<(Cut, usize)> {
    let (m, n) = (data.m, data.n);
    let nt = m + n;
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
    let mut terms: Vec<(usize, f64, f64, f64)> = Vec::new();
    // Lazily cached check for rows whose model-space activity `sum_j a_ij x_j`
    // is guaranteed integral for every integer-feasible point (0 = unknown,
    // 1 = false, 2 = true). Checking lazily avoids scanning all `m` rows of
    // large models when only a handful of row slacks appear in tableau rows.
    let mut row_int = vec![0u8; m];
    'rows: for &(j, _) in cands.iter().take(4 * max_cuts) {
        let Some((xb, row)) = eng.tableau_row(m + j) else { continue };
        // x_b = -sum alpha_k x_k; substituting x_k = bound + dir * s_k with
        // s_k >= 0 gives x_b + sum a_k s_k = beta with a_k = dir * alpha_k
        // (beta evaluated at the current point, where s_k may be positive)
        terms.clear();
        let mut beta = xb;
        for &(k, alpha) in &row {
            let st = eng.status(k);
            if st == St::Basic {
                continue;
            }
            let (l, u) = (clb[k], cub[k]);
            let v = eng.value(k);
            if l == u {
                if !l.is_finite() || alpha.abs() > 1e7 {
                    continue 'rows;
                }
                let dv = v - l;
                if dv.abs() > 1e-7 + 16.0 * f64::EPSILON * l.abs() {
                    beta += alpha * dv;
                }
                continue; // s_k = 0 whatever the multiplier
            }
            let at_upper = match st {
                St::Basic => unreachable!(),
                St::AtLower => false,
                St::AtUpper => true,
                St::Fixed | St::Free => (u - v).abs() < (v - l).abs(),
            };
            let (dir, bound) = match (at_upper, l.is_finite(), u.is_finite()) {
                (false, true, _) | (true, true, false) => (1.0, l),
                (true, _, true) | (false, false, true) => (-1.0, u),
                _ => {
                    if alpha != 0.0 {
                        continue 'rows;
                    }
                    continue;
                }
            };
            let a = dir * alpha;
            if a == 0.0 {
                continue;
            }
            if a.abs() > 1e7 {
                continue 'rows;
            }
            // (a variable at its complementing bound counts as exactly there)
            let s_cur = dir * (v - bound);
            if s_cur.abs() > 1e-7 + 16.0 * f64::EPSILON * bound.abs() {
                beta += a * s_cur;
            }
            terms.push((k, a, dir, bound));
        }
        let f0 = beta - beta.floor();
        if !(0.01..=0.99).contains(&f0) {
            continue;
        }
        pi.fill(0.0);
        let mut rhs = 1.0;
        // the split the cut follows from: x_b + sum p_k s_k <= floor(beta) |
        // >= floor(beta) + 1, with p_k the integer part used for integer
        // s_k (floor or ceil); in x: s_k = dir (x_k - bound)
        let mut split: Vec<(usize, f64)> = vec![(j, 1.0)];
        let mut split_k = beta.floor();
        for &(k, a, dir, bound) in &terms {
            let gamma = if k >= m && is_int[k - m] && bound.fract() == 0.0 {
                let fk = a - a.floor();
                let p = if fk <= f0 { a.floor() } else { a.ceil() };
                if p != 0.0 {
                    split.push((k - m, p * dir / data.col_scale[k - m]));
                    split_k += p * dir * bound;
                }
                if fk <= f0 { fk / f0 } else { (1.0 - fk) / (1.0 - f0) }
            } else if k < m && {
                if row_int[k] == 0 {
                    let rs = data.row_scale[k];
                    let start = data.row_start[k];
                    let end = data.row_start[k + 1];
                    let ok = start < end
                        && rs > 0.0
                        && (start..end).all(|p| {
                            let col = data.col_idx[p];
                            if !is_int[col] || data.col_scale[col] != 1.0 {
                                return false;
                            }
                            let am = data.row_vals[p] / rs;
                            am.is_finite() && am.abs() < 1e9 && am.fract() == 0.0
                        });
                    row_int[k] = if ok { 2 } else { 1 };
                }
                row_int[k] == 2 && {
                    let bm = bound / data.row_scale[k];
                    bm.is_finite() && bm.abs() < 1e9 && bm.fract() == 0.0
                }
            } {
                // Model-space row slack `s_model = s_scaled / row_scale[k]` is
                // a non-negative integer, with tableau coefficient `a * row_scale[k]`.
                let rs = data.row_scale[k];
                let a_eff = a * rs;
                let fk = a_eff - a_eff.floor();
                let p = if fk <= f0 { a_eff.floor() } else { a_eff.ceil() };
                if p != 0.0 {
                    for pos in data.row_start[k]..data.row_start[k + 1] {
                        split.push((data.col_idx[pos], p * dir * (data.row_vals[pos] / rs)));
                    }
                    split_k += p * dir * (bound / rs);
                }
                (if fk <= f0 { fk / f0 } else { (1.0 - fk) / (1.0 - f0) }) / rs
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
        pi_struct[..n].copy_from_slice(&pi[m..m + n]);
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
            let (l, u) = (clb[m + jj] * data.col_scale[jj], cub[m + jj] * data.col_scale[jj]);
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
            // (scaled data would make the split's numbers non-integral)
            let split = (data.col_scale.iter().all(|&c| c == 1.0) && split_k.is_finite()).then(|| {
                split.sort_unstable_by_key(|e| e.0);
                split.dedup_by(|b, a| {
                    if a.0 == b.0 {
                        a.1 += b.1;
                    }
                    a.0 == b.0
                });
                split.retain(|e| e.1 != 0.0);
                (split, split_k)
            });
            cuts.push((Cut { coefs, rhs, efficacy, split }, j));
        }
    }
    cuts.sort_by(|a, b| b.0.efficacy.total_cmp(&a.0.efficacy));
    cuts.truncate(max_cuts);
    cuts
}
