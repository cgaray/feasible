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
    /// For split cuts (MIR): the disjunction `pi x <= k | pi x >= k + 1`
    /// (integer `pi` on integer columns, integer `k`) the cut follows from;
    /// certificates prove the cut from it.
    #[cfg_attr(not(feature = "exact"), allow(dead_code))]
    pub split: Option<(Vec<(usize, f64)>, f64)>,
}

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
                if dv.abs() > 1e-9 * (1.0 + l.abs()) {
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
            if s_cur.abs() > 1e-9 * (1.0 + bound.abs()) {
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
            let k_int = k >= m && is_int[k - m] && bound.fract() == 0.0;
            if k_int {
                let fk = a - a.floor();
                let p = if fk <= f0 { a.floor() } else { a.ceil() };
                if p != 0.0 {
                    split.push((k - m, p * dir / data.col_scale[k - m]));
                    split_k += p * dir * bound;
                }
            }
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

/// Cuts from other divisors kept per c-MIR row (besides the best one).
const MIR_EXTRA: usize = 2;

/// Largest fractional part of the right-hand side accepted by c-MIR.
const MIR_F0_MAX: f64 = 0.999;

/// Row-wise copy of the first `nrows` model rows.
pub(crate) fn row_lists(model: &crate::Model, nrows: usize) -> Vec<Vec<(usize, f64)>> {
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nrows];
    for (j, col) in model.cols.iter().enumerate() {
        for &(i, a) in &col.coefs {
            if i < nrows {
                rows[i].push((j, a));
            }
        }
    }
    rows
}

/// Variable bound `x <= d + e * y` (upper) or `x >= d + e * y` (lower) of a
/// continuous column `x` on an integer column `y`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VBound {
    pub y: usize,
    pub d: f64,
    pub e: f64,
}

/// Variable lower and upper bounds of continuous columns from two-term rows
/// (one continuous and one bounded integer column); of several, the one
/// tightest at `x` is kept.
fn variable_bounds(
    model: &crate::Model,
    rows: &[Vec<(usize, f64)>],
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    is_int: &[bool],
) -> (Vec<Option<VBound>>, Vec<Option<VBound>>) {
    let n = x.len();
    let mut vlb: Vec<Option<VBound>> = vec![None; n];
    let mut vub: Vec<Option<VBound>> = vec![None; n];
    for (i, r) in rows.iter().enumerate() {
        if r.len() != 2 {
            continue;
        }
        let ((j0, a0), (j1, a1)) = (r[0], r[1]);
        let (xj, a, y, c) = match (is_int[j0], is_int[j1]) {
            (false, true) => (j0, a0, j1, a1),
            (true, false) => (j1, a1, j0, a0),
            _ => continue,
        };
        if !(lb[y].is_finite() && ub[y].is_finite()) || a.abs() < 1e-9 || (c / a).abs() > 1e7 {
            continue;
        }
        for (rhs, upper_row) in [(model.rows[i].ub, true), (model.rows[i].lb, false)] {
            if !rhs.is_finite() {
                continue;
            }
            // a x + c y <= rhs (upper row) or >= rhs; dividing by a flips
            // the direction when a < 0
            let vb = VBound { y, d: rhs / a, e: -c / a };
            let val = vb.d + vb.e * x[y];
            if (a > 0.0) == upper_row {
                if vub[xj].is_none_or(|o| val < o.d + o.e * x[o.y]) {
                    vub[xj] = Some(vb);
                }
            } else if vlb[xj].is_none_or(|o| val > o.d + o.e * x[o.y]) {
                vlb[xj] = Some(vb);
            }
        }
    }
    (vlb, vub)
}

/// Distance of a continuous column from its closest (simple or variable) bound.
fn bound_distance(j: usize, x: &[f64], lb: &[f64], ub: &[f64], vlb: &[Option<VBound>], vub: &[Option<VBound>]) -> f64 {
    let mut d = (x[j] - lb[j]).min(ub[j] - x[j]);
    if let Some(v) = vlb[j] {
        d = d.min(x[j] - v.d - v.e * x[v.y]);
    }
    if let Some(v) = vub[j] {
        d = d.min(v.d + v.e * x[v.y] - x[j]);
    }
    d
}

/// Complemented mixed-integer rounding (c-MIR) cuts (Marchand & Wolsey
/// 2001) from model rows that are tight at the LP solution, aggregated with
/// further tight rows to eliminate continuous variables strictly between
/// their bounds. Continuous variables are substituted by their closest
/// simple or variable bound (`x <= u y`), which yields flow-cover-like cuts
/// on fixed-charge structures.
///
/// `lb`/`ub` are model-space column bounds (integer bounds rounded) and
/// `x` the LP solution in model space.
#[cfg(any(test, feature = "exact"))]
pub(crate) fn mir_cuts(model: &crate::Model, x: &[f64], lb: &[f64], ub: &[f64], max_cuts: usize) -> Vec<Cut> {
    let rows = row_lists(model, model.rows.len());
    mir_cuts_rows(model, &rows, x, lb, ub, max_cuts)
}

fn mir_cuts_rows(
    model: &crate::Model,
    rows: &[Vec<(usize, f64)>],
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let m = rows.len();
    let n = model.cols.len();
    let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
    let act: Vec<f64> = rows.iter().map(|r| r.iter().map(|&(j, a)| a * x[j]).sum()).collect();
    let (vlb, vub) = variable_bounds(model, rows, x, lb, ub, &is_int);
    // tight side of each row as a "<=" multiplier: +1 (a x <= u), -1 (-a x <= -l),
    // 0 (both: equality), or None (not tight)
    let tight = |i: usize| -> Option<i8> {
        let (l, u) = (model.rows[i].lb, model.rows[i].ub);
        let tol = 1e-6 * (1.0 + act[i].abs());
        let at_u = u.is_finite() && (act[i] - u).abs() <= tol;
        let at_l = l.is_finite() && (act[i] - l).abs() <= tol;
        match (at_l, at_u) {
            (true, true) => Some(0),
            (false, true) => Some(1),
            (true, false) => Some(-1),
            _ => None,
        }
    };
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, r) in rows.iter().enumerate() {
        for &(j, _) in r {
            col_rows[j].push(i);
        }
    }

    let mut cuts = Vec::new();
    let mut agg = vec![0.0f64; n];
    let mut in_agg = vec![false; n];
    let mut touched: Vec<usize> = Vec::new();
    let mut used: Vec<usize> = Vec::new();
    let mut scratch = MirScratch { extra: Vec::new(), coef: vec![0.0; n], mark: vec![false; n], list: Vec::new() };
    let mut primary = 0;
    for start in 0..m {
        let Some(side) = tight(start) else { continue };
        if !rows[start].iter().any(|&(j, _)| is_int[j] || vlb[j].is_some() || vub[j].is_some()) {
            continue;
        }
        // an equality row is tried in both directions
        let signs: &[f64] = if side == 0 {
            &[1.0, -1.0]
        } else if side > 0 {
            &[1.0]
        } else {
            &[-1.0]
        };
        for &sign in signs {
            for &t in &touched {
                agg[t] = 0.0;
                in_agg[t] = false;
            }
            touched.clear();
            used.clear();
            let mut rhs = add_row(&mut agg, &mut in_agg, &mut touched, &rows[start], model, start, sign);
            used.push(start);
            for _round in 0..6 {
                scratch.extra.clear();
                if let Some(cut) = mir_from(&agg, &touched, rhs, x, lb, ub, &is_int, &vlb, &vub, &mut scratch) {
                    cuts.push(cut);
                    primary += 1;
                    cuts.append(&mut scratch.extra);
                    break;
                }
                // eliminate the continuous variable farthest from its bounds
                let mut pick: Option<(usize, f64)> = None;
                for &j in &touched {
                    if is_int[j] || agg[j] == 0.0 {
                        continue;
                    }
                    let dist = bound_distance(j, x, lb, ub, &vlb, &vub);
                    if dist > 1e-6 && pick.is_none_or(|(_, d)| dist > d) {
                        pick = Some((j, dist));
                    }
                }
                let Some((j, _)) = pick else { break };
                let cj = agg[j];
                let mut next: Option<(usize, f64)> = None;
                for &i in &col_rows[j] {
                    if used.contains(&i) {
                        continue;
                    }
                    let Some(s) = tight(i) else { continue };
                    let a = rows[i].iter().find(|&&(k, _)| k == j).unwrap().1;
                    // multiplier lambda on the row's "<=" form must cancel x_j
                    let lambda = -cj / a; // in terms of the raw row a.x
                    let ok = match s {
                        0 => true,
                        1 => lambda > 0.0,
                        _ => lambda < 0.0,
                    };
                    if ok {
                        next = Some((i, lambda));
                        break;
                    }
                }
                let Some((i, lambda)) = next else { break };
                rhs += add_row(&mut agg, &mut in_agg, &mut touched, &rows[i], model, i, lambda);
                agg[j] = 0.0;
                used.push(i);
            }
        }
        if primary >= 4 * max_cuts {
            break;
        }
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}

/// Add `mult * row` to the aggregated "<=" inequality; returns the
/// right-hand side contribution (using the row bound on the tight side).
fn add_row(
    agg: &mut [f64],
    in_agg: &mut [bool],
    touched: &mut Vec<usize>,
    row: &[(usize, f64)],
    model: &crate::Model,
    i: usize,
    mult: f64,
) -> f64 {
    for &(j, a) in row {
        if !in_agg[j] {
            in_agg[j] = true;
            touched.push(j);
        }
        agg[j] += mult * a;
    }
    // mult > 0 uses a.x <= u; mult < 0 uses -a.x <= -l, i.e. mult * l
    if mult > 0.0 { mult * model.rows[i].ub } else { mult * model.rows[i].lb }
}

/// Continuous term of a substituted row: slack `s >= 0` of the bound of
/// the given kind (see `mir_inner`) with coefficient `a`.
struct CTerm {
    j: usize,
    a: f64,
    kind: u8,
    vb: Option<VBound>,
}

/// Integer term: `x_j = l_j + x'` (comp = false) or `u_j - x'` (comp =
/// true), with coefficient `a` on `x'`.
struct ITerm {
    j: usize,
    a: f64,
    comp: bool,
}

struct MirScratch {
    /// Additional cuts from other divisors of the last row.
    extra: Vec<Cut>,
    /// Integer coefficients after variable-bound substitution.
    coef: Vec<f64>,
    mark: Vec<bool>,
    list: Vec<usize>,
}

/// Try the c-MIR inequality on `sum agg_j x_j <= rhs`, returning the most
/// efficacious cut over a few divisors.
#[allow(clippy::too_many_arguments)]
fn mir_from(
    agg: &[f64],
    touched: &[usize],
    rhs: f64,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    is_int: &[bool],
    vlb: &[Option<VBound>],
    vub: &[Option<VBound>],
    s: &mut MirScratch,
) -> Option<Cut> {
    if !rhs.is_finite() {
        return None;
    }
    let r = mir_inner(agg, touched, rhs, x, lb, ub, is_int, vlb, vub, s);
    for &j in &s.list {
        s.coef[j] = 0.0;
        s.mark[j] = false;
    }
    s.list.clear();
    r
}

#[allow(clippy::too_many_arguments)]
fn mir_inner(
    agg: &[f64],
    touched: &[usize],
    rhs: f64,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    is_int: &[bool],
    vlb: &[Option<VBound>],
    vub: &[Option<VBound>],
    s: &mut MirScratch,
) -> Option<Cut> {
    // Continuous x_j is replaced by a non-negative slack s_j:
    //   kind 0: x = l + s,  kind 1: x = u - s,
    //   kind 2: x = d + e y + s (variable lower bound),
    //   kind 3: x = d + e y - s (variable upper bound),
    // the variable-bound terms e y moving into the integer part.
    fn add_int(s: &mut MirScratch, j: usize, v: f64) {
        if !s.mark[j] {
            s.mark[j] = true;
            s.list.push(j);
        }
        s.coef[j] += v;
    }
    let mut b = rhs;
    let mut cts: Vec<CTerm> = Vec::new();
    for &j in touched {
        let a = agg[j];
        if a == 0.0 {
            continue;
        }
        if is_int[j] {
            add_int(s, j, a);
            continue;
        }
        let mut best: Option<(f64, u8, Option<VBound>)> = None;
        if lb[j].is_finite() {
            best = Some((x[j] - lb[j], 0, None));
        }
        if ub[j].is_finite() {
            let sl = ub[j] - x[j];
            if best.is_none_or(|b| sl < b.0) {
                best = Some((sl, 1, None));
            }
        }
        if let Some(v) = vlb[j] {
            let sl = x[j] - v.d - v.e * x[v.y];
            if best.is_none_or(|b| sl <= b.0 + 1e-9) {
                best = Some((sl, 2, Some(v)));
            }
        }
        if let Some(v) = vub[j] {
            let sl = v.d + v.e * x[v.y] - x[j];
            if best.is_none_or(|b| sl <= b.0 + 1e-9) {
                best = Some((sl, 3, Some(v)));
            }
        }
        let (_, kind, vb) = best?;
        match kind {
            0 => {
                b -= a * lb[j];
                cts.push(CTerm { j, a, kind, vb });
            }
            1 => {
                b -= a * ub[j];
                cts.push(CTerm { j, a: -a, kind, vb });
            }
            _ => {
                let v = vb.unwrap();
                b -= a * v.d;
                add_int(s, v.y, a * v.e);
                cts.push(CTerm { j, a: if kind == 2 { a } else { -a }, kind, vb });
            }
        }
    }
    let mut its: Vec<ITerm> = Vec::new();
    let mut deltas: Vec<f64> = Vec::new();
    for &j in &s.list {
        let a = s.coef[j];
        let (l, u) = (lb[j], ub[j]);
        if a.abs() < 1e-9 {
            // relax a negligible term by its smallest value
            let mn = if a > 0.0 { a * l } else { a * u };
            if a != 0.0 {
                if !mn.is_finite() {
                    return None;
                }
                b -= mn;
            }
            continue;
        }
        let comp = match (l.is_finite(), u.is_finite()) {
            (false, false) => return None,
            (true, false) => false,
            (false, true) => true,
            (true, true) => (u - x[j]) < (x[j] - l),
        };
        let (bound, coef) = if comp { (u, -a) } else { (l, a) };
        if bound.fract() != 0.0 {
            return None;
        }
        b -= a * bound;
        let xp = if comp { u - x[j] } else { x[j] - l };
        if xp > 1e-6 && coef.abs() > 1e-6 {
            deltas.push(coef.abs());
        }
        its.push(ITerm { j, a: coef, comp });
    }
    if its.is_empty() || !b.is_finite() {
        return None;
    }
    deltas.sort_by(|a, b| b.total_cmp(a));
    deltas.dedup_by(|a, b| (*a - *b).abs() <= 1e-9 * b.abs());
    deltas.truncate(8);
    let base: Vec<f64> = deltas.clone();
    for d in base.iter().take(3) {
        deltas.extend([d / 2.0, d / 4.0, d / 8.0]);
    }
    deltas.push(1.0);

    let mut cands: Vec<(Cut, f64)> = Vec::new();
    let mut pi: Vec<(usize, f64)> = Vec::with_capacity(its.len() + 2 * cts.len());
    for &delta in &deltas {
        if let Some(c) = mir_try(&its, &cts, b, delta, x, lb, ub, &mut pi) {
            cands.push((c, delta));
        }
    }
    cands.sort_by(|p, q| q.0.efficacy.total_cmp(&p.0.efficacy));
    let mut cands = cands.into_iter();
    let (mut best, delta) = cands.next()?;
    // further divisors give additional (different) cuts
    // (ranked below the primary cuts in selection: efficacy halved)
    s.extra.extend(cands.filter(|c| c.0.efficacy > 2e-4).take(MIR_EXTRA).map(|c| Cut { efficacy: 0.5 * c.0.efficacy, ..c.0 }));
    // Marchand & Wolsey: complement integer variables (closest to the middle
    // of their domains first) while that improves the efficacy
    let mut order: Vec<usize> = (0..its.len())
        .filter(|&k| {
            let t = &its[k];
            lb[t.j].is_finite() && ub[t.j].is_finite() && x[t.j] > lb[t.j] + 1e-6 && x[t.j] < ub[t.j] - 1e-6
        })
        .collect();
    order.sort_by(|&p, &q| {
        let mid = |k: usize| (x[its[k].j] - 0.5 * (lb[its[k].j] + ub[its[k].j])).abs();
        mid(p).total_cmp(&mid(q))
    });
    for &k in order.iter().take(10) {
        let t = &its[k];
        let a_orig = if t.comp { -t.a } else { t.a };
        let (old, new) = if t.comp { (ub[t.j], lb[t.j]) } else { (lb[t.j], ub[t.j]) };
        let b2 = b + a_orig * old - a_orig * new;
        its[k].comp = !its[k].comp;
        its[k].a = -its[k].a;
        match mir_try(&its, &cts, b2, delta, x, lb, ub, &mut pi) {
            Some(c) if c.efficacy > best.efficacy + 1e-9 => {
                best = c;
                b = b2;
            }
            _ => {
                its[k].comp = !its[k].comp;
                its[k].a = -its[k].a;
            }
        }
    }
    (best.efficacy > 1e-4).then_some(best)
}

/// The c-MIR inequality for divisor `delta` on the substituted row
/// `sum a_t x'_t + sum a_c s_c <= b`, mapped back to the model columns.
#[allow(clippy::too_many_arguments)]
fn mir_try(
    its: &[ITerm],
    cts: &[CTerm],
    b: f64,
    delta: f64,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    pi: &mut Vec<(usize, f64)>,
) -> Option<Cut> {
    let beta = b / delta;
    let f0 = beta - beta.floor();
    if !(1e-4..=MIR_F0_MAX).contains(&f0) || beta.abs() > 1e9 {
        return None;
    }
    // cut in x': sum F(a/delta) x'_int + sum min(0, c/delta)/(1-f0) s <= floor(beta),
    // from the split sum floor(a/delta) x' <= floor(beta) | >= floor(beta) + 1
    let mut split: Vec<(usize, f64)> = Vec::new();
    let mut split_k = beta.floor();
    for t in its {
        let p = (t.a / delta).floor();
        if p != 0.0 {
            // x' = u - x or x - l
            if t.comp {
                split.push((t.j, -p));
                split_k -= p * ub[t.j];
            } else {
                split.push((t.j, p));
                split_k += p * lb[t.j];
            }
        }
    }
    pi.clear();
    let mut rhs_x = beta.floor();
    for t in its {
        let ap = t.a / delta;
        let fj = ap - ap.floor();
        let g = ap.floor() + (fj - f0).max(0.0) / (1.0 - f0);
        if g == 0.0 {
            continue;
        }
        // g x' = coef * x + shift
        let (coef, shift) = if t.comp { (-g, g * ub[t.j]) } else { (g, -g * lb[t.j]) };
        rhs_x -= shift;
        pi.push((t.j, coef));
    }
    for t in cts {
        let g = (t.a / delta).min(0.0) / (1.0 - f0);
        if g == 0.0 {
            continue;
        }
        match t.kind {
            0 => {
                pi.push((t.j, g));
                rhs_x += g * lb[t.j];
            }
            1 => {
                pi.push((t.j, -g));
                rhs_x -= g * ub[t.j];
            }
            2 => {
                // s = x - d - e y
                let v = t.vb.unwrap();
                pi.push((t.j, g));
                pi.push((v.y, -g * v.e));
                rhs_x += g * v.d;
            }
            _ => {
                // s = d + e y - x
                let v = t.vb.unwrap();
                pi.push((t.j, -g));
                pi.push((v.y, g * v.e));
                rhs_x -= g * v.d;
            }
        }
    }
    if pi.is_empty() {
        return None;
    }
    // integer and continuous columns are distinct; only variable-bound
    // substitutions can repeat a column
    let mut merged: Vec<(usize, f64)> = Vec::with_capacity(pi.len());
    if cts.iter().any(|t| t.kind >= 2) {
        pi.sort_unstable_by_key(|&(j, _)| j);
        for &(j, c) in pi.iter() {
            match merged.last_mut() {
                Some(last) if last.0 == j => last.1 += c,
                _ => merged.push((j, c)),
            }
        }
    } else {
        merged.extend_from_slice(pi);
    }
    let cmax = merged.iter().fold(0.0f64, |a, &(_, c)| a.max(c.abs()));
    if cmax == 0.0 {
        return None;
    }
    // relax negligible coefficients against the bounds ("<=" cut: replace
    // c x by its smallest value)
    let mut ok = true;
    merged.retain(|&(j, c)| {
        if c.abs() > 1e-9 * cmax {
            return true;
        }
        let mn = if c > 0.0 { c * lb[j] } else { c * ub[j] };
        if mn.is_finite() {
            rhs_x -= mn;
        } else if c != 0.0 {
            ok = false;
        }
        false
    });
    if !ok || merged.is_empty() {
        return None;
    }
    let cmin = merged.iter().fold(f64::INFINITY, |a, &(_, c)| a.min(c.abs()));
    if cmax / cmin > 1e6 {
        return None;
    }
    let norm = merged.iter().map(|&(_, c)| c * c).sum::<f64>().sqrt();
    let lhs: f64 = merged.iter().map(|&(j, c)| c * x[j]).sum();
    let efficacy = (lhs - rhs_x) / norm;
    // stored as ">=": -pi x >= -rhs
    // (only variable-bound terms can repeat a column in the split)
    split.sort_unstable_by_key(|&(j, _)| j);
    split.dedup_by(|b, a| {
        if a.0 == b.0 {
            a.1 += b.1;
        }
        a.0 == b.0
    });
    split.retain(|&(_, p)| p != 0.0);
    let split = (!split.is_empty() && split_k.is_finite()).then_some((split, split_k));
    Some(Cut { coefs: merged.iter().map(|&(j, c)| (j, -c)).collect(), rhs: -rhs_x, efficacy, split })
}

/// A row side relaxed to a binary knapsack `sum w_k z_k <= b` with `w_k > 0`,
/// where `z_k` is a binary column (`comp = false`) or its complement
/// `1 - x_j` (`comp = true`). Non-binary columns are relaxed by the bound
/// that minimizes their contribution.
struct Knapsack {
    items: Vec<(usize, f64, bool)>,
    b: f64,
}

/// Relax `sign * row <= rhs` to a binary knapsack; `None` if a non-binary
/// column has no suitable finite bound.
fn knapsack_relaxation(row: &[(usize, f64)], sign: f64, rhs: f64, lb: &[f64], ub: &[f64], is_int: &[bool]) -> Option<Knapsack> {
    let mut b = rhs;
    let mut items = Vec::new();
    for &(j, a0) in row {
        let a = sign * a0;
        if a == 0.0 {
            continue;
        }
        if lb[j] == ub[j] {
            b -= a * lb[j];
        } else if is_int[j] && lb[j] == 0.0 && ub[j] == 1.0 {
            if a > 0.0 {
                items.push((j, a, false));
            } else {
                // a x = a - a (1 - x)
                b -= a;
                items.push((j, -a, true));
            }
        } else {
            let mn = if a > 0.0 { a * lb[j] } else { a * ub[j] };
            if !mn.is_finite() {
                return None;
            }
            b -= mn;
        }
    }
    b.is_finite().then_some(Knapsack { items, b })
}

/// Minimum weight `w[v]` of an item set with total (integer) value at least
/// `v`, for exact sequential lifting (dynamic programming over values).
struct ValueDp {
    w: Vec<f64>,
}

impl ValueDp {
    fn add(&mut self, value: usize, weight: f64) {
        self.w.extend(std::iter::repeat_n(f64::INFINITY, value));
        for v in (1..self.w.len()).rev() {
            let prev = self.w[v.saturating_sub(value)];
            if prev + weight < self.w[v] {
                self.w[v] = prev + weight;
            }
        }
    }

    /// Largest value achievable with total weight at most `cap` (`cap >= 0`).
    fn max_value(&self, cap: f64) -> usize {
        // w is non-decreasing in v
        self.w.partition_point(|&w| w <= cap).saturating_sub(1)
    }
}

/// Largest total value the DP may grow to while lifting.
const LIFT_VALUE_LIMIT: usize = 4000;

/// Lifted knapsack cover cuts (Balas 1975; Gu, Nemhauser & Savelsbergh
/// 1998). Each row side is relaxed to a binary knapsack; a cover is chosen
/// greedily among the fractional items with the items at one fixed, and the
/// cover inequality is lifted exactly (dynamic programming over values):
/// first up-lifting the remaining fractional items, then down-lifting the
/// items at one, then up-lifting the items at zero.
#[cfg(test)]
pub(crate) fn knapsack_cover_cuts(
    model: &crate::Model,
    nrows: usize,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let rows = row_lists(model, nrows);
    knapsack_cover_cuts_rows(model, &rows, x, lb, ub, max_cuts)
}

fn knapsack_cover_cuts_rows(
    model: &crate::Model,
    rows: &[Vec<(usize, f64)>],
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
    let mut cuts = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        if row.len() < 2 {
            continue;
        }
        for (sign, rhs) in [(1.0, model.rows[i].ub), (-1.0, -model.rows[i].lb)] {
            if !rhs.is_finite() {
                continue;
            }
            let Some(kn) = knapsack_relaxation(row, sign, rhs, lb, ub, &is_int) else { continue };
            if let Some(cut) = lifted_cover(&kn, x) {
                cuts.push(cut);
            }
        }
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}

fn lifted_cover(kn: &Knapsack, x: &[f64]) -> Option<Cut> {
    let b = kn.b;
    let eps = 1e-9 * (1.0 + b.abs());
    let z = |&(j, _, comp): &(usize, f64, bool)| if comp { 1.0 - x[j] } else { x[j] };
    if kn.items.len() < 2 || b < 0.0 {
        return None;
    }
    if !kn.items.iter().any(|it| (1e-6..=1.0 - 1e-6).contains(&z(it))) {
        return None;
    }
    let total: f64 = kn.items.iter().map(|it| it.1).sum();
    if total <= b + eps {
        return None;
    }
    let (ones, mut rest): (Vec<_>, Vec<_>) = kn.items.iter().copied().partition(|it| z(it) >= 1.0 - 1e-9);
    let cap1 = b - ones.iter().map(|it| it.1).sum::<f64>();
    if cap1 < 0.0 {
        return None;
    }
    // cover among the remaining items: largest z first, then largest weight
    rest.sort_by(|p, q| z(q).total_cmp(&z(p)).then(q.1.total_cmp(&p.1)));
    let mut sw = 0.0;
    let mut k = 0;
    while k < rest.len() && sw <= cap1 + eps {
        sw += rest[k].1;
        k += 1;
    }
    if sw <= cap1 + eps {
        return None;
    }
    // make it minimal, dropping items with the smallest z first
    let mut in_cover = vec![false; rest.len()];
    in_cover[..k].iter_mut().for_each(|c| *c = true);
    for t in (0..k).rev() {
        if sw - rest[t].1 > cap1 + eps {
            sw -= rest[t].1;
            in_cover[t] = false;
        }
    }
    let cover: Vec<usize> = (0..rest.len()).filter(|&t| in_cover[t]).collect();
    // the cover inequality must be violated (lifting only adds non-negative
    // terms at the LP point)
    let slack: f64 = cover.iter().map(|&t| 1.0 - z(&rest[t])).sum();
    if slack >= 1.0 - 1e-6 {
        return None;
    }
    let mut dp = ValueDp { w: vec![0.0] };
    for &t in &cover {
        dp.add(1, rest[t].1);
    }
    let mut d = dp.max_value(cap1 + eps);
    if d >= cover.len() {
        return None;
    }
    let mut cap = cap1;
    let mut lifted: Vec<((usize, f64, bool), usize)> = cover.iter().map(|&t| (rest[t], 1)).collect();
    let up = |dp: &mut ValueDp, it: (usize, f64, bool), cap: f64, d: usize, lifted: &mut Vec<_>| {
        if dp.w.len() > LIFT_VALUE_LIMIT {
            return;
        }
        // with z = 1 infeasible, any coefficient is valid; use d
        let alpha = if it.1 > cap + eps { d } else { d.saturating_sub(dp.max_value(cap - it.1 + eps)) };
        if alpha > 0 {
            dp.add(alpha, it.1);
            lifted.push((it, alpha));
        }
    };
    // up-lift the fractional items outside the cover
    let mut later = Vec::new();
    for (t, &it) in rest.iter().enumerate() {
        if in_cover[t] {
            continue;
        }
        if z(&it) > 1e-9 && it.1 <= cap + eps {
            up(&mut dp, it, cap, d, &mut lifted);
        } else {
            later.push(it);
        }
    }
    // down-lift the items at one
    for &it in &ones {
        let alpha = dp.max_value(cap + it.1 + eps).saturating_sub(d);
        d += alpha;
        cap += it.1;
        if alpha > 0 {
            if dp.w.len() + alpha > 4 * LIFT_VALUE_LIMIT {
                return None;
            }
            dp.add(alpha, it.1);
            lifted.push((it, alpha));
        }
    }
    // up-lift the rest
    for it in later {
        up(&mut dp, it, cap, d, &mut lifted);
    }
    // sum pi z <= d  in terms of x (z = 1 - x when complemented)
    let mut rhs = d as f64;
    let mut coefs: Vec<(usize, f64)> = Vec::with_capacity(lifted.len());
    for &((j, _, comp), p) in &lifted {
        let p = p as f64;
        if comp {
            rhs -= p;
            coefs.push((j, -p));
        } else {
            coefs.push((j, p));
        }
    }
    let norm = coefs.iter().map(|&(_, c)| c * c).sum::<f64>().sqrt();
    let lhs: f64 = coefs.iter().map(|&(j, c)| c * x[j]).sum();
    let efficacy = (lhs - rhs) / norm;
    (efficacy > 1e-4).then(|| Cut { coefs: coefs.into_iter().map(|(j, c)| (j, -c)).collect(), rhs: -rhs, efficacy, split: None })
}

/// Clique table of a conflict graph on binary literals: literal `2j` is
/// `x_j = 1` and `2j + 1` is `x_j = 0`; any two literals of a clique cannot
/// both be true (Atamtürk, Nemhauser & Savelsbergh 2000).
#[derive(Debug, Clone, Default)]
pub(crate) struct CliqueTable {
    pub cliques: Vec<Vec<usize>>,
    /// Cliques containing each literal.
    pub lit_cliques: Vec<Vec<usize>>,
    /// Total clique entries (memory budget).
    size: usize,
}

/// Budget of clique table entries.
const CLIQUE_ENTRY_LIMIT: usize = 4_000_000;

impl CliqueTable {
    pub fn new(n: usize) -> CliqueTable {
        CliqueTable { cliques: Vec::new(), lit_cliques: vec![Vec::new(); 2 * n], size: 0 }
    }

    pub fn add(&mut self, lits: Vec<usize>) {
        if lits.len() < 2 || self.size + lits.len() > CLIQUE_ENTRY_LIMIT {
            return;
        }
        let id = self.cliques.len();
        for &l in &lits {
            self.lit_cliques[l].push(id);
        }
        self.size += lits.len();
        self.cliques.push(lits);
    }

    /// Conflicts implied by single rows (relaxed to binary knapsacks): two
    /// literals conflict if their weights exceed the capacity together.
    #[cfg(test)]
    pub fn from_model(model: &crate::Model, lb: &[f64], ub: &[f64]) -> CliqueTable {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        Self::with_conflicts(model, lb, ub, crate::mip_presolve::probing_info(model, deadline).0)
    }

    /// As [`from_model`](Self::from_model), with the probing conflicts given.
    pub fn with_conflicts(model: &crate::Model, lb: &[f64], ub: &[f64], conflicts: Vec<(usize, usize)>) -> CliqueTable {
        let n = model.cols.len();
        let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
        let rows = row_lists(model, model.rows.len());
        let mut ct = CliqueTable::new(n);
        for (i, row) in rows.iter().enumerate() {
            for (sign, rhs) in [(1.0, model.rows[i].ub), (-1.0, -model.rows[i].lb)] {
                if !rhs.is_finite() {
                    continue;
                }
                let Some(mut kn) = knapsack_relaxation(row, sign, rhs, lb, ub, &is_int) else { continue };
                ct.add_knapsack(&mut kn);
            }
        }
        // implications from probing that are not already edges
        let mut stamp = vec![usize::MAX; 2 * n];
        let mut last = usize::MAX;
        for (p, q) in conflicts {
            if p != last {
                last = p;
                for &c in &ct.lit_cliques[p] {
                    for &l in &ct.cliques[c] {
                        stamp[l] = p;
                    }
                }
            }
            if stamp[q] != p && p / 2 != q / 2 {
                ct.add(vec![p, q]);
            }
        }
        ct
    }

    fn add_knapsack(&mut self, kn: &mut Knapsack) {
        let b = kn.b;
        let eps = 1e-7 * (1.0 + b.abs());
        let items = &mut kn.items;
        if items.len() < 2 {
            return;
        }
        items.sort_by(|p, q| q.1.total_cmp(&p.1));
        let lit = |&(j, _, comp): &(usize, f64, bool)| 2 * j + comp as usize;
        // items with weight > b must be zero (no conflict needed here)
        let first = items.iter().position(|it| it.1 <= b + eps).unwrap_or(items.len());
        let items = &items[first..];
        if items.len() < 2 || items[0].1 + items[1].1 <= b + eps {
            return;
        }
        // largest t with w[t-1] + w[t] > b: items[0..=t] is a clique
        let mut t = 1;
        while t + 1 < items.len() && items[t].1 + items[t + 1].1 > b + eps {
            t += 1;
        }
        self.add(items[..=t].iter().map(lit).collect());
        // each later item conflicts with a prefix of that clique
        for i in t + 1..items.len() {
            let k = items[..=t].partition_point(|it| it.1 + items[i].1 > b + eps);
            if k == 0 {
                break;
            }
            let mut c: Vec<usize> = items[..k].iter().map(lit).collect();
            c.push(lit(&items[i]));
            self.add(c);
        }
    }
}

/// Violated clique inequalities `sum_{l in K} l <= 1` found greedily from
/// fractional seeds, extended to maximal cliques with zero-valued literals.
pub(crate) fn clique_cuts(ct: &CliqueTable, x: &[f64], max_cuts: usize) -> Vec<Cut> {
    let nl = ct.lit_cliques.len();
    let val = |l: usize| if l.is_multiple_of(2) { x[l / 2] } else { 1.0 - x[l / 2] };
    let mut seeds: Vec<usize> =
        (0..nl).filter(|&l| !ct.lit_cliques[l].is_empty() && (1e-6..=1.0 - 1e-6).contains(&val(l))).collect();
    seeds.sort_by(|&p, &q| val(q).total_cmp(&val(p)));
    let mut stamp = vec![0u32; nl];
    let mut cur = 0u32;
    let mut in_nbr = vec![false; nl];
    let mut cnt = vec![0u32; nl];
    let mut var_used = vec![false; nl / 2];
    let mut seen = std::collections::HashSet::new();
    let mut cuts = Vec::new();
    let mut nbr: Vec<usize> = Vec::new();
    let mut nb2: Vec<usize> = Vec::new();
    let neighbors = |l: usize, out: &mut Vec<usize>, stamp: &mut [u32], cur: &mut u32| {
        *cur += 1;
        out.clear();
        stamp[l] = *cur;
        for &c in &ct.lit_cliques[l] {
            for &k in &ct.cliques[c] {
                if stamp[k] != *cur {
                    stamp[k] = *cur;
                    out.push(k);
                }
            }
        }
    };
    for &seed in seeds.iter().take(2000) {
        neighbors(seed, &mut nbr, &mut stamp, &mut cur);
        for &k in &nbr {
            in_nbr[k] = true;
            cnt[k] = 1;
        }
        let mut clique = vec![seed];
        var_used[seed / 2] = true;
        let mut cand: Vec<usize> = nbr.iter().copied().filter(|&k| val(k) > 1e-9).collect();
        cand.sort_by(|&p, &q| val(q).total_cmp(&val(p)));
        let zeros: Vec<usize> = nbr.iter().copied().filter(|&k| val(k) <= 1e-9).collect();
        for &c in cand.iter().chain(&zeros) {
            if cnt[c] as usize != clique.len() || var_used[c / 2] {
                continue;
            }
            clique.push(c);
            var_used[c / 2] = true;
            neighbors(c, &mut nb2, &mut stamp, &mut cur);
            for &k in &nb2 {
                if in_nbr[k] {
                    cnt[k] += 1;
                }
            }
        }
        for &k in &nbr {
            in_nbr[k] = false;
            cnt[k] = 0;
        }
        for &l in &clique {
            var_used[l / 2] = false;
        }
        let total: f64 = clique.iter().map(|&l| val(l)).sum();
        if total <= 1.0 + 1e-6 {
            continue;
        }
        clique.sort_unstable();
        if !seen.insert(clique.clone()) {
            continue;
        }
        // sum_{pos} x - sum_{neg} x <= 1 - #neg, stored as ">="
        let neg = clique.iter().filter(|&&l| l % 2 == 1).count() as f64;
        let coefs: Vec<(usize, f64)> = clique.iter().map(|&l| (l / 2, if l % 2 == 0 { -1.0 } else { 1.0 })).collect();
        let efficacy = (total - 1.0) / (clique.len() as f64).sqrt();
        cuts.push(Cut { coefs, rhs: neg - 1.0, efficacy, split: None });
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}

/// Shortest odd-hole inequalities `sum_{l in C} l <= (|C| - 1) / 2` over the
/// binary conflict graph (`CliqueTable`), separated via Dijkstra on the
/// bipartite double cover (Padberg 1973; Hoffman & Padberg 1993).
pub(crate) fn odd_hole_cuts(ct: &CliqueTable, x: &[f64], max_cuts: usize) -> Vec<Cut> {
    if ct.cliques.is_empty() || max_cuts == 0 {
        return Vec::new();
    }
    let nl = ct.lit_cliques.len();
    let val = |l: usize| if l.is_multiple_of(2) { x[l / 2] } else { 1.0 - x[l / 2] };
    // Active fractional literals in the conflict graph (capped for speed).
    let mut active: Vec<usize> = (0..nl).filter(|&l| !ct.lit_cliques[l].is_empty() && (0.01..=0.99).contains(&val(l))).collect();
    if active.len() < 5 {
        return Vec::new();
    }
    active.sort_by(|&a, &b| val(b).total_cmp(&val(a)));
    active.truncate(300);
    let nv = active.len();
    let mut lit_to_v = vec![usize::MAX; nl];
    for (v, &l) in active.iter().enumerate() {
        lit_to_v[l] = v;
    }
    // Build adjacency lists on the active subgraph.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut stamp = vec![0u32; nv];
    let mut cur = 0u32;
    for (u, &lu) in active.iter().enumerate() {
        cur += 1;
        stamp[u] = cur;
        for &cid in &ct.lit_cliques[lu] {
            for &lk in &ct.cliques[cid] {
                let w = lit_to_v[lk];
                if w != usize::MAX && stamp[w] != cur && (lu / 2) != (lk / 2) {
                    stamp[w] = cur;
                    adj[u].push(w);
                }
            }
        }
    }
    if adj.iter().filter(|a| a.len() >= 2).count() < 5 {
        return Vec::new();
    }
    let has_edge = |u: usize, v: usize| -> bool { adj[u].contains(&v) };

    let mut cuts = Vec::new();
    let mut seen: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();
    let mut dist = vec![f64::INFINITY; 2 * nv];
    let mut prev = vec![usize::MAX; 2 * nv];
    let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, usize)>> = std::collections::BinaryHeap::new();

    for s in 0..nv {
        if adj[s].len() < 2 {
            continue;
        }
        dist.fill(f64::INFINITY);
        prev.fill(usize::MAX);
        heap.clear();
        let src = 2 * s;
        let dst = 2 * s + 1;
        dist[src] = 0.0;
        heap.push(std::cmp::Reverse((0.0f64.to_bits(), src)));
        let mut found = false;
        while let Some(std::cmp::Reverse((db, state))) = heap.pop() {
            let d = f64::from_bits(db);
            if d > dist[state] || d >= 1.0 - 1e-4 {
                continue;
            }
            if state == dst {
                found = true;
                break;
            }
            let u = state / 2;
            let par = state & 1;
            let vu = val(active[u]);
            for &w in &adj[u] {
                let nstate = 2 * w + (par ^ 1);
                let edge_w = (1.0 - vu - val(active[w])).max(0.0) + 1e-6;
                let nd = d + edge_w;
                if nd < dist[nstate] && nd < 1.0 - 1e-4 {
                    dist[nstate] = nd;
                    prev[nstate] = state;
                    heap.push(std::cmp::Reverse((nd.to_bits(), nstate)));
                }
            }
        }
        if !found {
            continue;
        }
        let mut cyc = Vec::new();
        let mut cur_s = dst;
        while cur_s != src && cur_s != usize::MAX {
            cur_s = prev[cur_s];
            if cur_s != usize::MAX {
                cyc.push(cur_s / 2);
            }
        }
        if cyc.len() < 5 || cyc.len().is_multiple_of(2) {
            continue;
        }
        let mut improved = true;
        while improved && cyc.len() >= 5 {
            improved = false;
            let len = cyc.len();
            'chord: for i in 0..len {
                for j in i + 2..len {
                    if i == 0 && j == len - 1 {
                        continue;
                    }
                    if has_edge(cyc[i], cyc[j]) {
                        let c1: Vec<usize> = cyc[i..=j].to_vec();
                        let mut c2: Vec<usize> = cyc[j..].to_vec();
                        c2.extend_from_slice(&cyc[..=i]);
                        cyc = if c1.len() % 2 == 1 { c1 } else { c2 };
                        improved = true;
                        break 'chord;
                    }
                }
            }
        }
        if cyc.len() < 5 || cyc.len().is_multiple_of(2) {
            continue;
        }
        let mut lits: Vec<usize> = cyc.iter().map(|&v| active[v]).collect();
        let mut vars: Vec<usize> = lits.iter().map(|&l| l / 2).collect();
        vars.sort_unstable();
        vars.dedup();
        if vars.len() != lits.len() {
            continue;
        }
        let k = (lits.len() - 1) / 2;
        let total: f64 = lits.iter().map(|&l| val(l)).sum();
        if total <= k as f64 + 1e-5 {
            continue;
        }
        lits.sort_unstable();
        if !seen.insert(lits.clone()) {
            continue;
        }
        let neg = lits.iter().filter(|&&l| l % 2 == 1).count() as f64;
        let coefs: Vec<(usize, f64)> = lits.iter().map(|&l| (l / 2, if l % 2 == 0 { -1.0 } else { 1.0 })).collect();
        let efficacy = (total - k as f64) / (lits.len() as f64).sqrt();
        if efficacy > 1e-4 {
            cuts.push(Cut { coefs, rhs: neg - k as f64, efficacy, split: None });
        }
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}

/// {0, 1/2}-Chvátal-Gomory cuts (Caprara & Fischetti 1996), separated
/// heuristically by Gaussian elimination over GF(2) (Koster, Zymolka &
/// Kutschka 2009). Rows with only integer columns, integral coefficients and
/// right-hand side and slack below one are combined with multipliers 1/2 so
/// that all coefficients become even (odd ones are fixed with the closer
/// bound) and the right-hand side odd; the cut is violated by
/// `(1 - total slack) / 2`.
#[cfg(test)]
pub(crate) fn zerohalf_cuts(model: &crate::Model, nrows: usize, x: &[f64], lb: &[f64], ub: &[f64], max_cuts: usize) -> Vec<Cut> {
    let rows = row_lists(model, nrows);
    zerohalf_cuts_rows(model, &rows, x, lb, ub, max_cuts)
}

fn zerohalf_cuts_rows(
    model: &crate::Model,
    rows: &[Vec<(usize, f64)>],
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let n = model.cols.len();
    let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
    let integral = |v: f64| v.is_finite() && v.abs() < 1e15 && (v - v.round()).abs() <= 1e-12 * (1.0 + v.abs());
    let bound_ok = |v: f64| !v.is_finite() || integral(v);
    // bound distance (the cost of making a column even); integral bounds needed
    let dist: Vec<f64> = (0..n)
        .map(|j| {
            let d = (x[j] - lb[j]).min(ub[j] - x[j]);
            if is_int[j] && d.is_finite() && bound_ok(lb[j]) && bound_ok(ub[j]) { d.max(0.0) } else { f64::INFINITY }
        })
        .collect();
    // candidate "<=" rows: (row, sign, slack)
    let mut cand: Vec<(usize, f64, f64)> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        if row.is_empty() || !row.iter().all(|&(j, a)| is_int[j] && integral(a) && dist[j].is_finite()) {
            continue;
        }
        let act: f64 = row.iter().map(|&(j, a)| a * x[j]).sum();
        let (l, u) = (model.rows[i].lb, model.rows[i].ub);
        if u.is_finite() && integral(u) && u - act < 1.0 - 1e-3 {
            cand.push((i, 1.0, (u - act).max(0.0)));
        }
        if l.is_finite() && integral(l) && act - l < 1.0 - 1e-3 && l != u {
            cand.push((i, -1.0, (act - l).max(0.0)));
        }
    }
    if cand.is_empty() || cand.len() > 5000 {
        return Vec::new();
    }
    // columns with odd coefficients and positive cost take part in the
    // elimination; the others are even-ized for free
    let mut col_idx = vec![usize::MAX; n];
    let mut cols: Vec<usize> = Vec::new();
    for &(i, _, _) in &cand {
        for &(j, a) in &rows[i] {
            if (a.round() as i64) % 2 != 0 && dist[j] > 1e-6 && col_idx[j] == usize::MAX {
                col_idx[j] = cols.len();
                cols.push(j);
            }
        }
    }
    let words = cols.len().div_ceil(64).max(1);
    struct ZRow {
        bits: Vec<u64>,
        rhs: bool,
        slack: f64,
        rows: Vec<usize>, // indices into cand
    }
    let mut zr: Vec<ZRow> = cand
        .iter()
        .enumerate()
        .map(|(k, &(i, sign, slack))| {
            let mut bits = vec![0u64; words];
            for &(j, a) in &rows[i] {
                if (a.round() as i64) % 2 != 0 && col_idx[j] != usize::MAX {
                    bits[col_idx[j] / 64] ^= 1 << (col_idx[j] % 64);
                }
            }
            let b = if sign > 0.0 { model.rows[i].ub } else { -model.rows[i].lb };
            ZRow { bits, rhs: (b.round() as i64).rem_euclid(2) == 1, slack, rows: vec![k] }
        })
        .collect();
    let cost = |r: &ZRow| -> f64 {
        let mut c = r.slack;
        for (w, &word) in r.bits.iter().enumerate() {
            let mut b = word;
            while b != 0 {
                let t = b.trailing_zeros() as usize;
                c += dist[cols[w * 64 + t]];
                b &= b - 1;
            }
        }
        c
    };
    let mut found: Vec<Vec<usize>> = Vec::new();
    let mut seen: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();
    for r in &zr {
        if r.rhs && r.slack < 1.0 - 1e-3 && cost(r) < 1.0 - 1e-3 && seen.insert(r.rows.clone()) {
            found.push(r.rows.clone());
        }
    }
    // eliminate the most expensive columns first
    let mut order: Vec<usize> = (0..cols.len()).collect();
    order.sort_by(|&p, &q| dist[cols[q]].total_cmp(&dist[cols[p]]));
    let mut alive = vec![true; zr.len()];
    let mut n_alive = zr.len();
    for (step, &c) in order.iter().enumerate() {
        if found.len() >= 4 * max_cuts || step > 2000 || n_alive == 0 {
            break;
        }
        let (w, bit) = (c / 64, 1u64 << (c % 64));
        let piv =
            (0..zr.len()).filter(|&k| alive[k] && zr[k].bits[w] & bit != 0).min_by(|&p, &q| zr[p].slack.total_cmp(&zr[q].slack));
        let Some(p) = piv else { continue };
        alive[p] = false;
        n_alive -= 1;
        let (pbits, prhs, pslack, prows) = (zr[p].bits.clone(), zr[p].rhs, zr[p].slack, zr[p].rows.clone());
        for k in 0..zr.len() {
            if !alive[k] || zr[k].bits[w] & bit == 0 {
                continue;
            }
            let r = &mut zr[k];
            for (a, b) in r.bits.iter_mut().zip(&pbits) {
                *a ^= b;
            }
            r.rhs ^= prhs;
            r.slack += pslack;
            // symmetric difference of the row sets
            let mut merged = Vec::with_capacity(r.rows.len() + prows.len());
            let (mut s, mut t) = (0, 0);
            while s < r.rows.len() || t < prows.len() {
                match (r.rows.get(s), prows.get(t)) {
                    (Some(&a), Some(&b)) if a == b => {
                        s += 1;
                        t += 1;
                    }
                    (Some(&a), Some(&b)) if a < b => {
                        merged.push(a);
                        s += 1;
                    }
                    (Some(_), Some(&b)) => {
                        merged.push(b);
                        t += 1;
                    }
                    (Some(&a), None) => {
                        merged.push(a);
                        s += 1;
                    }
                    (None, Some(&b)) => {
                        merged.push(b);
                        t += 1;
                    }
                    (None, None) => unreachable!(),
                }
            }
            r.rows = merged;
            if r.slack >= 1.0 {
                alive[k] = false;
                n_alive -= 1;
            } else if r.rhs && r.slack < 1.0 - 1e-3 && cost(r) < 1.0 - 1e-3 && seen.insert(r.rows.clone()) {
                found.push(r.rows.clone());
            }
        }
    }
    // build the cuts
    let mut cuts = Vec::new();
    let mut dense = vec![0.0f64; n];
    let mut mark = vec![false; n];
    let mut touched: Vec<usize> = Vec::new();
    for set in found {
        if set.is_empty() {
            continue;
        }
        let mut rhs = 0.0;
        for &k in &set {
            let (i, sign, _) = cand[k];
            for &(j, a) in &rows[i] {
                if !mark[j] {
                    mark[j] = true;
                    touched.push(j);
                }
                dense[j] += sign * a.round();
            }
            rhs += if sign > 0.0 { model.rows[i].ub.round() } else { -model.rows[i].lb.round() };
        }
        // make odd coefficients even with the closer bound
        let mut ok = rhs.is_finite() && rhs.abs() < 1e15;
        for &j in &touched {
            if !ok {
                break;
            }
            if !dense[j].is_finite() || dense[j].abs() >= 1e15 {
                ok = false;
                break;
            }
            let c = dense[j].round() as i64;
            if c % 2 != 0 {
                if ub[j] - x[j] <= x[j] - lb[j] {
                    // + x_j <= u_j
                    dense[j] += 1.0;
                    rhs += ub[j];
                } else {
                    // - x_j <= - l_j
                    dense[j] -= 1.0;
                    rhs -= lb[j];
                }
                if !rhs.is_finite() || rhs.abs() >= 1e15 || dense[j].abs() >= 1e15 {
                    ok = false;
                    break;
                }
            }
        }
        let odd_rhs = ok && (rhs.round() as i64).rem_euclid(2) == 1;
        let coefs: Vec<(usize, f64)> = touched.iter().filter(|&&j| dense[j] != 0.0).map(|&j| (j, dense[j] / 2.0)).collect();
        for &j in &touched {
            dense[j] = 0.0;
            mark[j] = false;
        }
        touched.clear();
        if !ok || !odd_rhs || coefs.is_empty() {
            continue;
        }
        // (c/2) x <= floor(rhs / 2)
        let r = ((rhs - 1.0) / 2.0).round();
        let norm = coefs.iter().map(|&(_, c)| c * c).sum::<f64>().sqrt();
        let lhs: f64 = coefs.iter().map(|&(j, c)| c * x[j]).sum();
        let efficacy = (lhs - r) / norm;
        if efficacy > 1e-4 {
            cuts.push(Cut { coefs: coefs.into_iter().map(|(j, c)| (j, -c)).collect(), rhs: -r, efficacy, split: None });
        }
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}

/// Arc of a detected single-commodity flow network: continuous flow column
/// `x` from node `tail` to node `head` (`OUTSIDE` for flow entering or
/// leaving the network), with `x <= cap * y` for a binary `y`, or `x <= cap`
/// (`y = None`).
#[derive(Debug, Clone, Copy)]
struct FlowArc {
    tail: usize,
    head: usize,
    y: Option<usize>,
    cap: f64,
}

const OUTSIDE: usize = usize::MAX;

/// Single-commodity flow structure of a model: node rows
/// `l_r <= sum_{a in in(r)} x_a - sum_{a in out(r)} x_a <= u_r` whose columns
/// are non-negative continuous flows appearing with `+1` in at most one node
/// row (head) and `-1` in at most one (tail).
#[derive(Debug, Clone, Default)]
pub(crate) struct FlowNetwork {
    lo: Vec<f64>,
    hi: Vec<f64>,
    arcs: Vec<FlowArc>,
}

impl FlowNetwork {
    pub fn from_model(model: &crate::Model, lb: &[f64], ub: &[f64]) -> Option<FlowNetwork> {
        let m = model.rows.len();
        let n = model.cols.len();
        let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
        let rows = row_lists(model, m);
        let flow_col = |j: usize| !is_int[j] && lb[j] == 0.0;
        let mut node_row: Vec<bool> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| {
                r.len() >= 2
                    && (model.rows[i].lb.is_finite() || model.rows[i].ub.is_finite())
                    && r.iter().all(|&(j, a)| flow_col(j) && a.abs() == 1.0)
            })
            .collect();
        // a column with two +1 (or two -1) entries in node rows is no arc
        let mut head = vec![OUTSIDE; n];
        let mut tail = vec![OUTSIDE; n];
        let mut bad = vec![false; n];
        for (i, r) in rows.iter().enumerate() {
            if !node_row[i] {
                continue;
            }
            for &(j, a) in r {
                let slot = if a > 0.0 { &mut head[j] } else { &mut tail[j] };
                if *slot != OUTSIDE {
                    bad[j] = true;
                }
                *slot = i;
            }
        }
        for (i, r) in rows.iter().enumerate() {
            if node_row[i] && r.iter().any(|&(j, _)| bad[j]) {
                node_row[i] = false;
            }
        }
        // variable upper bounds x <= u y (y binary) from two-term rows
        let mut vub: Vec<Option<(usize, f64)>> = vec![None; n];
        for (i, r) in rows.iter().enumerate() {
            if r.len() != 2 {
                continue;
            }
            let ((j0, a0), (j1, a1)) = (r[0], r[1]);
            let (xj, a, y, c) = match (is_int[j0], is_int[j1]) {
                (false, true) => (j0, a0, j1, a1),
                (true, false) => (j1, a1, j0, a0),
                _ => continue,
            };
            if !(lb[y] == 0.0 && ub[y] == 1.0) || a == 0.0 {
                continue;
            }
            // a x + c y <= rhs with rhs = 0 and a > 0, or >= 0 with a < 0
            let le = model.rows[i].ub == 0.0 && a > 0.0;
            let ge = model.rows[i].lb == 0.0 && a < 0.0;
            if (le || ge) && -c / a > 0.0 {
                let u = -c / a;
                if vub[xj].is_none_or(|(_, v)| u < v) {
                    vub[xj] = Some((y, u));
                }
            }
        }
        let mut node_of = vec![usize::MAX; m];
        let mut lo = Vec::new();
        let mut hi = Vec::new();
        for i in 0..m {
            if node_row[i] {
                node_of[i] = lo.len();
                lo.push(model.rows[i].lb);
                hi.push(model.rows[i].ub);
            }
        }
        let mut arcs = Vec::new();
        for j in 0..n {
            let h = if head[j] != OUTSIDE && node_row[head[j]] { node_of[head[j]] } else { OUTSIDE };
            let t = if tail[j] != OUTSIDE && node_row[tail[j]] { node_of[tail[j]] } else { OUTSIDE };
            if h == OUTSIDE && t == OUTSIDE {
                continue;
            }
            let (y, cap) = match vub[j] {
                Some((y, u)) => (Some(y), u.min(ub[j])),
                None => (None, ub[j]),
            };
            arcs.push(FlowArc { tail: t, head: h, y, cap });
        }
        (lo.len() >= 2 && arcs.iter().any(|a| a.y.is_some())).then_some(FlowNetwork { lo, hi, arcs })
    }
}

/// Max-flow (Dinic) on a small graph with real capacities.
struct MaxFlow {
    adj: Vec<Vec<usize>>,
    to: Vec<usize>,
    cap: Vec<f64>,
    level: Vec<i32>,
    it: Vec<usize>,
}

impl MaxFlow {
    fn new(nv: usize) -> MaxFlow {
        MaxFlow { adj: vec![Vec::new(); nv], to: Vec::new(), cap: Vec::new(), level: vec![0; nv], it: vec![0; nv] }
    }
    fn edge(&mut self, u: usize, v: usize, c: f64) {
        self.adj[u].push(self.to.len());
        self.to.push(v);
        self.cap.push(c);
        self.adj[v].push(self.to.len());
        self.to.push(u);
        self.cap.push(0.0);
    }
    fn bfs(&mut self, s: usize) {
        self.level.fill(-1);
        self.level[s] = 0;
        let mut q = std::collections::VecDeque::from([s]);
        while let Some(u) = q.pop_front() {
            for &e in &self.adj[u] {
                let v = self.to[e];
                if self.cap[e] > 1e-12 && self.level[v] < 0 {
                    self.level[v] = self.level[u] + 1;
                    q.push_back(v);
                }
            }
        }
    }
    fn dfs(&mut self, u: usize, t: usize, f: f64) -> f64 {
        if u == t {
            return f;
        }
        while self.it[u] < self.adj[u].len() {
            let e = self.adj[u][self.it[u]];
            let v = self.to[e];
            if self.cap[e] > 1e-12 && self.level[v] == self.level[u] + 1 {
                let d = self.dfs(v, t, f.min(self.cap[e]));
                if d > 0.0 {
                    self.cap[e] -= d;
                    self.cap[e ^ 1] += d;
                    return d;
                }
            }
            self.it[u] += 1;
        }
        0.0
    }
    /// Flow from `s` to `t`, stopping once `limit` is reached; afterwards
    /// `level[v] >= 0` marks the source side of a minimum cut.
    fn run(&mut self, s: usize, t: usize, limit: f64) -> f64 {
        let mut flow = 0.0;
        loop {
            self.bfs(s);
            if self.level[t] < 0 || flow >= limit {
                return flow;
            }
            self.it.fill(0);
            loop {
                let f = self.dfs(s, t, f64::INFINITY);
                if f <= 0.0 {
                    break;
                }
                flow += f;
                if flow >= limit {
                    break;
                }
            }
        }
    }
}

/// Cut-set (dicut) inequalities for fixed-charge network flows (cf. Ortega
/// & Wolsey 2003 for the uncapacitated case, Magnanti & Wong; the capacitated
/// form `sum min(u_a, D) y_a >= D` is the flow-cover relaxation of a node
/// set). For a node set `S` with net demand `D = sum_{r in S} l_r > 0`,
/// summing the node rows gives `x(in(S)) >= D + x(out(S)) >= D`, hence
///   `sum_{a in in(S)} min(cap_a, D) y_a >= D - sum_{fixed a in in(S)} min(cap_a, D)`.
/// Sets are found by max-flow from the supplies to a demand node with arc
/// capacities `min(cap_a, D) y*_a`. The same on the reversed network
/// (node rows' upper sides) gives cuts on the outflow of supply sets.
pub(crate) fn dicut_cuts(net: &FlowNetwork, x: &[f64], round: usize, max_cuts: usize) -> Vec<Cut> {
    let mut cuts = Vec::new();
    for reversed in [false, true] {
        dicuts_dir(net, x, round, reversed, max_cuts, &mut cuts);
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}

fn dicuts_dir(net: &FlowNetwork, x: &[f64], round: usize, reversed: bool, max_cuts: usize, cuts: &mut Vec<Cut>) {
    let nn = net.lo.len();
    // demands of the (possibly reversed) network
    let lo: Vec<f64> = if reversed { net.hi.iter().map(|&h| -h).collect() } else { net.lo.clone() };
    let ends = |a: &FlowArc| if reversed { (a.head, a.tail) } else { (a.tail, a.head) };
    let mut targets: Vec<usize> = (0..nn).filter(|&r| lo[r] > 1e-9 && lo[r].is_finite()).collect();
    if targets.is_empty() {
        return;
    }
    // rotate through the targets across rounds
    let per_round = 128.min(targets.len());
    let off = (round * per_round) % targets.len();
    targets.rotate_left(off);
    targets.truncate(per_round);
    let (out, src) = (nn, nn + 1);
    let mut seen: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();
    let mut in_s = vec![false; nn];
    let mut eid = vec![usize::MAX; net.arcs.len()];
    let mut can_reach = vec![false; nn + 2];
    for &t in &targets {
        let dt = lo[t];
        let mut capv: Vec<f64> = net
            .arcs
            .iter()
            .map(|a| match a.y {
                Some(y) => a.cap.min(dt) * x[y].clamp(0.0, 1.0),
                None => a.cap.min(dt),
            })
            .collect();
        // nested cuts: after a cut, its arcs get their full capacity
        for _nest in 0..3 {
            let mut g = MaxFlow::new(nn + 2);
            g.edge(src, out, f64::INFINITY);
            for r in 0..nn {
                // supplies (and unbounded nodes) start on the source side
                if lo[r] < 0.0 {
                    g.edge(src, r, f64::INFINITY);
                }
            }
            for (k, a) in net.arcs.iter().enumerate() {
                let (tl, hd) = ends(a);
                if hd == OUTSIDE {
                    continue;
                }
                eid[k] = g.to.len();
                g.edge(if tl == OUTSIDE { out } else { tl }, hd, capv[k]);
            }
            let f = g.run(src, t, dt);
            if f >= dt * (1.0 - 1e-6) {
                break;
            }
            // forward cut: S = nodes not reachable from the source;
            // back cut: S = nodes that reach t in the residual graph
            let fwd: Vec<usize> = (0..nn).filter(|&r| g.level[r] < 0).collect();
            can_reach.fill(false);
            can_reach[t] = true;
            let mut stack = vec![t];
            while let Some(v) = stack.pop() {
                for &e in &g.adj[v] {
                    let w = g.to[e];
                    if !can_reach[w] && g.cap[e ^ 1] > 1e-12 {
                        can_reach[w] = true;
                        stack.push(w);
                    }
                }
            }
            let back: Vec<usize> = (0..nn).filter(|&r| can_reach[r]).collect();
            let mut cut_arcs: Vec<usize> = Vec::new();
            for set in [fwd, back] {
                if set.is_empty() || !seen.insert(set.clone()) {
                    continue;
                }
                for &r in &set {
                    in_s[r] = true;
                }
                if let Some(cut) = dicut_for_set(net, &lo, &set, &in_s, reversed, x, &mut cut_arcs) {
                    cuts.push(cut);
                }
                for &r in &set {
                    in_s[r] = false;
                }
            }
            if cut_arcs.is_empty() {
                break;
            }
            for &k in &cut_arcs {
                capv[k] = net.arcs[k].cap.min(dt);
            }
            if cuts.len() >= 4 * max_cuts {
                return;
            }
        }
    }
}

/// The cut-set inequality of node set `set` (marked in `in_s`), if violated;
/// the arcs with binaries entering the set are appended to `arcs_in`.
fn dicut_for_set(
    net: &FlowNetwork,
    lo: &[f64],
    set: &[usize],
    in_s: &[bool],
    reversed: bool,
    x: &[f64],
    arcs_in: &mut Vec<usize>,
) -> Option<Cut> {
    let d: f64 = set.iter().map(|&r| lo[r]).sum();
    if !(d > 1e-9 && d.is_finite()) {
        return None;
    }
    let mut rhs = d;
    let mut ycoef: Vec<(usize, f64)> = Vec::new();
    for (k, a) in net.arcs.iter().enumerate() {
        let (tl, hd) = if reversed { (a.head, a.tail) } else { (a.tail, a.head) };
        let into = hd != OUTSIDE && in_s[hd] && (tl == OUTSIDE || !in_s[tl]);
        if !into {
            continue;
        }
        match a.y {
            Some(y) => {
                ycoef.push((y, a.cap.min(d)));
                arcs_in.push(k);
            }
            None if a.cap.is_finite() => rhs -= a.cap.min(d),
            None => return None,
        }
    }
    if rhs <= 1e-9 || ycoef.is_empty() {
        return None;
    }
    ycoef.sort_unstable_by_key(|&(j, _)| j);
    let mut coefs: Vec<(usize, f64)> = Vec::with_capacity(ycoef.len());
    for &(j, c) in &ycoef {
        match coefs.last_mut() {
            Some(l) if l.0 == j => l.1 += c,
            _ => coefs.push((j, c)),
        }
    }
    // scale so that the right-hand side is one
    for c in &mut coefs {
        c.1 /= rhs;
    }
    let lhs: f64 = coefs.iter().map(|&(j, c)| c * x[j]).sum();
    let norm = coefs.iter().map(|&(_, c)| c * c).sum::<f64>().sqrt();
    let efficacy = (1.0 - lhs) / norm;
    (efficacy > 1e-4).then_some(Cut { coefs, rhs: 1.0, efficacy, split: None })
}

/// Multi-commodity network with shared (modular) arc capacities:
/// commodity node rows (as in [`FlowNetwork`]), capacity rows
/// `sum_{x in F_a} x + (non-negative terms) - sum_t c_t y_t <= b_a` with
/// general-integer `y >= 0`, and physical nodes (classes of commodity rows
/// that are tails, or heads, of the same capacitated arc).
#[derive(Debug, Clone, Default)]
pub(crate) struct MultiNetwork {
    /// Commodity node rows: model row, commodity, physical node, bounds.
    rows: Vec<(usize, usize, usize, f64, f64)>,
    ncom: usize,
    nphys: usize,
    /// Flow columns: (column, tail, head) as indices into `rows`
    /// (`OUTSIDE` if none), and their capacity row index into `caps`.
    flows: Vec<(usize, usize, usize, Option<usize>)>,
    /// Capacity rows: right-hand side and integer terms `(y, c)` with c > 0.
    caps: Vec<(f64, Vec<(usize, f64)>)>,
}

fn uf_find(p: &mut [usize], mut a: usize) -> usize {
    while p[a] != a {
        p[a] = p[p[a]];
        a = p[a];
    }
    a
}

impl MultiNetwork {
    pub fn from_model(model: &crate::Model, lb: &[f64]) -> Option<MultiNetwork> {
        let m = model.rows.len();
        let n = model.cols.len();
        let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
        let rows = row_lists(model, m);
        let flow_col = |j: usize| !is_int[j] && lb[j] == 0.0;
        let mut cand: Vec<bool> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| {
                r.len() >= 2
                    && (model.rows[i].lb.is_finite() || model.rows[i].ub.is_finite())
                    && r.iter().all(|&(j, a)| flow_col(j) && a.abs() == 1.0)
            })
            .collect();
        // remove conflicting rows (a column with two +1 or two -1 entries),
        // largest first: aggregate rows like sum_k x_ka - t_a = 0
        let mut pos: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut neg: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, r) in rows.iter().enumerate() {
            if cand[i] {
                for &(j, a) in r {
                    if a > 0.0 { pos[j].push(i) } else { neg[j].push(i) }
                }
            }
        }
        loop {
            let mut worst: Option<usize> = None;
            for j in 0..n {
                for list in [&pos[j], &neg[j]] {
                    let live: Vec<usize> = list.iter().copied().filter(|&i| cand[i]).collect();
                    if live.len() > 1 {
                        for i in live {
                            if worst.is_none_or(|w| rows[i].len() > rows[w].len()) {
                                worst = Some(i);
                            }
                        }
                    }
                }
            }
            match worst {
                Some(i) => cand[i] = false,
                None => break,
            }
        }
        let mut idx = vec![usize::MAX; m];
        let mut crow: Vec<usize> = Vec::new();
        for i in 0..m {
            if cand[i] {
                idx[i] = crow.len();
                crow.push(i);
            }
        }
        let nr = crow.len();
        if nr < 2 {
            return None;
        }
        let end = |list: &[usize]| list.iter().copied().find(|&i| cand[i]).map_or(OUTSIDE, |i| idx[i]);
        let mut col_ends: Vec<Option<(usize, usize)>> = vec![None; n];
        for j in 0..n {
            let (t, h) = (end(&neg[j]), end(&pos[j]));
            if t != OUTSIDE || h != OUTSIDE {
                col_ends[j] = Some((t, h));
            }
        }
        // capacity rows ("<=" form only)
        let mut caps: Vec<(f64, Vec<(usize, f64)>)> = Vec::new();
        let mut cap_of = vec![None; n];
        let mut phys: Vec<usize> = (0..nr).collect();
        for (i, r) in rows.iter().enumerate() {
            if cand[i] {
                continue;
            }
            for (sign, rhs) in [(1.0, model.rows[i].ub), (-1.0, -model.rows[i].lb)] {
                if !rhs.is_finite() {
                    continue;
                }
                let mut fl = Vec::new();
                let mut ys = Vec::new();
                let mut ok = true;
                for &(j, a0) in r {
                    let a = sign * a0;
                    if is_int[j] {
                        if a < 0.0 && lb[j] >= 0.0 {
                            ys.push((j, -a));
                        } else {
                            ok = false;
                        }
                    } else if a == 1.0 && col_ends[j].is_some() {
                        fl.push(j);
                    } else if !(a >= 0.0 && lb[j] >= 0.0) {
                        ok = false;
                    }
                }
                if !ok || fl.is_empty() || ys.is_empty() || fl.iter().any(|&j| cap_of[j].is_some()) {
                    continue;
                }
                // all flows of the arc share the physical tail and head
                let (t0, h0) = col_ends[fl[0]].unwrap();
                for &j in &fl[1..] {
                    let (t, h) = col_ends[j].unwrap();
                    for (p, q) in [(t0, t), (h0, h)] {
                        if p != OUTSIDE && q != OUTSIDE {
                            let (a, b) = (uf_find(&mut phys, p), uf_find(&mut phys, q));
                            phys[a] = b;
                        }
                    }
                }
                for &j in &fl {
                    cap_of[j] = Some(caps.len());
                }
                caps.push((rhs, ys));
            }
        }
        if caps.is_empty() {
            return None;
        }
        // commodities: components of commodity rows linked by flow columns
        let mut com: Vec<usize> = (0..nr).collect();
        for e in col_ends.iter().flatten() {
            if e.0 != OUTSIDE && e.1 != OUTSIDE {
                let (a, b) = (uf_find(&mut com, e.0), uf_find(&mut com, e.1));
                com[a] = b;
            }
        }
        let mut com_id = vec![usize::MAX; nr];
        let mut phys_id = vec![usize::MAX; nr];
        let (mut ncom, mut nphys) = (0, 0);
        let mut out_rows = Vec::with_capacity(nr);
        for r in 0..nr {
            let c = uf_find(&mut com, r);
            if com_id[c] == usize::MAX {
                com_id[c] = ncom;
                ncom += 1;
            }
            let p = uf_find(&mut phys, r);
            if phys_id[p] == usize::MAX {
                phys_id[p] = nphys;
                nphys += 1;
            }
            let i = crow[r];
            out_rows.push((i, com_id[c], phys_id[p], model.rows[i].lb, model.rows[i].ub));
        }
        let flows: Vec<(usize, usize, usize, Option<usize>)> =
            (0..n).filter_map(|j| col_ends[j].map(|(t, h)| (j, t, h, cap_of[j]))).collect();
        (nphys >= 2).then_some(MultiNetwork { rows: out_rows, ncom, nphys, flows, caps })
    }
}

/// Cut-set MIR inequalities for capacitated multi-commodity network design
/// (Magnanti, Mirchandani & Vachani 1995; Bienstock & Günlük 1996; Raack,
/// Koster, Orlowski & Wessäly 2011). For a set S of physical nodes, summing
/// each commodity's node rows over S gives `x_k(in(S)) >= D_k(S)`; adding
/// the commodities with `D_k(S) > 0` and using the capacity rows of the
/// arcs entering S gives the base inequality
///   `sum_{a in in(S)} sum_t c_ta y_ta >= sum_k D_k(S)^+ - sum_a b_a - fixed inflow`,
/// which is strengthened by c-MIR. Sets: all subsets when there are few
/// physical nodes, otherwise connected sets of up to three nodes and their
/// complements.
pub(crate) fn cutset_mir_cuts(
    net: &MultiNetwork,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    is_int: &[bool],
    max_cuts: usize,
) -> Vec<Cut> {
    let n = x.len();
    let np = net.nphys;
    let mut sets: Vec<Vec<bool>> = Vec::new();
    if np <= 10 {
        for mask in 1u32..(1u32 << np) - 1 {
            sets.push((0..np).map(|p| mask & (1 << p) != 0).collect());
        }
    } else {
        // Gusfield (1990) Gomory-Hu cut tree over the physical LP-capacity graph:
        // discovers minimum-capacity cuts of arbitrary subset size in (np - 1)
        // small max-flow solves.
        if np <= 120 {
            let mut edge_w: std::collections::HashMap<(usize, usize), f64> = std::collections::HashMap::new();
            let mut arc_seen = vec![false; net.caps.len()];
            for &(_, t, h, c) in &net.flows {
                let Some(aid) = c else { continue };
                if t == OUTSIDE || h == OUTSIDE || arc_seen[aid] {
                    continue;
                }
                let (u, v) = (net.rows[t].2, net.rows[h].2);
                if u == v {
                    continue;
                }
                arc_seen[aid] = true;
                let (b, ref ys) = net.caps[aid];
                let cap_lp = (b + ys.iter().map(|&(y, cy)| cy * x[y]).sum::<f64>()).max(0.0) + 1e-6;
                let key = (u.min(v), u.max(v));
                *edge_w.entry(key).or_insert(0.0) += cap_lp;
            }
            if !edge_w.is_empty() {
                let edges: Vec<(usize, usize, f64)> = edge_w.into_iter().map(|((u, v), w)| (u, v, w)).collect();
                let mut parent = vec![0usize; np];
                let mut gh_seen: std::collections::HashSet<Vec<bool>> = std::collections::HashSet::new();
                for s in 1..np {
                    let t = parent[s];
                    let mut mf = MaxFlow::new(np);
                    for &(u, v, w) in &edges {
                        mf.edge(u, v, w);
                        mf.edge(v, u, w);
                    }
                    mf.run(s, t, f64::INFINITY);
                    let mask: Vec<bool> = (0..np).map(|v| mf.level[v] >= 0).collect();
                    let cnt = mask.iter().filter(|&&b| b).count();
                    if cnt > 0 && cnt < np && gh_seen.insert(mask.clone()) {
                        let comp: Vec<bool> = mask.iter().map(|&b| !b).collect();
                        gh_seen.insert(comp.clone());
                        sets.push(mask);
                        sets.push(comp);
                    }
                    for v in (s + 1)..np {
                        if parent[v] == t && mf.level[v] >= 0 {
                            parent[v] = s;
                        }
                    }
                }
            }
        }
        // connected sets of up to SET_SIZE physical nodes and their complements
        const SET_SIZE: usize = 3;
        const MAX_SETS: usize = 600;
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); np];
        for &(_, t, h, c) in &net.flows {
            if c.is_some() && t != OUTSIDE && h != OUTSIDE {
                let (a, b) = (net.rows[t].2, net.rows[h].2);
                if a != b && !adj[a].contains(&b) {
                    adj[a].push(b);
                    adj[b].push(a);
                }
            }
        }
        let mut found: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();
        let mut frontier: Vec<Vec<usize>> = (0..np).map(|p| vec![p]).collect();
        for size in 1..=SET_SIZE {
            let mut next = Vec::new();
            for set in frontier {
                if found.len() >= MAX_SETS {
                    break;
                }
                if !found.insert(set.clone()) {
                    continue;
                }
                if size < SET_SIZE {
                    for &p in &set {
                        for &q in &adj[p] {
                            if !set.contains(&q) {
                                let mut s2 = set.clone();
                                s2.push(q);
                                s2.sort_unstable();
                                next.push(s2);
                            }
                        }
                    }
                }
            }
            frontier = next;
        }
        let mut found: Vec<Vec<usize>> = found.into_iter().collect();
        found.sort_unstable_by_key(|s| (s.len(), s.clone()));
        for set in found {
            let mask: Vec<bool> = (0..np).map(|q| set.contains(&q)).collect();
            sets.push(mask.iter().map(|&b| !b).collect());
            sets.push(mask);
        }
    }
    let (vlb, vub) = (vec![None; n], vec![None; n]);
    let mut scratch = MirScratch { extra: Vec::new(), coef: vec![0.0; n], mark: vec![false; n], list: Vec::new() };
    let mut agg = vec![0.0; n];
    let mut in_agg = vec![false; n];
    let mut touched: Vec<usize> = Vec::new();
    let mut dk = vec![0.0f64; net.ncom];
    let mut arc_in = vec![false; net.caps.len()];
    let mut cuts = Vec::new();
    // Lazy disaggregated strong-linking cuts: when an arc capacity row has
    // `b == 0` and a single binary `y`, `x_j <= min(c_y, ub[j]) * y` is valid
    // for every feasible solution; separate whenever `ub[j] < c_y` and violated.
    for &(j, _, _, c) in &net.flows {
        let Some(aid) = c else { continue };
        let (b, ref ys) = net.caps[aid];
        if b.abs() > 1e-9 || ys.len() != 1 || !ub[j].is_finite() || ub[j] <= 1e-9 {
            continue;
        }
        let (y, cy) = ys[0];
        if !is_int[y] || lb[y] != 0.0 || ub[y] != 1.0 || ub[j] >= cy - 1e-6 {
            continue;
        }
        // ub[j] * y - x_j >= 0
        let viol = x[j] - ub[j] * x[y];
        let norm = (1.0 + ub[j] * ub[j]).sqrt();
        if viol > 1e-6 && viol / norm > 1e-4 {
            let coefs = if j < y { vec![(j, -1.0), (y, ub[j])] } else { vec![(y, ub[j]), (j, -1.0)] };
            cuts.push(Cut { coefs, rhs: 0.0, efficacy: viol / norm, split: None });
        }
    }
    for set in &sets {
        for reversed in [false, true] {
            dk.fill(0.0);
            for &(_, k, p, l, u) in &net.rows {
                if set[p] {
                    dk[k] += if reversed { -u } else { l };
                }
            }
            let mut d: f64 = dk.iter().filter(|&&v| v > 1e-9).sum();
            if !(d > 1e-9 && d.is_finite()) {
                continue;
            }
            arc_in.fill(false);
            let mut ok = true;
            for &(j, t, h, c) in &net.flows {
                let (t, h) = if reversed { (h, t) } else { (t, h) };
                if h == OUTSIDE || !set[net.rows[h].2] || (t != OUTSIDE && set[net.rows[t].2]) {
                    continue;
                }
                if dk[net.rows[h].1] <= 1e-9 {
                    continue; // commodity not counted
                }
                match c {
                    Some(a) => arc_in[a] = true,
                    None if ub[j].is_finite() => d -= ub[j],
                    None => ok = false,
                }
            }
            if !ok {
                continue;
            }
            for (a, &(b, ref ys)) in net.caps.iter().enumerate() {
                if !arc_in[a] {
                    continue;
                }
                d -= b;
                for &(y, c) in ys {
                    if !in_agg[y] {
                        in_agg[y] = true;
                        touched.push(y);
                    }
                    agg[y] -= c;
                }
            }
            // the rounding can only cut off points where the base inequality
            // has slack below the largest module (heuristic filter)
            let slack: f64 = touched.iter().map(|&y| -agg[y] * x[y]).sum::<f64>() - d;
            let cmax = touched.iter().fold(0.0f64, |a, &y| a.max(-agg[y]));
            if d > 1e-9 && !touched.is_empty() && slack < cmax {
                // "<=" form: -sum c y <= -d
                if let Some(cut) = mir_from(&agg, &touched, -d, x, lb, ub, is_int, &vlb, &vub, &mut scratch) {
                    cuts.push(cut);
                }
                cuts.append(&mut scratch.extra);
            }
            for &y in &touched {
                agg[y] = 0.0;
                in_agg[y] = false;
            }
            touched.clear();
        }
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}

/// Mixed knapsack cover cuts for rows with continuous "overflow" columns,
/// `sum w_j z_j - s <= b` with binaries (complemented as needed) and
/// `s = sum sigma_k (x_k - l_k) >= 0` collecting the continuous columns with
/// negative coefficients (Marchand & Wolsey 1999). For a cover `C` with
/// excess `lambda = w(C) - b > 0`,
///   `sum_{j in C} min(w_j, lambda) (1 - z_j) + s >= lambda`
/// is valid: if an uncovered item `j in C` has `w_j >= lambda` its term
/// alone gives `lambda` (and `s >= 0`); otherwise `s >= w(C \ T) - b =
/// lambda - w(T)` for the uncovered items `T`. Other columns are relaxed by
/// their bounds; the cover is grown by decreasing LP value and the most
/// violated prefix is kept. The items outside the cover are then lifted
/// with exact single-item lifting coefficients.
#[cfg(test)]
pub(crate) fn mixed_cover_cuts(
    model: &crate::Model,
    nrows: usize,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let rows = row_lists(model, nrows);
    mixed_cover_cuts_rows(model, &rows, x, lb, ub, max_cuts)
}

fn mixed_cover_cuts_rows(
    model: &crate::Model,
    rows: &[Vec<(usize, f64)>],
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
    let mut cuts = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        for (sign, rhs) in [(1.0, model.rows[i].ub), (-1.0, -model.rows[i].lb)] {
            if !rhs.is_finite() {
                continue;
            }
            if let Some(c) = mixed_cover(row, sign, rhs, x, lb, ub, &is_int) {
                cuts.push(c);
            }
        }
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}

fn mixed_cover(row: &[(usize, f64)], sign: f64, rhs: f64, x: &[f64], lb: &[f64], ub: &[f64], is_int: &[bool]) -> Option<Cut> {
    let mut b = rhs;
    let mut items: Vec<(usize, f64, bool)> = Vec::new();
    let mut conts: Vec<(usize, f64)> = Vec::new(); // (column, sigma > 0)
    for &(j, a0) in row {
        let a = sign * a0;
        if a == 0.0 {
            continue;
        }
        if lb[j] == ub[j] {
            b -= a * lb[j];
        } else if is_int[j] && lb[j] == 0.0 && ub[j] == 1.0 {
            if a > 0.0 {
                items.push((j, a, false));
            } else {
                b -= a;
                items.push((j, -a, true));
            }
        } else if a < 0.0 && lb[j].is_finite() {
            // a x = a l + a (x - l): sigma = -a on x - l >= 0 (general
            // integers too, e.g. implied-integer overflow columns: their
            // integrality is not needed)
            b -= a * lb[j];
            conts.push((j, -a));
        } else {
            let mn = if a > 0.0 { a * lb[j] } else { a * ub[j] };
            if !mn.is_finite() {
                return None;
            }
            b -= mn;
        }
    }
    if conts.is_empty() || items.len() < 2 || !b.is_finite() {
        return None;
    }
    let z = |&(j, _, comp): &(usize, f64, bool)| if comp { 1.0 - x[j] } else { x[j] };
    let s_val: f64 = conts.iter().map(|&(j, sg)| sg * (x[j] - lb[j])).sum();
    items.sort_by(|p, q| z(q).total_cmp(&z(p)).then(q.1.total_cmp(&p.1)));
    let mut best: Option<(usize, f64, f64)> = None; // (prefix length, lambda, violation / norm)
    let mut wsum = 0.0;
    for k in 0..items.len() {
        wsum += items[k].1;
        let lambda = wsum - b;
        if lambda <= 1e-9 * (1.0 + b.abs()) {
            continue;
        }
        let lhs: f64 = items[..=k].iter().map(|it| it.1.min(lambda) * (1.0 - z(it))).sum::<f64>() + s_val;
        let norm2: f64 = items[..=k].iter().map(|it| it.1.min(lambda).powi(2)).sum::<f64>()
            + conts.iter().map(|&(_, sg)| sg * sg).sum::<f64>();
        let eff = (lambda - lhs) / norm2.sqrt();
        if best.is_none_or(|bb| eff > bb.2) {
            best = Some((k + 1, lambda, eff));
        }
        if z(&items[k]) < 1e-9 {
            break;
        }
    }
    let (len, lambda, eff) = best?;
    if eff <= 1e-4 {
        return None;
    }
    // sum_C m_j (1 - z_j) + sum sigma (x - l) >= lambda, in model columns
    let mut rhs_c = lambda;
    let mut coefs: Vec<(usize, f64)> = Vec::with_capacity(len + conts.len());
    for &(j, w, comp) in &items[..len] {
        let mj = w.min(lambda);
        if comp {
            // 1 - z = x
            coefs.push((j, mj));
        } else {
            // 1 - z = 1 - x
            coefs.push((j, -mj));
            rhs_c -= mj;
        }
    }
    for &(j, sg) in &conts {
        coefs.push((j, sg));
        rhs_c += sg * lb[j];
    }
    {
        // lift the items outside the cover: with item j at 1 the capacity
        // shrinks by a = w_j, so the cover side must rise by f(a), where
        // uncovering the h largest cover items of weight > lambda (cost
        // lambda each) frees mu_h: f(a) = min_h [(h - 1) lambda if
        // a <= mu_h - lambda, else h lambda + a - mu_h]
        let mut big: Vec<f64> = items[..len].iter().map(|it| it.1).filter(|&w| w > lambda).collect();
        big.sort_by(|p, q| q.total_cmp(p));
        let mut mu = vec![0.0];
        for w in &big {
            mu.push(mu.last().unwrap() + w);
        }
        let f = |a: f64| {
            (0..mu.len())
                .map(|h| if a <= mu[h] - lambda { (h as f64 - 1.0) * lambda } else { h as f64 * lambda + a - mu[h] })
                .fold(f64::INFINITY, f64::min)
                .max(0.0)
        };
        for &(j, w, comp) in &items[len..] {
            let g = f(w);
            if g <= 1e-12 {
                continue;
            }
            // - g z_j on the left: z = x, or z = 1 - x for complemented items
            if comp {
                coefs.push((j, g));
                rhs_c += g;
            } else {
                coefs.push((j, -g));
            }
        }
    }
    let norm = coefs.iter().map(|&(_, c)| c * c).sum::<f64>().sqrt();
    let act: f64 = coefs.iter().map(|&(j, c)| c * x[j]).sum();
    let efficacy = (rhs_c - act) / norm;
    (efficacy > 1e-4).then_some(Cut { coefs, rhs: rhs_c, efficacy, split: None })
}

/// Lifted generalized flow cover cuts (Padberg, Van Roy & Wolsey 1985;
/// Gu, Nemhauser & Savelsbergh 1999) for single-node fixed-charge rows
/// `sum_{j in N+} w_j - sum_{j in N-} w_j <= d` with `0 <= w_j <= u_j z_j`.
#[cfg(test)]
pub(crate) fn flow_cover_cuts(
    model: &crate::Model,
    nrows: usize,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let rows = row_lists(model, nrows);
    flow_cover_cuts_rows(model, &rows, &[], x, lb, ub, max_cuts)
}

struct FlowItem {
    col: usize,
    scale: f64,
    shift: f64,
    w_val: f64,
    u: f64,
    bin: Option<(usize, bool, f64)>, // (y_col, complemented, z_val)
}

fn flow_cover_cuts_rows(
    model: &crate::Model,
    rows: &[Vec<(usize, f64)>],
    imps: &[crate::mip_presolve::Implication],
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let n = x.len();
    let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
    let (mut vlb, mut vub) = variable_bounds(model, rows, x, lb, ub, &is_int);
    // Supplement 2-term variable bounds with probing-discovered binary implications
    // (`y = 0 => x <= lb` or `y = 1 => x <= lb`, and symmetrically for `ub`).
    for im in imps {
        let (y, k, b) = (im.bin, im.col, im.bound);
        if is_int[k] || !is_int[y] || lb[y] != 0.0 || ub[y] != 1.0 {
            continue;
        }
        if im.upper && ub[k].is_finite() && b < ub[k] {
            let vb = if !im.val { VBound { y, d: b, e: ub[k] - b } } else { VBound { y, d: ub[k], e: -(ub[k] - b) } };
            let val = vb.d + vb.e * x[y];
            if vub[k].is_none_or(|o| val < o.d + o.e * x[o.y]) {
                vub[k] = Some(vb);
            }
        } else if !im.upper && lb[k].is_finite() && b > lb[k] {
            let vb = if !im.val { VBound { y, d: b, e: -(b - lb[k]) } } else { VBound { y, d: lb[k], e: b - lb[k] } };
            let val = vb.d + vb.e * x[y];
            if vlb[k].is_none_or(|o| val > o.d + o.e * x[o.y]) {
                vlb[k] = Some(vb);
            }
        }
    }
    let has_bin_vbound = (0..n).any(|j| {
        vub[j].is_some_and(|v| is_int[v.y] && lb[v.y] == 0.0 && ub[v.y] == 1.0)
            || vlb[j].is_some_and(|v| is_int[v.y] && lb[v.y] == 0.0 && ub[v.y] == 1.0)
    });
    if !has_bin_vbound {
        return Vec::new();
    }
    let mut cuts = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        if row.len() < 2 || row.len() > 200 {
            continue;
        }
        if !row.iter().any(|&(j, _)| vub[j].is_some() || vlb[j].is_some()) {
            continue;
        }
        for (sign, rhs) in [(1.0, model.rows[i].ub), (-1.0, -model.rows[i].lb)] {
            if !rhs.is_finite() {
                continue;
            }
            if let Some(c) = flow_cover_row(row, sign, rhs, x, lb, ub, &is_int, &vlb, &vub) {
                cuts.push(c);
            }
        }
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}

#[allow(clippy::too_many_arguments)]
fn flow_cover_row(
    row: &[(usize, f64)],
    sign: f64,
    rhs: f64,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    is_int: &[bool],
    vlb: &[Option<VBound>],
    vub: &[Option<VBound>],
) -> Option<Cut> {
    let mut d = rhs;
    let mut nplus: Vec<FlowItem> = Vec::new();
    let mut nminus: Vec<FlowItem> = Vec::new();
    let mut has_cont_link = false;

    for &(j, a0) in row {
        let a = sign * a0;
        if a == 0.0 {
            continue;
        }
        if lb[j] == ub[j] {
            d -= a * lb[j];
            continue;
        }
        if is_int[j] && lb[j] == 0.0 && ub[j] == 1.0 {
            let u = a.abs();
            if u > 1e9 {
                return None;
            }
            let item = FlowItem { col: j, scale: u, shift: 0.0, w_val: u * x[j], u, bin: Some((j, false, x[j])) };
            if a > 0.0 {
                nplus.push(item);
            } else {
                nminus.push(item);
            }
            continue;
        }
        // Try binary VUB: x_j <= vd + ve * y with x_j >= lb[j]
        let mut linked = false;
        if lb[j].is_finite()
            && let Some(vb) = vub[j]
            && is_int[vb.y]
            && lb[vb.y] == 0.0
            && ub[vb.y] == 1.0
        {
            let cap_comp = if vb.e > 1e-9 && vb.d <= lb[j] + 1e-9 * (1.0 + lb[j].abs()) {
                Some(((vb.d + vb.e - lb[j]).min(ub[j] - lb[j]), false))
            } else if vb.e < -1e-9 && vb.d + vb.e <= lb[j] + 1e-9 * (1.0 + lb[j].abs()) {
                Some(((vb.d - lb[j]).min(ub[j] - lb[j]), true))
            } else {
                None
            };
            if let Some((u_raw, comp)) = cap_comp
                && u_raw > 1e-7
                && u_raw * a.abs() < 1e9
            {
                let u = a.abs() * u_raw;
                let s_val = (x[j] - lb[j]).max(0.0);
                let z_val = if comp { 1.0 - x[vb.y] } else { x[vb.y] };
                d -= a * lb[j];
                let item = FlowItem {
                    col: j,
                    scale: a.abs(),
                    shift: -a.abs() * lb[j],
                    w_val: a.abs() * s_val,
                    u,
                    bin: Some((vb.y, comp, z_val)),
                };
                if a > 0.0 {
                    nplus.push(item);
                } else {
                    nminus.push(item);
                }
                has_cont_link = true;
                linked = true;
            }
        }
        // Try binary VLB: x_j >= vd + ve * y with x_j <= ub[j] (s_j = ub[j] - x_j)
        if !linked
            && ub[j].is_finite()
            && let Some(vb) = vlb[j]
            && is_int[vb.y]
            && lb[vb.y] == 0.0
            && ub[vb.y] == 1.0
        {
            let cap_comp = if vb.e < -1e-9 && ub[j] - vb.d <= 1e-9 * (1.0 + ub[j].abs()) {
                Some(((-vb.e).min(ub[j] - lb[j]), false))
            } else if vb.e > 1e-9 && ub[j] - (vb.d + vb.e) <= 1e-9 * (1.0 + ub[j].abs()) {
                Some(((ub[j] - vb.d).min(ub[j] - lb[j]), true))
            } else {
                None
            };
            if let Some((u_raw, comp)) = cap_comp
                && u_raw > 1e-7
                && u_raw * a.abs() < 1e9
            {
                let u = a.abs() * u_raw;
                let s_val = (ub[j] - x[j]).max(0.0);
                let z_val = if comp { 1.0 - x[vb.y] } else { x[vb.y] };
                d -= a * ub[j];
                // a x_j = a ub_j - a s_j, so -a is the sign of s_j
                let item = FlowItem {
                    col: j,
                    scale: -a.abs(),
                    shift: a.abs() * ub[j],
                    w_val: a.abs() * s_val,
                    u,
                    bin: Some((vb.y, comp, z_val)),
                };
                if a < 0.0 {
                    nplus.push(item);
                } else {
                    nminus.push(item);
                }
                has_cont_link = true;
                linked = true;
            }
        }
        if linked {
            continue;
        }
        // Unlinked variable: relax positive side or keep as unlinked outflow in N-.
        if a > 0.0 {
            if !lb[j].is_finite() {
                return None;
            }
            d -= a * lb[j];
        } else if lb[j].is_finite() {
            d -= a * lb[j];
            let s_val = (x[j] - lb[j]).max(0.0);
            let u = if ub[j].is_finite() { (-a) * (ub[j] - lb[j]) } else { f64::INFINITY };
            nminus.push(FlowItem { col: j, scale: -a, shift: a * lb[j], w_val: (-a) * s_val, u, bin: None });
        } else if ub[j].is_finite() {
            d -= a * ub[j];
        } else {
            return None;
        }
    }

    if !has_cont_link || nplus.is_empty() || !d.is_finite() {
        return None;
    }

    // Order N+ by decreasing z_j, then decreasing w_j / u_j, then decreasing u_j.
    let mut order_p: Vec<usize> = (0..nplus.len()).collect();
    order_p.sort_by(|&i, &k| {
        let zi = nplus[i].bin.map_or(1.0, |b| b.2);
        let zk = nplus[k].bin.map_or(1.0, |b| b.2);
        zk.total_cmp(&zi)
            .then((nplus[k].w_val / nplus[k].u).total_cmp(&(nplus[i].w_val / nplus[i].u)))
            .then(nplus[k].u.total_cmp(&nplus[i].u))
    });

    // Two candidate C- sets: empty, and linked N- items with high flow utilization.
    let cminus_high: Vec<usize> =
        (0..nminus.len()).filter(|&k| nminus[k].bin.is_some_and(|b| b.2 > 0.5) && nminus[k].w_val > 0.5 * nminus[k].u).collect();
    let cminus_opts: [&[usize]; 2] = [&[], &cminus_high];

    let mut best: Option<Cut> = None;
    let mut in_cm = vec![false; nminus.len()];
    let mut in_cp = vec![false; nplus.len()];

    for (cm_idx, &cm_list) in cminus_opts.iter().enumerate() {
        if cm_idx == 1 && cm_list.is_empty() {
            continue;
        }
        in_cm.fill(false);
        let mut cm_usum = 0.0;
        for &k in cm_list {
            in_cm[k] = true;
            cm_usum += nminus[k].u;
        }
        let target = d + cm_usum;
        let mut cp_usum = 0.0;
        in_cp.fill(false);
        for (pos, &idx) in order_p.iter().enumerate() {
            in_cp[idx] = true;
            cp_usum += nplus[idx].u;
            let lambda = cp_usum - target;
            if lambda <= 1e-7 * (1.0 + target.abs()) {
                continue;
            }
            let cp_slice = &order_p[..=pos];
            // Need at least one fractional binary in C+ U C- so the cut is not
            // already implied by the base row and variable bounds.
            let has_frac_bin = cp_slice.iter().any(|&k| nplus[k].bin.is_some_and(|b| b.2 > 1e-4 && b.2 < 1.0 - 1e-4))
                || cm_list.iter().any(|&k| nminus[k].bin.is_some_and(|b| b.2 > 1e-4 && b.2 < 1.0 - 1e-4));
            if !has_frac_bin {
                continue;
            }
            // Need at least one item in C+ with u_j > lambda.
            let mut big: Vec<f64> = cp_slice.iter().map(|&k| nplus[k].u).filter(|&u| u > lambda + 1e-9).collect();
            if big.is_empty() {
                continue;
            }
            big.sort_by(|a, b| b.total_cmp(a));
            // Partial sums M_h of the h largest u_j > lambda in C+
            let mut msum = Vec::with_capacity(big.len() + 1);
            msum.push(0.0);
            for &u in &big {
                msum.push(msum.last().unwrap() + u);
            }
            // Subadditive lifting function Phi(v) = max_{0 <= h <= r} min(M_h - h*lambda, v - (h-1)*lambda)
            let phi = |v: f64| -> f64 {
                let mut best_v = 0.0f64;
                for (h, &mh) in msum.iter().enumerate().skip(1) {
                    let val = (mh - (h as f64) * lambda).min(v - ((h - 1) as f64) * lambda);
                    if val > best_v {
                        best_v = val;
                    }
                }
                best_v
            };

            // Form 1: Lifted generalized flow cover (with L+ and C- lifting)
            if let Some(c) = build_flow_cover_cut(&nplus, &nminus, cp_slice, &in_cp, cm_list, &in_cm, d, lambda, Some(&phi), x)
                && best.as_ref().is_none_or(|b| c.efficacy > b.efficacy)
            {
                best = Some(c);
            }
            // Form 2: SGFC with L- (when there are remaining linked items in N- \ C-)
            if nminus.iter().enumerate().any(|(k, it)| !in_cm[k] && it.bin.is_some())
                && let Some(c) = build_flow_cover_cut(&nplus, &nminus, cp_slice, &in_cp, cm_list, &in_cm, d, lambda, None, x)
                && best.as_ref().is_none_or(|b| c.efficacy > b.efficacy)
            {
                best = Some(c);
            }
            if nplus[idx].bin.is_some_and(|b| b.2 < 1e-9) {
                break;
            }
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn build_flow_cover_cut(
    nplus: &[FlowItem],
    nminus: &[FlowItem],
    cp: &[usize],
    in_cp: &[bool],
    cm: &[usize],
    in_cm: &[bool],
    d: f64,
    lambda: f64,
    phi: Option<&dyn Fn(f64) -> f64>,
    x: &[f64],
) -> Option<Cut> {
    // Build cut in `>=` form: sum_j coef[j] * x[j] >= rhs_ge
    // Base inequality in `<=` form: LHS <= RHS  <=>  RHS - LHS >= 0.
    let mut acc: Vec<(usize, f64)> = Vec::new();
    let cm_usum: f64 = cm.iter().map(|&k| nminus[k].u).sum();
    let mut rhs_ge = -(d + cm_usum);

    let add_lhs_w = |acc: &mut Vec<(usize, f64)>, rhs_ge: &mut f64, it: &FlowItem| {
        acc.push((it.col, -it.scale));
        *rhs_ge += it.shift;
    };
    let add_rhs_w = |acc: &mut Vec<(usize, f64)>, rhs_ge: &mut f64, it: &FlowItem| {
        acc.push((it.col, it.scale));
        *rhs_ge -= it.shift;
    };
    let add_lhs_one_minus_z = |acc: &mut Vec<(usize, f64)>, rhs_ge: &mut f64, y: usize, comp: bool, coef: f64| {
        if comp {
            acc.push((y, -coef));
        } else {
            acc.push((y, coef));
            *rhs_ge += coef;
        }
    };
    let add_rhs_z = |acc: &mut Vec<(usize, f64)>, rhs_ge: &mut f64, y: usize, comp: bool, coef: f64| {
        if comp {
            acc.push((y, -coef));
            *rhs_ge -= coef;
        } else {
            acc.push((y, coef));
        }
    };

    // C+ terms: w_j + (u_j - lambda)^+ (1 - z_j) on LHS
    for &k in cp {
        let it = &nplus[k];
        add_lhs_w(&mut acc, &mut rhs_ge, it);
        let coeff = (it.u - lambda).max(0.0);
        if coeff > 1e-12
            && let Some((y, comp, _)) = it.bin
        {
            add_lhs_one_minus_z(&mut acc, &mut rhs_ge, y, comp, coeff);
        }
    }

    if let Some(phi) = phi {
        // Form 1: L+ lifting (w_j - Phi(u_j) z_j on LHS) + C- lifting ((u_j - Phi(u_j))(1 - z_j) on LHS)
        for (k, it) in nplus.iter().enumerate() {
            if in_cp[k] {
                continue;
            }
            let Some((y, comp, z_val)) = it.bin else { continue };
            let p = phi(it.u);
            if it.w_val - p * z_val > 1e-7 {
                add_lhs_w(&mut acc, &mut rhs_ge, it);
                if p > 1e-12 {
                    add_rhs_z(&mut acc, &mut rhs_ge, y, comp, p);
                }
            }
        }
        for &k in cm {
            let it = &nminus[k];
            let Some((y, comp, _)) = it.bin else { continue };
            let gamma = (it.u - phi(it.u)).max(0.0);
            if gamma > 1e-12 {
                add_lhs_one_minus_z(&mut acc, &mut rhs_ge, y, comp, gamma);
            }
        }
        // Remaining N- \ C- stay as +w_j on RHS
        for (k, it) in nminus.iter().enumerate() {
            if !in_cm[k] {
                add_rhs_w(&mut acc, &mut rhs_ge, it);
            }
        }
    } else {
        // Form 2: SGFC with L- (for j in N- \ C- linked, pick min(lambda * z_j, w_j) on RHS)
        for (k, it) in nminus.iter().enumerate() {
            if in_cm[k] {
                continue;
            }
            if let Some((y, comp, z_val)) = it.bin
                && lambda * z_val < it.w_val - 1e-7
            {
                add_rhs_z(&mut acc, &mut rhs_ge, y, comp, lambda);
            } else {
                add_rhs_w(&mut acc, &mut rhs_ge, it);
            }
        }
    }

    // Merge duplicate column indices
    acc.sort_unstable_by_key(|&(j, _)| j);
    let mut coefs: Vec<(usize, f64)> = Vec::with_capacity(acc.len());
    for (j, c) in acc {
        if let Some(last) = coefs.last_mut()
            && last.0 == j
        {
            last.1 += c;
        } else {
            coefs.push((j, c));
        }
    }
    let cmax = coefs.iter().fold(0.0f64, |m, &(_, c)| m.max(c.abs()));
    if !(cmax > 1e-12 && cmax.is_finite() && rhs_ge.is_finite()) {
        return None;
    }
    coefs.retain(|&(_, c)| c.abs() > 1e-12 * cmax);
    if coefs.is_empty() {
        return None;
    }
    let norm = coefs.iter().map(|&(_, c)| c * c).sum::<f64>().sqrt();
    let act: f64 = coefs.iter().map(|&(j, c)| c * x[j]).sum();
    let viol = rhs_ge - act;
    let efficacy = viol / norm;
    (viol > 1e-5 * (1.0 + rhs_ge.abs()) && efficacy > 1e-2).then_some(Cut { coefs, rhs: rhs_ge, efficacy, split: None })
}

/// Structures built once at the root and reused by every separation round.
pub(crate) struct SepData {
    pub cliques: CliqueTable,
    /// Deduplicated binary literal conflicts `(p, q)` discovered by probing,
    /// where `2j` is `x_j = 1` and `2j + 1` is `x_j = 0`.
    pub probing_conflicts: Vec<(usize, usize)>,
    /// Cached row-wise view of the original `m0` model rows so `separate_global`
    /// avoids transposing and heap-allocating `m0` row Vecs on every call.
    base_rows: Vec<Vec<(usize, f64)>>,
    implications: Vec<crate::mip_presolve::Implication>,
    flow: Option<FlowNetwork>,
    multi: Option<MultiNetwork>,
    round: usize,
}

impl SepData {
    pub fn new(model: &crate::Model, lb: &[f64], ub: &[f64], solve_deadline: Option<std::time::Instant>) -> SepData {
        let base_rows = row_lists(model, model.rows.len());
        let flow = FlowNetwork::from_model(model, lb, ub);
        let multi = MultiNetwork::from_model(model, lb);
        // Probing within a work budget, capped to at most 5s and 10% of any
        // remaining solve time limit so tight time limits are never overrun.
        let now = std::time::Instant::now();
        let cap = std::time::Duration::from_secs(5);
        let budget = solve_deadline.map_or(cap, |d| d.saturating_duration_since(now).mul_f64(0.10).min(cap));
        let deadline = now + budget;
        let (conflicts, implications) = crate::mip_presolve::probing_info(model, deadline);
        let mut probing_conflicts: Vec<(usize, usize)> =
            conflicts.iter().filter(|&&(p, q)| p / 2 != q / 2).map(|&(p, q)| (p.min(q), p.max(q))).collect();
        probing_conflicts.sort_unstable();
        probing_conflicts.dedup();
        let cliques = CliqueTable::with_conflicts(model, lb, ub, conflicts);
        SepData { cliques, probing_conflicts, base_rows, implications, flow, multi, round: 0 }
    }
}

/// Implied bound cuts: probing found that `z = v` implies `x <= b` (or
/// `x >= b`) for binary `z`; with the global bounds `[L, U]` of `x`,
///
/// - `z = 0 => x <= b`:  `x <= b + (U - b) z`
/// - `z = 1 => x <= b`:  `x <= U - (U - b) z`
/// - `z = 0 => x >= b`:  `x >= b - (b - L) z`
/// - `z = 1 => x >= b`:  `x >= L + (b - L) z`
///
/// (exact at both values of `z`). These link continuous columns to the
/// binaries that switch them on, as in fixed-charge and facility models.
fn implied_bound_cuts(imps: &[crate::mip_presolve::Implication], x: &[f64], lb: &[f64], ub: &[f64], max_cuts: usize) -> Vec<Cut> {
    let mut cuts = Vec::new();
    for im in imps {
        let (z, k, b) = (im.bin, im.col, im.bound);
        // the cut in ">=" form: a_x x + a_z z >= rhs
        let (ax, az, rhs) = match (im.upper, im.val) {
            (true, false) if ub[k].is_finite() && b < ub[k] => (-1.0, ub[k] - b, -b),
            (true, true) if ub[k].is_finite() && b < ub[k] => (-1.0, -(ub[k] - b), -ub[k]),
            (false, false) if lb[k].is_finite() && b > lb[k] => (1.0, b - lb[k], b),
            (false, true) if lb[k].is_finite() && b > lb[k] => (1.0, -(b - lb[k]), lb[k]),
            _ => continue,
        };
        let viol = rhs - (ax * x[k] + az * x[z]);
        let norm = (ax * ax + az * az).sqrt();
        if viol > 1e-6 * (1.0 + rhs.abs()) && viol / norm > 1e-4 {
            cuts.push(Cut {
                coefs: vec![(k.min(z), if k < z { ax } else { az }), (k.max(z), if k < z { az } else { ax })],
                rhs,
                efficacy: viol / norm,
                split: None,
            });
        }
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}

/// Implied bound cuts of a model with the binary each one splits on (for
/// certificates: each is valid on both sides of `z <= 0 | z >= 1`).
#[cfg(feature = "exact")]
pub(crate) fn implied_bound_cuts_with_split(
    model: &crate::Model,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<(Cut, usize)> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let (_, imps) = crate::mip_presolve::probing_info(model, deadline);
    let mut out = Vec::new();
    for im in &imps {
        for c in implied_bound_cuts(std::slice::from_ref(im), x, lb, ub, 1) {
            out.push((c, im.bin));
        }
    }
    out.sort_by(|a, b| b.0.efficacy.total_cmp(&a.0.efficacy));
    out.truncate(max_cuts);
    out
}

/// Whether a cut family is enabled: all are, unless the environment variable
/// `FEASIBLE_CUTS` lists the enabled ones (`gmi,tmir,mir,cover,mixedcover,flowcover,clique,oddhole,implbd,zerohalf,dicut,cutset`;
/// for experiments).
fn family_enabled(name: &str) -> bool {
    static SET: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    SET.get_or_init(|| std::env::var("FEASIBLE_CUTS").ok()).as_deref().is_none_or(|s| s.split(',').any(|f| f == name))
}

/// One round of separation of all cut families at an LP optimum. `data`,
/// `lb`, `ub` are internal (scaled), `work` the model with the current cuts
/// (of which the first `m0` rows are original), `lbm`/`ubm` the bounds in
/// model space.
#[allow(clippy::too_many_arguments)]
pub(crate) fn separate(
    data: &LpData,
    params: &LpParams,
    lb: &[f64],
    ub: &[f64],
    basis: &[St],
    is_int: &[bool],
    x: &[f64],
    work: &crate::Model,
    m0: usize,
    lbm: &[f64],
    ubm: &[f64],
    sep: &mut SepData,
) -> Vec<Cut> {
    let round = sep.round;
    sep.round += 1;
    let mut new = Vec::new();
    if family_enabled("gmi") {
        new.extend(gomory_cuts(data, params, lb, ub, basis, is_int, x, 100));
    }
    new.extend(separate_global(sep, round, is_int, x, work, m0, lbm, ubm));
    new
}

/// One round of separation reusing an already-factored simplex `Engine`
/// (avoids a second LU factorization for GMI/tableau cuts in `root_cuts`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn separate_with_engine(
    eng: &mut Engine<'_, LuFactor>,
    data: &LpData,
    lb: &[f64],
    ub: &[f64],
    is_int: &[bool],
    x: &[f64],
    work: &crate::Model,
    m0: usize,
    lbm: &[f64],
    ubm: &[f64],
    sep: &mut SepData,
) -> Vec<Cut> {
    let round = sep.round;
    sep.round += 1;
    let mut new = Vec::new();
    if family_enabled("gmi") {
        let m = data.m;
        let mut all_lb = data.lb.clone();
        let mut all_ub = data.ub.clone();
        all_lb[m..].copy_from_slice(lb);
        all_ub[m..].copy_from_slice(ub);
        new.extend(gmi_from_engine(eng, data, &all_lb, &all_ub, is_int, x, 100));
        if family_enabled("tmir") && std::env::var("FEASIBLE_TABLEAU_MIR").is_ok_and(|v| v != "0") {
            new.extend(tmir_from_engine(eng, data, &all_lb, &all_ub, is_int, x, 100));
        }
    }
    new.extend(separate_global(sep, round, is_int, x, work, m0, lbm, ubm));
    new
}

/// The families that depend only on the rows and on `lbm`/`ubm` (not on a
/// simplex tableau): with global bounds their cuts are globally valid, so
/// they can be separated at tree nodes and shared between subtrees.
#[allow(clippy::too_many_arguments)]
pub(crate) fn separate_global(
    sep: &SepData,
    round: usize,
    is_int: &[bool],
    x: &[f64],
    work: &crate::Model,
    m0: usize,
    lbm: &[f64],
    ubm: &[f64],
) -> Vec<Cut> {
    let mut new = Vec::new();
    let cap = 100;
    let prof = std::env::var_os("FEASIBLE_SEP_PROF").is_some();
    let mut run = |name: &str, f: &mut dyn FnMut() -> Vec<Cut>| {
        if family_enabled(name) {
            let t = std::time::Instant::now();
            let c = f();
            if prof {
                eprintln!("sep {name}: {} cuts {:.2?}", c.len(), t.elapsed());
            }
            new.extend(c);
        }
    };
    let use_cached = work.rows.len() == sep.base_rows.len();
    let owned_rows;
    let all_rows: &[Vec<(usize, f64)>] = if use_cached {
        &sep.base_rows
    } else {
        owned_rows = row_lists(work, work.rows.len());
        &owned_rows
    };
    let orig_rows: &[Vec<(usize, f64)>] = if sep.base_rows.len() == m0 { &sep.base_rows } else { &all_rows[..m0] };
    run("mir", &mut || mir_cuts_rows(work, all_rows, x, lbm, ubm, cap));
    run("cover", &mut || knapsack_cover_cuts_rows(work, orig_rows, x, lbm, ubm, cap));
    run("mixedcover", &mut || mixed_cover_cuts_rows(work, orig_rows, x, lbm, ubm, cap));
    run("flowcover", &mut || flow_cover_cuts_rows(work, orig_rows, &sep.implications, x, lbm, ubm, cap.min(20)));
    run("clique", &mut || clique_cuts(&sep.cliques, x, cap));
    run("oddhole", &mut || odd_hole_cuts(&sep.cliques, x, cap));
    run("implbd", &mut || implied_bound_cuts(&sep.implications, x, lbm, ubm, cap));
    if let Some(net) = &sep.flow {
        run("dicut", &mut || dicut_cuts(net, x, round, cap));
    }
    if let Some(net) = &sep.multi {
        run("cutset", &mut || cutset_mir_cuts(net, x, lbm, ubm, is_int, cap));
    }
    run("zerohalf", &mut || zerohalf_cuts_rows(work, orig_rows, x, lbm, ubm, cap));
    new
}

/// Cut selection for one round: drops overly dense or negligible cuts, scores
/// the rest by efficacy combined with objective parallelism, integer support,
/// and directed cutoff alignment (Wesselmann & Stuhl 2012; Turner et al. 2023),
/// filters near-parallel cuts at `max_cos`, and caps total added non-zeros so
/// node LPs stay fast.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select(
    cuts: Vec<Cut>,
    n: usize,
    nnz: usize,
    max_cuts: usize,
    obj: &[f64],
    is_int: &[bool],
    inc_dir: Option<&[f64]>,
    max_cos: f64,
) -> Vec<Cut> {
    let dense_limit = std::env::var("FEASIBLE_CUT_DENSITY")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .map_or(n / 10, |f| (f * n as f64) as usize)
        .max(500);
    let obj_norm = crate::simd::norm_sq(obj).sqrt();
    let dir_norm = inc_dir.map_or(0.0, |d| crate::simd::norm_sq(d).sqrt());
    // numerical safety: a cut whose coefficients are all negligible is
    // round-off (after row scaling it would read as a real constraint), and
    // every cut is relaxed by a hair so that round-off in its derivation
    // cannot cut off a feasible point.
    let mut scored: Vec<(f64, Cut)> = cuts
        .into_iter()
        .filter(|c| c.coefs.len() <= dense_limit && c.coefs.iter().any(|&(_, a)| a.abs() >= 1e-6))
        .map(|mut c| {
            c.rhs -= 1e-9 * c.rhs.abs().max(1.0);
            let mut norm_sq = 0.0;
            let mut obj_dot = 0.0;
            let mut dir_dot = 0.0;
            let mut n_int = 0usize;
            for &(j, a) in &c.coefs {
                norm_sq += a * a;
                if obj_norm > 0.0 {
                    obj_dot += a * obj[j];
                }
                if let Some(d) = inc_dir
                    && dir_norm > 0.0
                {
                    dir_dot += a * d[j];
                }
                if is_int[j] {
                    n_int += 1;
                }
            }
            let norm = norm_sq.sqrt().max(1e-12);
            let obp = if obj_norm > 0.0 { (obj_dot / (norm * obj_norm)).abs() } else { 0.0 };
            let dcd = if dir_norm > 0.0 { (dir_dot / (norm * dir_norm)).max(0.0) } else { 0.0 };
            let isp = n_int as f64 / c.coefs.len().max(1) as f64;
            let sparsity = 1.0 - 0.1 * c.coefs.len() as f64 / dense_limit as f64;
            let sc = c.efficacy * (1.0 + 0.1 * obp + 0.1 * isp + 0.5 * dcd) * sparsity;
            (sc, c)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let cuts: Vec<Cut> = scored.into_iter().map(|(_, c)| c).collect();
    let cuts = filter_parallel(cuts, n, max_cos);
    let mut budget = (3 * nnz).max(1000);
    let mut out = Vec::new();
    for c in cuts {
        if out.len() >= max_cuts {
            break;
        }
        if c.coefs.len() > budget {
            continue;
        }
        budget -= c.coefs.len();
        out.push(c);
    }
    out
}

/// Remove cuts that are nearly parallel to a better one (cuts sorted by
/// decreasing score).
pub(crate) fn filter_parallel(cuts: Vec<Cut>, n: usize, max_cos: f64) -> Vec<Cut> {
    let mut kept: Vec<(Cut, f64)> = Vec::new();
    let mut dense = vec![0.0; n];
    'outer: for c in cuts {
        let nc = c.coefs.iter().map(|&(_, v)| v * v).sum::<f64>().sqrt();
        for &(j, v) in &c.coefs {
            dense[j] = v;
        }
        for (k, nk) in &kept {
            let dot: f64 = k.coefs.iter().map(|&(j, v)| v * dense[j]).sum();
            if dot / (nc * nk) > max_cos {
                for &(j, _) in &c.coefs {
                    dense[j] = 0.0;
                }
                continue 'outer;
            }
        }
        for &(j, _) in &c.coefs {
            dense[j] = 0.0;
        }
        kept.push((c, nc));
    }
    kept.into_iter().map(|(c, _)| c).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{LinExpr, Model, Options, Outcome, Sense, Var};

    pub(crate) struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        pub fn unif(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
        pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.unif()
        }
        pub fn int(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % (hi - lo + 1) as u64) as i64
        }
        pub fn chance(&mut self, p: f64) -> bool {
            self.unif() < p
        }
    }

    /// Small MIPs with knapsack (0), fixed-charge (1), parity (3), network
    /// (4), multi-commodity network loading (5), soft-capacity assignment (6)
    /// and set-partitioning (other) structure.
    pub(crate) fn structured_mip(rng: &mut Rng, kind: usize) -> Model {
        let mut m = Model::new(if rng.chance(0.5) { Sense::Minimize } else { Sense::Maximize });
        match kind {
            0 => {
                // knapsacks over binaries (some complemented), with a general
                // integer and a continuous column
                let nb = rng.int(3, 8) as usize;
                let mut v: Vec<Var> = (0..nb).map(|_| m.add_bin_var(rng.int(-9, 9) as f64)).collect();
                if rng.chance(0.5) {
                    v.push(m.add_int_var((0.0, rng.int(1, 3) as f64), rng.int(-5, 5) as f64));
                }
                if rng.chance(0.5) {
                    v.push(m.add_var((0.0, rng.int(1, 4) as f64), rng.int(-5, 5) as f64));
                }
                for _ in 0..rng.int(1, 3) {
                    let mut e = LinExpr::new();
                    let mut tot = 0.0;
                    for &x in &v {
                        if rng.chance(0.8) {
                            let a = if rng.chance(0.2) { -rng.int(1, 9) } else { rng.int(1, 19) } as f64;
                            let a = if rng.chance(0.3) { a + 0.5 } else { a };
                            e.add_term(x, a);
                            tot += a.abs();
                        }
                    }
                    let b = (tot * rng.unif() * 0.7).round();
                    if rng.chance(0.8) {
                        m.add_constr(e, ..=b);
                    } else {
                        m.add_constr(-1.0 * e, -b..);
                    }
                }
            }
            1 => {
                // fixed-charge flows: x_k <= u_k y_k, demand sum x_k >= D
                let k = rng.int(2, 6) as usize;
                let mut xs = Vec::new();
                let mut tot = 0.0;
                for _ in 0..k {
                    let u = rng.int(1, 9) as f64;
                    let x = m.add_var(0.0.., rng.int(-3, 6) as f64);
                    let y = m.add_bin_var(rng.int(0, 15) as f64);
                    if rng.chance(0.5) {
                        m.add_constr(x - u * y, ..=0.0);
                    } else {
                        m.add_constr(u * y - x, 0.0..);
                    }
                    xs.push(x);
                    tot += u;
                }
                let mut e = LinExpr::new();
                for &x in &xs {
                    e.add_term(x, 1.0);
                }
                let d = (tot * rng.range(0.2, 0.8)).round() + 0.5 * rng.int(0, 1) as f64;
                if rng.chance(0.5) {
                    m.add_constr(e, d..);
                } else {
                    m.add_constr(e, d..=d);
                }
                if k >= 3 && rng.chance(0.5) {
                    let mut e2 = LinExpr::new();
                    e2.add_term(xs[0], 1.0);
                    e2.add_term(xs[1], 1.0);
                    m.add_constr(e2, ..=rng.int(1, 8) as f64);
                }
            }
            6 => {
                // assignment with soft bin capacities (GAP-like):
                // sum_b x_ib = 1, sum_i a_i x_ib - s_b <= cap_b, min sum s
                let nitems = rng.int(3, 4) as usize;
                let nbins = 2;
                let x: Vec<Vec<Var>> =
                    (0..nitems).map(|_| (0..nbins).map(|_| m.add_bin_var(rng.int(0, 2) as f64)).collect()).collect();
                for it in &x {
                    let mut e = LinExpr::new();
                    for &v in it {
                        e.add_term(v, 1.0);
                    }
                    m.add_constr(e, 1.0..=1.0);
                }
                for bin in 0..nbins {
                    for _ in 0..rng.int(1, 2) {
                        let s = m.add_var(
                            (rng.int(0, 1) as f64, if rng.chance(0.3) { 20.0 } else { f64::INFINITY }),
                            rng.int(1, 3) as f64,
                        );
                        let mut e = LinExpr::new();
                        for it in &x {
                            let a = rng.int(1, 9) as f64 + if rng.chance(0.3) { 0.3 } else { 0.0 };
                            e.add_term(it[bin], a);
                        }
                        e.add_term(s, -rng.int(1, 2) as f64);
                        m.add_constr(e, ..=rng.int(2, 12) as f64 + 0.5);
                    }
                }
                m.set_sense(Sense::Minimize);
            }
            5 => {
                // multi-commodity network loading: per-commodity node rows,
                // shared capacity rows sum_k x_ka <= b + sum_t c_t y_ta with
                // general-integer modules, optional aggregate rows
                let nodes = 3;
                let ncom = rng.int(1, 3) as usize;
                let narcs = rng.int(2, 4) as usize;
                let arcs: Vec<(usize, usize)> = (0..narcs)
                    .map(|_| {
                        let t = rng.int(0, 2) as usize;
                        (t, (t + rng.int(1, 2) as usize) % nodes)
                    })
                    .collect();
                let mut rows: Vec<Vec<LinExpr>> = (0..ncom).map(|_| (0..nodes).map(|_| LinExpr::new()).collect()).collect();
                let mut flows: Vec<Vec<Var>> = vec![Vec::new(); narcs];
                for (a, &(t, h)) in arcs.iter().enumerate() {
                    for k in 0..ncom {
                        let x = m.add_var(0.0.., rng.int(0, 2) as f64);
                        rows[k][h].add_term(x, 1.0);
                        rows[k][t].add_term(x, -1.0);
                        flows[a].push(x);
                    }
                }
                let mut nint = 0;
                for a in 0..narcs {
                    if rng.chance(0.15) {
                        for &x in &flows[a] {
                            m.set_bounds(x, (0.0, rng.int(1, 5) as f64));
                        }
                        continue;
                    }
                    let mut e = LinExpr::new();
                    for &x in &flows[a] {
                        e.add_term(x, 1.0);
                    }
                    if rng.chance(0.3) {
                        let t = m.add_var(0.0.., 0.0);
                        let mut agg = e.clone();
                        agg.add_term(t, -1.0);
                        m.add_constr(agg, 0.0..=0.0);
                    }
                    for _ in 0..rng.int(1, 2) {
                        if nint >= 5 {
                            break;
                        }
                        nint += 1;
                        let c = rng.int(1, 7) as f64 + if rng.chance(0.2) { 0.5 } else { 0.0 };
                        let y = m.add_int_var((0.0, rng.int(1, 2) as f64), rng.int(1, 9) as f64);
                        e.add_term(y, -c);
                    }
                    let b = if rng.chance(0.2) { 1.0 } else { 0.0 };
                    if rng.chance(0.5) {
                        m.add_constr(e, ..=b);
                    } else {
                        m.add_constr(-1.0 * e, -b..);
                    }
                }
                for k in 0..ncom {
                    let (src, dst) = (rng.int(0, 2) as usize, rng.int(0, 2) as usize);
                    let q = rng.int(1, 6) as f64;
                    for (v, e) in std::mem::take(&mut rows[k]).into_iter().enumerate() {
                        let d = if src == dst {
                            0.0
                        } else if v == dst {
                            q
                        } else if v == src {
                            -q
                        } else {
                            0.0
                        };
                        match rng.int(0, 3) {
                            0 if d > 0.0 => m.add_constr(e, d..),
                            1 if d < 0.0 => m.add_constr(e, ..=d),
                            _ => m.add_constr(e, d..=d),
                        };
                    }
                }
                m.set_sense(Sense::Minimize);
            }
            4 => {
                // fixed-charge network: node rows in - out in [l, u], arcs
                // with x <= u y, fixed-capacity arcs, arcs from/to outside
                let nodes = rng.int(2, 4) as usize;
                let mut rows: Vec<LinExpr> = (0..nodes).map(|_| LinExpr::new()).collect();
                let mut nbin = 0;
                for a in 0..rng.int(nodes as i64, 8) as usize {
                    let tail = if a == 0 || rng.chance(0.15) { None } else { Some(rng.int(0, nodes as i64 - 1) as usize) };
                    let mut head = if rng.chance(0.15) { None } else { Some(rng.int(0, nodes as i64 - 1) as usize) };
                    if head == tail || (head.is_none() && tail.is_none()) {
                        head = Some((tail.unwrap_or(0) + 1) % nodes);
                    }
                    let u = rng.int(1, 9) as f64 + if rng.chance(0.2) { 0.5 } else { 0.0 };
                    let x = if nbin < 7 && rng.chance(0.8) {
                        nbin += 1;
                        let x = m.add_var((0.0, rng.int(3, 12) as f64), rng.int(0, 3) as f64);
                        let y = m.add_bin_var(rng.int(1, 9) as f64);
                        if rng.chance(0.5) {
                            m.add_constr(x - u * y, ..=0.0);
                        } else {
                            m.add_constr(u * y - x, 0.0..);
                        }
                        x
                    } else {
                        m.add_var((0.0, u), rng.int(0, 3) as f64)
                    };
                    if let Some(h) = head {
                        rows[h].add_term(x, 1.0);
                    }
                    if let Some(t) = tail {
                        rows[t].add_term(x, -1.0);
                    }
                }
                for e in rows {
                    let d = rng.int(-6, 6) as f64;
                    match rng.int(0, 2) {
                        0 => m.add_constr(e, d..=d),
                        1 => m.add_constr(e, d..),
                        _ => m.add_constr(e, ..=d),
                    };
                }
                m.set_sense(Sense::Minimize);
            }
            3 => {
                // parity rows sum_S x - 2 z = b (lights-out like) and odd-cycle
                // packing rows x_i + x_j <= 1
                let nb = rng.int(4, 8) as usize;
                let v: Vec<Var> = (0..nb).map(|_| m.add_bin_var(rng.int(-5, 9) as f64)).collect();
                for _ in 0..rng.int(2, 4) {
                    let mut e = LinExpr::new();
                    let mut cnt = 0;
                    for &x in &v {
                        if rng.chance(0.5) {
                            e.add_term(x, if rng.chance(0.2) { 3.0 } else { 1.0 });
                            cnt += 1;
                        }
                    }
                    let z = m.add_int_var((0.0, (cnt / 2 + 1) as f64), 0.0);
                    e.add_term(z, -2.0);
                    let b = rng.int(0, 1) as f64;
                    if rng.chance(0.7) {
                        m.add_constr(e, b..=b);
                    } else {
                        m.add_constr(e, ..=b);
                    }
                }
                for k in 0..nb.min(5) {
                    if rng.chance(0.5) {
                        m.add_constr(v[k] + v[(k + 1) % nb.min(5)], ..=1.0);
                    }
                }
            }
            _ => {
                // set partitioning / packing / covering
                let nb = rng.int(4, 9) as usize;
                let v: Vec<Var> = (0..nb).map(|_| m.add_bin_var(rng.int(-9, 9) as f64)).collect();
                for _ in 0..rng.int(2, 5) {
                    let mut e = LinExpr::new();
                    let mut cnt = 0;
                    for &x in &v {
                        if rng.chance(0.4) {
                            e.add_term(x, 1.0);
                            cnt += 1;
                        }
                    }
                    if cnt == 0 {
                        continue;
                    }
                    match rng.int(0, 2) {
                        0 => m.add_constr(e, 1.0..=1.0),
                        1 => m.add_constr(e, ..=1.0),
                        _ => m.add_constr(e, 1.0..),
                    };
                }
            }
        }
        m
    }

    /// Check that `cut` holds for every feasible point of `model` (integer
    /// columns enumerated, continuous ones optimized by LP).
    pub(crate) fn assert_valid(model: &Model, cut: &Cut, what: &str) {
        let n = model.num_vars();
        let ints: Vec<usize> = (0..n).filter(|&j| model.cols[j].integer).collect();
        let cont = ints.len() < n;
        let mut x: Vec<f64> = ints.iter().map(|&j| model.cols[j].lb).collect();
        loop {
            let lhs = if cont {
                let mut fixed = model.clone();
                let mut e = LinExpr::new();
                for &(j, c) in &cut.coefs {
                    e.add_term(Var(j), c);
                }
                fixed.set_objective(e);
                fixed.set_sense(Sense::Minimize);
                for (k, &j) in ints.iter().enumerate() {
                    fixed.set_bounds(Var(j), (x[k], x[k]));
                    fixed.cols[j].integer = false;
                }
                let opts = Options { presolve: false, ..Options::default() };
                match fixed.solve(&opts).unwrap() {
                    Outcome::Optimal(s) => Some(s.objective()),
                    Outcome::Infeasible => None,
                    o => panic!("{what}: unexpected {o:?}"),
                }
            } else {
                let mut xf = vec![0.0; n];
                for (k, &j) in ints.iter().enumerate() {
                    xf[j] = x[k];
                }
                let act = model.eval_activities(&xf);
                let feas = model.rows.iter().zip(&act).all(|(r, &a)| a >= r.lb - 1e-9 && a <= r.ub + 1e-9);
                feas.then(|| cut.coefs.iter().map(|&(j, c)| c * xf[j]).sum())
            };
            if let Some(l) = lhs {
                assert!(l >= cut.rhs - 1e-6 * (1.0 + cut.rhs.abs()), "{what}: invalid cut {cut:?} at {x:?}: lhs {l}");
            }
            let mut k = 0;
            loop {
                if k == ints.len() {
                    return;
                }
                if x[k] < model.cols[ints[k]].ub {
                    x[k] += 1.0;
                    break;
                }
                x[k] = model.cols[ints[k]].lb;
                k += 1;
            }
        }
    }

    /// Optimum and an optimal point by enumerating the integer columns (LP
    /// over the continuous ones).
    pub(crate) fn brute_force(model: &Model) -> Option<(f64, Vec<f64>)> {
        let n = model.num_vars();
        let ints: Vec<usize> = (0..n).filter(|&j| model.cols[j].integer).collect();
        let max = model.sense == Sense::Maximize;
        let mut x: Vec<f64> = ints.iter().map(|&j| model.cols[j].lb).collect();
        let mut best: Option<(f64, Vec<f64>)> = None;
        loop {
            let mut fixed = model.clone();
            for (k, &j) in ints.iter().enumerate() {
                fixed.set_bounds(Var(j), (x[k], x[k]));
                fixed.cols[j].integer = false;
            }
            let opts = Options { presolve: false, ..Options::default() };
            if let Outcome::Optimal(s) = fixed.solve(&opts).unwrap() {
                let z = s.objective();
                if best.as_ref().is_none_or(|(b, _)| if max { z > *b } else { z < *b }) {
                    best = Some((z, s.x.clone()));
                }
            }
            let mut k = 0;
            loop {
                if k == ints.len() {
                    return best;
                }
                if x[k] < model.cols[ints[k]].ub {
                    x[k] += 1.0;
                    break;
                }
                x[k] = model.cols[ints[k]].lb;
                k += 1;
            }
        }
    }

    /// Fractional points to separate: LP optima for random objectives.
    fn lp_points(model: &Model, rng: &mut Rng) -> Vec<Vec<f64>> {
        let mut pts = Vec::new();
        for _ in 0..3 {
            let mut lp = model.clone();
            for c in &mut lp.cols {
                c.obj = rng.int(-9, 9) as f64;
                c.integer = false;
            }
            let opts = Options { presolve: false, ..Options::default() };
            if let Outcome::Optimal(s) = lp.solve(&opts).unwrap() {
                pts.push(s.x);
            }
        }
        pts
    }

    #[test]
    fn separated_cuts_are_valid() {
        let mut rng = Rng(0x9e3779b97f4a7c15);
        let mut counts = [0usize; 8];
        for trial in 0..2100 {
            let model = structured_mip(&mut rng, trial % 7);
            let lb: Vec<f64> = model.cols.iter().map(|c| c.lb).collect();
            let ub: Vec<f64> = model.cols.iter().map(|c| c.ub).collect();
            let ct = CliqueTable::from_model(&model, &lb, &ub);
            let net = FlowNetwork::from_model(&model, &lb, &ub);
            let multi = MultiNetwork::from_model(&model, &lb);
            let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
            for x in lp_points(&model, &mut rng) {
                for cut in knapsack_cover_cuts(&model, model.num_constrs(), &x, &lb, &ub, 50) {
                    assert!(cut.coefs.iter().map(|&(j, c)| c * x[j]).sum::<f64>() < cut.rhs);
                    assert_valid(&model, &cut, &format!("cover trial {trial}"));
                    counts[0] += 1;
                }
                for cut in mir_cuts(&model, &x, &lb, &ub, 50) {
                    assert_valid(&model, &cut, &format!("mir trial {trial}"));
                    counts[1] += 1;
                }
                for cut in clique_cuts(&ct, &x, 50) {
                    assert_valid(&model, &cut, &format!("clique trial {trial}"));
                    counts[2] += 1;
                }
                for cut in zerohalf_cuts(&model, model.num_constrs(), &x, &lb, &ub, 50) {
                    assert_valid(&model, &cut, &format!("zerohalf trial {trial}"));
                    counts[3] += 1;
                }
                for cut in mixed_cover_cuts(&model, model.num_constrs(), &x, &lb, &ub, 50) {
                    assert_valid(&model, &cut, &format!("mixed cover trial {trial}"));
                    counts[6] += 1;
                }
                for cut in flow_cover_cuts(&model, model.num_constrs(), &x, &lb, &ub, 50) {
                    assert_valid(&model, &cut, &format!("flow cover trial {trial}"));
                    counts[7] += 1;
                }
                if let Some(mn) = &multi {
                    for cut in cutset_mir_cuts(mn, &x, &lb, &ub, &is_int, 8) {
                        assert_valid(&model, &cut, &format!("cutset trial {trial}"));
                        counts[5] += 1;
                    }
                }
                if let Some(net) = &net {
                    for round in 0..2 {
                        for cut in dicut_cuts(net, &x, round, 50) {
                            assert_valid(&model, &cut, &format!("dicut trial {trial}"));
                            counts[4] += 1;
                        }
                    }
                }
            }
        }
        eprintln!("cuts checked per family (cover, mir, clique, zerohalf, dicut, cutset, mixed cover, flow cover): {counts:?}");
        // the generators must actually exercise every family
        assert!(counts.iter().all(|&c| c >= 20), "cuts per family {counts:?}");
    }

    /// GMI cuts from the tableau of a "tree node" LP (integer bounds
    /// tightened locally), complemented with the global bounds, must be
    /// valid for the whole problem, not just for the node.
    #[test]
    fn node_gmi_cuts_are_globally_valid() {
        let mut rng = Rng(0x2545f4914f6cdd1d);
        let params = LpParams::default();
        let mut checked = 0usize;
        for trial in 0..700 {
            let mut model = structured_mip(&mut rng, trial % 7);
            for c in &mut model.cols {
                c.obj = rng.int(-9, 9) as f64;
            }
            let data = LpData::from_model_scaled(&model);
            let (m, n) = (data.m, data.n);
            let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
            let (glb, gub) = (data.lb[m..].to_vec(), data.ub[m..].to_vec());
            for _ in 0..3 {
                // local bounds: a few integer columns fixed or restricted
                let (mut lb, mut ub) = (glb.clone(), gub.clone());
                for j in 0..n {
                    if is_int[j] && gub[j] - glb[j] >= 1.0 && rng.chance(0.25) {
                        let v = rng.int(glb[j] as i64, gub[j].min(glb[j] + 3.0) as i64) as f64;
                        if rng.chance(0.5) { ub[j] = v } else { lb[j] = v.max(glb[j]) }
                    }
                }
                let Ok(res) = crate::simplex::solve_lp(&data, &params, Some((&lb, &ub)), None, f64::INFINITY) else { continue };
                if res.status != crate::simplex::LpStatus::Optimal {
                    continue;
                }
                let mut eng = Engine::new(&data, &params, LuFactor::new(), Some((&lb, &ub)), Some(&res.stat));
                eng.init_tableau();
                let mut clb = data.lb.clone();
                let mut cub = data.ub.clone();
                clb[m..].copy_from_slice(&glb);
                cub[m..].copy_from_slice(&gub);
                let x_model: Vec<f64> = (0..n).map(|j| res.x[m + j] * data.col_scale[j]).collect();
                for cut in gmi_from_engine(&mut eng, &data, &clb, &cub, &is_int, &x_model, 20) {
                    assert_valid(&model, &cut, &format!("node gmi trial {trial}"));
                    checked += 1;
                }
            }
        }
        eprintln!("node GMI cuts checked: {checked}");
        assert!(checked >= 100, "only {checked} node GMI cuts checked");
    }

    #[test]
    fn tableau_mir_cuts_are_valid() {
        let mut rng = Rng(0x51ed_270b_27a3_e9c5);
        let params = LpParams::default();
        let mut checked = 0usize;
        for trial in 0..1400 {
            let mut model = structured_mip(&mut rng, trial % 7);
            for c in &mut model.cols {
                c.obj = rng.int(-9, 9) as f64;
            }
            let data = LpData::from_model_scaled(&model);
            let (m, n) = (data.m, data.n);
            let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
            let (lb, ub) = (data.lb[m..].to_vec(), data.ub[m..].to_vec());
            let Ok(res) = crate::simplex::solve_lp(&data, &params, Some((&lb, &ub)), None, f64::INFINITY) else { continue };
            if res.status != crate::simplex::LpStatus::Optimal {
                continue;
            }
            let mut eng = Engine::new(&data, &params, LuFactor::new(), Some((&lb, &ub)), Some(&res.stat));
            eng.init_tableau();
            let x_model: Vec<f64> = (0..n).map(|j| res.x[m + j] * data.col_scale[j]).collect();
            for cut in tmir_from_engine(&mut eng, &data, &data.lb, &data.ub, &is_int, &x_model, 20) {
                assert_valid(&model, &cut, &format!("tableau mir trial {trial}"));
                checked += 1;
            }
        }
        eprintln!("tableau MIR cuts checked: {checked}");
        assert!(checked >= 100, "only {checked} tableau MIR cuts checked");
    }

    /// As in the root cut loop: rounds of tableau MIR and MIR cuts, each
    /// round's cuts added as rows; every cut must be valid for the original
    /// model.
    #[test]
    fn tableau_mir_cuts_over_rounds_are_valid() {
        let mut rng = Rng(0x7f4a_7c15_9e37_79b9);
        let params = LpParams::default();
        let mut checked = 0usize;
        for trial in 0..700 {
            let mut orig = structured_mip(&mut rng, trial % 7);
            for c in &mut orig.cols {
                c.obj = rng.int(-9, 9) as f64;
            }
            let mut work = orig.clone();
            let is_int: Vec<bool> = orig.cols.iter().map(|c| c.integer).collect();
            for round in 0..4 {
                let data = LpData::from_model_scaled(&work);
                let (m, n) = (data.m, data.n);
                let (lb, ub) = (data.lb[m..].to_vec(), data.ub[m..].to_vec());
                let Ok(res) = crate::simplex::solve_lp(&data, &params, Some((&lb, &ub)), None, f64::INFINITY) else { break };
                if res.status != crate::simplex::LpStatus::Optimal {
                    break;
                }
                let mut eng = Engine::new(&data, &params, LuFactor::new(), Some((&lb, &ub)), Some(&res.stat));
                eng.init_tableau();
                let x_model: Vec<f64> = (0..n).map(|j| res.x[m + j] * data.col_scale[j]).collect();
                let lbm: Vec<f64> = (0..n).map(|j| lb[j] * data.col_scale[j]).collect();
                let ubm: Vec<f64> = (0..n).map(|j| ub[j] * data.col_scale[j]).collect();
                let mut cuts = tmir_from_engine(&mut eng, &data, &data.lb, &data.ub, &is_int, &x_model, 20);
                let nt = cuts.len();
                cuts.extend(mir_cuts(&work, &x_model, &lbm, &ubm, 20));
                if cuts.is_empty() {
                    break;
                }
                for (k, cut) in cuts.iter().enumerate() {
                    let what = if k < nt { "tableau mir" } else { "mir" };
                    assert_valid(&orig, cut, &format!("{what} trial {trial} round {round}"));
                    checked += 1;
                }
                for cut in cuts {
                    let mut e = crate::LinExpr::new();
                    for &(j, c) in &cut.coefs {
                        e.add_term(crate::Var(j), c);
                    }
                    work.add_constr(e, (cut.rhs, f64::INFINITY));
                }
            }
        }
        eprintln!("cuts checked over rounds: {checked}");
    }

    #[test]
    fn gmi_from_engine_respects_concurrent_global_fixing() {
        // Basic integer x0 is fractional when non-basic x1 = 1, x2 = 0.
        // If another thread globally fixes x1 = 0 (clb == cub == 0) after
        // the node LP was solved, gmi_from_engine must shift beta by
        // alpha_1 * (v_1 - 0) so every cut remains valid for the fixed model.
        let mut model = Model::new(Sense::Minimize);
        let x0 = model.add_int_var(0.0..=10.0, 1.0);
        let x1 = model.add_bin_var(-10.0);
        let x2 = model.add_bin_var(1.0);
        // 2*x0 + x1 + 3*x2 >= 2  => LP opt has x1 = 1, x2 = 0, x0 = 0.5
        model.add_constr(2.0 * x0 + x1 + 3.0 * x2, 2.0..);

        let data = LpData::from_model_scaled(&model);
        let (m, n) = (data.m, data.n);
        let is_int = vec![true; n];
        let (lb, ub) = (data.lb[m..].to_vec(), data.ub[m..].to_vec());
        let params = LpParams::default();
        let res = crate::simplex::solve_lp(&data, &params, Some((&lb, &ub)), None, f64::INFINITY).unwrap();
        assert_eq!(res.status, crate::simplex::LpStatus::Optimal);
        let mut eng = Engine::new(&data, &params, LuFactor::new(), Some((&lb, &ub)), Some(&res.stat));
        eng.init_tableau();

        // Simulate concurrent global fixing of x1 = 0 (while eng still has x1 = 1).
        let mut clb = data.lb.clone();
        let mut cub = data.ub.clone();
        clb[m + x1.index()] = 0.0;
        cub[m + x1.index()] = 0.0;

        let mut fixed_model = model.clone();
        fixed_model.cols[x1.index()].lb = 0.0;
        fixed_model.cols[x1.index()].ub = 0.0;

        let x_model: Vec<f64> = (0..n).map(|j| res.x[m + j] * data.col_scale[j]).collect();
        for cut in gmi_from_engine(&mut eng, &data, &clb, &cub, &is_int, &x_model, 10) {
            assert_valid(&fixed_model, &cut, "concurrent global fixing GMI");
        }
    }
}
