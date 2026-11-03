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

/// Complemented mixed-integer rounding (c-MIR) cuts from model rows that are
/// tight at the LP solution, aggregated with further tight rows to eliminate
/// continuous variables strictly between their bounds.
///
/// `lb`/`ub` are model-space column bounds (integer bounds rounded) and
/// `x` the LP solution in model space.
pub(crate) fn mir_cuts(
    model: &crate::Model,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let m = model.rows.len();
    let n = model.cols.len();
    let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
    // row-wise copy and row activities
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    for (j, col) in model.cols.iter().enumerate() {
        for &(i, a) in &col.coefs {
            rows[i].push((j, a));
        }
    }
    let act: Vec<f64> = rows.iter().map(|r| r.iter().map(|&(j, a)| a * x[j]).sum()).collect();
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
    let mut touched: Vec<usize> = Vec::new();
    let mut used: Vec<usize> = Vec::new();
    for start in 0..m {
        let Some(side) = tight(start) else { continue };
        if !rows[start].iter().any(|&(j, _)| is_int[j]) {
            continue;
        }
        // an equality row is tried in both directions
        let signs: &[f64] = if side == 0 { &[1.0, -1.0] } else if side > 0 { &[1.0] } else { &[-1.0] };
        for &sign in signs {
            for &t in &touched {
                agg[t] = 0.0;
            }
            touched.clear();
            used.clear();
            let mut rhs = add_row(&mut agg, &mut touched, &rows[start], model, start, sign);
            used.push(start);
            for _round in 0..6 {
                if let Some(cut) = mir_from(&agg, &touched, rhs, x, lb, ub, &is_int) {
                    cuts.push(cut);
                    break;
                }
                // eliminate the continuous variable farthest from its bounds
                let mut pick: Option<(usize, f64)> = None;
                for &j in &touched {
                    if is_int[j] || agg[j] == 0.0 {
                        continue;
                    }
                    let dist = (x[j] - lb[j]).min(ub[j] - x[j]);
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
                rhs += add_row(&mut agg, &mut touched, &rows[i], model, i, lambda);
                agg[j] = 0.0;
                used.push(i);
            }
        }
        if cuts.len() >= 4 * max_cuts {
            break;
        }
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}

/// Add `mult * row` to the aggregated "<=" inequality; returns the
/// right-hand side contribution (using the row bound on the tight side).
fn add_row(agg: &mut [f64], touched: &mut Vec<usize>, row: &[(usize, f64)], model: &crate::Model, i: usize, mult: f64) -> f64 {
    for &(j, a) in row {
        if agg[j] == 0.0 && !touched.contains(&j) {
            touched.push(j);
        }
        agg[j] += mult * a;
    }
    // mult > 0 uses a.x <= u; mult < 0 uses -a.x <= -l, i.e. mult * l
    if mult > 0.0 { mult * model.rows[i].ub } else { mult * model.rows[i].lb }
}

/// Try the c-MIR inequality on `sum agg_j x_j <= rhs`, returning the most
/// efficacious cut over a few divisors.
fn mir_from(
    agg: &[f64],
    touched: &[usize],
    rhs: f64,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    is_int: &[bool],
) -> Option<Cut> {
    if !rhs.is_finite() {
        return None;
    }
    // Bound substitution: x_j = l_j + x'_j (comp = false) or u_j - x'_j
    // (comp = true), with x' >= 0.
    struct Term {
        j: usize,
        a: f64, // coefficient of x' (after complementation)
        comp: bool,
        int: bool,
    }
    let mut terms: Vec<Term> = Vec::new();
    let mut b = rhs;
    let mut deltas: Vec<f64> = Vec::new();
    for &j in touched {
        let a = agg[j];
        if a.abs() < 1e-9 {
            continue;
        }
        let (l, u) = (lb[j], ub[j]);
        let comp = match (l.is_finite(), u.is_finite()) {
            (false, false) => return None,
            (true, false) => false,
            (false, true) => true,
            (true, true) => (u - x[j]) < (x[j] - l),
        };
        let (bound, coef) = if comp { (u, -a) } else { (l, a) };
        b -= a * bound;
        if is_int[j] {
            if bound.fract() != 0.0 {
                return None;
            }
            let xp = if comp { u - x[j] } else { x[j] - l };
            if xp > 1e-6 && coef.abs() > 1e-6 {
                deltas.push(coef.abs());
            }
        }
        terms.push(Term { j, a: coef, comp, int: is_int[j] });
    }
    if !terms.iter().any(|t| t.int) {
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

    let mut best: Option<Cut> = None;
    let mut pi = Vec::with_capacity(terms.len());
    for &delta in &deltas {
        let beta = b / delta;
        let f0 = beta - beta.floor();
        if !(0.01..=0.99).contains(&f0) || beta.abs() > 1e9 {
            continue;
        }
        // cut in x': sum F(a/delta) x'_int + sum min(0, c/delta)/(1-f0) y <= floor(beta)
        pi.clear();
        let mut rhs_x = beta.floor();
        for t in &terms {
            let ap = t.a / delta;
            let g = if t.int {
                let fj = ap - ap.floor();
                ap.floor() + (fj - f0).max(0.0) / (1.0 - f0)
            } else {
                ap.min(0.0) / (1.0 - f0)
            };
            if g == 0.0 {
                continue;
            }
            // back to x: x' = x - l  or  u - x
            let (coef, shift) = if t.comp { (-g, g * ub[t.j]) } else { (g, -g * lb[t.j]) };
            // g x' = coef * x + shift
            rhs_x -= shift;
            pi.push((t.j, coef));
        }
        if pi.is_empty() {
            continue;
        }
        let cmax = pi.iter().fold(0.0f64, |a, &(_, c)| a.max(c.abs()));
        let cmin = pi.iter().fold(f64::INFINITY, |a, &(_, c)| a.min(c.abs()));
        if cmax / cmin > 1e6 {
            continue;
        }
        let norm = pi.iter().map(|&(_, c)| c * c).sum::<f64>().sqrt();
        let lhs: f64 = pi.iter().map(|&(j, c)| c * x[j]).sum();
        let efficacy = (lhs - rhs_x) / norm;
        if efficacy > 1e-4 && best.as_ref().is_none_or(|c| efficacy > c.efficacy) {
            // store as ">=": -pi x >= -rhs
            best = Some(Cut { coefs: pi.iter().map(|&(j, c)| (j, -c)).collect(), rhs: -rhs_x, efficacy });
        }
    }
    best
}

/// Remove cuts that are nearly parallel to a better one (cuts sorted by
/// decreasing efficacy).
pub(crate) fn filter_parallel(cuts: Vec<Cut>, n: usize) -> Vec<Cut> {
    let mut kept: Vec<Cut> = Vec::new();
    let mut dense = vec![0.0; n];
    'outer: for c in cuts {
        let nc = c.coefs.iter().map(|&(_, v)| v * v).sum::<f64>().sqrt();
        for &(j, v) in &c.coefs {
            dense[j] = v;
        }
        for k in &kept {
            let nk = k.coefs.iter().map(|&(_, v)| v * v).sum::<f64>().sqrt();
            let dot: f64 = k.coefs.iter().map(|&(j, v)| v * dense[j]).sum();
            if dot / (nc * nk) > 0.999 {
                for &(j, _) in &c.coefs {
                    dense[j] = 0.0;
                }
                continue 'outer;
            }
        }
        for &(j, _) in &c.coefs {
            dense[j] = 0.0;
        }
        kept.push(c);
    }
    kept
}
