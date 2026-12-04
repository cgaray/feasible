//! Complemented mixed-integer rounding (c-MIR) and zero-half cuts.

#[cfg(any(test, feature = "exact"))]
use super::row_lists;
use super::{Cut, VBound, bound_distance, variable_bounds};

/// Cuts from other divisors kept per c-MIR row (besides the best one).
const MIR_EXTRA: usize = 2;

/// Largest fractional part of the right-hand side accepted by c-MIR.
const MIR_F0_MAX: f64 = 0.999;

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
pub(crate) fn mir_cuts(model: &crate::problem::Problem, x: &[f64], lb: &[f64], ub: &[f64], max_cuts: usize) -> Vec<Cut> {
    let rows = row_lists(model, model.rows.len());
    let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
    mir_cuts_rows(model, &rows, None, &is_int, x, lb, ub, max_cuts)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn mir_cuts_rows(
    model: &crate::problem::Problem,
    rows: &[Vec<(usize, f64)>],
    cached_col_rows: Option<&[Vec<(usize, f64)>]>,
    is_int: &[bool],
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let m = rows.len();
    let n = model.cols.len();
    let act: Vec<f64> = rows.iter().map(|r| r.iter().map(|&(j, a)| a * x[j]).sum()).collect();
    let (vlb, vub) = variable_bounds(model, rows, x, lb, ub, is_int);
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
    let owned_col_rows;
    let col_rows: &[Vec<(usize, f64)>] = match cached_col_rows {
        Some(c) => c,
        None => {
            let mut cr: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
            for (i, r) in rows.iter().enumerate() {
                for &(j, a) in r {
                    cr[j].push((i, a));
                }
            }
            owned_col_rows = cr;
            &owned_col_rows
        }
    };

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
                if let Some(cut) = mir_from(&agg, &touched, rhs, x, lb, ub, is_int, &vlb, &vub, &mut scratch) {
                    cuts.push(cut);
                    primary += 1;
                    cuts.append(&mut scratch.extra);
                    break;
                }
                // Eliminate continuous variables farthest from their bounds
                // (or, when none exist, fractional integer variables on short
                // aggregations). Try up to 3 top variable candidates and score
                // all tight rows by fill-in + multiplier conditioning.
                let mut cands: Vec<(usize, f64, bool)> = Vec::new();
                for &j in &touched {
                    if is_int[j] || agg[j] == 0.0 {
                        continue;
                    }
                    let dist = bound_distance(j, x, lb, ub, &vlb, &vub);
                    if dist > 1e-6 {
                        cands.push((j, dist, false));
                    }
                }
                if cands.is_empty() && _round < 3 && touched.len() <= 200 {
                    for &j in &touched {
                        if !is_int[j] || agg[j] == 0.0 {
                            continue;
                        }
                        let f = x[j] - x[j].floor();
                        let frac = f.min(1.0 - f);
                        if frac > 1e-4 {
                            cands.push((j, frac, true));
                        }
                    }
                }
                if cands.is_empty() {
                    break;
                }
                cands.sort_by(|a, b| b.1.total_cmp(&a.1));
                cands.truncate(3);
                let mut chosen: Option<(usize, usize, f64)> = None;
                for (j, _, int_elim) in cands {
                    let cj = agg[j];
                    let mut best: Option<(f64, usize, f64)> = None;
                    for &(i, a) in &col_rows[j] {
                        if used.contains(&i) || rows[i].len() > if int_elim { 200 } else { 300 } {
                            continue;
                        }
                        let Some(s) = tight(i) else { continue };
                        let lambda = -cj / a;
                        if !(1e-4..=1e4).contains(&lambda.abs()) {
                            continue;
                        }
                        let ok = match s {
                            0 => true,
                            1 => lambda > 0.0,
                            _ => lambda < 0.0,
                        };
                        if !ok {
                            continue;
                        }
                        let overlap = rows[i].iter().filter(|&&(k, _)| in_agg[k]).count();
                        let fill = rows[i].len().saturating_sub(overlap) as f64;
                        let la = lambda.abs();
                        let cond = (la - la.round()).abs() + 1e-3 * la.ln().abs();
                        let score = fill + 2.0 * cond;
                        if best.is_none_or(|(bs, _, _)| score < bs) {
                            best = Some((score, i, lambda));
                        }
                    }
                    if let Some((_, i, lambda)) = best {
                        chosen = Some((j, i, lambda));
                        break;
                    }
                }
                let Some((j, i, lambda)) = chosen else { break };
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
    model: &crate::problem::Problem,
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

pub(super) struct MirScratch {
    /// Additional cuts from other divisors of the last row.
    pub(super) extra: Vec<Cut>,
    /// Integer coefficients after variable-bound substitution.
    pub(super) coef: Vec<f64>,
    pub(super) mark: Vec<bool>,
    pub(super) list: Vec<usize>,
}

/// Try the c-MIR inequality on `sum agg_j x_j <= rhs`, returning the most
/// efficacious cut over a few divisors.
#[allow(clippy::too_many_arguments)]
pub(super) fn mir_from(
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
        if new.fract() != 0.0 {
            continue;
        }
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

/// {0, 1/2}-Chvátal-Gomory cuts (Caprara & Fischetti 1996), separated
/// heuristically by Gaussian elimination over GF(2) (Koster, Zymolka &
/// Kutschka 2009). Rows with only integer columns, integral coefficients and
/// right-hand side and slack below one are combined with multipliers 1/2 so
/// that all coefficients become even (odd ones are fixed with the closer
/// bound) and the right-hand side odd; the cut is violated by
/// `(1 - total slack) / 2`.
#[cfg(test)]
pub(crate) fn zerohalf_cuts(
    model: &crate::problem::Problem,
    nrows: usize,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let rows = row_lists(model, nrows);
    zerohalf_cuts_rows(model, &rows, x, lb, ub, max_cuts)
}

pub(super) fn zerohalf_cuts_rows(
    model: &crate::problem::Problem,
    rows: &[Vec<(usize, f64)>],
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let n = model.cols.len();
    let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
    let integral = |v: f64| v.is_finite() && v.abs() < 1e15 && (v - v.round()).abs() <= 1e-12;
    let bound_ok = |v: f64| !v.is_finite() || integral(v);
    // Bound distance (cost of making an odd integer coefficient even) and
    // parity of the closer bound (even-izing with an odd bound flips RHS parity).
    let mut dist = vec![f64::INFINITY; n];
    let mut bound_odd = vec![false; n];
    for j in 0..n {
        if !is_int[j] || !bound_ok(lb[j]) || !bound_ok(ub[j]) {
            continue;
        }
        let dl = x[j] - lb[j];
        let du = ub[j] - x[j];
        let d = dl.min(du);
        if d.is_finite() {
            dist[j] = d.max(0.0);
            let closer = if du <= dl { ub[j] } else { lb[j] };
            bound_odd[j] = (closer.round() as i64).rem_euclid(2) == 1;
        }
    }
    // Candidate pure-integer "<=" rows (continuous terms relaxed to their bounds):
    // (row_idx, sign, b_int, slack)
    let mut cand: Vec<(usize, f64, f64, f64)> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        if row.is_empty() {
            continue;
        }
        let (l, u) = (model.rows[i].lb, model.rows[i].ub);
        for (sign, raw_rhs) in [(1.0, u), (-1.0, -l)] {
            if !raw_rhs.is_finite() || (sign < 0.0 && l == u) {
                continue;
            }
            let mut int_act = 0.0;
            let mut cont_shift = 0.0;
            let mut n_int = 0usize;
            let mut ok = true;
            for &(j, a0) in row {
                let a = sign * a0;
                if is_int[j] {
                    if !integral(a) || !dist[j].is_finite() {
                        ok = false;
                        break;
                    }
                    int_act += a.round() * x[j];
                    n_int += 1;
                } else if a > 0.0 {
                    if !lb[j].is_finite() {
                        ok = false;
                        break;
                    }
                    cont_shift += a * lb[j];
                } else if a < 0.0 {
                    if !ub[j].is_finite() {
                        ok = false;
                        break;
                    }
                    cont_shift += a * ub[j];
                }
            }
            if !ok || n_int == 0 {
                continue;
            }
            let b_eff = raw_rhs - cont_shift;
            if !b_eff.is_finite() || b_eff.abs() >= 1e15 {
                continue;
            }
            let b_int = (b_eff + 1e-9 * (1.0 + b_eff.abs().min(1e3))).floor();
            let slack = (b_int - int_act).max(0.0);
            if slack < 1.0 - 1e-3 {
                cand.push((i, sign, b_int, slack));
            }
        }
    }
    if cand.is_empty() {
        return Vec::new();
    }
    if cand.len() > 2000 {
        cand.sort_by(|a, b| a.3.total_cmp(&b.3));
        cand.truncate(2000);
    }
    // Columns with odd coefficients and positive cost take part in mod-2
    // elimination; columns at their bound (dist <= 1e-6) are even-ized for free
    // and their bound parity is folded directly into `ZRow::rhs`.
    let mut col_idx = vec![usize::MAX; n];
    let mut cols: Vec<usize> = Vec::new();
    for &(i, _, _, _) in &cand {
        for &(j, a) in &rows[i] {
            if is_int[j] && (a.round() as i64) % 2 != 0 && dist[j] > 1e-6 && col_idx[j] == usize::MAX {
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
        .map(|(k, &(i, _, b_int, slack))| {
            let mut bits = vec![0u64; words];
            let mut rhs = (b_int.round() as i64).rem_euclid(2) == 1;
            for &(j, a) in &rows[i] {
                if !is_int[j] || (a.round() as i64) % 2 == 0 {
                    continue;
                }
                if col_idx[j] != usize::MAX {
                    bits[col_idx[j] / 64] ^= 1 << (col_idx[j] % 64);
                } else if bound_odd[j] {
                    rhs ^= true;
                }
            }
            ZRow { bits, rhs, slack, rows: vec![k] }
        })
        .collect();
    // Compute both total even-ization cost and effective RHS parity (including
    // parity flips from even-izing remaining odd columns in `r.bits`).
    let eval_row = |r: &ZRow| -> (f64, bool) {
        let mut c = r.slack;
        let mut rhs = r.rhs;
        for (w, &word) in r.bits.iter().enumerate() {
            let mut b = word;
            while b != 0 {
                let t = b.trailing_zeros() as usize;
                let j = cols[w * 64 + t];
                c += dist[j];
                if bound_odd[j] {
                    rhs ^= true;
                }
                b &= b - 1;
            }
        }
        (c, rhs)
    };
    let popcount = |bits: &[u64]| -> u32 { bits.iter().map(|w| w.count_ones()).sum() };
    let mut found: Vec<Vec<usize>> = Vec::new();
    let mut seen: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();
    for r in &zr {
        if r.slack < 1.0 - 1e-3 {
            let (c, eff_rhs) = eval_row(r);
            if eff_rhs && c < 1.0 - 1e-3 && seen.insert(r.rows.clone()) {
                found.push(r.rows.clone());
            }
        }
    }
    // Eliminate the most expensive columns first, preferring tight sparse pivots.
    let mut order: Vec<usize> = (0..cols.len()).collect();
    order.sort_by(|&p, &q| dist[cols[q]].total_cmp(&dist[cols[p]]));
    let mut alive = vec![true; zr.len()];
    let mut n_alive = zr.len();
    for (step, &c) in order.iter().enumerate() {
        if found.len() >= 4 * max_cuts || step > 2000 || n_alive == 0 {
            break;
        }
        let (w, bit) = (c / 64, 1u64 << (c % 64));
        let piv = (0..zr.len()).filter(|&k| alive[k] && zr[k].bits[w] & bit != 0).min_by(|&p, &q| {
            let sp = zr[p].slack + 1e-4 * popcount(&zr[p].bits) as f64;
            let sq = zr[q].slack + 1e-4 * popcount(&zr[q].bits) as f64;
            sp.total_cmp(&sq)
        });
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
            } else if r.slack < 1.0 - 1e-3 {
                let (c, eff_rhs) = eval_row(r);
                if eff_rhs && c < 1.0 - 1e-3 && seen.insert(r.rows.clone()) {
                    found.push(r.rows.clone());
                }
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
            let (i, sign, b_int, _) = cand[k];
            for &(j, a) in &rows[i] {
                if !is_int[j] {
                    continue;
                }
                if !mark[j] {
                    mark[j] = true;
                    touched.push(j);
                }
                dense[j] += sign * a.round();
            }
            rhs += b_int;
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
