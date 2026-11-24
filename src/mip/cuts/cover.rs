//! Knapsack cover, mixed-integer cover, and lifted flow-cover cuts.

#[cfg(test)]
use super::row_lists;
use super::{Cut, VBound, variable_bounds};

/// A row side relaxed to a binary knapsack `sum w_k z_k <= b` with `w_k > 0`,
/// where `z_k` is a binary column (`comp = false`) or its complement
/// `1 - x_j` (`comp = true`). Non-binary columns are relaxed by the bound
/// that minimizes their contribution.
pub(super) struct Knapsack {
    pub(super) items: Vec<(usize, f64, bool)>,
    pub(super) b: f64,
}

/// Relax `sign * row <= rhs` to a binary knapsack; `None` if a non-binary
/// column has no suitable finite bound.
pub(super) fn knapsack_relaxation(
    row: &[(usize, f64)],
    sign: f64,
    rhs: f64,
    lb: &[f64],
    ub: &[f64],
    is_int: &[bool],
) -> Option<Knapsack> {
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
    model: &crate::problem::Problem,
    nrows: usize,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let rows = row_lists(model, nrows);
    knapsack_cover_cuts_rows(model, &rows, x, lb, ub, max_cuts)
}

pub(super) fn knapsack_cover_cuts_rows(
    model: &crate::problem::Problem,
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
    model: &crate::problem::Problem,
    nrows: usize,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let rows = row_lists(model, nrows);
    mixed_cover_cuts_rows(model, &rows, x, lb, ub, max_cuts)
}

pub(super) fn mixed_cover_cuts_rows(
    model: &crate::problem::Problem,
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
    model: &crate::problem::Problem,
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

pub(super) fn flow_cover_cuts_rows(
    model: &crate::problem::Problem,
    rows: &[Vec<(usize, f64)>],
    imps: &[crate::presolve::mip::Implication],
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
