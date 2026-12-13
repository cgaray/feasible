//! MIP presolve: reductions that keep the column and row spaces, changing
//! only bounds, row sides and coefficients, so every solution of the reduced
//! model is a solution of the original one with the same objective value
//! (postsolve is the identity). Fixed columns and redundant rows are then
//! removed by the LP presolve.
//!
//! * bound tightening from row activities (with integer rounding),
//! * coefficient tightening for binaries in one-sided rows (Savelsbergh
//!   1994): `a x + c y <= b` with `y` binary becomes `a x + (c - d) y <= b - d`
//!   when the row is redundant for `y = 0`, the integer hull of the row is
//!   unchanged while big-M coefficients shrink,
//! * dual fixing: a column whose objective and all row locks agree on a
//!   direction is fixed at that bound,
//! * probing on binaries (Savelsbergh 1994): both values are propagated;
//!   a value that propagates to infeasibility fixes the binary, and bounds
//!   implied by both values are tightened.

use std::time::Duration;

#[path = "mip_extra.rs"]
mod mip_extra;

use crate::time::Instant;

use crate::problem::{Problem, Sense};

/// Tighten integer-valued sides and scale tiny rows
/// before absolute feasibility tolerances apply. Multiplying by a power of
/// two is exact, even for subnormals, provided the result stays finite.
pub(crate) fn integer_units(model: &Problem) -> Result<Option<Problem>, ()> {
    let mut round_columns = false;
    let mut scales = vec![0.0_f64; model.rows.len()];
    let mut integral = vec![true; model.rows.len()];
    for col in &model.cols {
        if col.integer {
            if col.lb.ceil() > col.ub.floor() {
                return Err(());
            }
            round_columns |= col.lb.ceil() != col.lb || col.ub.floor() != col.ub;
        }
        for &(i, a) in &col.coefs {
            scales[i] = scales[i].max(a.abs());
            integral[i] &= col.integer && a.fract() == 0.;
        }
    }
    for (i, (r, s)) in model.rows.iter().zip(&mut scales).enumerate() {
        *s = if integral[i] && (r.lb.ceil() != r.lb || r.ub.floor() != r.ub) {
            if r.lb.ceil() > r.ub.floor() {
                return Err(());
            }
            1.
        } else if *s > 0. && *s < 1. {
            let factor = f64::from_bits((2046 - (s.to_bits() >> 52)) << 52);
            if [r.lb, r.ub].into_iter().any(|v| v.is_finite() && !(v * factor).is_finite()) { 0. } else { factor }
        } else {
            0.
        };
    }
    if !round_columns && scales.iter().all(|&s| s == 0.) {
        return Ok(None);
    }
    let mut out = model.clone();
    for col in &mut out.cols {
        if col.integer {
            col.lb = col.lb.ceil();
            col.ub = col.ub.floor();
        }
        for (i, a) in &mut col.coefs {
            if scales[*i] > 1.0 {
                *a *= scales[*i];
            }
        }
    }
    for (r, s) in out.rows.iter_mut().zip(scales) {
        if s > 1.0 {
            r.lb *= s;
            r.ub *= s;
        } else if s == 1.0 {
            r.lb = r.lb.ceil();
            r.ub = r.ub.floor();
        }
    }
    Ok(Some(out))
}

#[inline]
fn safe_div_bound(num: f64, den: f64) -> Option<f64> {
    if den == 0.0 {
        return None;
    }
    let q = num / den;
    q.is_finite().then_some(q)
}

/// Tighten `[lb, ub]` by linear constraint activity propagation and integer
/// rounding, collapsing tiny ULP inversions (`0 < lb - ub <= 1e-7`) on
/// continuous columns. Returns `false` if infeasibility is detected.
pub(crate) fn propagate_linear_rows(
    prob: &Problem,
    rows: &[Vec<(usize, f64)>],
    lb: &mut [f64],
    ub: &mut [f64],
    max_passes: usize,
) -> bool {
    const BOUND_TOL: f64 = 1e-7;
    let n = prob.num_vars();
    for j in 0..n {
        if prob.cols[j].integer {
            if lb[j].is_finite() {
                lb[j] = (lb[j] - 1e-9).ceil();
            }
            if ub[j].is_finite() {
                ub[j] = (ub[j] + 1e-9).floor();
            }
        }
        if !collapse_ulp_bound_pair(prob.cols[j].integer, prob.cols[j].lb, prob.cols[j].ub, &mut lb[j], &mut ub[j], BOUND_TOL) {
            return false;
        }
    }
    for _ in 0..max_passes {
        let mut changed = false;
        for (i, entries) in rows.iter().enumerate() {
            if !propagate_single_row(prob, entries, &prob.rows[i], lb, ub, &mut changed, BOUND_TOL) {
                return false;
            }
        }
        if !changed {
            break;
        }
    }
    for j in 0..n {
        if !collapse_ulp_bound_pair(prob.cols[j].integer, prob.cols[j].lb, prob.cols[j].ub, &mut lb[j], &mut ub[j], BOUND_TOL) {
            return false;
        }
    }
    true
}

fn collapse_ulp_bound_pair(integer: bool, orig_l: f64, orig_u: f64, lb: &mut f64, ub: &mut f64, tol: f64) -> bool {
    if *lb <= *ub {
        return true;
    }
    if integer || *lb - *ub > tol {
        return false;
    }
    let mid = (0.5 * (*lb + *ub)).clamp(orig_l, orig_u);
    *lb = mid;
    *ub = mid;
    true
}

fn propagate_single_row(
    prob: &Problem,
    entries: &[(usize, f64)],
    r: &crate::problem::Row,
    lb: &mut [f64],
    ub: &mut [f64],
    changed: &mut bool,
    bound_tol: f64,
) -> bool {
    if !r.lb.is_finite() && !r.ub.is_finite() {
        return true;
    }
    let (mut min_act, mut max_act, mut mag) = (0.0, 0.0, 0.0f64);
    let (mut min_inf, mut max_inf) = (0usize, 0usize);
    let (mut min_inf_j, mut max_inf_j) = (0usize, 0usize);
    for &(j, a) in entries {
        let (lo, hi) = if a > 0.0 { (lb[j], ub[j]) } else { (ub[j], lb[j]) };
        if lo.is_finite() {
            let p = a * lo;
            min_act += p;
            mag += p.abs();
        } else {
            min_inf += 1;
            min_inf_j = j;
        }
        if hi.is_finite() {
            let p = a * hi;
            max_act += p;
            mag += p.abs();
        } else {
            max_inf += 1;
            max_inf_j = j;
        }
    }
    let err = 64.0 * f64::EPSILON * mag;
    if min_inf == 0 && r.ub.is_finite() && min_act > r.ub + 1e-7 * (1.0 + r.ub.abs()) + err {
        return false;
    }
    if max_inf == 0 && r.lb.is_finite() && max_act < r.lb - 1e-7 * (1.0 + r.lb.abs()) - err {
        return false;
    }
    if r.ub.is_finite() && min_inf <= 1 {
        for &(j, a) in entries {
            if a.abs() < 1e-9 || err / a.abs() > 1e-3 {
                continue;
            }
            let rest = if min_inf == 0 {
                min_act - a * if a > 0.0 { lb[j] } else { ub[j] }
            } else if min_inf_j == j {
                min_act
            } else {
                continue;
            };
            let Some(bound) = safe_div_bound(r.ub + err - rest, a) else { continue };
            if !tighten_propagated_bound(prob.cols[j].integer, a > 0.0, bound, &mut lb[j], &mut ub[j], changed, bound_tol) {
                return false;
            }
        }
    }
    if r.lb.is_finite() && max_inf <= 1 {
        for &(j, a) in entries {
            if a.abs() < 1e-9 || err / a.abs() > 1e-3 {
                continue;
            }
            let rest = if max_inf == 0 {
                max_act - a * if a > 0.0 { ub[j] } else { lb[j] }
            } else if max_inf_j == j {
                max_act
            } else {
                continue;
            };
            let Some(bound) = safe_div_bound(r.lb - err - rest, a) else { continue };
            if !tighten_propagated_bound(prob.cols[j].integer, a < 0.0, bound, &mut lb[j], &mut ub[j], changed, bound_tol) {
                return false;
            }
        }
    }
    true
}

fn tighten_propagated_bound(
    integer: bool,
    upper: bool,
    bound: f64,
    lb: &mut f64,
    ub: &mut f64,
    changed: &mut bool,
    bound_tol: f64,
) -> bool {
    if upper {
        let new_u = if integer { (bound + 1e-9).floor() } else { bound };
        if new_u < *ub - 1e-9 * (1.0 + ub.abs()) {
            *ub = new_u;
            *changed = true;
            if *lb > *ub + bound_tol {
                return false;
            }
        }
    } else {
        let new_l = if integer { (bound - 1e-9).ceil() } else { bound };
        if new_l > *lb + 1e-9 * (1.0 + lb.abs()) {
            *lb = new_l;
            *changed = true;
            if *lb > *ub + bound_tol {
                return false;
            }
        }
    }
    true
}

/// Work budget of probing (non-zeros visited).
const PROBE_WORK: u64 = 30_000_000;
/// Time cap of probing: only a safety net, so that the work budget (which
/// is reproducible under any machine load) is what normally ends it.
const PROBE_TIME: Duration = Duration::from_secs(15);

struct Work {
    rows: Vec<Vec<(usize, f64)>>,
    /// Rows of each column, with the position of the column in the row.
    cols: Vec<Vec<(usize, usize)>>,
    rl: Vec<f64>,
    ru: Vec<f64>,
    lb: Vec<f64>,
    ub: Vec<f64>,
    is_int: Vec<bool>,
    /// Costs in minimization sense.
    cost: Vec<f64>,
}

/// Activity bounds of a row: finite parts and numbers of infinite terms.
#[derive(Clone, Copy)]
struct Act {
    min: f64,
    min_inf: u32,
    max: f64,
    max_inf: u32,
    mag: f64,
}

fn activity(row: &[(usize, f64)], lb: &[f64], ub: &[f64]) -> Act {
    let mut a = Act { min: 0.0, min_inf: 0, max: 0.0, max_inf: 0, mag: 0.0 };
    for &(j, c) in row {
        let (lo, hi) = if c > 0.0 { (c * lb[j], c * ub[j]) } else { (c * ub[j], c * lb[j]) };
        if lo.is_finite() {
            a.min += lo;
            a.mag += lo.abs();
        } else {
            a.min_inf += 1;
        }
        if hi.is_finite() {
            a.max += hi;
            a.mag += hi.abs();
        } else {
            a.max_inf += 1;
        }
    }
    a
}

/// Outcome of propagation.
#[derive(PartialEq, Eq)]
enum Prop {
    Ok,
    Infeasible,
}

impl Work {
    fn new(model: &Problem) -> Option<Work> {
        let m = model.rows.len();
        let n = model.cols.len();
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        let mut cols: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
        for (j, col) in model.cols.iter().enumerate() {
            for &(i, a) in &col.coefs {
                if a != 0.0 {
                    cols[j].push((i, rows[i].len()));
                    rows[i].push((j, a));
                }
            }
        }
        let sign = if model.sense == Sense::Maximize { -1.0 } else { 1.0 };
        let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
        let mut lb: Vec<f64> = model.cols.iter().map(|c| c.lb).collect();
        let mut ub: Vec<f64> = model.cols.iter().map(|c| c.ub).collect();
        for j in 0..n {
            if is_int[j] {
                lb[j] = (lb[j] - 1e-6).ceil();
                ub[j] = (ub[j] + 1e-6).floor();
            }
            if lb[j] > ub[j] + 1e-9 * (1.0 + lb[j].abs().min(ub[j].abs())) {
                return None;
            }
            if lb[j] > ub[j] {
                if is_int[j] {
                    return None;
                }
                let mid = 0.5 * (lb[j] + ub[j]);
                lb[j] = mid;
                ub[j] = mid;
            }
        }
        Some(Work {
            rows,
            cols,
            rl: model.rows.iter().map(|r| r.lb).collect(),
            ru: model.rows.iter().map(|r| r.ub).collect(),
            lb,
            ub,
            is_int,
            cost: model.cols.iter().map(|c| sign * c.obj).collect(),
        })
    }

    // Every product and partial sum is then an integer well within 2^53.
    // Padding these sums creates fractional coefficients which can survive
    // cancellation and turn a redundant row into a spurious variable fixing.
    fn exact_activity(&self, i: usize, act: &Act) -> bool {
        act.max_inf == 0
            && act.min_inf == 0
            && act.mag < 1e12
            && self.rows[i].iter().all(|&(j, a)| a.fract() == 0.0 && self.lb[j].fract() == 0.0 && self.ub[j].fract() == 0.0)
    }

    fn tightening_error(&self, i: usize, act: &Act, rhs: f64) -> f64 {
        if rhs.abs() < 1e12 && rhs.fract() == 0.0 && self.exact_activity(i, act) { 0.0 } else { 1e-12 * act.mag }
    }

    fn is_binary(&self, j: usize, lb: &[f64], ub: &[f64]) -> bool {
        self.is_int[j] && lb[j] == 0.0 && ub[j] == 1.0
    }

    /// Propagate row activities from the rows in `queue` on bounds `lb`/`ub`;
    /// newly changed columns are appended to `changed` (if given). Returns
    /// `Infeasible` if a row or a column domain becomes empty.
    #[allow(clippy::too_many_arguments)]
    fn propagate(
        &self,
        lb: &mut [f64],
        ub: &mut [f64],
        queue: &mut Vec<usize>,
        in_queue: &mut [bool],
        mut changed: Option<&mut Vec<usize>>,
        work: &mut u64,
        work_limit: u64,
    ) -> Prop {
        let mut head = 0;
        let mut result = Prop::Ok;
        while head < queue.len() {
            let i = queue[head];
            head += 1;
            in_queue[i] = false;
            if result == Prop::Infeasible || *work > work_limit {
                continue;
            }
            let row = &self.rows[i];
            *work += 2 * row.len() as u64;
            let act = activity(row, lb, ub);
            let (rl, ru) = (self.rl[i], self.ru[i]);
            let err = 1e-12 * act.mag;
            let tol = 1e-6 * (1.0 + rl.abs().min(ru.abs()).min(1e6)) + err;
            if act.min_inf == 0 && act.min > ru + tol || act.max_inf == 0 && act.max < rl - tol {
                result = Prop::Infeasible;
                continue;
            }
            let useful_u = ru.is_finite() && act.min_inf <= 1;
            let useful_l = rl.is_finite() && act.max_inf <= 1;
            if !useful_u && !useful_l {
                continue;
            }
            for &(j, a) in row {
                if a.abs() < 1e-6 || err / a.abs() > 1e-3 {
                    continue;
                }
                let (lo, hi) = if a > 0.0 { (a * lb[j], a * ub[j]) } else { (a * ub[j], a * lb[j]) };
                let mut nl = f64::NEG_INFINITY;
                let mut nu = f64::INFINITY;
                if useful_u {
                    // min activity of the rest
                    let rest = if lo.is_finite() {
                        (act.min_inf == 0).then_some(act.min - lo)
                    } else {
                        (act.min_inf == 1).then_some(act.min)
                    };
                    if let Some(r) = rest {
                        let v = (ru + err - r) / a;
                        if a > 0.0 { nu = nu.min(v) } else { nl = nl.max(v) }
                    }
                }
                if useful_l {
                    let rest = if hi.is_finite() {
                        (act.max_inf == 0).then_some(act.max - hi)
                    } else {
                        (act.max_inf == 1).then_some(act.max)
                    };
                    if let Some(r) = rest {
                        let v = (rl - err - r) / a;
                        if a > 0.0 { nl = nl.max(v) } else { nu = nu.min(v) }
                    }
                }
                let mut tightened = false;
                if self.is_int[j] {
                    nl = (nl - 1e-6).ceil();
                    nu = (nu + 1e-6).floor();
                }
                if (!lb[j].is_finite() || nl > lb[j] + 1e-6 * (1.0 + lb[j].abs())) && nl.is_finite() && nl.abs() < 1e9 {
                    lb[j] = nl;
                    tightened = true;
                }
                if (!ub[j].is_finite() || nu < ub[j] - 1e-6 * (1.0 + ub[j].abs())) && nu.is_finite() && nu.abs() < 1e9 {
                    ub[j] = nu;
                    tightened = true;
                }
                if !tightened {
                    continue;
                }
                // record before the emptiness check: probing resets the
                // bounds of every recorded column
                if let Some(ch) = changed.as_deref_mut() {
                    ch.push(j);
                }
                if lb[j] > ub[j] {
                    if lb[j] > ub[j] + 1e-6 * (1.0 + ub[j].abs()) || self.is_int[j] {
                        result = Prop::Infeasible;
                        break;
                    }
                    let mid = 0.5 * (lb[j] + ub[j]);
                    lb[j] = mid;
                    ub[j] = mid;
                }
                for &(r, _) in &self.cols[j] {
                    if !in_queue[r] {
                        in_queue[r] = true;
                        queue.push(r);
                    }
                }
            }
        }
        for &i in &queue[head.min(queue.len())..] {
            in_queue[i] = false;
        }
        queue.clear();
        result
    }

    /// Mark continuous columns that must be integral in every feasible solution
    /// (equality row whose other columns are integral with exact integer ratios).
    /// Updates `self.is_int` internally without mutating the output `Problem`'s
    /// integer flags, so B&B still does not branch on implied integers.
    fn mark_primal_implied_integers(&mut self) -> Result<usize, ()> {
        let integral_scaled = super::is_exact_int_scaled;
        let mut marked = 0usize;
        for _ in 0..3 {
            let mut found = 0usize;
            for j in 0..self.cols.len() {
                if self.is_int[j] || self.cols[j].is_empty() {
                    continue;
                }
                let primal = self.cols[j].iter().any(|&(i, p)| {
                    if self.rl[i] != self.ru[i] || !self.rl[i].is_finite() {
                        return false;
                    }
                    let a = self.rows[i][p].1;
                    if a.abs() < 1e-12 || !integral_scaled(self.rl[i] / a, 1.0) {
                        return false;
                    }
                    self.rows[i].iter().all(|&(k, b)| {
                        k == j || (self.is_int[k] && integral_scaled(b / a, self.lb[k].abs().max(self.ub[k].abs())))
                    })
                });
                if primal {
                    self.is_int[j] = true;
                    let nl = (self.lb[j] - 1e-6).ceil();
                    let nu = (self.ub[j] + 1e-6).floor();
                    if nl > nu {
                        return Err(());
                    }
                    self.lb[j] = nl;
                    self.ub[j] = nu;
                    found += 1;
                }
            }
            marked += found;
            if found == 0 {
                break;
            }
        }
        Ok(marked)
    }

    /// Bound tightening on all rows.
    fn tighten_all(&mut self) -> Prop {
        let m = self.rows.len();
        let mut queue: Vec<usize> = (0..m).collect();
        let mut in_queue = vec![true; m];
        let (mut lb, mut ub) = (std::mem::take(&mut self.lb), std::mem::take(&mut self.ub));
        let mut work = 0;
        let r = self.propagate(&mut lb, &mut ub, &mut queue, &mut in_queue, None, &mut work, 50_000_000);
        self.lb = lb;
        self.ub = ub;
        r
    }

    /// Coefficient tightening of binaries in one-sided rows; returns the
    /// number of changed coefficients.
    fn tighten_coefficients(&mut self) -> usize {
        let mut count = 0;
        for i in 0..self.rows.len() {
            let (rl, ru) = (self.rl[i], self.ru[i]);
            // "<=" form: sign * row <= rhs
            let (sign, rhs) = match (rl.is_finite(), ru.is_finite()) {
                (false, true) => (1.0, ru),
                (true, false) => (-1.0, -rl),
                _ => continue,
            };
            let mut rhs = rhs;
            let act = activity(&self.rows[i], &self.lb, &self.ub);
            // max activity of sign * row, padded by cancellation error `err`
            let err = self.tightening_error(i, &act, rhs);
            let (mut maxact, inf) = if sign > 0.0 { (act.max, act.max_inf) } else { (-act.min, act.min_inf) };
            if inf > 0 {
                continue;
            }
            for k in 0..self.rows[i].len() {
                let (j, a0) = self.rows[i][k];
                if !self.is_binary(j, &self.lb, &self.ub) {
                    continue;
                }
                let eps = 1e-9 * (1.0 + rhs.abs()) + err;
                if maxact <= rhs + eps {
                    break; // redundant row
                }
                let a = sign * a0;
                let (new_a, new_rhs) = if a > 0.0 {
                    let rest = maxact - a + err;
                    if rest >= rhs - 1e-7 * (1.0 + rhs.abs()) {
                        continue;
                    }
                    let d = rhs - rest;
                    (a - d, rhs - d)
                } else {
                    let rest = maxact + a + err;
                    if rest >= rhs - 1e-7 * (1.0 + rhs.abs()) {
                        continue;
                    }
                    let d = rhs - rest;
                    (a + d, rhs)
                };
                rhs = new_rhs;
                self.rows[i][k].1 = sign * new_a;
                count += 1;
                maxact = maxact - a.max(0.0) + new_a.max(0.0);
            }
            if sign > 0.0 {
                self.ru[i] = rhs;
            } else {
                self.rl[i] = -rhs;
            }
        }
        count
    }

    /// GCD row normalization and RHS rounding for pure-integer rows with exact
    /// integer coefficients. Returns `Ok((coef_rows_scaled, rhs_rounded))` or
    /// `Err(())` if rounding proves a row infeasible (`rl > ru`).
    fn tighten_gcd_rows(&mut self) -> Result<(usize, usize), ()> {
        fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
            while b != 0 {
                let t = a % b;
                a = b;
                b = t;
            }
            a
        }
        let mut scaled = 0usize;
        let mut rounded = 0usize;
        for i in 0..self.rows.len() {
            if self.rows[i].is_empty() || (!self.rl[i].is_finite() && !self.ru[i].is_finite()) {
                continue;
            }
            let mut g = 0u64;
            let mut all_int = true;
            for &(j, a) in &self.rows[i] {
                if !self.is_int[j] || !a.is_finite() || a.abs() > 1e12 || a.fract() != 0.0 {
                    all_int = false;
                    break;
                }
                g = gcd_u64(g, a.abs() as u64);
            }
            if !all_int || g == 0 {
                continue;
            }
            let gf = g as f64;
            if g > 1 {
                for &mut (_, ref mut a) in &mut self.rows[i] {
                    *a /= gf;
                }
                if self.rl[i].is_finite() {
                    let v = self.rl[i] / gf;
                    self.rl[i] = if v.abs() < 1e12 { (v - 1e-9 * v.abs().max(1.0)).ceil() } else { v };
                }
                if self.ru[i].is_finite() {
                    let v = self.ru[i] / gf;
                    self.ru[i] = if v.abs() < 1e12 { (v + 1e-9 * v.abs().max(1.0)).floor() } else { v };
                }
                scaled += 1;
            } else {
                if self.rl[i].is_finite() && self.rl[i].abs() < 1e12 && self.rl[i].fract() != 0.0 {
                    let nrl = (self.rl[i] - 1e-9 * self.rl[i].abs().max(1.0)).ceil();
                    if nrl > self.rl[i] {
                        self.rl[i] = nrl;
                        rounded += 1;
                    }
                }
                if self.ru[i].is_finite() && self.ru[i].abs() < 1e12 && self.ru[i].fract() != 0.0 {
                    let nru = (self.ru[i] + 1e-9 * self.ru[i].abs().max(1.0)).floor();
                    if nru < self.ru[i] {
                        self.ru[i] = nru;
                        rounded += 1;
                    }
                }
            }
            if self.rl[i] > self.ru[i] {
                return Err(());
            }
        }
        Ok((scaled, rounded))
    }

    /// Drop row sides that are already guaranteed satisfied by column bounds
    /// (`act.max <= ru` or `act.min >= rl`), freeing locks for dual fixing and
    /// allowing LP presolve to delete fully redundant rows.
    fn drop_redundant_sides(&mut self) -> usize {
        let mut dropped = 0usize;
        for i in 0..self.rows.len() {
            let (l_fin, u_fin) = (self.rl[i].is_finite(), self.ru[i].is_finite());
            if !l_fin && !u_fin {
                continue;
            }
            let act = activity(&self.rows[i], &self.lb, &self.ub);
            let err = 1e-12 * act.mag;
            let exact_int = self.exact_activity(i, &act);
            if u_fin && act.max_inf == 0 && (act.max <= self.ru[i] - err || (exact_int && act.max <= self.ru[i])) {
                self.ru[i] = f64::INFINITY;
                dropped += 1;
            }
            if l_fin && act.min_inf == 0 && (act.min >= self.rl[i] + err || (exact_int && act.min >= self.rl[i])) {
                self.rl[i] = f64::NEG_INFINITY;
                dropped += 1;
            }
        }
        dropped
    }
}

/// Classification of a normalized binary unit-coefficient row `sum_{l in lits} l`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SetRowKind {
    /// `sum l <= 1`
    Packing,
    /// `sum l >= 1`
    Covering,
    /// `sum l = 1`
    Partitioning,
}

struct SetRow {
    row: usize,
    kind: SetRowKind,
    lits: Vec<usize>,
    sig: u64,
}

fn is_sorted_subset(a: &[usize], b: &[usize]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => return false,
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    i == a.len()
}

impl Work {
    /// Collect normalized set-packing (`<= 1`), set-covering (`>= 1`), and
    /// set-partitioning (`= 1`) rows over unfixed binary literals, then apply
    /// subset subsumption and variable fixing (`S1 ⊂ S2`):
    /// - `Packing ⊂ Packing|Partitioning` -> drop `S1`
    /// - `Covering|Partitioning ⊂ Covering` -> drop `S2`
    /// - `Covering|Partitioning ⊂ Packing|Partitioning` -> fix `S2 \ S1` to `0`
    ///
    /// Returns `(dropped_rows, fixed_vars, cliques)` where `cliques` are the
    /// surviving `(source_row, lits)` packing/partitioning sets (size 2..=128).
    #[allow(clippy::type_complexity)]
    fn reduce_set_rows(&mut self) -> Result<(usize, usize, Vec<(usize, Vec<usize>)>), ()> {
        let n = self.cols.len();
        let mut set_rows: Vec<SetRow> = Vec::new();
        for i in 0..self.rows.len() {
            if self.rows[i].len() < 2 || (!self.rl[i].is_finite() && !self.ru[i].is_finite()) {
                continue;
            }
            let mut fixed_sum = 0.0;
            let mut scale = 0.0;
            let mut n_neg = 0usize;
            let mut ok = true;
            let mut lits = Vec::new();
            for &(j, a) in &self.rows[i] {
                if self.lb[j] == self.ub[j] {
                    fixed_sum += a * self.lb[j];
                    continue;
                }
                if !self.is_binary(j, &self.lb, &self.ub) || a.abs() < 1e-12 {
                    ok = false;
                    break;
                }
                if scale == 0.0 {
                    scale = a.abs();
                } else if (a.abs() - scale).abs() > 1e-12 * scale {
                    ok = false;
                    break;
                }
                if a > 0.0 {
                    lits.push(2 * j);
                } else {
                    lits.push(2 * j + 1);
                    n_neg += 1;
                }
                if lits.len() > 256 {
                    ok = false;
                    break;
                }
            }
            if !ok || lits.len() < 2 {
                continue;
            }
            let lo = if self.rl[i].is_finite() { (self.rl[i] - fixed_sum) / scale + n_neg as f64 } else { f64::NEG_INFINITY };
            let hi = if self.ru[i].is_finite() { (self.ru[i] - fixed_sum) / scale + n_neg as f64 } else { f64::INFINITY };
            let is_lo_1 = lo.is_finite() && (lo - 1.0).abs() <= 1e-9;
            let is_hi_1 = hi.is_finite() && (hi - 1.0).abs() <= 1e-9;
            let kind = if is_lo_1 && is_hi_1 {
                SetRowKind::Partitioning
            } else if is_hi_1 && (!lo.is_finite() || lo <= 1e-9) {
                SetRowKind::Packing
            } else if is_lo_1 && (!hi.is_finite() || hi >= lits.len() as f64 - 1e-9) {
                SetRowKind::Covering
            } else {
                continue;
            };
            lits.sort_unstable();
            let mut sig = 0u64;
            for &l in &lits {
                sig |= 1u64 << (l & 63);
            }
            set_rows.push(SetRow { row: i, kind, lits, sig });
        }
        if set_rows.is_empty() {
            return Ok((0, 0, Vec::new()));
        }
        let mut lit_rows: Vec<Vec<usize>> = vec![Vec::new(); 2 * n];
        for (idx, sr) in set_rows.iter().enumerate() {
            for &l in &sr.lits {
                lit_rows[l].push(idx);
            }
        }
        let mut alive = vec![true; set_rows.len()];
        let mut dropped = 0usize;
        let mut fixed = 0usize;
        let mut budget: i64 = 5_000_000;
        for idx1 in 0..set_rows.len() {
            if budget <= 0 {
                break;
            }
            if !alive[idx1] {
                continue;
            }
            let Some(&l_min) = set_rows[idx1].lits.iter().min_by_key(|&&l| lit_rows[l].len()) else { continue };
            if lit_rows[l_min].len() > 256 {
                continue;
            }
            let len1 = set_rows[idx1].lits.len();
            let sig1 = set_rows[idx1].sig;
            let kind1 = set_rows[idx1].kind;
            for &idx2 in &lit_rows[l_min] {
                if !alive[idx1] || budget <= 0 {
                    break;
                }
                if idx2 == idx1 || !alive[idx2] {
                    continue;
                }
                let sr2 = &set_rows[idx2];
                if sr2.lits.len() <= len1 || (sig1 & sr2.sig) != sig1 {
                    continue;
                }
                budget -= (len1 + sr2.lits.len()) as i64;
                if !is_sorted_subset(&set_rows[idx1].lits, &sr2.lits) {
                    continue;
                }
                let kind2 = sr2.kind;
                match (kind1, kind2) {
                    (SetRowKind::Packing, SetRowKind::Packing | SetRowKind::Partitioning) => {
                        let r1 = set_rows[idx1].row;
                        self.rl[r1] = f64::NEG_INFINITY;
                        self.ru[r1] = f64::INFINITY;
                        alive[idx1] = false;
                        dropped += 1;
                    }
                    (SetRowKind::Covering | SetRowKind::Partitioning, SetRowKind::Covering) => {
                        let r2 = sr2.row;
                        self.rl[r2] = f64::NEG_INFINITY;
                        self.ru[r2] = f64::INFINITY;
                        alive[idx2] = false;
                        dropped += 1;
                    }
                    (SetRowKind::Covering | SetRowKind::Partitioning, SetRowKind::Packing | SetRowKind::Partitioning) => {
                        // 1 <= sum(S1) <= sum(S2) <= 1 => every literal in S2 \ S1 is 0.
                        let s1 = &set_rows[idx1].lits;
                        let s2 = &set_rows[idx2].lits;
                        let mut p = 0;
                        for &l in s2 {
                            while p < s1.len() && s1[p] < l {
                                p += 1;
                            }
                            if p < s1.len() && s1[p] == l {
                                continue;
                            }
                            let j = l / 2;
                            let val = if l & 1 == 0 { 0.0 } else { 1.0 };
                            if self.lb[j] > val || self.ub[j] < val {
                                return Err(());
                            }
                            if self.lb[j] != self.ub[j] {
                                self.lb[j] = val;
                                self.ub[j] = val;
                                fixed += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let cliques: Vec<(usize, Vec<usize>)> = set_rows
            .into_iter()
            .enumerate()
            .filter(|&(idx, ref sr)| {
                alive[idx] && matches!(sr.kind, SetRowKind::Packing | SetRowKind::Partitioning) && sr.lits.len() <= 128
            })
            .map(|(_, sr)| (sr.row, sr.lits))
            .collect();
        Ok((dropped, fixed, cliques))
    }

    /// Use set-packing/partitioning cliques to tighten row max activities,
    /// dropping newly redundant row sides and strengthening binary coefficients.
    /// Returns `(dropped_sides, coefs_tightened)`.
    fn tighten_with_cliques(&mut self, cliques: &[(usize, Vec<usize>)]) -> (usize, usize) {
        if cliques.is_empty() {
            return (0, 0);
        }
        let n = self.cols.len();
        let mut order: Vec<usize> = (0..cliques.len()).collect();
        order.sort_unstable_by_key(|&ci| std::cmp::Reverse(cliques[ci].1.len()));
        let mut lit_cliques: Vec<Vec<usize>> = vec![Vec::new(); 2 * n];
        for ci in order {
            for &l in &cliques[ci].1 {
                if lit_cliques[l].len() < 16 {
                    lit_cliques[l].push(ci);
                }
            }
        }
        let mut stamp = vec![0u32; cliques.len()];
        let mut cnt = vec![0u32; cliques.len()];
        let mut cur_stamp = 0u32;
        let mut touched: Vec<usize> = Vec::new();
        let mut dropped = 0usize;
        let mut coefs = 0usize;
        let mut budget: i64 = 5_000_000;

        for i in 0..self.rows.len() {
            if budget <= 0 {
                break;
            }
            if self.rows[i].len() < 2 || self.rows[i].len() > 256 {
                continue;
            }
            let (rl, ru) = (self.rl[i], self.ru[i]);
            let (sign, mut rhs) = match (rl.is_finite(), ru.is_finite()) {
                (false, true) => (1.0, ru),
                (true, false) => (-1.0, -rl),
                _ => continue,
            };
            let act = activity(&self.rows[i], &self.lb, &self.ub);
            let (maxact, inf) = if sign > 0.0 { (act.max, act.max_inf) } else { (-act.min, act.min_inf) };
            if inf > 0 {
                continue;
            }
            // Binary terms in row `i`: (pos_in_row, signed_coef, max_act_lit, weight)
            let mut terms: Vec<(usize, f64, usize, f64)> = Vec::new();
            for (k, &(j, a0)) in self.rows[i].iter().enumerate() {
                if self.is_binary(j, &self.lb, &self.ub) && a0 != 0.0 {
                    let a = sign * a0;
                    let lit = if a > 0.0 { 2 * j } else { 2 * j + 1 };
                    terms.push((k, a, lit, a.abs()));
                }
            }
            if terms.len() < 2 {
                continue;
            }
            cur_stamp = cur_stamp.wrapping_add(1);
            if cur_stamp == 0 {
                stamp.fill(0);
                cur_stamp = 1;
            }
            touched.clear();
            for &(_, _, lit, _) in &terms {
                for &ci in &lit_cliques[lit] {
                    let src_row = cliques[ci].0;
                    if src_row == i || (!self.rl[src_row].is_finite() && !self.ru[src_row].is_finite()) {
                        continue;
                    }
                    if stamp[ci] != cur_stamp {
                        stamp[ci] = cur_stamp;
                        cnt[ci] = 1;
                        touched.push(ci);
                    } else {
                        cnt[ci] += 1;
                    }
                }
                budget -= lit_cliques[lit].len() as i64;
            }
            touched.retain(|&ci| cnt[ci] >= 2);
            if touched.is_empty() {
                continue;
            }
            touched.sort_unstable_by_key(|&ci| std::cmp::Reverse(cnt[ci]));
            let mut term_group = vec![usize::MAX; terms.len()];
            let mut groups: Vec<Vec<usize>> = Vec::new();
            let mut total_saving = 0.0;
            for &ci in &touched {
                let c = &cliques[ci].1;
                let mut g: Vec<usize> = Vec::new();
                for (t, &(_, _, lit, _)) in terms.iter().enumerate() {
                    if term_group[t] == usize::MAX && c.binary_search(&lit).is_ok() {
                        g.push(t);
                    }
                }
                if g.len() >= 2 {
                    let gid = groups.len();
                    let (mut sum_w, mut max_w) = (0.0, 0.0f64);
                    for &t in &g {
                        term_group[t] = gid;
                        let w = terms[t].3;
                        sum_w += w;
                        max_w = max_w.max(w);
                    }
                    total_saving += sum_w - max_w;
                    groups.push(g);
                }
            }
            if total_saving <= 1e-9 {
                continue;
            }
            let err = self.tightening_error(i, &act, rhs);
            let mut tight_maxact = maxact - total_saving;
            if tight_maxact <= rhs - err {
                if sign > 0.0 {
                    self.ru[i] = f64::INFINITY;
                } else {
                    self.rl[i] = f64::NEG_INFINITY;
                }
                dropped += 1;
                continue;
            }
            for t in 0..terms.len() {
                let eps = 1e-9 * (1.0 + rhs.abs());
                if tight_maxact <= rhs + eps {
                    break;
                }
                let (k, a, _, w) = terms[t];
                let delta = if term_group[t] == usize::MAX {
                    w
                } else {
                    let g = &groups[term_group[t]];
                    let (mut max1, mut max2) = (0.0f64, 0.0f64);
                    for &u in g {
                        let wu = terms[u].3;
                        if wu >= max1 {
                            max2 = max1;
                            max1 = wu;
                        } else if wu > max2 {
                            max2 = wu;
                        }
                    }
                    if w == max1 { max1 - max2 } else { 0.0 }
                };
                if delta <= 1e-9 {
                    continue;
                }
                let rest = tight_maxact - delta + err;
                if rest >= rhs - 1e-7 * (1.0 + rhs.abs()) {
                    continue;
                }
                let d = rhs - rest;
                let (new_a, new_rhs) = if a > 0.0 {
                    tight_maxact -= d;
                    (a - d, rhs - d)
                } else {
                    (a + d, rhs)
                };
                rhs = new_rhs;
                self.rows[i][k].1 = sign * new_a;
                terms[t].1 = new_a;
                terms[t].3 = new_a.abs();
                coefs += 1;
            }
            if sign > 0.0 {
                self.ru[i] = rhs;
            } else {
                self.rl[i] = -rhs;
            }
        }
        (dropped, coefs)
    }

    /// Extract all 2-literal binary conflicts directly from rows with exactly
    /// two unfixed binary variables, seeding the implication graph in O(nnz)
    /// even when probing hits its work budget.
    fn extract_binary_2var_conflicts(&self, out: &mut Vec<(usize, usize)>) {
        for i in 0..self.rows.len() {
            if !self.rl[i].is_finite() && !self.ru[i].is_finite() {
                continue;
            }
            let mut fixed_sum = 0.0;
            let mut mag = 0.0;
            let mut pair = [(0usize, 0.0f64); 2];
            let mut n_unfixed = 0usize;
            let mut ok = true;
            for &(j, a) in &self.rows[i] {
                if self.lb[j] == self.ub[j] {
                    let term = a * self.lb[j];
                    fixed_sum += term;
                    mag += term.abs();
                    continue;
                }
                if !self.is_binary(j, &self.lb, &self.ub) || n_unfixed == 2 {
                    ok = false;
                    break;
                }
                pair[n_unfixed] = (j, a);
                mag += a.abs();
                n_unfixed += 1;
            }
            if !ok || n_unfixed != 2 {
                continue;
            }
            let (j, a) = pair[0];
            let (k, b) = pair[1];
            let rl = self.rl[i] - fixed_sum;
            let ru = self.ru[i] - fixed_sum;
            let tol = 1e-6 * (1.0 + rl.abs().min(ru.abs()).min(1e6)) + 1e-12 * mag;
            for vj in 0..2usize {
                for vk in 0..2usize {
                    let act = a * vj as f64 + b * vk as f64;
                    if act < rl - tol || act > ru + tol {
                        out.push((2 * j + 1 - vj, 2 * k + 1 - vk));
                    }
                }
            }
        }
    }

    /// Dual fixing; returns the number of fixed columns, or `Err(())` if
    /// infeasible.
    fn dual_fixing(&mut self) -> Result<usize, ()> {
        let mut count = 0;
        for j in 0..self.cols.len() {
            if self.lb[j] > self.ub[j] {
                return Err(());
            }
            if self.lb[j] == self.ub[j] {
                continue;
            }
            let (mut down, mut up) = (0, 0);
            for &(i, p) in &self.cols[j] {
                let a = self.rows[i][p].1;
                let (l_fin, u_fin) = (self.rl[i].is_finite(), self.ru[i].is_finite());
                if (a > 0.0 && l_fin) || (a < 0.0 && u_fin) {
                    down += 1;
                }
                if (a > 0.0 && u_fin) || (a < 0.0 && l_fin) {
                    up += 1;
                }
            }
            let c = self.cost[j];
            if c >= 0.0 && down == 0 && self.lb[j].is_finite() {
                self.ub[j] = self.lb[j];
                count += 1;
            } else if c <= 0.0 && up == 0 && self.ub[j].is_finite() {
                self.lb[j] = self.ub[j];
                count += 1;
            }
        }
        Ok(count)
    }

    /// Probing on binaries; returns the number of tightened bounds, or
    /// `Infeasible`.
    /// Implications found on binaries are reported in `conflicts` as pairs of
    /// literals (`2k` is `x_k = 1`, `2k + 1` is `x_k = 0`) that cannot both
    /// hold.
    fn probe(
        &mut self,
        deadline: Instant,
        work_limit: u64,
        mut conflicts: Option<&mut Vec<(usize, usize)>>,
        mut implications: Option<&mut Vec<Implication>>,
    ) -> Result<usize, ()> {
        let n = self.cols.len();
        let m = self.rows.len();
        let mut cands: Vec<usize> = (0..n).filter(|&j| self.is_binary(j, &self.lb, &self.ub)).collect();
        // most connected first
        cands.sort_by_key(|&j| std::cmp::Reverse(self.cols[j].len()));
        let mut queue = Vec::new();
        let mut in_queue = vec![false; m];
        let mut work = 0u64;
        let mut count = 0;
        let (mut lb0, mut ub0) = (self.lb.clone(), self.ub.clone());
        let (mut lb1, mut ub1) = (self.lb.clone(), self.ub.clone());
        let mut ch0: Vec<usize> = Vec::new();
        let mut ch1: Vec<usize> = Vec::new();
        for (step, &j) in cands.iter().enumerate() {
            if work > work_limit || (step % 16 == 0 && Instant::now() >= deadline) {
                break;
            }
            if !self.is_binary(j, &self.lb, &self.ub) {
                continue;
            }
            let mut results = [Prop::Ok, Prop::Ok];
            for v in 0..2 {
                let (lb, ub, ch) = if v == 0 { (&mut lb0, &mut ub0, &mut ch0) } else { (&mut lb1, &mut ub1, &mut ch1) };
                lb[j] = v as f64;
                ub[j] = v as f64;
                ch.push(j);
                for &(r, _) in &self.cols[j] {
                    if !in_queue[r] {
                        in_queue[r] = true;
                        queue.push(r);
                    }
                }
                // The probing budget also bounds a single probe: on unbounded
                // columns propagation can creep a bound by tiny steps
                // indefinitely, causing unbounded trail growth; stopping early
                // simply derives fewer bounds.
                results[v] = self.propagate(lb, ub, &mut queue, &mut in_queue, Some(ch), &mut work, work_limit);
            }
            let mut fixed_to = None;
            match (&results[0], &results[1]) {
                (Prop::Infeasible, Prop::Infeasible) => return Err(()),
                (Prop::Infeasible, Prop::Ok) => fixed_to = Some(1),
                (Prop::Ok, Prop::Infeasible) => fixed_to = Some(0),
                _ => {}
            }
            let mut tightened: Vec<usize> = Vec::new();
            if let Some(v) = fixed_to {
                // adopt the feasible branch's bounds
                let (lb, ub, ch) = if v == 0 { (&lb0, &ub0, &ch0) } else { (&lb1, &ub1, &ch1) };
                for &k in ch {
                    self.lb[k] = self.lb[k].max(lb[k]);
                    self.ub[k] = self.ub[k].min(ub[k]);
                    tightened.push(k);
                }
                count += 1;
            } else {
                if let Some(cf) = conflicts.as_deref_mut() {
                    // x_j = v implies binary x_k = w: literals (j = v) and
                    // (k = 1 - w) conflict
                    for (v, (lb, ub, ch)) in [(0, (&lb0, &ub0, &ch0)), (1, (&lb1, &ub1, &ch1))] {
                        for &k in ch.iter() {
                            if k != j && self.is_binary(k, &self.lb, &self.ub) && lb[k] == ub[k] {
                                let w = lb[k] as usize;
                                cf.push((2 * j + 1 - v, 2 * k + w));
                            }
                        }
                    }
                }
                if let Some(imp) = implications.as_deref_mut() {
                    // x_j = v implies a tighter bound on a non-binary column
                    for (v, (lb, ub, ch)) in [(0, (&lb0, &ub0, &ch0)), (1, (&lb1, &ub1, &ch1))] {
                        for &k in ch.iter() {
                            if k == j || self.is_binary(k, &self.lb, &self.ub) {
                                continue;
                            }
                            let tol = |b: f64| 1e-6 * (1.0 + b.abs());
                            if ub[k].is_finite() && (!self.ub[k].is_finite() || ub[k] < self.ub[k] - tol(self.ub[k])) {
                                imp.push(Implication { bin: j, val: v == 1, col: k, upper: true, bound: ub[k] });
                            }
                            if lb[k].is_finite() && (!self.lb[k].is_finite() || lb[k] > self.lb[k] + tol(self.lb[k])) {
                                imp.push(Implication { bin: j, val: v == 1, col: k, upper: false, bound: lb[k] });
                            }
                        }
                    }
                }
                // bounds implied by both branches
                for &k in &ch0 {
                    if k == j {
                        continue;
                    }
                    let l = lb0[k].min(lb1[k]);
                    let u = ub0[k].max(ub1[k]);
                    if l.is_finite() && (!self.lb[k].is_finite() || l > self.lb[k] + 1e-6 * (1.0 + self.lb[k].abs())) {
                        self.lb[k] = l;
                        tightened.push(k);
                    }
                    if u.is_finite() && (!self.ub[k].is_finite() || u < self.ub[k] - 1e-6 * (1.0 + self.ub[k].abs())) {
                        self.ub[k] = u;
                        tightened.push(k);
                    }
                }
                count += tightened.len();
            }
            // reset the branch bounds to the (possibly tightened) global ones
            for &k in ch0.iter().chain(&ch1).chain(&tightened) {
                lb0[k] = self.lb[k];
                ub0[k] = self.ub[k];
                lb1[k] = self.lb[k];
                ub1[k] = self.ub[k];
            }
            ch0.clear();
            ch1.clear();
            if !tightened.is_empty() {
                // propagate the global changes
                for &k in &tightened {
                    for &(r, _) in &self.cols[k] {
                        if !in_queue[r] {
                            in_queue[r] = true;
                            queue.push(r);
                        }
                    }
                }
                let (mut lb, mut ub) = (std::mem::take(&mut self.lb), std::mem::take(&mut self.ub));
                let mut ch = Vec::new();
                let r = self.propagate(&mut lb, &mut ub, &mut queue, &mut in_queue, Some(&mut ch), &mut work, work_limit);
                self.lb = lb;
                self.ub = ub;
                if r == Prop::Infeasible {
                    return Err(());
                }
                for &k in &ch {
                    lb0[k] = self.lb[k];
                    ub0[k] = self.ub[k];
                    lb1[k] = self.lb[k];
                    ub1[k] = self.ub[k];
                }
            }
        }
        Ok(count)
    }
}

/// Probing found that binary `bin = val` implies `col <= bound` (`upper`)
/// or `col >= bound` for a non-binary column.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Implication {
    pub bin: usize,
    pub val: bool,
    pub col: usize,
    pub upper: bool,
    pub bound: f64,
}

/// What probing (see [`Work::probe`]) learns within a small work budget:
/// conflicts between binary literals and implied bounds on other columns.
/// Empty if probing finds the model infeasible.
pub(crate) fn probing_info(model: &Problem, deadline: Instant) -> (Vec<(usize, usize)>, Vec<Implication>) {
    let Some(mut w) = Work::new(model) else {
        return (Vec::new(), Vec::new());
    };
    let (mut conf, mut imp) = (Vec::new(), Vec::new());
    if w.tighten_all() == Prop::Infeasible || w.probe(deadline, PROBE_WORK / 2, Some(&mut conf), Some(&mut imp)).is_err() {
        return (Vec::new(), Vec::new());
    }
    conf.sort_unstable();
    conf.dedup();
    (conf, imp)
}

/// Statistics of a MIP presolve run.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct MipPresolveStats {
    pub bounds: usize,
    pub coefs: usize,
    pub dual_fixed: usize,
    pub probed: usize,
}

/// Iterative Tarjan SCC on the binary implication graph built from 2-variable
/// binary rows and probing conflicts `(p, q)` (meaning `p -> q^1` and
/// `q -> p^1`, where `2j` is `x_j = 1` and `2j + 1` is `x_j = 0`).
/// Returns `Err(())` if any binary conflicts with its own negation, else
/// `(equivalences, forced_fixings)`.
#[allow(clippy::type_complexity)]
fn scc_equivalences(
    n: usize,
    conflicts: &[(usize, usize)],
    lb: &[f64],
    ub: &[f64],
    is_int: &[bool],
) -> Result<(Vec<(usize, usize, bool)>, Vec<(usize, f64)>), ()> {
    if conflicts.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let nv = 2 * n;
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for &(p, q) in conflicts {
        if p < nv && q < nv && p != q {
            adj[p].push(q ^ 1);
            adj[q].push(p ^ 1);
        }
    }
    let mut index = vec![u32::MAX; nv];
    let mut low = vec![0u32; nv];
    let mut on_stack = vec![false; nv];
    let mut stack = Vec::new();
    let mut scc = vec![u32::MAX; nv];
    let mut cur_idx = 0u32;
    let mut cur_scc = 0u32;
    let mut call_stack: Vec<(usize, usize)> = Vec::new();

    for start in 0..nv {
        if index[start] != u32::MAX || adj[start].is_empty() {
            continue;
        }
        index[start] = cur_idx;
        low[start] = cur_idx;
        cur_idx += 1;
        stack.push(start);
        on_stack[start] = true;
        call_stack.push((start, 0));
        while let Some((v, ei)) = call_stack.last_mut() {
            let v = *v;
            if *ei < adj[v].len() {
                let w = adj[v][*ei];
                *ei += 1;
                if index[w] == u32::MAX {
                    index[w] = cur_idx;
                    low[w] = cur_idx;
                    cur_idx += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    call_stack.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    low[parent] = low[parent].min(low[v]);
                }
                if low[v] == index[v] {
                    while let Some(w) = stack.pop() {
                        on_stack[w] = false;
                        scc[w] = cur_scc;
                        if w == v {
                            break;
                        }
                    }
                    cur_scc += 1;
                }
            }
        }
    }

    for j in 0..n {
        if scc[2 * j] != u32::MAX && scc[2 * j] == scc[2 * j + 1] {
            return Err(());
        }
    }
    // O(V + E) 2-SAT forced-literal check: if SCC(u) has an edge to SCC(u^1),
    // then every literal l in SCC(u) implies l^1 and must be false.
    let n_scc = cur_scc as usize;
    let mut comp_scc = vec![u32::MAX; n_scc];
    for l in 0..nv {
        if scc[l] != u32::MAX && scc[l ^ 1] != u32::MAX {
            comp_scc[scc[l] as usize] = scc[l ^ 1];
        }
    }
    let mut forced_false_scc = vec![false; n_scc];
    for u in 0..nv {
        let cu = scc[u];
        if cu == u32::MAX {
            continue;
        }
        let target = comp_scc[cu as usize];
        if target == u32::MAX {
            continue;
        }
        for &v in &adj[u] {
            if scc[v] == target {
                forced_false_scc[cu as usize] = true;
                break;
            }
        }
    }
    let mut fixings = Vec::new();
    let mut fixed_col = vec![false; n];
    for j in 0..n {
        if !(is_int[j] && lb[j] == 0.0 && ub[j] == 1.0) {
            continue;
        }
        let f1 = scc[2 * j] != u32::MAX && forced_false_scc[scc[2 * j] as usize];
        let f0 = scc[2 * j + 1] != u32::MAX && forced_false_scc[scc[2 * j + 1] as usize];
        if f1 && f0 {
            return Err(());
        }
        if f1 {
            fixings.push((j, 0.0));
            fixed_col[j] = true;
        } else if f0 {
            fixings.push((j, 1.0));
            fixed_col[j] = true;
        }
    }
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); n_scc];
    for l in 0..nv {
        if scc[l] != u32::MAX {
            let j = l / 2;
            if !fixed_col[j] && is_int[j] && lb[j] == 0.0 && ub[j] == 1.0 {
                groups[scc[l] as usize].push(l);
            }
        }
    }
    let mut equivs = Vec::new();
    let mut seen_col = vec![false; n];
    for g in groups {
        if g.len() < 2 {
            continue;
        }
        let rep = g[0];
        let rj = rep / 2;
        if seen_col[rj] {
            continue;
        }
        seen_col[rj] = true;
        for &l in &g[1..] {
            let k = l / 2;
            if k != rj && !seen_col[k] {
                seen_col[k] = true;
                equivs.push((rj, k, (rep & 1) != (l & 1)));
            }
        }
    }
    Ok((equivs, fixings))
}

impl Work {
    /// Apply 2-SAT forced-literal fixings derived from `conflicts`; returns
    /// the number of newly fixed binaries, or `Err(())` if infeasible.
    fn apply_scc_fixings(&mut self, conflicts: &[(usize, usize)]) -> Result<usize, ()> {
        if conflicts.is_empty() {
            return Ok(0);
        }
        let (_, fixings) = scc_equivalences(self.cols.len(), conflicts, &self.lb, &self.ub, &self.is_int)?;
        let mut fixed = 0usize;
        for (j, v) in fixings {
            if self.lb[j] > v || self.ub[j] < v {
                return Err(());
            }
            if self.lb[j] != self.ub[j] {
                self.lb[j] = v;
                self.ub[j] = v;
                fixed += 1;
            }
        }
        Ok(fixed)
    }

    /// Apply any remaining 2-SAT fixings and return proved binary equivalences.
    #[allow(clippy::type_complexity)]
    fn finish_scc(&mut self, conflicts: &[(usize, usize)]) -> Result<Vec<(usize, usize, bool)>, ()> {
        let (equivs, fixings) = scc_equivalences(self.cols.len(), conflicts, &self.lb, &self.ub, &self.is_int)?;
        for (j, v) in fixings {
            if self.lb[j] > v || self.ub[j] < v {
                return Err(());
            }
            self.lb[j] = v;
            self.ub[j] = v;
        }
        Ok(equivs)
    }

    /// Materialize the tightened problem from `Work` and proved binary
    /// equivalences.
    fn apply_to_problem(
        &self,
        model: &Problem,
        stats: &mut MipPresolveStats,
        equivs: Vec<(usize, usize, bool)>,
        coefs_changed: bool,
        rhs_changed: bool,
    ) -> MipPresolve {
        let mut out = model.clone();
        let mut changed = coefs_changed || rhs_changed || !equivs.is_empty();
        for (j, col) in out.cols.iter_mut().enumerate() {
            if self.lb[j] > col.lb || self.ub[j] < col.ub {
                if self.lb[j] > self.ub[j] {
                    return MipPresolve::Infeasible;
                }
                stats.bounds += 1;
                changed = true;
                col.lb = col.lb.max(self.lb[j]);
                col.ub = col.ub.min(self.ub[j]);
                if col.lb > col.ub {
                    return MipPresolve::Infeasible;
                }
            }
            if coefs_changed {
                for &(i, p) in &self.cols[j] {
                    let a = self.rows[i][p].1;
                    if let Ok(q) = col.coefs.binary_search_by_key(&i, |&(r, _)| r) {
                        col.coefs[q].1 = a;
                    }
                }
            }
        }
        for (i, r) in out.rows.iter_mut().enumerate() {
            r.lb = self.rl[i];
            r.ub = self.ru[i];
        }
        // Emit proved binary equivalences/complements as 2-variable equality rows
        // so LP presolve's integer doubleton substitution eliminates them cleanly.
        for (rj, k, comp) in equivs {
            let mut e = crate::LinExpr::new();
            e.add_term(crate::Var(rj), 1.0);
            if comp {
                e.add_term(crate::Var(k), 1.0);
                out.add_constr(e, 1.0);
            } else {
                e.add_term(crate::Var(k), -1.0);
                out.add_constr(e, 0.0);
            }
        }
        if changed { MipPresolve::Reduced(Box::new(out), *stats) } else { MipPresolve::Unchanged }
    }
}

/// Outcome of MIP presolve.
pub(crate) enum MipPresolve {
    /// No reductions were made (or presolve was skipped).
    Unchanged,
    /// The model was tightened in-place (same variable space).
    Reduced(Box<Problem>, MipPresolveStats),
    /// Presolve proved the model has no integer-feasible solution.
    Infeasible,
}

/// Apply the MIP reductions; returns `Unchanged`, `Reduced`, or `Infeasible`.
#[cfg(test)]
pub(crate) fn presolve(model: &Problem, deadline: Option<Instant>) -> MipPresolve {
    presolve_with_budget(model, deadline, PROBE_WORK)
}

/// Apply the MIP reductions with a custom probing work budget.
pub(crate) fn presolve_with_budget(model: &Problem, deadline: Option<Instant>, probe_work: u64) -> MipPresolve {
    // experiment switch: FEASIBLE_MIP_PRESOLVE lists the enabled reductions
    // (bounds, coefs, dual, probe); unset enables all
    let env = std::env::var("FEASIBLE_MIP_PRESOLVE").ok();
    let on = |f: &str| env.as_deref().is_none_or(|s| s.split(',').any(|x| x == f));
    if !model.has_integers() || !on("bounds") {
        return MipPresolve::Unchanged;
    }
    let Some(mut w) = Work::new(model) else {
        return MipPresolve::Unchanged;
    };
    let mut stats = MipPresolveStats::default();
    if w.mark_primal_implied_integers().is_err() {
        return MipPresolve::Infeasible;
    }
    let (gcd_scaled, gcd_rounded) = match w.tighten_gcd_rows() {
        Ok(r) => r,
        Err(()) => return MipPresolve::Infeasible,
    };
    let mut rhs_changed = gcd_rounded > 0;
    let probe_deadline = Instant::now() + PROBE_TIME;
    let probe_deadline = deadline.map_or(probe_deadline, |d| d.min(probe_deadline));
    let mut probe_conflicts: Vec<(usize, usize)> = Vec::new();
    for round in 0..4 {
        if w.tighten_all() == Prop::Infeasible {
            return MipPresolve::Infeasible;
        }
        let pair_tightened = if round <= 1 && on("bounds") {
            match w.two_row_bound_tightening(200_000) {
                Ok(t) => t,
                Err(()) => return MipPresolve::Infeasible,
            }
        } else {
            0
        };
        let r = w.drop_redundant_sides();
        if r > 0 {
            rhs_changed = true;
        }
        let (set_dropped, set_fixed, cliques) = match w.reduce_set_rows() {
            Ok(res) => res,
            Err(()) => return MipPresolve::Infeasible,
        };
        if set_dropped > 0 {
            rhs_changed = true;
        }
        let (clq_dropped, clq_coefs) = if on("coefs") { w.tighten_with_cliques(&cliques) } else { (0, 0) };
        if clq_dropped > 0 {
            rhs_changed = true;
        }
        stats.coefs += clq_coefs;
        let c = if on("coefs") { w.tighten_coefficients() } else { 0 };
        stats.coefs += c;
        let f = if on("dual") {
            match w.dual_fixing() {
                Ok(f) => f,
                Err(()) => return MipPresolve::Infeasible,
            }
        } else {
            0
        };
        stats.dual_fixed += f;
        let mut scc_fixed = 0usize;
        if round == 0 {
            w.extract_binary_2var_conflicts(&mut probe_conflicts);
            if on("probe") && probe_work > 0 && Instant::now() < probe_deadline {
                match w.probe(probe_deadline, probe_work, Some(&mut probe_conflicts), None) {
                    Ok(p) => stats.probed += p,
                    Err(()) => return MipPresolve::Infeasible,
                }
            }
            match w.apply_scc_fixings(&probe_conflicts) {
                Ok(n) => scc_fixed = n,
                Err(()) => return MipPresolve::Infeasible,
            }
        } else if c + f + set_dropped + set_fixed + clq_dropped + clq_coefs + pair_tightened == 0 {
            break;
        }
        if round == 0 && set_fixed + scc_fixed > 0 {
            stats.probed += scc_fixed;
        }
    }
    if w.tighten_all() == Prop::Infeasible {
        return MipPresolve::Infeasible;
    }
    let Ok(equivs) = w.finish_scc(&probe_conflicts) else {
        return MipPresolve::Infeasible;
    };
    let coefs_changed = stats.coefs > 0 || gcd_scaled > 0;
    w.apply_to_problem(model, &mut stats, equivs, coefs_changed, rhs_changed)
}

/// Mark continuous columns that take integral values in some optimal
/// solution as integer (a restriction that keeps the optimum; the MIP
/// search uses it for cuts and propagation but does not branch on them):
///
/// - primal: the column is in an equality row whose other columns are
///   integer, with coefficients and right-hand side integral multiples of
///   its own coefficient, so it is integral in every feasible solution;
/// - dual: the column is in that one row only (any row type, integral
///   ratios as above) and has integral or infinite bounds. With the
///   integers fixed it is alone in an interval with integral ends, over
///   which its linear cost is optimal at an end (or anywhere).
///
/// Integral columns strengthen the cuts (they can be rounded) and, when
/// they carry the objective, make objective values integral.
pub(crate) fn mark_implied_integers(m: &mut Problem) -> usize {
    let integral_scaled = |v: f64, scale: f64| {
        if !v.is_finite() {
            return true;
        }
        if v.abs() > 1e9 {
            return false;
        }
        let err = (v - v.round()).abs();
        if scale.is_finite() { err * scale.max(1.0) <= 1e-12 } else { err == 0.0 }
    };
    let nrows = m.rows.len();
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nrows];
    for (j, c) in m.cols.iter().enumerate() {
        for &(i, a) in &c.coefs {
            if a != 0.0 {
                rows[i].push((j, a));
            }
        }
    }
    // whether row `i`, divided by the coefficient of column `j`, has
    // integral data on its other (integer) columns and integral bounds
    let fits = |m: &Problem, i: usize, j: usize, a: f64| -> bool {
        let r = &m.rows[i];
        integral_scaled(r.lb / a, 1.0)
            && integral_scaled(r.ub / a, 1.0)
            && rows[i].iter().all(|&(k, b)| {
                k == j || (m.cols[k].integer && integral_scaled(b / a, m.cols[k].lb.abs().max(m.cols[k].ub.abs())))
            })
    };
    let mut marked = 0;
    // repeat: a newly integral column can make further rows qualify
    for _ in 0..3 {
        let mut found = 0;
        for j in 0..m.cols.len() {
            let c = &m.cols[j];
            if c.integer || c.coefs.is_empty() {
                continue;
            }
            let primal = c.coefs.iter().any(|&(i, a)| a != 0.0 && m.rows[i].lb == m.rows[i].ub && fits(m, i, j, a));
            let dual = c.coefs.len() == 1
                && integral_scaled(c.lb, 1.0)
                && integral_scaled(c.ub, 1.0)
                && c.coefs[0].1 != 0.0
                && fits(m, c.coefs[0].0, j, c.coefs[0].1);
            if primal || dual {
                m.cols[j].integer = true;
                found += 1;
            }
        }
        marked += found;
        if found == 0 {
            break;
        }
    }
    marked
}

#[cfg(test)]
mod tests {
    use crate::mip::cuts::tests::{Rng, brute_force, structured_mip};
    use crate::{LinExpr, Model, Sense};

    #[test]
    fn implied_integers() {
        let mut m = Model::new(Sense::Minimize);
        let x: Vec<_> = (0..3).map(|_| m.add_bin_var(0.0)).collect();
        // overflow s >= 3 x0 + 2 x1 + 4 x2 - 5 (dual: one row, integral data)
        let s = m.add_var(0.0.., 1.0);
        m.add_constr(3.0 * x[0] + 2.0 * x[1] + 4.0 * x[2] - s, ..=5.0);
        // t = 2 x0 + x2 (primal: equality); t also appears elsewhere
        let t = m.add_var(0.0..=10.0, 0.0);
        m.add_constr(2.0 * x[0] + x[2] - t, 0.0);
        m.add_constr(LinExpr::from(t) + x[1], ..=20.0);
        // u >= 1.5 x1 - 1: fractional coefficient, not implied integral
        let u = m.add_var(0.0.., 1.0);
        m.add_constr(1.5 * x[1] - u, ..=1.0);
        // v: one row with integral data but a fractional bound
        let v = m.add_var(0.0..=2.5, 1.0);
        m.add_constr(LinExpr::from(x[0]) - v, ..=0.0);
        let mut w = m.prob.clone();
        assert_eq!(super::mark_implied_integers(&mut w), 2);
        assert!(w.is_integer(t) && w.is_integer(s));
        assert!(!w.is_integer(u) && !w.is_integer(v));
    }

    #[test]
    fn presolve_keeps_optimum_and_feasibility() {
        let mut rng = Rng(0x2545f4914f6cdd1d);
        let mut changed = 0;
        for trial in 0..1500 {
            let model = structured_mip(&mut rng, trial % 4);
            let reduced = match super::presolve(&model.prob, None) {
                super::MipPresolve::Reduced(m, _) => *m,
                super::MipPresolve::Infeasible => {
                    let orig =
                        model.solve(&crate::Options { presolve: false, mip_gap: 0.0, ..crate::Options::default() }).unwrap();
                    assert!(
                        matches!(orig, crate::Outcome::Infeasible),
                        "trial {trial}: presolve said infeasible but orig was {orig:?}"
                    );
                    continue;
                }
                super::MipPresolve::Unchanged => continue,
            };
            changed += 1;
            let what = format!("trial {trial}");
            let orig = brute_force(&model.prob);
            let red = brute_force(&reduced);
            match (&orig, &red) {
                (None, None) => {}
                (Some((z0, _)), Some((z1, x1))) => {
                    assert!((z0 - z1).abs() <= 1e-6 * (1.0 + z0.abs()), "{what}: optimum {z0} became {z1}");
                    // a solution of the reduced model solves the original
                    let act = model.eval_activities(x1);
                    for (i, r) in model.prob.rows.iter().enumerate() {
                        assert!(act[i] >= r.lb - 1e-6 && act[i] <= r.ub + 1e-6, "{what}: row {i} violated");
                    }
                    for (j, c) in model.prob.cols.iter().enumerate() {
                        assert!(x1[j] >= c.lb - 1e-6 && x1[j] <= c.ub + 1e-6, "{what}: bound {j} violated");
                    }
                }
                _ => panic!("{what}: feasibility changed: {:?} vs {:?}", orig.map(|o| o.0), red.map(|o| o.0)),
            }
        }
        assert!(changed > 300, "too few presolved models ({changed})");
    }

    #[test]
    fn gcd_and_redundant_side_presolve() {
        // 1) GCD infeasibility: 2*x + 2*y = 3 over integers is infeasible.
        let mut inf = Model::new(Sense::Minimize);
        let x = inf.add_bin_var(1.0);
        let y = inf.add_bin_var(1.0);
        inf.add_constr(2.0 * x + 2.0 * y, 3.0);
        assert!(matches!(super::presolve(&inf.prob, None), super::MipPresolve::Infeasible));

        // 2) GCD normalization + RHS rounding: 4*x + 6*y <= 9 -> 2*x + 3*y <= 4.
        let mut gcd_m = Model::new(Sense::Minimize);
        let a = gcd_m.add_int_var(0.0..=5.0, -1.0);
        let b = gcd_m.add_int_var(0.0..=5.0, -2.0);
        gcd_m.add_constr(4.0 * a + 6.0 * b, ..=9.0);
        let super::MipPresolve::Reduced(red, _) = super::presolve(&gcd_m.prob, None) else {
            panic!("expected GCD reduction");
        };
        assert_eq!(red.rows[0].ub, 4.0);
        assert_eq!(red.cols[0].coefs[0].1, 2.0);
        assert_eq!(red.cols[1].coefs[0].1, 3.0);

        // 3) Redundant row side removal unlocks dual fixing:
        //    min x0 + x1  s.t.  x0 + x1 <= 2 (redundant on [0,1]^2) => both fix to 0.
        let mut dual_m = Model::new(Sense::Minimize);
        let d0 = dual_m.add_bin_var(1.0);
        let d1 = dual_m.add_bin_var(2.0);
        dual_m.add_constr(d0 + d1, ..=2.0);
        let super::MipPresolve::Reduced(red, stats) = super::presolve(&dual_m.prob, None) else {
            panic!("expected redundant-side dual fixing");
        };
        assert!(stats.dual_fixed >= 2);
        assert_eq!(red.cols[0].ub, 0.0);
        assert_eq!(red.cols[1].ub, 0.0);
    }

    #[test]
    fn primal_implied_integer_and_outer_loop_presolve() {
        // 1) Continuous variable `t` equals `x + y` (both binary) -> primal implied integer.
        //    Its bounds [0.2, 1.8] round to [1, 1] without flipping `t.integer`.
        let mut m = Model::new(Sense::Minimize);
        let x = m.add_bin_var(1.0);
        let y = m.add_bin_var(2.0);
        let t = m.add_var(0.2..=1.8, 0.0);
        m.add_constr(x + y - t, 0.0);
        let super::MipPresolve::Reduced(red, _) = super::presolve(&m.prob, None) else {
            panic!("expected primal implied integer bound rounding");
        };
        assert!(!red.is_integer(t));
        assert_eq!(red.cols[t.index()].lb, 1.0);
        assert_eq!(red.cols[t.index()].ub, 1.0);

        // 2) Multi-round MIP <-> LP presolve + chained postsolve:
        //    LP round 1 eliminates continuous `s` via doubleton `s - 2*x = 0`,
        //    turning `s + 2*y <= 3` into `2*x + 2*y <= 3`, which MIP round 2
        //    GCD-tightens to `x + y <= 1`.
        let mut m2 = Model::new(Sense::Maximize);
        let x = m2.add_bin_var(3.0);
        let y = m2.add_bin_var(2.0);
        let s = m2.add_var(0.0..=10.0, 0.0);
        m2.add_constr(s - 2.0 * x, 0.0);
        m2.add_constr(s + 2.0 * y, ..=3.0);
        let out = m2.solve(&crate::Options::default()).unwrap();
        let crate::Outcome::Optimal(sol) = out else {
            panic!("expected optimal, got {out:?}");
        };
        assert!((sol.objective() - 3.0).abs() < 1e-6);
        assert!((sol.value(x) - 1.0).abs() < 1e-6);
        assert!((sol.value(y) - 0.0).abs() < 1e-6);
        assert!((sol.value(s) - 2.0).abs() < 1e-6);
    }

    #[test]
    fn set_subsumption_2sat_and_clique_tightening() {
        // 1) Set-partitioning / packing subsumption:
        //    x0 + x1 = 1 and x0 + x1 + x2 <= 1  =>  x2 = 0.
        let mut m1 = Model::new(Sense::Minimize);
        let x0 = m1.add_bin_var(1.0);
        let x1 = m1.add_bin_var(2.0);
        let x2 = m1.add_bin_var(-5.0);
        m1.add_constr(x0 + x1, 1.0);
        m1.add_constr(x0 + x1 + x2, ..=1.0);
        let super::MipPresolve::Reduced(red, _) = super::presolve_with_budget(&m1.prob, None, 0) else {
            panic!("expected set subsumption fixing");
        };
        assert_eq!(red.cols[x2.index()].ub, 0.0);

        // 2) 2-SAT forced literal without probing (probe_work = 0):
        //    x0 - x1 <= 0 (x0 => x1), x1 - x0 <= 0 (x1 => x0), x0 + x1 <= 1 (x0 => !x1)
        //    => SCC({x0, x1}) has edge to SCC({!x0, !x1}) => x0 = x1 = 0.
        let mut m2 = Model::new(Sense::Minimize);
        let a = m2.add_bin_var(-3.0);
        let b = m2.add_bin_var(-4.0);
        m2.add_constr(a - b, ..=0.0);
        m2.add_constr(b - a, ..=0.0);
        m2.add_constr(a + b, ..=1.0);
        let super::MipPresolve::Reduced(red, _) = super::presolve_with_budget(&m2.prob, None, 0) else {
            panic!("expected 2-SAT forced fixing");
        };
        assert_eq!(red.cols[a.index()].ub, 0.0);
        assert_eq!(red.cols[b.index()].ub, 0.0);

        // 3) Clique-strengthened activity:
        //    x0 + x1 <= 1 makes `10 x0 + 8 x1 <= 11` redundant (max 10 <= 11)
        //    and tightens `10 x0 + 8 x1 + 3 x2 <= 12` (naive max 21, clique max 13).
        let mut m3 = Model::new(Sense::Minimize);
        let c0 = m3.add_bin_var(-1.0);
        let c1 = m3.add_bin_var(-1.0);
        let c2 = m3.add_bin_var(-1.0);
        m3.add_constr(c0 + c1, ..=1.0);
        m3.add_constr(10.0 * c0 + 8.0 * c1, ..=11.0);
        m3.add_constr(10.0 * c0 + 8.0 * c1 + 3.0 * c2, ..=12.0);
        let super::MipPresolve::Reduced(red, stats) = super::presolve_with_budget(&m3.prob, None, 0) else {
            panic!("expected clique tightening");
        };
        assert!(!red.rows[1].ub.is_finite(), "clique-redundant row side should be dropped");
        assert!(stats.coefs > 0, "clique-strengthened coef tightening should fire");
        assert!(red.rows[2].ub < 12.0, "clique-strengthened RHS should shrink");

        // 4) Two-row cancellation bound tightening:
        //    x + y <= 10 and x - y <= 0 on [0, 10]^2 is untouched by single-row
        //    activity propagation, whereas cancelling `y` gives `2*x <= 10 => x <= 5`.
        let mut m4 = Model::new(Sense::Maximize);
        let x = m4.add_int_var(0.0..=10.0, 2.0);
        let y = m4.add_int_var(0.0..=10.0, 0.0);
        m4.add_constr(x + y, ..=10.0);
        m4.add_constr(x - y, ..=0.0);
        let super::MipPresolve::Reduced(red, _) = super::presolve_with_budget(&m4.prob, None, 0) else {
            panic!("expected two-row cancellation bound tightening");
        };
        assert_eq!(red.cols[x.index()].ub, 5.0);
    }
}
