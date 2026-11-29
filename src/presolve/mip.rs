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

use std::time::{Duration, Instant};

use crate::problem::{Problem, Sense};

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
                if nl > lb[j] + 1e-6 * (1.0 + lb[j].abs()) && nl.abs() < 1e9 {
                    lb[j] = nl;
                    tightened = true;
                }
                if nu < ub[j] - 1e-6 * (1.0 + ub[j].abs()) && nu.abs() < 1e9 {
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
        let integral = |v: f64| v.is_finite() && v.abs() <= 1e9 && (v - v.round()).abs() <= 1e-12;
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
                    if a.abs() < 1e-12 || !integral(self.rl[i] / a) {
                        return false;
                    }
                    self.rows[i].iter().all(|&(k, b)| k == j || (self.is_int[k] && integral(b / a)))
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
            // max activity of sign * row
            let (mut maxact, inf) = if sign > 0.0 { (act.max, act.max_inf) } else { (-act.min, act.min_inf) };
            if inf > 0 {
                continue;
            }
            for k in 0..self.rows[i].len() {
                let (j, a0) = self.rows[i][k];
                if !self.is_binary(j, &self.lb, &self.ub) {
                    continue;
                }
                let eps = 1e-9 * (1.0 + rhs.abs());
                if maxact <= rhs + eps {
                    break; // redundant row
                }
                let a = sign * a0;
                let (new_a, new_rhs) = if a > 0.0 {
                    let rest = maxact - a;
                    if rest >= rhs - 1e-7 * (1.0 + rhs.abs()) {
                        continue;
                    }
                    let d = rhs - rest;
                    (a - d, rhs - d)
                } else {
                    let rest = maxact + a;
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
            let exact_int = act.max_inf == 0
                && act.min_inf == 0
                && act.mag < 1e12
                && self.rows[i].iter().all(|&(j, a)| a.fract() == 0.0 && self.lb[j].fract() == 0.0 && self.ub[j].fract() == 0.0);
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
                            if ub[k] < self.ub[k] - tol(self.ub[k]) {
                                imp.push(Implication { bin: j, val: v == 1, col: k, upper: true, bound: ub[k] });
                            }
                            if lb[k] > self.lb[k] + tol(self.lb[k]) {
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
                    if l > self.lb[k] + 1e-6 * (1.0 + self.lb[k].abs()) {
                        self.lb[k] = l;
                        tightened.push(k);
                    }
                    if u < self.ub[k] - 1e-6 * (1.0 + self.ub[k].abs()) {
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

/// Iterative Tarjan SCC on the binary implication graph built from probing
/// conflicts `(p, q)` (meaning `p -> q^1` and `q -> p^1`, where `2j` is
/// `x_j = 1` and `2j + 1` is `x_j = 0`).
/// Returns `Err(())` if any binary conflicts with its own negation, else a list
/// of proved binary equivalences `(rep_col, other_col, complemented)`.
fn scc_equivalences(
    n: usize,
    conflicts: &[(usize, usize)],
    lb: &[f64],
    ub: &[f64],
    is_int: &[bool],
) -> Result<Vec<(usize, usize, bool)>, ()> {
    if conflicts.is_empty() {
        return Ok(Vec::new());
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
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); cur_scc as usize];
    for l in 0..nv {
        if scc[l] != u32::MAX {
            let j = l / 2;
            if is_int[j] && lb[j] == 0.0 && ub[j] == 1.0 {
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
    Ok(equivs)
}

impl Work {
    /// Materialize the tightened problem from `Work` and proved binary
    /// equivalences.
    fn apply_to_problem(
        &self,
        model: &Problem,
        stats: &mut MipPresolveStats,
        probe_conflicts: &[(usize, usize)],
        coefs_changed: bool,
        rhs_changed: bool,
    ) -> MipPresolve {
        let Ok(equivs) = scc_equivalences(self.cols.len(), probe_conflicts, &self.lb, &self.ub, &self.is_int) else {
            return MipPresolve::Infeasible;
        };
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
        let r = w.drop_redundant_sides();
        if r > 0 {
            rhs_changed = true;
        }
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
        if round == 0 && on("probe") && probe_work > 0 && Instant::now() < probe_deadline {
            match w.probe(probe_deadline, probe_work, Some(&mut probe_conflicts), None) {
                Ok(p) => stats.probed += p,
                Err(()) => return MipPresolve::Infeasible,
            }
        } else if c + f == 0 {
            break;
        }
    }
    if w.tighten_all() == Prop::Infeasible {
        return MipPresolve::Infeasible;
    }
    let coefs_changed = stats.coefs > 0 || gcd_scaled > 0;
    w.apply_to_problem(model, &mut stats, &probe_conflicts, coefs_changed, rhs_changed)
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
    let integral = |v: f64| !v.is_finite() || (v.abs() <= 1e9 && (v - v.round()).abs() <= 1e-12);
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
        integral(r.lb / a) && integral(r.ub / a) && rows[i].iter().all(|&(k, b)| k == j || (m.cols[k].integer && integral(b / a)))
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
                && integral(c.lb)
                && integral(c.ub)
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
}
