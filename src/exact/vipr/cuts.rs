//! Root cut certification, big-M row tightening, and split disjunction proofs.

use std::fmt::Write;

use num_traits::{One, Zero};

use super::{Certifier, IntRows, Line, Q, exact_duals, float_duals, fmt, q, retain_mask};
use crate::lp::{LpData, LpStatus, solve_lp};
use crate::problem::Var;
use crate::solution::{BasisStatus as St, Error};

impl Certifier<'_> {
    /// Rounds of certified GMI cuts at the root: each cut comes from the
    /// split `x_j <= k | x_j >= k + 1` of a fractional basic column; on each
    /// side the LP `min alpha x` (with the side's bound) proves
    /// `alpha x >= beta_side` (or the side is infeasible), and unsplitting
    /// gives `alpha x >= min(beta)` without assumptions: exactly valid
    /// whatever the floating-point cut's accuracy. Certified cuts become
    /// rows of the working model.
    /// Coefficient tightening as cuts: in a row `r(x) + c_y y <= b` with a
    /// binary `y` and `c_y < 0` whose rest is at most `M = max r(x) < b -
    /// c_y`, the coefficient can be `b - M`: `r(x) + (b - M) y <= b` (both
    /// sides of the split on `y` hold it). Violated ones, as `>=` cuts.
    fn big_m_cuts(&self, x: &[f64], lb: &[f64], ub: &[f64]) -> Vec<(crate::mip::cuts::Cut, usize)> {
        let mut cuts: Vec<(crate::mip::cuts::Cut, usize)> =
            self.big_m_rows(Some(x), lb, ub).into_iter().map(|(c, y, _, _)| (c, y)).collect();
        cuts.sort_by(|a, b| b.0.efficacy.total_cmp(&a.0.efficacy));
        cuts.truncate(200);
        cuts
    }

    /// The tightenings of `big_m_cuts` (all of them without `x`, else the
    /// violated ones), with their binary, row and side (`1` for `<=`).
    fn big_m_rows(&self, x: Option<&[f64]>, lb: &[f64], ub: &[f64]) -> Vec<(crate::mip::cuts::Cut, usize, usize, f64)> {
        let mut cuts = Vec::new();
        for i in 0..self.model.num_constrs() {
            let (rl, ru) = (self.work.rows[i].lb, self.work.rows[i].ub);
            for (sign, b) in [(1.0, ru), (-1.0, -rl)] {
                if !b.is_finite() {
                    continue;
                }
                let row: Vec<(usize, f64)> = self.rows[i].iter().map(|&(j, a)| (j, sign * a)).collect();
                let maxc = |j: usize, a: f64| if a > 0.0 { a * ub[j] } else { a * lb[j] };
                let total: f64 = row.iter().map(|&(j, a)| maxc(j, a)).sum();
                if !total.is_finite() {
                    continue;
                }
                for &(y, cy) in &row {
                    let binary = self.model.cols[y].integer && lb[y] == 0.0 && ub[y] == 1.0;
                    if !binary || cy >= 0.0 {
                        continue;
                    }
                    let m = total - maxc(y, cy);
                    let tol = 1e-6 * (1.0 + b.abs());
                    if !(m < b - cy - tol && m > b + tol) {
                        continue;
                    }
                    let cy2 = b - m;
                    let act: f64 =
                        x.map_or(f64::INFINITY, |x| row.iter().map(|&(j, a)| if j == y { cy2 * x[j] } else { a * x[j] }).sum());
                    if act <= b + 1e-6 * (1.0 + b.abs()) {
                        continue;
                    }
                    let coefs: Vec<(usize, f64)> = row.iter().map(|&(j, a)| (j, if j == y { -cy2 } else { -a })).collect();
                    let norm = coefs.iter().map(|c| c.1 * c.1).sum::<f64>().sqrt();
                    cuts.push((crate::mip::cuts::Cut { coefs, rhs: -b, efficacy: (act - b) / norm, split: None }, y, i, sign));
                }
            }
        }
        cuts
    }

    /// Presolve-style coefficient tightening, certified: each big-M row
    /// `r(x) + c_y y <= b` that can be tightened (see `big_m_cuts`) is
    /// proven in its tightened form by the split on `y` and replaces the
    /// row in the working model (one tightening per row and side; rows
    /// with both sides finite are left alone).
    pub(super) fn tighten_rows(&mut self) -> Result<(), Error> {
        let lb: Vec<f64> = self.data.lb[self.data.m..].to_vec();
        let ub: Vec<f64> = self.data.ub[self.data.m..].to_vec();
        let mut done = vec![false; self.model.num_constrs()];
        // Defer row mutations until after all splits are certified so `ints`,
        // `data`, `rows_q`, `row_le`/`row_ge`, and caches stay consistent
        // throughout the loop.
        let mut pending: Vec<(usize, usize, f64, f64, usize, Q)> = Vec::new();
        for (cut, y, i, sign) in self.big_m_rows(None, &lb, &ub) {
            let (rl, ru) = (self.work.rows[i].lb, self.work.rows[i].ub);
            if done[i] || (rl.is_finite() && ru.is_finite()) {
                continue;
            }
            let Some((idx, beta)) = self.certify_split(&cut.coefs, &[(y, 1.0)], 0.0, &lb, &ub)? else { continue };
            done[i] = true;
            // the row becomes sign * (-alpha) x <= -beta: only y's
            // coefficient changes (the rest of alpha is the row's)
            let cy = -sign * cut.coefs.iter().find(|e| e.0 == y).expect("y in the cut").1;
            pending.push((i, y, sign, cy, idx, beta));
        }
        if !pending.is_empty() {
            for (i, y, sign, cy, idx, beta) in pending {
                let beta_f = num_traits::ToPrimitive::to_f64(&beta).unwrap_or(f64::NEG_INFINITY);
                for e in &mut self.work.cols[y].coefs {
                    if e.0 == i {
                        e.1 = cy;
                    }
                }
                for e in &mut self.rows[i] {
                    if e.0 == y {
                        e.1 = cy;
                    }
                }
                for e in &mut self.rows_q[i] {
                    if e.0 == y {
                        e.1 = q(cy);
                    }
                }
                // (the LP side a hair looser than the exact one)
                let side = -beta_f + 1e-9 * (1.0 + beta_f.abs());
                if sign > 0.0 {
                    // the "<=" form with the row's coefficients: -alpha x <= -beta
                    let le = self.next_index();
                    self.der.push(Line {
                        name: format!("ct{le}"),
                        sense: 'L',
                        rhs: -beta,
                        coefs: Some(self.rows_q[i].clone()),
                        reason: format!("lin 1 {idx} -1"),
                        refs: vec![idx],
                    });
                    self.work.rows[i].ub = side;
                    self.row_le[i] = Some(le);
                } else {
                    self.work.rows[i].lb = -side;
                    self.row_ge[i] = Some(idx);
                }
            }
            self.ints = IntRows::new(&self.rows_q, self.model);
            self.data = LpData::from_model(&self.work);
            self.invalidate();
        }
        Ok(())
    }

    /// Domain propagation on the original rows: whenever a row and the
    /// other columns' bounds imply a tighter bound for a column (or one
    /// where it has none), the bound is derived exactly (a `lin`
    /// combination of the row and those bounds, rounded for integer
    /// columns) and replaces the column's bound in the working model.
    /// Tight bounds strengthen the LPs and the cuts, and give float duals'
    /// tiny mismatches a bound to be absorbed by.
    pub(super) fn propagate_bounds(&mut self) {
        let n = self.n();
        let m0 = self.model.num_constrs();
        let mut lo: Vec<f64> = self.work.cols.iter().map(|c| c.lb).collect();
        let mut up: Vec<f64> = self.work.cols.iter().map(|c| c.ub).collect();
        let mut changed_any = false;
        for _pass in 0..10 {
            let mut changed = false;
            for i in 0..m0 {
                let (rl, ru) = (self.work.rows[i].lb, self.work.rows[i].ub);
                let row = self.rows[i].clone();
                // activity bounds: finite part and number of infinite terms
                let (mut mn, mut mn_inf, mut mx, mut mx_inf) = (0.0, 0, 0.0, 0);
                let cmin = |j: usize, a: f64, lo: &[f64], up: &[f64]| if a > 0.0 { a * lo[j] } else { a * up[j] };
                let cmax = |j: usize, a: f64, lo: &[f64], up: &[f64]| if a > 0.0 { a * up[j] } else { a * lo[j] };
                for &(j, a) in &row {
                    let (c1, c2) = (cmin(j, a, &lo, &up), cmax(j, a, &lo, &up));
                    if c1.is_finite() {
                        mn += c1
                    } else {
                        mn_inf += 1
                    }
                    if c2.is_finite() { mx += c2 } else { mx_inf += 1 }
                }
                for &(j, a) in &row {
                    // a x_j <= ru - min(rest), a x_j >= rl - max(rest)
                    let (c1, c2) = (cmin(j, a, &lo, &up), cmax(j, a, &lo, &up));
                    let rest_min = match (c1.is_finite(), mn_inf) {
                        (true, 0) => Some(mn - c1),
                        (false, 1) => Some(mn),
                        _ => None,
                    };
                    let rest_max = match (c2.is_finite(), mx_inf) {
                        (true, 0) => Some(mx - c2),
                        (false, 1) => Some(mx),
                        _ => None,
                    };
                    let mut cands: Vec<(bool, f64)> = Vec::new();
                    if let (true, Some(r)) = (ru.is_finite(), rest_min) {
                        cands.push((a > 0.0, (ru - r) / a));
                    }
                    if let (true, Some(r)) = (rl.is_finite(), rest_max) {
                        cands.push((a < 0.0, (rl - r) / a));
                    }
                    for (upper, v) in cands {
                        let int = self.model.cols[j].integer;
                        let cur = if upper { up[j] } else { lo[j] };
                        let v = if !int {
                            v
                        } else if upper {
                            (v + 1e-6).floor()
                        } else {
                            (v - 1e-6).ceil()
                        };
                        // a clear improvement (continuous: 0.1% of the
                        // value), not crossing the other bound
                        let gain = if upper { cur - v } else { v - cur };
                        let need = if int { 0.5 } else { 1e-3 * v.abs().max(1.0) };
                        let other = if upper { lo[j] } else { up[j] };
                        if !(gain > need) || (upper && v < other - 1e-9) || (!upper && v > other + 1e-9) {
                            continue;
                        }
                        if let Some(b) = self.derive_bound(i, j, a, upper) {
                            if (upper && b < lo[j]) || (!upper && b > up[j]) {
                                continue;
                            }
                            if upper {
                                up[j] = b
                            } else {
                                lo[j] = b
                            }
                            changed = true;
                        }
                    }
                }
            }
            changed_any |= changed;
            if !changed {
                break;
            }
        }
        if self.opts.verbose {
            let tightened = (0..n).filter(|&j| lo[j] > self.work.cols[j].lb || up[j] < self.work.cols[j].ub).count();
            eprintln!("certificate: propagation tightened {tightened} columns' bounds");
        }
        if changed_any {
            for j in 0..n {
                if lo[j] <= up[j] {
                    self.work.set_bounds(Var(j), (lo[j], up[j]));
                }
            }
            self.data = LpData::from_model(&self.work);
            self.invalidate();
        }
    }

    /// Round fractional bounds of integer columns inwards, each as a deduction. The search
    /// splits at integers: a column in `[-0.7, 5.7]` was split below its last integer again
    /// and again, or ended at a node whose LP value no integer point has. Returns the
    /// derived absurdity if a column has no integer left.
    pub(super) fn round_integer_bounds(&mut self) -> Option<usize> {
        let one = Q::one();
        let mut changed = false;
        for j in 0..self.n() {
            if !self.model.cols[j].integer {
                continue;
            }
            let (mut l, mut u) = (self.work.cols[j].lb, self.work.cols[j].ub);
            for upper in [false, true] {
                let Some(from) = (if upper { self.gup[j] } else { self.glo[j] }) else { continue };
                let v = if upper { &mut u } else { &mut l };
                if v.fract() == 0.0 {
                    continue;
                }
                *v = if upper { v.floor() } else { v.ceil() };
                let idx = self.next_index();
                self.der.push(Line {
                    name: format!("ir{idx}"),
                    sense: if upper { 'L' } else { 'G' },
                    rhs: q(*v),
                    coefs: Some(vec![(j, one.clone())]),
                    reason: format!("rnd 1 {from} 1"),
                    refs: vec![from],
                });
                *(if upper { &mut self.gup[j] } else { &mut self.glo[j] }) = Some(idx);
                changed = true;
            }
            if l > u
                && let (Some(lo), Some(up)) = (self.glo[j], self.gup[j])
            {
                let idx = self.next_index();
                self.der.push(Line {
                    name: format!("ix{idx}"),
                    sense: 'G',
                    rhs: q(l) - q(u),
                    coefs: Some(vec![]),
                    reason: format!("lin 2 {lo} 1 {up} -1"),
                    refs: vec![lo, up],
                });
                return Some(idx);
            }
            self.work.set_bounds(Var(j), (l, u));
        }
        if changed {
            self.data = LpData::from_model(&self.work);
            self.invalidate();
        }
        None
    }

    /// Certified root binary probing: screen unfixed binary columns via fast
    /// linear row propagation, and when fixing `x_y = 0` or `x_y = 1` is
    /// propagation-infeasible, certify the opposite fixing (`x_y >= 1` or
    /// `x_y <= 0`) in VIPR via `asm` + Farkas + `uns`, then cascade via
    /// `propagate_bounds`.
    pub(super) fn probe_binaries(&mut self) -> Result<(), Error> {
        let n = self.n();
        let mut lb: Vec<f64> = self.work.cols.iter().map(|c| c.lb).collect();
        let mut ub: Vec<f64> = self.work.cols.iter().map(|c| c.ub).collect();
        let mut cands: Vec<(usize, usize)> = (0..n)
            .filter(|&j| self.model.cols[j].integer && lb[j] == 0.0 && ub[j] == 1.0 && !self.work.cols[j].coefs.is_empty())
            .map(|j| (self.work.cols[j].coefs.len(), j))
            .collect();
        if cands.is_empty() {
            return Ok(());
        }
        cands.sort_unstable_by(|a, b| b.cmp(a));
        cands.truncate(64);

        let mut trial_lb = vec![0.0; n];
        let mut trial_ub = vec![0.0; n];
        let mut any_fixed = false;
        for &(_, y) in &cands {
            if self.deadline.is_some_and(|d| crate::time::Instant::now() >= d) || self.params.interrupted() {
                break;
            }
            if lb[y] >= ub[y] {
                continue;
            }
            // Screen `y = 0`: if infeasible under propagation, certify `y >= 1`.
            trial_lb.copy_from_slice(&lb);
            trial_ub.copy_from_slice(&ub);
            trial_ub[y] = 0.0;
            if !crate::presolve::mip::propagate_linear_rows(&self.work, &self.rows, &mut trial_lb, &mut trial_ub, 6)
                && let Some((idx, beta)) = self.certify_split(&[(y, 1.0)], &[(y, 1.0)], 0.0, &lb, &ub)?
                && beta >= Q::one()
            {
                self.glo[y] = Some(idx);
                lb[y] = 1.0;
                self.work.set_bounds(Var(y), (1.0, ub[y]));
                self.data = LpData::from_model(&self.work);
                self.invalidate();
                any_fixed = true;
                continue;
            }
            // Screen `y = 1`: if infeasible under propagation, certify `y <= 0`.
            trial_lb.copy_from_slice(&lb);
            trial_ub.copy_from_slice(&ub);
            trial_lb[y] = 1.0;
            if !crate::presolve::mip::propagate_linear_rows(&self.work, &self.rows, &mut trial_lb, &mut trial_ub, 6)
                && let Some((idx, beta)) = self.certify_split(&[(y, -1.0)], &[(y, 1.0)], 0.0, &lb, &ub)?
                && beta >= Q::zero()
            {
                let le = self.next_index();
                self.der.push(Line {
                    name: format!("prb{le}"),
                    sense: 'L',
                    rhs: -beta,
                    coefs: Some(vec![(y, Q::one())]),
                    reason: format!("lin 1 {idx} -1"),
                    refs: vec![idx],
                });
                self.gup[y] = Some(le);
                ub[y] = 0.0;
                self.work.set_bounds(Var(y), (lb[y], 0.0));
                self.data = LpData::from_model(&self.work);
                self.invalidate();
                any_fixed = true;
            }
        }
        if any_fixed {
            self.propagate_bounds();
        }
        Ok(())
    }

    /// Derive the bound of column `j` implied by row `i` (coefficient `a`)
    /// and the other columns' bounds (rounded for an integer column);
    /// records it as the column's bound and returns it as a float no
    /// tighter than the exact value. `None` if a needed bound is missing.
    fn derive_bound(&mut self, i: usize, j: usize, a: f64, upper: bool) -> Option<f64> {
        let one = Q::one();
        let n = self.n();
        // t = -e_j (upper: -x_j >= beta) or e_j (lower), y_i = t_j / a
        let mut t = vec![Q::zero(); n];
        t[j] = if upper { -one.clone() } else { one.clone() };
        let mut y = vec![Q::zero(); i + 1];
        y[i] = &t[j] / q(a);
        let (pairs, beta) = self.derive(&t, &y, &[], &[])?;
        // upper: -x_j >= beta, written as x_j <= -beta with the multipliers
        // negated (a "<=" combination)
        let (sense, mut rhs) = if upper { ('L', -beta) } else { ('G', beta) };
        let idx = self.next_index();
        let mut reason = format!("lin {}", pairs.len());
        for (k, l) in &pairs {
            let _ = if upper { write!(reason, " {k} {}", fmt(&-l)) } else { write!(reason, " {k} {}", fmt(l)) };
        }
        self.der.push(Line {
            name: format!("ib{idx}"),
            sense,
            rhs: rhs.clone(),
            coefs: Some(vec![(j, one.clone())]),
            reason,
            refs: pairs.iter().map(|p| p.0).collect(),
        });
        let mut last = idx;
        if self.model.cols[j].integer && !rhs.is_integer() {
            rhs = if upper { rhs.floor() } else { rhs.ceil() };
            last = self.next_index();
            self.der.push(Line {
                name: format!("ibr{last}"),
                sense,
                rhs: rhs.clone(),
                coefs: Some(vec![(j, one)]),
                reason: format!("rnd 1 {idx} 1"),
                refs: vec![idx],
            });
        }
        let current = if upper { self.gup[j] } else { self.glo[j] };
        if current.is_some_and(|c| if upper { self.line_rhs(c) <= &rhs } else { self.line_rhs(c) >= &rhs }) {
            return None; // (round-off: no better than the bound in place)
        }
        if upper {
            self.gup[j] = Some(last)
        } else {
            self.glo[j] = Some(last)
        }
        let f = num_traits::ToPrimitive::to_f64(&rhs)?;
        if !f.is_finite() {
            return None;
        }
        // (a float no tighter than the exact bound, even when |rhs| >= 2^53)
        let slack = if rhs.is_integer() && f.abs() < 9_007_199_254_740_992.0 { 0.0 } else { 1e-9 * (1.0 + f.abs()) };
        let out = if upper { f + slack } else { f - slack };
        out.is_finite().then_some(out)
    }

    pub(super) fn root_cuts(&mut self, rounds: usize, target: Option<f64>) -> Result<(), Error> {
        let started = crate::time::Instant::now();
        if !self.model.has_integers() {
            return Ok(());
        }
        let is_int: Vec<bool> = self.model.cols.iter().map(|c| c.integer).collect();
        let mut last_obj = f64::NEG_INFINITY;
        let mut first_obj = f64::NEG_INFINITY;
        let mut weak = 0;
        // rounds each row has not been binding
        let mut age: Vec<u32> = Vec::new();
        // network structure for cutset cuts (original rows, current bounds)
        let multi = crate::mip::cuts::MultiNetwork::from_model(self.model, &self.data.lb[self.data.m..]);
        for round in 0..rounds {
            if self.deadline.is_some_and(|d| crate::time::Instant::now() >= d) {
                return Err(Error::Unsupported("certificate: time limit reached before the proof was complete".into()));
            }
            if self.opts.interrupt.as_ref().is_some_and(|i| i.is_triggered()) {
                return Err(Error::Unsupported("certificate: interrupted before the proof was complete".into()));
            }
            let lb: Vec<f64> = self.data.lb[self.data.m..].to_vec();
            let ub: Vec<f64> = self.data.ub[self.data.m..].to_vec();
            // (numerical trouble just ends the cut rounds)
            let mut r = match solve_lp(&self.data, &self.params, Some((&lb, &ub)), None, f64::INFINITY) {
                Ok(r) if r.status == LpStatus::Optimal => r,
                r => {
                    if self.opts.verbose {
                        eprintln!("certificate: cut rounds end: LP {:?}", r.map(|r| r.status));
                    }
                    break;
                }
            };
            // stop when the bound stops moving, after 3 weak rounds in a row
            // (each gaining under 5% of the gap to the target, or 0.1% of
            // the progress so far without one), or out of time
            let weak_round = first_obj.is_finite()
                && match target {
                    Some(t) => r.obj - last_obj < 5e-2 * (t - first_obj).max(0.0),
                    None => r.obj - last_obj < 1e-3 * (r.obj - first_obj),
                };
            weak = if weak_round { weak + 1 } else { 0 };
            if r.obj <= last_obj + 1e-7 * (1.0 + r.obj.abs())
                || weak >= 3
                || target.is_some_and(|t| r.obj >= t)
                || started.elapsed() > self.cut_budget
            {
                if self.opts.verbose {
                    let why = if target.is_some_and(|t| r.obj >= t) {
                        "reaches the target"
                    } else if started.elapsed() > self.cut_budget {
                        "out of time"
                    } else {
                        "stalls"
                    };
                    eprintln!("certificate: cut rounds end: LP bound {:.6} {why}", r.obj);
                }
                break;
            }
            if !first_obj.is_finite() {
                first_obj = r.obj;
            }
            last_obj = r.obj;
            // cut rows whose slack is basic do not bind: drop them from the
            // LP (their derivations stay in the certificate); the basis
            // stays optimal without them
            // (after 3 rounds in a row without binding)
            let m0 = self.model.num_constrs();
            age.resize(self.data.m, 0);
            for (i, a) in age.iter_mut().enumerate() {
                *a = if r.stat[i] == St::Basic { *a + 1 } else { 0 };
            }
            let keep: Vec<bool> = (0..self.data.m).map(|i| i < m0 || age[i] < 3).collect();
            if keep.iter().any(|k| !k) {
                retain_mask(&mut age, &keep);
                // (rows come first in the LP's vectors; every column is kept)
                let all: Vec<bool> = keep.iter().copied().chain(std::iter::repeat_n(true, self.n())).collect();
                retain_mask(&mut r.stat, &all);
                retain_mask(&mut r.x, &all);
                self.drop_rows(&keep);
            }
            let m = self.data.m;
            let x: Vec<f64> = r.x[m..].to_vec();
            self.round_basis = Some(r.stat.clone());
            let cuts = {
                let mut eng = crate::lp::engine::Engine::new(
                    &self.data,
                    &self.params,
                    crate::lp::lu::LuFactor::new(),
                    Some((&lb, &ub)),
                    Some(&r.stat),
                );
                eng.init_tableau();
                crate::mip::cuts::gmi_splits_from_engine(&mut eng, &self.data, &self.data.lb, &self.data.ub, &is_int, &x, 100)
            };
            // certified against this round's model, added after the round
            // implied bound cuts split on their binary (at 0 | 1)
            let lbm: Vec<f64> = lb.clone();
            let ubm: Vec<f64> = ub.clone();
            let n_gmi = cuts.len();
            // (cut, split pi x <= k | >= k + 1)
            let cuts: Vec<(crate::mip::cuts::Cut, Vec<(usize, f64)>, f64)> =
                cuts.into_iter()
                    .map(|(mut c, j)| match c.split.take() {
                        Some((pi, k)) => (c, pi, k),
                        None => (c, vec![(j, 1.0)], x[j].floor()),
                    })
                    .chain(
                        crate::mip::cuts::implied_bound_cuts_with_split(&self.work, &x, &lbm, &ubm, 100)
                            .into_iter()
                            .map(|(c, z)| (c, vec![(z, 1.0)], 0.0)),
                    )
                    .chain(self.big_m_cuts(&x, &lbm, &ubm).into_iter().map(|(c, y)| (c, vec![(y, 1.0)], 0.0)))
                    .chain(
                        crate::mip::cuts::mir_cuts(&self.work, &x, &lbm, &ubm, 150)
                            .into_iter()
                            .chain(multi.as_ref().map_or_else(Vec::new, |net| {
                                crate::mip::cuts::cutset_mir_cuts(net, &x, &lbm, &ubm, &is_int, 100)
                            }))
                            .filter_map(|mut c| {
                                let (pi, k) = c.split.take()?;
                                Some((c, pi, k))
                            }),
                    )
                    .collect();
            let mut pending: Vec<(Vec<(usize, f64)>, usize, f64)> = Vec::new();
            let (tried, mut general) = (cuts.len(), 0);
            let presolved = self.presolve_split_lps(&cuts, &x, &lb, &ub);
            for ((cut, pi, k), pre_lps) in cuts.into_iter().zip(presolved) {
                if self.deadline.is_some_and(|d| crate::time::Instant::now() >= d) {
                    return Err(Error::Unsupported("certificate: time limit reached before the proof was complete".into()));
                }
                if self.opts.interrupt.as_ref().is_some_and(|i| i.is_triggered()) {
                    return Err(Error::Unsupported("certificate: interrupted before the proof was complete".into()));
                }
                let Some(lps) = pre_lps else { continue };
                let Some((idx, rhs)) = self.certify_split_with(&cut.coefs, &pi, k, &lb, &ub, Some(lps))? else { continue };
                // keep only cuts that still cut off the LP point
                let act: f64 = cut.coefs.iter().map(|&(jj, a)| a * x[jj]).sum();
                let rhs_f = num_traits::ToPrimitive::to_f64(&rhs).unwrap_or(f64::NEG_INFINITY);
                if rhs_f <= act + 1e-6 * (1.0 + act.abs()) {
                    continue;
                }
                general += usize::from(pi.len() > 1);
                pending.push((cut.coefs, idx, rhs_f));
            }
            if self.opts.verbose {
                eprintln!(
                    "certificate: cut round {round}: LP bound {:.6}, {} of {tried} cuts certified ({n_gmi} GMI tried, {general} on general splits)",
                    r.obj,
                    pending.len()
                );
            }
            if pending.is_empty() {
                break;
            }
            for (coefs, idx, rhs_f) in pending {
                // the LP row gets a bound just below the exact one (weaker is
                // safe); proofs refer to the exact derived constraint
                let e: crate::LinExpr = coefs.iter().map(|&(jj, a)| a * Var(jj)).sum();
                self.work.add_constr(e, (rhs_f - 1e-9 * (1.0 + rhs_f.abs()), f64::INFINITY));
                self.rows_q.push(coefs.iter().map(|&(j, a)| (j, q(a))).collect());
                self.rows.push(coefs);
                self.ints_push_last();
                self.row_ge.push(Some(idx));
                self.row_le.push(None);
                self.row_eq.push(false);
            }
            self.data = LpData::from_model(&self.work);
            self.invalidate();
        }
        self.round_basis = None;
        Ok(())
    }

    /// Certify `alpha x >= beta` from the split of column `j` at `k` (see
    /// `root_cuts`); returns the derived constraint and its exact `beta`.
    /// The split is `pi x <= k | pi x >= k + 1` (integer `pi` on integer
    /// columns, integer `k`): a single column is split by its bounds,
    /// anything else by a temporary row of the working model.
    /// Evaluate `(down_lp, up_lp)` for all candidate root splits concurrently
    /// across worker threads, discarding splits whose float LP bound cannot cut
    /// off `x` before emitting any `DER` lines.
    #[allow(clippy::type_complexity)]
    fn presolve_split_lps(
        &self,
        cuts: &[(crate::mip::cuts::Cut, Vec<(usize, f64)>, f64)],
        x: &[f64],
        lb: &[f64],
        ub: &[f64],
    ) -> Vec<Option<[crate::lp::LpResult; 2]>> {
        let len = cuts.len();
        if len == 0 {
            return Vec::new();
        }
        let data = &self.data;
        let model = self.model;
        let deadline = self.deadline;
        let params = &self.params;
        let round_basis = self.round_basis.as_deref();
        let eval_one = |(cut, pi, k_ref): &(crate::mip::cuts::Cut, Vec<(usize, f64)>, f64)| -> Option<[crate::lp::LpResult; 2]> {
            let k = *k_ref;
            if !k.is_finite()
                || k.abs() >= 9_007_199_254_740_992.0
                || pi.iter().any(|&(j, p)| !model.cols[j].integer || p.fract() != 0.0)
                || k.fract() != 0.0
            {
                return None;
            }
            if deadline.is_some_and(|d| crate::time::Instant::now() >= d) || params.interrupted() {
                return None;
            }
            let unit = match pi.as_slice() {
                [(j, p)] if *p == 1.0 => Some(*j),
                _ => None,
            };
            let mut p_worker = params.clone();
            p_worker.threads = 1;
            let eval_side = |up: bool| -> Option<crate::lp::LpResult> {
                let (mut l2, mut u2) = (lb.to_vec(), ub.to_vec());
                let (mut sd, basis) = match unit {
                    Some(j) => {
                        if up {
                            l2[j] = k + 1.0;
                        } else {
                            u2[j] = k;
                        }
                        let b = round_basis.filter(|b| b.len() == data.m + data.n).map(ToOwned::to_owned);
                        (data.clone(), b)
                    }
                    None => {
                        let (cols, vals): (Vec<usize>, Vec<f64>) = pi.iter().copied().unzip();
                        let (rl, ru) = if up { (k + 1.0, f64::INFINITY) } else { (f64::NEG_INFINITY, k) };
                        let sd = LpData::with_rows(data, std::iter::once((&cols[..], &vals[..], rl, ru)));
                        let mut b = round_basis.filter(|b| b.len() == data.m + data.n).map(ToOwned::to_owned);
                        if let Some(bv) = &mut b {
                            bv.insert(data.m, St::Basic);
                        }
                        (sd, b)
                    }
                };
                sd.sign = 1.0;
                sd.c.fill(0.0);
                for &(jj, a) in &cut.coefs {
                    sd.c[sd.m + jj] = a;
                }
                match solve_lp(&sd, &p_worker, Some((&l2, &u2)), basis.as_deref(), f64::INFINITY) {
                    Ok(r) => Some(r),
                    Err(_) if basis.is_some() => solve_lp(&sd, &p_worker, Some((&l2, &u2)), None, f64::INFINITY).ok(),
                    Err(_) => None,
                }
            };
            let r0 = eval_side(false)?;
            let r1 = eval_side(true)?;
            let act: f64 = cut.coefs.iter().map(|&(jj, a)| a * x[jj]).sum();
            let b0 = match r0.status {
                LpStatus::Optimal => r0.obj,
                LpStatus::Infeasible => f64::INFINITY,
                _ => return None,
            };
            let b1 = match r1.status {
                LpStatus::Optimal => r1.obj,
                LpStatus::Infeasible => f64::INFINITY,
                _ => return None,
            };
            if b0.min(b1) <= act + 5e-7 * (1.0 + act.abs()) {
                return None;
            }
            Some([r0, r1])
        };

        let nt = crate::time::worker_threads(self.opts.threads, 8);
        if nt <= 1 || len < 4 {
            return cuts.iter().map(eval_one).collect();
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let out: Vec<std::sync::Mutex<Option<[crate::lp::LpResult; 2]>>> =
            (0..len).map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|s| {
            for _ in 0..nt.min(len) {
                s.spawn(|| {
                    loop {
                        let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= len {
                            break;
                        }
                        let res = eval_one(&cuts[idx]);
                        *out[idx].lock().unwrap() = res;
                    }
                });
            }
        });
        out.into_iter().map(|m| m.into_inner().unwrap()).collect()
    }

    fn certify_split(
        &mut self,
        alpha: &[(usize, f64)],
        pi: &[(usize, f64)],
        k: f64,
        lb: &[f64],
        ub: &[f64],
    ) -> Result<Option<(usize, Q)>, Error> {
        self.certify_split_with(alpha, pi, k, lb, ub, None)
    }

    fn certify_split_with(
        &mut self,
        alpha: &[(usize, f64)],
        pi: &[(usize, f64)],
        k: f64,
        lb: &[f64],
        ub: &[f64],
        pre_lps: Option<[crate::lp::LpResult; 2]>,
    ) -> Result<Option<(usize, Q)>, Error> {
        if !k.is_finite()
            || k.abs() >= 9_007_199_254_740_992.0
            || pi.iter().any(|&(j, p)| !self.model.cols[j].integer || p.fract() != 0.0)
            || k.fract() != 0.0
        {
            return Ok(None);
        }
        let unit = match pi {
            [(j, p)] if *p == 1.0 => Some(*j),
            _ => None,
        };
        let coefs: Vec<(usize, Q)> = alpha.iter().map(|&(jj, a)| (jj, q(a))).collect();
        let mut t = vec![Q::zero(); self.n()];
        for (jj, a) in &coefs {
            t[*jj] = a.clone();
        }
        // per side: (derived constraint, assumption, proven beta or None if
        // the side is infeasible)
        let mut pre_iter = pre_lps.map(IntoIterator::into_iter);
        let mut sides: Vec<(usize, usize, Option<Q>)> = Vec::new();
        for up in [false, true] {
            let a_idx = self.next_index();
            let (sense, rhs) = if up { ('G', q(k) + Q::one()) } else { ('L', q(k)) };
            self.der.push(Line {
                name: format!("s{a_idx}"),
                sense,
                rhs,
                coefs: Some(pi.iter().map(|&(j, p)| (j, q(p))).collect()),
                reason: "asm".into(),
                refs: vec![],
            });
            let (mut l2, mut u2) = (lb.to_vec(), ub.to_vec());
            let (mut asm_lo, mut asm_up) = (Vec::new(), Vec::new());
            let saved = match unit {
                Some(j) if up => {
                    l2[j] = k + 1.0;
                    asm_lo.push((j, a_idx));
                    None
                }
                Some(j) => {
                    u2[j] = k;
                    asm_up.push((j, a_idx));
                    None
                }
                None => Some(self.push_temp_row(pi, if up { (k + 1.0, f64::INFINITY) } else { (f64::NEG_INFINITY, k) }, a_idx)),
            };
            let pre_r = pre_iter.as_mut().and_then(Iterator::next);
            let side = self.prove_side(alpha, &coefs, &t, &l2, &u2, &asm_lo, &asm_up, pre_r);
            if let Some(saved) = saved {
                self.pop_temp_row(saved);
            }
            match side? {
                Some((d, beta)) => sides.push((d, a_idx, beta)),
                None => return Ok(None),
            }
        }
        self.finish_split(sides, coefs)
    }

    /// One side of a split: `alpha x >= beta` (`Some(beta)`) or an
    /// absurdity (`None`) under the side's assumption, from the LP
    /// `min alpha x` over the working model; `Ok(None)` if not proven.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn prove_side(
        &mut self,
        alpha: &[(usize, f64)],
        coefs: &[(usize, Q)],
        t: &[Q],
        l2: &[f64],
        u2: &[f64],
        asm_lo: &[(usize, usize)],
        asm_up: &[(usize, usize)],
        pre_res: Option<crate::lp::LpResult>,
    ) -> Result<Option<(usize, Option<Q>)>, Error> {
        // the working LP with objective alpha (unscaled data: plain costs),
        // warm started from the round's basis when the rows are the same
        let sd_m = self.data.m;
        let r = if let Some(pr) = pre_res {
            pr
        } else {
            let mut sd = self.data.clone();
            sd.sign = 1.0;
            sd.c.fill(0.0);
            for &(jj, a) in alpha {
                sd.c[sd.m + jj] = a;
            }
            let basis = self.round_basis.as_deref().filter(|b| b.len() == sd.m + sd.n);
            match solve_lp(&sd, &self.params, Some((l2, u2)), basis, f64::INFINITY) {
                Ok(r) => r,
                Err(_) if basis.is_some() => match solve_lp(&sd, &self.params, Some((l2, u2)), None, f64::INFINITY) {
                    Ok(r) => r,
                    Err(_) => return Ok(None),
                },
                Err(_) => return Ok(None),
            }
        };
        match r.status {
            LpStatus::Infeasible => Ok(Some((self.leaf_infeasible(l2, u2, asm_lo, asm_up, None)?, None))),
            LpStatus::Optimal => {
                // the side's bound: float duals (the better of the two sign
                // conventions), else exact basis duals
                let mut found = float_duals(&r.d[..sd_m], 32)
                    .into_iter()
                    .filter_map(|y| self.derive(t, &y, asm_lo, asm_up))
                    .max_by(|a, b| a.1.cmp(&b.1))
                    .filter(|(_, b)| {
                        num_traits::ToPrimitive::to_f64(b).unwrap_or(f64::NEG_INFINITY) >= r.obj - 1e-6 * (1.0 + r.obj.abs())
                    });
                if found.is_none() {
                    let cols = self.work_cols();
                    let Some(y) = exact_duals(sd_m, &r.stat, &cols, t) else { return Ok(None) };
                    found = self
                        .derive(t, &y, asm_lo, asm_up)
                        .or_else(|| self.derive(t, &self.repair(t, y, asm_lo, asm_up), asm_lo, asm_up));
                }
                let Some((pairs, beta)) = found else { return Ok(None) };
                let idx = self.next_index();
                let mut reason = format!("lin {}", pairs.len());
                for (i, l) in &pairs {
                    let _ = write!(reason, " {i} {}", fmt(l));
                }
                self.der.push(Line {
                    name: format!("c{idx}"),
                    sense: 'G',
                    rhs: beta.clone(),
                    coefs: Some(coefs.to_vec()),
                    reason,
                    refs: pairs.iter().map(|p| p.0).collect(),
                });
                Ok(Some((idx, Some(beta))))
            }
            _ => Ok(None),
        }
    }

    /// Add `l <= pi x <= u` as a row of the working model whose side is the
    /// derived constraint `idx` (an assumption); `pop_temp_row` undoes it.
    fn push_temp_row(&mut self, pi: &[(usize, f64)], (l, u): (f64, f64), idx: usize) -> LpData {
        let (cols, vals): (Vec<usize>, Vec<f64>) = pi.iter().copied().unzip();
        let data = LpData::with_rows(&self.data, std::iter::once((&cols[..], &vals[..], l, u)));
        let saved = std::mem::replace(&mut self.data, data);
        let e: crate::LinExpr = pi.iter().map(|&(j, a)| a * Var(j)).sum();
        self.work.add_constr(e, (l, u));
        self.rows_q.push(pi.iter().map(|&(j, a)| (j, q(a))).collect());
        self.rows.push(pi.to_vec());
        self.ints_push_last();
        self.row_ge.push(l.is_finite().then_some(idx));
        self.row_le.push(u.is_finite().then_some(idx));
        self.row_eq.push(false);
        // (the exact columns gain the row's entries; the round's basis its
        // slack as basic)
        let i = self.rows.len() - 1;
        if let Some(c) = &mut self.cols_q {
            let c = std::rc::Rc::make_mut(c);
            for &(j, a) in pi {
                c[j].push((i, q(a)));
            }
        }
        if let Some(b) = &mut self.round_basis {
            b.insert(i, St::Basic);
        }
        self.elastic = None;
        self.eng = None;
        saved
    }

    fn pop_temp_row(&mut self, data: LpData) {
        // the temporary row is the working model's last
        let i = self.work.rows.len() - 1;
        self.work.rows.pop();
        for col in &mut self.work.cols {
            if col.coefs.last().is_some_and(|e| e.0 == i) {
                col.coefs.pop();
            }
        }
        self.data = data;
        if let Some(c) = &mut self.cols_q {
            for col in std::rc::Rc::make_mut(c) {
                if col.last().is_some_and(|e| e.0 == i) {
                    col.pop();
                }
            }
        }
        if let Some(b) = &mut self.round_basis {
            b.remove(i);
        }
        for v in [&mut self.row_ge, &mut self.row_le] {
            v.pop();
        }
        self.row_eq.pop();
        self.rows.pop();
        self.rows_q.pop();
        if let Some(ir) = &mut self.ints {
            ir.truncate(self.rows_q.len());
        }
        self.elastic = None;
        self.eng = None;
    }

    /// Keep only the working model's rows with `keep[i]` (the original
    /// rows are always kept), with everything indexed by row.
    fn drop_rows(&mut self, keep: &[bool]) {
        let mut new_index = vec![usize::MAX; keep.len()];
        let mut k = 0;
        for (i, &kp) in keep.iter().enumerate() {
            if kp {
                new_index[i] = k;
                k += 1;
            }
        }
        retain_mask(&mut self.work.rows, keep);
        for col in &mut self.work.cols {
            col.coefs.retain(|e| keep[e.0]);
            for e in &mut col.coefs {
                e.0 = new_index[e.0];
            }
        }
        retain_mask(&mut self.rows, keep);
        retain_mask(&mut self.rows_q, keep);
        retain_mask(&mut self.row_ge, keep);
        retain_mask(&mut self.row_le, keep);
        retain_mask(&mut self.row_eq, keep);
        self.ints = IntRows::new(&self.rows_q, self.model);
        self.data = LpData::from_model(&self.work);
        self.invalidate();
    }

    /// Extend the integer rows by the last row of `rows_q` (rebuilt if it
    /// does not fit their scale; without integer rows, nothing to do).
    fn ints_push_last(&mut self) {
        let row = self.rows_q.last().expect("a row");
        if self.ints.as_mut().is_some_and(|ir| !ir.push(row)) {
            self.ints = IntRows::new(&self.rows_q, self.model);
        }
    }

    /// Drop the caches built from the working model.
    pub(super) fn invalidate(&mut self) {
        self.elastic = None;
        self.cols_q = None;
        self.eng = None;
    }

    /// Unsplit the two sides of `certify_split` into the cut.
    fn finish_split(
        &mut self,
        sides: Vec<(usize, usize, Option<Q>)>,
        coefs: Vec<(usize, Q)>,
    ) -> Result<Option<(usize, Q)>, Error> {
        let beta = match (&sides[0].2, &sides[1].2) {
            (Some(a), Some(b)) => a.min(b).clone(),
            (Some(a), None) | (None, Some(a)) => a.clone(),
            (None, None) => return Ok(None), // both sides infeasible: no use as a cut
        };
        let idx = self.next_index();
        self.der.push(Line {
            name: format!("cut{idx}"),
            sense: 'G',
            rhs: beta.clone(),
            coefs: Some(coefs),
            reason: format!("uns {} {} {} {}", sides[0].0, sides[0].1, sides[1].0, sides[1].1),
            refs: vec![sides[0].0, sides[0].1, sides[1].0, sides[1].1],
        });
        Ok(Some((idx, beta)))
    }
}
