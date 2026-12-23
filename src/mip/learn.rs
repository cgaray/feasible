//! Propagation, conflict analysis, dual-proof learning, incumbent updates, and reporting.

use std::sync::atomic::Ordering as AO;

#[cfg(test)]
use super::Learned;
use super::Worker;
use super::pool::{BOUND_MAX, CLAUSE_LEN_FRAC, CONFLICT_ANALYSIS, CUTOFF_ANALYSIS, Ev, is_roundoff};
use super::propagate::{Clause, Conflict, Fail, MAX_CLAUSES, MAX_CONFLICTS, NONE, PropIndex, Reason, Trail, resolve, row_reason};
use crate::Outcome;
use crate::lp::LpResult;
use crate::lp::certify::Iv;
use crate::solution::BasisStatus as St;

impl<'a> Worker<'a> {
    /// Tighten integer bounds from one row `rl <= sum val x[idx] <= ru`.
    /// Returns `None` if infeasible, else whether a bound changed.
    pub(super) fn propagate_row(
        &self,
        idx: &[usize],
        val: &[f64],
        rl: f64,
        ru: f64,
        lb: &mut [f64],
        ub: &mut [f64],
    ) -> Option<bool> {
        self.propagate_row_t(idx, val, rl, ru, lb, ub, None).ok()
    }

    /// `propagate_row` that records its bound changes on a trail with
    /// reasons `why(side)`, and on failure says why.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn propagate_row_t(
        &self,
        idx: &[usize],
        val: &[f64],
        rl: f64,
        ru: f64,
        lb: &mut [f64],
        ub: &mut [f64],
        mut tr: Option<(&mut Trail, &dyn Fn(bool) -> Reason)>,
    ) -> Result<bool, Fail> {
        // activity bounds, counting infinite contributions separately
        let (mut lo, mut hi, mut lo_inf, mut hi_inf) = (0.0, 0.0, 0usize, 0usize);
        // magnitude of the summed terms (rounding errors scale with it)
        let mut mag = 0.0f64;
        // largest activity range of a column that could be tightened
        let mut span = 0.0f64;
        for (&j, &a) in idx.iter().zip(val) {
            let (cmin, cmax) = if a > 0.0 { (a * lb[j], a * ub[j]) } else { (a * ub[j], a * lb[j]) };
            if cmin.is_finite() {
                lo += cmin;
                mag += cmin.abs();
            } else {
                lo_inf += 1
            }
            if cmax.is_finite() {
                hi += cmax;
                mag += cmax.abs();
            } else {
                hi_inf += 1
            }
            if lb[j] < ub[j] {
                span = span.max(cmax - cmin);
            }
        }
        let tol = 1e-6 * (1.0 + rl.abs().min(ru.abs())) + 1e-12 * mag;
        if lo_inf == 0 && lo > ru + tol {
            return Err(Fail::Side(true));
        }
        if hi_inf == 0 && hi < rl - tol {
            return Err(Fail::Side(false));
        }
        // no column can be tightened if its whole range fits into the slack
        let ru_quiet = !ru.is_finite() || lo_inf >= 2 || (lo_inf == 0 && ru - lo >= span);
        let rl_quiet = !rl.is_finite() || hi_inf >= 2 || (hi_inf == 0 && hi - rl >= span);
        if ru_quiet && rl_quiet {
            return Ok(false);
        }
        let mut rec = |j: usize, upper: bool, v: f64, side: bool| {
            if let Some((t, why)) = tr.as_mut() {
                t.push(j, upper, v, why(side));
            }
        };
        let err = 1e-12 * mag;
        let mut changed = false;
        for (&j, &a) in idx.iter().zip(val) {
            if lb[j] == ub[j] || a.abs() < 1e-6 || err / a.abs() > 1e-3 {
                continue;
            }
            let is_int = self.is_int[j];
            let (cmin, cmax) = if a > 0.0 { (a * lb[j], a * ub[j]) } else { (a * ub[j], a * lb[j]) };
            // a x_j <= ru - (min activity of the rest)
            if ru.is_finite() {
                let rest = match (lo_inf, cmin.is_finite()) {
                    (0, _) => Some(lo - cmin),
                    (1, false) => Some(lo),
                    _ => None,
                };
                if let Some(rest) = rest {
                    let lim = (ru + err - rest) / a;
                    if a > 0.0 {
                        if is_int {
                            let nu = (lim + 1e-6).floor();
                            if nu < ub[j] && nu.abs() <= BOUND_MAX {
                                ub[j] = nu;
                                changed = true;
                                rec(j, true, nu, true);
                            }
                        } else {
                            let nu = lim + 1e-9 * (1.0 + lim.abs());
                            let sig = !ub[j].is_finite()
                                || nu < ub[j] - 1e-4 * (1.0 + ub[j].abs())
                                || (lb[j].is_finite() && nu <= lb[j] + 1e-6 && nu < ub[j] - 1e-9);
                            if sig && nu < ub[j] && nu.abs() <= BOUND_MAX {
                                ub[j] = nu;
                                changed = true;
                                rec(j, true, nu, true);
                            }
                        }
                    } else if is_int {
                        let nl = (lim - 1e-6).ceil();
                        if nl > lb[j] && nl.abs() <= BOUND_MAX {
                            lb[j] = nl;
                            changed = true;
                            rec(j, false, nl, true);
                        }
                    } else {
                        let nl = lim - 1e-9 * (1.0 + lim.abs());
                        let sig = !lb[j].is_finite()
                            || nl > lb[j] + 1e-4 * (1.0 + lb[j].abs())
                            || (ub[j].is_finite() && nl >= ub[j] - 1e-6 && nl > lb[j] + 1e-9);
                        if sig && nl > lb[j] && nl.abs() <= BOUND_MAX {
                            lb[j] = nl;
                            changed = true;
                            rec(j, false, nl, true);
                        }
                    }
                }
            }
            // a x_j >= rl - (max activity of the rest)
            if rl.is_finite() {
                let rest = match (hi_inf, cmax.is_finite()) {
                    (0, _) => Some(hi - cmax),
                    (1, false) => Some(hi),
                    _ => None,
                };
                if let Some(rest) = rest {
                    let lim = (rl - err - rest) / a;
                    if a > 0.0 {
                        if is_int {
                            let nl = (lim - 1e-6).ceil();
                            if nl > lb[j] && nl.abs() <= BOUND_MAX {
                                lb[j] = nl;
                                changed = true;
                                rec(j, false, nl, false);
                            }
                        } else {
                            let nl = lim - 1e-9 * (1.0 + lim.abs());
                            let sig = !lb[j].is_finite()
                                || nl > lb[j] + 1e-4 * (1.0 + lb[j].abs())
                                || (ub[j].is_finite() && nl >= ub[j] - 1e-6 && nl > lb[j] + 1e-9);
                            if sig && nl > lb[j] && nl.abs() <= BOUND_MAX {
                                lb[j] = nl;
                                changed = true;
                                rec(j, false, nl, false);
                            }
                        }
                    } else if is_int {
                        let nu = (lim + 1e-6).floor();
                        if nu < ub[j] && nu.abs() <= BOUND_MAX {
                            ub[j] = nu;
                            changed = true;
                            rec(j, true, nu, false);
                        }
                    } else {
                        let nu = lim + 1e-9 * (1.0 + lim.abs());
                        let sig = !ub[j].is_finite()
                            || nu < ub[j] - 1e-4 * (1.0 + ub[j].abs())
                            || (lb[j].is_finite() && nu <= lb[j] + 1e-6 && nu < ub[j] - 1e-9);
                        if sig && nu < ub[j] && nu.abs() <= BOUND_MAX {
                            ub[j] = nu;
                            changed = true;
                            rec(j, true, nu, false);
                        }
                    }
                }
            }
            if is_int {
                if lb[j] > ub[j] {
                    return Err(Fail::Col(j));
                }
            } else if lb[j] > ub[j] {
                let ctol = 1e-6 * (1.0 + lb[j].abs().max(ub[j].abs()));
                if lb[j] > ub[j] + ctol {
                    return Err(Fail::Col(j));
                }
                let mid = 0.5 * (lb[j] + ub[j]);
                lb[j] = mid;
                ub[j] = mid;
            }
        }
        Ok(changed)
    }

    /// Tighten integer bounds from the rows and the learned constraints,
    /// starting from the bounds that differ from the global ones. Used by
    /// primal heuristics (skips symmetry breaking so dives can find solutions
    /// outside the canonical representative). Returns false if infeasible.
    pub(super) fn propagate(&mut self, lb: &mut [f64], ub: &mut [f64]) -> bool {
        let mut t = Trail::default();
        self.start_trail(&mut t, lb, ub, None);
        let mut ix = std::mem::take(&mut self.ix);
        let r = self.propagate_ev_inner(&mut ix, &mut t, 0, &[], lb, ub, false, false);
        self.ix = ix;
        r.is_ok()
    }

    /// Put the local bounds that are tighter than the global ones on a fresh
    /// trail, as decisions. Places the node's own branching decision last so
    /// 1-UIP resolution can identify the current decision level.
    pub(super) fn start_trail(&self, t: &mut Trail, lb: &[f64], ub: &[f64], branch: Option<(usize, bool)>) {
        t.reset(self.n);
        let b = self.sh.bounds.read().unwrap();
        let last_side = branch.map(|(j, up)| (j, !up));
        let mut deferred: Option<(usize, bool, f64)> = None;
        for &j in &self.int_cols {
            if lb[j] > b.0[j] {
                if last_side == Some((j, false)) {
                    deferred = Some((j, false, lb[j]));
                } else {
                    t.push(j, false, lb[j], Reason::Decision);
                }
            }
            if ub[j] < b.1[j] {
                if last_side == Some((j, true)) {
                    deferred = Some((j, true, ub[j]));
                } else {
                    t.push(j, true, ub[j], Reason::Decision);
                }
            }
        }
        t.cur_level = t.ent.len();
        if let Some((j, upper, v)) = deferred {
            t.push(j, upper, v, Reason::Decision);
        }
    }

    /// Propagate the global bounds over all rows and learned constraints
    /// and store the tightenings (globally valid). Keeps the global bounds
    /// a fixpoint, so nodes only need to propagate their own changes.
    pub(super) fn propagate_global(&mut self) {
        let (mut lb, mut ub) = {
            let b = self.sh.bounds.read().unwrap();
            (b.0.clone(), b.1.clone())
        };
        let mut t = Trail::default();
        t.reset(self.n);
        // Seed tightened global integer bounds onto the trail so watched
        // conflict clauses fire during global propagation as well.
        for &j in &self.int_cols {
            if lb[j] > self.data.lb[self.m + j] {
                t.push(j, false, lb[j], Reason::Decision);
            }
            if ub[j] < self.data.ub[self.m + j] {
                t.push(j, true, ub[j], Reason::Decision);
            }
        }
        let n_init = t.ent.len();
        let mut ix = std::mem::take(&mut self.ix);
        ix.sync(self.n, &self.sh.conflicts, &self.sh.conflicts_end, &self.sh.clauses, &self.sh.clauses_end);
        let r = self.propagate_ev(&mut ix, &mut t, &[], &mut lb, &mut ub, true);
        self.ix = ix;
        if r.is_err() || t.ent.len() == n_init {
            return;
        }
        let mut b = self.sh.bounds.write().unwrap();
        for &(j, upper, v, _, _) in &t.ent[n_init..] {
            let j = j as usize;
            if upper {
                b.1[j] = b.1[j].min(v).max(b.0[j]);
            } else {
                b.0[j] = b.0[j].max(v).min(b.1[j]);
            }
        }
    }

    /// Event-driven propagation: every trail entry from the start (the
    /// decisions first) queues the rows and dual proofs containing its column
    /// and visits the clauses watching a literal it falsifies; queued rows
    /// are propagated until nothing changes (or a work limit is hit), then
    /// symmetry handling runs. Bound changes go on the trail with their
    /// reasons. On failure, returns the initial conflict (trail entries
    /// whose bounds make a constraint infeasible; `None` if not known).
    pub(super) fn propagate_ev(
        &self,
        ix: &mut PropIndex,
        t: &mut Trail,
        branch_path: &[(usize, u8)],
        lb: &mut [f64],
        ub: &mut [f64],
        all_rows: bool,
    ) -> Result<(), Option<Vec<u32>>> {
        self.propagate_ev_from(ix, t, 0, branch_path, lb, ub, all_rows)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn propagate_ev_from(
        &self,
        ix: &mut PropIndex,
        t: &mut Trail,
        start_next: usize,
        branch_path: &[(usize, u8)],
        lb: &mut [f64],
        ub: &mut [f64],
        all_rows: bool,
    ) -> Result<(), Option<Vec<u32>>> {
        self.propagate_ev_inner(ix, t, start_next, branch_path, lb, ub, all_rows, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn propagate_ev_inner(
        &self,
        ix: &mut PropIndex,
        t: &mut Trail,
        start_next: usize,
        branch_path: &[(usize, u8)],
        lb: &mut [f64],
        ub: &mut [f64],
        all_rows: bool,
        use_sym: bool,
    ) -> Result<(), Option<Vec<u32>>> {
        let d = self.data;
        let sym = if use_sym { self.sym.filter(|_| !self.free_worker()) } else { None };
        ix.propagate_from(
            d,
            t,
            start_next,
            branch_path,
            lb,
            ub,
            all_rows,
            sym,
            |i, t, lb, ub| {
                let (rl, ru) = (d.lb[i], d.ub[i]);
                if !rl.is_finite() && !ru.is_finite() {
                    return Ok(());
                }
                let r = d.row_start[i]..d.row_start[i + 1];
                let (idx, val) = (&d.col_idx[r.clone()], &d.row_vals[r]);
                let why = |side: bool| Reason::Row(i as u32, side);
                if let Err(f) = self.propagate_row_t(idx, val, rl, ru, lb, ub, Some((t, &why))) {
                    return Err(self.initial_conflict(t, idx, val, rl, ru, lb, ub, f));
                }
                Ok(())
            },
            |c, t, lb, ub| {
                let why = |side: bool| Reason::Lin(c.clone(), side);
                if let Err(f) = self.propagate_row_t(&c.idx, &c.val, c.lo, c.hi, lb, ub, Some((t, &why))) {
                    return Err(self.initial_conflict(t, &c.idx, &c.val, c.lo, c.hi, lb, ub, f));
                }
                Ok(())
            },
        )
    }

    /// The initial conflict of a failed row: the trail entries of the
    /// relevant bounds, minus the ones whose global bounds keep the row
    /// infeasible (largest slack used first).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn initial_conflict(
        &self,
        t: &Trail,
        idx: &[usize],
        val: &[f64],
        rl: f64,
        ru: f64,
        lb: &[f64],
        ub: &[f64],
        f: Fail,
    ) -> Option<Vec<u32>> {
        let before = t.ent.len() as u32;
        let mut out = Vec::new();
        match f {
            Fail::Col(j) => {
                // the new bound of j (last on the trail) and its other bound
                for upper in [false, true] {
                    let e = t.at(j, upper, before);
                    if e != NONE {
                        out.push(e);
                    }
                }
            }
            Fail::Side(upper) => {
                row_reason(&self.is_int, t, idx, val, upper, usize::MAX, before, &mut out);
                // relax entries to the global bounds while the row stays
                // infeasible: activity bound minus the side, by its margin
                let b = self.sh.bounds.read().unwrap();
                let (mut act, mut infinite) = (0.0, false);
                for (&k, &a) in idx.iter().zip(val) {
                    let use_ub = (a < 0.0) == upper;
                    let v = a * if use_ub { ub[k] } else { lb[k] };
                    if v.is_finite() { act += v } else { infinite = true }
                }
                let slack = if upper { act - ru } else { rl - act };
                if !infinite && slack.is_finite() && slack > 0.0 {
                    let pos: std::collections::HashMap<usize, f64> = idx.iter().copied().zip(val.iter().copied()).collect();
                    let mut loss: Vec<(f64, u32)> = out
                        .iter()
                        .map(|&e| {
                            let (k, use_ub, v, _, _) = &t.ent[e as usize];
                            let k = *k as usize;
                            let g = if *use_ub { b.1[k] } else { b.0[k] };
                            ((pos[&k] * (g - v)).abs(), e)
                        })
                        .collect();
                    loss.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let budget = slack - 1e-6 * (1.0 + rl.abs().min(ru.abs())) - 1e-9;
                    let mut used = 0.0;
                    out.clear();
                    for (l, e) in loss {
                        if used + l < budget {
                            used += l;
                        } else {
                            out.push(e);
                        }
                    }
                }
            }
        }
        Some(out)
    }

    /// Resolve an initial conflict to a clause (see `resolve`).
    pub(super) fn analyze(&self, t: &Trail, init: &[u32], max_len: usize) -> Option<Clause> {
        let d = self.data;
        let row = |i: usize| {
            let rg = d.row_start[i]..d.row_start[i + 1];
            (&d.col_idx[rg.clone()], &d.row_vals[rg])
        };
        resolve(t, init, max_len, &self.is_int, &row)
    }

    #[cfg(test)]
    pub(super) fn record(&self, l: Learned) {
        if let Some(r) = &self.sh.learned {
            r.lock().unwrap().push(l);
        }
    }

    /// Report a learned constraint that cuts off the debug solution although
    /// that solution is better than the cutoff it was derived under.
    pub(super) fn debug_check(&self, what: &str, holds: impl Fn(&[f64]) -> bool) {
        if self.sym.is_some() {
            return;
        }
        if let Some(x) = &self.debug_x {
            let obj: f64 = (0..self.n).map(|j| self.data.c[self.m + j] * x[j]).sum();
            if obj < self.cutoff() - 1e-7 * (1.0 + obj.abs()) && !holds(x) {
                let msg = format!("DEBUG SOLUTION CUT OFF by {what} (solution obj {obj:.9e} < cutoff {:.9e})", self.cutoff());
                #[cfg(test)]
                panic!("{msg}");
                #[cfg(not(test))]
                eprintln!("{msg}");
            }
        }
    }

    /// Internal objective of `debug_x` when symmetry breaking is inactive and
    /// `debug_x` lies inside the node box `[lb, ub]`.
    pub(super) fn debug_in_box(&self, lb: &[f64], ub: &[f64]) -> Option<f64> {
        if self.sym.is_some() {
            return None;
        }
        let x = self.debug_x.as_ref()?;
        let inside = (0..self.n).all(|j| {
            let tol = 1e-6 * (1.0 + lb[j].abs().min(ub[j].abs()).min(1e6));
            x[j] >= lb[j] - tol && x[j] <= ub[j] + tol
        });
        inside.then(|| self.internal_obj(x))
    }

    /// Store a conflict clause (a unit clause tightens the global bounds).
    pub(super) fn add_clause(&self, c: Clause) {
        self.debug_check(&format!("clause {:?}", c.lits), |x| {
            c.lits.iter().any(|&(j, ge, v)| if ge { x[j as usize] >= v - 1e-6 } else { x[j as usize] <= v + 1e-6 })
        });
        #[cfg(test)]
        self.record(Learned::Clause(c.lits.clone(), self.cutoff()));
        if let [(j, ge, v)] = c.lits[..] {
            let mut b = self.sh.bounds.write().unwrap();
            let j = j as usize;
            if ge {
                b.0[j] = b.0[j].max(v).min(b.1[j]);
            } else {
                b.1[j] = b.1[j].min(v).max(b.0[j]);
            }
            self.ev(Ev::Clauses);
            return;
        }
        {
            let idx: Vec<usize> = c.lits.iter().map(|l| l.0 as usize).collect();
            self.sh.pc.lock().unwrap().record_conflict(&idx);
        }
        let mut log = self.sh.clauses.write().unwrap();
        log.push(std::sync::Arc::new(c), MAX_CLAUSES);
        self.sh.clauses_end.store(log.end(), AO::Release);
        self.ev(Ev::Clauses);
    }

    /// Conflict analysis of an LP-proven empty subtree: the proof
    /// `sum beta_j x_j <= rhs` is violated by the local bounds; its
    /// relevant bounds that are tighter than the global ones (minus the
    /// ones that can be relaxed, smallest loss first) are resolved to
    /// decisions (Achterberg 2007).
    pub(super) fn analyze_proof(&self, t: &Trail, beta: &[f64], rhs: f64) {
        // Only bounds on the trail can be explained in a clause, so every
        // other column counts with its global bound (which is what the
        // clause will assume), not with the node's bound.
        let before = t.ent.len() as u32;
        let b = self.sh.bounds.read().unwrap();
        let mut act = 0.0;
        // relaxable trail bounds (loss of activity when relaxed, entry), and
        // trail bounds whose global counterpart is infinite: those cannot be
        // relaxed and always belong to the conflict
        let mut cand: Vec<(f64, u32)> = Vec::new();
        let mut init = Vec::new();
        let bmax = beta.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        for j in 0..self.n {
            let v = beta[j];
            if v == 0.0 {
                continue;
            }
            let use_ub = v < 0.0;
            let g = v * if use_ub { b.1[j] } else { b.0[j] };
            let e = if self.is_int[j] { t.at(j, use_ub, before) } else { NONE };
            if e == NONE {
                if !g.is_finite() {
                    if is_roundoff(v, bmax) {
                        continue;
                    }
                    return;
                }
                act += g;
                continue;
            }
            let l = v * t.ent[e as usize].2;
            if !l.is_finite() {
                return;
            }
            act += l;
            if g.is_finite() {
                cand.push((l - g, e));
            } else {
                init.push(e);
            }
        }
        drop(b);
        let slack = act - rhs;
        if !(slack > 1e-6 * (1.0 + rhs.abs())) {
            return;
        }
        cand.sort_by(|a, b| a.0.total_cmp(&b.0));
        let budget = slack - 1e-6 * (1.0 + rhs.abs());
        let mut used = 0.0;
        for (l, e) in cand {
            if used + l < budget {
                used += l;
            } else {
                init.push(e);
            }
        }
        if let Some(c) = self.analyze(t, &init, self.max_clause_len()) {
            self.add_clause(c);
        }
    }

    pub(super) fn max_clause_len(&self) -> usize {
        (*CLAUSE_LEN_FRAC * self.int_cols.len() as f64).max(25.0) as usize
    }

    /// The dual proof of an infeasible node LP (`rho` are the row
    /// multipliers of the engine's certificate): `lo <= beta^T x <= hi`
    /// holds for every `x` that satisfies the rows (for any `rho`).
    /// Returns `None` if any node-local cut carries a non-zero multiplier,
    /// since the resulting row would not be globally valid.
    pub(super) fn farkas_row(&self, rho: &[f64]) -> Option<(Vec<f64>, f64, f64)> {
        let d = &*self.cur;
        let mut lo_iv = Iv::point(0.0);
        let mut hi_iv = Iv::point(0.0);
        let mut lo_inf = false;
        let mut hi_inf = false;
        for i in 0..d.m {
            let r = rho[i];
            if r == 0.0 || !r.is_finite() {
                continue;
            }
            if i >= self.m && self.active[i - self.m].local {
                return None;
            }
            let rng = Iv::point(r).mul_range(d.lb[i], d.ub[i]);
            if rng.lo.is_finite() {
                lo_iv = lo_iv.add(Iv::point(rng.lo));
            } else {
                lo_inf = true;
            }
            if rng.hi.is_finite() {
                hi_iv = hi_iv.add(Iv::point(rng.hi));
            } else {
                hi_inf = true;
            }
        }
        let mut lo = if lo_inf { f64::NEG_INFINITY } else { lo_iv.lo };
        let mut hi = if hi_inf { f64::INFINITY } else { hi_iv.hi };
        if !lo.is_finite() && !hi.is_finite() {
            return None;
        }
        let mut beta_iv = vec![Iv::point(0.0); self.n];
        for i in 0..d.m {
            let r = rho[i];
            if r != 0.0 && r.is_finite() {
                let riv = Iv::point(r);
                for p in d.row_start[i]..d.row_start[i + 1] {
                    let j = d.col_idx[p];
                    beta_iv[j] = beta_iv[j].add(riv.mul_point(d.row_vals[p]));
                }
            }
        }
        // Collapse interval coefficients `beta_iv[j]` to scalar `beta[j]`,
        // outward-relaxing `[lo, hi]` over global bounds (picking the boundary
        // endpoint on semi-infinite `[l, +inf)` or `(-inf, u]` domains so one-sided
        // Farkas rows stay finite).
        let mut beta = vec![0.0; self.n];
        let b = self.sh.bounds.read().unwrap();
        for j in 0..self.n {
            let biv = beta_iv[j];
            if biv.lo == 0.0 && biv.hi == 0.0 {
                continue;
            }
            if !biv.lo.is_finite() || !biv.hi.is_finite() {
                return None;
            }
            let (lj, uj) = (b.0[j], b.1[j]);
            let chosen = if biv.lo == biv.hi || (lj.is_finite() && uj.is_finite()) {
                biv.midpoint()
            } else if !lo.is_finite() && hi.is_finite() {
                // Only `sum beta_j x_j <= hi` is active: pick endpoint keeping `hi` finite.
                if lj.is_finite() { biv.lo } else { biv.hi }
            } else if lo.is_finite() && !hi.is_finite() {
                // Only `sum beta_j x_j >= lo` is active: pick endpoint keeping `lo` finite.
                if lj.is_finite() { biv.hi } else { biv.lo }
            } else {
                biv.midpoint()
            };
            beta[j] = chosen;
            if biv.lo < biv.hi {
                // We replaced `tilde_b in [biv.lo, biv.hi]` by `chosen`, shifting `sum` by `(chosen - tilde_b) * x_j`.
                let diff = Iv::new((chosen - biv.hi).next_down(), (chosen - biv.lo).next_up());
                let err = if lj.is_finite() && uj.is_finite() {
                    diff.mul_range(lj, uj)
                } else if lj.is_finite() {
                    // `x_j = lj + s_j` (`s_j >= 0`): `diff * x_j = diff * lj + diff * s_j`.
                    let base = diff.mul_point(lj);
                    Iv::new(
                        if diff.lo < 0.0 { f64::NEG_INFINITY } else { base.lo },
                        if diff.hi > 0.0 { f64::INFINITY } else { base.hi },
                    )
                } else if uj.is_finite() {
                    // `x_j = uj - s_j` (`s_j >= 0`): `diff * x_j = diff * uj - diff * s_j`.
                    let base = diff.mul_point(uj);
                    Iv::new(
                        if diff.hi > 0.0 { f64::NEG_INFINITY } else { base.lo },
                        if diff.lo < 0.0 { f64::INFINITY } else { base.hi },
                    )
                } else {
                    Iv::new(f64::NEG_INFINITY, f64::INFINITY)
                };
                if lo.is_finite() {
                    lo = if err.lo.is_finite() { Iv::point(lo).add(Iv::point(err.lo)).lo } else { f64::NEG_INFINITY };
                }
                if hi.is_finite() {
                    hi = if err.hi.is_finite() { Iv::point(hi).add(Iv::point(err.hi)).hi } else { f64::INFINITY };
                }
            }
        }
        drop(b);
        if !lo.is_finite() && !hi.is_finite() {
            return None;
        }
        Some((beta, lo, hi))
    }

    /// Store the dual proof of an infeasible node LP (Witzig, Berthold &
    /// Heinz 2017). Unlike cutoff proofs, all non-zero columns are kept so
    /// the proof retains propagation strength elsewhere in the tree.
    pub(super) fn add_conflict(&self, beta: &[f64], mut lo: f64, mut hi: f64) {
        let bmax = beta.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        if bmax == 0.0 {
            return;
        }
        let (mut idx, mut val) = (Vec::new(), Vec::new());
        {
            let b = self.sh.bounds.read().unwrap();
            for j in 0..self.n {
                let v = beta[j];
                if v == 0.0 {
                    continue;
                }
                if v.abs() <= 1e-9 * bmax {
                    // Relax the dropped term outward with global bounds unless
                    // dropping it would destroy all finite sides of `[lo, hi]`.
                    let rng = Iv::point(v).mul_range(b.0[j], b.1[j]);
                    let next_lo = if lo.is_finite() && rng.hi.is_finite() {
                        Iv::point(lo).sub(Iv::point(rng.hi)).lo
                    } else {
                        f64::NEG_INFINITY
                    };
                    let next_hi = if hi.is_finite() && rng.lo.is_finite() {
                        Iv::point(hi).sub(Iv::point(rng.lo)).hi
                    } else {
                        f64::INFINITY
                    };
                    if next_lo.is_finite() || next_hi.is_finite() {
                        lo = next_lo;
                        hi = next_hi;
                        continue;
                    }
                }
                idx.push(j);
                val.push(v);
            }
        }
        if (!lo.is_finite() && !hi.is_finite()) || idx.is_empty() || idx.len() > (self.n / 5).max(20) {
            return;
        }
        self.sh.pc.lock().unwrap().record_conflict(&idx);
        self.debug_check("dual proof (infeasible LP)", |x| {
            let s: f64 = idx.iter().zip(&val).map(|(&j, &a)| a * x[j]).sum();
            s >= lo - 1e-6 * (1.0 + lo.abs()) && s <= hi + 1e-6 * (1.0 + hi.abs())
        });
        #[cfg(test)]
        self.record(Learned::Lin(idx.clone(), val.clone(), lo, hi, self.cutoff()));
        let mut log = self.sh.conflicts.write().unwrap();
        log.push(std::sync::Arc::new(Conflict { idx, val, lo, hi }), MAX_CONFLICTS);
        self.sh.conflicts_end.store(log.end(), AO::Release);
        self.ev(Ev::ConflictsAdded);
    }

    /// Learn from an infeasible node LP: store its dual proof, and analyze
    /// the side of it that the local bounds violate.
    pub(super) fn learn_infeasible(&self, rho: &[f64], lb: &[f64], ub: &[f64]) {
        let Some((mut beta, lo, hi)) = self.farkas_row(rho) else { return };
        self.add_conflict(&beta, lo, hi);
        if !*CONFLICT_ANALYSIS || self.trail.last.is_empty() {
            return;
        }
        let (mut amin, mut amax) = (0.0, 0.0);
        for j in 0..self.n {
            let v = beta[j];
            if v != 0.0 {
                let (cmin, cmax) = if v > 0.0 { (v * lb[j], v * ub[j]) } else { (v * ub[j], v * lb[j]) };
                amin += cmin;
                amax += cmax;
            }
        }
        if hi.is_finite() && amin > hi {
            self.analyze_proof(&self.trail, &beta, hi);
        } else if lo.is_finite() && amax < lo {
            beta.iter_mut().for_each(|v| *v = -*v);
            self.analyze_proof(&self.trail, &beta, -lo);
        }
    }

    /// Learn from a node LP whose bound reached the cutoff: optionally store
    /// its dual proof (`FEASIBLE_CUTOFF_PROOF=1`), and analyze it.
    pub(super) fn learn_cutoff(&self, r: &LpResult, lb: &[f64], ub: &[f64]) {
        let ca = *CONFLICT_ANALYSIS && *CUTOFF_ANALYSIS && !self.trail.last.is_empty();
        if !(ca || self.sh.cutoff_proofs) {
            return;
        }
        let Some((beta, rhs)) = self.cutoff_row(r, true) else { return };
        self.debug_check("cutoff row (before analysis)", |x| {
            let s: f64 = beta.iter().zip(x).map(|(b, v)| b * v).sum();
            s <= rhs + 1e-6 * (1.0 + rhs.abs())
        });
        if self.sh.cutoff_proofs {
            self.store_proof(&beta, rhs, lb, ub, Ev::CutoffProofs);
        }
        if ca {
            self.analyze_proof(&self.trail, &beta, rhs);
        }
    }

    /// The objective cutoff row aggregated with the rows by the node LP's
    /// duals (see `add_cutoff_proof`): `sum_j beta_j x_j <= rhs` for every
    /// improving solution. `None` if a row term is unbounded (or if
    /// `require_global` is set and any node-local cut carries a non-zero dual).
    pub(super) fn cutoff_row(&self, r: &LpResult, require_global: bool) -> Option<(Vec<f64>, f64)> {
        let d = &*self.cur;
        let cm = d.m;
        let mut rhs = self.cutoff();
        if !rhs.is_finite() || rhs == f64::MAX {
            return None;
        }
        if self.obj_step > 0.0 {
            // improving solutions have an objective multiple of `obj_step`
            // strictly below the cutoff (as in node pruning)
            let s = self.obj_step;
            let q = rhs / s;
            rhs = rhs.min((q.ceil() - 1.0) * s + 1e-6 * s.max(1.0));
        }
        // Sanitize row duals: clamp tiny wrong-sign duals (within simplex dual
        // tolerance on one-sided rows) to 0.0 so `beta` and `rhs` stay an exact
        // valid aggregation instead of failing on `di * ±inf`.
        let dmax = r.d[..cm].iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let mut duals = vec![0.0; cm];
        for i in 0..cm {
            let di = r.d[i];
            if di == 0.0 || is_roundoff(di, dmax) {
                continue;
            }
            if require_global && i >= self.m && self.active[i - self.m].local {
                return None;
            }
            let (l, u) = (d.lb[i], d.ub[i]);
            if (di > 0.0 && !l.is_finite()) || (di < 0.0 && !u.is_finite()) {
                if di.abs() <= 1e-5 * dmax.max(1.0) {
                    continue;
                }
                return None;
            }
            duals[i] = di;
        }
        // column multipliers recomputed from y = -duals
        let mut beta: Vec<f64> = (0..self.n).map(|j| d.c[cm + j]).collect();
        for (i, &di) in duals.iter().enumerate() {
            if di != 0.0 {
                let y = -di;
                for p in d.row_start[i]..d.row_start[i + 1] {
                    beta[d.col_idx[p]] += y * d.row_vals[p];
                }
            }
        }
        // Repair tiny dual-tolerance violations on unbounded column singletons
        // (e.g. non-negative slack/overflow variables) by shifting their sole
        // row's dual so `beta[j] == 0` exactly while keeping the aggregation valid.
        let bmax = beta.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let b = self.sh.bounds.read().unwrap();
        let mut repaired_row = vec![false; cm];
        for j in 0..self.n {
            let v = beta[j];
            if v == 0.0 || v.abs() > 1e-5 * bmax.max(1.0) {
                continue;
            }
            let bad_ub = v < 0.0 && !b.1[j].is_finite();
            let bad_lb = v > 0.0 && !b.0[j].is_finite();
            if !(bad_ub || bad_lb) {
                continue;
            }
            if d.col_start[j + 1] - d.col_start[j] != 1 {
                continue;
            }
            let p = d.col_start[j];
            let i = d.row_idx[p];
            if repaired_row[i] || (require_global && i >= self.m && self.active[i - self.m].local) {
                continue;
            }
            let aij = d.vals[p];
            if aij.abs() <= 1e-12 {
                continue;
            }
            // beta[j] = c[j] - duals[i] * aij; want new_di such that beta[j] = 0.
            let new_di = duals[i] + v / aij;
            let (l, u) = (d.lb[i], d.ub[i]);
            if (new_di > 0.0 && !l.is_finite()) || (new_di < 0.0 && !u.is_finite()) {
                continue;
            }
            let delta = new_di - duals[i];
            duals[i] = new_di;
            for q in d.row_start[i]..d.row_start[i + 1] {
                beta[d.col_idx[q]] -= delta * d.row_vals[q];
            }
            beta[j] = 0.0;
            repaired_row[i] = true;
        }
        drop(b);
        // Recompute column multipliers in outward-rounded interval arithmetic
        // from the repaired `duals` so `sum_j beta_j x_j <= rhs` is exact.
        let mut beta_iv: Vec<Iv> = (0..self.n).map(|j| Iv::point(d.c[cm + j])).collect();
        let mut rhs_iv = Iv::point(rhs);
        for (i, &di) in duals.iter().enumerate() {
            if di == 0.0 {
                continue;
            }
            let mn = Iv::point(di).mul_range(d.lb[i], d.ub[i]).lo;
            if !mn.is_finite() {
                return None;
            }
            rhs_iv = rhs_iv.sub(Iv::point(mn));
            let y_iv = Iv::point(-di);
            for p in d.row_start[i]..d.row_start[i + 1] {
                let col = d.col_idx[p];
                beta_iv[col] = beta_iv[col].add(y_iv.mul_point(d.row_vals[p]));
            }
        }
        let bmax = beta_iv.iter().fold(0.0f64, |a, v| a.max(v.lo.abs()).max(v.hi.abs()));
        let mut beta = vec![0.0; self.n];
        {
            let b = self.sh.bounds.read().unwrap();
            for j in 0..self.n {
                let biv = beta_iv[j];
                if biv.lo == 0.0 && biv.hi == 0.0 {
                    continue;
                }
                let (lj, uj) = (b.0[j], b.1[j]);
                let mid = biv.midpoint();
                if is_roundoff(mid, bmax) && biv.lo.abs().max(biv.hi.abs()) <= 1e-12 * bmax.max(1.0) {
                    let cmin = biv.mul_range(lj, uj).lo;
                    if cmin.is_finite() {
                        rhs_iv = rhs_iv.sub(Iv::point(cmin));
                        continue;
                    }
                }
                if biv.lo == biv.hi {
                    beta[j] = biv.lo;
                } else if lj.is_finite() && uj.is_finite() {
                    beta[j] = mid;
                    let err = Iv::new((biv.lo - mid).next_down(), (biv.hi - mid).next_up()).mul_range(lj, uj);
                    if !err.lo.is_finite() {
                        return None;
                    }
                    rhs_iv = rhs_iv.sub(Iv::point(err.lo));
                } else if lj.is_finite() {
                    // `x_j >= lj` (`uj = +inf`): pick `beta[j] = biv.lo <= tilde_b` so `(tilde_b - beta[j])(x_j - lj) >= 0`.
                    beta[j] = biv.lo;
                    let w = (biv.hi - biv.lo).next_up();
                    let err = Iv::new(0.0, w).mul_point(lj);
                    if !err.lo.is_finite() {
                        return None;
                    }
                    rhs_iv = rhs_iv.sub(Iv::point(err.lo));
                } else if uj.is_finite() {
                    // `x_j <= uj` (`lj = -inf`): pick `beta[j] = biv.hi >= tilde_b` so `(tilde_b - beta[j])(x_j - uj) >= 0`.
                    beta[j] = biv.hi;
                    let w = (biv.hi - biv.lo).next_up();
                    let err = Iv::new(-w, 0.0).mul_point(uj);
                    if !err.lo.is_finite() {
                        return None;
                    }
                    rhs_iv = rhs_iv.sub(Iv::point(err.lo));
                } else {
                    return None;
                }
            }
        }
        rhs_iv.hi.is_finite().then_some((beta, rhs_iv.hi))
    }

    /// Reduced-cost tightening at a node: propagate the node LP's cutoff
    /// row over the local bounds (valid in the whole subtree). Returns false
    /// if the bounds become infeasible.
    pub(super) fn node_rc_fixing(&self, r: &LpResult, lb: &mut [f64], ub: &mut [f64]) -> bool {
        let Some((beta, rhs)) = self.cutoff_row(r, false) else { return true };
        let (idx, val): (Vec<usize>, Vec<f64>) =
            beta.iter().enumerate().filter(|(_, v)| **v != 0.0).map(|(j, &v)| (j, v)).unzip();
        self.propagate_row(&idx, &val, f64::NEG_INFINITY, rhs, lb, ub).is_some()
    }

    /// Store the globally valid constraint `sum_j beta_j x_j <= rhs` (dense
    /// `beta`) that the local bounds `lb, ub` violate, made sparse: terms of
    /// columns whose local bounds equal the global ones are replaced by their
    /// global minimum (no loss at this node). Keeping the remaining terms
    /// lets the proof propagate and fix columns elsewhere in the tree.
    pub(super) fn store_proof(&self, beta: &[f64], mut rhs: f64, lb: &[f64], ub: &[f64], kind: Ev) {
        let bmax = beta.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        if bmax == 0.0 || !rhs.is_finite() {
            return;
        }
        let b = self.sh.bounds.read().unwrap();
        let (glb, gub) = (&b.0, &b.1);
        let mut rhs_iv = Iv::point(rhs);
        let mut terms: Vec<(usize, f64)> = Vec::new();
        let mut lmin_sum = 0.0;
        for j in 0..self.n {
            let v = beta[j];
            if v == 0.0 {
                continue;
            }
            let gmin = Iv::point(v).mul_range(glb[j], gub[j]).lo;
            let lmin = if v > 0.0 { v * lb[j] } else { v * ub[j] };
            let at_global = lb[j] <= glb[j] && ub[j] >= gub[j];
            if gmin.is_finite() && (at_global || v.abs() <= 1e-9 * bmax) {
                rhs_iv = rhs_iv.sub(Iv::point(gmin));
                continue;
            }
            lmin_sum += lmin;
            terms.push((j, v));
        }
        drop(b);
        rhs = rhs_iv.hi;
        if !rhs.is_finite() {
            return;
        }
        let slack = lmin_sum - rhs;
        if !(slack > 1e-6 * (1.0 + rhs.abs())) || terms.is_empty() {
            return; // not violated at this node (numerically): useless
        }
        if terms.is_empty() || terms.len() > (self.n / 5).max(20) {
            return;
        }
        let (idx, val): (Vec<usize>, Vec<f64>) = terms.into_iter().unzip();
        self.sh.pc.lock().unwrap().record_conflict(&idx);
        self.debug_check("cutoff proof", |x| {
            let s: f64 = idx.iter().zip(&val).map(|(&j, &a)| a * x[j]).sum();
            s <= rhs + 1e-6 * (1.0 + rhs.abs())
        });
        #[cfg(test)]
        self.record(Learned::Lin(idx.clone(), val.clone(), f64::NEG_INFINITY, rhs, self.cutoff()));
        let mut c = self.sh.conflicts.write().unwrap();
        c.push(std::sync::Arc::new(Conflict { idx, val, lo: f64::NEG_INFINITY, hi: rhs }), MAX_CONFLICTS);
        self.sh.conflicts_end.store(c.end(), AO::Release);
        drop(c);
        self.ev(kind);
    }

    // ----- incumbents ---------------------------------------------------------------

    /// Check a candidate (internal column values; integers are rounded) and
    /// make it the incumbent if it is feasible and better. When lazy cuts are
    /// active, validates the candidate through the lazy-cut callback first,
    /// pushing any violated cuts to the global cut pool and accepting only a
    /// lazy-feasible (or polished) solution.
    pub(super) fn try_incumbent(&mut self, x: &[f64]) -> bool {
        self.try_incumbent_rows(x, self.m)
    }

    /// As `try_incumbent`, checking only the first `rows` rows (see
    /// `accept_incumbent_rows`).
    pub(super) fn try_incumbent_rows(&mut self, x: &[f64], rows: usize) -> bool {
        if let Some(lazy_cb) = self.opts.internal.master.lazy_callback().cloned() {
            return self.try_lazy_incumbent(&lazy_cb, x, rows).0;
        }
        self.accept_incumbent_rows(x, rows)
    }

    /// `try_incumbent_rows` with lazy cuts: whether the incumbent improved, and whether the
    /// callback settled the integer values of `x`. Values it did not settle may still have a
    /// better completion, so they must not close a leaf.
    pub(super) fn try_lazy_incumbent(
        &mut self,
        lazy_cb: &crate::solution::LazyCutCallback,
        x: &[f64],
        rows: usize,
    ) -> (bool, bool) {
        let mut x_model = vec![0.0; self.n];
        for j in 0..self.n {
            let v = x[j] * self.data.col_scale[j];
            x_model[j] = if self.is_int[j] { v.round() } else { v };
        }
        let res = (lazy_cb.0)(&x_model, true);
        if !res.cuts.is_empty() {
            let mut pool = self.sh.cut_pool.write().unwrap();
            for (coefs, rhs) in &res.cuts {
                let cut = super::cuts::Cut { coefs: coefs.clone(), rhs: *rhs, efficacy: 1.0, split: None };
                let _ = pool.add(&cut, &self.data.col_scale);
            }
        }
        if let Some(xp) = &res.polished {
            return (self.accept_polished(xp), true);
        }
        if !res.cuts.is_empty() {
            return (false, res.leaf_resolved);
        }
        let checked = self.check_incumbent(x, rows);
        (checked == Ok(true), res.leaf_resolved || checked.is_ok())
    }

    /// Make a point the lazy-cut callback returned (in model space) the incumbent if it is
    /// better. The callback has checked it against the problem itself and its epigraph values
    /// are exact, so the rows of the master are not checked again: a point a little outside
    /// their tolerance would be lost.
    pub(super) fn accept_polished(&mut self, xp: &[f64]) -> bool {
        let mut x: Vec<f64> = (0..self.n).map(|j| xp[j] / self.data.col_scale[j]).collect();
        for &j in &self.branch_cols {
            x[j] = x[j].round();
        }
        self.record_incumbent(x)
    }

    /// Check the rounded point in original units. A scaled-row screen
    /// alone can miss a large violation, e.g. on a row scaled by 1e-6.
    pub(super) fn rounded_feasible(&self, x: &[f64], rows: usize) -> bool {
        self.satisfies_rows(x, true, rows, self.opts.primal_tol)
    }

    // Keep the existing feasibility allowance for the LP repair itself.
    // It does not decide whether an integer can be rounded without repair.
    const REPAIR_TOL: f64 = 1e-6;

    fn satisfies_rows(&self, x: &[f64], unscaled: bool, rows: usize, tolerance: f64) -> bool {
        let d = self.data;
        let outside = |v: f64, l: f64, u: f64| {
            let tol = if unscaled { tolerance } else { tolerance * (1.0 + v.abs()) };
            !v.is_finite() || v < l - tol || v > u + tol
        };
        for j in 0..self.n {
            let s = if unscaled { d.col_scale[j] } else { 1.0 };
            if outside(x[j] * s, d.lb[self.m + j] * s, d.ub[self.m + j] * s) {
                return false;
            }
        }
        let mut act = vec![crate::accum::Sum::default(); self.m];
        for j in 0..self.n {
            if x[j] != 0.0 {
                for p in d.col_start[j]..d.col_start[j + 1] {
                    act[d.row_idx[p]].product(d.vals[p], x[j]);
                }
            }
        }
        (0..rows).all(|i| {
            if !unscaled {
                return !outside(act[i].value(), d.lb[i], d.ub[i]);
            }
            // Subtract before rounding the activity. A relative allowance at
            // a large RHS can accept an integer point a whole unit outside.
            let tol = tolerance * d.row_scale[i];
            act[i].value().is_finite()
                && (!d.lb[i].is_finite() || act[i].difference(d.lb[i]) <= tol)
                && (!d.ub[i].is_finite() || act[i].difference(d.ub[i]) >= -tol)
        })
    }

    /// The continuous columns solved for again on the unscaled model with the integer
    /// columns fixed at their values in `x` (internal column values), if that is
    /// feasible and the result satisfies the model's rows. Never with lazy cuts: the model
    /// lacks them, so the LP would lower an epigraph column below the function it stands for.
    pub(super) fn with_integers_fixed(&self, x: &[f64]) -> Option<Vec<f64>> {
        let d = self.data;
        if self.model.num_vars() != self.n || self.int_cols.len() == self.n || self.opts.internal.master.lazy_callback().is_some()
        {
            return None;
        }
        let mut fixed = self.model.clone();
        for &j in &self.int_cols {
            let v = x[j] * d.col_scale[j];
            fixed.cols[j].lb = v;
            fixed.cols[j].ub = v;
        }
        // The LP holds its rows to the tolerance after scaling, and on a row scaled by 1e-3
        // that is not enough for the model's own rows. Ask for more accuracy then.
        let mut opts = self.opts.for_fixed_int_polish();
        for primal_tol in [opts.primal_tol, opts.primal_tol.min(1e-12)] {
            opts.primal_tol = primal_tol;
            let Ok(Outcome::Optimal(sol)) = (self.solve_sub)(&fixed, &opts) else {
                break;
            };
            let y: Vec<f64> = sol.values().iter().zip(&d.col_scale).map(|(v, s)| v / s).collect();
            if self.satisfies_rows(&y, true, self.m, Self::REPAIR_TOL) {
                return Some(y);
            }
        }
        None
    }

    /// Core incumbent acceptance check (bounds, linear constraints, and better objective),
    /// checking only the first `rows` rows: with
    /// `self.m0`, a point of the model without its root cuts. Symmetry
    /// handling cuts off every copy of a point but one, and a heuristic that
    /// does not know the symmetry can find another copy: it has the same
    /// objective as the one kept, so its value still bounds the search.
    pub(super) fn accept_incumbent_rows(&mut self, x: &[f64], rows: usize) -> bool {
        self.check_incumbent(x, rows).unwrap_or(false)
    }

    /// Ok(false) means a valid point that did not improve the incumbent.
    /// A rejected point cannot close a search node on its own.
    pub(super) fn check_incumbent(&mut self, x: &[f64], rows: usize) -> Result<bool, ()> {
        let mut rounded = x.to_vec();
        for &j in &self.branch_cols {
            rounded[j] = rounded[j].round();
        }
        // The node LP holds its rows to a tolerance on the scaled rows, which on a row
        // scaled by 1e-6 is a whole unit of the model's own. A candidate that holds them
        // there but misses the model's rows is repaired by solving for its continuous
        // columns again on the unscaled model, with the integers fixed: rounded if that
        // is feasible, and otherwise where they were, within their tolerance (under a
        // big-M of 1e6 a binary at 9e-7 is a zero that lets a flux of 0.9 through). One
        // that misses even the scaled rows is no solution, and costs no LP.
        let near_integral = self.fractional(x).is_empty();
        let x = if self.rounded_feasible(&rounded, rows) {
            rounded
        } else if !self.satisfies_rows(&rounded, false, rows, Self::REPAIR_TOL)
            && !(near_integral && self.satisfies_rows(x, false, rows, Self::REPAIR_TOL))
        {
            return Err(());
        } else if let Some(r) = self.with_integers_fixed(&rounded) {
            r
        } else if near_integral && let Some(r) = self.with_integers_fixed(x) {
            r
        } else {
            return Err(());
        };
        Ok(self.record_incumbent(x))
    }

    /// Make a feasible point the incumbent if it is better.
    fn record_incumbent(&mut self, x: Vec<f64>) -> bool {
        let z = self.internal_obj(&x);
        if self.opts.pool_limit > 1 && self.opts.internal.heuristic_depth == 0 {
            let cap = self.opts.pool_limit;
            let mut sp = self.sh.sol_pool.lock().unwrap();
            let dup = sp.iter().any(|(_, y)| {
                self.branch_cols.iter().all(|&j| (x[j] - y[j]).abs() <= 1e-5)
                    && (0..self.n).all(|j| (x[j] - y[j]).abs() <= 1e-4 * (1.0 + y[j].abs()))
            });
            if !dup && (sp.len() < cap || z < sp[cap - 1].0) {
                sp.push((z, x.clone()));
                sp.sort_by(|a, b| a.0.total_cmp(&b.0));
                sp.truncate(cap);
                if sp.len() >= cap {
                    let zk = sp[cap - 1].0;
                    let cur_p = f64::from_bits(self.sh.z_prune.load(AO::Relaxed));
                    if zk < cur_p {
                        self.sh.z_prune.store(zk.to_bits(), AO::SeqCst);
                    }
                }
            }
        }
        {
            let mut inc = self.sh.incumbent.lock().unwrap();
            // Gap tolerances govern pruning. Once a feasible point is in
            // hand, keep every representable improvement, even a single ULP.
            if z >= self.z_inc() {
                return false;
            }
            *inc = Some(x);
            self.sh.z_inc.store(z.to_bits(), AO::SeqCst);
            if self.opts.pool_limit <= 1 || self.opts.internal.heuristic_depth > 0 {
                self.sh.z_prune.store(z.to_bits(), AO::SeqCst);
            }
            self.sh.last_inc_nodes.store(self.sh.nodes.load(AO::Relaxed), AO::Relaxed);
        }
        self.found += 1;
        if self.opts.verbose {
            eprintln!(
                "{:>8} nodes {:>9} its: incumbent {:+.10e}  ({:.2}s, worker {})",
                self.sh.nodes.load(AO::Relaxed),
                self.sh.iterations.load(AO::Relaxed),
                self.to_user(z),
                self.start.elapsed().as_secs_f64(),
                self.id
            );
        }
        self.reduced_cost_fixing();
        self.propagate_global();
        self.report(crate::ProgressEvent::Solution);
        true
    }

    /// Lower bound (internal) over the open and the in-process nodes.
    pub(super) fn global_bound(&self) -> f64 {
        let pool = self.sh.pool.lock().unwrap();
        let open = pool.min_bound();
        let held = self.sh.held.iter().map(|h| f64::from_bits(h.load(AO::Acquire))).fold(f64::INFINITY, f64::min);
        drop(pool);
        open.min(held).min(self.z_inc())
    }

    /// Pass a progress snapshot to the user's callback (top-level search only).
    pub(super) fn report(&self, event: crate::ProgressEvent) {
        let Some(cb) = &self.opts.progress else { return };
        if self.opts.internal.heuristic_depth > 0 {
            return;
        }
        let elapsed = self.opts.internal.started.unwrap_or(self.start).elapsed();
        self.sh.last_report.store(self.start.elapsed().as_millis() as u64, AO::Relaxed);
        let z = self.z_inc();
        let mut bound = self.global_bound();
        if bound == f64::INFINITY {
            // nothing open or held: the search is over
            bound = if z.is_finite() { z } else { f64::NEG_INFINITY };
        }
        let p = crate::Progress {
            event,
            elapsed,
            nodes: self.sh.nodes.load(AO::Relaxed),
            open_nodes: self.sh.pool.lock().unwrap().len(),
            iterations: self.sh.iterations.load(AO::Relaxed),
            incumbent: z.is_finite().then(|| self.to_user(z)),
            bound: self.to_user(bound),
        };
        (cb.0)(&p);
    }

    /// A progress report if a second passed since the last one.
    pub(super) fn heartbeat(&self) {
        if self.opts.progress.is_none() {
            return;
        }
        let now = self.start.elapsed().as_millis() as u64;
        let last = self.sh.last_report.load(AO::Relaxed);
        if now >= last + 1000 && self.sh.last_report.compare_exchange(last, now, AO::Relaxed, AO::Relaxed).is_ok() {
            self.report(crate::ProgressEvent::Heartbeat);
        }
    }

    /// Tighten global bounds of integer columns using outward-rounded root
    /// bound and reduced costs.
    pub(super) fn reduced_cost_fixing(&self) {
        let root = self.sh.root.lock().unwrap();
        let Some((z_root, x_root, d_root, stat_root)) = root.as_ref() else { return };
        let z_inc = self.z_prune();
        let gap = Iv::point(z_inc).sub(Iv::point(*z_root)).hi;
        if !gap.is_finite() || gap < 0.0 {
            return;
        }
        let safe_gap = (gap + 1e-9 * (1.0 + z_inc.abs())).next_up();
        let mut bounds = self.sh.bounds.write().unwrap();
        let (glb, gub) = &mut *bounds;
        for &j in &self.int_cols {
            let dj = d_root[j];
            // The reduced cost prices a move away from the bound the column had in the root
            // LP, which is where the root solution has it. That bound is integral, and it can
            // be tighter than the one in `data`: root propagation moves it, and so does the
            // rounding of a fractional bound of the model. Measuring the step from the bound
            // in `data` would fix the column further than the root LP proves. A value off
            // the integer by noise is rounded away from the side being cut.
            let root_l = (x_root[j] - 1e-6).ceil();
            let root_u = (x_root[j] + 1e-6).floor();
            if dj > 1e-6 && stat_root[j] == St::AtLower && root_l.is_finite() {
                let step = Iv::div_nonneg_pos_hi(safe_gap, dj);
                let nu = ((root_l + step).next_up() + 1e-9).floor();
                if nu < gub[j] {
                    gub[j] = nu.max(glb[j]);
                }
            } else if dj < -1e-6 && stat_root[j] == St::AtUpper && root_u.is_finite() {
                let step = Iv::div_nonneg_pos_hi(safe_gap, -dj);
                let nl = ((root_u - step).next_down() - 1e-9).ceil();
                if nl > glb[j] {
                    glb[j] = nl.min(gub[j]);
                }
            }
        }
        drop(bounds);
        drop(root);
        self.debug_check("reduced_cost_fixing", |x| {
            let b = self.sh.bounds.read().unwrap();
            (0..self.n).all(|j| x[j] >= b.0[j] - 1e-6 && x[j] <= b.1[j] + 1e-6)
        });
    }
}
