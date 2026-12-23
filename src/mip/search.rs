//! Branching selection, node cutting planes, node pool dispatch, and worker loop.

use std::sync::atomic::Ordering as AO;
use std::time::Duration;

use crate::time::Instant;

use super::cuts;
use super::heuristics::Heur;
use super::pool::{
    CONFLICT_ANALYSIS, CutRef, DiveMode, Ev, GUB_BRANCHING, HYBRID_W, NODE_CUT_DEBUG, NODE_CUT_MIN_EFFICACY, NODE_RC, Node,
    PASS_FIXINGS, PLUNGE_Q, POOL_BASIS_LIMIT, Path, branch_score,
};
use super::propagate::Reason;
use super::{MAX_RESTARTS, SB_CANDIDATES, SB_LOOKAHEAD, SB_WORK_OFFSET, SB_WORK_QUOT, Worker};
use crate::lp::certify::safe_dual_bound_lpdata;
use crate::lp::{Engine, LpData, LpResult, LpStatus, LuFactor};
use crate::solution::{BasisStatus as St, Branching, Error, Limit, NodeSelection, Outcome, TreeSplit};

impl<'a> Worker<'a> {
    /// Collect binary set-partitioning rows (`sum x_k = 1`, `>= 3` free vars)
    /// containing column `j`.
    pub(super) fn partitioning_rows_of(&self, j: usize, lb: &[f64], ub: &[f64], max_rows: usize) -> Vec<Vec<usize>> {
        let d = &*self.cur;
        let binary = |k: usize| self.is_int[k] && d.lb[d.m + k] >= 0.0 && d.ub[d.m + k] <= 1.0;
        let mut out = Vec::new();
        for p in d.col_start[j]..d.col_start[j + 1] {
            let i = d.row_idx[p];
            let row = d.row_start[i]..d.row_start[i + 1];
            let len = row.len();
            if !(3..=400).contains(&len) || d.lb[i] != d.ub[i] || !d.ub[i].is_finite() {
                continue;
            }
            let c = d.ub[i];
            if c.abs() < 1e-9 {
                continue;
            }
            if !row.clone().all(|q| (d.row_vals[q] - c).abs() <= 1e-9 * c.abs() && binary(d.col_idx[q])) {
                continue;
            }
            let free: Vec<usize> = row.map(|q| d.col_idx[q]).filter(|&k| lb[k] < ub[k]).collect();
            if free.len() < 3 || free.iter().any(|&k| lb[k] > 0.5) {
                continue;
            }
            out.push(free);
            if out.len() >= max_rows {
                break;
            }
        }
        out
    }

    /// Plateau branching over binary set-partitioning rows containing `j`:
    /// tries row-free Ryan-Foster on overlapping pairs first (`R1 △ R2` vs
    /// `R1 ∩ R2`), then optionally falls back to a GUB half-weight split.
    pub(super) fn plateau_split(
        &self,
        j: usize,
        x: &[f64],
        lb: &[f64],
        ub: &[f64],
        allow_gub: bool,
    ) -> Option<(Vec<usize>, Vec<usize>)> {
        let rows_j = self.partitioning_rows_of(j, lb, ub, 16);
        if rows_j.len() >= 2 {
            let mut best_rf: Option<(f64, Vec<usize>, Vec<usize>)> = None;
            for a in 0..rows_j.len() {
                for b in a + 1..rows_j.len() {
                    let (r1, r2) = (&rows_j[a], &rows_j[b]);
                    let mut inter = Vec::new();
                    let mut symdiff = Vec::new();
                    for &k in r1 {
                        if r2.contains(&k) {
                            inter.push(k);
                        } else {
                            symdiff.push(k);
                        }
                    }
                    for &k in r2 {
                        if !r1.contains(&k) {
                            symdiff.push(k);
                        }
                    }
                    if inter.len() < 2 || symdiff.len() < 2 {
                        continue;
                    }
                    let w_inter: f64 = inter.iter().map(|&k| x[k]).sum();
                    if !(0.05..=0.95).contains(&w_inter) {
                        continue;
                    }
                    let balance = (0.5 - w_inter).abs();
                    if best_rf.as_ref().is_none_or(|b| balance < b.0) {
                        best_rf = Some((balance, symdiff, inter));
                    }
                }
            }
            if let Some((_, together_zeros, apart_zeros)) = best_rf {
                return Some((together_zeros, apart_zeros));
            }
        }
        if !allow_gub {
            return None;
        }
        let mut best_gub: Option<(Vec<usize>, Vec<usize>)> = None;
        for free in &rows_j {
            let total: f64 = free.iter().map(|&k| x[k]).sum();
            let mut acc = 0.0;
            let mut cut = 0;
            while cut < free.len() && acc + x[free[cut]] <= 0.5 * total {
                acc += x[free[cut]];
                cut += 1;
            }
            let cut = cut.clamp(1, free.len() - 1);
            let (l, r) = free.split_at(cut);
            let weight = |s: &[usize]| s.iter().map(|&k| x[k]).sum::<f64>();
            if weight(l) <= 1e-6 || weight(r) <= 1e-6 {
                continue;
            }
            if best_gub.as_ref().is_none_or(|b| b.0.len() + b.1.len() < free.len()) {
                best_gub = Some((l.to_vec(), r.to_vec()));
            }
        }
        best_gub
    }

    /// Outward-rounded Neumaier-Shcherbina safe LP lower bound for `r` on
    /// `[lb, ub]` when finite, guarding node pruning and strong-branching
    /// fixings against floating-point dual drift on big-M / ill-scaled MIPs.
    pub(super) fn safe_lp_bound(&self, r: &LpResult, lb: &[f64], ub: &[f64]) -> f64 {
        let cm = self.cur.m;
        let (safe_z, _) = safe_dual_bound_lpdata(&self.cur, &r.d[..cm], lb, ub, false);
        if safe_z.is_finite() { safe_z.min(r.obj) } else { r.obj }
    }

    /// The node's LP proved that its subtree is empty: count a cutoff for
    /// the branching that created it.
    pub(super) fn record_cutoff(&self, node: &Node) {
        if let Some((j, up, _, _)) = node.branch {
            self.sh.pc.lock().unwrap().record_cutoff(j, up);
        }
    }

    /// Number of integer columns whose local bounds are tighter than the
    /// global ones.
    pub(super) fn count_tight(&self, lb: &[f64], ub: &[f64]) -> u32 {
        let b = self.sh.bounds.read().unwrap();
        self.int_cols.iter().filter(|&&j| lb[j] > b.0[j] || ub[j] < b.1[j]).count() as u32
    }

    pub(super) fn record_pc(&self, j: usize, up: bool, dist: f64, gain: f64) {
        self.sh.pc.lock().unwrap().record(j, up, dist, gain);
    }

    /// Choose the branching variable among the fractional ones.
    /// Also returns any chronological binary decisions `(col, kind)` forced by
    /// strong branching (where one child proved infeasible or cut off) so the
    /// caller can attach them to the node's `Path` for dynamic orbital fixing.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_branch(
        &mut self,
        frac: &[usize],
        x: &[f64],
        lb: &mut [f64],
        ub: &mut [f64],
        basis: &[St],
        z: f64,
        branch_path: &[(usize, u8)],
        rc_fixed: bool,
    ) -> Result<(usize, f64, [f64; 2], Vec<(usize, u8)>), Error> {
        // gains not measured (no strong branching on the chosen column)
        let none = [f64::NAN; 2];
        match self.opts.branching {
            Branching::FirstFractional => {
                let j = frac[0];
                return Ok((j, split_floor(x[j], lb[j], ub[j]), none, Vec::new()));
            }
            Branching::LastFractional => {
                let j = *frac.last().unwrap();
                return Ok((j, split_floor(x[j], lb[j], ub[j]), none, Vec::new()));
            }
            Branching::MostFractional => {
                let j = *frac
                    .iter()
                    .min_by(|&&a, &&b| {
                        let fa = (x[a] - x[a].floor() - 0.5).abs();
                        let fb = (x[b] - x[b].floor() - 0.5).abs();
                        fa.total_cmp(&fb)
                    })
                    .unwrap();
                return Ok((j, split_floor(x[j], lb[j], ub[j]), none, Vec::new()));
            }
            Branching::Pseudocost => {}
        }
        let hw = *HYBRID_W;
        let (mut scored, avg_s): (Vec<(usize, f64, bool, f64)>, f64) = {
            let pc = self.sh.pc.lock().unwrap();
            let avg_s = pc.avg_score();
            let scored = frac
                .iter()
                .map(|&j| {
                    let f = x[j] - x[j].floor();
                    let s = branch_score(f * pc.value(j, false), (1.0 - f) * pc.value(j, true));
                    let ex = pc.hybrid_extra(j, &hw, self.n);
                    (j, s, pc.reliable(j), ex)
                })
                .collect();
            (scored, avg_s)
        };
        // hybrid score: normalized pseudocost (or strong-branching) score
        // plus the conflict, inference and cutoff components
        let hyb = |ex: f64, s: f64| if s.is_finite() { s / (s + avg_s) + ex } else { 2.0 + ex };
        for c in &mut scored {
            c.1 = hyb(c.3, c.1);
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        // Strong branching within the regular LP work plus a problem-size-scaled
        // offset (iteration-quotient budget): over budget, pseudocosts decide alone.
        let sb_total = self.sh.sb_iters.load(AO::Relaxed) as f64;
        let lp_total = (self.sh.iterations.load(AO::Relaxed) as f64 - sb_total).max(0.0);
        let sb_offset = if self.zero_obj { SB_WORK_OFFSET } else { SB_WORK_OFFSET.max(20.0 * self.m as f64) };
        let over_budget = sb_total > SB_WORK_QUOT * lp_total + sb_offset;
        if over_budget {
            let j = scored[0].0;
            return Ok((j, split_floor(x[j], lb[j], ub[j]), none, Vec::new()));
        }
        let mut best: Option<usize> = None;
        let mut best_score = scored.iter().filter(|c| c.2).map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
        if best_score > f64::NEG_INFINITY {
            best = scored.iter().find(|c| c.2 && c.1 == best_score).map(|c| c.0);
        }
        let mut best_gains = none;
        let mut best_k_split = best.map(|j| split_floor(x[j], lb[j], ub[j])).unwrap_or(0.0);
        // strong branching on the most promising unreliable candidates, with
        // look-ahead and an iteration limit relative to the average node LP
        let nodes = self.sh.nodes.load(AO::Relaxed).max(1);
        let node_lp_iters = (lp_total as u64).saturating_sub(self.root_iterations);
        let avg = node_lp_iters / nodes;
        let sb_iters = if self.zero_obj { (2 * avg).clamp(15, 50) } else { (2 * avg).clamp(15, 200) };
        let cutoff_val = self.z_prune() - self.prune_tol();
        let orb_keys = self.sym.filter(|s| s.has_dynamic() && !self.free_worker()).map(|s| s.dyn_orbit_keys(branch_path));
        let mut seen_orbits: std::collections::HashSet<(usize, u32, u32)> = std::collections::HashSet::new();
        let mut cur_path: Vec<(usize, u8)> = branch_path.to_vec();
        let mut sb_decisions: Vec<(usize, u8)> = Vec::new();
        let mut evaluated = 0;
        let mut since_improve = 0;
        let mut sb_fixed = false;
        let mut plb = std::mem::take(&mut self.plb);
        let mut pub_ = std::mem::take(&mut self.pub_);
        let mut sb_t = std::mem::take(&mut self.sb_trail);
        for &(j, _, reliable, ex) in &scored {
            if evaluated >= SB_CANDIDATES || since_improve >= SB_LOOKAHEAD || self.timed_out() {
                break;
            }
            if reliable || lb[j] >= ub[j] {
                continue;
            }
            if let Some(keys) = &orb_keys
                && !sb_fixed
                && let Some(&key) = keys.get(&j)
                && !seen_orbits.insert(key)
            {
                continue;
            }
            evaluated += 1;
            since_improve += 1;
            let k_split = split_floor(x[j], lb[j], ub[j]);
            let f = (x[j] - k_split).clamp(0.0, 1.0);
            let is_bin_j = self.data.lb[self.m + j] == 0.0 && self.data.ub[self.m + j] == 1.0 && k_split == 0.0;
            let mut gains = [0.0f64; 2];
            let mut lb_gains = [0.0f64; 2];
            for (k, up) in [false, true].into_iter().enumerate() {
                plb.copy_from_slice(lb);
                pub_.copy_from_slice(ub);
                let child_b = if up {
                    let b = k_split + 1.0;
                    plb[j] = b;
                    b
                } else {
                    let b = k_split;
                    pub_[j] = b;
                    b
                };
                let probe_kind = if is_bin_j { if up { 2 } else { 1 } } else { 0 };
                cur_path.push((j, probe_kind));
                // Fast incremental domain propagation (including dynamic orbital
                // fixing) on the tentative branch before spending simplex
                // iterations. Push onto `self.trail` temporarily so 1-UIP
                // conflict analysis works on propagation, infeasible, and cutoff probes.
                let can_learn = !rc_fixed && !sb_fixed && !self.trail.last.is_empty();
                let saved_trail = self.trail.ent.len();
                let saved_lvl = self.trail.cur_level;
                let prop_ok = if can_learn {
                    let mut t = std::mem::take(&mut self.trail);
                    t.cur_level = saved_trail;
                    t.push(j, !up, child_b, Reason::Decision);
                    let mut ix = std::mem::take(&mut self.ix);
                    let res = self.propagate_ev_from(&mut ix, &mut t, saved_trail, &cur_path, &mut plb, &mut pub_, false);
                    self.ix = ix;
                    let ok = if let Err(init) = res {
                        if *CONFLICT_ANALYSIS
                            && let Some(c) = init.and_then(|init| self.analyze(&t, &init, self.max_clause_len()))
                        {
                            self.add_clause(c);
                        }
                        false
                    } else {
                        true
                    };
                    self.trail = t;
                    ok
                } else {
                    sb_t.reset(self.n);
                    sb_t.push(j, !up, child_b, Reason::Decision);
                    let mut ix = std::mem::take(&mut self.ix);
                    let ok = self.propagate_ev_from(&mut ix, &mut sb_t, 0, &cur_path, &mut plb, &mut pub_, false).is_ok();
                    self.ix = ix;
                    ok
                };
                cur_path.pop();
                if !prop_ok {
                    if can_learn {
                        while self.trail.ent.len() > saved_trail {
                            self.trail.pop();
                        }
                        self.trail.cur_level = saved_lvl;
                    }
                    gains[k] = f64::INFINITY;
                    lb_gains[k] = f64::INFINITY;
                    continue;
                }
                let r = self.lp(&plb, &pub_, Some(basis), Some(sb_iters));
                let dual_bound_ok = r.as_ref().is_ok_and(|r| {
                    r.status == LpStatus::Optimal || (r.status == LpStatus::IterationLimit && self.eng.is_dual_feasible())
                });
                let sb_safe_obj = r.as_ref().ok().map(|r| {
                    if r.status == LpStatus::Cutoff || (dual_bound_ok && self.round_bound(r.obj) >= cutoff_val) {
                        self.safe_lp_bound(r, &plb, &pub_)
                    } else {
                        r.obj
                    }
                });
                let is_obj_cutoff = r.as_ref().ok().zip(sb_safe_obj).is_some_and(|(r, sz)| {
                    if !(r.status == LpStatus::Cutoff || dual_bound_ok) || !sz.is_finite() {
                        return false;
                    }
                    self.round_bound(sz) >= cutoff_val
                });
                if let Ok(r) = &r {
                    self.sh.sb_iters.fetch_add(r.iterations, AO::Relaxed);
                    if can_learn {
                        if r.status == LpStatus::Infeasible
                            && let Some(rho) = self.eng.farkas_ray().map(ToOwned::to_owned)
                        {
                            self.learn_infeasible(&rho, &plb, &pub_);
                        } else if is_obj_cutoff {
                            self.learn_cutoff(r, &plb, &pub_);
                        }
                    }
                }
                if can_learn {
                    while self.trail.ent.len() > saved_trail {
                        self.trail.pop();
                    }
                    self.trail.cur_level = saved_lvl;
                }
                // a failed strong-branching LP just provides no information
                let Ok(r) = r else {
                    gains[k] = 0.0;
                    lb_gains[k] = 0.0;
                    continue;
                };
                let sb_obj = sb_safe_obj.unwrap_or(r.obj);
                if is_obj_cutoff {
                    self.sh.record_pruned_bound(self.round_bound(sb_obj));
                }
                let pruned = r.status == LpStatus::Infeasible || is_obj_cutoff;
                gains[k] = if pruned { f64::INFINITY } else { (sb_obj - z).max(0.0) };
                lb_gains[k] = if pruned {
                    f64::INFINITY
                } else if dual_bound_ok && sb_obj.is_finite() {
                    (sb_obj - z).max(0.0)
                } else {
                    0.0
                };
            }
            if gains[0].is_finite() || gains[1].is_finite() {
                let mut pc = self.sh.pc.lock().unwrap();
                if gains[0].is_finite() {
                    pc.record(j, false, f, gains[0]);
                }
                if gains[1].is_finite() {
                    pc.record(j, true, 1.0 - f, gains[1]);
                }
            }
            // a direction that is infeasible or cut off can be excluded at once
            match (lb_gains[0].is_infinite(), lb_gains[1].is_infinite()) {
                (true, true) => {
                    self.plb = plb;
                    self.pub_ = pub_;
                    self.sb_trail = sb_t;
                    return Ok((j, k_split, lb_gains, sb_decisions)); // both children will be pruned
                }
                (true, false) => {
                    lb[j] = k_split + 1.0;
                    sb_fixed = true;
                    if is_bin_j {
                        cur_path.push((j, 2));
                        sb_decisions.push((j, 2));
                    }
                    if !self.propagate(lb, ub) {
                        self.plb = plb;
                        self.pub_ = pub_;
                        self.sb_trail = sb_t;
                        return Ok((j, k_split, [f64::INFINITY, f64::INFINITY], sb_decisions));
                    }
                }
                (false, true) => {
                    ub[j] = k_split;
                    sb_fixed = true;
                    if is_bin_j {
                        cur_path.push((j, 1));
                        sb_decisions.push((j, 1));
                        if let Some(s) = self.sym.filter(|s| s.has_dynamic() && !self.free_worker())
                            && s.propagate_with_path(&cur_path, lb, ub).is_none()
                        {
                            self.plb = plb;
                            self.pub_ = pub_;
                            self.sb_trail = sb_t;
                            return Ok((j, k_split, [f64::INFINITY, f64::INFINITY], sb_decisions));
                        }
                    }
                    if !self.propagate(lb, ub) {
                        self.plb = plb;
                        self.pub_ = pub_;
                        self.sb_trail = sb_t;
                        return Ok((j, k_split, [f64::INFINITY, f64::INFINITY], sb_decisions));
                    }
                }
                _ => {}
            }
            let s = hyb(ex, branch_score(gains[0], gains[1]));
            if s > best_score {
                best_score = s;
                best = Some(j);
                best_k_split = k_split;
                best_gains = lb_gains;
                since_improve = 0;
            }
        }
        self.plb = plb;
        self.pub_ = pub_;
        self.sb_trail = sb_t;
        let fallback_j = scored[0].0;
        let (chosen, chosen_k) = match best {
            Some(j) => (j, best_k_split),
            None => (fallback_j, split_floor(x[fallback_j], lb[fallback_j], ub[fallback_j])),
        };
        // Only optimal/infeasible/cutoff strong-branching results give proven
        // child lower bounds.
        Ok((chosen, chosen_k, if best_gains.iter().any(|g| *g > 0.0) { best_gains } else { none }, sb_decisions))
    }

    // ----- cuts at tree nodes ----------------------------------------------------------

    /// Make the engine's LP the model rows plus the pool cuts `ids` (rebuilds
    /// the engine; the caller passes a matching basis to the next solve).
    /// Carries over DSE weights for the model rows, shared cuts, and columns
    /// so node jumps don't reset all steepest-edge weights to 1.0.
    pub(super) fn set_active(&mut self, ids: std::sync::Arc<Vec<CutRef>>) {
        let same = std::sync::Arc::ptr_eq(&ids, &self.active)
            || (ids.len() == self.active.len() && ids.iter().zip(self.active.iter()).all(|(a, b)| a.id == b.id));
        if same {
            self.active = ids;
            return;
        }
        let old_w = self.eng.weights_by_var();
        let m = self.m;
        let old_cm = m + self.active.len();
        let mut seed_w = Vec::with_capacity(m + ids.len() + self.n);
        seed_w.extend_from_slice(&old_w[..m]);
        for c in ids.iter() {
            let w = self.active.iter().position(|a| a.id == c.id).map_or(1.0, |i| old_w[m + i]);
            seed_w.push(w);
        }
        seed_w.extend_from_slice(&old_w[old_cm..]);
        self.set_active_with_weights(ids, Some(seed_w));
    }

    pub(super) fn set_active_with_weights(&mut self, ids: std::sync::Arc<Vec<CutRef>>, seed_w: Option<Vec<f64>>) {
        let same = std::sync::Arc::ptr_eq(&ids, &self.active)
            || (ids.len() == self.active.len() && ids.iter().zip(self.active.iter()).all(|(a, b)| a.id == b.id));
        if same {
            self.active = ids;
            return;
        }
        let rows = ids.iter().map(|c| c.as_row());
        let data = std::sync::Arc::new(LpData::with_rows(self.c.data, rows));
        self.eng = Engine::new_for_mip(data.clone(), self.c.params, LuFactor::new(), seed_w);
        self.cur = data;
        self.slack_age = vec![0; ids.len()];
        self.active = ids;
    }

    /// Whether to separate at this node.
    pub(super) fn want_node_cuts(&mut self, depth: usize) -> bool {
        let cfg = self.cut_cfg;
        if self.sep.is_none() || depth == 0 {
            return false;
        }
        if !(depth <= cfg.depth || (cfg.freq > 0 && self.local_nodes.is_multiple_of(cfg.freq))) {
            return false;
        }
        if self.sep_time > cfg.time_frac * self.start.elapsed().as_secs_f64() {
            return false;
        }
        // Adaptive: once there is some history, separate only while a cut
        // pass gains about as much bound as a branching does (pseudocosts),
        // with an occasional probe to notice when that changes. Cut passes
        // that never gain anything count as not worth it even when branching
        // gains nothing either (a model without an objective): a pass that
        // proves a node infeasible records a gain, so those still count.
        let (calls, avg_gain) = *self.sh.cut_gain.lock().unwrap();
        if calls >= 10 {
            let Some(est) = self.sh.pc.lock().unwrap().avg_branch_gain() else {
                return true;
            };
            if avg_gain < cfg.gain_ratio * est || avg_gain <= 0.0 {
                self.cut_skipped += 1;
                return self.cut_skipped.is_multiple_of(64);
            }
        }
        true
    }

    /// Record the bound gain of a cut pass.
    pub(super) fn record_cut_gain(&mut self, gain: f64) {
        let mut g = self.sh.cut_gain.lock().unwrap();
        g.0 += 1;
        let a = 1.0 / (g.0.min(20) as f64);
        g.1 += a * (gain - g.1);
    }

    /// Basis for the LP with cut rows `keep` (indices into the current
    /// active list) followed by `added` new rows with basic slacks, from a
    /// basis `stat` of the current LP. Dropped rows must be basic.
    pub(super) fn remap_basis<T: Copy>(&self, stat: &[T], keep: &[usize], added: usize, fill: T) -> Vec<T> {
        let m = self.m;
        let cm = self.cur.m;
        let mut b = Vec::with_capacity(m + keep.len() + added + self.n);
        b.extend_from_slice(&stat[..m]);
        b.extend(keep.iter().map(|&k| stat[m + k]));
        b.extend(std::iter::repeat_n(fill, added));
        b.extend_from_slice(&stat[cm..]);
        b
    }

    /// Switch to the LP with the kept cut rows `keep` plus `added` (new rows,
    /// basic slacks), carrying the DSE weights over to the new engine.
    pub(super) fn switch_cuts(&mut self, keep: &[usize], added: Vec<CutRef>) {
        let w = self.eng.weights_by_var();
        let w = self.remap_basis(&w, keep, added.len(), 1.0);
        let ages: Vec<u16> = keep.iter().map(|&k| self.slack_age[k]).chain(std::iter::repeat_n(0, added.len())).collect();
        let mut ids: Vec<CutRef> = keep.iter().map(|&k| self.active[k].clone()).collect();
        ids.extend(added);
        self.set_active_with_weights(std::sync::Arc::new(ids), Some(w));
        self.slack_age = ages;
    }

    /// Cut rounds at a node: violated pool cuts and newly separated globally
    /// valid cuts enter the LP (cuts that stayed slack leave it), and the LP
    /// is re-solved. Returns the final LP result, which belongs to the
    /// (possibly changed) active cut set.
    pub(super) fn node_cuts(&mut self, lb: &[f64], ub: &[f64], mut r: LpResult) -> Result<LpResult, Error> {
        let t0 = Instant::now();
        self.sh.sep_calls.fetch_add(1, AO::Relaxed);
        let cfg = self.cut_cfg;
        let n = self.n;
        for _ in 0..cfg.rounds {
            if self.timed_out() {
                break;
            }
            let cm = self.cur.m;
            let x = &r.x[cm..];
            let mut cands = {
                let in_lp: std::collections::HashSet<u32> = self.active.iter().map(|c| c.id).collect();
                let pool = self.sh.cut_pool.read().unwrap();
                pool.select_violated(x, &in_lp, *NODE_CUT_MIN_EFFICACY)
            };
            let sep = self.c.sep.as_ref().unwrap();
            let (lbm, ubm) = {
                let b = self.sh.bounds.read().unwrap();
                let s = &self.data.col_scale;
                ((0..n).map(|j| b.0[j] * s[j]).collect::<Vec<f64>>(), (0..n).map(|j| b.1[j] * s[j]).collect::<Vec<f64>>())
            };
            let xm: Vec<f64> = (0..n).map(|j| x[j] * self.data.col_scale[j]).collect();
            let mut new = self::cuts::separate_global(sep, self.sep_round, &self.is_int, &xm, self.model, self.m0, &lbm, &ubm);
            if let Some(s) = self.sym {
                new.extend(s.separate_cuts(&xm));
            }
            self.sep_round += 1;
            // GMI from the node tableau: global bounds when no local cut is
            // active (cuts enter the global pool); local-bound GMI only before
            // an incumbent is found, so local cuts never poison global 1-UIP
            // cutoff proofs once pruning is active.
            let nt = cm + n;
            let mut new_local: Vec<self::cuts::Cut> = Vec::new();
            if cfg.gmi && (0..nt).all(|k| self.eng.status(k) == r.stat[k]) {
                let cur = self.cur.clone();
                let mut clb = cur.lb.clone();
                let mut cub = cur.ub.clone();
                let has_local_active = self.active.iter().any(|c| c.local);
                if !has_local_active {
                    {
                        let b = self.sh.bounds.read().unwrap();
                        clb[cm..].copy_from_slice(&b.0);
                        cub[cm..].copy_from_slice(&b.1);
                    }
                    new.extend(self::cuts::gmi_from_engine(&mut self.eng, &cur, &clb, &cub, &self.c.is_int, &xm, 100));
                }
                if !self.z_inc().is_finite() {
                    clb[cm..].copy_from_slice(lb);
                    cub[cm..].copy_from_slice(ub);
                    new_local.extend(self::cuts::gmi_from_engine(&mut self.eng, &cur, &clb, &cub, &self.c.is_int, &xm, 100));
                }
            }
            let inc_dir: Option<Vec<f64>> = self
                .sh
                .incumbent
                .lock()
                .unwrap()
                .as_ref()
                .map(|inc| (0..n).map(|j| inc[j] * self.data.col_scale[j] - xm[j]).collect());
            let new = self::cuts::select(
                new,
                n,
                self.model.num_nonzeros(),
                cfg.max_add,
                &self.obj_vec,
                &self.is_int,
                inc_dir.as_deref(),
                0.95,
            );
            let new_local = if new_local.is_empty() {
                Vec::new()
            } else {
                self::cuts::select(
                    new_local,
                    n,
                    self.model.num_nonzeros(),
                    cfg.max_add,
                    &self.obj_vec,
                    &self.is_int,
                    inc_dir.as_deref(),
                    0.95,
                )
            };
            self.sh.sep_rounds.fetch_add(1, AO::Relaxed);
            // the best pool cuts, new global cuts (entering the pool), and new
            // local cuts (valid only in this subtree) enter the node LP
            cands.sort_by(|a, b| b.0.total_cmp(&a.0));
            cands.truncate(cfg.max_add);
            if !new.is_empty() {
                for c in &new {
                    self.debug_check("global node cut", |dx| {
                        let act: f64 = c.coefs.iter().map(|&(j, a)| a * dx[j] * self.data.col_scale[j]).sum();
                        act >= c.rhs - 1e-5 * (1.0 + c.rhs.abs())
                    });
                }
                let mut pool = self.sh.cut_pool.write().unwrap();
                let worst = if cands.len() >= cfg.max_add { cands.last().unwrap().0 } else { 0.0 };
                for c in &new {
                    if c.efficacy <= worst {
                        continue;
                    }
                    if let Some(pc) = pool.add(c, &self.data.col_scale) {
                        let e = pc.efficacy(x);
                        if e > *NODE_CUT_MIN_EFFICACY {
                            cands.push((e, pc));
                        }
                    }
                }
                cands.sort_by(|a, b| b.0.total_cmp(&a.0));
                cands.truncate(cfg.max_add);
            }
            if !new_local.is_empty() {
                let mut seen_hashes: std::collections::HashSet<u64> =
                    self.active.iter().map(|c| c.hash).chain(cands.iter().map(|(_, c)| c.hash)).collect();
                let worst = if cands.len() >= cfg.max_add { cands.last().unwrap().0 } else { 0.0 };
                for c in &new_local {
                    if c.efficacy <= worst {
                        continue;
                    }
                    let id = self.sh.next_local_cut_id.fetch_add(1, AO::Relaxed);
                    if let Some(pc) = super::pool::PoolCut::from_cut(id, c, &self.data.col_scale, true)
                        && seen_hashes.insert(pc.hash)
                    {
                        let e = pc.efficacy(x);
                        if e > *NODE_CUT_MIN_EFFICACY {
                            cands.push((e, pc));
                        }
                    }
                }
                cands.sort_by(|a, b| b.0.total_cmp(&a.0));
                cands.truncate(cfg.max_add);
            }
            // new LP: the old cuts that are binding, then the new ones, at
            // most `max_active` in all
            let keep: Vec<usize> = (0..self.active.len())
                .filter(|&k| r.stat[self.m + k] != St::Basic || (!cfg.drop_slack && self.slack_age[k] < cfg.age))
                .collect();
            let max_active = cfg.max_active.max(self.m * cfg.max_active_pct / 100);
            cands.truncate(max_active.saturating_sub(keep.len()));
            if cands.is_empty() {
                break;
            }
            self.sh.sep_added.fetch_add(cands.len() as u64, AO::Relaxed);
            let basis = self.remap_basis(&r.stat, &keep, cands.len(), St::Basic);
            let (old_ids, old_ages) = (self.active.clone(), self.slack_age.clone());
            let ids_added = cands.len();
            self.switch_cuts(&keep, cands.into_iter().map(|c| c.1).collect());
            let r2 = match self.lp(lb, ub, Some(&basis), None) {
                Ok(r2) => r2,
                Err(_) => {
                    // numerical trouble: go back to the LP we had
                    self.set_active(old_ids);
                    self.slack_age = old_ages;
                    break;
                }
            };
            self.sh.sep_iters.fetch_add(r2.iterations, AO::Relaxed);
            if *NODE_CUT_DEBUG {
                eprintln!(
                    "node cut round: +{} cuts, {} rows, {} its, {:?}, obj {:.6e} -> {:.6e}",
                    ids_added, self.cur.m, r2.iterations, r2.status, r.obj, r2.obj
                );
            }
            if r2.status != LpStatus::Optimal {
                self.sep_time += t0.elapsed().as_secs_f64();
                return Ok(r2);
            }
            let gain = r2.obj - r.obj;
            r = r2;
            if gain <= 1e-6 * (1.0 + r.obj.abs()) || self.fractional(&r.x[self.cur.m..]).is_empty() {
                break;
            }
        }
        self.sep_time += t0.elapsed().as_secs_f64();
        self.sh.sep_nanos.fetch_add(t0.elapsed().as_nanos() as u64, AO::Relaxed);
        Ok(r)
    }

    /// Age the active cuts by the final LP of a node and drop the ones that
    /// stayed slack too long (if there are enough of them to be worth a
    /// rebuild). Returns the basis for the new LP if the cut set changed.
    pub(super) fn age_cuts(&mut self, stat: &[St]) -> Option<Vec<St>> {
        if self.active.is_empty() {
            return None;
        }
        let m = self.m;
        let mut old = 0;
        for k in 0..self.active.len() {
            if stat[m + k] == St::Basic {
                self.slack_age[k] = self.slack_age[k].saturating_add(1);
                if self.slack_age[k] >= self.cut_cfg.age {
                    old += 1;
                }
            } else {
                self.slack_age[k] = 0;
            }
        }
        if old == 0 || old < self.cut_cfg.drop_min.min(self.active.len() / 4 + 1) {
            return None;
        }
        let keep: Vec<usize> =
            (0..self.active.len()).filter(|&k| stat[m + k] != St::Basic || self.slack_age[k] < self.cut_cfg.age).collect();
        let basis = self.remap_basis(stat, &keep, 0, St::Basic);
        self.switch_cuts(&keep, Vec::new());
        Some(basis)
    }

    // ----- main loop ----------------------------------------------------------------

    /// Take a node from the shared pool, waiting while other workers may
    /// still produce nodes. Returns `None` when the search is over.
    pub(super) fn acquire(&self) -> Option<Node> {
        let mut p = self.sh.pool.lock().unwrap();
        loop {
            if p.done || self.sh.stopping.load(AO::Relaxed) {
                #[cfg(test)]
                self.sh.trace_event("AcquireExit", self.id, p.len(), p.active, p.done);
                return None;
            }
            let cutoff = self.z_prune() - self.prune_tol();
            while let Some(n) = p.pop() {
                if n.bound >= cutoff {
                    self.sh.record_pruned_bound(n.bound);
                    self.ev(Ev::PrunePop);
                    if !p.depth_first {
                        // Min-heap ordered by bound: every remaining node is also pruned.
                        p.heap.clear();
                        break;
                    }
                    continue;
                }
                p.active += 1;
                self.sh.held[self.id].store(n.bound.to_bits(), AO::Release);
                #[cfg(test)]
                self.sh.trace_event("AcquirePop", self.id, p.len(), p.active, p.done);
                return Some(n);
            }
            if p.active == 0 {
                p.done = true;
                self.sh.finished.store(true, AO::SeqCst);
                #[cfg(test)]
                self.sh.trace_event("AcquireFinish", self.id, p.len(), p.active, p.done);
                self.sh.cv.notify_all();
                return None;
            }
            #[cfg(test)]
            self.sh.trace_event("AcquireWait", self.id, p.len(), p.active, p.done);
            p = self.sh.cv.wait_timeout(p, Duration::from_millis(5)).unwrap().0;
            #[cfg(test)]
            self.sh.trace_event("Wakeup", self.id, p.len(), p.active, p.done);
        }
    }

    /// This worker no longer holds a node.
    pub(super) fn release(&self, give_back: Option<Node>) {
        self.release_inner(give_back, false);
    }

    fn release_inner(&self, give_back: Option<Node>, exiting: bool) {
        let mut p = self.sh.pool.lock().unwrap();
        if let Some(n) = give_back {
            p.push(n);
        }
        p.active -= 1;
        if p.active == 0 && p.len() == 0 {
            p.done = true;
            self.sh.finished.store(true, AO::SeqCst);
        }
        #[cfg(test)]
        {
            let act = if exiting { "ReleaseExit" } else { "ReleaseIdle" };
            self.sh.trace_event(act, self.id, p.len(), p.active, p.done);
        }
        #[cfg(not(test))]
        let _ = exiting;
        self.sh.cv.notify_all();
    }

    pub(super) fn push(&self, n: Node) {
        if self.opts.internal.tree.is_none() && n.bound >= self.z_prune() - self.prune_tol() {
            self.sh.record_pruned_bound(n.bound);
            self.ev(Ev::PruneBound);
            return;
        }
        let mut p = self.sh.pool.lock().unwrap();
        p.push(n);
        #[cfg(test)]
        self.sh.trace_event("Push", self.id, p.len(), p.active, p.done);
        self.sh.cv.notify_one();
    }

    pub(super) fn run(&mut self) {
        let workers = self.sh.held.len();
        self.take_early();
        if self.opts.internal.heuristic_depth == 0 && self.early.is_none() && !self.has_incumbent() {
            if self.id == 1 || (workers >= 4 && self.id == 2) {
                self.heur(Heur::FeasJump, |w| w.run_fj(2.0));
            } else if workers == 1 && (self.n >= 30 || self.m >= 30) {
                let secs = if self.n < 300 { 0.03 } else { 0.15 };
                self.heur(Heur::FeasJump, |w| w.run_fj(secs));
            }
        }
        let mut lb = vec![0.0; self.n];
        let mut ub = vec![0.0; self.n];
        let mut next: Option<Node> = None;
        let mut plunge_len = 0usize;
        loop {
            self.take_early();
            if self.sh.stopping.load(AO::Relaxed) {
                if let Some(nd) = next.take() {
                    self.release_inner(Some(nd), true);
                } else {
                    #[cfg(test)]
                    {
                        let p = self.sh.pool.lock().unwrap();
                        self.sh.trace_event("AcquireExit", self.id, p.len(), p.active, p.done);
                    }
                }
                break;
            }
            if self.timed_out() {
                self.sh.set_stop(Limit::Time);
                continue;
            }
            let node = match next.take() {
                Some(nd) => nd,
                None => {
                    plunge_len = 0;
                    match self.acquire() {
                        Some(nd) => nd,
                        None => break,
                    }
                }
            };
            self.sh.held[self.id].store(node.bound.to_bits(), AO::Release);
            self.heartbeat();
            match self.process(node, &mut lb, &mut ub) {
                Ok(Some(child)) => {
                    plunge_len += 1;
                    // In parallel hybrid search, worker 0 periodically returns to the
                    // best-bound pool to drive the global dual bound while siblings plunge.
                    if workers >= 2 && self.id == 0 && self.opts.node_selection == NodeSelection::Hybrid && plunge_len >= 8 {
                        self.release(Some(child));
                        self.sh.held[self.id].store(f64::INFINITY.to_bits(), AO::Release);
                    } else {
                        next = Some(child);
                    }
                }
                Ok(None) => {
                    self.sh.held[self.id].store(f64::INFINITY.to_bits(), AO::Release);
                    self.release(None)
                }
                Err(e) => {
                    self.sh.set_early(Err(e));
                    self.release_inner(None, true);
                    break;
                }
            }
        }
    }

    /// Apply global + branching path bounds to `lb`/`ub`, run domain
    /// propagation and conflict analysis, and return `(feasible, branch_path, ntight)`.
    fn apply_node_bounds_and_propagate(
        &mut self,
        node: &Node,
        is_root: bool,
        lb: &mut [f64],
        ub: &mut [f64],
    ) -> (bool, Vec<(usize, u8)>, u32) {
        {
            let b = self.sh.bounds.read().unwrap();
            lb.copy_from_slice(&b.0);
            ub.copy_from_slice(&b.1);
        }
        let mut empty = false;
        let has_dyn_sym = self.sym.is_some_and(|s| s.has_dynamic());
        let mut branch_path: Vec<(usize, u8)> = Vec::new();
        let mut path = node.changes.as_deref();
        while let Some(p) = path {
            let (j, l, u) = p.bound;
            lb[j] = lb[j].max(l);
            ub[j] = ub[j].min(u);
            empty |= lb[j] > ub[j];
            if has_dyn_sym && p.kind != 3 {
                branch_path.push((j, p.kind));
            }
            path = p.parent.as_deref();
        }
        if !branch_path.is_empty() {
            branch_path.reverse();
        }
        let feasible = !empty && {
            let mut t = std::mem::take(&mut self.trail);
            self.start_trail(&mut t, lb, ub, node.branch.map(|(j, up, _, _)| (j, up)));
            let mut ix = std::mem::take(&mut self.ix);
            ix.sync(self.n, &self.sh.conflicts, &self.sh.conflicts_end, &self.sh.clauses, &self.sh.clauses_end);
            let res = self.propagate_ev(&mut ix, &mut t, &branch_path, lb, ub, is_root);
            self.ix = ix;
            let ok = match res {
                Ok(()) => true,
                Err(init) => {
                    if *CONFLICT_ANALYSIS
                        && !is_root
                        && let Some(c) = init.and_then(|init| self.analyze(&t, &init, self.max_clause_len()))
                    {
                        self.add_clause(c);
                    }
                    false
                }
            };
            if is_root && ok {
                // root propagation is globally valid
                let mut b = self.sh.bounds.write().unwrap();
                for j in 0..self.n {
                    let lo = b.0[j].max(lb[j]);
                    let hi = b.1[j].min(ub[j]);
                    if lo <= hi {
                        b.0[j] = lo;
                        b.1[j] = hi;
                    }
                }
                t.reset(self.n);
            }
            self.trail = t;
            ok
        };
        let ntight = if feasible { self.count_tight(lb, ub) } else { 0 };
        if let Some((j, up, _, _)) = node.branch {
            let k = if feasible { ntight.saturating_sub(node.ntight + 1) as f64 } else { 0.0 };
            self.sh.pc.lock().unwrap().record_inference(j, up, k, !feasible);
        }
        (feasible, branch_path, ntight)
    }

    /// Run primal heuristics at a node (rounding, ZI-Round, diving, RENS, FP, ALNS).
    #[allow(clippy::too_many_arguments)]
    fn run_node_heuristics(&mut self, is_root: bool, z: f64, x: &[f64], frac: &[usize], stat: &[St], lb: &[f64], ub: &[f64]) {
        let closed = |this: &Self| z >= this.z_prune() - this.prune_tol();
        if closed(self) {
            return;
        }
        self.heur(Heur::SimpleRounding, |w| w.simple_rounding(x, frac));
        if closed(self) {
            return;
        }
        if is_root || !self.has_incumbent() || self.local_nodes.is_multiple_of(16) {
            self.heur(Heur::ZiRound, |w| w.zi_round(x, frac, lb, ub));
            if closed(self) {
                return;
            }
        }
        let periodic = (self.id == 0 && self.local_nodes.is_multiple_of(100)) || (self.id == 1 && self.local_nodes % 150 == 75);
        if is_root || periodic {
            // heuristics are best effort: numerical failures just end them
            let mode = if is_root {
                DiveMode::Fractional
            } else {
                match ((self.local_nodes / 50) + self.id as u64) % 3 {
                    0 => DiveMode::Fractional,
                    1 => DiveMode::CoefficientLock,
                    _ => DiveMode::Pseudocost,
                }
            };
            let _ = self.heur_logged(Heur::dive(mode), is_root, |w| w.dive(lb, ub, stat, x, mode));
            if closed(self) {
                return;
            }
            if is_root && self.opts.internal.heuristic_depth == 0 {
                if !self.has_incumbent() {
                    let _ = self.heur(Heur::DiveCoefLock, |w| w.dive(lb, ub, stat, x, DiveMode::CoefficientLock));
                    if closed(self) {
                        return;
                    }
                }
                let _ = self.heur(Heur::Rens, |w| w.rens(x, lb, ub));
                if closed(self) {
                    return;
                }
                if !self.has_incumbent() {
                    let _ = self.heur(Heur::FeasPump, |w| w.feasibility_pump(lb, ub, stat, x, 2.0, 80));
                    if closed(self) {
                        return;
                    }
                }
            }
        }
        if !is_root
            && self.id == 0
            && !self.has_incumbent()
            && self.opts.internal.heuristic_depth == 0
            && (self.local_nodes == 50 || self.local_nodes == 250)
        {
            let _ = self.heur(Heur::FeasPump, |w| w.feasibility_pump(lb, ub, stat, x, 0.35, 25));
            if closed(self) {
                return;
            }
        }
        if self.has_incumbent() && (is_root || (self.id <= 1 && self.local_nodes.is_multiple_of(self.rins_interval))) {
            if !self.run_alns(x).unwrap_or(false) {
                self.rins_interval = (self.rins_interval * 2).min(10_000);
            } else {
                self.rins_interval = 200;
            }
        }
    }

    /// Whether global reduced-cost fixings warrant a root restart.
    fn should_restart(&self, is_root: bool, z: f64) -> bool {
        let check_restart = is_root || (self.id == 0 && self.local_nodes <= 2000 && self.local_nodes.is_multiple_of(1000));
        if !check_restart
            || self.opts.pool_limit > 1
            || self.opts.internal.restart_depth >= MAX_RESTARTS
            || self.opts.internal.heuristic_depth != 0
            || self.sym.is_some()
            || !self.opts.internal.master.allows_linear_dual_reductions()
        {
            return false;
        }
        let z_inc = self.z_inc();
        if self.int_cols.len() < 200 && z_inc.is_finite() && z.is_finite() {
            let rel_gap = (z_inc - z).max(0.0) / z_inc.abs().max(z.abs()).max(1.0);
            if rel_gap <= 0.02 {
                return false;
            }
        }
        let fixed = {
            let b = self.sh.bounds.read().unwrap();
            self.int_cols.iter().filter(|&&j| b.0[j] == b.1[j]).count()
        };
        let newly = fixed.saturating_sub(self.sh.initially_fixed);
        // (restarting costs presolve, cut rounds and a new root: only
        // worth it when a substantial number of columns disappears)
        if newly as f64 >= (0.1 * self.int_cols.len() as f64).max(10.0) {
            if self.opts.verbose {
                eprintln!("root restart: {newly} of {} integer columns fixed", self.int_cols.len());
            }
            true
        } else {
            false
        }
    }

    /// Process one node; returns the child to continue with (plunging).
    pub(super) fn process(&mut self, node: Node, lb: &mut [f64], ub: &mut [f64]) -> Result<Option<Node>, Error> {
        if node.bound >= self.z_prune() - self.prune_tol() {
            self.sh.record_pruned_bound(node.bound);
            self.ev(Ev::PrunePop);
            return Ok(None);
        }
        if self.opts.node_limit.is_some_and(|l| self.sh.nodes.load(AO::Relaxed) >= l) {
            self.push(node);
            self.sh.set_stop(Limit::Nodes);
            return Ok(None);
        }
        let nodes = self.sh.nodes.fetch_add(1, AO::Relaxed) + 1;
        self.local_nodes += 1;
        let is_root = node.depth == 0;

        let (feasible, branch_path, ntight) = self.apply_node_bounds_and_propagate(&node, is_root, lb, ub);
        if !feasible {
            self.ev(Ev::PruneProp);
            if is_root {
                self.sh.set_early(Ok(Outcome::Infeasible));
            }
            return Ok(None);
        }

        // The node basis belongs to the LP with the node's cuts. When the
        // engine has to be rebuilt for them anyway, cuts that were slack at
        // the parent are left out (removing basic rows keeps the basis valid).
        let mut nbasis: Option<Vec<St>> = None;
        if let Some(b) = node.basis.as_deref() {
            let k = node.cuts.len();
            let same = std::sync::Arc::ptr_eq(&node.cuts, &self.active)
                || (k == self.active.len() && node.cuts.iter().zip(self.active.iter()).all(|(a, c)| a.id == c.id));
            let m = self.m;
            let keep: Vec<usize> = (0..k).filter(|&i| b[m + i] != St::Basic).collect();
            if !same && keep.len() < k && self.cut_cfg.drop_on_jump {
                let ids: Vec<CutRef> = keep.iter().map(|&i| node.cuts[i].clone()).collect();
                let mut nb = b[..m].to_vec();
                nb.extend(keep.iter().map(|&i| b[m + i]));
                nb.extend_from_slice(&b[m + k..]);
                self.set_active(std::sync::Arc::new(ids));
                nbasis = Some(nb);
            } else {
                self.set_active(node.cuts.clone());
            }
        }
        let start_basis = nbasis.as_deref().or(node.basis.as_deref().map(|b| b.as_slice()));
        let mut lp_res = self.lp(lb, ub, start_basis, None);
        if lp_res.is_err() && start_basis.is_some() {
            lp_res = self.lp(lb, ub, None, None);
        }
        if lp_res.is_err() && !self.active.is_empty() {
            self.set_active(Default::default());
            lp_res = self.lp(lb, ub, None, None);
        }
        let mut r = match lp_res {
            Ok(r) => r,
            Err(e) => {
                // The node LP failed numerically. Keep the search complete by
                // splitting the widest integer domain without LP information.
                let Some(&j) = self.int_cols.iter().filter(|&&j| lb[j] < ub[j]).max_by(|&&a, &&b| {
                    let wa = (ub[a] - lb[a]).min(1e9);
                    let wb = (ub[b] - lb[b]).min(1e9);
                    wa.total_cmp(&wb)
                }) else {
                    // At an integer leaf with lazy cuts (e.g. MIQP outer approximation),
                    // the callback can evaluate the exact fixed-integer continuous
                    // completion directly even when the master LP hits dual degeneracy.
                    if let Some(lazy_cb) = self.opts.internal.master.lazy_callback().cloned() {
                        let mut x_model = vec![0.0; self.n];
                        for &j in &self.int_cols {
                            x_model[j] = (lb[j] * self.data.col_scale[j]).round();
                        }
                        let res = (lazy_cb.0)(&x_model, true);
                        if let Some(xp) = &res.polished {
                            self.accept_polished(xp);
                        }
                        if res.leaf_resolved {
                            return Ok(None);
                        }
                    }
                    return Err(e);
                };
                let mid = if ub[j].is_finite() && lb[j].is_finite() {
                    ((lb[j] + ub[j]) / 2.0).floor()
                } else if lb[j].is_finite() {
                    lb[j]
                } else if ub[j].is_finite() {
                    ub[j] - 1.0
                } else {
                    0.0
                };
                let ids = [self.new_id(), self.new_id()];
                self.record_split(TreeSplit { node: node.id, col: j, k: mid, down: ids[0], up: ids[1] });
                for (bound, id) in [(j, f64::NEG_INFINITY, mid), (j, mid + 1.0, f64::INFINITY)].into_iter().zip(ids) {
                    self.push(Node {
                        id,
                        changes: Some(std::sync::Arc::new(Path { bound, kind: 0, parent: node.changes.clone() })),
                        basis: None,
                        cuts: node.cuts.clone(),
                        bound: node.bound,
                        depth: node.depth + 1,
                        branch: None,
                        ntight: 0,
                    });
                }
                return Ok(None);
            }
        };
        if let Some((j, up, dist, parent_z)) = node.branch
            && r.status == LpStatus::Optimal
        {
            self.record_pc(j, up, dist, r.obj - parent_z);
        }
        let mut cut_pass = false;
        let mut pool_pulls = 0usize;
        let mut lazy_rounds = 0usize;
        let mut frac_lazy_rounds = 0usize;
        let mut force_branch_unfixed = false;
        loop {
            match r.status {
                LpStatus::TimeLimit => {
                    self.push(node);
                    self.sh.set_stop(Limit::Time);
                    return Ok(None);
                }
                LpStatus::IterationLimit => {
                    self.push(node);
                    self.sh.set_stop(Limit::Iterations);
                    return Ok(None);
                }
                LpStatus::Unbounded if is_root => {
                    self.sh.set_early(Ok(Outcome::Unbounded));
                    return Ok(None);
                }
                LpStatus::Infeasible if is_root => {
                    self.sh.set_early(Ok(Outcome::Infeasible));
                    return Ok(None);
                }
                LpStatus::Optimal => {}
                LpStatus::Infeasible => {
                    if let Some(z_dbg) = self.debug_in_box(lb, ub)
                        && z_dbg < self.cutoff() - 1e-6 * (1.0 + z_dbg.abs())
                    {
                        let msg = format!("DEBUG SOLUTION IN SUBTREE PRUNED AS LP INFEASIBLE (z_dbg={z_dbg:.9e})");
                        #[cfg(test)]
                        panic!("{msg}");
                        #[cfg(not(test))]
                        eprintln!("{msg}");
                    }
                    self.ev(Ev::PruneLpInf);
                    self.record_cutoff(&node);
                    if let Some(rho) = self.eng.farkas_ray().map(ToOwned::to_owned) {
                        self.learn_infeasible(&rho, lb, ub);
                    }
                    return Ok(None);
                }
                LpStatus::Cutoff => {
                    let bound = self.round_bound(self.safe_lp_bound(&r, lb, ub));
                    if bound >= self.z_prune() - self.prune_tol() {
                        // A gap cutoff proves only this bound, not the incumbent.
                        self.sh.record_pruned_bound(bound.max(node.bound));
                        self.ev(Ev::PruneLpCutoff);
                        self.record_cutoff(&node);
                        self.learn_cutoff(&r, lb, ub);
                        return Ok(None);
                    }
                    // Cutoff triggered on uncertified primal/dual tolerance drift:
                    // re-solve without objective cutoff so we do not falsely prune.
                    r = self.lp_uncutoff(lb, ub, Some(&r.stat))?;
                    continue;
                }
                _ => return Ok(None),
            }
            // When lazy cuts are active (e.g. single-tree MIQP outer approximation),
            // pull any violated cuts from the global pool at every node so every
            // branch immediately benefits from cuts separated elsewhere in the tree.
            if self.opts.internal.master.lazy_callback().is_some() && pool_pulls < 2 {
                let x = &r.x[self.cur.m..];
                let mut violated = {
                    let in_lp: std::collections::HashSet<u32> = self.active.iter().map(|c| c.id).collect();
                    let pool = self.sh.cut_pool.read().unwrap();
                    pool.select_violated(x, &in_lp, 1e-4)
                };
                if !violated.is_empty() {
                    violated.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let added: Vec<CutRef> = violated.into_iter().take(16).map(|(_, c)| c).collect();
                    let keep: Vec<usize> = (0..self.active.len()).filter(|&k| r.stat[self.m + k] != St::Basic).collect();
                    let basis = self.remap_basis(&r.stat, &keep, added.len(), St::Basic);
                    let prev_active = self.active.clone();
                    self.switch_cuts(&keep, added);
                    if let Ok(r2) = self.lp(lb, ub, Some(&basis), None).or_else(|_| self.lp(lb, ub, None, None)) {
                        r = r2;
                        pool_pulls += 1;
                        continue;
                    }
                    self.set_active(prev_active);
                }
            }
            // Single-tree lazy cuts (e.g. Quesada-Grossmann MIQP outer approximation):
            // - At integer-feasible nodes: query exact separation + primal polishing.
            // - At fractional nodes: query cheap globally valid gradient cuts to tighten
            //   the LP epigraph relaxation toward the continuous QP bound without QP solves.
            if let Some(lazy_cb) = self.opts.internal.master.lazy_callback().cloned() {
                let is_int_sol = self.fractional(&r.x[self.cur.m..]).is_empty();
                if is_int_sol && lazy_rounds < 32 {
                    let x = &r.x[self.cur.m..];
                    let mut x_model = vec![0.0; self.n];
                    for j in 0..self.n {
                        let v = x[j] * self.data.col_scale[j];
                        x_model[j] = if self.is_int[j] { v.round() } else { v };
                    }
                    let res = (lazy_cb.0)(&x_model, true);
                    if let Some(xp) = &res.polished {
                        self.accept_polished(xp);
                    }
                    let had_cuts = !res.cuts.is_empty();
                    if had_cuts {
                        let mut added = Vec::with_capacity(res.cuts.len());
                        {
                            let mut pool = self.sh.cut_pool.write().unwrap();
                            for (coefs, rhs) in res.cuts {
                                let cut = super::cuts::Cut { coefs, rhs, efficacy: 1.0, split: None };
                                let pc = pool.add(&cut, &self.data.col_scale).or_else(|| {
                                    let id = self.sh.next_local_cut_id.fetch_add(1, AO::Relaxed);
                                    super::pool::PoolCut::from_lazy_cut(id, &cut, &self.data.col_scale, true)
                                });
                                if let Some(pc) = pc
                                    && !self.active.iter().any(|c| c.hash == pc.hash)
                                {
                                    added.push(pc);
                                }
                            }
                        }
                        if !added.is_empty() {
                            let keep: Vec<usize> = (0..self.active.len()).filter(|&k| r.stat[self.m + k] != St::Basic).collect();
                            let basis = self.remap_basis(&r.stat, &keep, added.len(), St::Basic);
                            let prev_active = self.active.clone();
                            self.switch_cuts(&keep, added);
                            let r2 = self.lp(lb, ub, Some(&basis), None).or_else(|_| self.lp(lb, ub, None, None));
                            if let Ok(r2) = r2 {
                                r = r2;
                                lazy_rounds += 1;
                                continue;
                            }
                            self.set_active(prev_active);
                        }
                    }
                    // No violated lazy cuts: only accept raw `r.x` when the callback
                    // did not already evaluate/polish the exact leaf completion!
                    if !had_cuts
                        && (res.polished.is_some()
                            || !res.leaf_resolved && self.check_incumbent(&r.x[self.cur.m..], self.m).is_ok())
                    {
                        return Ok(None);
                    }
                    // If all integer variables are already fixed and the callback evaluated
                    // the exact continuous completion for this leaf, pruning is sound.
                    // Otherwise fall through to branch on an unfixed integer variable
                    // rather than pruning an internal node.
                    if self.int_cols.iter().all(|&j| lb[j] >= ub[j]) {
                        if res.leaf_resolved {
                            return Ok(None);
                        }
                        return Err(unresolved_leaf());
                    }
                    force_branch_unfixed = true;
                    break;
                } else if !is_int_sol && frac_lazy_rounds < 4 && r.obj < self.cutoff() {
                    let x = &r.x[self.cur.m..];
                    let x_model: Vec<f64> = (0..self.n).map(|j| x[j] * self.data.col_scale[j]).collect();
                    let res = (lazy_cb.0)(&x_model, false);
                    if !res.cuts.is_empty() {
                        let mut added = Vec::with_capacity(res.cuts.len());
                        let share_globally = node.depth <= 6 || self.sh.cut_pool.read().unwrap().len() < 256;
                        for (coefs, rhs) in res.cuts {
                            let cut = super::cuts::Cut { coefs, rhs, efficacy: 1.0, split: None };
                            let pc = if share_globally {
                                let mut pool = self.sh.cut_pool.write().unwrap();
                                pool.add(&cut, &self.data.col_scale).or_else(|| {
                                    let id = self.sh.next_local_cut_id.fetch_add(1, AO::Relaxed);
                                    super::pool::PoolCut::from_lazy_cut(id, &cut, &self.data.col_scale, true)
                                })
                            } else {
                                let id = self.sh.next_local_cut_id.fetch_add(1, AO::Relaxed);
                                super::pool::PoolCut::from_lazy_cut(id, &cut, &self.data.col_scale, true)
                            };
                            if let Some(pc) = pc
                                && !self.active.iter().any(|c| c.hash == pc.hash)
                            {
                                added.push(pc);
                            }
                        }
                        if !added.is_empty() {
                            let keep: Vec<usize> = (0..self.active.len()).filter(|&k| r.stat[self.m + k] != St::Basic).collect();
                            let basis = self.remap_basis(&r.stat, &keep, added.len(), St::Basic);
                            let prev_active = self.active.clone();
                            self.switch_cuts(&keep, added);
                            let r2 = self.lp(lb, ub, Some(&basis), None).or_else(|_| self.lp(lb, ub, None, None));
                            if let Ok(r2) = r2 {
                                r = r2;
                                frac_lazy_rounds += 1;
                                continue;
                            }
                            self.set_active(prev_active);
                        }
                    }
                }
            }
            // cut rounds (once per node; the result goes through the checks above)
            if !cut_pass
                && self.want_node_cuts(node.depth)
                && !self.fractional(&r.x[self.cur.m..]).is_empty()
                && r.obj < self.cutoff()
            {
                cut_pass = true;
                let z0 = r.obj;
                r = self.node_cuts(lb, ub, r)?;
                let gain = match r.status {
                    LpStatus::Optimal => r.obj - z0,
                    // pruned: count the whole gap to the incumbent
                    LpStatus::Infeasible | LpStatus::Cutoff => (self.cutoff() - z0).clamp(0.0, 1e3 * (1.0 + z0.abs())),
                    _ => 0.0,
                };
                self.record_cut_gain(gain.max(0.0));
                continue;
            }
            break;
        }

        let cm = self.cur.m;
        let (safe_raw, root_rcs) = safe_dual_bound_lpdata(&self.cur, &r.d[..cm], lb, ub, is_root);
        let verified_obj = if safe_raw.is_finite() { safe_raw.min(r.obj) } else { r.obj };
        let lp_z = self.round_bound(verified_obj);
        if let Some(z_dbg) = self.debug_in_box(lb, ub)
            && lp_z > z_dbg + 1e-5 * (1.0 + z_dbg.abs())
        {
            let msg = format!("DEBUG SOLUTION VIOLATED BY NODE LP BOUND (lp_z={lp_z:.9e} > z_dbg={z_dbg:.9e})");
            #[cfg(test)]
            panic!("{msg}");
            #[cfg(not(test))]
            eprintln!("{msg}");
        }
        // A child's feasible region is a subset of its parent's, so the parent's
        // proven lower bound never weakens even if cuts were dropped on jump.
        let z = lp_z.max(node.bound);
        if z >= self.z_prune() - self.prune_tol() {
            self.sh.record_pruned_bound(z);
            self.ev(Ev::PruneBound);
            if lp_z >= self.z_prune() - self.prune_tol() {
                self.learn_cutoff(&r, lb, ub);
            }
            return Ok(None);
        }
        let x = &r.x[cm..];
        if is_root {
            let safe_d: Vec<f64> = if safe_raw.is_finite() && root_rcs.len() == self.n {
                (0..self.n)
                    .map(|j| match r.stat[cm + j] {
                        St::AtLower => root_rcs[j].lo.max(0.0),
                        St::AtUpper => root_rcs[j].hi.min(0.0),
                        _ => 0.0,
                    })
                    .collect()
            } else {
                r.d[cm..].to_vec()
            };
            *self.sh.root.lock().unwrap() = Some((verified_obj, x.to_vec(), safe_d, r.stat[cm..].to_vec()));
            self.sh.held[self.id].store(verified_obj.to_bits(), AO::Relaxed);
            self.report(crate::ProgressEvent::Root);
            self.reduced_cost_fixing();
            self.propagate_global();
        }

        let mut frac = self.fractional(x);
        if frac.is_empty() {
            if !force_branch_unfixed {
                let valid = if let Some(lazy_cb) = self.opts.internal.master.lazy_callback().cloned() {
                    // The bound may still be below the best completion here, so only a
                    // leaf whose integers are all fixed is closed by one.
                    self.try_lazy_incumbent(&lazy_cb, x, self.m).1 && self.branch_cols.iter().all(|&j| lb[j] >= ub[j])
                } else {
                    self.check_incumbent(x, self.m).is_ok()
                };
                if z >= self.z_prune() - self.prune_tol() {
                    self.sh.record_pruned_bound(z);
                    return Ok(None);
                }
                // The point closes the node only if the node's verified bound reaches its
                // objective. When the LP stopped short of its optimum the bound stays below,
                // and better points can be left among the integers that are still free.
                let proven = z >= self.z_prune() - self.prune_tol().max(1e-6 * (1.0 + z.abs()));
                let single = self.opts.pool_limit <= 1 || self.opts.internal.heuristic_depth > 0;
                if valid && single && (proven || self.opts.internal.master.lazy_callback().is_some()) {
                    return Ok(None);
                }
                if !valid && self.branch_cols.iter().all(|&j| lb[j] >= ub[j]) {
                    // The screen that rejected the point is on the scaled rows, and a cut scaled
                    // up by 100 fails it by noise. Nothing is left to branch on, so let the LP
                    // over the continuous columns decide: its optimum settles the leaf.
                    let mut fixed = x.to_vec();
                    for &j in &self.branch_cols {
                        fixed[j] = fixed[j].round();
                    }
                    if let Some(y) = self.with_integers_fixed(&fixed)
                        && self.check_incumbent(&y, self.m).is_ok()
                    {
                        return Ok(None);
                    }
                    return Err(unresolved_leaf());
                }
            }
            if let Some(&j) = self.branch_cols.iter().find(|&&j| lb[j] < ub[j]) {
                frac.push(j);
            } else {
                return Ok(None);
            }
        }
        self.run_node_heuristics(is_root, z, x, &frac, &r.stat, lb, ub);
        // heuristics may have found an incumbent that prunes this node
        if z >= self.z_prune() - self.prune_tol() {
            self.sh.record_pruned_bound(z);
            return Ok(None);
        }
        if self.should_restart(is_root, z) {
            // Re-push this node with its proven LP bound `z` so `pool.min_bound()`
            // stays valid if the restarted solve hits a limit without a better incumbent.
            self.push(Node { bound: z, ..node });
            self.sh.restart.store(true, AO::SeqCst);
            self.sh.set_stop(Limit::Nodes);
            return Ok(None);
        }

        // bound changes made at this node (reduced-cost tightening, strong
        // branching fixings) are passed on to both children
        self.lb0.copy_from_slice(lb);
        self.ub0.copy_from_slice(ub);
        if *NODE_RC && self.has_incumbent() && !self.node_rc_fixing(&r, lb, ub) {
            self.ev(Ev::PruneBound);
            return Ok(None);
        }
        let rc_fixed = (0..self.n).any(|k| lb[k] > self.lb0[k] || ub[k] < self.ub0[k]);
        if rc_fixed && !self.propagate(lb, ub) {
            self.ev(Ev::PruneProp);
            return Ok(None);
        }
        // If reduced-cost fixing + propagation already tightened some fractional
        // variables, prefer branching on a variable that is still unfixed.
        let unfixed_frac: Vec<usize> = frac.iter().copied().filter(|&k| lb[k] < ub[k]).collect();
        if unfixed_frac.is_empty() {
            // Reduced-cost fixing + propagation fixed every candidate integer variable:
            // push a single tightened leaf so its exact LP/lazy completion is checked.
            let mut ch = node.changes.clone();
            for &k in &self.int_cols {
                if lb[k] > self.lb0[k] || ub[k] < self.ub0[k] {
                    let bound = (
                        k,
                        if lb[k] > self.lb0[k] { lb[k] } else { f64::NEG_INFINITY },
                        if ub[k] < self.ub0[k] { ub[k] } else { f64::INFINITY },
                    );
                    ch = Some(std::sync::Arc::new(Path { bound, kind: 3, parent: ch }));
                }
            }
            return Ok(Some(Node {
                id: self.new_id(),
                changes: ch,
                basis: Some(std::sync::Arc::new(r.stat)),
                cuts: self.active.clone(),
                bound: z,
                depth: node.depth + 1,
                branch: None,
                ntight,
            }));
        }
        let branch_cands = &unfixed_frac[..];
        let (j, k_split, sb_gains, sb_decisions) =
            self.select_branch(branch_cands, x, lb, ub, &r.stat, r.obj, &branch_path, rc_fixed)?;
        if z >= self.z_prune() - self.prune_tol() {
            self.sh.record_pruned_bound(z);
            return Ok(None);
        }
        let mut changes = node.changes.clone();
        for &(k, kind) in &sb_decisions {
            let bound = if kind == 2 { (k, 1.0, f64::INFINITY) } else { (k, f64::NEG_INFINITY, 0.0) };
            changes = Some(std::sync::Arc::new(Path { bound, kind, parent: changes }));
            self.ev(Ev::NodeFixings);
        }
        if *PASS_FIXINGS {
            for &k in &self.int_cols {
                if sb_decisions.iter().any(|&(dk, _)| dk == k) {
                    continue;
                }
                if lb[k] > self.lb0[k] || ub[k] < self.ub0[k] {
                    let bound = (
                        k,
                        if lb[k] > self.lb0[k] { lb[k] } else { f64::NEG_INFINITY },
                        if ub[k] < self.ub0[k] { ub[k] } else { f64::INFINITY },
                    );
                    changes = Some(std::sync::Arc::new(Path { bound, kind: 3, parent: changes }));
                    self.ev(Ev::NodeFixings);
                }
            }
        }
        // When strong branching already proved both children infeasible/cut off
        // (and we are not recording a VIPR proof tree), prune immediately.
        let down_dead = sb_gains[0].is_infinite();
        let up_dead = sb_gains[1].is_infinite();
        if self.opts.internal.tree.is_none() && down_dead && up_dead {
            self.ev(Ev::PruneBound);
            return Ok(None);
        }
        self.ev(Ev::Branched);
        let k_up = k_split + 1.0;
        let f = (x[j] - k_split).clamp(0.0, 1.0);
        let is_bin_j = self.data.lb[self.m + j] == 0.0 && self.data.ub[self.m + j] == 1.0 && k_split == 0.0;
        let stat = match self.age_cuts(&r.stat) {
            Some(b) => b,
            None => r.stat.clone(),
        };
        let large = self.sh.pool.lock().unwrap().len() > POOL_BASIS_LIMIT;
        let basis = (!large).then(|| std::sync::Arc::new(stat));
        let cuts = self.active.clone();
        let child = |bound: (usize, f64, f64), up: bool, id: u64| {
            let kind = if is_bin_j { if up { 2 } else { 1 } } else { 0 };
            let changes = Some(std::sync::Arc::new(Path { bound, kind, parent: changes.clone() }));
            let g = sb_gains[up as usize];
            Node {
                id,
                changes,
                basis: basis.clone(),
                cuts: cuts.clone(),
                bound: if g.is_nan() {
                    z
                } else if g.is_finite() {
                    self.round_bound(r.obj + g).max(z)
                } else {
                    f64::INFINITY
                },
                depth: node.depth + 1,
                branch: Some((j, up, if up { 1.0 - f } else { f }, r.obj)),
                ntight,
            }
        };
        // On an LP plateau (strong branching moved the bound on neither
        // side), branch on a whole partitioning row containing `j` instead
        let tiny = 1e-9 * (1.0 + z.abs());
        let flat_sb = sb_gains.iter().all(|g| g.is_finite() && g.abs() <= tiny);
        // ... or the branching that created this node did not move it
        let flat_parent = node.branch.is_some_and(|(_, _, _, parent)| r.obj - parent <= tiny);
        let plateau = flat_sb || flat_parent;
        let gub = if plateau && !down_dead && !up_dead && self.opts.internal.tree.is_none() {
            self.plateau_split(j, x, lb, ub, *GUB_BRANCHING)
        } else {
            None
        };
        let (first, second): (Node, Option<Node>) = match gub {
            Some((left, right)) => {
                self.ev(Ev::GubBranched);
                // each child sets one half of the row's free columns to zero
                let side = |fix: &[usize]| {
                    let mut ch = changes.clone();
                    for &k in fix {
                        ch = Some(std::sync::Arc::new(Path { bound: (k, f64::NEG_INFINITY, 0.0), kind: 0, parent: ch }));
                    }
                    Node {
                        id: self.new_id(),
                        changes: ch,
                        basis: basis.clone(),
                        cuts: cuts.clone(),
                        bound: z,
                        depth: node.depth + 1,
                        branch: None,
                        ntight,
                    }
                };
                (side(&left), Some(side(&right)))
            }
            None if self.opts.internal.tree.is_none() && (down_dead || up_dead) => {
                // Strong branching proved one child infeasible/cut off: emit only the live child.
                let live = if down_dead {
                    child((j, k_up, f64::INFINITY), true, self.new_id())
                } else {
                    child((j, f64::NEG_INFINITY, k_split), false, self.new_id())
                };
                (live, None)
            }
            None => {
                let ids = (self.new_id(), self.new_id());
                self.record_split(TreeSplit { node: node.id, col: j, k: k_split, down: ids.0, up: ids.1 });
                let down = child((j, f64::NEG_INFINITY, k_split), false, ids.0);
                let up = child((j, k_up, f64::INFINITY), true, ids.1);
                if f > 0.5 { (up, Some(down)) } else { (down, Some(up)) }
            }
        };
        if self.opts.verbose && nodes.is_multiple_of(1000) {
            let (bound, open) = {
                let p = self.sh.pool.lock().unwrap();
                (p.min_bound().min(z), p.len())
            };
            eprintln!(
                "{:>8} nodes {:>9} its: incumbent {:+.10e}  bound {:+.10e}  open {}  depth {} z {:+.6e} cuts {} ({:.2}s)",
                nodes,
                self.sh.iterations.load(AO::Relaxed),
                self.to_user(self.z_inc()),
                self.to_user(bound),
                open,
                node.depth,
                self.to_user(z),
                self.active.len(),
                self.start.elapsed().as_secs_f64()
            );
        }
        Ok(match self.opts.node_selection {
            NodeSelection::BestBound => {
                self.push(first);
                if let Some(sec) = second {
                    self.push(sec);
                }
                None
            }
            NodeSelection::DepthFirst => {
                if let Some(sec) = second {
                    self.push(sec);
                }
                Some(first)
            }
            NodeSelection::Hybrid => {
                if let Some(sec) = second {
                    self.push(sec);
                }
                let q = *PLUNGE_Q;
                let zi = self.z_inc();
                if q.is_finite() && zi.is_finite() {
                    let best = self.sh.pool.lock().unwrap().min_bound().min(first.bound);
                    if first.bound - best > q * (zi - best) {
                        self.push(first);
                        return Ok(None);
                    }
                }
                Some(first)
            }
        })
    }
}

/// Floor split point `k` guaranteed to partition `[lb, ub]` strictly (`k >= lb` and `k + 1 <= ub`)
/// whenever `lb < ub`.
#[inline]
fn split_floor(v: f64, lb: f64, ub: f64) -> f64 {
    let mut k = v.floor();
    if lb < ub {
        if lb.is_finite() && k < lb {
            k = lb;
        }
        if ub.is_finite() && k >= ub {
            k = ub - 1.0;
        }
    }
    k
}

/// A leaf with all integers fixed that can be neither accepted nor ruled out.
fn unresolved_leaf() -> Error {
    Error::Numerical("integer leaf failed validation before its bound was closed".into())
}
