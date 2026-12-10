//! Dual/primal simplex loops, Phase 1, and warm-start resolve.

use super::super::params::{LpResult, LpStatus, nonbasic_status};
use super::{
    CHUZC_PRUNE_BETA, End, Engine, Factor, INF_TRACK_DENSITY, NONE, Stop, TAU_PARTIAL_GAIN, TAU_PROBE, TOLERANCE_SHARE, WorkVec,
    farkas_proves_infeasible, infeasibility,
};
use crate::solution::BasisStatus as St;

/// The largest cost shift taken on to step past a breakpoint whose pivot element is too
/// small to use. Shifts change the problem being solved until they are removed, so beyond
/// this the row is given up on instead, as it was before.
///
/// The value is the largest cost perturbation the engine applies itself (`perturb_costs`:
/// 1e-7, raised tenfold at a time to at most 1e-4 when the simplex stalls), so a shift is
/// never a larger change than one it already makes. The model of issue #79 needs shifts of
/// up to 2.6e-5, at a tolerance of 1e-9.
const PASS_SHIFT_CAP: f64 = 1e-4;

/// The primal ratio test takes an entry under the pivot tolerance as the pivot only when
/// the step would otherwise move that entry's variable this many tolerances past its
/// bound: far enough that the dual simplex would have to undo the step again.
const SMALL_PIVOT_OVERSHOOT: f64 = 1e3;

/// Entries at or under this size are rounding noise and never a pivot.
const SMALL_PIVOT_FLOOR: f64 = 1e-9;

/// Pivots without progress after which the primal simplex gives up: 50 of them
/// switch it to Bland's rule, and this many more, still without progress, are a
/// cycle in the rounding that no pivot rule ends.
const PRIMAL_STALL_LIMIT: usize = 500;

impl<F: Factor> Engine<'_, F> {
    // ----- dual simplex --------------------------------------------------------------

    fn dual_loop(&mut self, cutoff: f64) -> Result<End, Stop> {
        let tol_piv = self.params.tol_piv;
        let mut best_obj = f64::NEG_INFINITY;
        let mut last_progress = self.iterations;
        // last real objective progress (not reset by perturbations)
        let mut last_gain = self.iterations;
        let mut seen_refactors = u64::MAX;
        let obj_every: u64 = if self.nt > 100_000 { 32 } else { 8 };
        self.inf_ok = false;
        loop {
            self.check_limits()?;
            if self.recomputes != seen_refactors {
                // fresh reduced costs: restore dual feasibility if it was lost
                seen_refactors = self.recomputes;
                self.repair_dual();
            }
            // the objective costs O(m + n): evaluate it less often on large
            // problems (cutoff and stall detection only need a sample)
            if self.iterations.is_multiple_of(obj_every) {
                let mut obj = self.objective();
                // The dual objective is a valid bound only for the true costs.
                if cutoff < f64::MAX {
                    let cutoff_tol = 1e-9 * (1.0 + cutoff.abs());
                    if !self.perturbed && obj > cutoff + cutoff_tol {
                        if !self.fresh {
                            self.refresh();
                            seen_refactors = self.recomputes;
                            self.repair_dual();
                            obj = self.objective();
                        }
                        if !self.perturbed && obj > cutoff + cutoff_tol && !(0..self.nt).any(|k| self.dual_infeasible(k)) {
                            return Ok(End::Cutoff);
                        }
                    }
                }
                if obj > best_obj + 1e-9 * (1.0 + obj.abs()) {
                    best_obj = obj;
                    last_progress = self.iterations;
                    last_gain = self.iterations;
                } else if self.iterations - last_gain > 10_000 + 2 * self.nt as u64 {
                    // Perturbations did not break the stall: typically
                    // round-off at huge (artificial) bounds re-creating tiny
                    // infeasibilities forever. With artificial bounds, let
                    // the driver fall back to the auxiliary problem;
                    // otherwise give up (the callers have fallbacks).
                    self.diag.stalls += 1;
                    if self.art_active {
                        return Ok(End::Infeasible);
                    }
                    return Err(Stop::Numerical);
                } else if self.iterations - last_progress > 100 {
                    // stalling on a degenerate vertex: perturb the costs,
                    // more strongly each time
                    self.perturb_scale = (self.perturb_scale * 10.0).min(1e3);
                    self.perturb_costs();
                    self.flip_to_dual_feasible();
                    last_progress = self.iterations;
                }
            }

            if self.prof_on && self.iterations.is_multiple_of(1000) {
                let (mut ninf, mut sinf) = (0, 0.0);
                for pos in 0..self.m {
                    let v = self.primal_infeasible(self.head[pos]);
                    if v != 0.0 {
                        ninf += 1;
                        sinf += v.abs();
                    }
                }
                let ndinf = (0..self.nt)
                    .filter(|&k| self.dual_infeasible(k) && !(self.lb[k].is_finite() && self.ub[k].is_finite()))
                    .count();
                eprintln!(
                    "{:>8} dual obj {:+.10e}  pinf {ninf} ({sinf:.3e})  dinf {ndinf}  refactors {}",
                    self.iterations,
                    self.objective(),
                    self.diag.refactors
                );
            }
            self.tick(0);
            // CHUZR: dual steepest edge
            let p = self.chuzr_list();
            if p == NONE {
                if !self.fresh {
                    self.refresh();
                    continue;
                }
                if !self.taboo_list.is_empty() {
                    // every remaining infeasible row has only unacceptable pivots
                    return Err(Stop::Numerical);
                }
                return Ok(End::Optimal);
            }
            self.tick(1);
            let leaving = self.head[p];
            let delta = self.primal_infeasible(leaving);
            let to_upper = delta > 0.0;

            // BTRAN
            self.rho.clear();
            self.rho.add(p, 1.0);
            self.factor.btran(&mut self.rho);
            // exact DSE weight of the leaving row
            let mut wp = 0.0;
            self.rho.for_each(|_, v| wp += v * v);
            self.w[p] = wp.max(1e-12);

            self.tick(2);
            // PRICE and CHUZC
            let sigma = if to_upper { 1.0 } else { -1.0 };
            self.price();
            self.tick(3);
            let (q, small_cands) = self.chuzc(delta, sigma, self.ptol[leaving]);
            if q == NONE {
                if !self.fresh {
                    self.refresh();
                    continue;
                }
                if small_cands > 0 {
                    // only rejected tiny pivots could limit the step: the
                    // infeasibility proof is not trustworthy, try another row
                    self.set_taboo(p);
                    continue;
                }
                // No breakpoint limits the dual step: the dual is unbounded.
                if self.verify_infeasible() {
                    self.farkas = Some(self.rho.val.clone());
                    return Ok(End::Infeasible);
                }
                self.diag.rejected_certificates += 1;
                if self.art_active {
                    // With artificial bounds the proof may fail only because
                    // of their size: let the phase-1 driver fall back to the
                    // auxiliary problem (which works on the true bounds).
                    return Ok(End::Infeasible);
                }
                // Not provably infeasible, and no pivot: the row is feasible, if at all,
                // only at the bounds of its other variables. Take them there.
                if self.flip_without_pivot() || self.absorb_in_tolerances(p, delta) {
                    continue;
                }
                // More than the tolerances can take up: infeasible after all, by a margin
                // that is small next to the bounds and large next to the tolerances.
                if self.verify_infeasible_within_tolerances() {
                    self.farkas = Some(self.rho.val.clone());
                    return Ok(End::Infeasible);
                }
                if self.allow_shift {
                    // The infeasibility cannot be proven: treat it as noise and
                    // widen the violated bound to the current value.
                    self.shift_bound(leaving);
                } else {
                    self.set_taboo(p);
                }
                continue;
            }
            let alpha_r = self.row.val[q];

            self.tick(4);
            // FTRAN on the entering column
            self.col.clear();
            {
                let (col, data, m) = (&mut self.col, &*self.data, self.m);
                if q < m {
                    col.add(q, 1.0);
                } else {
                    let j = q - m;
                    for t in data.col_start[j]..data.col_start[j + 1] {
                        col.add(data.row_idx[t], -data.vals[t]);
                    }
                }
            }
            // right-hand side of the bound flips: sum N_j dx_j
            self.aux.clear();
            for t in 0..self.flips.len() {
                let k = self.flips[t];
                let dx = if self.stat[k] == St::AtLower { self.ub[k] - self.lb[k] } else { self.lb[k] - self.ub[k] };
                let aux = &mut self.aux;
                let (data, m) = (&*self.data, self.m);
                if k < m {
                    aux.add(k, dx);
                } else {
                    let j = k - m;
                    for t2 in data.col_start[j]..data.col_start[j + 1] {
                        aux.add(data.row_idx[t2], -data.vals[t2] * dx);
                    }
                }
            }
            self.factor.ftran(&mut self.col, true);
            if self.prof_on {
                self.diag.row_nnz += self.row.idx.len() as u64;
                self.diag.col_nnz += self.col.idx.len() as u64;
            }
            let alpha_c = self.col.val[p];
            let err = (alpha_c - alpha_r).abs() / (1.0 + alpha_r.abs());
            self.diag.max_alpha_err = self.diag.max_alpha_err.max(err);
            if self.diag.min_pivot == 0.0 || alpha_c.abs() < self.diag.min_pivot {
                self.diag.min_pivot = alpha_c.abs();
            }
            if err > 1e-7 || alpha_c.abs() < tol_piv {
                self.diag.mismatch += 1;
                self.need_refine = true;
                if !self.fresh {
                    self.refactor();
                    continue;
                }
                if alpha_c.abs() < tol_piv {
                    // cannot pivot on this element; skip this row for now
                    self.diag.tiny_pivot += 1;
                    self.need_refine = true;
                    self.set_taboo(p);
                    continue;
                }
            }
            // A slightly dual infeasible (or free) entering variable would
            // make the dual step go backwards (or overshoot other
            // breakpoints): shift its cost so that the step is zero.
            if (sigma * alpha_r) * self.d[q] < 0.0 || (self.stat[q] == St::Free && self.d[q] != 0.0) {
                self.cost[q] -= self.d[q];
                self.d[q] = 0.0;
                self.perturbed = true;
                self.diag.cost_shifts += 1;
            }

            self.tick(5);
            // DSE: tau = B^{-1} rho. The weight update needs tau only on
            // the pattern of the entering column: when that pattern's
            // closure in U is much smaller than tau, solve for it alone.
            self.tau.clear();
            {
                let (tau, rho) = (&mut self.tau, &self.rho);
                rho.for_each(|i, v| tau.add(i, v));
            }
            let probe = self.iterations.is_multiple_of(TAU_PROBE);
            let partial = !probe && self.closure_avg * TAU_PARTIAL_GAIN < self.tau_avg;
            let mut done = false;
            if partial && let Some(n) = self.factor.ftran_partial(&mut self.tau, &self.col.idx) {
                self.closure_avg = 0.9 * self.closure_avg + 0.1 * n as f64;
                self.diag.tau_partial += 1;
                done = true;
            }
            if !done {
                self.factor.ftran(&mut self.tau, false);
                let n = self.tau.idx.len() as f64;
                self.tau_avg = 0.9 * self.tau_avg + 0.1 * n;
                if !partial && self.closure_avg == 0.0 {
                    // first estimate of the closure: the column's pattern
                    self.closure_avg = self.col.idx.len() as f64;
                }
                if self.prof_on {
                    self.diag.tau_nnz += self.tau.idx.len() as u64;
                }
            }

            self.tick(6);
            // bound flips: x_B -= B^{-1} sum N_j dx_j
            if !self.flips.is_empty() {
                for t in 0..self.flips.len() {
                    let k = self.flips[t];
                    let (to, st) =
                        if self.stat[k] == St::AtLower { (self.ub[k], St::AtUpper) } else { (self.lb[k], St::AtLower) };
                    self.stat[k] = st;
                    self.x[k] = to;
                }
                self.factor.ftran(&mut self.aux, false);
                if self.prof_on {
                    self.diag.aux_nnz += self.aux.idx.len() as u64;
                }
                let (aux, x, head) = (&self.aux, &mut self.x, &self.head);
                aux.for_each(|i, v| x[head[i]] -= v);
                if self.inf_ok && self.aux.idx.len() * INF_TRACK_DENSITY < self.m {
                    for t in 0..self.aux.idx.len() {
                        let i = self.aux.idx[t];
                        self.inf_touch(i);
                    }
                } else {
                    self.inf_ok = false;
                }
            }

            self.tick(7);
            // dual update
            let theta_d = self.d[q] / alpha_r;
            if theta_d.abs() < 1e-12 {
                self.diag.degenerate_dual += 1;
            }
            for &k in &self.row.idx {
                self.d[k] -= theta_d * self.row.val[k];
            }
            self.d[leaving] = -theta_d;
            self.shift_passed_costs();

            // primal update
            let bound = if to_upper { self.ub[leaving] } else { self.lb[leaving] };
            let dq = (self.x[leaving] - bound) / alpha_c;
            // DSE weight update (Forrest & Goldfarb 1992) fused with it
            let wp = self.w[p];
            if self.col.sparse {
                // update x_B on the column's pattern, and its infeasibilities
                let ptol = &self.ptol;
                // (for a dense column, rebuilding the list in the next
                // CHUZR is cheaper than tracking it entry by entry)
                let track = self.inf_ok && self.col.idx.len() * INF_TRACK_DENSITY < self.m;
                if !track {
                    self.inf_ok = false;
                }
                let (col, x, head, lb, ub) = (&self.col, &mut self.x, &self.head, &self.lb, &self.ub);
                let (inf_sq, in_inf, inf_list) = (&mut self.inf_sq, &mut self.in_inf, &mut self.inf_list);
                let (tau, w) = (&self.tau.val, &mut self.w);
                let inv_alpha = 1.0 / alpha_c;
                for &i in &col.idx {
                    let v = col.val[i];
                    let k = head[i];
                    let xn = x[k] - v * dq;
                    x[k] = xn;
                    if i == p {
                        continue;
                    }
                    let ratio = v * inv_alpha;
                    w[i] = (w[i] - 2.0 * ratio * tau[i] + ratio * ratio * wp).max(1e-4);
                    if track {
                        let f = infeasibility(xn, lb[k], ub[k], ptol[k]);
                        inf_sq[i] = f * f;
                        if f != 0.0 && !in_inf[i] {
                            in_inf[i] = true;
                            inf_list.push(i);
                        }
                    }
                }
            } else {
                let (col, x, head) = (&self.col, &mut self.x, &self.head);
                col.for_each(|i, v| x[head[i]] -= v * dq);
                self.inf_ok = false;
                // w[p] is overwritten immediately below; branchless SIMD update over all m rows.
                crate::simd::dse_update_dense(&mut self.w, &self.col.val, &self.tau.val, 1.0 / alpha_c, wp);
            }
            self.x[q] += dq;

            self.w[p] = (wp / (alpha_c * alpha_c)).max(1e-4);

            self.tick(8);
            self.basis_change(p, q, to_upper);
            if self.inf_ok {
                self.inf_touch(p);
            }
            self.tick(9);
        }
    }

    /// The breakpoints CHUZC stepped past are slightly dual infeasible after the dual
    /// update: shift their costs so that they sit at zero instead.
    fn shift_passed_costs(&mut self) {
        for t in 0..self.passed.len() {
            let k = self.passed[t].2;
            let wrong = match self.stat[k] {
                St::AtLower => self.d[k] < 0.0,
                St::AtUpper => self.d[k] > 0.0,
                St::Free => self.d[k] != 0.0,
                _ => false,
            };
            if wrong {
                self.cost[k] -= self.d[k];
                self.d[k] = 0.0;
                self.perturbed = true;
                self.diag.cost_shifts += 1;
            }
        }
        self.passed.clear();
    }

    /// CHUZC: bound-flipping ratio test with Harris tolerances on the pivot
    /// row in `row_val`/`row_idx`. Fills `flips`; returns the entering
    /// variable (or NONE) and whether only tiny pivots blocked the step.
    /// `delta` is the bound violation of the leaving variable and `tol_leaving`
    /// its bound tolerance.
    fn chuzc(&mut self, delta: f64, sigma: f64, tol_leaving: f64) -> (usize, usize) {
        let (q, small_cands, passed) = self.chuzc_pass(delta, sigma, tol_leaving, true);
        if !passed {
            return (q, small_cands);
        }
        // Pruning keeps nothing beyond the first candidate that cannot flip, and the
        // one that set that limit was stepped past: look again at the whole row.
        let (q, small_cands, _) = self.chuzc_pass(delta, sigma, tol_leaving, false);
        (q, small_cands)
    }

    /// One CHUZC over the pivot row, with or without pruning of the candidates
    /// that cannot be reached. Also returns whether any breakpoint was stepped past.
    fn chuzc_pass(&mut self, delta: f64, sigma: f64, tol_leaving: f64, prune: bool) -> (usize, usize, bool) {
        let tol_piv = self.params.tol_piv;
        let tol_dj = self.params.tol_dj;
        // CHUZC: bound-flipping ratio test. One pass over the row collects
        // the candidates with their ratios and the largest entry. A
        // candidate that cannot flip (one infinite bound) ends the step at
        // its relaxed ratio at the latest, so candidates with a larger ratio
        // are never reached and need not be kept (`bound`; only candidates
        // safely above the noise level set it).
        let mut bf = std::mem::take(&mut self.bfrt);
        let mut row_max: f64;
        let mut prune = prune;
        loop {
            bf.clear();
            row_max = 0.0;
            let mut bound = f64::INFINITY;
            let (row, stat, d, lb, ub) = (&self.row, &self.stat, &self.d, &self.lb, &self.ub);
            for &k in &row.idx {
                let a = row.val[k];
                let st = stat[k];
                if st == St::Fixed {
                    continue;
                }
                row_max = row_max.max(a.abs());
                let beta = sigma * a;
                let right_sign = match st {
                    St::AtLower => beta > 0.0,
                    St::AtUpper => beta < 0.0,
                    St::Free => beta != 0.0,
                    _ => false,
                };
                // Entries above the noise level limit the step; only those
                // above the pivot tolerance may be chosen as the pivot.
                if !right_sign || beta.abs() <= 1e-9 {
                    continue;
                }
                let (r, h) = if st == St::Free {
                    (0.0, 0.0)
                } else {
                    let dk = d[k];
                    let inv_beta = 1.0 / beta;
                    ((dk * inv_beta).max(0.0), ((dk + tol_dj.copysign(beta)) * inv_beta).max(0.0))
                };
                if r > bound {
                    continue;
                }
                if prune && beta.abs() > CHUZC_PRUNE_BETA {
                    let boxed = match st {
                        St::AtLower => ub[k].is_finite(),
                        St::AtUpper => lb[k].is_finite(),
                        _ => false,
                    };
                    if !boxed {
                        bound = bound.min(h);
                    }
                }
                bf.push((r, h, k, beta));
            }
            if prune && 1e-12 * row_max >= CHUZC_PRUNE_BETA {
                // the noise level could drop a bounding candidate: redo
                prune = false;
                continue;
            }
            break;
        }
        // pivot tolerance: absolute, and relative to the largest row entry
        let piv = tol_piv.max(1e-9 * row_max);
        let noise = 1e-9f64.max(1e-12 * row_max);
        if noise > 1e-9 {
            bf.retain(|e| e.3.abs() > noise);
        }
        let mut small_cands = 0usize;
        let mut slope = delta.abs();
        self.flips.clear();
        self.passed.clear();
        let mut q = NONE;
        // Passes over the remaining candidates (Maros 2003, Koberstein
        // 2005): the Harris bound tmax is the minimum relaxed ratio; the
        // group is every candidate with ratio <= tmax. A group is flipped
        // when the slope stays positive, otherwise the pivot is chosen in
        // it. Usually only a few passes are needed, so no sort.
        let mut i = 0;
        while i < bf.len() {
            let mut tmax = f64::INFINITY;
            for t in i..bf.len() {
                tmax = tmax.min(bf[t].1);
            }
            // move the group to bf[i..j]
            let mut j = i;
            let mut reduction = 0.0;
            let mut best_k = NONE;
            let mut best_beta = 0.0;
            let mut best_r = f64::INFINITY;
            for t in i..bf.len() {
                if bf[t].0 <= tmax {
                    let (r, _, k, beta) = bf[t];
                    reduction += beta.abs() * (self.ub[k] - self.lb[k]);
                    // largest pivot; among equal ones the smallest ratio
                    let b = beta.abs();
                    // ties broken by index so that the choice does not
                    // depend on the order of the row's entries
                    if b > piv && (b > best_beta || (b == best_beta && (r < best_r || (r == best_r && k < best_k)))) {
                        best_beta = b;
                        best_r = r;
                        best_k = k;
                    }
                    bf.swap(j, t);
                    j += 1;
                }
            }
            if j == i {
                // cannot happen (tmax >= the smallest ratio); guard anyway
                j = i + 1;
            }
            // Flip the group only if the leaving variable stays clearly
            // infeasible afterwards; otherwise pivot within the group.
            if slope - reduction > tol_leaving && reduction.is_finite() {
                slope -= reduction;
                for t in i..j {
                    self.flips.push(bf[t].2);
                }
                i = j;
                continue;
            }
            if best_k == NONE && slope - reduction >= -tol_leaving && reduction.is_finite() {
                // Nothing in the group is large enough to pivot on, and every one of
                // them is boxed: flipping them brings the leaving variable to its bound
                // and no further. That is the step, with or without a pivot after it;
                // the caller takes the flips alone when no later breakpoint gives one.
                slope -= reduction;
                for t in i..j {
                    self.flips.push(bf[t].2);
                }
                i = j;
                continue;
            }
            if best_k == NONE {
                // Only entries under the pivot tolerance bound the step here, and
                // they cannot be flipped. As in the textbook Harris test, such
                // entries do not limit the step: go on to the next breakpoint.
                // Each is left dual infeasible by its entry times the extra step,
                // which the caller removes by shifting its cost.
                for t in i..j {
                    self.passed.push((bf[t].0, bf[t].3.abs(), bf[t].2));
                }
                i = j;
                continue;
            }
            // each entry stepped past is shifted by itself times the extra step
            if self.passed.iter().all(|&(r, b, _)| (best_r - r) * b <= PASS_SHIFT_CAP) {
                q = best_k;
            }
            break;
        }
        let passed = !self.passed.is_empty();
        if q == NONE && passed {
            // the step is blocked only by unacceptably small pivots
            small_cands += 1;
            self.passed.clear();
        }
        self.bfrt = bf;
        (q, small_cands, passed)
    }

    // ----- primal simplex (phase 2) -------------------------------------------------

    fn primal_loop(&mut self) -> Result<End, Stop> {
        let tol_piv = self.params.tol_piv;
        let mut stalled = 0usize;
        let mut recoveries = 0usize;
        // The objective, kept up to date pivot by pivot, to judge progress by. A step
        // of 1e-13 is no step on a model whose values run to 1e3, and a run of them
        // can circle through bases for ever while each looks like progress; a pivot
        // counts as progress only when it improves the objective by more than 1e-9
        // of its size, as in the dual simplex.
        let mut obj: f64 = (0..self.nt).map(|k| self.cost[k] * self.x[k]).sum();
        let progress = |obj: &mut f64, gain: f64, stalled: &mut usize| {
            if gain > 1e-9 * (1.0 + obj.abs()) {
                *stalled = 0;
            } else {
                *stalled += 1;
            }
            *obj -= gain;
        };
        loop {
            self.check_limits()?;
            if stalled > PRIMAL_STALL_LIMIT {
                // Bland's rule ends every cycle in exact arithmetic, not in rounding:
                // two copies of one column can swap for ever on reduced costs that
                // are noise. Give up; the caller has the dual simplex, which has
                // cost perturbation against stalls, to fall back on.
                self.diag.stalls += 1;
                return Err(Stop::Numerical);
            }
            let bland = stalled > 50;
            // CHUZC: Dantzig (or Bland's rule when stalling)
            let mut q = NONE;
            let mut best = 0.0;
            for k in 0..self.nt {
                if !self.ptaboo[k] && self.dual_infeasible(k) {
                    if bland {
                        q = k;
                        break;
                    }
                    if self.d[k].abs() > best {
                        best = self.d[k].abs();
                        q = k;
                    }
                }
            }
            if q == NONE {
                if !self.fresh {
                    self.refresh();
                    continue;
                }
                if !self.ptaboo_list.is_empty() {
                    return Err(Stop::Numerical);
                }
                if (0..self.m).any(|pos| self.primal_infeasible(self.head[pos]) != 0.0) {
                    if recoveries >= 3 {
                        return Err(Stop::Numerical);
                    }
                    recoveries += 1;
                    match self.dual_with_shifts(f64::INFINITY)? {
                        End::Infeasible => return Ok(End::Infeasible),
                        End::Optimal => {
                            if self.perturbed {
                                self.perturbed = false;
                                self.cost.copy_from_slice(&self.base_cost);
                                self.compute_dual();
                            }
                            self.w.fill(1.0);
                            stalled = 0;
                            continue;
                        }
                        _ => return Err(Stop::Numerical),
                    }
                }
                return Ok(End::Optimal);
            }
            let dir = if self.d[q] < 0.0 { 1.0 } else { -1.0 };
            let d_q = self.d[q].abs();

            self.col.clear();
            {
                let (col, data, m) = (&mut self.col, &*self.data, self.m);
                if q < m {
                    col.add(q, 1.0);
                } else {
                    let j = q - m;
                    for t in data.col_start[j]..data.col_start[j + 1] {
                        col.add(data.row_idx[t], -data.vals[t]);
                    }
                }
            }
            self.factor.ftran(&mut self.col, true);

            // Ratio test: Harris two-pass normally, exact min-ratio + smallest
            // variable index under Bland's rule.
            let mut tmax = f64::INFINITY;
            {
                let (col, head, x, lb, ub, ptol) = (&self.col, &self.head, &self.x, &self.lb, &self.ub, &self.ptol);
                col.for_each(|i, a| {
                    if a.abs() <= tol_piv {
                        return;
                    }
                    let k = head[i];
                    // the same tolerance the variable's feasibility is judged by
                    let tol = if bland { 0.0 } else { ptol[k] };
                    let rate = -dir * a;
                    let r = if rate < 0.0 {
                        if lb[k].is_finite() { ((x[k] - lb[k] + tol) / -rate).max(0.0) } else { f64::INFINITY }
                    } else if ub[k].is_finite() {
                        ((ub[k] - x[k] + tol) / rate).max(0.0)
                    } else {
                        f64::INFINITY
                    };
                    tmax = tmax.min(r);
                });
            }
            let mut p = NONE;
            let mut best_a = 0.0;
            let mut best_k = usize::MAX;
            let mut step = 0.0;
            let mut to_upper = false;
            {
                let (col, head, x, lb, ub) = (&self.col, &self.head, &self.x, &self.lb, &self.ub);
                let lim = if bland { tmax + 1e-12 * (1.0 + tmax) } else { tmax };
                col.for_each(|i, a| {
                    if a.abs() <= tol_piv {
                        return;
                    }
                    let k = head[i];
                    let rate = -dir * a;
                    let (dist, up) = if rate < 0.0 {
                        if !lb[k].is_finite() {
                            return;
                        }
                        (((x[k] - lb[k]) / -rate).max(0.0), false)
                    } else {
                        if !ub[k].is_finite() {
                            return;
                        }
                        (((ub[k] - x[k]) / rate).max(0.0), true)
                    };
                    if dist <= lim {
                        let better = if bland { k < best_k } else { a.abs() > best_a };
                        if better {
                            best_a = a.abs();
                            best_k = k;
                            p = i;
                            step = dist;
                            to_upper = up;
                        }
                    }
                });
            }
            let range = self.ub[q] - self.lb[q];
            if p == NONE || range <= step {
                // An entry too small to pivot on does not block a step of ordinary
                // length, which moves its variable by less than the tolerances. Over a
                // long step it does: a range of 1e7 through an entry of 1e-8 is a tenth.
                // When the step about to be taken would push such a variable clearly
                // outside its bound, that entry is the pivot after all.
                let reach = if p == NONE { range } else { step };
                let (col, head, x, lb, ub, ptol) = (&self.col, &self.head, &self.x, &self.lb, &self.ub, &self.ptol);
                let mut nearest = f64::INFINITY;
                col.for_each(|i, a| {
                    if a.abs() > tol_piv || a.abs() <= SMALL_PIVOT_FLOOR {
                        return;
                    }
                    let k = head[i];
                    let rate = -dir * a;
                    let (room, up) = if rate < 0.0 { (x[k] - lb[k], false) } else { (ub[k] - x[k], true) };
                    if !room.is_finite() || reach * rate.abs() <= room + SMALL_PIVOT_OVERSHOOT * ptol[k] {
                        return;
                    }
                    let dist = (room / rate.abs()).max(0.0);
                    if dist < nearest {
                        nearest = dist;
                        p = i;
                        step = dist;
                        to_upper = up;
                    }
                });
            }
            if range.is_finite() && (p == NONE || range <= step) {
                // bound flip of the entering variable
                let dx = dir * range;
                self.stat[q] = if dir > 0.0 { St::AtUpper } else { St::AtLower };
                self.x[q] += dx;
                let (col, x, head) = (&self.col, &mut self.x, &self.head);
                col.for_each(|i, v| x[head[i]] -= v * dx);
                progress(&mut obj, d_q * range, &mut stalled);
                self.iterations += 1;
                self.diag.primal_flips += 1;
                self.fresh = false;
                continue;
            }
            if p == NONE {
                if !self.fresh {
                    self.refresh();
                    continue;
                }
                if self.verify_unbounded(q, dir) {
                    return Ok(End::Unbounded);
                }
                self.diag.rejected_certificates += 1;
                self.ptaboo[q] = true;
                self.ptaboo_list.push(q);
                continue;
            }
            let alpha_c = self.col.val[p];

            // pivot row for the dual update
            self.rho.clear();
            self.rho.add(p, 1.0);
            self.factor.btran(&mut self.rho);
            self.price();
            let alpha_r = self.row.val[q];
            if (alpha_c - alpha_r).abs() > 1e-7 * (1.0 + alpha_r.abs()) && !self.fresh {
                self.refactor();
                continue;
            }
            let leaving = self.head[p];
            let theta_d = self.d[q] / alpha_c;
            for &k in &self.row.idx {
                self.d[k] -= theta_d * self.row.val[k];
            }
            self.d[leaving] = -theta_d;

            let dq = dir * step;
            {
                let (col, x, head) = (&self.col, &mut self.x, &self.head);
                col.for_each(|i, v| x[head[i]] -= v * dq);
            }
            progress(&mut obj, d_q * step, &mut stalled);
            self.x[q] += dq;
            self.w[p] = 1.0;
            self.diag.primal_iters += 1;
            self.basis_change(p, q, to_upper);
        }
    }

    // ----- driver --------------------------------------------------------------------

    /// Run the solver. `cutoff` (internal minimization sense) enables early
    /// termination of the dual simplex; it disables cost perturbation.
    pub fn run(&mut self, cutoff: f64) -> Result<LpStatus, Stop> {
        self.refactor();
        let r = self.run_core(cutoff);
        self.restore_tolerance_shifts();
        if std::env::var_os("FEASIBLE_ENGINE_DEBUG").is_some() {
            eprintln!("engine: iterations={} {:?}", self.iterations, self.diag);
        }
        r
    }

    /// Replace the objective: the costs of the columns, in internal space
    /// (minimization, scaled). Takes effect at the next [`Self::resolve`].
    pub fn set_col_costs(&mut self, col_cost: &[f64]) {
        let m = self.m;
        self.base_cost[m..].copy_from_slice(col_cost);
    }

    /// Re-solve with new column bounds, reusing the current factorization
    /// unless `basis` has a different set of basic variables.
    pub fn resolve(
        &mut self,
        col_lb: &[f64],
        col_ub: &[f64],
        basis: Option<&[St]>,
        cutoff: f64,
        iteration_limit: u64,
    ) -> Result<LpStatus, Stop> {
        self.resolve_inner(col_lb, col_ub, None, basis, cutoff, iteration_limit)
    }

    /// Re-solve with new column bounds and, for this solve only, other column
    /// costs (internal space) as the working costs, reusing the current
    /// factorization and basis. The engine's objective stays what it was (see
    /// [`Self::set_col_costs`] to change it): the next call to [`Self::resolve`]
    /// works with it again.
    pub fn resolve_with_costs(
        &mut self,
        col_lb: &[f64],
        col_ub: &[f64],
        col_cost: &[f64],
        basis: Option<&[St]>,
        cutoff: f64,
        iteration_limit: u64,
    ) -> Result<LpStatus, Stop> {
        self.resolve_inner(col_lb, col_ub, Some(col_cost), basis, cutoff, iteration_limit)
    }

    fn resolve_inner(
        &mut self,
        col_lb: &[f64],
        col_ub: &[f64],
        col_cost: Option<&[f64]>,
        basis: Option<&[St]>,
        cutoff: f64,
        iteration_limit: u64,
    ) -> Result<LpStatus, Stop> {
        let m = self.m;
        self.iter_start = self.iterations;
        self.farkas = None;
        self.iter_cap = self.iterations.saturating_add(iteration_limit);
        // reset per-solve state
        let had_cost_change = col_cost.is_some() || self.perturbed || (0..self.nt).any(|k| self.cost[k] != self.base_cost[k]);
        let had_shifts = !self.shifts.is_empty();
        match col_cost {
            Some(c_cols) => {
                self.cost[..m].fill(0.0);
                self.cost[m..].copy_from_slice(c_cols);
            }
            None => self.cost.copy_from_slice(&self.base_cost),
        }
        self.perturbed = false;
        self.perturb_scale = 1.0;
        self.dtol.copy_from_slice(&self.base_dtol);
        self.shifts.clear();
        self.tolerance_shifts.clear();
        self.absorb_boost = 1.0;
        for &t in &self.taboo_list {
            self.taboo[t] = false;
        }
        self.taboo_list.clear();
        for &t in &self.ptaboo_list {
            self.ptaboo[t] = false;
        }
        self.ptaboo_list.clear();
        // bounds
        self.orig_lb[..m].copy_from_slice(&self.data.lb[..m]);
        self.orig_ub[..m].copy_from_slice(&self.data.ub[..m]);
        self.orig_lb[m..].copy_from_slice(col_lb);
        self.orig_ub[m..].copy_from_slice(col_ub);
        self.lb.copy_from_slice(&self.orig_lb);
        self.ub.copy_from_slice(&self.orig_ub);
        // basis
        let mut need_refactor = !self.factored;
        if let Some(b) = basis
            && b.len() == self.nt
            && b.iter().filter(|&&s| s == St::Basic).count() == m
        {
            let same = (0..self.nt).all(|k| (b[k] == St::Basic) == (self.stat[k] == St::Basic));
            if !same {
                self.head = (0..self.nt).filter(|&k| b[k] == St::Basic).collect();
                self.pos_of.fill(NONE);
                for (p, &k) in self.head.iter().enumerate() {
                    self.pos_of[k] = p;
                }
                match self.seed_w.take() {
                    Some(sw) if sw.len() == self.nt => {
                        for (p, &k) in self.head.iter().enumerate() {
                            self.w[p] = sw[k];
                        }
                    }
                    _ => self.w.fill(1.0),
                }
                self.part.invalidate();
                need_refactor = true;
            }
            self.stat.copy_from_slice(b);
        }
        for k in 0..self.nt {
            if self.stat[k] != St::Basic {
                self.stat[k] = nonbasic_status(self.lb[k], self.ub[k], self.stat[k]);
            }
        }
        if need_refactor {
            self.refactor();
        } else {
            // Incremental warm-start update: when the basis is reused and only a
            // few nonbasic bounds changed, update x_B via a single sparse FTRAN on
            // delta(x_N) and skip compute_dual() when costs are unchanged.
            let full_refresh =
                had_shifts || self.diag.mismatch > 0 || self.diag.singular > 0 || self.recomputes.is_multiple_of(32);
            if full_refresh {
                self.compute_primal();
            } else {
                let limit = (m / 8).max(16);
                let mut changed: Vec<(usize, f64, f64)> = Vec::new();
                let mut too_many = false;
                for k in 0..self.nt {
                    if self.stat[k] == St::Basic {
                        continue;
                    }
                    let v = self.nonbasic_value(k);
                    let dv = v - self.x[k];
                    if dv != 0.0 {
                        if changed.len() >= limit {
                            too_many = true;
                            break;
                        }
                        changed.push((k, v, dv));
                    }
                }
                if too_many {
                    self.compute_primal();
                } else {
                    self.inf_ok = false;
                    if !changed.is_empty() {
                        let mut rhs = std::mem::replace(&mut self.aux, WorkVec::new(0));
                        rhs.clear();
                        for &(k, v, dv) in &changed {
                            self.x[k] = v;
                            self.for_col(k, |i, a| rhs.add(i, -a * dv));
                        }
                        self.factor.ftran(&mut rhs, false);
                        rhs.for_each(|p, dx| self.x[self.head[p]] += dx);
                        self.aux = rhs;
                    }
                }
            }
            if had_cost_change || self.recomputes.is_multiple_of(32) {
                self.compute_dual();
            }
            self.fresh = false;
            self.recomputes += 1;
        }
        let r = self.run_core(cutoff);
        self.restore_tolerance_shifts();
        r
    }

    fn run_core(&mut self, cutoff: f64) -> Result<LpStatus, Stop> {
        // Dual phase 1: boxed variables are flipped. For the others, either
        // impose temporary artificial bounds (cheap when the optimum lies
        // within them; Bixby 2002, Koberstein 2005 4.2) or solve the
        // auxiliary problem of minimizing the dual infeasibilities.
        let mut art: Vec<(usize, f64, f64)> = Vec::new();
        // A basis that is primal feasible and only dual infeasible, as after a change of
        // the objective alone, is where the primal simplex starts from: it keeps the
        // basis feasible and walks to the new optimum, where the dual simplex would
        // first have to buy dual feasibility with artificial bounds.
        if self.primal_first
            && cutoff.is_infinite()
            && !(0..self.nt).any(|k| self.primal_infeasible(k) != 0.0)
            && (0..self.nt).any(|k| self.dual_infeasible(k))
        {
            self.w.fill(1.0);
            match self.primal_loop() {
                Ok(End::Optimal) => return self.polish(cutoff),
                Ok(End::Unbounded) => return Ok(LpStatus::Unbounded),
                // it lost feasibility or stalled on the way: leave it to the dual simplex
                Ok(End::Infeasible | End::Cutoff) | Err(Stop::Numerical) => {}
                Err(e) => return Err(e),
            }
        }
        if !self.flip_to_dual_feasible() {
            if cutoff.is_infinite() {
                self.artificial_bounds(&mut art);
            } else if !self.dual_phase1()? {
                return self.infeasible_or_unbounded();
            }
        }

        if !cutoff.is_finite() {
            self.perturb_costs();
        }
        let mut rounds = 0;
        let end = loop {
            self.art_active = !art.is_empty();
            let end = self.dual_with_shifts(cutoff);
            self.art_active = false;
            let end = end?;
            if art.is_empty() {
                break end;
            }
            if end == End::Optimal && rounds < 3 {
                // enlarge artificial bounds that are still active
                let mut active = false;
                for t in 0..art.len() {
                    let (k, l, u) = art[t];
                    let grow = 100.0;
                    match self.stat[k] {
                        St::AtLower if self.lb[k] != l => {
                            self.lb[k] = if u.is_finite() { u - (u - self.lb[k]) * grow } else { self.lb[k] * grow };
                            active = true;
                        }
                        St::AtUpper if self.ub[k] != u => {
                            self.ub[k] = if l.is_finite() { l + (self.ub[k] - l) * grow } else { self.ub[k] * grow };
                            active = true;
                        }
                        _ => {}
                    }
                }
                if !active {
                    for (k, l, u) in art.drain(..) {
                        self.lb[k] = l;
                        self.ub[k] = u;
                    }
                    break end;
                }
                if self.prof_on {
                    eprintln!("artificial bounds active at it {}, enlarging", self.iterations);
                }
                rounds += 1;
                self.compute_primal();
                continue;
            }
            // Infeasible (possibly only because of the artificial bounds) or
            // still bounded by them: fall back to the auxiliary problem.
            if self.prof_on {
                eprintln!("artificial bounds: fallback at it {} ({end:?})", self.iterations);
            }
            for (k, l, u) in art.drain(..) {
                self.lb[k] = l;
                self.ub[k] = u;
                if self.stat[k] != St::Basic {
                    self.stat[k] = nonbasic_status(l, u, self.stat[k]);
                }
            }
            if self.perturbed {
                self.perturbed = false;
                self.cost.copy_from_slice(&self.base_cost);
            }
            self.compute_primal();
            self.compute_dual();
            if !self.flip_to_dual_feasible() && !self.dual_phase1()? {
                return self.infeasible_or_unbounded();
            }
            self.perturb_costs();
        };
        match end {
            End::Infeasible => return Ok(LpStatus::Infeasible),
            End::Cutoff => return Ok(LpStatus::Cutoff),
            End::Unbounded => unreachable!(),
            End::Optimal => {}
        }
        if self.perturbed {
            self.perturbed = false;
            self.cost.copy_from_slice(&self.base_cost);
            self.compute_dual();
        }
        self.polish(cutoff)
    }

    /// Polish an optimal basis: tighten the dual tolerance so that tiny reduced
    /// costs on wide-ranging variables do not leave a visible objective gap, and
    /// let the primal simplex remove what that uncovers.
    fn polish(&mut self, cutoff: f64) -> Result<LpStatus, Stop> {
        if cutoff.is_infinite() || self.force_polish {
            for t in self.dtol.iter_mut() {
                *t *= 0.01;
            }
        }
        if (0..self.nt).any(|k| self.dual_infeasible(k)) {
            self.w.fill(1.0);
            match self.primal_loop()? {
                End::Optimal => {}
                End::Infeasible => return Ok(LpStatus::Infeasible),
                End::Unbounded => return Ok(LpStatus::Unbounded),
                End::Cutoff => unreachable!(),
            }
        }
        Ok(LpStatus::Optimal)
    }

    /// Give every dual infeasible non-boxed non-basic variable an artificial
    /// bound on the side its reduced cost asks for and move it there.
    fn artificial_bounds(&mut self, art: &mut Vec<(usize, f64, f64)>) {
        let big = 1e6;
        for k in 0..self.nt {
            if !self.dual_infeasible(k) {
                continue;
            }
            let (l, u) = (self.lb[k], self.ub[k]);
            art.push((k, l, u));
            if self.d[k] < 0.0 {
                self.ub[k] = if l.is_finite() { l + big * (1.0 + l.abs()) } else { big };
                self.stat[k] = St::AtUpper;
            } else {
                self.lb[k] = if u.is_finite() { u - big * (1.0 + u.abs()) } else { -big };
                self.stat[k] = St::AtLower;
            }
        }
        if self.prof_on {
            eprintln!("artificial bounds on {} variables", art.len());
        }
        self.compute_primal();
    }

    /// Dual phase 1 on the auxiliary boxed problem. Returns false if the
    /// problem is dual infeasible.
    fn dual_phase1(&mut self) -> Result<bool, Stop> {
        if self.prof_on {
            let nd = (0..self.nt).filter(|&k| self.dual_infeasible(k)).count();
            let nfree = (0..self.nt).filter(|&k| self.stat[k] == St::Free).count();
            eprintln!("dual phase 1: {nd} dual infeasible, {nfree} free nonbasic");
        }
        for k in 0..self.nt {
            let (l, u) = (self.orig_lb[k], self.orig_ub[k]);
            let (pl, pu) = match (l.is_finite(), u.is_finite()) {
                (false, false) => (-1.0, 1.0),
                (true, false) => (0.0, 1.0),
                (false, true) => (-1.0, 0.0),
                (true, true) => (0.0, 0.0),
            };
            self.lb[k] = pl;
            self.ub[k] = pu;
            if self.stat[k] != St::Basic {
                self.stat[k] = if pl == pu {
                    St::Fixed
                } else if self.d[k] < 0.0 {
                    St::AtUpper
                } else {
                    St::AtLower
                };
            }
        }
        self.compute_primal();
        if self.prof_on {
            eprintln!("dual phase 1 start it {}", self.iterations);
        }
        // The auxiliary problem is primal feasible (x = 0), so this ends optimal.
        self.dual_loop(f64::INFINITY)?;
        // restore bounds (this also discards any bound shifts)
        self.shifts.clear();
        self.lb.copy_from_slice(&self.orig_lb);
        self.ub.copy_from_slice(&self.orig_ub);
        if self.perturbed {
            self.cost.copy_from_slice(&self.base_cost);
            self.perturbed = false;
            self.compute_dual();
        }
        for k in 0..self.nt {
            if self.stat[k] == St::Basic {
                continue;
            }
            let (l, u) = (self.lb[k], self.ub[k]);
            self.stat[k] = match (l.is_finite(), u.is_finite()) {
                (false, false) => St::Free,
                (true, false) => St::AtLower,
                (false, true) => St::AtUpper,
                (true, true) if l == u => St::Fixed,
                (true, true) if self.d[k] < 0.0 => St::AtUpper,
                (true, true) => St::AtLower,
            };
        }
        self.compute_primal();
        if self.prof_on {
            let nd = (0..self.nt).filter(|&k| self.dual_infeasible(k)).count();
            eprintln!("dual phase 1 end it {} dinf {nd} fresh {}", self.iterations, self.fresh);
        }
        Ok(!(0..self.nt).any(|k| self.dual_infeasible(k)))
    }

    /// No dual feasible basis was found. Find a primal feasible point with a
    /// zero objective, then run the primal simplex on the true costs: it ends
    /// with an optimum or a verified unbounded ray.
    fn infeasible_or_unbounded(&mut self) -> Result<LpStatus, Stop> {
        self.cost.fill(0.0);
        self.compute_dual();
        self.flip_to_dual_feasible();
        match self.dual_with_shifts(f64::INFINITY)? {
            End::Optimal => {}
            _ => return Ok(LpStatus::Infeasible),
        }
        self.perturbed = false;
        self.cost.copy_from_slice(&self.base_cost);
        self.compute_dual();
        self.w.fill(1.0);
        Ok(match self.primal_loop()? {
            End::Optimal => LpStatus::Optimal,
            End::Infeasible => LpStatus::Infeasible,
            End::Unbounded => LpStatus::Unbounded,
            End::Cutoff => unreachable!(),
        })
    }

    /// Restore dual feasibility: flip boxed variables to the other bound and
    /// shift the costs of the others so their reduced cost becomes zero (the
    /// shifts are removed at the end like a cost perturbation).
    fn repair_dual(&mut self) {
        let mut flipped = false;
        let (mut nsh, mut maxsh, mut nfl) = (0, 0.0f64, 0);
        for k in 0..self.nt {
            if !self.dual_infeasible(k) {
                continue;
            }
            if self.lb[k].is_finite() && self.ub[k].is_finite() {
                nfl += 1;
                self.stat[k] = if self.d[k] < 0.0 { St::AtUpper } else { St::AtLower };
                flipped = true;
            } else {
                nsh += 1;
                maxsh = maxsh.max(self.d[k].abs());
                self.cost[k] -= self.d[k];
                self.d[k] = 0.0;
                self.perturbed = true;
                self.diag.cost_shifts += 1;
            }
        }
        if self.prof_on && (nsh > 0 || nfl > 0) {
            eprintln!("repair_dual it {}: flips {nfl} shifts {nsh} max {maxsh:.2e}", self.iterations);
        }
        if flipped {
            self.compute_primal();
        }
    }

    /// Apply the bound flips of a ratio test that found no pivot.
    ///
    /// Every candidate of the row was a boxed variable and flipping all of them still
    /// left the row infeasible, so the ratio test stepped past them and found nothing to
    /// pivot on. If that were the whole story the program would be infeasible, and the
    /// certificate would say so. When it does not, the flips together bring the row to
    /// within rounding of its bound, which is the case of a program that is feasible
    /// only on a face (an equality that holds an objective at its optimum). The flips
    /// are then the step to take, even without a pivot to go with them.
    ///
    /// A flipped variable's reduced cost has the wrong sign for its new bound, since no
    /// dual step was taken: its cost is shifted to make it zero, like that of any other
    /// variable the dual simplex finds on the wrong side, and the primal simplex settles
    /// it once the shifts are removed.
    fn flip_without_pivot(&mut self) -> bool {
        if self.flips.is_empty() {
            return false;
        }
        for t in 0..self.flips.len() {
            let k = self.flips[t];
            self.stat[k] = if self.stat[k] == St::AtLower { St::AtUpper } else { St::AtLower };
            if self.d[k] != 0.0 {
                self.cost[k] -= self.d[k];
                self.d[k] = 0.0;
                self.perturbed = true;
                self.diag.cost_shifts += 1;
            }
        }
        self.flips.clear();
        self.diag.pivotless_flips += 1;
        // a step like any other to the iteration limit and the stall watch
        self.iterations += 1;
        self.compute_primal();
        true
    }

    /// Bring the basic variable of row `p`, which is outside its bound by `delta` and
    /// has no pivot, back within its tolerance by moving non-basic variables of the row
    /// outside their bounds, each by less than its own tolerance.
    ///
    /// A violation that the other variables' tolerances can take up between them is
    /// not an infeasibility: the point that results satisfies every bound to within the
    /// tolerance the caller asked for, which is all a solution is ever held to. Leaving
    /// it on one variable instead, a little over that variable's tolerance, is what the
    /// dual simplex cannot get past. Returns false, changing nothing, when the
    /// tolerances are not enough.
    fn absorb_in_tolerances(&mut self, p: usize, delta: f64) -> bool {
        let leaving = self.head[p];
        // end well inside the tolerance of the row's own variable
        let need = delta.abs() - TOLERANCE_SHARE * self.ptol[leaving];
        // the non-basic variables that help by moving outwards: (gain, variable, step)
        let mut moves: Vec<(f64, usize, f64)> = Vec::new();
        for &k in &self.row.idx {
            let a = self.row.val[k];
            if a == 0.0 {
                continue;
            }
            // x_p moves by -a dx
            let dir = delta.signum() * a.signum();
            let (outward, used) = match self.stat[k] {
                St::Fixed => (true, (self.lb[k] - self.orig_lb[k]).abs()),
                St::AtLower => (dir < 0.0, (self.lb[k] - self.orig_lb[k]).abs()),
                St::AtUpper => (dir > 0.0, (self.ub[k] - self.orig_ub[k]).abs()),
                St::Free | St::Basic => (false, 0.0),
            };
            let room = TOLERANCE_SHARE * self.ptol[k] - used;
            if outward && room > 0.0 {
                moves.push((a.abs() * room, k, dir * room));
            }
        }
        let within_reach: f64 = moves.iter().map(|&(gain, ..)| gain).sum();
        if self.prof_on {
            eprintln!("absorb it {}: violation {delta:.2e}, {within_reach:.2e} within reach", self.iterations);
        }
        if within_reach < need {
            return false;
        }
        // as few variables as will do
        moves.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut left = need;
        for (gain, k, step) in moves {
            if left <= 0.0 {
                break;
            }
            let dx = step * (self.absorb_boost * left / gain).min(1.0);
            left -= gain;
            // at least to the next number: against a large bound and a large entry of
            // the row, the step wanted can be less than the bound can express
            let moved = |bound: f64| match bound + dx {
                same if same == bound && dx > 0.0 => bound.next_up(),
                same if same == bound => bound.next_down(),
                other => other,
            };
            match self.stat[k] {
                St::AtUpper => self.ub[k] = moved(self.ub[k]),
                St::Fixed => {
                    self.lb[k] = moved(self.lb[k]);
                    self.ub[k] = self.lb[k];
                }
                _ => self.lb[k] = moved(self.lb[k]),
            }
            self.tolerance_shifts.push(k);
        }
        self.diag.absorbed += 1;
        self.iterations += 1;
        self.compute_primal();
        // A step as small as the violation can be lost in the rounding of the value it
        // is meant to move (a sum of terms far larger than either). The next one, for
        // what is left, is then taken longer; the tolerances still bound them all.
        if self.primal_infeasible(leaving).abs() > 0.5 * delta.abs() {
            self.absorb_boost *= 4.0;
            if self.prof_on {
                eprintln!("absorb it {}: still {:.2e} outside", self.iterations, self.primal_infeasible(leaving));
            }
        } else {
            self.absorb_boost = 1.0;
        }
        true
    }

    /// Put back the bounds [`Self::absorb_in_tolerances`] moved. The values stay where
    /// they are: within tolerance of the bounds, which is what makes them a solution.
    fn restore_tolerance_shifts(&mut self) {
        for k in std::mem::take(&mut self.tolerance_shifts) {
            self.lb[k] = self.orig_lb[k];
            self.ub[k] = self.orig_ub[k];
        }
    }

    fn shift_bound(&mut self, k: usize) {
        self.diag.shifts += 1;
        self.inf_ok = false;
        if !self.shifts.iter().any(|&(v, _, _)| v == k) {
            self.shifts.push((k, self.lb[k], self.ub[k]));
        }
        if self.x[k] < self.lb[k] {
            self.lb[k] = self.x[k];
        } else if self.x[k] > self.ub[k] {
            self.ub[k] = self.x[k];
        }
    }

    /// Remove all bound shifts. Returns true if any were active.
    fn remove_shifts(&mut self) -> bool {
        if self.shifts.is_empty() {
            return false;
        }
        for (k, l, u) in std::mem::take(&mut self.shifts) {
            self.lb[k] = l;
            self.ub[k] = u;
        }
        self.compute_primal();
        true
    }

    /// Dual simplex with bound shifting: after each run the shifts are
    /// removed and, if that leaves primal infeasibilities, the dual simplex
    /// continues (dual feasibility is unaffected by bound changes).
    fn dual_with_shifts(&mut self, cutoff: f64) -> Result<End, Stop> {
        let mut rounds = 0;
        loop {
            self.allow_shift = rounds < 3;
            let end = self.dual_loop(cutoff)?;
            let had = self.remove_shifts();
            if end != End::Optimal || !had {
                // Infeasibility and cutoff proofs on widened bounds remain
                // valid for the original bounds.
                return Ok(end);
            }
            rounds += 1;
        }
    }

    /// Certificate check for primal infeasibility using `y = rho`: every
    /// solution satisfies `sum_k g_k x_k = 0` with `g = y^T [I -A]`, so the
    /// problem is infeasible if that sum cannot be zero within the bounds.
    fn verify_infeasible(&self) -> bool {
        farkas_proves_infeasible(&self.data, &self.lb, &self.ub, &self.rho.val, self.params.tol_bnd, 0.0, None)
    }

    /// The same check against the bounds widened by every variable's tolerance: true
    /// when no point is feasible even to within the tolerances.
    fn verify_infeasible_within_tolerances(&self) -> bool {
        let (lb, ub, tol) = (&self.lb, &self.ub, self.params.tol_bnd);
        farkas_proves_infeasible(&self.data, lb, ub, &self.rho.val, tol, 0.0, Some(&self.ptol))
    }

    /// Certificate check for unboundedness along the ray where variable `q`
    /// moves in direction `dir` and the basic variables follow `-dir * col`:
    /// the ray must satisfy `[I -A] r = 0`, respect the bounds, and strictly
    /// decrease the true objective.
    fn verify_unbounded(&self, q: usize, dir: f64) -> bool {
        let mut r = vec![0.0; self.nt];
        r[q] = dir;
        self.col.for_each(|i, a| r[self.head[i]] = -dir * a);
        let rmax = r.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        if rmax == 0.0 || !rmax.is_finite() {
            return false;
        }
        let small = 1e-13 * rmax;
        for k in 0..self.nt {
            let blocked = (r[k] > 0.0 && self.ub[k].is_finite()) || (r[k] < 0.0 && self.lb[k].is_finite());
            if r[k].abs() <= small {
                r[k] = 0.0;
            } else if blocked {
                return false;
            }
        }
        // Homogeneous per-row residual of `[I -A] r = 0`: every touched row
        // must cancel relative to its own term magnitude `row_mag[i]`, so a
        // small uncancelled entry (e.g. `2e-15 * x_q`) is never masked by `rmax`.
        let mut res = vec![0.0; self.m];
        let mut row_mag = vec![0.0; self.m];
        for k in 0..self.nt {
            if r[k] != 0.0 {
                let rk = r[k];
                self.for_col(k, |i, a| {
                    let t = a * rk;
                    res[i] += t;
                    row_mag[i] += t.abs();
                });
            }
        }
        for i in 0..self.m {
            if res[i].abs() > 1e-11 * row_mag[i] {
                return false;
            }
        }
        let (mut cr, mut cmag) = (0.0, 0.0);
        for k in 0..self.nt {
            cr += self.base_cost[k] * r[k];
            cmag += (self.base_cost[k] * r[k]).abs();
        }
        cr < -1e-9 * (1.0 + cmag)
    }

    fn perturb_costs(&mut self) {
        self.diag.perturb += 1;
        if self.prof_on {
            eprintln!("perturb_costs it {} scale {:.1e} fresh {}", self.iterations, self.perturb_scale, self.fresh);
        }
        let mut seed = self.seed;
        let scale = self.perturb_scale;
        let mut changed = false;
        for k in 0..self.nt {
            match self.stat[k] {
                St::AtLower | St::AtUpper => {}
                _ => continue,
            }
            let rand = {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 11) as f64 / (1u64 << 53) as f64
            };
            let xi = scale * (1e-7 + 1e-7 * self.cost[k].abs()) * (1.0 + rand);
            match self.stat[k] {
                St::AtLower => self.cost[k] += xi,
                St::AtUpper => self.cost[k] -= xi,
                _ => unreachable!(),
            }
            changed = true;
        }
        self.seed = seed;
        if changed {
            self.perturbed = true;
            self.compute_dual();
        }
    }

    /// Prepare the engine for tableau queries on its starting basis
    /// (factorize and compute primal values) without running the simplex.
    pub fn init_tableau(&mut self) {
        self.refactor();
    }

    /// Dual row multipliers `rho = B^{-T} e_p` for basic variable `var` at
    /// basis position `p`. For any `rho`, `rho^T [I -A] x = 0` holds
    /// algebraically for all feasible `x`, enabling outward-rounded safe
    /// row aggregation (Cook, Dash, Fukasawa & Goycoolea 2009).
    pub fn tableau_multipliers(&mut self, var: usize) -> Option<(f64, &[f64])> {
        let p = self.pos_of[var];
        if p == NONE {
            return None;
        }
        self.rho.clear();
        self.rho.add(p, 1.0);
        self.factor.btran(&mut self.rho);
        Some((self.x[var], &self.rho.val))
    }

    /// Solve `B f = e_row` (FTRAN of unit row column `row < m`), returning `f`
    /// indexed by basis position `0..m`.
    pub fn ftran_unit_row(&mut self, row: usize) -> &[f64] {
        self.col.clear();
        self.col.add(row, 1.0);
        self.factor.ftran(&mut self.col, false);
        &self.col.val
    }

    /// Variable index (`0..m+n`) sitting at basis position `p` (`0..m`).
    pub fn basic_var_at(&self, p: usize) -> usize {
        self.head[p]
    }

    /// Internal minimization reduced cost `d_k` of variable `k` (`0..m+n`).
    pub fn reduced_cost_k(&self, k: usize) -> f64 {
        self.d[k]
    }

    /// Inner product `rho^T N_k` for column `k` of `[I -A]`.
    pub fn tableau_col_dot(&self, rho: &[f64], k: usize) -> f64 {
        self.dot_col(rho, k)
    }

    /// Hold to the caller's bound tolerance, measured in the unscaled model, every
    /// variable the last solve left outside a bound by more than that. A variable that
    /// scaling shrank keeps the scaled tolerance, which in its own units is looser by
    /// the shrinking: 1e-7 on a row scaled by 1e-6 is 0.1 of the row. Its tolerance is
    /// tightened to the unscaled one, never below what a double can resolve, until
    /// [`Self::release`] gives back the tolerances returned: empty when there was no
    /// such variable, and otherwise a re-solve brings them within it.
    pub fn hold_unscaled(&mut self) -> Vec<(usize, f64)> {
        let tol = self.params.tol_bnd;
        let mut held = Vec::new();
        for k in 0..self.nt {
            let to_unscaled = if k < self.m { 1.0 / self.data.row_scale[k] } else { self.data.col_scale[k - self.m] };
            let (l, u) = (self.orig_lb[k], self.orig_ub[k]);
            let out = infeasibility(self.x[k], l, u, 0.0);
            if out == 0.0 {
                continue;
            }
            let bound = if out < 0.0 { l } else { u };
            let allowed = tol * (1.0 + (bound * to_unscaled).abs());
            if out.abs() * to_unscaled > allowed {
                let t = (allowed / to_unscaled).max(1e-12 * (1.0 + bound.abs()));
                if t < self.ptol[k] {
                    held.push((k, self.ptol[k]));
                    self.ptol[k] = t;
                }
            }
        }
        held
    }

    /// Give back the tolerances [`Self::hold_unscaled`] tightened.
    pub fn release(&mut self, held: &[(usize, f64)]) {
        for &(k, t) in held {
            self.ptol[k] = t;
        }
    }

    /// Dual steepest-edge weights of the basic variables, by variable
    /// (1 for non-basic ones).
    pub fn weights_by_var(&self) -> Vec<f64> {
        let mut v = vec![1.0; self.nt];
        for (p, &k) in self.head.iter().enumerate() {
            v[k] = self.w[p];
        }
        v
    }

    /// Farkas dual ray `rho` from the last infeasible solve, if available.
    pub fn farkas_ray(&self) -> Option<&[f64]> {
        self.farkas.as_deref()
    }

    /// Initialize the current basis's DSE weights from a per-variable weight
    /// vector (from an earlier solve before appending rows).
    pub fn set_weights_from_vars(&mut self, sw: &[f64]) {
        if sw.len() == self.nt {
            for (p, &k) in self.head.iter().enumerate() {
                self.w[p] = sw[k];
            }
        }
    }

    pub fn status(&self, k: usize) -> St {
        self.stat[k]
    }

    pub fn value(&self, k: usize) -> f64 {
        self.x[k]
    }

    /// Diagnostic summary of the final primal/dual infeasibilities.
    pub fn quality(&self) -> String {
        let (mut np, mut mp, mut nd, mut md) = (0, 0.0f64, 0, 0.0f64);
        for k in 0..self.nt {
            let v = self.primal_infeasible(k);
            if v != 0.0 {
                np += 1;
                mp = mp.max(v.abs());
            }
            if self.dual_infeasible(k) {
                nd += 1;
                md = md.max(self.d[k].abs());
            }
        }
        let costs_differ = (0..self.nt).filter(|&k| self.cost[k] != self.base_cost[k]).count();
        format!(
            "primal infeas {np} (max {mp:.2e}), dual infeas {nd} (max {md:.2e}), shifted costs {costs_differ}, bound shifts {}",
            self.shifts.len()
        )
    }

    pub fn iterations(&self) -> u64 {
        self.iterations
    }

    /// Whether the current basis is unperturbed and dual-feasible for the
    /// engine's objective (so `c^T x` is a valid dual lower bound).
    pub fn is_dual_feasible(&self) -> bool {
        !self.perturbed && self.shifts.is_empty() && !(0..self.nt).any(|k| self.dual_infeasible(k))
    }

    /// Result of the last solve (iterations counted since its start).
    /// The current values of all variables, rows first.
    pub fn values(&self) -> &[f64] {
        &self.x
    }

    pub fn result(&self, status: LpStatus) -> LpResult {
        let mut x = self.x.clone();
        let mut d = self.d.clone();
        for v in x.iter_mut().chain(d.iter_mut()) {
            if v.abs() < 1e-12 {
                *v = 0.0;
            }
        }
        let obj = (0..self.nt).map(|k| self.base_cost[k] * x[k]).sum();
        LpResult { status, obj, x, d, stat: self.stat.clone(), iterations: self.iterations - self.iter_start }
    }

    pub fn into_result(self, status: LpStatus) -> LpResult {
        let mut x = self.x;
        let mut d = self.d;
        for v in x.iter_mut().chain(d.iter_mut()) {
            if v.abs() < 1e-12 {
                *v = 0.0;
            }
        }
        let obj = (0..self.nt).map(|k| self.base_cost[k] * x[k]).sum();
        LpResult { status, obj, x, d, stat: self.stat, iterations: self.iterations }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{LpData, LpParams, LuFactor};
    use crate::{Model, Sense};

    /// Run the dual ratio test on a hand-made pivot row: each entry is (row entry,
    /// reduced cost) of a nonbasic column at its lower bound with no upper bound, so none
    /// can be flipped. Returns the entering column and the columns stepped past.
    fn ratio_test(entries: &[(f64, f64)]) -> (Option<usize>, Vec<usize>, usize) {
        let mut m = Model::new(Sense::Minimize);
        let vars: Vec<_> = entries.iter().map(|_| m.add_var(0.0.., 1.0)).collect();
        m.add_constr(vars.iter().fold(crate::LinExpr::new(), |e, &v| e + v), 1.0..);
        let data = LpData::from_model_scaled(&m.prob);
        let params = LpParams::default();
        let mut e = Engine::new(&data, &params, LuFactor::new(), None, None);
        let rows = data.m;
        e.row.clear();
        for (j, &(a, d)) in entries.iter().enumerate() {
            e.stat[rows + j] = St::AtLower;
            e.d[rows + j] = d;
            e.row.add(rows + j, a);
        }
        let (q, small_cands) = e.chuzc(1.0, 1.0, params.tol_bnd);
        let passed: Vec<usize> = e.passed.iter().map(|p| p.2 - rows).collect();

        // after the dual update the columns stepped past have the wrong sign, and the
        // shift puts each back at zero by moving its cost
        if q != NONE {
            let theta = e.d[q] / e.row.val[q];
            for (j, &(a, _)) in entries.iter().enumerate() {
                e.d[rows + j] -= theta * a;
            }
            let before: Vec<f64> = e.cost.clone();
            let wrong: Vec<f64> = passed.iter().map(|&j| e.d[rows + j]).collect();
            e.shift_passed_costs();
            for (&j, &w) in passed.iter().zip(&wrong) {
                assert!(w < 0.0, "column {j} was left dual infeasible by the longer step");
                assert_eq!(e.d[rows + j], 0.0);
                assert_eq!(e.cost[rows + j], before[rows + j] - w);
            }
            assert!(e.d[rows..].iter().all(|&d| d >= -params.tol_dj), "dual feasible within tolerance after the shifts");
            assert!(passed.is_empty() || e.perturbed);
        }
        ((q != NONE).then(|| q - rows), passed, small_cands)
    }

    #[test]
    fn ratio_test_steps_past_entries_under_the_pivot_tolerance() {
        let tol_piv = LpParams::default().tol_piv;
        // Issue #79: the first breakpoint belongs to an entry too small to pivot on, and a
        // usable pivot sits further along, beyond the Harris bound of the first. The row
        // used to be given up on.
        let tiny = 0.1 * tol_piv;
        let (q, passed, small_cands) = ratio_test(&[(tiny, 0.0), (1.0, 100.0)]);
        assert_eq!((q, passed, small_cands), (Some(1), vec![0], 0));

        // The pivot tolerance is relative to the largest entry of the row, so an entry
        // above the absolute tolerance can be too small as well. It is large enough to
        // prune the candidates beyond it, which must not lose the usable pivot.
        let (q, passed, small_cands) = ratio_test(&[(10.0 * tol_piv, 0.0), (1e4, 1e4)]);
        assert_eq!((q, passed, small_cands), (Some(1), vec![0], 0));

        // a usable pivot so far along that the shift would be large: given up on, as before
        let (q, passed, small_cands) = ratio_test(&[(tiny, 0.0), (1.0, 1e6)]);
        assert_eq!((q, passed, small_cands), (None, vec![], 1));

        // nothing usable anywhere: reported as before, with nothing left to shift
        let (q, passed, small_cands) = ratio_test(&[(tiny, 0.0), (2.0 * tiny, 1.0)]);
        assert_eq!((q, passed, small_cands), (None, vec![], 1));

        // an ordinary row is untouched
        let (q, passed, small_cands) = ratio_test(&[(1.0, 2.0), (1.0, 1.0)]);
        assert_eq!((q, passed, small_cands), (Some(1), vec![], 0));
    }
}
