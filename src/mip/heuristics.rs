//! Primal heuristics: rounding, diving, feasibility pump, LNS/RINS/DINS/RENS, and Feasibility Jump.

use std::sync::atomic::{AtomicU64, Ordering as AO};
use std::time::Duration;

use crate::time::Instant;

use super::Worker;
use super::fj;
use super::pool::DiveMode;
use crate::lp::{Engine, LpStatus, LuFactor};
use crate::problem::Problem;
use crate::solution::{BasisStatus as St, Error, Internal, Options};

/// The primal heuristics, for the `verbose` log and its summary.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Heur {
    SimpleRounding,
    ZiRound,
    DiveFractional,
    DiveCoefLock,
    DivePseudocost,
    Rens,
    FeasPump,
    Rins,
    Dins,
    LocalBranching,
    FeasJump,
}

pub(super) const HEUR_COUNT: usize = 11;

impl Heur {
    pub(super) const ALL: [Heur; HEUR_COUNT] = [
        Heur::SimpleRounding,
        Heur::ZiRound,
        Heur::DiveFractional,
        Heur::DiveCoefLock,
        Heur::DivePseudocost,
        Heur::Rens,
        Heur::FeasPump,
        Heur::Rins,
        Heur::Dins,
        Heur::LocalBranching,
        Heur::FeasJump,
    ];

    pub(super) fn name(self) -> &'static str {
        match self {
            Heur::SimpleRounding => "simple rounding",
            Heur::ZiRound => "ZI round",
            Heur::DiveFractional => "fractional dive",
            Heur::DiveCoefLock => "coef-lock dive",
            Heur::DivePseudocost => "pseudocost dive",
            Heur::Rens => "RENS",
            Heur::FeasPump => "feasibility pump",
            Heur::Rins => "RINS",
            Heur::Dins => "DINS",
            Heur::LocalBranching => "local branching",
            Heur::FeasJump => "feasibility jump",
        }
    }

    /// Cheap heuristics that run at (nearly) every node are logged only
    /// when they find something; the rest on every call.
    fn every_call(self) -> bool {
        !matches!(self, Heur::SimpleRounding | Heur::ZiRound)
    }

    pub(super) fn dive(mode: DiveMode) -> Heur {
        match mode {
            DiveMode::Fractional => Heur::DiveFractional,
            DiveMode::CoefficientLock => Heur::DiveCoefLock,
            DiveMode::Pseudocost => Heur::DivePseudocost,
        }
    }
}

/// Per-heuristic totals over all workers: calls, calls that improved the
/// incumbent, and nanoseconds spent. Only kept with `verbose`.
#[derive(Default)]
pub(super) struct HeurStats {
    calls: [AtomicU64; HEUR_COUNT],
    hits: [AtomicU64; HEUR_COUNT],
    nanos: [AtomicU64; HEUR_COUNT],
}

impl HeurStats {
    /// One line with the heuristics that ran, e.g.
    /// `heuristics: RENS 1/1 0.30s, fractional dive 0/3 0.02s` (improving/calls time).
    pub(super) fn summary(&self) -> String {
        let parts: Vec<String> = Heur::ALL
            .iter()
            .filter_map(|&h| {
                let k = h as usize;
                let calls = self.calls[k].load(AO::Relaxed);
                (calls > 0).then(|| {
                    format!(
                        "{} {}/{} {:.2}s",
                        h.name(),
                        self.hits[k].load(AO::Relaxed),
                        calls,
                        self.nanos[k].load(AO::Relaxed) as f64 * 1e-9
                    )
                })
            })
            .collect();
        if parts.is_empty() {
            "heuristics: none ran".into()
        } else {
            format!("heuristics (improving/calls time): {}", parts.join(", "))
        }
    }
}

impl<'a> Worker<'a> {
    /// Run heuristic `h` (the closure); with `verbose`, time it, count it, and
    /// log one line saying whether it improved the incumbent. Without
    /// `verbose` this is a plain call.
    pub(super) fn heur<T>(&mut self, h: Heur, f: impl FnOnce(&mut Self) -> T) -> T {
        self.heur_logged(h, h.every_call(), f)
    }

    /// As `heur`, logging a call that finds nothing only if `log_misses`
    /// (periodic dives would otherwise outnumber the progress lines).
    pub(super) fn heur_logged<T>(&mut self, h: Heur, log_misses: bool, f: impl FnOnce(&mut Self) -> T) -> T {
        if !self.opts.verbose {
            return f(self);
        }
        let (found0, had) = (self.found, self.has_incumbent());
        let t0 = Instant::now();
        let r = f(self);
        let dt = t0.elapsed();
        let found = self.found - found0;
        let k = h as usize;
        self.sh.heur.calls[k].fetch_add(1, AO::Relaxed);
        self.sh.heur.nanos[k].fetch_add(dt.as_nanos() as u64, AO::Relaxed);
        if found > 0 {
            self.sh.heur.hits[k].fetch_add(1, AO::Relaxed);
        }
        if found > 0 || log_misses {
            let what = if found == 0 {
                if self.has_incumbent() { "no improvement".to_string() } else { "no solution".to_string() }
            } else {
                format!("{} {:+.10e}", if had { "improved incumbent to" } else { "found incumbent" }, self.to_user(self.z_inc()))
            };
            eprintln!(
                "heuristic {} (worker {}, node {}): {:.3}s, {} ({:.2}s)",
                h.name(),
                self.id,
                self.local_nodes,
                dt.as_secs_f64(),
                what,
                self.start.elapsed().as_secs_f64()
            );
        }
        r
    }

    /// Keep rounding cheap. If the candidate itself cannot improve the
    /// incumbent, skip the speculative LP repair. This is only a heuristic
    /// filter, never a bound on a node or on the cost after repair.
    fn try_rounding(&mut self, x: &[f64]) {
        if self.opts.internal.master.lazy_callback().is_none()
            && self.opts.pool_limit <= 1
            && self.internal_obj(x) >= self.z_inc()
        {
            return;
        }
        self.try_incumbent(x);
    }

    /// Simple rounding: round each fractional integer in the direction in
    /// which it cannot violate any row (if such a direction exists).
    pub(super) fn simple_rounding(&mut self, x: &[f64], frac: &[usize]) {
        let mut moves: Vec<(usize, f64)> = Vec::with_capacity(frac.len());
        for &j in frac {
            let v = match (self.down_locks[j] > 0, self.up_locks[j] > 0) {
                (false, _) => x[j].floor(),
                (true, false) => x[j].ceil(),
                (true, true) => return,
            };
            moves.push((j, v));
        }
        let mut y = x.to_vec();
        for (j, v) in moves {
            y[j] = v;
        }
        self.try_rounding(&y);
    }

    /// ZI-Round (Wallace 2010): LP-free O(nnz) shifting heuristic that moves
    /// each fractional integer variable as far toward an integer as row slacks
    /// allow, reducing fractionality without ever violating a constraint.
    pub(super) fn zi_round(&mut self, x: &[f64], frac: &[usize], lb: &[f64], ub: &[f64]) {
        if frac.is_empty() || self.n > 20_000 {
            return;
        }
        let d = self.data;
        let m = self.m;
        let mut y = x.to_vec();
        let mut act = vec![0.0f64; m];
        for j in 0..self.n {
            let v = y[j];
            if v != 0.0 {
                for p in d.col_start[j]..d.col_start[j + 1] {
                    act[d.row_idx[p]] += d.vals[p] * v;
                }
            }
        }
        let tol = self.opts.int_tol;
        for _sweep in 0..3 {
            let mut moved = false;
            let mut remaining = 0usize;
            for &j in frac {
                let v = y[j];
                let fl = v.floor();
                let ce = v.ceil();
                let f = v - fl;
                if f <= tol || 1.0 - f <= tol {
                    continue;
                }
                remaining += 1;
                let mut max_up = (ub[j] - v).max(0.0);
                let mut max_dn = (v - lb[j]).max(0.0);
                for p in d.col_start[j]..d.col_start[j + 1] {
                    let i = d.row_idx[p];
                    let a = d.vals[p];
                    if a > 0.0 {
                        if d.ub[i].is_finite() {
                            max_up = max_up.min(((d.ub[i] - act[i]) / a).max(0.0));
                        }
                        if d.lb[i].is_finite() {
                            max_dn = max_dn.min(((act[i] - d.lb[i]) / a).max(0.0));
                        }
                    } else if a < 0.0 {
                        let ma = -a;
                        if d.lb[i].is_finite() {
                            max_up = max_up.min(((act[i] - d.lb[i]) / ma).max(0.0));
                        }
                        if d.ub[i].is_finite() {
                            max_dn = max_dn.min(((d.ub[i] - act[i]) / ma).max(0.0));
                        }
                    }
                    if max_up <= tol && max_dn <= tol {
                        break;
                    }
                }
                let step_up = max_up.min(ce - v);
                let step_dn = max_dn.min(v - fl);
                let frac_after = |nv: f64| {
                    let g = nv - nv.floor();
                    g.min(1.0 - g)
                };
                let cur_f = f.min(1.0 - f);
                let f_up = if step_up > tol { frac_after(v + step_up) } else { cur_f };
                let f_dn = if step_dn > tol { frac_after(v - step_dn) } else { cur_f };
                let cj = d.c[m + j];
                let delta = if f_up < cur_f - 1e-9 && f_dn < cur_f - 1e-9 {
                    if (f_up - f_dn).abs() <= 1e-9 {
                        if cj < 0.0 { step_up } else { -step_dn }
                    } else if f_up < f_dn {
                        step_up
                    } else {
                        -step_dn
                    }
                } else if f_up < cur_f - 1e-9 {
                    step_up
                } else if f_dn < cur_f - 1e-9 {
                    -step_dn
                } else {
                    0.0
                };
                if delta != 0.0 {
                    y[j] += delta;
                    for p in d.col_start[j]..d.col_start[j + 1] {
                        act[d.row_idx[p]] += d.vals[p] * delta;
                    }
                    moved = true;
                    if frac_after(y[j]) <= tol {
                        remaining -= 1;
                    }
                }
            }
            if remaining == 0 {
                self.try_rounding(&y);
                return;
            }
            if !moved {
                break;
            }
        }
    }

    /// Diving heuristic with variable-selection modes, batch fixing on large
    /// fractional sets, and single-step backtracking.
    pub(super) fn dive(&mut self, lb: &[f64], ub: &[f64], basis: &[St], x: &[f64], mode: DiveMode) -> Result<(), Error> {
        let budget = 5000 + self.sh.iterations.load(AO::Relaxed) / 10;
        if self.dive_iterations > budget {
            return Ok(());
        }
        let dive_start = Instant::now();
        let dive_limit = self.opts.time_limit.map_or(1.5, |t| (0.10 * t.as_secs_f64()).clamp(0.15, 1.5));
        let (mut lb, mut ub) = (lb.to_vec(), ub.to_vec());
        let mut basis = basis.to_vec();
        let mut x = x.to_vec();
        let mut backtracks = 0u32;
        const MAX_BACKTRACKS: u32 = 5;
        let max_steps = self.int_cols.len().min(200);
        for _ in 0..max_steps {
            if self.timed_out() || dive_start.elapsed().as_secs_f64() > dive_limit {
                return Ok(());
            }
            let frac = self.fractional(&x);
            if frac.is_empty() {
                self.try_incumbent(&x);
                return Ok(());
            }
            // Score each fractional variable and choose its preferred rounding direction.
            let mut scored: Vec<(usize, bool, f64)> = Vec::with_capacity(frac.len());
            match mode {
                DiveMode::Fractional => {
                    for &j in &frac {
                        let f = x[j] - x[j].floor();
                        let up = f >= 0.5;
                        let dist = if up { 1.0 - f } else { f };
                        scored.push((j, up, dist));
                    }
                }
                DiveMode::CoefficientLock => {
                    for &j in &frac {
                        let f = x[j] - x[j].floor();
                        let dl = self.down_locks[j];
                        let ul = self.up_locks[j];
                        let (up, locks) = if ul < dl {
                            (true, ul)
                        } else if dl < ul {
                            (false, dl)
                        } else {
                            (f >= 0.5, dl)
                        };
                        let dist = if up { 1.0 - f } else { f };
                        scored.push((j, up, locks as f64 + dist));
                    }
                }
                DiveMode::Pseudocost => {
                    let pc = self.sh.pc.lock().unwrap();
                    for &j in &frac {
                        let f = x[j] - x[j].floor();
                        let gd = pc.value(j, false) * f;
                        let gu = pc.value(j, true) * (1.0 - f);
                        let (up, score) = if gu < gd { (true, gu) } else { (false, gd) };
                        scored.push((j, up, score));
                    }
                }
            }
            scored.sort_by(|a, b| a.2.total_cmp(&b.2));

            // On large fractional sets, fix a small batch at once to reduce LP solves.
            let batch_size = if frac.len() >= 40 && backtracks == 0 { (frac.len() / 20).clamp(1, 16) } else { 1 };
            let (mut nlb, mut nub) = (lb.clone(), ub.clone());
            let mut applied = 0usize;
            let mut first_choice = None;
            for &(j, up, _) in scored.iter().take(batch_size) {
                if self.timed_out() {
                    return Ok(());
                }
                let (fl, ce) = (x[j].floor(), x[j].ceil());
                if up {
                    if ce > nub[j] {
                        continue;
                    }
                    nlb[j] = nlb[j].max(ce);
                } else {
                    if fl < nlb[j] {
                        continue;
                    }
                    nub[j] = nub[j].min(fl);
                }
                if first_choice.is_none() {
                    first_choice = Some((j, up, fl, ce));
                }
                applied += 1;
                if !self.propagate(&mut nlb, &mut nub) {
                    applied = 0;
                    break;
                }
            }
            let mut lp_res = if applied > 0 {
                let r = self.lp(&nlb, &nub, Some(&basis), Some(1000))?;
                self.dive_iterations += r.iterations;
                if r.status == LpStatus::Optimal { Some(r) } else { None }
            } else {
                None
            };

            if lp_res.is_none() {
                // Single-step backtrack: flip the first variable's direction.
                if backtracks >= MAX_BACKTRACKS {
                    return Ok(());
                }
                let Some((j, up, fl, ce)) = first_choice else {
                    return Ok(());
                };
                backtracks += 1;
                nlb.copy_from_slice(&lb);
                nub.copy_from_slice(&ub);
                if up {
                    nub[j] = nub[j].min(fl);
                } else {
                    nlb[j] = nlb[j].max(ce);
                }
                if nlb[j] > nub[j] || !self.propagate(&mut nlb, &mut nub) {
                    return Ok(());
                }
                let r = self.lp(&nlb, &nub, Some(&basis), Some(1000))?;
                self.dive_iterations += r.iterations;
                if r.status != LpStatus::Optimal {
                    return Ok(());
                }
                lp_res = Some(r);
            }

            let r = lp_res.unwrap();
            lb = nlb;
            ub = nub;
            x = r.x[self.cur.m..].to_vec();
            basis = r.stat;
        }
        Ok(())
    }

    /// Constraint-propagated rounding for Feasibility Pump 2.0: round integer
    /// variables one at a time (least fractional first) and propagate bounds
    /// after each fixing so the rounded target respects implied bounds.
    /// Returns `true` if propagation succeeded without domain wipeout.
    pub(super) fn propagated_round(&mut self, x: &[f64], lb: &[f64], ub: &[f64], target: &mut [f64], deadline: Instant) -> bool {
        let mut rlb = lb.to_vec();
        let mut rub = ub.to_vec();
        let mut order: Vec<(usize, f64)> = self
            .int_cols
            .iter()
            .filter_map(|&j| {
                let v = x[j].clamp(rlb[j], rub[j]);
                let f = (v - v.round()).abs();
                if f > self.opts.int_tol {
                    Some((j, f))
                } else {
                    let r = v.round().clamp(rlb[j], rub[j]);
                    target[j] = r;
                    rlb[j] = r;
                    rub[j] = r;
                    None
                }
            })
            .collect();
        order.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut prop_ok = self.propagate(&mut rlb, &mut rub);
        let mut save_lb = Vec::new();
        let mut save_ub = Vec::new();
        let mut backtracks = 0u32;
        const MAX_ROUND_BACKTRACKS: u32 = 8;
        for (step, &(j, _)) in order.iter().enumerate() {
            if !prop_ok || rlb[j] > rub[j] {
                prop_ok = false;
                target[j] = x[j].round().clamp(lb[j], ub[j]);
                continue;
            }
            let r = x[j].round().clamp(rlb[j], rub[j]);
            let can_bt = step < 500 && rlb[j] < rub[j] && backtracks < MAX_ROUND_BACKTRACKS;
            if can_bt {
                save_lb.clear();
                save_lb.extend_from_slice(&rlb);
                save_ub.clear();
                save_ub.extend_from_slice(&rub);
            }
            target[j] = r;
            rlb[j] = r;
            rub[j] = r;
            if step < 500 {
                if step.is_multiple_of(32) && (self.timed_out() || Instant::now() >= deadline) {
                    prop_ok = false;
                } else if !self.propagate(&mut rlb, &mut rub) {
                    if can_bt {
                        // Single-step backtrack: try the opposite integer direction before giving up.
                        backtracks += 1;
                        rlb.copy_from_slice(&save_lb);
                        rub.copy_from_slice(&save_ub);
                        let alt = if r > x[j] { (r - 1.0).max(rlb[j]) } else { (r + 1.0).min(rub[j]) };
                        if alt != r {
                            target[j] = alt;
                            rlb[j] = alt;
                            rub[j] = alt;
                            if !self.propagate(&mut rlb, &mut rub) {
                                prop_ok = false;
                            }
                        } else {
                            prop_ok = false;
                        }
                    } else {
                        prop_ok = false;
                    }
                }
            }
        }
        prop_ok
    }

    /// Objective Feasibility Pump 2.0 (Achterberg & Berthold 2007; Fischetti &
    /// Salvagnin 2009): alternates propagated rounding with solving an LP that
    /// minimizes a decaying blend of the original objective and the L1 distance
    /// to the rounded point, with hash-based cycle detection and perturbation.
    pub(super) fn feasibility_pump(
        &mut self,
        lb: &[f64],
        ub: &[f64],
        basis: &[St],
        x: &[f64],
        max_secs: f64,
        max_iters: usize,
    ) -> Result<(), Error> {
        let m = self.cur.m;
        let fp_start = Instant::now();
        let mut fp_limit = max_secs;
        if let Some(d) = self.params.deadline {
            fp_limit = fp_limit.min(0.2 * d.saturating_duration_since(Instant::now()).as_secs_f64());
        }
        if fp_limit < 0.05 {
            return Ok(());
        }
        let mut fp_eng = Engine::new_for_mip(self.cur.clone(), self.params, LuFactor::new(), None);
        let mut fp_c = vec![0.0f64; self.n];
        let orig_c: Vec<f64> = self.cur.c[m..].to_vec();
        let c_norm = crate::simd::norm_sq(&orig_c).sqrt();
        let mut x = x.to_vec();
        let mut target: Vec<f64> = x.iter().map(|v| v.round()).collect();
        let mut seen: std::collections::HashSet<u64> = std::collections::HashSet::new();
        let mut seed: u64 = 0x9E3779B97F4A7C15;
        let mut alpha = if c_norm > 0.0 { 0.5 } else { 0.0 };
        let fp_deadline = fp_start + Duration::from_secs_f64(fp_limit);
        // Track the least-fractional LP iterate for Stage 3 FP (sub-MIP polish).
        let mut best_x: Option<Vec<f64>> = None;
        let mut best_nfrac = usize::MAX;
        let has_cont = self.int_cols.len() < self.n;
        let mut lp_completions = 0u32;
        for it in 0..max_iters {
            if self.timed_out() || Instant::now() >= fp_deadline {
                break;
            }
            let prop_ok = self.propagated_round(&x, lb, ub, &mut target, fp_deadline);
            // the rounded point itself may already be feasible
            let mut cand = x.clone();
            for &j in &self.int_cols {
                cand[j] = target[j];
            }
            if self.try_incumbent(&cand) {
                return Ok(());
            }
            // Hash the rounded target for cycle detection (including multi-step cycles).
            let mut h = 0xcbf29ce484222325u64;
            for &j in &self.int_cols {
                h ^= (target[j] as i64) as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            let is_new = seen.insert(h);
            // On mixed-integer models, when propagation succeeded on a new
            // integral target, solve a quick LP with integers fixed to `target`
            // to check for a feasible continuous completion.
            if is_new && prop_ok && has_cont && lp_completions < 5 && Instant::now() < fp_deadline {
                lp_completions += 1;
                let (mut flb, mut fub) = (lb.to_vec(), ub.to_vec());
                for &j in &self.int_cols {
                    flb[j] = target[j];
                    fub[j] = target[j];
                }
                let start_b = (it == 0).then_some(basis);
                if let Ok(LpStatus::Optimal) = fp_eng.resolve(&flb, &fub, start_b, f64::INFINITY, 500) {
                    let r = fp_eng.result(LpStatus::Optimal);
                    self.sh.iterations.fetch_add(r.iterations, AO::Relaxed);
                    if self.try_incumbent(&r.x[m..]) {
                        return Ok(());
                    }
                }
            }
            if !is_new {
                // Cycle detected: flip the variables farthest from their target.
                let mut far: Vec<(usize, f64)> = self.int_cols.iter().map(|&j| (j, (x[j] - target[j]).abs())).collect();
                far.sort_by(|a, b| b.1.total_cmp(&a.1));
                let flips = (10 + (it % 4) * 5).min(far.len());
                for &(j, d) in far.iter().take(flips) {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    if d > 0.0 || seed.is_multiple_of(3) {
                        target[j] = if target[j] > x[j] { target[j] - 1.0 } else { target[j] + 1.0 };
                        target[j] = target[j].clamp(lb[j], ub[j]);
                    }
                }
            }
            fp_c.fill(0.0);
            let mut d_sq = 0.0f64;
            let mut any = false;
            for &j in &self.int_cols {
                if target[j] <= lb[j] {
                    fp_c[j] = 1.0;
                    d_sq += 1.0;
                    any = true;
                } else if target[j] >= ub[j] {
                    fp_c[j] = -1.0;
                    d_sq += 1.0;
                    any = true;
                } else {
                    // Subgradient of |x_j - target[j]| for interior general integers.
                    let diff = x[j] - target[j];
                    if diff > self.opts.int_tol {
                        fp_c[j] = 1.0;
                        d_sq += 1.0;
                        any = true;
                    } else if diff < -self.opts.int_tol {
                        fp_c[j] = -1.0;
                        d_sq += 1.0;
                        any = true;
                    }
                }
            }
            if !any {
                break;
            }
            if alpha > 1e-3 && c_norm > 0.0 {
                let d_norm = d_sq.sqrt();
                let wc = alpha / c_norm;
                let wd = (1.0 - alpha) / d_norm;
                for j in 0..self.n {
                    fp_c[j] = wd * fp_c[j] + wc * orig_c[j];
                }
            }
            alpha *= 0.85;
            let start_basis = (it == 0).then_some(basis);
            let it_lim = if it == 0 { 4000 } else { 2000 };
            let status = match fp_eng.resolve_with_costs(lb, ub, &fp_c, start_basis, f64::MAX, it_lim) {
                Ok(s) => s,
                Err(_) => break,
            };
            let r = fp_eng.result(status);
            self.sh.iterations.fetch_add(r.iterations, AO::Relaxed);
            if r.status != LpStatus::Optimal {
                break;
            }
            let new_x = r.x[m..].to_vec();
            let nfrac = self.fractional(&new_x).len();
            if nfrac == 0 {
                self.try_incumbent(&new_x);
                return Ok(());
            }
            if nfrac < best_nfrac {
                best_nfrac = nfrac;
                best_x = Some(new_x.clone());
            }
            x = new_x;
        }
        // Stage 3 FP (Fischetti & Salvagnin 2009): if FP reached a nearly
        // integral LP iterate, fix its integral columns and solve a small sub-MIP
        // over the remaining fractional variables to break the cycle.
        if let Some(bx) = best_x
            && !self.has_incumbent()
            && self.opts.internal.heuristic_depth == 0
            && best_nfrac > 0
            && best_nfrac <= self.int_cols.len() / 2
        {
            let _ = self.fix_and_sub_mip(0.5, false, 300, 0.02, |j| {
                let v = bx[j];
                if (v - v.round()).abs() < 1e-6 {
                    Some((v.round(), v.round()))
                } else {
                    Some((v.floor().max(lb[j]), v.ceil().min(ub[j])))
                }
            });
        }
        Ok(())
    }

    /// Solve a sub-MIP (a restricted copy of the model) with node and time
    /// limits; an improving solution becomes the incumbent.
    pub(super) fn sub_mip(&mut self, sub: Problem, node_limit: u64, min_budget: f64) -> Result<bool, Error> {
        let elapsed = self.start.elapsed().as_secs_f64();
        // proportional to the effort so far: tiny problems must not spend
        // most of their time in sub-MIPs
        let mut budget = (0.25 * elapsed).clamp(min_budget, 5.0);
        if let Some(d) = self.params.deadline {
            budget = budget.min(0.5 * d.saturating_duration_since(Instant::now()).as_secs_f64());
        }
        if budget < 0.05 {
            return Ok(false);
        }
        // objective cutoff: only improving solutions are of interest
        let z = self.z_inc();
        let mut objective_cutoff = self.opts.objective_cutoff;
        if z.is_finite() {
            let user = self.to_user(z - self.prune_tol());
            objective_cutoff = Some(match (objective_cutoff, self.model.sense) {
                (Some(uc), crate::Sense::Minimize) => user.min(uc),
                (Some(uc), crate::Sense::Maximize) => user.max(uc),
                (None, _) => user,
            });
        }
        let opts = Options {
            node_limit: Some(node_limit),
            time_limit: Some(std::time::Duration::from_secs_f64(budget)),
            iteration_limit: None,
            objective_cutoff,
            cuts: false,
            threads: 1,
            internal: Internal {
                heuristic_depth: self.opts.internal.heuristic_depth + 1,
                lp_threads: None,
                ..self.opts.internal.clone()
            },
            verbose: false,
            progress: None,
            warm_start: None,
            ..self.opts.clone()
        };
        let out = (self.solve_sub)(&sub, &opts)?;
        let Some(sol) = out.solution() else { return Ok(false) };
        let x: Vec<f64> = (0..self.n).map(|j| sol.values()[j] / self.data.col_scale[j]).collect();
        Ok(self.try_incumbent(&x))
    }

    /// Adaptive stall factor in `[0.0, 1.0]` measuring how long tree search has
    /// progressed since the last incumbent improvement.
    fn lns_stall_factor(&self) -> f64 {
        let cur = self.sh.nodes.load(AO::Relaxed);
        let last = self.sh.last_inc_nodes.load(AO::Relaxed);
        let stall = cur.saturating_sub(last) as f64;
        (stall / 2000.0).clamp(0.0, 1.0)
    }

    /// Build a restricted sub-MIP by applying per-integer bound overrides
    /// (`Some((l, u))` to restrict; counted as fixed when `l == u`) and solve
    /// it if at least `min_frac` of integer variables are fixed.
    pub(super) fn fix_and_sub_mip(
        &mut self,
        min_frac: f64,
        require_unfixed: bool,
        node_limit: u64,
        min_budget: f64,
        mut bound_for: impl FnMut(usize) -> Option<(f64, f64)>,
    ) -> Result<bool, Error> {
        if self.opts.internal.heuristic_depth > 0 {
            return Ok(false);
        }
        let mut sub = self.searched_model();
        let mut fixed = 0usize;
        for &j in &self.int_cols {
            if let Some((l, u)) = bound_for(j) {
                sub.set_bounds(crate::Var(j), (l, u));
                if l == u {
                    fixed += 1;
                }
            }
        }
        if (require_unfixed && fixed == self.int_cols.len()) || (fixed as f64) < min_frac * self.int_cols.len() as f64 {
            return Ok(false);
        }
        self.sub_mip(sub, node_limit, min_budget)
    }

    /// RINS: fix integer variables where the LP solution and incumbent agree,
    /// widening the neighbourhood and node budget as search stalls.
    pub(super) fn rins(&mut self, x_lp: &[f64]) -> Result<bool, Error> {
        let Some(inc) = self.sh.incumbent.lock().unwrap().clone() else { return Ok(false) };
        let s = self.lns_stall_factor();
        let min_frac = 0.35 - 0.20 * s;
        let nodes = (400.0 + 600.0 * s) as u64;
        let budget = 0.02 + 0.02 * s;
        self.fix_and_sub_mip(min_frac, true, nodes, budget, |j| ((x_lp[j] - inc[j]).abs() < 1e-6).then_some((inc[j], inc[j])))
    }

    /// DINS (Ghosh 2007): fix integer variables where root LP, node LP, and incumbent agree.
    pub(super) fn dins(&mut self, x_lp: &[f64]) -> Result<bool, Error> {
        let Some(inc) = self.sh.incumbent.lock().unwrap().clone() else { return Ok(false) };
        let Some(x_root) = self.sh.root.lock().unwrap().as_ref().map(|r| r.1.clone()) else { return Ok(false) };
        let s = self.lns_stall_factor();
        let min_frac = 0.28 - 0.16 * s;
        let root_tol = 0.1 + 0.15 * s;
        let nodes = (350.0 + 550.0 * s) as u64;
        let budget = 0.02 + 0.02 * s;
        self.fix_and_sub_mip(min_frac, true, nodes, budget, |j| {
            ((x_lp[j] - inc[j]).abs() < 1e-6 && (x_root[j] - inc[j]).abs() < root_tol).then_some((inc[j], inc[j]))
        })
    }

    /// Local Branching (Fischetti & Lodi 2003): restrict search to an adaptive
    /// Hamming ball around the current incumbent's binary assignments.
    pub(super) fn local_branching(&mut self) -> Result<bool, Error> {
        if self.opts.internal.heuristic_depth > 0 {
            return Ok(false);
        }
        let Some(inc) = self.sh.incumbent.lock().unwrap().clone() else { return Ok(false) };
        let bins: Vec<usize> = self
            .int_cols
            .iter()
            .copied()
            .filter(|&j| self.data.lb[self.m + j] == 0.0 && self.data.ub[self.m + j] == 1.0)
            .collect();
        if bins.len() < 10 {
            return Ok(false);
        }
        let s = self.lns_stall_factor();
        let max_rad = (20.0 + 20.0 * s) as usize;
        let radius = ((bins.len() as f64 * (0.08 + 0.08 * s)) as usize).clamp(10, max_rad).min(bins.len() - 1) as f64;
        let nodes = (250.0 + 500.0 * s) as u64;
        let mut sub = self.searched_model();
        let mut expr = crate::LinExpr::new();
        let mut ones = 0.0f64;
        for &j in &bins {
            if inc[j] >= 0.5 {
                expr.add_term(crate::Var(j), -1.0);
                ones += 1.0;
            } else {
                expr.add_term(crate::Var(j), 1.0);
            }
        }
        // sum_{inc=0} x_j + sum_{inc=1} (1 - x_j) <= radius  <=>  expr <= radius - ones
        sub.add_constr(expr, (f64::NEG_INFINITY, radius - ones));
        self.sub_mip(sub, nodes, 0.02 + 0.02 * s)
    }

    /// Select and run a sub-MIP primal neighbourhood (RINS, DINS, Local Branching)
    /// using UCB1 bandit scoring over historical incumbent improvements.
    pub(super) fn run_alns(&mut self, x_lp: &[f64]) -> Result<bool, Error> {
        let turn = self.sh.alns_turn.fetch_add(1, AO::Relaxed);
        let arm = if turn < 3 {
            turn
        } else {
            let total = (turn as f64).max(1.0).ln();
            let mut best_arm = 0usize;
            let mut best_ucb = f64::NEG_INFINITY;
            for a in 0..3 {
                let calls = self.sh.alns_calls[a].load(AO::Relaxed) as f64;
                let hits = self.sh.alns_hits[a].load(AO::Relaxed) as f64;
                let mean = (hits + 0.5) / (calls + 1.5);
                let ucb = mean + 0.35 * (total / (calls + 1.0)).sqrt();
                if ucb > best_ucb {
                    best_ucb = ucb;
                    best_arm = a;
                }
            }
            best_arm
        };
        self.sh.alns_calls[arm].fetch_add(1, AO::Relaxed);
        let improved = match arm {
            0 => self.heur(Heur::Rins, |w| w.rins(x_lp))?,
            1 => self.heur(Heur::Dins, |w| w.dins(x_lp))?,
            _ => self.heur(Heur::LocalBranching, |w| w.local_branching())?,
        };
        if improved {
            self.sh.alns_hits[arm].fetch_add(1, AO::Relaxed);
        }
        Ok(improved)
    }

    /// RENS (Berthold 2014): fix integral variables and restrict fractional
    /// ones to their rounding interval.
    pub(super) fn rens(&mut self, x_lp: &[f64], lb: &[f64], ub: &[f64]) -> Result<bool, Error> {
        self.fix_and_sub_mip(0.5, false, 1000, 0.02, |j| {
            let v = x_lp[j];
            if (v - v.round()).abs() < 1e-6 {
                Some((v.round(), v.round()))
            } else {
                Some((v.floor().max(lb[j]), v.ceil().min(ub[j])))
            }
        })
    }

    // ----- branching ----------------------------------------------------------------

    /// Take the points the early heuristics found (see `early.rs`); once the
    /// root is processed and the search has an incumbent, stop them, so their
    /// thread no longer competes with the workers.
    pub(super) fn take_early(&mut self) {
        let Some(early) = self.early else { return };
        for x in early.take() {
            let xi: Vec<f64> = (0..self.n).map(|j| x[j] / self.data.col_scale[j]).collect();
            // (no lazy callback when the early heuristics run: see `Early::enabled`)
            let ok = self.accept_incumbent_rows(&xi, self.m0);
            if self.opts.verbose && !ok {
                eprintln!("early point not taken by worker {} ({:.2}s)", self.id, self.start.elapsed().as_secs_f64());
            }
        }
        if !early.stopped() && self.has_incumbent() && self.sh.root.lock().unwrap().is_some() {
            early.stop();
        }
    }

    /// Feasibility Jump on a spare worker while the root is processed (or a
    /// brief serial pass when running single-threaded); after each feasible
    /// point, search again with an objective cutoff.
    pub(super) fn run_fj(&mut self, max_secs: f64) {
        let limit = self.opts.time_limit.map_or(40.0, |t| t.as_secs_f64());
        let budget = std::time::Duration::from_secs_f64((0.05 * limit).min(max_secs).max(0.01));
        let mut deadline = Instant::now() + budget;
        if let Some(d) = self.params.deadline {
            deadline = deadline.min(d);
        }
        // The searched model without its root cuts: the symmetry handling cuts
        // off all copies of a point but one, and Feasibility Jump, which does
        // not know the symmetry, would have to find that one (or, on the
        // original model, could break the symmetry's root fixings). A point
        // of this model has the objective of the copy kept, so it is accepted
        // on these rows alone.
        let base = self.base_model();
        let mut model = base.clone();
        let obj: crate::LinExpr = (0..self.n).map(|j| crate::Var(j) * base.cols[j].obj).sum();
        let mut cut_row: Option<crate::Constr> = None;
        for round in 0..20u64 {
            if Instant::now() >= deadline {
                return;
            }
            let seed = 0x9E37_79B9 ^ (self.id as u64) ^ (round << 32);
            let abort = || self.sh.finished.load(AO::Relaxed) || self.sh.stopping.load(AO::Relaxed);
            let effort = (200_000u64.saturating_mul(self.n.max(1) as u64)).min(20_000_000);
            let Some(x) = self::fj::feasibility_jump(&model, deadline, effort, seed, &abort) else { return };
            if x.iter().any(|v| !v.is_finite()) {
                return;
            }
            // complete the point: fix the integers, solve the LP over the rest
            let mut sub = base.clone();
            for j in 0..self.n {
                if base.cols[j].integer {
                    sub.set_bounds(crate::Var(j), x[j]);
                }
            }
            let o = Options {
                relax_integrality: true,
                mip_start: None,
                warm_start: None,
                threads: 1,
                internal: Internal { lp_threads: None, ..self.opts.internal.clone() },
                concurrent: false,
                verbose: false,
                progress: None,
                time_limit: Some(budget),
                ..self.opts.clone()
            };
            let xm = match (self.solve_sub)(&sub, &o) {
                Ok(crate::Outcome::Optimal(sol)) => sol.values().to_vec(),
                _ => x,
            };
            let xi: Vec<f64> = (0..self.n).map(|j| xm[j] / self.data.col_scale[j]).collect();
            self.try_incumbent_rows(&xi, self.m0);
            if let Some(root_obj) = self.sh.root.lock().unwrap().as_ref().map(|r| r.0)
                && self.round_bound(root_obj) >= self.z_inc() - self.prune_tol()
            {
                return;
            }
            // ask for a strictly better objective next time
            let z = self.to_user(self.z_inc());
            if !z.is_finite() {
                return;
            }
            let delta = 1e-4 * z.abs().max(1.0);
            let off = base.obj_offset;
            let b = match base.sense {
                crate::Sense::Minimize => (f64::NEG_INFINITY, z - delta - off),
                crate::Sense::Maximize => (z + delta - off, f64::INFINITY),
            };
            match cut_row {
                Some(c) => model.set_constr_bounds(c, b),
                None => cut_row = Some(model.add_constr(obj.clone(), b)),
            }
        }
    }
}
