//! Primal heuristics that need no LP, started together with the MIP solve on
//! their own thread, so that they run in parallel with the root LP and its
//! cut loop instead of after them.
//!
//! On models whose root takes most of the time limit, the heuristics that
//! wait for the root never run, and the solve ends with no solution even
//! when the all-zero point is feasible, or when Feasibility Jump would find
//! one in a few seconds. Here the trivial points are checked at once, and
//! Feasibility Jump then runs until its budget is spent, the tree search has
//! an incumbent of its own, or the solve ends. The points found wait in
//! [`Early`] (in model space) until a tree search worker takes them.

use crate::time::Instant;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering as AO};

use super::SubSolver;
use crate::problem::Problem;
use crate::solution::{Internal, Options, Outcome};

/// Share of the time limit that the early heuristics may use (with no time
/// limit: of 40 s). Most of it overlaps the root, on an otherwise idle core.
const BUDGET_SHARE: f64 = 0.25;

/// Share of the time limit by which the repair sub-MIPs (see
/// [`Early::repair`]) must end.
const REPAIR_SHARE: f64 = 0.5;

/// Feasibility Jump points that violate at most this many rows are repaired.
const REPAIR_MAX_VIOLATED: usize = 32;

/// Points found by the early heuristics, for the tree search.
pub(super) struct Early {
    pending: Mutex<Vec<Vec<f64>>>,
    has_pending: AtomicBool,
    /// Set when the solve ends, or the search no longer needs these heuristics.
    stop: Arc<AtomicBool>,
}

impl Early {
    pub(super) fn new() -> Self {
        Early { pending: Mutex::new(Vec::new()), has_pending: AtomicBool::new(false), stop: Arc::new(AtomicBool::new(false)) }
    }

    /// Whether the early heuristics should run on this solve: a top-level
    /// MIP solve with a spare thread, and no callback that must see each
    /// candidate.
    pub(super) fn enabled(model: &Problem, opts: &Options) -> bool {
        opts.internal.heuristic_depth == 0
            && opts.internal.restart_depth == 0
            && opts.internal.tree.is_none()
            && opts.internal.master.lazy_callback().is_none()
            && crate::time::worker_threads(opts.threads, 16) > 1
            && model.num_vars() > 0
            && model.cols.iter().any(|c| c.integer)
    }

    /// The points found since the last call (model space).
    pub(super) fn take(&self) -> Vec<Vec<f64>> {
        if !self.has_pending.swap(false, AO::AcqRel) {
            return Vec::new();
        }
        std::mem::take(&mut *self.pending.lock().unwrap())
    }

    fn put(&self, x: Vec<f64>) {
        self.pending.lock().unwrap().push(x);
        self.has_pending.store(true, AO::Release);
    }

    pub(super) fn stop(&self) {
        self.stop.store(true, AO::Relaxed);
    }

    pub(super) fn stopped(&self) -> bool {
        self.stop.load(AO::Relaxed)
    }

    /// Check the trivial points, then run Feasibility Jump until `deadline`
    /// or a stop; after each feasible point, search again with an objective
    /// cutoff.
    pub(super) fn run(
        &self,
        model: &Problem,
        opts: &Options,
        deadline: Option<Instant>,
        start: Instant,
        solve_sub: SubSolver<'_>,
    ) {
        let t0 = Instant::now();
        let limit = opts.time_limit.map_or(40.0, |t| t.as_secs_f64());
        let mut deadline_fj = t0 + std::time::Duration::from_secs_f64((BUDGET_SHARE * limit).max(0.01));
        if let Some(d) = deadline {
            deadline_fj = deadline_fj.min(d);
        }
        let log = |what: &str, t: Instant, z: Option<f64>| {
            if opts.verbose {
                let res = match z {
                    Some(z) => format!("found point {z:+.10e}"),
                    None => "no solution".to_string(),
                };
                eprintln!(
                    "heuristic {what} (early): {:.3}s, {res} ({:.2}s)",
                    t.elapsed().as_secs_f64(),
                    start.elapsed().as_secs_f64()
                );
            }
        };
        let better = |z: f64, best: Option<f64>| match (best, model.sense) {
            (None, _) => true,
            (Some(b), crate::Sense::Minimize) => z < b,
            (Some(b), crate::Sense::Maximize) => z > b,
        };
        // trivial points: every column at zero (within its bounds), at its
        // lower bound, at its upper bound
        let mut best: Option<f64> = None;
        let mut found_trivial = None;
        for pick in [0.0f64, f64::NEG_INFINITY, f64::INFINITY] {
            let x: Vec<f64> = model
                .cols
                .iter()
                .map(|c| {
                    let (lo, hi) = if c.integer { ((c.lb - 1e-9).ceil(), (c.ub + 1e-9).floor()) } else { (c.lb, c.ub) };
                    let v = pick.clamp(lo, hi);
                    if v.is_finite() { v } else { 0.0f64.clamp(lo, hi) }
                })
                .collect();
            if x.iter().all(|v| v.is_finite()) && feasible(model, &x) {
                let z = model.eval_objective(&x);
                if better(z, best) {
                    best = Some(z);
                    found_trivial = Some(z);
                    self.put(x);
                }
            }
        }
        log("trivial points", t0, found_trivial);
        let mut fj_model = model.clone();
        let obj: crate::LinExpr = (0..model.num_vars()).map(|j| crate::Var(j) * model.cols[j].obj).sum();
        let mut cut_row: Option<crate::Constr> = None;
        let n = model.num_vars();
        let effort = (200_000u64.saturating_mul(n.max(1) as u64)).min(20_000_000);
        let abort = || self.stopped();
        let mut round = 0u64;
        // while no point is known: the one with the fewest violated rows
        let mut nearest: Option<super::fj::Nearest> = None;
        while round < 20 && Instant::now() < deadline_fj && !self.stopped() {
            if let Some(z) = best {
                // ask for a strictly better objective
                let delta = 1e-4 * z.abs().max(1.0);
                let off = model.obj_offset;
                let b = match model.sense {
                    crate::Sense::Minimize => (f64::NEG_INFINITY, z - delta - off),
                    crate::Sense::Maximize => (z + delta - off, f64::INFINITY),
                };
                match cut_row {
                    Some(c) => fj_model.set_constr_bounds(c, b),
                    None => cut_row = Some(fj_model.add_constr(obj.clone(), b)),
                }
            }
            let t = Instant::now();
            let seed = 0x9E37_79B9 ^ (round << 32) ^ 0xEA51;
            // each round gets the same number of moves; once a round runs out of
            // moves with no point, the next one restarts from another seed
            let keep = if best.is_none() { REPAIR_MAX_VIOLATED } else { 0 };
            let x = match super::fj::feasibility_jump_or_nearest(&fj_model, deadline_fj, effort, seed, &abort, keep) {
                Ok(x) => x,
                Err(near) => {
                    log("feasibility jump", t, None);
                    if let Some(p) = near
                        && nearest.as_ref().is_none_or(|q| p.violated.len() < q.violated.len())
                    {
                        nearest = Some(p);
                    }
                    round += 1;
                    if self.stopped() || Instant::now() >= deadline_fj {
                        break;
                    }
                    continue;
                }
            };
            round += 1;
            if x.iter().any(|v| !v.is_finite()) {
                return;
            }
            // complete the point: fix the integers, solve the LP over the rest
            let x = if model.cols.iter().any(|c| !c.integer) {
                let mut sub = model.clone();
                for (j, c) in model.cols.iter().enumerate() {
                    if c.integer {
                        sub.set_bounds(crate::Var(j), x[j]);
                    }
                }
                let left = deadline_fj.saturating_duration_since(Instant::now()).max(std::time::Duration::from_millis(100));
                let o = Options {
                    relax_integrality: true,
                    mip_start: None,
                    warm_start: None,
                    threads: 1,
                    internal: Internal { lp_threads: None, interrupt: Some(self.stop.clone()), ..opts.internal.clone() },
                    concurrent: false,
                    verbose: false,
                    progress: None,
                    time_limit: Some(left),
                    ..opts.clone()
                };
                match solve_sub(&sub, &o) {
                    Ok(Outcome::Optimal(sol)) => sol.values().to_vec(),
                    _ => x,
                }
            } else {
                x
            };
            let z = model.eval_objective(&x);
            log("feasibility jump", t, Some(z));
            if !better(z, best) {
                return;
            }
            best = Some(z);
            self.put(x);
        }
        // no point found: repair the one that came nearest
        if best.is_none()
            && let Some(near) = nearest
            && !self.stopped()
        {
            let mut deadline_repair = t0 + std::time::Duration::from_secs_f64(REPAIR_SHARE * limit);
            if let Some(d) = deadline {
                deadline_repair = deadline_repair.min(d);
            }
            let t = Instant::now();
            let x = self.repair(model, &near, opts, deadline_repair, solve_sub);
            if opts.verbose {
                eprintln!("heuristic repair (early): {} violated rows", near.violated.len());
            }
            log("repair", t, x.as_ref().map(|x| model.eval_objective(x)));
            if let Some(x) = x {
                self.put(x);
            }
        }
    }

    /// Repair a point that violates a few rows: keep the integer columns far
    /// from the violated rows at their values, and solve the model over the
    /// rest (a sub-MIP); the neighbourhood, grown breadth-first from the
    /// violated rows over the rows and integer columns, is widened until a
    /// sub-MIP has a solution or the time is spent.
    fn repair(
        &self,
        model: &Problem,
        near: &super::fj::Nearest,
        opts: &Options,
        deadline: Instant,
        solve_sub: SubSolver<'_>,
    ) -> Option<Vec<f64>> {
        let (m, n) = (model.rows.len(), model.cols.len());
        let open = |j: usize| model.cols[j].integer && model.cols[j].lb < model.cols[j].ub;
        let n_int = (0..n).filter(|&j| open(j)).count();
        let mut row_cols: Vec<Vec<usize>> = vec![Vec::new(); m];
        for (j, c) in model.cols.iter().enumerate() {
            if open(j) {
                for &(i, _) in &c.coefs {
                    row_cols[i].push(j);
                }
            }
        }
        let mut free = vec![false; n];
        let mut n_free = 0usize;
        let mut seen = vec![false; m];
        let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        for &i in &near.violated {
            seen[i] = true;
            queue.push_back(i);
        }
        let mut target = (n_int / 50).max(20);
        loop {
            // widen the neighbourhood to `target` free integer columns
            while n_free < target
                && let Some(i) = queue.pop_front()
            {
                for &j in &row_cols[i] {
                    if !free[j] {
                        free[j] = true;
                        n_free += 1;
                        for &(r, _) in &model.cols[j].coefs {
                            if !seen[r] {
                                seen[r] = true;
                                queue.push_back(r);
                            }
                        }
                    }
                }
            }
            let now = Instant::now();
            if now >= deadline || self.stopped() {
                return None;
            }
            let mut sub = model.clone();
            for j in 0..n {
                if open(j) && !free[j] {
                    sub.set_bounds(crate::Var(j), near.x[j]);
                }
            }
            let last = n_free >= n_int || queue.is_empty();
            let left = deadline.saturating_duration_since(now);
            let o = Options {
                time_limit: Some(if last { left } else { left / 2 }),
                node_limit: None,
                iteration_limit: None,
                mip_start: None,
                warm_start: None,
                threads: 1,
                cuts: false,
                internal: Internal {
                    heuristic_depth: opts.internal.heuristic_depth + 1,
                    lp_threads: None,
                    interrupt: Some(self.stop.clone()),
                    ..opts.internal.clone()
                },
                concurrent: false,
                verbose: false,
                progress: None,
                ..opts.clone()
            };
            let out = solve_sub(&sub, &o);
            if opts.verbose {
                let res = match &out {
                    Ok(Outcome::Infeasible) => "infeasible",
                    Ok(o) if o.solution().is_some() => "solution",
                    Ok(_) => "no solution",
                    Err(_) => "error",
                };
                eprintln!("repair: {n_free} of {n_int} integer columns free, {res} ({:.2}s)", now.elapsed().as_secs_f64());
            }
            if let Ok(out) = out
                && let Some(sol) = out.solution()
            {
                return Some(sol.values().to_vec());
            }
            if last {
                return None;
            }
            target = n_free.saturating_mul(3).max(target);
        }
    }
}

/// Whether `x` satisfies every row of `model` (to 1e-6, relative to the
/// row's bound). Bounds and integrality hold by construction.
fn feasible(model: &Problem, x: &[f64]) -> bool {
    let act = model.eval_activities(x);
    model.rows.iter().zip(&act).all(|(r, &a)| a >= r.lb - 1e-6 * (1.0 + r.lb.abs()) && a <= r.ub + 1e-6 * (1.0 + r.ub.abs()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repair_widens_past_an_infeasible_local_fixing() {
        use std::sync::atomic::AtomicUsize;
        use std::time::Duration;
        // At zero only the first row fails. Every binary must change, so the
        // first neighbourhood cannot work. The last binary lies beyond it.
        let mut model = Problem::new(crate::Sense::Minimize);
        let x: Vec<_> = (0..21).map(|_| model.add_bin_var(1.)).collect();
        model.add_constr(x[0], 1.);
        for pair in x.windows(2) {
            model.add_constr(pair[0] - pair[1], 0.);
        }
        let near = crate::mip::fj::Nearest { x: vec![0.; x.len()], violated: vec![0] };
        let opts = Options::default().threads(2);
        let early = Early::new();
        let calls = AtomicUsize::new(0);
        let solve = |p: &Problem, o: &Options| {
            assert!(!Early::enabled(p, o));
            assert_eq!(o.threads, 1);
            let attempt = calls.fetch_add(1, AO::Relaxed);
            assert_eq!(p.cols[20].ub, attempt as f64);
            crate::solve::solve_problem(p, o)
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        let point = early.repair(&model, &near, &opts, deadline, &solve).unwrap();
        assert_eq!(point, vec![1.; 21]);
        assert!(feasible(&model, &point));
        early.stop();
        assert!(early.repair(&model, &near, &opts, deadline, &solve).is_none());
        assert_eq!(calls.load(AO::Relaxed), 2);
    }
}
