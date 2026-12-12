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

// Each improvement earns another quarter of the original early-search
// budget. The overall deadline never moves, even on a long winning streak.
fn improvement_deadline(start: Instant, end: Instant, now: Instant) -> Instant {
    end.min(now + end.saturating_duration_since(start) / 4)
}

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
        // Points arrive in strictly improving order. Bound the backlog while
        // the root is busy, keeping earlier points in case validation fails.
        let mut pending = self.pending.lock().unwrap();
        if pending.len() == 20 {
            pending.pop();
        }
        pending.push(x);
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
                if z.is_finite() && better(z, best) {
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
        let mut until = deadline_fj;
        while Instant::now() < until && !self.stopped() {
            if let Some(z) = best {
                // ask for a strictly better objective
                let delta = 1e-4 * z.abs().max(1.0);
                let off = model.obj_offset;
                let b = match model.sense {
                    crate::Sense::Minimize => (f64::NEG_INFINITY, z - delta - off),
                    crate::Sense::Maximize => (z + delta - off, f64::INFINITY),
                };
                // An unbounded search can run out of representable targets.
                if b.0 == f64::INFINITY || b.1 == f64::NEG_INFINITY {
                    return;
                }
                match cut_row {
                    Some(c) => fj_model.set_constr_bounds(c, b),
                    None => cut_row = Some(fj_model.add_constr(obj.clone(), b)),
                }
            }
            let t = Instant::now();
            let seed = 0x9E37_79B9 ^ (round << 32) ^ 0xEA51;
            // each round gets the same number of moves; once a round runs out of
            // moves with no point, the next one restarts from another seed
            let Some(x) = super::fj::feasibility_jump(&fj_model, until, effort, seed, &abort) else {
                log("feasibility jump", t, None);
                round += 1;
                continue;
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
                let left = until.saturating_duration_since(Instant::now());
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
            if !z.is_finite() || !better(z, best) {
                return;
            }
            best = Some(z);
            self.put(x);
            until = improvement_deadline(t0, deadline_fj, Instant::now());
        }
    }
}

/// Whether `x` satisfies every row of `model` (to 1e-6, relative to the
/// row's bound). Bounds and integrality hold by construction.
fn feasible(model: &Problem, x: &[f64]) -> bool {
    let act = model.eval_activities(x);
    model.rows.iter().zip(&act).all(|(r, &a)| a >= r.lb - 1e-6 * (1.0 + r.lb.abs()) && a <= r.ub + 1e-6 * (1.0 + r.ub.abs()))
}

#[test]
fn keeps_improving_past_twenty_rounds() {
    // Neither trivial endpoint is optimal. Each new cutoff requires one
    // more binary at one, so the old round limit stopped at twenty.
    let mut model = Problem::new(crate::Sense::Maximize);
    let sum: crate::LinExpr = (0..32).map(|_| model.add_bin_var(1.0) * 1.0).sum();
    model.add_constr(sum, ..=31.0);
    let early = Early::new();
    let start = Instant::now();
    let opts = Options::default().time_limit(std::time::Duration::from_millis(400));
    early.run(&model, &opts, None, start, &|_, _| unreachable!());
    let points = early.take();
    assert_eq!(model.eval_objective(points.last().unwrap()), 31.0);
    assert!(points.len() < 31);
}

#[test]
fn progress_renews_only_the_remaining_search_budget() {
    let start = Instant::now();
    let at = |s| start + std::time::Duration::from_secs(s);
    assert_eq!(improvement_deadline(start, at(12), at(1)), at(4));
    assert_eq!(improvement_deadline(start, at(12), at(3)), at(6));
    assert_eq!(improvement_deadline(start, at(12), at(11)), at(12));
    assert_eq!(improvement_deadline(start, at(12), at(13)), at(12));
}
