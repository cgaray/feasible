//! LP-based branch-and-bound for mixed-integer programs.
//!
//! * domain propagation on integer variables at every node,
//! * pseudocost branching initialized by limited strong branching,
//! * primal heuristics: simple rounding at every node and fractional diving
//!   at the root and periodically,
//! * reduced-cost fixing from the root LP whenever the incumbent improves,
//! * best-bound search with plunging (configurable),
//! * parallel tree search: worker threads share the node pool, incumbent,
//!   global bounds and pseudocosts, each with its own LP engine,
//! * conflict analysis by dual proofs: the Farkas certificate of an
//!   infeasible node LP yields a globally valid constraint that is stored
//!   and used in propagation (Witzig, Berthold & Heinz 2017),
//! * conflict analysis on an implication graph (Achterberg 2007): every
//!   local bound change is recorded with its reason (row, dual proof,
//!   clause, or decision); infeasibility found by propagation, by an
//!   infeasible LP (the violated side of its Farkas proof) or by an LP that
//!   reached the cutoff (its reduced-cost proof) is resolved back to the
//!   decisions, giving a conflict clause (bound disjunction) that is
//!   propagated with two watched literals,
//! * event-driven propagation: the global bounds are kept a propagation
//!   fixpoint, and a node only propagates the rows, proofs and clauses of
//!   the columns whose bounds it changed,
//! * reduced-cost tightening at every node from the node LP's duals (the
//!   cutoff row), passed on to the children with strong-branching fixings,
//! * hybrid branching score: pseudocosts plus conflict, inference and cutoff
//!   histories (Achterberg & Berthold 2009),
//! * cutting planes at tree nodes: at shallow nodes, globally valid cuts
//!   (the row-based families with global bounds, and GMI cuts from the node
//!   tableau complemented with global bounds) are separated and kept in a
//!   shared cut pool; violated pool cuts re-enter node LPs, cuts that stay
//!   slack leave them, and an adaptive rule stops separating while cut
//!   passes gain less bound than branching does. Node LPs are the model
//!   rows plus a per-node list of pool cuts (stored with the node basis).
//!
//! Everything works on the scaled internal form of [`LpData`]; integer
//! columns are never scaled, so integrality is checked on internal values.

pub(crate) mod cuts;
mod early;
mod fj;
mod heuristics;
mod learn;
mod pool;
mod propagate;
mod search;
pub(crate) mod symmetry;
#[cfg(test)]
mod tests;

use pool::{CutPool, CutRef, EV_COUNT, EV_NAMES, Ev, Node, NodeCutCfg, Pc, Pool, cutoff_proofs};
use propagate::{Clause, Conflict, Log, PropIndex, Trail};

use crate::time::Instant;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AO};
use std::sync::{Condvar, Mutex, RwLock};

use crate::lp::{Engine, LpData, LpParams, LpResult, LpStatus, LuFactor, Stop, solve_lp};
use crate::problem::Problem;
use crate::solution::{BasisStatus as St, Error, Internal, Limit, NodeSelection, Options, Outcome, Solution, Stats, TreeSplit};

pub(crate) type SubSolver<'a> = &'a (dyn Fn(&Problem, &Options) -> Result<Outcome, Error> + Sync);

/// Branching observations before a pseudocost is trusted.
const RELIABILITY: u32 = 4;

/// Maximum strong-branching candidates per node.
const SB_CANDIDATES: usize = 8;
/// Strong-branching iterations may reach this multiple of the other LP
/// iterations, plus an offset scaled with problem size.
const SB_WORK_QUOT: f64 = 0.5;
const SB_WORK_OFFSET: f64 = 10_000.0;
/// Look-ahead: stop strong branching after this many consecutive candidates
/// without improving the best score (Achterberg, Koch & Martin 2005).
const SB_LOOKAHEAD: usize = 4;

/// Whether an equality row over integer columns with integral coefficients
/// has a right-hand side that is not a multiple of the coefficients' gcd
/// (e.g. `3x + 3y = 2`): no integer point satisfies it, but with unbounded
/// columns the search tree would never end.
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Detect objective granularity `step > 0` such that every optimal solution's
/// `sum_j c_j x_j` is an integer multiple of `step`. Handles both integer
/// columns with rational/decimal costs and continuous column singletons whose
/// sole constraint has integer-multiple coefficients and bounds.
fn compute_obj_step(model: &Problem, is_int: &[bool]) -> f64 {
    let n = model.cols.len();
    let near_int_scaled = |v: f64, dom: f64| -> bool {
        if !v.is_finite() {
            return true;
        }
        if v.abs() > 1e12 {
            return false;
        }
        let err = (v - v.round()).abs();
        if dom.is_finite() {
            err <= 1e-12 * v.abs().max(1.0) && err * dom.max(1.0) <= 1e-10
        } else {
            err <= 4.0 * f64::EPSILON * v.abs().max(1.0)
        }
    };
    let mut rows: Option<Vec<Vec<(usize, f64)>>> = None;
    let mut col_terms: Vec<(f64, f64)> = Vec::new(); // (|c_eff|, max_abs_domain)
    for j in 0..n {
        let col = &model.cols[j];
        let c = col.obj.abs();
        if c == 0.0 {
            continue;
        }
        let dom_j = col.lb.abs().max(col.ub.abs());
        if is_int[j] {
            col_terms.push((c, dom_j));
            continue;
        }
        // Continuous column singleton: check if its sole row forces `s * x_j`
        // to be integral at any optimum for a small decimal scale `s`.
        if col.coefs.len() != 1 {
            return 0.0;
        }
        let (i, a) = col.coefs[0];
        if a == 0.0 {
            return 0.0;
        }
        let rows_ref = rows.get_or_insert_with(|| {
            let mut r = vec![Vec::new(); model.rows.len()];
            for (jj, cc) in model.cols.iter().enumerate() {
                for &(ii, aa) in &cc.coefs {
                    if aa != 0.0 {
                        r[ii].push((jj, aa));
                    }
                }
            }
            r
        });
        if !rows_ref[i].iter().all(|&(k, _)| k == j || is_int[k]) {
            return 0.0;
        }
        let r = &model.rows[i];
        let mut found_s = 0.0;
        for s in [1.0, 10.0, 100.0, 1000.0] {
            if near_int_scaled(s * col.lb, 1.0)
                && near_int_scaled(s * col.ub, 1.0)
                && near_int_scaled(s * (r.lb / a), 1.0)
                && near_int_scaled(s * (r.ub / a), 1.0)
                && rows_ref[i].iter().all(|&(k, b)| {
                    if k == j {
                        true
                    } else {
                        let dk = model.cols[k].lb.abs().max(model.cols[k].ub.abs());
                        near_int_scaled(s * (b / a), dk)
                    }
                })
            {
                found_s = s;
                break;
            }
        }
        if found_s == 0.0 {
            return 0.0;
        }
        col_terms.push((c / found_s, dom_j * found_s));
    }
    if col_terms.is_empty() {
        return 0.0;
    }
    for scale in [1u64, 10, 100, 1000, 10_000] {
        let sf = scale as f64;
        let mut ok = true;
        let mut total_dom_err = 0.0f64;
        for &(t, dom) in &col_terms {
            let v = t * sf;
            if !v.is_finite() || v > 1e12 {
                ok = false;
                break;
            }
            let err = (v - v.round()).abs();
            // Only accept genuine decimal representation roundoff (`<= 1e-12` relative),
            // never distinct nearby values such as `1e7` vs `1e7 + 0.009`.
            if err > 1e-12 * v.max(1.0) {
                ok = false;
                break;
            }
            if dom.is_finite() {
                total_dom_err += (err / sf) * dom;
            } else if err > 4.0 * f64::EPSILON * v.max(1.0) {
                ok = false;
                break;
            }
        }
        if ok {
            let mut g = 0u64;
            for &(t, _) in &col_terms {
                let v = (t * sf).round() as u64;
                if v > 0 {
                    g = if g == 0 { v } else { gcd_u64(g, v) };
                }
            }
            if g > 0 {
                let step = g as f64 / sf;
                if step >= 1e-4 && total_dom_err <= 1e-9 * step {
                    return step;
                }
            }
        }
    }
    0.0
}

fn lattice_infeasible(model: &Problem) -> bool {
    let integral = |v: f64| v.is_finite() && v.abs() < 1e15 && v.fract() == 0.0;
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); model.rows.len()];
    for (j, col) in model.cols.iter().enumerate() {
        for &(i, a) in &col.coefs {
            rows[i].push((j, a));
        }
    }
    rows.iter().zip(&model.rows).any(|(row, r)| {
        if r.lb != r.ub || !integral(r.lb) || row.is_empty() {
            return false;
        }
        let mut g = 0u64;
        for &(j, a) in row {
            if !model.cols[j].integer || !integral(a) {
                return false;
            }
            g = gcd_u64(g, a.abs() as u64);
        }
        g > 1 && !(r.lb.abs() as u64).is_multiple_of(g)
    })
}

/// Read-only data shared by all workers.
struct Ctx<'a> {
    /// Model being searched (may contain cuts).
    model: &'a Problem,
    /// Model the solution is reported for.
    orig: &'a Problem,
    data: &'a LpData,
    opts: &'a Options,
    params: &'a LpParams,
    solve_sub: SubSolver<'a>,
    start: Instant,
    m: usize,
    n: usize,
    is_int: Vec<bool>,
    int_cols: Vec<usize>,
    /// The columns that must be integral (`int_cols` without the implied
    /// integers): branching candidates.
    branch_cols: Vec<usize>,
    /// Number of constraints that may become violated when `x_j` decreases / increases.
    down_locks: Vec<u32>,
    up_locks: Vec<u32>,
    /// Model-space objective coefficients, cached for cut selection.
    obj_vec: Vec<f64>,
    /// True when every column has zero objective coefficient (feasibility MIP).
    zero_obj: bool,
    /// Objective granularity `step > 0` when every optimal solution's objective
    /// (minus offset) is an exact integer multiple of `step`; `0.0` otherwise.
    obj_step: f64,
    /// Symmetry handling propagated at every node (see `symmetry.rs`).
    sym: Option<&'a self::symmetry::Symmetry>,
    /// Separation structures for cuts at tree nodes (None: no node cuts).
    sep: Option<self::cuts::SepData>,
    /// Number of rows of `model` that are not root cuts.
    m0: usize,
    /// Simplex iterations already spent at the root (cuts + initial LP).
    root_iterations: u64,
    cut_cfg: NodeCutCfg,
    /// A known good solution (internal space) that learned constraints are
    /// checked against (`FEASIBLE_DEBUG_SOLUTION=file` with "name value"
    /// lines, as written by `feasible --print-solution`; for debugging).
    debug_x: Option<Vec<f64>>,
    /// Points from the LP-free heuristics started with the solve (None: not
    /// started; Feasibility Jump then runs in the tree search).
    early: Option<&'a self::early::Early>,
}

/// Mutable state shared by all workers.
struct Shared {
    pool: Mutex<Pool>,
    cv: Condvar,
    incumbent: Mutex<Option<Vec<f64>>>,
    /// Pool of distinct feasible internal solutions `(z_internal, x_internal)`, sorted ascending.
    sol_pool: Mutex<Vec<(f64, Vec<f64>)>>,
    /// Pruning objective threshold (`z_inc` when `pool_limit <= 1`, else `k`-th best pool objective).
    z_prune: AtomicU64,
    /// Incumbent objective (internal), as `f64` bits.
    z_inc: AtomicU64,
    /// Minimum lower bound among nodes pruned via `mip_gap > 0` (`f64` bits).
    pruned_bound: AtomicU64,
    /// Global bounds (tightened by reduced-cost fixing).
    bounds: RwLock<(Vec<f64>, Vec<f64>)>,
    pc: Mutex<Pc>,
    /// Root LP objective, column values, reduced costs, and basis statuses.
    root: Mutex<Option<(f64, Vec<f64>, Vec<f64>, Vec<St>)>>,
    nodes: AtomicU64,
    iterations: AtomicU64,
    stop: Mutex<Option<Limit>>,
    stopping: AtomicBool,
    /// Early result (root infeasible/unbounded) or error.
    early: Mutex<Option<Result<Outcome, Error>>>,
    conflicts: RwLock<Log<Conflict>>,
    conflicts_end: AtomicU64,
    /// Conflict clauses from conflict analysis.
    clauses: RwLock<Log<Clause>>,
    clauses_end: AtomicU64,
    /// Globally valid cuts for the node LPs.
    cut_pool: RwLock<CutPool>,
    /// Next unique ID for node-local cuts (disjoint from global `CutPool` IDs).
    next_local_cut_id: std::sync::atomic::AtomicU32,
    /// Time spent in node separation (nanoseconds) and node cut rounds.
    sep_nanos: AtomicU64,
    sep_rounds: AtomicU64,
    sep_calls: AtomicU64,
    sep_added: AtomicU64,
    sep_iters: AtomicU64,
    /// Node cut passes so far and the running average of their bound gain.
    cut_gain: Mutex<(u64, f64)>,
    alns_turn: std::sync::atomic::AtomicUsize,
    alns_calls: [AtomicU64; 3],
    alns_hits: [AtomicU64; 3],
    last_inc_nodes: AtomicU64,
    sb_iters: AtomicU64,
    /// Search statistics (see `Ev`), printed with `verbose`.
    ev: [AtomicU64; EV_COUNT],
    /// Primal heuristic calls, successes and time, printed with `verbose`.
    heur: heuristics::HeurStats,
    /// Set once the tree search is over (no more nodes).
    finished: AtomicBool,
    /// Bound of the node each worker is processing (`f64` bits; infinite
    /// when idle), for the global bound in progress reports.
    held: Vec<AtomicU64>,
    /// Time of the last progress report (milliseconds since the start).
    last_report: AtomicU64,
    /// Set when the root fixed enough columns to warrant a restart.
    restart: AtomicBool,
    /// Next node id.
    next_id: AtomicU64,
    /// Integer columns fixed in the global bounds before the search.
    initially_fixed: usize,
    /// Store dual proofs of cut-off node LPs (`FEASIBLE_CUTOFF_PROOF=1`;
    /// always when recording for tests).
    cutoff_proofs: bool,
    /// Learned constraints, recorded for validity tests.
    #[cfg(test)]
    learned: Option<Mutex<Vec<Learned>>>,
    /// Linearized JSONL trace of pool/worker transitions for TLA+ conformance tests.
    #[cfg(test)]
    trace: Option<Mutex<Vec<String>>>,
}

impl Shared {
    #[inline]
    pub(super) fn record_pruned_bound(&self, b: f64) {
        if !b.is_finite() {
            return;
        }
        let mut cur = self.pruned_bound.load(AO::Relaxed);
        while b < f64::from_bits(cur) {
            match self.pruned_bound.compare_exchange_weak(cur, b.to_bits(), AO::Relaxed, AO::Relaxed) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }
}

/// The debug solution named by `FEASIBLE_DEBUG_SOLUTION`, in internal space.
fn load_debug_solution(opts: &Options, data: &LpData) -> Option<Vec<f64>> {
    let x = opts.internal.debug_x.as_ref()?;
    if x.len() != data.n {
        return None;
    }
    Some((0..data.n).map(|j| x[j] / data.col_scale[j]).collect())
}

/// Whether the learned constraints of this thread's solves are recorded.
fn recording() -> bool {
    #[cfg(test)]
    return LEARNED.with(|l| l.borrow().is_some());
    #[cfg(not(test))]
    false
}

/// A learned constraint with the cutoff it was derived under: it must hold
/// for every feasible point whose internal objective is below the cutoff.
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) enum Learned {
    Clause(Vec<(u32, bool, f64)>, f64),
    Lin(Vec<usize>, Vec<f64>, f64, f64, f64),
}

/// The learned constraints of one branch-and-bound run with the model it
/// searched, its column scaling and internal objective.
#[cfg(test)]
pub(crate) struct LearnedRun {
    pub model: Problem,
    pub col_scale: Vec<f64>,
    pub c: Vec<f64>,
    pub items: Vec<Learned>,
}

#[cfg(test)]
thread_local! {
    /// Set to `Some` to record the learned constraints of the solves on
    /// this thread.
    pub(crate) static LEARNED: std::cell::RefCell<Option<Vec<LearnedRun>>> = const { std::cell::RefCell::new(None) };
    /// Set to `Some` to record linearized worker/pool traces for `everystate conform`.
    pub(crate) static TLA_TRACE: std::cell::RefCell<Option<Vec<Vec<String>>>> = const { std::cell::RefCell::new(None) };
}

impl Shared {
    #[cfg(test)]
    pub(super) fn trace_event(&self, action: &str, worker: usize, pool_size: usize, active: usize, done: bool) {
        if let Some(t) = &self.trace {
            let line = format!(
                "{{\"action\":\"{action}\",\"params\":[{worker}],\"state\":{{\"pool_size\":{pool_size},\"active\":{active},\"done\":{done}}}}}"
            );
            t.lock().unwrap().push(line);
        }
    }

    fn set_stop(&self, limit: Limit) {
        let mut s = self.stop.lock().unwrap();
        if s.is_none() {
            *s = Some(limit);
        }
        self.stopping.store(true, AO::SeqCst);
        self.cv.notify_all();
    }
    fn set_early(&self, r: Result<Outcome, Error>) {
        let mut e = self.early.lock().unwrap();
        if e.is_none() {
            *e = Some(r);
        }
        self.stopping.store(true, AO::SeqCst);
        self.cv.notify_all();
    }
}

/// Stops the search if its worker panics: the others would otherwise wait
/// for the node it held forever, and the scope would never end to pass the
/// panic on.
struct StopOnPanic<'a>(&'a Shared);

impl Drop for StopOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.stopping.store(true, AO::SeqCst);
            self.0.cv.notify_all();
        }
    }
}

struct Worker<'a> {
    c: &'a Ctx<'a>,
    sh: &'a Shared,
    id: usize,
    /// Persistent LP engine reused across nodes.
    eng: Engine<'a, LuFactor>,
    /// The LP of `eng`: the model rows plus the pool cuts `active`.
    cur: std::sync::Arc<LpData>,
    active: std::sync::Arc<Vec<CutRef>>,
    /// Consecutive node LPs in which each active cut was slack (basic).
    slack_age: Vec<u16>,
    dive_iterations: u64,
    /// Nodes between RINS calls (doubled after unsuccessful calls).
    rins_interval: u64,
    local_nodes: u64,
    /// Incumbents this worker accepted (heuristics see whether they found one).
    found: u64,
    /// Implication graph of the current node's propagation.
    trail: Trail,
    /// This worker's propagation index of the learned constraints.
    ix: PropIndex,
    /// Node separation rounds done by this worker (varies the separators).
    sep_round: usize,
    /// Seconds this worker spent on node cuts (separation and re-solves).
    sep_time: f64,
    /// Node cut passes skipped by the adaptive rule (for occasional probes).
    cut_skipped: u64,
    /// Reusable scratch buffers for pre-fixing node bounds and strong branching.
    lb0: Vec<f64>,
    ub0: Vec<f64>,
    plb: Vec<f64>,
    pub_: Vec<f64>,
    sb_trail: Trail,
}

impl Ctx<'_> {
    /// The searched model (with its cuts) with the original integrality:
    /// implied integers become continuous again, for sub-solves.
    fn searched_model(&self) -> Problem {
        let mut m = self.model.clone();
        for (c, o) in m.cols.iter_mut().zip(&self.orig.cols) {
            c.integer = o.integer;
        }
        m
    }

    /// As `searched_model`, without the root cuts (only the first `m0`
    /// rows): the model for heuristics that do not know the symmetry
    /// handling, whose cuts would reject the copies of a point they find.
    /// Its points are accepted with `try_incumbent_rows(x, self.m0)`.
    fn base_model(&self) -> Problem {
        let mut m = self.searched_model();
        m.rows.truncate(self.m0);
        for c in &mut m.cols {
            c.coefs.retain(|&(i, _)| i < self.m0);
        }
        m
    }
}

impl<'a> std::ops::Deref for Worker<'a> {
    type Target = Ctx<'a>;
    fn deref(&self) -> &Ctx<'a> {
        self.c
    }
}

pub(crate) fn solve(
    model: &Problem,
    data: &LpData,
    opts: &Options,
    params: &LpParams,
    start: Instant,
    solve_sub: SubSolver<'_>,
) -> Result<Outcome, Error> {
    if lattice_infeasible(model) {
        return Ok(Outcome::Infeasible);
    }
    // Formulation symmetry: detected before the cut loop; the fixings it
    // implies at the root tighten the searched model (binaries are never
    // scaled, so the internal bounds are set directly).
    let sym = if opts.pool_limit <= 1 { self::symmetry::Symmetry::detect_for_mip(model, opts, params.deadline) } else { None };
    let fixed = sym.as_ref().map(|s| s.root_fixings(model)).filter(|f| !f.is_empty()).map(|f| {
        let (mut m2, mut d2) = (model.clone(), data.clone());
        for (j, l, u) in f {
            m2.set_bounds(crate::Var(j), (l, u));
            (d2.lb[d2.m + j], d2.ub[d2.m + j]) = (l, u);
        }
        (m2, d2)
    });
    let (orig, (searched, data)) = (model, fixed.as_ref().map_or((model, data), |(m, d)| (m, d)));
    let sym = sym.as_ref();
    if !self::early::Early::enabled(searched, opts) {
        return solve_root_and_tree(orig, searched, data, sym, opts, params, start, solve_sub, None);
    }
    // LP-free heuristics on their own thread, in parallel with the root. They
    // search the model with the symmetry fixings, whose points the tree
    // search accepts.
    let early = self::early::Early::new();
    std::thread::scope(|s| {
        s.spawn(|| early.run(searched, opts, params.deadline, start, solve_sub));
        let r = solve_root_and_tree(orig, searched, data, sym, opts, params, start, solve_sub, Some(&early));
        early.stop();
        r
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_root_and_tree(
    orig: &Problem,
    model: &Problem,
    data: &LpData,
    sym: Option<&self::symmetry::Symmetry>,
    opts: &Options,
    params: &LpParams,
    start: Instant,
    solve_sub: SubSolver<'_>,
    early: Option<&self::early::Early>,
) -> Result<Outcome, Error> {
    // simplex iterations of the root cut loop (reported with the search's)
    let mut root_iterations = 0;
    // implied integers: integral for cuts and propagation, never branched on.
    // Skipped on outer-approximation masters whose continuous variables carry
    // nonlinear objective curvature via lazy cuts.
    let implied = if !opts.internal.master.allows_linear_dual_reductions() {
        None
    } else {
        let mut m = model.clone();
        (crate::presolve::mip::mark_implied_integers(&mut m) > 0).then_some(m)
    };
    if let Some(m) = &implied
        && opts.verbose
    {
        let k = (0..m.num_vars()).filter(|&j| m.cols[j].integer && !model.cols[j].integer).count();
        eprintln!("implied integers: {k}");
    }
    // (integer columns are never scaled: rebuild the scaled data)
    let implied_data = implied.as_ref().map(LpData::from_model_scaled);
    let model = implied.as_ref().unwrap_or(model);
    let data = implied_data.as_ref().unwrap_or(data);
    let mut sep_saved: Option<self::cuts::SepData> = None;
    let mut warm = opts.warm_start.as_ref().and_then(|b| b.to_internal(model.num_constrs(), model.num_vars()));
    if opts.cuts
        && let Some((work, basis, pool, sep)) =
            root_cuts(model, opts, params, sym, &mut root_iterations, &mut sep_saved, &mut warm)?
    {
        let wdata = LpData::from_model_scaled(&work);
        let m0 = model.num_constrs();
        return branch_and_bound(
            &work,
            orig,
            &wdata,
            opts,
            params,
            start,
            basis,
            pool,
            sym,
            sep,
            m0,
            root_iterations,
            solve_sub,
            early,
        );
    }
    branch_and_bound(
        model,
        orig,
        data,
        opts,
        params,
        start,
        warm,
        Vec::new(),
        sym,
        sep_saved,
        model.num_constrs(),
        root_iterations,
        solve_sub,
        early,
    )
}

/// Consecutive weak root cut rounds before the loop stops. Cutting-plane
/// progress is often lumpy (several near-flat rounds before a bound jump),
/// so a short patience window avoids stopping prematurely.
const CUT_STALL_ROUNDS: usize = 4;

/// Race cold Dual Simplex against Barrier + Crossover on large root LPs,
/// returning whichever proves optimality first with a valid simplex basis
/// (plus DSE weights when Dual Simplex wins).
fn race_root_lp(
    d: &LpData,
    params: &LpParams,
    lb: &[f64],
    ub: &[f64],
    iterations: &mut u64,
) -> Option<(LpResult, Option<Vec<f64>>)> {
    let stop_bar = std::sync::Arc::new(AtomicBool::new(false));
    let stop_dual = std::sync::Arc::new(AtomicBool::new(false));
    let mut p_dual = params.clone();
    p_dual.interrupt = Some(stop_dual.clone());
    p_dual.threads = 1;
    let mut p_bar = params.clone();
    p_bar.method = crate::Method::Barrier;
    p_bar.interrupt = Some(stop_bar.clone());
    p_bar.threads = 1;

    std::thread::scope(|s| {
        let bar_handle = s.spawn(|| {
            let r = solve_lp(d, &p_bar, Some((lb, ub)), None, f64::INFINITY).ok()?;
            if r.status == LpStatus::Optimal {
                stop_dual.store(true, AO::Relaxed);
                Some((r, None))
            } else {
                None
            }
        });

        let mut eng = Engine::new(d, &p_dual, LuFactor::new(), Some((lb, ub)), None);
        let dual_res = match eng.run(f64::INFINITY) {
            Ok(LpStatus::Optimal) => {
                stop_bar.store(true, AO::Relaxed);
                let (m, n) = (d.m, d.n);
                let x_vals: Vec<f64> = (0..m + n).map(|k| eng.value(k)).collect();
                let stat: Vec<St> = (0..m + n).map(|k| eng.status(k)).collect();
                let obj = (0..m + n).map(|k| d.c[k] * x_vals[k]).sum::<f64>();
                let iters = eng.iterations();
                let weights = eng.weights_by_var();
                Some((
                    LpResult { status: LpStatus::Optimal, obj, x: x_vals, d: Vec::new(), stat, iterations: iters },
                    Some(weights),
                ))
            }
            Ok(_) => {
                stop_bar.store(true, AO::Relaxed);
                *iterations += eng.iterations();
                None
            }
            Err(_) => None,
        };

        let bar_res = bar_handle.join().ok().flatten();
        dual_res.or(bar_res)
    })
}

/// Root cutting-plane rounds. Returns the model with the cuts that are tight
/// at the final root LP, a warm-start basis, and the sparse non-binding cuts
/// (still globally valid; used in propagation).
#[allow(clippy::type_complexity)]
fn root_cuts(
    model: &Problem,
    opts: &Options,
    params: &LpParams,
    sym: Option<&self::symmetry::Symmetry>,
    iterations: &mut u64,
    sep_out: &mut Option<self::cuts::SepData>,
    warm_out: &mut Option<Vec<St>>,
) -> Result<Option<(Problem, Option<Vec<St>>, Vec<self::cuts::Cut>, Option<self::cuts::SepData>)>, Error> {
    let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
    let obj_vec: Vec<f64> = model.cols.iter().map(|c| c.obj).collect();
    let zero_obj = obj_vec.iter().all(|&c| c == 0.0);
    let obj_step = if !opts.internal.master.allows_linear_dual_reductions() { 0.0 } else { compute_obj_step(model, &is_int) };
    let round_step = |z: f64| -> f64 {
        if obj_step > 0.0 && z.is_finite() {
            let q = z / obj_step;
            (q - 1e-6 * (1.0 + q.abs())).ceil() * obj_step
        } else {
            z
        }
    };
    let m0 = model.num_constrs();
    let n = model.num_vars();
    let mut cuts: Vec<self::cuts::Cut> = Vec::new();
    let mut cut_age: Vec<u8> = Vec::new();
    let mut purged_pool: Vec<self::cuts::Cut> = Vec::new();
    let append_cuts = |w: &mut Problem, added: &[self::cuts::Cut]| {
        for cut in added {
            let mut e = crate::LinExpr::new();
            for &(j, c) in &cut.coefs {
                e.add_term(crate::Var(j), c);
            }
            w.add_constr(e, (cut.rhs, f64::INFINITY));
        }
    };
    let build = |cuts: &[self::cuts::Cut]| {
        let mut w = model.clone();
        append_cuts(&mut w, cuts);
        w
    };
    let mut work = model.clone();
    let base_data = LpData::from_model_scaled(model);
    let mut scaled_cuts: Vec<(Vec<usize>, Vec<f64>, f64)> = Vec::new();
    let mut basis: Option<Vec<St>> = opts.warm_start.as_ref().and_then(|b| b.to_internal(model.num_constrs(), model.num_vars()));
    let mut prev_weights: Option<Vec<f64>> = None;
    let mut first_obj = f64::NAN;
    let mut last_obj = f64::NEG_INFINITY;
    let mut prev_rounded = f64::NEG_INFINITY;
    let mut final_res = None;
    let mut sep = None;
    let mut weak_run = 0usize;
    let mut x_stab: Option<Vec<f64>> = None;
    let t_root_cuts = Instant::now();
    let mut root_cut_budget = f64::INFINITY;
    let internal_cutoff = opts.objective_cutoff.map(|c| base_data.sign * (c - model.obj_offset));
    let max_rounds = if opts.internal.restart_depth > 0 { 15 } else { 60 };
    let use_engine = matches!(params.method, crate::Method::Auto | crate::Method::Barrier | crate::Method::Pdlp);
    for round in 0..max_rounds {
        if params.deadline.is_some_and(|dl| Instant::now() >= dl) || params.interrupted() {
            break;
        }
        if round >= 2 && t_root_cuts.elapsed().as_secs_f64() >= root_cut_budget {
            break;
        }
        let d = if scaled_cuts.is_empty() {
            base_data.clone()
        } else {
            LpData::with_rows(
                &base_data,
                scaled_cuts.iter().map(|(idx, val, rhs)| (idx.as_slice(), val.as_slice(), *rhs, f64::INFINITY)),
            )
        };
        let m = d.m;
        let mut lb = d.lb[m..].to_vec();
        let mut ub = d.ub[m..].to_vec();
        for j in 0..n {
            if is_int[j] {
                lb[j] = (lb[j] - opts.int_tol).ceil();
                ub[j] = (ub[j] + opts.int_tol).floor();
                if lb[j] > ub[j] {
                    return Ok(None);
                }
            }
        }
        let t_lp = Instant::now();
        let can_race = round == 0
            && basis.is_none()
            && m >= 5_000
            && d.vals.len() >= 50_000
            && params.method == crate::Method::Auto
            && params.interrupt.is_none()
            && opts.internal.heuristic_depth == 0
            && crate::lp::resolve_threads(opts.threads) >= 2;
        let (res, mut eng_opt) = if can_race {
            let Some((raced, raced_weights)) = race_root_lp(&d, params, &lb, &ub, iterations) else {
                return Ok(None);
            };
            prev_weights = raced_weights;
            (raced, None)
        } else if use_engine {
            let mut eng = Engine::new(&d, params, LuFactor::new(), Some((&lb, &ub)), basis.as_deref());
            if let Some(w) = prev_weights.take() {
                eng.set_weights_from_vars(&w);
            }
            let status = match eng.run(f64::INFINITY) {
                Ok(s) => s,
                Err(_) => return Ok(None),
            };
            if status != LpStatus::Optimal {
                *iterations += eng.iterations();
                return Ok(None);
            }
            prev_weights = Some(eng.weights_by_var());
            let x_vals: Vec<f64> = (0..m + n).map(|k| eng.value(k)).collect();
            let stat: Vec<St> = (0..m + n).map(|k| eng.status(k)).collect();
            let obj = (0..m + n).map(|k| d.c[k] * x_vals[k]).sum::<f64>();
            let iters = eng.iterations();
            (LpResult { status, obj, x: x_vals, d: Vec::new(), stat, iterations: iters }, Some(eng))
        } else {
            let Ok(res) = solve_lp(&d, params, Some((&lb, &ub)), basis.as_deref(), f64::INFINITY) else {
                return Ok(None); // numerical trouble: skip cuts
            };
            (res, None)
        };
        *iterations += res.iterations;
        if res.status != LpStatus::Optimal {
            return Ok(None);
        }
        let obj = res.obj;
        if round == 0 {
            first_obj = obj;
        }
        let gain = obj - last_obj;
        let total = obj - first_obj;
        final_res = Some((res.stat.clone(), m, ()));
        if opts.verbose {
            let user = |z: f64| d.sign * z + model.obj_offset;
            eprintln!("root lp bound {:+.10e} -> {:+.10e}", user(first_obj), user(obj));
        }
        let rounded = round_step(obj);
        if let Some(cut_z) = internal_cutoff {
            let tol = opts.mip_gap * cut_z.abs().max(1.0) + 1e-6 * (1.0 + cut_z.abs());
            if rounded >= cut_z - tol {
                break;
            }
        }
        // stop when the last few rounds contributed little to the total progress
        let stalled_step = obj_step > 0.0 && rounded <= prev_rounded + 1e-9 * obj_step && gain < 0.02 * obj_step;
        let weak = gain <= 0.003 * total.max(1e-5 * (1.0 + obj.abs())) || stalled_step;
        // With no progress at all yet (degenerate or zero-objective root LPs),
        // keep separating for a short patience window.
        let patience = if zero_obj { 4 } else { 10 };
        let stalled_from_start = total <= 1e-9 * (1.0 + obj.abs());
        weak_run = if weak { weak_run + 1 } else { 0 };
        if round >= 2 && weak_run >= CUT_STALL_ROUNDS && (!stalled_from_start || round >= patience) {
            break;
        }
        if zero_obj && round >= patience {
            break;
        }
        last_obj = obj;
        prev_rounded = rounded;
        let x_model: Vec<f64> = (0..n).map(|j| res.x[m + j] * d.col_scale[j]).collect();
        let lbm: Vec<f64> = (0..n).map(|j| lb[j] * d.col_scale[j]).collect();
        let ubm: Vec<f64> = (0..n).map(|j| ub[j] * d.col_scale[j]).collect();
        let sep = sep.get_or_insert_with(|| self::cuts::SepData::new(model, &lbm, &ubm, params.deadline));
        let lp_time = t_lp.elapsed();
        if round == 0 {
            // Scale root cut budget to the initial LP solve time (with a 1.5s
            // floor when time permits so fast-LP MIPs that gain strongly from
            // cuts are not cut off after 50ms, while `weak_run` still stops
            // stalled root loops within milliseconds).
            let mut b = (50.0 * lp_time.as_secs_f64()).clamp(1.5, 15.0);
            if let Some(tl) = opts.time_limit {
                b = b.min((0.20 * tl.as_secs_f64()).max(0.2));
            }
            root_cut_budget = b;
        }
        let t_sep = Instant::now();
        let mut new = if let Some(eng) = eng_opt.as_mut() {
            self::cuts::separate_with_engine(eng, &d, &lb, &ub, &is_int, &x_model, &work, m0, &lbm, &ubm, sep)
        } else {
            self::cuts::separate(&d, params, &lb, &ub, &res.stat, &is_int, &x_model, &work, m0, &lbm, &ubm, sep)
        };
        drop(eng_opt);
        if let Some(s) = sym {
            new.extend(s.separate_cuts(&x_model));
        }
        // In-out separation (Ben-Ameur & Neto): on zero-objective models or
        // degenerate root plateaus where simplex corners stall, separate
        // combinatorial cuts at a convex combination with the running simplex
        // iterate average to cut deeper into the relative interior of the face.
        match &mut x_stab {
            None => x_stab = Some(x_model.clone()),
            Some(xs) => {
                if zero_obj || (weak_run >= 2 && stalled_from_start) {
                    let x_sep: Vec<f64> = (0..n).map(|j| 0.2 * xs[j] + 0.8 * x_model[j]).collect();
                    let io_cuts = self::cuts::separate_global(sep, round, &is_int, &x_sep, &work, m0, &lbm, &ubm);
                    for mut c in io_cuts {
                        // Re-score violation against the actual LP optimum x_model.
                        let act: f64 = c.coefs.iter().map(|&(j, a)| a * x_model[j]).sum();
                        let norm = c.coefs.iter().map(|&(_, a)| a * a).sum::<f64>().sqrt();
                        if norm > 1e-12 {
                            let eff = (c.rhs - act) / norm;
                            if eff > 1e-4 {
                                c.efficacy = eff;
                                new.push(c);
                            }
                        }
                    }
                }
                for j in 0..n {
                    xs[j] = 0.5 * xs[j] + 0.5 * x_model[j];
                }
            }
        }
        let sep_time = t_sep.elapsed();
        let new = self::cuts::select(new, n, model.num_nonzeros(), 300, &obj_vec, &is_int, None, 0.90);
        if new.is_empty() {
            break;
        }
        if opts.verbose {
            eprintln!("cuts round {round}: bound {obj:+.10e}, +{} cuts (lp {lp_time:.1?}, sep {sep_time:.1?})", new.len());
        }
        // Age and purge cuts that have been basic (inactive) for 3 consecutive
        // root LP rounds so the LP and `work` stay compact across rounds; purged
        // cuts are moved to `purged_pool` for post-root propagation/pooling.
        let n_active = cuts.len();
        for k in 0..n_active {
            if res.stat[m0 + k] == St::Basic {
                cut_age[k] = cut_age[k].saturating_add(1);
            } else {
                cut_age[k] = 0;
            }
        }
        let any_purge = cut_age.iter().any(|&a| a >= 3);
        let mut nb = Vec::with_capacity(m + new.len() + n);
        nb.extend_from_slice(&res.stat[..m0]);
        if any_purge {
            let mut next_cuts = Vec::with_capacity(n_active);
            let mut next_scaled = Vec::with_capacity(n_active);
            let mut next_age = Vec::with_capacity(n_active);
            let mut next_w = prev_weights.as_ref().map(|w| {
                let mut v = Vec::with_capacity(w.len() + new.len());
                v.extend_from_slice(&w[..m0]);
                v
            });
            for (k, ((cut, sc), age)) in cuts.into_iter().zip(scaled_cuts).zip(cut_age).enumerate() {
                if age >= 3 {
                    purged_pool.push(cut);
                } else {
                    nb.push(res.stat[m0 + k]);
                    if let (Some(nw), Some(pw)) = (next_w.as_mut(), prev_weights.as_ref()) {
                        nw.push(pw[m0 + k]);
                    }
                    next_cuts.push(cut);
                    next_scaled.push(sc);
                    next_age.push(age);
                }
            }
            cuts = next_cuts;
            scaled_cuts = next_scaled;
            cut_age = next_age;
            if let (Some(mut nw), Some(pw)) = (next_w, prev_weights.as_ref()) {
                nw.extend(std::iter::repeat_n(1.0, new.len()));
                nw.extend_from_slice(&pw[m..]);
                prev_weights = Some(nw);
            }
            let mut kept_stat = nb.clone();
            kept_stat.extend_from_slice(&res.stat[m..]);
            final_res = Some((kept_stat, m0 + cuts.len(), ()));
            work = build(&cuts);
        } else {
            nb.extend_from_slice(&res.stat[m0..m]);
            if let Some(w) = prev_weights.as_mut() {
                w.splice(m..m, std::iter::repeat_n(1.0, new.len()));
            }
        }
        nb.extend(std::iter::repeat_n(St::Basic, new.len()));
        nb.extend_from_slice(&res.stat[m..]);
        basis = Some(nb);
        for cut in &new {
            let mut idx = Vec::with_capacity(cut.coefs.len());
            let mut val = Vec::with_capacity(cut.coefs.len());
            let mut amax = 0.0f64;
            for &(j, c) in &cut.coefs {
                let s = c * base_data.col_scale[j];
                idx.push(j);
                val.push(s);
                amax = amax.max(s.abs());
            }
            let scale = if amax > 0.0 { 1.0 / amax } else { 1.0 };
            for v in &mut val {
                *v *= scale;
            }
            scaled_cuts.push((idx, val, cut.rhs * scale));
        }
        append_cuts(&mut work, &new);
        cut_age.extend(std::iter::repeat_n(0u8, new.len()));
        cuts.extend(new);
    }
    // Keep only the cuts that are tight (non-basic) at the final root LP;
    // removing basic rows keeps the basis valid while preserving root bound.
    let Some((stat, m, ())) = final_res else {
        *sep_out = sep;
        return Ok(None);
    };
    let ncut_rows = m - m0;
    let tight: Vec<usize> = (0..ncut_rows).filter(|&k| stat[m0 + k] != St::Basic).collect();
    if tight.is_empty() {
        let mut wstat = Vec::with_capacity(m0 + n);
        wstat.extend_from_slice(&stat[..m0]);
        wstat.extend_from_slice(&stat[m..]);
        *warm_out = Some(wstat);
        *sep_out = sep;
        return Ok(None);
    }
    let kept: Vec<self::cuts::Cut> = tight.iter().map(|&k| cuts[k].clone()).collect();
    let mut pool: Vec<self::cuts::Cut> = (0..ncut_rows).filter(|&k| stat[m0 + k] == St::Basic).map(|k| cuts[k].clone()).collect();
    pool.extend(purged_pool);
    let mut nb = stat[..m0].to_vec();
    nb.extend(tight.iter().map(|&k| stat[m0 + k]));
    nb.extend_from_slice(&stat[m..]);
    let basis = Some(nb);
    if opts.verbose {
        eprintln!("cuts: kept {} of {} (tight at the root)", kept.len(), cuts.len());
    }
    Ok(Some((build(&kept), basis, pool, sep)))
}

#[allow(clippy::too_many_arguments)]
fn branch_and_bound(
    model: &Problem,
    orig: &Problem,
    data: &LpData,
    opts: &Options,
    params: &LpParams,
    start: Instant,
    warm: Option<Vec<St>>,
    cut_pool: Vec<self::cuts::Cut>,
    sym: Option<&self::symmetry::Symmetry>,
    sep: Option<self::cuts::SepData>,
    m0: usize,
    root_iterations: u64,
    solve_sub: SubSolver<'_>,
    early: Option<&self::early::Early>,
) -> Result<Outcome, Error> {
    let (m, n) = (data.m, data.n);
    let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
    let mut glb: Vec<f64> = data.lb[m..].to_vec();
    let mut gub: Vec<f64> = data.ub[m..].to_vec();
    for j in 0..n {
        if is_int[j] {
            glb[j] = (glb[j] - opts.int_tol).ceil();
            gub[j] = (gub[j] + opts.int_tol).floor();
            if glb[j] > gub[j] {
                return Ok(Outcome::Infeasible);
            }
        }
    }
    let obj_step = if !opts.internal.master.allows_linear_dual_reductions() { 0.0 } else { compute_obj_step(orig, &is_int) };
    if opts.verbose && obj_step > 0.0 {
        eprintln!("objective granularity: {obj_step}");
    }
    let (is_int_root, glb_root, gub_root) = (is_int.clone(), glb.clone(), gub.clone());
    let threads = crate::time::worker_threads(opts.threads, 16).max(1);
    // with a parallel tree search, node LPs must not spawn helper threads
    let node_params = LpParams { threads: if threads > 1 { 1 } else { params.threads }, ..params.clone() };
    let params = &node_params;
    // Separation at tree nodes (globally valid families, global bounds).
    let cut_cfg = NodeCutCfg::from_env();
    let node_cuts = opts.cuts && opts.internal.heuristic_depth == 0 && (cut_cfg.depth > 0 || cut_cfg.freq > 0);
    let sep = node_cuts.then(|| {
        sep.unwrap_or_else(|| {
            let lbm: Vec<f64> = (0..n).map(|j| glb_root[j] * data.col_scale[j]).collect();
            let ubm: Vec<f64> = (0..n).map(|j| gub_root[j] * data.col_scale[j]).collect();
            self::cuts::SepData::new(model, &lbm, &ubm, params.deadline)
        })
    });
    let mut down_locks = vec![0u32; n];
    let mut up_locks = vec![0u32; n];
    for j in 0..n {
        for p in data.col_start[j]..data.col_start[j + 1] {
            let (i, a) = (data.row_idx[p], data.vals[p]);
            if (a > 0.0 && data.lb[i].is_finite()) || (a < 0.0 && data.ub[i].is_finite()) {
                down_locks[j] += 1;
            }
            if (a > 0.0 && data.ub[i].is_finite()) || (a < 0.0 && data.lb[i].is_finite()) {
                up_locks[j] += 1;
            }
        }
    }
    let ctx = Ctx {
        model,
        orig,
        data,
        opts,
        params,
        solve_sub,
        start,
        m,
        n,
        int_cols: (0..n).filter(|&j| is_int[j]).collect(),
        branch_cols: (0..n).filter(|&j| orig.cols[j].integer).collect(),
        down_locks,
        up_locks,
        is_int,
        zero_obj: model.cols.iter().all(|c| c.obj == 0.0),
        obj_vec: model.cols.iter().map(|c| c.obj).collect(),
        obj_step,
        sym,
        sep,
        m0,
        root_iterations,
        cut_cfg,
        debug_x: if opts.internal.heuristic_depth == 0 { load_debug_solution(opts, data) } else { None },
        early,
    };
    let mut pool = Pool {
        heap: BinaryHeap::new(),
        stack: Vec::new(),
        depth_first: opts.node_selection == NodeSelection::DepthFirst,
        active: 0,
        done: false,
    };
    pool.push(Node {
        id: 0,
        changes: None,
        basis: warm.map(std::sync::Arc::new),
        cuts: Default::default(),
        bound: f64::NEG_INFINITY,
        depth: 0,
        branch: None,
        ntight: 0,
    });
    let mut cpool = CutPool::default();
    if ctx.sep.is_some() {
        for c in &cut_pool {
            cpool.add(c, &data.col_scale);
        }
    }
    let init_conflicts: Vec<std::sync::Arc<Conflict>> = cut_pool
        .into_iter()
        .filter(|c| c.coefs.len() <= 20)
        .map(|c| {
            std::sync::Arc::new(Conflict {
                // model space -> internal: x_model = s_j * x_internal
                idx: c.coefs.iter().map(|&(j, _)| j).collect(),
                val: c.coefs.iter().map(|&(j, v)| v * data.col_scale[j]).collect(),
                lo: c.rhs,
                hi: f64::INFINITY,
            })
        })
        .collect();
    let init_conflicts_end = init_conflicts.len() as u64;
    let init_clauses: Vec<std::sync::Arc<Clause>> = {
        let mut init_clauses = Vec::new();
        if let Some(sep) = &ctx.sep {
            const MAX_PROBING_CLAUSES: usize = 2048;
            let neg_lit = |l: usize| -> (u32, bool, f64) {
                let j = (l / 2) as u32;
                if l.is_multiple_of(2) { (j, false, 0.0) } else { (j, true, 1.0) }
            };
            // Prioritize conflicts involving higher-degree literals when capping.
            let mut deg = vec![0u32; 2 * n];
            for &(p, q) in &sep.probing_conflicts {
                if p < 2 * n && q < 2 * n {
                    deg[p] += 1;
                    deg[q] += 1;
                }
            }
            let mut pairs: Vec<(usize, usize)> = sep
                .probing_conflicts
                .iter()
                .copied()
                .filter(|&(p, q)| {
                    let (jp, jq) = (p / 2, q / 2);
                    jp < n
                        && jq < n
                        && jp != jq
                        && ctx.is_int[jp]
                        && ctx.is_int[jq]
                        && glb_root[jp] == 0.0
                        && gub_root[jp] == 1.0
                        && glb_root[jq] == 0.0
                        && gub_root[jq] == 1.0
                })
                .collect();
            if pairs.len() > MAX_PROBING_CLAUSES {
                pairs.sort_by(|&(p1, q1), &(p2, q2)| (deg[p2] + deg[q2]).cmp(&(deg[p1] + deg[q1])));
                pairs.truncate(MAX_PROBING_CLAUSES);
            }
            init_clauses.reserve(pairs.len());
            for (p, q) in pairs {
                init_clauses.push(std::sync::Arc::new(Clause { lits: vec![neg_lit(p), neg_lit(q)] }));
            }
        }
        init_clauses
    };
    let init_clauses_end = init_clauses.len() as u64;
    let init_z = opts.objective_cutoff.map_or(f64::INFINITY, |c| data.sign * (c - model.obj_offset));
    let sh = Shared {
        pool: Mutex::new(pool),
        cv: Condvar::new(),
        incumbent: Mutex::new(None),
        sol_pool: Mutex::new(Vec::new()),
        z_prune: AtomicU64::new(init_z.to_bits()),
        // an objective cutoff (MIP start) acts as the initial incumbent value
        z_inc: AtomicU64::new(init_z.to_bits()),
        pruned_bound: AtomicU64::new(f64::INFINITY.to_bits()),
        bounds: RwLock::new((glb, gub)),
        pc: Mutex::new(Pc::new(n, sym.map(|s| s.orbit_of()))),
        root: Mutex::new(None),
        nodes: AtomicU64::new(0),
        iterations: AtomicU64::new(root_iterations),
        stop: Mutex::new(None),
        stopping: AtomicBool::new(false),
        early: Mutex::new(None),
        held: (0..threads).map(|_| AtomicU64::new(f64::INFINITY.to_bits())).collect(),
        last_report: AtomicU64::new(0),
        finished: AtomicBool::new(false),
        restart: AtomicBool::new(false),
        next_id: AtomicU64::new(1),
        initially_fixed: (0..n).filter(|&j| is_int_root[j] && glb_root[j] == gub_root[j]).count(),
        cut_pool: RwLock::new(cpool),
        next_local_cut_id: std::sync::atomic::AtomicU32::new(1u32 << 31),
        sep_nanos: AtomicU64::new(0),
        sep_rounds: AtomicU64::new(0),
        sep_calls: AtomicU64::new(0),
        sep_added: AtomicU64::new(0),
        sep_iters: AtomicU64::new(0),
        cut_gain: Mutex::new((0, 0.0)),
        alns_turn: std::sync::atomic::AtomicUsize::new(0),
        alns_calls: Default::default(),
        alns_hits: Default::default(),
        last_inc_nodes: AtomicU64::new(0),
        sb_iters: AtomicU64::new(0),
        ev: Default::default(),
        heur: Default::default(),
        conflicts: RwLock::new(Log::new(init_conflicts)),
        conflicts_end: AtomicU64::new(init_conflicts_end),
        clauses: RwLock::new(Log::new(init_clauses)),
        clauses_end: AtomicU64::new(init_clauses_end),
        cutoff_proofs: (cutoff_proofs() || recording()) && opts.pool_limit <= 1,
        #[cfg(test)]
        learned: LEARNED.with(|l| l.borrow().is_some()).then(Default::default),
        #[cfg(test)]
        trace: TLA_TRACE.with(|t| t.borrow().is_some()).then(Default::default),
    };
    let run_worker = |id: usize| {
        let _stop_on_panic = StopOnPanic(&sh);
        let eng = Engine::new_for_mip(ctx.data, ctx.params, LuFactor::new(), None);
        let mut w = Worker {
            c: &ctx,
            sh: &sh,
            id,
            eng,
            cur: std::sync::Arc::new(ctx.data.clone()),
            active: Default::default(),
            slack_age: Vec::new(),
            dive_iterations: 0,
            rins_interval: 200,
            local_nodes: 0,
            found: 0,
            trail: Trail::default(),
            ix: PropIndex::default(),
            sep_round: 0,
            sep_time: 0.0,
            cut_skipped: 0,
            lb0: vec![0.0; ctx.n],
            ub0: vec![0.0; ctx.n],
            plb: vec![0.0; ctx.n],
            pub_: vec![0.0; ctx.n],
            sb_trail: Trail::default(),
        };
        w.run();
    };
    if threads <= 1 {
        run_worker(0);
    } else {
        std::thread::scope(|scope| {
            for id in 0..threads {
                scope.spawn(move || run_worker(id));
            }
        });
    }

    #[cfg(test)]
    if let Some(r) = &sh.learned {
        let items = std::mem::take(&mut *r.lock().unwrap());
        let run = LearnedRun { model: model.clone(), col_scale: data.col_scale.clone(), c: data.c[m..].to_vec(), items };
        LEARNED.with(|l| l.borrow_mut().as_mut().unwrap().push(run));
    }
    #[cfg(test)]
    if let Some(t) = &sh.trace {
        let lines = std::mem::take(&mut *t.lock().unwrap());
        TLA_TRACE.with(|tr| tr.borrow_mut().as_mut().unwrap().push(lines));
    }
    if opts.verbose && ctx.sep.is_some() {
        eprintln!(
            "node cuts: {} nodes, {} rounds, {} cuts added, {:.2}s, pool {} cuts, {} sep its, {} sb its",
            sh.sep_calls.load(AO::Relaxed),
            sh.sep_rounds.load(AO::Relaxed),
            sh.sep_added.load(AO::Relaxed),
            sh.sep_nanos.load(AO::Relaxed) as f64 * 1e-9,
            sh.cut_pool.read().unwrap().len(),
            sh.sep_iters.load(AO::Relaxed),
            sh.sb_iters.load(AO::Relaxed)
        );
    }
    if opts.verbose {
        let ev: Vec<String> = (0..EV_COUNT).map(|k| format!("{} {}", EV_NAMES[k], sh.ev[k].load(AO::Relaxed))).collect();
        eprintln!(
            "search: nodes {}, {}, conflict pool {}, clause pool {}",
            sh.nodes.load(AO::Relaxed),
            ev.join(", "),
            sh.conflicts.read().unwrap().len(),
            sh.clauses.read().unwrap().len()
        );
        eprintln!("{}", sh.heur.summary());
    }
    if let Some(r) = sh.early.lock().unwrap().take() {
        return match r {
            Ok(Outcome::Unbounded) => unbounded_or_infeasible(model, data, opts, params, start, solve_sub),
            other => other,
        };
    }
    if sh.restart.load(AO::SeqCst) {
        return restart(&ctx, &sh);
    }
    let z_inc = f64::from_bits(sh.z_inc.load(AO::SeqCst));
    let pruned_min = f64::from_bits(sh.pruned_bound.load(AO::SeqCst));
    let incumbent = sh.incumbent.lock().unwrap().clone();
    let raw_pool = sh.sol_pool.lock().unwrap().clone();
    let stats = Stats { iterations: sh.iterations.load(AO::SeqCst), nodes: sh.nodes.load(AO::SeqCst), ..Stats::default() };
    let make = |x: &[f64], bound: f64| make_solution_with_pool(&ctx, x, &raw_pool, bound, &stats);
    let tf = crate::solution::ObjTransform::of(ctx.model);
    if let Some(limit) = *sh.stop.lock().unwrap() {
        let bound = sh.pool.lock().unwrap().min_bound().min(pruned_min).min(z_inc);
        if let Some(slot) = &opts.internal.best_bound_out {
            slot.store(tf.min_to_user(bound).to_bits(), AO::SeqCst);
        }
        return Ok(Outcome::Stopped { limit, best: incumbent.as_deref().map(|x| make(x, bound)) });
    }
    let proven = pruned_min.min(z_inc);
    if incumbent.is_none()
        && let Some(slot) = &opts.internal.best_bound_out
    {
        slot.store(tf.min_to_user(proven).to_bits(), AO::SeqCst);
    }
    Ok(match incumbent {
        Some(x) => Outcome::Optimal(make(&x, proven)),
        None => Outcome::Infeasible,
    })
}

/// Maximum root restarts per solve when global bound tightenings fix a
/// substantial fraction of integer columns.
const MAX_RESTARTS: u8 = 1;

/// Solve again from scratch on the model with the tightened global bounds,
/// starting from the incumbent.
fn restart(c: &Ctx, sh: &Shared) -> Result<Outcome, Error> {
    let mut sub = c.searched_model();
    {
        let b = sh.bounds.read().unwrap();
        for j in 0..c.n {
            let s = c.data.col_scale[j];
            let (l, u) = (b.0[j] * s, b.1[j] * s);
            if l <= u {
                sub.set_bounds(crate::Var(j), (l, u));
            }
        }
    }
    let (nodes, iterations) = (sh.nodes.load(AO::SeqCst), sh.iterations.load(AO::SeqCst));
    let z_inc = f64::from_bits(sh.z_inc.load(AO::SeqCst));
    let incumbent = sh.incumbent.lock().unwrap().clone();
    let time_limit = c.params.deadline.map(|d| d.saturating_duration_since(Instant::now()));
    let node_limit = c.opts.node_limit.map(|l| l.saturating_sub(nodes));
    let iteration_limit = c.opts.iteration_limit.map(|l| l.saturating_sub(iterations));
    let tf = crate::solution::ObjTransform::of(c.model);
    let objective_cutoff = if incumbent.is_some() && z_inc.is_finite() {
        let inc_obj = tf.min_to_user(z_inc);
        Some(opts_clamp_cutoff(tf, c.opts.objective_cutoff, inc_obj))
    } else {
        c.opts.objective_cutoff
    };
    let pruned_before = f64::from_bits(sh.pruned_bound.load(AO::SeqCst));
    let sub_bound_slot = std::sync::Arc::new(AtomicU64::new(tf.empty_pruned_user_bound().to_bits()));
    let opts = Options {
        mip_start: None,
        warm_start: None,
        objective_cutoff,
        time_limit,
        node_limit,
        iteration_limit,
        internal: Internal {
            restart_depth: c.opts.internal.restart_depth + 1,
            best_bound_out: Some(sub_bound_slot.clone()),
            ..c.opts.internal.clone()
        },
        ..c.opts.clone()
    };
    let make_inc = |bound: f64| {
        let stats = Stats { iterations, nodes, ..Stats::default() };
        incumbent.as_deref().map(|x| make_solution(c, x, bound, &stats))
    };
    // report activities for the original model's rows, and the work before
    // the restart with the work after it; keep the saved incumbent if it is
    // better than the restarted solve's solution
    let fix = |mut sol: Solution, optimal: bool| {
        sol.stats.nodes += nodes;
        sol.stats.iterations += iterations;
        let sol = Solution { objective: c.orig.eval_objective(&sol.x), activities: c.orig.eval_activities(&sol.x), ..sol };
        if let Some(inc) = incumbent.as_deref() {
            let inc_sol = make_solution(c, inc, z_inc, &sol.stats);
            if tf.better_user(inc_sol.objective, sol.objective) {
                if optimal {
                    return inc_sol;
                }
                let mut stats = sol.stats;
                stats.best_bound = tf.clamp_bound_to_incumbent(stats.best_bound, inc_sol.objective);
                stats.solve_time = c.start.elapsed();
                return Solution { stats, ..inc_sol };
            }
        }
        sol
    };
    // sh.bounds may include cutoff-derived deductions that exclude the saved
    // incumbent, so Infeasible on the tightened subproblem proves the saved
    // incumbent is optimal.
    Ok(match (c.solve_sub)(&sub, &opts)? {
        Outcome::Optimal(sol) => Outcome::Optimal(fix(sol, true)),
        Outcome::Stopped { limit, best } => {
            let best = match best {
                Some(sol) => Some(fix(sol, false)),
                None => {
                    let sub_u = f64::from_bits(sub_bound_slot.load(AO::SeqCst));
                    let sub_int = tf.user_to_min(sub_u);
                    let bound = sh.pool.lock().unwrap().min_bound().min(pruned_before).min(sub_int).min(z_inc);
                    if let Some(slot) = &c.opts.internal.best_bound_out {
                        slot.store(tf.min_to_user(bound).to_bits(), AO::SeqCst);
                    }
                    make_inc(bound)
                }
            };
            Outcome::Stopped { limit, best }
        }
        Outcome::Infeasible => {
            let sub_u = f64::from_bits(sub_bound_slot.load(AO::SeqCst));
            let sub_int = tf.user_to_min(sub_u);
            let bound = pruned_before.min(sub_int).min(z_inc);
            match make_inc(bound) {
                Some(sol) => Outcome::Optimal(sol),
                None => {
                    if let Some(slot) = &c.opts.internal.best_bound_out {
                        slot.store(tf.min_to_user(bound).to_bits(), AO::SeqCst);
                    }
                    Outcome::Infeasible
                }
            }
        }
        other => other,
    })
}

fn opts_clamp_cutoff(tf: crate::solution::ObjTransform, user_cutoff: Option<f64>, inc_obj: f64) -> f64 {
    match user_cutoff {
        Some(uc) => tf.clamp_bound_to_incumbent(uc, inc_obj),
        None => inc_obj,
    }
}

fn make_solution(c: &Ctx, x_int: &[f64], bound: f64, stats: &Stats) -> Solution {
    make_solution_with_pool(c, x_int, &[], bound, stats)
}

fn make_solution_with_pool(c: &Ctx, x_int: &[f64], raw_pool: &[(f64, Vec<f64>)], bound: f64, stats: &Stats) -> Solution {
    let x: Vec<f64> = (0..c.n).map(|j| x_int[j] * c.data.col_scale[j]).collect();
    let x = polish(c, x);
    let objective = c.orig.eval_objective(&x);
    let tf = crate::solution::ObjTransform::of(c.orig);
    let mut pool: Vec<(f64, Vec<f64>)> = Vec::with_capacity(raw_pool.len().max(1));
    pool.push((objective, x.clone()));
    if c.opts.pool_limit > 1 {
        for (_, xp_int) in raw_pool {
            let xm: Vec<f64> = (0..c.n).map(|j| xp_int[j] * c.data.col_scale[j]).collect();
            let xp = polish(c, xm);
            let dup = pool.iter().any(|(_, y)| xp.iter().zip(y).all(|(a, b)| (a - b).abs() <= 1e-5));
            if !dup {
                pool.push((c.orig.eval_objective(&xp), xp));
            }
        }
        pool.sort_by(|a, b| tf.user_to_min(a.0).total_cmp(&tf.user_to_min(b.0)));
        pool.truncate(c.opts.pool_limit);
    }
    let mut stats = stats.clone();
    stats.best_bound = crate::solution::ObjTransform::of(c.model).min_to_user(bound);
    stats.solve_time = c.start.elapsed();
    Solution {
        objective,
        activities: c.orig.eval_activities(&x),
        x,
        duals: None,
        reduced_costs: None,
        basis: None,
        stats,
        certified: None,
        pool,
    }
}

/// Clean a MIP solution of tolerance noise: integer columns are rounded
/// exactly, and the continuous columns are recomputed by the LP over the
/// original model with the integers fixed (so equations hold to machine
/// precision instead of to the feasibility tolerance). Keeps `x` if that
/// LP does not solve to optimality, and keeps it unrounded as well when rounding
/// breaks a row (an integer within its tolerance of zero under a big-M).
fn polish(c: &Ctx, x: Vec<f64>) -> Vec<f64> {
    let orig = c.orig;
    if orig.num_vars() != x.len() {
        return x;
    }
    let mut rounded = x.clone();
    let mut continuous = false;
    for v in orig.vars() {
        if orig.is_integer(v) {
            rounded[v.index()] = x[v.index()].round();
        } else {
            continuous = true;
        }
    }
    if !continuous {
        return rounded;
    }
    let holds = |p: &[f64]| {
        let act = orig.eval_activities(p);
        orig.constrs().all(|r| {
            let (l, u) = orig.constr_bounds(r);
            let a = act[r.index()];
            let tol = 1e-6 * (1.0 + a.abs());
            a >= l - tol && a <= u + tol
        })
    };
    let fallback = |rounded: Vec<f64>| if holds(&rounded) { rounded } else { x.clone() };
    if c.opts.internal.heuristic_depth > 0 || !c.opts.internal.master.allows_linear_dual_reductions() {
        return fallback(rounded);
    }
    let mut fixed = orig.clone();
    for v in orig.vars() {
        if orig.is_integer(v) {
            fixed.set_bounds(v, rounded[v.index()]);
        }
    }
    let opts = c.opts.for_fixed_int_polish();
    match (c.solve_sub)(&fixed, &opts) {
        Ok(Outcome::Optimal(sol)) => sol.values().to_vec(),
        _ => fallback(rounded),
    }
}

impl<'a> Worker<'a> {
    fn ev(&self, e: Ev) {
        self.sh.ev[e as usize].fetch_add(1, AO::Relaxed);
    }

    fn z_inc(&self) -> f64 {
        f64::from_bits(self.sh.z_inc.load(AO::Relaxed))
    }

    fn z_prune(&self) -> f64 {
        if self.opts.pool_limit <= 1 || self.opts.internal.heuristic_depth > 0 {
            self.z_inc()
        } else {
            f64::from_bits(self.sh.z_prune.load(AO::Relaxed))
        }
    }

    fn has_incumbent(&self) -> bool {
        self.z_inc().is_finite()
    }

    fn new_id(&self) -> u64 {
        self.sh.next_id.fetch_add(1, AO::Relaxed)
    }

    /// Record a branching for a certificate (see `Internal::tree`).
    fn record_split(&self, b: TreeSplit) {
        if let Some(t) = &self.opts.internal.tree {
            t.lock().unwrap().push(b);
        }
    }

    fn prune_tol(&self) -> f64 {
        let z = self.z_prune();
        let zu = self.to_user(z).abs();
        (self.opts.mip_gap * zu).max(1e-9 * (1.0 + z.abs().max(zu)))
    }

    /// Round a valid LP lower bound up to the next multiple of `obj_step`.
    #[inline]
    fn round_bound(&self, z: f64) -> f64 {
        if self.obj_step > 0.0 && z.is_finite() {
            let q = z / self.obj_step;
            (q - 1e-6 * (1.0 + q.abs())).ceil() * self.obj_step
        } else {
            z
        }
    }

    fn cutoff(&self) -> f64 {
        // A finite cutoff also disables cost perturbation, which keeps the
        // dual objective a valid bound at every iteration.
        let z = self.z_prune();
        if !z.is_finite() {
            return f64::MAX;
        }
        let mut c = z - self.prune_tol();
        if self.obj_step > 0.0 {
            let s = self.obj_step;
            let best_below = ((c / s) + 1e-6 * (1.0 + (c / s).abs())).floor() * s;
            // Allow LP values slightly above `best_below` to be cut off immediately.
            let tol = 1e-6 * (s + c.abs());
            if best_below + tol < c {
                c = best_below + tol;
            }
        }
        c
    }

    /// With 4 or more workers, the last one skips symmetry propagation while
    /// searching for an initial incumbent (once a tight incumbent is found,
    /// all workers enforce symmetry so the free worker does not repopulate
    /// symmetric subtrees in the shared pool).
    fn free_worker(&self) -> bool {
        let workers = self.sh.held.len();
        workers >= 4 && self.id == workers - 1 && !self.has_incumbent()
    }

    fn timed_out(&self) -> bool {
        self.params.deadline.is_some_and(|d| Instant::now() >= d) || self.params.interrupted()
    }

    fn lp(&mut self, lb: &[f64], ub: &[f64], basis: Option<&[St]>, iter_limit: Option<u64>) -> Result<LpResult, Error> {
        self.lp_with_cutoff(lb, ub, basis, iter_limit, self.cutoff())
    }

    fn lp_uncutoff(&mut self, lb: &[f64], ub: &[f64], basis: Option<&[St]>) -> Result<LpResult, Error> {
        self.lp_with_cutoff(lb, ub, basis, None, f64::INFINITY)
    }

    fn lp_with_cutoff(
        &mut self,
        lb: &[f64],
        ub: &[f64],
        basis: Option<&[St]>,
        iter_limit: Option<u64>,
        cutoff: f64,
    ) -> Result<LpResult, Error> {
        let left = self.params.iteration_limit.saturating_sub(self.sh.iterations.load(AO::Relaxed));
        let limit = iter_limit.map_or(left, |l| l.min(left));
        let first = self.eng.iterations();
        // iterations of the solves before the last, which its result does not count
        let mut earlier = 0;
        let mut solved = self.eng.resolve(lb, ub, basis, cutoff, limit);
        // A row that scaling shrank is held to its tolerance on the scaled row, which
        // in the model's own units can be a whole unit: a point the incumbent check
        // then rejects. A node whose solution is integral, and so a candidate, is
        // solved again, from where it is, with those rows held to the tolerance in
        // their own units. Only those: elsewhere the looser rows cost nothing but a
        // slightly different search. That asks the simplex for more digits than it
        // may manage, so the re-solve is short and the tolerances are given back
        // after it; if it fails, the node gets the ordinary solve.
        if matches!(solved, Ok(LpStatus::Optimal)) && self.fractional(&self.eng.values()[self.cur.m..]).is_empty() {
            let held = self.eng.hold_unscaled();
            if !held.is_empty() {
                earlier = self.eng.iterations() - first;
                let cap = limit.saturating_sub(earlier).min(1000 + self.cur.m as u64);
                let again = self.eng.resolve(lb, ub, None, cutoff, cap);
                self.eng.release(&held);
                if matches!(again, Ok(LpStatus::Optimal)) {
                    solved = again;
                } else {
                    earlier = self.eng.iterations() - first;
                    solved = self.eng.resolve(lb, ub, None, cutoff, limit.saturating_sub(earlier));
                }
            }
        }
        let r = match solved {
            Ok(status) => self.eng.result(status),
            Err(Stop::IterationLimit) => self.eng.result(LpStatus::IterationLimit),
            Err(Stop::TimeLimit) => self.eng.result(LpStatus::TimeLimit),
            Err(Stop::Numerical) => {
                // fall back to a fresh one-shot solve, then to the slack basis
                let mut p = self.params.clone();
                p.iteration_limit = limit;
                match solve_lp(&self.cur, &p, Some((lb, ub)), basis, cutoff) {
                    Ok(r) => r,
                    Err(_) => solve_lp(&self.cur, &p, Some((lb, ub)), None, cutoff)?,
                }
            }
        };
        let r = LpResult { iterations: r.iterations + earlier, ..r };
        self.sh.iterations.fetch_add(r.iterations, AO::Relaxed);
        Ok(r)
    }

    fn to_user(&self, z: f64) -> f64 {
        crate::solution::ObjTransform::of(self.model).min_to_user(z)
    }

    fn internal_obj(&self, x: &[f64]) -> f64 {
        let mut z = crate::accum::Sum::default();
        for (&cost, &value) in self.data.c[self.m..].iter().zip(x) {
            z.product(cost, value);
        }
        z.value()
    }

    fn fractional(&self, x: &[f64]) -> Vec<usize> {
        let mut frac = Vec::new();
        let mut near = false;
        for &j in &self.branch_cols {
            let distance = (x[j] - x[j].round()).abs();
            if distance > self.opts.int_tol {
                frac.push(j);
            } else if distance > self.opts.primal_tol {
                near = true;
            }
        }
        // A distance within the integer tolerance can still move a row
        // outside its primal tolerance. Branch instead of accepting that point.
        if frac.is_empty() && near {
            let mut rounded = x.to_vec();
            for &j in &self.branch_cols {
                rounded[j] = x[j].round();
            }
            if !self.rounded_feasible(&rounded, self.m) {
                frac.extend(self.branch_cols.iter().copied().filter(|&j| (x[j] - rounded[j]).abs() > self.opts.primal_tol));
            }
        }
        frac
    }

    // ----- domain propagation -------------------------------------------------------
}

/// The LP relaxation is unbounded, so the MIP is either unbounded or
/// infeasible (for rational data). Decide by searching for any integer
/// feasible point with a zero objective.
fn unbounded_or_infeasible(
    model: &Problem,
    data: &LpData,
    opts: &Options,
    params: &LpParams,
    start: Instant,
    solve_sub: SubSolver<'_>,
) -> Result<Outcome, Error> {
    let mut feas_model = model.clone();
    feas_model.obj_offset = 0.0;
    for col in &mut feas_model.cols {
        col.obj = 0.0;
    }
    let mut feas = data.clone();
    feas.c.fill(0.0);
    let feas_opts = opts.for_feasibility_check(opts.time_limit);
    Ok(match solve(&feas_model, &feas, &feas_opts, params, start, solve_sub)? {
        Outcome::Optimal(_) => Outcome::Unbounded,
        Outcome::Infeasible => Outcome::Infeasible,
        Outcome::Unbounded => unreachable!("zero objective cannot be unbounded"),
        Outcome::Stopped { limit, .. } => Outcome::Stopped { limit, best: None },
    })
}

#[cfg(test)]
mod tla_tests {
    use super::TLA_TRACE;
    use crate::mip::cuts::tests::{Rng, structured_mip};
    use crate::{Options, Outcome};

    #[test]
    fn parallel_bnb_trace_conforms_to_tla_spec() {
        let mut rng = Rng(0x517cc1b727220a95);
        // Solve a multi-threaded MIP to optimality and another with a tight node limit
        let m_opt = structured_mip(&mut rng, 0);
        let m_lim = structured_mip(&mut rng, 1);

        TLA_TRACE.with(|t| *t.borrow_mut() = Some(Vec::new()));
        let opts_opt = Options { threads: 4, presolve: false, cuts: false, ..Options::default() };
        let res_opt = m_opt.solve(&opts_opt).unwrap();
        assert!(matches!(res_opt, Outcome::Optimal(_) | Outcome::Infeasible));

        let opts_lim = Options { threads: 4, presolve: false, cuts: false, node_limit: Some(5), ..Options::default() };
        let _ = m_lim.solve(&opts_lim).unwrap();

        let traces = TLA_TRACE.with(|t| t.borrow_mut().take().unwrap());
        assert!(traces.len() >= 2, "expected at least 2 recorded traces");
        for lines in &traces {
            assert!(!lines.is_empty(), "recorded trace should be non-empty");
        }

        // If `everystate` is installed, verify every recorded trace conforms to
        // `specs/ParallelBnBTrace.tla` and satisfies all safety invariants.
        if std::process::Command::new("everystate").arg("--help").output().is_err() {
            return;
        }
        let spec = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("specs/ParallelBnBTrace.tla");
        if !spec.exists() {
            return;
        }
        for (idx, lines) in traces.iter().enumerate() {
            let path = std::env::temp_dir().join(format!("feasible-tla-trace-{}-{idx}.jsonl", std::process::id()));
            std::fs::write(&path, lines.join("\n") + "\n").unwrap();
            let out = std::process::Command::new("everystate")
                .args(["conform", "-hidden", "1", "-trace"])
                .arg(&path)
                .arg(&spec)
                .output()
                .expect("failed to run everystate conform");
            let _ = std::fs::remove_file(&path);
            assert!(
                out.status.success(),
                "trace {idx} failed everystate conform (status {:?}):\nstdout: {}\nstderr: {}",
                out.status.code(),
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
        }
    }
}
