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

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AO};
use std::sync::{Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use crate::engine::{Engine, Stop};
use crate::lpdata::LpData;
use crate::lu::LuFactor;
use crate::model::Model;
use crate::simplex::{LpParams, LpResult, LpStatus, solve_lp};
use crate::solution::{BasisStatus as St, Branching, Limit, NodeSelection, Options, Outcome, Solution, SolveError, Stats};
use crate::solve::internal_basis;

/// Branching observations before a pseudocost is trusted.
const RELIABILITY: u32 = 4;
/// Maximum strong-branching candidates per node (16 hurt air05 in an A/B
/// run; 8 was best in the earlier tuning sweep).
const SB_CANDIDATES: usize = 8;
/// Look-ahead: stop strong branching after this many consecutive candidates
/// without improving the best score (Achterberg, Koch & Martin 2005).
const SB_LOOKAHEAD: usize = 8;

/// Branching decisions from the root as a shared linked list (siblings
/// share their common prefix): `(col, lb, ub)` to intersect with the global
/// bounds; propagation re-derives the implied bounds.
struct Path {
    bound: (usize, f64, f64),
    parent: Option<std::sync::Arc<Path>>,
}

/// Maximum number of stored conflict constraints.
const MAX_CONFLICTS: usize = 5000;

/// A globally valid constraint `lo <= sum coefs x <= hi` (internal space)
/// derived from an infeasibility proof.
struct Conflict {
    idx: Vec<usize>,
    val: Vec<f64>,
    lo: f64,
    hi: f64,
}

/// A globally valid cut `sum val x[idx] >= lo` over internal (scaled)
/// columns, normalized to a largest coefficient of about 1.
struct PoolCut {
    id: u32,
    hash: u64,
    idx: Vec<usize>,
    val: Vec<f64>,
    lo: f64,
    norm: f64,
    /// Pool scans since the cut was last violated.
    age: std::sync::atomic::AtomicU32,
}

impl PoolCut {
    /// Relative violation by `x` (internal column values).
    fn efficacy(&self, x: &[f64]) -> f64 {
        let act: f64 = self.idx.iter().zip(&self.val).map(|(&j, &a)| a * x[j]).sum();
        (self.lo - act) / self.norm
    }
}

type CutRef = std::sync::Arc<PoolCut>;

/// Global cut pool, deduplicated. Workers add pool cuts to their node LPs
/// when violated and drop them again when they stay slack; cuts that have
/// not been violated for a long time leave the pool (LPs and stored nodes
/// that use them keep them alive) (Achterberg 2007, ch. 8).
#[derive(Default)]
struct CutPool {
    cuts: Vec<CutRef>,
    seen: std::collections::HashSet<u64>,
    next_id: u32,
}

/// Maximum number of cuts in the global pool.
const MAX_POOL_CUTS: usize = 5000;
/// Pool scans without violation after which a cut leaves the pool.
const POOL_AGE_LIMIT: u32 = 200;

impl CutPool {
    /// Add a model-space cut (`sum a x_model >= rhs`); returns it, or `None`
    /// if it is a duplicate or numerically unsafe.
    fn add(&mut self, cut: &crate::cuts::Cut, col_scale: &[f64]) -> Option<CutRef> {
        if cut.coefs.is_empty() || !cut.rhs.is_finite() {
            return None;
        }
        let mut t: Vec<(usize, f64)> = cut.coefs.iter().map(|&(j, a)| (j, a * col_scale[j])).filter(|&(_, a)| a != 0.0).collect();
        if t.is_empty() {
            return None;
        }
        t.sort_by_key(|&(j, _)| j);
        let amax = t.iter().fold(0.0f64, |a, &(_, v)| a.max(v.abs()));
        let amin = t.iter().fold(f64::INFINITY, |a, &(_, v)| a.min(v.abs()));
        if !(amax.is_finite() && amax / amin <= 1e7) {
            return None;
        }
        // power-of-two normalization keeps the coefficients exact
        let f = amax.log2().round().exp2();
        let (idx, val): (Vec<usize>, Vec<f64>) = t.iter().map(|&(j, a)| (j, a / f)).unzip();
        let lo = cut.rhs / f;
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        idx.hash(&mut h);
        for v in val.iter().chain(std::iter::once(&lo)) {
            v.to_bits().hash(&mut h);
        }
        let hash = h.finish();
        if !self.seen.insert(hash) {
            return None;
        }
        if self.cuts.len() >= MAX_POOL_CUTS {
            self.purge();
        }
        let norm = val.iter().map(|v| v * v).sum::<f64>().sqrt();
        let c = std::sync::Arc::new(PoolCut { id: self.next_id, hash, idx, val, lo, norm, age: Default::default() });
        self.next_id += 1;
        self.cuts.push(c.clone());
        Some(c)
    }

    /// Remove old cuts: the ones over the age limit, and if the pool is
    /// still full, the older half.
    fn purge(&mut self) {
        let age = |c: &CutRef| c.age.load(AO::Relaxed);
        let mut limit = POOL_AGE_LIMIT;
        if self.cuts.iter().filter(|c| age(c) < limit).count() > MAX_POOL_CUTS / 2 {
            let mut ages: Vec<u32> = self.cuts.iter().map(age).collect();
            let k = MAX_POOL_CUTS / 2;
            ages.select_nth_unstable(k);
            limit = limit.min(ages[k].max(1));
        }
        let seen = &mut self.seen;
        self.cuts.retain(|c| {
            let keep = age(c) < limit;
            if !keep {
                seen.remove(&c.hash);
            }
            keep
        });
    }
}

/// Node separation settings (overridable with `GLPK_RS_NODE_CUT_<NAME>`
/// environment variables, for experiments).
#[derive(Clone, Copy, Debug)]
struct NodeCutCfg {
    /// Separate at nodes up to this depth (0: never)...
    depth: usize,
    /// ... and at every `freq`-th node of a worker deeper down (0: never).
    freq: u64,
    /// Separation rounds per node.
    rounds: usize,
    /// Cuts added to the LP per round.
    max_add: usize,
    /// Node LPs a cut may stay slack before it leaves the LP.
    age: u16,
    /// Fraction of a worker's time that separation may use.
    time_frac: f64,
    /// GMI cuts from node tableaus (globally valid by complementing with
    /// global bounds).
    gmi: bool,
    /// Leave out cuts that were slack at the parent when switching to a
    /// stored node's LP.
    drop_on_jump: bool,
    /// Minimum number of aged cuts that triggers an LP rebuild to drop them.
    drop_min: usize,
    /// Keep separating while the average gain of a cut pass is at least
    /// this multiple of the average gain of a branching.
    gain_ratio: f64,
    /// Cuts that are slack when a node separates leave the LP at once.
    drop_slack: bool,
    /// Node cuts in an LP: at most `max(max_active, max_active_pct% of m)`.
    max_active: usize,
    max_active_pct: usize,
}

fn node_cut_param(name: &str, default: f64) -> f64 {
    std::env::var(format!("GLPK_RS_NODE_CUT_{name}")).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

impl NodeCutCfg {
    fn from_env() -> NodeCutCfg {
        NodeCutCfg {
            depth: node_cut_param("DEPTH", 5.0) as usize,
            freq: node_cut_param("FREQ", 0.0) as u64,
            rounds: node_cut_param("ROUNDS", 3.0) as usize,
            max_add: node_cut_param("MAX_ADD", 30.0) as usize,
            age: node_cut_param("AGE", 5.0) as u16,
            time_frac: node_cut_param("TIME_FRAC", 0.2),
            gmi: node_cut_param("GMI", 1.0) != 0.0,
            drop_on_jump: node_cut_param("DROP_ON_JUMP", 1.0) != 0.0,
            drop_min: node_cut_param("DROP_MIN", 10.0) as usize,
            gain_ratio: node_cut_param("GAIN_RATIO", 1.0),
            drop_slack: node_cut_param("DROP_SLACK", 1.0) != 0.0,
            max_active: node_cut_param("MAX_ACTIVE", 30.0) as usize,
            max_active_pct: node_cut_param("MAX_ACTIVE_PCT", 20.0) as usize,
        }
    }
}

/// Smallest relative violation for a cut to enter a node LP.
static NODE_CUT_MIN_EFFICACY: std::sync::LazyLock<f64> = std::sync::LazyLock::new(|| node_cut_param("MIN_EFF", 1e-3));

fn cutoff_proofs() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("GLPK_RS_CUTOFF_PROOF").is_ok_and(|v| v != "0"));
    *ON
}

/// Open nodes above which new nodes are stored without a basis.
const POOL_BASIS_LIMIT: usize = 100_000;

struct Node {
    changes: Option<std::sync::Arc<Path>>,
    /// Starting basis, shared between siblings, and the pool cuts that
    /// are rows of the LP it belongs to (in row order).
    basis: Option<std::sync::Arc<Vec<St>>>,
    cuts: std::sync::Arc<Vec<CutRef>>,
    /// Lower bound on the internal (minimization) objective of this subtree.
    bound: f64,
    depth: usize,
    /// How this node was created: `(col, up, distance, parent objective)`.
    branch: Option<(usize, bool, f64, f64)>,
}

/// Read-only data shared by all workers.
struct Ctx<'a> {
    /// Model being searched (may contain cuts).
    model: &'a Model,
    /// Model the solution is reported for.
    orig: &'a Model,
    data: &'a LpData,
    opts: &'a Options,
    params: &'a LpParams,
    start: Instant,
    m: usize,
    n: usize,
    is_int: Vec<bool>,
    int_cols: Vec<usize>,
    obj_integral: bool,
    /// Symmetry handling propagated at every node (see `symmetry.rs`).
    sym: Option<&'a crate::symmetry::Symmetry>,
    /// Separation structures for cuts at tree nodes (None: no node cuts).
    sep: Option<crate::cuts::SepData>,
    /// Number of rows of `model` that are not root cuts.
    m0: usize,
    cut_cfg: NodeCutCfg,
}

/// Pool entry ordered by bound (smallest first), then depth (deepest first).
struct HeapNode(Node);

impl PartialEq for HeapNode {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for HeapNode {}
impl PartialOrd for HeapNode {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for HeapNode {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.bound.total_cmp(&self.0.bound).then(self.0.depth.cmp(&o.0.depth))
    }
}

struct Pool {
    heap: BinaryHeap<HeapNode>,
    stack: Vec<Node>,
    depth_first: bool,
    /// Workers currently holding a node.
    active: usize,
    done: bool,
}

impl Pool {
    fn push(&mut self, n: Node) {
        if self.depth_first { self.stack.push(n) } else { self.heap.push(HeapNode(n)) }
    }
    fn pop(&mut self) -> Option<Node> {
        if self.depth_first { self.stack.pop() } else { self.heap.pop().map(|h| h.0) }
    }
    fn len(&self) -> usize {
        self.heap.len() + self.stack.len()
    }
    fn min_bound(&self) -> f64 {
        let h = self.heap.peek().map_or(f64::INFINITY, |h| h.0.bound);
        self.stack.iter().map(|nd| nd.bound).fold(h, f64::min)
    }
}

/// Pseudocosts with a running global average for uninitialized variables.
struct Pc {
    sum: [Vec<f64>; 2],
    cnt: [Vec<u32>; 2],
    tot: [f64; 2],
    tot_cnt: [u64; 2],
}

impl Pc {
    fn value(&self, j: usize, up: bool) -> f64 {
        let k = up as usize;
        if self.cnt[k][j] > 0 {
            self.sum[k][j] / self.cnt[k][j] as f64
        } else if self.tot_cnt[k] > 0 {
            self.tot[k] / self.tot_cnt[k] as f64
        } else {
            1.0
        }
    }
    fn reliable(&self, j: usize) -> bool {
        self.cnt[0][j] >= RELIABILITY && self.cnt[1][j] >= RELIABILITY
    }
    fn record(&mut self, j: usize, up: bool, dist: f64, gain: f64) {
        if dist > 1e-9 && gain.is_finite() {
            let k = up as usize;
            let v = gain.max(0.0) / dist;
            self.sum[k][j] += v;
            self.cnt[k][j] += 1;
            self.tot[k] += v;
            self.tot_cnt[k] += 1;
        }
    }
}

/// Mutable state shared by all workers.
struct Shared {
    pool: Mutex<Pool>,
    cv: Condvar,
    incumbent: Mutex<Option<Vec<f64>>>,
    /// Incumbent objective (internal), as `f64` bits.
    z_inc: AtomicU64,
    /// Global bounds (tightened by reduced-cost fixing).
    bounds: RwLock<(Vec<f64>, Vec<f64>)>,
    pc: Mutex<Pc>,
    /// Root LP objective, column values and reduced costs.
    root: Mutex<Option<(f64, Vec<f64>, Vec<f64>)>>,
    nodes: AtomicU64,
    iterations: AtomicU64,
    stop: Mutex<Option<Limit>>,
    stopping: AtomicBool,
    /// Early result (root infeasible/unbounded) or error.
    early: Mutex<Option<Result<Outcome, SolveError>>>,
    conflicts: RwLock<std::collections::VecDeque<Conflict>>,
    /// Globally valid cuts for the node LPs.
    cut_pool: RwLock<CutPool>,
    /// Time spent in node separation (nanoseconds) and node cut rounds.
    sep_nanos: AtomicU64,
    sep_rounds: AtomicU64,
    sep_calls: AtomicU64,
    sep_added: AtomicU64,
    sep_iters: AtomicU64,
    /// Node cut passes so far and the running average of their bound gain.
    cut_gain: Mutex<(u64, f64)>,
    sb_iters: AtomicU64,
    /// Set once the tree search is over (no more nodes).
    finished: AtomicBool,
    /// Set when the root fixed enough columns to warrant a restart.
    restart: AtomicBool,
    /// Integer columns fixed in the global bounds before the search.
    initially_fixed: usize,
}

impl Shared {
    fn set_stop(&self, limit: Limit) {
        let mut s = self.stop.lock().unwrap();
        if s.is_none() {
            *s = Some(limit);
        }
        self.stopping.store(true, AO::SeqCst);
        self.cv.notify_all();
    }
    fn set_early(&self, r: Result<Outcome, SolveError>) {
        let mut e = self.early.lock().unwrap();
        if e.is_none() {
            *e = Some(r);
        }
        self.stopping.store(true, AO::SeqCst);
        self.cv.notify_all();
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
    /// Node separation rounds done by this worker (varies the separators).
    sep_round: usize,
    /// Seconds this worker spent on node cuts (separation and re-solves).
    sep_time: f64,
    /// Node cut passes skipped by the adaptive rule (for occasional probes).
    cut_skipped: u64,
}

impl<'a> std::ops::Deref for Worker<'a> {
    type Target = Ctx<'a>;
    fn deref(&self) -> &Ctx<'a> {
        self.c
    }
}

pub(crate) fn solve(
    model: &Model,
    data: &LpData,
    opts: &Options,
    params: &LpParams,
    start: Instant,
) -> Result<Outcome, SolveError> {
    // Formulation symmetry: detected before the cut loop; the fixings it
    // implies at the root tighten the searched model (binaries are never
    // scaled, so the internal bounds are set directly).
    let sym = crate::symmetry::detect_for_mip(model, opts, params.deadline);
    let fixed = sym.as_ref().map(|s| s.root_fixings(model)).filter(|f| !f.is_empty()).map(|f| {
        let (mut m2, mut d2) = (model.clone(), data.clone());
        for (j, l, u) in f {
            m2.set_bounds(crate::Var(j), (l, u));
            (d2.lb[d2.m + j], d2.ub[d2.m + j]) = (l, u);
        }
        (m2, d2)
    });
    let (orig, (model, data)) = (model, fixed.as_ref().map_or((model, data), |(m, d)| (m, d)));
    let sym = sym.as_ref();
    if opts.cuts && data.c.iter().any(|&c| c != 0.0) {
        if let Some((work, basis, pool, sep)) = root_cuts(model, opts, params)? {
            let wdata = LpData::from_model_scaled(&work);
            let m0 = model.num_constrs();
            return branch_and_bound(&work, orig, &wdata, opts, params, start, basis, pool, sym, sep, m0);
        }
    }
    let warm = opts.warm_start.as_ref().and_then(|b| internal_basis(model, b));
    branch_and_bound(model, orig, data, opts, params, start, warm, Vec::new(), sym, None, model.num_constrs())
}

/// Rounds of Gomory cuts at the root. Returns the model with the cuts that
/// are tight at the final root LP, plus a warm-start basis, or `None` if no
/// useful cut was found.
/// Root cutting-plane rounds. Returns the model with the cuts that are tight
/// at the final root LP, a warm-start basis, and the sparse non-binding cuts
/// (still globally valid; used in propagation).
#[allow(clippy::type_complexity)]
fn root_cuts(
    model: &Model,
    opts: &Options,
    params: &LpParams,
) -> Result<Option<(Model, Option<Vec<St>>, Vec<crate::cuts::Cut>, Option<crate::cuts::SepData>)>, SolveError> {
    let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
    let m0 = model.num_constrs();
    let n = model.num_vars();
    let mut cuts: Vec<crate::cuts::Cut> = Vec::new();
    let build = |cuts: &[crate::cuts::Cut]| {
        let mut w = model.clone();
        for cut in cuts {
            let mut e = crate::LinExpr::new();
            for &(j, c) in &cut.coefs {
                e.add_term(crate::Var(j), c);
            }
            w.add_constr(e, (cut.rhs, f64::INFINITY));
        }
        w
    };
    let int_bounds = |d: &LpData| {
        let mut lb = d.lb[d.m..].to_vec();
        let mut ub = d.ub[d.m..].to_vec();
        for j in 0..n {
            if is_int[j] {
                lb[j] = (lb[j] - opts.int_tol).ceil();
                ub[j] = (ub[j] + opts.int_tol).floor();
            }
        }
        (lb, ub)
    };
    let mut basis: Option<Vec<St>> = opts.warm_start.as_ref().and_then(|b| internal_basis(model, b));
    let mut first_obj = f64::NAN;
    let mut last_obj = f64::NEG_INFINITY;
    let mut final_res = None;
    let mut sep = None;
    let mut weak_prev = false;
    for round in 0..60 {
        if params.deadline.is_some_and(|d| Instant::now() >= d) {
            break;
        }
        let work = build(&cuts);
        let d = LpData::from_model_scaled(&work);
        let m = d.m;
        let (lb, ub) = int_bounds(&d);
        if (0..n).any(|j| lb[j] > ub[j]) {
            return Ok(None);
        }
        let t_lp = Instant::now();
        let Ok(res) = solve_lp(&d, params, Some((&lb, &ub)), basis.as_deref(), f64::INFINITY) else {
            return Ok(None); // numerical trouble: skip cuts
        };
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
        // stop when the last two rounds contributed little to the total progress
        let weak = gain <= 0.001 * total.max(1e-9 * (1.0 + obj.abs()));
        // With no progress at all yet (degenerate root LPs), keep separating
        // for a while: the bound often moves only after several rounds.
        let patience = 10;
        let stalled_from_start = total <= 1e-9 * (1.0 + obj.abs());
        if round >= 2 && weak && weak_prev && (!stalled_from_start || round >= patience) {
            break;
        }
        weak_prev = weak;
        last_obj = obj;
        let x_model: Vec<f64> = (0..n).map(|j| res.x[m + j] * d.col_scale[j]).collect();
        let lbm: Vec<f64> = (0..n).map(|j| lb[j] * d.col_scale[j]).collect();
        let ubm: Vec<f64> = (0..n).map(|j| ub[j] * d.col_scale[j]).collect();
        let sep = sep.get_or_insert_with(|| crate::cuts::SepData::new(model, &lbm, &ubm));
        let lp_time = t_lp.elapsed();
        let t_sep = Instant::now();
        let new = crate::cuts::separate(&d, params, &lb, &ub, &res.stat, &is_int, &x_model, &work, m0, &lbm, &ubm, sep);
        let sep_time = t_sep.elapsed();
        let new = crate::cuts::select(new, n, model.num_nonzeros(), 300);
        if new.is_empty() {
            break;
        }
        if opts.verbose {
            eprintln!("cuts round {round}: bound {obj:+.10e}, +{} cuts (lp {lp_time:.1?}, sep {sep_time:.1?})", new.len());
        }
        let mut nb = res.stat[..m].to_vec();
        nb.extend(std::iter::repeat_n(St::Basic, new.len()));
        nb.extend_from_slice(&res.stat[m..]);
        basis = Some(nb);
        cuts.extend(new);
    }
    // keep only the cuts that are tight (non-basic) at the final root LP;
    // removing basic rows keeps the basis valid. (Also dropping some tight
    // cuts to shrink the node LPs was tried and weakened bounds, e.g. on pg.)
    let Some((stat, m, ())) = final_res else { return Ok(None) };
    let ncut_rows = m - m0;
    let tight: Vec<usize> = (0..ncut_rows).filter(|&k| stat[m0 + k] != St::Basic).collect();
    if tight.is_empty() {
        return Ok(None);
    }
    let kept: Vec<crate::cuts::Cut> = tight.iter().map(|&k| cuts[k].clone()).collect();
    let pool: Vec<crate::cuts::Cut> = (0..ncut_rows)
        .filter(|&k| stat[m0 + k] == St::Basic)
        .map(|k| cuts[k].clone())
        .collect();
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
    model: &Model,
    orig: &Model,
    data: &LpData,
    opts: &Options,
    params: &LpParams,
    start: Instant,
    warm: Option<Vec<St>>,
    cut_pool: Vec<crate::cuts::Cut>,
    sym: Option<&crate::symmetry::Symmetry>,
    sep: Option<crate::cuts::SepData>,
    m0: usize,
) -> Result<Outcome, SolveError> {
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
    let obj_integral = (0..n).all(|j| data.c[m + j] == 0.0 || (is_int[j] && data.c[m + j].fract() == 0.0));
    let (is_int_root, glb_root, gub_root) = (is_int.clone(), glb.clone(), gub.clone());
    let threads = match opts.threads {
        0 => std::thread::available_parallelism().map_or(1, |p| p.get()).min(16),
        t => t,
    };
    // with a parallel tree search, node LPs must not spawn helper threads
    let node_params = LpParams { threads: if threads > 1 { 1 } else { params.threads }, ..params.clone() };
    let params = &node_params;
    // Separation at tree nodes (globally valid families, global bounds).
    let cut_cfg = NodeCutCfg::from_env();
    let node_cuts = opts.cuts && opts.heuristic_depth == 0 && (cut_cfg.depth > 0 || cut_cfg.freq > 0) && data.c.iter().any(|&c| c != 0.0);
    let sep = node_cuts.then(|| {
        sep.unwrap_or_else(|| {
            let lbm: Vec<f64> = (0..n).map(|j| glb_root[j] * data.col_scale[j]).collect();
            let ubm: Vec<f64> = (0..n).map(|j| gub_root[j] * data.col_scale[j]).collect();
            crate::cuts::SepData::new(model, &lbm, &ubm)
        })
    });
    let ctx = Ctx {
        model,
        orig,
        data,
        opts,
        params,
        start,
        m,
        n,
        int_cols: (0..n).filter(|&j| is_int[j]).collect(),
        is_int,
        obj_integral,
        sym,
        sep,
        m0,
        cut_cfg,
    };
    let mut pool = Pool {
        heap: BinaryHeap::new(),
        stack: Vec::new(),
        depth_first: opts.node_selection == NodeSelection::DepthFirst,
        active: 0,
        done: false,
    };
    pool.push(Node {
        changes: None,
        basis: warm.map(std::sync::Arc::new),
        cuts: Default::default(),
        bound: f64::NEG_INFINITY,
        depth: 0,
        branch: None,
    });
    let mut cpool = CutPool::default();
    if ctx.sep.is_some() {
        for c in &cut_pool {
            cpool.add(c, &data.col_scale);
        }
    }
    let sh = Shared {
        pool: Mutex::new(pool),
        cv: Condvar::new(),
        incumbent: Mutex::new(None),
        // an objective cutoff (MIP start) acts as the initial incumbent value
        z_inc: AtomicU64::new(
            opts.cutoff.map_or(f64::INFINITY, |c| data.sign * (c - model.obj_offset) + 1e-9 * (1.0 + c.abs())).to_bits(),
        ),
        bounds: RwLock::new((glb, gub)),
        pc: Mutex::new(Pc { sum: [vec![0.0; n], vec![0.0; n]], cnt: [vec![0; n], vec![0; n]], tot: [0.0; 2], tot_cnt: [0; 2] }),
        root: Mutex::new(None),
        nodes: AtomicU64::new(0),
        iterations: AtomicU64::new(0),
        stop: Mutex::new(None),
        stopping: AtomicBool::new(false),
        early: Mutex::new(None),
        finished: AtomicBool::new(false),
        restart: AtomicBool::new(false),
        initially_fixed: (0..n).filter(|&j| is_int_root[j] && glb_root[j] == gub_root[j]).count(),
        cut_pool: RwLock::new(cpool),
        sep_nanos: AtomicU64::new(0),
        sep_rounds: AtomicU64::new(0),
        sep_calls: AtomicU64::new(0),
        sep_added: AtomicU64::new(0),
        sep_iters: AtomicU64::new(0),
        cut_gain: Mutex::new((0, 0.0)),
        sb_iters: AtomicU64::new(0),
        conflicts: RwLock::new(
            cut_pool
                .into_iter()
                .filter(|c| c.coefs.len() <= 20)
                .map(|c| Conflict {
                    // model space -> internal: x_model = s_j * x_internal
                    idx: c.coefs.iter().map(|&(j, _)| j).collect(),
                    val: c.coefs.iter().map(|&(j, v)| v * data.col_scale[j]).collect(),
                    lo: c.rhs,
                    hi: f64::INFINITY,
                })
                .collect(),
        ),
    };
    std::thread::scope(|scope| {
        for id in 0..threads {
            let (ctx, sh) = (&ctx, &sh);
            scope.spawn(move || {
                let mut eng = Engine::new(ctx.data, ctx.params, LuFactor::new(), None, None);
                eng.cheap_terminal = true;
                let mut w = Worker {
                    c: ctx,
                    sh,
                    id,
                    eng,
                    cur: std::sync::Arc::new(ctx.data.clone()),
                    active: Default::default(),
                    slack_age: Vec::new(),
                    dive_iterations: 0,
                    rins_interval: 200,
                    local_nodes: 0,
                    sep_round: 0,
                    sep_time: 0.0,
                    cut_skipped: 0,
                };
                w.run();
            });
        }
    });

    if opts.verbose && ctx.sep.is_some() {
        eprintln!(
            "node cuts: {} nodes, {} rounds, {} cuts added, {:.2}s, pool {} cuts, {} sep its, {} sb its",
            sh.sep_calls.load(AO::Relaxed),
            sh.sep_rounds.load(AO::Relaxed),
            sh.sep_added.load(AO::Relaxed),
            sh.sep_nanos.load(AO::Relaxed) as f64 * 1e-9,
            sh.cut_pool.read().unwrap().cuts.len(),
            sh.sep_iters.load(AO::Relaxed),
            sh.sb_iters.load(AO::Relaxed)
        );
    }
    if let Some(r) = sh.early.lock().unwrap().take() {
        return r;
    }
    if sh.restart.load(AO::SeqCst) {
        return restart(&ctx, &sh);
    }
    let z_inc = f64::from_bits(sh.z_inc.load(AO::SeqCst));
    let incumbent = sh.incumbent.lock().unwrap().clone();
    let stats = Stats {
        iterations: sh.iterations.load(AO::SeqCst),
        nodes: sh.nodes.load(AO::SeqCst),
        ..Stats::default()
    };
    let make = |x: &[f64], bound: f64| make_solution(&ctx, x, bound, &stats);
    if let Some(limit) = *sh.stop.lock().unwrap() {
        let bound = sh.pool.lock().unwrap().min_bound().min(z_inc);
        return Ok(Outcome::Stopped { limit, best: incumbent.as_deref().map(|x| make(x, bound)) });
    }
    Ok(match incumbent {
        Some(x) => Outcome::Optimal(make(&x, z_inc)),
        None => Outcome::Infeasible,
    })
}

/// Root restarts per solve. Up to 3 restarts at a 5% threshold measured
/// neutral on the MIPLIB subset (within run-to-run noise; neos-911970 still
/// unsolved), so one restart at 10% stays the default.
const MAX_RESTARTS: u8 = 1;

/// Solve again from scratch on the model with the tightened global bounds,
/// starting from the incumbent.
fn restart(c: &Ctx, sh: &Shared) -> Result<Outcome, SolveError> {
    let mut sub = c.model.clone();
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
    let start = sh.incumbent.lock().unwrap().as_ref().map(|x| (0..c.n).map(|j| x[j] * c.data.col_scale[j]).collect());
    let time_limit = c.params.deadline.map(|d| d.saturating_duration_since(Instant::now()));
    let opts = Options {
        restart_depth: c.opts.restart_depth + 1,
        mip_start: start,
        warm_start: None,
        time_limit,
        ..c.opts.clone()
    };
    // report activities for the original model's rows
    let fix = |sol: Solution| Solution {
        objective: c.orig.eval_objective(&sol.x),
        activities: c.orig.eval_activities(&sol.x),
        ..sol
    };
    Ok(match sub.solve(&opts)? {
        Outcome::Optimal(sol) => Outcome::Optimal(fix(sol)),
        Outcome::Stopped { limit, best } => Outcome::Stopped { limit, best: best.map(fix) },
        other => other,
    })
}

fn make_solution(c: &Ctx, x_int: &[f64], bound: f64, stats: &Stats) -> Solution {
    let x: Vec<f64> = (0..c.n).map(|j| x_int[j] * c.data.col_scale[j]).collect();
    let mut stats = stats.clone();
    stats.best_bound = c.data.sign * bound + c.model.obj_offset;
    stats.solve_time = c.start.elapsed();
    Solution {
        objective: c.orig.eval_objective(&x),
        activities: c.orig.eval_activities(&x),
        x,
        duals: None,
        reduced_costs: None,
        basis: None,
        stats,
        certified: None,
    }
}

impl<'a> Worker<'a> {
    fn z_inc(&self) -> f64 {
        f64::from_bits(self.sh.z_inc.load(AO::Relaxed))
    }

    fn has_incumbent(&self) -> bool {
        self.z_inc().is_finite()
    }

    fn prune_tol(&self) -> f64 {
        let z = self.z_inc();
        (self.opts.mip_gap * z.abs()).max(1e-9 * (1.0 + z.abs()))
    }

    fn cutoff(&self) -> f64 {
        // A finite cutoff also disables cost perturbation, which keeps the
        // dual objective a valid bound at every iteration.
        let z = self.z_inc();
        if z.is_finite() { z - self.prune_tol() } else { f64::MAX }
    }

    fn timed_out(&self) -> bool {
        self.params.deadline.is_some_and(|d| Instant::now() >= d)
    }

    fn lp(&mut self, lb: &[f64], ub: &[f64], basis: Option<&[St]>, iter_limit: Option<u64>) -> Result<LpResult, SolveError> {
        let left = self.params.iteration_limit.saturating_sub(self.sh.iterations.load(AO::Relaxed));
        let limit = iter_limit.map_or(left, |l| l.min(left));
        let cutoff = self.cutoff();
        let r = match self.eng.resolve(lb, ub, basis, cutoff, limit) {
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
        self.sh.iterations.fetch_add(r.iterations, AO::Relaxed);
        Ok(r)
    }

    fn to_user(&self, z: f64) -> f64 {
        self.data.sign * z + self.model.obj_offset
    }

    fn internal_obj(&self, x: &[f64]) -> f64 {
        (0..self.n).map(|j| self.data.c[self.m + j] * x[j]).sum()
    }

    fn fractional(&self, x: &[f64]) -> Vec<usize> {
        self.int_cols
            .iter()
            .copied()
            .filter(|&j| {
                let f = x[j] - x[j].floor();
                f.min(1.0 - f) > self.opts.int_tol
            })
            .collect()
    }

    // ----- domain propagation -------------------------------------------------------

    /// Tighten integer bounds from one row `rl <= sum val x[idx] <= ru`.
    /// Returns `None` if infeasible, else whether a bound changed.
    fn propagate_row(&self, idx: &[usize], val: &[f64], rl: f64, ru: f64, lb: &mut [f64], ub: &mut [f64]) -> Option<bool> {
        // activity bounds, counting infinite contributions separately
        let (mut lo, mut hi, mut lo_inf, mut hi_inf) = (0.0, 0.0, 0usize, 0usize);
        for (&j, &a) in idx.iter().zip(val) {
            let (cmin, cmax) = if a > 0.0 { (a * lb[j], a * ub[j]) } else { (a * ub[j], a * lb[j]) };
            if cmin.is_finite() { lo += cmin } else { lo_inf += 1 }
            if cmax.is_finite() { hi += cmax } else { hi_inf += 1 }
        }
        let tol = 1e-6 * (1.0 + rl.abs().min(ru.abs()));
        if lo_inf == 0 && lo > ru + tol || hi_inf == 0 && hi < rl - tol {
            return None;
        }
        let mut changed = false;
        for (&j, &a) in idx.iter().zip(val) {
            if !self.is_int[j] || lb[j] == ub[j] {
                continue;
            }
            let (cmin, cmax) = if a > 0.0 { (a * lb[j], a * ub[j]) } else { (a * ub[j], a * lb[j]) };
            // a x_j <= ru - (min activity of the rest)
            if ru.is_finite() {
                let rest = match (lo_inf, cmin.is_finite()) {
                    (0, _) => Some(lo - cmin),
                    (1, false) => Some(lo),
                    _ => None,
                };
                if let Some(rest) = rest {
                    let lim = (ru - rest) / a;
                    if a > 0.0 {
                        let nu = (lim + 1e-6).floor();
                        if nu < ub[j] {
                            ub[j] = nu;
                            changed = true;
                        }
                    } else {
                        let nl = (lim - 1e-6).ceil();
                        if nl > lb[j] {
                            lb[j] = nl;
                            changed = true;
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
                    let lim = (rl - rest) / a;
                    if a > 0.0 {
                        let nl = (lim - 1e-6).ceil();
                        if nl > lb[j] {
                            lb[j] = nl;
                            changed = true;
                        }
                    } else {
                        let nu = (lim + 1e-6).floor();
                        if nu < ub[j] {
                            ub[j] = nu;
                            changed = true;
                        }
                    }
                }
            }
            if lb[j] > ub[j] {
                return None;
            }
        }
        Some(changed)
    }

    /// Tighten integer bounds from the rows and the stored conflict
    /// constraints. Returns false if the bounds are infeasible.
    fn propagate(&self, lb: &mut [f64], ub: &mut [f64]) -> bool {
        let d = self.data;
        for pass in 0..4 {
            let mut changed = false;
            for i in 0..self.m {
                let (rl, ru) = (d.lb[i], d.ub[i]);
                if !rl.is_finite() && !ru.is_finite() {
                    continue;
                }
                let r = d.row_start[i]..d.row_start[i + 1];
                match self.propagate_row(&d.col_idx[r.clone()], &d.row_vals[r], rl, ru, lb, ub) {
                    None => return false,
                    Some(c) => changed |= c,
                }
            }
            if let Some(s) = self.sym {
                match s.propagate(lb, ub) {
                    None => return false,
                    Some(c) => changed |= c,
                }
            }
            if pass == 0 {
                let conflicts = self.sh.conflicts.read().unwrap();
                for c in conflicts.iter() {
                    match self.propagate_row(&c.idx, &c.val, c.lo, c.hi, lb, ub) {
                        None => return false,
                        Some(ch) => changed |= ch,
                    }
                }
            }
            if !changed {
                break;
            }
        }
        true
    }

    /// Store the dual proof `y^T A x in [L, U]` of an infeasible node LP
    /// (`rho` are the row multipliers of the engine's certificate).
    fn add_conflict(&self, rho: &[f64]) {
        // the LP may contain pool cuts: they are globally valid rows too
        let d = &*self.cur;
        let (mut lo, mut hi) = (0.0f64, 0.0f64);
        for i in 0..d.m {
            let r = rho[i];
            if r == 0.0 {
                continue;
            }
            let (a, b) = if r > 0.0 { (r * d.lb[i], r * d.ub[i]) } else { (r * d.ub[i], r * d.lb[i]) };
            lo += a;
            hi += b;
        }
        if !lo.is_finite() && !hi.is_finite() {
            return;
        }
        let mut beta = vec![0.0; self.n];
        for i in 0..d.m {
            if rho[i] != 0.0 {
                for p in d.row_start[i]..d.row_start[i + 1] {
                    beta[d.col_idx[p]] += rho[i] * d.row_vals[p];
                }
            }
        }
        let bmax = beta.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        if bmax == 0.0 {
            return;
        }
        let (glb, gub) = {
            let b = self.sh.bounds.read().unwrap();
            (b.0.clone(), b.1.clone())
        };
        let (mut idx, mut val) = (Vec::new(), Vec::new());
        for j in 0..self.n {
            let b = beta[j];
            if b == 0.0 {
                continue;
            }
            if b.abs() <= 1e-9 * bmax {
                // relax the dropped term with the global bounds
                let (cmin, cmax) = if b > 0.0 { (b * glb[j], b * gub[j]) } else { (b * gub[j], b * glb[j]) };
                lo -= cmax;
                hi -= cmin;
                continue;
            }
            idx.push(j);
            val.push(b);
        }
        if (!lo.is_finite() && !hi.is_finite()) || idx.is_empty() || idx.len() > (self.n / 5).max(20) {
            return;
        }
        let mut pool = self.sh.conflicts.write().unwrap();
        if pool.len() >= MAX_CONFLICTS {
            pool.pop_front();
        }
        pool.push_back(Conflict { idx, val, lo, hi });
    }

    /// Store the dual proof of a node LP whose bound reached the cutoff
    /// (Witzig, Berthold & Heinz 2017): with the row duals `y` of the final
    /// basis, `c^T x = sum_j d_j x_j + sum_i d_i r_i` holds for every `x`
    /// (`d = c - [I -A]^T y`), so every improving solution satisfies
    /// `sum_j d_j x_j <= cutoff - min sum_i d_i r_i`. Terms of columns whose
    /// node bounds equal the global bounds are relaxed with those bounds:
    /// the proof stays exactly as strong at this node and becomes short.
    fn add_cutoff_proof(&self, r: &LpResult, lb: &[f64], ub: &[f64]) {
        let d = &*self.cur;
        let cm = d.m;
        let mut rhs = self.cutoff();
        if !rhs.is_finite() || rhs == f64::MAX {
            return;
        }
        for i in 0..cm {
            let di = r.d[i];
            if di == 0.0 {
                continue;
            }
            let (l, u) = (d.lb[i], d.ub[i]);
            let mn = if di > 0.0 { di * l } else { di * u };
            if !mn.is_finite() {
                return;
            }
            rhs -= mn;
        }
        // column multipliers recomputed from y = -d_rows
        let mut beta: Vec<f64> = (0..self.n).map(|j| d.c[cm + j]).collect();
        for i in 0..cm {
            let y = -r.d[i];
            if y != 0.0 {
                for p in d.row_start[i]..d.row_start[i + 1] {
                    beta[d.col_idx[p]] += y * d.row_vals[p];
                }
            }
        }
        let (glb, gub) = {
            let b = self.sh.bounds.read().unwrap();
            (b.0.clone(), b.1.clone())
        };
        let (mut idx, mut val) = (Vec::new(), Vec::new());
        for j in 0..self.n {
            let b = beta[j];
            if b == 0.0 {
                continue;
            }
            if lb[j] <= glb[j] && ub[j] >= gub[j] || b.abs() <= 1e-12 {
                let mn = if b > 0.0 { b * glb[j] } else { b * gub[j] };
                if mn.is_finite() {
                    rhs -= mn;
                    continue;
                }
            }
            idx.push(j);
            val.push(b);
        }
        if idx.is_empty() || idx.len() > (self.n / 5).max(20) || !rhs.is_finite() {
            return;
        }
        // small safety margin against rounding in the multipliers
        rhs += 1e-9 * (1.0 + rhs.abs());
        let mut pool = self.sh.conflicts.write().unwrap();
        if pool.len() >= MAX_CONFLICTS {
            pool.pop_front();
        }
        pool.push_back(Conflict { idx, val, lo: f64::NEG_INFINITY, hi: rhs });
    }

    // ----- incumbents ---------------------------------------------------------------

    /// Check a candidate (internal column values; integers are rounded) and
    /// make it the incumbent if it is feasible and better.
    fn try_incumbent(&mut self, x: &[f64]) -> bool {
        let mut x = x.to_vec();
        for &j in &self.int_cols {
            x[j] = x[j].round();
        }
        for j in 0..self.n {
            let (l, u) = (self.data.lb[self.m + j], self.data.ub[self.m + j]);
            if x[j] < l - 1e-6 * (1.0 + l.abs()) || x[j] > u + 1e-6 * (1.0 + u.abs()) {
                return false;
            }
        }
        let d = self.data;
        let mut act = vec![0.0; self.m];
        for j in 0..self.n {
            if x[j] != 0.0 {
                for p in d.col_start[j]..d.col_start[j + 1] {
                    act[d.row_idx[p]] += d.vals[p] * x[j];
                }
            }
        }
        for i in 0..self.m {
            let tol = 1e-6 * (1.0 + act[i].abs());
            if act[i] < d.lb[i] - tol || act[i] > d.ub[i] + tol {
                return false;
            }
        }
        let z = self.internal_obj(&x);
        {
            let mut inc = self.sh.incumbent.lock().unwrap();
            if z >= self.z_inc() - 1e-9 * (1.0 + z.abs()) {
                return false;
            }
            *inc = Some(x);
            self.sh.z_inc.store(z.to_bits(), AO::SeqCst);
        }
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
        true
    }

    /// Tighten global bounds of integer columns using the root reduced costs.
    fn reduced_cost_fixing(&self) {
        let root = self.sh.root.lock().unwrap();
        let Some((z_root, x_root, d_root)) = root.as_ref() else { return };
        let gap = self.z_inc() - z_root;
        if !gap.is_finite() || gap < 0.0 {
            return;
        }
        let mut bounds = self.sh.bounds.write().unwrap();
        let (glb, gub) = &mut *bounds;
        for &j in &self.int_cols {
            let dj = d_root[j];
            if dj > 1e-9 {
                let nu = (x_root[j] + gap / dj + 1e-9).floor();
                if nu < gub[j] {
                    gub[j] = nu.max(glb[j]);
                }
            } else if dj < -1e-9 {
                let nl = (x_root[j] - gap / -dj - 1e-9).ceil();
                if nl > glb[j] {
                    glb[j] = nl.min(gub[j]);
                }
            }
        }
    }

    /// Simple rounding: round each fractional integer in the direction in
    /// which it cannot violate any row (if such a direction exists).
    fn simple_rounding(&mut self, x: &[f64]) {
        let d = self.data;
        let mut y = x.to_vec();
        for j in self.fractional(x) {
            // down-locks: rows that may become violated when x_j decreases
            let (mut down_lock, mut up_lock) = (false, false);
            for p in d.col_start[j]..d.col_start[j + 1] {
                let (i, a) = (d.row_idx[p], d.vals[p]);
                if (a > 0.0 && d.lb[i].is_finite()) || (a < 0.0 && d.ub[i].is_finite()) {
                    down_lock = true;
                }
                if (a > 0.0 && d.ub[i].is_finite()) || (a < 0.0 && d.lb[i].is_finite()) {
                    up_lock = true;
                }
            }
            y[j] = match (down_lock, up_lock) {
                (false, _) => x[j].floor(),
                (true, false) => x[j].ceil(),
                (true, true) => return,
            };
        }
        self.try_incumbent(&y);
    }

    /// Fractional diving: repeatedly round the least fractional variable and
    /// re-solve, until the LP solution is integral or the dive fails.
    fn dive(&mut self, lb: &[f64], ub: &[f64], basis: &[St], x: &[f64]) -> Result<(), SolveError> {
        let budget = 5000 + self.sh.iterations.load(AO::Relaxed) / 10;
        if self.dive_iterations > budget {
            return Ok(());
        }
        let (mut lb, mut ub) = (lb.to_vec(), ub.to_vec());
        let mut basis = basis.to_vec();
        let mut x = x.to_vec();
        for _ in 0..self.int_cols.len() {
            if self.timed_out() {
                return Ok(());
            }
            let frac = self.fractional(&x);
            let Some(&j) = frac.iter().min_by(|&&a, &&b| {
                let fa = (x[a] - x[a].round()).abs();
                let fb = (x[b] - x[b].round()).abs();
                fa.total_cmp(&fb)
            }) else {
                self.try_incumbent(&x);
                return Ok(());
            };
            if x[j] - x[j].floor() < 0.5 {
                ub[j] = x[j].floor();
            } else {
                lb[j] = x[j].ceil();
            }
            if !self.propagate(&mut lb, &mut ub) {
                return Ok(());
            }
            let r = self.lp(&lb, &ub, Some(&basis), Some(1000))?;
            self.dive_iterations += r.iterations;
            if r.status != LpStatus::Optimal {
                return Ok(());
            }
            x = r.x[self.cur.m..].to_vec();
            basis = r.stat;
        }
        Ok(())
    }

    /// Feasibility pump: alternate between rounding the LP point and solving
    /// an LP that minimizes the L1 distance to the rounded point (integer
    /// variables count when the rounded value is at one of their bounds).
    fn feasibility_pump(&mut self, lb: &[f64], ub: &[f64], basis: &[St], x: &[f64]) -> Result<(), SolveError> {
        let m = self.cur.m;
        let mut fp = (*self.cur).clone();
        let mut basis = basis.to_vec();
        let mut x = x.to_vec();
        let mut target: Vec<f64> = x.iter().map(|v| v.round()).collect();
        let mut seed: u64 = 0x9E3779B97F4A7C15;
        for it in 0..100 {
            if self.timed_out() {
                return Ok(());
            }
            for &j in &self.int_cols {
                target[j] = x[j].round().clamp(lb[j], ub[j]);
            }
            // the rounded point itself may already be feasible
            let mut cand = x.clone();
            for &j in &self.int_cols {
                cand[j] = target[j];
            }
            if self.try_incumbent(&cand) {
                return Ok(());
            }
            fp.c.fill(0.0);
            let mut any = false;
            for &j in &self.int_cols {
                if target[j] <= lb[j] {
                    fp.c[m + j] = 1.0;
                    any = true;
                } else if target[j] >= ub[j] {
                    fp.c[m + j] = -1.0;
                    any = true;
                }
            }
            if !any {
                return Ok(());
            }
            let mut p = self.params.clone();
            p.iteration_limit = 2000;
            let r = solve_lp(&fp, &p, Some((lb, ub)), Some(&basis), f64::MAX)?;
            self.sh.iterations.fetch_add(r.iterations, AO::Relaxed);
            if r.status != LpStatus::Optimal {
                return Ok(());
            }
            let new_x = r.x[m..].to_vec();
            basis = r.stat;
            if self.fractional(&new_x).is_empty() {
                self.try_incumbent(&new_x);
                return Ok(());
            }
            // cycle: the rounding did not change, so perturb it by flipping
            // the variables that are farthest from their target
            let same = self.int_cols.iter().all(|&j| new_x[j].round().clamp(lb[j], ub[j]) == target[j]);
            x = new_x;
            if same {
                let mut far: Vec<(usize, f64)> = self.int_cols.iter().map(|&j| (j, (x[j] - target[j]).abs())).collect();
                far.sort_by(|a, b| b.1.total_cmp(&a.1));
                let flips = 10 + (it % 3) * 5;
                for &(j, d) in far.iter().take(flips) {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    if d > 0.0 || seed % 3 == 0 {
                        // push the LP value across the rounding threshold
                        x[j] = if target[j] > x[j] { target[j] - 1.0 } else { target[j] + 1.0 };
                        x[j] = x[j].clamp(lb[j], ub[j]);
                    }
                }
            }
        }
        Ok(())
    }

    /// Solve a sub-MIP (a restricted copy of the model) with node and time
    /// limits; an improving solution becomes the incumbent.
    fn sub_mip(&mut self, mut sub: Model, node_limit: u64) -> Result<bool, SolveError> {
        let elapsed = self.start.elapsed().as_secs_f64();
        // proportional to the effort so far: tiny problems must not spend
        // most of their time in sub-MIPs
        let mut budget = (0.2 * elapsed).clamp(0.02, 5.0);
        if let Some(d) = self.params.deadline {
            budget = budget.min(0.5 * d.saturating_duration_since(Instant::now()).as_secs_f64());
        }
        if budget < 0.05 {
            return Ok(false);
        }
        // objective cutoff: only improving solutions are of interest
        let z = self.z_inc();
        if z.is_finite() {
            let user = self.to_user(z - self.prune_tol());
            let e: crate::LinExpr = (0..self.n).map(|j| crate::Var(j) * self.model.cols[j].obj).sum();
            let off = self.model.obj_offset;
            match self.model.sense {
                crate::Sense::Minimize => sub.add_constr(e, (f64::NEG_INFINITY, user - off)),
                crate::Sense::Maximize => sub.add_constr(e, (user - off, f64::INFINITY)),
            };
        }
        let opts = Options {
            node_limit: Some(node_limit),
            time_limit: Some(std::time::Duration::from_secs_f64(budget)),
            iteration_limit: None,
            heuristic_depth: self.opts.heuristic_depth + 1,
            threads: 1,
            verbose: false,
            warm_start: None,
            ..self.opts.clone()
        };
        let out = sub.solve(&opts)?;
        let Some(sol) = out.solution() else { return Ok(false) };
        let x: Vec<f64> = (0..self.n).map(|j| sol.values()[j] / self.data.col_scale[j]).collect();
        Ok(self.try_incumbent(&x))
    }

    /// RINS: fix the integer variables on which the LP solution and the
    /// incumbent agree and solve the remaining sub-MIP with a node limit.
    fn rins(&mut self, x_lp: &[f64]) -> Result<bool, SolveError> {
        if self.opts.heuristic_depth > 0 {
            return Ok(false);
        }
        let Some(inc) = self.sh.incumbent.lock().unwrap().clone() else { return Ok(false) };
        let mut sub = self.model.clone();
        let mut fixed = 0;
        for &j in &self.int_cols {
            if (x_lp[j] - inc[j]).abs() < 1e-6 {
                sub.set_bounds(crate::Var(j), inc[j]);
                fixed += 1;
            }
        }
        if fixed == self.int_cols.len() || (fixed as f64) < 0.3 * self.int_cols.len() as f64 {
            return Ok(false);
        }
        self.sub_mip(sub, 500)
    }

    /// RENS (Berthold 2014): fix the integer variables that are integral in
    /// the LP solution, restrict the fractional ones to their rounding
    /// interval, and solve the resulting sub-MIP.
    fn rens(&mut self, x_lp: &[f64], lb: &[f64], ub: &[f64]) -> Result<bool, SolveError> {
        if self.opts.heuristic_depth > 0 {
            return Ok(false);
        }
        let mut sub = self.model.clone();
        let mut fixed = 0;
        for &j in &self.int_cols {
            let v = x_lp[j];
            if (v - v.round()).abs() < 1e-6 {
                sub.set_bounds(crate::Var(j), v.round());
                fixed += 1;
            } else {
                sub.set_bounds(crate::Var(j), (v.floor().max(lb[j]), v.ceil().min(ub[j])));
            }
        }
        if (fixed as f64) < 0.5 * self.int_cols.len() as f64 {
            return Ok(false);
        }
        self.sub_mip(sub, 1000)
    }

    // ----- branching ----------------------------------------------------------------

    fn record_pc(&self, j: usize, up: bool, dist: f64, gain: f64) {
        self.sh.pc.lock().unwrap().record(j, up, dist, gain);
    }

    fn score(gd: f64, gu: f64) -> f64 {
        gd.max(1e-6) * gu.max(1e-6)
    }

    /// Choose the branching variable among the fractional ones.
    fn select_branch(
        &mut self,
        frac: &[usize],
        x: &[f64],
        lb: &mut [f64],
        ub: &mut [f64],
        basis: &[St],
        z: f64,
    ) -> Result<(usize, [f64; 2]), SolveError> {
        let none = [0.0f64; 2];
        match self.opts.branching {
            Branching::FirstFractional => return Ok((frac[0], none)),
            Branching::LastFractional => return Ok((*frac.last().unwrap(), none)),
            Branching::MostFractional => {
                return Ok((*frac
                    .iter()
                    .min_by(|&&a, &&b| {
                        let fa = (x[a] - x[a].floor() - 0.5).abs();
                        let fb = (x[b] - x[b].floor() - 0.5).abs();
                        fa.total_cmp(&fb)
                    })
                    .unwrap(), none));
            }
            Branching::Pseudocost => {}
        }
        let mut scored: Vec<(usize, f64, bool)> = {
            let pc = self.sh.pc.lock().unwrap();
            frac.iter()
                .map(|&j| {
                    let f = x[j] - x[j].floor();
                    let s = Self::score(f * pc.value(j, false), (1.0 - f) * pc.value(j, true));
                    (j, s, pc.reliable(j))
                })
                .collect()
        };
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut best = scored[0].0;
        let mut best_score = scored.iter().filter(|c| c.2).map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
        if best_score > f64::NEG_INFINITY {
            best = scored.iter().find(|c| c.2 && c.1 == best_score).unwrap().0;
        }
        let mut best_gains = none;
        // strong branching on the most promising unreliable candidates, with
        // look-ahead and an iteration limit relative to the average node LP
        let nodes = self.sh.nodes.load(AO::Relaxed).max(1);
        let avg = self.sh.iterations.load(AO::Relaxed) / nodes;
        let sb_iters = (2 * avg).clamp(10, 500);
        let mut evaluated = 0;
        let mut since_improve = 0;
        for &(j, _, reliable) in &scored {
            if reliable || evaluated >= SB_CANDIDATES || since_improve >= SB_LOOKAHEAD || self.timed_out() {
                continue;
            }
            evaluated += 1;
            since_improve += 1;
            let f = x[j] - x[j].floor();
            let mut gains = [0.0f64; 2];
            for (k, up) in [false, true].into_iter().enumerate() {
                let (ol, ou) = (lb[j], ub[j]);
                if up {
                    lb[j] = x[j].ceil();
                } else {
                    ub[j] = x[j].floor();
                }
                let r = self.lp(lb, ub, Some(basis), Some(sb_iters));
                if let Ok(r) = &r {
                    self.sh.sb_iters.fetch_add(r.iterations, AO::Relaxed);
                }
                lb[j] = ol;
                ub[j] = ou;
                // a failed strong-branching LP just provides no information
                let Ok(r) = r else {
                    gains[k] = 0.0;
                    continue;
                };
                gains[k] = match r.status {
                    LpStatus::Infeasible | LpStatus::Cutoff => f64::INFINITY,
                    _ => (r.obj - z).max(0.0),
                };
                let dist = if up { 1.0 - f } else { f };
                if gains[k].is_finite() {
                    self.record_pc(j, up, dist, gains[k]);
                }
            }
            // a direction that is infeasible or cut off can be excluded at once
            match (gains[0].is_infinite(), gains[1].is_infinite()) {
                (true, true) => return Ok((j, gains)), // both children will be pruned
                (true, false) => lb[j] = x[j].ceil(),
                (false, true) => ub[j] = x[j].floor(),
                _ => {}
            }
            let s = Self::score(gains[0], gains[1]);
            if s > best_score {
                best_score = s;
                best = j;
                best_gains = gains;
                since_improve = 0;
            }
        }
        // strong-branching objectives are valid child bounds (the dual
        // objective of a dual feasible basis, costs unperturbed)
        Ok((best, if best_gains.iter().any(|g| *g > 0.0) { best_gains } else { none }))
    }

    // ----- cuts at tree nodes ----------------------------------------------------------

    /// Make the engine's LP the model rows plus the pool cuts `ids` (rebuilds
    /// the engine; the caller passes a matching basis to the next solve).
    fn set_active(&mut self, ids: std::sync::Arc<Vec<CutRef>>) {
        let same = std::sync::Arc::ptr_eq(&ids, &self.active)
            || (ids.len() == self.active.len() && ids.iter().zip(self.active.iter()).all(|(a, b)| a.id == b.id));
        if same {
            self.active = ids;
            return;
        }
        let rows = ids.iter().map(|c| (&c.idx[..], &c.val[..], c.lo, f64::INFINITY));
        let data = std::sync::Arc::new(LpData::with_rows(self.c.data, rows));
        self.eng = Engine::new(data.clone(), self.c.params, LuFactor::new(), None, None);
        self.eng.cheap_terminal = true;
        self.cur = data;
        self.slack_age = vec![0; ids.len()];
        self.active = ids;
    }

    /// Whether to separate at this node.
    fn want_node_cuts(&mut self, depth: usize) -> bool {
        let cfg = self.cut_cfg;
        if self.sep.is_none() || depth == 0 {
            return false;
        }
        if !(depth <= cfg.depth || (cfg.freq > 0 && self.local_nodes % cfg.freq == 0)) {
            return false;
        }
        if self.sep_time > cfg.time_frac * self.start.elapsed().as_secs_f64() {
            return false;
        }
        // Adaptive: once there is some history, separate only while a cut
        // pass gains about as much bound as a branching does (pseudocosts),
        // with an occasional probe to notice when that changes.
        let (calls, avg_gain) = *self.sh.cut_gain.lock().unwrap();
        if calls >= 10 {
            let est = {
                let pc = self.sh.pc.lock().unwrap();
                if pc.tot_cnt[0] == 0 || pc.tot_cnt[1] == 0 {
                    return true;
                }
                0.25 * (pc.tot[0] / pc.tot_cnt[0] as f64 + pc.tot[1] / pc.tot_cnt[1] as f64)
            };
            if avg_gain < cfg.gain_ratio * est {
                self.cut_skipped += 1;
                return self.cut_skipped % 64 == 0;
            }
        }
        true
    }

    /// Record the bound gain of a cut pass.
    fn record_cut_gain(&mut self, gain: f64) {
        let mut g = self.sh.cut_gain.lock().unwrap();
        g.0 += 1;
        let a = 1.0 / (g.0.min(20) as f64);
        g.1 += a * (gain - g.1);
    }

    /// Basis for the LP with cut rows `keep` (indices into the current
    /// active list) followed by `added` new rows with basic slacks, from a
    /// basis `stat` of the current LP. Dropped rows must be basic.
    fn remap_basis<T: Copy>(&self, stat: &[T], keep: &[usize], added: usize, fill: T) -> Vec<T> {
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
    fn switch_cuts(&mut self, keep: &[usize], added: Vec<CutRef>) {
        let w = self.eng.weights_by_var();
        let w = self.remap_basis(&w, keep, added.len(), 1.0);
        let ages: Vec<u16> = keep.iter().map(|&k| self.slack_age[k]).chain(std::iter::repeat_n(0, added.len())).collect();
        let mut ids: Vec<CutRef> = keep.iter().map(|&k| self.active[k].clone()).collect();
        ids.extend(added);
        self.set_active(std::sync::Arc::new(ids));
        self.slack_age = ages;
        self.eng.seed_weights(w);
    }

    /// Cut rounds at a node: violated pool cuts and newly separated globally
    /// valid cuts enter the LP (cuts that stayed slack leave it), and the LP
    /// is re-solved. Returns the final LP result, which belongs to the
    /// (possibly changed) active cut set.
    fn node_cuts(&mut self, lb: &[f64], ub: &[f64], mut r: LpResult) -> Result<LpResult, SolveError> {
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
            let mut cands: Vec<(f64, CutRef)> = Vec::new();
            {
                let in_lp: std::collections::HashSet<u32> = self.active.iter().map(|c| c.id).collect();
                let pool = self.sh.cut_pool.read().unwrap();
                for c in &pool.cuts {
                    if in_lp.contains(&c.id) {
                        continue;
                    }
                    let e = c.efficacy(x);
                    if e > *NODE_CUT_MIN_EFFICACY {
                        c.age.store(0, AO::Relaxed);
                        cands.push((e, c.clone()));
                    } else {
                        c.age.fetch_add(1, AO::Relaxed);
                    }
                }
            }
            let sep = self.c.sep.as_ref().unwrap();
            let (lbm, ubm) = {
                let b = self.sh.bounds.read().unwrap();
                let s = &self.data.col_scale;
                ((0..n).map(|j| b.0[j] * s[j]).collect::<Vec<f64>>(), (0..n).map(|j| b.1[j] * s[j]).collect::<Vec<f64>>())
            };
            let xm: Vec<f64> = (0..n).map(|j| x[j] * self.data.col_scale[j]).collect();
            let mut new = crate::cuts::separate_global(sep, self.sep_round, &self.is_int, &xm, self.model, self.m0, &lbm, &ubm);
            self.sep_round += 1;
            // GMI from the node tableau, complemented with global bounds
            let nt = cm + n;
            if cfg.gmi && (0..nt).all(|k| self.eng.status(k) == r.stat[k]) {
                let cur = self.cur.clone();
                let mut clb = cur.lb.clone();
                let mut cub = cur.ub.clone();
                {
                    let b = self.sh.bounds.read().unwrap();
                    clb[cm..].copy_from_slice(&b.0);
                    cub[cm..].copy_from_slice(&b.1);
                }
                new.extend(crate::cuts::gmi_from_engine(&mut self.eng, &cur, &clb, &cub, &self.c.is_int, &xm, 100));
            }
            let new = crate::cuts::select(new, n, self.model.num_nonzeros(), cfg.max_add);
            self.sh.sep_rounds.fetch_add(1, AO::Relaxed);
            // the best pool cuts and new cuts enter the LP (and new ones the pool)
            cands.sort_by(|a, b| b.0.total_cmp(&a.0));
            cands.truncate(cfg.max_add);
            if !new.is_empty() {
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
            if std::env::var_os("GLPK_RS_NODE_CUT_DEBUG").is_some() {
                eprintln!("node cut round: +{} cuts, {} rows, {} its, {:?}, obj {:.6e} -> {:.6e}", ids_added, self.cur.m, r2.iterations, r2.status, r.obj, r2.obj);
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
    fn age_cuts(&mut self, stat: &[St]) -> Option<Vec<St>> {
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
        let keep: Vec<usize> = (0..self.active.len()).filter(|&k| stat[m + k] != St::Basic || self.slack_age[k] < self.cut_cfg.age).collect();
        let basis = self.remap_basis(stat, &keep, 0, St::Basic);
        self.switch_cuts(&keep, Vec::new());
        Some(basis)
    }

    // ----- main loop ----------------------------------------------------------------

    /// Take a node from the shared pool, waiting while other workers may
    /// still produce nodes. Returns `None` when the search is over.
    fn acquire(&self) -> Option<Node> {
        let mut p = self.sh.pool.lock().unwrap();
        loop {
            if p.done || self.sh.stopping.load(AO::Relaxed) {
                return None;
            }
            if let Some(n) = p.pop() {
                p.active += 1;
                return Some(n);
            }
            if p.active == 0 {
                p.done = true;
                self.sh.finished.store(true, AO::SeqCst);
                self.sh.cv.notify_all();
                return None;
            }
            p = self.sh.cv.wait_timeout(p, Duration::from_millis(5)).unwrap().0;
        }
    }

    /// This worker no longer holds a node.
    fn release(&self, give_back: Option<Node>) {
        let mut p = self.sh.pool.lock().unwrap();
        if let Some(n) = give_back {
            p.push(n);
        }
        p.active -= 1;
        if p.active == 0 && p.len() == 0 {
            p.done = true;
            self.sh.finished.store(true, AO::SeqCst);
        }
        self.sh.cv.notify_all();
    }

    fn push(&self, n: Node) {
        self.sh.pool.lock().unwrap().push(n);
        self.sh.cv.notify_one();
    }

    /// Feasibility Jump on a spare worker while the root is processed;
    /// after each feasible point, search again with an objective cutoff.
    fn run_fj(&mut self) {
        let limit = self.opts.time_limit.map_or(40.0, |t| t.as_secs_f64());
        let budget = std::time::Duration::from_secs_f64((0.05 * limit).clamp(0.3, 2.0));
        let mut deadline = Instant::now() + budget;
        if let Some(d) = self.params.deadline {
            deadline = deadline.min(d);
        }
        let mut model = self.orig.clone();
        let obj: crate::LinExpr = (0..self.n).map(|j| crate::Var(j) * self.orig.cols[j].obj).sum();
        let mut cut_row: Option<crate::Constr> = None;
        for round in 0..20u64 {
            if Instant::now() >= deadline {
                return;
            }
            let seed = 0x9E37_79B9 ^ (self.id as u64) ^ (round << 32);
            let abort = || self.sh.finished.load(AO::Relaxed) || self.sh.stopping.load(AO::Relaxed);
            let Some(x) = crate::fj::feasibility_jump(&model, deadline, 20_000_000, seed, &abort) else { return };
            // complete the point: fix the integers, solve the LP over the rest
            let mut sub = self.orig.clone();
            for j in 0..self.n {
                if self.is_int[j] {
                    sub.set_bounds(crate::Var(j), x[j]);
                }
            }
            let o = Options {
                relax_integrality: true,
                mip_start: None,
                warm_start: None,
                threads: 1,
                lp_threads: 1,
                concurrent: false,
                verbose: false,
                time_limit: Some(budget),
                ..self.opts.clone()
            };
            let xm = match sub.solve(&o) {
                Ok(crate::Outcome::Optimal(sol)) => sol.values().to_vec(),
                _ => x,
            };
            let xi: Vec<f64> = (0..self.n).map(|j| xm[j] / self.data.col_scale[j]).collect();
            if self.try_incumbent(&xi) && self.opts.verbose {
                eprintln!("feasibility jump found an incumbent");
            }
            // ask for a strictly better objective next time
            let z = self.to_user(self.z_inc());
            if !z.is_finite() {
                return;
            }
            let delta = 1e-4 * z.abs().max(1.0);
            let off = self.orig.obj_offset;
            let b = match self.orig.sense {
                crate::Sense::Minimize => (f64::NEG_INFINITY, z - delta - off),
                crate::Sense::Maximize => (z + delta - off, f64::INFINITY),
            };
            match cut_row {
                Some(c) => model.set_constr_bounds(c, b),
                None => cut_row = Some(model.add_constr(obj.clone(), b)),
            }
        }
    }

    fn run(&mut self) {
        if self.id == 1 && self.opts.heuristic_depth == 0 && !self.has_incumbent() {
            self.run_fj();
        }
        let mut lb = vec![0.0; self.n];
        let mut ub = vec![0.0; self.n];
        let mut next: Option<Node> = None;
        loop {
            if self.sh.stopping.load(AO::Relaxed) {
                if let Some(nd) = next.take() {
                    self.release(Some(nd));
                }
                break;
            }
            if self.timed_out() {
                self.sh.set_stop(Limit::Time);
                continue;
            }
            let node = match next.take() {
                Some(nd) => nd,
                None => match self.acquire() {
                    Some(nd) => nd,
                    None => break,
                },
            };
            match self.process(node, &mut lb, &mut ub) {
                Ok(Some(child)) => next = Some(child),
                Ok(None) => self.release(None),
                Err(e) => {
                    self.sh.set_early(Err(e));
                    self.release(None);
                    break;
                }
            }
        }
    }

    /// Process one node; returns the child to continue with (plunging).
    fn process(&mut self, node: Node, lb: &mut [f64], ub: &mut [f64]) -> Result<Option<Node>, SolveError> {
        if node.bound >= self.z_inc() - self.prune_tol() {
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

        // node bounds: global bounds intersected with the branching changes
        {
            let b = self.sh.bounds.read().unwrap();
            lb.copy_from_slice(&b.0);
            ub.copy_from_slice(&b.1);
        }
        let mut empty = false;
        let mut path = node.changes.as_deref();
        while let Some(p) = path {
            let (j, l, u) = p.bound;
            lb[j] = lb[j].max(l);
            ub[j] = ub[j].min(u);
            empty |= lb[j] > ub[j];
            path = p.parent.as_deref();
        }
        if empty || !self.propagate(lb, ub) {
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
        let mut r = match self.lp(lb, ub, start_basis, None) {
            Ok(r) => r,
            Err(e) => {
                // The node LP failed numerically. Keep the search complete by
                // splitting the widest integer domain without LP information.
                let Some(&j) = self.int_cols.iter().filter(|&&j| lb[j] < ub[j]).max_by(|&&a, &&b| {
                    let wa = (ub[a] - lb[a]).min(1e9);
                    let wb = (ub[b] - lb[b]).min(1e9);
                    wa.total_cmp(&wb)
                }) else {
                    return Err(e);
                };
                let mid = if ub[j].is_finite() && lb[j].is_finite() { ((lb[j] + ub[j]) / 2.0).floor() } else if lb[j].is_finite() { lb[j] } else { ub[j] - 1.0 };
                for bound in [(j, f64::NEG_INFINITY, mid), (j, mid + 1.0, f64::INFINITY)] {
                    self.push(Node {
                        changes: Some(std::sync::Arc::new(Path { bound, parent: node.changes.clone() })),
                        basis: None,
                        cuts: node.cuts.clone(),
                        bound: node.bound,
                        depth: node.depth + 1,
                        branch: None,
                    });
                }
                return Ok(None);
            }
        };
        if let Some((j, up, dist, parent_z)) = node.branch {
            if r.status == LpStatus::Optimal {
                self.record_pc(j, up, dist, r.obj - parent_z);
            }
        }
        let mut cut_pass = false;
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
                let out = unbounded_or_infeasible(self.model, self.data, self.opts, self.params, self.start);
                self.sh.set_early(out);
                return Ok(None);
            }
            LpStatus::Infeasible if is_root => {
                self.sh.set_early(Ok(Outcome::Infeasible));
                return Ok(None);
            }
            LpStatus::Optimal => {}
            LpStatus::Infeasible => {
                if let Some(rho) = self.eng.farkas.take() {
                    self.add_conflict(&rho);
                }
                return Ok(None);
            }
            LpStatus::Cutoff => {
                if cutoff_proofs() {
                    self.add_cutoff_proof(&r, lb, ub);
                }
                return Ok(None);
            }
            _ => return Ok(None),
        }
        // cut rounds (once per node; the result goes through the checks above)
        if !cut_pass && self.want_node_cuts(node.depth) && !self.fractional(&r.x[self.cur.m..]).is_empty() && r.obj < self.cutoff() {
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

        let mut z = r.obj;
        if self.obj_integral {
            z = (z - 1e-6 * (1.0 + z.abs())).ceil();
        }
        if z >= self.z_inc() - self.prune_tol() {
            if cutoff_proofs() && r.obj >= self.cutoff() {
                self.add_cutoff_proof(&r, lb, ub);
            }
            return Ok(None);
        }
        let cm = self.cur.m;
        let x = r.x[cm..].to_vec();
        if is_root {
            *self.sh.root.lock().unwrap() = Some((r.obj, x.clone(), r.d[cm..].to_vec()));
            self.reduced_cost_fixing();
        }

        let frac = self.fractional(&x);
        if frac.is_empty() {
            self.try_incumbent(&x);
            return Ok(None);
        }
        self.simple_rounding(&x);
        let periodic = self.id == 0 && self.local_nodes % 100 == 0;
        if is_root || periodic {
            // heuristics are best effort: numerical failures just end them
            let _ = self.dive(lb, ub, &r.stat, &x);
            if is_root {
                let _ = self.rens(&x, lb, ub);
                if !self.has_incumbent() {
                    let _ = self.feasibility_pump(lb, ub, &r.stat, &x);
                }
            }
        }
        if self.has_incumbent() && (is_root || (self.id == 0 && self.local_nodes % self.rins_interval == 0)) {
            if !self.rins(&x).unwrap_or(false) {
                self.rins_interval = (self.rins_interval * 2).min(10_000);
            } else if self.opts.verbose {
                eprintln!("RINS improved the incumbent");
            }
        }
        // heuristics may have found an incumbent that prunes this node
        if z >= self.z_inc() - self.prune_tol() {
            return Ok(None);
        }
        // Restart: reduced-cost fixing (with improving incumbents) removed
        // many integer columns, so presolve and cut again on the smaller
        // problem. Checked at the root and periodically, at most once.
        let check_restart = is_root || (self.id == 0 && self.local_nodes % 1000 == 0);
        if check_restart && self.opts.restart_depth < MAX_RESTARTS && self.opts.heuristic_depth == 0 && self.sh.incumbent.lock().unwrap().is_some() {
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
                self.sh.restart.store(true, AO::SeqCst);
                self.sh.set_stop(Limit::Nodes);
                return Ok(None);
            }
        }

        let (j, sb_gains) = self.select_branch(&frac, &x, lb, ub, &r.stat, z)?;
        if z >= self.z_inc() - self.prune_tol() {
            return Ok(None);
        }
        let v = x[j];
        let f = v - v.floor();
        let stat = match self.age_cuts(&r.stat) {
            Some(b) => b,
            None => r.stat.clone(),
        };
        let large = self.sh.pool.lock().unwrap().len() > POOL_BASIS_LIMIT;
        let basis = (!large).then(|| std::sync::Arc::new(stat));
        let cuts = self.active.clone();
        let child = |bound: (usize, f64, f64), up: bool| {
            let changes = Some(std::sync::Arc::new(Path { bound, parent: node.changes.clone() }));
            let g = sb_gains[up as usize];
            Node {
                changes,
                basis: basis.clone(),
                cuts: cuts.clone(),
                bound: if g.is_finite() { z + g } else { f64::INFINITY },
                depth: node.depth + 1,
                branch: Some((j, up, if up { 1.0 - f } else { f }, r.obj)),
            }
        };
        let down = child((j, f64::NEG_INFINITY, v.floor()), false);
        let up = child((j, v.ceil(), f64::INFINITY), true);
        let (first, second) = if f > 0.5 { (up, down) } else { (down, up) };
        if self.opts.verbose && nodes % 1000 == 0 {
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
                self.push(second);
                None
            }
            NodeSelection::DepthFirst | NodeSelection::Hybrid => {
                self.push(second);
                Some(first)
            }
        })
    }
}

/// The LP relaxation is unbounded, so the MIP is either unbounded or
/// infeasible (for rational data). Decide by searching for any integer
/// feasible point with a zero objective.
fn unbounded_or_infeasible(
    model: &Model,
    data: &LpData,
    opts: &Options,
    params: &LpParams,
    start: Instant,
) -> Result<Outcome, SolveError> {
    let mut feas = data.clone();
    feas.c.fill(0.0);
    Ok(match solve(model, &feas, opts, params, start)? {
        Outcome::Optimal(_) => Outcome::Unbounded,
        Outcome::Infeasible => Outcome::Infeasible,
        Outcome::Unbounded => unreachable!("zero objective cannot be unbounded"),
        Outcome::Stopped { limit, .. } => Outcome::Stopped { limit, best: None },
    })
}
