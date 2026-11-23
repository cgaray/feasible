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
use crate::solution::{BasisStatus as St, Branching, Error, Internal, Limit, NodeSelection, Options, Outcome, Solution, Stats};
use crate::solve::internal_basis;

/// Branching observations before a pseudocost is trusted.
const RELIABILITY: u32 = 4;

/// Maximum strong-branching candidates per node.
const SB_CANDIDATES: usize = 8;
/// Strong-branching iterations may reach this multiple of the other LP
/// iterations, plus an offset scaled with problem size.
const SB_WORK_QUOT: f64 = 1.0;
const SB_WORK_OFFSET: f64 = 20_000.0;
/// Look-ahead: stop strong branching after this many consecutive candidates
/// without improving the best score (Achterberg, Koch & Martin 2005).
const SB_LOOKAHEAD: usize = 8;

/// Branching decisions from the root as a shared linked list (siblings
/// share their common prefix): `(col, lb, ub)` to intersect with the global
/// bounds; propagation re-derives the implied bounds.
struct Path {
    bound: (usize, f64, f64),
    /// Branching kind for dynamic orbital fixing:
    /// 0 = non-binary / GUB branch, 1 = binary down (`<= 0`), 2 = binary up (`>= 1`),
    /// 3 = non-branching propagated fixing (ignored by orbital fixing).
    kind: u8,
    parent: Option<std::sync::Arc<Path>>,
}

impl Drop for Path {
    /// Unlink iteratively: the default recursive drop of a long path (deep
    /// dives on an unbounded integer lattice) overflows the stack.
    fn drop(&mut self) {
        let mut next = self.parent.take();
        while let Some(p) = next {
            next = match std::sync::Arc::try_unwrap(p) {
                Ok(mut inner) => inner.parent.take(),
                Err(_) => None, // still shared: another path keeps it
            };
        }
    }
}

/// Whether an equality row over integer columns with integral coefficients
/// has a right-hand side that is not a multiple of the coefficients' gcd
/// (e.g. `3x + 3y = 2`): no integer point satisfies it, but with unbounded
/// columns the search tree would never end.
fn lattice_infeasible(model: &Model) -> bool {
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    let integral = |v: f64| v.is_finite() && v.abs() < 1e15 && v.fract() == 0.0;
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); model.rows.len()];
    for (j, col) in model.cols.iter().enumerate() {
        for &(i, a) in &col.coefs {
            rows[i].push((j, a));
        }
    }
    let single_row = rows.iter().zip(&model.rows).any(|(row, r)| {
        if r.lb != r.ub || !integral(r.lb) || row.is_empty() {
            return false;
        }
        let mut g = 0u64;
        for &(j, a) in row {
            if !model.cols[j].integer || !integral(a) {
                return false;
            }
            g = gcd(g, a.abs() as u64);
        }
        g > 1 && !(r.lb.abs() as u64).is_multiple_of(g)
    });
    single_row || crate::lattice::diophantine_infeasible(model)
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

/// A learned bound disjunction (conflict clause): at least one literal
/// holds in every improving solution. Literal `(j, true, v)` is `x_j >= v`,
/// `(j, false, v)` is `x_j <= v` (integer columns only).
struct Clause {
    lits: Vec<(u32, bool, f64)>,
}

/// Shared append-only log of learned constraints: workers index the
/// entries they have not seen yet; the oldest half is dropped when full.
struct Log<T> {
    /// Sequence number of `items[0]`.
    base: u64,
    items: Vec<std::sync::Arc<T>>,
}

impl<T> Log<T> {
    fn new(items: Vec<std::sync::Arc<T>>) -> Log<T> {
        Log { base: 0, items }
    }
    fn push(&mut self, x: std::sync::Arc<T>, cap: usize) {
        self.items.push(x);
        if self.items.len() > cap {
            let k = self.items.len() - cap / 2;
            self.items.drain(..k);
            self.base += k as u64;
        }
    }
    fn end(&self) -> u64 {
        self.base + self.items.len() as u64
    }
}

/// A worker's propagation index of the learned constraints: column
/// occurrences of the dual proofs and two watched literals per clause.
#[derive(Default)]
struct PropIndex {
    lin: Vec<std::sync::Arc<Conflict>>,
    lin_occ: Vec<Vec<u32>>,
    lin_seen: u64,
    cls: Vec<std::sync::Arc<Clause>>,
    /// Positions of the two watched literals.
    cls_w: Vec<[u32; 2]>,
    /// Propagations and conflicts caused (kept when the index is trimmed).
    cls_act: Vec<u32>,
    /// Clauses watching a literal falsified by the bound `2 * col + upper`.
    watch: Vec<Vec<u32>>,
    cls_seen: u64,
    /// Row queue (model rows, then dual proofs) and membership flags.
    row_q: Vec<u32>,
    in_q: Vec<bool>,
}

impl PropIndex {
    fn add_lin(&mut self, c: std::sync::Arc<Conflict>) {
        let id = self.lin.len() as u32;
        for &j in &c.idx {
            self.lin_occ[j].push(id);
        }
        self.lin.push(c);
    }
    fn add_clause(&mut self, c: std::sync::Arc<Clause>, act: u32) {
        if c.lits.len() < 2 {
            return;
        }
        let id = self.cls.len() as u32;
        for &(j, ge, _) in &c.lits[..2] {
            self.watch[2 * j as usize + ge as usize].push(id);
        }
        self.cls_w.push([0, 1]);
        self.cls_act.push(act);
        self.cls.push(c);
    }
    /// Index the entries of the shared logs not seen yet; trim to the
    /// limits (dual proofs: the newest half; clauses: the most active half).
    fn sync(&mut self, n: usize, lin: &RwLock<Log<Conflict>>, cls: &RwLock<Log<Clause>>) {
        if self.lin_occ.len() != n {
            self.lin_occ = vec![Vec::new(); n];
            self.watch = vec![Vec::new(); 2 * n];
        }
        {
            let log = lin.read().unwrap();
            if log.end() > self.lin_seen {
                let start = self.lin_seen.max(log.base);
                for k in start..log.end() {
                    self.add_lin(log.items[(k - log.base) as usize].clone());
                }
                self.lin_seen = log.end();
            }
        }
        {
            let log = cls.read().unwrap();
            if log.end() > self.cls_seen {
                let start = self.cls_seen.max(log.base);
                for k in start..log.end() {
                    self.add_clause(log.items[(k - log.base) as usize].clone(), 0);
                }
                self.cls_seen = log.end();
            }
        }
        if self.lin.len() > MAX_CONFLICTS {
            let keep: Vec<_> = self.lin.split_off(self.lin.len() - MAX_CONFLICTS / 2);
            self.lin.clear();
            self.lin_occ.iter_mut().for_each(|v| v.clear());
            for c in keep {
                self.add_lin(c);
            }
        }
        if self.cls.len() > MAX_CLAUSES {
            let mut order: Vec<usize> = (0..self.cls.len()).collect();
            // most active first, then newest
            order.sort_by(|&a, &b| self.cls_act[b].cmp(&self.cls_act[a]).then(b.cmp(&a)));
            order.truncate(MAX_CLAUSES / 2);
            order.sort_unstable();
            let old_cls = std::mem::take(&mut self.cls);
            let old_act = std::mem::take(&mut self.cls_act);
            self.cls_w.clear();
            self.watch.iter_mut().for_each(|v| v.clear());
            for k in order {
                self.add_clause(old_cls[k].clone(), old_act[k] / 2);
            }
        }
    }
}

/// Why a local bound was set (see `Trail`).
#[derive(Clone)]
enum Reason {
    /// A branching decision, a bound passed on from an ancestor, or a bound
    /// from a propagator without explanations: a literal of conflicts.
    Decision,
    /// Model row (internal index), from its upper (`true`) or lower side.
    Row(u32, bool),
    /// Stored dual proof, from its upper or lower side.
    Lin(std::sync::Arc<Conflict>, bool),
    /// Conflict clause.
    Clause(std::sync::Arc<Clause>),
}

/// The local bound changes of a node in the order they were made, each with
/// its reason (an implication graph for conflict analysis).
#[derive(Default)]
struct Trail {
    /// `(column, upper, new bound, reason, previous entry of the same
    /// column and side or NONE)`.
    ent: Vec<(u32, bool, f64, Reason, u32)>,
    /// Latest entry per `2 * column + upper` (NONE: the global bound).
    last: Vec<u32>,
    /// Start index of the current decision level (for 1-UIP conflict analysis).
    cur_level: usize,
}

const NONE: u32 = u32::MAX;

impl Trail {
    fn reset(&mut self, n: usize) {
        self.ent.clear();
        self.last.clear();
        self.last.resize(2 * n, NONE);
        self.cur_level = 0;
    }
    fn push(&mut self, j: usize, upper: bool, v: f64, r: Reason) {
        let k = 2 * j + upper as usize;
        self.ent.push((j as u32, upper, v, r, self.last[k]));
        self.last[k] = (self.ent.len() - 1) as u32;
    }
    fn pop(&mut self) {
        if let Some((j, upper, _, _, prev)) = self.ent.pop() {
            self.last[2 * j as usize + upper as usize] = prev;
        }
    }
    /// Latest entry of `(j, upper)` before position `before`.
    fn at(&self, j: usize, upper: bool, before: u32) -> u32 {
        let mut t = self.last[2 * j + upper as usize];
        while t != NONE && t >= before {
            t = self.ent[t as usize].4;
        }
        t
    }
}

/// Why propagation found a row infeasible.
enum Fail {
    /// The activity range misses the upper (`true`) or lower side.
    Side(bool),
    /// The bounds of a column crossed.
    Col(usize),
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

/// Node separation settings (overridable with `FEASIBLE_NODE_CUT_<NAME>`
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
    std::env::var(format!("FEASIBLE_NODE_CUT_{name}")).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

impl NodeCutCfg {
    fn from_env() -> NodeCutCfg {
        NodeCutCfg {
            // Separate at shallow nodes (depth <= 10) and periodically deeper
            // in the tree to tighten subproblem bounds without slowing every node.
            depth: node_cut_param("DEPTH", 10.0) as usize,
            freq: node_cut_param("FREQ", 4.0) as u64,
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

/// Fraction of the local violation of a dual proof that may be given up
/// to make it sparser (relaxing terms with global bounds).
fn env_flag0(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v != "0")
}

static NODE_RC: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !env_flag0("FEASIBLE_NO_NODE_RC"));
/// Branching on partitioning rows on LP plateaus (experimental, opt-in with
/// `FEASIBLE_GUB_BRANCHING=1`; can slow down node LPs on degenerate plateaus).
static GUB_BRANCHING: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("FEASIBLE_GUB_BRANCHING").is_ok_and(|v| v != "0"));
static PASS_FIXINGS: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !env_flag0("FEASIBLE_NO_PASS_FIXINGS"));

/// Decay of conflict scores (the weight of new conflicts grows by 1/decay).
const CONFLICT_DECAY: f64 = 0.98;

/// Weights of the hybrid branching score components besides pseudocosts.
#[derive(Clone, Copy)]
struct HybridW {
    conflict: f64,
    inference: f64,
    cutoff: f64,
}

static HYBRID_W: std::sync::LazyLock<HybridW> = std::sync::LazyLock::new(|| {
    let f = |k: &str, d: f64| std::env::var(format!("FEASIBLE_HYB_{k}")).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    HybridW { conflict: f("CONFLICT", 0.01), inference: f("INFERENCE", 1e-4), cutoff: f("CUTOFF", 1e-4) }
});

/// Largest magnitude of a bound that propagation records. Larger bounds
/// carry no information and, summed into activities, their rounding errors
/// swamp the tolerances (spurious "infeasible" rows on unbounded integers).
const BOUND_MAX: f64 = 1e9;

/// Maximum number of stored conflict clauses.
const MAX_CLAUSES: usize = 10_000;

/// Conflict analysis of propagation and LP infeasibility (off with
/// FEASIBLE_NO_CONFLICT_ANALYSIS=1).
static CONFLICT_ANALYSIS: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !env_flag0("FEASIBLE_NO_CONFLICT_ANALYSIS"));
static CUTOFF_ANALYSIS: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !env_flag0("FEASIBLE_NO_CUTOFF_ANALYSIS"));
static CLAUSE_LEN_FRAC: std::sync::LazyLock<f64> =
    std::sync::LazyLock::new(|| std::env::var("FEASIBLE_CLAUSE_LEN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.1));

/// A proof-row coefficient this small next to the largest one is round-off
/// left from recomputing `c + y A` for a basic column, whose exact value is
/// zero; relaxing it with an infinite bound would discard the whole proof on
/// models with unbounded continuous columns.
fn is_roundoff(v: f64, bmax: f64) -> bool {
    v.abs() <= 1e-12 * bmax.max(1.0)
}

fn cutoff_proofs() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("FEASIBLE_CUTOFF_PROOF").is_ok_and(|v| v != "0"));
    *ON
}

/// Search statistics counters (indices into `Shared.ev`).
#[derive(Clone, Copy)]
enum Ev {
    PrunePop,
    PruneProp,
    PruneLpInf,
    PruneLpCutoff,
    PruneBound,
    Branched,
    ConflictsAdded,
    CutoffProofs,
    NodeFixings,
    Clauses,
    GubBranched,
}
const EV_COUNT: usize = 11;
const EV_NAMES: [&str; EV_COUNT] = [
    "prune_pop",
    "prune_prop",
    "prune_lp_inf",
    "prune_lp_cutoff",
    "prune_bound",
    "branched",
    "conflicts",
    "cutoff_proofs",
    "node_fixings",
    "clauses",
    "gub_branched",
];

/// Open nodes above which new nodes are stored without a basis.
const POOL_BASIS_LIMIT: usize = 100_000;

/// A branching of the search: node `node` split on `x_col <= k` (child
/// `down`) and `x_col >= k + 1` (child `up`); the root is node 0.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(feature = "exact"), allow(dead_code))]
pub(crate) struct TreeSplit {
    pub node: u64,
    pub col: usize,
    pub k: f64,
    pub down: u64,
    pub up: u64,
}

struct Node {
    /// Identifies the node in a recorded tree (`Internal::tree`).
    id: u64,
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
    /// Bounds tightened (against the global bounds) at the parent after
    /// its propagation, for the inference history.
    ntight: u32,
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
    /// The columns that must be integral (`int_cols` without the implied
    /// integers): branching candidates.
    branch_cols: Vec<usize>,
    /// Number of constraints that may become violated when `x_j` decreases / increases.
    down_locks: Vec<u32>,
    up_locks: Vec<u32>,
    obj_integral: bool,
    /// Symmetry handling propagated at every node (see `symmetry.rs`).
    sym: Option<&'a crate::symmetry::Symmetry>,
    /// Separation structures for cuts at tree nodes (None: no node cuts).
    sep: Option<crate::cuts::SepData>,
    /// Number of rows of `model` that are not root cuts.
    m0: usize,
    cut_cfg: NodeCutCfg,
    /// A known good solution (internal space) that learned constraints are
    /// checked against (`FEASIBLE_DEBUG_SOLUTION=file` with "name value"
    /// lines, as written by `feasible --print-solution`; for debugging).
    debug_x: Option<Vec<f64>>,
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
    /// Inference history: bound changes that propagation derived after
    /// branching on a column (sum and count per direction).
    inf_sum: [Vec<f64>; 2],
    inf_cnt: [Vec<u32>; 2],
    inf_tot: [f64; 2],
    inf_tot_cnt: [u64; 2],
    /// Children of a branching on the column that were pruned by
    /// propagation or an infeasible or cut-off LP.
    cutoffs: [Vec<u32>; 2],
    cutoff_tot: [u64; 2],
    /// Conflict score: occurrences in learned proofs, with exponentially
    /// growing weights so that recent conflicts count more (VSIDS-like).
    conflict: Vec<f64>,
    conflict_w: f64,
    conflict_tot: f64,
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
    fn new(n: usize) -> Pc {
        Pc {
            sum: [vec![0.0; n], vec![0.0; n]],
            cnt: [vec![0; n], vec![0; n]],
            tot: [0.0; 2],
            tot_cnt: [0; 2],
            inf_sum: [vec![0.0; n], vec![0.0; n]],
            inf_cnt: [vec![0; n], vec![0; n]],
            inf_tot: [0.0; 2],
            inf_tot_cnt: [0; 2],
            cutoffs: [vec![0; n], vec![0; n]],
            cutoff_tot: [0; 2],
            conflict: vec![0.0; n],
            conflict_w: 1.0,
            conflict_tot: 0.0,
        }
    }
    fn record_inference(&mut self, j: usize, up: bool, k: f64, cutoff: bool) {
        let d = up as usize;
        self.inf_sum[d][j] += k;
        self.inf_cnt[d][j] += 1;
        self.inf_tot[d] += k;
        self.inf_tot_cnt[d] += 1;
        if cutoff {
            self.cutoffs[d][j] += 1;
            self.cutoff_tot[d] += 1;
        }
    }
    fn record_conflict(&mut self, idx: &[usize]) {
        for &j in idx {
            self.conflict[j] += self.conflict_w;
        }
        self.conflict_tot += self.conflict_w * idx.len() as f64;
        self.conflict_w /= CONFLICT_DECAY;
        if self.conflict_w > 1e100 {
            for v in &mut self.conflict {
                *v /= self.conflict_w;
            }
            self.conflict_tot /= self.conflict_w;
            self.conflict_w = 1.0;
        }
    }
    /// The non-pseudocost part of the hybrid branching score (Achterberg
    /// 2007, sec. 9.3): conflict, inference and cutoff scores, each
    /// normalized as `s / (s + average)` and weighted.
    fn hybrid_extra(&self, j: usize, w: &HybridW, n: usize) -> f64 {
        let norm = |s: f64, avg: f64| if s > 0.0 { s / (s + avg.max(1e-12)) } else { 0.0 };
        let mut sc = 0.0;
        if w.conflict > 0.0 && self.conflict_tot > 0.0 {
            sc += w.conflict * norm(self.conflict[j], self.conflict_tot / n as f64);
        }
        if w.inference > 0.0 {
            let v = |d: usize| {
                let avg = if self.inf_tot_cnt[d] > 0 { self.inf_tot[d] / self.inf_tot_cnt[d] as f64 } else { 0.0 };
                let val = if self.inf_cnt[d][j] > 0 { self.inf_sum[d][j] / self.inf_cnt[d][j] as f64 } else { avg };
                (val, avg)
            };
            let ((v0, a0), (v1, a1)) = (v(0), v(1));
            sc += w.inference * norm(Worker::score(v0, v1), Worker::score(a0, a1));
        }
        if w.cutoff > 0.0 {
            let v = |d: usize| {
                let c = (self.inf_cnt[d][j] as f64).max(1.0);
                let tc = (self.inf_tot_cnt[d] as f64).max(1.0);
                (self.cutoffs[d][j] as f64 / c, self.cutoff_tot[d] as f64 / tc)
            };
            let ((v0, a0), (v1, a1)) = (v(0), v(1));
            sc += w.cutoff * norm(Worker::score(v0, v1), Worker::score(a0, a1));
        }
        sc
    }
    /// Pseudocost score of the average column (for normalization).
    fn avg_score(&self) -> f64 {
        let a = |d: usize| if self.tot_cnt[d] > 0 { self.tot[d] / self.tot_cnt[d] as f64 } else { 1.0 };
        Worker::score(0.5 * a(0), 0.5 * a(1))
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

#[derive(Clone, Copy)]
enum DiveMode {
    Fractional,
    CoefficientLock,
    Pseudocost,
}

/// Multi-armed bandit (UCB1 with exponential discounting) coordinating
/// sub-MIP primal neighborhoods (RINS, DINS, Local Branching; Hendel 2022).
struct AlnsBandit {
    reward: [f64; 3],
    calls: [f64; 3],
    total: f64,
}

impl Default for AlnsBandit {
    fn default() -> Self {
        Self { reward: [0.0; 3], calls: [0.0; 3], total: 0.0 }
    }
}

impl AlnsBandit {
    fn select(&self) -> usize {
        for a in 0..3 {
            if self.calls[a] < 0.5 {
                return a;
            }
        }
        let ln_t = (self.total + 1.0).ln().max(0.0);
        let mut best = 0;
        let mut best_sc = f64::NEG_INFINITY;
        for a in 0..3 {
            let mean = self.reward[a] / self.calls[a];
            let sc = mean + (2.0 * ln_t / self.calls[a]).sqrt();
            if sc > best_sc {
                best_sc = sc;
                best = a;
            }
        }
        best
    }
    fn record(&mut self, arm: usize, improved: bool, secs: f64) {
        const GAMMA: f64 = 0.85;
        self.reward[arm] = GAMMA * self.reward[arm] + if improved { 1.0 / (0.1 + secs) } else { 0.0 };
        self.calls[arm] = GAMMA * self.calls[arm] + 1.0;
        self.total = self.calls.iter().sum();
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
    /// Root LP objective, column values, reduced costs, and basis statuses.
    root: Mutex<Option<(f64, Vec<f64>, Vec<f64>, Vec<St>)>>,
    nodes: AtomicU64,
    iterations: AtomicU64,
    stop: Mutex<Option<Limit>>,
    stopping: AtomicBool,
    /// Early result (root infeasible/unbounded) or error.
    early: Mutex<Option<Result<Outcome, Error>>>,
    conflicts: RwLock<Log<Conflict>>,
    /// Conflict clauses from conflict analysis.
    clauses: RwLock<Log<Clause>>,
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
    alns: Mutex<AlnsBandit>,
    sb_iters: AtomicU64,
    /// Search statistics (see `Ev`), printed with `verbose`.
    ev: [AtomicU64; EV_COUNT],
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
}

/// The debug solution named by `FEASIBLE_DEBUG_SOLUTION`, in internal space.
fn load_debug_solution(model: &Model, data: &LpData) -> Option<Vec<f64>> {
    let path = std::env::var_os("FEASIBLE_DEBUG_SOLUTION")?;
    let text = std::fs::read_to_string(path).ok()?;
    let mut x = vec![0.0; model.num_vars()];
    for line in text.lines() {
        let mut it = line.split_whitespace();
        if let (Some(name), Some(v), None) = (it.next(), it.next(), it.next())
            && let (Some(var), Ok(v)) = (model.var_by_name(name), v.parse::<f64>())
        {
            x[var.index()] = v / data.col_scale[var.index()];
        }
    }
    eprintln!("debug solution loaded ({} columns)", x.len());
    Some(x)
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
    pub model: Model,
    pub col_scale: Vec<f64>,
    pub c: Vec<f64>,
    pub items: Vec<Learned>,
}

#[cfg(test)]
thread_local! {
    /// Set to `Some` to record the learned constraints of the solves on
    /// this thread.
    pub(crate) static LEARNED: std::cell::RefCell<Option<Vec<LearnedRun>>> = const { std::cell::RefCell::new(None) };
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
    fn set_early(&self, r: Result<Outcome, Error>) {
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
}

impl Ctx<'_> {
    /// The searched model (with its cuts) with the original integrality:
    /// implied integers become continuous again, for sub-solves.
    fn searched_model(&self) -> Model {
        let mut m = self.model.clone();
        for (c, o) in m.cols.iter_mut().zip(&self.orig.cols) {
            c.integer = o.integer;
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

pub(crate) fn solve(model: &Model, data: &LpData, opts: &Options, params: &LpParams, start: Instant) -> Result<Outcome, Error> {
    if lattice_infeasible(model) {
        return Ok(Outcome::Infeasible);
    }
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
    // simplex iterations of the root cut loop (reported with the search's)
    let mut root_iterations = 0;
    // implied integers: integral for cuts and propagation, never branched on
    let implied = {
        let mut m = model.clone();
        (crate::mip_presolve::mark_implied_integers(&mut m) > 0).then_some(m)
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
    let mut sep_saved: Option<crate::cuts::SepData> = None;
    if opts.cuts
        && let Some((work, basis, pool, sep)) = root_cuts(model, opts, params, sym, &mut root_iterations, &mut sep_saved)?
    {
        let wdata = LpData::from_model_scaled(&work);
        let m0 = model.num_constrs();
        return branch_and_bound(&work, orig, &wdata, opts, params, start, basis, pool, sym, sep, m0, root_iterations);
    }
    let warm = opts.warm_start.as_ref().and_then(|b| internal_basis(model, b));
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
    )
}

/// Consecutive weak root cut rounds before the loop stops. Cutting-plane
/// progress is often lumpy (several near-flat rounds before a bound jump),
/// so a short patience window avoids stopping prematurely.
const CUT_STALL_ROUNDS: usize = 6;

/// Root cutting-plane rounds. Returns the model with the cuts that are tight
/// at the final root LP, a warm-start basis, and the sparse non-binding cuts
/// (still globally valid; used in propagation).
#[allow(clippy::type_complexity)]
fn root_cuts(
    model: &Model,
    opts: &Options,
    params: &LpParams,
    sym: Option<&crate::symmetry::Symmetry>,
    iterations: &mut u64,
    sep_out: &mut Option<crate::cuts::SepData>,
) -> Result<Option<(Model, Option<Vec<St>>, Vec<crate::cuts::Cut>, Option<crate::cuts::SepData>)>, Error> {
    let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
    let obj_vec: Vec<f64> = model.cols.iter().map(|c| c.obj).collect();
    let zero_obj = obj_vec.iter().all(|&c| c == 0.0);
    let m0 = model.num_constrs();
    let n = model.num_vars();
    let mut cuts: Vec<crate::cuts::Cut> = Vec::new();
    let append_cuts = |w: &mut Model, added: &[crate::cuts::Cut]| {
        for cut in added {
            let mut e = crate::LinExpr::new();
            for &(j, c) in &cut.coefs {
                e.add_term(crate::Var(j), c);
            }
            w.add_constr(e, (cut.rhs, f64::INFINITY));
        }
    };
    let build = |cuts: &[crate::cuts::Cut]| {
        let mut w = model.clone();
        append_cuts(&mut w, cuts);
        w
    };
    let mut work = model.clone();
    let base_data = LpData::from_model_scaled(model);
    let mut scaled_cuts: Vec<(Vec<usize>, Vec<f64>, f64)> = Vec::new();
    let mut basis: Option<Vec<St>> = opts.warm_start.as_ref().and_then(|b| internal_basis(model, b));
    let mut prev_weights: Option<Vec<f64>> = None;
    let mut first_obj = f64::NAN;
    let mut last_obj = f64::NEG_INFINITY;
    let mut final_res = None;
    let mut sep = None;
    let mut weak_run = 0usize;
    let mut x_stab: Option<Vec<f64>> = None;
    let mut tried_ipm_center = false;
    let t_root_cuts = Instant::now();
    let mut root_cut_budget = f64::INFINITY;
    let use_engine = matches!(params.method, crate::Method::Auto | crate::Method::Barrier | crate::Method::Pdlp);
    for round in 0..60 {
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
        let (res, mut eng_opt) = if use_engine {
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
            (crate::simplex::LpResult { status, obj, x: x_vals, d: Vec::new(), stat, iterations: iters }, Some(eng))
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
        // stop when the last few rounds contributed little to the total progress
        let weak = gain <= 0.001 * total.max(1e-9 * (1.0 + obj.abs()));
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
        let x_model: Vec<f64> = (0..n).map(|j| res.x[m + j] * d.col_scale[j]).collect();
        let lbm: Vec<f64> = (0..n).map(|j| lb[j] * d.col_scale[j]).collect();
        let ubm: Vec<f64> = (0..n).map(|j| ub[j] * d.col_scale[j]).collect();
        let sep = sep.get_or_insert_with(|| crate::cuts::SepData::new(model, &lbm, &ubm, params.deadline));
        let lp_time = t_lp.elapsed();
        if round == 0 {
            // Scale root cut budget to the initial LP solve time (and at most
            // 25% of the user's time limit) so large MIPs reach tree search.
            let mut b = (10.0 * lp_time.as_secs_f64()).clamp(1.0, 15.0);
            if let Some(tl) = opts.time_limit {
                b = b.min((0.25 * tl.as_secs_f64()).max(0.5));
            }
            root_cut_budget = b;
        }
        let t_sep = Instant::now();
        let mut new = if let Some(eng) = eng_opt.as_mut() {
            crate::cuts::separate_with_engine(eng, &d, &lb, &ub, &is_int, &x_model, &work, m0, &lbm, &ubm, sep)
        } else {
            crate::cuts::separate(&d, params, &lb, &ub, &res.stat, &is_int, &x_model, &work, m0, &lbm, &ubm, sep)
        };
        drop(eng_opt);
        if let Some(s) = sym {
            new.extend(s.separate_cuts(&x_model));
        }
        // In-out separation (Ben-Ameur & Neto): on zero-objective models or
        // degenerate root plateaus where simplex corners stall, compute an
        // interior point of the optimal face (via IPM without crossover) and
        // separate combinatorial cuts at a convex combination to cut deeper
        // into the relative interior of the face.
        if !tried_ipm_center && (zero_obj || (weak_run >= 2 && stalled_from_start)) {
            tried_ipm_center = true;
            let cap_secs = (0.2 * root_cut_budget).clamp(0.05, 0.5);
            x_stab = crate::ipm::interior_point(&d, &lb, &ub, params, cap_secs);
        }
        if let Some(xs) = &mut x_stab {
            let x_sep: Vec<f64> = (0..n).map(|j| 0.2 * xs[j] + 0.8 * x_model[j]).collect();
            let io_cuts = crate::cuts::separate_global(sep, round, &is_int, &x_sep, &work, m0, &lbm, &ubm);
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
            for j in 0..n {
                xs[j] = 0.5 * xs[j] + 0.5 * x_model[j];
            }
        }
        let sep_time = t_sep.elapsed();
        let new = crate::cuts::select(new, n, model.num_nonzeros(), 300, &obj_vec, &is_int, None, 0.90);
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
        if let Some(w) = prev_weights.as_mut() {
            w.splice(m..m, std::iter::repeat_n(1.0, new.len()));
        }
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
        *sep_out = sep;
        return Ok(None);
    }
    let kept: Vec<crate::cuts::Cut> = tight.iter().map(|&k| cuts[k].clone()).collect();
    let pool: Vec<crate::cuts::Cut> = (0..ncut_rows).filter(|&k| stat[m0 + k] == St::Basic).map(|k| cuts[k].clone()).collect();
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
    root_iterations: u64,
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
    let node_cuts = opts.cuts && opts.internal.heuristic_depth == 0 && (cut_cfg.depth > 0 || cut_cfg.freq > 0);
    let sep = node_cuts.then(|| {
        sep.unwrap_or_else(|| {
            let lbm: Vec<f64> = (0..n).map(|j| glb_root[j] * data.col_scale[j]).collect();
            let ubm: Vec<f64> = (0..n).map(|j| gub_root[j] * data.col_scale[j]).collect();
            crate::cuts::SepData::new(model, &lbm, &ubm, params.deadline)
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
        start,
        m,
        n,
        int_cols: (0..n).filter(|&j| is_int[j]).collect(),
        branch_cols: (0..n).filter(|&j| orig.cols[j].integer).collect(),
        down_locks,
        up_locks,
        is_int,
        obj_integral,
        sym,
        sep,
        m0,
        cut_cfg,
        debug_x: if opts.internal.heuristic_depth == 0 { load_debug_solution(model, data) } else { None },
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
    let sh = Shared {
        pool: Mutex::new(pool),
        cv: Condvar::new(),
        incumbent: Mutex::new(None),
        // an objective cutoff (MIP start) acts as the initial incumbent value
        z_inc: AtomicU64::new(
            opts.objective_cutoff
                .map_or(f64::INFINITY, |c| data.sign * (c - model.obj_offset) + 1e-9 * (1.0 + c.abs()))
                .to_bits(),
        ),
        bounds: RwLock::new((glb, gub)),
        pc: Mutex::new(Pc::new(n)),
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
        sep_nanos: AtomicU64::new(0),
        sep_rounds: AtomicU64::new(0),
        sep_calls: AtomicU64::new(0),
        sep_added: AtomicU64::new(0),
        sep_iters: AtomicU64::new(0),
        cut_gain: Mutex::new((0, 0.0)),
        alns: Mutex::new(AlnsBandit::default()),
        sb_iters: AtomicU64::new(0),
        ev: Default::default(),
        conflicts: RwLock::new(Log::new(
            cut_pool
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
                .collect(),
        )),
        clauses: RwLock::new(Log::new({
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
        })),
        cutoff_proofs: cutoff_proofs() || recording(),
        #[cfg(test)]
        learned: LEARNED.with(|l| l.borrow().is_some()).then(Default::default),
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
                    trail: Trail::default(),
                    ix: PropIndex::default(),
                    sep_round: 0,
                    sep_time: 0.0,
                    cut_skipped: 0,
                };
                w.run();
            });
        }
    });

    #[cfg(test)]
    if let Some(r) = &sh.learned {
        let items = std::mem::take(&mut *r.lock().unwrap());
        let run = LearnedRun { model: model.clone(), col_scale: data.col_scale.clone(), c: data.c[m..].to_vec(), items };
        LEARNED.with(|l| l.borrow_mut().as_mut().unwrap().push(run));
    }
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
    if opts.verbose {
        let ev: Vec<String> = (0..EV_COUNT).map(|k| format!("{} {}", EV_NAMES[k], sh.ev[k].load(AO::Relaxed))).collect();
        eprintln!(
            "search: nodes {}, {}, conflict pool {}, clause pool {}",
            sh.nodes.load(AO::Relaxed),
            ev.join(", "),
            sh.conflicts.read().unwrap().items.len(),
            sh.clauses.read().unwrap().items.len()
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
    let stats = Stats { iterations: sh.iterations.load(AO::SeqCst), nodes: sh.nodes.load(AO::SeqCst), ..Stats::default() };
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
    let start = incumbent.as_ref().map(|x| (0..c.n).map(|j| x[j] * c.data.col_scale[j]).collect());
    let time_limit = c.params.deadline.map(|d| d.saturating_duration_since(Instant::now()));
    let node_limit = c.opts.node_limit.map(|l| l.saturating_sub(nodes));
    let iteration_limit = c.opts.iteration_limit.map(|l| l.saturating_sub(iterations));
    let objective_cutoff = if incumbent.is_some() && z_inc.is_finite() {
        let inc_obj = c.data.sign * z_inc + c.model.obj_offset;
        Some(match (c.opts.objective_cutoff, c.orig.sense) {
            (Some(uc), crate::Sense::Minimize) => inc_obj.min(uc),
            (Some(uc), crate::Sense::Maximize) => inc_obj.max(uc),
            (None, _) => inc_obj,
        })
    } else {
        c.opts.objective_cutoff
    };
    let opts = Options {
        mip_start: start,
        warm_start: None,
        objective_cutoff,
        time_limit,
        node_limit,
        iteration_limit,
        internal: Internal { restart_depth: c.opts.internal.restart_depth + 1, ..c.opts.internal.clone() },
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
            let inc_better = match c.orig.sense {
                crate::Sense::Minimize => inc_sol.objective < sol.objective,
                crate::Sense::Maximize => inc_sol.objective > sol.objective,
            };
            if inc_better {
                if optimal {
                    return inc_sol;
                }
                let mut stats = sol.stats;
                stats.best_bound = match c.orig.sense {
                    crate::Sense::Minimize => stats.best_bound.min(inc_sol.objective),
                    crate::Sense::Maximize => stats.best_bound.max(inc_sol.objective),
                };
                stats.solve_time = c.start.elapsed();
                return Solution { stats, ..inc_sol };
            }
        }
        sol
    };
    // sh.bounds may include cutoff-derived deductions that exclude the saved
    // incumbent, so Infeasible on the tightened subproblem proves the saved
    // incumbent is optimal.
    Ok(match sub.solve(&opts)? {
        Outcome::Optimal(sol) => Outcome::Optimal(fix(sol, true)),
        Outcome::Stopped { limit, best } => {
            let best = match best {
                Some(sol) => Some(fix(sol, false)),
                None => {
                    let bound = sh.pool.lock().unwrap().min_bound().min(z_inc);
                    make_inc(bound)
                }
            };
            Outcome::Stopped { limit, best }
        }
        Outcome::Infeasible => match make_inc(z_inc) {
            Some(sol) => Outcome::Optimal(sol),
            None => Outcome::Infeasible,
        },
        other => other,
    })
}

fn make_solution(c: &Ctx, x_int: &[f64], bound: f64, stats: &Stats) -> Solution {
    let x: Vec<f64> = (0..c.n).map(|j| x_int[j] * c.data.col_scale[j]).collect();
    let x = polish(c, x);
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

/// Clean a MIP solution of tolerance noise: integer columns are rounded
/// exactly, and the continuous columns are recomputed by the LP over the
/// original model with the integers fixed (so equations hold to machine
/// precision instead of to the feasibility tolerance). Keeps `x` if that
/// LP does not solve to optimality.
fn polish(c: &Ctx, mut x: Vec<f64>) -> Vec<f64> {
    let orig = c.orig;
    if orig.num_vars() != x.len() {
        return x;
    }
    let mut continuous = false;
    for v in orig.vars() {
        if orig.is_integer(v) {
            x[v.index()] = x[v.index()].round();
        } else {
            continuous = true;
        }
    }
    if !continuous || c.opts.internal.heuristic_depth > 0 {
        return x;
    }
    let mut fixed = orig.clone();
    for v in orig.vars() {
        if orig.is_integer(v) {
            fixed.set_bounds(v, x[v.index()]);
        }
    }
    let opts = Options {
        relax_integrality: true,
        mip_start: None,
        warm_start: None,
        concurrent: false,
        threads: 1,
        verbose: false,
        progress: None,
        internal: Internal { lp_threads: None, ..c.opts.internal.clone() },
        ..c.opts.clone()
    };
    match fixed.solve(&opts) {
        Ok(Outcome::Optimal(sol)) => sol.values().to_vec(),
        _ => x,
    }
}

impl<'a> Worker<'a> {
    fn ev(&self, e: Ev) {
        self.sh.ev[e as usize].fetch_add(1, AO::Relaxed);
    }

    fn z_inc(&self) -> f64 {
        f64::from_bits(self.sh.z_inc.load(AO::Relaxed))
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
        let z = self.z_inc();
        let zu = self.to_user(z).abs();
        (self.opts.mip_gap * zu).max(1e-9 * (1.0 + z.abs().max(zu)))
    }

    fn cutoff(&self) -> f64 {
        // A finite cutoff also disables cost perturbation, which keeps the
        // dual objective a valid bound at every iteration.
        let z = self.z_inc();
        if z.is_finite() { z - self.prune_tol() } else { f64::MAX }
    }

    /// With 4 or more workers, the last one skips symmetry propagation.
    /// Symmetry handling keeps one representative per orbit of solutions,
    /// which can delay finding good incumbents when heuristics land outside
    /// the canonical representative; a worker searching the unrestricted space
    /// finds them while the others still prune symmetric subtrees. Sound: the
    /// restriction is global and preserves an optimum, so a node without it is
    /// a superset.
    fn free_worker(&self) -> bool {
        let workers = self.sh.held.len();
        workers >= 4 && self.id == workers - 1
    }

    fn timed_out(&self) -> bool {
        self.params.deadline.is_some_and(|d| Instant::now() >= d) || self.params.interrupted()
    }

    fn lp(&mut self, lb: &[f64], ub: &[f64], basis: Option<&[St]>, iter_limit: Option<u64>) -> Result<LpResult, Error> {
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
        self.branch_cols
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
        self.propagate_row_t(idx, val, rl, ru, lb, ub, None).ok()
    }

    /// `propagate_row` that records its bound changes on a trail with
    /// reasons `why(side)`, and on failure says why.
    #[allow(clippy::too_many_arguments)]
    fn propagate_row_t(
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
    /// starting from the bounds that differ from the global ones. Returns
    /// false if the bounds are infeasible.
    fn propagate(&mut self, lb: &mut [f64], ub: &mut [f64]) -> bool {
        let mut t = Trail::default();
        self.start_trail(&mut t, lb, ub, None);
        let mut ix = std::mem::take(&mut self.ix);
        let r = self.propagate_ev(&mut ix, &mut t, &[], lb, ub, false);
        self.ix = ix;
        r.is_ok()
    }

    /// Put the local bounds that are tighter than the global ones on a fresh
    /// trail, as decisions. Places the node's own branching decision last so
    /// 1-UIP resolution can identify the current decision level.
    fn start_trail(&self, t: &mut Trail, lb: &[f64], ub: &[f64], branch: Option<(usize, bool)>) {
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
    fn propagate_global(&mut self) {
        let (mut lb, mut ub) = {
            let b = self.sh.bounds.read().unwrap();
            (b.0.clone(), b.1.clone())
        };
        let mut t = Trail::default();
        t.reset(self.n);
        let mut ix = std::mem::take(&mut self.ix);
        ix.sync(self.n, &self.sh.conflicts, &self.sh.clauses);
        let r = self.propagate_ev(&mut ix, &mut t, &[], &mut lb, &mut ub, true);
        self.ix = ix;
        if r.is_err() || t.ent.is_empty() {
            return;
        }
        let mut b = self.sh.bounds.write().unwrap();
        for &(j, upper, v, _, _) in &t.ent {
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
    fn propagate_ev(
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
    fn propagate_ev_from(
        &self,
        ix: &mut PropIndex,
        t: &mut Trail,
        start_next: usize,
        branch_path: &[(usize, u8)],
        lb: &mut [f64],
        ub: &mut [f64],
        all_rows: bool,
    ) -> Result<(), Option<Vec<u32>>> {
        let d = self.data;
        let m = self.m;
        let nl = ix.lin.len();
        ix.in_q.clear();
        ix.in_q.resize(m + nl, all_rows);
        ix.row_q.clear();
        if all_rows {
            ix.row_q.extend((0..(m + nl) as u32).rev());
        }
        let budget = 20 * (m + nl) + 10_000;
        let mut work = 0;
        let mut next = start_next;
        let mut sym_buf: Option<(Vec<f64>, Vec<f64>)> = None;
        loop {
            while next < t.ent.len() {
                let (j, upper) = (t.ent[next].0 as usize, t.ent[next].1);
                next += 1;
                for p in d.col_start[j]..d.col_start[j + 1] {
                    let i = d.row_idx[p];
                    if !ix.in_q[i] {
                        ix.in_q[i] = true;
                        ix.row_q.push(i as u32);
                    }
                }
                for &c in &ix.lin_occ[j] {
                    let k = m + c as usize;
                    if !ix.in_q[k] {
                        ix.in_q[k] = true;
                        ix.row_q.push(k as u32);
                    }
                }
                Self::clause_event(ix, t, lb, ub, j, upper)?;
            }
            if let Some(i) = ix.row_q.pop() {
                let i = i as usize;
                ix.in_q[i] = false;
                work += 1;
                if work > budget {
                    break;
                }
                if i < m {
                    let (rl, ru) = (d.lb[i], d.ub[i]);
                    if !rl.is_finite() && !ru.is_finite() {
                        continue;
                    }
                    let r = d.row_start[i]..d.row_start[i + 1];
                    let (idx, val) = (&d.col_idx[r.clone()], &d.row_vals[r]);
                    let why = |side: bool| Reason::Row(i as u32, side);
                    if let Err(f) = self.propagate_row_t(idx, val, rl, ru, lb, ub, Some((&mut *t, &why))) {
                        return Err(self.initial_conflict(t, idx, val, rl, ru, lb, ub, f));
                    }
                } else {
                    let c = ix.lin[i - m].clone();
                    let why = |side: bool| Reason::Lin(c.clone(), side);
                    if let Err(f) = self.propagate_row_t(&c.idx, &c.val, c.lo, c.hi, lb, ub, Some((&mut *t, &why))) {
                        return Err(self.initial_conflict(t, &c.idx, &c.val, c.lo, c.hi, lb, ub, f));
                    }
                }
                continue;
            }
            // rows and clauses are at a fixpoint: symmetry handling (except
            // on the portfolio's free worker, see `free_worker`)
            let Some(s) = self.sym.filter(|_| !self.free_worker()) else { break };
            let (bl, bu) = sym_buf.get_or_insert_with(|| (lb.to_vec(), ub.to_vec()));
            bl.copy_from_slice(lb);
            bu.copy_from_slice(ub);
            if s.propagate_with_path(branch_path, lb, ub).is_none() {
                return Err(None);
            }
            let before = t.ent.len();
            for j in 0..self.n {
                if lb[j] > bl[j] {
                    t.push(j, false, lb[j], Reason::Decision);
                }
                if ub[j] < bu[j] {
                    t.push(j, true, ub[j], Reason::Decision);
                }
            }
            if t.ent.len() == before {
                break;
            }
        }
        Ok(())
    }

    /// Visit the clauses watching a literal that the new bound `(j, upper)`
    /// may have falsified: move the watch to another literal that is not
    /// false, or propagate the other watched literal, or fail.
    fn clause_event(
        ix: &mut PropIndex,
        t: &mut Trail,
        lb: &mut [f64],
        ub: &mut [f64],
        j: usize,
        upper: bool,
    ) -> Result<(), Option<Vec<u32>>> {
        let key = 2 * j + upper as usize;
        if ix.watch[key].is_empty() {
            return Ok(());
        }
        let is_false = |l: (u32, bool, f64), lb: &[f64], ub: &[f64]| {
            let k = l.0 as usize;
            if l.1 { ub[k] < l.2 - 1e-9 } else { lb[k] > l.2 + 1e-9 }
        };
        let is_true = |l: (u32, bool, f64), lb: &[f64], ub: &[f64]| {
            let k = l.0 as usize;
            if l.1 { lb[k] >= l.2 - 1e-9 } else { ub[k] <= l.2 + 1e-9 }
        };
        let mut list = std::mem::take(&mut ix.watch[key]);
        let mut res = Ok(());
        let mut k = 0;
        while k < list.len() {
            let c = list[k] as usize;
            let cl = ix.cls[c].clone();
            let w = ix.cls_w[c];
            let lit = |p: u32| cl.lits[p as usize];
            let key_of = |l: (u32, bool, f64)| 2 * l.0 as usize + l.1 as usize;
            let me = if key_of(lit(w[0])) == key { 0 } else { 1 };
            let other = lit(w[1 - me]);
            if !is_false(lit(w[me]), lb, ub) || is_true(other, lb, ub) {
                k += 1;
                continue;
            }
            if let Some(r) = (0..cl.lits.len() as u32).find(|&r| r != w[0] && r != w[1] && !is_false(lit(r), lb, ub)) {
                ix.cls_w[c][me] = r;
                ix.watch[key_of(lit(r))].push(c as u32);
                list.swap_remove(k);
                continue;
            }
            ix.cls_act[c] += 1;
            if is_false(other, lb, ub) {
                // all literals are false: the entries of the bounds that falsify them
                let before = t.ent.len() as u32;
                res = Err(Some(cl.lits.iter().map(|&(v, ge, _)| t.at(v as usize, ge, before)).filter(|&e| e != NONE).collect()));
                break;
            }
            let (v, ge, b) = other;
            if ge {
                lb[v as usize] = b;
            } else {
                ub[v as usize] = b;
            }
            t.push(v as usize, !ge, b, Reason::Clause(cl.clone()));
            k += 1;
        }
        ix.watch[key] = list;
        res
    }

    /// The initial conflict of a failed row: the trail entries of the
    /// relevant bounds, minus the ones whose global bounds keep the row
    /// infeasible (largest slack used first).
    #[allow(clippy::too_many_arguments)]
    fn initial_conflict(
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
    fn analyze(&self, t: &Trail, init: &[u32], max_len: usize) -> Option<Clause> {
        let d = self.data;
        let row = |i: usize| {
            let rg = d.row_start[i]..d.row_start[i + 1];
            (&d.col_idx[rg.clone()], &d.row_vals[rg])
        };
        resolve(t, init, max_len, &self.is_int, &row)
    }

    #[cfg(test)]
    fn record(&self, l: Learned) {
        if let Some(r) = &self.sh.learned {
            r.lock().unwrap().push(l);
        }
    }

    /// Report a learned constraint that cuts off the debug solution although
    /// that solution is better than the cutoff it was derived under.
    fn debug_check(&self, what: &str, holds: impl Fn(&[f64]) -> bool) {
        if let Some(x) = &self.debug_x {
            let obj: f64 = (0..self.n).map(|j| self.data.c[self.m + j] * x[j]).sum();
            if obj < self.cutoff() - 1e-7 * (1.0 + obj.abs()) && !holds(x) {
                eprintln!("DEBUG SOLUTION CUT OFF by {what} (solution obj {obj:.9e} < cutoff {:.9e})", self.cutoff());
            }
        }
    }

    /// Store a conflict clause (a unit clause tightens the global bounds).
    fn add_clause(&self, c: Clause) {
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
        self.sh.clauses.write().unwrap().push(std::sync::Arc::new(c), MAX_CLAUSES);
        self.ev(Ev::Clauses);
    }

    /// Conflict analysis of an LP-proven empty subtree: the proof
    /// `sum beta_j x_j <= rhs` is violated by the local bounds; its
    /// relevant bounds that are tighter than the global ones (minus the
    /// ones that can be relaxed, smallest loss first) are resolved to
    /// decisions (Achterberg 2007).
    fn analyze_proof(&self, t: &Trail, beta: &[f64], rhs: f64) {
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

    fn max_clause_len(&self) -> usize {
        (*CLAUSE_LEN_FRAC * self.int_cols.len() as f64).max(25.0) as usize
    }

    /// The dual proof of an infeasible node LP (`rho` are the row
    /// multipliers of the engine's certificate): `lo <= beta^T x <= hi`
    /// holds for every `x` that satisfies the rows (for any `rho`).
    fn farkas_row(&self, rho: &[f64]) -> Option<(Vec<f64>, f64, f64)> {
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
            return None;
        }
        let mut beta = vec![0.0; self.n];
        for i in 0..d.m {
            if rho[i] != 0.0 {
                for p in d.row_start[i]..d.row_start[i + 1] {
                    beta[d.col_idx[p]] += rho[i] * d.row_vals[p];
                }
            }
        }
        Some((beta, lo, hi))
    }

    /// Store the dual proof of an infeasible node LP (Witzig, Berthold &
    /// Heinz 2017). Unlike cutoff proofs, all non-zero columns are kept so
    /// the proof retains propagation strength elsewhere in the tree.
    fn add_conflict(&self, beta: &[f64], mut lo: f64, mut hi: f64) {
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
                    if is_roundoff(v, bmax) && !(b.0[j].is_finite() && b.1[j].is_finite()) {
                        continue;
                    }
                    // relax the dropped term with the global bounds
                    let (cmin, cmax) = if v > 0.0 { (v * b.0[j], v * b.1[j]) } else { (v * b.1[j], v * b.0[j]) };
                    lo -= cmax;
                    hi -= cmin;
                    continue;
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
        self.sh.conflicts.write().unwrap().push(std::sync::Arc::new(Conflict { idx, val, lo, hi }), MAX_CONFLICTS);
        self.ev(Ev::ConflictsAdded);
    }

    /// Learn from an infeasible node LP: store its dual proof, and analyze
    /// the side of it that the local bounds violate.
    fn learn_infeasible(&self, rho: &[f64], lb: &[f64], ub: &[f64]) {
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
    fn learn_cutoff(&self, r: &LpResult, lb: &[f64], ub: &[f64]) {
        let ca = *CONFLICT_ANALYSIS && *CUTOFF_ANALYSIS && !self.trail.last.is_empty();
        if !(ca || self.sh.cutoff_proofs) {
            return;
        }
        let Some((beta, rhs)) = self.cutoff_row(r) else { return };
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
    /// improving solution. `None` if a row term is unbounded.
    fn cutoff_row(&self, r: &LpResult) -> Option<(Vec<f64>, f64)> {
        let d = &*self.cur;
        let cm = d.m;
        let mut rhs = self.cutoff();
        if !rhs.is_finite() || rhs == f64::MAX {
            return None;
        }
        if self.obj_integral {
            // improving solutions have an integral objective below the cutoff
            // (strictly below the cutoff, as in node pruning)
            rhs = rhs.min(rhs.ceil() - 1.0 + 1e-6);
        }
        let mut mag = rhs.abs();
        // Row duals that are round-off (of basic rows, exactly zero) are
        // dropped: with an infinite row side they would void the proof.
        let dmax = r.d[..cm].iter().fold(0.0f64, |a, v| a.max(v.abs()));
        for i in 0..cm {
            let di = r.d[i];
            if di == 0.0 || is_roundoff(di, dmax) {
                continue;
            }
            let (l, u) = (d.lb[i], d.ub[i]);
            let mn = if di > 0.0 { di * l } else { di * u };
            if !mn.is_finite() {
                return None;
            }
            rhs -= mn;
            mag += mn.abs();
        }
        // column multipliers recomputed from y = -d_rows
        let mut beta: Vec<f64> = (0..self.n).map(|j| d.c[cm + j]).collect();
        for i in 0..cm {
            let y = -r.d[i];
            if y != 0.0 && !is_roundoff(y, dmax) {
                for p in d.row_start[i]..d.row_start[i + 1] {
                    beta[d.col_idx[p]] += y * d.row_vals[p];
                }
            }
        }
        // round-off on basic columns (exactly zero in exact arithmetic) would
        // make the row's activity bound infinite on unbounded columns
        let bmax = beta.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        for v in beta.iter_mut() {
            if is_roundoff(*v, bmax) {
                *v = 0.0;
            }
        }
        Some((beta, rhs + 1e-9 * (1.0 + mag)))
    }

    /// Reduced-cost tightening at a node: propagate the node LP's cutoff
    /// row over the local bounds (valid in the whole subtree). Returns false
    /// if the bounds become infeasible.
    fn node_rc_fixing(&self, r: &LpResult, lb: &mut [f64], ub: &mut [f64]) -> bool {
        let Some((beta, rhs)) = self.cutoff_row(r) else { return true };
        let (idx, val): (Vec<usize>, Vec<f64>) =
            beta.iter().enumerate().filter(|(_, v)| **v != 0.0).map(|(j, &v)| (j, v)).unzip();
        self.propagate_row(&idx, &val, f64::NEG_INFINITY, rhs, lb, ub).is_some()
    }

    /// Store the globally valid constraint `sum_j beta_j x_j <= rhs` (dense
    /// `beta`) that the local bounds `lb, ub` violate, made sparse: terms of
    /// columns whose local bounds equal the global ones are replaced by their
    /// global minimum (no loss at this node). Keeping the remaining terms
    /// lets the proof propagate and fix columns elsewhere in the tree.
    fn store_proof(&self, beta: &[f64], mut rhs: f64, lb: &[f64], ub: &[f64], kind: Ev) {
        let bmax = beta.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        if bmax == 0.0 || !rhs.is_finite() {
            return;
        }
        let b = self.sh.bounds.read().unwrap();
        let (glb, gub) = (&b.0, &b.1);
        // magnitude of the terms moved to the right-hand side (for the margin)
        let mut mag = rhs.abs();
        let mut terms: Vec<(usize, f64)> = Vec::new();
        let mut lmin_sum = 0.0;
        for j in 0..self.n {
            let v = beta[j];
            if v == 0.0 {
                continue;
            }
            let gmin = if v > 0.0 { v * glb[j] } else { v * gub[j] };
            let lmin = if v > 0.0 { v * lb[j] } else { v * ub[j] };
            let at_global = lb[j] <= glb[j] && ub[j] >= gub[j];
            if gmin.is_finite() && (at_global || v.abs() <= 1e-9 * bmax) {
                rhs -= gmin;
                mag += gmin.abs();
                continue;
            }
            lmin_sum += lmin;
            terms.push((j, v));
        }
        drop(b);
        let slack = lmin_sum - rhs;
        if !(slack > 1e-6 * (1.0 + rhs.abs())) || terms.is_empty() {
            return; // not violated at this node (numerically): useless
        }
        if terms.is_empty() || terms.len() > (self.n / 5).max(20) {
            return;
        }
        // safety margin against rounding in the aggregation
        rhs += 1e-9 * (1.0 + mag);
        let (idx, val): (Vec<usize>, Vec<f64>) = terms.into_iter().unzip();
        self.sh.pc.lock().unwrap().record_conflict(&idx);
        self.debug_check("cutoff proof", |x| {
            let s: f64 = idx.iter().zip(&val).map(|(&j, &a)| a * x[j]).sum();
            s <= rhs + 1e-6 * (1.0 + rhs.abs())
        });
        #[cfg(test)]
        self.record(Learned::Lin(idx.clone(), val.clone(), f64::NEG_INFINITY, rhs, self.cutoff()));
        self.sh
            .conflicts
            .write()
            .unwrap()
            .push(std::sync::Arc::new(Conflict { idx, val, lo: f64::NEG_INFINITY, hi: rhs }), MAX_CONFLICTS);
        self.ev(kind);
    }

    // ----- incumbents ---------------------------------------------------------------

    /// Check a candidate (internal column values; integers are rounded) and
    /// make it the incumbent if it is feasible and better.
    fn try_incumbent(&mut self, x: &[f64]) -> bool {
        let mut x = x.to_vec();
        for &j in &self.branch_cols {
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
        self.propagate_global();
        self.report(crate::ProgressEvent::Solution);
        true
    }

    /// Lower bound (internal) over the open and the in-process nodes.
    fn global_bound(&self) -> f64 {
        let open = self.sh.pool.lock().unwrap().min_bound();
        let held = self.sh.held.iter().map(|h| f64::from_bits(h.load(AO::Relaxed))).fold(f64::INFINITY, f64::min);
        open.min(held).min(self.z_inc())
    }

    /// Pass a progress snapshot to the user's callback (top-level search only).
    fn report(&self, event: crate::ProgressEvent) {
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
    fn heartbeat(&self) {
        if self.opts.progress.is_none() {
            return;
        }
        let now = self.start.elapsed().as_millis() as u64;
        let last = self.sh.last_report.load(AO::Relaxed);
        if now >= last + 1000 && self.sh.last_report.compare_exchange(last, now, AO::Relaxed, AO::Relaxed).is_ok() {
            self.report(crate::ProgressEvent::Heartbeat);
        }
    }

    /// Tighten global bounds of integer columns using the root reduced costs.
    fn reduced_cost_fixing(&self) {
        let root = self.sh.root.lock().unwrap();
        let Some((z_root, x_root, d_root, stat_root)) = root.as_ref() else { return };
        let z_inc = self.z_inc();
        let gap = z_inc - z_root;
        if !gap.is_finite() || gap < 0.0 {
            return;
        }
        let safe_gap = gap + 1e-6 * (1.0 + z_inc.abs());
        let mut bounds = self.sh.bounds.write().unwrap();
        let (glb, gub) = &mut *bounds;
        for &j in &self.int_cols {
            let dj = d_root[j];
            if dj > 1e-6 && stat_root[j] == St::AtLower {
                let nu = (x_root[j] + safe_gap / dj + 1e-9).floor();
                if nu < gub[j] {
                    gub[j] = nu.max(glb[j]);
                }
            } else if dj < -1e-6 && stat_root[j] == St::AtUpper {
                let nl = (x_root[j] - safe_gap / -dj - 1e-9).ceil();
                if nl > glb[j] {
                    glb[j] = nl.min(gub[j]);
                }
            }
        }
    }

    /// Simple rounding: round each fractional integer in the direction in
    /// which it cannot violate any row (if such a direction exists).
    fn simple_rounding(&mut self, x: &[f64], frac: &[usize]) {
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
        self.try_incumbent(&y);
    }

    /// Diving heuristic with variable-selection modes, batch fixing on large
    /// fractional sets, and single-step backtracking.
    fn dive(&mut self, lb: &[f64], ub: &[f64], basis: &[St], x: &[f64], mode: DiveMode) -> Result<(), Error> {
        let budget = 5000 + self.sh.iterations.load(AO::Relaxed) / 10;
        if self.dive_iterations > budget {
            return Ok(());
        }
        let dive_start = Instant::now();
        let (mut lb, mut ub) = (lb.to_vec(), ub.to_vec());
        let mut basis = basis.to_vec();
        let mut x = x.to_vec();
        let mut backtracks = 0u32;
        const MAX_BACKTRACKS: u32 = 5;
        let max_steps = self.int_cols.len().min(200);
        for _ in 0..max_steps {
            if self.timed_out() || dive_start.elapsed().as_secs_f64() > 1.5 {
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
    fn propagated_round(&mut self, x: &[f64], lb: &[f64], ub: &[f64], target: &mut [f64], deadline: Instant) {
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
        for (step, &(j, _)) in order.iter().enumerate() {
            if !prop_ok || rlb[j] > rub[j] {
                target[j] = x[j].round().clamp(lb[j], ub[j]);
                continue;
            }
            let r = x[j].round().clamp(rlb[j], rub[j]);
            target[j] = r;
            rlb[j] = r;
            rub[j] = r;
            if step < 500
                && ((step.is_multiple_of(32) && (self.timed_out() || Instant::now() >= deadline))
                    || !self.propagate(&mut rlb, &mut rub))
            {
                prop_ok = false;
            }
        }
    }

    /// Objective Feasibility Pump 2.0 (Achterberg & Berthold 2007; Fischetti &
    /// Salvagnin 2009): alternates propagated rounding with solving an LP that
    /// minimizes a decaying blend of the original objective and the L1 distance
    /// to the rounded point, with hash-based cycle detection and perturbation.
    fn feasibility_pump(&mut self, lb: &[f64], ub: &[f64], basis: &[St], x: &[f64]) -> Result<(), Error> {
        let m = self.cur.m;
        let fp_start = Instant::now();
        let mut fp_limit = 2.0f64;
        if let Some(d) = self.params.deadline {
            fp_limit = fp_limit.min(0.2 * d.saturating_duration_since(Instant::now()).as_secs_f64());
        }
        if fp_limit < 0.05 {
            return Ok(());
        }
        let mut fp = (*self.cur).clone();
        let orig_c: Vec<f64> = fp.c[m..].to_vec();
        let c_norm = crate::simd::norm_sq(&orig_c).sqrt();
        let mut basis = basis.to_vec();
        let mut x = x.to_vec();
        let mut target: Vec<f64> = x.iter().map(|v| v.round()).collect();
        let mut seen: std::collections::HashSet<u64> = std::collections::HashSet::new();
        let mut seed: u64 = 0x9E3779B97F4A7C15;
        let mut alpha = if c_norm > 0.0 { 0.5 } else { 0.0 };
        let fp_deadline = fp_start + Duration::from_secs_f64(fp_limit);
        for it in 0..80 {
            if self.timed_out() || Instant::now() >= fp_deadline {
                return Ok(());
            }
            self.propagated_round(&x, lb, ub, &mut target, fp_deadline);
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
            if !seen.insert(h) {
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
            fp.c.fill(0.0);
            let mut d_sq = 0.0f64;
            let mut any = false;
            for &j in &self.int_cols {
                if target[j] <= lb[j] {
                    fp.c[m + j] = 1.0;
                    d_sq += 1.0;
                    any = true;
                } else if target[j] >= ub[j] {
                    fp.c[m + j] = -1.0;
                    d_sq += 1.0;
                    any = true;
                } else {
                    // Subgradient of |x_j - target[j]| for interior general integers.
                    let diff = x[j] - target[j];
                    if diff > self.opts.int_tol {
                        fp.c[m + j] = 1.0;
                        d_sq += 1.0;
                        any = true;
                    } else if diff < -self.opts.int_tol {
                        fp.c[m + j] = -1.0;
                        d_sq += 1.0;
                        any = true;
                    }
                }
            }
            if !any {
                return Ok(());
            }
            if alpha > 1e-3 && c_norm > 0.0 {
                let d_norm = d_sq.sqrt();
                let wc = alpha / c_norm;
                let wd = (1.0 - alpha) / d_norm;
                for j in 0..self.n {
                    fp.c[m + j] = wd * fp.c[m + j] + wc * orig_c[j];
                }
            }
            alpha *= 0.85;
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
            x = new_x;
        }
        Ok(())
    }

    /// Solve a sub-MIP (a restricted copy of the model) with node and time
    /// limits; an improving solution becomes the incumbent.
    fn sub_mip(&mut self, sub: Model, node_limit: u64, min_budget: f64) -> Result<bool, Error> {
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
        let out = sub.solve(&opts)?;
        let Some(sol) = out.solution() else { return Ok(false) };
        let x: Vec<f64> = (0..self.n).map(|j| sol.values()[j] / self.data.col_scale[j]).collect();
        Ok(self.try_incumbent(&x))
    }

    /// Build a restricted sub-MIP by applying per-integer bound overrides
    /// (`Some((l, u))` to restrict; counted as fixed when `l == u`) and solve
    /// it if at least `min_frac` of integer variables are fixed.
    fn fix_and_sub_mip(
        &mut self,
        min_frac: f64,
        require_unfixed: bool,
        node_limit: u64,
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
        self.sub_mip(sub, node_limit, 0.02)
    }

    /// RINS: fix integer variables where the LP solution and incumbent agree.
    fn rins(&mut self, x_lp: &[f64]) -> Result<bool, Error> {
        let Some(inc) = self.sh.incumbent.lock().unwrap().clone() else { return Ok(false) };
        self.fix_and_sub_mip(0.3, true, 500, |j| ((x_lp[j] - inc[j]).abs() < 1e-6).then_some((inc[j], inc[j])))
    }

    /// DINS (Ghosh 2007): fix integer variables where root LP, node LP, and incumbent agree.
    fn dins(&mut self, x_lp: &[f64]) -> Result<bool, Error> {
        let Some(inc) = self.sh.incumbent.lock().unwrap().clone() else { return Ok(false) };
        let Some(x_root) = self.sh.root.lock().unwrap().as_ref().map(|r| r.1.clone()) else { return Ok(false) };
        self.fix_and_sub_mip(0.25, true, 400, |j| {
            ((x_lp[j] - inc[j]).abs() < 1e-6 && (x_root[j] - inc[j]).abs() < 0.1).then_some((inc[j], inc[j]))
        })
    }

    /// Local Branching (Fischetti & Lodi 2003): restrict search to a small
    /// Hamming ball around the current incumbent's binary assignments.
    fn local_branching(&mut self) -> Result<bool, Error> {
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
        let radius = (bins.len() / 10).clamp(10, 25) as f64;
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
        self.sub_mip(sub, 250, 0.02)
    }

    /// Adaptive Large Neighborhood Search (ALNS): pick a sub-MIP neighborhood
    /// via UCB1 bandit, run it, and update its discounted reward.
    fn run_alns(&mut self, x_lp: &[f64]) -> Result<bool, Error> {
        let arm = self.sh.alns.lock().unwrap().select();
        let t0 = Instant::now();
        let improved = match arm {
            0 => self.rins(x_lp)?,
            1 => self.dins(x_lp)?,
            _ => self.local_branching()?,
        };
        let dt = t0.elapsed().as_secs_f64();
        self.sh.alns.lock().unwrap().record(arm, improved, dt);
        Ok(improved)
    }

    /// RENS (Berthold 2014): fix integral variables and restrict fractional
    /// ones to their rounding interval.
    fn rens(&mut self, x_lp: &[f64], lb: &[f64], ub: &[f64]) -> Result<bool, Error> {
        self.fix_and_sub_mip(0.5, false, 1000, |j| {
            let v = x_lp[j];
            if (v - v.round()).abs() < 1e-6 {
                Some((v.round(), v.round()))
            } else {
                Some((v.floor().max(lb[j]), v.ceil().min(ub[j])))
            }
        })
    }

    // ----- branching ----------------------------------------------------------------

    /// Collect binary set-partitioning rows (`sum x_k = 1`, `>= 3` free vars)
    /// containing column `j`.
    fn partitioning_rows_of(&self, j: usize, lb: &[f64], ub: &[f64], max_rows: usize) -> Vec<Vec<usize>> {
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
    fn plateau_split(&self, j: usize, x: &[f64], lb: &[f64], ub: &[f64], allow_gub: bool) -> Option<(Vec<usize>, Vec<usize>)> {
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

    /// The node's LP proved that its subtree is empty: count a cutoff for
    /// the branching that created it.
    fn record_cutoff(&self, node: &Node) {
        if let Some((j, up, _, _)) = node.branch {
            let mut pc = self.sh.pc.lock().unwrap();
            let d = up as usize;
            pc.cutoffs[d][j] += 1;
            pc.cutoff_tot[d] += 1;
        }
    }

    /// Number of integer columns whose local bounds are tighter than the
    /// global ones.
    fn count_tight(&self, lb: &[f64], ub: &[f64]) -> u32 {
        let b = self.sh.bounds.read().unwrap();
        self.int_cols.iter().filter(|&&j| lb[j] > b.0[j] || ub[j] < b.1[j]).count() as u32
    }

    fn record_pc(&self, j: usize, up: bool, dist: f64, gain: f64) {
        self.sh.pc.lock().unwrap().record(j, up, dist, gain);
    }

    fn score(gd: f64, gu: f64) -> f64 {
        gd.max(1e-6) * gu.max(1e-6)
    }

    /// Choose the branching variable among the fractional ones.
    #[allow(clippy::too_many_arguments)]
    fn select_branch(
        &mut self,
        frac: &[usize],
        x: &[f64],
        lb: &mut [f64],
        ub: &mut [f64],
        basis: &[St],
        z: f64,
        branch_path: &[(usize, u8)],
    ) -> Result<(usize, [f64; 2]), Error> {
        // gains not measured (no strong branching on the chosen column)
        let none = [f64::NAN; 2];
        match self.opts.branching {
            Branching::FirstFractional => return Ok((frac[0], none)),
            Branching::LastFractional => return Ok((*frac.last().unwrap(), none)),
            Branching::MostFractional => {
                return Ok((
                    *frac
                        .iter()
                        .min_by(|&&a, &&b| {
                            let fa = (x[a] - x[a].floor() - 0.5).abs();
                            let fb = (x[b] - x[b].floor() - 0.5).abs();
                            fa.total_cmp(&fb)
                        })
                        .unwrap(),
                    none,
                ));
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
                    let s = Self::score(f * pc.value(j, false), (1.0 - f) * pc.value(j, true));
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
        // Strong branching within the regular LP work plus a problem-size-scaled
        // offset (cf. SCIP's iteration quotient): over budget, pseudocosts decide alone.
        let sb_total = self.sh.sb_iters.load(AO::Relaxed) as f64;
        let lp_total = self.sh.iterations.load(AO::Relaxed) as f64 - sb_total;
        let sb_offset = SB_WORK_OFFSET.max(50.0 * self.m as f64);
        let over_budget = sb_total > SB_WORK_QUOT * lp_total + sb_offset;
        let mut evaluated = 0;
        let mut since_improve = 0;
        let mut sb_fixed = false;
        let mut plb = vec![0.0; self.n];
        let mut pub_ = vec![0.0; self.n];
        for &(j, _, reliable, ex) in &scored {
            if reliable || over_budget || evaluated >= SB_CANDIDATES || since_improve >= SB_LOOKAHEAD || self.timed_out() {
                continue;
            }
            evaluated += 1;
            since_improve += 1;
            let f = x[j] - x[j].floor();
            let mut gains = [0.0f64; 2];
            let mut lb_gains = [0.0f64; 2];
            for (k, up) in [false, true].into_iter().enumerate() {
                plb.copy_from_slice(lb);
                pub_.copy_from_slice(ub);
                let child_b = if up {
                    let b = x[j].ceil();
                    plb[j] = b;
                    b
                } else {
                    let b = x[j].floor();
                    pub_[j] = b;
                    b
                };
                // Fast incremental domain propagation on the tentative branch before
                // spending simplex iterations. Pass the node's committed `branch_path`
                // (without the uncommitted probe `j`) so any fixing derived here stays
                // valid for sibling probes and descendants without breaking orbital stabilizers.
                let mut sb_t = Trail::default();
                sb_t.reset(self.n);
                sb_t.push(j, !up, child_b, Reason::Decision);
                let mut ix = std::mem::take(&mut self.ix);
                let prop_ok = self.propagate_ev_from(&mut ix, &mut sb_t, 0, branch_path, &mut plb, &mut pub_, false).is_ok();
                self.ix = ix;
                if !prop_ok {
                    gains[k] = f64::INFINITY;
                    lb_gains[k] = f64::INFINITY;
                    continue;
                }
                let r = self.lp(&plb, &pub_, Some(basis), Some(sb_iters));
                if let Ok(r) = &r {
                    self.sh.sb_iters.fetch_add(r.iterations, AO::Relaxed);
                    // Learn globally valid Farkas conflicts from infeasible strong-branching
                    // LPs when no extra bounds beyond the branch decision were tightened.
                    if !sb_fixed
                        && !self.trail.last.is_empty()
                        && sb_t.ent.len() == 1
                        && r.status == LpStatus::Infeasible
                        && let Some(rho) = self.eng.farkas.take()
                    {
                        let prev_lvl = self.trail.cur_level;
                        self.trail.cur_level = self.trail.ent.len();
                        self.trail.push(j, !up, child_b, Reason::Decision);
                        self.learn_infeasible(&rho, &plb, &pub_);
                        self.trail.pop();
                        self.trail.cur_level = prev_lvl;
                    }
                }
                // a failed strong-branching LP just provides no information
                let Ok(r) = r else {
                    gains[k] = 0.0;
                    lb_gains[k] = 0.0;
                    continue;
                };
                gains[k] = match r.status {
                    LpStatus::Infeasible | LpStatus::Cutoff => f64::INFINITY,
                    _ => (r.obj - z).max(0.0),
                };
                lb_gains[k] = match r.status {
                    LpStatus::Infeasible | LpStatus::Cutoff => f64::INFINITY,
                    LpStatus::Optimal => (r.obj - z).max(0.0),
                    LpStatus::IterationLimit if self.eng.is_dual_feasible() => (r.obj - z).max(0.0),
                    _ => 0.0,
                };
                let dist = if up { 1.0 - f } else { f };
                if gains[k].is_finite() {
                    self.record_pc(j, up, dist, gains[k]);
                }
            }
            // a direction that is infeasible or cut off can be excluded at once
            match (lb_gains[0].is_infinite(), lb_gains[1].is_infinite()) {
                (true, true) => return Ok((j, lb_gains)), // both children will be pruned
                (true, false) => {
                    lb[j] = x[j].ceil();
                    sb_fixed = true;
                }
                (false, true) => {
                    ub[j] = x[j].floor();
                    sb_fixed = true;
                }
                _ => {}
            }
            let s = hyb(ex, Self::score(gains[0], gains[1]));
            if s > best_score {
                best_score = s;
                best = j;
                best_gains = lb_gains;
                since_improve = 0;
            }
        }
        // Only optimal/infeasible/cutoff strong-branching results give proven
        // child lower bounds.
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
        if !(depth <= cfg.depth || (cfg.freq > 0 && self.local_nodes.is_multiple_of(cfg.freq))) {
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
                return self.cut_skipped.is_multiple_of(64);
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
    fn node_cuts(&mut self, lb: &[f64], ub: &[f64], mut r: LpResult) -> Result<LpResult, Error> {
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
            if let Some(s) = self.sym {
                new.extend(s.separate_cuts(&xm));
            }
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
            let obj_vec: Vec<f64> = self.model.cols.iter().map(|c| c.obj).collect();
            let inc_dir: Option<Vec<f64>> = self
                .sh
                .incumbent
                .lock()
                .unwrap()
                .as_ref()
                .map(|inc| (0..n).map(|j| inc[j] * self.data.col_scale[j] - xm[j]).collect());
            let new = crate::cuts::select(
                new,
                n,
                self.model.num_nonzeros(),
                cfg.max_add,
                &obj_vec,
                &self.is_int,
                inc_dir.as_deref(),
                0.95,
            );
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
            if std::env::var_os("FEASIBLE_NODE_CUT_DEBUG").is_some() {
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
        let keep: Vec<usize> =
            (0..self.active.len()).filter(|&k| stat[m + k] != St::Basic || self.slack_age[k] < self.cut_cfg.age).collect();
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
            let cutoff = self.z_inc() - self.prune_tol();
            while let Some(n) = p.pop() {
                if n.bound >= cutoff {
                    self.ev(Ev::PrunePop);
                    if !p.depth_first {
                        // Min-heap ordered by bound: every remaining node is also pruned.
                        p.heap.clear();
                        break;
                    }
                    continue;
                }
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

    /// Feasibility Jump on a spare worker while the root is processed (or a
    /// brief serial pass when running single-threaded); after each feasible
    /// point, search again with an objective cutoff.
    fn run_fj(&mut self, max_secs: f64) {
        let limit = self.opts.time_limit.map_or(40.0, |t| t.as_secs_f64());
        let budget = std::time::Duration::from_secs_f64((0.05 * limit).clamp(0.05, max_secs));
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
            let effort = (200_000u64.saturating_mul(self.n.max(1) as u64)).min(20_000_000);
            let Some(x) = crate::fj::feasibility_jump(&model, deadline, effort, seed, &abort) else { return };
            if x.iter().any(|v| !v.is_finite()) {
                return;
            }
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
                internal: Internal { lp_threads: None, ..self.opts.internal.clone() },
                concurrent: false,
                verbose: false,
                progress: None,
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
        let workers = self.sh.held.len();
        if self.opts.internal.heuristic_depth == 0 && !self.has_incumbent() {
            if self.id == 1 || (workers >= 4 && self.id == 2) {
                self.run_fj(2.0);
            } else if workers == 1 && (self.n >= 30 || self.m >= 30) {
                self.run_fj(0.15);
            }
        }
        let mut lb = vec![0.0; self.n];
        let mut ub = vec![0.0; self.n];
        let mut next: Option<Node> = None;
        let mut plunge_len = 0usize;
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
                None => {
                    plunge_len = 0;
                    match self.acquire() {
                        Some(nd) => nd,
                        None => break,
                    }
                }
            };
            self.sh.held[self.id].store(node.bound.to_bits(), AO::Relaxed);
            self.heartbeat();
            match self.process(node, &mut lb, &mut ub) {
                Ok(Some(child)) => {
                    plunge_len += 1;
                    // In parallel hybrid search, worker 0 periodically returns to the
                    // best-bound pool to drive the global dual bound while siblings plunge.
                    if workers >= 2 && self.id == 0 && self.opts.node_selection == NodeSelection::Hybrid && plunge_len >= 8 {
                        self.sh.held[self.id].store(f64::INFINITY.to_bits(), AO::Relaxed);
                        self.release(Some(child));
                    } else {
                        next = Some(child);
                    }
                }
                Ok(None) => {
                    self.sh.held[self.id].store(f64::INFINITY.to_bits(), AO::Relaxed);
                    self.release(None)
                }
                Err(e) => {
                    self.sh.set_early(Err(e));
                    self.release(None);
                    break;
                }
            }
        }
    }

    /// Process one node; returns the child to continue with (plunging).
    fn process(&mut self, node: Node, lb: &mut [f64], ub: &mut [f64]) -> Result<Option<Node>, Error> {
        if node.bound >= self.z_inc() - self.prune_tol() {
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

        // node bounds: global bounds intersected with the branching changes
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
            ix.sync(self.n, &self.sh.conflicts, &self.sh.clauses);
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
                    b.0[j] = b.0[j].max(lb[j]);
                    b.1[j] = b.1[j].min(ub[j]);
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
                let mid = if ub[j].is_finite() && lb[j].is_finite() {
                    ((lb[j] + ub[j]) / 2.0).floor()
                } else if lb[j].is_finite() {
                    lb[j]
                } else {
                    ub[j] - 1.0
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
                    self.ev(Ev::PruneLpInf);
                    self.record_cutoff(&node);
                    if let Some(rho) = self.eng.farkas.take() {
                        self.learn_infeasible(&rho, lb, ub);
                    }
                    return Ok(None);
                }
                LpStatus::Cutoff => {
                    self.ev(Ev::PruneLpCutoff);
                    self.record_cutoff(&node);
                    self.learn_cutoff(&r, lb, ub);
                    return Ok(None);
                }
                _ => return Ok(None),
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

        let mut z = r.obj;
        if self.obj_integral {
            z = (z - 1e-6 * (1.0 + z.abs())).ceil();
        }
        if z >= self.z_inc() - self.prune_tol() {
            self.ev(Ev::PruneBound);
            self.learn_cutoff(&r, lb, ub);
            return Ok(None);
        }
        let cm = self.cur.m;
        let x = &r.x[cm..];
        if is_root {
            *self.sh.root.lock().unwrap() = Some((r.obj, x.to_vec(), r.d[cm..].to_vec(), r.stat[cm..].to_vec()));
            self.sh.held[self.id].store(r.obj.to_bits(), AO::Relaxed);
            self.report(crate::ProgressEvent::Root);
            self.reduced_cost_fixing();
            self.propagate_global();
        }

        let frac = self.fractional(x);
        if frac.is_empty() {
            self.try_incumbent(x);
            return Ok(None);
        }
        self.simple_rounding(x, &frac);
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
            let _ = self.dive(lb, ub, &r.stat, x, mode);
            if is_root {
                if !self.has_incumbent() {
                    let _ = self.dive(lb, ub, &r.stat, x, DiveMode::CoefficientLock);
                }
                let _ = self.rens(x, lb, ub);
                if !self.has_incumbent() {
                    let _ = self.feasibility_pump(lb, ub, &r.stat, x);
                }
            }
        }
        if self.has_incumbent() && (is_root || (self.id <= 1 && self.local_nodes.is_multiple_of(self.rins_interval))) {
            if !self.run_alns(x).unwrap_or(false) {
                self.rins_interval = (self.rins_interval * 2).min(10_000);
            } else {
                self.rins_interval = 200;
                if self.opts.verbose {
                    eprintln!("ALNS improved the incumbent");
                }
            }
        }
        // heuristics may have found an incumbent that prunes this node
        if z >= self.z_inc() - self.prune_tol() {
            return Ok(None);
        }
        // Restart: reduced-cost fixing (with improving incumbents) removed
        // many integer columns, so presolve and cut again on the smaller
        // problem. Checked at the root and periodically, at most once.
        let check_restart = is_root || (self.id == 0 && self.local_nodes <= 2000 && self.local_nodes.is_multiple_of(1000));
        if check_restart
            && self.opts.internal.restart_depth < MAX_RESTARTS
            && self.opts.internal.heuristic_depth == 0
            && self.sym.is_none()
        {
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
                // Re-push this node with its proven LP bound `z` so `pool.min_bound()`
                // stays valid if the restarted solve hits a limit without a better incumbent.
                self.push(Node { bound: z, ..node });
                self.sh.restart.store(true, AO::SeqCst);
                self.sh.set_stop(Limit::Nodes);
                return Ok(None);
            }
        }

        // bound changes made at this node (reduced-cost tightening, strong
        // branching fixings) are passed on to both children
        let (lb0, ub0) = (lb.to_vec(), ub.to_vec());
        if *NODE_RC && self.has_incumbent() && !self.node_rc_fixing(&r, lb, ub) {
            self.ev(Ev::PruneBound);
            return Ok(None);
        }
        let (j, sb_gains) = self.select_branch(&frac, x, lb, ub, &r.stat, z, &branch_path)?;
        if z >= self.z_inc() - self.prune_tol() {
            return Ok(None);
        }
        let mut changes = node.changes.clone();
        if *PASS_FIXINGS {
            for &k in &self.int_cols {
                if lb[k] > lb0[k] || ub[k] < ub0[k] {
                    let bound = (
                        k,
                        if lb[k] > lb0[k] { lb[k] } else { f64::NEG_INFINITY },
                        if ub[k] < ub0[k] { ub[k] } else { f64::INFINITY },
                    );
                    changes = Some(std::sync::Arc::new(Path { bound, kind: 3, parent: changes }));
                    self.ev(Ev::NodeFixings);
                }
            }
        }
        self.ev(Ev::Branched);
        let v = x[j];
        let f = v - v.floor();
        let is_bin_j = self.data.lb[self.m + j] == 0.0 && self.data.ub[self.m + j] == 1.0 && v.floor() == 0.0 && v.ceil() == 1.0;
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
                    z + g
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
        let gub =
            if plateau && self.opts.internal.tree.is_none() { self.plateau_split(j, x, lb, ub, *GUB_BRANCHING) } else { None };
        let (first, second) = match gub {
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
                (side(&left), side(&right))
            }
            None => {
                let ids = (self.new_id(), self.new_id());
                self.record_split(TreeSplit { node: node.id, col: j, k: v.floor(), down: ids.0, up: ids.1 });
                let down = child((j, f64::NEG_INFINITY, v.floor()), false, ids.0);
                let up = child((j, v.ceil(), f64::INFINITY), true, ids.1);
                if f > 0.5 { (up, down) } else { (down, up) }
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
                self.push(second);
                None
            }
            NodeSelection::DepthFirst => {
                self.push(second);
                Some(first)
            }
            NodeSelection::Hybrid => {
                self.push(second);
                static PLUNGE_Q: std::sync::LazyLock<f64> = std::sync::LazyLock::new(|| {
                    std::env::var("XP_PLUNGE_Q").ok().and_then(|v| v.parse().ok()).unwrap_or(f64::INFINITY)
                });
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

/// The trail entries (latest before `before`) of the bounds that give
/// the activity bound of row `idx, val` on side `upper` (the minimum
/// activity for the upper side), except column `skip`: the bounds that are
/// tighter than the global ones.
#[allow(clippy::too_many_arguments)]
fn row_reason(
    _is_int: &[bool],
    t: &Trail,
    idx: &[usize],
    val: &[f64],
    upper: bool,
    skip: usize,
    before: u32,
    out: &mut Vec<u32>,
) {
    for (&k, &a) in idx.iter().zip(val) {
        if k == skip {
            continue;
        }
        // minimum activity uses lb for a > 0; maximum activity flips it
        let use_ub = (a < 0.0) == upper;
        let e = t.at(k, use_ub, before);
        if e != NONE {
            out.push(e);
        }
    }
}

/// Resolve an initial conflict back to decisions on the trail: every
/// implied bound is replaced by the bounds of its reason (reasons only use
/// earlier entries, so one backward sweep suffices). The result is the
/// clause of the negated decisions ("all-decision" conflict; Achterberg
/// 2007), or `None` if it is longer than `max_len`. `row(i)` gives model
/// row `i`.
fn resolve<'r>(
    t: &Trail,
    init: &[u32],
    max_len: usize,
    is_int: &[bool],
    row: &dyn Fn(usize) -> (&'r [usize], &'r [f64]),
) -> Option<Clause> {
    let mut mark = vec![false; t.ent.len()];
    let lvl = t.cur_level.min(t.ent.len());
    let mut cur_cnt = 0usize;
    for &e in init {
        let eu = e as usize;
        if !mark[eu] {
            mark[eu] = true;
            if eu >= lvl {
                cur_cnt += 1;
            }
        }
    }
    let mut emitted: Vec<usize> = Vec::new();
    let mut lits: Vec<(u32, bool, f64)> = Vec::new();
    let mut reason = Vec::new();
    for e in (0..t.ent.len()).rev() {
        if !mark[e] {
            continue;
        }
        let (j, upper, _, ref r, _) = t.ent[e];
        // First UIP: when only one marked entry remains in the current decision
        // level and it is an integer variable, emit its negation directly instead
        // of expanding all the way back to the decisions (yields shorter, stronger
        // clauses). Continuous trail entries are always expanded through their
        // reasons back to integer bounds.
        let is_uip = e >= lvl && cur_cnt == 1 && is_int[j as usize];
        if e >= lvl {
            cur_cnt -= 1;
        }
        reason.clear();
        if is_uip || matches!(r, Reason::Decision) {
            if !is_int[j as usize] {
                return None;
            }
            emitted.push(e);
            if emitted.len() > max_len * 2 {
                return None;
            }
            continue;
        }
        match r {
            Reason::Decision => unreachable!(),
            Reason::Row(i, side) => {
                let (idx, val) = row(*i as usize);
                row_reason(is_int, t, idx, val, *side, j as usize, e as u32, &mut reason);
            }
            Reason::Lin(c, side) => row_reason(is_int, t, &c.idx, &c.val, *side, j as usize, e as u32, &mut reason),
            Reason::Clause(c) => {
                for &(k, ge, _) in &c.lits {
                    // every literal but the propagated one (which set the
                    // bound `upper` of j, so it is `(j, !upper)`) is false;
                    // another literal on j itself is falsified by the other
                    // bound of j
                    if !(k == j && ge != upper) {
                        // literal x_k >= w is false by the upper bound of k
                        let f = t.at(k as usize, ge, e as u32);
                        if f != NONE {
                            reason.push(f);
                        }
                    }
                }
            }
        }
        for &f in &reason {
            let fu = f as usize;
            if !mark[fu] {
                mark[fu] = true;
                if fu >= lvl {
                    cur_cnt += 1;
                }
            }
        }
    }
    // Clause minimization (Sorensson & Biere): drop any emitted literal whose
    // reason entries are all already implied by other emitted literals.
    let mut in_clause = vec![false; t.ent.len()];
    for &e in &emitted {
        in_clause[e] = true;
    }
    let mut keep_lits = Vec::with_capacity(emitted.len());
    for &e in &emitted {
        let (j, upper, v, ref r, _) = t.ent[e];
        let redundant = if matches!(r, Reason::Decision) {
            false
        } else {
            reason.clear();
            match r {
                Reason::Decision => unreachable!(),
                Reason::Row(i, side) => {
                    let (idx, val) = row(*i as usize);
                    row_reason(is_int, t, idx, val, *side, j as usize, e as u32, &mut reason);
                }
                Reason::Lin(c, side) => row_reason(is_int, t, &c.idx, &c.val, *side, j as usize, e as u32, &mut reason),
                Reason::Clause(c) => {
                    for &(k, ge, _) in &c.lits {
                        if !(k == j && ge != upper) {
                            let f = t.at(k as usize, ge, e as u32);
                            if f != NONE {
                                reason.push(f);
                            }
                        }
                    }
                }
            }
            !reason.is_empty() && reason.iter().all(|&f| in_clause[f as usize])
        };
        if !redundant {
            keep_lits.push(if upper { (j, true, v + 1.0) } else { (j, false, v - 1.0) });
        }
    }
    lits.extend(keep_lits);
    // one literal per column and direction: the weakest (the others imply it)
    lits.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(if a.1 { a.2.total_cmp(&b.2) } else { b.2.total_cmp(&a.2) }));
    lits.dedup_by(|b, a| a.0 == b.0 && a.1 == b.1);
    if lits.is_empty() || lits.len() > max_len {
        return None;
    }
    Some(Clause { lits })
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
) -> Result<Outcome, Error> {
    let mut feas = data.clone();
    feas.c.fill(0.0);
    Ok(match solve(model, &feas, opts, params, start)? {
        Outcome::Optimal(_) => Outcome::Unbounded,
        Outcome::Infeasible => Outcome::Infeasible,
        Outcome::Unbounded => unreachable!("zero objective cannot be unbounded"),
        Outcome::Stopped { limit, .. } => Outcome::Stopped { limit, best: None },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuts::tests::Rng;
    use crate::{LinExpr, Sense};

    /// Small pure-integer models with enough search to learn from:
    /// multi-row knapsacks and covering rows over binaries and small
    /// general integers, with conflicting objectives.
    fn model(rng: &mut Rng) -> Model {
        let mut m = Model::new(if rng.chance(0.5) { Sense::Minimize } else { Sense::Maximize });
        // binaries, or general integers with domains up to 9 (fewer columns)
        // binaries and small integers; or a few general integers with wide
        // domains, so that branching splits the same domain repeatedly
        let deep = rng.chance(0.3);
        let wide = !deep && rng.chance(0.5);
        let n = if deep {
            3
        } else if wide {
            rng.int(4, 6)
        } else {
            rng.int(10, 15)
        } as usize;
        let v: Vec<crate::Var> = (0..n)
            .map(|_| {
                let obj = rng.int(-20, 20) as f64;
                if deep {
                    m.add_int_var((0.0, rng.int(25, 45) as f64), obj)
                } else if wide && rng.chance(0.8) {
                    m.add_int_var((rng.int(-4, 0) as f64, rng.int(3, 7) as f64), obj)
                } else if rng.chance(0.75) {
                    m.add_bin_var(obj)
                } else {
                    m.add_int_var((0.0, rng.int(1, 2) as f64), obj)
                }
            })
            .collect();
        for _ in 0..rng.int(3, 8) {
            let mut e = LinExpr::new();
            let mut tot = 0.0;
            for &x in &v {
                if rng.chance(0.6) {
                    let a = rng.int(-6, 15) as f64;
                    if a != 0.0 {
                        e.add_term(x, a);
                        tot += a.abs();
                    }
                }
            }
            let b = (tot * if deep { 20.0 } else { 1.0 } * rng.range(0.15, 0.6)).round();
            match rng.int(0, 3) {
                0 => m.add_constr(e, b..),
                1 => m.add_constr(e, (b - 4.0)..=b),
                _ => m.add_constr(e, ..=b),
            };
        }
        // Integer columns without an upper bound, which conflict analysis
        // must handle: relaxing their branching bounds to the global ones
        // is impossible (a regression: gen-ip054). The test enumerates
        // only a finite box of them.
        if rng.chance(0.35) {
            for &x in &v {
                if rng.chance(0.5) {
                    let (l, _) = m.bounds(x);
                    m.set_bounds(x, l..);
                }
            }
        }
        m
    }

    /// Resolution through a clause with two literals on the propagated
    /// column: the other literal on that column is false by the column's
    /// other bound, which must enter the conflict (a regression: flugpl).
    #[test]
    fn resolve_through_clause_on_same_column() {
        let mut t = Trail::default();
        t.reset(3);
        t.push(0, false, 12.0, Reason::Decision); // e0: x0 >= 12
        t.push(1, false, 72.0, Reason::Decision); // e1: x1 >= 72
        t.push(1, true, 73.0, Reason::Decision); // e2: x1 <= 73
        // x0 <= 11 or x1 <= 72 or x1 >= 74: unit, sets x1 <= 72
        let c = std::sync::Arc::new(Clause { lits: vec![(0, false, 11.0), (1, false, 72.0), (1, true, 74.0)] });
        t.push(1, true, 72.0, Reason::Clause(c)); // e3
        // x2 <= 5 by row x1 + x2 <= 77 (min activity from x1 >= 72)
        t.push(2, true, 5.0, Reason::Row(0, true)); // e4
        let row = |_: usize| -> (&[usize], &[f64]) { (&[1, 2], &[1.0, 1.0]) };
        let is_int = [true; 3];
        // conflict: x1 <= 72 (e3) together with x1 >= 72 and x2 <= 5 (e4)
        let cl = resolve(&t, &[3, 4], 10, &is_int, &row).unwrap();
        // e3 resolves to e0 (x0 >= 12) and e2 (x1 <= 73), e4 to e1
        assert_eq!(cl.lits, vec![(0, false, 11.0), (1, false, 71.0), (1, true, 74.0)]);
    }

    /// Every constraint learned during the search (dual proofs of
    /// infeasible and cut-off LPs, clauses from conflict analysis of
    /// propagation and of LPs) must hold for every feasible point whose
    /// objective is below the cutoff it was derived under; checked by
    /// enumeration of the searched model's integer points.
    #[test]
    fn learned_constraints_are_valid() {
        let (clauses, lins, runs) = check_learned(model, 0x51ed_270b_27a3_4f15, 2500);
        eprintln!("learned constraints checked: {clauses} clauses, {lins} dual proofs in {runs} runs");
        assert!(clauses >= 100 && lins >= 20, "too few learned constraints: {clauses} clauses, {lins} proofs");
    }

    /// General integers without upper bounds, bounded only through rows with
    /// mixed signs (like gen-ip054): conflict analysis must not treat their
    /// branching bounds as relaxable, and propagation must not invent huge
    /// bounds for them.
    #[test]
    fn learned_constraints_are_valid_on_unbounded_integers() {
        let (clauses, lins, runs) = check_learned(unbounded_model, 0x9e37_79b9_7f4a_7c15, 4000);
        eprintln!("learned constraints checked: {clauses} clauses, {lins} dual proofs in {runs} runs");
        assert!(clauses >= 50, "too few learned constraints: {clauses} clauses, {lins} proofs");
    }

    fn unbounded_model(rng: &mut Rng) -> Model {
        let mut m = Model::new(Sense::Minimize);
        let n = rng.int(4, 6) as usize;
        let v: Vec<crate::Var> = (0..n).map(|_| m.add_int_var(0.0.., rng.int(1, 30) as f64)).collect();
        for _ in 0..rng.int(3, 5) {
            let mut e = LinExpr::new();
            for &x in &v {
                if rng.chance(0.7) {
                    let a = rng.int(-8, 10) as f64;
                    if a != 0.0 {
                        e.add_term(x, a);
                    }
                }
            }
            // >= rows with mostly positive coefficients force activity
            m.add_constr(e, rng.int(-10, 25) as f64..);
        }
        m
    }

    /// Solve random models from `generate` and check every learned constraint
    /// against brute-force enumeration; returns (clauses, proofs, runs).
    fn check_learned(generate: fn(&mut Rng) -> Model, seed: u64, trials: usize) -> (usize, usize, usize) {
        let mut rng = Rng(seed);
        let (mut clauses, mut lins, mut runs) = (0usize, 0usize, 0usize);
        let trials: usize = std::env::var("TRIALS").ok().and_then(|v| v.parse().ok()).unwrap_or(trials);
        for trial in 0..trials {
            let model = generate(&mut rng);
            let opts = Options {
                mip_gap: 0.0,
                threads: if trial % 4 == 3 { 2 } else { 1 },
                presolve: trial % 2 == 0,
                cuts: trial % 3 != 0,
                symmetry: trial % 5 != 0,
                ..Options::default()
            };
            LEARNED.with(|l| *l.borrow_mut() = Some(Vec::new()));
            let _ = model.solve(&opts).unwrap();
            let recorded = LEARNED.with(|l| l.borrow_mut().take().unwrap());
            for run in recorded {
                let mdl = &run.model;
                let n = mdl.num_vars();
                if run.items.is_empty() || mdl.cols.iter().any(|c| !c.integer) {
                    continue;
                }
                runs += 1;
                let lo: Vec<f64> = mdl.cols.iter().map(|c| c.lb.ceil()).collect();
                let mut hi: Vec<f64> = mdl.cols.iter().map(|c| c.ub.floor()).collect();
                // unbounded columns (see `model`): check the points of a box;
                // every feasible point in it is a point of the model
                for j in 0..n {
                    if !hi[j].is_finite() {
                        hi[j] = lo[j] + 6.0;
                    }
                }
                let size: f64 = (0..n).map(|j| (hi[j] - lo[j] + 1.0).max(0.0)).product();
                if size == 0.0 || size > 150_000.0 {
                    continue;
                }
                let mut x = lo.clone();
                loop {
                    let act = mdl.eval_activities(&x);
                    let feas = mdl.constrs().all(|c| {
                        let (l, u) = mdl.constr_bounds(c);
                        act[c.index()] >= l - 1e-9 && act[c.index()] <= u + 1e-9
                    });
                    if feas {
                        let xi: Vec<f64> = (0..n).map(|j| x[j] / run.col_scale[j]).collect();
                        let z: f64 = (0..n).map(|j| run.c[j] * xi[j]).sum();
                        for it in &run.items {
                            match it {
                                Learned::Clause(lits, cut) => {
                                    if z < cut - 1e-9 * (1.0 + cut.abs()) {
                                        let ok = lits.iter().any(|&(j, ge, v)| {
                                            if ge { xi[j as usize] >= v - 1e-9 } else { xi[j as usize] <= v + 1e-9 }
                                        });
                                        assert!(
                                            ok,
                                            "trial {trial}: clause {lits:?} (cutoff {cut}) cuts off {x:?} (objective {z})"
                                        );
                                    }
                                }
                                Learned::Lin(idx, val, l, u, cut) => {
                                    if z < cut - 1e-9 * (1.0 + cut.abs()) {
                                        let a: f64 = idx.iter().zip(val).map(|(&j, &v)| v * xi[j]).sum();
                                        let tol = 1e-6 * (1.0 + a.abs());
                                        assert!(
                                            a >= l - tol && a <= u + tol,
                                            "trial {trial}: proof {idx:?} {val:?} in [{l}, {u}] (cutoff {cut}) cuts off {x:?} (activity {a}, objective {z})"
                                        );
                                    }
                                }
                            }
                        }
                    }
                    let mut k = 0;
                    while k < n && x[k] >= hi[k] {
                        x[k] = lo[k];
                        k += 1;
                    }
                    if k == n {
                        break;
                    }
                    x[k] += 1.0;
                }
                for it in &run.items {
                    match it {
                        Learned::Clause(..) => clauses += 1,
                        Learned::Lin(..) => lins += 1,
                    }
                }
            }
        }
        (clauses, lins, runs)
    }
}
