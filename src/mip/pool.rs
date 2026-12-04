//! Node pool, branching paths, cut pool, pseudocost history, and search events.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::atomic::Ordering as AO;

use super::{RELIABILITY, cuts};

use crate::solution::BasisStatus as St;

/// Branching decisions from the root as a shared linked list (siblings
/// share their common prefix): `(col, lb, ub)` to intersect with the global
/// bounds; propagation re-derives the implied bounds.
pub(super) struct Path {
    pub(super) bound: (usize, f64, f64),
    /// Branching kind for dynamic orbital fixing:
    /// 0 = non-binary / GUB branch, 1 = binary down (`<= 0`), 2 = binary up (`>= 1`),
    /// 3 = non-branching propagated fixing (ignored by orbital fixing).
    pub(super) kind: u8,
    pub(super) parent: Option<std::sync::Arc<Path>>,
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

/// A cut `sum val x[idx] >= lo` over internal (scaled) columns, normalized to
/// a largest coefficient of about 1. Global cuts (`local == false`) live in
/// the shared `CutPool`; local cuts (`local == true`) are valid only in the
/// subtree rooted at the node where they were separated.
pub(super) struct PoolCut {
    pub(super) id: u32,
    pub(super) hash: u64,
    idx: Vec<usize>,
    val: Vec<f64>,
    lo: f64,
    norm: f64,
    pub(super) local: bool,
    /// Pool scans since the cut was last violated.
    age: std::sync::atomic::AtomicU32,
}

impl PoolCut {
    /// Normalize a model-space cut (`sum a x_model >= rhs`) into internal
    /// scaled space; returns `None` if empty or numerically unsafe.
    pub(super) fn from_cut(id: u32, cut: &cuts::Cut, col_scale: &[f64], local: bool) -> Option<CutRef> {
        Self::from_cut_max_dyn(id, cut, col_scale, local, 1e7)
    }

    pub(super) fn from_lazy_cut(id: u32, cut: &cuts::Cut, col_scale: &[f64], local: bool) -> Option<CutRef> {
        Self::from_cut_max_dyn(id, cut, col_scale, local, 1e11)
    }

    fn from_cut_max_dyn(id: u32, cut: &cuts::Cut, col_scale: &[f64], local: bool, max_dyn: f64) -> Option<CutRef> {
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
        if !(amax.is_finite() && amax / amin <= max_dyn) {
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
        let norm = val.iter().map(|v| v * v).sum::<f64>().sqrt();
        Some(std::sync::Arc::new(PoolCut { id, hash, idx, val, lo, norm, local, age: Default::default() }))
    }

    /// Relative violation by `x` (internal column values).
    pub(super) fn efficacy(&self, x: &[f64]) -> f64 {
        let act: f64 = self.idx.iter().zip(&self.val).map(|(&j, &a)| a * x[j]).sum();
        (self.lo - act) / self.norm
    }

    pub(super) fn as_row(&self) -> (&[usize], &[f64], f64, f64) {
        (&self.idx[..], &self.val[..], self.lo, f64::INFINITY)
    }

    pub(super) fn age(&self) -> u32 {
        self.age.load(AO::Relaxed)
    }

    pub(super) fn reset_age(&self) {
        self.age.store(0, AO::Relaxed);
    }

    pub(super) fn bump_age(&self) {
        self.age.fetch_add(1, AO::Relaxed);
    }
}

pub(super) type CutRef = std::sync::Arc<PoolCut>;

/// Global cut pool, deduplicated. Workers add pool cuts to their node LPs
/// when violated and drop them again when they stay slack; cuts that have
/// not been violated for a long time leave the pool (LPs and stored nodes
/// that use them keep them alive) (Achterberg 2007, ch. 8).
#[derive(Default)]
pub(super) struct CutPool {
    cuts: Vec<CutRef>,
    seen: std::collections::HashSet<u64>,
    next_id: u32,
}

/// Maximum number of cuts in the global pool.
pub(super) const MAX_POOL_CUTS: usize = 5000;
/// Pool scans without violation after which a cut leaves the pool.
pub(super) const POOL_AGE_LIMIT: u32 = 200;

impl CutPool {
    pub(super) fn len(&self) -> usize {
        self.cuts.len()
    }

    /// Collect pool cuts not in `active_ids` whose violation exceeds
    /// `min_efficacy`, resetting their age and aging non-violated cuts.
    pub(super) fn select_violated(
        &self,
        x: &[f64],
        active_ids: &std::collections::HashSet<u32>,
        min_efficacy: f64,
    ) -> Vec<(f64, CutRef)> {
        let mut cands = Vec::new();
        for c in &self.cuts {
            if active_ids.contains(&c.id) {
                continue;
            }
            let e = c.efficacy(x);
            if e > min_efficacy {
                c.reset_age();
                cands.push((e, c.clone()));
            } else {
                c.bump_age();
            }
        }
        cands
    }

    /// Add a model-space cut (`sum a x_model >= rhs`); returns it, or `None`
    /// if it is a duplicate or numerically unsafe.
    pub(super) fn add(&mut self, cut: &cuts::Cut, col_scale: &[f64]) -> Option<CutRef> {
        let c = PoolCut::from_cut(self.next_id, cut, col_scale, false)?;
        if !self.seen.insert(c.hash) {
            return None;
        }
        if self.cuts.len() >= MAX_POOL_CUTS {
            self.purge();
        }
        self.next_id += 1;
        self.cuts.push(c.clone());
        Some(c)
    }

    /// Remove old cuts: the ones over the age limit, and if the pool is
    /// still full, the older half.
    pub(super) fn purge(&mut self) {
        let age = |c: &CutRef| c.age();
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
pub(super) struct NodeCutCfg {
    /// Separate at nodes up to this depth (0: never)...
    pub(super) depth: usize,
    /// ... and at every `freq`-th node of a worker deeper down (0: never).
    pub(super) freq: u64,
    /// Separation rounds per node.
    pub(super) rounds: usize,
    /// Cuts added to the LP per round.
    pub(super) max_add: usize,
    /// Node LPs a cut may stay slack before it leaves the LP.
    pub(super) age: u16,
    /// Fraction of a worker's time that separation may use.
    pub(super) time_frac: f64,
    /// GMI cuts from node tableaus (globally valid by complementing with
    /// global bounds).
    pub(super) gmi: bool,
    /// Leave out cuts that were slack at the parent when switching to a
    /// stored node's LP.
    pub(super) drop_on_jump: bool,
    /// Minimum number of aged cuts that triggers an LP rebuild to drop them.
    pub(super) drop_min: usize,
    /// Keep separating while the average gain of a cut pass is at least
    /// this multiple of the average gain of a branching.
    pub(super) gain_ratio: f64,
    /// Cuts that are slack when a node separates leave the LP at once.
    pub(super) drop_slack: bool,
    /// Node cuts in an LP: at most `max(max_active, max_active_pct% of m)`.
    pub(super) max_active: usize,
    pub(super) max_active_pct: usize,
}

pub(super) fn node_cut_param(name: &str, default: f64) -> f64 {
    std::env::var(format!("FEASIBLE_NODE_CUT_{name}")).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

impl NodeCutCfg {
    pub(super) fn from_env() -> NodeCutCfg {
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
pub(super) static NODE_CUT_MIN_EFFICACY: std::sync::LazyLock<f64> = std::sync::LazyLock::new(|| node_cut_param("MIN_EFF", 1e-3));

/// Fraction of the local violation of a dual proof that may be given up
/// to make it sparser (relaxing terms with global bounds).
pub(super) fn env_flag0(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v != "0")
}

pub(super) static NODE_RC: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !env_flag0("FEASIBLE_NO_NODE_RC"));
/// Branching on partitioning rows on LP plateaus (experimental, opt-in with
/// `FEASIBLE_GUB_BRANCHING=1`; can slow down node LPs on degenerate plateaus).
pub(super) static GUB_BRANCHING: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("FEASIBLE_GUB_BRANCHING").is_ok_and(|v| v != "0"));
pub(super) static PASS_FIXINGS: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !env_flag0("FEASIBLE_NO_PASS_FIXINGS"));
pub(super) static NODE_CUT_DEBUG: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var_os("FEASIBLE_NODE_CUT_DEBUG").is_some());
pub(super) static PLUNGE_Q: std::sync::LazyLock<f64> =
    std::sync::LazyLock::new(|| std::env::var("XP_PLUNGE_Q").ok().and_then(|v| v.parse().ok()).unwrap_or(f64::INFINITY));

/// Decay of conflict scores (the weight of new conflicts grows by 1/decay).
pub(super) const CONFLICT_DECAY: f64 = 0.98;

/// Weights of the hybrid branching score components besides pseudocosts.
#[derive(Clone, Copy)]
pub(super) struct HybridW {
    pub(super) conflict: f64,
    pub(super) inference: f64,
    pub(super) cutoff: f64,
}

pub(super) static HYBRID_W: std::sync::LazyLock<HybridW> = std::sync::LazyLock::new(|| {
    let f = |k: &str, d: f64| std::env::var(format!("FEASIBLE_HYB_{k}")).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    HybridW { conflict: f("CONFLICT", 0.01), inference: f("INFERENCE", 1e-4), cutoff: f("CUTOFF", 1e-4) }
});

/// Largest magnitude of a bound that propagation records. Larger bounds
/// carry no information and, summed into activities, their rounding errors
/// swamp the tolerances (spurious "infeasible" rows on unbounded integers).
pub(super) const BOUND_MAX: f64 = 1e9;

/// Conflict analysis of propagation and LP infeasibility (off with
/// FEASIBLE_NO_CONFLICT_ANALYSIS=1).
pub(super) static CONFLICT_ANALYSIS: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| !env_flag0("FEASIBLE_NO_CONFLICT_ANALYSIS"));
pub(super) static CUTOFF_ANALYSIS: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| !env_flag0("FEASIBLE_NO_CUTOFF_ANALYSIS"));
pub(super) static CLAUSE_LEN_FRAC: std::sync::LazyLock<f64> =
    std::sync::LazyLock::new(|| std::env::var("FEASIBLE_CLAUSE_LEN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.1));

/// A proof-row coefficient this small next to the largest one is round-off
/// left from recomputing `c + y A` for a basic column, whose exact value is
/// zero; relaxing it with an infinite bound would discard the whole proof on
/// models with unbounded continuous columns.
pub(super) fn is_roundoff(v: f64, bmax: f64) -> bool {
    v.abs() <= 1e-12 * bmax.max(1.0)
}

pub(super) fn cutoff_proofs() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !env_flag0("FEASIBLE_CUTOFF_PROOF"));
    *ON
}

/// Search statistics counters (indices into `Shared.ev`).
#[derive(Clone, Copy)]
pub(super) enum Ev {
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
pub(super) const EV_COUNT: usize = 11;
pub(super) const EV_NAMES: [&str; EV_COUNT] = [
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
pub(super) const POOL_BASIS_LIMIT: usize = 100_000;

pub(super) struct Node {
    /// Identifies the node in a recorded tree (`Internal::tree`).
    pub(super) id: u64,
    pub(super) changes: Option<std::sync::Arc<Path>>,
    /// Starting basis, shared between siblings, and the pool cuts that
    /// are rows of the LP it belongs to (in row order).
    pub(super) basis: Option<std::sync::Arc<Vec<St>>>,
    pub(super) cuts: std::sync::Arc<Vec<CutRef>>,
    /// Lower bound on the internal (minimization) objective of this subtree.
    pub(super) bound: f64,
    pub(super) depth: usize,
    /// How this node was created: `(col, up, distance, parent objective)`.
    pub(super) branch: Option<(usize, bool, f64, f64)>,
    /// Bounds tightened (against the global bounds) at the parent after
    /// its propagation, for the inference history.
    pub(super) ntight: u32,
}

/// Pool entry ordered by bound (smallest first), then depth (deepest first).
pub(super) struct HeapNode(Node);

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

pub(super) struct Pool {
    pub(super) heap: BinaryHeap<HeapNode>,
    pub(super) stack: Vec<Node>,
    pub(super) depth_first: bool,
    /// Workers currently holding a node.
    pub(super) active: usize,
    pub(super) done: bool,
}

impl Pool {
    pub(super) fn push(&mut self, n: Node) {
        if self.depth_first { self.stack.push(n) } else { self.heap.push(HeapNode(n)) }
    }
    pub(super) fn pop(&mut self) -> Option<Node> {
        if self.depth_first { self.stack.pop() } else { self.heap.pop().map(|h| h.0) }
    }
    pub(super) fn len(&self) -> usize {
        self.heap.len() + self.stack.len()
    }
    pub(super) fn min_bound(&self) -> f64 {
        let h = self.heap.peek().map_or(f64::INFINITY, |h| h.0.bound);
        self.stack.iter().map(|nd| nd.bound).fold(h, f64::min)
    }
}

/// Pseudocosts with a running global average for uninitialized variables,
/// plus optional symmetry-orbit averages so unprobed variables inherit
/// observations from their symmetric peers.
pub(super) struct Pc {
    sum: [Vec<f64>; 2],
    cnt: [Vec<u32>; 2],
    tot: [f64; 2],
    tot_cnt: [u64; 2],
    orbit_of: Vec<u32>,
    orbit_sum: [Vec<f64>; 2],
    orbit_cnt: [Vec<u32>; 2],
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
    pub(super) fn record_cutoff(&mut self, j: usize, up: bool) {
        let d = up as usize;
        self.cutoffs[d][j] += 1;
        self.cutoff_tot[d] += 1;
    }
    pub(super) fn avg_branch_gain(&self) -> Option<f64> {
        if self.tot_cnt[0] == 0 || self.tot_cnt[1] == 0 {
            return None;
        }
        Some(0.25 * (self.tot[0] / self.tot_cnt[0] as f64 + self.tot[1] / self.tot_cnt[1] as f64))
    }
    pub(super) fn value(&self, j: usize, up: bool) -> f64 {
        let k = up as usize;
        if self.cnt[k][j] > 0 {
            self.sum[k][j] / self.cnt[k][j] as f64
        } else if let Some(&oid) = self.orbit_of.get(j)
            && oid != u32::MAX
            && self.orbit_cnt[k][oid as usize] > 0
        {
            self.orbit_sum[k][oid as usize] / self.orbit_cnt[k][oid as usize] as f64
        } else if self.tot_cnt[k] > 0 {
            self.tot[k] / self.tot_cnt[k] as f64
        } else {
            1.0
        }
    }
    pub(super) fn reliable(&self, j: usize) -> bool {
        self.cnt[0][j] >= RELIABILITY && self.cnt[1][j] >= RELIABILITY
    }
    pub(super) fn new(n: usize, orbits: Option<(&[u32], usize)>) -> Pc {
        let (orbit_of, n_orb) = match orbits {
            Some((o, k)) => (o.to_vec(), k),
            None => (Vec::new(), 0),
        };
        Pc {
            sum: [vec![0.0; n], vec![0.0; n]],
            cnt: [vec![0; n], vec![0; n]],
            tot: [0.0; 2],
            tot_cnt: [0; 2],
            orbit_of,
            orbit_sum: [vec![0.0; n_orb], vec![0.0; n_orb]],
            orbit_cnt: [vec![0; n_orb], vec![0; n_orb]],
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
    pub(super) fn record_inference(&mut self, j: usize, up: bool, k: f64, cutoff: bool) {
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
    pub(super) fn record_conflict(&mut self, idx: &[usize]) {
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
    pub(super) fn hybrid_extra(&self, j: usize, w: &HybridW, n: usize) -> f64 {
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
            sc += w.inference * norm(branch_score(v0, v1), branch_score(a0, a1));
        }
        if w.cutoff > 0.0 {
            let v = |d: usize| {
                let c = (self.inf_cnt[d][j] as f64).max(1.0);
                let tc = (self.inf_tot_cnt[d] as f64).max(1.0);
                (self.cutoffs[d][j] as f64 / c, self.cutoff_tot[d] as f64 / tc)
            };
            let ((v0, a0), (v1, a1)) = (v(0), v(1));
            sc += w.cutoff * norm(branch_score(v0, v1), branch_score(a0, a1));
        }
        sc
    }
    /// Pseudocost score of the average column (for normalization).
    pub(super) fn avg_score(&self) -> f64 {
        let a = |d: usize| if self.tot_cnt[d] > 0 { self.tot[d] / self.tot_cnt[d] as f64 } else { 1.0 };
        branch_score(0.5 * a(0), 0.5 * a(1))
    }
    pub(super) fn record(&mut self, j: usize, up: bool, dist: f64, gain: f64) {
        if dist > 1e-9 && gain.is_finite() {
            let k = up as usize;
            let v = gain.max(0.0) / dist;
            self.sum[k][j] += v;
            self.cnt[k][j] += 1;
            self.tot[k] += v;
            self.tot_cnt[k] += 1;
            if let Some(&oid) = self.orbit_of.get(j)
                && oid != u32::MAX
            {
                self.orbit_sum[k][oid as usize] += v;
                self.orbit_cnt[k][oid as usize] += 1;
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum DiveMode {
    Fractional,
    CoefficientLock,
    Pseudocost,
}

pub(super) fn branch_score(gd: f64, gu: f64) -> f64 {
    gd.max(1e-6) * gu.max(1e-6)
}
