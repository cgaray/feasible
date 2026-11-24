//! High-performance revised simplex engine.
//!
//! Same internal form as [`crate::lp::primal`]: variables `0..m` are the row
//! (auxiliary) variables with columns `+e_i`, variables `m..m+n` are the
//! structural variables with columns `-A_j`, and `[I -A] x = 0`.
//!
//! The main algorithm is the dual simplex method with
//! * dual steepest-edge pricing,
//! * a bound-flipping (long-step) ratio test with Harris tolerances,
//! * incremental updates of primal values, reduced costs and weights,
//! * row-wise PRICE that exploits a sparse pivot row,
//! * a dual phase 1 on an auxiliary boxed problem, and
//! * cost perturbation against degeneracy, followed by a primal phase 2
//!   clean-up once the perturbation is removed,
//! * a dual phase 1 by artificial bounds, with the auxiliary problem as
//!   fallback, and
//! * for large problems, std-thread parallelism: the DSE, entering-column
//!   and bound-flip FTRANs run concurrently, and with >= 1000 rows the dual
//!   simplex works with suboptimization (PAMI, Huangfu & Hall 2018): several
//!   candidate rows are BTRANed and PRICEd in parallel per major iteration
//!   and pivoted on in minor iterations. `LpParams::threads = 1` is serial.
//!
//! The basis factorization is accessed through the [`Factor`] trait.

use std::time::Instant;

use super::data::LpData;
use super::lu::{LuFactor, SolveWs, SparseVec};
use super::params::{LpParams, nonbasic_status};
use crate::solution::BasisStatus as St;

/// The LP an engine works on: borrowed from the caller, or shared ownership
/// (branch-and-bound workers rebuild their engine on a copy of the model
/// with cut rows appended and keep it alive this way).
pub(crate) enum DataRef<'a> {
    Borrowed(&'a LpData),
    Shared(std::sync::Arc<LpData>),
}

impl std::ops::Deref for DataRef<'_> {
    type Target = LpData;
    #[inline]
    fn deref(&self) -> &LpData {
        match self {
            DataRef::Borrowed(d) => d,
            DataRef::Shared(d) => d,
        }
    }
}

impl<'a> From<&'a LpData> for DataRef<'a> {
    fn from(d: &'a LpData) -> Self {
        DataRef::Borrowed(d)
    }
}

impl From<std::sync::Arc<LpData>> for DataRef<'_> {
    fn from(d: std::sync::Arc<LpData>) -> Self {
        DataRef::Shared(d)
    }
}

const NONE: usize = usize::MAX;

/// Problems with at least this many rows use the helper threads for the
/// DSE FTRAN (when it is slow enough) ...
const PAR_MIN_ROWS: usize = 200;
/// ... and the DSE FTRAN overlaps PRICE/CHUZC once it averages this long.
const PAR_MIN_TAU_SECS: f64 = 20e-6;
/// The primal infeasibility list is maintained incrementally for update
/// vectors with fewer than `m / INF_TRACK_DENSITY` entries, else rebuilt.
const INF_TRACK_DENSITY: usize = 8;
/// Every `TAU_PROBE` iterations the DSE FTRAN is solved in full (to keep
/// the size estimate current); in between it is solved partially when the
/// closure is estimated `TAU_PARTIAL_GAIN` times smaller than the result.
const TAU_PROBE: u64 = 16;
const TAU_PARTIAL_GAIN: f64 = 2.0;
/// Smallest |pivot row entry| of a candidate that may bound the CHUZC
/// step for pruning (above any noise level unless the row has entries
/// beyond 1e5).
const CHUZC_PRUNE_BETA: f64 = 1e-7;
/// PAMI (suboptimization) from this many rows on, with this many candidates.
const PAMI_MIN_ROWS: usize = 1000;
const PAMI_CANDIDATES: usize = 4;
/// A minor iteration needs a candidate merit of at least this fraction of
/// the best merit of its major iteration.
const PAMI_MINOR_MERIT: f64 = 0.3;
/// Update the candidates' pivot rows in parallel above this row length.
const PAMI_PAR_UPDATE_NNZ: usize = 2000;
/// Helper threads spin this long (microseconds) for the next job, then park.
const HELPER_SPIN_US: u64 = 500;

/// Persistent helper threads that run borrowed jobs while the calling
/// thread does other work (fork-join; std threads only).
mod helper;
mod simplex;

struct Cand {
    p: usize,
    rho: WorkVec,
    row: WorkVec,
}

/// Work vector: dense values plus a non-zero index list.
pub(crate) type WorkVec = SparseVec;

impl WorkVec {
    /// Call `f(i, v)` for every non-zero entry.
    #[inline]
    pub fn for_each(&self, mut f: impl FnMut(usize, f64)) {
        if self.sparse {
            for &i in &self.idx {
                let v = self.val[i];
                if v != 0.0 {
                    f(i, v);
                }
            }
        } else {
            for (i, &v) in self.val.iter().enumerate() {
                if v != 0.0 {
                    f(i, v);
                }
            }
        }
    }
}

/// Signed bound violation of value `v` in `[l, u]` beyond tolerance `t`.
#[inline(always)]
fn infeasibility(v: f64, l: f64, u: f64, t: f64) -> f64 {
    if v < l - t {
        v - l
    } else if v > u + t {
        v - u
    } else {
        0.0
    }
}

/// Threads a solve may use: `params.threads`, or the available parallelism.
fn thread_budget(params: &LpParams) -> usize {
    let avail = std::thread::available_parallelism().map_or(1, |n| n.get());
    if params.threads == 0 { avail } else { params.threads.min(avail) }
}

/// `rho^T N_k` for column `k` of `[I -A]`.
#[inline]
fn dot_col(data: &LpData, rho: &[f64], k: usize) -> f64 {
    let m = data.m;
    if k < m {
        rho[k]
    } else {
        let j = k - m;
        let (s, e) = (data.col_start[j], data.col_start[j + 1]);
        -crate::simd::sparse_dot_usize(&data.vals[s..e], &data.row_idx[s..e], rho)
    }
}

/// Row-wise copy of `-A` whose rows keep the entries of non-basic columns
/// first (Hall & McKinnon 2005; the "partitioned" row matrix of HiGHS), so
/// that a row-wise PRICE touches only non-basic columns. Entry `t` of the
/// column-wise matrix sits at position `pos[t]` of the row-wise one.
#[derive(Default)]
struct RowPart {
    start: Vec<usize>,
    /// Number of non-basic entries at the front of each row.
    nb: Vec<u32>,
    col: Vec<u32>,
    val: Vec<f64>,
    /// Column-wise index of each row-wise entry, and the inverse.
    src: Vec<u32>,
    pos: Vec<u32>,
    ok: bool,
}

impl RowPart {
    fn build(&mut self, data: &LpData, stat: &[St]) {
        let (m, n) = (data.m, data.n);
        let nnz = data.row_idx.len();
        self.start.clear();
        self.start.resize(m + 1, 0);
        for &i in &data.row_idx {
            self.start[i + 1] += 1;
        }
        for i in 0..m {
            self.start[i + 1] += self.start[i];
        }
        self.nb.clear();
        self.nb.resize(m, 0);
        self.col.resize(nnz, 0);
        self.val.resize(nnz, 0.0);
        self.src.resize(nnz, 0);
        self.pos.resize(nnz, 0);
        // non-basic entries from the front, basic ones from the back
        let mut back: Vec<usize> = self.start[1..].to_vec();
        for j in 0..n {
            let basic = stat[m + j] == St::Basic;
            for t in data.col_start[j]..data.col_start[j + 1] {
                let i = data.row_idx[t];
                let q = if basic {
                    back[i] -= 1;
                    back[i]
                } else {
                    let q = self.start[i] + self.nb[i] as usize;
                    self.nb[i] += 1;
                    q
                };
                self.col[q] = j as u32;
                self.val[q] = -data.vals[t];
                self.src[q] = t as u32;
                self.pos[t] = q as u32;
            }
        }
        self.ok = true;
    }

    #[inline]
    fn swap(&mut self, a: usize, b: usize) {
        if a != b {
            self.col.swap(a, b);
            self.val.swap(a, b);
            self.src.swap(a, b);
            self.pos[self.src[a] as usize] = a as u32;
            self.pos[self.src[b] as usize] = b as u32;
        }
    }

    /// Column `j` became basic (`basic`) or non-basic.
    fn set_basic(&mut self, data: &LpData, j: usize, basic: bool) {
        if !self.ok {
            return;
        }
        for t in data.col_start[j]..data.col_start[j + 1] {
            let i = data.row_idx[t];
            let q = self.pos[t] as usize;
            if basic {
                let last = self.start[i] + self.nb[i] as usize - 1;
                debug_assert!(q <= last);
                self.swap(q, last);
                self.nb[i] -= 1;
            } else {
                let first = self.start[i] + self.nb[i] as usize;
                debug_assert!(q >= first);
                self.swap(q, first);
                self.nb[i] += 1;
            }
        }
    }

    fn invalidate(&mut self) {
        self.ok = false;
    }

    fn is_valid(&self) -> bool {
        self.ok
    }

    /// Pivot row `rho^T N` over the non-basic variables into `out` (dimension
    /// m + n), row-wise when `rho` is sparse enough, else column-wise. Returns
    /// true for the row-wise variant.
    fn price_into(&self, data: &LpData, stat: &[St], rho: &WorkVec, out: &mut WorkVec) -> bool {
        out.clear();
        let m = data.m;
        let nt = stat.len();
        debug_assert!(self.ok);
        // row-wise cost: non-basic entries of the rows in rho's pattern;
        // column-wise cost: all entries plus all columns
        let row_cost: usize = if rho.sparse { rho.idx.iter().map(|&i| self.nb[i] as usize + 1).sum() } else { usize::MAX };
        if row_cost < (data.row_idx.len() + nt) / 2 {
            for &i in &rho.idx {
                let r = rho.val[i];
                if r == 0.0 {
                    continue;
                }
                if stat[i] != St::Basic {
                    out.add(i, r);
                }
                let s = self.start[i];
                let e = s + self.nb[i] as usize;
                for (&c, &a) in self.col[s..e].iter().zip(&self.val[s..e]) {
                    out.add(m + c as usize, r * a);
                }
            }
            true
        } else {
            for k in 0..nt {
                if stat[k] == St::Basic {
                    continue;
                }
                let v = dot_col(data, &rho.val, k);
                if v != 0.0 {
                    out.val[k] = v;
                    out.idx.push(k);
                }
            }
            false
        }
    }
}

/// Basis factorization interface.
pub(crate) trait Factor: Default + Send + Sync {
    /// Factorize the `m x m` basis given column-wise (CSC). On singularity,
    /// returns the dependent basis positions and the rows left without a pivot.
    fn factorize(
        &mut self,
        m: usize,
        col_start: &[usize],
        row_idx: &[usize],
        vals: &[f64],
    ) -> Result<(), (Vec<usize>, Vec<usize>)>;
    /// `v <- B^{-1} v`; when `for_update`, remember the column for `update`.
    fn ftran(&mut self, v: &mut WorkVec, for_update: bool);
    /// `v <- B^{-T} v`.
    fn btran(&mut self, v: &mut WorkVec);
    /// Replace basis column `p` by the last column passed to `ftran(.., true)`.
    /// Returns false when the update is unstable and a refactorization is needed.
    fn update(&mut self, p: usize) -> bool;
    fn needs_refactor(&self) -> bool;
    /// Make subsequent factorizations more stable (e.g. raise the pivot
    /// threshold). Returns false if already at the most stable setting.
    fn tighten(&mut self) -> bool;
    /// Workspace for [`ftran_ws`](Factor::ftran_ws) / [`btran_ws`](Factor::btran_ws).
    type Ws: Default + Send;
    /// `v <- B^{-1} v` with a caller workspace; with `spike`, keep what
    /// [`update_spike`](Factor::update_spike) needs there.
    fn ftran_ws(&self, v: &mut WorkVec, ws: &mut Self::Ws, spike: Option<&mut WorkVec>);
    /// `v <- B^{-T} v` with a caller workspace.
    fn btran_ws(&self, v: &mut WorkVec, ws: &mut Self::Ws);
    /// Like `update`, for a column solved by `ftran_ws` with `spike`.
    fn update_spike(&mut self, p: usize, spike: &WorkVec, alpha_p: f64) -> bool;
    /// Non-zeros in (L, U, R) for diagnostics.
    fn fill(&self) -> (usize, usize, usize) {
        (0, 0, 0)
    }
    /// Optionally renumber the basis positions after a factorization to
    /// suit the factors: returns true and the old position of each new
    /// position in `perm`, or false to keep the positions.
    fn relabel_cols(&mut self, _perm: &mut Vec<usize>) -> bool {
        false
    }
    /// `v <- B^{-1} v` computed only at the basis positions `targets` (other
    /// entries undefined, but covered by the index list); returns the
    /// number of entries solved for, or `None` if not supported.
    fn ftran_partial(&mut self, _v: &mut WorkVec, _targets: &[usize]) -> Option<usize> {
        None
    }
    /// Fold update solve work accumulated in external workspaces into this
    /// factorization's refactorization heuristic (and reset the workspaces).
    fn fold_ws_work(&mut self, _wss: &mut [Self::Ws]) {}
}

impl Factor for LuFactor {
    fn factorize(
        &mut self,
        m: usize,
        col_start: &[usize],
        row_idx: &[usize],
        vals: &[f64],
    ) -> Result<(), (Vec<usize>, Vec<usize>)> {
        LuFactor::factorize(self, m, col_start, row_idx, vals).map_err(|e| (e.bad_positions, e.free_rows))
    }

    #[inline]
    fn ftran(&mut self, v: &mut WorkVec, for_update: bool) {
        if for_update { self.ftran_for_update(v) } else { LuFactor::ftran(self, v) }
    }

    #[inline]
    fn btran(&mut self, v: &mut WorkVec) {
        LuFactor::btran(self, v)
    }

    fn update(&mut self, p: usize) -> bool {
        LuFactor::update(self, p).is_ok()
    }

    fn needs_refactor(&self) -> bool {
        LuFactor::needs_refactor(self)
    }

    fn fill(&self) -> (usize, usize, usize) {
        LuFactor::fill(self)
    }

    type Ws = SolveWs;

    fn ftran_ws(&self, v: &mut WorkVec, ws: &mut Self::Ws, spike: Option<&mut WorkVec>) {
        LuFactor::ftran_ws(self, v, ws, spike)
    }

    fn btran_ws(&self, v: &mut WorkVec, ws: &mut Self::Ws) {
        LuFactor::btran_ws(self, v, ws)
    }

    fn update_spike(&mut self, p: usize, spike: &WorkVec, alpha_p: f64) -> bool {
        LuFactor::update_with_spike(self, p, spike, alpha_p).is_ok()
    }

    fn relabel_cols(&mut self, perm: &mut Vec<usize>) -> bool {
        LuFactor::relabel_cols(self, perm);
        true
    }

    fn ftran_partial(&mut self, v: &mut WorkVec, targets: &[usize]) -> Option<usize> {
        LuFactor::ftran_partial(self, v, targets)
    }

    fn fold_ws_work(&mut self, wss: &mut [Self::Ws]) {
        let mut total = 0u64;
        for ws in wss {
            total = total.saturating_add(ws.take_upd_work());
        }
        self.add_upd_work(total);
    }

    fn tighten(&mut self) -> bool {
        let p = &mut self.params;
        let next = match p.threshold {
            t if t < 0.3 => 0.3,
            t if t < 0.6 => 0.6,
            t if t < 0.9 => 0.9,
            _ => return false,
        };
        p.threshold = next;
        true
    }
}

/// Diagnostic counters for numerical events.
#[derive(Debug, Default, Clone)]
pub(crate) struct Diag {
    pub refactors: u64,
    pub singular: u64,
    pub update_fail: u64,
    pub mismatch: u64,
    pub tiny_pivot: u64,
    pub perturb: u64,
    pub rejected_certificates: u64,
    pub stalls: u64,
    pub refactor_needs: u64,
    pub shifts: u64,
    pub primal_iters: u64,
    pub primal_flips: u64,
    pub degenerate_dual: u64,
    pub cost_shifts: u64,
    pub threshold_raised: u64,
    pub max_alpha_err: f64,
    pub min_pivot: f64,
    /// Seconds per dual iteration stage (FEASIBLE_DEBUG): top, CHUZR, BTRAN,
    /// PRICE, CHUZC, FTRAN, DSE FTRAN, flips, updates, basis change.
    pub time: [f64; 10],
    /// PRICE calls row-wise / column-wise, sum of rho and row nnz.
    pub price_row: u64,
    pub price_col: u64,
    pub rho_nnz: u64,
    pub row_nnz: u64,
    pub col_nnz: u64,
    pub tau_nnz: u64,
    pub tau_partial: u64,
    pub aux_nnz: u64,
    pub t_factor: f64,
    pub majors: u64,
    pub new_cands: u64,
}

/// Why an iteration loop stopped early.
pub(crate) enum Stop {
    IterationLimit,
    TimeLimit,
    /// No acceptable pivot exists for any infeasible row.
    Numerical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    Optimal,
    /// Dual unbounded: primal infeasible.
    Infeasible,
    /// Primal unbounded.
    Unbounded,
    Cutoff,
}

pub(crate) struct Engine<'a, F: Factor> {
    data: DataRef<'a>,
    params: LpParams,
    m: usize,
    nt: usize,
    /// Working bounds (phase-1 bounds during dual phase 1).
    lb: Vec<f64>,
    ub: Vec<f64>,
    /// Bounds of the problem being solved.
    orig_lb: Vec<f64>,
    orig_ub: Vec<f64>,
    /// Working costs (possibly perturbed or zeroed).
    cost: Vec<f64>,
    /// Per-variable dual feasibility tolerance, tightened where scaling
    /// magnifies reduced costs so the tolerance holds on the unscaled model.
    dtol: Vec<f64>,
    x: Vec<f64>,
    d: Vec<f64>,
    stat: Vec<St>,
    head: Vec<usize>,
    pos_of: Vec<usize>,
    /// Dual steepest-edge weights per basis position.
    w: Vec<f64>,
    factor: F,
    /// True when x and d were recomputed from a fresh factorization and no
    /// update has happened since.
    fresh: bool,
    iterations: u64,
    limit_checks: std::cell::Cell<u32>,
    /// Costs currently differ from the true costs.
    perturbed: bool,
    /// Diagnostic counters (printed with FEASIBLE_DEBUG set).
    pub(crate) diag: Diag,
    /// Basis positions temporarily excluded from CHUZR after a failed pivot.
    taboo: Vec<bool>,
    taboo_list: Vec<usize>,
    /// Variables temporarily excluded from the primal CHUZC after an
    /// unverifiable unboundedness claim.
    ptaboo: Vec<bool>,
    ptaboo_list: Vec<usize>,
    /// Bound shifts `(var, original lb, original ub)` applied to absorb
    /// numerically insignificant infeasibilities.
    shifts: Vec<(usize, f64, f64)>,
    allow_shift: bool,
    /// Magnitude multiplier and RNG state for cost perturbations.
    perturb_scale: f64,
    seed: u64,
    /// Dual tolerances before polishing.
    base_dtol: Vec<f64>,
    /// Iteration count at which the current solve must stop.
    iter_cap: u64,
    /// Iteration count at the start of the current solve.
    iter_start: u64,
    /// Whether the factorization matches `head`.
    factored: bool,
    /// Number of from-scratch recomputations of x and d.
    recomputes: u64,
    /// Temporary artificial bounds (dual phase 1) are in force.
    art_active: bool,
    /// Use a recomputation instead of a refactorization before terminal
    /// decisions (cheaper for short re-solves in branch-and-bound).
    cheap_terminal: bool,
    prof_on: bool,
    last_tick: Instant,
    /// Helper thread for the DSE FTRAN (created on demand), whether to use
    /// it, and a running average of the DSE FTRAN time in seconds.
    helper: Option<helper::Pool>,
    par: bool,
    tau_time: f64,
    /// PAMI (dual simplex with suboptimization): number of candidate rows
    /// per major iteration (<= 1: off), the current candidates, a free list,
    /// per-thread solve workspaces, and a counter of basis changes that the
    /// candidates cannot follow.
    pami_k: usize,
    cands: Vec<Cand>,
    cand_free: Vec<Cand>,
    cand_new: Vec<Cand>,
    wss: Vec<F::Ws>,
    epoch: u64,
    cand_epoch: u64,
    /// Spike of the entering column when it was solved with `ftran_ws`.
    spike: WorkVec,
    use_spike: bool,
    major_best: f64,
    /// Row multipliers of the last verified infeasibility proof (dense, m).
    farkas: Option<Vec<f64>>,
    /// DSE weights by variable for the basis of the next `resolve` (used
    /// once, when that basis differs from the current one).
    seed_w: Option<Vec<f64>>,
    // work storage
    rho: WorkVec,
    col: WorkVec,
    tau: WorkVec,
    aux: WorkVec,
    /// Pivot row over all variables (non-zero only for non-basic ones).
    row: WorkVec,
    bcol_start: Vec<usize>,
    bcol_idx: Vec<usize>,
    bcol_val: Vec<f64>,
    flips: Vec<usize>,
    bfrt: Vec<(f64, f64, usize, f64)>,
    /// Primal infeasibilities of the basic variables (Hall & McKinnon 2005):
    /// squared infeasibility per basis position, and a list containing every
    /// infeasible position (possibly also some feasible ones, removed lazily
    /// by CHUZR). Valid while `inf_ok`; x or bound changes that are not
    /// tracked incrementally clear it.
    inf_sq: Vec<f64>,
    in_inf: Vec<bool>,
    inf_list: Vec<usize>,
    inf_ok: bool,
    /// Partitioned row-wise matrix for PRICE.
    part: RowPart,
    /// Running averages of the full DSE FTRAN result size and of the
    /// closure size of partial ones (see `Factor::ftran_partial`).
    tau_avg: f64,
    closure_avg: f64,
}

impl<'a, F: Factor> Engine<'a, F> {
    pub fn new_for_mip(data: impl Into<DataRef<'a>>, params: &'a LpParams, factor: F, seed_w: Option<Vec<f64>>) -> Self {
        let mut eng = Self::new(data, params, factor, None, None);
        eng.cheap_terminal = true;
        eng.seed_w = seed_w;
        eng
    }

    pub fn new(
        data: impl Into<DataRef<'a>>,
        params: &LpParams,
        factor: F,
        col_bounds: Option<(&[f64], &[f64])>,
        basis: Option<&[St]>,
    ) -> Engine<'a, F> {
        let data: DataRef<'a> = data.into();
        let m = data.m;
        let nt = m + data.n;
        let mut lb = data.lb.clone();
        let mut ub = data.ub.clone();
        if let Some((l, u)) = col_bounds {
            lb[m..].copy_from_slice(l);
            ub[m..].copy_from_slice(u);
        }
        let mut stat: Vec<St> = match basis {
            Some(b) if b.len() == nt && b.iter().filter(|&&s| s == St::Basic).count() == m => b.to_vec(),
            _ => (0..nt).map(|k| if k < m { St::Basic } else { St::AtLower }).collect(),
        };
        for k in 0..nt {
            if stat[k] != St::Basic {
                stat[k] = nonbasic_status(lb[k], ub[k], stat[k]);
            }
        }
        let head: Vec<usize> = (0..nt).filter(|&k| stat[k] == St::Basic).collect();
        let mut pos_of = vec![NONE; nt];
        for (p, &k) in head.iter().enumerate() {
            pos_of[k] = p;
        }
        let prof_on = std::env::var_os("FEASIBLE_DEBUG").is_some() || std::env::var_os("FEASIBLE_ENGINE_DEBUG").is_some();
        if prof_on {
            eprintln!("engine: m {} n {} nnz {}", m, data.n, data.vals.len());
        }
        let mut dtol = vec![params.tol_dj; nt];
        for i in 0..m {
            // unscaled row dual = d_i * r_i
            dtol[i] = params.tol_dj * (1.0 / data.row_scale[i]).min(1.0);
        }
        for j in 0..data.n {
            // unscaled reduced cost = d_j / s_j
            dtol[m + j] = params.tol_dj * data.col_scale[j].min(1.0);
        }
        let cost = data.c.clone();
        Engine {
            data,
            params: params.clone(),
            dtol: dtol.clone(),
            m,
            nt,
            orig_lb: lb.clone(),
            orig_ub: ub.clone(),
            lb,
            ub,
            cost,
            x: vec![0.0; nt],
            d: vec![0.0; nt],
            stat,
            head,
            pos_of,
            w: vec![1.0; m],
            factor,
            fresh: false,
            iterations: 0,
            limit_checks: std::cell::Cell::new(0),
            perturbed: false,
            diag: Diag::default(),
            taboo: vec![false; m],
            taboo_list: Vec::new(),
            ptaboo: vec![false; nt],
            ptaboo_list: Vec::new(),
            shifts: Vec::new(),
            allow_shift: true,
            perturb_scale: 1.0,
            seed: params.seed,
            base_dtol: dtol.clone(),
            iter_cap: params.iteration_limit,
            iter_start: 0,
            factored: false,
            recomputes: 0,
            cheap_terminal: false,
            art_active: false,
            prof_on,
            last_tick: Instant::now(),
            helper: None,
            par: m >= PAR_MIN_ROWS && thread_budget(params) >= 2,
            tau_time: 0.0,
            pami_k: 0,
            cands: Vec::new(),
            cand_free: Vec::new(),
            cand_new: Vec::new(),
            wss: Vec::new(),
            epoch: 0,
            cand_epoch: 0,
            spike: WorkVec::new(m),
            use_spike: false,
            major_best: 0.0,
            farkas: None,
            seed_w: None,
            rho: WorkVec::new(m),
            col: WorkVec::new(m),
            tau: WorkVec::new(m),
            aux: WorkVec::new(m),
            row: WorkVec::new(nt),
            bcol_start: Vec::new(),
            bcol_idx: Vec::new(),
            bcol_val: Vec::new(),
            flips: Vec::new(),
            bfrt: Vec::new(),
            inf_sq: vec![0.0; m],
            in_inf: vec![false; m],
            inf_list: Vec::new(),
            inf_ok: false,
            part: RowPart::default(),
            tau_avg: 0.0,
            closure_avg: 0.0,
        }
    }

    // ----- basic linear algebra -----------------------------------------------------

    /// Visit the non-zeros of column `k` of `[I -A]`.
    #[inline]
    fn for_col(&self, k: usize, mut f: impl FnMut(usize, f64)) {
        if k < self.m {
            f(k, 1.0);
        } else {
            let j = k - self.m;
            let d = &*self.data;
            for p in d.col_start[j]..d.col_start[j + 1] {
                f(d.row_idx[p], -d.vals[p]);
            }
        }
    }

    /// `rho^T N_k`.
    #[inline]
    fn dot_col(&self, rho: &[f64], k: usize) -> f64 {
        if k < self.m {
            rho[k]
        } else {
            let j = k - self.m;
            let d = &*self.data;
            let mut s = 0.0;
            for p in d.col_start[j]..d.col_start[j + 1] {
                s -= rho[d.row_idx[p]] * d.vals[p];
            }
            s
        }
    }

    fn refactor(&mut self) {
        self.diag.refactors += 1;
        for _attempt in 0..5 {
            self.bcol_start.clear();
            self.bcol_idx.clear();
            self.bcol_val.clear();
            self.bcol_start.push(0);
            for p in 0..self.m {
                let k = self.head[p];
                if k < self.m {
                    self.bcol_idx.push(k);
                    self.bcol_val.push(1.0);
                } else {
                    let j = k - self.m;
                    let d = &*self.data;
                    for q in d.col_start[j]..d.col_start[j + 1] {
                        self.bcol_idx.push(d.row_idx[q]);
                        self.bcol_val.push(-d.vals[q]);
                    }
                }
                self.bcol_start.push(self.bcol_idx.len());
            }
            if self.prof_on && self.diag.refactors % 10 == 1 {
                let (l, u, r) = self.factor.fill();
                eprintln!("refactor {}: before L {l} U {u} R {r}; basis nnz {}", self.diag.refactors, self.bcol_idx.len());
            }
            let t0 = self.prof_on.then(Instant::now);
            let res = self.factor.factorize(self.m, &self.bcol_start, &self.bcol_idx, &self.bcol_val);
            if let Some(t0) = t0 {
                self.diag.t_factor += t0.elapsed().as_secs_f64();
            }
            match res {
                Ok(()) => {
                    self.factored = true;
                    self.relabel_positions();
                    let dold = if self.prof_on { self.d.clone() } else { Vec::new() };
                    self.compute_primal();
                    self.compute_dual();
                    if self.prof_on {
                        let (mut e, mut ke) = (0.0f64, 0);
                        for k in 0..self.nt {
                            if (self.d[k] - dold[k]).abs() > e {
                                e = (self.d[k] - dold[k]).abs();
                                ke = k;
                            }
                        }
                        if e > 1e-6 {
                            eprintln!(
                                "refactor it {} d err {e:.2e} at {ke} (d {:.2e} cost {:.2e})",
                                self.iterations, self.d[ke], self.cost[ke]
                            );
                        }
                    }
                    self.fresh = true;
                    self.recomputes += 1;
                    return;
                }
                Err((bad, free_rows)) => {
                    self.diag.singular += 1;
                    if self.factor.tighten() {
                        self.diag.threshold_raised += 1;
                    }
                    let repl: Vec<usize> = free_rows.into_iter().filter(|&r| self.stat[r] != St::Basic).collect();
                    self.epoch += 1;
                    self.part.invalidate();
                    for (pos, r) in bad.into_iter().zip(repl) {
                        let leaving = self.head[pos];
                        self.stat[leaving] = self.nearest_status(leaving);
                        self.pos_of[leaving] = NONE;
                        self.head[pos] = r;
                        self.stat[r] = St::Basic;
                        self.pos_of[r] = pos;
                        self.w[pos] = 1.0;
                    }
                }
            }
        }
        // last resort: slack basis
        for k in 0..self.nt {
            if k < self.m {
                self.stat[k] = St::Basic;
                self.pos_of[k] = k;
            } else if self.stat[k] == St::Basic {
                self.stat[k] = self.nearest_status(k);
                self.pos_of[k] = NONE;
            }
        }
        self.head = (0..self.m).collect();
        self.w.fill(1.0);
        self.epoch += 1;
        self.part.invalidate();
        self.refactor();
    }

    /// Let the factorization renumber the basis positions (so that its
    /// solves skip a permutation) and reorder everything kept by position.
    fn relabel_positions(&mut self) {
        let mut perm = std::mem::take(&mut self.bcol_idx);
        if self.factor.relabel_cols(&mut perm) {
            let m = self.m;
            debug_assert_eq!(perm.len(), m);
            if (0..m).any(|k| perm[k] != k) {
                // new position k holds the variable of old position perm[k]
                let mut tmp = std::mem::take(&mut self.bcol_start);
                tmp.clear();
                tmp.extend(perm.iter().map(|&o| self.head[o]));
                std::mem::swap(&mut self.head, &mut tmp);
                for (k, &v) in self.head.iter().enumerate() {
                    self.pos_of[v] = k;
                }
                // tmp = inverse permutation: old position -> new position
                for (k, &o) in perm.iter().enumerate() {
                    tmp[o] = k;
                }
                let wold = std::mem::take(&mut self.bcol_val);
                let mut wnew = wold;
                wnew.clear();
                wnew.extend(perm.iter().map(|&o| self.w[o]));
                std::mem::swap(&mut self.w, &mut wnew);
                self.bcol_val = wnew;
                for t in self.taboo_list.iter_mut() {
                    self.taboo[*t] = false;
                    *t = tmp[*t];
                }
                for &t in &self.taboo_list {
                    self.taboo[t] = true;
                }
                self.bcol_start = tmp;
                self.inf_ok = false;
                self.epoch += 1;
            }
        }
        self.bcol_idx = perm;
    }

    /// Recompute primal values and reduced costs from scratch with the
    /// current factors (which are stability-checked on every update); a
    /// cheaper alternative to refactoring before a terminal decision.
    fn refresh(&mut self) {
        if !self.cheap_terminal || self.factor.needs_refactor() {
            self.refactor();
            return;
        }
        self.compute_primal();
        self.compute_dual();
        self.fresh = true;
        self.recomputes += 1;
    }

    fn nearest_status(&self, k: usize) -> St {
        let (l, u, v) = (self.lb[k], self.ub[k], self.x[k]);
        match (l.is_finite(), u.is_finite()) {
            (false, false) => St::Free,
            (true, false) => St::AtLower,
            (false, true) => St::AtUpper,
            (true, true) if l == u => St::Fixed,
            (true, true) if (v - l).abs() <= (u - v).abs() => St::AtLower,
            (true, true) => St::AtUpper,
        }
    }

    #[inline]
    fn nonbasic_value(&self, k: usize) -> f64 {
        match self.stat[k] {
            St::AtLower | St::Fixed => self.lb[k],
            St::AtUpper => self.ub[k],
            St::Free => 0.0,
            St::Basic => self.x[k],
        }
    }

    fn compute_primal(&mut self) {
        self.inf_ok = false;
        let mut rhs = std::mem::replace(&mut self.aux, WorkVec::new(0));
        rhs.clear();
        for k in 0..self.nt {
            if self.stat[k] == St::Basic {
                continue;
            }
            let v = self.nonbasic_value(k);
            self.x[k] = v;
            if v != 0.0 {
                self.for_col(k, |i, a| rhs.add(i, -a * v));
            }
        }
        self.factor.ftran(&mut rhs, false);
        for p in 0..self.m {
            self.x[self.head[p]] = rhs.val[p];
        }
        // Lazy compensated iterative refinement (Ogita-Rump-Oishi TwoSum/TwoProd):
        // only on numerically stressed bases (mismatch, singularity, or tiny pivot),
        // compute exact residual r = [I -A] x in double-double precision and commit
        // one refinement step only if it strictly reduces the relative residual.
        if self.diag.mismatch > 0 || self.diag.singular > 0 || self.diag.tiny_pivot > 0 {
            let m = self.m;
            let mut sum = vec![0.0f64; m];
            let mut err = vec![0.0f64; m];
            let mut mag = vec![0.0f64; m];
            let add_comp = |s: &mut f64, e: &mut f64, x: f64| {
                let t = *s + x;
                let z = t - *s;
                *e += (*s - (t - z)) + (x - z);
                *s = t;
            };
            for i in 0..m {
                let xi = self.x[i];
                sum[i] = xi;
                mag[i] = xi.abs();
            }
            for j in 0..self.data.n {
                let xj = self.x[m + j];
                if xj == 0.0 {
                    continue;
                }
                for p in self.data.col_start[j]..self.data.col_start[j + 1] {
                    let i = self.data.row_idx[p];
                    let a = -self.data.vals[p];
                    let prod = a * xj;
                    let pe = a.mul_add(xj, -prod);
                    add_comp(&mut sum[i], &mut err[i], prod);
                    err[i] += pe;
                    mag[i] += prod.abs();
                }
            }
            let mut max_rel = 0.0f64;
            for i in 0..m {
                let rel = (sum[i] + err[i]).abs() / (1.0 + mag[i]);
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            if max_rel > 1e-10 {
                rhs.clear();
                for i in 0..m {
                    let r = sum[i] + err[i];
                    if r != 0.0 {
                        rhs.add(i, -r);
                    }
                }
                self.factor.ftran(&mut rhs, false);
                let mut ok = true;
                for p in 0..m {
                    if !rhs.val[p].is_finite() {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    // Verify residual actually decreases before committing dx.
                    let mut x_old = vec![0.0f64; m];
                    for p in 0..m {
                        let k = self.head[p];
                        x_old[p] = self.x[k];
                        self.x[k] += rhs.val[p];
                    }
                    sum.fill(0.0);
                    err.fill(0.0);
                    mag.fill(0.0);
                    for i in 0..m {
                        let xi = self.x[i];
                        sum[i] = xi;
                        mag[i] = xi.abs();
                    }
                    for j in 0..self.data.n {
                        let xj = self.x[m + j];
                        if xj == 0.0 {
                            continue;
                        }
                        for p in self.data.col_start[j]..self.data.col_start[j + 1] {
                            let i = self.data.row_idx[p];
                            let a = -self.data.vals[p];
                            let prod = a * xj;
                            let pe = a.mul_add(xj, -prod);
                            add_comp(&mut sum[i], &mut err[i], prod);
                            err[i] += pe;
                            mag[i] += prod.abs();
                        }
                    }
                    let mut new_rel = 0.0f64;
                    for i in 0..m {
                        let rel = (sum[i] + err[i]).abs() / (1.0 + mag[i]);
                        if rel > new_rel {
                            new_rel = rel;
                        }
                    }
                    if !(new_rel < max_rel) {
                        for p in 0..m {
                            self.x[self.head[p]] = x_old[p];
                        }
                    }
                }
            }
        }
        self.aux = rhs;
    }

    fn compute_dual(&mut self) {
        let mut y = std::mem::replace(&mut self.aux, WorkVec::new(0));
        y.clear();
        for p in 0..self.m {
            let c = self.cost[self.head[p]];
            if c != 0.0 {
                y.add(p, c);
            }
        }
        self.factor.btran(&mut y);
        for k in 0..self.nt {
            self.d[k] = if self.stat[k] == St::Basic { 0.0 } else { self.cost[k] - self.dot_col(&y.val, k) };
        }
        self.aux = y;
    }

    /// Compute the pivot row `alpha_r = rho^T N` for non-basic variables into
    /// `row`.
    fn price(&mut self) {
        if self.prof_on {
            self.diag.rho_nnz += if self.rho.sparse { self.rho.idx.len() as u64 } else { self.m as u64 };
        }
        if !self.part.is_valid() {
            self.part.build(&self.data, &self.stat);
        }
        if self.part.price_into(&self.data, &self.stat, &self.rho, &mut self.row) {
            self.diag.price_row += 1;
        } else {
            self.diag.price_col += 1;
        }
    }

    /// Create the helper thread on first use; false if that failed.
    fn helper_ready(&mut self) -> bool {
        if self.helper.is_none() {
            let n = thread_budget(&self.params);
            let want = if self.pami_k > 1 { self.pami_k - 1 } else { 1 }.min(n.saturating_sub(1)).max(1);
            self.helper = helper::Pool::new(want);
            if self.helper.is_none() {
                self.par = false;
            }
        }
        self.helper.is_some()
    }

    #[inline]
    fn tick(&mut self, slot: usize) {
        if self.prof_on {
            let now = Instant::now();
            self.diag.time[slot] += (now - self.last_tick).as_secs_f64();
            self.last_tick = now;
        }
    }

    fn check_limits(&self) -> Result<(), Stop> {
        if self.iterations >= self.iter_cap {
            return Err(Stop::IterationLimit);
        }
        let c = self.limit_checks.get().wrapping_add(1);
        self.limit_checks.set(c);
        if c.is_multiple_of(32) {
            if let Some(dl) = self.params.deadline
                && Instant::now() >= dl
            {
                return Err(Stop::TimeLimit);
            }
            if self.params.interrupted() {
                return Err(Stop::TimeLimit);
            }
        }
        Ok(())
    }

    fn objective(&self) -> f64 {
        crate::simd::dot(&self.cost[..self.nt], &self.x[..self.nt])
    }

    fn primal_infeasible(&self, k: usize) -> f64 {
        infeasibility(self.x[k], self.lb[k], self.ub[k], self.params.tol_bnd)
    }

    /// Rebuild the primal infeasibility list from scratch.
    fn inf_rebuild(&mut self) {
        for &p in &self.inf_list {
            self.in_inf[p] = false;
        }
        self.inf_list.clear();
        for pos in 0..self.m {
            let v = self.primal_infeasible(self.head[pos]);
            self.inf_sq[pos] = v * v;
            if v != 0.0 {
                self.in_inf[pos] = true;
                self.inf_list.push(pos);
            }
        }
        self.inf_ok = true;
    }

    /// Refresh the infeasibility of basis position `pos` after its value,
    /// bounds or variable changed.
    #[inline]
    fn inf_touch(&mut self, pos: usize) {
        let v = self.primal_infeasible(self.head[pos]);
        self.inf_sq[pos] = v * v;
        if v != 0.0 && !self.in_inf[pos] {
            self.in_inf[pos] = true;
            self.inf_list.push(pos);
        }
    }

    /// CHUZR (dual steepest edge) over the infeasibility list; drops
    /// positions that became feasible.
    fn chuzr_list(&mut self) -> usize {
        if !self.inf_ok {
            self.inf_rebuild();
        }
        let mut best = 0.0;
        let mut p = NONE;
        let mut t = 0;
        while t < self.inf_list.len() {
            let pos = self.inf_list[t];
            let s = self.inf_sq[pos];
            if s == 0.0 {
                self.in_inf[pos] = false;
                self.inf_list.swap_remove(t);
                continue;
            }
            t += 1;
            if self.taboo[pos] {
                continue;
            }
            let score = s / self.w[pos];
            // ties: lowest position (the order of a full scan)
            if score > best || (score == best && pos < p) {
                best = score;
                p = pos;
            }
        }
        p
    }

    fn dual_infeasible(&self, k: usize) -> bool {
        let t = self.dtol[k];
        let dk = self.d[k];
        match self.stat[k] {
            St::AtLower => dk < -t,
            St::AtUpper => dk > t,
            St::Free => dk.abs() > t,
            St::Basic | St::Fixed => false,
        }
    }

    /// Flip boxed variables to the bound that makes them dual feasible.
    /// Returns false if a non-boxed variable is dual infeasible.
    fn flip_to_dual_feasible(&mut self) -> bool {
        let mut ok = true;
        let mut flipped = false;
        for k in 0..self.nt {
            if !self.dual_infeasible(k) {
                continue;
            }
            let boxed = self.lb[k].is_finite() && self.ub[k].is_finite();
            if !boxed {
                ok = false;
                continue;
            }
            self.stat[k] = if self.d[k] < 0.0 { St::AtUpper } else { St::AtLower };
            flipped = true;
        }
        if flipped {
            self.compute_primal();
        }
        ok
    }

    // ----- pivoting ------------------------------------------------------------------

    /// Common basis change: variable `q` enters at position `p`; the leaving
    /// variable goes to the given bound.
    fn set_taboo(&mut self, p: usize) {
        if !self.taboo[p] {
            self.taboo[p] = true;
            self.taboo_list.push(p);
        }
    }

    fn basis_change(&mut self, p: usize, q: usize, leave_upper: bool) {
        for &t in &self.taboo_list {
            self.taboo[t] = false;
        }
        self.taboo_list.clear();
        for &t in &self.ptaboo_list {
            self.ptaboo[t] = false;
        }
        self.ptaboo_list.clear();
        let leaving = self.head[p];
        self.x[leaving] = if leave_upper { self.ub[leaving] } else { self.lb[leaving] };
        self.stat[leaving] = if self.lb[leaving] == self.ub[leaving] {
            St::Fixed
        } else if leave_upper {
            St::AtUpper
        } else {
            St::AtLower
        };
        self.pos_of[leaving] = NONE;
        self.head[p] = q;
        self.stat[q] = St::Basic;
        self.pos_of[q] = p;
        self.d[q] = 0.0;
        if self.part.is_valid() {
            let m = self.m;
            if leaving >= m {
                self.part.set_basic(&self.data, leaving - m, false);
            }
            if q >= m {
                self.part.set_basic(&self.data, q - m, true);
            }
        }
        self.iterations += 1;
        self.fresh = false;
        let ok = if self.use_spike {
            self.use_spike = false;
            let alpha_p = self.col.val[p];
            self.factor.update_spike(p, &self.spike, alpha_p)
        } else {
            self.factor.update(p)
        };
        if !ok {
            self.diag.update_fail += 1;
            if self.diag.update_fail.is_multiple_of(4) && self.factor.tighten() {
                self.diag.threshold_raised += 1;
            }
        }
        if ok && self.factor.needs_refactor() {
            self.diag.refactor_needs += 1;
        }
        if !ok || self.factor.needs_refactor() {
            self.refactor();
        }
    }
}
