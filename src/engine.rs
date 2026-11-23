//! High-performance revised simplex engine.
//!
//! Same internal form as [`crate::simplex`]: variables `0..m` are the row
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

use crate::lpdata::LpData;
use crate::simplex::{LpParams, LpResult, LpStatus, nonbasic_status};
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
mod helper {
    use std::cell::UnsafeCell;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    const IDLE: u32 = 0;
    const READY: u32 = 1;
    const DONE: u32 = 2;
    const QUIT: u32 = 3;

    type Job = *mut (dyn FnMut() + Send + 'static);

    struct Shared {
        state: AtomicU32,
        panicked: AtomicBool,
        job: UnsafeCell<Option<Job>>,
    }
    // The job slot is written only by the owner while the worker is idle and
    // read only by the worker after it observed READY (release/acquire).
    unsafe impl Sync for Shared {}
    unsafe impl Send for Shared {}

    struct Worker {
        shared: Arc<Shared>,
        handle: Option<JoinHandle<()>>,
    }

    pub(crate) struct Pool {
        workers: Vec<Worker>,
    }

    impl Pool {
        /// Up to `n` helper threads (fewer if spawning fails); None if none.
        pub(crate) fn new(n: usize) -> Option<Pool> {
            let mut workers = Vec::new();
            for i in 0..n {
                let shared = Arc::new(Shared {
                    state: AtomicU32::new(IDLE),
                    panicked: AtomicBool::new(false),
                    job: UnsafeCell::new(None),
                });
                let sh = shared.clone();
                match std::thread::Builder::new().name(format!("feasible-helper-{i}")).spawn(move || worker(&sh)) {
                    Ok(h) => workers.push(Worker { shared, handle: Some(h) }),
                    Err(_) => break,
                }
            }
            (!workers.is_empty()).then_some(Pool { workers })
        }

        pub(crate) fn size(&self) -> usize {
            self.workers.len()
        }

        /// Run `jobs[i]` on helper `i` (at most `size()` jobs) and `main` on
        /// this thread; returns once all are finished.
        pub(crate) fn join<R>(&self, jobs: &mut [&mut (dyn FnMut() + Send)], main: impl FnOnce() -> R) -> R {
            assert!(jobs.len() <= self.workers.len());
            struct Wait<'s>(&'s [Worker], usize);
            impl Drop for Wait<'_> {
                fn drop(&mut self) {
                    for w in &self.0[..self.1] {
                        let sh = &*w.shared;
                        let mut spins = 0u32;
                        while sh.state.load(Ordering::Acquire) != DONE {
                            spins += 1;
                            if spins < 1 << 16 {
                                std::hint::spin_loop();
                            } else {
                                std::thread::yield_now();
                            }
                        }
                        unsafe { *sh.job.get() = None };
                        sh.state.store(IDLE, Ordering::Relaxed);
                    }
                }
            }
            let mut wait = Wait(&self.workers, 0);
            for (w, job) in self.workers.iter().zip(jobs.iter_mut()) {
                let sh = &*w.shared;
                debug_assert_eq!(sh.state.load(Ordering::Relaxed), IDLE);
                // SAFETY: the lifetime is erased only for the duration of
                // this call: `Wait` blocks (also during unwinding) until the
                // worker has finished with the job.
                let ptr: Job = unsafe { std::mem::transmute::<*mut (dyn FnMut() + Send + '_), Job>(&mut **job) };
                unsafe { *sh.job.get() = Some(ptr) };
                sh.state.store(READY, Ordering::Release);
                if let Some(h) = &w.handle {
                    h.thread().unpark();
                }
                wait.1 += 1;
            }
            let r = main();
            drop(wait);
            for w in &self.workers {
                if w.shared.panicked.load(Ordering::Relaxed) {
                    panic!("helper thread job panicked");
                }
            }
            r
        }
    }

    fn worker(sh: &Shared) {
        loop {
            let t0 = Instant::now();
            let mut n = 0u32;
            loop {
                match sh.state.load(Ordering::Acquire) {
                    READY => break,
                    QUIT => return,
                    _ => {}
                }
                n += 1;
                if n.is_multiple_of(64) && t0.elapsed() > Duration::from_micros(super::HELPER_SPIN_US) {
                    std::thread::park_timeout(Duration::from_millis(20));
                } else {
                    std::hint::spin_loop();
                }
            }
            let job = unsafe { (*sh.job.get()).unwrap() };
            let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*job)() })).is_ok();
            if !ok {
                sh.panicked.store(true, Ordering::Relaxed);
            }
            sh.state.store(DONE, Ordering::Release);
        }
    }

    impl Drop for Pool {
        fn drop(&mut self) {
            for w in &mut self.workers {
                w.shared.state.store(QUIT, Ordering::Release);
                if let Some(h) = w.handle.take() {
                    h.thread().unpark();
                    let _ = h.join();
                }
            }
        }
    }
}

/// A candidate leaving row of a major iteration (PAMI): basis position,
/// row of the basis inverse and pivot row, kept up to date over the minor
/// iterations.
struct Cand {
    p: usize,
    rho: WorkVec,
    row: WorkVec,
}

/// Work vector: dense values plus a non-zero index list.
pub(crate) type WorkVec = crate::lu::SparseVec;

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
}

/// Pivot row `rho^T N` over the non-basic variables into `out` (dimension
/// m + n), row-wise when `rho` is sparse enough, else column-wise. Returns
/// true for the row-wise variant.
fn price_into(data: &LpData, part: &RowPart, stat: &[St], rho: &WorkVec, out: &mut WorkVec) -> bool {
    out.clear();
    let m = data.m;
    let nt = stat.len();
    debug_assert!(part.ok);
    // row-wise cost: non-basic entries of the rows in rho's pattern;
    // column-wise cost: all entries plus all columns
    let row_cost: usize = if rho.sparse { rho.idx.iter().map(|&i| part.nb[i] as usize + 1).sum() } else { usize::MAX };
    if row_cost < (data.row_idx.len() + nt) / 2 {
        for &i in &rho.idx {
            let r = rho.val[i];
            if r == 0.0 {
                continue;
            }
            if stat[i] != St::Basic {
                out.add(i, r);
            }
            let s = part.start[i];
            let e = s + part.nb[i] as usize;
            for (&c, &a) in part.col[s..e].iter().zip(&part.val[s..e]) {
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

impl Factor for crate::lu::LuFactor {
    fn factorize(
        &mut self,
        m: usize,
        col_start: &[usize],
        row_idx: &[usize],
        vals: &[f64],
    ) -> Result<(), (Vec<usize>, Vec<usize>)> {
        crate::lu::LuFactor::factorize(self, m, col_start, row_idx, vals).map_err(|e| (e.bad_positions, e.free_rows))
    }

    #[inline]
    fn ftran(&mut self, v: &mut WorkVec, for_update: bool) {
        if for_update { self.ftran_for_update(v) } else { crate::lu::LuFactor::ftran(self, v) }
    }

    #[inline]
    fn btran(&mut self, v: &mut WorkVec) {
        crate::lu::LuFactor::btran(self, v)
    }

    fn update(&mut self, p: usize) -> bool {
        crate::lu::LuFactor::update(self, p).is_ok()
    }

    fn needs_refactor(&self) -> bool {
        crate::lu::LuFactor::needs_refactor(self)
    }

    fn fill(&self) -> (usize, usize, usize) {
        crate::lu::LuFactor::fill(self)
    }

    type Ws = crate::lu::SolveWs;

    fn ftran_ws(&self, v: &mut WorkVec, ws: &mut Self::Ws, spike: Option<&mut WorkVec>) {
        crate::lu::LuFactor::ftran_ws(self, v, ws, spike)
    }

    fn btran_ws(&self, v: &mut WorkVec, ws: &mut Self::Ws) {
        crate::lu::LuFactor::btran_ws(self, v, ws)
    }

    fn update_spike(&mut self, p: usize, spike: &WorkVec, alpha_p: f64) -> bool {
        crate::lu::LuFactor::update_with_spike(self, p, spike, alpha_p).is_ok()
    }

    fn relabel_cols(&mut self, perm: &mut Vec<usize>) -> bool {
        crate::lu::LuFactor::relabel_cols(self, perm);
        true
    }

    fn ftran_partial(&mut self, v: &mut WorkVec, targets: &[usize]) -> Option<usize> {
        crate::lu::LuFactor::ftran_partial(self, v, targets)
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
    pub cheap_terminal: bool,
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
    pub farkas: Option<Vec<f64>>,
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
                    self.part.ok = false;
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
        self.part.ok = false;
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
        if !self.part.ok {
            self.part.build(&self.data, &self.stat);
        }
        if price_into(&self.data, &self.part, &self.stat, &self.rho, &mut self.row) {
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
        if self.part.ok {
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

    // ----- dual simplex --------------------------------------------------------------

    fn dual_loop(&mut self, cutoff: f64) -> Result<End, Stop> {
        let tol_piv = self.params.tol_piv;
        let mut best_obj = f64::NEG_INFINITY;
        let mut last_progress = self.iterations;
        // last real objective progress (not reset by perturbations)
        let mut last_gain = self.iterations;
        let mut seen_refactors = u64::MAX;
        let obj_every: u64 = if self.nt > 100_000 { 32 } else { 8 };
        self.drop_cands();
        self.inf_ok = false;
        self.pami_k = 0;
        if self.par && self.m >= PAMI_MIN_ROWS {
            self.pami_k = PAMI_CANDIDATES.min(thread_budget(&self.params));
        }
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
                let cutoff_tol = 1e-9 * (1.0 + cutoff.abs());
                if cutoff.is_finite() && !self.perturbed && obj > cutoff + cutoff_tol {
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
            let p;
            let mut have_row = false;
            if self.pami_k > 1 && self.helper_ready() {
                p = self.pami_chuzr();
                have_row = p != NONE;
            } else {
                p = self.chuzr_list();
            }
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

            // BTRAN (already done for a PAMI candidate)
            if !have_row {
                self.rho.clear();
                self.rho.add(p, 1.0);
                self.factor.btran(&mut self.rho);
            }
            // exact DSE weight of the leaving row
            let mut wp = 0.0;
            self.rho.for_each(|_, v| wp += v * v);
            self.w[p] = wp.max(1e-12);

            self.tick(2);
            // PRICE and CHUZC; for large problems the DSE FTRAN
            // (tau = B^{-1} rho) runs concurrently on the helper thread
            // (Hall & Huangfu's SIP idea).
            let sigma = if to_upper { 1.0 } else { -1.0 };
            let mut tau_done = false;
            let (q, small_cands) = if have_row {
                self.tick(3);
                self.chuzc(delta, sigma)
            } else if self.par && self.tau_time > PAR_MIN_TAU_SECS && self.helper_ready() {
                self.tau.clear();
                {
                    let (tau, rho) = (&mut self.tau, &self.rho);
                    rho.for_each(|i, v| tau.add(i, v));
                }
                let mut fac = std::mem::take(&mut self.factor);
                let mut tau = std::mem::take(&mut self.tau);
                let helper = self.helper.take().unwrap();
                let mut dt = 0.0;
                let r = helper.join(
                    &mut [&mut || {
                        let t0 = Instant::now();
                        fac.ftran(&mut tau, false);
                        dt = t0.elapsed().as_secs_f64();
                    }],
                    || {
                        self.price();
                        self.tick(3);
                        self.chuzc(delta, sigma)
                    },
                );
                self.helper = Some(helper);
                self.factor = fac;
                self.tau = tau;
                self.tau_time = 0.9 * self.tau_time + 0.1 * dt;
                tau_done = true;
                r
            } else {
                self.price();
                self.tick(3);
                self.chuzc(delta, sigma)
            };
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
            let mut aux_done = false;
            if have_row && !tau_done {
                self.ftran_concurrent();
                tau_done = true;
                aux_done = true;
            } else {
                self.factor.ftran(&mut self.col, true);
            }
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
                self.use_spike = false;
                if !self.fresh {
                    self.refactor();
                    continue;
                }
                if alpha_c.abs() < tol_piv {
                    // cannot pivot on this element; skip this row for now
                    self.diag.tiny_pivot += 1;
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
            if !tau_done {
                let t0 = self.par.then(Instant::now);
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
                if let Some(t0) = t0 {
                    self.tau_time = 0.9 * self.tau_time + 0.1 * t0.elapsed().as_secs_f64();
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
                if !aux_done {
                    self.factor.ftran(&mut self.aux, false);
                }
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

            // primal update
            let bound = if to_upper { self.ub[leaving] } else { self.lb[leaving] };
            let dq = (self.x[leaving] - bound) / alpha_c;
            // DSE weight update (Forrest & Goldfarb 1992) fused with it
            let wp = self.w[p];
            if self.col.sparse {
                // update x_B on the column's pattern, and its infeasibilities
                let tol = self.params.tol_bnd;
                // (for a dense column, rebuilding the list in the next
                // CHUZR is cheaper than tracking it entry by entry)
                let track = self.inf_ok && self.col.idx.len() * INF_TRACK_DENSITY < self.m;
                if !track {
                    self.inf_ok = false;
                }
                let (col, x, head, lb, ub) = (&self.col, &mut self.x, &self.head, &self.lb, &self.ub);
                let (inf_sq, in_inf, inf_list) = (&mut self.inf_sq, &mut self.in_inf, &mut self.inf_list);
                let (tau, w) = (&self.tau.val, &mut self.w);
                for &i in &col.idx {
                    let v = col.val[i];
                    let k = head[i];
                    let xn = x[k] - v * dq;
                    x[k] = xn;
                    if i == p {
                        continue;
                    }
                    let ratio = v / alpha_c;
                    w[i] = (w[i] - 2.0 * ratio * tau[i] + ratio * ratio * wp).max(1e-4);
                    if track {
                        let f = infeasibility(xn, lb[k], ub[k], tol);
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
            if !self.cands.is_empty() {
                self.pami_update(q, leaving, alpha_r);
            }
        }
    }

    // ----- PAMI: suboptimization over several candidate rows ------------------------

    fn drop_cands(&mut self) {
        self.cand_free.append(&mut self.cands);
    }

    /// CHUZR over the current candidates; when none is left (or still
    /// attractive), start a major iteration: pick the best `pami_k` rows,
    /// BTRAN and PRICE them in parallel. The chosen candidate's rho and row
    /// are moved into `rho` / `row`. Returns NONE if no row is infeasible.
    fn pami_chuzr(&mut self) -> usize {
        if self.cand_epoch != self.epoch {
            self.drop_cands();
        }
        let mut fresh_major = false;
        loop {
            if (self.cands.is_empty() || fresh_major) && !self.pami_major() {
                return NONE;
            }
            let mut best = 0.0;
            let mut bi = NONE;
            for (i, c) in self.cands.iter().enumerate() {
                if self.taboo[c.p] {
                    continue;
                }
                let inf = self.primal_infeasible(self.head[c.p]);
                if inf != 0.0 {
                    let score = inf * inf / self.w[c.p];
                    if score > best {
                        best = score;
                        bi = i;
                    }
                }
            }
            if bi == NONE || (!fresh_major && best < PAMI_MINOR_MERIT * self.major_best) {
                // new major iteration; still-wanted candidates are reused
                if fresh_major {
                    self.drop_cands();
                    return NONE;
                }
                fresh_major = true;
                continue;
            }
            let mut c = self.cands.swap_remove(bi);
            std::mem::swap(&mut c.rho, &mut self.rho);
            std::mem::swap(&mut c.row, &mut self.row);
            let p = c.p;
            self.cand_free.push(c);
            return p;
        }
    }

    /// Choose up to `pami_k` rows by the DSE merit and compute their rows of
    /// the basis inverse and pivot rows in parallel.
    fn pami_major(&mut self) -> bool {
        if !self.part.ok {
            self.part.build(&self.data, &self.stat);
        }
        if !self.inf_ok {
            self.inf_rebuild();
        }
        let k = self.pami_k;
        let mut top: Vec<(f64, usize)> = Vec::with_capacity(k + 1);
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
            if top.len() < k || score > top[top.len() - 1].0 {
                let at = top.partition_point(|e| e.0 >= score);
                top.insert(at, (score, pos));
                top.truncate(k);
            }
        }
        if top.is_empty() {
            return false;
        }
        // keep only reasonably attractive candidates; reuse the rows of
        // current candidates that are chosen again
        self.major_best = top[0].0;
        let mut old = std::mem::take(&mut self.cands);
        let mut newc = std::mem::take(&mut self.cand_new);
        for &(_, pos) in &top {
            if let Some(i) = old.iter().position(|c| c.p == pos) {
                self.cands.push(old.swap_remove(i));
                continue;
            }
            let mut c =
                self.cand_free.pop().unwrap_or_else(|| Cand { p: 0, rho: WorkVec::new(self.m), row: WorkVec::new(self.nt) });
            if c.rho.dim() != self.m {
                c.rho.resize(self.m);
            }
            if c.row.dim() != self.nt {
                c.row.resize(self.nt);
            }
            c.p = pos;
            c.rho.clear();
            c.rho.add(pos, 1.0);
            newc.push(c);
        }
        self.cand_free.append(&mut old);
        let nthreads = (self.helper.as_ref().map_or(0, |h| h.size()) + 1).min(newc.len());
        while self.wss.len() < nthreads.max(1) {
            self.wss.push(F::Ws::default());
        }
        if nthreads <= 1 {
            for c in newc.iter_mut() {
                self.factor.btran_ws(&mut c.rho, &mut self.wss[0]);
                price_into(&self.data, &self.part, &self.stat, &c.rho, &mut c.row);
            }
        } else {
            let fac = &self.factor;
            let data = &*self.data;
            let stat = &self.stat[..];
            let part = &self.part;
            let pool = self.helper.as_ref().unwrap();
            let nc = newc.len();
            let per = nc.div_ceil(nthreads);
            let mut jobs: Vec<_> = newc
                .chunks_mut(per)
                .zip(self.wss.iter_mut())
                .map(|(cs, ws)| {
                    move || {
                        for c in cs.iter_mut() {
                            fac.btran_ws(&mut c.rho, ws);
                            price_into(data, part, stat, &c.rho, &mut c.row);
                        }
                    }
                })
                .collect();
            let (first, rest) = jobs.split_first_mut().unwrap();
            let mut refs: Vec<&mut (dyn FnMut() + Send)> = rest.iter_mut().map(|j| j as &mut (dyn FnMut() + Send)).collect();
            pool.join(&mut refs, first);
        }
        self.factor.fold_ws_work(&mut self.wss);
        self.diag.new_cands += newc.len() as u64;
        self.cands.append(&mut newc);
        self.cand_new = newc;
        self.cand_epoch = self.epoch;
        self.diag.majors += 1;
        true
    }

    /// After the minor iteration with pivot row `row`/`rho` (entering `q`,
    /// leaving `leaving`, pivot `alpha_r`), update the remaining candidates'
    /// rows: row_c -= (row_c[q] / alpha_r) * row (Gauss-Jordan step).
    fn pami_update(&mut self, q: usize, leaving: usize, alpha_r: f64) {
        if self.cand_epoch != self.epoch {
            self.drop_cands();
            return;
        }
        let (row, rho) = (&self.row, &self.rho);
        let upd = |c: &mut Cand| {
            let ratio = c.row.val[q] / alpha_r;
            if ratio != 0.0 {
                for &k in &row.idx {
                    let v = row.val[k];
                    if v != 0.0 {
                        c.row.add(k, -ratio * v);
                    }
                }
                c.row.add(leaving, -ratio);
                rho.for_each(|i, v| c.rho.add(i, -ratio * v));
            }
            c.row.remove(q);
        };
        let nthreads = self.helper.as_ref().map_or(0, |h| h.size()) + 1;
        let nc = self.cands.len();
        if nc > 1 && nthreads > 1 && row.idx.len() > PAMI_PAR_UPDATE_NNZ {
            let per = nc.div_ceil(nthreads);
            let pool = self.helper.as_ref().unwrap();
            let upd = &upd;
            let mut jobs: Vec<_> = self.cands.chunks_mut(per).map(|cs| move || cs.iter_mut().for_each(upd)).collect();
            let (first, rest) = jobs.split_first_mut().unwrap();
            let mut refs: Vec<&mut (dyn FnMut() + Send)> = rest.iter_mut().map(|j| j as &mut (dyn FnMut() + Send)).collect();
            pool.join(&mut refs, first);
        } else {
            self.cands.iter_mut().for_each(upd);
        }
    }

    /// Solve the entering column (keeping the spike), tau = B^{-1} rho and
    /// nothing else concurrently.
    fn ftran_concurrent(&mut self) {
        let nthreads = self.helper.as_ref().map_or(0, |h| h.size()) + 1;
        while self.wss.len() < nthreads.max(3) {
            self.wss.push(F::Ws::default());
        }
        self.tau.clear();
        {
            let (tau, rho) = (&mut self.tau, &self.rho);
            rho.for_each(|i, v| tau.add(i, v));
        }
        let fac = &self.factor;
        let (ws0, ws1) = self.wss.split_at_mut(1);
        let ws0 = &mut ws0[0];
        let tau = &mut self.tau;
        let col = &mut self.col;
        let spike = &mut self.spike;
        let pool = self.helper.as_ref().unwrap();
        let aux = &mut self.aux;
        if aux.idx.is_empty() {
            pool.join(&mut [&mut || fac.ftran_ws(tau, &mut ws1[0], None)], || fac.ftran_ws(col, ws0, Some(spike)));
        } else if pool.size() >= 2 {
            let (ws1, ws2) = ws1.split_at_mut(1);
            let (ws1, ws2) = (&mut ws1[0], &mut ws2[0]);
            pool.join(&mut [&mut || fac.ftran_ws(tau, ws1, None), &mut || fac.ftran_ws(aux, ws2, None)], || {
                fac.ftran_ws(col, ws0, Some(spike))
            });
        } else {
            pool.join(&mut [&mut || fac.ftran_ws(tau, &mut ws1[0], None)], || {
                fac.ftran_ws(col, ws0, Some(spike));
                fac.ftran_ws(aux, ws0, None);
            });
        }
        self.factor.fold_ws_work(&mut self.wss);
        self.use_spike = true;
    }

    /// CHUZC: bound-flipping ratio test with Harris tolerances on the pivot
    /// row in `row_val`/`row_idx`. Fills `flips`; returns the entering
    /// variable (or NONE) and whether only tiny pivots blocked the step.
    fn chuzc(&mut self, delta: f64, sigma: f64) -> (usize, usize) {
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
        let mut prune = true;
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
                    ((dk / beta).max(0.0), ((dk + tol_dj.copysign(beta)) / beta).max(0.0))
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
            if slope - reduction > self.params.tol_bnd && reduction.is_finite() {
                slope -= reduction;
                for t in i..j {
                    self.flips.push(bf[t].2);
                }
                i = j;
                continue;
            }
            if best_k == NONE {
                // the step is blocked only by unacceptably small pivots
                small_cands += 1;
            }
            q = best_k;
            break;
        }
        self.bfrt = bf;
        (q, small_cands)
    }

    // ----- primal simplex (phase 2) -------------------------------------------------

    fn primal_loop(&mut self) -> Result<End, Stop> {
        let tol_piv = self.params.tol_piv;
        let tol_bnd = self.params.tol_bnd;
        let mut stalled = 0usize;
        let mut recoveries = 0usize;
        loop {
            self.check_limits()?;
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
                                self.cost.copy_from_slice(&self.data.c);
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
                let (col, head, x, lb, ub) = (&self.col, &self.head, &self.x, &self.lb, &self.ub);
                let tol = if bland { 0.0 } else { tol_bnd };
                col.for_each(|i, a| {
                    if a.abs() <= tol_piv {
                        return;
                    }
                    let k = head[i];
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
            if range.is_finite() && (p == NONE || range <= step) {
                // bound flip of the entering variable
                let dx = dir * range;
                self.stat[q] = if dir > 0.0 { St::AtUpper } else { St::AtLower };
                self.x[q] += dx;
                let (col, x, head) = (&self.col, &mut self.x, &self.head);
                col.for_each(|i, v| x[head[i]] -= v * dx);
                if range > 1e-12 {
                    stalled = 0;
                } else {
                    stalled += 1;
                }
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
            if step > 1e-12 {
                stalled = 0;
            } else {
                stalled += 1;
            }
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
        if std::env::var_os("FEASIBLE_ENGINE_DEBUG").is_some() {
            eprintln!("engine: iterations={} {:?}", self.iterations, self.diag);
        }
        r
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
        let m = self.m;
        self.iter_start = self.iterations;
        self.farkas = None;
        self.iter_cap = self.iterations.saturating_add(iteration_limit);
        // reset per-solve state
        let had_cost_change = self.perturbed || (0..self.nt).any(|k| self.cost[k] != self.data.c[k]);
        let had_shifts = !self.shifts.is_empty();
        self.cost.copy_from_slice(&self.data.c);
        self.perturbed = false;
        self.perturb_scale = 1.0;
        self.dtol.copy_from_slice(&self.base_dtol);
        self.shifts.clear();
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
                self.part.ok = false;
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
        self.run_core(cutoff)
    }

    fn run_core(&mut self, cutoff: f64) -> Result<LpStatus, Stop> {
        // Dual phase 1: boxed variables are flipped. For the others, either
        // impose temporary artificial bounds (cheap when the optimum lies
        // within them; Bixby 2002, Koberstein 2005 4.2) or solve the
        // auxiliary problem of minimizing the dual infeasibilities.
        let mut art: Vec<(usize, f64, f64)> = Vec::new();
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
                self.cost.copy_from_slice(&self.data.c);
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
            self.cost.copy_from_slice(&self.data.c);
            self.compute_dual();
        }
        // Polish: tighten the dual tolerance so that tiny reduced costs on
        // wide-ranging variables do not leave a visible objective gap.
        if cutoff.is_infinite() {
            for t in self.dtol.iter_mut() {
                *t *= 0.01;
            }
        }
        {
            if (0..self.nt).any(|k| self.dual_infeasible(k)) {
                self.w.fill(1.0);
                match self.primal_loop()? {
                    End::Optimal => {}
                    End::Infeasible => return Ok(LpStatus::Infeasible),
                    End::Unbounded => return Ok(LpStatus::Unbounded),
                    End::Cutoff => unreachable!(),
                }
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
            self.cost.copy_from_slice(&self.data.c);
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
        self.cost.copy_from_slice(&self.data.c);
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
        let y = &self.rho.val;
        let g: Vec<f64> = (0..self.nt).map(|k| self.dot_col(y, k)).collect();
        let gmax = g.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        if gmax == 0.0 {
            return false;
        }
        let (mut lo, mut hi, mut mag) = (0.0f64, 0.0f64, 0.0f64);
        for k in 0..self.nt {
            let gk = g[k];
            if gk.abs() <= 1e-12 * gmax {
                continue;
            }
            let (l, u) = (self.lb[k], self.ub[k]);
            let (a, b) = if gk > 0.0 { (gk * l, gk * u) } else { (gk * u, gk * l) };
            lo += a;
            hi += b;
            for v in [l, u] {
                if v.is_finite() {
                    mag = mag.max((gk * v).abs());
                }
            }
        }
        let tol = self.params.tol_bnd * (1.0 + 1e-2 * mag);
        hi < -tol || lo > tol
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
        let small = 1e-9 * rmax;
        for k in 0..self.nt {
            if r[k].abs() <= small {
                r[k] = 0.0;
            } else if (r[k] > 0.0 && self.ub[k].is_finite()) || (r[k] < 0.0 && self.lb[k].is_finite()) {
                return false;
            }
        }
        // residual of [I -A] r
        let mut res = vec![0.0; self.m];
        for k in 0..self.nt {
            if r[k] != 0.0 {
                let rk = r[k];
                self.for_col(k, |i, a| res[i] += a * rk);
            }
        }
        let resmax = res.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        if resmax > 1e-9 * (1.0 + rmax) {
            return false;
        }
        let (mut cr, mut cmag) = (0.0, 0.0);
        for k in 0..self.nt {
            cr += self.data.c[k] * r[k];
            cmag += (self.data.c[k] * r[k]).abs();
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

    /// Row of the simplex tableau for basic variable `var`: returns its value
    /// and the coefficients `alpha_k` of the non-basic variables, where
    /// `x_var = -sum_k alpha_k x_k`.
    pub fn tableau_row(&mut self, var: usize) -> Option<(f64, Vec<(usize, f64)>)> {
        let p = self.pos_of[var];
        if p == NONE {
            return None;
        }
        self.rho.clear();
        self.rho.add(p, 1.0);
        self.factor.btran(&mut self.rho);
        self.price();
        let row = self.row.idx.iter().map(|&k| (k, self.row.val[k])).filter(|&(_, a)| a != 0.0).collect();
        Some((self.x[var], row))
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

    /// Initial DSE weights (by variable) for the next `resolve` with a new
    /// basis, e.g. after rebuilding the engine on a modified LP.
    pub fn seed_weights(&mut self, w: Vec<f64>) {
        self.seed_w = Some(w);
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
        let costs_differ = (0..self.nt).filter(|&k| self.cost[k] != self.data.c[k]).count();
        format!(
            "primal infeas {np} (max {mp:.2e}), dual infeas {nd} (max {md:.2e}), shifted costs {costs_differ}, bound shifts {}",
            self.shifts.len()
        )
    }

    pub fn iterations(&self) -> u64 {
        self.iterations
    }

    /// Whether the current basis is unperturbed and dual-feasible for the
    /// original objective `data.c` (so `c^T x` is a valid dual lower bound).
    pub fn is_dual_feasible(&self) -> bool {
        !self.perturbed && self.shifts.is_empty() && !(0..self.nt).any(|k| self.dual_infeasible(k))
    }

    /// Result of the last solve (iterations counted since its start).
    pub fn result(&self, status: LpStatus) -> LpResult {
        let mut x = self.x.clone();
        let mut d = self.d.clone();
        for v in x.iter_mut().chain(d.iter_mut()) {
            if v.abs() < 1e-12 {
                *v = 0.0;
            }
        }
        let obj = (0..self.nt).map(|k| self.data.c[k] * x[k]).sum();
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
        let obj = (0..self.nt).map(|k| self.data.c[k] * x[k]).sum();
        LpResult { status, obj, x, d, stat: self.stat, iterations: self.iterations }
    }
}
