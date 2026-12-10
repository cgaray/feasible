//! High-performance revised dual simplex engine.
//!
//! Internal form: variables `0..m` are the row (auxiliary) variables with
//! columns `+e_i`, variables `m..m+n` are the structural variables with
//! columns `-A_j`, and `[I -A] x = 0`.
//!
//! The main algorithm is the dual simplex method with
//! * dual steepest-edge pricing,
//! * a bound-flipping (long-step) ratio test with Harris tolerances,
//! * incremental updates of primal values, reduced costs and weights,
//! * row-wise PRICE that exploits a sparse pivot row,
//! * a dual phase 1 on an auxiliary boxed problem,
//! * cost perturbation against degeneracy, followed by a primal phase 2
//!   clean-up once the perturbation is removed, and
//! * a dual phase 1 by artificial bounds, with the auxiliary problem as
//!   fallback.
//!
//! The basis factorization is accessed through the [`Factor`] trait.

use crate::time::Instant;

use super::data::LpData;
use super::lu::{LuFactor, SparseVec};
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
/// The part of a variable's bound tolerance the dual simplex may use up by moving the
/// variable outside its bound on purpose (see `absorb_in_tolerances`). The rest is left
/// for what round-off adds.
const TOLERANCE_SHARE: f64 = 0.5;

mod simplex;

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

/// Certificate check for primal infeasibility with row multipliers `y`: every solution
/// satisfies `sum_k g_k x_k = 0` with `g = y^T [I -A]`, so the problem is infeasible if that
/// sum cannot be zero within the bounds `lb..ub` (of rows, then columns).
///
/// An entry of `g` that would need a bound the variable does not have defeats the proof,
/// unless it is no larger than `tol_ray` times the largest multiplier. That is for
/// multipliers which are dual feasible only to a tolerance (those of a phase 1, which
/// stops on reduced costs within the dual tolerance); 0 asks for an exact proof.
///
/// The margin a proof must have is by default relative to the largest term of the sum,
/// which keeps the noise of wide bounds from passing for one. With `slack`, a tolerance
/// for each variable's bounds, it is instead what the variables could make up between
/// them by each going that far outside its bounds: a proof that no point satisfies the
/// bounds even to within those tolerances, however small it is next to the terms.
pub(in crate::lp) fn farkas_proves_infeasible(
    data: &LpData,
    lb: &[f64],
    ub: &[f64],
    y: &[f64],
    tol_bnd: f64,
    tol_ray: f64,
    slack: Option<&[f64]>,
) -> bool {
    let (m, nt) = (data.m, data.m + data.n);
    let ymax = y.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    if ymax == 0.0 || !ymax.is_finite() {
        return false;
    }
    // Check both signs `s in {+1, -1}` to prove `sum_k (s * g_k) x_k <= hi < 0`.
    // Clamping tiny wrong-sign entries on infinite-bound rows produces an exact
    // modified multiplier `yc` for which `yc^T [I -A] x = 0` still holds.
    let mut yc = vec![0.0; m];
    for s in [1.0f64, -1.0f64] {
        let mut any_nz = false;
        for i in 0..m {
            let yi = s * y[i];
            let bad_inf = (yi > 0.0 && !ub[i].is_finite()) || (yi < 0.0 && !lb[i].is_finite());
            yc[i] = if bad_inf && yi.abs() <= 1e-12 * ymax { 0.0 } else { yi };
            any_nz |= yc[i] != 0.0;
        }
        if !any_nz {
            continue;
        }
        let (mut hi, mut mag, mut reach) = (0.0f64, 0.0f64, 0.0f64);
        let mut ok = true;
        for k in 0..nt {
            let (gk, col_mag) = if k < m {
                (yc[k], yc[k].abs())
            } else {
                let j = k - m;
                let (mut sum, mut cm) = (0.0f64, 0.0f64);
                for p in data.col_start[j]..data.col_start[j + 1] {
                    let term = -yc[data.row_idx[p]] * data.vals[p];
                    sum += term;
                    cm += term.abs();
                }
                (sum, cm)
            };
            // Only drop genuine multi-term dot-product cancellation noise, never
            // an uncancelled small matrix entry (where `|gk| == col_mag`).
            if gk == 0.0 || gk.abs() <= 1e-13 * col_mag {
                if lb[k].is_finite() && ub[k].is_finite() {
                    let err = 1e-13 * col_mag * lb[k].abs().max(ub[k].abs());
                    hi += err;
                    mag = mag.max(err);
                }
                continue;
            }
            if let Some(slack) = slack {
                reach += gk.abs() * slack[k];
            }
            let (l, u) = (lb[k], ub[k]);
            let b = if gk > 0.0 { gk * u } else { gk * l };
            if !b.is_finite() && b > 0.0 {
                if gk.abs() <= tol_ray * ymax {
                    continue;
                }
                ok = false;
                break;
            }
            let err = 1e-13 * col_mag * (if gk > 0.0 { u.abs() } else { l.abs() });
            hi += b + if err.is_finite() { err } else { 0.0 };
            for v in [l, u] {
                if v.is_finite() {
                    mag = mag.max((gk * v).abs());
                }
            }
        }
        let tol = if slack.is_some() { reach } else { tol_bnd * (1.0 + 1e-2 * mag) };
        if ok && hi < -tol {
            return true;
        }
    }
    false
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
/// first (Hall & McKinnon 2005; partitioned row matrix), so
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
    /// Whether the current factorization is numerically ill-conditioned.
    fn is_ill_conditioned(&self) -> bool {
        false
    }
    /// Make subsequent factorizations more stable (e.g. raise the pivot
    /// threshold). Returns false if already at the most stable setting.
    fn tighten(&mut self) -> bool;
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

    fn is_ill_conditioned(&self) -> bool {
        LuFactor::is_ill_conditioned(self)
    }

    fn fill(&self) -> (usize, usize, usize) {
        LuFactor::fill(self)
    }

    fn relabel_cols(&mut self, perm: &mut Vec<usize>) -> bool {
        LuFactor::relabel_cols(self, perm);
        true
    }

    fn ftran_partial(&mut self, v: &mut WorkVec, targets: &[usize]) -> Option<usize> {
        LuFactor::ftran_partial(self, v, targets)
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
    /// Ratio tests without a pivot whose bound flips were applied.
    pub pivotless_flips: u64,
    /// Violations taken up within the tolerances of non-basic variables.
    pub absorbed: u64,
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
    /// The objective: the costs the working `cost` is reset to and results are
    /// reported for. `data.c` unless replaced (`set_col_costs`).
    base_cost: Vec<f64>,
    /// Start a solve with the primal simplex when its basis is primal feasible and only
    /// dual infeasible, rather than with the dual simplex and artificial bounds (see
    /// `new_resolving`).
    primal_first: bool,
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
    /// Non-basic variables whose bound was moved outwards, within its tolerance, to
    /// take up a violation elsewhere; restored when the solve ends.
    tolerance_shifts: Vec<usize>,
    /// How much longer than the violation asks the next such move is made: raised
    /// while moves are lost to rounding.
    absorb_boost: f64,
    /// Magnitude multiplier and RNG state for cost perturbations.
    perturb_scale: f64,
    seed: u64,
    /// Dual tolerances before polishing.
    base_dtol: Vec<f64>,
    /// Primal bound tolerance of each variable in scaled space: never tighter than
    /// `params.tol_bnd`, and looser where scaling magnified the variable.
    ptol: Vec<f64>,
    /// Iteration count at which the current solve must stop.
    iter_cap: u64,
    /// Iteration count at the start of the current solve.
    iter_start: u64,
    /// Whether the factorization matches `head`.
    factored: bool,
    /// Number of from-scratch recomputations of x and d.
    recomputes: u64,
    /// Run double-double iterative refinement on the next recomputation
    /// (set on mismatch/singularity/tiny-pivot).
    need_refine: bool,
    /// Current basis factorization is ill-conditioned (`max/min |diag(U)| > 1e7`
    /// or `need_refine` triggered); enables iterative refinement in both
    /// `compute_primal()` and `compute_dual()`.
    ill_conditioned: bool,
    /// Temporary artificial bounds (dual phase 1) are in force.
    art_active: bool,
    /// Run dual-tolerance polishing even when `cutoff` is finite (`f64::MAX` post-crossover).
    force_polish: bool,
    /// Use a recomputation instead of a refactorization before terminal
    /// decisions (cheaper for short re-solves in branch-and-bound).
    cheap_terminal: bool,
    prof_on: bool,
    last_tick: Instant,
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
    /// Breakpoints the last CHUZC stepped past because their pivot elements were too
    /// small to use: (ratio, |pivot element|, variable).
    passed: Vec<(f64, f64, usize)>,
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

    /// An engine for a program that is solved again and again with other costs and
    /// column bounds (`set_col_costs`, `resolve`). After a change of the costs alone the
    /// last basis is still primal feasible, and such a solve starts with the primal
    /// simplex.
    pub fn new_resolving(data: impl Into<DataRef<'a>>, params: &LpParams, factor: F) -> Self {
        Self::new_primal_first(data, params, factor, None, None)
    }

    /// As [`Self::new`], for a start basis that is likely primal feasible and only dual
    /// infeasible, such as the optimum of this program under another objective: a solve
    /// from such a basis starts with the primal simplex, which walks on from it where the
    /// dual simplex would first have to make it dual feasible.
    pub(crate) fn new_primal_first(
        data: impl Into<DataRef<'a>>,
        params: &LpParams,
        factor: F,
        col_bounds: Option<(&[f64], &[f64])>,
        basis: Option<&[St]>,
    ) -> Self {
        let mut eng = Self::new(data, params, factor, col_bounds, basis);
        eng.primal_first = true;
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
        // The bound tolerance is the caller's, in the unscaled model. Where scaling magnified
        // a row or column, applying it to the scaled value would hold the variable to a
        // tighter tolerance than was asked for, one that can lie below the rounding noise of
        // the values it is computed from; there the tolerance is magnified with it. Elsewhere
        // it is left as it is, so no variable is held to a looser one than before.
        let ptol: Vec<f64> = data.magnification().into_iter().map(|mag| params.tol_bnd * mag).collect();
        let cost = data.c.clone();
        Engine {
            ptol,
            data,
            params: params.clone(),
            dtol: dtol.clone(),
            m,
            nt,
            orig_lb: lb.clone(),
            orig_ub: ub.clone(),
            lb,
            ub,
            base_cost: cost.clone(),
            primal_first: false,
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
            tolerance_shifts: Vec::new(),
            absorb_boost: 1.0,
            allow_shift: true,
            perturb_scale: 1.0,
            seed: params.seed,
            base_dtol: dtol.clone(),
            iter_cap: params.iteration_limit,
            iter_start: 0,
            factored: false,
            recomputes: 0,
            need_refine: false,
            ill_conditioned: false,
            cheap_terminal: false,
            art_active: false,
            force_polish: false,
            prof_on,
            last_tick: Instant::now(),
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
            passed: Vec::new(),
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

    /// Set the time by which the solves that follow must stop (`None` for no limit).
    pub(crate) fn set_deadline(&mut self, deadline: Option<Instant>) {
        self.params.deadline = deadline;
    }

    pub(crate) fn enable_force_polish(&mut self) {
        self.force_polish = true;
    }

    pub(crate) fn request_refinement(&mut self) {
        self.need_refine = true;
        self.ill_conditioned = true;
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
            let (s, e) = (d.col_start[j], d.col_start[j + 1]);
            -crate::simd::sparse_dot_usize(&d.vals[s..e], &d.row_idx[s..e], rho)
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
                    self.ill_conditioned = self.need_refine || self.factor.is_ill_conditioned();
                    self.need_refine = false;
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
                    self.need_refine = true;
                    if self.factor.tighten() {
                        self.diag.threshold_raised += 1;
                    }
                    let repl: Vec<usize> = free_rows.into_iter().filter(|&r| self.stat[r] != St::Basic).collect();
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
        if self.need_refine || self.ill_conditioned {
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
        if self.need_refine || self.ill_conditioned {
            self.need_refine = false;
            let m = self.m;
            let eval_btran_res = |yv: &[f64], res: &mut [f64]| -> f64 {
                let mut max_rel = 0.0f64;
                for p in 0..m {
                    let k = self.head[p];
                    let mut s = self.cost[k];
                    let mut e = 0.0f64;
                    let mut mag = s.abs();
                    let add_comp = |s: &mut f64, e: &mut f64, x: f64| {
                        let t = *s + x;
                        let z = t - *s;
                        *e += (*s - (t - z)) + (x - z);
                        *s = t;
                    };
                    if k < m {
                        let term = -yv[k];
                        add_comp(&mut s, &mut e, term);
                        mag += term.abs();
                    } else {
                        let j = k - self.m;
                        for q in self.data.col_start[j]..self.data.col_start[j + 1] {
                            let i = self.data.row_idx[q];
                            let a = self.data.vals[q];
                            let yi = yv[i];
                            let prod = a * yi;
                            let pe = a.mul_add(yi, -prod);
                            add_comp(&mut s, &mut e, prod);
                            e += pe;
                            mag += prod.abs();
                        }
                    }
                    let rp = s + e;
                    res[p] = rp;
                    max_rel = max_rel.max(rp.abs() / (1.0 + mag));
                }
                max_rel
            };
            let mut r = vec![0.0f64; m];
            let max_rel = eval_btran_res(&y.val, &mut r);
            if max_rel > 1e-10 {
                let mut dy = WorkVec::new(m);
                for (p, &rp) in r.iter().enumerate() {
                    if rp != 0.0 {
                        dy.add(p, rp);
                    }
                }
                self.factor.btran(&mut dy);
                if dy.val[..m].iter().all(|v| v.is_finite()) {
                    let mut y_cand = y.val.clone();
                    for i in 0..m {
                        y_cand[i] += dy.val[i];
                    }
                    let mut r_new = vec![0.0f64; m];
                    let new_rel = eval_btran_res(&y_cand, &mut r_new);
                    if new_rel < max_rel {
                        y.val.copy_from_slice(&y_cand);
                    }
                }
            }
        }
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
        infeasibility(self.x[k], self.lb[k], self.ub[k], self.ptol[k])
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
            let w = self.w[pos];
            if s < best * w {
                continue;
            }
            let score = s / w;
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
        let ok = self.factor.update(p);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::LuFactor;
    use crate::{Model, Sense};

    #[test]
    fn bound_tolerance_is_the_callers_in_the_unscaled_model() {
        // Coefficients spread over six orders of magnitude, so that scaling magnifies some
        // rows and columns and shrinks others.
        let mut m = Model::new(Sense::Minimize);
        let x = m.add_var(0.0..=10.0, 1.0);
        let y = m.add_var(0.0..=10.0, 1.0);
        let z = m.add_var(0.0..=10.0, 1.0);
        m.add_constr(1000.0 * x + y + 0.001 * z, 1.0..);
        m.add_constr(2000.0 * x + 3.0 * y, ..=50.0);
        m.add_constr(0.002 * y + 0.000_004 * z, ..=1.0);
        let data = LpData::from_model_scaled(&m.prob);
        let params = LpParams::default();
        let tol = params.tol_bnd;
        let mut e = Engine::new(&data, &params, LuFactor::new(), None, None);
        let rows = data.m;

        let magnified_col = (0..data.n).find(|&j| data.col_scale[j] < 1.0).expect("scaling magnifies a column");
        let magnified_row = (0..rows).find(|&i| data.row_scale[i] > 1.0).expect("scaling magnifies a row");
        for i in 0..rows {
            // unscaled activity = scaled value / row scale
            assert_eq!(e.ptol[i], tol * data.row_scale[i].max(1.0), "row {i}");
        }
        for j in 0..data.n {
            // unscaled value = scaled value * column scale
            assert_eq!(e.ptol[rows + j], tol * (1.0 / data.col_scale[j]).max(1.0), "column {j}");
        }
        assert!(e.ptol.iter().all(|&t| t >= tol), "no variable is held to a tighter tolerance than the caller's");

        // A violation is judged by its size in the unscaled model: half a tolerance there is
        // feasible and two are not, whatever scaling made of it.
        for (k, to_unscaled) in
            [(rows + magnified_col, data.col_scale[magnified_col]), (magnified_row, 1.0 / data.row_scale[magnified_row])]
        {
            // step out of whichever bound the variable has
            let (bound, out) = if e.lb[k].is_finite() { (e.lb[k], -1.0) } else { (e.ub[k], 1.0) };
            assert!(bound.is_finite());
            e.x[k] = bound + out * 0.5 * tol / to_unscaled;
            assert_eq!(e.primal_infeasible(k), 0.0, "half a tolerance outside the bound of variable {k}");
            e.x[k] = bound + out * 2.0 * tol / to_unscaled;
            assert!(e.primal_infeasible(k) * out > 0.0, "two tolerances outside the bound of variable {k}");
        }
    }

    #[test]
    fn infeasibility_proof_measured_against_the_tolerances() {
        // x <= 1e6 and x >= 1e6 + gap, as a row. The proof's margin is the gap, between
        // two terms of a million.
        let proves = |gap: f64, slack: Option<f64>| {
            let mut m = Model::new(Sense::Minimize);
            let x = m.add_var(0.0..=1e6, 0.0);
            m.add_constr(1.0 * x, 1e6 + gap..);
            let data = LpData::from_model(&m.prob);
            let slack = slack.map(|t| vec![t; data.lb.len()]);
            farkas_proves_infeasible(&data, &data.lb, &data.ub, &[1.0], 1e-7, 0.0, slack.as_deref())
        };
        // next to the terms, a gap of a thousandth is nothing and one of ten is something
        assert!(!proves(1e-3, None));
        assert!(proves(10.0, None));
        // next to tolerances of 1e-7 on the row and on the column, a thousandth is plenty,
        // and what the two could make up between them is not enough
        assert!(proves(1e-3, Some(1e-7)));
        assert!(proves(1e-6, Some(1e-7)));
        assert!(!proves(1e-7, Some(1e-7)));
        assert!(!proves(0.0, Some(1e-7)));
    }
}
