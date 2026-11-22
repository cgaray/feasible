//! Sparse LU factorization of simplex basis matrices with Forrest–Tomlin
//! updates and hypersparse triangular solves.
//!
//! Clean-room implementation of published techniques: Markowitz pivoting
//! with threshold partial pivoting and a short Suhl & Suhl style search,
//! singleton pre-passes, the Forrest–Tomlin update, and Gilbert–Peierls
//! depth-first-search triangular solves for very sparse right-hand sides.
//!
//! # Conventions
//!
//! The basis `B` is `m x m`; its column `k` is the column at *basis position*
//! `k`. Rows are the constraint rows `0..m`.
//!
//! * [`LuFactor::ftran`] solves `B x = b`: the input `b` is indexed by row,
//!   the output `x` by basis position.
//! * [`LuFactor::btran`] solves `B^T y = c`: the input `c` is indexed by basis
//!   position, the output `y` by row.
//!
//! Internally the `k`-th pivot `(row r, position c)` of the factorization gets
//! the *label* `k`; row `r` and position `c` keep that label until the next
//! factorization. All factors are stored in label space:
//!
//! ```text
//!   R_s ... R_1 L^{-1} P B Q = U
//! ```
//!
//! with `P` mapping rows to labels (`label_of_row`) and `Q` mapping labels to
//! basis positions (`col_of_label`). `L^{-1}` is a sequence of column etas in
//! label order, `R_i` are Forrest–Tomlin row etas, and `U` is upper
//! triangular with respect to a pivot order over labels (`u_order`) that is
//! the identity after factorization; each update moves one label to the end.
//! Forrest–Tomlin never changes which label a basis position owns, so `P` and
//! `Q` are fixed between refactorizations. Labelling by pivot index keeps the
//! dense sweeps sequential in memory.

mod factor;
mod pool;
#[cfg(test)]
mod tests;

use factor::FactorWork;
use pool::Pool;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub(crate) const NONE: usize = usize::MAX;
/// Stand-in for an exact cancellation inside a solve so that "is non-zero"
/// and "is in the index list" stay equivalent; dropped by the next stage.
const TINY: f64 = 1e-50;

/// Cost of a dense-phase factorization operation relative to a sparse one
/// (for the refactorization trigger).
const DENSE_OP_WEIGHT: f64 = 1.0 / 12.0;

// ---------------------------------------------------------------------------
// SparseVec

/// Sparse vector with dense value storage plus a list of non-zero indices.
///
/// Invariant when `sparse` is true: `idx` has no duplicates and contains every
/// `i` with `val[i] != 0` (it may also contain indices whose value is zero).
/// When `sparse` is false the index list is not maintained and `val` must be
/// treated as dense. Solves always return a vector with `sparse == true`, an
/// exact index list and values of magnitude at most `drop_tol` zeroed.
#[derive(Debug, Clone, Default)]
pub(crate) struct SparseVec {
    pub(crate) val: Vec<f64>,
    pub(crate) idx: Vec<usize>,
    pub(crate) sparse: bool,
}

impl SparseVec {
    /// Zero vector of dimension `m`.
    pub(crate) fn new(m: usize) -> Self {
        SparseVec { val: vec![0.0; m], idx: Vec::new(), sparse: true }
    }

    /// Vector of dimension `m` from `(index, value)` pairs (duplicates summed).
    pub(crate) fn from_pairs(m: usize, pairs: &[(usize, f64)]) -> Self {
        let mut v = SparseVec::new(m);
        v.set_pairs(pairs);
        v
    }

    pub(crate) fn dim(&self) -> usize {
        self.val.len()
    }

    /// Number of listed entries (exact after a solve); `None` if dense.
    pub(crate) fn nnz(&self) -> Option<usize> {
        self.sparse.then_some(self.idx.len())
    }

    /// Reset to zero, keeping the dimension.
    pub(crate) fn clear(&mut self) {
        if self.sparse && self.idx.len() * 4 < self.val.len() {
            for &i in &self.idx {
                self.val[i] = 0.0;
            }
        } else {
            self.val.fill(0.0);
        }
        self.idx.clear();
        self.sparse = true;
    }

    /// Change the dimension; the vector becomes zero.
    pub(crate) fn resize(&mut self, m: usize) {
        self.val.clear();
        self.val.resize(m, 0.0);
        self.idx.clear();
        self.sparse = true;
    }

    /// Clear, then load `(index, value)` pairs (duplicates summed).
    pub(crate) fn set_pairs(&mut self, pairs: &[(usize, f64)]) {
        self.clear();
        for &(i, v) in pairs {
            self.add(i, v);
        }
    }

    /// `val[i] += v`, keeping the index list valid.
    #[inline]
    pub(crate) fn add(&mut self, i: usize, v: f64) {
        if v == 0.0 {
            return;
        }
        let old = self.val[i];
        if old == 0.0 && self.sparse {
            self.idx.push(i);
        }
        let new = old + v;
        self.val[i] = if new == 0.0 { TINY } else { new };
    }

    /// Set `val[i] = 0.0` and remove `i` from `idx` when sparse, preserving
    /// the invariant that `val[i] == 0.0 => i not in idx` for [`add`](Self::add).
    #[inline]
    pub(crate) fn remove(&mut self, i: usize) {
        if self.val[i] != 0.0 {
            self.val[i] = 0.0;
            if self.sparse
                && let Some(pos) = self.idx.iter().position(|&x| x == i)
            {
                self.idx.swap_remove(pos);
            }
        }
    }

    /// Load from a dense slice (index list rebuilt).
    pub(crate) fn set_dense(&mut self, x: &[f64]) {
        self.val.clear();
        self.val.extend_from_slice(x);
        self.sparse = false;
        self.rebuild_index();
    }

    /// Recompute the index list from the dense values.
    pub(crate) fn rebuild_index(&mut self) {
        let m = self.val.len();
        self.idx.clear();
        self.idx.resize(m, 0);
        let mut n = 0;
        for (i, &v) in self.val.iter().enumerate() {
            self.idx[n] = i;
            n += usize::from(v != 0.0);
        }
        self.idx.truncate(n);
        self.sparse = true;
    }

    /// Iterate over `(index, value)` of the non-zeros.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        let (list, dense) = if self.sparse { (&self.idx[..], 0) } else { (&[][..], self.val.len()) };
        list.iter().map(|&i| (i, self.val[i])).chain((0..dense).map(|i| (i, self.val[i]))).filter(|&(_, v)| v != 0.0)
    }

    /// Drop explicit zeros from the index list (establishes "idx == non-zeros").
    fn compact(&mut self) {
        let val = &self.val;
        self.idx.retain(|&i| val[i] != 0.0);
    }

    /// Zero values with magnitude `<= drop` and make the index list exact.
    fn tidy(&mut self, drop: f64) {
        if self.sparse {
            let val = &mut self.val;
            self.idx.retain(|&i| {
                if val[i].abs() > drop {
                    true
                } else {
                    val[i] = 0.0;
                    false
                }
            });
        } else {
            let m = self.val.len();
            self.idx.clear();
            self.idx.resize(m, 0);
            let mut n = 0;
            for (i, v) in self.val.iter_mut().enumerate() {
                let keep = v.abs() > drop;
                *v = if keep { *v } else { 0.0 };
                self.idx[n] = i;
                n += usize::from(keep);
            }
            self.idx.truncate(n);
            self.sparse = true;
        }
    }
}

// ---------------------------------------------------------------------------
// Public types

/// The basis was singular. Basis position `bad_positions[k]` is dependent on
/// the others, and row `free_rows[k]` received no pivot (same length). The
/// factorization is still completed as if column `bad_positions[k]` had been
/// replaced by the unit column `e_{free_rows[k]}`, so solves remain usable for
/// that repaired basis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Singular {
    pub(crate) bad_positions: Vec<usize>,
    pub(crate) free_rows: Vec<usize>,
}

/// A Forrest–Tomlin update was refused; the factorization is unchanged
/// (it still represents the old basis) and the caller should refactorize.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum UpdateError {
    /// `update` was called without a preceding `ftran_for_update`.
    NoColumn,
    /// The new diagonal element of U is (numerically) zero.
    ZeroPivot,
    /// New diagonal disagrees with `alpha_p * old_diagonal`; `rel_err` is the
    /// relative discrepancy.
    Unstable { rel_err: f64 },
}

/// Tuning parameters.
#[derive(Debug, Clone)]
pub(crate) struct LuParams {
    /// Relative threshold `u` of the column threshold test `|a_rc| >= u max_i |a_ic|`.
    pub(crate) threshold: f64,
    /// Lines examined in the Markowitz search once a candidate is known.
    pub(crate) search_limit: usize,
    /// A column whose active part has max magnitude `<= pivot_tol * max(1, orig max)`
    /// is treated as dependent.
    pub(crate) pivot_tol: f64,
    /// Values of magnitude `<= drop_tol` are dropped from factors and results.
    pub(crate) drop_tol: f64,
    /// Switch to dense LU once active density reaches this ratio...
    pub(crate) dense_ratio: f64,
    /// ...and the active submatrix has at most this many cells.
    pub(crate) dense_max: usize,
    /// Refactorization is requested after this many updates...
    pub(crate) update_limit: usize,
    /// ... or, after at least `update_min` updates, once the solve work
    /// caused by the updates (R etas and moved U columns, counted in entries
    /// visited) exceeds `refactor_ratio` times the work of the last
    /// factorization (basis + L + U entries + m + elimination operations):
    /// a deterministic stand-in for "the accumulated update overhead has
    /// paid for a refactorization".
    pub(crate) update_min: usize,
    pub(crate) refactor_ratio: f64,
    /// Relative tolerance of the Forrest–Tomlin stability check.
    pub(crate) update_tol: f64,
    /// Use DFS solves when rhs nnz < `hyper_in * m` ...
    pub(crate) hyper_in: f64,
    /// ... and the historical result density is below `hyper_out`.
    pub(crate) hyper_out: f64,
    /// Sweeps over all labels (instead of a bit set of candidates) when
    /// the historical result density exceeds this.
    pub(crate) dense_sweep: f64,
}

impl Default for LuParams {
    fn default() -> Self {
        LuParams {
            threshold: 0.1,
            search_limit: 4,
            pivot_tol: 1e-11,
            drop_tol: 1e-14,
            dense_ratio: 0.3,
            dense_max: 4_000_000,
            update_limit: 1000,
            update_min: 50,
            refactor_ratio: 6.0,
            update_tol: 1e-7,
            hyper_in: 0.05,
            hyper_out: 0.05,
            dense_sweep: 0.1,
        }
    }
}

/// Column etas of L (or row etas of R): eta `e` has pivot label `piv[e]` and
/// entries `start[e]..start[e+1]` of `(idx, val)`.
#[derive(Debug, Clone)]
pub(super) struct LStore {
    pub(super) start: Vec<usize>,
    pub(super) idx: Vec<u32>,
    pub(super) val: Vec<f64>,
    pub(super) piv: Vec<usize>,
}

impl Default for LStore {
    fn default() -> Self {
        LStore { start: vec![0], idx: Vec::new(), val: Vec::new(), piv: Vec::new() }
    }
}

impl LStore {
    fn clear(&mut self) {
        self.start.clear();
        self.start.push(0);
        self.idx.clear();
        self.val.clear();
        self.piv.clear();
    }

    /// Finish the eta whose entries were just pushed (dropped if empty).
    #[inline]
    pub(super) fn close(&mut self, piv: usize) {
        if self.idx.len() > *self.start.last().unwrap() {
            self.piv.push(piv);
            self.start.push(self.idx.len());
        }
    }

    fn len(&self) -> usize {
        self.piv.len()
    }
}

/// Sparse LU factorization of a simplex basis with Forrest–Tomlin updates.
#[derive(Debug, Clone, Default)]
pub(crate) struct LuFactor {
    pub(crate) params: LuParams,
    m: usize,
    valid: bool,
    fw: FactorWork,
    label_of_row: Vec<usize>,
    row_of_label: Vec<usize>,
    label_of_col: Vec<usize>,
    col_of_label: Vec<usize>,
    // L: column etas in label order (`lc_start[k]..lc_start[k+1]` of
    // `l.idx`/`l.val` is the column of label k), plus a row-wise copy
    l: LStore,
    lc_start: Vec<usize>,
    lr_start: Vec<usize>,
    lr_idx: Vec<u32>,
    lr_val: Vec<f64>,
    // U in label space: column-wise and row-wise copies, diagonal separate
    diag: Vec<f64>,
    uc: Pool,
    ur: Pool,
    u_order: Vec<usize>,
    u_pos: Vec<usize>,
    // R: Forrest–Tomlin row etas
    r: LStore,
    // update state
    spike: SparseVec,
    alpha: SparseVec,
    have_spike: bool,
    num_updates: usize,
    /// `refactor_ratio` times the size of the last factorization.
    fac_size: f64,
    u_nnz: usize,
    u_nnz0: usize,
    // workspace
    ws: SolveWs,
    list: Vec<usize>,
    upd_v: Vec<f64>,
    heap: BinaryHeap<Reverse<usize>>,
    /// Labels and basis positions coincide (see [`LuFactor::relabel_cols`]):
    /// the column permutations are skipped.
    col_identity: bool,
}

/// Workspace of the triangular solves. Each thread solving with a shared
/// factorization needs its own (see [`LuFactor::ftran_ws`]).
#[derive(Debug, Clone, Default)]
pub(crate) struct SolveWs {
    scratch: SparseVec,
    mark: Vec<bool>,
    stack: Vec<(usize, usize, usize)>,
    list: Vec<usize>,
    /// Reach set (postorder) of a DFS solve.
    order: Vec<usize>,
    /// Bit set of candidate non-zeros for the sweeps (all zero between
    /// solves).
    bits: Vec<u64>,
    /// Solve work attributable to the updates since the last factorization
    /// (see [`LuParams::refactor_ratio`]).
    upd_work: u64,
    /// Historical output densities of the ftran L / U and btran U / L stages.
    hist: [f64; 4],
    last_cnt: usize,
}

impl SolveWs {
    fn ensure(&mut self, m: usize) {
        if self.scratch.dim() != m || self.mark.len() != m {
            self.scratch.resize(m);
            self.mark.clear();
            self.mark.resize(m, false);
            self.bits.clear();
            self.bits.resize(m.div_ceil(64), 0);
            self.hist = [0.0; 4];
        }
    }

    /// Mark the non-zeros of `x` in `bits`.
    #[inline]
    fn mark_bits(&mut self, x: &SparseVec) {
        let bits = &mut self.bits;
        if x.sparse {
            for &i in &x.idx {
                bits[i >> 6] |= 1u64 << (i & 63);
            }
        } else {
            for (i, &v) in x.val.iter().enumerate() {
                if v != 0.0 {
                    bits[i >> 6] |= 1u64 << (i & 63);
                }
            }
        }
    }

    /// Take and reset the accumulated update solve work.
    #[inline]
    pub(crate) fn take_upd_work(&mut self) -> u64 {
        std::mem::replace(&mut self.upd_work, 0)
    }
}

const FL: usize = 0;
const FU: usize = 1;
const BU: usize = 2;
const BL: usize = 3;

impl LuFactor {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Dimension of the last factorized basis.
    pub(crate) fn dim(&self) -> usize {
        self.m
    }

    /// Number of updates since the last factorization.
    pub(crate) fn num_updates(&self) -> usize {
        self.num_updates
    }

    /// Non-zeros in L, U (off-diagonal) and R.
    pub(crate) fn fill(&self) -> (usize, usize, usize) {
        (self.l.idx.len(), self.u_nnz, self.r.idx.len())
    }

    /// Factorize the `m x m` basis whose column `k` (basis position `k`) is
    /// entries `col_start[k]..col_start[k+1]` of `(row_idx, vals)`.
    /// Duplicate entries are summed.
    ///
    /// On `Err`, the factorization represents the basis with each dependent
    /// column replaced by the corresponding unit column (see [`Singular`]).
    pub(crate) fn factorize(&mut self, m: usize, col_start: &[usize], row_idx: &[usize], vals: &[f64]) -> Result<(), Singular> {
        assert!(col_start.len() > m, "col_start must have m + 1 entries");
        assert!(m < u32::MAX as usize, "basis dimension too large");
        self.resize(m);
        self.l.clear();
        self.fw.run(&self.params, m, col_start, row_idx, vals, &mut self.l);
        self.build();
        self.ws.upd_work = 0;
        let sparse_work = col_start[m] + self.l.idx.len() + self.u_nnz + m + self.fw.ops;
        self.fac_size = self.params.refactor_ratio * (sparse_work as f64 + DENSE_OP_WEIGHT * self.fw.dense_ops as f64);
        if self.fw.bad.is_empty() {
            Ok(())
        } else {
            Err(Singular { bad_positions: self.fw.bad.clone(), free_rows: self.fw.free.clone() })
        }
    }

    fn resize(&mut self, m: usize) {
        if self.m != m || self.ws.scratch.dim() != m {
            self.m = m;
            self.spike.resize(m);
            self.alpha.resize(m);
            self.ws.ensure(m);
            self.upd_v.clear();
            self.upd_v.resize(m, 0.0);
        } else {
            self.spike.clear();
            self.alpha.clear();
        }
        self.have_spike = false;
    }

    /// Turn the kernel output into the solve-ready structures.
    fn build(&mut self) {
        let m = self.m;
        let fw = &self.fw;
        for v in [&mut self.label_of_row, &mut self.row_of_label, &mut self.label_of_col, &mut self.col_of_label] {
            v.clear();
            v.resize(m, NONE);
        }
        self.diag.clear();
        self.diag.resize(m, 0.0);
        let npiv = fw.piv_row.len();
        let pivots = fw.piv_row.iter().zip(&fw.piv_col).map(|(&r, &c)| (r, c));
        let repairs = fw.free.iter().zip(&fw.bad).map(|(&r, &c)| (r, c));
        for (k, (r, c)) in pivots.chain(repairs).enumerate() {
            self.label_of_row[r] = k;
            self.row_of_label[k] = r;
            self.label_of_col[c] = k;
            self.col_of_label[k] = c;
            self.diag[k] = if k < npiv { fw.piv_val[k] } else { 1.0 };
        }

        // U, row-wise then column-wise (entries of dependent columns dropped)
        self.ur.reset(m, true);
        self.uc.reset(m, true);
        let mut ccount = std::mem::take(&mut self.list);
        ccount.clear();
        ccount.resize(m, 0);
        for k in 0..npiv {
            let (s, e) = (fw.ut_start[k], fw.ut_start[k + 1]);
            let n = fw.ut_col[s..e].iter().filter(|&&j| !fw.is_bad[j as usize]).count();
            self.ur.alloc(k, n);
            for t in s..e {
                let j = fw.ut_col[t] as usize;
                if fw.is_bad[j] {
                    continue;
                }
                let lj = self.label_of_col[j];
                self.ur.push(k, lj, fw.ut_val[t]);
                ccount[lj] += 1;
            }
        }
        for (j, &n) in ccount.iter().enumerate() {
            self.uc.alloc(j, n);
        }
        let mut nnz = 0;
        for k in 0..npiv {
            for t in self.ur.range(k) {
                let j = self.ur.idx[t] as usize;
                self.uc.push(j, k, self.ur.val[t]);
                nnz += 1;
            }
        }
        self.u_nnz = nnz;
        self.u_nnz0 = nnz;
        self.u_order.clear();
        self.u_order.extend(0..m);
        self.u_pos.clear();
        self.u_pos.extend(0..m);

        // L: relabel, label -> eta, and the row-wise copy
        for i in self.l.idx.iter_mut() {
            *i = self.label_of_row[*i as usize] as u32;
        }
        for p in self.l.piv.iter_mut() {
            *p = self.label_of_row[*p];
        }
        self.lc_start.clear();
        let mut e = 0;
        for k in 0..m {
            self.lc_start.push(self.l.start[e]);
            if e < self.l.len() && self.l.piv[e] == k {
                e += 1;
            }
        }
        self.lc_start.push(self.l.idx.len());
        debug_assert_eq!(e, self.l.len());
        self.lr_start.clear();
        self.lr_start.resize(m + 1, 0);
        for &i in &self.l.idx {
            self.lr_start[i as usize + 1] += 1;
        }
        for i in 0..m {
            self.lr_start[i + 1] += self.lr_start[i];
        }
        let nl = self.l.idx.len();
        self.lr_idx.clear();
        self.lr_idx.resize(nl, 0);
        self.lr_val.clear();
        self.lr_val.resize(nl, 0.0);
        ccount.clear();
        ccount.extend_from_slice(&self.lr_start[..m]);
        for e in 0..self.l.len() {
            let p = self.l.piv[e] as u32;
            for t in self.l.start[e]..self.l.start[e + 1] {
                let i = self.l.idx[t] as usize;
                let q = ccount[i];
                self.lr_idx[q] = p;
                self.lr_val[q] = self.l.val[t];
                ccount[i] += 1;
            }
        }
        ccount.clear();
        self.list = ccount;

        self.r.clear();
        self.num_updates = 0;
        self.valid = true;
        self.col_identity = false;
    }

    /// Renumber the basis positions so that position `k` is the column
    /// with label `k`: afterwards FTRAN results and BTRAN inputs need no
    /// column permutation. `perm[k]` receives the old position of the new
    /// position `k`; the caller must reorder its basis accordingly.
    pub(crate) fn relabel_cols(&mut self, perm: &mut Vec<usize>) {
        assert!(self.valid);
        perm.clear();
        perm.extend_from_slice(&self.col_of_label);
        for k in 0..self.m {
            self.col_of_label[k] = k;
            self.label_of_col[k] = k;
        }
        self.col_identity = true;
    }

    /// True when the caller should refactorize.
    pub(crate) fn needs_refactor(&self) -> bool {
        self.num_updates >= self.params.update_limit
            || (self.num_updates >= self.params.update_min && self.ws.upd_work as f64 > self.fac_size)
            || self.u_nnz + self.r.idx.len() > 2 * (self.u_nnz0 + self.l.idx.len()) + self.m
    }

    /// Fold update solve work accumulated in external workspaces into the
    /// refactorization heuristic.
    #[inline]
    pub(crate) fn add_upd_work(&mut self, work: u64) {
        self.ws.upd_work = self.ws.upd_work.saturating_add(work);
    }

    // -----------------------------------------------------------------------
    // Solves
    //
    // Every triangular stage visits the entries in an order in which each
    // value is final when visited (pivot order for the sweeps, topological
    // order of the reach set for the DFS variant). Values of magnitude
    // `<= drop_tol` are zeroed at that point, and the others are collected
    // into the result's index list, so every stage returns an exact pattern
    // without a separate O(m) pass (Hall & McKinnon 2005).

    /// Choose the DFS (hypersparse) variant for a stage with history slot `h`.
    #[inline]
    fn use_hyper(&self, ws: &SolveWs, x: &SparseVec, h: usize) -> bool {
        x.sparse && (x.idx.len() as f64) < self.params.hyper_in * self.m as f64 && ws.hist[h] < self.params.hyper_out
    }

    /// Solve variant for a stage: DFS for hypersparse results, a sweep
    /// driven by a bit set of candidates for sparse ones, and a plain sweep
    /// over all labels for dense ones (where the bit set would only add
    /// work per operation).
    #[inline]
    fn mode(&self, ws: &mut SolveWs, x: &SparseVec, h: usize) -> Mode {
        if self.use_hyper(ws, x, h) {
            Mode::Hyper
        } else if !x.sparse || ws.hist[h] > self.params.dense_sweep {
            Mode::Dense
        } else {
            ws.mark_bits(x);
            Mode::Bits
        }
    }

    #[inline]
    fn record(&self, ws: &mut SolveWs, h: usize, nnz: usize) {
        ws.last_cnt = nnz;
        let d = nnz as f64 / self.m.max(1) as f64;
        ws.hist[h] = 0.9 * ws.hist[h] + 0.1 * d;
    }

    /// Permute in place by `map`, keeping the index list when there is one.
    #[inline]
    fn permute(&self, ws: &mut SolveWs, x: &mut SparseVec, which: Perm) {
        let map = match which {
            Perm::RowToLabel => &self.label_of_row,
            Perm::LabelToCol => &self.col_of_label,
            Perm::ColToLabel => &self.label_of_col,
            Perm::LabelToRow => &self.row_of_label,
        };
        permute(x, map, &mut ws.scratch);
    }

    /// In place: `rhs <- B^{-1} rhs` (input by row, output by basis position).
    pub(crate) fn ftran(&mut self, rhs: &mut SparseVec) {
        let mut ws = std::mem::take(&mut self.ws);
        self.ftran_ws(rhs, &mut ws, None);
        self.ws = ws;
    }

    /// Like [`ftran`](Self::ftran), but also keeps the partially transformed
    /// column (and the result) for the next [`update`](Self::update).
    pub(crate) fn ftran_for_update(&mut self, rhs: &mut SparseVec) {
        let mut ws = std::mem::take(&mut self.ws);
        let mut spike = std::mem::take(&mut self.spike);
        self.ftran_ws(rhs, &mut ws, Some(&mut spike));
        copy_vec(&mut self.alpha, rhs);
        self.spike = spike;
        self.have_spike = true;
        self.ws = ws;
    }

    /// FTRAN with a caller-provided workspace (so several threads can solve
    /// with one factorization). With `spike`, the partially transformed
    /// column is stored there for [`update_with_spike`](Self::update_with_spike).
    pub(crate) fn ftran_ws(&self, x: &mut SparseVec, ws: &mut SolveWs, spike: Option<&mut SparseVec>) {
        assert!(self.valid, "ftran on an unfactorized basis");
        debug_assert_eq!(x.dim(), self.m);
        ws.ensure(self.m);
        if x.sparse {
            x.compact();
        }
        self.permute(ws, x, Perm::RowToLabel);
        if self.l.len() > 0 {
            self.ftran_l(x, ws);
        }
        self.ftran_r(x, ws);
        if let Some(sp) = spike {
            if sp.dim() != self.m {
                sp.resize(self.m);
            }
            copy_vec(sp, x);
        }
        self.ftran_u(x, ws);
        if !self.col_identity {
            self.permute(ws, x, Perm::LabelToCol);
        }
    }

    /// Partial FTRAN: `x <- B^{-1} x`, but only the entries at the basis
    /// positions `targets` are computed (the others hold intermediate
    /// values; the index list covers every stored non-zero). After the L
    /// and R stages, the U stage solves only for the closure of `targets`
    /// in the row graph of U, in topological order. Returns the closure
    /// size, or `None` (nothing done) when the column labels are not the
    /// identity.
    pub(crate) fn ftran_partial(&mut self, x: &mut SparseVec, targets: &[usize]) -> Option<usize> {
        if !self.col_identity {
            return None;
        }
        assert!(self.valid, "ftran on an unfactorized basis");
        let mut ws = std::mem::take(&mut self.ws);
        ws.ensure(self.m);
        if x.sparse {
            x.compact();
        }
        self.permute(&mut ws, x, Perm::RowToLabel);
        if self.l.len() > 0 {
            self.ftran_l(x, &mut ws);
        }
        self.ftran_r(x, &mut ws);
        if !x.sparse {
            x.rebuild_index();
        }
        // closure of the targets under "row j of U references label k"
        let ur = &self.ur;
        let diag = &self.diag;
        reach(targets, |i| (ur.start[i], ur.start[i] + ur.len[i]), &ur.idx, &mut ws.mark, &mut ws.stack, &mut ws.order);
        let val = &mut x.val;
        for &i in &x.idx {
            ws.bits[i >> 6] |= 1u64 << (i & 63);
        }
        // postorder: every label after the ones its row references
        for &j in &ws.order {
            let mut v = val[j];
            let r = ur.range(j);
            for (&k, &a) in ur.idx[r.clone()].iter().zip(&ur.val[r]) {
                v -= a * val[k as usize];
            }
            let v = v / diag[j];
            val[j] = if v.abs() <= self.params.drop_tol { 0.0 } else { v };
            if ws.bits[j >> 6] & (1u64 << (j & 63)) == 0 && val[j] != 0.0 {
                x.idx.push(j);
            }
        }
        for &i in &x.idx {
            ws.bits[i >> 6] = 0;
        }
        let n = ws.order.len();
        self.ws = ws;
        Some(n)
    }

    /// In place: `rhs <- B^{-T} rhs` (input by basis position, output by row).
    pub(crate) fn btran(&mut self, x: &mut SparseVec) {
        let mut ws = std::mem::take(&mut self.ws);
        self.btran_ws(x, &mut ws);
        self.ws = ws;
    }

    /// BTRAN with a caller-provided workspace.
    pub(crate) fn btran_ws(&self, x: &mut SparseVec, ws: &mut SolveWs) {
        assert!(self.valid, "btran on an unfactorized basis");
        debug_assert_eq!(x.dim(), self.m);
        ws.ensure(self.m);
        if x.sparse {
            x.compact();
        }
        if !self.col_identity {
            self.permute(ws, x, Perm::ColToLabel);
        }
        self.btran_u(x, ws);
        self.btran_r(x, ws);
        if self.l.len() > 0 {
            self.btran_l(x, ws);
        } else if self.r.len() > 0 {
            // the R stage may have left cancellations in the pattern
            x.tidy(self.params.drop_tol);
        }
        self.permute(ws, x, Perm::LabelToRow);
    }

    fn ftran_l(&self, x: &mut SparseVec, ws: &mut SolveWs) {
        let (ls, li, lv) = (&self.lc_start, &self.l.idx, &self.l.val);
        let drop = self.params.drop_tol;
        let mode = self.mode(ws, x, FL);
        let val = &mut x.val[..];
        let out = &mut ws.list;
        macro_rules! visit {
            ($v:expr, $j:expr, $o:expr) => {
                eta_visit($v, $j, $o, &li[ls[$j]..ls[$j + 1]], &lv[ls[$j]..ls[$j + 1]], drop)
            };
        }
        if mode == Mode::Hyper {
            reach(&x.idx, |j| (ls[j], ls[j + 1]), li, &mut ws.mark, &mut ws.stack, &mut ws.order);
            out.clear();
            for &j in ws.order.iter().rev() {
                visit!(val, j, out);
            }
        } else if mode == Mode::Dense {
            out.clear();
            for j in 0..self.m {
                if val[j] != 0.0 {
                    visit!(val, j, out);
                }
            }
        } else {
            // increasing labels; the candidates are tracked in a bit set,
            // so the sweep costs O(m / 64) plus the work done
            out.clear();
            let bits = &mut ws.bits;
            for w in 0..bits.len() {
                loop {
                    let b = bits[w];
                    if b == 0 {
                        break;
                    }
                    let t = b.trailing_zeros() as usize;
                    bits[w] = b & (b - 1);
                    let j = (w << 6) | t;
                    let xj = val[j];
                    if xj.abs() <= drop {
                        val[j] = 0.0;
                        continue;
                    }
                    out.push(j);
                    let (s, e) = (ls[j], ls[j + 1]);
                    for (&i, &a) in li[s..e].iter().zip(&lv[s..e]) {
                        let i = i as usize;
                        val[i] -= a * xj;
                        bits[i >> 6] |= 1u64 << (i & 63);
                    }
                }
            }
        }
        std::mem::swap(&mut x.idx, &mut ws.list);
        x.sparse = true;
        self.record(ws, FL, x.idx.len());
    }

    fn ftran_r(&self, x: &mut SparseVec, ws: &mut SolveWs) {
        let r = &self.r;
        ws.upd_work += (r.idx.len() + r.len()) as u64;
        for e in 0..r.len() {
            let (s, t) = (r.start[e], r.start[e + 1]);
            // SAFETY: r.idx entries are valid row indices < x.val.len().
            let dot = unsafe { crate::simd::sparse_dot_u32_unchecked(&r.val[s..t], &r.idx[s..t], &x.val) };
            if dot != 0.0 {
                let p = r.piv[e];
                let old = x.val[p];
                if old == 0.0 && x.sparse {
                    x.idx.push(p);
                }
                let new = old - dot;
                x.val[p] = if new == 0.0 { TINY } else { new };
            }
        }
    }

    fn ftran_u(&self, x: &mut SparseVec, ws: &mut SolveWs) {
        let uc = &self.uc;
        let diag = &self.diag;
        let drop = self.params.drop_tol;
        let m = self.m;
        let mode = self.mode(ws, x, FU);
        let val = &mut x.val[..];
        let out = &mut ws.list;
        macro_rules! visit {
            ($v:expr, $j:expr, $o:expr) => {
                tri_visit($v, $j, $o, uc, diag[$j], drop)
            };
        }
        if mode == Mode::Dense {
            out.clear();
            for &j in self.u_order[m..].iter().rev() {
                if j != NONE && val[j] != 0.0 {
                    ws.upd_work += 1 + uc.len[j] as u64;
                    visit!(val, j, out);
                }
            }
            let moved = self.u_order.len() > m;
            let u_pos = &self.u_pos;
            for j in (0..m).rev() {
                if val[j] != 0.0 && (!moved || u_pos[j] < m) {
                    visit!(val, j, out);
                }
            }
        } else if mode == Mode::Hyper {
            reach(&x.idx, |j| (uc.start[j], uc.start[j] + uc.len[j]), &uc.idx, &mut ws.mark, &mut ws.stack, &mut ws.order);
            out.clear();
            let u_pos = &self.u_pos;
            let mut moved_work = 0;
            for &j in ws.order.iter().rev() {
                if val[j] != 0.0 {
                    if u_pos[j] >= m {
                        moved_work += 1 + uc.len[j] as u64;
                    }
                    visit!(val, j, out);
                }
            }
            ws.upd_work += moved_work;
        } else {
            // reverse pivot order: the labels moved by updates (the tail of
            // u_order, newest first), then the others by decreasing label
            out.clear();
            for &j in self.u_order[m..].iter().rev() {
                if j != NONE && val[j] != 0.0 {
                    ws.upd_work += 1 + uc.len[j] as u64;
                    let xj = val[j] / diag[j];
                    if xj.abs() <= drop {
                        val[j] = 0.0;
                        continue;
                    }
                    val[j] = xj;
                    out.push(j);
                    let r = uc.range(j);
                    for (&i, &a) in uc.idx[r.clone()].iter().zip(&uc.val[r]) {
                        let i = i as usize;
                        val[i] -= a * xj;
                        ws.bits[i >> 6] |= 1u64 << (i & 63);
                    }
                }
            }
            // (unmoved columns only have entries in lower unmoved rows; the
            // spikes of moved columns mark their rows when visited)
            let u_pos = &self.u_pos;
            let bits = &mut ws.bits;
            for w in (0..bits.len()).rev() {
                loop {
                    let b = bits[w];
                    if b == 0 {
                        break;
                    }
                    let t = 63 - b.leading_zeros() as usize;
                    bits[w] = b & !(1u64 << t);
                    let j = (w << 6) | t;
                    if u_pos[j] >= m || val[j] == 0.0 {
                        continue; // moved (done above) or cancelled
                    }
                    let xj = val[j] / diag[j];
                    if xj.abs() <= drop {
                        val[j] = 0.0;
                        continue;
                    }
                    val[j] = xj;
                    out.push(j);
                    let r = uc.range(j);
                    for (&i, &a) in uc.idx[r.clone()].iter().zip(&uc.val[r]) {
                        let i = i as usize;
                        val[i] -= a * xj;
                        bits[i >> 6] |= 1u64 << (i & 63);
                    }
                }
            }
        }
        std::mem::swap(&mut x.idx, &mut ws.list);
        x.sparse = true;
        self.record(ws, FU, x.idx.len());
    }

    fn btran_u(&self, x: &mut SparseVec, ws: &mut SolveWs) {
        let ur = &self.ur;
        let diag = &self.diag;
        let drop = self.params.drop_tol;
        let m = self.m;
        let mode = self.mode(ws, x, BU);
        let val = &mut x.val[..];
        let out = &mut ws.list;
        macro_rules! visit {
            ($v:expr, $i:expr, $o:expr) => {
                tri_visit($v, $i, $o, ur, diag[$i], drop)
            };
        }
        if mode == Mode::Dense {
            out.clear();
            let moved = self.u_order.len() > m;
            let u_pos = &self.u_pos;
            for i in 0..m {
                if val[i] != 0.0 && (!moved || u_pos[i] < m) {
                    visit!(val, i, out);
                }
            }
            for &i in &self.u_order[m..] {
                if i != NONE && val[i] != 0.0 {
                    ws.upd_work += 1 + ur.len[i] as u64;
                    visit!(val, i, out);
                }
            }
        } else if mode == Mode::Hyper {
            reach(&x.idx, |i| (ur.start[i], ur.start[i] + ur.len[i]), &ur.idx, &mut ws.mark, &mut ws.stack, &mut ws.order);
            out.clear();
            for &i in ws.order.iter().rev() {
                if val[i] != 0.0 {
                    visit!(val, i, out);
                }
            }
        } else {
            // pivot order: unmoved labels by increasing label, then the
            // moved ones in the order of their moves
            out.clear();
            let u_pos = &self.u_pos;
            {
                let bits = &mut ws.bits;
                for w in 0..bits.len() {
                    loop {
                        let b = bits[w];
                        if b == 0 {
                            break;
                        }
                        let t = b.trailing_zeros() as usize;
                        bits[w] = b & (b - 1);
                        let i = (w << 6) | t;
                        if u_pos[i] >= m || val[i] == 0.0 {
                            continue; // moved (done below) or cancelled
                        }
                        let xi = val[i] / diag[i];
                        if xi.abs() <= drop {
                            val[i] = 0.0;
                            continue;
                        }
                        val[i] = xi;
                        out.push(i);
                        let r = ur.range(i);
                        for (&j, &a) in ur.idx[r.clone()].iter().zip(&ur.val[r]) {
                            let j = j as usize;
                            val[j] -= a * xi;
                            bits[j >> 6] |= 1u64 << (j & 63);
                        }
                    }
                }
            }
            // moved labels: their bits may have been set behind the sweep
            for &i in &self.u_order[m..] {
                if i != NONE {
                    ws.bits[i >> 6] = 0;
                }
            }
            for &i in &self.u_order[m..] {
                if i != NONE && val[i] != 0.0 {
                    ws.upd_work += 1 + ur.len[i] as u64;
                    visit!(val, i, out);
                }
            }
        }
        std::mem::swap(&mut x.idx, &mut ws.list);
        x.sparse = true;
        self.record(ws, BU, x.idx.len());
    }

    fn btran_r(&self, x: &mut SparseVec, ws: &mut SolveWs) {
        let r = &self.r;
        ws.upd_work += r.len() as u64;
        for e in (0..r.len()).rev() {
            let xp = x.val[r.piv[e]];
            if xp == 0.0 {
                continue;
            }
            ws.upd_work += (r.start[e + 1] - r.start[e]) as u64;
            for t in r.start[e]..r.start[e + 1] {
                let j = r.idx[t] as usize;
                let old = x.val[j];
                if old == 0.0 && x.sparse {
                    x.idx.push(j);
                }
                let new = old - r.val[t] * xp;
                x.val[j] = if new == 0.0 { TINY } else { new };
            }
        }
    }

    fn btran_l(&self, x: &mut SparseVec, ws: &mut SolveWs) {
        let (ls, li, lv) = (&self.lr_start, &self.lr_idx, &self.lr_val);
        let drop = self.params.drop_tol;
        let mode = self.mode(ws, x, BL);
        let val = &mut x.val[..];
        let out = &mut ws.list;
        macro_rules! visit {
            ($v:expr, $i:expr, $o:expr) => {
                eta_visit($v, $i, $o, &li[ls[$i]..ls[$i + 1]], &lv[ls[$i]..ls[$i + 1]], drop)
            };
        }
        if mode == Mode::Hyper {
            reach(&x.idx, |i| (ls[i], ls[i + 1]), li, &mut ws.mark, &mut ws.stack, &mut ws.order);
            out.clear();
            for &i in ws.order.iter().rev() {
                if val[i] != 0.0 {
                    visit!(val, i, out);
                }
            }
        } else if mode == Mode::Dense {
            out.clear();
            for i in (0..self.m).rev() {
                if val[i] != 0.0 {
                    visit!(val, i, out);
                }
            }
        } else {
            out.clear();
            let bits = &mut ws.bits;
            for w in (0..bits.len()).rev() {
                loop {
                    let b = bits[w];
                    if b == 0 {
                        break;
                    }
                    let t = 63 - b.leading_zeros() as usize;
                    bits[w] = b & !(1u64 << t);
                    let i = (w << 6) | t;
                    let xi = val[i];
                    if xi.abs() <= drop {
                        val[i] = 0.0;
                        continue;
                    }
                    out.push(i);
                    let (s, e) = (ls[i], ls[i + 1]);
                    for (&j, &a) in li[s..e].iter().zip(&lv[s..e]) {
                        let j = j as usize;
                        val[j] -= a * xi;
                        bits[j >> 6] |= 1u64 << (j & 63);
                    }
                }
            }
        }
        std::mem::swap(&mut x.idx, &mut ws.list);
        x.sparse = true;
        self.record(ws, BL, x.idx.len());
    }

    // -----------------------------------------------------------------------
    // Forrest–Tomlin update

    /// Replace the basis column at position `p` by the column passed to the
    /// last [`ftran_for_update`](Self::ftran_for_update). On error nothing changes.
    pub(crate) fn update(&mut self, p: usize) -> Result<(), UpdateError> {
        if !self.have_spike {
            return Err(UpdateError::NoColumn);
        }
        let alpha_p = self.alpha.val[p];
        self.update_with_alpha(p, alpha_p)
    }

    /// Replace basis column `p` by the column whose [`ftran_ws`](Self::ftran_ws)
    /// produced `spike` (and the result `alpha_p` at position `p`).
    pub(crate) fn update_with_spike(&mut self, p: usize, spike: &SparseVec, alpha_p: f64) -> Result<(), UpdateError> {
        copy_vec(&mut self.spike, spike);
        self.have_spike = true;
        let r = self.update_with_alpha(p, alpha_p);
        if r.is_err() {
            self.have_spike = false;
            self.spike.clear();
        }
        r
    }

    /// As [`update`](Self::update), with the caller supplying `alpha_p`, the
    /// `p`-th entry of the `ftran_for_update` result.
    pub(crate) fn update_with_alpha(&mut self, p: usize, alpha_p: f64) -> Result<(), UpdateError> {
        if !self.have_spike {
            return Err(UpdateError::NoColumn);
        }
        let t = self.label_of_col[p];
        let drop = self.params.drop_tol;

        // Row t of U must be eliminated using the rows after it in pivot order:
        // mu^T U[after t, after t] = U[t, after t]  (sparse, ordered by a heap).
        let r_mark = self.r.idx.len();
        {
            let ur = &self.ur;
            let v = &mut self.upd_v;
            let heap = &mut self.heap;
            heap.clear();
            for q in ur.range(t) {
                let j = ur.idx[q] as usize;
                v[j] = ur.val[q];
                heap.push(Reverse(self.u_pos[j]));
            }
            while let Some(Reverse(pos)) = heap.pop() {
                let j = self.u_order[pos];
                let vj = v[j];
                v[j] = 0.0;
                if vj.abs() <= drop {
                    continue;
                }
                let mu = vj / self.diag[j];
                self.r.idx.push(j as u32);
                self.r.val.push(mu);
                for q in ur.range(j) {
                    let k = ur.idx[q] as usize;
                    let old = v[k];
                    if old == 0.0 {
                        heap.push(Reverse(self.u_pos[k]));
                    }
                    let new = old - mu * ur.val[q];
                    v[k] = if new == 0.0 { TINY } else { new };
                }
            }
        }
        let mut d_new = self.spike.val[t];
        for q in r_mark..self.r.idx.len() {
            d_new -= self.r.val[q] * self.spike.val[self.r.idx[q] as usize];
        }
        let d_old = self.diag[t];
        let expect = alpha_p * d_old;
        let scale = d_new.abs().max(expect.abs());
        let err = if scale <= self.params.pivot_tol * d_old.abs().max(1.0) || d_new == 0.0 {
            Some(UpdateError::ZeroPivot)
        } else {
            let rel_err = (d_new - expect).abs() / scale;
            (rel_err > self.params.update_tol).then_some(UpdateError::Unstable { rel_err })
        };
        if let Some(e) = err {
            self.r.idx.truncate(r_mark);
            self.r.val.truncate(r_mark);
            return Err(e);
        }

        // Remove old column t and row t of U from both copies.
        let mut removed = 0;
        for q in self.uc.range(t) {
            let i = self.uc.idx[q] as usize;
            self.ur.remove_idx(i, t);
            removed += 1;
        }
        self.uc.clear(t);
        for q in self.ur.range(t) {
            let j = self.ur.idx[q] as usize;
            self.uc.remove_idx(j, t);
            removed += 1;
        }
        self.ur.clear(t);

        // Insert the spike as the new column t (all other labels now precede t).
        let spike = &self.spike;
        let mut cnt = 0;
        let mut add = |i: usize, s: f64, uc: &mut Pool, ur: &mut Pool| {
            if i != t && s.abs() > drop {
                uc.ensure(t, 1);
                uc.push(t, i, s);
                ur.ensure(i, 1);
                ur.push(i, t, s);
                cnt += 1;
            }
        };
        if spike.sparse {
            for &i in &spike.idx {
                add(i, spike.val[i], &mut self.uc, &mut self.ur);
            }
        } else {
            for (i, &s) in spike.val.iter().enumerate() {
                add(i, s, &mut self.uc, &mut self.ur);
            }
        }
        self.u_nnz = self.u_nnz + cnt - removed;
        self.diag[t] = d_new;
        let pos = self.u_pos[t];
        self.u_order[pos] = NONE;
        self.u_pos[t] = self.u_order.len();
        self.u_order.push(t);
        self.r.close(t);

        self.num_updates += 1;
        self.have_spike = false;
        self.spike.clear();
        self.alpha.clear();
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Hyper,
    Bits,
    Dense,
}

#[derive(Clone, Copy)]
enum Perm {
    RowToLabel,
    LabelToCol,
    ColToLabel,
    LabelToRow,
}

/// Copy `src` into `dst` (same dimension), clearing `dst` first.
fn copy_vec(dst: &mut SparseVec, src: &SparseVec) {
    dst.clear();
    if src.sparse {
        for &i in &src.idx {
            dst.val[i] = src.val[i];
        }
        dst.idx.extend_from_slice(&src.idx);
    } else {
        dst.val.copy_from_slice(&src.val);
        dst.sparse = false;
    }
}

/// `x[map[i]] <- x[i]` using `scratch` (all zero, same dimension) as the
/// target buffer; requires `idx` to be duplicate-free when sparse.
fn permute(x: &mut SparseVec, map: &[usize], scratch: &mut SparseVec) {
    if x.sparse && x.idx.len() * 2 >= x.val.len() {
        // dense scatter, index list mapped
        for (i, &v) in x.val.iter().enumerate() {
            scratch.val[map[i]] = v;
        }
        std::mem::swap(&mut x.val, &mut scratch.val);
        scratch.val.fill(0.0);
        for i in x.idx.iter_mut() {
            *i = map[*i];
        }
    } else if x.sparse {
        for k in 0..x.idx.len() {
            let i = x.idx[k];
            let j = map[i];
            scratch.val[j] = x.val[i];
            x.val[i] = 0.0;
            x.idx[k] = j;
        }
        std::mem::swap(&mut x.val, &mut scratch.val);
    } else {
        for (i, &v) in x.val.iter().enumerate() {
            scratch.val[map[i]] = v;
        }
        std::mem::swap(&mut x.val, &mut scratch.val);
        scratch.val.fill(0.0);
    }
}

/// Solve step of an L (or row-wise L) eta: entry `j` is final; drop it if
/// negligible, else record it and eliminate it from the entries `idx`.
#[inline(always)]
fn eta_visit(val: &mut [f64], j: usize, out: &mut Vec<usize>, idx: &[u32], vals: &[f64], drop: f64) {
    let xj = val[j];
    if xj.abs() <= drop {
        val[j] = 0.0;
        return;
    }
    out.push(j);
    for (&i, &a) in idx.iter().zip(vals) {
        val[i as usize] -= a * xj;
    }
}

/// Solve step of a triangular factor stored as lines of `pool` (columns of
/// U for FTRAN, rows for BTRAN) with diagonal `d`.
#[inline(always)]
fn tri_visit(val: &mut [f64], j: usize, out: &mut Vec<usize>, pool: &Pool, d: f64, drop: f64) {
    let xj = val[j] / d;
    if xj.abs() <= drop {
        val[j] = 0.0;
        return;
    }
    val[j] = xj;
    out.push(j);
    let r = pool.range(j);
    for (&i, &a) in pool.idx[r.clone()].iter().zip(&pool.val[r]) {
        val[i as usize] -= a * xj;
    }
}

/// Depth-first reach of `roots` in the graph whose node `j` has children
/// `adj[range(j).0..range(j).1]`. `out` receives the reached nodes in
/// postorder, so iterating it backwards is a topological order.
#[inline]
fn reach<F: Fn(usize) -> (usize, usize)>(
    roots: &[usize],
    range: F,
    adj: &[u32],
    mark: &mut [bool],
    stack: &mut Vec<(usize, usize, usize)>,
    out: &mut Vec<usize>,
) {
    out.clear();
    for &root in roots {
        if mark[root] {
            continue;
        }
        mark[root] = true;
        let (b, e) = range(root);
        stack.push((root, b, e));
        while let Some(top) = stack.last_mut() {
            if top.1 < top.2 {
                let child = adj[top.1] as usize;
                top.1 += 1;
                if !mark[child] {
                    mark[child] = true;
                    let (b, e) = range(child);
                    stack.push((child, b, e));
                }
            } else {
                out.push(top.0);
                stack.pop();
            }
        }
    }
    for &j in out.iter() {
        mark[j] = false;
    }
}
