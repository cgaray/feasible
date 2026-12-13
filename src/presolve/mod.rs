//! LP/MIP presolve with primal, dual and basis postsolve.
//!
//! Reductions (applied repeatedly until nothing changes):
//! * empty rows and redundant rows (activity bounds within the row bounds),
//! * empty and fixed columns,
//! * singleton rows, turned into column bounds,
//! * (implied) free column singletons, substituted out together with their
//!   row (continuous columns only; an inequality row is first turned into an
//!   equality at the bound the objective drives it to),
//! * doubleton equations `a x_j + b x_k = c`, eliminating `x_k` (continuous
//!   columns only),
//! * dominated columns: dual fixing, and bounds on the duals propagated over
//!   the dual constraints of all continuous columns with an infinite bound
//!   (a column whose reduced cost then has a fixed sign sits at a bound),
//! * forcing rows (activity bound equal to a row bound fixes all columns),
//! * parallel columns `A_k = lambda A_j`: merged into one column when the
//!   costs are proportional (continuous columns only), otherwise one of them
//!   is dominated and fixed at a bound when the other has an infinite bound,
//! * parallel rows `a_k = lambda a_i`, merged into one row with the
//!   intersection of the bounds,
//! * linearly dependent equality rows (sparse Gaussian elimination under a
//!   work budget), removed,
//! * aggregation: a continuous column implied free (by any of its rows) is
//!   substituted out of its other rows through an equality row, candidates
//!   in Markowitz order, with a threshold pivot test and a limit on the net
//!   change in non-zeros (counting overlaps and cancellations exactly),
//! * non-zero cancellation: a multiple of an equality row is added to a row
//!   sharing much of its support when that removes more entries than it adds.
//!
//! Every reduction is recorded as an [`Op`]; postsolve undoes them in reverse
//! order and restores primal values, duals and a basis (with the right
//! number of basic variables) of the problem before the reduction.
//!
//! `FEASIBLE_DEBUG` prints reduction counts and timings;
//! `FEASIBLE_PRESOLVE_OFF` switches rules off for testing (see `Work::off`).
//!
//! References: E. D. Andersen and K. D. Andersen, "Presolving in linear
//! programming", Mathematical Programming 71 (1995); E. D. Andersen,
//! "Finding all linearly dependent rows in large-scale linear programming",
//! Optimization Methods and Software 6 (1995); J. Gondzio, "Presolve
//! analysis of linear programs prior to applying an interior point method",
//! INFORMS J. Computing 9 (1997); T. Achterberg, R. E. Bixby, Z. Gu,
//! E. Rothberg and D. Weninger, "Presolve reductions in mixed integer
//! programming", INFORMS J. Computing 32 (2020); S. F. Chang and
//! S. T. McCormick, "A hierarchical algorithm for making sparse matrices
//! sparser", Mathematical Programming 56 (1992).
//!
//! If presolve detects infeasibility or unboundedness it gives up, and the
//! original model is solved instead, so that such outcomes are always
//! established (and certified) by the simplex engine.

mod activity;
pub(crate) mod mip;
mod postsolve;

use crate::problem::{Names, Problem, Sense};
use crate::solution::BasisStatus as St;
use activity::{RowSum, bounds_implied};

const FEAS_TOL: f64 = 1e-9;
const INT_TOL: f64 = 1e-6;
const ZERO_TOL: f64 = 1e-12;
const EXACT_INT_MAX: f64 = 1e9;

fn is_exact_int(v: f64) -> bool {
    is_exact_int_scaled(v, 1.0)
}

pub(crate) fn is_exact_int_scaled(v: f64, scale: f64) -> bool {
    if !v.is_finite() || v.abs() > EXACT_INT_MAX {
        return false;
    }
    let err = (v - v.round()).abs();
    if scale.is_finite() { err * scale.max(1.0) <= ZERO_TOL } else { err == 0.0 }
}

struct AggCfg {
    max_row: usize,
    max_fill: i64,
    min_piv: f64,
    max_col: usize,
}

impl AggCfg {
    fn from_env() -> Self {
        let params: Vec<f64> =
            std::env::var("FEASIBLE_AGG").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_default();
        Self {
            max_row: params.first().map_or(32, |&v| v as usize),
            max_fill: params.get(1).map_or(16, |&v| v as i64),
            min_piv: params.get(2).copied().unwrap_or(0.01),
            max_col: params.get(3).map_or(64, |&v| v as usize),
        }
    }
}

#[derive(Debug, Clone)]
enum Op {
    /// Row removed with zero dual and basic status.
    DropRow { i: usize },
    /// Equality row linearly dependent on the remaining equality rows
    /// (consistent right-hand side): removed with zero dual, basic.
    DependentRow { i: usize },
    /// Column fixed at `v` and removed.
    FixCol { j: usize, v: f64, status: St },
    /// Singleton row `a x_j` in `[rl, ru]` turned into bounds on `x_j`.
    /// `col` is column `j` (entries and internal cost) when the row was removed.
    SingletonRow { i: usize, j: usize, a: f64, rl: f64, ru: f64, before: (f64, f64), after: (f64, f64), col: Snapshot },
    /// Free column `j` substituted out of row `i` (an equality at `b` in the
    /// reduced problem, with status `row_stat`): `x_j = (b - sum_k a_k x_k) / a`.
    FreeColSingleton { i: usize, j: usize, a: f64, b: f64, cj: f64, rest: Vec<(usize, f64)>, row_stat: St },
    /// Doubleton equation `a x_j + b x_k = c` (row `i`) used to eliminate
    /// `x_k`; `before`/`after` are the bounds of `x_j`, `kb` those of `x_k`.
    /// `colj`/`colk` are the two columns before the substitution.
    Doubleton {
        i: usize,
        j: usize,
        k: usize,
        a: f64,
        b: f64,
        c: f64,
        before: (f64, f64),
        after: (f64, f64),
        kb: (f64, f64),
        colj: Snapshot,
        colk: Snapshot,
    },
    /// Column `j`, implied free by equality row `i` (`a x_j + rest = b`), is
    /// substituted out of its other rows; `col` is its snapshot.
    Aggregate { i: usize, j: usize, a: f64, b: f64, rest: Vec<(usize, f64)>, col: Snapshot },
    /// Column `k = lambda * column j` (same cost ratio) merged into `j`:
    /// the new `x_j` stands for `x_j + lambda x_k`; `bj`/`bk` are the original
    /// bounds of the two columns.
    DupCol { j: usize, k: usize, lambda: f64, bj: (f64, f64), bk: (f64, f64) },
    /// Forcing row `i`: its minimum (`at_upper`: activity forced to the row
    /// upper bound) or maximum activity equals a row bound, fixing every
    /// column `(j, a_ij, value, status, column snapshot)`.
    ForcingRow { i: usize, at_upper: bool, rl: f64, ru: f64, cols: Vec<(usize, f64, f64, St, Snapshot)> },
    /// Row `k = lambda * row i` merged into row `i`; `bi` / `bk` are the
    /// bounds of the two rows before the merge (`bk` in row `k`'s scale).
    ParallelRow { i: usize, k: usize, lambda: f64, bi: (f64, f64), bk: (f64, f64) },
    /// Row `r` replaced by `r - s q` for an equality row `q` (non-zero
    /// cancellation): the duals map back as `y_q -= s y_r`.
    Sparsify { q: usize, r: usize, s: f64 },
}

impl Op {
    fn name(&self) -> &'static str {
        match self {
            Op::DropRow { .. } => "DropRow",
            Op::DependentRow { .. } => "DependentRow",
            Op::FixCol { .. } => "FixCol",
            Op::SingletonRow { .. } => "SingletonRow",
            Op::FreeColSingleton { .. } => "FreeColSingleton",
            Op::Doubleton { .. } => "Doubleton",
            Op::Aggregate { .. } => "Aggregate",
            Op::DupCol { .. } => "DupCol",
            Op::ForcingRow { .. } => "ForcingRow",
            Op::ParallelRow { .. } => "ParallelRow",
            Op::Sparsify { .. } => "Sparsify",
        }
    }
}

/// A column as it was when a reduction was applied: its entries and its
/// (internal, minimization-sense) cost. Reduced costs during postsolve must
/// be computed on the problem as it was at that point.
#[derive(Debug, Clone)]
struct Snapshot {
    entries: Vec<(usize, f64)>,
    cost: f64,
}

/// Result of presolving a model.
pub(crate) struct Presolved {
    /// The reduced model.
    pub model: Problem,
    /// Original index of each reduced row / column.
    pub(crate) row_map: Vec<usize>,
    pub(crate) col_map: Vec<usize>,
    ops: Vec<Op>,
    m: usize,
    n: usize,
}

/// Postsolved solution in terms of the original model.
pub(crate) struct Restored {
    pub x: Vec<f64>,
    pub duals: Option<Vec<f64>>,
    pub reduced_costs: Option<Vec<f64>>,
    pub basis: Option<(Vec<St>, Vec<St>)>,
}

struct Work {
    /// Rules switched off (`FEASIBLE_PRESOLVE_OFF` bit mask, for testing):
    /// 1 parallel rows, 2 dependent equations, 4 dual bound propagation,
    /// 8 parallel column dominance, 16 non-zero cancellation.
    off: u32,
    /// Time spent per rule group (debug statistics) and passes run.
    times: [f64; 8],
    passes: usize,
    /// Rows to compact once the running rule ends (see `with_stale_rows`).
    stale_rows: Option<Vec<usize>>,
    /// The last aggregator call found (almost) nothing.
    agg_idle: bool,
    agg_cfg: AggCfg,
    rows: Vec<Vec<(usize, f64)>>,
    cols: Vec<Vec<(usize, f64)>>,
    row_alive: Vec<bool>,
    col_alive: Vec<bool>,
    rl: Vec<f64>,
    ru: Vec<f64>,
    cl: Vec<f64>,
    cu: Vec<f64>,
    c: Vec<f64>,
    integer: Vec<bool>,
    offset: crate::accum::Sum,
    ops: Vec<Op>,
    /// Depth-1 implied column bounds computed from explicit bounds (used only
    /// for cycle-free `implied_free_by` checks; never modifies explicit bounds).
    imp_lb: Vec<f64>,
    imp_ub: Vec<f64>,
    imp_l_src: Vec<usize>,
    imp_u_src: Vec<usize>,
    row_dirty: Vec<bool>,
}

/// Presolve failed because the model was found infeasible or unbounded.
pub(crate) struct Abandon;

impl Work {
    fn remove_row(&mut self, i: usize) {
        for &(j, _) in &self.rows[i] {
            self.cols[j].retain(|&(r, _)| r != i);
        }
        self.rows[i].clear();
        self.row_alive[i] = false;
        self.row_dirty[i] = true;
    }

    fn remove_col(&mut self, j: usize) {
        for &(i, _) in &self.cols[j] {
            match &mut self.stale_rows {
                Some(stale) => stale.push(i),
                None => self.rows[i].retain(|&(k, _)| k != j),
            }
            self.row_dirty[i] = true;
        }
        self.cols[j].clear();
        self.col_alive[j] = false;
    }

    /// Run `f` with the removal of columns from their rows put off to the
    /// end: each row touched is then compacted once, so removing many
    /// columns of one long row costs linear time. Until then a row may hold
    /// removed columns, so `f` must skip entries whose column is not alive.
    fn with_stale_rows<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        self.stale_rows = Some(Vec::new());
        let out = f(self);
        let mut stale = self.stale_rows.take().unwrap_or_default();
        stale.sort_unstable();
        stale.dedup();
        for i in stale {
            let alive = &self.col_alive;
            self.rows[i].retain(|&(k, _)| alive[k]);
        }
        out
    }

    /// Eliminate fixed inputs together. Shifting a row one column at a
    /// time can erase the original bound before large terms cancel.
    fn fixed_inputs(&mut self) -> Option<()> {
        if !self.cl.iter().zip(&self.cu).any(|(l, u)| l == u) {
            return Some(());
        }
        let mut shifts = vec![crate::accum::Sum::default(); self.rows.len()];
        self.with_stale_rows(|w| {
            for j in 0..w.cols.len() {
                let v = w.cl[j];
                if v != w.cu[j] {
                    continue;
                }
                for &(i, a) in &w.cols[j] {
                    shifts[i].product(a, v);
                }
                w.offset.product(w.c[j], v);
                w.ops.push(Op::FixCol { j, v, status: St::Fixed });
                w.remove_col(j);
            }
        });
        for (i, shift) in shifts.iter().enumerate() {
            self.rl[i] = shift.shift(self.rl[i]);
            self.ru[i] = shift.shift(self.ru[i]);
            if self.rl[i].is_nan() || self.ru[i].is_nan() {
                return None;
            }
        }
        Some(())
    }

    /// Fix column `j` at `v`: move its contribution into the row bounds.
    fn fix_col(&mut self, j: usize, v: f64, status: St) {
        for &(i, a) in &self.cols[j] {
            self.rl[i] -= a * v;
            self.ru[i] -= a * v;
        }
        self.offset.product(self.c[j], v);
        self.ops.push(Op::FixCol { j, v, status });
        self.remove_col(j);
    }

    /// Bound the duals and fix columns whose reduced cost is then strictly
    /// positive (at lower bound) or negative (at upper bound) in every dual
    /// feasible solution (minimization sense). Dual bounds start from the
    /// row types (`<=` rows have `y <= 0`, `>=` rows `y >= 0`) and are
    /// propagated over the dual constraints of the continuous columns
    /// (`c_j - a_j^T y >= 0` if `u_j = inf`, `<= 0` if `l_j = -inf`) exactly
    /// like primal bound propagation (Andersen & Andersen 1995, Sec. 3.3;
    /// Achterberg et al. 2020, Sec. 4.4). Integer columns are not used as
    /// supports (their dual constraints do not hold for the MIP), but may be
    /// fixed: with the other integers at their values in an optimal MIP
    /// solution, the remaining LP fixes the column at its (integral) bound.
    fn dual_bound_domination(&mut self) -> Result<bool, Abandon> {
        let m = self.rows.len();
        let inf = f64::INFINITY;
        let mut ylo = vec![-inf; m];
        let mut yhi = vec![inf; m];
        for i in 0..m {
            if !self.row_alive[i] {
                continue;
            }
            // the row variable is at its upper bound (y <= 0) or lower (y >= 0)
            if self.rl[i] == -inf {
                yhi[i] = 0.0;
            }
            if self.ru[i] == inf {
                ylo[i] = 0.0;
            }
        }
        // dual bounds beyond this magnitude are not trusted (round-off)
        const YMAX: f64 = 1e7;
        let support: Vec<usize> = (0..self.cols.len())
            .filter(|&j| {
                self.col_alive[j]
                    && !self.integer[j]
                    && !self.cols[j].is_empty()
                    && self.cl[j] < self.cu[j]
                    && (self.cl[j] == -inf || self.cu[j] == inf)
            })
            .collect();
        // columns whose dual constraint tightened a bound: they are the
        // exchange directions behind every fixing below, so they are not fixed
        // themselves (two such columns supporting each other would otherwise
        // both be fixed when the problem is unbounded)
        let mut used = vec![false; self.cols.len()];
        for _round in 0..if self.off & 4 != 0 { 0 } else { 4 } {
            let mut tightened = 0usize;
            for &j in &support {
                let c = self.c[j];
                // a^T y <= c (u = inf) and/or a^T y >= c (l = -inf)
                for upper in [true, false] {
                    if (upper && self.cu[j] != inf) || (!upper && self.cl[j] != -inf) {
                        continue;
                    }
                    // with s = +1 for `<=`: s a^T y <= s c; min activity of s a^T y
                    let s = if upper { 1.0 } else { -1.0 };
                    let (mut act, mut ninf, mut mag) = (0.0, 0usize, c.abs());
                    for &(i, a) in &self.cols[j] {
                        let a = s * a;
                        let b = if a > 0.0 { ylo[i] } else { yhi[i] };
                        if b.is_finite() {
                            act += a * b;
                            mag += (a * b).abs();
                        } else {
                            ninf += 1;
                        }
                    }
                    if ninf > 1 {
                        continue;
                    }
                    for &(i, a) in &self.cols[j] {
                        let a = s * a;
                        let b = if a > 0.0 { ylo[i] } else { yhi[i] };
                        let rest = if b.is_finite() {
                            if ninf > 0 {
                                continue;
                            }
                            act - a * b
                        } else {
                            act
                        };
                        // a y_i <= s c - rest
                        let v = (s * c - rest) / a;
                        if !v.is_finite() || v.abs() > YMAX {
                            continue;
                        }
                        let slack = 1e-9 * (1.0 + mag / a.abs());
                        if a > 0.0 {
                            let nv = v + slack;
                            if nv < yhi[i] - 1e-7 * (1.0 + nv.abs()) {
                                yhi[i] = nv;
                                tightened += 1;
                                used[j] = true;
                            }
                        } else {
                            let nv = v - slack;
                            if nv > ylo[i] + 1e-7 * (1.0 + nv.abs()) {
                                ylo[i] = nv;
                                tightened += 1;
                                used[j] = true;
                            }
                        }
                    }
                }
            }
            if tightened == 0 {
                break;
            }
        }
        if (0..m).any(|i| ylo[i] > yhi[i] + 1e-9 * (1.0 + ylo[i].abs())) {
            // the dual is infeasible: the problem is unbounded or infeasible
            return Ok(false);
        }
        let mut changed = false;
        for j in 0..self.cols.len() {
            if !self.col_alive[j] || self.cols[j].is_empty() || self.cl[j] == self.cu[j] || used[j] {
                continue;
            }
            // range of d_j = c_j - sum a_ij y_i
            let (mut dmin, mut dmax) = (self.c[j], self.c[j]);
            let mut mag = self.c[j].abs();
            for &(i, a) in &self.cols[j] {
                let (lo, hi) = (ylo[i], yhi[i]);
                if a > 0.0 {
                    dmin -= a * hi;
                    dmax -= a * lo;
                } else {
                    dmin -= a * lo;
                    dmax -= a * hi;
                }
                for b in [lo, hi] {
                    if b.is_finite() {
                        mag += (a * b).abs();
                    }
                }
            }
            let tol = 1e-9 * (1.0 + self.c[j].abs()) + 1e-12 * mag;
            let (l, u) = self.round_int(j, self.cl[j], self.cu[j]);
            if l > u {
                return Err(Abandon);
            }
            if dmin > tol && l.is_finite() {
                self.fix_col(j, l, St::AtLower);
                changed = true;
            } else if dmax < -tol && u.is_finite() {
                self.fix_col(j, u, St::AtUpper);
                changed = true;
            }
        }
        Ok(changed)
    }

    /// Substitute continuous columns implied free by an equality row out of
    /// their other rows (Achterberg et al. 2020, Sec. 4.5).
    ///
    /// Candidates `(i, j)` are processed in increasing Markowitz order
    /// `(|row i| - 1) (|col j| - 1)`, re-queued when that changed. A pivot
    /// must pass a threshold test against the largest entry of its row or
    /// of its column, and the substitution must not add more than
    /// `max_fill` non-zeros net: entries of row `i` that appear in another
    /// row of `x_j`, or cancel there, cost nothing (counted exactly).
    /// Returns the number of substitutions.
    fn aggregate(&mut self) -> usize {
        use std::cmp::Reverse;
        let AggCfg { max_row, max_fill, min_piv, max_col } = self.agg_cfg;
        let n = self.cols.len();
        let markowitz = |w: &Work, i: usize, j: usize| (w.rows[i].len() - 1) * (w.cols[j].len() - 1);
        let mut heap = std::collections::BinaryHeap::new();
        let can_int_agg = |w: &Work, i: usize, j: usize| -> bool {
            let Some(&(_, a)) = w.rows[i].iter().find(|e| e.0 == j) else { return false };
            if a.abs() < FEAS_TOL || !is_exact_int(w.rl[i] / a) {
                return false;
            }
            w.rows[i]
                .iter()
                .all(|&(k, ak)| k == j || (w.integer[k] && is_exact_int_scaled(ak / a, w.cl[k].abs().max(w.cu[k].abs()))))
        };
        let push_row = |w: &Work, heap: &mut std::collections::BinaryHeap<Reverse<(usize, usize, usize)>>, i: usize| {
            if !w.row_alive[i] || w.rl[i] != w.ru[i] || w.rows[i].len() < 2 || w.rows[i].len() > max_row {
                return;
            }
            for &(j, _) in &w.rows[i] {
                let len = w.cols[j].len();
                if len >= 2 && len <= max_col && (!w.integer[j] || can_int_agg(w, i, j)) {
                    heap.push(Reverse((markowitz(w, i, j), i, j)));
                }
            }
        };
        for i in 0..self.rows.len() {
            push_row(self, &mut heap, i);
        }
        let mut val = vec![0.0f64; n];
        // implied freeness of a column (over all its rows, so independent of
        // the pivot row); reset when one of its rows changes
        let mut free: Vec<Option<bool>> = vec![None; n];
        let mut subs = 0;
        // work limit (exact fill counts) proportional to the problem size
        let nnz: usize = self.rows.iter().map(|r| r.len()).sum();
        let mut budget: i64 = 20 * nnz as i64 + 100_000;
        while let Some(Reverse((score, i, j))) = heap.pop() {
            if budget <= 0 {
                break;
            }
            if !self.row_alive[i] || !self.col_alive[j] || self.rl[i] != self.ru[i] {
                continue;
            }
            let (rlen, clen) = (self.rows[i].len(), self.cols[j].len());
            if rlen < 2 || rlen > max_row || clen < 2 || clen > max_col {
                continue;
            }
            let now = markowitz(self, i, j);
            if now != score {
                heap.push(Reverse((now, i, j)));
                continue;
            }
            if free[j] == Some(false) {
                continue;
            }
            let Some(&(_, a)) = self.rows[i].iter().find(|e| e.0 == j) else { continue };
            if self.integer[j] && !can_int_agg(self, i, j) {
                continue;
            }
            // threshold pivoting: large relative to its row or its column
            let rmax = self.rows[i].iter().fold(0.0f64, |m, e| m.max(e.1.abs()));
            let cmax = self.cols[j].iter().fold(0.0f64, |m, e| m.max(e.1.abs()));
            if a.abs() < min_piv * rmax && a.abs() < min_piv * cmax {
                continue;
            }
            let fill_lim = if self.integer[j] { max_fill.min(4) } else { max_fill };
            // net change in non-zeros: the bound without overlaps first, the
            // exact count (overlaps and cancellations) only when needed
            let removed = (rlen + clen - 1) as i64;
            let mut fill = (clen as i64 - 1) * (rlen as i64 - 1) - removed;
            if fill > fill_lim {
                let work: usize = self.cols[j].iter().map(|&(r, _)| self.rows[r].len()).sum();
                budget -= (work + rlen) as i64;
                if work > 4096 {
                    continue;
                }
                for &(k, v) in &self.rows[i] {
                    val[k] = v;
                }
                fill = -removed;
                for &(r, arj) in &self.cols[j] {
                    if r == i {
                        continue;
                    }
                    let f = arj / a;
                    let mut added = rlen as i64 - 1;
                    for &(k, ark) in &self.rows[r] {
                        let v = val[k];
                        if k == j || v == 0.0 {
                            continue;
                        }
                        added -= 1;
                        // same drop rule as `add_coef`
                        let d = -f * v;
                        if (ark + d).abs() <= 1e-12 * (1.0 + d.abs()) {
                            added -= 1;
                        }
                    }
                    fill += added;
                }
                for &(k, _) in &self.rows[i] {
                    val[k] = 0.0;
                }
            }
            if fill > fill_lim {
                continue;
            }
            let is_free = *free[j].get_or_insert_with(|| self.implied_free_by(j, i, a));
            if !is_free {
                continue;
            }
            let b = self.rl[i];
            let rest: Vec<(usize, f64)> = self.rows[i].iter().copied().filter(|&(k, _)| k != j).collect();
            let col = Snapshot { entries: self.cols[j].clone(), cost: self.c[j] };
            // substitute x_j = (b - sum rest) / a into the other rows of x_j
            let others: Vec<(usize, f64)> = self.cols[j].iter().copied().filter(|&(r, _)| r != i).collect();
            for &(r, arj) in &others {
                let f = arj / a;
                self.rl[r] -= f * b;
                self.ru[r] -= f * b;
                for &(k, aik) in &rest {
                    self.add_coef(r, k, -f * aik);
                }
            }
            let cj = self.c[j];
            for &(k, aik) in &rest {
                self.c[k] -= cj * aik / a;
            }
            self.offset.product(cj, b / a);
            // row i no longer bounds the columns it contained
            for &(k, _) in &rest {
                free[k] = None;
            }
            self.ops.push(Op::Aggregate { i, j, a, b, rest, col });
            self.remove_row(i);
            self.remove_col(j);
            // the modified rows offer new (cheaper or newly filled) candidates
            for &(r, _) in &others {
                for &(k, _) in &self.rows[r] {
                    free[k] = None;
                }
                push_row(self, &mut heap, r);
            }
            subs += 1;
        }
        subs
    }

    fn run_aggregate(&mut self) -> bool {
        self.refresh_implied_bounds();
        let subs = self.aggregate();
        self.agg_idle = subs < 16;
        subs > 0
    }

    /// Generalized two-column dominance (Achterberg et al. 2020, Sec. 5.1):
    /// if column `j` has `cu[j] = +inf` (resp. `cl[j] = -inf`) and `c_k >= c_j`
    /// (resp. `c_k <= c_j`) with `a_ij <= a_ik` on `<=` rows, `a_ij >= a_ik` on
    /// `>=` rows, and `a_ij == a_ik` on equality/ranged rows (reversed for `-inf`),
    /// then any feasible solution can shift `x_k` to its finite bound `cl[k]`
    /// (resp. `cu[k]`) and absorb the delta into `x_j` without hurting feasibility
    /// or objective, so `x_k` is fixed at that bound.
    fn dominated_columns(&mut self) -> Result<bool, Abandon> {
        if self.off & 8 != 0 {
            return Ok(false);
        }
        let m = self.rows.len();
        let n = self.cols.len();
        let inf = f64::INFINITY;
        let mut val = vec![0.0f64; m];
        let mut req_stamp = vec![0u32; m];
        let mut cur_stamp = 0u32;
        let mut budget: i64 = 2_000_000;
        let mut changed = false;

        for j in 0..n {
            if budget <= 0 {
                break;
            }
            if !self.col_alive[j] || self.cols[j].is_empty() || self.cols[j].len() > 32 || self.cl[j] == self.cu[j] {
                continue;
            }
            let inf_up = self.cu[j] == inf;
            let inf_lo = self.cl[j] == -inf;
            if !inf_up && !inf_lo {
                continue;
            }
            for &(i, aj) in &self.cols[j] {
                val[i] = aj;
            }
            for up in [true, false] {
                if !self.col_alive[j] || budget <= 0 {
                    break;
                }
                if (up && !inf_up) || (!up && !inf_lo) {
                    continue;
                }
                cur_stamp = cur_stamp.wrapping_add(1);
                if cur_stamp == 0 {
                    req_stamp.fill(0);
                    cur_stamp = 1;
                }
                // Identify rows of `j` where `ak == 0` violates dominance, and pick
                // the shortest such row to enumerate candidate columns `k`.
                let mut n_req = 0usize;
                let mut piv_row = usize::MAX;
                let mut piv_len = usize::MAX;
                for &(i, aj) in &self.cols[j] {
                    let (rl, ru) = (self.rl[i], self.ru[i]);
                    let req = if rl.is_finite() && ru.is_finite() {
                        true
                    } else if rl == -inf && ru.is_finite() {
                        if up { aj > 0.0 } else { aj < 0.0 }
                    } else if ru == inf && rl.is_finite() {
                        if up { aj < 0.0 } else { aj > 0.0 }
                    } else {
                        false
                    };
                    if req {
                        req_stamp[i] = cur_stamp;
                        n_req += 1;
                        let rlen = self.rows[i].len();
                        if rlen < piv_len {
                            piv_len = rlen;
                            piv_row = i;
                        }
                    }
                }
                if n_req == 0 || piv_len > 64 {
                    continue;
                }
                let cands: Vec<usize> = self.rows[piv_row].iter().map(|&(k, _)| k).filter(|&k| k != j).collect();
                let cj = self.c[j];
                let int_j = self.integer[j];
                for k in cands {
                    if budget <= 0 {
                        break;
                    }
                    if !self.col_alive[k] || self.cl[k] == self.cu[k] || (int_j && !self.integer[k]) {
                        continue;
                    }
                    if up {
                        if !self.cl[k].is_finite() || self.c[k] < cj {
                            continue;
                        }
                    } else if !self.cu[k].is_finite() || self.c[k] > cj {
                        continue;
                    }
                    budget -= self.cols[k].len() as i64;
                    let mut hit_req = 0usize;
                    let mut ok = true;
                    for &(i, ak) in &self.cols[k] {
                        let aj = val[i];
                        let (rl, ru) = (self.rl[i], self.ru[i]);
                        let pass = if rl.is_finite() && ru.is_finite() {
                            aj != 0.0 && (aj - ak).abs() <= 1e-12 * aj.abs().max(ak.abs())
                        } else if rl == -inf && ru.is_finite() {
                            if up { aj <= ak } else { ak <= aj }
                        } else if ru == inf && rl.is_finite() {
                            if up { aj >= ak } else { ak >= aj }
                        } else {
                            true
                        };
                        if !pass {
                            ok = false;
                            break;
                        }
                        if req_stamp[i] == cur_stamp {
                            hit_req += 1;
                        }
                    }
                    if !ok || hit_req != n_req {
                        continue;
                    }
                    let (l, u) = self.round_int(k, self.cl[k], self.cu[k]);
                    if l > u {
                        for &(i, _) in &self.cols[j] {
                            val[i] = 0.0;
                        }
                        return Err(Abandon);
                    }
                    if up {
                        self.fix_col(k, l, St::AtLower);
                    } else {
                        self.fix_col(k, u, St::AtUpper);
                    }
                    changed = true;
                }
            }
            for &(i, _) in &self.cols[j] {
                val[i] = 0.0;
            }
        }
        Ok(changed)
    }

    /// Parallel columns `A_k = lambda A_j` (Andersen & Andersen 1995,
    /// Sec. 3.5; Achterberg et al. 2020, Sec. 5.2). With proportional costs
    /// two continuous columns are merged into one. Otherwise
    /// `d_k = (c_k - lambda c_j) + lambda d_j`: when the sign of `d_j` is
    /// known from the bounds of a continuous `x_j` (`d_j >= 0` if
    /// `u_j = inf`, `<= 0` if `l_j = -inf`), `x_k` is dominated and fixed at
    /// a bound (and symmetrically with the roles swapped).
    fn duplicate_columns(&mut self) -> Result<bool, Abandon> {
        use std::collections::HashMap;
        let n = self.cols.len();
        let mut groups: HashMap<Vec<(usize, i64)>, Vec<usize>> = HashMap::new();
        for j in 0..n {
            if !self.col_alive[j] || self.cols[j].is_empty() || self.cl[j] == self.cu[j] {
                continue;
            }
            self.cols[j].sort_unstable_by_key(|&(i, _)| i);
            let v0 = self.cols[j][0].1;
            // key: pattern with values normalized by the first entry (rounded)
            let key: Vec<(usize, i64)> = self.cols[j].iter().map(|&(i, v)| (i, ((v / v0) * 1e9).round() as i64)).collect();
            groups.entry(key).or_default().push(j);
        }
        let mut groups: Vec<Vec<usize>> = groups.into_values().filter(|g| g.len() > 1).collect();
        groups.sort_unstable();
        let inf = f64::INFINITY;
        let mut changed = false;
        for cols in groups {
            // `j` is the representative; it may be replaced when fixed
            let mut j = cols[0];
            for &k in &cols[1..] {
                if !self.col_alive[j] {
                    j = k;
                    continue;
                }
                if !self.col_alive[k] || self.cols[j].len() != self.cols[k].len() {
                    continue;
                }
                // exact check of proportionality
                let lambda = self.cols[k][0].1 / self.cols[j][0].1;
                if !lambda.is_finite() || lambda == 0.0 {
                    continue;
                }
                let ok = self.cols[j]
                    .iter()
                    .zip(&self.cols[k])
                    .all(|(a, b)| a.0 == b.0 && (b.1 - lambda * a.1).abs() <= 1e-12 * b.1.abs().max(1e-300));
                if !ok {
                    continue;
                }
                let delta = self.c[k] - lambda * self.c[j];
                let c_scale = self.c[k].abs().max((lambda * self.c[j]).abs());
                let dom_scale = self.cl[k].abs().max(self.cu[k].abs()).max(self.cl[j].abs()).max(self.cu[j].abs());
                let same_cost = delta.abs() <= 1e-12 * c_scale
                    && ((!dom_scale.is_finite() && delta == 0.0) || (dom_scale.is_finite() && delta.abs() * dom_scale <= 1e-12));
                if !same_cost {
                    if self.off & 8 != 0 {
                        continue;
                    }
                    let tol = 1e-9 * (1.0 + self.c[k].abs() + (lambda * self.c[j]).abs());
                    // sign of d_j (+1: d_j >= 0, -1: d_j <= 0, 0: unknown)
                    let dsign = |w: &Work, j: usize, k: usize, mu: f64| -> f64 {
                        if w.integer[j] && (!w.integer[k] || !is_exact_int(mu)) {
                            0.0
                        } else if w.cl[j] == -inf && w.cu[j] == inf {
                            2.0
                        } else if w.cu[j] == inf {
                            1.0
                        } else if w.cl[j] == -inf {
                            -1.0
                        } else {
                            0.0
                        }
                    };
                    // fix `k` given d_k = delta + mu d_j
                    let try_fix = |w: &mut Work, k: usize, j: usize, delta: f64, mu: f64| -> Result<bool, Abandon> {
                        let sj = dsign(w, j, k, mu);
                        let nonneg = sj == 2.0 || sj * mu > 0.0; // mu d_j >= 0
                        let nonpos = sj == 2.0 || sj * mu < 0.0;
                        let (l, u) = w.round_int(k, w.cl[k], w.cu[k]);
                        if l > u {
                            return Err(Abandon);
                        }
                        if delta > tol && nonneg && l.is_finite() {
                            w.fix_col(k, l, St::AtLower);
                            Ok(true)
                        } else if delta < -tol && nonpos && u.is_finite() {
                            w.fix_col(k, u, St::AtUpper);
                            Ok(true)
                        } else {
                            Ok(false)
                        }
                    };
                    if try_fix(self, k, j, delta, lambda)? {
                        changed = true;
                    } else if try_fix(self, j, k, -delta / lambda, 1.0 / lambda)? {
                        changed = true;
                        j = k;
                    }
                    continue;
                }
                if self.integer[j] != self.integer[k] || (self.integer[j] && (lambda.abs() - 1.0).abs() > 1e-12) {
                    continue;
                }
                let bj = (self.cl[j], self.cu[j]);
                let bk = (self.cl[k], self.cu[k]);
                let (kl, ku) = if lambda > 0.0 { (lambda * bk.0, lambda * bk.1) } else { (lambda * bk.1, lambda * bk.0) };
                let nl = bj.0 + kl;
                let nu = bj.1 + ku;
                // a free merged column must come from free columns, otherwise a
                // non-basic merged value cannot be split into non-basic parts
                let merged_free = !(nl.is_finite() || nu.is_finite());
                let parts_free = !(bj.0.is_finite() || bj.1.is_finite() || bk.0.is_finite() || bk.1.is_finite());
                if merged_free && !parts_free {
                    continue;
                }
                self.cl[j] = if nl.is_nan() { f64::NEG_INFINITY } else { nl };
                self.cu[j] = if nu.is_nan() { f64::INFINITY } else { nu };
                self.ops.push(Op::DupCol { j, k, lambda, bj, bk });
                self.remove_col(k);
                changed = true;
            }
        }
        Ok(changed)
    }

    /// Non-zero cancellation (Chang & McCormick 1992; Achterberg et al.
    /// 2020, Sec. 5.3): add `-s` times an equality row `q` to another row
    /// `r` (whose bounds shift by `-s b_q`) when that cancels more entries
    /// of `r` than it creates. `s` is chosen to cancel the entry of one of
    /// the two shortest columns of `q`; `|s| <= 1000`.
    fn sparsify(&mut self) -> bool {
        let n = self.cols.len();
        let m = self.rows.len();
        let mut val = vec![0.0f64; n];
        let mut seen = vec![usize::MAX; m];
        // work limit proportional to the size of the problem
        let nnz: usize = self.rows.iter().map(|r| r.len()).sum();
        let mut budget: i64 = 20 * nnz as i64 + 100_000;
        let mut changed = false;
        for q in 0..m {
            if budget <= 0 {
                break;
            }
            let len = self.rows[q].len();
            if !self.row_alive[q] || self.rl[q] != self.ru[q] || !(2..=64).contains(&len) {
                continue;
            }
            // the two shortest columns of q (pivot candidates)
            let mut keys: Vec<(usize, usize)> = self.rows[q].iter().map(|&(k, _)| (self.cols[k].len(), k)).collect();
            keys.sort_unstable();
            let (mut q_min, mut q_max) = (f64::INFINITY, 0.0f64);
            for &(k, v) in &self.rows[q] {
                val[k] = v;
                let a = v.abs();
                q_min = q_min.min(a);
                q_max = q_max.max(a);
            }
            if q_max > 1e4 * q_min {
                for &(k, _) in &self.rows[q] {
                    val[k] = 0.0;
                }
                continue;
            }
            let piv: Vec<usize> =
                keys.iter().take(2).filter(|&&(clen, k)| clen <= 200 && val[k].abs() >= 1e-2 * q_max).map(|e| e.1).collect();
            if piv.is_empty() {
                for &(k, _) in &self.rows[q] {
                    val[k] = 0.0;
                }
                continue;
            }
            let mut cand: Vec<usize> = Vec::new();
            for &k in &piv {
                for &(r, _) in &self.cols[k] {
                    if r != q && seen[r] != q {
                        seen[r] = q;
                        cand.push(r);
                    }
                }
            }
            let bq = self.rl[q];
            // Preserve the integer lattice. A fractional multiple can leave
            // a near-zero pivot in a later integer substitution.
            let integral = bq.fract() == 0.0 && self.rows[q].iter().all(|&(j, a)| self.integer[j] && a.fract() == 0.0);
            let mut q_entries: Option<Vec<(usize, f64)>> = None;
            for r in cand {
                if budget <= 0 {
                    break;
                }
                if !self.row_alive[r] {
                    continue;
                }
                let (mut r_min, mut r_max) = (f64::INFINITY, 0.0f64);
                for &(_, v) in &self.rows[r] {
                    let a = v.abs();
                    r_min = r_min.min(a);
                    r_max = r_max.max(a);
                }
                if r_max > 1e4 * r_min {
                    continue;
                }
                let mut best: Option<(f64, i64)> = None;
                budget -= self.rows[r].len() as i64;
                for &k in &piv {
                    let Some(&(_, ark)) = self.rows[r].iter().find(|e| e.0 == k) else { continue };
                    let s = ark / val[k];
                    if integral && s.fract() != 0.0 {
                        continue;
                    }
                    let sa = s.abs();
                    if !(0.1..=10.0).contains(&sa) || (r_max > 0.0 && (sa * q_max > 1e2 * r_max || sa * q_min < 1e-2 * r_min)) {
                        continue;
                    }
                    let (mut overlap, mut cancel) = (0i64, 0i64);
                    budget -= self.rows[r].len() as i64;
                    for &(j, arj) in &self.rows[r] {
                        let v = val[j];
                        if v == 0.0 {
                            continue;
                        }
                        overlap += 1;
                        // same drop rule as `add_coef`
                        let d = -s * v;
                        if (arj + d).abs() <= 1e-12 * (1.0 + d.abs()) {
                            cancel += 1;
                        }
                    }
                    let gain = cancel - (len as i64 - overlap);
                    if gain > 0 && best.is_none_or(|b| gain > b.1) {
                        best = Some((s, gain));
                    }
                }
                let Some((s, _)) = best else { continue };
                let entries = q_entries.get_or_insert_with(|| self.rows[q].clone());
                for &(k, v) in entries.iter() {
                    self.add_coef(r, k, -s * v);
                }
                self.rl[r] -= s * bq;
                self.ru[r] -= s * bq;
                self.ops.push(Op::Sparsify { q, r, s });
                changed = true;
            }
            for &(k, _) in &self.rows[q] {
                val[k] = 0.0;
            }
        }
        changed
    }

    /// Merge parallel rows `a_k = lambda a_i` into one row with the
    /// intersection of their bounds (Andersen & Andersen 1995, Sec. 4.3).
    fn parallel_rows(&mut self) -> Result<bool, Abandon> {
        use std::collections::HashMap;
        let mut groups: HashMap<Vec<(usize, i64)>, Vec<usize>> = HashMap::new();
        for i in 0..self.rows.len() {
            if !self.row_alive[i] || self.rows[i].len() < 2 {
                continue;
            }
            self.rows[i].sort_unstable_by_key(|&(j, _)| j);
            let v0 = self.rows[i][0].1;
            let key: Vec<(usize, i64)> = self.rows[i].iter().map(|&(j, v)| (j, ((v / v0) * 1e9).round() as i64)).collect();
            groups.entry(key).or_default().push(i);
        }
        let mut changed = false;
        let mut groups: Vec<Vec<usize>> = groups.into_values().filter(|g| g.len() > 1).collect();
        groups.sort_unstable();
        if self.off & 1 != 0 {
            return Ok(false);
        }
        for g in groups {
            // keep an equality row if there is one
            let i = g.iter().copied().find(|&r| self.rl[r] == self.ru[r]).unwrap_or(g[0]);
            for &k in &g {
                if k == i || !self.row_alive[k] || self.rows[k].len() != self.rows[i].len() {
                    continue;
                }
                let lambda = self.rows[k][0].1 / self.rows[i][0].1;
                let ok = self.rows[i]
                    .iter()
                    .zip(&self.rows[k])
                    .all(|(a, b)| a.0 == b.0 && (b.1 - lambda * a.1).abs() <= 1e-11 * b.1.abs().max(1e-300));
                if !ok {
                    continue;
                }
                let bi = (self.rl[i], self.ru[i]);
                let bk = (self.rl[k], self.ru[k]);
                let (ml, mu) = if lambda > 0.0 { (bk.0 / lambda, bk.1 / lambda) } else { (bk.1 / lambda, bk.0 / lambda) };
                let (mut l, mut u) = (bi.0.max(ml), bi.1.min(mu));
                let tol = FEAS_TOL * (1.0 + l.abs().min(u.abs()));
                if l > u + tol {
                    return Err(Abandon);
                }
                if l > u {
                    // equal within tolerance: keep row i's value if it is one side
                    if bi.0 == l || bi.1 == u { (l, u) = if bi.0 == l { (l, l) } else { (u, u) } } else { u = l }
                }
                self.rl[i] = l;
                self.ru[i] = u;
                self.ops.push(Op::ParallelRow { i, k, lambda, bi, bk });
                self.remove_row(k);
                changed = true;
            }
        }
        Ok(changed)
    }

    /// Remove equality rows that are linear combinations of other equality
    /// rows (Andersen 1995, "Finding all linearly dependent rows in
    /// large-scale linear programming"): row-wise sparse Gaussian
    /// elimination with threshold pivoting under a work budget. Rows whose
    /// right-hand side is inconsistent are kept (the simplex then reports
    /// infeasibility).
    fn dependent_equations(&mut self) -> bool {
        let n = self.cols.len();
        let mut eq: Vec<usize> =
            (0..self.rows.len()).filter(|&i| self.row_alive[i] && self.rl[i] == self.ru[i] && self.rows[i].len() >= 2).collect();
        if eq.len() < 2 || self.off & 2 != 0 {
            return false;
        }
        eq.sort_by_key(|&i| self.rows[i].len());
        let mut cnt = vec![0u32; n];
        for &i in &eq {
            for &(j, _) in &self.rows[i] {
                cnt[j] += 1;
            }
        }
        // pivot rows in insertion order: (pivot column, entries, rhs)
        let mut piv: Vec<(usize, Vec<(usize, f64)>, f64)> = Vec::new();
        let mut piv_of = vec![usize::MAX; n];
        let mut work = vec![0.0f64; n];
        let mut max_contrib = vec![0.0f64; n];
        let mut mark = vec![false; n];
        let mut touched: Vec<usize> = Vec::new();
        let mut heap = std::collections::BinaryHeap::new();
        let mut budget: i64 = 30_000_000;
        let mut stored: usize = 0;
        let mut dependent = Vec::new();
        for &i in &eq {
            if budget <= 0 || stored > 20_000_000 {
                break;
            }
            let mut rhs = self.rl[i];
            let mut rhs_scale = rhs.abs();
            touched.clear();
            for &(j, a) in &self.rows[i] {
                work[j] = a;
                max_contrib[j] = a.abs();
                mark[j] = true;
                touched.push(j);
                if piv_of[j] != usize::MAX {
                    heap.push(std::cmp::Reverse(piv_of[j]));
                }
            }
            let mut aborted = false;
            while let Some(std::cmp::Reverse(t)) = heap.pop() {
                while heap.peek() == Some(&std::cmp::Reverse(t)) {
                    heap.pop();
                }
                let (p, ref prow, prhs) = piv[t];
                let v = work[p];
                if v == 0.0 {
                    continue;
                }
                let pv = prow.iter().find(|e| e.0 == p).unwrap().1;
                let f = v / pv;
                if !f.is_finite() || !(f * prhs).is_finite() {
                    aborted = true;
                    break;
                }
                budget -= prow.len() as i64;
                for &(q, aq) in prow {
                    if q == p {
                        continue;
                    }
                    if !mark[q] {
                        mark[q] = true;
                        touched.push(q);
                    }
                    let was = work[q];
                    let delta = f * aq;
                    work[q] -= delta;
                    max_contrib[q] = max_contrib[q].max(delta.abs());
                    if !work[q].is_finite() || !max_contrib[q].is_finite() {
                        aborted = true;
                    }
                    if was == 0.0 && piv_of[q] != usize::MAX {
                        heap.push(std::cmp::Reverse(piv_of[q]));
                    }
                }
                work[p] = 0.0;
                rhs -= f * prhs;
                rhs_scale = rhs_scale.max((f * prhs).abs());
                if !rhs.is_finite() || !rhs_scale.is_finite() || aborted {
                    aborted = true;
                    break;
                }
            }
            if aborted {
                for &q in &touched {
                    work[q] = 0.0;
                    max_contrib[q] = 0.0;
                    mark[q] = false;
                }
                continue;
            }
            let mut entries: Vec<(usize, f64)> = Vec::new();
            for &q in &touched {
                let v = work[q];
                if v.abs() > 1e-9 * max_contrib[q] {
                    entries.push((q, v));
                }
                work[q] = 0.0;
                max_contrib[q] = 0.0;
                mark[q] = false;
            }
            if entries.is_empty() {
                if rhs.is_finite() && rhs_scale.is_finite() && rhs.abs() <= 1e-9 * (1.0 + rhs_scale) {
                    dependent.push(i);
                }
                continue;
            }
            let vmax = entries.iter().fold(0.0f64, |m, e| m.max(e.1.abs()));
            let &(p, _) = entries.iter().filter(|e| e.1.abs() >= 0.1 * vmax).min_by_key(|e| cnt[e.0]).unwrap();
            piv_of[p] = piv.len();
            stored += entries.len();
            piv.push((p, entries, rhs));
        }
        for &i in &dependent {
            self.ops.push(Op::DependentRow { i });
            self.remove_row(i);
        }
        !dependent.is_empty()
    }

    /// Row `i` is forcing: every column sits at the bound that attains the
    /// minimum activity (`at_upper`, activity equals the row upper bound) or
    /// the maximum activity. Fix them all and remove the row.
    fn forcing_row(&mut self, i: usize, at_upper: bool) -> Result<(), Abandon> {
        let entries = self.rows[i].clone();
        let mut cols = Vec::with_capacity(entries.len());
        for &(j, a) in &entries {
            let (l, u) = self.round_int(j, self.cl[j], self.cu[j]);
            if l > u {
                return Err(Abandon);
            }
            let lower = (a > 0.0) == at_upper;
            let (v, st) = if l == u {
                (l, St::Fixed)
            } else if lower {
                (l, St::AtLower)
            } else {
                (u, St::AtUpper)
            };
            if self.integer[j] && (v - v.round()).abs() > 1e-6 {
                return Err(Abandon);
            }
            cols.push((j, a, v, st, Snapshot { entries: self.cols[j].clone(), cost: self.c[j] }));
        }
        let (rl, ru) = (self.rl[i], self.ru[i]);
        self.ops.push(Op::ForcingRow { i, at_upper, rl, ru, cols: cols.clone() });
        self.remove_row(i);
        for (j, _, v, _, _) in cols {
            for &(r, a) in &self.cols[j] {
                self.rl[r] -= a * v;
                self.ru[r] -= a * v;
            }
            self.offset.product(self.c[j], v);
            self.remove_col(j);
        }
        Ok(())
    }

    /// Add `v` to the coefficient of column `j` in row `i` (dropping it if
    /// it becomes negligible).
    fn add_coef(&mut self, i: usize, j: usize, v: f64) {
        self.row_dirty[i] = true;
        let pos = self.rows[i].iter().position(|&(k, _)| k == j);
        let (new, drop) = match pos {
            Some(p) => {
                let old = self.rows[i][p].1;
                let new = old + v;
                (new, new.abs() <= 1e-12 * old.abs().max(v.abs()))
            }
            None => (v, v == 0.0),
        };
        match (pos, drop) {
            (Some(p), true) => {
                self.rows[i].swap_remove(p);
                self.cols[j].retain(|&(r, _)| r != i);
            }
            (Some(p), false) => {
                self.rows[i][p].1 = new;
                for e in self.cols[j].iter_mut() {
                    if e.0 == i {
                        e.1 = new;
                    }
                }
            }
            (None, true) => {}
            (None, false) => {
                self.rows[i].push((j, new));
                self.cols[j].push((i, new));
            }
        }
    }

    /// Whether column singleton `j` is implied free: its bounds are implied by
    /// the bounds of the other variables in its row.
    ///
    /// A long row (over 64 entries) uses its activity summed once (`sums`,
    /// kept exact by `change_summed`), so a row with n singletons costs O(n)
    /// instead of O(n^2).
    fn implied_free(&self, j: usize, sums: &mut [Option<RowSum>]) -> bool {
        let (i, a) = self.cols[j][0];
        if self.rows[i].len() <= 64 {
            return self.implied_free_by(j, i, a);
        }
        let (l, u) = (self.cl[j], self.cu[j]);
        if !l.is_finite() && !u.is_finite() {
            return true;
        }
        let s = sums[i].get_or_insert_with(|| {
            let mut s = RowSum::default();
            for &(k, ak) in &self.rows[i] {
                if self.col_alive[k] {
                    s.add(self.row_term(i, k, ak, &[]));
                }
            }
            s
        });
        let Some((lo, hi, mag)) = s.without(self.row_term(i, j, a, &[])) else {
            return self.implied_free_by(j, i, a);
        };
        let (il, iu) = self.implied_range(i, a, lo, hi, mag);
        #[cfg(test)]
        {
            // the kept sums must match a fresh scan of the row
            let (dl, du) = self.implied_by_row(j, i, a);
            let close = |x: f64, y: f64| x == y || (x - y).abs() <= 1e-9 * (1.0 + mag / a.abs());
            assert!(close(il, dl) && close(iu, du), "row {i}, column {j}: kept ({il}, {iu}), scanned ({dl}, {du})");
        }
        bounds_implied(l, u, il, iu)
    }

    /// Apply `change`, which removes column `j` (and maybe a row of it), and
    /// keep `sums` exact: the term of `j` leaves its rows, and the terms that
    /// used an implied bound from a row turned dirty by the change (see
    /// `row_term`) are summed again without it.
    fn change_summed(&mut self, j: usize, sums: &mut [Option<RowSum>], change: impl FnOnce(&mut Self)) {
        let mut moved = Vec::new();
        for &(r, _) in &self.cols[j] {
            if self.row_dirty[r] {
                continue;
            }
            for &(k, _) in &self.rows[r] {
                if k != j && self.col_alive[k] && (self.imp_l_src[k] == r || self.imp_u_src[k] == r) {
                    moved.extend(self.cols[k].iter().filter(|&&(i, _)| sums[i].is_some()).map(|&(i, ak)| (i, k, ak)));
                }
            }
        }
        moved.sort_unstable_by_key(|&(i, k, _)| (i, k));
        moved.dedup_by_key(|&mut (i, k, _)| (i, k));
        for &(i, k, ak) in &moved {
            let t = self.row_term(i, k, ak, &[]);
            if let Some(s) = &mut sums[i] {
                s.remove(t);
            }
        }
        for &(i, a) in &self.cols[j] {
            let t = self.row_term(i, j, a, &[]);
            if let Some(s) = &mut sums[i] {
                s.remove(t);
            }
        }
        change(self);
        for (i, k, ak) in moved {
            let t = self.row_term(i, k, ak, &[]);
            if let Some(s) = &mut sums[i] {
                s.add(t);
            }
        }
    }

    /// Whether the bounds of column `j` (coefficient `a` in row `i`) are
    /// implied by row `i` and the bounds of its other variables.
    fn implied_free_by(&self, j: usize, i: usize, a: f64) -> bool {
        let (l, u) = (self.cl[j], self.cu[j]);
        if !l.is_finite() && !u.is_finite() {
            return true;
        }
        // Each bound may be implied by any row of the column (Andersen &
        // Andersen 1995), not only by the substitution row: e.g. the lower
        // bound of a flow by its conservation row, the upper bound by a
        // capacity row.
        let (mut best_l, mut best_u) = self.implied_by_row(j, i, a);
        for &(r, ar) in &self.cols[j] {
            if r == i {
                continue;
            }
            let (il, iu) = self.implied_by_row(j, r, ar);
            best_l = best_l.max(il);
            best_u = best_u.min(iu);
        }
        bounds_implied(l, u, best_l, best_u)
    }

    /// Compute depth-1 implied column bounds from explicit bounds `(cl, cu)`.
    /// Recording the source row `imp_l_src`/`imp_u_src` allows `implied_by_row`
    /// to use an implied bound on column `k` whenever column `j` does not appear
    /// in that source row (preventing circular self-implication).
    fn refresh_implied_bounds(&mut self) {
        let n = self.cols.len();
        self.imp_lb.copy_from_slice(&self.cl);
        self.imp_ub.copy_from_slice(&self.cu);
        self.imp_l_src.fill(usize::MAX);
        self.imp_u_src.fill(usize::MAX);
        self.row_dirty.fill(false);
        for i in 0..self.rows.len() {
            if !self.row_alive[i] || self.rows[i].len() < 2 || self.rows[i].len() > 64 {
                continue;
            }
            let (rl, ru) = (self.rl[i], self.ru[i]);
            if !rl.is_finite() && !ru.is_finite() {
                continue;
            }
            let (mut min_act, mut min_inf, mut max_act, mut max_inf, mut mag) = (0.0, 0usize, 0.0, 0usize, 0.0);
            for &(k, ak) in &self.rows[i] {
                let (lo, hi) = if ak > 0.0 { (ak * self.cl[k], ak * self.cu[k]) } else { (ak * self.cu[k], ak * self.cl[k]) };
                if lo.is_finite() {
                    min_act += lo;
                    mag += lo.abs();
                } else {
                    min_inf += 1;
                }
                if hi.is_finite() {
                    max_act += hi;
                    mag += hi.abs();
                } else {
                    max_inf += 1;
                }
            }
            let useful_u = ru.is_finite() && min_inf <= 1;
            let useful_l = rl.is_finite() && max_inf <= 1;
            if !useful_u && !useful_l {
                continue;
            }
            let err = 1e-12 * mag;
            for &(k, ak) in &self.rows[i] {
                if ak.abs() < 1e-9 || k >= n {
                    continue;
                }
                let (lo, hi) = if ak > 0.0 { (ak * self.cl[k], ak * self.cu[k]) } else { (ak * self.cu[k], ak * self.cl[k]) };
                if useful_u {
                    let rest =
                        if lo.is_finite() { (min_inf == 0).then_some(min_act - lo) } else { (min_inf == 1).then_some(min_act) };
                    if let Some(r) = rest {
                        let v = (ru + err - r) / ak;
                        if v.is_finite() && v.abs() < 1e9 {
                            if ak > 0.0 {
                                if v < self.imp_ub[k] - 1e-9 * (1.0 + v.abs()) {
                                    self.imp_ub[k] = v;
                                    self.imp_u_src[k] = i;
                                }
                            } else if v > self.imp_lb[k] + 1e-9 * (1.0 + v.abs()) {
                                self.imp_lb[k] = v;
                                self.imp_l_src[k] = i;
                            }
                        }
                    }
                }
                if useful_l {
                    let rest =
                        if hi.is_finite() { (max_inf == 0).then_some(max_act - hi) } else { (max_inf == 1).then_some(max_act) };
                    if let Some(r) = rest {
                        let v = (rl - err - r) / ak;
                        if v.is_finite() && v.abs() < 1e9 {
                            if ak > 0.0 {
                                if v > self.imp_lb[k] + 1e-9 * (1.0 + v.abs()) {
                                    self.imp_lb[k] = v;
                                    self.imp_l_src[k] = i;
                                }
                            } else if v < self.imp_ub[k] - 1e-9 * (1.0 + v.abs()) {
                                self.imp_ub[k] = v;
                                self.imp_u_src[k] = i;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Bounds on column `j` (coefficient `a` in row `i`) implied by row `i`
    /// and the current bounds of its other variables (strengthened with
    /// cycle-free depth-1 implied bounds).
    fn implied_by_row(&self, j: usize, i: usize, a: f64) -> (f64, f64) {
        let (mut lo, mut hi, mut mag) = (0.0, 0.0, 0.0f64);
        for &(k, ak) in &self.rows[i] {
            if k == j || !self.col_alive[k] {
                continue;
            }
            let (t_lo, t_hi) = self.row_term(i, k, ak, &self.cols[j]);
            lo += t_lo;
            hi += t_hi;
            if t_lo.is_finite() {
                mag += t_lo.abs();
            }
            if t_hi.is_finite() {
                mag += t_hi.abs();
            }
        }
        self.implied_range(i, a, lo, hi, mag)
    }

    /// Range `(min, max)` of `ak x_k` in row `i`, from the bounds of `x_k`
    /// strengthened with its depth-1 implied bounds when their source row is
    /// neither `i` nor a row of `col` (the column being bounded).
    fn row_term(&self, i: usize, k: usize, ak: f64, col: &[(usize, f64)]) -> (f64, f64) {
        let usable = |src: usize| src != usize::MAX && src != i && !self.row_dirty[src] && !col.iter().any(|&(r, _)| r == src);
        let mut kl = self.cl[k];
        if usable(self.imp_l_src[k]) {
            kl = kl.max(self.imp_lb[k]);
        }
        let mut ku = self.cu[k];
        if usable(self.imp_u_src[k]) {
            ku = ku.min(self.imp_ub[k]);
        }
        if ak > 0.0 { (ak * kl, ak * ku) } else { (ak * ku, ak * kl) }
    }

    /// Bounds on `x_j` (coefficient `a` in row `i`) from the activity range
    /// `[lo, hi]` of the rest of the row, widened outward by the rounding
    /// error of summing terms of total size `mag`.
    fn implied_range(&self, i: usize, a: f64, lo: f64, hi: f64, mag: f64) -> (f64, f64) {
        let err = 64.0 * f64::EPSILON * mag;
        let (rl, ru) = (self.rl[i], self.ru[i]);
        let (al, au) = (rl - hi - err, ru - lo + err);
        let (il, iu) = if a > 0.0 { (al / a, au / a) } else { (au / a, al / a) };
        (if il.is_nan() { f64::NEG_INFINITY } else { il }, if iu.is_nan() { f64::INFINITY } else { iu })
    }

    /// Minimum and maximum activity of row `i` over the column bounds, plus
    /// absolute term sum `mag` to guard against catastrophic cancellation.
    fn activity_bounds(&self, i: usize) -> (f64, f64, f64) {
        let (mut lo, mut hi, mut mag) = (0.0, 0.0, 0.0f64);
        for &(j, a) in &self.rows[i] {
            let (l, u) = (self.cl[j], self.cu[j]);
            let (t_lo, t_hi) = if a > 0.0 { (a * l, a * u) } else { (a * u, a * l) };
            lo += t_lo;
            hi += t_hi;
            if t_lo.is_finite() {
                mag += t_lo.abs();
            }
            if t_hi.is_finite() {
                mag += t_hi.abs();
            }
        }
        (lo, hi, mag)
    }

    fn round_int(&self, j: usize, l: f64, u: f64) -> (f64, f64) {
        if self.integer[j] { ((l - INT_TOL).ceil(), (u + INT_TOL).floor()) } else { (l, u) }
    }

    fn pass_rows(&mut self) -> Result<bool, Abandon> {
        let mut changed = false;
        for i in 0..self.rows.len() {
            if !self.row_alive[i] {
                continue;
            }
            match self.rows[i].len() {
                0 => {
                    if self.rl[i] > FEAS_TOL || self.ru[i] < -FEAS_TOL {
                        return Err(Abandon);
                    }
                    self.ops.push(Op::DropRow { i });
                    self.row_alive[i] = false;
                    changed = true;
                }
                1 => {
                    let (j, a) = self.rows[i][0];
                    if a == 0.0 {
                        if self.rl[i] > FEAS_TOL || self.ru[i] < -FEAS_TOL {
                            return Err(Abandon);
                        }
                        self.ops.push(Op::DropRow { i });
                        self.remove_row(i);
                        changed = true;
                        continue;
                    }
                    let (rl, ru) = (self.rl[i], self.ru[i]);
                    let (mut l, mut u) = if a > 0.0 { (rl / a, ru / a) } else { (ru / a, rl / a) };
                    if l == f64::INFINITY || u == f64::NEG_INFINITY || l.is_nan() || u.is_nan() {
                        return Err(Abandon);
                    }
                    (l, u) = self.round_int(j, l, u);
                    let before = (self.cl[j], self.cu[j]);
                    let after = (before.0.max(l), before.1.min(u));
                    if after.0 > after.1
                        && (!after.0.is_finite()
                            || !after.1.is_finite()
                            || after.0 - after.1 > FEAS_TOL * (1.0 + after.0.abs().min(after.1.abs()))
                            || self.integer[j])
                    {
                        return Err(Abandon);
                    }
                    let after = if after.0 > after.1 { (after.0, after.0) } else { after };
                    self.cl[j] = after.0;
                    self.cu[j] = after.1;
                    let col = Snapshot { entries: self.cols[j].clone(), cost: self.c[j] };
                    self.ops.push(Op::SingletonRow { i, j, a, rl, ru, before, after, col });
                    self.remove_row(i);
                    changed = true;
                }
                _ => {
                    let (lo, hi, mag) = self.activity_bounds(i);
                    let (rl, ru) = (self.rl[i], self.ru[i]);
                    let cancel_err = 64.0 * f64::EPSILON * mag;
                    if lo > ru + FEAS_TOL * (1.0 + ru.abs()) + cancel_err || hi < rl - FEAS_TOL * (1.0 + rl.abs()) - cancel_err {
                        return Err(Abandon);
                    }
                    if lo >= rl - FEAS_TOL * (1.0 + rl.abs()) + cancel_err && hi <= ru + FEAS_TOL * (1.0 + ru.abs()) - cancel_err
                    {
                        self.ops.push(Op::DropRow { i });
                        self.remove_row(i);
                        changed = true;
                    } else if lo.is_finite()
                        && ru.is_finite()
                        && cancel_err <= 1e-10 * (1.0 + ru.abs())
                        && (lo - ru).abs() <= FEAS_TOL * (1.0 + ru.abs())
                    {
                        self.forcing_row(i, true)?;
                        changed = true;
                    } else if hi.is_finite()
                        && rl.is_finite()
                        && cancel_err <= 1e-10 * (1.0 + rl.abs())
                        && (hi - rl).abs() <= FEAS_TOL * (1.0 + rl.abs())
                    {
                        self.forcing_row(i, false)?;
                        changed = true;
                    }
                }
            }
        }
        Ok(changed)
    }

    fn pass_cols(&mut self) -> Result<bool, Abandon> {
        let mut changed = false;
        self.refresh_implied_bounds();
        let mut sums = vec![None; self.rows.len()];
        for j in 0..self.cols.len() {
            if !self.col_alive[j] {
                continue;
            }
            let (l, u) = self.round_int(j, self.cl[j], self.cu[j]);
            if l > u {
                return Err(Abandon);
            }
            if l == u {
                if self.integer[j] && (l - l.round()).abs() > INT_TOL {
                    return Err(Abandon);
                }
                self.change_summed(j, &mut sums, |w| w.fix_col(j, l, St::Fixed));
                changed = true;
                continue;
            }
            if self.cols[j].is_empty() {
                // optimal value for an isolated column (minimization sense)
                let c = self.c[j];
                let (v, st) = if c > 0.0 {
                    (l, St::AtLower)
                } else if c < 0.0 {
                    (u, St::AtUpper)
                } else if l.is_finite() {
                    (l, St::AtLower)
                } else if u.is_finite() {
                    (u, St::AtUpper)
                } else {
                    (0.0, St::Free)
                };
                if !v.is_finite() || (self.integer[j] && (v - v.round()).abs() > INT_TOL) {
                    return Err(Abandon); // unbounded (or infeasible)
                }
                self.change_summed(j, &mut sums, |w| w.fix_col(j, v, st));
                changed = true;
                continue;
            }
            if self.cols[j].len() == 1 && self.implied_free(j, &mut sums) {
                let (i, a) = self.cols[j][0];
                let (rl, ru) = (self.rl[i], self.ru[i]);
                let cj = self.c[j];
                // Turn the row into an equality at the bound the objective
                // drives it to (any bound when cj = 0).
                let target = if rl == ru {
                    Some((rl, St::Fixed))
                } else if cj / a > 0.0 || (cj == 0.0 && rl.is_finite()) {
                    rl.is_finite().then_some((rl, St::AtLower))
                } else {
                    ru.is_finite().then_some((ru, St::AtUpper))
                };
                if let Some((b, row_stat)) = target {
                    let int_ok = if self.integer[j] {
                        a.abs() >= FEAS_TOL
                            && is_exact_int(b / a)
                            && self.rows[i].iter().all(|&(k, ak)| {
                                k == j
                                    || !self.col_alive[k]
                                    || (self.integer[k] && is_exact_int_scaled(ak / a, self.cl[k].abs().max(self.cu[k].abs())))
                            })
                    } else {
                        true
                    };
                    if int_ok {
                        let rest: Vec<(usize, f64)> =
                            self.rows[i].iter().copied().filter(|&(k, _)| k != j && self.col_alive[k]).collect();
                        for &(k, ak) in &rest {
                            self.c[k] -= cj * ak / a;
                        }
                        self.offset.product(cj, b / a);
                        self.ops.push(Op::FreeColSingleton { i, j, a, b, cj, rest, row_stat });
                        self.change_summed(j, &mut sums, |w| {
                            w.remove_row(i);
                            w.remove_col(j);
                        });
                        changed = true;
                        continue;
                    }
                }
            }
            // dominated column: moving towards one bound never hurts
            // feasibility and does not increase the cost
            let c = self.c[j];
            let dec_ok = self.cols[j]
                .iter()
                .all(|&(i, a)| if a > 0.0 { self.rl[i] == f64::NEG_INFINITY } else { self.ru[i] == f64::INFINITY });
            let inc_ok = self.cols[j]
                .iter()
                .all(|&(i, a)| if a > 0.0 { self.ru[i] == f64::INFINITY } else { self.rl[i] == f64::NEG_INFINITY });
            if c >= 0.0 && dec_ok && l.is_finite() {
                self.change_summed(j, &mut sums, |w| w.fix_col(j, l, St::AtLower));
                changed = true;
            } else if c <= 0.0 && inc_ok && u.is_finite() {
                self.change_summed(j, &mut sums, |w| w.fix_col(j, u, St::AtUpper));
                changed = true;
            }
        }
        Ok(changed)
    }

    fn pass_doubletons(&mut self) -> Result<bool, Abandon> {
        let mut changed = false;
        // doubleton equations (continuous, mixed, and exact integer substitutions)
        for i in 0..self.rows.len() {
            if !self.row_alive[i] || self.rows[i].len() != 2 || self.rl[i] != self.ru[i] {
                continue;
            }
            let (e0, e1) = (self.rows[i][0], self.rows[i][1]);
            let (i0, i1) = (self.integer[e0.0], self.integer[e1.0]);
            let c = self.rl[i];
            // Choose (j, a) to keep and (k, b) to eliminate:
            // - if mixed, always eliminate the continuous column;
            // - if both integer, eliminate k only when a/b and c/b are exact integers
            //   so x_k = (c - a x_j) / b is automatically integral for every integer x_j;
            // - otherwise prefer fewer entries (less fill).
            let ((j, a), (k, b)) = match (i0, i1) {
                (true, false) => (e0, e1),
                (false, true) => (e1, e0),
                (false, false) => {
                    if self.cols[e0.0].len() <= self.cols[e1.0].len() {
                        (e1, e0)
                    } else {
                        (e0, e1)
                    }
                }
                (true, true) => {
                    let s0 = self.cl[e0.0].abs().max(self.cu[e0.0].abs());
                    let s1 = self.cl[e1.0].abs().max(self.cu[e1.0].abs());
                    let ok0 = is_exact_int_scaled(e1.1 / e0.1, s1) && is_exact_int(c / e0.1);
                    let ok1 = is_exact_int_scaled(e0.1 / e1.1, s0) && is_exact_int(c / e1.1);
                    match (ok0, ok1) {
                        (true, true) => {
                            if self.cols[e0.0].len() <= self.cols[e1.0].len() {
                                (e1, e0)
                            } else {
                                (e0, e1)
                            }
                        }
                        (true, false) => (e1, e0),
                        (false, true) => (e0, e1),
                        (false, false) => continue,
                    }
                }
            };
            if b.abs() < 1e-3 * a.abs().max(b.abs()) || a.abs() == 0.0 || self.cols[k].len() > 20 {
                continue;
            }
            if !(c / b).is_finite() || !(a / b).is_finite() {
                continue;
            }
            // bounds on x_j implied by x_k = (c - a x_j) / b in [lk, uk]
            let (lk, uk) = (self.cl[k], self.cu[k]);
            let v1 = (c - b * lk) / a;
            let v2 = (c - b * uk) / a;
            let (il, iu) = if v1 <= v2 { (v1, v2) } else { (v2, v1) };
            let (il, iu) = (if il.is_nan() { f64::NEG_INFINITY } else { il }, if iu.is_nan() { f64::INFINITY } else { iu });
            if il == f64::INFINITY || iu == f64::NEG_INFINITY {
                return Err(Abandon);
            }
            let before = (self.cl[j], self.cu[j]);
            let mut after = (before.0.max(il), before.1.min(iu));
            if self.integer[j] {
                // If rounding across an integer depends on tolerance, keep the
                // equation. A small change here is amplified by a/b in postsolve.
                let relaxed = self.round_int(j, after.0, after.1);
                if relaxed != (after.0.ceil(), after.1.floor()) {
                    continue;
                }
                after = relaxed;
            }
            if after.0 > after.1 {
                if !after.0.is_finite()
                    || !after.1.is_finite()
                    || after.0 - after.1 > FEAS_TOL * (1.0 + after.0.abs().min(after.1.abs()))
                    || self.integer[j]
                {
                    return Err(Abandon);
                }
                after = (after.0, after.0);
            }
            let colj = Snapshot { entries: self.cols[j].clone(), cost: self.c[j] };
            let colk = Snapshot { entries: self.cols[k].clone(), cost: self.c[k] };
            // substitute x_k = (c - a x_j) / b into the other rows of x_k
            let entries: Vec<(usize, f64)> = self.cols[k].iter().copied().filter(|&(r, _)| r != i).collect();
            for (r, ark) in entries {
                let shift = ark * c / b;
                self.rl[r] -= shift;
                self.ru[r] -= shift;
                let add = -ark * a / b;
                self.add_coef(r, j, add);
            }
            self.c[j] -= self.c[k] * a / b;
            self.offset.product(self.c[k], c / b);
            self.cl[j] = after.0;
            self.cu[j] = after.1;
            self.ops.push(Op::Doubleton { i, j, k, a, b, c, before, after, kb: (lk, uk), colj, colk });
            self.remove_row(i);
            self.remove_col(k);
            changed = true;
        }
        Ok(changed)
    }

    fn pass(&mut self) -> Result<bool, Abandon> {
        let t0 = crate::time::Instant::now();
        let mut changed = self.pass_rows()?;
        changed |= self.with_stale_rows(Self::pass_cols)?;
        changed |= self.pass_doubletons()?;
        self.times[0] += t0.elapsed().as_secs_f64();
        let mut t = crate::time::Instant::now();
        let mut lap = |w: &mut Work, k: usize| {
            w.times[k] += t.elapsed().as_secs_f64();
            t = crate::time::Instant::now();
        };
        // aggregation of implied free columns through equality rows; after an
        // (almost) unproductive call only now and then, or when all other
        // rules stall (below)
        let agg_now = !self.agg_idle || self.passes.is_multiple_of(8);
        if agg_now {
            changed |= self.run_aggregate();
        }
        lap(self, 3);
        // columns dominated through implied dual bounds
        changed |= self.with_stale_rows(Self::dual_bound_domination)?;
        lap(self, 4);
        // The hashing and two-column dominance rules cost a sweep over the
        // matrix: run them when the cheap rules stall, and now and then.
        if !changed || self.passes.is_multiple_of(8) {
            changed |= self.with_stale_rows(Self::duplicate_columns)?;
            changed |= self.dominated_columns()?;
            lap(self, 1);
            changed |= self.parallel_rows()?;
            lap(self, 2);
        }
        if !changed && !agg_now {
            changed |= self.run_aggregate();
            lap(self, 3);
        }
        self.passes += 1;
        Ok(changed)
    }
}

/// Presolve `model`. Returns `None` if nothing was reduced or presolve gave up.
pub(crate) fn presolve(model: &Problem, deadline: Option<crate::time::Instant>) -> Option<Presolved> {
    let m = model.rows.len();
    let n = model.cols.len();
    let sign = if model.sense == Sense::Maximize { -1.0 } else { 1.0 };
    let mut rows = vec![Vec::new(); m];
    for (j, col) in model.cols.iter().enumerate() {
        for &(i, a) in &col.coefs {
            rows[i].push((j, a));
        }
    }
    let off = std::env::var("FEASIBLE_PRESOLVE_OFF").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut w = Work {
        off,
        times: [0.0; 8],
        stale_rows: None,
        passes: 0,
        agg_idle: false,
        agg_cfg: AggCfg::from_env(),
        rows,
        cols: model.cols.iter().map(|c| c.coefs.clone()).collect(),
        row_alive: vec![true; m],
        col_alive: vec![true; n],
        rl: model.rows.iter().map(|r| r.lb).collect(),
        ru: model.rows.iter().map(|r| r.ub).collect(),
        cl: model.cols.iter().map(|c| c.lb).collect(),
        cu: model.cols.iter().map(|c| c.ub).collect(),
        c: model.cols.iter().map(|c| sign * c.obj).collect(),
        integer: model.cols.iter().map(|c| c.integer).collect(),
        offset: crate::accum::Sum::from(sign * model.obj_offset),
        ops: Vec::new(),
        imp_lb: vec![f64::NEG_INFINITY; n],
        imp_ub: vec![f64::INFINITY; n],
        imp_l_src: vec![usize::MAX; n],
        imp_u_src: vec![usize::MAX; n],
        row_dirty: vec![true; m],
    };
    for j in 0..n {
        if w.integer[j] {
            w.cl[j] = (w.cl[j] - 1e-6).ceil();
            w.cu[j] = (w.cu[j] + 1e-6).floor();
        }
        if w.cl[j] > w.cu[j] + FEAS_TOL * (1.0 + w.cl[j].abs().min(w.cu[j].abs())) {
            return None;
        }
        if w.cl[j] > w.cu[j] {
            if w.integer[j] {
                return None;
            }
            w.cu[j] = w.cl[j];
        }
    }
    w.fixed_inputs()?;
    let t0 = crate::time::Instant::now();
    // Dependent equations only for LPs: on MIPs a dropped (dependent) flow
    // conservation row can break network structure needed by cut separators
    // and trigger harmful fill-in aggregations.
    let mut dependent_done = w.integer.iter().any(|&b| b);
    let mut sparsify_done = false;
    for _ in 0..200 {
        // stopping between passes leaves a valid (less reduced) model
        if deadline.is_some_and(|d| crate::time::Instant::now() >= d) {
            break;
        }
        match w.pass() {
            Ok(true) => {}
            Ok(false) => {
                // once the cheap reductions are exhausted, look for linearly
                // dependent equations (once: the search is the most expensive)
                if !dependent_done {
                    dependent_done = true;
                    if w.dependent_equations() {
                        continue;
                    }
                }
                // then cancel non-zeros (again only once)
                if sparsify_done || w.off & 16 != 0 || !w.sparsify() {
                    break;
                }
                sparsify_done = true;
            }
            Err(Abandon) => return None,
        }
    }
    if w.ops.is_empty() {
        return None;
    }
    if std::env::var_os("FEASIBLE_DEBUG").is_some() {
        let mut counts: std::collections::BTreeMap<&str, usize> = Default::default();
        let dump = std::env::var_os("FEASIBLE_PRESOLVE_OPS").is_some();
        for op in &w.ops {
            *counts.entry(op.name()).or_default() += 1;
            if dump && !matches!(op, Op::DropRow { .. } | Op::FixCol { .. }) {
                eprintln!("presolve op: {op:?}");
            }
        }
        eprintln!("presolve ops: {counts:?} ({:.2} s)", t0.elapsed().as_secs_f64());
        eprintln!("presolve passes {}, times basic/dupcol/parrow/aggr/dualdom: {:.2?}", w.passes, &w.times[..5]);
        let rows = w.row_alive.iter().filter(|&&a| a).count();
        let cols = w.col_alive.iter().filter(|&&a| a).count();
        let nnz: usize = (0..n).filter(|&j| w.col_alive[j]).map(|j| w.cols[j].len()).sum();
        eprintln!("presolve: {m} x {n} -> {rows} rows, {cols} cols, {nnz} nonzeros ({} ops)", w.ops.len());
    }

    // build the reduced model
    let row_map: Vec<usize> = (0..m).filter(|&i| w.row_alive[i]).collect();
    let col_map: Vec<usize> = (0..n).filter(|&j| w.col_alive[j]).collect();
    let mut new_row = vec![usize::MAX; m];
    for (k, &i) in row_map.iter().enumerate() {
        new_row[i] = k;
    }
    let new_offset = sign * w.offset.value();
    if !new_offset.is_finite() {
        return None;
    }
    let valid_bnds = |l: f64, u: f64| !l.is_nan() && !u.is_nan() && l != f64::INFINITY && u != f64::NEG_INFINITY && l <= u;
    if row_map.iter().any(|&i| !valid_bnds(w.rl[i], w.ru[i]))
        || col_map.iter().any(|&j| !valid_bnds(w.cl[j], w.cu[j]) || !(sign * w.c[j]).is_finite())
    {
        return None;
    }
    let mut red = Problem::new(model.sense);
    for &i in &row_map {
        red.add_constr(crate::LinExpr::new(), (w.rl[i], w.ru[i]));
    }
    for &j in &col_map {
        let v = red.add_var((w.cl[j], w.cu[j]), sign * w.c[j]);
        red.set_integer(v, w.integer[j]);
        let mut coefs: Vec<(usize, f64)> = w.cols[j].iter().map(|&(i, a)| (new_row[i], a)).collect();
        coefs.sort_unstable_by_key(|&(i, _)| i);
        red.cols[v.0].coefs = coefs;
    }
    red.set_obj_offset(new_offset);
    if let Some(path) = std::env::var_os("FEASIBLE_PRESOLVE_DUMP") {
        let _ = std::fs::write(path, crate::io::mps::write_problem(&red, &Names::default(), crate::io::mps::MpsFormat::Free));
    }
    Some(Presolved { model: red, row_map, col_map, ops: w.ops, m, n })
}

#[cfg(test)]
mod tests;
