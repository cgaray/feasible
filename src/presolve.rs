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
//!   substituted out of its other rows through an equality row, limited by
//!   the net change in non-zeros.
//!
//! Every reduction is recorded as an [`Op`]; postsolve undoes them in reverse
//! order and restores primal values, duals and a basis (with the right
//! number of basic variables) of the problem before the reduction.
//!
//! `GLPK_RS_DEBUG` prints reduction counts and timings;
//! `GLPK_RS_PRESOLVE_OFF` switches rules off for testing (see `Work::off`).
//!
//! References: E. D. Andersen and K. D. Andersen, "Presolving in linear
//! programming", Mathematical Programming 71 (1995); E. D. Andersen,
//! "Finding all linearly dependent rows in large-scale linear programming",
//! Optimization Methods and Software 6 (1995); J. Gondzio, "Presolve
//! analysis of linear programs prior to applying an interior point method",
//! INFORMS J. Computing 9 (1997); T. Achterberg, R. E. Bixby, Z. Gu,
//! E. Rothberg and D. Weninger, "Presolve reductions in mixed integer
//! programming", INFORMS J. Computing 32 (2020).
//!
//! If presolve detects infeasibility or unboundedness it gives up, and the
//! original model is solved instead, so that such outcomes are always
//! established (and certified) by the simplex engine.

use crate::model::{Model, Sense};
use crate::solution::BasisStatus as St;

const FEAS_TOL: f64 = 1e-9;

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
    pub model: Model,
    /// Original index of each reduced row / column.
    row_map: Vec<usize>,
    col_map: Vec<usize>,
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
    /// Rules switched off (`GLPK_RS_PRESOLVE_OFF` bit mask, for testing):
    /// 1 parallel rows, 2 dependent equations, 4 dual bound propagation,
    /// 8 parallel column dominance.
    off: u32,
    /// Time spent per rule group (debug statistics) and passes run.
    times: [f64; 8],
    passes: usize,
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
    offset: f64,
    ops: Vec<Op>,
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
    }

    fn remove_col(&mut self, j: usize) {
        for &(i, _) in &self.cols[j] {
            self.rows[i].retain(|&(k, _)| k != j);
        }
        self.cols[j].clear();
        self.col_alive[j] = false;
    }

    /// Fix column `j` at `v`: move its contribution into the row bounds.
    fn fix_col(&mut self, j: usize, v: f64, status: St) {
        for &(i, a) in &self.cols[j] {
            self.rl[i] -= a * v;
            self.ru[i] -= a * v;
        }
        self.offset += self.c[j] * v;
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
    fn dual_bound_domination(&mut self) -> bool {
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
            .filter(|&j| self.col_alive[j] && !self.integer[j] && !self.cols[j].is_empty() && self.cl[j] < self.cu[j] && (self.cl[j] == -inf || self.cu[j] == inf))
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
            return false;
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
            let (l, u) = if self.integer[j] {
                ((self.cl[j] - 1e-6).ceil(), (self.cu[j] + 1e-6).floor())
            } else {
                (self.cl[j], self.cu[j])
            };
            if dmin > tol && l.is_finite() {
                self.fix_col(j, l, St::AtLower);
                changed = true;
            } else if dmax < -tol && u.is_finite() {
                self.fix_col(j, u, St::AtUpper);
                changed = true;
            }
        }
        changed
    }

    /// Substitute continuous columns implied free by an equality row out of
    /// their other rows (bounded fill-in).
    fn aggregate(&mut self) -> bool {
        let mut changed = false;
        let params: Vec<f64> = std::env::var("GLPK_RS_AGG").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_default();
        // Fill control by the net change in non-zeros (Achterberg et al.
        // 2020, Sec. 3.3; Gurobi's AggFill): substituting x_j out of its
        // other rows adds the entries of row i missing there and removes
        // row i and column j. Small pivots can make ill-conditioned models
        // (pilot*) harder for the simplex.
        let max_row = params.first().map_or(32, |&v| v as usize);
        let max_fill = params.get(1).map_or(16, |&v| v as i64);
        let min_piv = 0.1;
        let mut mark = vec![false; self.cols.len()];
        for i in 0..self.rows.len() {
            if !self.row_alive[i] || self.rl[i] != self.ru[i] || self.rows[i].len() < 2 || self.rows[i].len() > max_row {
                continue;
            }
            let amax = self.rows[i].iter().fold(0.0f64, |m, &(_, a)| m.max(a.abs()));
            for &(k, _) in &self.rows[i] {
                mark[k] = true;
            }
            // pick the stable candidate with the smallest net fill
            let mut pick: Option<(usize, f64, i64)> = None;
            let rlen = self.rows[i].len() as i64;
            for &(j, a) in &self.rows[i] {
                if self.integer[j] || a.abs() < min_piv * amax {
                    continue;
                }
                let len = self.cols[j].len();
                if len < 2 || len > 64 {
                    continue;
                }
                // net fill: new entries in the other rows minus removed ones
                // (the bound without cancellations first: counting the
                // overlaps scans the other rows)
                let removed = rlen + len as i64 - 1;
                let mut fill = (len as i64 - 1) * (rlen - 1) - removed;
                if fill > max_fill && pick.is_none_or(|p| fill > p.2) {
                    let work: usize = self.cols[j].iter().map(|&(r, _)| self.rows[r].len()).sum();
                    if work > 4096 {
                        continue;
                    }
                    fill = -removed;
                    for &(r, _) in &self.cols[j] {
                        if r != i {
                            let overlap = self.rows[r].iter().filter(|&&(k, _)| mark[k]).count() as i64;
                            // row r contains j itself (marked, but not in rest)
                            fill += (rlen - 1) - (overlap - 1);
                        }
                    }
                }
                if fill > max_fill || pick.is_some_and(|p| fill >= p.2) {
                    continue;
                }
                if !self.implied_free_by(j, i, a) {
                    continue;
                }
                pick = Some((j, a, fill));
            }
            for &(k, _) in &self.rows[i] {
                mark[k] = false;
            }
            let Some((j, a, _)) = pick else { continue };
            let pick = Some((j, a));
            let Some((j, a)) = pick else { continue };
            let b = self.rl[i];
            let rest: Vec<(usize, f64)> = self.rows[i].iter().copied().filter(|&(k, _)| k != j).collect();
            let col = Snapshot { entries: self.cols[j].clone(), cost: self.c[j] };
            // substitute x_j = (b - sum rest) / a into the other rows of x_j
            let others: Vec<(usize, f64)> = self.cols[j].iter().copied().filter(|&(r, _)| r != i).collect();
            for (r, arj) in others {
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
            self.offset += cj * b / a;
            self.ops.push(Op::Aggregate { i, j, a, b, rest, col });
            self.remove_row(i);
            self.remove_col(j);
            changed = true;
        }
        changed
    }

    /// Parallel columns `A_k = lambda A_j` (Andersen & Andersen 1995,
    /// Sec. 3.5; Achterberg et al. 2020, Sec. 5.2). With proportional costs
    /// two continuous columns are merged into one. Otherwise
    /// `d_k = (c_k - lambda c_j) + lambda d_j`: when the sign of `d_j` is
    /// known from the bounds of a continuous `x_j` (`d_j >= 0` if
    /// `u_j = inf`, `<= 0` if `l_j = -inf`), `x_k` is dominated and fixed at
    /// a bound (and symmetrically with the roles swapped).
    fn duplicate_columns(&mut self) -> bool {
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
                let ok = self.cols[j]
                    .iter()
                    .zip(&self.cols[k])
                    .all(|(a, b)| a.0 == b.0 && (b.1 - lambda * a.1).abs() <= 1e-12 * b.1.abs().max(1.0));
                if !ok {
                    continue;
                }
                let delta = self.c[k] - lambda * self.c[j];
                if delta.abs() > 1e-12 * (1.0 + self.c[k].abs()) {
                    if self.off & 8 != 0 {
                        continue;
                    }
                    let tol = 1e-9 * (1.0 + self.c[k].abs() + (lambda * self.c[j]).abs());
                    // sign of d_j (+1: d_j >= 0, -1: d_j <= 0, 0: unknown)
                    let dsign = |w: &Work, j: usize| -> f64 {
                        if w.integer[j] {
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
                    let try_fix = |w: &mut Work, k: usize, j: usize, delta: f64, mu: f64| -> bool {
                        let sj = dsign(w, j);
                        let nonneg = sj == 2.0 || sj * mu > 0.0; // mu d_j >= 0
                        let nonpos = sj == 2.0 || sj * mu < 0.0;
                        let (l, u) = w.round_int(k, w.cl[k], w.cu[k]);
                        if delta > tol && nonneg && l.is_finite() {
                            w.fix_col(k, l, St::AtLower);
                            true
                        } else if delta < -tol && nonpos && u.is_finite() {
                            w.fix_col(k, u, St::AtUpper);
                            true
                        } else {
                            false
                        }
                    };
                    if try_fix(self, k, j, delta, lambda) {
                        changed = true;
                    } else if try_fix(self, j, k, -delta / lambda, 1.0 / lambda) {
                        changed = true;
                        j = k;
                    }
                    continue;
                }
                if self.integer[j] || self.integer[k] {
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
        let mut eq: Vec<usize> = (0..self.rows.len()).filter(|&i| self.row_alive[i] && self.rl[i] == self.ru[i] && self.rows[i].len() >= 2).collect();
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
            let scale = self.rows[i].iter().fold(0.0f64, |m, &(_, a)| m.max(a.abs()));
            let mut rhs = self.rl[i];
            let mut rhs_scale = rhs.abs();
            touched.clear();
            for &(j, a) in &self.rows[i] {
                work[j] = a;
                mark[j] = true;
                touched.push(j);
                if piv_of[j] != usize::MAX {
                    heap.push(std::cmp::Reverse(piv_of[j]));
                }
            }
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
                    work[q] -= f * aq;
                    if was == 0.0 && piv_of[q] != usize::MAX {
                        heap.push(std::cmp::Reverse(piv_of[q]));
                    }
                }
                work[p] = 0.0;
                rhs -= f * prhs;
                rhs_scale = rhs_scale.max((f * prhs).abs());
            }
            let tol = 1e-9 * scale;
            let mut entries: Vec<(usize, f64)> = Vec::new();
            for &q in &touched {
                let v = work[q];
                if v.abs() > tol {
                    entries.push((q, v));
                }
                work[q] = 0.0;
                mark[q] = false;
            }
            if entries.is_empty() {
                if rhs.abs() <= 1e-9 * (1.0 + rhs_scale) {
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
    fn forcing_row(&mut self, i: usize, at_upper: bool) {
        let entries = self.rows[i].clone();
        let mut cols = Vec::with_capacity(entries.len());
        for &(j, a) in &entries {
            let lower = (a > 0.0) == at_upper;
            let (v, st) = if self.cl[j] == self.cu[j] {
                (self.cl[j], St::Fixed)
            } else if lower {
                (self.cl[j], St::AtLower)
            } else {
                (self.cu[j], St::AtUpper)
            };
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
            self.offset += self.c[j] * v;
            self.remove_col(j);
        }
    }

    /// Add `v` to the coefficient of column `j` in row `i` (dropping it if
    /// it becomes negligible).
    fn add_coef(&mut self, i: usize, j: usize, v: f64) {
        let pos = self.rows[i].iter().position(|&(k, _)| k == j);
        let new = match pos {
            Some(p) => self.rows[i][p].1 + v,
            None => v,
        };
        let drop = new.abs() <= 1e-12 * (1.0 + v.abs());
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

    /// Whether the bounds of singleton column `j` are implied by its row and
    /// the bounds of the other variables in that row.
    fn implied_free(&self, j: usize) -> bool {
        let (i, a) = self.cols[j][0];
        self.implied_free_by(j, i, a)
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
        let tol = 1e-9;
        (!l.is_finite() || best_l.is_finite() && best_l >= l - tol * (1.0 + l.abs()))
            && (!u.is_finite() || best_u.is_finite() && best_u <= u + tol * (1.0 + u.abs()))
    }

    /// Bounds on column `j` (coefficient `a` in row `i`) implied by row `i`
    /// and the current bounds of its other variables.
    fn implied_by_row(&self, j: usize, i: usize, a: f64) -> (f64, f64) {
        let (mut lo, mut hi) = (0.0, 0.0);
        for &(k, ak) in &self.rows[i] {
            if k == j {
                continue;
            }
            let (kl, ku) = (self.cl[k], self.cu[k]);
            if ak > 0.0 {
                lo += ak * kl;
                hi += ak * ku;
            } else {
                lo += ak * ku;
                hi += ak * kl;
            }
        }
        // a x_j in [rl - hi, ru - lo]
        let (rl, ru) = (self.rl[i], self.ru[i]);
        let (al, au) = (rl - hi, ru - lo);
        let (il, iu) = if a > 0.0 { (al / a, au / a) } else { (au / a, al / a) };
        (if il.is_nan() { f64::NEG_INFINITY } else { il }, if iu.is_nan() { f64::INFINITY } else { iu })
    }

    /// Minimum and maximum activity of row `i` over the column bounds.
    fn activity_bounds(&self, i: usize) -> (f64, f64) {
        let (mut lo, mut hi) = (0.0, 0.0);
        for &(j, a) in &self.rows[i] {
            let (l, u) = (self.cl[j], self.cu[j]);
            if a > 0.0 {
                lo += a * l;
                hi += a * u;
            } else {
                lo += a * u;
                hi += a * l;
            }
        }
        (lo, hi)
    }

    fn round_int(&self, j: usize, l: f64, u: f64) -> (f64, f64) {
        if self.integer[j] { ((l - 1e-6).ceil(), (u + 1e-6).floor()) } else { (l, u) }
    }

    fn pass(&mut self) -> Result<bool, Abandon> {
        let t0 = std::time::Instant::now();
        let mut changed = false;
        let m = self.rows.len();
        let n = self.cols.len();

        for i in 0..m {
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
                    let (rl, ru) = (self.rl[i], self.ru[i]);
                    let (mut l, mut u) = if a > 0.0 { (rl / a, ru / a) } else { (ru / a, rl / a) };
                    (l, u) = self.round_int(j, l, u);
                    let before = (self.cl[j], self.cu[j]);
                    let after = (before.0.max(l), before.1.min(u));
                    if after.0 > after.1 + FEAS_TOL * (1.0 + after.0.abs()) {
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
                    let (lo, hi) = self.activity_bounds(i);
                    let (rl, ru) = (self.rl[i], self.ru[i]);
                    if lo > ru + FEAS_TOL * (1.0 + ru.abs()) || hi < rl - FEAS_TOL * (1.0 + rl.abs()) {
                        return Err(Abandon);
                    }
                    if lo >= rl - FEAS_TOL * (1.0 + rl.abs()) && hi <= ru + FEAS_TOL * (1.0 + ru.abs()) {
                        self.ops.push(Op::DropRow { i });
                        self.remove_row(i);
                        changed = true;
                    } else if lo.is_finite() && ru.is_finite() && (lo - ru).abs() <= FEAS_TOL * (1.0 + ru.abs()) {
                        self.forcing_row(i, true);
                        changed = true;
                    } else if hi.is_finite() && rl.is_finite() && (hi - rl).abs() <= FEAS_TOL * (1.0 + rl.abs()) {
                        self.forcing_row(i, false);
                        changed = true;
                    }
                }
            }
        }

        for j in 0..n {
            if !self.col_alive[j] {
                continue;
            }
            let (l, u) = (self.cl[j], self.cu[j]);
            if l == u {
                self.fix_col(j, l, St::Fixed);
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
                if !v.is_finite() {
                    return Err(Abandon); // unbounded (or infeasible)
                }
                self.fix_col(j, v, st);
                changed = true;
                continue;
            }
            if self.cols[j].len() == 1 && !self.integer[j] && self.implied_free(j) {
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
                    let rest: Vec<(usize, f64)> = self.rows[i].iter().copied().filter(|&(k, _)| k != j).collect();
                    for &(k, ak) in &rest {
                        self.c[k] -= cj * ak / a;
                    }
                    self.offset += cj * b / a;
                    self.ops.push(Op::FreeColSingleton { i, j, a, b, cj, rest, row_stat });
                    self.remove_row(i);
                    self.remove_col(j);
                    changed = true;
                    continue;
                }
            }
            // dominated column: moving towards one bound never hurts
            // feasibility and does not increase the cost
            let c = self.c[j];
            let dec_ok = self.cols[j].iter().all(|&(i, a)| if a > 0.0 { self.rl[i] == f64::NEG_INFINITY } else { self.ru[i] == f64::INFINITY });
            let inc_ok = self.cols[j].iter().all(|&(i, a)| if a > 0.0 { self.ru[i] == f64::INFINITY } else { self.rl[i] == f64::NEG_INFINITY });
            let (l, u) = if self.integer[j] { ((l - 1e-6).ceil(), (u + 1e-6).floor()) } else { (l, u) };
            if c >= 0.0 && dec_ok && l.is_finite() {
                self.fix_col(j, l, St::AtLower);
                changed = true;
            } else if c <= 0.0 && inc_ok && u.is_finite() {
                self.fix_col(j, u, St::AtUpper);
                changed = true;
            }
        }
        // doubleton equations
        for i in 0..m {
            if !self.row_alive[i] || self.rows[i].len() != 2 || self.rl[i] != self.ru[i] {
                continue;
            }
            let (e0, e1) = (self.rows[i][0], self.rows[i][1]);
            if self.integer[e0.0] || self.integer[e1.0] {
                continue;
            }
            // eliminate the column with fewer entries (less fill), if stable
            let ((j, a), (k, b)) = if self.cols[e0.0].len() <= self.cols[e1.0].len() { (e1, e0) } else { (e0, e1) };
            if b.abs() < 1e-3 * a.abs().max(b.abs()) || self.cols[k].len() > 20 {
                continue;
            }
            let c = self.rl[i];
            // bounds on x_j implied by x_k = (c - a x_j) / b in [lk, uk]
            let (lk, uk) = (self.cl[k], self.cu[k]);
            let v1 = (c - b * lk) / a;
            let v2 = (c - b * uk) / a;
            let (il, iu) = if v1 <= v2 { (v1, v2) } else { (v2, v1) };
            let (il, iu) = (if il.is_nan() { f64::NEG_INFINITY } else { il }, if iu.is_nan() { f64::INFINITY } else { iu });
            let before = (self.cl[j], self.cu[j]);
            let mut after = (before.0.max(il), before.1.min(iu));
            if after.0 > after.1 + FEAS_TOL * (1.0 + after.0.abs()) {
                return Err(Abandon);
            }
            if after.0 > after.1 {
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
            self.offset += self.c[k] * c / b;
            self.cl[j] = after.0;
            self.cu[j] = after.1;
            self.ops.push(Op::Doubleton { i, j, k, a, b, c, before, after, kb: (lk, uk), colj, colk });
            self.remove_row(i);
            self.remove_col(k);
            changed = true;
        }
        self.times[0] += t0.elapsed().as_secs_f64();
        let mut t = std::time::Instant::now();
        let mut lap = |w: &mut Work, k: usize| {
            w.times[k] += t.elapsed().as_secs_f64();
            t = std::time::Instant::now();
        };
        // aggregation of implied free columns through equality rows
        changed |= self.aggregate();
        lap(self, 3);
        // columns dominated through implied dual bounds
        changed |= self.dual_bound_domination();
        lap(self, 4);
        // The hashing rules (parallel columns and rows) cost a sweep over all
        // non-zeros: run them when the cheap rules stall, and now and then.
        if !changed || self.passes % 8 == 0 {
            changed |= self.duplicate_columns();
            lap(self, 1);
            changed |= self.parallel_rows()?;
            lap(self, 2);
        }
        self.passes += 1;
        Ok(changed)
    }
}

/// Presolve `model`. Returns `None` if nothing was reduced or presolve gave up.
pub(crate) fn presolve(model: &Model) -> Option<Presolved> {
    let m = model.rows.len();
    let n = model.cols.len();
    let sign = if model.sense == Sense::Maximize { -1.0 } else { 1.0 };
    let mut rows = vec![Vec::new(); m];
    for (j, col) in model.cols.iter().enumerate() {
        for &(i, a) in &col.coefs {
            rows[i].push((j, a));
        }
    }
    let off = std::env::var("GLPK_RS_PRESOLVE_OFF").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut w = Work {
        off,
        times: [0.0; 8],
        passes: 0,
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
        offset: 0.0,
        ops: Vec::new(),
    };
    let t0 = std::time::Instant::now();
    // Dependent equations only for LPs: on MIPs a dropped (dependent) flow
    // conservation row breaks the network structure the cut separators
    // look for and opens further aggregations (n5-3, fiber and misc07 got
    // 2x-10x slower in the measurements).
    let mut dependent_done = w.integer.iter().any(|&b| b);
    for _ in 0..200 {
        match w.pass() {
            Ok(true) => {}
            Ok(false) => {
                // once the cheap reductions are exhausted, look for linearly
                // dependent equations (once: the search is the most expensive)
                if dependent_done || !w.dependent_equations() {
                    break;
                }
                dependent_done = true;
            }
            Err(Abandon) => return None,
        }
    }
    if w.ops.is_empty() {
        return None;
    }
    if std::env::var_os("GLPK_RS_DEBUG").is_some() {
        let mut counts: std::collections::BTreeMap<&str, usize> = Default::default();
        let dump = std::env::var_os("GLPK_RS_PRESOLVE_OPS").is_some();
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
    let mut red = Model::new(model.sense);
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
    red.set_obj_offset(model.obj_offset + sign * w.offset);
    if let Some(path) = std::env::var_os("GLPK_RS_PRESOLVE_DUMP") {
        let _ = std::fs::write(path, crate::io::mps::to_string(&red, crate::io::mps::MpsFormat::Free));
    }
    Some(Presolved { model: red, row_map, col_map, ops: w.ops, m, n })
}

impl Presolved {
    /// Map a solution of the reduced model back to the original model.
    ///
    /// `y` and `basis` are optional (absent for MIP solutions).
    pub fn postsolve(
        &self,
        orig: &Model,
        x_red: &[f64],
        y_red: Option<&[f64]>,
        basis_red: Option<(&[St], &[St])>,
    ) -> Restored {
        let (m, n) = (self.m, self.n);
        let mut x = vec![0.0; n];
        for (k, &j) in self.col_map.iter().enumerate() {
            x[j] = x_red[k];
        }
        let with_duals = y_red.is_some();
        let mut y = vec![0.0; m];
        if let Some(yr) = y_red {
            for (k, &i) in self.row_map.iter().enumerate() {
                y[i] = yr[k];
            }
        }
        let mut rstat = vec![St::Basic; m];
        let mut cstat = vec![St::Basic; n];
        let with_basis = basis_red.is_some();
        if let Some((rs, cs)) = basis_red {
            for (k, &i) in self.row_map.iter().enumerate() {
                rstat[i] = rs[k];
            }
            for (k, &j) in self.col_map.iter().enumerate() {
                cstat[j] = cs[k];
            }
        }
        // reduced cost (model sense) of a column snapshot, excluding row `skip`
        let rc_snap = |y: &[f64], col: &Snapshot, skip: usize| {
            let sign = if orig.sense == Sense::Maximize { -1.0 } else { 1.0 };
            let mut d = sign * col.cost;
            for &(i, a) in &col.entries {
                if i != skip {
                    d -= a * y[i];
                }
            }
            d
        };

        // Duals of substituted equality rows are constants (c_j / a); set them
        // first so every reduced cost computed below already includes them.
        let sense_sign = if orig.sense == Sense::Maximize { -1.0 } else { 1.0 };
        if with_duals || with_basis {
            for op in &self.ops {
                if let Op::FreeColSingleton { i, a, cj, .. } = *op {
                    y[i] = sense_sign * cj / a;
                }
            }
        }

        for op in self.ops.iter().rev() {
            match *op {
                Op::DropRow { i } | Op::DependentRow { i } => {
                    y[i] = 0.0;
                    rstat[i] = St::Basic;
                }
                Op::FixCol { j, v, status } => {
                    x[j] = v;
                    cstat[j] = status;
                }
                Op::SingletonRow { i, j, a, rl, ru, before, after, ref col } => {
                    y[i] = 0.0;
                    rstat[i] = St::Basic;
                    if !(with_duals || with_basis) {
                        continue;
                    }
                    // Is x_j held at a bound that came from this row?
                    let st = cstat[j];
                    let at_lower = match st {
                        St::AtLower => Some(true),
                        St::AtUpper => Some(false),
                        St::Fixed => {
                            let d = rc_snap(&y, col, i);
                            let s = if orig.sense == Sense::Maximize { -1.0 } else { 1.0 };
                            Some(s * d >= 0.0)
                        }
                        _ => None,
                    };
                    let Some(lower) = at_lower else { continue };
                    let from_row = if lower { after.0 > before.0 } else { after.1 < before.1 };
                    if !from_row {
                        if st == St::Fixed && before.0 != before.1 {
                            // Fixed only because this row tightened the other
                            // side: the active side is an earlier bound.
                            cstat[j] = if lower { St::AtLower } else { St::AtUpper };
                        }
                        continue;
                    }
                    let d = rc_snap(&y, col, i);
                    y[i] = d / a;
                    cstat[j] = St::Basic;
                    // row activity a x_j sits at the row bound matching the side
                    let row_at_lower = (a > 0.0) == lower;
                    rstat[i] = if rl == ru {
                        St::Fixed
                    } else if row_at_lower {
                        St::AtLower
                    } else {
                        St::AtUpper
                    };
                }
                Op::FreeColSingleton { i, j, a, b, cj, ref rest, row_stat } => {
                    let s: f64 = rest.iter().map(|&(k, ak)| ak * x[k]).sum();
                    x[j] = (b - s) / a;
                    y[i] = sense_sign * cj / a;
                    cstat[j] = St::Basic;
                    rstat[i] = row_stat;
                }
                Op::Aggregate { i, j, a, b, ref rest, ref col } => {
                    let s: f64 = rest.iter().map(|&(k, ak)| ak * x[k]).sum();
                    x[j] = (b - s) / a;
                    cstat[j] = St::Basic;
                    rstat[i] = St::Fixed;
                    y[i] = rc_snap(&y, col, i) / a;
                }
                Op::DupCol { j, k, lambda, bj, bk } => {
                    let v = x[j];
                    let st = cstat[j];
                    let stat_of = |val: f64, b: (f64, f64)| {
                        let tol = 1e-9 * (1.0 + val.abs());
                        if b.0 == b.1 {
                            St::Fixed
                        } else if b.0.is_finite() && (val - b.0).abs() <= tol {
                            St::AtLower
                        } else if b.1.is_finite() && (val - b.1).abs() <= tol {
                            St::AtUpper
                        } else if !b.0.is_finite() && !b.1.is_finite() && val == 0.0 {
                            St::Free
                        } else {
                            St::Basic
                        }
                    };
                    if st == St::Basic {
                        // put x_k on a bound that leaves x_j feasible; x_j stays basic
                        let fits = |xk: f64| {
                            let xj = v - lambda * xk;
                            xj >= bj.0 - 1e-9 * (1.0 + xj.abs()) && xj <= bj.1 + 1e-9 * (1.0 + xj.abs())
                        };
                        if let Some(xk) = [bk.0, bk.1].into_iter().find(|&b| b.is_finite() && fits(b)) {
                            x[k] = xk;
                            x[j] = v - lambda * xk;
                            cstat[k] = stat_of(xk, bk);
                            cstat[j] = St::Basic;
                        } else {
                            // x_j on a bound (or 0 if free), x_k basic
                            let xj = if bj.0.is_finite() {
                                bj.0
                            } else if bj.1.is_finite() {
                                bj.1
                            } else {
                                0.0
                            };
                            x[j] = xj;
                            x[k] = (v - xj) / lambda;
                            cstat[j] = if bj.0.is_finite() || bj.1.is_finite() { stat_of(xj, bj) } else { St::Free };
                            cstat[k] = St::Basic;
                        }
                    } else if st == St::Free {
                        x[j] = 0.0;
                        x[k] = 0.0;
                        cstat[j] = St::Free;
                        cstat[k] = St::Free;
                    } else {
                        // merged column at a bound: both parts at matching bounds
                        let lower = st != St::AtUpper;
                        let (xj, xk) = if lower {
                            (bj.0, if lambda > 0.0 { bk.0 } else { bk.1 })
                        } else {
                            (bj.1, if lambda > 0.0 { bk.1 } else { bk.0 })
                        };
                        x[j] = xj;
                        x[k] = xk;
                        cstat[j] = stat_of(xj, bj);
                        cstat[k] = stat_of(xk, bk);
                    }
                }
                Op::ForcingRow { i, at_upper, rl, ru, ref cols } => {
                    for &(j, _, v, st, _) in cols {
                        x[j] = v;
                        cstat[j] = st;
                    }
                    y[i] = 0.0;
                    rstat[i] = St::Basic;
                    if !(with_duals || with_basis) {
                        continue;
                    }
                    // Largest |y| keeping every fixed column dual feasible:
                    // with the activity at the upper bound y <= 0 (min sense)
                    // and y <= d_j / a_ij for each column (and symmetric).
                    let mut best: Option<(usize, f64)> = None;
                    for (t, &(_, a, _, st, ref col)) in cols.iter().enumerate() {
                        if st == St::Fixed {
                            continue;
                        }
                        let d = sense_sign * rc_snap(&y, col, i);
                        let lim = d / a;
                        let better = if at_upper { lim < best.map_or(0.0, |b| b.1) } else { lim > best.map_or(0.0, |b| b.1) };
                        if better {
                            best = Some((t, lim));
                        }
                    }
                    if let Some((t, lim)) = best {
                        y[i] = sense_sign * lim;
                        cstat[cols[t].0] = St::Basic;
                        rstat[i] = if rl == ru {
                            St::Fixed
                        } else if at_upper {
                            St::AtUpper
                        } else {
                            St::AtLower
                        };
                    }
                }
                Op::ParallelRow { i, k, lambda, bi, bk } => {
                    y[k] = 0.0;
                    rstat[k] = St::Basic;
                    if !(with_duals || with_basis) || rstat[i] == St::Basic {
                        continue;
                    }
                    // the merged row is at a bound: give it to the row that owns it
                    let lower = match rstat[i] {
                        St::AtLower => true,
                        St::AtUpper => false,
                        _ => sense_sign * y[i] >= 0.0,
                    };
                    let (ml, mu) = if lambda > 0.0 { (bk.0 / lambda, bk.1 / lambda) } else { (bk.1 / lambda, bk.0 / lambda) };
                    let i_owns = if lower { bi.0 >= ml } else { bi.1 <= mu };
                    let stat = |b: (f64, f64), low: bool| if b.0 == b.1 { St::Fixed } else if low { St::AtLower } else { St::AtUpper };
                    if i_owns {
                        rstat[i] = stat(bi, lower);
                    } else {
                        y[k] = y[i] / lambda;
                        y[i] = 0.0;
                        rstat[k] = stat(bk, lower == (lambda > 0.0));
                        rstat[i] = St::Basic;
                    }
                }
                Op::Doubleton { i, j, k, a, b, c, before, after, kb, ref colj, ref colk } => {
                    x[k] = (c - a * x[j]) / b;
                    rstat[i] = St::Fixed;
                    if !(with_duals || with_basis) {
                        continue;
                    }
                    // Is x_j held at a bound that came from x_k's bounds?
                    let from_k = |lower: bool| if lower { after.0 > before.0 } else { after.1 < before.1 };
                    let side = match cstat[j] {
                        St::AtLower => Some(true),
                        St::AtUpper => Some(false),
                        St::Fixed if before.0 != before.1 => {
                            // binding side from the sign of x_j's reduced cost
                            // in the reduced problem: d_j' - (a / b) d_k'
                            let d_red = rc_snap(&y, colj, i) - (a / b) * rc_snap(&y, colk, i);
                            Some(sense_sign * d_red >= 0.0)
                        }
                        _ => None,
                    };
                    match side {
                        Some(lower) if from_k(lower) => {
                            // x_k sits at one of its bounds: swap roles
                            y[i] = rc_snap(&y, colj, i) / a;
                            cstat[j] = St::Basic;
                            let tol = 1e-9 * (1.0 + x[k].abs());
                            cstat[k] = if kb.0 == kb.1 {
                                St::Fixed
                            } else if (x[k] - kb.0).abs() <= tol {
                                St::AtLower
                            } else {
                                St::AtUpper
                            };
                        }
                        Some(lower) if cstat[j] == St::Fixed => {
                            cstat[j] = if lower { St::AtLower } else { St::AtUpper };
                            y[i] = rc_snap(&y, colk, i) / b;
                            cstat[k] = St::Basic;
                        }
                        _ => {
                            y[i] = rc_snap(&y, colk, i) / b;
                            cstat[k] = St::Basic;
                        }
                    }
                }
            }
        }

        let reduced_costs = with_duals.then(|| {
            (0..n)
                .map(|j| {
                    let mut d = orig.cols[j].obj;
                    for &(i, a) in &orig.cols[j].coefs {
                        d -= a * y[i];
                    }
                    d
                })
                .collect()
        });
        Restored {
            x,
            duals: with_duals.then_some(y),
            reduced_costs,
            basis: with_basis.then_some((rstat, cstat)),
        }
    }
}
