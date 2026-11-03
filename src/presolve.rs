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
//! * dominated columns (dual fixing, and via implied bounds on the duals),
//! * forcing rows (activity bound equal to a row bound fixes all columns),
//! * duplicate columns `A_k = lambda A_j` with proportional costs, merged into
//!   one column (continuous columns only),
//! * aggregation: a continuous column implied free by an equality row is
//!   substituted out of its other rows (bounded fill-in).
//!
//! Reference: E. D. Andersen and K. D. Andersen, "Presolving in linear
//! programming", Mathematical Programming 71 (1995).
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

    /// Bound the duals (row types; singleton columns, whose reduced cost
    /// sign is known at an optimum) and fix columns whose reduced cost is
    /// then strictly positive (at lower bound) or negative (at upper bound)
    /// in every optimal solution (minimization sense).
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
        for j in 0..self.cols.len() {
            if !self.col_alive[j] || self.cols[j].len() != 1 {
                continue;
            }
            let (i, a) = self.cols[j][0];
            let c = self.c[j];
            let (l, u) = (self.cl[j], self.cu[j]);
            // d_j = c - a y_i >= 0 when x_j cannot be at an upper bound,
            // <= 0 when it cannot be at a lower bound
            if u == inf {
                // a y <= c
                if a > 0.0 { yhi[i] = yhi[i].min(c / a) } else { ylo[i] = ylo[i].max(c / a) }
            }
            if l == -inf {
                // a y >= c
                if a > 0.0 { ylo[i] = ylo[i].max(c / a) } else { yhi[i] = yhi[i].min(c / a) }
            }
        }
        let mut changed = false;
        for j in 0..self.cols.len() {
            if !self.col_alive[j] || self.cols[j].is_empty() || self.cl[j] == self.cu[j] {
                continue;
            }
            // range of d_j = c_j - sum a_ij y_i
            let (mut dmin, mut dmax) = (self.c[j], self.c[j]);
            for &(i, a) in &self.cols[j] {
                if a > 0.0 {
                    dmin -= a * yhi[i];
                    dmax -= a * ylo[i];
                } else {
                    dmin -= a * ylo[i];
                    dmax -= a * yhi[i];
                }
            }
            let tol = 1e-9 * (1.0 + self.c[j].abs());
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
        for i in 0..self.rows.len() {
            // conservative limits: substitution fill-in and small pivots can
            // make ill-conditioned models (pilot*) harder for the simplex
            let (max_row, max_fill, min_piv) = (16, 64, 0.1);
            if !self.row_alive[i] || self.rl[i] != self.ru[i] || self.rows[i].len() < 2 || self.rows[i].len() > max_row {
                continue;
            }
            let amax = self.rows[i].iter().fold(0.0f64, |m, &(_, a)| m.max(a.abs()));
            // pick the column with the fewest entries among the stable candidates
            let mut pick: Option<(usize, f64)> = None;
            for &(j, a) in &self.rows[i] {
                if self.integer[j] || a.abs() < min_piv * amax {
                    continue;
                }
                let len = self.cols[j].len();
                if len < 2 || (len - 1) * (self.rows[i].len() - 1) > max_fill {
                    continue;
                }
                if !self.implied_free_by(j, i, a) {
                    continue;
                }
                if pick.is_none_or(|(pj, _)| len < self.cols[pj].len()) {
                    pick = Some((j, a));
                }
            }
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

    /// Merge duplicate continuous columns (`A_k = lambda A_j`, `c_k = lambda c_j`).
    fn duplicate_columns(&mut self) -> bool {
        use std::collections::HashMap;
        let n = self.cols.len();
        let mut groups: HashMap<Vec<(usize, u64)>, Vec<usize>> = HashMap::new();
        for j in 0..n {
            if !self.col_alive[j] || self.integer[j] || self.cols[j].len() < 2 {
                continue;
            }
            let mut e = self.cols[j].clone();
            e.sort_unstable_by_key(|&(i, _)| i);
            let v0 = e[0].1;
            // key: pattern with values normalized by the first entry (rounded)
            let key: Vec<(usize, u64)> = e.iter().map(|&(i, v)| (i, ((v / v0) * 1e9).round() as i64 as u64)).collect();
            groups.entry(key).or_default().push(j);
        }
        let mut changed = false;
        for (_, cols) in groups {
            if cols.len() < 2 {
                continue;
            }
            let j = cols[0];
            for &k in &cols[1..] {
                if !self.col_alive[j] || !self.col_alive[k] {
                    continue;
                }
                // exact check of proportionality
                let mut ej = self.cols[j].clone();
                let mut ek = self.cols[k].clone();
                if ej.len() != ek.len() {
                    continue;
                }
                ej.sort_unstable_by_key(|&(i, _)| i);
                ek.sort_unstable_by_key(|&(i, _)| i);
                let lambda = ek[0].1 / ej[0].1;
                let ok = ej.iter().zip(&ek).all(|(a, b)| a.0 == b.0 && (b.1 - lambda * a.1).abs() <= 1e-12 * b.1.abs().max(1.0));
                if !ok || (self.c[k] - lambda * self.c[j]).abs() > 1e-12 * (1.0 + self.c[k].abs()) {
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
        // duplicate columns
        changed |= self.duplicate_columns();
        // aggregation of implied free columns through equality rows
        changed |= self.aggregate();
        // columns dominated through implied dual bounds
        changed |= self.dual_bound_domination();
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
    let mut w = Work {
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
    for _ in 0..50 {
        match w.pass() {
            Ok(true) => {}
            Ok(false) => break,
            Err(Abandon) => return None,
        }
    }
    if w.ops.is_empty() {
        return None;
    }
    if std::env::var_os("GLPK_RS_DEBUG").is_some() {
        for op in &w.ops {
            if !matches!(op, Op::DropRow { .. } | Op::FixCol { .. }) {
                eprintln!("presolve op: {op:?}");
            }
        }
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
                Op::DropRow { i } => {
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
