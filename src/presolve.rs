//! LP/MIP presolve with primal, dual and basis postsolve.
//!
//! Reductions (applied repeatedly until nothing changes):
//! * empty rows and redundant rows (activity bounds within the row bounds),
//! * empty and fixed columns,
//! * singleton rows, turned into column bounds,
//! * free column singletons in equality rows, substituted out (continuous
//!   columns only).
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
    SingletonRow { i: usize, j: usize, a: f64, rl: f64, ru: f64, before: (f64, f64), after: (f64, f64) },
    /// Free column `j` substituted out of equality row `i`:
    /// `x_j = (b - sum_k a_k x_k) / a`.
    FreeColSingleton { i: usize, j: usize, a: f64, b: f64, cj: f64, rest: Vec<(usize, f64)> },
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
                    self.ops.push(Op::SingletonRow { i, j, a, rl, ru, before, after });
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
            if self.cols[j].len() == 1 && !self.integer[j] && !l.is_finite() && !u.is_finite() {
                let (i, a) = self.cols[j][0];
                if self.rl[i] == self.ru[i] {
                    let b = self.rl[i];
                    let cj = self.c[j];
                    let rest: Vec<(usize, f64)> = self.rows[i].iter().copied().filter(|&(k, _)| k != j).collect();
                    for &(k, ak) in &rest {
                        self.c[k] -= cj * ak / a;
                    }
                    self.offset += cj * b / a;
                    self.ops.push(Op::FreeColSingleton { i, j, a, b, cj, rest });
                    self.remove_row(i);
                    self.remove_col(j);
                    changed = true;
                }
            }
        }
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
            eprintln!("presolve: {op:?}");
        }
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
        // reduced cost of column j in the model's sense, excluding row `skip`
        let rc_excluding = |y: &[f64], j: usize, skip: usize| {
            let mut d = orig.cols[j].obj;
            for &(i, a) in &orig.cols[j].coefs {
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
                Op::SingletonRow { i, j, a, rl, ru, before, after } => {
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
                            let d = rc_excluding(&y, j, i);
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
                    let d = rc_excluding(&y, j, i);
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
                Op::FreeColSingleton { i, j, a, b, cj, ref rest } => {
                    let s: f64 = rest.iter().map(|&(k, ak)| ak * x[k]).sum();
                    x[j] = (b - s) / a;
                    y[i] = sense_sign * cj / a;
                    cstat[j] = St::Basic;
                    rstat[i] = St::Fixed;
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
