//! Postsolve: restore primal values, duals, reduced costs and basis from a
//! presolved solution.

use super::{FEAS_TOL, Op, Presolved, Restored, Snapshot};
use crate::problem::{Problem, Sense};
use crate::solution::BasisStatus as St;

use crate::accum::Sum;

fn reconstruct(b: f64, rest: &[(usize, f64)], x: &[f64], a: f64) -> f64 {
    let mut rhs = Sum::from(b);
    for &(k, v) in rest {
        rhs.product(-v, x[k]);
    }
    rhs.value() / a
}

impl Snapshot {
    /// Reduced cost (model sense) of this column snapshot, excluding row `skip`.
    fn reduced_cost(&self, sense: Sense, y: &[f64], skip: usize) -> f64 {
        let sign = if sense == Sense::Maximize { -1.0 } else { 1.0 };
        let mut d = Sum::from(sign * self.cost);
        for &(i, a) in &self.entries {
            if i != skip {
                d.product(-a, y[i]);
            }
        }
        d.value()
    }
}

struct PostState<'a> {
    sense: Sense,
    sense_sign: f64,
    with_duals_or_basis: bool,
    x: &'a mut [f64],
    y: &'a mut [f64],
    rstat: &'a mut [St],
    cstat: &'a mut [St],
}

impl PostState<'_> {
    #[allow(clippy::too_many_arguments)]
    fn undo_singleton_row(
        &mut self,
        i: usize,
        j: usize,
        a: f64,
        rl: f64,
        ru: f64,
        before: (f64, f64),
        after: (f64, f64),
        col: &Snapshot,
    ) {
        self.y[i] = 0.0;
        self.rstat[i] = St::Basic;
        if !self.with_duals_or_basis {
            return;
        }
        let st = self.cstat[j];
        let at_lower = match st {
            St::AtLower => Some(true),
            St::AtUpper => Some(false),
            St::Fixed => {
                let d = col.reduced_cost(self.sense, self.y, i);
                Some(self.sense_sign * d >= 0.0)
            }
            _ => None,
        };
        let Some(lower) = at_lower else { return };
        let from_row = if lower { after.0 > before.0 } else { after.1 < before.1 };
        if !from_row {
            if st == St::Fixed && before.0 != before.1 {
                // Fixed only because this row tightened the other side: the active side is an earlier bound.
                self.cstat[j] = if lower { St::AtLower } else { St::AtUpper };
            }
            return;
        }
        let d = col.reduced_cost(self.sense, self.y, i);
        self.y[i] = d / a;
        self.cstat[j] = St::Basic;
        let row_at_lower = (a > 0.0) == lower;
        self.rstat[i] = if rl == ru {
            St::Fixed
        } else if row_at_lower {
            St::AtLower
        } else {
            St::AtUpper
        };
    }

    fn undo_dup_col(&mut self, j: usize, k: usize, lambda: f64, bj: (f64, f64), bk: (f64, f64)) {
        let v = self.x[j];
        let st = self.cstat[j];
        let stat_of = |val: f64, b: (f64, f64)| {
            let tol = FEAS_TOL * (1.0 + val.abs());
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
        if self.with_duals_or_basis && st != St::Basic {
            let (xj, xk, sj, sk) = if st == St::Free {
                (0.0, 0.0, St::Free, St::Free)
            } else {
                let lower = st != St::AtUpper;
                let (xj, xk) = if lower {
                    (bj.0, if lambda > 0.0 { bk.0 } else { bk.1 })
                } else {
                    (bj.1, if lambda > 0.0 { bk.1 } else { bk.0 })
                };
                (xj, xk, stat_of(xj, bj), stat_of(xk, bk))
            };
            let tol_sum = 1e-7 * (1.0 + v.abs() + xj.abs() + (lambda * xk).abs());
            if xj.is_finite() && xk.is_finite() && (xj + lambda * xk - v).abs() <= tol_sum {
                self.x[j] = xj;
                self.x[k] = xk;
                self.cstat[j] = sj;
                self.cstat[k] = sk;
                return;
            }
        }
        // Put x_k on a bound that leaves x_j feasible; x_j stays basic.
        let viol = |val: f64, b: (f64, f64)| {
            let lo_v = if b.0.is_finite() { (b.0 - val).max(0.0) } else { 0.0 };
            let hi_v = if b.1.is_finite() { (val - b.1).max(0.0) } else { 0.0 };
            lo_v.max(hi_v)
        };
        let fits = |xk: f64| {
            let xj = v - lambda * xk;
            viol(xj, bj) <= FEAS_TOL * (1.0 + xj.abs())
        };
        if let Some(xk) = [bk.0, bk.1].into_iter().find(|&b| b.is_finite() && fits(b)) {
            self.x[k] = xk;
            self.x[j] = v - lambda * xk;
            self.cstat[k] = stat_of(xk, bk);
            self.cstat[j] = St::Basic;
        } else {
            // Neither k-bound fits within FEAS_TOL (e.g. solver tolerance `1e-7`):
            // pick whichever finite bound of k or j minimizes bound violation.
            let mut best: Option<(bool, f64, f64, f64)> = None; // (k_on_bound, xj, xk, max_viol)
            for xk in [bk.0, bk.1] {
                if xk.is_finite() {
                    let xj = v - lambda * xk;
                    let mv = viol(xj, bj);
                    if best.is_none_or(|b| mv < b.3) {
                        best = Some((true, xj, xk, mv));
                    }
                }
            }
            for xj in [bj.0, bj.1] {
                if xj.is_finite() {
                    let xk = (v - xj) / lambda;
                    let mv = viol(xk, bk);
                    if best.is_none_or(|b| mv < b.3) {
                        best = Some((false, xj, xk, mv));
                    }
                }
            }
            if let Some((k_on_bnd, xj, xk, _)) = best {
                self.x[j] = xj;
                self.x[k] = xk;
                if k_on_bnd {
                    self.cstat[k] = stat_of(xk, bk);
                    self.cstat[j] = St::Basic;
                } else {
                    self.cstat[j] = stat_of(xj, bj);
                    self.cstat[k] = St::Basic;
                }
            } else {
                self.x[j] = 0.0;
                self.x[k] = v / lambda;
                self.cstat[j] = St::Free;
                self.cstat[k] = St::Basic;
            }
        }
    }

    fn undo_forcing_row(&mut self, i: usize, at_upper: bool, rl: f64, ru: f64, cols: &[(usize, f64, f64, St, Snapshot)]) {
        for &(j, _, v, st, _) in cols {
            self.x[j] = v;
            self.cstat[j] = st;
        }
        self.y[i] = 0.0;
        self.rstat[i] = St::Basic;
        if !self.with_duals_or_basis {
            return;
        }
        let mut best: Option<(usize, f64)> = None;
        for (t, &(_, a, _, st, ref col)) in cols.iter().enumerate() {
            if st == St::Fixed {
                continue;
            }
            let d = self.sense_sign * col.reduced_cost(self.sense, self.y, i);
            let lim = d / a;
            let better = if at_upper { lim < best.map_or(0.0, |b| b.1) } else { lim > best.map_or(0.0, |b| b.1) };
            if better {
                best = Some((t, lim));
            }
        }
        if let Some((t, lim)) = best {
            self.y[i] = self.sense_sign * lim;
            self.cstat[cols[t].0] = St::Basic;
            self.rstat[i] = if rl == ru {
                St::Fixed
            } else if at_upper {
                St::AtUpper
            } else {
                St::AtLower
            };
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn undo_doubleton(
        &mut self,
        i: usize,
        j: usize,
        k: usize,
        a: f64,
        b: f64,
        c: f64,
        before: (f64, f64),
        after: (f64, f64),
        kb: (f64, f64),
        colj: &Snapshot,
        colk: &Snapshot,
    ) {
        self.x[k] = (c - a * self.x[j]) / b;
        self.rstat[i] = St::Fixed;
        if !self.with_duals_or_basis {
            return;
        }
        let from_k = |lower: bool| if lower { after.0 > before.0 } else { after.1 < before.1 };
        let side = match self.cstat[j] {
            St::AtLower => Some(true),
            St::AtUpper => Some(false),
            St::Fixed if before.0 != before.1 => {
                let d_red = colj.reduced_cost(self.sense, self.y, i) - (a / b) * colk.reduced_cost(self.sense, self.y, i);
                Some(self.sense_sign * d_red >= 0.0)
            }
            _ => None,
        };
        match side {
            Some(lower) if from_k(lower) => {
                self.y[i] = colj.reduced_cost(self.sense, self.y, i) / a;
                self.cstat[j] = St::Basic;
                let k_lower = if (a > 0.0) == (b > 0.0) { !lower } else { lower };
                self.cstat[k] = if kb.0 == kb.1 {
                    St::Fixed
                } else if k_lower {
                    St::AtLower
                } else {
                    St::AtUpper
                };
            }
            Some(lower) if self.cstat[j] == St::Fixed => {
                self.cstat[j] = if lower { St::AtLower } else { St::AtUpper };
                self.y[i] = colk.reduced_cost(self.sense, self.y, i) / b;
                self.cstat[k] = St::Basic;
            }
            _ => {
                self.y[i] = colk.reduced_cost(self.sense, self.y, i) / b;
                self.cstat[k] = St::Basic;
            }
        }
    }
}

impl Presolved {
    /// Map a solution of the reduced model back to the original model.
    ///
    /// `y` and `basis` are optional (absent for MIP solutions).
    pub fn postsolve(&self, orig: &Problem, x_red: &[f64], y_red: Option<&[f64]>, basis_red: Option<(&[St], &[St])>) -> Restored {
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

        let mut st = PostState {
            sense: orig.sense,
            sense_sign,
            with_duals_or_basis: with_duals || with_basis,
            x: &mut x,
            y: &mut y,
            rstat: &mut rstat,
            cstat: &mut cstat,
        };
        for op in self.ops.iter().rev() {
            match *op {
                Op::Sparsify { q, r, s } => st.y[q] -= s * st.y[r],
                Op::DropRow { i } | Op::DependentRow { i } => {
                    st.y[i] = 0.0;
                    st.rstat[i] = St::Basic;
                }
                Op::FixCol { j, v, status } => {
                    st.x[j] = v;
                    st.cstat[j] = status;
                }
                Op::SingletonRow { i, j, a, rl, ru, before, after, ref col } => {
                    st.undo_singleton_row(i, j, a, rl, ru, before, after, col);
                }
                Op::FreeColSingleton { i, j, a, b, cj, ref rest, row_stat } => {
                    st.x[j] = reconstruct(b, rest, st.x, a);
                    st.y[i] = st.sense_sign * cj / a;
                    st.cstat[j] = St::Basic;
                    st.rstat[i] = row_stat;
                }
                Op::Aggregate { i, j, a, b, ref rest, ref col } => {
                    st.x[j] = reconstruct(b, rest, st.x, a);
                    st.cstat[j] = St::Basic;
                    st.rstat[i] = St::Fixed;
                    st.y[i] = col.reduced_cost(st.sense, st.y, i) / a;
                }
                Op::DupCol { j, k, lambda, bj, bk } => st.undo_dup_col(j, k, lambda, bj, bk),
                Op::ForcingRow { i, at_upper, rl, ru, ref cols } => st.undo_forcing_row(i, at_upper, rl, ru, cols),
                Op::ParallelRow { i, k, lambda, bi, bk } => {
                    st.y[k] = 0.0;
                    st.rstat[k] = St::Basic;
                    if !st.with_duals_or_basis || st.rstat[i] == St::Basic {
                        continue;
                    }
                    let lower = match st.rstat[i] {
                        St::AtLower => true,
                        St::AtUpper => false,
                        _ => st.sense_sign * st.y[i] >= 0.0,
                    };
                    let (ml, mu) = if lambda > 0.0 { (bk.0 / lambda, bk.1 / lambda) } else { (bk.1 / lambda, bk.0 / lambda) };
                    let i_owns = if lower { bi.0 >= ml } else { bi.1 <= mu };
                    let stat = |b: (f64, f64), low: bool| {
                        if b.0 == b.1 {
                            St::Fixed
                        } else if low {
                            St::AtLower
                        } else {
                            St::AtUpper
                        }
                    };
                    if i_owns {
                        st.rstat[i] = stat(bi, lower);
                    } else {
                        st.y[k] = st.y[i] / lambda;
                        st.y[i] = 0.0;
                        st.rstat[k] = stat(bk, lower == (lambda > 0.0));
                        st.rstat[i] = St::Basic;
                    }
                }
                Op::Doubleton { i, j, k, a, b, c, before, after, kb, ref colj, ref colk } => {
                    st.undo_doubleton(i, j, k, a, b, c, before, after, kb, colj, colk);
                }
            }
        }

        let reduced_costs = with_duals.then(|| {
            (0..n)
                .map(|j| {
                    let mut d = Sum::from(orig.cols[j].obj);
                    for &(i, a) in &orig.cols[j].coefs {
                        d.product(-a, y[i]);
                    }
                    d.value()
                })
                .collect()
        });
        Restored { x, duals: with_duals.then_some(y), reduced_costs, basis: with_basis.then_some((rstat, cstat)) }
    }

    /// Project a basis of the original model forward onto the reduced one.
    ///
    /// Every row and column the reduction kept keeps the status it had, and the ones it
    /// removed are dropped. The basic count is then repaired to the reduced row count, so
    /// what comes back is a basis of the reduced model: presolve removes rows and columns
    /// independently, so a projection is not one by itself. A surplus leaves the basis at a
    /// bound, columns before rows, because a basic row slack says only that its row was not
    /// tight; a shortfall is made up out of the row slacks, which is where the simplex starts
    /// when it is given no basis at all.
    ///
    /// The result is a starting point, not an optimal basis of the reduced model: the
    /// reductions substitute columns out and merge rows, so no projection could be.
    ///
    /// `None` if the basis given is not one of this model.
    pub(crate) fn project_basis(&self, constrs: &[St], vars: &[St]) -> Option<(Vec<St>, Vec<St>)> {
        if constrs.len() != self.m || vars.len() != self.n {
            return None;
        }
        let mut rstat: Vec<St> = self.row_map.iter().map(|&i| constrs[i]).collect();
        let mut cstat: Vec<St> = self.col_map.iter().map(|&j| vars[j]).collect();
        let want = rstat.len();
        let mut basic = rstat.iter().chain(cstat.iter()).filter(|&&s| s == St::Basic).count();
        for s in cstat.iter_mut().rev().chain(rstat.iter_mut().rev()) {
            if basic <= want {
                break;
            }
            if *s == St::Basic {
                *s = St::AtLower;
                basic -= 1;
            }
        }
        for s in rstat.iter_mut() {
            if basic >= want {
                break;
            }
            if *s != St::Basic {
                *s = St::Basic;
                basic += 1;
            }
        }
        debug_assert_eq!(basic, want, "the projection was not repaired into a basis");
        Some((rstat, cstat))
    }

    /// Map a debug witness `x_orig` forward into the reduced model's column
    /// space. Returns `None` if a dual reduction (`FixCol` or inequality
    /// `FreeColSingleton`) chose an alternate optimal face away from `x_orig`.
    pub(crate) fn project_debug_solution(&self, x_orig: &[f64]) -> Option<Vec<f64>> {
        if x_orig.len() != self.n {
            return None;
        }
        let mut x = x_orig.to_vec();
        for op in &self.ops {
            match *op {
                Op::DupCol { j, k, lambda, .. } => {
                    x[j] += lambda * x[k];
                }
                Op::FixCol { j, v, .. } => {
                    if (x[j] - v).abs() > 1e-5 * (1.0 + v.abs()) {
                        return None;
                    }
                    x[j] = v;
                }
                Op::FreeColSingleton { j, a, b, ref rest, .. } => {
                    let req = reconstruct(b, rest, &x, a);
                    if (x[j] - req).abs() > 1e-5 * (1.0 + req.abs()) {
                        return None;
                    }
                    x[j] = req;
                }
                _ => {}
            }
        }
        Some(self.col_map.iter().map(|&j| x[j]).collect())
    }
}
