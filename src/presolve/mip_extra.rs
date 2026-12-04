//! Two-row cancellation bound tightening for MIP presolve.
//!
//! For pairs of short linear rows `(r1, r2)` sharing at least two unfixed
//! columns, cancels the shared variable `p` with the largest activity span
//! (`r1 + alpha * r2`, `alpha = -a_{1p} / a_{2p}`) and propagates the implied
//! activity bounds onto the remaining variables in-place (preserving identity
//! postsolve).

use super::{Prop, Work, activity};

/// Max nonzeros of a row considered for pairwise cancellation.
const MAX_ROW_LEN: usize = 32;
/// Max short-row occurrences of a column used to generate candidate row pairs.
const MAX_COL_DEG: usize = 64;

impl Work {
    /// Tighten column bounds from two-row variable cancellations under `max_pairs`.
    /// Returns `Ok(num_tightened)` or `Err(())` if infeasibility is proved.
    pub(super) fn two_row_bound_tightening(&mut self, max_pairs: u64) -> Result<usize, ()> {
        let m = self.rows.len();
        let n = self.lb.len();
        if m < 2 || n < 2 || max_pairs == 0 {
            return Ok(0);
        }

        // Build filtered short rows over unfixed columns (skipping rows that still
        // contain fixed columns with infinite coefficients or no finite side).
        let mut short_rows: Vec<usize> = Vec::new();
        let mut col_short: Vec<Vec<u32>> = vec![Vec::new(); n];
        for i in 0..m {
            if !self.rl[i].is_finite() && !self.ru[i].is_finite() {
                continue;
            }
            let len = self.rows[i].len();
            if !(2..=MAX_ROW_LEN).contains(&len) {
                continue;
            }
            let mut unfixed = 0usize;
            for &(j, a) in &self.rows[i] {
                if a != 0.0 && self.lb[j] < self.ub[j] {
                    unfixed += 1;
                }
            }
            if unfixed < 2 {
                continue;
            }
            let pos = short_rows.len() as u32;
            short_rows.push(i);
            for &(j, a) in &self.rows[i] {
                if a != 0.0 && self.lb[j] < self.ub[j] {
                    col_short[j].push(pos);
                }
            }
        }
        if short_rows.len() < 2 {
            return Ok(0);
        }

        // Count shared unfixed columns between pairs `(s1, s2)` (`s1 < s2`).
        let ns = short_rows.len();
        let mut stamp = vec![u32::MAX; ns];
        let mut hits = vec![0u16; ns];
        let mut touched_s2: Vec<usize> = Vec::new();
        let mut pair_work = 0u64;
        let mut comb_coef = vec![0.0f64; n];
        let mut comb_err = vec![0.0f64; n];
        let mut comb_mark = vec![false; n];
        let mut comb_cols: Vec<usize> = Vec::new();
        let mut comb_row: Vec<(usize, f64)> = Vec::new();
        let mut tightened_total = 0usize;

        for (s1, &r1) in short_rows.iter().enumerate() {
            if pair_work >= max_pairs {
                break;
            }
            touched_s2.clear();
            let tag = s1 as u32;
            for &(j, a) in &self.rows[r1] {
                if a == 0.0 || self.lb[j] >= self.ub[j] {
                    continue;
                }
                let list = &col_short[j];
                if list.len() > MAX_COL_DEG {
                    continue;
                }
                // `list` is strictly increasing in `pos`.
                let start_idx = list.partition_point(|&p| (p as usize) <= s1);
                for &p2 in &list[start_idx..] {
                    let s2 = p2 as usize;
                    pair_work += 1;
                    if stamp[s2] != tag {
                        stamp[s2] = tag;
                        hits[s2] = 1;
                    } else {
                        if hits[s2] == 1 {
                            touched_s2.push(s2);
                        }
                        hits[s2] = hits[s2].saturating_add(1);
                    }
                }
            }

            for &s2 in &touched_s2 {
                let r2 = short_rows[s2];
                match self.cancel_and_tighten_pair(
                    r1,
                    r2,
                    &mut comb_coef,
                    &mut comb_err,
                    &mut comb_mark,
                    &mut comb_cols,
                    &mut comb_row,
                ) {
                    Ok(k) => tightened_total += k,
                    Err(()) => return Err(()),
                }
            }
        }

        if tightened_total > 0 && self.tighten_all() == Prop::Infeasible {
            return Err(());
        }
        Ok(tightened_total)
    }

    #[allow(clippy::too_many_arguments)]
    fn cancel_and_tighten_pair(
        &mut self,
        r1: usize,
        r2: usize,
        comb_coef: &mut [f64],
        comb_err: &mut [f64],
        comb_mark: &mut [bool],
        comb_cols: &mut Vec<usize>,
        comb_row: &mut Vec<(usize, f64)>,
    ) -> Result<usize, ()> {
        // Collect up to 2 shared unfixed pivot candidates `p` ordered by largest
        // activity span `|a1p| * (ub[p] - lb[p])` so cancelling `x` to bound `y`
        // and cancelling `y` to bound `x` are both tried on 2-variable links.
        let mut pivots: Vec<(usize, f64, f64, f64)> = Vec::new();
        for &(j, a1) in &self.rows[r1] {
            if a1 == 0.0 || self.lb[j] >= self.ub[j] {
                continue;
            }
            let Some(&(_, a2)) = self.rows[r2].iter().find(|&&(k, a2)| k == j && a2 != 0.0) else {
                continue;
            };
            let alpha = -a1 / a2;
            if !(1e-4..=1e4).contains(&alpha.abs()) {
                continue;
            }
            let width = self.ub[j] - self.lb[j];
            let res_p = a1 + alpha * a2;
            if !width.is_finite() && res_p != 0.0 {
                continue;
            }
            let span = if width.is_finite() { a1.abs() * width } else { 1e30 * a1.abs() };
            pivots.push((j, alpha, res_p, span));
        }
        if pivots.is_empty() {
            return Ok(0);
        }
        pivots.sort_by(|a, b| b.3.total_cmp(&a.3));
        pivots.truncate(2);

        let mut total_count = 0usize;
        for (p, alpha, res_p, _) in pivots {
            total_count +=
                self.cancel_with_pivot(r1, r2, p, alpha, res_p, comb_coef, comb_err, comb_mark, comb_cols, comb_row)?;
        }
        Ok(total_count)
    }

    #[allow(clippy::too_many_arguments)]
    fn cancel_with_pivot(
        &mut self,
        r1: usize,
        r2: usize,
        p: usize,
        alpha: f64,
        res_p: f64,
        comb_coef: &mut [f64],
        comb_err: &mut [f64],
        comb_mark: &mut [bool],
        comb_cols: &mut Vec<usize>,
        comb_row: &mut Vec<(usize, f64)>,
    ) -> Result<usize, ()> {
        // Valid sides `[cl, cu]` of `r1 + alpha * r2`.
        let (l2_for_u, u2_for_l) = if alpha > 0.0 { (self.ru[r2], self.rl[r2]) } else { (self.rl[r2], self.ru[r2]) };
        let cu = if self.ru[r1].is_finite() && l2_for_u.is_finite() {
            let p2 = alpha * l2_for_u;
            let mag = self.ru[r1].abs() + p2.abs();
            self.ru[r1] + p2 + 1e-12 * mag
        } else {
            f64::INFINITY
        };
        let cl = if self.rl[r1].is_finite() && u2_for_l.is_finite() {
            let p2 = alpha * u2_for_l;
            let mag = self.rl[r1].abs() + p2.abs();
            self.rl[r1] + p2 - 1e-12 * mag
        } else {
            f64::NEG_INFINITY
        };
        if !cl.is_finite() && !cu.is_finite() {
            return Ok(0);
        }

        comb_cols.clear();
        for &(j, a1) in &self.rows[r1] {
            comb_mark[j] = true;
            comb_cols.push(j);
            comb_coef[j] = a1;
            comb_err[j] = a1.abs();
        }
        for &(j, a2) in &self.rows[r2] {
            let term = alpha * a2;
            if !comb_mark[j] {
                comb_mark[j] = true;
                comb_cols.push(j);
                comb_coef[j] = term;
                comb_err[j] = term.abs();
            } else {
                comb_coef[j] += term;
                comb_err[j] += term.abs();
            }
        }
        comb_coef[p] = res_p;

        // Account for ULP cancellation error on every combined column: if a
        // near-cancelled column has an infinite bound in the dangerous direction,
        // abort cleanly so no unsound bound is ever derived.
        let mut extra_slack = 0.0f64;
        comb_row.clear();
        let mut abort = false;
        for &j in comb_cols.iter() {
            let c = comb_coef[j];
            let e = 1e-12 * comb_err[j];
            if e > 0.0 {
                let bmax = self.lb[j].abs().max(self.ub[j].abs());
                if !bmax.is_finite() {
                    // Only safe if `j != p` was untouched in one of the rows with exact power-of-2 alpha,
                    // otherwise skip conservative-safely when `|c| <= 1e-9 * comb_err[j]`.
                    if c.abs() <= 1e-9 * comb_err[j] {
                        abort = true;
                    }
                } else {
                    extra_slack += e * bmax;
                }
            }
            if c.abs() > 1e-12 * comb_err[j] {
                comb_row.push((j, c));
            } else if c != 0.0 {
                let bmax = self.lb[j].abs().max(self.ub[j].abs());
                if bmax.is_finite() {
                    extra_slack += c.abs() * bmax;
                } else {
                    abort = true;
                }
            }
            comb_mark[j] = false;
            comb_coef[j] = 0.0;
            comb_err[j] = 0.0;
        }
        if abort || comb_row.is_empty() {
            return Ok(0);
        }

        let rl = if cl.is_finite() { cl - extra_slack } else { f64::NEG_INFINITY };
        let ru = if cu.is_finite() { cu + extra_slack } else { f64::INFINITY };
        let act = activity(comb_row, &self.lb, &self.ub);
        let err = 1e-12 * act.mag;
        let tol = 1e-6 * (1.0 + rl.abs().min(ru.abs()).min(1e6)) + err;
        if (act.min_inf == 0 && act.min > ru + tol) || (act.max_inf == 0 && act.max < rl - tol) {
            return Err(());
        }
        let useful_u = ru.is_finite() && act.min_inf <= 1;
        let useful_l = rl.is_finite() && act.max_inf <= 1;
        if !useful_u && !useful_l {
            return Ok(0);
        }

        let mut count = 0usize;
        for &(j, a) in comb_row.iter() {
            if j == p || a.abs() < 1e-6 || err / a.abs() > 1e-3 || self.lb[j] >= self.ub[j] {
                continue;
            }
            let (lo, hi) = if a > 0.0 { (a * self.lb[j], a * self.ub[j]) } else { (a * self.ub[j], a * self.lb[j]) };
            let mut nl = f64::NEG_INFINITY;
            let mut nu = f64::INFINITY;
            if useful_u {
                let rest = if lo.is_finite() {
                    (act.min_inf == 0).then_some(act.min - lo)
                } else {
                    (act.min_inf == 1).then_some(act.min)
                };
                if let Some(r) = rest {
                    let v = (ru + err - r) / a;
                    if a > 0.0 { nu = nu.min(v) } else { nl = nl.max(v) }
                }
            }
            if useful_l {
                let rest = if hi.is_finite() {
                    (act.max_inf == 0).then_some(act.max - hi)
                } else {
                    (act.max_inf == 1).then_some(act.max)
                };
                if let Some(r) = rest {
                    let v = (rl - err - r) / a;
                    if a > 0.0 { nl = nl.max(v) } else { nu = nu.min(v) }
                }
            }
            if self.is_int[j] {
                nl = (nl - 1e-6).ceil();
                nu = (nu + 1e-6).floor();
            }
            let mut ch = false;
            if (!self.lb[j].is_finite() || nl > self.lb[j] + 1e-6 * (1.0 + self.lb[j].abs())) && nl.is_finite() && nl.abs() < 1e9
            {
                self.lb[j] = nl;
                ch = true;
            }
            if (!self.ub[j].is_finite() || nu < self.ub[j] - 1e-6 * (1.0 + self.ub[j].abs())) && nu.is_finite() && nu.abs() < 1e9
            {
                self.ub[j] = nu;
                ch = true;
            }
            if ch {
                count += 1;
                if self.lb[j] > self.ub[j] {
                    if self.lb[j] > self.ub[j] + 1e-6 * (1.0 + self.ub[j].abs()) || self.is_int[j] {
                        return Err(());
                    }
                    let mid = 0.5 * (self.lb[j] + self.ub[j]);
                    self.lb[j] = mid;
                    self.ub[j] = mid;
                }
            }
        }
        Ok(count)
    }
}
