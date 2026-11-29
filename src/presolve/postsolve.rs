//! Postsolve: restore primal values, duals, reduced costs and basis from a
//! presolved solution.

use super::{Op, Presolved, Restored, Snapshot};
use crate::problem::{Problem, Sense};
use crate::solution::BasisStatus as St;

impl Snapshot {
    /// Reduced cost (model sense) of this column snapshot, excluding row `skip`.
    fn reduced_cost(&self, sense: Sense, y: &[f64], skip: usize) -> f64 {
        let sign = if sense == Sense::Maximize { -1.0 } else { 1.0 };
        let mut d = sign * self.cost;
        for &(i, a) in &self.entries {
            if i != skip {
                d -= a * y[i];
            }
        }
        d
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
        let rc_snap = |y: &[f64], col: &Snapshot, skip: usize| col.reduced_cost(orig.sense, y, skip);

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
                Op::Sparsify { q, r, s } => {
                    // A' = A with row r - s q: y_r = y'_r, y_q = y'_q - s y'_r
                    y[q] -= s * y[r];
                }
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
                    let mut done = false;
                    if (with_duals || with_basis) && st != St::Basic {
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
                        if xj.is_finite() && xk.is_finite() && (xj + lambda * xk - v).abs() <= 1e-7 * (1.0 + v.abs()) {
                            x[j] = xj;
                            x[k] = xk;
                            cstat[j] = sj;
                            cstat[k] = sk;
                            done = true;
                        }
                    }
                    if !done {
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
        Restored { x, duals: with_duals.then_some(y), reduced_costs, basis: with_basis.then_some((rstat, cstat)) }
    }
}
