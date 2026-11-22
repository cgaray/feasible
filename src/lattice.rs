//! Exact integer lattice algorithms for MIP feasibility and reformulation.
//!
//! Uses checked `i128` arithmetic throughout and aborts cleanly on overflow so
//! pathological coefficients never panic or produce false infeasibility proofs.

use crate::model::Model;

/// Check whether the pure-integer equality rows of `model` have no simultaneous
/// integer solution `A x = b` (`x in Z^n`), even when every individual row has
/// `gcd == 1` and the LP relaxation is feasible.
///
/// Uses exact column-operation Hermite Normal Form (`A U = [H | 0]`) over `i128`
/// on small-to-medium integer equality subsystems (`m_e <= 32, n_e <= 128`).
pub(crate) fn diophantine_infeasible(model: &Model) -> bool {
    let integral = |v: f64| v.is_finite() && v.abs() < 1e12 && v.fract() == 0.0;
    let m = model.rows.len();
    let n = model.cols.len();
    let mut rows: Vec<Vec<(usize, i128)>> = vec![Vec::new(); m];
    for (j, col) in model.cols.iter().enumerate() {
        for &(i, a) in &col.coefs {
            if a != 0.0 {
                if !col.integer || !integral(a) {
                    // Mark row as non-integral with sentinel usize::MAX.
                    rows[i].push((usize::MAX, 0));
                } else {
                    rows[i].push((j, a as i128));
                }
            }
        }
    }
    // Collect pure-integer equality rows.
    let mut eq_rows: Vec<(Vec<(usize, i128)>, i128)> = Vec::new();
    for (i, r) in model.rows.iter().enumerate() {
        if r.lb != r.ub || !integral(r.lb) || rows[i].is_empty() {
            continue;
        }
        if rows[i].iter().any(|&(j, _)| j == usize::MAX) {
            continue;
        }
        eq_rows.push((std::mem::take(&mut rows[i]), r.lb as i128));
    }
    if eq_rows.len() < 2 || eq_rows.len() > 32 {
        return false;
    }
    // Map active columns to compact 0..nc.
    let mut col_map = vec![usize::MAX; n];
    let mut nc = 0usize;
    for (row, _) in &eq_rows {
        for &(j, _) in row {
            if col_map[j] == usize::MAX {
                col_map[j] = nc;
                nc += 1;
            }
        }
    }
    if nc == 0 || nc > 128 {
        return false;
    }
    let nr = eq_rows.len();
    // Dense column-major matrix A (nr x nc) + rhs b (nr).
    let mut cols: Vec<Vec<i128>> = vec![vec![0; nr]; nc];
    let mut rhs: Vec<i128> = Vec::with_capacity(nr);
    for (r, (row, b)) in eq_rows.iter().enumerate() {
        for &(j, a) in row {
            cols[col_map[j]][r] = a;
        }
        rhs.push(*b);
    }
    hnf_infeasible(&mut cols, &rhs).unwrap_or(false)
}

/// Checked column-operation HNF (`A U = [H | 0]`) + exact integer forward solve
/// `H y = b`. Returns `Some(true)` if provably infeasible in `Z^n`,
/// `Some(false)` if a simultaneous integer solution exists, or `None` on `i128`
/// overflow (inconclusive).
fn hnf_infeasible(cols: &mut [Vec<i128>], rhs: &[i128]) -> Option<bool> {
    let nr = rhs.len();
    let nc = cols.len();
    let mut rank = 0usize;
    let mut pivot_rows: Vec<usize> = Vec::new();
    for r in 0..nr {
        // Reduce entries in row `r` across columns `rank..nc` until at most one
        // non-zero remains (Euclidean column operations preserve Z^n image).
        loop {
            let mut min_col = None;
            let mut min_abs = i128::MAX;
            let mut nz = 0usize;
            for (c, col) in cols.iter().enumerate().skip(rank) {
                let v = col[r];
                if v != 0 {
                    nz += 1;
                    let av = v.checked_abs()?;
                    if av < min_abs {
                        min_abs = av;
                        min_col = Some(c);
                    }
                }
            }
            if nz == 0 {
                break;
            }
            let p = min_col.unwrap();
            cols.swap(rank, p);
            if cols[rank][r] < 0 {
                for x in &mut cols[rank] {
                    *x = x.checked_neg()?;
                }
            }
            if nz == 1 {
                // Reduce columns to the left (0..rank) modulo pivot cols[rank][r]
                // to keep entries small and prevent coefficient blowup.
                let piv = cols[rank][r];
                for c in 0..rank {
                    let q = cols[c][r].div_euclid(piv);
                    if q != 0 {
                        for row in r..nr {
                            let prod = q.checked_mul(cols[rank][row])?;
                            cols[c][row] = cols[c][row].checked_sub(prod)?;
                        }
                    }
                }
                pivot_rows.push(r);
                rank += 1;
                break;
            }
            let piv = cols[rank][r];
            for c in (rank + 1)..nc {
                let v = cols[c][r];
                if v != 0 {
                    let q = v / piv;
                    if q != 0 {
                        for row in r..nr {
                            let prod = q.checked_mul(cols[rank][row])?;
                            cols[c][row] = cols[c][row].checked_sub(prod)?;
                        }
                    }
                }
            }
        }
    }
    // Forward-solve H y = rhs over Z: H has pivots at (pivot_rows[k], k).
    let mut y = vec![0i128; rank];
    let mut cur_p = 0usize;
    for r in 0..nr {
        let mut rem = rhs[r];
        for (k, &yk) in y.iter().enumerate().take(cur_p) {
            let prod = cols[k][r].checked_mul(yk)?;
            rem = rem.checked_sub(prod)?;
        }
        if cur_p < rank && pivot_rows[cur_p] == r {
            let piv = cols[cur_p][r];
            if rem % piv != 0 {
                return Some(true);
            }
            y[cur_p] = rem / piv;
            cur_p += 1;
        } else if rem != 0 {
            return Some(true);
        }
    }
    Some(false)
}

/// Classic LLL lattice basis reduction (Lenstra, Lenstra & Lovász 1982) on
/// integer basis vectors `basis[0..k]` (each of length `d`), with checked `i128`
/// unimodular updates and Lovász parameter `delta = 0.75`. Returns `true` if
/// reduction completed without `i128` overflow.
#[allow(dead_code)]
pub(crate) fn lll_reduce(basis: &mut [Vec<i128>]) -> bool {
    let n = basis.len();
    if n <= 1 {
        return true;
    }
    let d = basis[0].len();
    let compute_gs = |b: &[Vec<i128>]| -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>) {
        let mut ortho: Vec<Vec<f64>> = vec![vec![0.0; d]; n];
        let mut mu: Vec<Vec<f64>> = vec![vec![0.0; n]; n];
        let mut norm_sq: Vec<f64> = vec![0.0; n];
        for i in 0..n {
            for r in 0..d {
                ortho[i][r] = b[i][r] as f64;
            }
            for j in 0..i {
                if norm_sq[j] > 1e-18 {
                    let dot: f64 = (0..d).map(|r| b[i][r] as f64 * ortho[j][r]).sum();
                    let m = dot / norm_sq[j];
                    mu[i][j] = m;
                    for r in 0..d {
                        ortho[i][r] -= m * ortho[j][r];
                    }
                }
            }
            norm_sq[i] = ortho[i].iter().map(|v| v * v).sum();
        }
        (ortho, mu, norm_sq)
    };

    let (mut _ortho, mut mu, mut norm_sq) = compute_gs(basis);
    let mut k = 1usize;
    let mut steps = 0usize;
    let max_steps = 50 * n * n + 200;
    while k < n && steps < max_steps {
        steps += 1;
        // Size reduction
        for j in (0..k).rev() {
            if mu[k][j].abs() > 0.5 {
                let q = mu[k][j].round() as i128;
                if q != 0 {
                    for r in 0..d {
                        let Some(prod) = q.checked_mul(basis[j][r]) else { return false };
                        let Some(diff) = basis[k][r].checked_sub(prod) else { return false };
                        basis[k][r] = diff;
                    }
                    (_ortho, mu, norm_sq) = compute_gs(basis);
                }
            }
        }
        // Lovász condition
        if norm_sq[k] >= (0.75 - mu[k][k - 1] * mu[k][k - 1]) * norm_sq[k - 1] {
            k += 1;
        } else {
            basis.swap(k, k - 1);
            (_ortho, mu, norm_sq) = compute_gs(basis);
            k = k.saturating_sub(1).max(1);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Sense;

    #[test]
    fn detects_multirow_diophantine_infeasibility() {
        // x + 2y = 1, x + 4y = 2 -> individual row gcds are 1, LP feasible (x=0, y=0.5),
        // but 2y = 1 has no integer solution.
        let mut m = Model::new(Sense::Minimize);
        let x = m.add_int_var(0.0..=10.0, 1.0);
        let y = m.add_int_var(0.0..=10.0, 1.0);
        m.add_constr(x + 2.0 * y, 1.0);
        m.add_constr(x + 4.0 * y, 2.0);
        assert!(diophantine_infeasible(&m));

        // Feasible system: x + 2y = 3, x + 4y = 5 -> y = 1, x = 1.
        let mut m2 = Model::new(Sense::Minimize);
        let x2 = m2.add_int_var(0.0..=10.0, 1.0);
        let y2 = m2.add_int_var(0.0..=10.0, 1.0);
        m2.add_constr(x2 + 2.0 * y2, 3.0);
        m2.add_constr(x2 + 4.0 * y2, 5.0);
        assert!(!diophantine_infeasible(&m2));
    }

    #[test]
    fn lll_reduces_skewed_basis() {
        let mut b = vec![vec![1, 1, 1], vec![-1, 0, 2], vec![3, 5, 6]];
        assert!(lll_reduce(&mut b));
        let max_sq = b.iter().map(|v| v.iter().map(|x| x * x).sum::<i128>()).max().unwrap();
        assert!(max_sq <= 6, "expected short reduced basis, got {b:?}");
    }
}
