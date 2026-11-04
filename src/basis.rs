//! Basis inverse maintenance.
//!
//! The basis inverse is stored explicitly as a dense `m x m` matrix. It is
//! rebuilt from scratch by Gauss-Jordan elimination with partial pivoting and
//! updated after each simplex pivot with a rank-one (product form) update.
//! This is simple and robust for small and medium problems; memory and time
//! grow as `O(m^2)` per iteration.

/// Dense explicit basis inverse.
#[derive(Debug, Clone)]
pub(crate) struct BasisInverse {
    m: usize,
    /// Row-major `m x m` matrix `B^{-1}`.
    inv: Vec<f64>,
}

/// Result of an attempted factorization.
pub(crate) enum Factorization {
    Ok(BasisInverse),
    /// Basis is singular: lists basis positions whose columns are dependent and
    /// rows that were left without a pivot (same length).
    Singular {
        bad_positions: Vec<usize>,
        free_rows: Vec<usize>,
    },
}

const PIVOT_TOL: f64 = 1e-11;

impl BasisInverse {
    /// Factorize the basis whose `k`-th column is given by `column(k)` as a list
    /// of `(row, value)` pairs.
    pub fn factorize<F>(m: usize, mut column: F) -> Factorization
    where
        F: FnMut(usize, &mut dyn FnMut(usize, f64)),
    {
        // work = B (row-major), inv = I
        let mut work = vec![0.0; m * m];
        for k in 0..m {
            column(k, &mut |i, v| work[i * m + k] += v);
        }
        let mut inv = vec![0.0; m * m];
        for i in 0..m {
            inv[i * m + i] = 1.0;
        }
        let mut row_used = vec![false; m];
        let mut piv_row = vec![usize::MAX; m];
        let mut bad = Vec::new();

        for c in 0..m {
            // partial pivoting among rows not yet used, relative to column scale
            let mut best = usize::MAX;
            let mut best_abs = 0.0;
            let mut col_max: f64 = 0.0;
            for r in 0..m {
                let a = work[r * m + c].abs();
                col_max = col_max.max(a);
                if !row_used[r] && a > best_abs {
                    best_abs = a;
                    best = r;
                }
            }
            if best == usize::MAX || best_abs <= PIVOT_TOL * col_max.max(1.0) {
                bad.push(c);
                continue;
            }
            let r = best;
            row_used[r] = true;
            piv_row[c] = r;
            let p = 1.0 / work[r * m + c];
            for k in 0..m {
                work[r * m + k] *= p;
                inv[r * m + k] *= p;
            }
            for i in 0..m {
                if i == r {
                    continue;
                }
                let f = work[i * m + c];
                if f == 0.0 {
                    continue;
                }
                let (wr, wi) = two_rows(&mut work, m, r, i);
                for k in 0..m {
                    wi[k] -= f * wr[k];
                }
                let (ir, ii) = two_rows(&mut inv, m, r, i);
                for k in 0..m {
                    ii[k] -= f * ir[k];
                }
            }
        }

        if !bad.is_empty() {
            let free_rows: Vec<usize> = (0..m).filter(|&r| !row_used[r]).collect();
            debug_assert_eq!(free_rows.len(), bad.len());
            return Factorization::Singular { bad_positions: bad, free_rows };
        }

        // inv * B = P with P[piv_row[c]][c] = 1, hence B^{-1} = P^T inv.
        let mut out = vec![0.0; m * m];
        for c in 0..m {
            let r = piv_row[c];
            out[c * m..(c + 1) * m].copy_from_slice(&inv[r * m..(r + 1) * m]);
        }
        Factorization::Ok(BasisInverse { m, inv: out })
    }

    /// Row `p` of `B^{-1}`.
    pub fn row(&self, p: usize) -> &[f64] {
        &self.inv[p * self.m..(p + 1) * self.m]
    }

    /// Compute `B^{-1} v` for a sparse vector `v` given as `(row, value)` pairs.
    pub fn ftran_sparse(&self, v: &[(usize, f64)], out: &mut [f64]) {
        let m = self.m;
        out.fill(0.0);
        for &(k, a) in v {
            for i in 0..m {
                out[i] += self.inv[i * m + k] * a;
            }
        }
    }

    /// Compute `B^{-1} v` for a dense vector `v`.
    pub fn ftran_dense(&self, v: &[f64], out: &mut [f64]) {
        let m = self.m;
        for i in 0..m {
            let row = &self.inv[i * m..(i + 1) * m];
            out[i] = row.iter().zip(v).map(|(a, b)| a * b).sum();
        }
    }

    /// Compute `y^T = c^T B^{-1}` for a dense vector `c`.
    pub fn btran_dense(&self, c: &[f64], out: &mut [f64]) {
        let m = self.m;
        out.fill(0.0);
        for i in 0..m {
            let ci = c[i];
            if ci == 0.0 {
                continue;
            }
            let row = &self.inv[i * m..(i + 1) * m];
            for k in 0..m {
                out[k] += ci * row[k];
            }
        }
    }

    /// Update the inverse after replacing basis column `p` by a column whose
    /// representation in the current basis is `alpha = B^{-1} a_q`.
    pub fn update(&mut self, p: usize, alpha: &[f64]) {
        let m = self.m;
        let piv = alpha[p];
        let inv_piv = 1.0 / piv;
        for k in 0..m {
            self.inv[p * m + k] *= inv_piv;
        }
        for i in 0..m {
            if i == p || alpha[i] == 0.0 {
                continue;
            }
            let f = alpha[i];
            let (rp, ri) = two_rows(&mut self.inv, m, p, i);
            for k in 0..m {
                ri[k] -= f * rp[k];
            }
        }
    }
}

/// Borrow row `a` immutably and row `b` mutably from a row-major matrix.
fn two_rows(mat: &mut [f64], m: usize, a: usize, b: usize) -> (&[f64], &mut [f64]) {
    debug_assert_ne!(a, b);
    if a < b {
        let (lo, hi) = mat.split_at_mut(b * m);
        (&lo[a * m..(a + 1) * m], &mut hi[..m])
    } else {
        let (lo, hi) = mat.split_at_mut(a * m);
        (&hi[..m], &mut lo[b * m..(b + 1) * m])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_of_small_matrix() {
        // B = [[2, 1], [1, 3]] given column-wise
        let cols = [vec![(0, 2.0), (1, 1.0)], vec![(0, 1.0), (1, 3.0)]];
        let f = BasisInverse::factorize(2, |k, push| {
            for &(i, v) in &cols[k] {
                push(i, v)
            }
        });
        let Factorization::Ok(b) = f else { panic!("singular") };
        let mut out = [0.0; 2];
        b.ftran_dense(&[3.0, 4.0], &mut out); // solve B x = (3,4) -> x = (1, 1)
        assert!((out[0] - 1.0).abs() < 1e-12 && (out[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn detects_singular() {
        let cols = [vec![(0, 1.0), (1, 1.0)], vec![(0, 2.0), (1, 2.0)]];
        let f = BasisInverse::factorize(2, |k, push| {
            for &(i, v) in &cols[k] {
                push(i, v)
            }
        });
        match f {
            Factorization::Singular { bad_positions, free_rows } => {
                assert_eq!(bad_positions, vec![1]);
                assert_eq!(free_rows.len(), 1);
            }
            Factorization::Ok(_) => panic!("expected singular"),
        }
    }
}
