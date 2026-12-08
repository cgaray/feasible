//! Sparse LU factorization over the prime field `Z/pZ` (`p < 2^31`).
//!
//! Right-looking Gaussian elimination with a Markowitz-style pivot order
//! (sparsest column, then sparsest row in it). Over a field every non-zero
//! is an acceptable pivot, so there is no stability concern; a matrix that is
//! singular modulo `p` is reported with its unpivoted rows and columns.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub(crate) fn mul_mod(a: u64, b: u64, p: u64) -> u64 {
    a * b % p
}

pub(crate) fn pow_mod(mut a: u64, mut e: u64, p: u64) -> u64 {
    let mut r = 1u64;
    a %= p;
    while e > 0 {
        if e & 1 == 1 {
            r = mul_mod(r, a, p);
        }
        a = mul_mod(a, a, p);
        e >>= 1;
    }
    r
}

pub(crate) fn inv_mod(a: u64, p: u64) -> u64 {
    pow_mod(a, p - 2, p)
}

/// `L U` factors of a `k x k` matrix modulo `p`, in elimination order.
pub(crate) struct LuModP {
    pub p: u64,
    pub k: usize,
    piv_row: Vec<usize>,
    piv_col: Vec<usize>,
    piv_inv: Vec<u64>,
    /// Elimination multipliers of step `s`: `l_start[s]..l_start[s+1]`.
    l_start: Vec<usize>,
    l_row: Vec<u32>,
    l_val: Vec<u64>,
    /// Off-pivot entries of the pivot row of step `s`.
    u_start: Vec<usize>,
    u_col: Vec<u32>,
    u_val: Vec<u64>,
}

pub(crate) enum LuOutcome {
    Ok(LuModP),
    /// Rows and columns left without a pivot.
    Singular {
        rows: Vec<usize>,
        cols: Vec<usize>,
    },
}

/// Factor the matrix given by its columns (`(row, value mod p)`, non-zero
/// values, distinct rows per column).
pub(crate) fn factor(k: usize, cols: &[Vec<(usize, u64)>], p: u64) -> LuOutcome {
    let mut rows: Vec<Vec<(u32, u64)>> = vec![Vec::new(); k];
    let mut col_rows: Vec<Vec<u32>> = vec![Vec::new(); k];
    let mut col_cnt = vec![0usize; k];
    for (j, col) in cols.iter().enumerate() {
        for &(i, v) in col {
            debug_assert!(v != 0 && v < p);
            rows[i].push((j as u32, v));
            col_rows[j].push(i as u32);
            col_cnt[j] += 1;
        }
    }
    let mut row_done = vec![false; k];
    let mut col_done = vec![false; k];
    let mut col_dirty = vec![false; k];
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> = (0..k).map(|j| Reverse((col_cnt[j], j))).collect();
    let mut lu = LuModP {
        p,
        k,
        piv_row: Vec::with_capacity(k),
        piv_col: Vec::with_capacity(k),
        piv_inv: Vec::with_capacity(k),
        l_start: vec![0],
        l_row: Vec::new(),
        l_val: Vec::new(),
        u_start: vec![0],
        u_col: Vec::new(),
        u_val: Vec::new(),
    };
    let mut work = vec![0u64; k];
    let mut mark = vec![u32::MAX; k];
    let mut stamp = 0u32;
    let mut dead_cols = Vec::new();
    while let Some(Reverse((cnt, c))) = heap.pop() {
        if col_done[c] || cnt != col_cnt[c] {
            continue;
        }
        if cnt == 0 {
            col_done[c] = true;
            dead_cols.push(c);
            continue;
        }
        // sparsest active row holding column c
        let mut best: Option<(usize, usize)> = None;
        col_rows[c].retain(|&i| !row_done[i as usize]);
        if col_dirty[c] {
            col_rows[c].sort_unstable();
            col_rows[c].dedup();
            if col_rows[c].len() > cnt {
                col_rows[c].retain(|&i| rows[i as usize].iter().any(|&(j, _)| j as usize == c));
            }
        }
        for &i in &col_rows[c] {
            let len = rows[i as usize].len();
            if best.is_none_or(|(_, l)| len < l) {
                best = Some((i as usize, len));
            }
        }
        let (r, _) = best.expect("column count out of sync");
        let prow = std::mem::take(&mut rows[r]);
        let pv = prow.iter().find(|&&(j, _)| j as usize == c).unwrap().1;
        let pinv = inv_mod(pv, p);
        let others: Vec<u32> = col_rows[c].iter().copied().filter(|&i| i as usize != r).collect();
        for &i in &others {
            let i = i as usize;
            let row = std::mem::take(&mut rows[i]);
            stamp = stamp.wrapping_add(1);
            let mut new_row: Vec<(u32, u64)> = Vec::with_capacity(row.len() + prow.len());
            let mut aic = 0u64;
            for &(j, v) in &row {
                if j as usize == c {
                    aic = v;
                } else {
                    work[j as usize] = v;
                    mark[j as usize] = stamp;
                    new_row.push((j, 0));
                }
            }
            debug_assert!(aic != 0);
            let f = mul_mod(aic, pinv, p);
            lu.l_row.push(i as u32);
            lu.l_val.push(f);
            for &(j, u) in &prow {
                let ju = j as usize;
                if ju == c {
                    continue;
                }
                let t = p - mul_mod(f, u, p);
                if mark[ju] == stamp {
                    work[ju] = (work[ju] + t) % p;
                } else {
                    mark[ju] = stamp;
                    work[ju] = t % p;
                    new_row.push((j, 0));
                    col_cnt[ju] += 1;
                    col_rows[ju].push(i as u32);
                }
            }
            new_row.retain_mut(|e| {
                e.1 = work[e.0 as usize];
                if e.1 == 0 {
                    let ju = e.0 as usize;
                    col_cnt[ju] -= 1;
                    col_dirty[ju] = true;
                    false
                } else {
                    true
                }
            });
            rows[i] = new_row;
        }
        lu.l_start.push(lu.l_row.len());
        row_done[r] = true;
        col_done[c] = true;
        for &(j, u) in &prow {
            let ju = j as usize;
            if ju != c {
                col_cnt[ju] -= 1;
                heap.push(Reverse((col_cnt[ju], ju)));
                lu.u_col.push(j);
                lu.u_val.push(u);
            }
        }
        lu.u_start.push(lu.u_col.len());
        lu.piv_row.push(r);
        lu.piv_col.push(c);
        lu.piv_inv.push(pinv);
        col_rows[c] = Vec::new();
    }
    if lu.piv_row.len() < k {
        let rows = (0..k).filter(|&i| !row_done[i]).collect();
        let mut pivoted = vec![false; k];
        for &c in &lu.piv_col {
            pivoted[c] = true;
        }
        let cols: Vec<usize> = (0..k).filter(|&j| !pivoted[j]).collect();
        debug_assert!(dead_cols.iter().all(|&c| !pivoted[c]));
        return LuOutcome::Singular { rows, cols };
    }
    LuOutcome::Ok(lu)
}

impl LuModP {
    /// Solve `K x = b` (`b` indexed by row, overwritten); returns `x` by column.
    pub fn solve(&self, b: &mut [u64]) -> Vec<u64> {
        let p = self.p;
        for s in 0..self.piv_row.len() {
            let bp = b[self.piv_row[s]];
            if bp != 0 {
                for q in self.l_start[s]..self.l_start[s + 1] {
                    let i = self.l_row[q] as usize;
                    b[i] = (b[i] + p - mul_mod(self.l_val[q], bp, p)) % p;
                }
            }
        }
        let mut x = vec![0u64; self.k];
        for s in (0..self.piv_row.len()).rev() {
            let mut acc = b[self.piv_row[s]];
            for q in self.u_start[s]..self.u_start[s + 1] {
                let xj = x[self.u_col[q] as usize];
                if xj != 0 {
                    acc = (acc + p - mul_mod(self.u_val[q], xj, p)) % p;
                }
            }
            x[self.piv_col[s]] = mul_mod(acc, self.piv_inv[s], p);
        }
        x
    }

    /// Solve `K^T y = h` (`h` indexed by column, overwritten); returns `y`
    /// by row.
    pub fn solve_t(&self, h: &mut [u64]) -> Vec<u64> {
        let p = self.p;
        let mut y = vec![0u64; self.k];
        for s in 0..self.piv_row.len() {
            let w = mul_mod(h[self.piv_col[s]], self.piv_inv[s], p);
            y[self.piv_row[s]] = w;
            if w != 0 {
                for q in self.u_start[s]..self.u_start[s + 1] {
                    let j = self.u_col[q] as usize;
                    h[j] = (h[j] + p - mul_mod(self.u_val[q], w, p)) % p;
                }
            }
        }
        for s in (0..self.piv_row.len()).rev() {
            let mut acc = 0u64;
            for q in self.l_start[s]..self.l_start[s + 1] {
                acc = (acc + mul_mod(self.l_val[q], y[self.l_row[q] as usize], p)) % p;
            }
            let r = self.piv_row[s];
            y[r] = (y[r] + p - acc) % p;
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: u64 = 2147483647;

    fn matvec(cols: &[Vec<(usize, u64)>], x: &[u64], k: usize) -> Vec<u64> {
        let mut r = vec![0u64; k];
        for (j, col) in cols.iter().enumerate() {
            for &(i, v) in col {
                r[i] = (r[i] + mul_mod(v, x[j], P)) % P;
            }
        }
        r
    }

    #[test]
    fn random_solves() {
        let mut s = 12345u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for k in [1usize, 2, 5, 30, 80] {
            let mut cols: Vec<Vec<(usize, u64)>> = vec![Vec::new(); k];
            for (j, col) in cols.iter_mut().enumerate() {
                col.push((j, rnd() % (P - 1) + 1));
                for _ in 0..3 {
                    let i = (rnd() % k as u64) as usize;
                    if !col.iter().any(|e| e.0 == i) {
                        col.push((i, rnd() % (P - 1) + 1));
                    }
                }
            }
            let LuOutcome::Ok(lu) = factor(k, &cols, P) else { panic!("singular") };
            let b: Vec<u64> = (0..k).map(|_| rnd() % P).collect();
            let x = lu.solve(&mut b.clone());
            assert_eq!(matvec(&cols, &x, k), b);
            // transpose
            let mut tcols: Vec<Vec<(usize, u64)>> = vec![Vec::new(); k];
            for (j, col) in cols.iter().enumerate() {
                for &(i, v) in col {
                    tcols[i].push((j, v));
                }
            }
            let y = lu.solve_t(&mut b.clone());
            assert_eq!(matvec(&tcols, &y, k), b);
        }
    }

    #[test]
    fn singular_detected() {
        // columns 0 and 1 equal
        let cols = vec![vec![(0, 1), (1, 2)], vec![(0, 1), (1, 2)], vec![(2, 5)]];
        match factor(3, &cols, P) {
            LuOutcome::Singular { rows, cols } => {
                assert_eq!(rows.len(), 1);
                assert_eq!(cols.len(), 1);
            }
            LuOutcome::Ok(_) => panic!("not singular"),
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// For the 31-bit prime `P = 2^31 - 1` used by Dixon lifting, `mul_mod`
    /// never overflows `u64`, returns a canonical residue `< P`, and obeys
    /// identity/zero laws.
    #[kani::proof]
    fn mul_mod_no_overflow_and_canonical() {
        const P: u64 = 2147483647;
        let a: u64 = kani::any();
        let b: u64 = kani::any();
        kani::assume(a < P && b < P);
        let r = mul_mod(a, b, P);
        assert!(r < P);
        assert_eq!(mul_mod(a, 1, P), a);
        assert_eq!(mul_mod(a, 0, P), 0);
    }

    /// For every non-zero residue `a in Z/31Z`, `inv_mod(a, 31)` is its
    /// exact multiplicative inverse and an involution.
    #[kani::proof]
    #[kani::unwind(6)]
    fn inv_mod_is_multiplicative_inverse() {
        const P: u64 = 31;
        let a: u64 = kani::any();
        kani::assume(a >= 1 && a < P);
        let inv = inv_mod(a, P);
        assert!(inv >= 1 && inv < P);
        assert_eq!(mul_mod(a, inv, P), 1);
        assert_eq!(inv_mod(inv, P), a);
    }

    /// For any valid `2x2` LU factorization over `Z/7Z` (arbitrary pivot
    /// permutation, non-zero diagonal pivots, and off-diagonal L/U multipliers)
    /// and any RHS `b`, `solve` satisfies `K x = b (mod P)` and `solve_t`
    /// satisfies `K^T y = b (mod P)`.
    #[kani::proof]
    #[kani::unwind(5)]
    fn lu_solve_and_solve_t_2x2_exact() {
        const P: u64 = 7;
        let swap_r: bool = kani::any();
        let swap_c: bool = kani::any();
        let (r0, r1) = if swap_r { (1usize, 0usize) } else { (0usize, 1usize) };
        let (c0, c1) = if swap_c { (1usize, 0usize) } else { (0usize, 1usize) };

        let u00: u64 = kani::any();
        let u01: u64 = kani::any();
        let l10: u64 = kani::any();
        let u11: u64 = kani::any();
        let b0: u64 = kani::any();
        let b1: u64 = kani::any();
        kani::assume(u00 >= 1 && u00 < P);
        kani::assume(u11 >= 1 && u11 < P);
        kani::assume(u01 < P && l10 < P);
        kani::assume(b0 < P && b1 < P);

        // Exact inverses mod 7 (inv_mod itself is verified separately above).
        const INV7: [u64; 7] = [0, 1, 4, 5, 2, 3, 6];
        let inv0 = INV7[u00 as usize];
        let inv1 = INV7[u11 as usize];

        // Build `LuModP` directly matching the factor layout:
        // K[r0, c0] = u00, K[r0, c1] = u01,
        // K[r1, c0] = l10 * u00, K[r1, c1] = l10 * u01 + u11  (mod P).
        let lu = LuModP {
            p: P,
            k: 2,
            piv_row: vec![r0, r1],
            piv_col: vec![c0, c1],
            piv_inv: vec![inv0, inv1],
            l_start: vec![0, 1, 1],
            l_row: vec![r1 as u32],
            l_val: vec![l10],
            u_start: vec![0, 1, 1],
            u_col: vec![c1 as u32],
            u_val: vec![u01],
        };

        let mut k_mat = [[0u64; 2]; 2];
        k_mat[r0][c0] = u00;
        k_mat[r0][c1] = u01;
        k_mat[r1][c0] = mul_mod(l10, u00, P);
        k_mat[r1][c1] = (mul_mod(l10, u01, P) + u11) % P;

        let mut rhs = [b0, b1];
        let x = lu.solve(&mut rhs);
        assert_eq!((mul_mod(k_mat[0][0], x[0], P) + mul_mod(k_mat[0][1], x[1], P)) % P, b0);
        assert_eq!((mul_mod(k_mat[1][0], x[0], P) + mul_mod(k_mat[1][1], x[1], P)) % P, b1);

        let mut rhs_t = [b0, b1];
        let y = lu.solve_t(&mut rhs_t);
        assert_eq!((mul_mod(k_mat[0][0], y[0], P) + mul_mod(k_mat[1][0], y[1], P)) % P, b0);
        assert_eq!((mul_mod(k_mat[0][1], y[0], P) + mul_mod(k_mat[1][1], y[1], P)) % P, b1);
    }
}
