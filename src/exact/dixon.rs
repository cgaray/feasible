//! Exact solution of sparse integer linear systems by Dixon's p-adic
//! lifting (J. D. Dixon, "Exact solution of linear equations using p-adic
//! expansions", Numer. Math. 40, 1982) with output-sensitive termination:
//! rational reconstruction is attempted at geometrically spaced iterations
//! and every candidate is verified exactly, so the number of lifting steps
//! follows the size of the answer rather than the Hadamard bound (which is
//! only used as the guaranteed stopping point).
//!
//! The matrix is factored once modulo a word-size prime `p`; each lifting
//! step solves modulo `p` and updates the integer residual
//! `r <- (r - K d) / p`, which stays bounded by the size of `K`.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::modp::{LuModP, LuOutcome, factor};

/// Initial primes below `2^31` (products of two residues fit in `u64`).
pub(crate) const PRIMES: [u64; 3] = [2147483647, 2147483629, 2147483587];

/// Deterministic Miller–Rabin primality test (exact for all `n < 4_759_123_141`,
/// covering every `n < 2^31`).
fn is_prime_u31(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for p in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    let d = (n - 1) >> (n - 1).trailing_zeros();
    let s = (n - 1).trailing_zeros();
    let pow_mod = |mut base: u64, mut exp: u64| -> u64 {
        let mut acc = 1u128;
        let m = n as u128;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = (acc * base as u128) % m;
            }
            base = ((base as u128 * base as u128) % m) as u64;
            exp >>= 1;
        }
        acc as u64
    };
    'witness: for a in [2u64, 7, 61] {
        if a >= n {
            continue;
        }
        let mut x = pow_mod(a, d);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = ((x as u128 * x as u128) % n as u128) as u64;
            if x == n - 1 {
                continue 'witness;
            }
        }
        return false;
    }
    true
}

#[derive(Debug, Clone)]
enum Ent {
    S(i64),
    B(BigInt),
}

/// Square sparse integer matrix, column-wise.
pub(crate) struct IntMat {
    pub k: usize,
    col_start: Vec<usize>,
    row_idx: Vec<usize>,
    vals: Vec<Ent>,
    /// Bit size of the largest entry of each column / row.
    col_bits: Vec<u64>,
    row_bits: Vec<u64>,
    col_nnz: Vec<usize>,
    row_nnz: Vec<usize>,
}

impl IntMat {
    pub fn new(k: usize, cols: Vec<Vec<(usize, BigInt)>>) -> IntMat {
        let mut col_start = vec![0];
        let mut row_idx = Vec::new();
        let mut vals = Vec::new();
        let mut col_bits = vec![0u64; k];
        let mut row_bits = vec![0u64; k];
        let mut col_nnz = vec![0usize; k];
        let mut row_nnz = vec![0usize; k];
        for (j, col) in cols.into_iter().enumerate() {
            for (i, v) in col {
                if v.is_zero() {
                    continue;
                }
                let b = v.bits();
                col_bits[j] = col_bits[j].max(b);
                row_bits[i] = row_bits[i].max(b);
                col_nnz[j] += 1;
                row_nnz[i] += 1;
                row_idx.push(i);
                vals.push(if b <= 62 { Ent::S(v.to_i64().unwrap()) } else { Ent::B(v) });
            }
            col_start.push(row_idx.len());
        }
        IntMat { k, col_start, row_idx, vals, col_bits, row_bits, col_nnz, row_nnz }
    }

    /// Columns reduced modulo `p` (zero residues dropped).
    fn mod_p(&self, p: u64) -> Vec<Vec<(usize, u64)>> {
        (0..self.k)
            .map(|j| {
                (self.col_start[j]..self.col_start[j + 1])
                    .filter_map(|q| {
                        let r = match &self.vals[q] {
                            Ent::S(v) => v.rem_euclid(p as i64) as u64,
                            Ent::B(v) => v.mod_floor(&BigInt::from(p)).to_u64().unwrap(),
                        };
                        (r != 0).then_some((self.row_idx[q], r))
                    })
                    .collect()
            })
            .collect()
    }

    /// `log2` of Hadamard bounds: `(|det|, product of the column norms of
    /// the system matrix)`; the latter bounds the Cramer numerators divided
    /// by the right-hand side norm (every column norm is at least 1).
    fn det_bits(&self, trans: bool) -> (f64, f64) {
        let by_col: f64 = (0..self.k).map(|j| self.col_bits[j] as f64 + 0.5 * (self.col_nnz[j].max(1) as f64).log2()).sum();
        let by_row: f64 = (0..self.k).map(|i| self.row_bits[i] as f64 + 0.5 * (self.row_nnz[i].max(1) as f64).log2()).sum();
        (by_col.min(by_row), if trans { by_row } else { by_col })
    }

    /// Update the lifting residual `r <- r - K d` (or `r - K^T d`).
    fn sub_product(&self, r: &mut [Res], d: &[u64], trans: bool) {
        if trans {
            for j in 0..self.k {
                for q in self.col_start[j]..self.col_start[j + 1] {
                    let di = d[self.row_idx[q]];
                    if di != 0 {
                        r[j].sub_prod(&self.vals[q], di);
                    }
                }
            }
        } else {
            for j in 0..self.k {
                let dj = d[j];
                if dj != 0 {
                    for q in self.col_start[j]..self.col_start[j + 1] {
                        r[self.row_idx[q]].sub_prod(&self.vals[q], dj);
                    }
                }
            }
        }
    }

    /// Exact check `K num = den * b` (or `K^T num = den * b`).
    fn check_solution(&self, sol: &RatSol, b: &[BigInt], trans: bool) -> bool {
        let val = |q: usize| -> BigInt {
            match &self.vals[q] {
                Ent::S(v) => BigInt::from(*v),
                Ent::B(v) => v.clone(),
            }
        };
        let mut lhs = vec![BigInt::zero(); self.k];
        for j in 0..self.k {
            for q in self.col_start[j]..self.col_start[j + 1] {
                let i = self.row_idx[q];
                if trans {
                    if !sol.num[i].is_zero() {
                        lhs[j] += val(q) * &sol.num[i];
                    }
                } else if !sol.num[j].is_zero() {
                    lhs[i] += val(q) * &sol.num[j];
                }
            }
        }
        lhs.iter().zip(b).all(|(l, bi)| *l == bi * &sol.den)
    }
}

/// Residual entry: machine integer while it fits, big integer otherwise.
#[derive(Debug, Clone)]
enum Res {
    S(i128),
    B(BigInt),
}

impl Res {
    fn from_big(v: BigInt) -> Res {
        if v.bits() < 120 { Res::S(v.to_i128().unwrap()) } else { Res::B(v) }
    }

    fn rem(&self, p: u64) -> u64 {
        match self {
            Res::S(v) => v.rem_euclid(p as i128) as u64,
            Res::B(v) => v.mod_floor(&BigInt::from(p)).to_u64().unwrap(),
        }
    }

    /// `self -= a * d` with `d < 2^31`.
    fn sub_prod(&mut self, a: &Ent, d: u64) {
        match (&mut *self, a) {
            (Res::S(r), Ent::S(v)) => {
                let t = (*v as i128) * (d as i128);
                match r.checked_sub(t) {
                    Some(x) => *r = x,
                    None => *self = Res::B(BigInt::from(*r) - BigInt::from(t)),
                }
            }
            (Res::B(r), Ent::S(v)) => *r -= BigInt::from((*v as i128) * (d as i128)),
            (Res::S(r), Ent::B(v)) => *self = Res::B(BigInt::from(*r) - v * d),
            (Res::B(r), Ent::B(v)) => *r -= v * d,
        }
    }

    fn div_exact(&mut self, p: u64) {
        match self {
            Res::S(r) => {
                debug_assert!(*r % p as i128 == 0);
                *r /= p as i128;
            }
            Res::B(r) => {
                let q: BigInt = &*r / p;
                debug_assert!(&q * p == *r);
                *self = Res::from_big(q);
            }
        }
    }

    fn is_zero(&self) -> bool {
        match self {
            Res::S(r) => *r == 0,
            Res::B(r) => r.is_zero(),
        }
    }
}

/// A factorization of `K` modulo one of [`PRIMES`].
pub(crate) struct Factored {
    mat: IntMat,
    lu: LuModP,
}

#[allow(clippy::large_enum_variant)] // built once per factorization
pub(crate) enum FactorOutcome {
    Ok(Factored),
    Singular { rows: Vec<usize>, cols: Vec<usize> },
}

/// Factor `K` modulo the first prime for which it is non-singular. A matrix
/// singular modulo all of them is (almost surely) singular; its rank defect
/// is reported for the last prime, which is valid basis-repair information
/// either way (the pivoted part is non-singular modulo `p`, hence over Q).
pub(crate) fn factorize(mat: IntMat) -> FactorOutcome {
    let mut last = None;
    for &p in &PRIMES {
        match factor(mat.k, &mat.mod_p(p), p) {
            LuOutcome::Ok(lu) => return FactorOutcome::Ok(Factored { mat, lu }),
            LuOutcome::Singular { rows, cols } => last = Some((rows, cols)),
        }
    }
    // Try additional descending 31-bit primes so an unlucky product of `PRIMES`
    // (up to 11 primes, >340 bits) never causes false singularity.
    let extra = 8usize;
    let mut cand = *PRIMES.last().unwrap() - 2;
    let mut tried = 0;
    while tried < extra && cand > 3 {
        if is_prime_u31(cand) {
            tried += 1;
            match factor(mat.k, &mat.mod_p(cand), cand) {
                LuOutcome::Ok(lu) => return FactorOutcome::Ok(Factored { mat, lu }),
                LuOutcome::Singular { rows, cols } => last = Some((rows, cols)),
            }
        }
        cand -= 2;
    }
    let (rows, cols) = last.unwrap();
    FactorOutcome::Singular { rows, cols }
}

/// Exact rational solution `x = num / den` (`den > 0`).
pub(crate) struct RatSol {
    pub num: Vec<BigInt>,
    pub den: BigInt,
}

impl Factored {
    /// Solve `K x = b` (or `K^T x = b`) exactly.
    pub fn solve(&self, b: &[BigInt], trans: bool) -> Result<RatSol, String> {
        let k = self.mat.k;
        let p = self.lu.p;
        if b.iter().all(|v| v.is_zero()) {
            return Ok(RatSol { num: vec![BigInt::zero(); k], den: BigInt::one() });
        }
        // guaranteed stopping point from Hadamard / Cramer bounds
        let (det_bits, cramer_bits) = self.mat.det_bits(trans);
        let b_bits = b.iter().map(|v| v.bits()).max().unwrap_or(0) as f64 + 0.5 * (k as f64).log2();
        let need_bits = det_bits + cramer_bits + b_bits + 4.0;
        let max_iter = (need_bits / (p as f64).log2()).ceil() as usize + 2;

        let mut r: Vec<Res> = b.iter().cloned().map(Res::from_big).collect();
        let mut pending: Vec<Vec<u32>> = Vec::new();
        let mut acc: Vec<BigInt> = vec![BigInt::zero(); k];
        let mut acc_len = 0usize; // digits folded into acc
        let mut pow = PowCache::new(p);
        let mut next_check = 2usize;
        let mut iter = 0usize;
        loop {
            let mut rm: Vec<u64> = r.iter().map(|v| v.rem(p)).collect();
            let d = if trans { self.lu.solve_t(&mut rm) } else { self.lu.solve(&mut rm) };
            // r <- (r - K d) / p
            self.mat.sub_product(&mut r, &d, trans);
            for v in r.iter_mut() {
                v.div_exact(p);
            }
            pending.push(d.iter().map(|&v| v as u32).collect());
            iter += 1;
            let done = r.iter().all(Res::is_zero);
            if done || iter >= next_check || iter >= max_iter {
                // fold pending digits into the accumulators
                let n_new = pending.len();
                let shift = pow.get(acc_len);
                let mut digs = vec![0u32; n_new];
                for (i, a) in acc.iter_mut().enumerate() {
                    for (t, row) in pending.iter().enumerate() {
                        digs[t] = row[i];
                    }
                    let v = pow.combine(&digs);
                    if !v.is_zero() {
                        *a += v * &shift;
                    }
                }
                acc_len += n_new;
                pending.clear();
                if done {
                    // the expansion terminated: the solution is integral
                    return Ok(RatSol { num: acc, den: BigInt::one() });
                }
                let modulus = pow.get(acc_len);
                let half: BigInt = &modulus >> 1usize;
                // splits of the bound N D <= P/2: balanced, numerator-heavy
                // by the right-hand side size, and at the end the guaranteed
                // one (denominator up to the determinant bound)
                let mut splits: Vec<BigInt> = vec![half.sqrt()];
                let skew = (b_bits.ceil() as usize + 2).min(modulus.bits() as usize / 2);
                if skew > 8 {
                    splits.push((&half >> skew).sqrt());
                }
                if iter >= max_iter {
                    splits.push(BigInt::one() << (det_bits.ceil() as usize + 1));
                }
                for dbound in splits {
                    let nbound = &half / &dbound;
                    if let Some(sol) = reconstruct(&acc, &modulus, &nbound, &dbound)
                        && self.check(&sol, b, trans)
                    {
                        return Ok(sol);
                    }
                }
                if iter >= max_iter {
                    return Err("p-adic lifting exceeded the Hadamard bound".into());
                }
                next_check = (iter + iter / 3).max(iter + 2).min(max_iter);
            }
        }
    }

    /// Exact check `K num = den * b`.
    fn check(&self, sol: &RatSol, b: &[BigInt], trans: bool) -> bool {
        self.mat.check_solution(sol, b, trans)
    }
}

/// Powers of `p` and digit-vector evaluation by divide and conquer.
struct PowCache {
    p: u64,
    pows: HashMap<usize, BigInt>,
}

impl PowCache {
    fn new(p: u64) -> PowCache {
        PowCache { p, pows: HashMap::new() }
    }

    fn get(&mut self, e: usize) -> BigInt {
        if let Some(v) = self.pows.get(&e) {
            return v.clone();
        }
        let v = if e == 0 {
            BigInt::one()
        } else if e == 1 {
            BigInt::from(self.p)
        } else {
            let h = self.get(e / 2);
            let mut v = &h * &h;
            if e % 2 == 1 {
                v *= self.p;
            }
            v
        };
        self.pows.insert(e, v.clone());
        v
    }

    /// `sum_t d[t] p^t`.
    fn combine(&mut self, d: &[u32]) -> BigInt {
        if d.len() <= 8 {
            let mut v = BigInt::zero();
            for &x in d.iter().rev() {
                v = v * self.p + x;
            }
            return v;
        }
        let mid = d.len() / 2;
        let lo = self.combine(&d[..mid]);
        let hi = self.combine(&d[mid..]);
        if hi.is_zero() { lo } else { lo + hi * self.get(mid) }
    }
}

/// Vector rational reconstruction from residues modulo `modulus`, with a
/// running common denominator (most components then need no extended
/// Euclid at all).
fn reconstruct(acc: &[BigInt], modulus: &BigInt, nbound: &BigInt, dbound: &BigInt) -> Option<RatSol> {
    let half = modulus >> 1usize;
    let mut den = BigInt::one();
    // (numerator, index of the denominator version it is over)
    let mut parts: Vec<(BigInt, usize)> = Vec::with_capacity(acc.len());
    let mut dens: Vec<BigInt> = vec![BigInt::one()];
    for a in acc {
        let mut u = (a * &den).mod_floor(modulus);
        if u > half {
            u -= modulus;
        }
        if u.abs() <= *nbound {
            parts.push((u, dens.len() - 1));
            continue;
        }
        let (n, q) = ratrecon(&u.mod_floor(modulus), modulus, nbound, dbound)?;
        den *= &q;
        if den > *dbound {
            return None;
        }
        dens.push(den.clone());
        parts.push((n, dens.len() - 1));
    }
    let num = parts.into_iter().map(|(n, v)| if v + 1 == dens.len() { n } else { n * (&den / &dens[v]) }).collect();
    Some(RatSol { num, den })
}

/// `n / q` with `|n| <= nbound`, `0 < q <= dbound` and `n = q u (mod m)`,
/// by the extended Euclidean algorithm.
fn ratrecon(u: &BigInt, m: &BigInt, nbound: &BigInt, dbound: &BigInt) -> Option<(BigInt, BigInt)> {
    let (mut r0, mut r1) = (m.clone(), u.clone());
    let (mut t0, mut t1) = (BigInt::zero(), BigInt::one());
    while r1.abs() > *nbound {
        let (q, r2) = r0.div_rem(&r1);
        let t2 = &t0 - &q * &t1;
        r0 = std::mem::replace(&mut r1, r2);
        t0 = std::mem::replace(&mut t1, t2);
    }
    if t1.is_zero() || t1.abs() > *dbound {
        return None;
    }
    let (n, q) = if t1.is_negative() { (-r1, -t1) } else { (r1, t1) };
    if !n.gcd(&q).is_one() {
        return None;
    }
    Some((n, q))
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_rational::BigRational;

    fn big(v: i64) -> BigInt {
        BigInt::from(v)
    }

    #[test]
    fn small_system() {
        // [2 1; 1 3] x = [1; 2] -> x = (1/5, 3/5)
        let mat = IntMat::new(2, vec![vec![(0, big(2)), (1, big(1))], vec![(0, big(1)), (1, big(3))]]);
        let FactorOutcome::Ok(f) = factorize(mat) else { panic!() };
        let s = f.solve(&[big(1), big(2)], false).unwrap();
        let x: Vec<BigRational> = s.num.iter().map(|n| BigRational::new(n.clone(), s.den.clone())).collect();
        assert_eq!(x[0], BigRational::new(big(1), big(5)));
        assert_eq!(x[1], BigRational::new(big(3), big(5)));
        // transpose: [2 1; 1 3]^T = same (symmetric)
        let s = f.solve(&[big(1), big(2)], true).unwrap();
        assert_eq!(BigRational::new(s.num[1].clone(), s.den.clone()), BigRational::new(big(3), big(5)));
    }

    #[test]
    fn big_entries_and_hilbert() {
        // scaled Hilbert matrix (ill-conditioned) with large entries
        let n = 12usize;
        let l = 27720i64 * 23 * 19 * 17 * 13; // multiple of lcm(1..23)
        let cols: Vec<Vec<(usize, BigInt)>> =
            (0..n).map(|j| (0..n).map(|i| (i, big(l / (i + j + 1) as i64) * (BigInt::one() << 70usize))).collect()).collect();
        let mat = IntMat::new(n, cols.clone());
        let FactorOutcome::Ok(f) = factorize(mat) else { panic!() };
        let b: Vec<BigInt> = (0..n).map(|i| big(i as i64 - 5)).collect();
        for trans in [false, true] {
            let s = f.solve(&b, trans).unwrap();
            // verify independently
            for i in 0..n {
                let mut acc = BigRational::zero();
                for j in 0..n {
                    let a = if trans { &cols[i][j].1 } else { &cols[j][i].1 };
                    let xj = BigRational::new(s.num[j].clone(), s.den.clone());
                    acc += BigRational::from(a.clone()) * xj;
                }
                assert_eq!(acc, BigRational::from(b[i].clone()));
            }
        }
    }
}
