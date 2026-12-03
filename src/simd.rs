//! Portable 4-way unrolled dense and sparse linear-algebra kernels.
//!
//! All floating-point reductions use 4 independent accumulators to break FMA
//! dependency chains and let LLVM auto-vectorize cleanly across architectures.

/// Dot product `sum_i a[i] * b[i]`.
#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    for (ca, cb) in ac.iter().zip(bc) {
        s0 = ca[0].mul_add(cb[0], s0);
        s1 = ca[1].mul_add(cb[1], s1);
        s2 = ca[2].mul_add(cb[2], s2);
        s3 = ca[3].mul_add(cb[3], s3);
    }
    for (&x, &y) in ar.iter().zip(br) {
        s0 = x.mul_add(y, s0);
    }
    (s0 + s1) + (s2 + s3)
}

/// Squared Euclidean norm `sum_i a[i] * a[i]`.
#[inline]
pub(crate) fn norm_sq(a: &[f64]) -> f64 {
    dot(a, a)
}

/// `y[i] += alpha * x[i]`.
#[inline]
pub(crate) fn axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
    let n = y.len().min(x.len());
    for (yi, &xi) in y[..n].iter_mut().zip(&x[..n]) {
        *yi = alpha.mul_add(xi, *yi);
    }
}

/// `y[i] -= alpha * x[i]`.
#[inline]
pub(crate) fn axpy_sub(y: &mut [f64], alpha: f64, x: &[f64]) {
    axpy(y, -alpha, x);
}

/// `y[i] = x[i] + beta * y[i]`.
#[inline]
pub(crate) fn xpay(y: &mut [f64], beta: f64, x: &[f64]) {
    let n = y.len().min(x.len());
    for (yi, &xi) in y[..n].iter_mut().zip(&x[..n]) {
        *yi = beta.mul_add(*yi, xi);
    }
}

/// `y[i] *= alpha`.
#[inline]
pub(crate) fn scale(y: &mut [f64], alpha: f64) {
    for v in y.iter_mut() {
        *v *= alpha;
    }
}

/// NaN-propagating infinity norm `max_i |v[i]|`.
#[inline]
pub(crate) fn inf_norm(v: &[f64]) -> f64 {
    let mut m0 = 0.0f64;
    let mut m1 = 0.0f64;
    let mut m2 = 0.0f64;
    let mut m3 = 0.0f64;
    let (chunks, rem) = v.as_chunks::<4>();
    for c in chunks {
        let a0 = c[0].abs();
        let a1 = c[1].abs();
        let a2 = c[2].abs();
        let a3 = c[3].abs();
        if a0.is_nan() || a1.is_nan() || a2.is_nan() || a3.is_nan() {
            return f64::NAN;
        }
        if a0 > m0 {
            m0 = a0;
        }
        if a1 > m1 {
            m1 = a1;
        }
        if a2 > m2 {
            m2 = a2;
        }
        if a3 > m3 {
            m3 = a3;
        }
    }
    let mut m = m0.max(m1).max(m2.max(m3));
    for &x in rem {
        let a = x.abs();
        if a.is_nan() {
            return f64::NAN;
        }
        if a > m {
            m = a;
        }
    }
    m
}

/// Dense dual steepest-edge weight update:
/// `w[i] = (w[i] + r * (r * wp - 2.0 * tau[i])).max(1e-4)` where `r = col[i] * inv_alpha_c`.
#[inline]
pub(crate) fn dse_update_dense(w: &mut [f64], col: &[f64], tau: &[f64], inv_alpha_c: f64, wp: f64) {
    let n = w.len().min(col.len()).min(tau.len());
    for ((wi, &a), &ti) in w[..n].iter_mut().zip(&col[..n]).zip(&tau[..n]) {
        let r = a * inv_alpha_c;
        let nw = r.mul_add(r.mul_add(wp, -2.0 * ti), *wi);
        *wi = nw.max(1e-4);
    }
}

/// 4-way unrolled gather dot product `sum_q vals[q] * v[idx[q]]`.
///
/// # Safety
/// Every element of `idx` must be `< v.len()`.
#[inline(always)]
pub(crate) unsafe fn sparse_dot_u32_unchecked(vals: &[f64], idx: &[u32], v: &[f64]) -> f64 {
    let n = vals.len().min(idx.len());
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    let mut q = 0;
    while q + 3 < n {
        // SAFETY: q + 3 < n <= vals.len(), idx.len(); caller guarantees idx[*] < v.len().
        unsafe {
            s0 = vals.get_unchecked(q).mul_add(*v.get_unchecked(*idx.get_unchecked(q) as usize), s0);
            s1 = vals.get_unchecked(q + 1).mul_add(*v.get_unchecked(*idx.get_unchecked(q + 1) as usize), s1);
            s2 = vals.get_unchecked(q + 2).mul_add(*v.get_unchecked(*idx.get_unchecked(q + 2) as usize), s2);
            s3 = vals.get_unchecked(q + 3).mul_add(*v.get_unchecked(*idx.get_unchecked(q + 3) as usize), s3);
        }
        q += 4;
    }
    while q < n {
        // SAFETY: q < n <= vals.len(), idx.len(); caller guarantees idx[q] < v.len().
        unsafe {
            s0 = vals.get_unchecked(q).mul_add(*v.get_unchecked(*idx.get_unchecked(q) as usize), s0);
        }
        q += 1;
    }
    (s0 + s1) + (s2 + s3)
}

/// Safe 4-way unrolled gather dot product `sum_q vals[q] * v[idx[q]]` with `usize` indices.
#[inline(always)]
pub(crate) fn sparse_dot_usize(vals: &[f64], idx: &[usize], v: &[f64]) -> f64 {
    let n = vals.len().min(idx.len());
    let (vals, idx) = (&vals[..n], &idx[..n]);
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    let mut q = 0;
    while q + 3 < n {
        s0 = vals[q].mul_add(v[idx[q]], s0);
        s1 = vals[q + 1].mul_add(v[idx[q + 1]], s1);
        s2 = vals[q + 2].mul_add(v[idx[q + 2]], s2);
        s3 = vals[q + 3].mul_add(v[idx[q + 3]], s3);
        q += 4;
    }
    while q < n {
        s0 = vals[q].mul_add(v[idx[q]], s0);
        q += 1;
    }
    (s0 + s1) + (s2 + s3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels_match_scalar_across_lengths() {
        for n in [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 129] {
            let a: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
            let b: Vec<f64> = (0..n).map(|i| (i as f64 * 0.73).cos()).collect();
            let d_ref: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            assert!((dot(&a, &b) - d_ref).abs() < 1e-12, "dot mismatch at n={n}");

            let mut y = a.clone();
            axpy(&mut y, -2.5, &b);
            for i in 0..n {
                assert!((y[i] - (a[i] - 2.5 * b[i])).abs() < 1e-12, "axpy mismatch at n={n} i={i}");
            }

            let mut w: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 * 0.1).collect();
            let mut w_ref = w.clone();
            let inv_ac = 0.5;
            let wp = 3.25;
            dse_update_dense(&mut w, &a, &b, inv_ac, wp);
            for i in 0..n {
                let r = a[i] * inv_ac;
                w_ref[i] = (w_ref[i] - 2.0 * r * b[i] + r * r * wp).max(1e-4);
                assert!((w[i] - w_ref[i]).abs() < 1e-12, "dse_update mismatch at n={n} i={i}");
            }
        }
    }

    #[test]
    fn inf_norm_propagates_nan() {
        assert_eq!(inf_norm(&[]), 0.0);
        assert_eq!(inf_norm(&[-3.0, 2.0, -5.0, 1.0, 4.0]), 5.0);
        assert!(inf_norm(&[1.0, 2.0, f64::NAN, 4.0]).is_nan());
        assert!(inf_norm(&[1.0, 2.0, 3.0, 4.0, f64::NAN]).is_nan());
    }
}
