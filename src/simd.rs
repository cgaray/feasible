//! Vectorized dense and sparse linear-algebra kernels.
//!
//! Uses explicit NEON intrinsics on `aarch64`, runtime-dispatched AVX2+FMA on
//! `x86_64`, and 4-way unrolled portable fallbacks elsewhere (and under Miri).
//! All floating-point reductions use independent accumulators to break FMA
//! dependency chains and enable SIMD parallelism.

#[cfg(all(target_arch = "aarch64", not(miri)))]
use std::arch::aarch64::*;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use std::arch::x86_64::*;

/// Dot product `sum_i a[i] * b[i]`.
#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { dot_neon(a, b) }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if n >= 8 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA availability was just checked.
            return unsafe { dot_avx2(a, b) };
        }
        dot_scalar(a, b)
    }
    #[cfg(not(any(all(target_arch = "aarch64", not(miri)), all(target_arch = "x86_64", not(miri)))))]
    {
        dot_scalar(a, b)
    }
}

/// Squared Euclidean norm `sum_i a[i] * a[i]`.
#[inline]
pub(crate) fn norm_sq(a: &[f64]) -> f64 {
    dot(a, a)
}

/// Squared Euclidean distance `sum_i (a[i] - b[i])^2`.
#[inline]
pub(crate) fn dist_sq(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { dist_sq_neon(a, b) }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if n >= 8 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA availability was just checked.
            return unsafe { dist_sq_avx2(a, b) };
        }
        dist_sq_scalar(a, b)
    }
    #[cfg(not(any(all(target_arch = "aarch64", not(miri)), all(target_arch = "x86_64", not(miri)))))]
    {
        dist_sq_scalar(a, b)
    }
}

/// `y[i] += alpha * x[i]`.
#[inline]
pub(crate) fn axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
    let n = y.len().min(x.len());
    let (y, x) = (&mut y[..n], &x[..n]);
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { axpy_neon(y, alpha, x) }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if n >= 8 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA availability was just checked.
            unsafe { axpy_avx2(y, alpha, x) };
            return;
        }
        axpy_scalar(y, alpha, x);
    }
    #[cfg(not(any(all(target_arch = "aarch64", not(miri)), all(target_arch = "x86_64", not(miri)))))]
    {
        axpy_scalar(y, alpha, x);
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
    let (y, x) = (&mut y[..n], &x[..n]);
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { xpay_neon(y, beta, x) }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if n >= 8 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA availability was just checked.
            unsafe { xpay_avx2(y, beta, x) };
            return;
        }
        xpay_scalar(y, beta, x);
    }
    #[cfg(not(any(all(target_arch = "aarch64", not(miri)), all(target_arch = "x86_64", not(miri)))))]
    {
        xpay_scalar(y, beta, x);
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
    let (w, col, tau) = (&mut w[..n], &col[..n], &tau[..n]);
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { dse_update_neon(w, col, tau, inv_alpha_c, wp) }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if n >= 8 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA availability was just checked.
            unsafe { dse_update_avx2(w, col, tau, inv_alpha_c, wp) };
            return;
        }
        dse_update_scalar(w, col, tau, inv_alpha_c, wp);
    }
    #[cfg(not(any(all(target_arch = "aarch64", not(miri)), all(target_arch = "x86_64", not(miri)))))]
    {
        dse_update_scalar(w, col, tau, inv_alpha_c, wp);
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

// ---------------------------------------------------------------------------
// Portable 4-way unrolled fallbacks
// ---------------------------------------------------------------------------

#[cfg(not(all(target_arch = "aarch64", not(miri))))]
#[inline]
fn dot_scalar(a: &[f64], b: &[f64]) -> f64 {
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

#[cfg(not(all(target_arch = "aarch64", not(miri))))]
#[inline]
fn dist_sq_scalar(a: &[f64], b: &[f64]) -> f64 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    for (ca, cb) in ac.iter().zip(bc) {
        let d0 = ca[0] - cb[0];
        let d1 = ca[1] - cb[1];
        let d2 = ca[2] - cb[2];
        let d3 = ca[3] - cb[3];
        s0 = d0.mul_add(d0, s0);
        s1 = d1.mul_add(d1, s1);
        s2 = d2.mul_add(d2, s2);
        s3 = d3.mul_add(d3, s3);
    }
    for (&x, &y) in ar.iter().zip(br) {
        let d = x - y;
        s0 = d.mul_add(d, s0);
    }
    (s0 + s1) + (s2 + s3)
}

#[cfg(not(all(target_arch = "aarch64", not(miri))))]
#[inline]
fn axpy_scalar(y: &mut [f64], alpha: f64, x: &[f64]) {
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi = alpha.mul_add(xi, *yi);
    }
}

#[cfg(not(all(target_arch = "aarch64", not(miri))))]
#[inline]
fn xpay_scalar(y: &mut [f64], beta: f64, x: &[f64]) {
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi = beta.mul_add(*yi, xi);
    }
}

#[cfg(not(all(target_arch = "aarch64", not(miri))))]
#[inline]
fn dse_update_scalar(w: &mut [f64], col: &[f64], tau: &[f64], inv_alpha_c: f64, wp: f64) {
    let neg_two = -2.0;
    for ((wi, &a), &ti) in w.iter_mut().zip(col).zip(tau) {
        let r = a * inv_alpha_c;
        let nw = r.mul_add(r.mul_add(wp, neg_two * ti), *wi);
        *wi = nw.max(1e-4);
    }
}

// ---------------------------------------------------------------------------
// aarch64 NEON kernels
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
unsafe fn dot_neon(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    unsafe {
        let mut s0 = vdupq_n_f64(0.0);
        let mut s1 = vdupq_n_f64(0.0);
        let mut s2 = vdupq_n_f64(0.0);
        let mut s3 = vdupq_n_f64(0.0);
        let mut i = 0;
        while i + 8 <= n {
            s0 = vfmaq_f64(s0, vld1q_f64(ap.add(i)), vld1q_f64(bp.add(i)));
            s1 = vfmaq_f64(s1, vld1q_f64(ap.add(i + 2)), vld1q_f64(bp.add(i + 2)));
            s2 = vfmaq_f64(s2, vld1q_f64(ap.add(i + 4)), vld1q_f64(bp.add(i + 4)));
            s3 = vfmaq_f64(s3, vld1q_f64(ap.add(i + 6)), vld1q_f64(bp.add(i + 6)));
            i += 8;
        }
        while i + 2 <= n {
            s0 = vfmaq_f64(s0, vld1q_f64(ap.add(i)), vld1q_f64(bp.add(i)));
            i += 2;
        }
        let sum = vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3));
        let mut out = vaddvq_f64(sum);
        if i < n {
            out = (*ap.add(i)).mul_add(*bp.add(i), out);
        }
        out
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
unsafe fn dist_sq_neon(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    unsafe {
        let mut s0 = vdupq_n_f64(0.0);
        let mut s1 = vdupq_n_f64(0.0);
        let mut s2 = vdupq_n_f64(0.0);
        let mut s3 = vdupq_n_f64(0.0);
        let mut i = 0;
        while i + 8 <= n {
            let d0 = vsubq_f64(vld1q_f64(ap.add(i)), vld1q_f64(bp.add(i)));
            let d1 = vsubq_f64(vld1q_f64(ap.add(i + 2)), vld1q_f64(bp.add(i + 2)));
            let d2 = vsubq_f64(vld1q_f64(ap.add(i + 4)), vld1q_f64(bp.add(i + 4)));
            let d3 = vsubq_f64(vld1q_f64(ap.add(i + 6)), vld1q_f64(bp.add(i + 6)));
            s0 = vfmaq_f64(s0, d0, d0);
            s1 = vfmaq_f64(s1, d1, d1);
            s2 = vfmaq_f64(s2, d2, d2);
            s3 = vfmaq_f64(s3, d3, d3);
            i += 8;
        }
        while i + 2 <= n {
            let d0 = vsubq_f64(vld1q_f64(ap.add(i)), vld1q_f64(bp.add(i)));
            s0 = vfmaq_f64(s0, d0, d0);
            i += 2;
        }
        let sum = vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3));
        let mut out = vaddvq_f64(sum);
        if i < n {
            let d = *ap.add(i) - *bp.add(i);
            out = d.mul_add(d, out);
        }
        out
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
unsafe fn axpy_neon(y: &mut [f64], alpha: f64, x: &[f64]) {
    let n = y.len();
    let yp = y.as_mut_ptr();
    let xp = x.as_ptr();
    unsafe {
        let va = vdupq_n_f64(alpha);
        let mut i = 0;
        while i + 8 <= n {
            vst1q_f64(yp.add(i), vfmaq_f64(vld1q_f64(yp.add(i)), va, vld1q_f64(xp.add(i))));
            vst1q_f64(yp.add(i + 2), vfmaq_f64(vld1q_f64(yp.add(i + 2)), va, vld1q_f64(xp.add(i + 2))));
            vst1q_f64(yp.add(i + 4), vfmaq_f64(vld1q_f64(yp.add(i + 4)), va, vld1q_f64(xp.add(i + 4))));
            vst1q_f64(yp.add(i + 6), vfmaq_f64(vld1q_f64(yp.add(i + 6)), va, vld1q_f64(xp.add(i + 6))));
            i += 8;
        }
        while i + 2 <= n {
            vst1q_f64(yp.add(i), vfmaq_f64(vld1q_f64(yp.add(i)), va, vld1q_f64(xp.add(i))));
            i += 2;
        }
        if i < n {
            *yp.add(i) = alpha.mul_add(*xp.add(i), *yp.add(i));
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
unsafe fn xpay_neon(y: &mut [f64], beta: f64, x: &[f64]) {
    let n = y.len();
    let yp = y.as_mut_ptr();
    let xp = x.as_ptr();
    unsafe {
        let vb = vdupq_n_f64(beta);
        let mut i = 0;
        while i + 8 <= n {
            vst1q_f64(yp.add(i), vfmaq_f64(vld1q_f64(xp.add(i)), vb, vld1q_f64(yp.add(i))));
            vst1q_f64(yp.add(i + 2), vfmaq_f64(vld1q_f64(xp.add(i + 2)), vb, vld1q_f64(yp.add(i + 2))));
            vst1q_f64(yp.add(i + 4), vfmaq_f64(vld1q_f64(xp.add(i + 4)), vb, vld1q_f64(yp.add(i + 4))));
            vst1q_f64(yp.add(i + 6), vfmaq_f64(vld1q_f64(xp.add(i + 6)), vb, vld1q_f64(yp.add(i + 6))));
            i += 8;
        }
        while i + 2 <= n {
            vst1q_f64(yp.add(i), vfmaq_f64(vld1q_f64(xp.add(i)), vb, vld1q_f64(yp.add(i))));
            i += 2;
        }
        if i < n {
            *yp.add(i) = beta.mul_add(*yp.add(i), *xp.add(i));
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
unsafe fn dse_update_neon(w: &mut [f64], col: &[f64], tau: &[f64], inv_alpha_c: f64, wp: f64) {
    let n = w.len();
    let wp_ptr = w.as_mut_ptr();
    let cp = col.as_ptr();
    let tp = tau.as_ptr();
    unsafe {
        let vinv = vdupq_n_f64(inv_alpha_c);
        let vwp = vdupq_n_f64(wp);
        let vneg2 = vdupq_n_f64(-2.0);
        let vmin = vdupq_n_f64(1e-4);
        let mut i = 0;
        while i + 4 <= n {
            let r0 = vmulq_f64(vld1q_f64(cp.add(i)), vinv);
            let r1 = vmulq_f64(vld1q_f64(cp.add(i + 2)), vinv);
            let t0 = vfmaq_f64(vmulq_f64(vneg2, vld1q_f64(tp.add(i))), r0, vwp);
            let t1 = vfmaq_f64(vmulq_f64(vneg2, vld1q_f64(tp.add(i + 2))), r1, vwp);
            let nw0 = vmaxq_f64(vfmaq_f64(vld1q_f64(wp_ptr.add(i)), r0, t0), vmin);
            let nw1 = vmaxq_f64(vfmaq_f64(vld1q_f64(wp_ptr.add(i + 2)), r1, t1), vmin);
            vst1q_f64(wp_ptr.add(i), nw0);
            vst1q_f64(wp_ptr.add(i + 2), nw1);
            i += 4;
        }
        while i < n {
            let r = *cp.add(i) * inv_alpha_c;
            let nw = r.mul_add(r.mul_add(wp, -2.0 * *tp.add(i)), *wp_ptr.add(i));
            *wp_ptr.add(i) = nw.max(1e-4);
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 + FMA kernels
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    unsafe {
        let mut s0 = _mm256_setzero_pd();
        let mut s1 = _mm256_setzero_pd();
        let mut i = 0;
        while i + 8 <= n {
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)), s0);
            s1 = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i + 4)), _mm256_loadu_pd(bp.add(i + 4)), s1);
            i += 8;
        }
        while i + 4 <= n {
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)), s0);
            i += 4;
        }
        let sum = _mm256_add_pd(s0, s1);
        let lo = _mm256_castpd256_pd128(sum);
        let hi = _mm256_extractf128_pd(sum, 1);
        let v = _mm_add_pd(lo, hi);
        let mut out = _mm_cvtsd_f64(_mm_add_sd(v, _mm_unpackhi_pd(v, v)));
        while i < n {
            out = (*ap.add(i)).mul_add(*bp.add(i), out);
            i += 1;
        }
        out
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dist_sq_avx2(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    unsafe {
        let mut s0 = _mm256_setzero_pd();
        let mut s1 = _mm256_setzero_pd();
        let mut i = 0;
        while i + 8 <= n {
            let d0 = _mm256_sub_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)));
            let d1 = _mm256_sub_pd(_mm256_loadu_pd(ap.add(i + 4)), _mm256_loadu_pd(bp.add(i + 4)));
            s0 = _mm256_fmadd_pd(d0, d0, s0);
            s1 = _mm256_fmadd_pd(d1, d1, s1);
            i += 8;
        }
        while i + 4 <= n {
            let d0 = _mm256_sub_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)));
            s0 = _mm256_fmadd_pd(d0, d0, s0);
            i += 4;
        }
        let sum = _mm256_add_pd(s0, s1);
        let lo = _mm256_castpd256_pd128(sum);
        let hi = _mm256_extractf128_pd(sum, 1);
        let v = _mm_add_pd(lo, hi);
        let mut out = _mm_cvtsd_f64(_mm_add_sd(v, _mm_unpackhi_pd(v, v)));
        while i < n {
            let d = *ap.add(i) - *bp.add(i);
            out = d.mul_add(d, out);
            i += 1;
        }
        out
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(y: &mut [f64], alpha: f64, x: &[f64]) {
    let n = y.len();
    let yp = y.as_mut_ptr();
    let xp = x.as_ptr();
    unsafe {
        let va = _mm256_set1_pd(alpha);
        let mut i = 0;
        while i + 8 <= n {
            _mm256_storeu_pd(yp.add(i), _mm256_fmadd_pd(va, _mm256_loadu_pd(xp.add(i)), _mm256_loadu_pd(yp.add(i))));
            _mm256_storeu_pd(yp.add(i + 4), _mm256_fmadd_pd(va, _mm256_loadu_pd(xp.add(i + 4)), _mm256_loadu_pd(yp.add(i + 4))));
            i += 8;
        }
        while i + 4 <= n {
            _mm256_storeu_pd(yp.add(i), _mm256_fmadd_pd(va, _mm256_loadu_pd(xp.add(i)), _mm256_loadu_pd(yp.add(i))));
            i += 4;
        }
        while i < n {
            *yp.add(i) = alpha.mul_add(*xp.add(i), *yp.add(i));
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn xpay_avx2(y: &mut [f64], beta: f64, x: &[f64]) {
    let n = y.len();
    let yp = y.as_mut_ptr();
    let xp = x.as_ptr();
    unsafe {
        let vb = _mm256_set1_pd(beta);
        let mut i = 0;
        while i + 8 <= n {
            _mm256_storeu_pd(yp.add(i), _mm256_fmadd_pd(vb, _mm256_loadu_pd(yp.add(i)), _mm256_loadu_pd(xp.add(i))));
            _mm256_storeu_pd(yp.add(i + 4), _mm256_fmadd_pd(vb, _mm256_loadu_pd(yp.add(i + 4)), _mm256_loadu_pd(xp.add(i + 4))));
            i += 8;
        }
        while i + 4 <= n {
            _mm256_storeu_pd(yp.add(i), _mm256_fmadd_pd(vb, _mm256_loadu_pd(yp.add(i)), _mm256_loadu_pd(xp.add(i))));
            i += 4;
        }
        while i < n {
            *yp.add(i) = beta.mul_add(*yp.add(i), *xp.add(i));
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dse_update_avx2(w: &mut [f64], col: &[f64], tau: &[f64], inv_alpha_c: f64, wp: f64) {
    let n = w.len();
    let wp_ptr = w.as_mut_ptr();
    let cp = col.as_ptr();
    let tp = tau.as_ptr();
    unsafe {
        let vinv = _mm256_set1_pd(inv_alpha_c);
        let vwp = _mm256_set1_pd(wp);
        let vneg2 = _mm256_set1_pd(-2.0);
        let vmin = _mm256_set1_pd(1e-4);
        let mut i = 0;
        while i + 4 <= n {
            let r = _mm256_mul_pd(_mm256_loadu_pd(cp.add(i)), vinv);
            let t = _mm256_fmadd_pd(r, vwp, _mm256_mul_pd(vneg2, _mm256_loadu_pd(tp.add(i))));
            let nw = _mm256_max_pd(_mm256_fmadd_pd(r, t, _mm256_loadu_pd(wp_ptr.add(i))), vmin);
            _mm256_storeu_pd(wp_ptr.add(i), nw);
            i += 4;
        }
        while i < n {
            let r = *cp.add(i) * inv_alpha_c;
            let nw = r.mul_add(r.mul_add(wp, -2.0 * *tp.add(i)), *wp_ptr.add(i));
            *wp_ptr.add(i) = nw.max(1e-4);
            i += 1;
        }
    }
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

            let sq_ref: f64 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
            assert!((dist_sq(&a, &b) - sq_ref).abs() < 1e-12, "dist_sq mismatch at n={n}");

            let mut y = a.clone();
            axpy(&mut y, -2.5, &b);
            for i in 0..n {
                assert!((y[i] - (a[i] - 2.5 * b[i])).abs() < 1e-12, "axpy mismatch at n={n} i={i}");
            }

            let mut y = a.clone();
            xpay(&mut y, 1.75, &b);
            for i in 0..n {
                assert!((y[i] - (b[i] + 1.75 * a[i])).abs() < 1e-12, "xpay mismatch at n={n} i={i}");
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
