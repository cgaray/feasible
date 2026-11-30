//! Normal equations `(A Theta A^T + delta I) dy = r`.
//!
//! The sparse part is factorized with the supernodal Cholesky. Dense columns
//! are removed from the factorization and added back as a low-rank
//! correction with the Sherman–Morrison–Woodbury formula; the result is used
//! as a preconditioner for conjugate gradients on the full system, which
//! also provides iterative refinement (cf. Andersen, "A modified Schur
//! complement method for handling dense columns in interior-point methods
//! for linear programming", ACM TOMS 22, 1996).

use std::time::Instant;

use super::super::params::LpParams;
use super::Problem;
use super::chol::{Factor, FactorStats, Symbolic};
use crate::simd;

/// Why normal-equations setup aborted before IPM iterations began.
pub(crate) enum NormalError {
    TimeLimit,
    Abandoned,
}

pub(crate) struct Normal {
    m: usize,
    is_dense: Vec<bool>,
    dense: Vec<usize>,
    pub fac: Factor,
    /// `V = L^{-1} P U` (column-major, `m x k`), `U = A_d Theta_d^{1/2}`.
    v: Vec<f64>,
    /// Cholesky factor of `I + V^T V` (`k x k`, lower, column-major).
    s: Vec<f64>,
    delta: f64,
    tmp: Vec<f64>,
    t: Vec<f64>,
    wn: Vec<f64>,
    r: Vec<f64>,
    q: Vec<f64>,
    z: Vec<f64>,
    d: Vec<f64>,
    best: Vec<f64>,
    perm: Vec<usize>,
    iperm: Vec<usize>,
    threads: usize,
}

/// Apply the preconditioner: `x = P^{-1} r` (original indexing).
#[allow(clippy::too_many_arguments)]
fn precond_apply(
    m: usize,
    perm: &[usize],
    fac: &Factor,
    k: usize,
    v: &[f64],
    s: &[f64],
    tmp: &mut [f64],
    t: &mut [f64],
    r: &[f64],
    x: &mut [f64],
) {
    for kk in 0..m {
        tmp[kk] = r[perm[kk]];
    }
    fac.forward(tmp);
    if k > 0 {
        for c in 0..k {
            t[c] = simd::dot(&v[c * m..(c + 1) * m], tmp);
        }
        // solve S S^T s = t
        for j in 0..k {
            let mut val = t[j];
            for i in 0..j {
                val -= s[j + i * k] * t[i];
            }
            t[j] = val / s[j + j * k];
        }
        for j in (0..k).rev() {
            let val = t[j] - simd::dot(&s[j + 1 + j * k..k + j * k], &t[j + 1..k]);
            t[j] = val / s[j + j * k];
        }
        for c in 0..k {
            let tc = t[c];
            if tc != 0.0 {
                simd::axpy_sub(tmp, tc, &v[c * m..(c + 1) * m]);
            }
        }
    }
    fac.backward(tmp);
    for kk in 0..m {
        x[perm[kk]] = tmp[kk];
    }
}

/// `out = (A Theta A^T + delta I) v`.
fn apply_normal(delta: f64, p: &Problem, theta: &[f64], v: &[f64], out: &mut [f64], w: &mut [f64]) {
    for j in 0..p.n {
        let (q0, q1) = (p.cp[j], p.cp[j + 1]);
        w[j] = simd::sparse_dot_usize(&p.cv[q0..q1], &p.ri[q0..q1], v) * theta[j];
    }
    for (oi, &vi) in out.iter_mut().zip(v) {
        *oi = delta * vi;
    }
    for j in 0..p.n {
        let s = w[j];
        if s != 0.0 {
            for q in p.cp[j]..p.cp[j + 1] {
                out[p.ri[q]] += p.cv[q] * s;
            }
        }
    }
}

impl Normal {
    pub fn new(p: &Problem, params: &LpParams) -> Result<Normal, NormalError> {
        let threads = super::chol::resolve_threads(params.threads);
        let (m, n) = (p.m, p.n);
        // dense columns
        let nnz = p.ci.len();
        let avg = nnz as f64 / n.max(1) as f64;
        let thr = (10.0 * avg).max(40.0).max(0.05 * m as f64) as usize;
        let mut is_dense = vec![false; n];
        let mut dense = Vec::new();
        if m > 200 {
            let mut cand: Vec<(usize, usize)> = (0..n).map(|j| (p.cp[j + 1] - p.cp[j], j)).filter(|&(c, _)| c > thr).collect();
            cand.sort_unstable_by(|a, b| b.cmp(a));
            cand.truncate(600);
            for &(_, j) in &cand {
                is_dense[j] = true;
                dense.push(j);
            }
        }
        // When racing, abandon early if the lower triangle of A_s A_s^T alone
        // already exceeds the factor-size cap (L has at least as many nonzeros).
        let race_nnz_cap =
            if params.interrupt.is_some() { Some((1e8_f64.min(50.0 * nnz as f64).max(5e6)) as usize) } else { None };
        // pattern of A_s A_s^T
        let mut ptr = vec![0usize];
        let mut idx = Vec::new();
        let mut mark = vec![usize::MAX; m];
        for i in 0..m {
            if i % 256 == 0 && (params.interrupted() || params.deadline.is_some_and(|d| Instant::now() >= d)) {
                return Err(NormalError::TimeLimit);
            }
            mark[i] = i;
            for t in p.rp[i]..p.rp[i + 1] {
                let j = p.ci[t];
                if is_dense[j] {
                    continue;
                }
                for &r in &p.ri[p.cp[j]..p.cp[j + 1]] {
                    if mark[r] != i {
                        mark[r] = i;
                        idx.push(r);
                    }
                }
            }
            if let Some(cap) = race_nnz_cap
                && idx.len() / 2 > cap
            {
                return Err(NormalError::Abandoned);
            }
            ptr.push(idx.len());
        }
        let stop = || params.interrupted() || params.deadline.is_some_and(|d| Instant::now() >= d);
        if stop() {
            return Err(NormalError::TimeLimit);
        }
        let Some(sym) = Symbolic::analyze_abortable(m, &ptr, &idx, &stop) else {
            return Err(NormalError::TimeLimit);
        };
        let (perm, iperm) = (sym.perm.clone(), sym.iperm.clone());
        let k = dense.len();
        Ok(Normal {
            m,
            is_dense,
            dense,
            fac: Factor::with_threads(sym, threads),
            v: vec![0.0; m * k],
            s: vec![0.0; k * k],
            delta: 0.0,
            tmp: vec![0.0; m],
            t: vec![0.0; k],
            wn: vec![0.0; n],
            r: vec![0.0; m],
            q: vec![0.0; m],
            z: vec![0.0; m],
            d: vec![0.0; m],
            best: vec![0.0; m],
            perm,
            iperm,
            threads,
        })
    }

    pub fn num_dense(&self) -> usize {
        self.dense.len()
    }

    pub fn factor_stats(&self) -> FactorStats {
        self.fac.stats()
    }

    /// Factorize `A Theta A^T + delta I` (sparse part plus dense correction).
    /// Returns `false` if aborted early via `stop`.
    pub fn factor(&mut self, p: &Problem, theta: &[f64], delta: f64, stop: &(dyn Fn() -> bool + Sync)) -> bool {
        let m = self.m;
        self.delta = delta;
        let perm = &self.perm;
        let iperm = &self.iperm;
        let is_dense = &self.is_dense;
        let mut assemble = |k: usize, w: &mut [f64]| {
            let i = perm[k];
            w[k] += delta;
            for t in p.rp[i]..p.rp[i + 1] {
                let j = p.ci[t];
                if is_dense[j] {
                    continue;
                }
                let s = theta[j] * p.rv[t];
                if s == 0.0 {
                    continue;
                }
                for q in p.cp[j]..p.cp[j + 1] {
                    let r = iperm[p.ri[q]];
                    if r >= k {
                        w[r] += s * p.cv[q];
                    }
                }
            }
        };
        if !self.fac.factorize_abortable(&mut assemble, 1e-14, stop) {
            return false;
        }
        // dense columns
        let k = self.dense.len();
        if k > 0 {
            let fac = &self.fac;
            let dense = &self.dense;
            let iperm = &self.iperm;
            let solve_chunk = |v_chunk: &mut [f64], dense_chunk: &[usize]| {
                for (c, &j) in dense_chunk.iter().enumerate() {
                    if stop() {
                        return;
                    }
                    let col = &mut v_chunk[c * m..(c + 1) * m];
                    col.fill(0.0);
                    let sq = theta[j].sqrt();
                    for q in p.cp[j]..p.cp[j + 1] {
                        col[iperm[p.ri[q]]] += sq * p.cv[q];
                    }
                    fac.forward(col);
                }
            };
            let nt = self.threads.min(k);
            if nt > 1 && k >= 4 {
                let chunk_cols = k.div_ceil(nt);
                std::thread::scope(|s| {
                    for (v_chunk, dense_chunk) in self.v.chunks_mut(chunk_cols * m).zip(dense.chunks(chunk_cols)) {
                        s.spawn(move || solve_chunk(v_chunk, dense_chunk));
                    }
                });
                if stop() {
                    return false;
                }
            } else {
                solve_chunk(&mut self.v, dense);
                if stop() {
                    return false;
                }
            }
            let s = &mut self.s;
            let v = &self.v;
            // S = I + V^T V via SIMD/parallel GEMM (V is m x k col-major, S is k x k col-major).
            let flops = (k as u64).saturating_mul(k as u64).saturating_mul(m as u64);
            let nt = self.threads;
            let par = if nt > 1 && flops >= 250_000 { gemm::Parallelism::Rayon(nt) } else { gemm::Parallelism::None };
            // SAFETY: v has length m * k, s has length k * k, and they are disjoint.
            // lhs(b, i) = V(i, b) = v[i + b * m] -> rs = m, cs = 1
            // rhs(i, a) = V(i, a) = v[i + a * m] -> rs = 1, cs = m
            // dst(b, a) = S(b, a) = s[b + a * k] -> rs = 1, cs = k
            unsafe {
                gemm::gemm(
                    k,
                    k,
                    m,
                    s.as_mut_ptr(),
                    k as isize,
                    1,
                    false,
                    v.as_ptr(),
                    1,
                    m as isize,
                    v.as_ptr(),
                    m as isize,
                    1,
                    0.0f64,
                    1.0f64,
                    false,
                    false,
                    false,
                    par,
                );
            }
            for a in 0..k {
                s[a + a * k] += 1.0;
            }
            // dense Cholesky (SPD: I + V^T V)
            for j in 0..k {
                let (prev, cur) = s.split_at_mut(j * k);
                let colj = &mut cur[..k];
                for t in 0..j {
                    let colt = &prev[t * k..(t + 1) * k];
                    let ljt = colt[j];
                    if ljt != 0.0 {
                        simd::axpy_sub(&mut colj[j..k], ljt, &colt[j..k]);
                    }
                }
                let d = colj[j].max(1e-300).sqrt();
                simd::scale(&mut colj[j..k], 1.0 / d);
            }
        }
        true
    }

    /// Solve the normal equations with preconditioned conjugate gradients.
    /// Returns the final relative residual.
    pub fn solve(&mut self, p: &Problem, theta: &[f64], b: &[f64], x: &mut [f64]) -> f64 {
        let m = self.m;
        let k = self.dense.len();
        let bnorm = simd::inf_norm(b);
        if !bnorm.is_finite() {
            return f64::NAN;
        }
        if bnorm == 0.0 {
            x.fill(0.0);
            return 0.0;
        }
        precond_apply(m, &self.perm, &self.fac, k, &self.v, &self.s, &mut self.tmp, &mut self.t, b, x);
        apply_normal(self.delta, p, theta, x, &mut self.q, &mut self.wn);
        for i in 0..m {
            self.r[i] = b[i] - self.q[i];
        }
        let tol = 1e-12 * bnorm;
        let mut rn = simd::inf_norm(&self.r);
        let maxit = 4 + k.min(50);
        if rn <= tol {
            return rn / bnorm;
        }
        self.best.copy_from_slice(x);
        let mut best_rn = rn;
        precond_apply(m, &self.perm, &self.fac, k, &self.v, &self.s, &mut self.tmp, &mut self.t, &self.r, &mut self.z);
        self.d.copy_from_slice(&self.z);
        let mut rz = simd::dot(&self.r, &self.z);
        for _ in 0..maxit {
            apply_normal(self.delta, p, theta, &self.d, &mut self.q, &mut self.wn);
            let dq = simd::dot(&self.d, &self.q);
            if !(dq > 0.0) || !(rz > 0.0) {
                break;
            }
            let alpha = rz / dq;
            simd::axpy(x, alpha, &self.d);
            simd::axpy_sub(&mut self.r, alpha, &self.q);
            rn = simd::inf_norm(&self.r);
            if rn < best_rn {
                best_rn = rn;
                self.best.copy_from_slice(x);
            }
            if rn <= tol {
                break;
            }
            precond_apply(m, &self.perm, &self.fac, k, &self.v, &self.s, &mut self.tmp, &mut self.t, &self.r, &mut self.z);
            let rz2 = simd::dot(&self.r, &self.z);
            let beta = rz2 / rz;
            rz = rz2;
            simd::xpay(&mut self.d, beta, &self.z);
        }
        if !(rn <= best_rn) {
            x.copy_from_slice(&self.best);
        }
        best_rn / bnorm
    }
}
