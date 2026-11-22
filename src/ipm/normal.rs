//! Normal equations `(A Theta A^T + delta I) dy = r`.
//!
//! The sparse part is factorized with the supernodal Cholesky. Dense columns
//! are removed from the factorization and added back as a low-rank
//! correction with the Sherman–Morrison–Woodbury formula; the result is used
//! as a preconditioner for conjugate gradients on the full system, which
//! also provides iterative refinement (cf. Andersen, "A modified Schur
//! complement method for handling dense columns in interior-point methods
//! for linear programming", ACM TOMS 22, 1996).

use super::Problem;
use super::chol::{Factor, Symbolic};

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
}

/// Infinity norm that propagates `NaN` instead of masking it via `0.0.max(NaN)`.
fn inf_norm(v: &[f64]) -> f64 {
    let mut m = 0.0f64;
    for &x in v {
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
            t[c] = v[c * m..(c + 1) * m].iter().zip(tmp.iter()).map(|(a, b)| a * b).sum();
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
            let mut val = t[j];
            for i in j + 1..k {
                val -= s[i + j * k] * t[i];
            }
            t[j] = val / s[j + j * k];
        }
        for c in 0..k {
            let tc = t[c];
            if tc != 0.0 {
                for (zi, vi) in tmp.iter_mut().zip(&v[c * m..(c + 1) * m]) {
                    *zi -= vi * tc;
                }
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
        let mut s = 0.0;
        for q in p.cp[j]..p.cp[j + 1] {
            s += p.cv[q] * v[p.ri[q]];
        }
        w[j] = s * theta[j];
    }
    for i in 0..p.m {
        out[i] = delta * v[i];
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
    pub fn new(p: &Problem) -> Normal {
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
            cand.truncate(300);
            for &(_, j) in &cand {
                is_dense[j] = true;
                dense.push(j);
            }
        }
        // pattern of A_s A_s^T
        let mut ptr = vec![0usize];
        let mut idx = Vec::new();
        let mut mark = vec![usize::MAX; m];
        for i in 0..m {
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
            ptr.push(idx.len());
        }
        let sym = Symbolic::analyze(m, &ptr, &idx);
        let (perm, iperm) = (sym.perm.clone(), sym.iperm.clone());
        let k = dense.len();
        Normal {
            m,
            is_dense,
            dense,
            fac: Factor::new(sym),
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
        }
    }

    pub fn num_dense(&self) -> usize {
        self.dense.len()
    }

    /// Factorize `A Theta A^T + delta I` (sparse part plus dense correction).
    pub fn factor(&mut self, p: &Problem, theta: &[f64], delta: f64) {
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
        self.fac.factorize(&mut assemble, 1e-14);
        // dense columns
        let k = self.dense.len();
        if k > 0 {
            self.v.fill(0.0);
            for (c, &j) in self.dense.iter().enumerate() {
                let col = &mut self.v[c * m..(c + 1) * m];
                let sq = theta[j].sqrt();
                for q in p.cp[j]..p.cp[j + 1] {
                    col[self.iperm[p.ri[q]]] += sq * p.cv[q];
                }
                self.fac.forward(col);
            }
            let s = &mut self.s;
            let v = &self.v;
            // S = I + V^T V via SIMD/parallel GEMM (V is m x k col-major, S is k x k col-major).
            let flops = (k as u64).saturating_mul(k as u64).saturating_mul(m as u64);
            let nt = super::chol::threads();
            let par = if nt > 1 && flops >= 250_000 {
                gemm::Parallelism::Rayon(nt)
            } else {
                gemm::Parallelism::None
            };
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
                for t in 0..j {
                    let ljt = s[j + t * k];
                    for i in j..k {
                        s[i + j * k] -= s[i + t * k] * ljt;
                    }
                }
                let d = s[j + j * k].max(1e-300).sqrt();
                for i in j..k {
                    s[i + j * k] /= d;
                }
            }
        }
    }

    /// Solve the normal equations with preconditioned conjugate gradients.
    /// Returns the final relative residual.
    pub fn solve(&mut self, p: &Problem, theta: &[f64], b: &[f64], x: &mut [f64]) -> f64 {
        let m = self.m;
        let k = self.dense.len();
        let bnorm = inf_norm(b);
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
        let mut rn = inf_norm(&self.r);
        let maxit = 4 + k.min(50);
        if rn <= tol {
            return rn / bnorm;
        }
        self.best.copy_from_slice(x);
        let mut best_rn = rn;
        precond_apply(m, &self.perm, &self.fac, k, &self.v, &self.s, &mut self.tmp, &mut self.t, &self.r, &mut self.z);
        self.d.copy_from_slice(&self.z);
        let mut rz: f64 = self.r.iter().zip(&self.z).map(|(a, b)| a * b).sum();
        for _ in 0..maxit {
            apply_normal(self.delta, p, theta, &self.d, &mut self.q, &mut self.wn);
            let dq: f64 = self.d.iter().zip(&self.q).map(|(a, b)| a * b).sum();
            if !(dq > 0.0) || !(rz > 0.0) {
                break;
            }
            let alpha = rz / dq;
            for i in 0..m {
                x[i] += alpha * self.d[i];
                self.r[i] -= alpha * self.q[i];
            }
            rn = inf_norm(&self.r);
            if rn < best_rn {
                best_rn = rn;
                self.best.copy_from_slice(x);
            }
            if rn <= tol {
                break;
            }
            precond_apply(m, &self.perm, &self.fac, k, &self.v, &self.s, &mut self.tmp, &mut self.t, &self.r, &mut self.z);
            let rz2: f64 = self.r.iter().zip(&self.z).map(|(a, b)| a * b).sum();
            let beta = rz2 / rz;
            rz = rz2;
            for i in 0..m {
                self.d[i] = self.z[i] + beta * self.d[i];
            }
        }
        if !(rn <= best_rn) {
            x.copy_from_slice(&self.best);
        }
        best_rn / bnorm
    }
}
