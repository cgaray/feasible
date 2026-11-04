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
    perm: Vec<usize>,
    iperm: Vec<usize>,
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
        Normal {
            m,
            is_dense,
            dense,
            fac: Factor::new(sym),
            v: Vec::new(),
            s: Vec::new(),
            delta: 0.0,
            tmp: vec![0.0; m],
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
            self.v.clear();
            self.v.resize(m * k, 0.0);
            for (c, &j) in self.dense.iter().enumerate() {
                let col = &mut self.v[c * m..(c + 1) * m];
                let sq = theta[j].sqrt();
                for q in p.cp[j]..p.cp[j + 1] {
                    col[self.iperm[p.ri[q]]] += sq * p.cv[q];
                }
                self.fac.forward(col);
            }
            let mut s = vec![0.0; k * k];
            for a in 0..k {
                for b in a..k {
                    let va = &self.v[a * m..(a + 1) * m];
                    let vb = &self.v[b * m..(b + 1) * m];
                    let d: f64 = va.iter().zip(vb).map(|(x, y)| x * y).sum();
                    s[b + a * k] = d + if a == b { 1.0 } else { 0.0 };
                }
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
            self.s = s;
        }
    }

    /// Apply the preconditioner: `x = P^{-1} r` (original indexing).
    fn precond(&mut self, r: &[f64], x: &mut [f64]) {
        let m = self.m;
        let z = &mut self.tmp;
        for kk in 0..m {
            z[kk] = r[self.perm[kk]];
        }
        self.fac.forward(z);
        let k = self.dense.len();
        if k > 0 {
            let mut t: Vec<f64> =
                (0..k).map(|c| self.v[c * m..(c + 1) * m].iter().zip(z.iter()).map(|(a, b)| a * b).sum()).collect();
            // solve S S^T s = t
            for j in 0..k {
                let mut v = t[j];
                for i in 0..j {
                    v -= self.s[j + i * k] * t[i];
                }
                t[j] = v / self.s[j + j * k];
            }
            for j in (0..k).rev() {
                let mut v = t[j];
                for i in j + 1..k {
                    v -= self.s[i + j * k] * t[i];
                }
                t[j] = v / self.s[j + j * k];
            }
            for c in 0..k {
                let tc = t[c];
                if tc != 0.0 {
                    for (zi, vi) in z.iter_mut().zip(&self.v[c * m..(c + 1) * m]) {
                        *zi -= vi * tc;
                    }
                }
            }
        }
        self.fac.backward(z);
        for kk in 0..m {
            x[self.perm[kk]] = z[kk];
        }
    }

    /// `out = (A Theta A^T + delta I) v`.
    fn apply(&self, p: &Problem, theta: &[f64], v: &[f64], out: &mut [f64], w: &mut [f64]) {
        for j in 0..p.n {
            let mut s = 0.0;
            for q in p.cp[j]..p.cp[j + 1] {
                s += p.cv[q] * v[p.ri[q]];
            }
            w[j] = s * theta[j];
        }
        for i in 0..p.m {
            out[i] = self.delta * v[i];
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

    /// Solve the normal equations with preconditioned conjugate gradients.
    /// Returns the final relative residual.
    pub fn solve(&mut self, p: &Problem, theta: &[f64], b: &[f64], x: &mut [f64]) -> f64 {
        let m = self.m;
        let bnorm = b.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        if bnorm == 0.0 {
            x.fill(0.0);
            return 0.0;
        }
        let mut wn = vec![0.0; p.n];
        let mut r = vec![0.0; m];
        let mut q = vec![0.0; m];
        let mut z = vec![0.0; m];
        self.precond(b, x);
        self.apply(p, theta, x, &mut q, &mut wn);
        for i in 0..m {
            r[i] = b[i] - q[i];
        }
        let tol = 1e-12 * bnorm;
        let mut rn = r.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let maxit = 4 + self.dense.len().min(50);
        if rn <= tol {
            return rn / bnorm;
        }
        let mut best = x.to_vec();
        let mut best_rn = rn;
        self.precond(&r, &mut z);
        let mut d = z.clone();
        let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        for _ in 0..maxit {
            self.apply(p, theta, &d, &mut q, &mut wn);
            let dq: f64 = d.iter().zip(&q).map(|(a, b)| a * b).sum();
            if !(dq > 0.0) || !(rz > 0.0) {
                break;
            }
            let alpha = rz / dq;
            for i in 0..m {
                x[i] += alpha * d[i];
                r[i] -= alpha * q[i];
            }
            rn = r.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            if rn < best_rn {
                best_rn = rn;
                best.copy_from_slice(x);
            }
            if rn <= tol {
                break;
            }
            self.precond(&r, &mut z);
            let rz2: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
            let beta = rz2 / rz;
            rz = rz2;
            for i in 0..m {
                d[i] = z[i] + beta * d[i];
            }
        }
        if best_rn < rn {
            x.copy_from_slice(&best);
        }
        best_rn / bnorm
    }
}
