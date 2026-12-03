//! Restarted reflected Halpern PDHG on the preconditioned LP
//!
//! ```text
//!     min c^T x   s.t.   lc <= K x <= uc,   l <= x <= u
//! ```
//!
//! with the saddle function `L(x, y) = c^T x - y^T K x + p(y)`,
//! `p(y) = sum_i (lc_i y_i^+ - uc_i y_i^-)`. One PDHG step `T` with step
//! sizes `tau = eta / omega`, `sigma = eta * omega` (`omega` the primal
//! weight) is
//!
//! ```text
//!     x' = proj_[l,u](x - tau (c - K^T y))
//!     y' = y - sigma (K xb - proj_[lc,uc](K xb - y / sigma)),   xb = 2 x' - x
//! ```
//!
//! (Chambolle & Pock 2011; the constraint form of Applegate et al. 2021).
//! The outer iteration is the reflected Halpern scheme of Lu & Yang
//! ("Restarted Halpern PDHG for linear programming", 2024):
//! `z_{k+1} = (k+1)/(k+2) ((1+g) T(z_k) - g z_k) + 1/(k+2) z_0`, restarted
//! from `T(z_k)` when the fixed-point residual `||z_k - T(z_k)||_P` has
//! decayed sufficiently (thresholds of Applegate et al.), with the primal
//! weight re-balanced at each restart from the primal and dual movement.
//!
//! The products `K x` and `K^T y` of the current, anchor and PDHG points are
//! carried along (all updates are affine), so every iteration costs exactly
//! one `K x` (row-parallel) and one `K^T y` (column-parallel) product, and
//! the `P`-norm residual, the KKT error and the infeasibility certificates
//! come for free.

use std::time::Instant;

use super::pool::{Pool, SyncPtr, balanced_split};

/// The preconditioned problem plus the maps back to the caller's space:
/// caller `x = bs * cscale * x~`, `y = cs * rscale * y~`.
pub(crate) struct Prob {
    pub m: usize,
    pub n: usize,
    pub rp: Vec<usize>,
    pub ci: Vec<u32>,
    pub rv: Vec<f64>,
    pub cp: Vec<usize>,
    pub ri: Vec<u32>,
    pub cv: Vec<f64>,
    pub c: Vec<f64>,
    pub lc: Vec<f64>,
    pub uc: Vec<f64>,
    pub l: Vec<f64>,
    pub u: Vec<f64>,
    pub rscale: Vec<f64>,
    pub cscale: Vec<f64>,
    pub cs: f64,
    pub bs: f64,
    // the original (caller-space) data for the KKT check
    pub c0: Vec<f64>,
    pub lc0: Vec<f64>,
    pub uc0: Vec<f64>,
    pub l0: Vec<f64>,
    pub u0: Vec<f64>,
}

impl Prob {
    /// Build from a column-wise matrix with Ruiz equilibration (`ruiz`
    /// passes in the infinity norm), Pock–Chambolle scaling (`alpha = 1`)
    /// and objective/bound rescaling.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        m: usize,
        n: usize,
        col_start: &[usize],
        row_idx: &[usize],
        vals: &[f64],
        c: &[f64],
        lc: &[f64],
        uc: &[f64],
        l: &[f64],
        u: &[f64],
        ruiz: usize,
    ) -> Prob {
        let mut cv: Vec<f64> = vals.to_vec();
        let ri: Vec<u32> = row_idx.iter().map(|&i| i as u32).collect();
        let cp = col_start.to_vec();
        let mut r = vec![1.0f64; m];
        let mut s = vec![1.0f64; n];
        let mut rmax = vec![0.0f64; m];
        for _ in 0..ruiz {
            rmax.fill(0.0);
            let mut cmax_all = 0.0f64;
            let mut cfac = vec![1.0f64; n];
            for j in 0..n {
                let mut cm = 0.0f64;
                for p in cp[j]..cp[j + 1] {
                    let a = cv[p].abs();
                    cm = cm.max(a);
                    let i = ri[p] as usize;
                    if a > rmax[i] {
                        rmax[i] = a;
                    }
                }
                if cm > 0.0 {
                    cfac[j] = 1.0 / cm.sqrt();
                }
                cmax_all = cmax_all.max((cm - 1.0).abs());
            }
            let rdev = rmax.iter().filter(|&&a| a > 0.0).fold(0.0f64, |d, &a| d.max((a - 1.0).abs()));
            if rdev.max(cmax_all) < 1e-3 {
                break;
            }
            let rfac: Vec<f64> = rmax.iter().map(|&a| if a > 0.0 { 1.0 / a.sqrt() } else { 1.0 }).collect();
            for j in 0..n {
                for p in cp[j]..cp[j + 1] {
                    cv[p] *= rfac[ri[p] as usize] * cfac[j];
                }
                s[j] *= cfac[j];
            }
            for i in 0..m {
                r[i] *= rfac[i];
            }
        }
        // Pock–Chambolle with alpha = 1: afterwards ||K||_2 <= 1 (Schur test)
        let mut rsum = vec![0.0f64; m];
        let mut cfac = vec![1.0f64; n];
        for j in 0..n {
            let mut cs = 0.0;
            for p in cp[j]..cp[j + 1] {
                let a = cv[p].abs();
                cs += a;
                rsum[ri[p] as usize] += a;
            }
            if cs > 0.0 {
                cfac[j] = 1.0 / cs.sqrt();
            }
        }
        let rfac: Vec<f64> = rsum.iter().map(|&a| if a > 0.0 { 1.0 / a.sqrt() } else { 1.0 }).collect();
        for j in 0..n {
            for p in cp[j]..cp[j + 1] {
                cv[p] *= rfac[ri[p] as usize] * cfac[j];
            }
            s[j] *= cfac[j];
        }
        for i in 0..m {
            r[i] *= rfac[i];
        }
        // scaled data before objective / bound rescaling
        let mut cc: Vec<f64> = (0..n).map(|j| c[j] * s[j]).collect();
        let mut lcs: Vec<f64> = (0..m).map(|i| lc[i] * r[i]).collect();
        let mut ucs: Vec<f64> = (0..m).map(|i| uc[i] * r[i]).collect();
        let mut ls: Vec<f64> = (0..n).map(|j| l[j] / s[j]).collect();
        let mut us: Vec<f64> = (0..n).map(|j| u[j] / s[j]).collect();
        fn scaled_l2(vals: impl Iterator<Item = f64> + Clone) -> f64 {
            let max_v = vals.clone().fold(0.0f64, |acc, v| acc.max(v.abs()));
            if max_v == 0.0 || !max_v.is_finite() {
                return max_v;
            }
            let sum_sq: f64 = vals.map(|v| (v / max_v).powi(2)).sum();
            max_v * sum_sq.sqrt()
        }
        let cnorm = scaled_l2(cc.iter().copied());
        let bnorm = scaled_l2((0..m).map(|i| {
            let a = if lcs[i].is_finite() { lcs[i].abs() } else { 0.0 };
            let b = if ucs[i].is_finite() { ucs[i].abs() } else { 0.0 };
            a.max(b)
        }));
        let cs = if cnorm.is_finite() { cnorm + 1.0 } else { 1.0 };
        let bs = if bnorm.is_finite() { bnorm + 1.0 } else { 1.0 };
        for v in cc.iter_mut() {
            *v /= cs;
        }
        for v in lcs.iter_mut().chain(ucs.iter_mut()).chain(ls.iter_mut()).chain(us.iter_mut()) {
            *v /= bs;
        }
        // row-wise copy
        let nnz = cv.len();
        let mut rp = vec![0usize; m + 1];
        for &i in &ri {
            rp[i as usize + 1] += 1;
        }
        for i in 0..m {
            rp[i + 1] += rp[i];
        }
        let mut next = rp.clone();
        let mut ci = vec![0u32; nnz];
        let mut rv = vec![0.0; nnz];
        for j in 0..n {
            for p in cp[j]..cp[j + 1] {
                let i = ri[p] as usize;
                ci[next[i]] = j as u32;
                rv[next[i]] = cv[p];
                next[i] += 1;
            }
        }
        Prob {
            m,
            n,
            rp,
            ci,
            rv,
            cp,
            ri,
            cv,
            c: cc,
            lc: lcs,
            uc: ucs,
            l: ls,
            u: us,
            rscale: r,
            cscale: s,
            cs,
            bs,
            c0: c.to_vec(),
            lc0: lc.to_vec(),
            uc0: uc.to_vec(),
            l0: l.to_vec(),
            u0: u.to_vec(),
        }
    }
}

/// Solver settings.
#[derive(Debug, Clone)]
pub(crate) struct Settings {
    /// Relative KKT tolerance (caller space).
    pub eps: f64,
    /// Tolerance of the infeasibility certificates.
    pub eps_infeas: f64,
    pub max_iter: u64,
    pub deadline: Option<Instant>,
    pub interrupt: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    pub stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Reflection parameter `g` in `[0, 1]`.
    pub reflect: f64,
    pub check_every: u64,
    /// Smoothing of the primal weight update (0 = keep the initial weight).
    pub theta: f64,
    /// Restart thresholds: sufficient decay, necessary decay, artificial.
    pub beta: [f64; 3],
    pub verbose: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Status {
    Optimal,
    PrimalInfeasible,
    DualInfeasible,
    IterationLimit,
    TimeLimit,
}

/// Result in the caller's space.
pub(crate) struct Output {
    pub status: Status,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub iterations: u64,
    pub restarts: u64,
    /// Relative KKT errors (primal, dual, gap) of the returned point.
    pub kkt: [f64; 3],
}

/// `sum_q vals[q] * v[idx[q]]`; every index is `< v.len()` by construction.
#[inline(always)]
fn sparse_dot(vals: &[f64], idx: &[u32], v: &[f64]) -> f64 {
    debug_assert_eq!(vals.len(), idx.len());
    // SAFETY: indices are row/column numbers of the matrix, which is `v.len()` long.
    unsafe { crate::simd::sparse_dot_u32_unchecked(vals, idx, v) }
}

const PAD: usize = 16; // f64 slots per thread for reductions (128 bytes)

#[derive(Clone, Copy)]
struct Kkt {
    rp: f64,
    rd: f64,
    gap: f64,
}

impl Kkt {
    fn max(&self) -> f64 {
        if self.rp.is_nan() || self.rd.is_nan() || self.gap.is_nan() {
            return f64::INFINITY;
        }
        self.rp.max(self.rd).max(self.gap)
    }
}

/// Run restarted Halpern PDHG with `threads` participants.
pub(crate) fn run(prob: &Prob, set: &Settings, threads: usize) -> Output {
    Pool::with_scope(threads, |pool| Solver::new(prob, set, pool).solve())
}

struct Solver<'a, 'p> {
    p: &'a Prob,
    set: &'a Settings,
    pool: &'a mut Pool<'p>,
    rcuts: Vec<usize>,
    ccuts: Vec<usize>,
    red: Vec<f64>,
    // iterate, anchor, PDHG point and the next iterate, with products
    x: Vec<f64>,
    y: Vec<f64>,
    ax: Vec<f64>,
    aty: Vec<f64>,
    x0: Vec<f64>,
    y0: Vec<f64>,
    ax0: Vec<f64>,
    aty0: Vec<f64>,
    xh: Vec<f64>,
    yh: Vec<f64>,
    axh: Vec<f64>,
    atyh: Vec<f64>,
    xn: Vec<f64>,
    yn: Vec<f64>,
    axn: Vec<f64>,
    atyn: Vec<f64>,
    eta: f64,
    omega: f64,
    // caller-space norms
    bnd_norm: f64,
    c_norm: f64,
}

impl<'a, 'p> Solver<'a, 'p> {
    fn new(p: &'a Prob, set: &'a Settings, pool: &'a mut Pool<'p>) -> Self {
        let t = pool.threads();
        let rcuts = balanced_split(&p.rp, t);
        let ccuts = balanced_split(&p.cp, t);
        let (m, n) = (p.m, p.n);
        let mut bnd2 = 0.0;
        for i in 0..m {
            for v in [p.lc0[i], p.uc0[i]] {
                if v.is_finite() {
                    bnd2 += v * v;
                }
            }
        }
        let c_norm = p.c0.iter().map(|v| v * v).sum::<f64>().sqrt();
        Solver {
            p,
            set,
            pool,
            rcuts,
            ccuts,
            red: vec![0.0; t * PAD],
            x: vec![0.0; n],
            y: vec![0.0; m],
            ax: vec![0.0; m],
            aty: vec![0.0; n],
            x0: vec![0.0; n],
            y0: vec![0.0; m],
            ax0: vec![0.0; m],
            aty0: vec![0.0; n],
            xh: vec![0.0; n],
            yh: vec![0.0; m],
            axh: vec![0.0; m],
            atyh: vec![0.0; n],
            xn: vec![0.0; n],
            yn: vec![0.0; m],
            axn: vec![0.0; m],
            atyn: vec![0.0; n],
            eta: 1.0,
            omega: 1.0,
            bnd_norm: bnd2.sqrt(),
            c_norm,
        }
    }

    /// Sum the per-thread reduction slots `0..k`.
    fn reduce<const K: usize>(&self) -> [f64; K] {
        let mut s = [0.0; K];
        for t in 0..self.pool.threads() {
            for q in 0..K {
                s[q] += self.red[t * PAD + q];
            }
        }
        s
    }

    /// `out = K v` (row-parallel).
    fn mul_k(&mut self, v: &[f64], out: &mut [f64]) {
        let p = self.p;
        let o = SyncPtr::new(out);
        let cuts = &self.rcuts;
        self.pool.run(&|t| {
            let (a, b) = (cuts[t], cuts[t + 1]);
            let o = unsafe { o.slice(a, b) };
            for i in a..b {
                let (q0, q1) = (p.rp[i], p.rp[i + 1]);
                let s = sparse_dot(&p.rv[q0..q1], &p.ci[q0..q1], v);
                o[i - a] = s;
            }
        });
    }

    /// `out = K^T v` (column-parallel).
    fn mul_kt(&mut self, v: &[f64], out: &mut [f64]) {
        let p = self.p;
        let o = SyncPtr::new(out);
        let cuts = &self.ccuts;
        self.pool.run(&|t| {
            let (a, b) = (cuts[t], cuts[t + 1]);
            let o = unsafe { o.slice(a, b) };
            for j in a..b {
                let (q0, q1) = (p.cp[j], p.cp[j + 1]);
                let s = sparse_dot(&p.cv[q0..q1], &p.ri[q0..q1], v);
                o[j - a] = s;
            }
        });
    }

    /// Estimate `||K||_2` by power iteration on `K^T K`.
    fn norm_estimate(&mut self) -> f64 {
        let (m, n) = (self.p.m, self.p.n);
        let mut v: Vec<f64> = (0..n).map(|j| 1.0 + ((j * 7919) % 13) as f64 * 0.01).collect();
        let mut w = vec![0.0; m];
        let mut lam = 0.0f64;
        for it in 0..64 {
            let nv = crate::simd::norm_sq(&v).sqrt();
            if nv == 0.0 {
                return 1.0;
            }
            crate::simd::scale(&mut v, 1.0 / nv);
            self.mul_k(&v, &mut w);
            let l = crate::simd::norm_sq(&w);
            self.mul_kt(&w, &mut v);
            if it > 8 && (l - lam).abs() <= 1e-6 * l {
                lam = l;
                break;
            }
            lam = l;
        }
        lam.sqrt()
    }

    fn solve(mut self) -> Output {
        let p = self.p;
        let (m, n) = (p.m, p.n);
        let set = self.set;
        let est = self.norm_estimate();
        // Pock–Chambolle guarantees ||K|| <= 1; guard the power estimate
        self.eta = 0.99 / (est * 1.01).clamp(1e-6, 1.0);
        let cn = p.c.iter().map(|v| v * v).sum::<f64>().sqrt();
        let bn = (0..m)
            .map(|i| {
                let a = if p.lc[i].is_finite() { p.lc[i].abs() } else { 0.0 };
                let b = if p.uc[i].is_finite() { p.uc[i].abs() } else { 0.0 };
                a.max(b).powi(2)
            })
            .sum::<f64>()
            .sqrt();
        self.omega = if cn > 1e-10 && bn > 1e-10 { (cn / bn).clamp(1e-6, 1e6) } else { 1.0 };
        // start: x = proj(0), y = 0
        for j in 0..n {
            self.x[j] = 0.0f64.clamp(p.l[j], p.u[j]);
        }
        let xs = std::mem::take(&mut self.x);
        let mut ax = std::mem::take(&mut self.ax);
        self.mul_k(&xs, &mut ax);
        self.x = xs;
        self.ax = ax;
        self.set_anchor_from_current();
        let g = set.reflect;
        let mut total: u64 = 0;
        let mut restarts: u64 = 0;
        let mut k: u64 = 0; // inner iteration
        let mut r0 = f64::INFINITY;
        let mut r_prev = f64::INFINITY;
        let mut pid_i = 0.0f64;
        let mut pid_prev = 0.0f64;
        let mut dx2 = self.pdhg_primal_serial();
        let mut best: Option<(f64, Vec<f64>, Vec<f64>, Kkt)> = None;
        let mut infeas_streak = (0u32, 0u32);
        let status;
        let start = Instant::now();
        loop {
            let tau = self.eta / self.omega;
            let sigma = self.eta * self.omega;
            let wk = (k + 1) as f64 / (k + 2) as f64;
            let [dy2, cross, _] = self.row_phase(sigma, wk, g);
            let r = ((self.omega / self.eta) * dx2 + dy2 / (self.eta * self.omega) + 2.0 * cross).max(0.0).sqrt();
            if k == 0 {
                r0 = r;
            }
            total += 1;
            let restart = k >= 1
                && (r <= set.beta[0] * r0
                    || (r <= set.beta[1] * r0 && r > r_prev)
                    || (total >= 64 && k as f64 >= set.beta[2] * total as f64));
            r_prev = r;
            let check = restart || total.is_multiple_of(set.check_every) || total >= set.max_iter;
            if !check {
                let tau_next = tau; // step sizes change only at restarts
                dx2 = self.col_phase_fused(wk, g, tau_next);
                std::mem::swap(&mut self.x, &mut self.xn);
                std::mem::swap(&mut self.aty, &mut self.atyn);
                std::mem::swap(&mut self.y, &mut self.yn);
                std::mem::swap(&mut self.ax, &mut self.axn);
                k += 1;
                continue;
            }
            // unfused: products of the PDHG point and the next iterate
            self.col_phase_plain(wk, g);
            let kkt = self.kkt();
            if set.verbose && (restart || total.is_multiple_of(set.check_every * 16)) {
                eprintln!(
                    "pdlp: it {total:7} restart {restarts:4} rp {:.2e} rd {:.2e} gap {:.2e} omega {:.2e} r {:.2e} {:.2}s",
                    kkt.rp,
                    kkt.rd,
                    kkt.gap,
                    self.omega,
                    r,
                    start.elapsed().as_secs_f64()
                );
            }
            if best.as_ref().is_none_or(|b| kkt.max() < b.0) {
                best = Some((kkt.max(), self.xh.clone(), self.yh.clone(), kkt));
            }
            if kkt.max() <= set.eps {
                status = Status::Optimal;
                break;
            }
            let (pinf, dinf) = self.infeasibility();
            infeas_streak.0 = if pinf { infeas_streak.0 + 1 } else { 0 };
            infeas_streak.1 = if dinf { infeas_streak.1 + 1 } else { 0 };
            if infeas_streak.0 >= 2 {
                status = Status::PrimalInfeasible;
                break;
            }
            if infeas_streak.1 >= 2 {
                status = Status::DualInfeasible;
                break;
            }
            if total >= set.max_iter {
                status = Status::IterationLimit;
                break;
            }
            if set.deadline.is_some_and(|d| Instant::now() >= d)
                || set.interrupt.as_ref().is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
                || set.stop.as_ref().is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
            {
                status = Status::TimeLimit;
                break;
            }
            if restart {
                // PID primal weight controller (Lu, Peng & Yang 2025) on log-ratio error
                let dx = crate::simd::dist_sq(&self.xh, &self.x0).sqrt();
                let dy = crate::simd::dist_sq(&self.yh, &self.y0).sqrt();
                if dx > 1e-10 && dy > 1e-10 && set.theta > 0.0 {
                    let target = (dy / dx).ln();
                    let cur = self.omega.ln();
                    let err = target - cur;
                    pid_i = (pid_i + err).clamp(-10.0, 10.0);
                    let pid_d = err - pid_prev;
                    pid_prev = err;
                    let kp = set.theta.clamp(0.1, 0.5);
                    let ki = 0.25 * kp;
                    let kd = 0.25 * kp;
                    self.omega = (cur + kp * err + ki * pid_i + kd * pid_d).exp().clamp(1e-6, 1e6);
                }
                // restart from T(z): x = x0 = xh, ...
                self.x.copy_from_slice(&self.xh);
                self.y.copy_from_slice(&self.yh);
                self.ax.copy_from_slice(&self.axh);
                self.aty.copy_from_slice(&self.atyh);
                self.set_anchor_from_current();
                restarts += 1;
                k = 0;
                r_prev = f64::INFINITY;
            } else {
                std::mem::swap(&mut self.x, &mut self.xn);
                std::mem::swap(&mut self.aty, &mut self.atyn);
                std::mem::swap(&mut self.y, &mut self.yn);
                std::mem::swap(&mut self.ax, &mut self.axn);
                k += 1;
            }
            dx2 = self.pdhg_primal_serial();
        }
        let (xs, ys, kkt) = if matches!(status, Status::Optimal | Status::PrimalInfeasible | Status::DualInfeasible) {
            (self.xh.clone(), self.yh.clone(), self.kkt())
        } else {
            let b = best.unwrap();
            (b.1, b.2, b.3)
        };
        if set.verbose {
            eprintln!(
                "pdlp: {status:?} after {total} iterations, {restarts} restarts, rp {:.2e} rd {:.2e} gap {:.2e}, {:.3}s",
                kkt.rp,
                kkt.rd,
                kkt.gap,
                start.elapsed().as_secs_f64()
            );
        }
        let x = (0..n).map(|j| p.bs * p.cscale[j] * xs[j]).collect();
        let y = (0..m).map(|i| p.cs * p.rscale[i] * ys[i]).collect();
        Output { status, x, y, iterations: total, restarts, kkt: [kkt.rp, kkt.rd, kkt.gap] }
    }

    fn set_anchor_from_current(&mut self) {
        self.x0.copy_from_slice(&self.x);
        self.y0.copy_from_slice(&self.y);
        self.ax0.copy_from_slice(&self.ax);
        self.aty0.copy_from_slice(&self.aty);
    }

    /// `xh = proj(x - tau (c - K^T y))` (serial, after restarts / checks);
    /// returns `||x - xh||^2`.
    fn pdhg_primal_serial(&mut self) -> f64 {
        let p = self.p;
        let tau = self.eta / self.omega;
        let mut s = 0.0;
        for j in 0..p.n {
            let v = (self.x[j] - tau * (p.c[j] - self.aty[j])).clamp(p.l[j], p.u[j]);
            self.xh[j] = v;
            s += (self.x[j] - v) * (self.x[j] - v);
        }
        s
    }

    /// Dual half step and the Halpern update of `y` (row-parallel). Returns
    /// `[||y - yh||^2, (y - yh)^T K (x - xh), 0]`.
    fn row_phase(&mut self, sigma: f64, wk: f64, g: f64) -> [f64; 3] {
        let p = self.p;
        let cuts = &self.rcuts;
        let (yh, axh, yn, axn) =
            (SyncPtr::new(&mut self.yh), SyncPtr::new(&mut self.axh), SyncPtr::new(&mut self.yn), SyncPtr::new(&mut self.axn));
        let red = SyncPtr::new(&mut self.red);
        let (xh, y, ax, y0, ax0) = (&self.xh, &self.y, &self.ax, &self.y0, &self.ax0);
        let inv_sigma = 1.0 / sigma;
        let c1 = wk * (1.0 + g);
        let c2 = wk * g;
        let c3 = 1.0 - wk;
        self.pool.run(&|t| {
            let (a, b) = (cuts[t], cuts[t + 1]);
            let (yh, axh, yn, axn) = unsafe { (yh.slice(a, b), axh.slice(a, b), yn.slice(a, b), axn.slice(a, b)) };
            let (y_s, ax_s, y0_s, ax0_s, lc_s, uc_s) = (&y[a..b], &ax[a..b], &y0[a..b], &ax0[a..b], &p.lc[a..b], &p.uc[a..b]);
            let (mut dy2, mut cross) = (0.0, 0.0);
            for (o, i) in (a..b).enumerate() {
                let (q0, q1) = (p.rp[i], p.rp[i + 1]);
                let s = sparse_dot(&p.rv[q0..q1], &p.ci[q0..q1], xh);
                let yi = y_s[o];
                let axi = ax_s[o];
                let abar = 2.0 * s - axi;
                let w = abar - yi * inv_sigma;
                let pr = w.clamp(lc_s[o], uc_s[o]);
                // exact zero when the projection is inactive; sign-feasible always
                let yhi = sigma * (pr - w);
                let dy = yi - yhi;
                dy2 = dy.mul_add(dy, dy2);
                cross = dy.mul_add(axi - s, cross);
                yh[o] = yhi;
                axh[o] = s;
                yn[o] = c1.mul_add(yhi, c3.mul_add(y0_s[o], -(c2 * yi)));
                axn[o] = c1.mul_add(s, c3.mul_add(ax0_s[o], -(c2 * axi)));
            }
            let r = unsafe { red.slice(t * PAD, t * PAD + 3) };
            r[0] = dy2;
            r[1] = cross;
            r[2] = 0.0;
        });
        self.reduce::<3>()
    }

    /// `K^T yh`, the Halpern update of `x`, and the next primal half step
    /// into `xh` (column-parallel). Returns `||x_next - xh_next||^2`.
    fn col_phase_fused(&mut self, wk: f64, g: f64, tau: f64) -> f64 {
        let p = self.p;
        let cuts = &self.ccuts;
        let (xh, atyh, xn, atyn) =
            (SyncPtr::new(&mut self.xh), SyncPtr::new(&mut self.atyh), SyncPtr::new(&mut self.xn), SyncPtr::new(&mut self.atyn));
        let red = SyncPtr::new(&mut self.red);
        let (yh, x, aty, x0, aty0) = (&self.yh, &self.x, &self.aty, &self.x0, &self.aty0);
        let c1 = wk * (1.0 + g);
        let c2 = wk * g;
        let c3 = 1.0 - wk;
        self.pool.run(&|t| {
            let (a, b) = (cuts[t], cuts[t + 1]);
            let (xh, atyh, xn, atyn) = unsafe { (xh.slice(a, b), atyh.slice(a, b), xn.slice(a, b), atyn.slice(a, b)) };
            let (x_s, aty_s, x0_s, aty0_s, c_s, l_s, u_s) =
                (&x[a..b], &aty[a..b], &x0[a..b], &aty0[a..b], &p.c[a..b], &p.l[a..b], &p.u[a..b]);
            let mut dx2 = 0.0;
            for (o, j) in (a..b).enumerate() {
                let (q0, q1) = (p.cp[j], p.cp[j + 1]);
                let s = sparse_dot(&p.cv[q0..q1], &p.ri[q0..q1], yh);
                atyh[o] = s;
                let xnew = c1.mul_add(xh[o], c3.mul_add(x0_s[o], -(c2 * x_s[o])));
                let anew = c1.mul_add(s, c3.mul_add(aty0_s[o], -(c2 * aty_s[o])));
                xn[o] = xnew;
                atyn[o] = anew;
                let v = (xnew - tau * (c_s[o] - anew)).clamp(l_s[o], u_s[o]);
                xh[o] = v;
                let d = xnew - v;
                dx2 = d.mul_add(d, dx2);
            }
            let r = unsafe { red.slice(t * PAD, t * PAD + 1) };
            r[0] = dx2;
        });
        self.reduce::<1>()[0]
    }

    /// `K^T yh` and the Halpern update of `x` without the next half step.
    fn col_phase_plain(&mut self, wk: f64, g: f64) {
        let p = self.p;
        let cuts = &self.ccuts;
        let (atyh, xn, atyn) = (SyncPtr::new(&mut self.atyh), SyncPtr::new(&mut self.xn), SyncPtr::new(&mut self.atyn));
        let (yh, xh, x, aty, x0, aty0) = (&self.yh, &self.xh, &self.x, &self.aty, &self.x0, &self.aty0);
        let c1 = wk * (1.0 + g);
        let c2 = wk * g;
        let c3 = 1.0 - wk;
        self.pool.run(&|t| {
            let (a, b) = (cuts[t], cuts[t + 1]);
            let (atyh, xn, atyn) = unsafe { (atyh.slice(a, b), xn.slice(a, b), atyn.slice(a, b)) };
            let (xh_s, x_s, aty_s, x0_s, aty0_s) = (&xh[a..b], &x[a..b], &aty[a..b], &x0[a..b], &aty0[a..b]);
            for (o, j) in (a..b).enumerate() {
                let (q0, q1) = (p.cp[j], p.cp[j + 1]);
                let s = sparse_dot(&p.cv[q0..q1], &p.ri[q0..q1], yh);
                atyh[o] = s;
                xn[o] = c1.mul_add(xh_s[o], c3.mul_add(x0_s[o], -(c2 * x_s[o])));
                atyn[o] = c1.mul_add(s, c3.mul_add(aty0_s[o], -(c2 * aty_s[o])));
            }
        });
    }

    /// Relative KKT error of the PDHG point `(xh, yh)` in the caller's space.
    fn kkt(&self) -> Kkt {
        let p = self.p;
        let (cs, bs) = (p.cs, p.bs);
        let mut rp2 = 0.0;
        let mut dobj = 0.0;
        for i in 0..p.m {
            let r = p.rscale[i];
            let ax = bs * self.axh[i] / r;
            let pr = ax.clamp(p.lc0[i], p.uc0[i]);
            rp2 += (ax - pr) * (ax - pr);
            let y = cs * r * self.yh[i];
            if y > 0.0 && p.lc0[i].is_finite() {
                dobj += p.lc0[i] * y;
            } else if y < 0.0 && p.uc0[i].is_finite() {
                dobj += p.uc0[i] * y;
            }
        }
        let mut rd2 = 0.0;
        let mut pobj = 0.0;
        for j in 0..p.n {
            let s = p.cscale[j];
            let x = bs * s * self.xh[j];
            pobj += p.c0[j] * x;
            let rc = p.c0[j] - cs * self.atyh[j] / s;
            let (lf, uf) = (p.l0[j].is_finite(), p.u0[j].is_finite());
            let lam = match (lf, uf) {
                (true, true) => rc,
                (true, false) => rc.max(0.0),
                (false, true) => rc.min(0.0),
                (false, false) => 0.0,
            };
            rd2 += (rc - lam) * (rc - lam);
            if lam > 0.0 {
                dobj += p.l0[j] * lam;
            } else if lam < 0.0 {
                dobj += p.u0[j] * lam;
            }
        }
        Kkt {
            rp: rp2.sqrt() / (1.0 + self.bnd_norm),
            rd: rd2.sqrt() / (1.0 + self.c_norm),
            gap: (pobj - dobj).abs() / (1.0 + pobj.abs() + dobj.abs()),
        }
    }

    /// Test the iterate differences `T(z) - z` for primal (dual ray) and
    /// dual (primal ray) infeasibility certificates (Applegate, Lu, Lubin &
    /// Hinder 2021). Rays are invariant under the diagonal scaling, so the
    /// test runs on the preconditioned problem, where `||K||_2 <= 1`.
    fn infeasibility(&self) -> (bool, bool) {
        let p = self.p;
        let eps = self.set.eps_infeas;
        // dual ray dy = yh - y, sign-projected (the removed part e enters the
        // residual through ||K^T e|| <= ||e||), dlam = proj(-K^T dy)
        let mut obj = 0.0;
        let mut e2 = 0.0;
        let mut dy2 = 0.0;
        for i in 0..p.m {
            let dy = self.yh[i] - self.y[i];
            dy2 += dy * dy;
            if dy > 0.0 {
                if p.lc[i].is_finite() {
                    obj += p.lc[i] * dy;
                } else {
                    e2 += dy * dy;
                }
            } else if dy < 0.0 {
                if p.uc[i].is_finite() {
                    obj += p.uc[i] * dy;
                } else {
                    e2 += dy * dy;
                }
            }
        }
        let mut res2 = 0.0;
        for j in 0..p.n {
            let g = -(self.atyh[j] - self.aty[j]);
            if g > 0.0 {
                if p.l[j].is_finite() {
                    obj += p.l[j] * g;
                } else {
                    res2 += g * g;
                }
            } else if g < 0.0 {
                if p.u[j].is_finite() {
                    obj += p.u[j] * g;
                } else {
                    res2 += g * g;
                }
            }
        }
        let res = res2.sqrt() + 1.01 * e2.sqrt();
        let pinf = dy2 > 0.0 && obj > 0.0 && res <= eps * obj;
        // primal ray dx = xh - x: c^T dx < 0, dx and K dx in the recession
        // cones of the bounds
        let mut cdx = 0.0;
        let mut viol2 = 0.0;
        let mut dx2 = 0.0;
        let cone = |v: f64, lf: bool, uf: bool| -> f64 {
            let pr = match (lf, uf) {
                (true, true) => 0.0,
                (true, false) => v.max(0.0),
                (false, true) => v.min(0.0),
                (false, false) => v,
            };
            v - pr
        };
        for j in 0..p.n {
            let dx = self.xh[j] - self.x[j];
            dx2 += dx * dx;
            cdx += p.c[j] * dx;
            let v = cone(dx, p.l[j].is_finite(), p.u[j].is_finite());
            viol2 += v * v;
        }
        for i in 0..p.m {
            let v = cone(self.axh[i] - self.ax[i], p.lc[i].is_finite(), p.uc[i].is_finite());
            viol2 += v * v;
        }
        let cn = p.c.iter().map(|v| v * v).sum::<f64>().sqrt();
        let dinf = dx2 > 0.0 && cdx < 0.0 && viol2.sqrt() * cn <= eps * (-cdx);
        if self.set.verbose && (pinf || dinf) {
            eprintln!(
                "pdlp: certificate candidate: dual ray obj {obj:.3e} res {res:.3e} |dy| {:.3e}; primal ray c^T dx {cdx:.3e} viol {:.3e} |dx| {:.3e}",
                dy2.sqrt(),
                viol2.sqrt(),
                dx2.sqrt()
            );
        }
        (pinf, dinf)
    }
}
