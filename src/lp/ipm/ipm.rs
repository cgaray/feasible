//! Primal–dual predictor–corrector iterations.

use crate::time::Instant;

use super::super::certify::{Iv, min_product};
use super::super::params::LpParams;
use super::Problem;
use super::normal::Normal;
use crate::simd;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Status {
    Optimal,
    /// Outward-certified Farkas primal infeasibility ray on `Problem`.
    Infeasible,
    /// Diverging primal recession ray on `Problem`.
    Unbounded,
    /// Stopped early but the point is accurate enough for crossover.
    Imprecise,
    Failed,
    TimeLimit,
    IterationLimit,
    /// Not attempted: the normal-equations factor would be too large to be
    /// competitive while racing other methods.
    Abandoned,
}

pub(crate) struct IpmResult {
    pub status: Status,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub iterations: usize,
}

impl IpmResult {
    fn abandoned() -> IpmResult {
        IpmResult { status: Status::Abandoned, x: Vec::new(), y: Vec::new(), iterations: 0 }
    }
}

/// Search direction.
struct Dir {
    dx: Vec<f64>,
    dy: Vec<f64>,
    dzl: Vec<f64>,
    dzu: Vec<f64>,
}

impl Dir {
    fn new(m: usize, n: usize) -> Dir {
        Dir { dx: vec![0.0; n], dy: vec![0.0; m], dzl: vec![0.0; n], dzu: vec![0.0; n] }
    }
}

/// Relative primal / dual infeasibility and gap tolerances.
const TOL_FEAS: f64 = 1e-8;
const TOL_GAP: f64 = 1e-9;
const MAX_ITER: usize = 300;
/// Primal regularization for bounded and free variables.
/// Primal regularization of bounded variables: `clamp(REG_P_MU * mu, REG_P_MIN, REG_P_MAX)`.
/// Large values early keep iterates bounded on problems with unbounded
/// optimal faces; small values late keep the dual residual from stalling.
const REG_P_MAX: f64 = 1e-10;
const REG_P_MIN: f64 = 1e-14;
const REG_P_MU: f64 = 1e-8;
const REG_FREE: f64 = 1e-8;
/// Dual regularization.
const REG_D: f64 = 1e-10;

struct Ipm<'a> {
    p: &'a Problem,
    ne: Normal,
    x: Vec<f64>,
    y: Vec<f64>,
    zl: Vec<f64>,
    zu: Vec<f64>,
    hl: Vec<bool>,
    hu: Vec<bool>,
    theta: Vec<f64>,
    // scratch
    rhs: Vec<f64>,
    wn: Vec<f64>,
    /// Largest relative residual of the normal equations solves in the
    /// current iteration (diagnostics).
    max_res: f64,
    factor_time: f64,
}

fn inf_norm(v: &[f64]) -> f64 {
    simd::inf_norm(v)
}

/// `out = A v` (n -> m).
fn mul_a(p: &Problem, v: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for j in 0..p.n {
        let s = v[j];
        if s != 0.0 {
            for q in p.cp[j]..p.cp[j + 1] {
                out[p.ri[q]] += p.cv[q] * s;
            }
        }
    }
}

pub(crate) fn run(p: &Problem, params: &LpParams, verbose: bool) -> IpmResult {
    let t0 = Instant::now();
    let ne = match Normal::new(p, params) {
        Ok(ne) => ne,
        Err(super::normal::NormalError::TimeLimit) => {
            return IpmResult { status: Status::TimeLimit, x: Vec::new(), y: Vec::new(), iterations: 0 };
        }
        Err(super::normal::NormalError::Abandoned) => {
            return IpmResult { status: Status::Abandoned, x: Vec::new(), y: Vec::new(), iterations: 0 };
        }
    };
    let fs = ne.factor_stats();
    if verbose {
        eprintln!(
            "ipm: {} rows, {} cols ({} free), {} nnz; L: {} nnz, {} supernodes, {:.3e} flops, {} dense cols; analyze {:.3}s",
            p.m,
            p.n,
            (0..p.n).filter(|&j| !p.l[j].is_finite() && !p.u[j].is_finite()).count(),
            p.ci.len(),
            fs.nnz,
            fs.supernodes,
            fs.flops,
            ne.num_dense(),
            t0.elapsed().as_secs_f64()
        );
    }
    // When racing (an interrupt flag is set), give up at once if the
    // symbolic analysis predicts a factor far too expensive to win.
    {
        let too_big = fs.nnz as f64 > 1e8_f64.min(50.0 * p.ci.len() as f64).max(5e6) || fs.flops > 1e11;
        if params.interrupt.is_some() && too_big {
            return IpmResult::abandoned();
        }
    }
    let (m, n) = (p.m, p.n);
    let mut ipm = Ipm {
        p,
        ne,
        x: vec![0.0; n],
        y: vec![0.0; m],
        zl: vec![0.0; n],
        zu: vec![0.0; n],
        hl: p.l.iter().map(|v| v.is_finite()).collect(),
        hu: p.u.iter().map(|v| v.is_finite()).collect(),
        theta: vec![1.0; n],
        rhs: vec![0.0; m],
        wn: vec![0.0; n],
        max_res: 0.0,
        factor_time: 0.0,
    };
    if !ipm.starting_point(params) {
        return IpmResult { status: Status::TimeLimit, x: Vec::new(), y: Vec::new(), iterations: 0 };
    }
    let status = ipm.iterate(params, verbose);
    if verbose {
        eprintln!("ipm: factorization time {:.3}s", ipm.factor_time);
    }
    IpmResult { status: status.0, x: ipm.x, y: ipm.y, iterations: status.1 }
}

impl<'a> Ipm<'a> {
    /// `A_j^T v`.
    #[inline]
    fn col_dot(&self, j: usize, v: &[f64]) -> f64 {
        let p = self.p;
        let (q0, q1) = (p.cp[j], p.cp[j + 1]);
        simd::sparse_dot_usize(&p.cv[q0..q1], &p.ri[q0..q1], v)
    }

    /// Mehrotra-type starting point adapted to bounds. Returns `false` if interrupted.
    fn starting_point(&mut self, params: &LpParams) -> bool {
        let p = self.p;
        let (m, n) = (p.m, p.n);
        let theta = vec![1.0; n];
        let stop = || params.interrupted() || params.deadline.is_some_and(|d| Instant::now() >= d);
        if !self.ne.factor(p, &theta, 1e-8, &stop) {
            return false;
        }
        // reference point inside the bounds
        let x0: Vec<f64> = (0..n)
            .map(|j| match (self.hl[j], self.hu[j]) {
                (true, true) => 0.5 * (p.l[j] + p.u[j]),
                (true, false) => p.l[j],
                (false, true) => p.u[j],
                (false, false) => 0.0,
            })
            .collect();
        // x = x0 + A^T (A A^T)^{-1} (b - A x0)
        let mut r = vec![0.0; m];
        mul_a(p, &x0, &mut r);
        for i in 0..m {
            r[i] = p.b[i] - r[i];
        }
        let mut w = vec![0.0; m];
        self.ne.solve(p, &theta, &r, &mut w);
        let mut x: Vec<f64> = (0..n).map(|j| x0[j] + self.col_dot(j, &w)).collect();
        // y = (A A^T)^{-1} A c, z = c - A^T y
        mul_a(p, &p.c, &mut r);
        let mut y = vec![0.0; m];
        self.ne.solve(p, &theta, &r, &mut y);
        let z: Vec<f64> = (0..n).map(|j| p.c[j] - self.col_dot(j, &y)).collect();
        let mut zl = vec![0.0; n];
        let mut zu = vec![0.0; n];
        // shifts
        let mut minp = f64::INFINITY;
        let mut mind = f64::INFINITY;
        for j in 0..n {
            if self.hl[j] {
                minp = minp.min(x[j] - p.l[j]);
            }
            if self.hu[j] {
                minp = minp.min(p.u[j] - x[j]);
            }
            match (self.hl[j], self.hu[j]) {
                (true, true) => {
                    zl[j] = z[j].max(0.0);
                    zu[j] = (-z[j]).max(0.0);
                }
                (true, false) => zl[j] = z[j],
                (false, true) => zu[j] = -z[j],
                _ => {}
            }
            if self.hl[j] {
                mind = mind.min(zl[j]);
            }
            if self.hu[j] {
                mind = mind.min(zu[j]);
            }
        }
        let dp = (-1.5 * minp).max(0.0);
        let dd = (-1.5 * mind).max(0.0);
        let (mut sxz, mut sx, mut sz) = (0.0, 0.0, 0.0);
        for j in 0..n {
            if self.hl[j] {
                let (a, b) = (x[j] - p.l[j] + dp, zl[j] + dd);
                sxz += a * b;
                sx += a;
                sz += b;
            }
            if self.hu[j] {
                let (a, b) = (p.u[j] - x[j] + dp, zu[j] + dd);
                sxz += a * b;
                sx += a;
                sz += b;
            }
        }
        let mut dp2 = dp + if sz > 0.0 { 0.5 * sxz / sz } else { 0.0 };
        let mut dd2 = dd + if sx > 0.0 { 0.5 * sxz / sx } else { 0.0 };
        let scale = 1.0 + inf_norm(&p.b).max(inf_norm(&p.c)) * 1e-3;
        if !(dp2 > 1e-2) {
            dp2 = 1e-2 * scale;
        }
        if !(dd2 > 1e-2) {
            dd2 = 1e-2 * scale;
        }
        for j in 0..n {
            match (self.hl[j], self.hu[j]) {
                (true, true) => {
                    let wdt = p.u[j] - p.l[j];
                    let (lo, hi) = (p.l[j] + dp2, p.u[j] - dp2);
                    x[j] = if 2.0 * dp2 >= wdt || lo >= hi { 0.5 * (p.l[j] + p.u[j]) } else { x[j].clamp(lo, hi) };
                    zl[j] += dd2;
                    zu[j] += dd2;
                }
                (true, false) => {
                    x[j] = p.l[j] + (x[j] - p.l[j]).max(0.0) + dp2;
                    zl[j] = zl[j].max(0.0) + dd2;
                }
                (false, true) => {
                    x[j] = p.u[j] - (p.u[j] - x[j]).max(0.0) - dp2;
                    zu[j] = zu[j].max(0.0) + dd2;
                }
                _ => {}
            }
        }
        self.x = x;
        self.y = y;
        self.zl = zl;
        self.zu = zu;
        true
    }

    fn update_theta(&mut self, mu: f64, reg_boost: f64) {
        let reg = (REG_P_MU * mu * reg_boost).clamp(REG_P_MIN, (REG_P_MAX * reg_boost).min(1e-7));
        let p = self.p;
        for j in 0..p.n {
            let mut d = 0.0;
            if self.hl[j] {
                d += (self.zl[j] / (self.x[j] - p.l[j])).min(1e18);
            }
            if self.hu[j] {
                d += (self.zu[j] / (p.u[j] - self.x[j])).min(1e18);
            }
            d += if self.hl[j] || self.hu[j] { reg } else { REG_FREE };
            self.theta[j] = 1.0 / d;
        }
    }

    /// Outward-rounded Farkas certificate check on `A x = b, l <= x <= u`:
    /// proves infeasibility if `b^T y + sum_j min_{x_j in [l_j, u_j]} (-A_j^T y) x_j > 0`.
    fn is_farkas_certificate(&self, y: &[f64], yn: f64, bnorm: f64) -> bool {
        let p = self.p;
        if !yn.is_finite() || yn == 0.0 {
            return false;
        }
        for sgn in [1.0f64, -1.0f64] {
            let mut total = Iv::point(0.0);
            for i in 0..p.m {
                let yi = sgn * y[i];
                if yi != 0.0 {
                    total = total.add(Iv::point(yi).mul_point(p.b[i]));
                }
            }
            let mut ok = true;
            for j in 0..p.n {
                let mut neg_aty = Iv::point(0.0);
                for q in p.cp[j]..p.cp[j + 1] {
                    let yi = sgn * y[p.ri[q]];
                    if yi != 0.0 {
                        neg_aty = neg_aty.sub(Iv::point(yi).mul_point(p.cv[q]));
                    }
                }
                let t = min_product(neg_aty, p.l[j], p.u[j]);
                if !t.is_finite() {
                    ok = false;
                    break;
                }
                total = total.add(Iv::point(t));
            }
            if ok && total.lo > 1e-6 * yn * (1.0 + bnorm) {
                return true;
            }
        }
        false
    }

    /// Solve the Newton system for primal residual `rb`, dual residual
    /// `rc` and complementarity right-hand sides `rl`, `ru`.
    fn newton(&mut self, rb: &[f64], rc: &[f64], rl: &[f64], ru: &[f64], d: &mut Dir) {
        let p = self.p;
        let (m, n) = (p.m, p.n);
        // rhat = rc - rl/xl + ru/xu, stored in d.dx temporarily
        for j in 0..n {
            let mut r = rc[j];
            if self.hl[j] {
                r -= rl[j] / (self.x[j] - p.l[j]);
            }
            if self.hu[j] {
                r += ru[j] / (p.u[j] - self.x[j]);
            }
            d.dx[j] = r;
            self.wn[j] = self.theta[j] * r;
        }
        mul_a(p, &self.wn, &mut self.rhs);
        for i in 0..m {
            self.rhs[i] += rb[i];
        }
        let res = self.ne.solve(p, &self.theta, &self.rhs, &mut d.dy);
        self.max_res = self.max_res.max(res);
        for j in 0..n {
            let dx = self.theta[j] * (self.col_dot(j, &d.dy) - d.dx[j]);
            d.dx[j] = dx;
            d.dzl[j] = if self.hl[j] { (rl[j] - self.zl[j] * dx) / (self.x[j] - p.l[j]) } else { 0.0 };
            d.dzu[j] = if self.hu[j] { (ru[j] + self.zu[j] * dx) / (p.u[j] - self.x[j]) } else { 0.0 };
        }
    }

    /// Maximal primal and dual step lengths to the boundary.
    fn max_steps(&self, d: &Dir) -> (f64, f64) {
        let p = self.p;
        let mut ap = f64::INFINITY;
        let mut ad = f64::INFINITY;
        for j in 0..p.n {
            let dx = d.dx[j];
            if self.hl[j] {
                if dx < 0.0 {
                    ap = ap.min((self.x[j] - p.l[j]) / -dx);
                }
                if d.dzl[j] < 0.0 {
                    ad = ad.min(self.zl[j] / -d.dzl[j]);
                }
            }
            if self.hu[j] {
                if dx > 0.0 {
                    ap = ap.min((p.u[j] - self.x[j]) / dx);
                }
                if d.dzu[j] < 0.0 {
                    ad = ad.min(self.zu[j] / -d.dzu[j]);
                }
            }
        }
        (ap, ad)
    }

    /// Complementarity products after steps `(ap, ad)` along `d`.
    fn mu_after(&self, d: &Dir, ap: f64, ad: f64, ncomp: f64) -> f64 {
        let p = self.p;
        let mut s = 0.0;
        for j in 0..p.n {
            if self.hl[j] {
                s += (self.x[j] + ap * d.dx[j] - p.l[j]) * (self.zl[j] + ad * d.dzl[j]);
            }
            if self.hu[j] {
                s += (p.u[j] - self.x[j] - ap * d.dx[j]) * (self.zu[j] + ad * d.dzu[j]);
            }
        }
        s / ncomp
    }

    fn iterate(&mut self, params: &LpParams, verbose: bool) -> (Status, usize) {
        let p = self.p;
        let (m, n) = (p.m, p.n);
        let ncomp = (0..n).map(|j| self.hl[j] as usize + self.hu[j] as usize).sum::<usize>() as f64;
        let bnorm = inf_norm(&p.b);
        let cnorm = inf_norm(&p.c);
        let mut rb = vec![0.0; m];
        let mut rc = vec![0.0; n];
        let mut rl = vec![0.0; n];
        let mut ru = vec![0.0; n];
        let mut aff = Dir::new(m, n);
        let mut dir = Dir::new(m, n);
        let mut corr = Dir::new(m, n);
        let zero_m = vec![0.0; m];
        let zero_n = vec![0.0; n];
        let mut best_merit = f64::INFINITY;
        let mut best_x = vec![0.0; n];
        let mut best_y = vec![0.0; m];
        let mut small_steps = 0;
        let mut last_improve = 0;
        let mut reg_boost = 1.0f64;
        for iter in 0..MAX_ITER {
            if params.deadline.is_some_and(|d| Instant::now() >= d) || params.interrupted() {
                return (Status::TimeLimit, iter);
            }
            // residuals
            mul_a(p, &self.x, &mut rb);
            for i in 0..m {
                rb[i] = p.b[i] - rb[i];
            }
            let mut mu = 0.0;
            let mut pobj = 0.0;
            let mut dobj = simd::dot(&p.b, &self.y);
            for j in 0..n {
                rc[j] = p.c[j] - self.col_dot(j, &self.y) - self.zl[j] + self.zu[j];
                pobj += p.c[j] * self.x[j];
                if self.hl[j] {
                    mu += (self.x[j] - p.l[j]) * self.zl[j];
                    dobj += p.l[j] * self.zl[j];
                }
                if self.hu[j] {
                    mu += (p.u[j] - self.x[j]) * self.zu[j];
                    dobj -= p.u[j] * self.zu[j];
                }
            }
            mu /= ncomp;
            let pinf = inf_norm(&rb) / (1.0 + bnorm);
            let dinf = inf_norm(&rc) / (1.0 + cnorm);
            let gap = (pobj - dobj).abs() / (1.0 + pobj.abs());
            if verbose {
                eprintln!(
                    "ipm {iter:3}: pobj {pobj:+.10e} dobj {dobj:+.10e} pinf {pinf:.2e} dinf {dinf:.2e} gap {gap:.2e} mu {mu:.2e} res {:.1e} huge {}",
                    self.max_res, self.ne.fac.huge
                );
                self.max_res = 0.0;
            }
            if !(pobj.is_finite() && dobj.is_finite() && mu.is_finite()) {
                return self.finish((best_merit, best_x, best_y), iter);
            }
            let merit = pinf.max(dinf).max(gap);
            if merit < best_merit {
                if merit < 0.5 * best_merit {
                    last_improve = iter;
                }
                best_merit = merit;
                best_x.copy_from_slice(&self.x);
                best_y.copy_from_slice(&self.y);
            }
            // stagnation: no substantial progress for several iterations
            if (iter >= last_improve + 6 && best_merit < 1e-5) || (iter >= last_improve + 3 && best_merit < 1e-7) {
                return self.finish((best_merit, best_x, best_y), iter);
            }
            if pinf < TOL_FEAS && dinf < TOL_FEAS && gap < TOL_GAP {
                return (Status::Optimal, iter);
            }
            if iter as u64 >= params.iteration_limit {
                return (Status::IterationLimit, iter);
            }
            let xn = inf_norm(&self.x);
            let yn = inf_norm(&self.y);
            if iter >= 6 {
                if pinf > 1e-6 && yn > 1e6 * (1.0 + cnorm) && self.is_farkas_certificate(&self.y, yn, bnorm) {
                    return (Status::Infeasible, iter);
                }
                if xn > 1e8 * (1.0 + bnorm) && pinf < 1e-3 && pobj < -1e7 * (1.0 + cnorm) * (1.0 + bnorm) {
                    return (Status::Unbounded, iter);
                }
            }
            if xn > 1e30 || yn > 1e30 {
                return self.finish((best_merit, best_x, best_y), iter);
            }
            if small_steps >= 5 {
                return self.finish((best_merit, best_x, best_y), iter);
            }

            // factorize with dynamic primal-dual regularization
            self.update_theta(mu, reg_boost);
            let reg_d = (REG_D * mu.clamp(1e-4, 1.0) * reg_boost).clamp(1e-12, 1e-6);
            let tf = Instant::now();
            let stop = || params.interrupted() || params.deadline.is_some_and(|d| Instant::now() >= d);
            if !self.ne.factor(p, &self.theta, reg_d, &stop) {
                return (Status::TimeLimit, iter);
            }
            self.factor_time += tf.elapsed().as_secs_f64();

            // predictor
            for j in 0..n {
                rl[j] = if self.hl[j] { -(self.x[j] - p.l[j]) * self.zl[j] } else { 0.0 };
                ru[j] = if self.hu[j] { -(p.u[j] - self.x[j]) * self.zu[j] } else { 0.0 };
            }
            self.newton(&rb, &rc, &rl, &ru, &mut aff);
            let (ap, ad) = self.max_steps(&aff);
            let (ap, ad) = (ap.min(1.0), ad.min(1.0));
            let mu_aff = self.mu_after(&aff, ap, ad, ncomp);
            let sigma = if mu > 0.0 && mu_aff.is_finite() { (mu_aff / mu).powi(3).clamp(0.0, 1.0) } else { 0.0 };

            // corrector
            let smu = sigma * mu;
            for j in 0..n {
                if self.hl[j] {
                    rl[j] = smu - (self.x[j] - p.l[j]) * self.zl[j] - aff.dx[j] * aff.dzl[j];
                }
                if self.hu[j] {
                    ru[j] = smu - (p.u[j] - self.x[j]) * self.zu[j] + aff.dx[j] * aff.dzu[j];
                }
            }
            self.newton(&rb, &rc, &rl, &ru, &mut dir);
            let (mut ap, mut ad) = self.max_steps(&dir);

            // Gondzio multiple centrality correctors
            let max_corr = 2;
            for _ in 0..max_corr {
                let (ap0, ad0) = (ap.min(1.0), ad.min(1.0));
                if ap0 >= 1.0 && ad0 >= 1.0 {
                    break;
                }
                let atp = (1.5 * ap0 + 0.1).min(1.0);
                let atd = (1.5 * ad0 + 0.1).min(1.0);
                let (bmin, bmax) = (0.1 * smu, 10.0 * smu);
                for j in 0..n {
                    rl[j] = 0.0;
                    ru[j] = 0.0;
                    if self.hl[j] {
                        let v = (self.x[j] + atp * dir.dx[j] - p.l[j]) * (self.zl[j] + atd * dir.dzl[j]);
                        rl[j] = if v < bmin {
                            bmin - v
                        } else if v > bmax {
                            (bmax - v).max(-bmax)
                        } else {
                            0.0
                        };
                    }
                    if self.hu[j] {
                        let v = (p.u[j] - self.x[j] - atp * dir.dx[j]) * (self.zu[j] + atd * dir.dzu[j]);
                        ru[j] = if v < bmin {
                            bmin - v
                        } else if v > bmax {
                            (bmax - v).max(-bmax)
                        } else {
                            0.0
                        };
                    }
                }
                self.newton(&zero_m, &zero_n, &rl, &ru, &mut corr);
                for j in 0..n {
                    corr.dx[j] += dir.dx[j];
                    corr.dzl[j] += dir.dzl[j];
                    corr.dzu[j] += dir.dzu[j];
                }
                for i in 0..m {
                    corr.dy[i] += dir.dy[i];
                }
                let (cp_, cd_) = self.max_steps(&corr);
                if cp_.min(1.0) + cd_.min(1.0) >= 1.01 * (ap0 + ad0) {
                    std::mem::swap(&mut dir, &mut corr);
                    ap = cp_;
                    ad = cd_;
                } else {
                    break;
                }
            }

            let ap = (0.9995 * ap).min(1.0);
            let ad = (0.9995 * ad).min(1.0);
            if verbose {
                eprintln!("      steps ap {ap:.3e} ad {ad:.3e} sigma {sigma:.2e}");
            }
            if ap < 1e-8 && ad < 1e-8 {
                small_steps += 1;
            } else {
                small_steps = 0;
            }
            if self.ne.fac.huge > 0 || self.max_res > 1e-6 || (ap < 1e-3 && ad < 1e-3) {
                reg_boost = (reg_boost * 10.0).min(1e4);
            } else if ap > 0.1 && ad > 0.1 {
                reg_boost = (reg_boost * 0.5).max(1.0);
            }
            for j in 0..n {
                self.x[j] += ap * dir.dx[j];
                if self.hl[j] {
                    self.zl[j] = (self.zl[j] + ad * dir.dzl[j]).max(1e-300);
                }
                if self.hu[j] {
                    self.zu[j] = (self.zu[j] + ad * dir.dzu[j]).max(1e-300);
                }
                // keep strictly interior
                match (self.hl[j], self.hu[j]) {
                    (true, true) => {
                        if self.x[j] <= p.l[j] {
                            let nudged = p.l[j].next_up();
                            self.x[j] = if nudged < p.u[j] { nudged } else { 0.5 * (p.l[j] + p.u[j]) };
                        } else if self.x[j] >= p.u[j] {
                            let nudged = p.u[j].next_down();
                            self.x[j] = if nudged > p.l[j] { nudged } else { 0.5 * (p.l[j] + p.u[j]) };
                        }
                    }
                    (true, false) => {
                        if self.x[j] <= p.l[j] {
                            self.x[j] = p.l[j].next_up();
                        }
                    }
                    (false, true) => {
                        if self.x[j] >= p.u[j] {
                            self.x[j] = p.u[j].next_down();
                        }
                    }
                    (false, false) => {}
                }
            }
            for i in 0..m {
                self.y[i] += ad * dir.dy[i];
            }
        }
        self.finish((best_merit, best_x, best_y), MAX_ITER)
    }

    fn finish(&mut self, best: (f64, Vec<f64>, Vec<f64>), iter: usize) -> (Status, usize) {
        if best.0 < 1e-5 {
            self.x = best.1;
            self.y = best.2;
            (Status::Imprecise, iter)
        } else {
            (Status::Failed, iter)
        }
    }
}
