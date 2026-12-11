//! Primal–dual interior-point method for convex conic programs with a quadratic objective:
//!
//! ```text
//!     minimize   ½ x'Px + q'x
//!     subject to A x + s = b,   s ∈ K
//! ```
//!
//! `K` is a product of zero cones (equalities), nonnegative orthants and second-order cones.
//! The method is the homogeneous self-dual embedding with a quadratic objective (Goulart and
//! Chen 2024), Nesterov–Todd scaling and Mehrotra's
//! predictor–corrector. Infeasibility and unboundedness come out as certificates.
//!
//! The scaling of a second-order cone of dimension `p` is a dense `p × p` block. The KKT
//! system keeps it sparse by writing it as `η²(I + uu' − vv')` and adding two variables per
//! cone, so a cone over 10,000 variables costs 20,000 nonzeros rather than 10⁸.

use crate::time::Instant;
use std::time::Duration;

use super::ldl::Ldl;
use crate::solution::{Interrupt, Limit};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cone {
    /// `s = 0`: equality rows.
    Zero(usize),
    /// `s ≥ 0`.
    Nonneg(usize),
    /// `s₀ ≥ ‖s₁…‖`.
    Soc(usize),
}

impl Cone {
    fn dim(self) -> usize {
        match self {
            Cone::Zero(d) | Cone::Nonneg(d) | Cone::Soc(d) => d,
        }
    }
}

pub(crate) struct ConicData {
    pub n: usize,
    /// Upper triangle (`i <= j`) of the symmetric PSD matrix `P`.
    pub p: Vec<(usize, usize, f64)>,
    pub q: Vec<f64>,
    /// `A` as `(row, col, value)`.
    pub a: Vec<(usize, usize, f64)>,
    pub b: Vec<f64>,
    /// Cones in row order; their dimensions add up to `b.len()`.
    pub cones: Vec<Cone>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConicStatus {
    Optimal,
    PrimalInfeasible,
    DualInfeasible,
    Stopped(Limit),
    Numerical,
}

pub(crate) struct ConicResult {
    pub status: ConicStatus,
    pub x: Vec<f64>,
    /// Multipliers of the rows `a'x + s = b` (in the cone dual to each row's), at an
    /// optimal point; empty otherwise.
    pub z: Vec<f64>,
    /// Primal objective `½x'Px + q'x` at the returned point.
    pub pobj: f64,
    /// Dual objective `−½x'Px − b'z` at the returned point: a lower bound on the optimum
    /// up to the dual residual.
    pub dobj: f64,
    pub iterations: u64,
}

pub(crate) struct Limits<'a> {
    pub time: Option<Duration>,
    pub iterations: Option<u64>,
    pub interrupt: Option<&'a Interrupt>,
}

const MAX_ITER: u64 = 200;
const EPS: f64 = 1e-8;
const EPS_INFEAS: f64 = 1e-8;
const EPS_REDUCED: f64 = 1e-6;
const STATIC_REG: f64 = 1e-8;
const STEP_FRACTION: f64 = 0.99;

/// Sparse matrix in compressed columns, for `A x` and `A' z`.
struct Csc {
    rows: usize,
    cp: Vec<usize>,
    ri: Vec<usize>,
    v: Vec<f64>,
}

impl Csc {
    fn from_triplets(rows: usize, cols: usize, t: &[(usize, usize, f64)]) -> Csc {
        let mut cp = vec![0usize; cols + 1];
        for &(_, j, _) in t {
            cp[j + 1] += 1;
        }
        for j in 0..cols {
            cp[j + 1] += cp[j];
        }
        let mut next = cp.clone();
        let mut ri = vec![0usize; t.len()];
        let mut v = vec![0.0; t.len()];
        for &(i, j, a) in t {
            ri[next[j]] = i;
            v[next[j]] = a;
            next[j] += 1;
        }
        Csc { rows, cp, ri, v }
    }
    /// `out = A x`
    fn mul(&self, x: &[f64], out: &mut [f64]) {
        out[..self.rows].fill(0.0);
        for (j, &xj) in x.iter().enumerate() {
            if xj != 0.0 {
                for k in self.cp[j]..self.cp[j + 1] {
                    out[self.ri[k]] += self.v[k] * xj;
                }
            }
        }
    }
    /// `out = A' z`
    fn mul_t(&self, z: &[f64], out: &mut [f64]) {
        for (j, o) in out.iter_mut().enumerate().take(self.cp.len() - 1) {
            *o = (self.cp[j]..self.cp[j + 1]).map(|k| self.v[k] * z[self.ri[k]]).sum();
        }
    }
}

/// `out = P x` for `P` given by its upper triangle.
fn mul_sym(p: &[(usize, usize, f64)], x: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for &(i, j, v) in p {
        out[i] += v * x[j];
        if i != j {
            out[j] += v * x[i];
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn inf_norm(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, v| m.max(v.abs()))
}

// ----- Cone algebra ---------------------------------------------------------------------

/// Nesterov–Todd scaling of one cone at `(s, z)`: `W z = W⁻¹ s = λ`.
enum Scaling {
    Zero,
    /// `w = √(s/z)` elementwise.
    Nonneg(Vec<f64>),
    /// `W = η W̄` with `W̄ = [w₀ w₁'; w₁ I + w₁w₁'/(1 + w₀)]`, `w'Jw = 1`.
    Soc {
        eta: f64,
        w: Vec<f64>,
    },
}

/// Largest `α` with `u + α du` still in the second-order cone (`f64::INFINITY` if none).
fn soc_step(u: &[f64], du: &[f64]) -> f64 {
    let a = du[0] * du[0] - dot(&du[1..], &du[1..]);
    let b = 2.0 * (u[0] * du[0] - dot(&u[1..], &du[1..]));
    let c = (u[0] * u[0] - dot(&u[1..], &u[1..])).max(0.0);
    // The cone is {t ≥ ‖x‖}; along the line, f(α) = aα² + bα + c ≥ 0 together with u₀ + α du₀ ≥ 0.
    let mut alpha = f64::INFINITY;
    if du[0] < 0.0 {
        alpha = -u[0] / du[0];
    }
    let disc = b * b - 4.0 * a * c;
    if a.abs() <= 1e-300 {
        if b < 0.0 {
            alpha = alpha.min(-c / b);
        }
    } else if disc >= 0.0 {
        let sq = disc.sqrt();
        let t = -0.5 * (b + b.signum() * sq);
        for r in [t / a, if t != 0.0 { c / t } else { f64::INFINITY }] {
            if r > 0.0 {
                alpha = alpha.min(r);
            }
        }
    }
    alpha.max(0.0)
}

/// `u ∘ v` in the Jordan algebra of the cone.
fn soc_prod(u: &[f64], v: &[f64], out: &mut [f64]) {
    out[0] = dot(u, v);
    for k in 1..u.len() {
        out[k] = u[0] * v[k] + v[0] * u[k];
    }
}

/// `x` with `λ ∘ x = v`.
fn soc_div(lam: &[f64], v: &[f64], out: &mut [f64]) {
    let det = lam[0] * lam[0] - dot(&lam[1..], &lam[1..]);
    let x0 = (lam[0] * v[0] - dot(&lam[1..], &v[1..])) / det;
    out[0] = x0;
    for k in 1..lam.len() {
        out[k] = (v[k] - x0 * lam[k]) / lam[0];
    }
}

/// `out = W̄ v` (`inverse`: `W̄⁻¹ v`).
fn soc_wbar(w: &[f64], v: &[f64], inverse: bool, out: &mut [f64]) {
    let sgn = if inverse { -1.0 } else { 1.0 };
    let w1v1 = dot(&w[1..], &v[1..]);
    out[0] = w[0] * v[0] + sgn * w1v1;
    let c = sgn * v[0] + w1v1 / (1.0 + w[0]);
    for k in 1..w.len() {
        out[k] = v[k] + c * w[k];
    }
}

/// The vectors `u`, `v` with `W̄² = 2ww' − J = I + uu' − vv'`, where `‖v‖ < 1`, so that
/// the expanded KKT block `[−η²I ηu ηv; ηu' 1 0; ηv' 0 −1]` keeps its negative part definite.
fn soc_expansion(w: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let p = w.len();
    let rho = dot(&w[1..], &w[1..]).sqrt();
    let (mut u, mut v) = (vec![0.0; p], vec![0.0; p]);
    if rho > 0.0 {
        // In the plane of e and (0, w₁/ρ), 2ww' − 2ee' = [2ρ² 2w₀ρ; 2w₀ρ 2ρ²], whose
        // eigenvalues are 2ρ(ρ + w₀) and −2ρ/(w₀ + ρ) ∈ (−1, 0).
        let cu = (rho * (w[0] + rho)).sqrt();
        let cv = (rho / (w[0] + rho)).sqrt();
        u[0] = cu;
        v[0] = cv;
        for k in 1..p {
            u[k] = cu * w[k] / rho;
            v[k] = -cv * w[k] / rho;
        }
    }
    (u, v)
}

// ----- The solver -----------------------------------------------------------------------

struct Kkt {
    ldl: Ldl,
    /// Upper-triangle pattern with the values of the true (unregularized) matrix.
    pairs: Vec<(usize, usize)>,
    vals: Vec<f64>,
    slots: Vec<usize>,
    dim: usize,
    res: Vec<f64>,
    dsol: Vec<f64>,
}

impl Kkt {
    fn mul(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for (&(i, j), &v) in self.pairs.iter().zip(&self.vals) {
            out[i] += v * x[j];
            if i != j {
                out[j] += v * x[i];
            }
        }
    }

    /// Solve with iterative refinement against the unregularized matrix; returns the
    /// final residual relative to the right-hand side (∞ if the solve broke down).
    fn solve(&mut self, rhs: &[f64], sol: &mut [f64]) -> f64 {
        self.ldl.solve(rhs, sol);
        let norm = inf_norm(rhs).max(1e-300);
        let mut err = f64::INFINITY;
        for _ in 0..8 {
            let mut res = std::mem::take(&mut self.res);
            self.mul(sol, &mut res);
            for k in 0..self.dim {
                res[k] = rhs[k] - res[k];
            }
            let e = inf_norm(&res);
            if !(e < err) || e <= 1e-14 * norm {
                self.res = res;
                break;
            }
            err = e;
            let mut d = std::mem::take(&mut self.dsol);
            self.ldl.solve(&res, &mut d);
            for k in 0..self.dim {
                sol[k] += d[k];
            }
            self.res = res;
            self.dsol = d;
        }
        if sol.iter().all(|v| v.is_finite()) { err.min(inf_norm(&self.res)) / norm } else { f64::INFINITY }
    }
}

struct Ruiz {
    d: Vec<f64>,
    e: Vec<f64>,
    c: f64,
}

/// Ruiz equilibration of `[P A'; A 0]`, uniform within each second-order cone, and a
/// scaling of the objective.
fn equilibrate(data: &ConicData, p: &mut [(usize, usize, f64)], a: &mut [(usize, usize, f64)]) -> Ruiz {
    let (n, m) = (data.n, data.b.len());
    let mut d = vec![1.0; n];
    let mut e = vec![1.0; m];
    for _ in 0..10 {
        let mut cn = vec![0.0f64; n];
        let mut rn = vec![0.0f64; m];
        for &(i, j, v) in p.iter() {
            cn[i] = cn[i].max(v.abs());
            cn[j] = cn[j].max(v.abs());
        }
        for &(i, j, v) in a.iter() {
            cn[j] = cn[j].max(v.abs());
            rn[i] = rn[i].max(v.abs());
        }
        let f = |x: f64| if x > 0.0 { 1.0 / x.sqrt() } else { 1.0 };
        let dc: Vec<f64> = cn.iter().map(|&x| f(x)).collect();
        let mut er: Vec<f64> = rn.iter().map(|&x| f(x)).collect();
        let mut r0 = 0;
        for cone in &data.cones {
            if let Cone::Soc(dim) = *cone {
                let g = er[r0..r0 + dim].iter().fold(f64::INFINITY, |m, &x| m.min(x));
                er[r0..r0 + dim].fill(g);
            }
            r0 += cone.dim();
        }
        let mut changed = false;
        for j in 0..n {
            let nd = (d[j] * dc[j]).clamp(1e-4, 1e4);
            changed |= (nd / d[j] - 1.0).abs() > 1e-3;
            d[j] = nd;
        }
        for i in 0..m {
            let ne = (e[i] * er[i]).clamp(1e-4, 1e4);
            changed |= (ne / e[i] - 1.0).abs() > 1e-3;
            e[i] = ne;
        }
        for (k, x) in p.iter_mut().enumerate() {
            x.2 = data.p[k].2 * d[x.0] * d[x.1];
        }
        for (k, x) in a.iter_mut().enumerate() {
            x.2 = data.a[k].2 * e[x.0] * d[x.1];
        }
        if !changed {
            break;
        }
    }
    // the objective: bring the larger of P's mean column norm and |q| to about 1
    let mut cn = vec![0.0f64; n];
    for &(i, j, v) in p.iter() {
        cn[i] = cn[i].max(v.abs());
        cn[j] = cn[j].max(v.abs());
    }
    let mean_p = if n > 0 { cn.iter().sum::<f64>() / n as f64 } else { 0.0 };
    let qn = data.q.iter().zip(&d).fold(0.0f64, |m, (q, d)| m.max((q * d).abs()));
    let scale = mean_p.max(qn);
    let c = if scale > 0.0 { (1.0 / scale).clamp(1e-4, 1e4) } else { 1.0 };
    for x in p.iter_mut() {
        x.2 *= c;
    }
    Ruiz { d, e, c }
}

pub(crate) fn solve(data: &ConicData, limits: &Limits<'_>, verbose: bool) -> ConicResult {
    let start = Instant::now();
    let deadline = limits.time.and_then(|t| start.checked_add(t));
    let stop_limit = || {
        if limits.interrupt.is_some_and(Interrupt::is_triggered) {
            Some(Limit::Interrupted)
        } else if deadline.is_some_and(|d| Instant::now() >= d) {
            Some(Limit::Time)
        } else {
            None
        }
    };
    let (n, m) = (data.n, data.b.len());
    debug_assert_eq!(data.cones.iter().map(|c| c.dim()).sum::<usize>(), m);
    let fail = |status, iterations| ConicResult {
        status,
        x: vec![0.0; n],
        z: Vec::new(),
        pobj: f64::INFINITY,
        dobj: f64::NEG_INFINITY,
        iterations,
    };

    // ---- scaled data
    let mut sp = data.p.clone();
    let mut sa = data.a.clone();
    let ruiz = equilibrate(data, &mut sp, &mut sa);
    let q: Vec<f64> = (0..n).map(|j| ruiz.c * ruiz.d[j] * data.q[j]).collect();
    let b: Vec<f64> = (0..m).map(|i| ruiz.e[i] * data.b[i]).collect();
    let a = Csc::from_triplets(m, n, &sa);
    let a_orig = Csc::from_triplets(m, n, &data.a);

    // ---- KKT pattern: x (n, +), z (m, −), then (u, v) per second-order cone (+, −)
    let n_soc = data.cones.iter().filter(|c| matches!(c, Cone::Soc(_))).count();
    let dim = n + m + 2 * n_soc;
    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(sp.len() + sa.len() + dim + 2 * m);
    let mut sign = vec![1.0; dim];
    sign[n..n + m].fill(-1.0);
    for &(i, j, _) in &sp {
        pairs.push((i, j));
    }
    for &(i, j, _) in &sa {
        pairs.push((j, n + i));
    }
    let diag0 = pairs.len();
    for k in 0..dim {
        pairs.push((k, k));
    }
    let lift0 = pairs.len();
    {
        let (mut r0, mut k) = (0, 0);
        for cone in &data.cones {
            if let Cone::Soc(d) = *cone {
                let (iu, iv) = (n + m + 2 * k, n + m + 2 * k + 1);
                sign[iv] = -1.0;
                for r in r0..r0 + d {
                    pairs.push((n + r, iu));
                    pairs.push((n + r, iv));
                }
                k += 1;
            }
            r0 += cone.dim();
        }
    }
    let stop = || stop_limit().is_some();
    let Some((ldl, slots)) = Ldl::analyze(dim, &pairs, &sign, &stop) else {
        return fail(ConicStatus::Stopped(stop_limit().unwrap_or(Limit::Time)), 0);
    };
    let mut kkt = Kkt { ldl, vals: vec![0.0; pairs.len()], pairs, slots, dim, res: vec![0.0; dim], dsol: vec![0.0; dim] };
    for (k, &(_, _, v)) in sp.iter().enumerate() {
        kkt.vals[k] = v;
    }
    for (k, &(_, _, v)) in sa.iter().enumerate() {
        kkt.vals[sp.len() + k] = v;
    }

    // Load the scaling-dependent values and factor.
    let factor = |kkt: &mut Kkt, sc: &[Scaling], reg: f64| {
        for k in diag0..kkt.vals.len() {
            kkt.vals[k] = 0.0;
        }
        let (mut r0, mut lk, mut ls) = (0, 0, lift0);
        for (cone, s) in data.cones.iter().zip(sc) {
            match s {
                Scaling::Zero => {}
                Scaling::Nonneg(w) => {
                    for (r, wr) in w.iter().enumerate() {
                        kkt.vals[diag0 + n + r0 + r] = -wr * wr;
                    }
                }
                Scaling::Soc { eta, w } => {
                    let (u, v) = soc_expansion(w);
                    for r in 0..w.len() {
                        kkt.vals[diag0 + n + r0 + r] = -eta * eta;
                        kkt.vals[ls] = eta * u[r];
                        kkt.vals[ls + 1] = eta * v[r];
                        ls += 2;
                    }
                    kkt.vals[diag0 + n + m + 2 * lk] = 1.0;
                    kkt.vals[diag0 + n + m + 2 * lk + 1] = -1.0;
                    lk += 1;
                }
            }
            r0 += cone.dim();
        }
        kkt.ldl.clear_values();
        for k in 0..kkt.vals.len() {
            kkt.ldl.add_at(kkt.slots[k], kkt.vals[k]);
        }
        for k in 0..dim {
            kkt.ldl.add_diag(k, sign[k] * reg);
        }
        kkt.ldl.factorize(1e-13, 1e-8);
    };

    // ---- cone helpers over the whole vector
    let unit = |out: &mut [f64]| {
        let mut r0 = 0;
        for cone in &data.cones {
            match *cone {
                Cone::Zero(d) => out[r0..r0 + d].fill(0.0),
                Cone::Nonneg(d) => out[r0..r0 + d].fill(1.0),
                Cone::Soc(d) => {
                    out[r0..r0 + d].fill(0.0);
                    out[r0] = 1.0;
                }
            }
            r0 += cone.dim();
        }
    };
    let mut e_unit = vec![0.0; m];
    unit(&mut e_unit);
    let degree: usize = data
        .cones
        .iter()
        .map(|c| match *c {
            Cone::Zero(_) => 0,
            Cone::Nonneg(d) => d,
            Cone::Soc(_) => 1,
        })
        .sum();
    let scalings = |s: &[f64], z: &[f64], lam: &mut [f64]| -> Vec<Scaling> {
        let mut out = Vec::with_capacity(data.cones.len());
        let mut r0 = 0;
        for cone in &data.cones {
            let d = cone.dim();
            let (sk, zk) = (&s[r0..r0 + d], &z[r0..r0 + d]);
            match *cone {
                Cone::Zero(_) => {
                    lam[r0..r0 + d].fill(0.0);
                    out.push(Scaling::Zero);
                }
                Cone::Nonneg(_) => {
                    for k in 0..d {
                        lam[r0 + k] = (sk[k] * zk[k]).sqrt();
                    }
                    out.push(Scaling::Nonneg(sk.iter().zip(zk).map(|(s, z)| (s / z).sqrt()).collect()));
                }
                Cone::Soc(_) => {
                    // √(u₀² − ‖u₁‖²) as √((u₀ − ‖u₁‖)(u₀ + ‖u₁‖)), which does not cancel near the boundary
                    let jnorm = |u: &[f64]| {
                        let r = dot(&u[1..], &u[1..]).sqrt();
                        ((u[0] - r).max(0.0) * (u[0] + r)).max(f64::MIN_POSITIVE).sqrt()
                    };
                    let (ss, zs) = (jnorm(sk), jnorm(zk));
                    let gamma = ((1.0 + dot(sk, zk) / (ss * zs)) / 2.0).sqrt();
                    let mut w = vec![0.0; d];
                    w[0] = (sk[0] / ss + zk[0] / zs) / (2.0 * gamma);
                    for k in 1..d {
                        w[k] = (sk[k] / ss - zk[k] / zs) / (2.0 * gamma);
                    }
                    // renormalize w'Jw = 1 against rounding
                    let nw1 = dot(&w[1..], &w[1..]);
                    w[0] = (1.0 + nw1).sqrt();
                    let eta = (ss / zs).sqrt();
                    soc_wbar(&w, zk, false, &mut lam[r0..r0 + d]);
                    for l in &mut lam[r0..r0 + d] {
                        *l *= eta;
                    }
                    out.push(Scaling::Soc { eta, w });
                }
            }
            r0 += d;
        }
        out
    };
    // out = W v (inverse: W⁻¹ v)
    let apply_w = |sc: &[Scaling], v: &[f64], inverse: bool, out: &mut [f64]| {
        let mut r0 = 0;
        for (cone, s) in data.cones.iter().zip(sc) {
            let d = cone.dim();
            match s {
                Scaling::Zero => out[r0..r0 + d].fill(0.0),
                Scaling::Nonneg(w) => {
                    for k in 0..d {
                        out[r0 + k] = if inverse { v[r0 + k] / w[k] } else { v[r0 + k] * w[k] };
                    }
                }
                Scaling::Soc { eta, w } => {
                    soc_wbar(w, &v[r0..r0 + d], inverse, &mut out[r0..r0 + d]);
                    let f = if inverse { 1.0 / eta } else { *eta };
                    for o in &mut out[r0..r0 + d] {
                        *o *= f;
                    }
                }
            }
            r0 += d;
        }
    };
    let prod = |u: &[f64], v: &[f64], out: &mut [f64]| {
        let mut r0 = 0;
        for cone in &data.cones {
            let d = cone.dim();
            match cone {
                Cone::Zero(_) => out[r0..r0 + d].fill(0.0),
                Cone::Nonneg(_) => {
                    for k in r0..r0 + d {
                        out[k] = u[k] * v[k];
                    }
                }
                Cone::Soc(_) => soc_prod(&u[r0..r0 + d], &v[r0..r0 + d], &mut out[r0..r0 + d]),
            }
            r0 += d;
        }
    };
    let div = |lam: &[f64], v: &[f64], out: &mut [f64]| {
        let mut r0 = 0;
        for cone in &data.cones {
            let d = cone.dim();
            match cone {
                Cone::Zero(_) => out[r0..r0 + d].fill(0.0),
                Cone::Nonneg(_) => {
                    for k in r0..r0 + d {
                        out[k] = v[k] / lam[k];
                    }
                }
                Cone::Soc(_) => soc_div(&lam[r0..r0 + d], &v[r0..r0 + d], &mut out[r0..r0 + d]),
            }
            r0 += d;
        }
    };
    let max_step = |u: &[f64], du: &[f64]| -> f64 {
        let mut alpha = f64::INFINITY;
        let mut r0 = 0;
        for cone in &data.cones {
            let d = cone.dim();
            match cone {
                Cone::Zero(_) => {}
                Cone::Nonneg(_) => {
                    for k in r0..r0 + d {
                        if du[k] < 0.0 {
                            alpha = alpha.min(-u[k] / du[k]);
                        }
                    }
                }
                Cone::Soc(_) => alpha = alpha.min(soc_step(&u[r0..r0 + d], &du[r0..r0 + d])),
            }
            r0 += d;
        }
        alpha
    };
    // Move `v` into the interior of each cone (zero cones: set to 0 when `zero_cones`).
    let shift = |v: &mut [f64], zero_cones: bool| {
        let mut r0 = 0;
        for cone in &data.cones {
            let d = cone.dim();
            match cone {
                Cone::Zero(_) => {
                    if zero_cones {
                        v[r0..r0 + d].fill(0.0);
                    }
                }
                // at least 1 from the boundary: a point inside by a hair makes η overflow
                Cone::Nonneg(_) => {
                    let margin = v[r0..r0 + d].iter().fold(f64::INFINITY, |m, &x| m.min(x));
                    if margin < 1.0 {
                        for x in &mut v[r0..r0 + d] {
                            *x += 1.0 - margin;
                        }
                    }
                }
                Cone::Soc(_) => {
                    let margin = v[r0] - dot(&v[r0 + 1..r0 + d], &v[r0 + 1..r0 + d]).sqrt();
                    if margin < 1.0 {
                        v[r0] += 1.0 - margin;
                    }
                }
            }
            r0 += d;
        }
    };

    // ---- starting point: W = I
    let identity: Vec<Scaling> = data
        .cones
        .iter()
        .map(|c| match *c {
            Cone::Zero(_) => Scaling::Zero,
            Cone::Nonneg(d) => Scaling::Nonneg(vec![1.0; d]),
            Cone::Soc(d) => {
                let mut w = vec![0.0; d];
                w[0] = 1.0;
                Scaling::Soc { eta: 1.0, w }
            }
        })
        .collect();
    factor(&mut kkt, &identity, STATIC_REG);
    let mut rhs = vec![0.0; dim];
    let mut sol = vec![0.0; dim];
    rhs[n..n + m].copy_from_slice(&b);
    kkt.solve(&rhs, &mut sol);
    let mut x = sol[..n].to_vec();
    let mut s: Vec<f64> = sol[n..n + m].iter().map(|v| -v).collect();
    rhs.fill(0.0);
    for j in 0..n {
        rhs[j] = -q[j];
    }
    kkt.solve(&rhs, &mut sol);
    let mut z = sol[n..n + m].to_vec();
    if !x.iter().chain(&s).chain(&z).all(|v| v.is_finite()) {
        return fail(ConicStatus::Numerical, 0);
    }
    shift(&mut s, true);
    shift(&mut z, false);
    let (mut tau, mut kappa) = (1.0f64, 1.0f64);

    // ---- work vectors
    let mut px = vec![0.0; n];
    let mut atz = vec![0.0; n];
    let mut ax = vec![0.0; m];
    let (mut rx, mut rz) = (vec![0.0; n], vec![0.0; m]);
    let mut lam = vec![0.0; m];
    let mut x1 = vec![0.0; n];
    let mut z1 = vec![0.0; m];
    let (mut dx, mut dz, mut ds) = (vec![0.0; n], vec![0.0; m], vec![0.0; m]);
    let (mut dx_a, mut dz_a, mut ds_a) = (vec![0.0; n], vec![0.0; m], vec![0.0; m]);
    let mut ds_lam = vec![0.0; m];
    let mut xi = vec![0.0; m];
    let mut wxi = vec![0.0; m];
    let mut t1 = vec![0.0; m];
    // unscaled work vectors
    let (mut xu, mut zu, mut su) = (vec![0.0; n], vec![0.0; m], vec![0.0; m]);
    let (mut pxu, mut atzu, mut axu) = (vec![0.0; n], vec![0.0; n], vec![0.0; m]);
    let qn = inf_norm(&data.q);
    let bn = inf_norm(&data.b);

    let mut iter = 0u64;
    let mut stalled = false;
    let max_iter = limits.iterations.unwrap_or(MAX_ITER).min(MAX_ITER);
    loop {
        // ---- unscaled point and the stopping tests
        for j in 0..n {
            xu[j] = ruiz.d[j] * x[j];
        }
        for i in 0..m {
            zu[i] = ruiz.e[i] * z[i] / ruiz.c;
            su[i] = s[i] / ruiz.e[i];
        }
        mul_sym(&data.p, &xu, &mut pxu);
        a_orig.mul_t(&zu, &mut atzu);
        a_orig.mul(&xu, &mut axu);
        let xpx = dot(&xu, &pxu);
        let (qx, bz) = (dot(&data.q, &xu), dot(&data.b, &zu));
        let pres = (0..m).map(|i| (axu[i] + su[i] - data.b[i] * tau).abs()).fold(0.0, f64::max) / tau;
        let dres = (0..n).map(|j| (pxu[j] + atzu[j] + data.q[j] * tau).abs()).fold(0.0, f64::max) / tau;
        let pobj = (0.5 * xpx / tau + qx) / tau;
        let dobj = (-0.5 * xpx / tau - bz) / tau;
        let gap = (pobj - dobj).abs();
        if verbose {
            eprintln!(
                "conic {iter:3} pobj {pobj:+.8e} dobj {dobj:+.8e} pres {pres:.2e} dres {dres:.2e} gap {gap:.2e} tau {tau:.2e} kappa {kappa:.2e}"
            );
        }
        let p_scale = 1.0 + bn.max(inf_norm(&axu) / tau).max(inf_norm(&su) / tau);
        let d_scale = 1.0 + qn.max(inf_norm(&pxu) / tau).max(inf_norm(&atzu) / tau);
        let ray = (0..m).map(|i| (axu[i] + su[i]).abs()).fold(0.0, f64::max);
        // The verdict at accuracy `eps` (feasibility and gap) and `eps_inf` (certificates).
        let verdict = |eps: f64, eps_inf: f64| {
            if pres <= eps * p_scale && dres <= eps * d_scale && gap <= eps * 1f64.max(pobj.abs().min(dobj.abs())) {
                Some(ConicStatus::Optimal)
            } else if tau < kappa && bz < 0.0 && inf_norm(&atzu) <= eps_inf * -bz {
                Some(ConicStatus::PrimalInfeasible)
            } else if tau < kappa && qx < 0.0 && inf_norm(&pxu) <= eps_inf * -qx && ray <= eps_inf * -qx {
                Some(ConicStatus::DualInfeasible)
            } else {
                None
            }
        };
        let finish = |status: ConicStatus| match status {
            ConicStatus::Optimal => {
                let x_out: Vec<f64> = xu.iter().map(|v| v / tau).collect();
                let z_out: Vec<f64> = zu.iter().map(|v| v / tau).collect();
                ConicResult { status, x: x_out, z: z_out, pobj, dobj, iterations: iter }
            }
            _ => fail(status, iter),
        };
        if let Some(v) = verdict(EPS, EPS_INFEAS) {
            return finish(v);
        }
        if let Some(l) = stop_limit() {
            return fail(ConicStatus::Stopped(l), iter);
        }
        if iter >= max_iter || stalled {
            // Rounding can stop the method a little short of its tolerances: take what it
            // has if that holds to 1e-6, as a solution or as a certificate.
            if let Some(v) = verdict(EPS_REDUCED, EPS_REDUCED) {
                return finish(v);
            }
            let lim = if !stalled && limits.iterations.is_some_and(|l| l <= iter) {
                ConicStatus::Stopped(Limit::Iterations)
            } else {
                ConicStatus::Numerical
            };
            return fail(lim, iter);
        }
        iter += 1;

        // ---- residuals of the scaled embedding
        mul_sym(&sp, &x, &mut px);
        a.mul_t(&z, &mut atz);
        a.mul(&x, &mut ax);
        for j in 0..n {
            rx[j] = px[j] + atz[j] + q[j] * tau;
        }
        for i in 0..m {
            rz[i] = ax[i] + s[i] - b[i] * tau;
        }
        let xpx_s = dot(&x, &px);
        let rtau = dot(&q, &x) + dot(&b, &z) + xpx_s / tau + kappa;
        let mu = (dot(&s, &z) + tau * kappa) / (degree as f64 + 1.0);

        let sc = scalings(&s, &z, &mut lam);
        // constant direction: K [x1; z1] = [−q; b]
        rhs.fill(0.0);
        for j in 0..n {
            rhs[j] = -q[j];
        }
        rhs[n..n + m].copy_from_slice(&b);
        // With P = 0 only the static regularization holds the x block, and rows close to
        // dependent then cancel at 1/reg: when the factor is that far off, refactor with
        // more and leave the accuracy to refinement against the true matrix.
        // Keep the regularization whose solve came out best.
        let mut best = (f64::INFINITY, STATIC_REG);
        for reg in [STATIC_REG, 1e-6, 1e-4] {
            factor(&mut kkt, &sc, reg);
            let err = kkt.solve(&rhs, &mut sol);
            if err < best.0 {
                best = (err, reg);
            }
            if err <= 1e-6 {
                break;
            }
        }
        if best.0 > 1e-6 && best.1 != 1e-4 {
            factor(&mut kkt, &sc, best.1);
            kkt.solve(&rhs, &mut sol);
        }
        x1.copy_from_slice(&sol[..n]);
        z1.copy_from_slice(&sol[n..n + m]);
        // g = q + 2Px/τ
        let g: Vec<f64> = (0..n).map(|j| q[j] + 2.0 * px[j] / tau).collect();
        let den = dot(&g, &x1) + dot(&b, &z1) - xpx_s / (tau * tau) - kappa / tau;

        // One Newton direction for right-hand sides (−η rx, −η rz, −η rτ, ds_lam, dκ).
        let mut direction = |eta_r: f64,
                             ds_lam: &[f64],
                             dkappa: f64,
                             dx: &mut [f64],
                             dz: &mut [f64],
                             ds: &mut [f64],
                             kkt: &mut Kkt,
                             rhs: &mut [f64],
                             sol: &mut [f64]|
         -> (f64, f64) {
            div(&lam, ds_lam, &mut xi);
            apply_w(&sc, &xi, false, &mut wxi);
            rhs.fill(0.0);
            for j in 0..n {
                rhs[j] = -eta_r * rx[j];
            }
            for i in 0..m {
                rhs[n + i] = -eta_r * rz[i] - wxi[i];
            }
            kkt.solve(rhs, sol);
            let dtau = (-eta_r * rtau - dkappa / tau - dot(&g, &sol[..n]) - dot(&b, &sol[n..n + m])) / den;
            for j in 0..n {
                dx[j] = sol[j] + dtau * x1[j];
            }
            for i in 0..m {
                dz[i] = sol[n + i] + dtau * z1[i];
            }
            // Δs from the linear rows, −η rz − AΔx + bΔτ, rather than from the scaling,
            // Wξ − W²Δz: near the boundary of a second-order cone W² is so badly conditioned
            // that the second form loses the primal residual.
            a.mul(dx, &mut t1);
            let mut r0 = 0;
            for cone in &data.cones {
                for i in r0..r0 + cone.dim() {
                    ds[i] = if let Cone::Zero(_) = cone { 0.0 } else { -eta_r * rz[i] - t1[i] + b[i] * dtau };
                }
                r0 += cone.dim();
            }

            let dkap = (dkappa - kappa * dtau) / tau;
            (dtau, dkap)
        };

        // ---- predictor
        prod(&lam, &lam, &mut ds_lam);
        for v in &mut ds_lam {
            *v = -*v;
        }
        let (dtau_a, dkap_a) =
            direction(1.0, &ds_lam, -tau * kappa, &mut dx_a, &mut dz_a, &mut ds_a, &mut kkt, &mut rhs, &mut sol);
        let step = |ds: &[f64], dz: &[f64], dtau: f64, dkap: f64| {
            let mut alpha = max_step(&s, ds).min(max_step(&z, dz));
            if dtau < 0.0 {
                alpha = alpha.min(-tau / dtau);
            }
            if dkap < 0.0 {
                alpha = alpha.min(-kappa / dkap);
            }
            alpha
        };
        let alpha_a = step(&ds_a, &dz_a, dtau_a, dkap_a).min(1.0);
        let sigma = (1.0 - alpha_a).powi(3).clamp(0.0, 1.0);

        // ---- corrector: ds_lam = −λ∘λ − (W⁻¹Δs_a)∘(WΔz_a) + σμe
        let (mut c1, mut c2, mut corr) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
        apply_w(&sc, &ds_a, true, &mut c1);
        apply_w(&sc, &dz_a, false, &mut c2);
        prod(&c1, &c2, &mut corr);
        prod(&lam, &lam, &mut ds_lam);
        for i in 0..m {
            ds_lam[i] = -ds_lam[i] - corr[i] + sigma * mu * e_unit[i];
        }
        let dkappa = -tau * kappa - dtau_a * dkap_a + sigma * mu;
        let (dtau, dkap) = direction(1.0 - sigma, &ds_lam, dkappa, &mut dx, &mut dz, &mut ds, &mut kkt, &mut rhs, &mut sol);
        let alpha = (STEP_FRACTION * step(&ds, &dz, dtau, dkap)).min(1.0);
        if !(alpha.is_finite() && dx.iter().chain(&dz).chain(&ds).all(|v| v.is_finite()) && dtau.is_finite()) || alpha < 1e-10 {
            stalled = true;
            continue;
        }
        for j in 0..n {
            x[j] += alpha * dx[j];
        }
        for i in 0..m {
            z[i] += alpha * dz[i];
            s[i] += alpha * ds[i];
        }
        tau += alpha * dtau;
        kappa += alpha * dkap;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn soc_scaling(s: &[f64], z: &[f64]) -> (f64, Vec<f64>) {
        let ss = (s[0] * s[0] - dot(&s[1..], &s[1..])).sqrt();
        let zs = (z[0] * z[0] - dot(&z[1..], &z[1..])).sqrt();
        let gamma = ((1.0 + dot(s, z) / (ss * zs)) / 2.0).sqrt();
        let mut w = vec![0.0; s.len()];
        w[0] = (s[0] / ss + z[0] / zs) / (2.0 * gamma);
        for k in 1..s.len() {
            w[k] = (s[k] / ss - z[k] / zs) / (2.0 * gamma);
        }
        ((ss / zs).sqrt(), w)
    }

    #[test]
    fn nt_scaling_maps_z_and_s_to_the_same_point() {
        let s = [3.0, 1.0, -0.5, 2.0];
        let z = [2.0, -0.3, 0.7, 0.4];
        let (eta, w) = soc_scaling(&s, &z);
        let (mut wz, mut wis) = ([0.0; 4], [0.0; 4]);
        soc_wbar(&w, &z, false, &mut wz);
        soc_wbar(&w, &s, true, &mut wis);
        for k in 0..4 {
            assert!((eta * wz[k] - wis[k] / eta).abs() < 1e-12, "{k}: {} {}", eta * wz[k], wis[k] / eta);
        }
        // W̄² = I + uu' − vv' with ‖v‖ < 1
        let (u, v) = soc_expansion(&w);
        assert!(dot(&v, &v) < 1.0);
        for c in 0..4 {
            let mut e = [0.0; 4];
            e[c] = 1.0;
            let (mut t, mut t2) = ([0.0; 4], [0.0; 4]);
            soc_wbar(&w, &e, false, &mut t);
            soc_wbar(&w, &t, false, &mut t2);
            for r in 0..4 {
                let want = e[r] + u[r] * u[c] - v[r] * v[c];
                assert!((t2[r] - want).abs() < 1e-12, "({r},{c}): {} {}", t2[r], want);
            }
        }
    }

    #[test]
    fn soc_step_stops_at_the_boundary() {
        let u = [2.0, 1.0, 0.0];
        let du = [-1.0, 1.0, 0.0];
        let a = soc_step(&u, &du);
        // (2 − α)² = (1 + α)²  ⇒  α = 0.5
        assert!((a - 0.5).abs() < 1e-12, "{a}");
    }

    #[test]
    fn linear_program_and_ball() {
        // min −x − y  s.t.  x + y ≤ 1 written as rows, and x, y ≥ 0 as a nonneg cone.
        let d = ConicData {
            n: 2,
            p: vec![],
            q: vec![-1.0, -2.0],
            a: vec![(0, 0, 1.0), (0, 1, 1.0), (1, 0, -1.0), (2, 1, -1.0)],
            b: vec![1.0, 0.0, 0.0],
            cones: vec![Cone::Nonneg(3)],
        };
        let lim = Limits { time: None, iterations: None, interrupt: None };
        let r = solve(&d, &lim, false);
        assert_eq!(r.status, ConicStatus::Optimal);
        assert!((r.x[0]).abs() < 1e-6 && (r.x[1] - 1.0).abs() < 1e-6, "{:?}", r.x);

        // min c'x over the unit ball in 200 dimensions: ‖x‖ ≤ 1 as (1, x) ∈ Q.
        let n = 200;
        let c: Vec<f64> = (0..n).map(|j| ((7 * j + 3) % 11) as f64 - 5.0).collect();
        let mut a = vec![];
        for j in 0..n {
            a.push((1 + j, j, -1.0));
        }
        let mut b = vec![0.0; n + 1];
        b[0] = 1.0;
        let d = ConicData { n, p: vec![], q: c.clone(), a, b, cones: vec![Cone::Soc(n + 1)] };
        let r = solve(&d, &lim, false);
        assert_eq!(r.status, ConicStatus::Optimal);
        let want = -dot(&c, &c).sqrt();
        assert!((dot(&c, &r.x) - want).abs() < 1e-6 * want.abs(), "{} vs {want} in {} iterations", dot(&c, &r.x), r.iterations);
        assert!(r.iterations < 40, "{}", r.iterations);
    }

    #[test]
    fn certificates() {
        let lim = Limits { time: None, iterations: None, interrupt: None };
        // x ≥ 1 and x ≤ 0
        let d = ConicData {
            n: 1,
            p: vec![],
            q: vec![1.0],
            a: vec![(0, 0, -1.0), (1, 0, 1.0)],
            b: vec![-1.0, 0.0],
            cones: vec![Cone::Nonneg(2)],
        };
        assert_eq!(solve(&d, &lim, false).status, ConicStatus::PrimalInfeasible);
        // min −x with x ≥ 0 only
        let d = ConicData { n: 1, p: vec![], q: vec![-1.0], a: vec![(0, 0, -1.0)], b: vec![0.0], cones: vec![Cone::Nonneg(1)] };
        assert_eq!(solve(&d, &lim, false).status, ConicStatus::DualInfeasible);
    }
}
