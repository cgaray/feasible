//! Crossover from an interior solution to a basis.
//!
//! Following Andersen & Ye ("Combining interior-point and pivoting
//! algorithms for linear programming", Management Sci. 42, 1996), the
//! interior solution is first made exactly complementary for a slightly
//! perturbed problem: each variable is classified as *fixed* at a bound
//! (its distance to the bound is smaller than its reduced cost) or *free*
//! (its reduced cost is set to zero), and fixed variables are moved onto
//! their bounds. Megiddo's procedure ("On finding primal- and dual-optimal
//! bases", ORSA J. Comput. 3, 1991; Bixby & Saltzman, "Recovering an optimal
//! LP basis from an interior point solution", Oper. Res. Lett. 15, 1994) is
//! then exact for the perturbed problem:
//!
//! 1. A triangular crash basis is built from the free variables, preferring
//!    those far from their bounds (Bixby, "Implementing the simplex method:
//!    the initial basis", ORSA J. Comput. 4, 1992); slacks complete it.
//! 2. Primal push: every non-basic variable strictly between its bounds is
//!    moved to a bound while the basic variables absorb the change; a basic
//!    variable reaching a bound first is exchanged with it. Fixed variables
//!    never leave their bounds.
//! 3. Dual push: every basic variable with a non-zero reduced cost (a fixed
//!    variable, hence at a bound) has its reduced cost driven to zero along
//!    the corresponding row of the basis inverse; a non-basic reduced cost
//!    reaching zero first enters the basis instead.
//!
//! The resulting basis is optimal for the perturbed problem; the simplex
//! method removes the (small) remaining infeasibilities of the original one.

use std::time::Instant;

use crate::lpdata::LpData;
use crate::lu::{LuFactor, SparseVec};
use crate::simplex::LpParams;
use crate::solution::BasisStatus as St;

const NONE: usize = usize::MAX;
/// Pivot tolerance of the push ratio tests.
const PIV_TOL: f64 = 1e-7;
/// Relative pivot tolerance of the push ratio tests.
const PIV_REL: f64 = 1e-5;
/// Reduced costs at most this large are treated as zero.
const DFIX: f64 = 1e-9;

/// Pivot tolerance for a ratio test over the given candidate values: the
/// absolute floor or a small fraction of the largest magnitude.
fn piv_tol(vals: impl Iterator<Item = f64>) -> f64 {
    let amax = vals.fold(0.0f64, |a, v| a.max(v.abs()));
    PIV_TOL.max(PIV_REL * amax)
}

struct Cross<'a> {
    data: &'a LpData,
    m: usize,
    nt: usize,
    lb: &'a [f64],
    ub: &'a [f64],
    x: Vec<f64>,
    d: Vec<f64>,
    stat: Vec<St>,
    head: Vec<usize>,
    pos_of: Vec<usize>,
    lu: LuFactor,
    v: SparseVec,
    pivots: usize,
    refactors: usize,
    /// `+1` / `-1`: fixed at the lower / upper bound; `0`: free.
    fixed: Vec<i8>,
}

/// Build a starting basis (internal variable order) from a primal–dual
/// interior solution `x`, `d` (reduced costs) of the internal LP.
pub(crate) fn crossover(
    data: &LpData,
    lb: &[f64],
    ub: &[f64],
    x: &[f64],
    d: &[f64],
    params: &LpParams,
    verbose: bool,
) -> Vec<St> {
    let m = data.m;
    let nt = m + data.n;
    let mut c = Cross {
        data,
        m,
        nt,
        lb,
        ub,
        x: x.to_vec(),
        d: d.to_vec(),
        stat: vec![St::AtLower; nt],
        head: Vec::with_capacity(m),
        pos_of: vec![NONE; nt],
        lu: LuFactor::new(),
        v: SparseVec::new(m),
        pivots: 0,
        refactors: 0,
        fixed: vec![0; nt],
    };
    c.classify();
    c.initial_basis();
    let nsuper = c.primal_push(params);
    let ndual = if Cross::should_stop(params) { 0 } else { c.dual_push(params) };
    if verbose {
        eprintln!(
            "crossover: {nsuper} primal pushes, {ndual} dual pushes, {} pivots, {} refactorizations",
            c.pivots, c.refactors
        );
        c.report();
    }
    let it = if Cross::should_stop(params) { 0 } else { c.primal_cleanup(params, verbose) };
    if verbose {
        eprintln!("crossover: {it} primal simplex iterations");
        c.report();
    }
    c.stat
}

impl<'a> Cross<'a> {
    #[inline]
    fn should_stop(params: &LpParams) -> bool {
        params.deadline.is_some_and(|d| Instant::now() >= d) || params.interrupted()
    }

    #[inline]
    fn for_col(&self, k: usize, mut f: impl FnMut(usize, f64)) {
        if k < self.m {
            f(k, 1.0);
        } else {
            let j = k - self.m;
            let d = self.data;
            for p in d.col_start[j]..d.col_start[j + 1] {
                f(d.row_idx[p], -d.vals[p]);
            }
        }
    }

    #[inline]
    fn ptol(&self, bound: f64) -> f64 {
        1e-9 * (1.0 + bound.abs())
    }

    /// Distance to the nearest bound (`INFINITY` for free variables).
    fn dist(&self, k: usize) -> f64 {
        let (l, u) = (self.lb[k], self.ub[k]);
        let dl = if l.is_finite() { (self.x[k] - l).max(0.0) } else { f64::INFINITY };
        let du = if u.is_finite() { (u - self.x[k]).max(0.0) } else { f64::INFINITY };
        dl.min(du)
    }

    /// Non-basic status for variable `k` at the bound selected by `upper`.
    fn bound_status(&self, k: usize, upper: bool) -> St {
        let (l, u) = (self.lb[k], self.ub[k]);
        match (l.is_finite(), u.is_finite()) {
            (false, false) => St::Free,
            (true, false) => St::AtLower,
            (false, true) => St::AtUpper,
            (true, true) if l == u => St::Fixed,
            (true, true) => {
                if upper {
                    St::AtUpper
                } else {
                    St::AtLower
                }
            }
        }
    }

    fn status_value(&self, k: usize, s: St) -> f64 {
        match s {
            St::AtLower | St::Fixed => self.lb[k],
            St::AtUpper => self.ub[k],
            St::Free => 0.0,
            St::Basic => self.x[k],
        }
    }

    /// Make the solution complementary: snap fixed variables to their
    /// bounds and zero the reduced costs of the others.
    fn classify(&mut self) {
        for k in 0..self.nt {
            let (l, u, x, d) = (self.lb[k], self.ub[k], self.x[k], self.d[k]);
            if l == u || (d > DFIX && l.is_finite() && x - l <= d) {
                self.fixed[k] = 1;
                self.x[k] = l;
            } else if d < -DFIX && u.is_finite() && u - x <= -d {
                self.fixed[k] = -1;
                self.x[k] = u;
            } else {
                self.fixed[k] = 0;
                self.d[k] = 0.0;
                // clip tiny bound violations
                self.x[k] = self.x[k].clamp(l, u);
            }
        }
    }

    /// Factorize the basis `head`, replacing dependent columns by slacks.
    fn factor(&mut self) {
        self.refactors += 1;
        let m = self.m;
        let mut cs = Vec::with_capacity(m + 1);
        let mut ri = Vec::new();
        let mut vals = Vec::new();
        cs.push(0);
        for p in 0..m {
            let k = self.head[p];
            self.for_col(k, |i, a| {
                ri.push(i);
                vals.push(a);
            });
            cs.push(ri.len());
        }
        if let Err(s) = self.lu.factorize(m, &cs, &ri, &vals) {
            for (&p, &r) in s.bad_positions.iter().zip(&s.free_rows) {
                let k = self.head[p];
                let up = self.ub[k].is_finite() && (self.ub[k] - self.x[k]) < (self.x[k] - self.lb[k]);
                self.stat[k] = self.bound_status(k, up);
                // x[k] is kept; the primal push moves it to the bound if needed
                self.pos_of[k] = NONE;
                self.head[p] = r;
                self.stat[r] = St::Basic;
                self.pos_of[r] = p;
            }
        }
    }

    fn initial_basis(&mut self) {
        let (m, nt) = (self.m, self.nt);
        // free variables away from their bounds, by decreasing distance
        // relative to the (original) reduced cost
        let mut cand: Vec<(f64, usize)> =
            (0..nt).filter(|&k| self.fixed[k] == 0 && self.dist(k) > self.ptol(self.x[k])).map(|k| (self.dist(k), k)).collect();
        cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
        // Triangular crash: accept a column if it has a large entry in a row
        // that no accepted column touches; this keeps the basis triangular.
        let mut covered = vec![false; m];
        let mut pivot_row = vec![false; m];
        let mut basic = vec![false; nt];
        let mut col: Vec<(usize, f64)> = Vec::new();
        for &(_, k) in &cand {
            col.clear();
            self.for_col(k, |i, a| col.push((i, a)));
            let gamma = col.iter().fold(0.0f64, |a, &(_, v)| a.max(v.abs()));
            if gamma == 0.0 {
                continue;
            }
            let mut piv = None;
            let mut best = 0.0;
            for &(i, a) in &col {
                if !covered[i] && a.abs() >= 0.5 * gamma && a.abs() > best {
                    best = a.abs();
                    piv = Some(i);
                }
            }
            if let Some(i) = piv {
                pivot_row[i] = true;
                basic[k] = true;
                for &(i, _) in &col {
                    covered[i] = true;
                }
            }
        }
        for i in 0..m {
            if !pivot_row[i] {
                basic[i] = true;
            }
        }
        self.head.clear();
        for k in 0..nt {
            if basic[k] {
                self.stat[k] = St::Basic;
                self.pos_of[k] = self.head.len();
                self.head.push(k);
            } else {
                let up = match self.fixed[k] {
                    1 => false,
                    -1 => true,
                    _ => self.ub[k].is_finite() && (!self.lb[k].is_finite() || self.ub[k] - self.x[k] < self.x[k] - self.lb[k]),
                };
                self.stat[k] = self.bound_status(k, up);
            }
        }
        debug_assert_eq!(self.head.len(), m);
        self.factor();
    }

    /// Exchange: `q` enters at basis position `p` (after `ftran_for_update`
    /// of its column), the leaving variable gets status `leave_stat`.
    fn exchange(&mut self, p: usize, q: usize, leave_stat: St) {
        let k = self.head[p];
        self.stat[k] = leave_stat;
        self.pos_of[k] = NONE;
        self.head[p] = q;
        self.pos_of[q] = p;
        self.stat[q] = St::Basic;
        self.pivots += 1;
        if self.lu.update(p).is_err() || self.lu.needs_refactor() {
            self.factor();
        }
    }

    /// Step limit for basic variable `k` changing at `rate`, and whether it
    /// blocks at its upper bound. Fixed variables block immediately.
    fn plim(&self, k: usize, rate: f64, harris: bool) -> Option<(f64, bool)> {
        let (l, u, x) = (self.lb[k], self.ub[k], self.x[k]);
        match self.fixed[k] {
            1 => return Some((0.0, false)),
            -1 => return Some((0.0, true)),
            _ => {}
        }
        if rate < 0.0 && l.is_finite() {
            let slack = (x - l).max(0.0) + if harris { self.ptol(l) } else { 0.0 };
            Some((slack / -rate, false))
        } else if rate > 0.0 && u.is_finite() {
            let slack = (u - x).max(0.0) + if harris { self.ptol(u) } else { 0.0 };
            Some((slack / rate, true))
        } else {
            None
        }
    }

    /// Move non-basic variables strictly between their bounds to a bound.
    fn primal_push(&mut self, params: &LpParams) -> usize {
        let nt = self.nt;
        let mut sup: Vec<(f64, usize)> = Vec::new();
        for k in 0..nt {
            if self.stat[k] == St::Basic {
                continue;
            }
            let st = self.stat[k];
            let target = self.status_value(k, st);
            let tol = if st == St::Free { 1e-9 } else { self.ptol(target) };
            if (self.x[k] - target).abs() <= tol {
                self.x[k] = target;
            } else {
                sup.push((self.dist(k), k));
            }
        }
        sup.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut col = SparseVec::new(self.m);
        for &(_, j) in &sup {
            if Self::should_stop(params) {
                break;
            }
            if self.stat[j] == St::Basic {
                continue;
            }
            // target: the nearest bound (fixed variables are already on theirs)
            let (l, u) = (self.lb[j], self.ub[j]);
            let up = match (l.is_finite(), u.is_finite()) {
                (true, true) => u - self.x[j] < self.x[j] - l,
                (false, true) => true,
                _ => false,
            };
            let st = self.bound_status(j, up);
            let target = self.status_value(j, st);
            let delta = target - self.x[j];
            if delta == 0.0 {
                self.stat[j] = st;
                continue;
            }
            let dir = delta.signum();
            let full = delta.abs();
            col.clear();
            self.for_col(j, |i, a| col.add(i, a));
            self.lu.ftran_for_update(&mut col);
            // Harris ratio test: x_B(t) = x_B - t dir alpha
            let ptol = piv_tol(col.idx.iter().map(|&p| col.val[p]));
            let mut tmax = f64::INFINITY;
            for &p in &col.idx {
                let a = col.val[p];
                if a.abs() <= ptol {
                    continue;
                }
                let Some((lim, _)) = self.plim(self.head[p], -dir * a, true) else { continue };
                tmax = tmax.min(lim);
            }
            let mut leave: Option<(usize, f64, bool)> = None;
            if tmax < full {
                let mut best = 0.0;
                for &p in &col.idx {
                    let a = col.val[p];
                    if a.abs() <= ptol {
                        continue;
                    }
                    let Some((lim, up)) = self.plim(self.head[p], -dir * a, false) else { continue };
                    if lim <= tmax && a.abs() > best {
                        best = a.abs();
                        leave = Some((p, lim, up));
                    }
                }
            }
            let t = leave.map_or(full, |(_, lim, _)| lim.min(full));
            self.x[j] += dir * t;
            for &p in &col.idx {
                let k = self.head[p];
                self.x[k] -= dir * t * col.val[p];
            }
            match leave {
                Some((p, _, up)) => {
                    let k = self.head[p];
                    let ls = self.bound_status(k, up);
                    self.x[k] = self.status_value(k, ls);
                    self.exchange(p, j, ls);
                }
                None => {
                    self.x[j] = target;
                    self.stat[j] = st;
                }
            }
        }
        sup.len()
    }

    /// Drive the reduced costs of basic variables to zero.
    fn dual_push(&mut self, params: &LpParams) -> usize {
        let (m, nt) = (self.m, self.nt);
        let data = self.data;
        let mut list: Vec<(f64, usize)> =
            self.head.iter().filter(|&&k| self.d[k] != 0.0).map(|&k| (-self.d[k].abs(), k)).collect();
        list.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut alpha = vec![0.0; nt];
        let mut touched: Vec<usize> = Vec::new();
        let mut in_t = vec![false; nt];
        let mut col = SparseVec::new(m);
        let mut count = 0;
        for &(_, k) in &list {
            if Self::should_stop(params) {
                break;
            }
            if self.stat[k] != St::Basic || self.d[k] == 0.0 {
                continue;
            }
            count += 1;
            let p = self.pos_of[k];
            self.v.clear();
            self.v.add(p, 1.0);
            self.lu.btran(&mut self.v);
            // alpha_j = rho^T column_j for all variables
            for &t in &touched {
                alpha[t] = 0.0;
                in_t[t] = false;
            }
            touched.clear();
            for &i in &self.v.idx {
                let r = self.v.val[i];
                if r == 0.0 {
                    continue;
                }
                if !in_t[i] {
                    in_t[i] = true;
                    touched.push(i);
                }
                alpha[i] += r;
                for q in data.row_start[i]..data.row_start[i + 1] {
                    let j = m + data.col_idx[q];
                    if !in_t[j] {
                        in_t[j] = true;
                        touched.push(j);
                    }
                    alpha[j] -= r * data.row_vals[q];
                }
            }
            let s = self.d[k].signum();
            let full = self.d[k].abs();
            // Harris ratio test on d_j(t) = d_j - t s alpha_j
            let dlim = |st: St, dj: f64, g: f64, harris: bool| -> Option<f64> {
                let tol = if harris { DFIX } else { 0.0 };
                match st {
                    St::AtLower if g > 0.0 => Some((dj.max(0.0) + tol) / g),
                    St::AtUpper if g < 0.0 => Some(((-dj).max(0.0) + tol) / -g),
                    St::Free => Some(0.0),
                    _ => None,
                }
            };
            let ptol = piv_tol(touched.iter().filter(|&&j| self.stat[j] != St::Basic).map(|&j| alpha[j]));
            let mut tmax = f64::INFINITY;
            for &j in &touched {
                let a = alpha[j];
                if self.stat[j] == St::Basic || a.abs() <= ptol {
                    continue;
                }
                if let Some(lim) = dlim(self.stat[j], self.d[j], s * a, true) {
                    tmax = tmax.min(lim);
                }
            }
            let mut enter: Option<(usize, f64)> = None;
            if tmax < full {
                let mut best = 0.0;
                for &j in &touched {
                    let a = alpha[j];
                    if self.stat[j] == St::Basic || a.abs() <= ptol {
                        continue;
                    }
                    if let Some(lim) = dlim(self.stat[j], self.d[j], s * a, false)
                        && lim <= tmax
                        && a.abs() > best
                    {
                        best = a.abs();
                        enter = Some((j, lim));
                    }
                }
            }
            if let Some((q, _)) = enter {
                col.clear();
                self.for_col(q, |i, a| col.add(i, a));
                self.lu.ftran_for_update(&mut col);
                if col.val[p].abs() <= PIV_TOL {
                    // inconsistent pivot: zero the reduced cost instead
                    enter = None;
                }
            }
            let t = enter.map_or(full, |(_, lim)| lim.min(full));
            for &j in &touched {
                if self.stat[j] != St::Basic {
                    self.d[j] -= t * s * alpha[j];
                }
            }
            self.d[k] -= t * s;
            match enter {
                Some((q, _)) => {
                    self.d[q] = 0.0;
                    // k is fixed, hence at the bound matching its reduced cost
                    let up = match self.fixed[k] {
                        -1 => true,
                        1 => false,
                        _ => self.d[k] < 0.0,
                    };
                    let ls = self.bound_status(k, up);
                    self.x[k] = self.status_value(k, ls);
                    self.exchange(p, q, ls);
                }
                None => self.d[k] = 0.0,
            }
        }
        count
    }

    /// Primal simplex on the true costs from the pushed basis, with the
    /// bounds of slightly infeasible basic variables relaxed, until the basis
    /// is dual feasible to the simplex engine's tolerances. Returns the
    /// number of iterations.
    fn primal_cleanup(&mut self, params: &LpParams, verbose: bool) -> usize {
        let (m, nt) = (self.m, self.nt);
        let data = self.data;
        // per-variable dual tolerances as in the simplex engine, tightened
        let mut dtol = vec![0.0; nt];
        for i in 0..m {
            dtol[i] = 0.5 * params.tol_dj * (1.0 / data.row_scale[i]).min(1.0);
        }
        for j in 0..data.n {
            dtol[m + j] = 0.5 * params.tol_dj * data.col_scale[j].min(1.0);
        }
        self.factor();
        // exact primal values with non-basics at their bounds
        for k in 0..nt {
            if self.stat[k] != St::Basic {
                self.x[k] = self.status_value(k, self.stat[k]);
            }
        }
        let mut rhs = vec![0.0; m];
        for k in 0..nt {
            if self.stat[k] != St::Basic {
                let v = self.x[k];
                if v != 0.0 {
                    self.for_col(k, |i, a| rhs[i] -= a * v);
                }
            }
        }
        self.v.set_dense(&rhs);
        self.lu.ftran(&mut self.v);
        for p in 0..m {
            self.x[self.head[p]] = self.v.val[p];
        }
        // working bounds: relaxed to the current values
        let mut wl = self.lb.to_vec();
        let mut wu = self.ub.to_vec();
        for &k in &self.head {
            wl[k] = wl[k].min(self.x[k]);
            wu[k] = wu[k].max(self.x[k]);
        }
        let max_iter = 2 * m + 1000;
        let mut col = SparseVec::new(m);
        let mut cb = vec![0.0; m];
        let mut dvec = vec![0.0; nt];
        let mut it = 0;
        let mut flips = 0;
        let mut taboo = vec![false; nt];
        let mut need_duals = true;
        while it < max_iter {
            if Self::should_stop(params) {
                break;
            }
            // duals and pricing (recompute only when the basis changed)
            if need_duals {
                for p in 0..m {
                    cb[p] = data.c[self.head[p]];
                }
                self.v.set_dense(&cb);
                self.lu.btran(&mut self.v);
                let pi = &self.v.val;
                for k in 0..nt {
                    let st = self.stat[k];
                    if st == St::Basic || st == St::Fixed {
                        continue;
                    }
                    let mut dk = data.c[k];
                    if k < m {
                        dk -= pi[k];
                    } else {
                        let j = k - m;
                        for t in data.col_start[j]..data.col_start[j + 1] {
                            dk += pi[data.row_idx[t]] * data.vals[t];
                        }
                    }
                    dvec[k] = dk;
                }
                need_duals = false;
            }
            let mut best = 0.0;
            let mut q = NONE;
            for k in 0..nt {
                let st = self.stat[k];
                if st == St::Basic || st == St::Fixed || taboo[k] {
                    continue;
                }
                let dk = dvec[k];
                let viol = match st {
                    St::AtLower => -dk,
                    St::AtUpper => dk,
                    St::Free => dk.abs(),
                    _ => 0.0,
                };
                if viol > dtol[k] && viol / dtol[k] > best {
                    best = viol / dtol[k];
                    q = k;
                }
            }
            if q == NONE {
                break;
            }
            let dq = dvec[q];
            let dir = match self.stat[q] {
                St::AtLower => 1.0,
                St::AtUpper => -1.0,
                _ => -dq.signum(),
            };
            col.clear();
            self.for_col(q, |i, a| col.add(i, a));
            self.lu.ftran_for_update(&mut col);
            // Harris ratio test on the working bounds
            let lim = |x: f64, l: f64, u: f64, rate: f64, tol: f64| -> Option<(f64, bool)> {
                if rate < 0.0 && l.is_finite() {
                    Some((((x - l).max(0.0) + tol) / -rate, false))
                } else if rate > 0.0 && u.is_finite() {
                    Some((((u - x).max(0.0) + tol) / rate, true))
                } else {
                    None
                }
            };
            let ptol = piv_tol(col.idx.iter().map(|&p| col.val[p]));
            let mut tmax = f64::INFINITY;
            for &p in &col.idx {
                let a = col.val[p];
                if a.abs() <= ptol {
                    continue;
                }
                let k = self.head[p];
                if let Some((t, _)) = lim(self.x[k], wl[k], wu[k], -dir * a, params.tol_bnd * 0.5) {
                    tmax = tmax.min(t);
                }
            }
            let range = self.ub[q] - self.lb[q];
            let mut leave: Option<(usize, f64, bool)> = None;
            let mut bestp = 0.0;
            for &p in &col.idx {
                let a = col.val[p];
                if a.abs() <= ptol {
                    continue;
                }
                let k = self.head[p];
                if let Some((t, up)) = lim(self.x[k], wl[k], wu[k], -dir * a, 0.0)
                    && t <= tmax
                    && a.abs() > bestp
                {
                    bestp = a.abs();
                    leave = Some((p, t, up));
                }
            }
            it += 1;
            let step = match leave {
                Some((_, t, _)) if t < range => t,
                _ if range.is_finite() => range,
                _ => {
                    // unbounded direction (possible only through relaxed or
                    // inaccurate data): exclude q and leave it to the simplex
                    taboo[q] = true;
                    continue;
                }
            };
            self.x[q] += dir * step;
            for &p in &col.idx {
                let k = self.head[p];
                self.x[k] -= dir * step * col.val[p];
            }
            match leave {
                Some((p, t, up)) if t < range => {
                    let k = self.head[p];
                    let ls = self.bound_status(k, up);
                    self.x[k] = self.status_value(k, ls);
                    wl[k] = self.lb[k];
                    wu[k] = self.ub[k];
                    self.exchange(p, q, ls);
                    wl[q] = wl[q].min(self.x[q]);
                    wu[q] = wu[q].max(self.x[q]);
                    need_duals = true;
                }
                _ => {
                    // bound flip
                    flips += 1;
                    self.stat[q] = if dir > 0.0 { St::AtUpper } else { St::AtLower };
                    self.x[q] = self.status_value(q, self.stat[q]);
                }
            }
        }
        if verbose && flips > 0 {
            eprintln!("crossover clean-up: {flips} bound flips");
        }
        it
    }

    /// Print the primal and dual infeasibilities of the final basis.
    fn report(&mut self) {
        let (m, nt) = (self.m, self.nt);
        self.factor();
        let mut x = self.x.clone();
        let mut rhs = vec![0.0; m];
        for k in 0..nt {
            if self.stat[k] != St::Basic {
                x[k] = self.status_value(k, self.stat[k]);
                let v = x[k];
                self.for_col(k, |i, a| rhs[i] -= a * v);
            }
        }
        self.v.set_dense(&rhs);
        self.lu.ftran(&mut self.v);
        let (mut np, mut sp) = (0, 0.0f64);
        for p in 0..m {
            let k = self.head[p];
            let v = self.v.val[p];
            let viol = (self.lb[k] - v).max(v - self.ub[k]);
            if viol > 1e-7 * (1.0 + v.abs()) {
                np += 1;
                sp = sp.max(viol);
            }
        }
        let cb: Vec<f64> = (0..m).map(|p| self.data.c[self.head[p]]).collect();
        self.v.set_dense(&cb);
        self.lu.btran(&mut self.v);
        let pi = self.v.val.clone();
        let (mut nd, mut sd) = (0, 0.0f64);
        for k in 0..nt {
            if self.stat[k] == St::Basic {
                continue;
            }
            let mut dk = self.data.c[k];
            self.for_col(k, |i, a| dk -= pi[i] * a);
            let bad = match self.stat[k] {
                St::AtLower => -dk,
                St::AtUpper => dk,
                St::Free => dk.abs(),
                _ => 0.0,
            };
            if bad > 1e-7 {
                nd += 1;
                sd = sd.max(bad);
            }
        }
        eprintln!("crossover basis: {np} primal infeasible (max {sp:.2e}), {nd} dual infeasible (max {sd:.2e})");
    }
}
