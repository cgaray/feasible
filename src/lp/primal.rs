//! Bounded-variable revised simplex method (primal and dual).
//!
//! Internally the problem is written as
//!
//! ```text
//!     minimize    c^T x
//!     subject to  [I  -A] x = 0,     lb <= x <= ub
//! ```
//!
//! where `x = (x_R, x_S)` holds the `m` auxiliary (row) variables followed by
//! the `n` structural (column) variables. The initial basis consists of the
//! auxiliary variables, so it is always available and non-singular.

use crate::time::Instant;

use super::basis::{BasisInverse, Singular};
use super::data::LpData;
use super::engine::farkas_proves_infeasible;
use super::params::{LpParams, LpResult, LpStatus, nonbasic_status};
use crate::solution::{BasisStatus as VarStatus, Error, Method};

/// The most rows this module is used for. Its basis inverse is a dense `m x m` matrix,
/// rebuilt in `O(m^3)` and updated in `O(m^2)` every iteration: on 762 rows an iteration
/// costs a hundred times what one of the sparse engine does. It is the second attempt of
/// [`Method::Primal`], after the engine has failed, and beyond this size not that either.
pub(super) const DENSE_MAX_ROWS: usize = 1000;

pub(super) fn solve_primal(
    data: &LpData,
    params: &LpParams,
    col_bounds: Option<(&[f64], &[f64])>,
    basis: Option<&[VarStatus]>,
    cutoff: f64,
) -> Result<PrimalEnd, Error> {
    let mut lp = Lp::new(data, col_bounds, basis, params);
    let status = match lp.run(cutoff) {
        Ok(s) => s,
        Err(Stop::IterationLimit) => LpStatus::IterationLimit,
        Err(Stop::TimeLimit) => LpStatus::TimeLimit,
        Err(Stop::Numerical(msg)) => return Err(Error::Numerical(msg.to_string())),
        Err(Stop::Unproven) => return Ok(PrimalEnd::Unproven { iterations: lp.iterations }),
    };
    Ok(PrimalEnd::Solved(lp.into_result(status)))
}

/// How the primal simplex ended.
pub(super) enum PrimalEnd {
    Solved(LpResult),
    /// Phase 1 found no feasible point, but its multipliers do not prove that there is
    /// none: the remaining violations may be rounding noise. Not a verdict.
    Unproven {
        iterations: u64,
    },
}

enum Stop {
    IterationLimit,
    TimeLimit,
    Numerical(&'static str),
    Unproven,
}

/// Internal outcome of one simplex phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Optimal,
    NoFeasible,
    Unbounded,
    Cutoff,
    /// Dual simplex cannot proceed because the basis is not dual feasible.
    NotDualFeasible,
}

struct Lp<'a> {
    data: &'a LpData,
    params: &'a LpParams,
    m: usize,
    n: usize,
    lb: Vec<f64>,
    ub: Vec<f64>,
    /// Objective in minimization sense.
    c: Vec<f64>,
    stat: Vec<VarStatus>,
    /// Basic variable at each basis position.
    head: Vec<usize>,
    binv: BasisInverse,
    updates: usize,
    x: Vec<f64>,
    d: Vec<f64>,
    iterations: u64,
    /// How much scaling magnified each variable (`LpData::magnification`).
    mag: Vec<f64>,
    /// Row multipliers behind the last claim of infeasibility.
    ray: Vec<f64>,
    // scratch
    alpha: Vec<f64>,
    work_m: Vec<f64>,
    cost_b: Vec<f64>,
}

impl<'a> Lp<'a> {
    fn new(data: &'a LpData, col_bounds: Option<(&[f64], &[f64])>, basis: Option<&[VarStatus]>, params: &'a LpParams) -> Lp<'a> {
        let m = data.m;
        let n = data.n;
        let mut lb = data.lb.clone();
        let mut ub = data.ub.clone();
        if let Some((l, u)) = col_bounds {
            lb[m..].copy_from_slice(l);
            ub[m..].copy_from_slice(u);
        }
        let c = data.c.clone();

        // starting basis
        let mut stat: Vec<VarStatus> = match basis {
            Some(b) if b.len() == m + n && b.iter().filter(|&&s| s == VarStatus::Basic).count() == m => b.to_vec(),
            _ => (0..m + n).map(|k| if k < m { VarStatus::Basic } else { VarStatus::AtLower }).collect(),
        };
        for k in 0..m + n {
            if stat[k] != VarStatus::Basic {
                stat[k] = nonbasic_status(lb[k], ub[k], stat[k]);
            }
        }
        let head: Vec<usize> = (0..m + n).filter(|&k| stat[k] == VarStatus::Basic).collect();

        let mag = data.magnification();
        let mut lp = Lp {
            data,
            mag,
            ray: Vec::new(),
            params,
            m,
            n,
            lb,
            ub,
            c,
            stat,
            head,
            binv: BasisInverse::factorize(0, |_, _| {}).expect("empty basis is non-singular"),
            updates: 0,
            x: vec![0.0; m + n],
            d: vec![0.0; m + n],
            iterations: 0,
            alpha: vec![0.0; m],
            work_m: vec![0.0; m],
            cost_b: vec![0.0; m],
        };
        lp.refactor();
        lp
    }

    // ----- linear algebra helpers ------------------------------------------------

    /// Visit the non-zeros of column `k` of `[I  -A]`.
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

    /// Rebuild the basis inverse, repairing singular bases with slack columns.
    fn refactor(&mut self) {
        for _attempt in 0..4 {
            let f = {
                let head = &self.head;
                let d = self.data;
                let m = self.m;
                BasisInverse::factorize(m, |pos, push| {
                    let k = head[pos];
                    if k < m {
                        push(k, 1.0);
                    } else {
                        let j = k - m;
                        for p in d.col_start[j]..d.col_start[j + 1] {
                            push(d.row_idx[p], -d.vals[p]);
                        }
                    }
                })
            };
            match f {
                Ok(b) => {
                    self.binv = b;
                    self.updates = 0;
                    return;
                }
                Err(Singular { bad_positions, free_rows }) => {
                    let candidates: Vec<usize> = free_rows.into_iter().filter(|&r| self.stat[r] != VarStatus::Basic).collect();
                    let mut replacements = candidates.into_iter();
                    for pos in bad_positions {
                        let Some(r) = replacements.next() else { break };
                        let leaving = self.head[pos];
                        self.make_nonbasic_nearest(leaving);
                        self.head[pos] = r;
                        self.stat[r] = VarStatus::Basic;
                    }
                }
            }
        }
        // Fall back to the slack basis, which is always non-singular.
        for k in 0..self.m + self.n {
            if k < self.m {
                self.stat[k] = VarStatus::Basic;
            } else if self.stat[k] == VarStatus::Basic {
                self.make_nonbasic_nearest(k);
            }
        }
        self.head = (0..self.m).collect();
        self.binv = BasisInverse::factorize(self.m, |pos, push| push(pos, 1.0)).expect("identity basis reported singular");
        self.updates = 0;
    }

    /// Make variable `k` non-basic at the bound nearest to its current value.
    fn make_nonbasic_nearest(&mut self, k: usize) {
        let (l, u, v) = (self.lb[k], self.ub[k], self.x[k]);
        self.stat[k] = match (l.is_finite(), u.is_finite()) {
            (false, false) => VarStatus::Free,
            (true, false) => VarStatus::AtLower,
            (false, true) => VarStatus::AtUpper,
            (true, true) if l == u => VarStatus::Fixed,
            (true, true) => {
                if (v - l).abs() <= (u - v).abs() {
                    VarStatus::AtLower
                } else {
                    VarStatus::AtUpper
                }
            }
        };
    }

    #[inline]
    fn nonbasic_value(&self, k: usize) -> f64 {
        match self.stat[k] {
            VarStatus::AtLower | VarStatus::Fixed => self.lb[k],
            VarStatus::AtUpper => self.ub[k],
            VarStatus::Free => 0.0,
            VarStatus::Basic => self.x[k],
        }
    }

    /// Compute all primal values from the non-basic values.
    fn compute_primal(&mut self) {
        let m = self.m;
        // rhs = -N x_N
        let mut rhs = std::mem::take(&mut self.work_m);
        rhs.fill(0.0);
        for k in 0..m + self.n {
            if self.stat[k] == VarStatus::Basic {
                continue;
            }
            let v = self.nonbasic_value(k);
            self.x[k] = v;
            if v != 0.0 {
                self.for_col(k, |i, a| rhs[i] -= a * v);
            }
        }
        let mut xb = std::mem::take(&mut self.alpha);
        self.binv.ftran_dense(&rhs, &mut xb);
        for (pos, &k) in self.head.iter().enumerate() {
            self.x[k] = xb[pos];
        }
        self.alpha = xb;
        self.work_m = rhs;
    }

    /// Compute reduced costs `d = cost - N^T pi` for the cost vector `cost`
    /// (given for all variables).
    fn compute_duals(&mut self, cost: &[f64]) {
        let m = self.m;
        for (pos, &k) in self.head.iter().enumerate() {
            self.cost_b[pos] = cost[k];
        }
        let mut pi = std::mem::take(&mut self.work_m);
        self.binv.btran_dense(&self.cost_b, &mut pi);
        for k in 0..m + self.n {
            if self.stat[k] == VarStatus::Basic {
                self.d[k] = 0.0;
                continue;
            }
            let mut dk = cost[k];
            self.for_col(k, |i, a| dk -= pi[i] * a);
            self.d[k] = dk;
        }
        self.work_m = pi;
    }

    /// `alpha = B^{-1} N_q`.
    fn ftran_col(&mut self, q: usize) {
        let mut col = Vec::new();
        self.for_col(q, |i, a| col.push((i, a)));
        self.binv.ftran_sparse(&col, &mut self.alpha);
    }

    /// Element of the pivot row: `(B^{-1} N)_{p,k}`.
    #[inline]
    fn row_elem(&self, rho: &[f64], k: usize) -> f64 {
        let mut s = 0.0;
        self.for_col(k, |i, a| s += rho[i] * a);
        s
    }

    fn pivot(&mut self, p: usize, q: usize, leaving_stat: VarStatus) {
        let leaving = self.head[p];
        self.binv.update(p, &self.alpha);
        self.head[p] = q;
        self.stat[q] = VarStatus::Basic;
        self.stat[leaving] = leaving_stat;
        self.updates += 1;
    }

    /// Tolerance on bound `bound` of variable `k`, relative to the bound's size. The
    /// tolerance is the caller's in the unscaled model, so the absolute part is magnified
    /// with a variable that scaling magnified (see `Engine::ptol`).
    #[inline]
    fn tol_at(&self, k: usize, bound: f64) -> f64 {
        self.params.tol_bnd * (self.mag[k] + bound.abs())
    }

    fn check_limits(&self) -> Result<(), Stop> {
        if self.iterations >= self.params.iteration_limit {
            return Err(Stop::IterationLimit);
        }
        if self.iterations.is_multiple_of(16)
            && (self.params.deadline.is_some_and(|d| Instant::now() >= d) || self.params.interrupted())
        {
            return Err(Stop::TimeLimit);
        }
        Ok(())
    }

    fn objective(&self) -> f64 {
        self.c.iter().zip(&self.x).map(|(c, x)| c * x).sum()
    }

    /// Sum of primal infeasibilities of the basic variables.
    fn primal_infeasibility(&self) -> f64 {
        let mut s = 0.0;
        for &k in &self.head {
            let v = self.x[k];
            if v < self.lb[k] - self.tol_at(k, self.lb[k]) {
                s += self.lb[k] - v;
            } else if v > self.ub[k] + self.tol_at(k, self.ub[k]) {
                s += v - self.ub[k];
            }
        }
        s
    }

    fn leaving_status(&self, k: usize, to_upper: bool) -> VarStatus {
        if self.lb[k] == self.ub[k] {
            VarStatus::Fixed
        } else if to_upper {
            VarStatus::AtUpper
        } else {
            VarStatus::AtLower
        }
    }

    fn log(&self, phase: &str) {
        if self.params.verbose && self.iterations.is_multiple_of(100) {
            eprintln!(
                "{:>7}: {phase} obj = {:+.9e}  infeas = {:.3e}",
                self.iterations,
                self.objective(),
                self.primal_infeasibility()
            );
        }
    }

    // ----- driver ------------------------------------------------------------------

    fn run(&mut self, cutoff: f64) -> Result<LpStatus, Stop> {
        let mut use_dual = self.params.method == Method::Auto;
        for _round in 0..8 {
            let outcome = if use_dual {
                match self.dual(cutoff)? {
                    Outcome::NotDualFeasible => self.primal()?,
                    o => o,
                }
            } else {
                self.primal()?
            };
            // Verify the claimed result on a fresh factorization.
            self.refactor();
            self.compute_primal();
            let c = self.c.clone();
            self.compute_duals(&c);
            match outcome {
                Outcome::Optimal => {
                    if self.primal_infeasibility() == 0.0 && self.dual_infeasible_var().is_none() {
                        return Ok(LpStatus::Optimal);
                    }
                }
                Outcome::NoFeasible => {
                    // A phase 1 that stops short of feasibility by rounding noise is not a
                    // proof: report infeasibility only on a certificate that holds.
                    // The multipliers come from reduced costs within the dual tolerance, so
                    // allow that much on the side of a bound a variable does not have.
                    let (tol_bnd, tol_dj) = (self.params.tol_bnd, self.params.tol_dj);
                    if farkas_proves_infeasible(self.data, &self.lb, &self.ub, &self.ray, tol_bnd, tol_dj, None) {
                        return Ok(LpStatus::Infeasible);
                    }
                    return Err(Stop::Unproven);
                }
                Outcome::Unbounded => return Ok(LpStatus::Unbounded),
                Outcome::Cutoff => return Ok(LpStatus::Cutoff),
                Outcome::NotDualFeasible => unreachable!(),
            }
            // Lost optimality after refactorization: continue with the primal.
            use_dual = false;
        }
        Err(Stop::Numerical("simplex failed to converge"))
    }

    /// Find a non-basic variable whose reduced cost violates dual feasibility.
    fn dual_infeasible_var(&self) -> Option<usize> {
        let tol = self.params.tol_dj;
        (0..self.m + self.n).find(|&k| {
            let d = self.d[k];
            let scale = 1.0 + self.c[k].abs();
            match self.stat[k] {
                VarStatus::AtLower => d < -tol * scale,
                VarStatus::AtUpper => d > tol * scale,
                VarStatus::Free => d.abs() > tol * scale,
                VarStatus::Fixed | VarStatus::Basic => false,
            }
        })
    }

    // ----- primal simplex ----------------------------------------------------------

    fn primal(&mut self) -> Result<Outcome, Stop> {
        let mut cost = vec![0.0; self.m + self.n];
        let mut best_progress = f64::INFINITY;
        let mut stalled = 0usize;
        let mut last_phase1 = true;
        loop {
            self.check_limits()?;
            if self.updates >= self.params.refactor_interval {
                self.refactor();
            }
            self.compute_primal();

            // Phase 1 costs: gradient of the sum of infeasibilities.
            cost.fill(0.0);
            let mut phase1 = false;
            for &k in &self.head {
                let v = self.x[k];
                if v < self.lb[k] - self.tol_at(k, self.lb[k]) {
                    cost[k] = -1.0;
                    phase1 = true;
                } else if v > self.ub[k] + self.tol_at(k, self.ub[k]) {
                    cost[k] = 1.0;
                    phase1 = true;
                }
            }
            if !phase1 {
                cost.copy_from_slice(&self.c);
            }
            self.compute_duals(&cost);
            self.log(if phase1 { "phase 1" } else { "phase 2" });

            // anti-cycling: switch to Bland's rule when making no progress
            let progress = if phase1 { self.primal_infeasibility() } else { self.objective() };
            if phase1 != last_phase1 {
                last_phase1 = phase1;
                best_progress = f64::INFINITY;
            }
            if progress < best_progress - 1e-9 * (1.0 + progress.abs()) {
                best_progress = progress;
                stalled = 0;
            } else {
                stalled += 1;
            }
            let bland = stalled > 50;

            // pricing
            let Some((q, dir)) = self.choose_entering(&cost, bland) else {
                if self.updates > 0 {
                    // confirm on a fresh factorization
                    self.refactor();
                    continue;
                }
                if phase1 {
                    // the phase 1 multipliers are the certificate
                    for (pos, &k) in self.head.iter().enumerate() {
                        self.cost_b[pos] = cost[k];
                    }
                    let mut pi = std::mem::take(&mut self.ray);
                    pi.resize(self.m, 0.0);
                    self.binv.btran_dense(&self.cost_b, &mut pi);
                    self.ray = pi;
                    return Ok(Outcome::NoFeasible);
                }
                return Ok(Outcome::Optimal);
            };
            self.ftran_col(q);

            match self.primal_ratio_test(q, dir, bland) {
                RatioResult::Flip => {
                    self.stat[q] = if dir > 0.0 { VarStatus::AtUpper } else { VarStatus::AtLower };
                }
                RatioResult::Pivot { pos, to_upper } => {
                    let leaving = self.head[pos];
                    let ls = self.leaving_status(leaving, to_upper);
                    self.pivot(pos, q, ls);
                }
                RatioResult::Unbounded => {
                    if self.updates > 0 {
                        self.refactor();
                        continue;
                    }
                    // Retry with a tighter pivot threshold when small unscaled
                    // coefficients (e.g. `<= tol_piv`) block the ray.
                    if let RatioResult::Pivot { pos, to_upper } = self.primal_ratio_test_with_tol(q, dir, bland, 1e-13) {
                        let leaving = self.head[pos];
                        let ls = self.leaving_status(leaving, to_upper);
                        self.pivot(pos, q, ls);
                        self.iterations += 1;
                        continue;
                    }
                    if phase1 || !self.verify_unbounded(q, dir) {
                        return Err(Stop::Numerical("simplex failed to converge"));
                    }
                    return Ok(Outcome::Unbounded);
                }
            }
            self.iterations += 1;
        }
    }

    /// Verify a primal unbounded ray `r` (`r[q] = dir`, `r[head[pos]] = -dir * alpha[pos]`).
    fn verify_unbounded(&self, q: usize, dir: f64) -> bool {
        let nt = self.m + self.n;
        let mut r = vec![0.0; nt];
        r[q] = dir;
        for (pos, &k) in self.head.iter().enumerate() {
            r[k] = -dir * self.alpha[pos];
        }
        let rmax = r.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        if rmax == 0.0 || !rmax.is_finite() {
            return false;
        }
        let small = 1e-13 * rmax;
        for k in 0..nt {
            let blocked = (r[k] > 0.0 && self.ub[k].is_finite()) || (r[k] < 0.0 && self.lb[k].is_finite());
            if r[k].abs() <= small {
                r[k] = 0.0;
            } else if blocked {
                return false;
            }
        }
        let mut res = vec![0.0; self.m];
        let mut row_mag = vec![0.0; self.m];
        for k in 0..nt {
            if r[k] != 0.0 {
                let rk = r[k];
                self.for_col(k, |i, a| {
                    let t = a * rk;
                    res[i] += t;
                    row_mag[i] += t.abs();
                });
            }
        }
        for i in 0..self.m {
            if res[i].abs() > 1e-11 * row_mag[i] {
                return false;
            }
        }
        let (mut cr, mut cmag) = (0.0, 0.0);
        for k in 0..nt {
            cr += self.data.c[k] * r[k];
            cmag += (self.data.c[k] * r[k]).abs();
        }
        cr < -1e-9 * (1.0 + cmag)
    }

    /// Choose an entering variable; returns it with its direction of change.
    fn choose_entering(&self, cost: &[f64], bland: bool) -> Option<(usize, f64)> {
        let tol = self.params.tol_dj;
        let mut best: Option<(usize, f64)> = None;
        let mut best_score = 0.0;
        for k in 0..self.m + self.n {
            let d = self.d[k];
            let t = tol * (1.0 + cost[k].abs());
            let dir = match self.stat[k] {
                VarStatus::AtLower if d < -t => 1.0,
                VarStatus::AtUpper if d > t => -1.0,
                VarStatus::Free if d.abs() > t => -d.signum(),
                _ => continue,
            };
            if bland {
                return Some((k, dir));
            }
            let score = d.abs();
            if score > best_score {
                best_score = score;
                best = Some((k, dir));
            }
        }
        best
    }

    /// Harris two-pass ratio test for the primal simplex (phase 1 aware).
    fn primal_ratio_test(&self, q: usize, dir: f64, bland: bool) -> RatioResult {
        self.primal_ratio_test_with_tol(q, dir, bland, self.params.tol_piv)
    }

    fn primal_ratio_test_with_tol(&self, q: usize, dir: f64, bland: bool, tol_piv: f64) -> RatioResult {
        // For each candidate: (position, exact distance, |rate|, target is upper)
        let mut cands: Vec<(usize, f64, f64, bool)> = Vec::new();
        let mut tmax = f64::INFINITY;
        for pos in 0..self.m {
            let a = self.alpha[pos];
            if a.abs() <= tol_piv {
                continue;
            }
            let k = self.head[pos];
            let rate = -dir * a; // d x_k / d t
            let v = self.x[k];
            let (l, u) = (self.lb[k], self.ub[k]);
            let below = v < l - self.tol_at(k, l);
            let above = v > u + self.tol_at(k, u);
            let target_upper = if rate < 0.0 {
                // decreasing: blocks at ub if currently above it, else at lb
                if above {
                    true
                } else if below || !l.is_finite() {
                    continue;
                } else {
                    false
                }
            } else if below {
                false
            } else if above || !u.is_finite() {
                continue;
            } else {
                true
            };
            let target = if target_upper { u } else { l };
            let dist = ((target - v) / rate).max(0.0);
            let relaxed = ((target - v) / rate + self.tol_at(k, target) / rate.abs()).max(0.0);
            tmax = tmax.min(relaxed);
            cands.push((pos, dist, rate.abs(), target_upper));
        }

        let range = self.ub[q] - self.lb[q];
        let mut chosen: Option<(usize, f64, bool)> = None;
        if !cands.is_empty() {
            if bland {
                let tmin = cands.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
                let lim = tmin + 1e-12 * (1.0 + tmin);
                let mut best_k = usize::MAX;
                for &(pos, dist, _, up) in &cands {
                    if dist <= lim && self.head[pos] < best_k {
                        best_k = self.head[pos];
                        chosen = Some((pos, dist, up));
                    }
                }
            } else {
                let mut best_rate = 0.0;
                for &(pos, dist, r, up) in &cands {
                    if dist <= tmax && r > best_rate {
                        best_rate = r;
                        chosen = Some((pos, dist, up));
                    }
                }
            }
        }
        match chosen {
            Some((_, step, _)) if range.is_finite() && range <= step => RatioResult::Flip,
            Some((pos, _, up)) => RatioResult::Pivot { pos, to_upper: up },
            None if range.is_finite() => RatioResult::Flip,
            None => RatioResult::Unbounded,
        }
    }

    // ----- dual simplex ------------------------------------------------------------

    fn dual(&mut self, cutoff: f64) -> Result<Outcome, Stop> {
        let tol_piv = self.params.tol_piv;
        let tol_dj = self.params.tol_dj;
        let mut rho = vec![0.0; self.m];
        let mut best_obj = f64::NEG_INFINITY;
        let mut stalled = 0usize;
        loop {
            self.check_limits()?;
            if self.updates >= self.params.refactor_interval {
                self.refactor();
            }
            let c = std::mem::take(&mut self.c);
            self.compute_duals(&c);
            self.c = c;

            // Restore dual feasibility of boxed variables by bound flipping.
            for k in 0..self.m + self.n {
                let d = self.d[k];
                let t = tol_dj * (1.0 + self.c[k].abs());
                let boxed = self.lb[k].is_finite() && self.ub[k].is_finite();
                match self.stat[k] {
                    VarStatus::AtLower if d < -t => {
                        if !boxed {
                            return Ok(Outcome::NotDualFeasible);
                        }
                        self.stat[k] = VarStatus::AtUpper;
                    }
                    VarStatus::AtUpper if d > t => {
                        if !boxed {
                            return Ok(Outcome::NotDualFeasible);
                        }
                        self.stat[k] = VarStatus::AtLower;
                    }
                    VarStatus::Free if d.abs() > t => return Ok(Outcome::NotDualFeasible),
                    _ => {}
                }
            }
            self.compute_primal();
            self.log("dual");

            let obj = self.objective();
            if obj > cutoff + 1e-9 * (1.0 + cutoff.abs()) && self.primal_infeasibility() > 0.0 {
                return Ok(Outcome::Cutoff);
            }
            if obj > best_obj + 1e-9 * (1.0 + obj.abs()) {
                best_obj = obj;
                stalled = 0;
            } else {
                stalled += 1;
            }
            let bland = stalled > 50;

            // choose leaving variable: largest bound violation
            let mut leave: Option<(usize, bool)> = None;
            let mut best_viol = 0.0;
            for pos in 0..self.m {
                let k = self.head[pos];
                let v = self.x[k];
                let (l, u) = (self.lb[k], self.ub[k]);
                let (viol, to_upper) = if v < l - self.tol_at(k, l) {
                    (l - v, false)
                } else if v > u + self.tol_at(k, u) {
                    (v - u, true)
                } else {
                    continue;
                };
                let better = if bland { leave.is_none_or(|(p, _)| k < self.head[p]) } else { viol > best_viol };
                if better {
                    best_viol = viol;
                    leave = Some((pos, to_upper));
                }
            }
            let Some((p, to_upper)) = leave else {
                return Ok(Outcome::Optimal);
            };
            rho.copy_from_slice(self.binv.row(p));

            // Harris ratio test on reduced costs.
            let sigma = if to_upper { 1.0 } else { -1.0 };
            let mut cands: Vec<(usize, f64, f64)> = Vec::new(); // (k, ratio, |beta|)
            let mut tmax = f64::INFINITY;
            for k in 0..self.m + self.n {
                let st = self.stat[k];
                if st == VarStatus::Basic || st == VarStatus::Fixed {
                    continue;
                }
                let beta = sigma * self.row_elem(&rho, k);
                let eligible = match st {
                    VarStatus::AtLower => beta > tol_piv,
                    VarStatus::AtUpper => beta < -tol_piv,
                    VarStatus::Free => beta.abs() > tol_piv,
                    _ => false,
                };
                if !eligible {
                    continue;
                }
                let d = self.d[k];
                let ratio = if st == VarStatus::Free { 0.0 } else { (d / beta).max(0.0) };
                let t = tol_dj * (1.0 + self.c[k].abs());
                let relaxed = if st == VarStatus::Free { 0.0 } else { (d / beta + t / beta.abs()).max(0.0) };
                tmax = tmax.min(relaxed);
                cands.push((k, ratio, beta.abs()));
            }
            let mut q = usize::MAX;
            if bland {
                let tmin = cands.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
                let lim = tmin + 1e-12 * (1.0 + tmin);
                for &(k, ratio, _) in &cands {
                    if ratio <= lim && k < q {
                        q = k;
                    }
                }
            } else {
                let mut best_beta = 0.0;
                for &(k, ratio, b) in &cands {
                    if ratio <= tmax && b > best_beta {
                        best_beta = b;
                        q = k;
                    }
                }
            }
            if q == usize::MAX {
                if self.updates > 0 {
                    self.refactor();
                    continue;
                }
                self.ray.clear();
                self.ray.extend_from_slice(&rho);
                return Ok(Outcome::NoFeasible);
            }

            self.ftran_col(q);
            // Consistency check between row and column computations.
            let alpha_pq = self.row_elem(&rho, q);
            if (self.alpha[p] - alpha_pq).abs() > 1e-6 * (1.0 + alpha_pq.abs()) {
                if self.updates == 0 {
                    return Err(Stop::Numerical("simplex failed to converge"));
                }
                self.refactor();
                continue;
            }
            let leaving = self.head[p];
            let ls = self.leaving_status(leaving, to_upper);
            self.pivot(p, q, ls);
            self.iterations += 1;
        }
    }

    // ----- output ------------------------------------------------------------------

    fn into_result(mut self, status: LpStatus) -> LpResult {
        // clean tiny noise
        for v in self.x.iter_mut().chain(self.d.iter_mut()) {
            if v.abs() < 1e-12 {
                *v = 0.0;
            }
        }
        let obj = self.objective();
        LpResult { status, obj, x: self.x, d: self.d, stat: self.stat, iterations: self.iterations }
    }
}

enum RatioResult {
    Flip,
    Pivot { pos: usize, to_upper: bool },
    Unbounded,
}
