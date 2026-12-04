//! Basis-level iterative refinement (after Gleixner, Steffy & Wolter,
//! "Iterative refinement for linear programming", INFORMS J. Computing
//! 28(3), 2016).
//!
//! Each round takes the current basis, computes its basic solution exactly
//! and checks primal and dual feasibility exactly. If either fails, the LP
//! is rewritten around the exact basic point `(x*, d*)`:
//!
//! ```text
//!   minimize  Δ_D d*^T z   subject to  z_R = A z_S,
//!             Δ_P (lb - x*) <= z <= Δ_P (ub - x*)
//! ```
//!
//! This is the original LP up to an affine change of variables (`d*`
//! differs from `c` by a multiple of the constraint matrix, which is
//! constant on the feasible subspace), so its optimal bases are exactly the
//! original ones; but its violations are magnified by the power-of-two
//! factors `Δ_P = 2^round(-log2 primal violation)` and
//! `Δ_D = 2^round(-log2 dual violation)` to order one, where the floating-
//! point simplex sees them clearly. Warm started from the current basis
//! (whose basic values and reduced costs are then *exactly* the scaled
//! violations, since the non-basic variables sit at zero), the simplex
//! pivots to a better basis, and the next round checks that one.
//! A singular basis (possible when floating point accepted a numerically
//! singular one) is repaired by swapping row variables in for the dependent
//! structurals.
//!
//! When floating point cannot make progress (it returns a basis it was
//! given before, or claims the corrected LP infeasible, unbounded, or runs
//! into its iteration cap), the refinement switches to simplex pivots in
//! exact arithmetic with Bland's rule: dual simplex steps if the basis is
//! dual feasible, primal steps if it is primal feasible, and if it is
//! neither, the costs of the dual infeasible non-basic variables are first
//! shifted exactly by their reduced costs (making the basis dual feasible),
//! the dual simplex restores primal feasibility, and the primal simplex
//! finishes with the true costs. Each exact pivot costs one kernel
//! factorization and a few lifted solves, so floating point gets the
//! control back after a budget of pivots (doubling on each return).

use std::collections::HashMap;

use num_bigint::BigInt;

use super::ExactStats;
use super::basic::{
    ExactPoint, Kernel, KernelOutcome, Step, dual_violation, exact_pivot, normalize_statuses, shifted, violations,
};
use super::dy::Dy;
use super::verify;
use crate::lp::{LpData, LpParams, LpResult, LpStatus, solve_lp};
use crate::solution::{BasisStatus as St, Error, Limit};

const MAX_ROUNDS: usize = 60;
const MAX_EXACT_PIVOTS: usize = 100_000;
/// Magnitude limit of the corrected LP data (see `Refiner::corrected`).
const CLIP: f64 = 1048576.0;

pub(crate) enum CoreOutcome {
    Optimal(Vec<St>, ExactPoint),
    /// The floating-point simplex reported infeasibility (a hint only).
    Infeasible,
    /// The floating-point simplex or exact primal step reported unboundedness,
    /// optionally carrying a verified primal-feasible basis.
    Unbounded(Option<Vec<St>>),
    Stopped(Limit),
}

pub(crate) struct Refiner<'a> {
    /// Exact (unscaled) data.
    pub ex: &'a LpData,
    /// Scaled copy for the floating-point solves.
    pub sc: &'a LpData,
    pub params: LpParams,
    pub stats: &'a mut ExactStats,
    pub verbose: bool,
    /// When true (phase-1 and recession-ray LPs, which are guaranteed feasible
    /// and bounded), fall back to the slack basis if an un-warm-started float
    /// solve spuriously reports infeasible or unbounded.
    pub fallback_slack: bool,
}

impl Refiner<'_> {
    fn float_solve(&mut self, data: &LpData, basis: Option<&[St]>) -> Result<LpResult, Error> {
        self.stats.float_solves += 1;
        let r = match solve_lp(data, &self.params, None, basis, f64::INFINITY) {
            Ok(r) => r,
            Err(_) => {
                // numerical trouble: another perturbation seed, then the
                // primal simplex, then from scratch
                let p2 = LpParams { seed: self.params.seed ^ 0x5DEECE66D, ..self.params.clone() };
                let p3 = LpParams { method: crate::Method::Primal, ..self.params.clone() };
                match solve_lp(data, &p2, None, basis, f64::INFINITY) {
                    Ok(r) => r,
                    Err(_) => match solve_lp(data, &p3, None, basis, f64::INFINITY) {
                        Ok(r) => r,
                        Err(_) => match solve_lp(data, &p2, None, None, f64::INFINITY) {
                            Ok(r) => r,
                            Err(_) => solve_lp(data, &p3, None, None, f64::INFINITY)?,
                        },
                    },
                }
            }
        };
        self.stats.simplex_iterations += r.iterations;
        Ok(r)
    }

    fn non_optimal(status: LpStatus) -> CoreOutcome {
        match status {
            LpStatus::Infeasible => CoreOutcome::Infeasible,
            LpStatus::Unbounded => CoreOutcome::Unbounded(None),
            LpStatus::IterationLimit => CoreOutcome::Stopped(Limit::Iterations),
            LpStatus::Optimal | LpStatus::TimeLimit | LpStatus::Cutoff => CoreOutcome::Stopped(Limit::Time),
        }
    }

    /// Corrected (shifted and scaled) LP around the exact point, in the
    /// scaling of `sc`.
    fn corrected(&self, pt: &ExactPoint, dp: f64, dd: f64) -> LpData {
        let (m, n) = (self.ex.m, self.ex.n);
        let mut cd = self.sc.clone();
        for k in 0..m + n {
            let s = if k < m { 1.0 / self.sc.row_scale[k] } else { self.sc.col_scale[k - m] };
            // far bounds and large reduced costs are clipped to CLIP: the
            // magnified violations are of order one, and keeping the rest
            // of the data within a modest range keeps the corrected LP well
            // conditioned (it is only a guide to the next basis; every
            // basis is checked exactly)
            cd.lb[k] = if self.ex.lb[k].is_finite() {
                (dp * shifted(self.ex.lb[k], &pt.x[k], &pt.xden)).clamp(-CLIP, CLIP) / s
            } else {
                f64::NEG_INFINITY
            };
            cd.ub[k] = if self.ex.ub[k].is_finite() {
                (dp * shifted(self.ex.ub[k], &pt.x[k], &pt.xden)).clamp(-CLIP, CLIP) / s
            } else {
                f64::INFINITY
            };
            if cd.lb[k] > cd.ub[k] {
                // rounding of a tiny range: keep it consistent
                cd.ub[k] = cd.lb[k];
            }
            let c = (dd * pt.d[k].to_f64_div(&pt.dden)).clamp(-CLIP, CLIP);
            cd.c[k] = c * s;
        }
        cd
    }

    /// Refine from `start` (or from a fresh floating-point solve) to an
    /// exactly optimal basis.
    pub fn run(&mut self, start: Option<Vec<St>>) -> Result<CoreOutcome, Error> {
        let (m, n) = (self.ex.m, self.ex.n);
        let slack_basis = || {
            let mut s = vec![St::AtLower; m + n];
            s[..m].fill(St::Basic);
            normalize_statuses(self.ex, &mut s);
            s
        };
        let mut stat = match start {
            Some(s) if s.len() == m + n && s.iter().filter(|&&v| v == St::Basic).count() == m => s,
            _ => match self.float_solve(self.sc, None) {
                Ok(r) if r.status == LpStatus::Optimal => r.stat,
                Ok(r) if self.fallback_slack && !matches!(r.status, LpStatus::TimeLimit | LpStatus::IterationLimit) => {
                    slack_basis()
                }
                Ok(r) => return Ok(Self::non_optimal(r.status)),
                Err(_) if self.fallback_slack => slack_basis(),
                Err(e) => return Err(e),
            },
        };
        let mut seen: HashMap<Vec<St>, usize> = HashMap::new();
        let mut exact_mode = false;
        let mut budget = 0usize;
        let mut next_budget = 25usize;
        let mut pending_hint: Option<LpStatus> = None;
        let mut shift: Option<(Vec<Dy>, BigInt)> = None;
        let mut float_rounds = 0usize;
        let mut exact_pivots = 0usize;
        loop {
            if self.params.interrupted() || self.params.deadline.is_some_and(|d| crate::time::Instant::now() >= d) {
                return Ok(CoreOutcome::Stopped(Limit::Time));
            }
            self.stats.refinement_rounds += 1;
            let t = crate::time::Instant::now();
            let kernel = Kernel::new(self.ex, &mut stat);
            self.stats.exact_time += t.elapsed();
            let ker = match kernel {
                KernelOutcome::Ok(ker) => ker,
                KernelOutcome::Invalid => {
                    let r = self.float_solve(self.sc, None)?;
                    if r.status != LpStatus::Optimal {
                        return Ok(Self::non_optimal(r.status));
                    }
                    stat = r.stat;
                    continue;
                }
                KernelOutcome::Singular { cols, rows } => {
                    self.stats.basis_repairs += 1;
                    if self.verbose {
                        eprintln!("exact: singular basis, repairing {} columns", cols.len());
                    }
                    if self.stats.basis_repairs > 20 {
                        return Err(Error::Numerical("exact: repeated singular bases".into()));
                    }
                    for j in cols {
                        stat[m + j] = St::AtLower;
                    }
                    for i in rows {
                        stat[i] = St::Basic;
                    }
                    normalize_statuses(self.ex, &mut stat);
                    if !exact_mode {
                        let r = self.float_solve(self.sc, Some(&stat))?;
                        if r.status != LpStatus::Optimal {
                            return Ok(Self::non_optimal(r.status));
                        }
                        stat = r.stat;
                    }
                    continue;
                }
            };
            let t = crate::time::Instant::now();
            let shift_ref = shift.as_ref().map(|(c, d): &(Vec<Dy>, BigInt)| (&c[..], d));
            let mut pt = ker.basic_solution(self.ex, &stat, shift_ref).map_err(Error::Numerical)?;
            self.stats.exact_time += t.elapsed();
            if self.verbose && std::env::var_os("FEASIBLE_EXACT_DEBUG").is_some() {
                eprintln!(
                    "exact: kernel {} solved in {:.3}s (denominators {} / {} bits)",
                    ker.size(),
                    t.elapsed().as_secs_f64(),
                    pt.xden.bits(),
                    pt.dden.bits()
                );
            }
            let (pv, dv) = violations(self.ex, &stat, &pt);
            if self.verbose && !exact_mode {
                eprintln!("exact: round {} primal viol {pv:.3e} dual viol {dv:.3e}", self.stats.refinement_rounds);
            }
            if pv == 0.0 && shift.is_some() {
                // primal feasible under the shifted costs: back to the true
                // costs (primal simplex phase)
                shift = None;
                continue;
            }
            if pv == 0.0 && dv == 0.0 {
                let t = crate::time::Instant::now();
                let ok = verify::optimal(self.ex, &pt.x, &pt.xden, &pt.d[..m], &pt.dden);
                self.stats.exact_time += t.elapsed();
                if !ok {
                    return Err(Error::Numerical("exact: optimality certificate failed verification".into()));
                }
                if self.verbose && exact_pivots > 0 {
                    eprintln!("exact: optimal after {exact_pivots} exact pivots");
                }
                return Ok(CoreOutcome::Optimal(stat, pt));
            }
            if !exact_mode {
                let visits = seen.entry(stat.clone()).or_insert(0);
                *visits += 1;
                if *visits > 6 {
                    return Err(Error::Numerical("exact: refinement is stalling".into()));
                }
                if *visits > 1 {
                    // floating point cannot leave this basis: pivot exactly
                    if self.verbose {
                        eprintln!("exact: basis revisited, switching to exact pivots");
                    }
                    exact_mode = true;
                    budget = next_budget;
                    next_budget *= 2;
                }
            }
            if exact_mode {
                if pv > 0.0 && dv > 0.0 {
                    // neither primal nor dual feasible: shift the costs of the
                    // dual infeasible non-basic variables by their reduced
                    // costs (exactly), making the basis dual feasible; the
                    // dual simplex then restores primal feasibility, and the
                    // primal simplex finishes with the true costs
                    let mut cost: Vec<Dy> = self.ex.c.iter().map(|&v| Dy::from_f64(v).mul_int(&pt.dden)).collect();
                    for k in 0..m + n {
                        if stat[k] != St::Basic && dual_violation(stat[k], &pt.d[k]) {
                            cost[k].sub_assign(&pt.d[k]);
                            pt.d[k] = Dy::zero();
                        }
                    }
                    shift = Some((cost, pt.dden.clone()));
                }
                let t = crate::time::Instant::now();
                let step = exact_pivot(self.ex, &mut stat, &ker, &pt).map_err(Error::Numerical)?;
                self.stats.exact_time += t.elapsed();
                match step {
                    Step::Moved => {
                        exact_pivots += 1;
                        self.stats.exact_pivots += 1;
                        if exact_pivots > MAX_EXACT_PIVOTS {
                            return Err(Error::Numerical("exact: too many exact pivots".into()));
                        }
                        budget = budget.saturating_sub(1);
                        if budget == 0 && shift.is_none() {
                            // give floating point another chance from here
                            exact_mode = false;
                            pending_hint = None;
                        }
                        continue;
                    }
                    // a dual simplex step proves infeasibility whatever the costs
                    Step::Infeasible => return Ok(CoreOutcome::Infeasible),
                    Step::Unbounded => return Ok(CoreOutcome::Unbounded(Some(stat))),
                    Step::NotApplicable => {
                        if let Some(status) = pending_hint.take() {
                            return Ok(Self::non_optimal(status));
                        }
                        return Err(Error::Numerical("exact: no exact pivot applies".into()));
                    }
                }
            }
            float_rounds += 1;
            if float_rounds > MAX_ROUNDS {
                return Err(Error::Numerical("exact: iterative refinement did not converge".into()));
            }
            let dp = scale_factor(pv);
            let dd = scale_factor(dv);
            let cd = self.corrected(&pt, dp, dd);
            // the corrected LPs start next to their optimum; an iteration cap
            // guards against the floating-point simplex stalling on them
            let saved = self.params.iteration_limit;
            self.params.iteration_limit = saved.min(20_000 + 10 * (m + n) as u64);
            let r = self.float_solve(&cd, Some(&stat));
            self.params.iteration_limit = saved;
            let r = r?;
            if self.verbose {
                let changed = (0..m + n).filter(|&k| r.stat[k] != stat[k]).count();
                eprintln!(
                    "exact: corrected LP (scales 2^{:.0}, 2^{:.0}): {:?} after {} iterations, {changed} statuses changed",
                    dp.log2(),
                    dd.log2(),
                    r.status,
                    r.iterations
                );
            }
            match r.status {
                LpStatus::Optimal => {}
                LpStatus::Infeasible | LpStatus::Unbounded | LpStatus::IterationLimit if r.iterations < saved => {
                    // the corrected LP is the original one in disguise, so
                    // this claim concerns a basis that is nearly optimal:
                    // settle it with exact pivots, which either reach the
                    // optimum or prove the claim
                    if self.verbose {
                        eprintln!("exact: corrected LP reported {:?}, switching to exact pivots", r.status);
                    }
                    pending_hint = (r.status != LpStatus::IterationLimit).then_some(r.status);
                    exact_mode = true;
                    budget = next_budget;
                    next_budget *= 2;
                    continue;
                }
                other => return Ok(Self::non_optimal(other)),
            }
            stat = r.stat;
        }
    }
}

/// `Δ = 2^round(-log2 viol)` (1 if there is no violation), clamped inside the
/// finite `f64` exponent range (`corrected` clips magnified values to `CLIP`).
fn scale_factor(viol: f64) -> f64 {
    if viol == 0.0 {
        return 1.0;
    }
    let e = (-viol.log2()).round() as i32;
    2f64.powi(e.clamp(-200, 900))
}
