//! Exact rational LP solving (feature `exact`).
//!
//! [`Model::solve_exact`] returns the exact optimum of an LP, with every
//! `f64` of the model taken as the exact rational it represents, or an exact
//! certificate of infeasibility or unboundedness.
//!
//! Method:
//!
//! 1. The LP is solved in floating point by the normal fast path (presolve,
//!    dual simplex) to get a basis.
//! 2. The basic solution of that basis is computed *exactly*: the basis
//!    reduces to a kernel system over the non-basic rows and basic
//!    columns, which is scaled by powers of two to integer form and solved
//!    by Dixon's p-adic lifting over a sparse LU factorization modulo a
//!    31-bit prime, with output-sensitive rational reconstruction.
//! 3. Primal and dual feasibility of that basic solution are checked
//!    exactly. If either fails, the LP is shifted to the exact basic point
//!    and its violations are magnified by power-of-two factors (iterative
//!    refinement in the sense of Gleixner, Steffy & Wolter 2016); the
//!    floating-point simplex, warm started on this corrected LP, pivots to a
//!    better basis, and step 2 repeats.
//! 4. Infeasibility is proven by solving a phase-1 LP (non-negative
//!    artificials on every row, minimize their sum) exactly: a positive
//!    exact optimum yields its row duals as a Farkas certificate.
//!    Unboundedness is proven by an exactly feasible point (zero objective
//!    LP) plus an exact improving ray (minimize `c^T w` over the recession
//!    cone intersected with a unit box).
//! 5. Every result is checked by independent exact code (`verify`) on the
//!    unscaled model data before it is returned.

mod basic;
mod decimal;
mod dixon;
mod dy;
mod mip;
mod modp;
mod refine;
mod verify;
pub(crate) mod vipr;
mod vipr_check;

pub use vipr::CertificateStats;
pub use vipr_check::{ViprClaim, ViprVerifySummary, verify_vipr};

use std::time::Duration;

use crate::time::Instant;

pub use num_bigint::BigInt;
pub use num_rational::BigRational;
use num_traits::ToPrimitive;

use self::basic::ExactPoint;
use self::dy::{Dy, ratio};
use self::refine::{CoreOutcome, Refiner};
use crate::lp::LpData;
use crate::model::Model;
use crate::problem::{Constr, Problem, Sense, Var};
use crate::solution::{Basis, BasisStatus as St, Error, Limit, Options, Outcome};

/// Statistics of an exact solve.
#[derive(Debug, Clone, Default)]
pub struct ExactStats {
    /// Exact basis checks (each one an exact primal and dual solve).
    pub refinement_rounds: usize,
    /// Floating-point LP solves (initial and corrected LPs, auxiliary LPs).
    pub float_solves: usize,
    /// Simplex iterations of the floating-point solves.
    pub simplex_iterations: u64,
    /// Singular bases repaired.
    pub basis_repairs: usize,
    /// Simplex pivots done in exact arithmetic (when floating point cannot
    /// make progress).
    pub exact_pivots: usize,
    /// Time in exact arithmetic (basis solves and verification).
    pub exact_time: Duration,
    /// Total wall-clock time.
    pub solve_time: Duration,
}

/// Exact optimal solution of an LP.
///
/// Values are kept internally as integer numerators over common
/// denominators; the accessors build reduced fractions on demand.
#[derive(Debug, Clone)]
pub struct ExactSolution {
    objective: BigRational,
    m: usize,
    /// `-1` for maximization (duals are reported in the model's sense).
    neg: bool,
    x: Vec<Dy>,
    xden: BigInt,
    d: Vec<Dy>,
    dden: BigInt,
    basis: Basis,
    stats: ExactStats,
}

impl ExactSolution {
    fn primal(&self, k: usize) -> BigRational {
        ratio(&self.x[k], &self.xden)
    }

    fn dual_k(&self, k: usize) -> BigRational {
        let r = ratio(&self.d[k], &self.dden);
        if self.neg { -r } else { r }
    }

    /// Exact optimal objective value (including the offset).
    pub fn objective(&self) -> &BigRational {
        &self.objective
    }

    /// The objective rounded to `f64`.
    pub fn objective_f64(&self) -> f64 {
        to_f64(&self.objective)
    }

    /// Exact value of a variable.
    pub fn value(&self, v: Var) -> BigRational {
        self.primal(self.m + v.0)
    }

    /// Exact values of all variables, indexed by [`Var::index`].
    pub fn values(&self) -> Vec<BigRational> {
        (self.m..self.x.len()).map(|k| self.primal(k)).collect()
    }

    /// A variable's value rounded to `f64`.
    pub fn value_f64(&self, v: Var) -> f64 {
        self.x[self.m + v.0].to_f64_div(&self.xden)
    }

    /// Values rounded to `f64`.
    pub fn values_f64(&self) -> Vec<f64> {
        self.x[self.m..].iter().map(|v| v.to_f64_div(&self.xden)).collect()
    }

    /// Exact value of a constraint's linear expression.
    pub fn activity(&self, c: Constr) -> BigRational {
        self.primal(c.0)
    }

    /// Exact values of all constraint linear expressions, indexed by [`Constr::index`].
    pub fn activities(&self) -> Vec<BigRational> {
        (0..self.m).map(|k| self.primal(k)).collect()
    }

    /// Exact dual value of a constraint (same sign convention as
    /// [`Solution::dual`](crate::Solution::dual)).
    pub fn dual(&self, c: Constr) -> BigRational {
        self.dual_k(c.0)
    }

    /// Exact dual values of all constraints, indexed by [`Constr::index`].
    pub fn duals(&self) -> Vec<BigRational> {
        (0..self.m).map(|k| self.dual_k(k)).collect()
    }

    /// Exact reduced cost `c_j - a_j^T y` of a variable (model sense).
    pub fn reduced_cost(&self, v: Var) -> BigRational {
        self.dual_k(self.m + v.0)
    }

    /// Exact reduced costs of all variables, indexed by [`Var::index`].
    pub fn reduced_costs(&self) -> Vec<BigRational> {
        (self.m..self.d.len()).map(|k| self.dual_k(k)).collect()
    }

    /// The common denominator of all primal values (a multiple of each
    /// value's reduced denominator).
    pub fn primal_denominator(&self) -> &BigInt {
        &self.xden
    }

    /// The exactly optimal basis.
    pub fn basis(&self) -> &Basis {
        &self.basis
    }

    /// Statistics for the exact solve.
    pub fn stats(&self) -> &ExactStats {
        &self.stats
    }
}

/// Exact proof of infeasibility: row multipliers `y` (one per constraint)
/// with
///
/// ```text
///   min_{lr <= r <= ur} y^T r  -  max_{l <= x <= u} (A^T y)^T x  >  0,
/// ```
///
/// which no `x` with `r = A x` can satisfy (both sides would be equal). Only
/// finite bounds are used: `y_i > 0` only for rows with a finite lower bound,
/// and so on.
#[derive(Debug, Clone)]
pub struct InfeasibilityCertificate {
    farkas: Vec<BigRational>,
    stats: ExactStats,
}

impl InfeasibilityCertificate {
    /// The row multipliers `y`, indexed by [`Constr::index`].
    pub fn farkas(&self) -> &[BigRational] {
        &self.farkas
    }

    /// Statistics for the exact solve.
    pub fn stats(&self) -> &ExactStats {
        &self.stats
    }
}

/// Exact proof of unboundedness: a feasible point and a ray `w` with
/// `l_j > -inf => w_j >= 0`, `u_j < inf => w_j <= 0`, the same for the row
/// activities `A w` and the row bounds, and an objective that strictly
/// improves along `w`.
#[derive(Debug, Clone)]
pub struct UnboundedCertificate {
    point: Vec<BigRational>,
    ray: Vec<BigRational>,
    stats: ExactStats,
}

impl UnboundedCertificate {
    /// An exactly feasible point.
    pub fn point(&self) -> &[BigRational] {
        &self.point
    }

    /// An improving ray, indexed by [`Var::index`].
    pub fn ray(&self) -> &[BigRational] {
        &self.ray
    }

    /// Statistics for the exact solve.
    pub fn stats(&self) -> &ExactStats {
        &self.stats
    }
}

/// Result of [`Model::solve_exact`].
#[derive(Debug, Clone)]
pub enum ExactOutcome {
    /// Proven optimal in exact rational arithmetic.
    Optimal(ExactSolution),
    /// Proven infeasible, accompanied by an exact Farkas certificate.
    Infeasible(InfeasibilityCertificate),
    /// Proven unbounded, accompanied by an exact feasible point and improving ray.
    Unbounded(UnboundedCertificate),
    /// A time or iteration limit stopped a floating-point solve.
    Stopped(Limit),
}

impl ExactOutcome {
    /// Returns the exact optimal solution, or `None` if the outcome was not optimal.
    pub fn into_optimal(self) -> Option<ExactSolution> {
        match self {
            ExactOutcome::Optimal(s) => Some(s),
            _ => None,
        }
    }
}

/// Nearest `f64` of a rational (correctly handles huge numerators and
/// denominators).
fn to_f64(r: &BigRational) -> f64 {
    r.to_f64().unwrap_or_else(|| Dy::int(r.numer().clone()).to_f64_div(r.denom()))
}

enum Hint {
    Optimal(Option<Vec<St>>),
    Infeasible,
    Unbounded(Option<Vec<St>>),
    Stopped(Limit),
}

struct Ctx<'a> {
    opts: &'a Options,
    start: Instant,
    stats: ExactStats,
}

impl Ctx<'_> {
    fn refine(&mut self, model: &Problem, start: Option<Vec<St>>, fallback_slack: bool) -> Result<(LpData, CoreOutcome), Error> {
        let ex = LpData::from_model(model);
        let sc = LpData::from_model_scaled(model);
        let params = crate::solve::lp_params(self.opts, self.start);
        let out = Refiner { ex: &ex, sc: &sc, params, stats: &mut self.stats, verbose: self.opts.verbose, fallback_slack }
            .run(start)?;
        Ok((ex, out))
    }

    /// Exact `c^T x` (internal minimization costs, no offset).
    fn objective(ex: &LpData, pt: &ExactPoint) -> Dy {
        let mut obj = Dy::zero();
        for k in 0..ex.m + ex.n {
            if ex.c[k] != 0.0 && !pt.x[k].is_zero() {
                obj.add_assign(&Dy::from_f64(ex.c[k]).mul(&pt.x[k]));
            }
        }
        obj
    }

    /// Phase 1: `Ok(certificate)` if infeasible, `Err(hint)` with an
    /// exactly feasible basis of `model` if feasible (or `Hint::Stopped` on
    /// a limit).
    fn prove_infeasible(&mut self, model: &Problem) -> Result<Result<Vec<Dy>, Hint>, Error> {
        let mut aux = model.clone();
        let mut art_row = Vec::new();
        aux.set_sense(Sense::Minimize);
        aux.obj_offset = 0.0;
        for c in &mut aux.cols {
            c.obj = 0.0;
        }
        for i in 0..model.num_constrs() {
            let r = &model.rows[i];
            if r.lb.is_finite() || r.ub.is_finite() {
                for s in [1.0, -1.0] {
                    let v = aux.add_var(0.0.., 1.0);
                    aux.set_coef(Constr(i), v, s);
                    art_row.push(i);
                }
            }
        }
        let (aex, out) = self.refine(&aux, None, true)?;
        match out {
            CoreOutcome::Optimal(stat, pt) => {
                if Self::objective(&aex, &pt).signum() <= 0 {
                    // feasible: the phase-1 basis without the artificials (a
                    // basic artificial is parallel to its row variable)
                    let (m, n) = (model.num_constrs(), model.num_vars());
                    let mut basis = stat[..m + n].to_vec();
                    for (a, &i) in art_row.iter().enumerate() {
                        if stat[m + n + a] == St::Basic {
                            basis[i] = St::Basic;
                        }
                    }
                    return Ok(Err(Hint::Optimal(Some(basis))));
                }
                let y = pt.d[..model.num_constrs()].to_vec();
                if !verify::farkas(&LpData::from_model(model), &y) {
                    return Err(Error::Numerical("exact: Farkas certificate failed verification".into()));
                }
                // scaled by the (positive) common denominator: the same proof
                Ok(Ok(y))
            }
            CoreOutcome::Stopped(l) => Ok(Err(Hint::Stopped(l))),
            _ => Err(Error::Numerical("exact: phase-1 LP not solved to optimality".into())),
        }
    }

    /// `Ok(Ok((point, ray)))` if unbounded, `Ok(Err(hint))` otherwise.
    fn prove_unbounded(
        &mut self,
        model: &Problem,
        feas_hint: Option<Vec<St>>,
    ) -> Result<Result<(Vec<BigRational>, Vec<BigRational>), Hint>, Error> {
        let n = model.num_vars();
        let m = model.num_constrs();
        let mut feas = model.clone();
        for c in &mut feas.cols {
            c.obj = 0.0;
        }
        let (fex, out) = self.refine(&feas, feas_hint, false)?;
        let (point, feas_basis) = match out {
            CoreOutcome::Optimal(stat, pt) => {
                if !verify::primal_feasible(&fex, &pt.x, &pt.xden) {
                    return Err(Error::Numerical("exact: feasible point failed verification".into()));
                }
                ((0..n).map(|j| ratio(&pt.x[m + j], &pt.xden)).collect::<Vec<_>>(), Some(stat))
            }
            CoreOutcome::Infeasible => return Ok(Err(Hint::Infeasible)),
            CoreOutcome::Stopped(l) => return Ok(Err(Hint::Stopped(l))),
            CoreOutcome::Unbounded(_) => return Err(Error::Numerical("exact: zero-objective LP reported unbounded".into())),
        };
        // ray LP: minimize c^T w over the recession cone within a unit box
        let mut ray = model.clone();
        let sign = if model.sense == Sense::Maximize { -1.0 } else { 1.0 };
        ray.set_sense(Sense::Minimize);
        ray.obj_offset = 0.0;
        let cone = |l: f64, u: f64| (if l.is_finite() { 0.0 } else { -1.0 }, if u.is_finite() { 0.0 } else { 1.0 });
        for c in &mut ray.cols {
            c.obj *= sign;
            (c.lb, c.ub) = cone(c.lb, c.ub);
        }
        for r in &mut ray.rows {
            (r.lb, r.ub) = cone(r.lb, r.ub);
        }
        let (_, out) = self.refine(&ray, None, true)?;
        match out {
            CoreOutcome::Optimal(_, pt) => {
                let ex = LpData::from_model(model);
                if Self::objective(&ex, &pt).signum() >= 0 {
                    return Ok(Err(Hint::Optimal(feas_basis)));
                }
                if !verify::ray(&ex, &pt.x) {
                    return Err(Error::Numerical("exact: unbounded ray failed verification".into()));
                }
                let w = (0..n).map(|j| ratio(&pt.x[m + j], &pt.xden)).collect();
                Ok(Ok((point, w)))
            }
            CoreOutcome::Stopped(l) => Ok(Err(Hint::Stopped(l))),
            _ => Err(Error::Numerical("exact: ray LP not solved to optimality".into())),
        }
    }
}

#[cfg_attr(docsrs, doc(cfg(feature = "exact")))]
impl crate::io::DecimalModel {
    /// Solve with decimal coefficients, keeping the integrality used at parse time.
    pub fn solve_exact(&self, opts: &crate::Options) -> Result<crate::ExactOutcome, Error> {
        self.check_options(opts)?;
        self.model().solve_exact(&opts.clone().exact_decimal(true))
    }
}

#[cfg_attr(docsrs, doc(cfg(feature = "exact")))]
impl Model {
    /// Solve an LP or MIP exactly in rational arithmetic.
    ///
    /// Every coefficient, bound and cost is taken as the exact rational value
    /// of its `f64`, unless [`Options::exact_decimal`] is set, which reads each
    /// as its shortest round-trip decimal. For LP or MPS text, use
    /// [`crate::io::DecimalModel`] to check for lost digits. A model
    /// with decimal coefficients that cancel exactly (`0.1 + 0.2 - 0.3`) does not
    /// cancel in binary. For continuous LPs (or when [`Options::relax_integrality`]
    /// is set), returns the exact optimum (with exact duals and an optimal
    /// basis), or an exact certificate of infeasibility or unboundedness. For
    /// MIPs, solves via hybrid safe-bound + exact rational branch-and-bound.
    ///
    /// For an LP, a basis given in [`Options::warm_start`] is checked exactly before
    /// anything else. If it is optimal for the model, as it often still is after a change
    /// of bounds or of the objective, its exact basic solution is the answer and no
    /// simplex runs; otherwise the refinement starts from it.
    ///
    /// ```
    /// use feasible::{BigRational, BigInt, Model, Options, Sense};
    ///
    /// let mut m = Model::new(Sense::Maximize);
    /// let x = m.add_var(0.0.., 10.0);
    /// let y = m.add_var(0.0.., 6.0);
    /// m.add_constr(x + y, ..=100.0);
    /// m.add_constr(10.0 * x + 4.0 * y, ..=600.0);
    /// let sol = m.solve_exact(&Options::default()).unwrap().into_optimal().unwrap();
    /// assert_eq!(*sol.objective(), BigRational::new(BigInt::from(2200), BigInt::from(3)));
    /// ```
    pub fn solve_exact(&self, opts: &Options) -> Result<ExactOutcome, Error> {
        if let Some(basis) = &opts.warm_start {
            basis.check_dimensions(self.num_constrs(), self.num_vars())?;
        }
        solve_exact_problem(&self.prob, opts)
    }
}

pub(crate) fn solve_exact_problem(prob: &Problem, opts: &Options) -> Result<ExactOutcome, Error> {
    if prob.has_quadratic() || prob.has_extensions() {
        return Err(Error::Unsupported("exact solver does not support quadratic, indicator, or SOS constraints".into()));
    }
    if opts.exact_decimal {
        return decimal::solve(prob, opts);
    }
    solve_exact_scaled(prob, opts)
}

/// Solve the model exactly, every `f64` taken as the rational it is.
fn solve_exact_scaled(prob: &Problem, opts: &Options) -> Result<ExactOutcome, Error> {
    if prob.has_integers() && !opts.relax_integrality {
        return mip::solve_exact_mip(prob, opts);
    }
    solve_exact_lp(prob, opts)
}

#[cfg(test)]
thread_local! {
    static EXACT_REFINE_TLA_TRACE: std::cell::RefCell<Option<Vec<Vec<String>>>> = const { std::cell::RefCell::new(None) };
}

fn warm_basis(prob: &Problem, basis: Option<&Basis>) -> Option<Vec<St>> {
    let m = prob.num_constrs();
    basis?.to_internal(m, prob.num_vars()).filter(|b| b.iter().filter(|&&s| s == St::Basic).count() == m)
}

pub(super) fn solve_exact_lp(prob: &Problem, opts: &Options) -> Result<ExactOutcome, Error> {
    // A warm start basis is checked exactly before anything else: when a change of bounds
    // or of the objective has left it optimal, its exact basic solution is the answer and
    // no simplex runs at all. Otherwise the refinement starts from it.
    let warm = warm_basis(prob, opts.warm_start.as_ref());
    if warm.is_some() {
        match solve_exact_lp_from(prob, opts, warm) {
            // a basis the refinement cannot work from must not cost the caller the solve
            Err(Error::Numerical(_)) => {}
            other => return other,
        }
    }
    solve_exact_lp_from(prob, opts, None)
}

/// Refine a rejected LP basis once, without restarting the floating solve
/// or applying decimal reinterpretation to binary model data.
pub(crate) fn recover_lp(prob: &Problem, opts: &Options, previous: &crate::Solution) -> Result<Outcome, Error> {
    let warm =
        warm_basis(prob, previous.basis()).ok_or_else(|| Error::Numerical("no usable basis for exact refinement".into()))?;
    let sol = match solve_exact_lp_from(prob, opts, Some(warm))? {
        ExactOutcome::Optimal(s) => s,
        ExactOutcome::Infeasible(_) => return Ok(Outcome::Infeasible),
        ExactOutcome::Unbounded(_) => return Ok(Outcome::Unbounded),
        ExactOutcome::Stopped(limit) => return Ok(Outcome::Stopped { limit, best: None }),
    };
    let objective = sol.objective_f64();
    let rounded =
        BigRational::from_float(objective).ok_or_else(|| Error::Numerical("exact objective outside binary64".into()))?;
    // A nearest-rounded optimum might be on the wrong side of the proof.
    let bound = if sol.neg && rounded < sol.objective {
        objective.next_up()
    } else if !sol.neg && rounded > sol.objective {
        objective.next_down()
    } else {
        objective
    };
    let x = sol.values_f64();
    let sign = if sol.neg { -1. } else { 1. };
    let mut duals: Vec<_> = sol.d.iter().map(|v| sign * v.to_f64_div(&sol.dden)).collect();
    if !bound.is_finite() || x.iter().chain(&duals).any(|v| !v.is_finite()) {
        return Err(Error::Numerical("exact solution outside binary64".into()));
    }
    let reduced_costs = duals.split_off(sol.m);
    let mut stats = previous.stats().clone();
    stats.iterations =
        stats.iterations.saturating_add(sol.stats.simplex_iterations).saturating_add(sol.stats.exact_pivots as u64);
    stats.best_bound = objective;
    Ok(Outcome::Optimal(crate::Solution {
        activities: prob.eval_activities(&x),
        pool: vec![(objective, x.clone())],
        x,
        objective,
        duals: Some(duals),
        reduced_costs: Some(reduced_costs),
        basis: Some(sol.basis),
        stats,
        certified: Some(bound),
    }))
}

fn solve_exact_lp_from(prob: &Problem, opts: &Options, warm: Option<Vec<St>>) -> Result<ExactOutcome, Error> {
    let start = Instant::now();
    let mut model = prob.clone();
    for c in &mut model.cols {
        c.integer = false;
    }
    let map_limit = |l: Limit| {
        if l == Limit::Time && opts.interrupt.as_ref().is_some_and(|i| i.is_triggered()) { Limit::Interrupted } else { l }
    };
    let mut ctx = Ctx { opts, start, stats: ExactStats::default() };
    let first = match warm {
        // nothing to solve first: the refinement starts by checking this basis
        Some(basis) => Err(basis),
        None => {
            let first = crate::solve::solve_problem(
                &model,
                &Options { warm_start: None, objective_cutoff: None, relax_integrality: true, ..opts.clone() },
            );
            ctx.stats.float_solves += 1;
            if let Ok(Outcome::Optimal(sol)) = &first {
                ctx.stats.simplex_iterations += sol.stats.iterations;
            }
            Ok(first)
        }
    };
    #[cfg(test)]
    let mut trace_lines: Option<Vec<String>> = EXACT_REFINE_TLA_TRACE.with(|t| t.borrow().is_some()).then(Vec::new);
    #[cfg(test)]
    let mut ever_had_feas = false;
    #[cfg(test)]
    let push_trace = |lines: &mut Option<Vec<String>>,
                      action: &str,
                      attempt: usize,
                      hint_name: &str,
                      known_feas: bool,
                      ever_feas: bool,
                      verified: &str,
                      status: &str| {
        if let Some(ls) = lines.as_mut() {
            ls.push(format!(
                "{{\"action\":\"{action}\",\"state\":{{\"attempt\":{attempt},\"hint\":\"{hint_name}\",\"known_feas_basis\":{known_feas},\"ever_had_feas\":{ever_feas},\"verified\":\"{verified}\",\"status\":\"{status}\"}}}}"
            ));
        }
    };
    #[cfg(test)]
    let flush_trace = |lines: Option<Vec<String>>| {
        if let Some(ls) = lines {
            EXACT_REFINE_TLA_TRACE.with(|t| t.borrow_mut().as_mut().unwrap().push(ls));
        }
    };
    let mut hint = match first {
        Err(basis) => Hint::Optimal(Some(basis)),
        Ok(Ok(Outcome::Optimal(sol))) => {
            Hint::Optimal(sol.basis.as_ref().and_then(|b| b.to_internal(model.num_constrs(), model.num_vars())))
        }
        Ok(Ok(Outcome::Infeasible)) => Hint::Infeasible,
        Ok(Ok(Outcome::Unbounded)) => Hint::Unbounded(None),
        Ok(Ok(Outcome::Stopped { limit, .. })) => {
            #[cfg(test)]
            flush_trace(trace_lines);
            return Ok(ExactOutcome::Stopped(map_limit(limit)));
        }
        Ok(Err(_)) => Hint::Optimal(None),
    };
    let m = model.num_constrs();
    let sign = if model.sense == Sense::Maximize { -1.0 } else { 1.0 };
    let mut known_feas_basis: Option<Vec<St>> = None;
    for _attempt in 0..5 {
        #[cfg(test)]
        let step_num = _attempt + 1;
        hint = match hint {
            Hint::Optimal(basis) => match ctx.refine(&model, basis.or_else(|| known_feas_basis.clone()), false)? {
                (ex, CoreOutcome::Optimal(stat, pt)) => {
                    #[cfg(test)]
                    {
                        ever_had_feas = true;
                        push_trace(
                            &mut trace_lines,
                            "StepOptimal",
                            step_num,
                            "Optimal",
                            true,
                            ever_had_feas,
                            "Optimal",
                            "Optimal",
                        );
                        flush_trace(trace_lines);
                    }
                    let obj = Ctx::objective(&ex, &pt);
                    let obj = ratio(&obj, &pt.xden);
                    let objective = if sign < 0.0 { -obj } else { obj }
                        + BigRational::from_float(model.obj_offset).expect("finite objective offset");
                    ctx.stats.solve_time = start.elapsed();
                    return Ok(ExactOutcome::Optimal(ExactSolution {
                        objective,
                        m,
                        neg: sign < 0.0,
                        x: pt.x,
                        xden: pt.xden,
                        d: pt.d,
                        dden: pt.dden,
                        basis: Basis { constrs: stat[..m].to_vec(), vars: stat[m..].to_vec() },
                        stats: ctx.stats,
                    }));
                }
                (_, CoreOutcome::Infeasible) => {
                    #[cfg(test)]
                    push_trace(
                        &mut trace_lines,
                        "StepOptimal",
                        step_num,
                        "Infeasible",
                        known_feas_basis.is_some(),
                        ever_had_feas,
                        "None",
                        "Running",
                    );
                    Hint::Infeasible
                }
                (_, CoreOutcome::Unbounded(b)) => {
                    #[cfg(test)]
                    push_trace(
                        &mut trace_lines,
                        "StepOptimal",
                        step_num,
                        "Unbounded",
                        known_feas_basis.is_some(),
                        ever_had_feas,
                        "None",
                        "Running",
                    );
                    Hint::Unbounded(b.or_else(|| known_feas_basis.clone()))
                }
                (_, CoreOutcome::Stopped(l)) => {
                    #[cfg(test)]
                    {
                        push_trace(
                            &mut trace_lines,
                            "StepOptimal",
                            step_num,
                            "Optimal",
                            known_feas_basis.is_some(),
                            ever_had_feas,
                            "None",
                            "Stopped",
                        );
                        flush_trace(trace_lines);
                    }
                    return Ok(ExactOutcome::Stopped(map_limit(l)));
                }
            },
            Hint::Infeasible => match ctx.prove_infeasible(&model)? {
                Ok(y) => {
                    #[cfg(test)]
                    {
                        push_trace(
                            &mut trace_lines,
                            "StepInfeasible",
                            step_num,
                            "Infeasible",
                            known_feas_basis.is_some(),
                            ever_had_feas,
                            "Infeasible",
                            "Infeasible",
                        );
                        flush_trace(trace_lines);
                    }
                    ctx.stats.solve_time = start.elapsed();
                    let one = BigInt::from(1);
                    return Ok(ExactOutcome::Infeasible(InfeasibilityCertificate {
                        farkas: y.iter().map(|v| ratio(v, &one)).collect(),
                        stats: ctx.stats,
                    }));
                }
                Err(Hint::Stopped(l)) => {
                    #[cfg(test)]
                    {
                        push_trace(
                            &mut trace_lines,
                            "StepInfeasible",
                            step_num,
                            "Infeasible",
                            known_feas_basis.is_some(),
                            ever_had_feas,
                            "None",
                            "Stopped",
                        );
                        flush_trace(trace_lines);
                    }
                    return Ok(ExactOutcome::Stopped(map_limit(l)));
                }
                Err(Hint::Optimal(b)) => {
                    if b.is_some() {
                        known_feas_basis.clone_from(&b);
                        #[cfg(test)]
                        {
                            ever_had_feas = true;
                        }
                    }
                    #[cfg(test)]
                    push_trace(
                        &mut trace_lines,
                        "StepInfeasible",
                        step_num,
                        "Optimal",
                        known_feas_basis.is_some(),
                        ever_had_feas,
                        "None",
                        "Running",
                    );
                    Hint::Optimal(b)
                }
                Err(h) => h,
            },
            Hint::Unbounded(feas_b) => match ctx.prove_unbounded(&model, feas_b.or_else(|| known_feas_basis.clone()))? {
                Ok((point, ray)) => {
                    #[cfg(test)]
                    {
                        ever_had_feas = true;
                        push_trace(
                            &mut trace_lines,
                            "StepUnbounded",
                            step_num,
                            "Unbounded",
                            true,
                            ever_had_feas,
                            "Unbounded",
                            "Unbounded",
                        );
                        flush_trace(trace_lines);
                    }
                    ctx.stats.solve_time = start.elapsed();
                    return Ok(ExactOutcome::Unbounded(UnboundedCertificate { point, ray, stats: ctx.stats }));
                }
                Err(Hint::Stopped(l)) => {
                    #[cfg(test)]
                    {
                        push_trace(
                            &mut trace_lines,
                            "StepUnbounded",
                            step_num,
                            "Unbounded",
                            known_feas_basis.is_some(),
                            ever_had_feas,
                            "None",
                            "Stopped",
                        );
                        flush_trace(trace_lines);
                    }
                    return Ok(ExactOutcome::Stopped(map_limit(l)));
                }
                Err(Hint::Optimal(b)) => {
                    if b.is_some() {
                        known_feas_basis.clone_from(&b);
                        #[cfg(test)]
                        {
                            ever_had_feas = true;
                        }
                    }
                    #[cfg(test)]
                    push_trace(
                        &mut trace_lines,
                        "StepUnbounded",
                        step_num,
                        "Optimal",
                        known_feas_basis.is_some(),
                        ever_had_feas,
                        "None",
                        "Running",
                    );
                    Hint::Optimal(b)
                }
                Err(Hint::Infeasible) => {
                    #[cfg(test)]
                    push_trace(
                        &mut trace_lines,
                        "StepUnbounded",
                        step_num,
                        "Infeasible",
                        known_feas_basis.is_some(),
                        ever_had_feas,
                        "None",
                        "Running",
                    );
                    Hint::Infeasible
                }
                Err(h) => h,
            },
            Hint::Stopped(l) => {
                #[cfg(test)]
                flush_trace(trace_lines);
                return Ok(ExactOutcome::Stopped(map_limit(l)));
            }
        };
    }
    #[cfg(test)]
    flush_trace(trace_lines);
    Err(Error::Numerical("exact: floating-point statuses are inconsistent".into()))
}

#[cfg(test)]
mod tla_tests {
    use super::*;

    #[test]
    fn exact_refine_trace_conforms_to_tla_spec() {
        EXACT_REFINE_TLA_TRACE.with(|t| *t.borrow_mut() = Some(Vec::new()));

        // 1. Optimal LP
        let mut m_opt = Model::new(Sense::Maximize);
        let x = m_opt.add_var(0.0.., 10.0);
        let y = m_opt.add_var(0.0.., 6.0);
        m_opt.add_constr(x + y, ..=100.0);
        m_opt.add_constr(10.0 * x + 4.0 * y, ..=600.0);
        assert!(matches!(m_opt.solve_exact(&Options::default()).unwrap(), ExactOutcome::Optimal(_)));

        // 2. Infeasible LP
        let mut m_inf = Model::new(Sense::Minimize);
        let x = m_inf.add_var(0.0..=1.0, 1.0);
        m_inf.add_constr(x, 2.0..);
        assert!(matches!(m_inf.solve_exact(&Options::default()).unwrap(), ExactOutcome::Infeasible(_)));

        // 3. Unbounded LP
        let mut m_unb = Model::new(Sense::Maximize);
        let x = m_unb.add_var(0.0.., 1.0);
        let y = m_unb.add_var(0.0.., 1.0);
        m_unb.add_constr(x - y, ..=1.0);
        assert!(matches!(m_unb.solve_exact(&Options::default()).unwrap(), ExactOutcome::Unbounded(_)));

        let traces = EXACT_REFINE_TLA_TRACE.with(|t| t.borrow_mut().take().unwrap());
        assert_eq!(traces.len(), 3, "expected 3 recorded exact refinement traces");
        for lines in &traces {
            assert!(!lines.is_empty(), "expected at least one refinement step per solve");
        }

        if std::process::Command::new("everystate").arg("--help").output().is_err() {
            return;
        }
        let spec = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("specs/ExactRefineTrace.tla");
        if !spec.exists() {
            return;
        }
        for (idx, lines) in traces.iter().enumerate() {
            let path = std::env::temp_dir().join(format!("feasible-exact-refine-trace-{}-{idx}.jsonl", std::process::id()));
            std::fs::write(&path, lines.join("\n") + "\n").unwrap();
            let out = std::process::Command::new("everystate")
                .args(["conform", "-trace"])
                .arg(&path)
                .arg(&spec)
                .output()
                .expect("failed to run everystate conform");
            let _ = std::fs::remove_file(&path);
            assert!(
                out.status.success(),
                "exact refine trace {idx} failed everystate conform (status {:?}):\nstdout: {}\nstderr: {}",
                out.status.code(),
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
        }
    }
}
