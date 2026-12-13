//! A solver that stays alive across solves of one linear program.

use std::sync::Arc;

use super::checked;
use crate::lp::{Engine, LpData, LpStatus, LuFactor, Stop};
use crate::model::{IntoBounds, Model, Var};
use crate::problem::Problem;
use crate::solution::{Basis, BasisStatus, Error, Limit, Options, Outcome, Stats};
use crate::solve::{lp_needs_cleanup, lp_params, lp_solution, solve_problem, try_unscaled_lp_cleanup};
use crate::time::Instant;

/// A linear program held ready to be solved again and again.
///
/// [`Model::solve`] starts from the model description on every call. A `Solver` is for
/// the workload where one matrix is solved many times with small changes in between: it
/// builds and scales the program once, and each [`resolve`](Solver::resolve) continues
/// the simplex from the basis and the factorization the last one ended with.
///
/// The solver works on its own copy of the model, which is left as it was. What may
/// change between solves is the objective ([`set_obj`](Solver::set_obj)) and the
/// bounds of variables ([`set_bounds`](Solver::set_bounds)). The constraints and the
/// sense are fixed when the solver is made; to optimize the other way, negate the
/// coefficients.
///
/// ```
/// use feasible::{Model, Options, Sense};
///
/// let mut m = Model::new(Sense::Maximize);
/// let x = m.add_var(0.0..=4.0, 1.0);
/// let y = m.add_var(0.0..=4.0, 0.0);
/// m.add_constr(x + y, ..=6.0);
///
/// let mut s = m.solver(&Options::default())?;
/// let first = s.resolve()?.into_optimal().unwrap();
/// assert_eq!(first.objective(), 4.0);
///
/// // another objective on the same program
/// s.set_obj(x, 0.0);
/// s.set_obj(y, 1.0);
/// assert_eq!(s.resolve()?.into_optimal().unwrap().objective(), 4.0);
///
/// // take a variable out, then put it back
/// s.set_bounds(y, (0.0, 0.0));
/// assert_eq!(s.resolve()?.into_optimal().unwrap().objective(), 0.0);
/// s.set_bounds(y, 0.0..=4.0);
/// assert_eq!(s.resolve()?.into_optimal().unwrap().objective(), 4.0);
/// # Ok::<(), feasible::Error>(())
/// ```
///
/// # What it does not do
///
/// - No presolve: the program is solved as it stands, so that the basis of one solve is
///   the basis of the next. A program that presolve shrinks a great deal may solve
///   faster cold through [`Model::solve`] than warm through a `Solver`.
/// - Always the simplex (dual after a change of bounds, primal after a change of the
///   objective alone); [`Options::method`] and [`Options::concurrent`] are not used. The
///   tolerances, limits, seed and interrupt handle of the options are.
/// - Linear programs only.
///
/// If the simplex fails numerically on a solve, that solve is done again from scratch
/// through [`Model::solve`], and the solver carries on from its result.
pub struct Solver {
    /// The caller's program with every edit applied: what `resolve` solves.
    prob: Problem,
    opts: Options,
    data: Arc<LpData>,
    eng: Engine<'static, LuFactor>,
    /// Column bounds and costs in the engine's scaled space.
    col_lb: Vec<f64>,
    col_ub: Vec<f64>,
    col_cost: Vec<f64>,
    /// A basis to start the next solve from in place of the engine's own.
    start_basis: Option<Vec<BasisStatus>>,
}

impl Model {
    /// A [`Solver`] for this model: a copy of it that can be solved repeatedly, with
    /// changes to the objective and to variable bounds between solves.
    ///
    /// The model must be a linear program. `opts` apply to every solve; a
    /// [warm start](Options::warm_start) in them is used for the first.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] if the model has integer variables, a quadratic objective,
    /// or quadratic, indicator or SOS constraints. [`Error::InvalidModel`] if
    /// [`Options::warm_start`] holds a basis that does not have the model's dimensions.
    pub fn solver(&self, opts: &Options) -> Result<Solver, Error> {
        let prob = &self.prob;
        if prob.has_integers() || prob.has_quadratic() || prob.has_extensions() {
            return Err(Error::Unsupported("a Solver takes linear programs only".into()));
        }
        if let Some(basis) = &opts.warm_start {
            basis.check_dimensions(prob.num_constrs(), prob.num_vars())?;
        }
        let data = Arc::new(LpData::from_model_scaled(prob));
        let (m, n) = (data.m, data.n);
        let eng = Engine::new_resolving(Arc::clone(&data), &lp_params(opts, Instant::now()), LuFactor::new());
        let start_basis = opts.warm_start.as_ref().and_then(|b| b.to_internal(m, n));
        Ok(Solver {
            prob: prob.clone(),
            opts: Options { warm_start: None, ..opts.clone() },
            col_lb: data.lb[m..].to_vec(),
            col_ub: data.ub[m..].to_vec(),
            col_cost: data.c[m..].to_vec(),
            data,
            eng,
            start_basis,
        })
    }
}

impl Solver {
    /// Set the objective coefficient of `v` for the solves that follow.
    ///
    /// # Panics
    ///
    /// If `coef` is not finite.
    pub fn set_obj(&mut self, v: Var, coef: f64) {
        self.prob.set_obj(v, coef);
        let j = v.index();
        // internal costs are for minimization, of the scaled variable `x_j / s_j`
        self.col_cost[j] = self.data.sign * coef * self.data.col_scale[j];
    }

    /// Set the bounds of `v` for the solves that follow.
    ///
    /// # Panics
    ///
    /// If the bounds are invalid, as for [`Model::set_bounds`].
    pub fn set_bounds(&mut self, v: Var, bounds: impl IntoBounds) {
        self.prob.set_bounds(v, bounds);
        let j = v.index();
        let (lb, ub) = self.prob.bounds(v);
        self.col_lb[j] = lb / self.data.col_scale[j];
        self.col_ub[j] = ub / self.data.col_scale[j];
    }

    /// Start the next solve from `basis` rather than from where the last one ended.
    ///
    /// Each solve normally continues from the optimum of the one before. When the solves
    /// are variations on one reference point rather than a chain, such as one objective
    /// after another on a face whose basis is known, that reference basis is the closer
    /// start: set it before each [`resolve`](Solver::resolve).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidModel`] if the basis is not one of this model: its sizes differ
    /// from the numbers of constraints and variables.
    pub fn set_basis(&mut self, basis: &Basis) -> Result<(), Error> {
        basis.check_dimensions(self.data.m, self.data.n)?;
        self.start_basis = basis.to_internal(self.data.m, self.data.n);
        Ok(())
    }

    /// The objective coefficient of `v` as it now stands.
    pub fn obj(&self, v: Var) -> f64 {
        self.prob.obj(v)
    }

    /// The bounds of `v` as they now stand.
    pub fn bounds(&self, v: Var) -> (f64, f64) {
        self.prob.bounds(v)
    }

    /// Solve the program as it now stands.
    ///
    /// The first call solves from the [warm start](Options::warm_start) given when the
    /// solver was made, or from scratch. Every later call continues from where the last
    /// one ended. Limits of the options count for each call on its own.
    ///
    /// # Errors
    ///
    /// [`Error::Numerical`] if neither the kept simplex nor a solve from scratch could
    /// settle the program.
    pub fn resolve(&mut self) -> Result<Outcome, Error> {
        let start = Instant::now();
        let params = lp_params(&self.opts, start);
        self.eng.set_deadline(params.deadline);
        let basis = self.start_basis.take();
        self.eng.set_col_costs(&self.col_cost);
        let run = self.eng.resolve(&self.col_lb, &self.col_ub, basis.as_deref(), f64::INFINITY, params.iteration_limit);
        let status = match run {
            Ok(status) => status,
            Err(Stop::IterationLimit) => LpStatus::IterationLimit,
            Err(Stop::TimeLimit) => LpStatus::TimeLimit,
            Err(Stop::Numerical) => return self.solve_afresh(start),
        };
        let prob = &self.prob;
        let out = match status {
            LpStatus::Optimal => {
                let res = self.eng.result(status);
                let stats = Stats { iterations: res.iterations, nodes: 0, solve_time: start.elapsed(), best_bound: f64::NAN };
                let mut sol = lp_solution(prob, &self.data, &res, stats);
                if lp_needs_cleanup(prob, &sol, &self.opts)
                    && let Some(clean) = try_unscaled_lp_cleanup(prob, &res.stat, &params, start, &sol, &self.opts)
                {
                    sol = clean;
                }
                sol.stats.best_bound = sol.objective;
                Outcome::Optimal(sol)
            }
            LpStatus::Infeasible => Outcome::Infeasible,
            LpStatus::Unbounded => Outcome::Unbounded,
            LpStatus::IterationLimit => Outcome::Stopped { limit: Limit::Iterations, best: None },
            LpStatus::TimeLimit | LpStatus::Cutoff => Outcome::Stopped { limit: Limit::Time, best: None },
        };
        checked(prob, &self.opts, self.opts.surface_interrupt(out))
    }

    /// The kept simplex failed: solve the program from scratch, with presolve and the
    /// retries of [`Model::solve`], and start the next solve from a fresh engine and the
    /// basis this one found.
    fn solve_afresh(&mut self, start: Instant) -> Result<Outcome, Error> {
        let params = lp_params(&self.opts, start);
        self.eng = Engine::new_resolving(Arc::clone(&self.data), &params, LuFactor::new());
        let out = checked(&self.prob, &self.opts, solve_problem(&self.prob, &self.opts)?)?;
        if let Outcome::Optimal(sol) = &out {
            self.start_basis = sol.basis().and_then(|b| b.to_internal(self.data.m, self.data.n));
        }
        Ok(out)
    }
}
