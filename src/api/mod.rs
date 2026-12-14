//! Public solve entry points. Only this layer may request exact recovery.
//! The exact solver itself uses the floating engine directly.
#[cfg(feature = "exact")]
mod certificate;
mod iis;
mod solver;
pub use iis::{Iis, IisMember};
pub use solver::Solver;

use crate::model::Model;
use crate::presolve::mip as mip_presolve;
use crate::problem::Problem;
#[cfg(any(test, feature = "exact"))]
use crate::solution::Limit;
use crate::solution::{Error, Options, Outcome, Residuals, Solution};
use crate::solve::{dual_limit, solve_problem, solve_with_residuals};
#[cfg(feature = "exact")]
use crate::time::Instant;

impl Model {
    /// Solve the model (LP, QP, MIP, or MIQP).
    ///
    /// With the `exact` feature, a continuous LP optimum that fails final
    /// verification can be refined from its basis using rational arithmetic.
    /// This requires an available basis and no explicit iteration limit.
    /// The rounded result must pass the floating checks again.
    ///
    /// Returns `Err` on unrecoverable numerical failure, and for a
    /// [`warm_start`](Options::warm_start) basis that does not have the dimensions of
    /// the model; infeasibility, unboundedness and limits are reported through
    /// [`Outcome`].
    pub fn solve(&self, opts: &Options) -> Result<Outcome, Error> {
        if let Some(basis) = &opts.warm_start {
            basis.check_dimensions(self.num_constrs(), self.num_vars())?;
        }
        #[cfg(any(test, debug_assertions))]
        if opts.internal.debug_x.is_none()
            && let Some(path) = std::env::var_os("FEASIBLE_DEBUG_SOLUTION")
            && let Ok(text) = std::fs::read_to_string(path)
        {
            let mut x = vec![0.0; self.num_vars()];
            for line in text.lines() {
                let mut it = line.split_whitespace();
                if let (Some(name), Some(v), None) = (it.next(), it.next(), it.next())
                    && let (Some(var), Ok(v)) = (self.var_by_name(name), v.parse::<f64>())
                {
                    x[var.index()] = v;
                }
            }
            eprintln!("debug solution loaded ({} columns)", x.len());
            let mut o = opts.clone();
            o.internal.debug_x = Some(x);
            return checked(&self.prob, opts, solve_problem(&self.prob, &o)?);
        }
        let prob = &self.prob;
        let work = if !opts.relax_integrality && prob.has_integers() && !prob.has_extensions() && !prob.has_quadratic() {
            match mip_presolve::integer_units(prob) {
                Ok(work) => work,
                Err(()) => return Ok(Outcome::Infeasible),
            }
        } else {
            None
        };
        let Some(work) = work else {
            let (out, residuals) = solve_with_residuals(prob, opts)?;
            return checked_with_residuals(prob, opts, out, residuals);
        };
        let mut out = solve_problem(&work, opts)?;
        if let Outcome::Optimal(sol) | Outcome::Stopped { best: Some(sol), .. } = &mut out {
            sol.activities = prob.eval_activities(&sol.x);
        }
        checked(prob, opts, out)
    }

    /// Compute objective-coefficient and constraint-RHS stability intervals for
    /// an optimal LP [`Solution`] carrying a simplex [`crate::Basis`].
    pub fn sensitivity(&self, sol: &Solution) -> Result<crate::lp::sensitivity::Sensitivity, Error> {
        crate::lp::sensitivity::compute_sensitivity(&self.prob, sol)
    }
}

/// Two individually small residuals can hide a large violation after
/// eliminating a variable. For each column, try the largest required
/// correction in either direction against every opposing row side.
/// This is a linear-time screen, not a proof of feasibility.
fn check_implied_rows(prob: &Problem, sums: &[crate::accum::Sum], tol: f64) -> Result<(), Error> {
    use crate::accum::Sum;
    let mut norm = vec![0f64; prob.rows.len()];
    for col in &prob.cols {
        for &(i, a) in &col.coefs {
            norm[i] = norm[i].max(a.abs());
        }
    }
    let mut residuals = Vec::with_capacity(prob.rows.len());
    for (i, row) in prob.rows.iter().enumerate() {
        let diff = row.correction(&sums[i]);
        let side = if diff > 0. { row.lb } else { row.ub };
        // Apply the same tolerance to the row divided by its largest
        // coefficient. A change of units cannot erase a restriction.
        if diff != 0. && diff.abs() > tol * norm[i] + tol * side.abs() {
            return Err(Error::Numerical(format!("row {i} fails after normalization")));
        }
        residuals.push((diff, side));
    }
    for (j, col) in prob.cols.iter().enumerate() {
        if col.coefs.len() < 2 {
            continue;
        }
        let mut corrections = [None, None];
        for &(i, a) in &col.coefs {
            let (diff, bound) = residuals[i];
            if diff == 0. {
                continue;
            }
            let step = diff / a;
            let slot = &mut corrections[usize::from(step > 0.)];
            if slot.is_none_or(|(prev, ..): (f64, usize, f64, f64)| step.abs() > prev) {
                *slot = Some((step.abs(), i, a, bound));
            }
        }
        for (dir, source) in corrections.into_iter().enumerate() {
            let Some((step, i, a, side)) = source else { continue };
            for &(k, b) in &col.coefs {
                if i == k || step * b.abs() <= tol {
                    continue;
                }
                let upper = (b > 0.) == (dir == 1);
                let row = &prob.rows[k];
                let bound = if upper { row.ub } else { row.lb };
                if !bound.is_finite() {
                    continue;
                }
                // Evaluate |a| times the implied row without dividing by a.
                let scale = -a.signum() * b;
                let mut rhs = Sum::default();
                rhs.product(a.abs(), bound);
                rhs.product(scale, side);
                let mut act = sums[k].clone();
                act.scale(a.abs());
                let mut other = sums[i].clone();
                other.scale(scale);
                act.merge(other);
                // The difference of the scaled row norms is a lower
                // bound on the norm of the combination. A huge multiplier
                // alone need not mean the constraints nearly cancel.
                let mut allowed = Sum::default();
                allowed.product(a.abs(), norm[k]);
                allowed.product(-b.abs(), norm[i]);
                allowed.scale(allowed.value().signum());
                allowed.add(a.abs());
                let mut magnitude = rhs.clone();
                magnitude.scale(rhs.value().signum());
                allowed.merge(magnitude);
                allowed.scale(-tol);
                rhs.scale(-1.);
                act.merge(rhs);
                if !upper {
                    act.scale(-1.);
                }
                act.merge(allowed);
                if act.value() > 0. {
                    return Err(Error::Numerical(format!(
                        "rows {i} and {k} imply a violated constraint after eliminating column {j}"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn check_answer(
    prob: &Problem,
    sol: &Solution,
    opts: &Options,
    optimal: bool,
    residuals: Option<Residuals>,
) -> Result<(), Error> {
    let Residuals { sums, violations: v, dual_sign } =
        residuals.unwrap_or_else(|| Residuals::measure(prob, sol, opts.relax_integrality));
    let feas = CHECK_FEAS * opts.primal_tol.max(1e-12);
    let mut score = (v.bound_rel / feas).max(v.constr_rel / feas);
    if let Some(iv) = v.integrality {
        score = score.max(iv / (CHECK_INT * opts.int_tol.max(1e-12)));
    }
    let obj = prob.eval_objective(sol.values());
    let obj_err = (obj - sol.objective).abs() / (1.0 + obj.abs());
    if !(obj_err <= CHECK_OBJ) {
        score = score.max(obj_err / CHECK_OBJ).max(if obj_err.is_nan() { f64::INFINITY } else { 0.0 });
    }
    if std::env::var_os("FEASIBLE_CHECK_LOG").is_some() {
        let kind = if optimal { "optimal" } else { "stopped" };
        eprintln!("check {kind} {score:.3e}");
    }
    if !(score <= 1.) {
        return Err(Error::Numerical(format!(
            "the solution found does not hold in the model's units (bound {:.1e}, row {:.1e}, integrality {:.1e})",
            v.bound,
            v.constr,
            v.integrality.unwrap_or(0.)
        )));
    }
    if optimal
        && !prob.has_quadratic()
        && !prob.has_extensions()
        && (opts.relax_integrality || !prob.has_integers())
        && let Some(d) = v.dual
    {
        let limit = dual_limit(prob, sol, opts);
        if d > limit {
            return Err(Error::Numerical(format!("LP dual violation {d:.3e} after cleanup")));
        }
        if dual_sign && sol.certified_bound().is_none_or(|b| (b - sol.objective).abs() > limit) {
            return Err(Error::Numerical(
                "an improving reduced cost has no finite variable bound or tight objective certificate".into(),
            ));
        }
    }
    if v.constr > 0. {
        check_implied_rows(prob, &sums, feas)?;
    }
    Ok(())
}

/// Allowed relative violation of a bound or row, as a multiple of `primal_tol`.
const CHECK_FEAS: f64 = 1e3;
/// Allowed distance to an integer, as a multiple of `int_tol`.
const CHECK_INT: f64 = 1e2;
/// Allowed relative difference between the reported objective and the point's.
const CHECK_OBJ: f64 = 1e-6;

/// The last check before an answer leaves the library: an optimal point must hold
/// in the model's own units, or the solve fails with [`Error::Numerical`]; a best
/// point returned at a limit that does not hold is dropped.
fn checked(prob: &Problem, opts: &Options, out: Outcome) -> Result<Outcome, Error> {
    checked_with_residuals(prob, opts, out, None)
}

fn checked_with_residuals(prob: &Problem, opts: &Options, out: Outcome, residuals: Option<Residuals>) -> Result<Outcome, Error> {
    match out {
        Outcome::Optimal(sol) => {
            #[cfg(feature = "exact")]
            let start = Instant::now();
            let Err(error) = check_answer(prob, &sol, opts, true, residuals) else {
                return Ok(Outcome::Optimal(sol));
            };
            // The exact refiner caps its individual solves, not aggregate
            // iterations, so never start it under a caller's iteration cap.
            #[cfg(feature = "exact")]
            if sol.basis().is_some()
                && opts.iteration_limit.is_none()
                && !prob.has_quadratic()
                && !prob.has_extensions()
                && (!prob.has_integers() || opts.relax_integrality)
            {
                let mut retry = opts.clone();
                retry.time_limit = opts.time_limit.map(|t| t.saturating_sub(sol.stats.solve_time + start.elapsed()));
                if retry.time_limit.is_some_and(|t| t.is_zero()) || opts.interrupt.as_ref().is_some_and(|i| i.is_triggered()) {
                    return Ok(opts.surface_interrupt(Outcome::Stopped { limit: Limit::Time, best: None }));
                }
                let mut out = crate::exact::recover_lp(prob, &retry, &sol)?;
                if let Outcome::Optimal(ref recovered) = out {
                    check_answer(prob, recovered, opts, true, None)?;
                }
                let elapsed = sol.stats.solve_time + start.elapsed();
                if opts.time_limit.is_some_and(|t| elapsed >= t) || opts.interrupt.as_ref().is_some_and(|i| i.is_triggered()) {
                    return Ok(opts.surface_interrupt(Outcome::Stopped { limit: Limit::Time, best: None }));
                }
                if let Outcome::Optimal(ref mut recovered) = out {
                    recovered.stats.solve_time = elapsed;
                }
                return Ok(out);
            }
            Err(error)
        }
        Outcome::Stopped { limit, best: Some(sol) } => {
            let best = check_answer(prob, &sol, opts, false, None).is_ok().then_some(sol);
            Ok(Outcome::Stopped { limit, best })
        }
        other => Ok(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LinExpr, Sense, Stats};
    #[cfg(feature = "exact")]
    #[test]
    fn recovery_respects_the_original_limits() {
        let mut m = Model::new(Sense::Minimize);
        let x = m.add_var(0.0..=2., 1.);
        m.add_constr(x, 1.0);
        let mut bad = m.solve(&Options::default().presolve(false)).unwrap().into_optimal().unwrap();
        assert!(bad.basis().is_some());
        bad.x[0] = 0.;
        bad.stats.solve_time = std::time::Duration::from_secs(1);
        let verify = |opts: Options| checked(&m.prob, &opts, Outcome::Optimal(bad.clone()));
        assert!(matches!(
            verify(Options::default().time_limit(std::time::Duration::from_millis(500))),
            Ok(Outcome::Stopped { limit: Limit::Time, best: None })
        ));
        let interrupt = crate::Interrupt::new();
        interrupt.trigger();
        assert!(matches!(
            verify(Options::default().interrupt(&interrupt)),
            Ok(Outcome::Stopped { limit: Limit::Interrupted, best: None })
        ));
        assert!(matches!(verify(Options::default().iteration_limit(100)), Err(Error::Numerical(_))));
        assert_eq!(verify(Options::default()).unwrap().into_optimal().unwrap()[x], 1.);
    }

    /// The last check lets a point that holds through, fails an optimal one that
    /// does not, and drops a best point at a limit that does not.
    #[test]
    fn answers_that_do_not_hold_are_refused() {
        let mut m = Model::new(Sense::Minimize);
        let x = m.add_var(0.0..=10.0, 1.0);
        let y = m.add_var(0.0..=10.0, 1.0);
        let mut e = LinExpr::new();
        e.add_term(x, 1.0);
        e.add_term(y, 1.0);
        m.add_constr(e, 4.0..);
        let opts = Options::default();
        let point = |v: [f64; 2], objective: f64| Solution {
            objective,
            x: v.to_vec(),
            activities: vec![v[0] + v[1]],
            duals: None,
            reduced_costs: None,
            basis: None,
            stats: Stats::default(),
            certified: None,
            pool: Vec::new(),
        };
        let good = point([1.0, 3.0], 4.0);
        assert!(matches!(checked(&m.prob, &opts, Outcome::Optimal(good)), Ok(Outcome::Optimal(_))));
        // the row x + y >= 4 is violated by 1
        let short = point([1.0, 2.0], 3.0);
        assert!(matches!(checked(&m.prob, &opts, Outcome::Optimal(short.clone())), Err(Error::Numerical(_))));
        let stopped = checked(&m.prob, &opts, Outcome::Stopped { limit: Limit::Time, best: Some(short) });
        assert!(matches!(stopped, Ok(Outcome::Stopped { best: None, .. })));
        // a bound is violated
        let outside = point([-1.0, 5.0], 4.0);
        assert!(checked(&m.prob, &opts, Outcome::Optimal(outside)).is_err());
        // the point holds but the objective reported is not its own
        let wrong_obj = point([1.0, 3.0], 3.5);
        assert!(checked(&m.prob, &opts, Outcome::Optimal(wrong_obj)).is_err());
        // within the tolerance it still holds
        let close = point([1.0, 3.0 - 1e-9], 4.0 - 1e-9);
        assert!(checked(&m.prob, &opts, Outcome::Optimal(close)).is_ok());
    }
}
