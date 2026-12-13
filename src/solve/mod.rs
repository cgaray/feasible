//! Top-level solve entry point.

use crate::time::Instant;

use crate::lp::certify;
use crate::lp::{Engine, LpData, LpParams, LpResult, LpStatus, LuFactor, solve_lp};
use crate::mip;
use crate::model::Model;
use crate::presolve;
use crate::presolve::mip as mip_presolve;
use crate::problem::Problem;
use crate::solution::{Basis, Error, Internal, Limit, ObjTransform, Options, Outcome, Solution, Stats};

mod solver;

pub use solver::Solver;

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
        let mut out = solve_problem(work.as_ref().unwrap_or(prob), opts)?;
        if work.is_some()
            && let Outcome::Optimal(sol) | Outcome::Stopped { best: Some(sol), .. } = &mut out
        {
            sol.activities = prob.eval_activities(&sol.x);
        }
        checked(prob, opts, out)
    }

    /// Compute objective-coefficient and constraint-RHS stability intervals for
    /// an optimal LP [`Solution`] carrying a simplex [`Basis`].
    pub fn sensitivity(&self, sol: &Solution) -> Result<crate::lp::sensitivity::Sensitivity, Error> {
        crate::lp::sensitivity::compute_sensitivity(&self.prob, sol)
    }
}

impl Options {
    /// A stop requested through the interrupt handle comes out of the algorithms as a
    /// time limit: report it as what it was.
    pub(crate) fn surface_interrupt(&self, out: Outcome) -> Outcome {
        match out {
            Outcome::Stopped { limit: Limit::Time, best } if self.interrupt.as_ref().is_some_and(|i| i.is_triggered()) => {
                Outcome::Stopped { limit: Limit::Interrupted, best }
            }
            other => other,
        }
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

fn check_answer(prob: &Problem, sol: &Solution, opts: &Options, optimal: bool) -> Result<(), Error> {
    let sums = prob.activity_sums(sol.values());
    let (v, dual_sign) = crate::Violations::with_activities(prob, sol, opts.relax_integrality, &sums);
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
pub(crate) fn checked(prob: &Problem, opts: &Options, out: Outcome) -> Result<Outcome, Error> {
    match out {
        Outcome::Optimal(sol) => {
            #[cfg(feature = "exact")]
            let start = Instant::now();
            let Err(error) = check_answer(prob, &sol, opts, true) else {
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
                    check_answer(prob, recovered, opts, true)?;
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
            let best = check_answer(prob, &sol, opts, false).is_ok().then_some(sol);
            Ok(Outcome::Stopped { limit, best })
        }
        other => Ok(other),
    }
}

pub(crate) fn solve_problem(prob: &Problem, opts: &Options) -> Result<Outcome, Error> {
    let out = if opts.progress.is_some() && opts.internal.started.is_none() {
        let mut o = opts.clone();
        o.internal.started = Some(Instant::now());
        solve_impl(prob, &o)?
    } else {
        solve_impl(prob, opts)?
    };
    let out = opts.surface_interrupt(out);
    #[cfg(any(test, debug_assertions))]
    if let Some(dx) = opts.internal.debug_x.as_deref() {
        verify_debug_outcome(prob, dx, opts, &out);
    }
    Ok(out)
}

fn solve_impl(prob: &Problem, opts: &Options) -> Result<Outcome, Error> {
    if prob.has_extensions() {
        return crate::qp::qcp::solve_extended(prob, opts, &solve_problem);
    }
    if prob.has_quadratic() {
        return crate::qp::solve_qp(prob, opts, &solve_problem);
    }
    // the relaxation of a MIP is an LP: without the integer flags, which
    // presolve would otherwise use to round bounds
    if opts.relax_integrality && prob.has_integers() {
        let mut lp = prob.clone();
        for col in &mut lp.cols {
            col.integer = false;
        }
        return solve_impl(&lp, opts);
    }
    let threads = crate::time::worker_threads(opts.threads, 16);
    let is_lp = !prob.has_integers() || opts.relax_integrality;
    let valid_warm = is_lp
        && opts.warm_start.as_ref().is_some_and(|b| b.constrs.len() == prob.num_constrs() && b.vars.len() == prob.num_vars());
    if !is_lp
        && opts.pool_limit <= 1
        && opts.mip_start.is_none()
        && opts.objective_cutoff.is_none()
        && opts.internal.tree.is_none()
        && opts.internal.master.allows_linear_dual_reductions()
        && is_network_tu(prob)
    {
        if opts.verbose {
            eprintln!("mip: totally unimodular (network) matrix detected; solving via LP relaxation");
        }
        let lp_opts = Options { relax_integrality: true, ..opts.clone() };
        match solve_problem(prob, &lp_opts)? {
            Outcome::Optimal(mut sol) => {
                let integral =
                    prob.cols.iter().enumerate().all(|(j, c)| !c.integer || (sol.x[j] - sol.x[j].round()).abs() <= opts.int_tol);
                if integral {
                    for (j, c) in prob.cols.iter().enumerate() {
                        if c.integer {
                            sol.x[j] = sol.x[j].round();
                        }
                    }
                    sol.objective = prob.eval_objective(&sol.x);
                    sol.activities = prob.eval_activities(&sol.x);
                    sol.duals = None;
                    sol.reduced_costs = None;
                    sol.basis = None;
                    sol.certified = None;
                    sol.stats.best_bound = sol.objective;
                    return Ok(Outcome::Optimal(sol));
                }
            }
            Outcome::Infeasible => return Ok(Outcome::Infeasible),
            Outcome::Unbounded => return Ok(Outcome::Unbounded),
            Outcome::Stopped { limit, best: _ } => return Ok(Outcome::Stopped { limit, best: None }),
        }
    }
    if !is_lp && let Some(start) = opts.mip_start.as_ref() {
        return solve_from_start(prob, start, opts);
    }
    if opts.presolve && (!valid_warm || opts.presolve_warm_start) && (is_lp || opts.pool_limit <= 1) {
        let start = Instant::now();
        let remaining = || opts.time_limit.map(|t| t.saturating_sub(start.elapsed()));
        if is_lp {
            let pre = presolve::presolve(prob, opts.time_limit.and_then(|t| start.checked_add(t)));
            let sub = Options { presolve: false, time_limit: remaining(), ..opts.clone() };
            if opts.verbose {
                match &pre {
                    Some(p) => eprintln!(
                        "presolve: {} rows, {} columns, {} non-zeros -> {} rows, {} columns, {} non-zeros",
                        prob.num_constrs(),
                        prob.num_vars(),
                        prob.num_nonzeros(),
                        p.model.num_constrs(),
                        p.model.num_vars(),
                        p.model.num_nonzeros()
                    ),
                    None => eprintln!("presolve: no reductions"),
                }
            }
            if let Some(pre) = pre {
                let mut sub = sub;
                // the warm basis is one of the original model, so it only reaches the reduced
                // solve projected onto it; where it does not project, the reduced solve starts
                // from the logical basis, as it does with no warm start at all
                sub.warm_start = opts
                    .warm_start
                    .as_ref()
                    .and_then(|b| pre.project_basis(&b.constrs, &b.vars))
                    .map(|(constrs, vars)| Basis { constrs, vars });
                if let Some(dx) = sub.internal.debug_x.as_deref() {
                    sub.internal.debug_x = pre.project_debug_solution(dx);
                }
                let restore = |sol: Solution| {
                    let r = pre.postsolve(
                        prob,
                        &sol.x,
                        sol.duals.as_deref(),
                        sol.basis.as_ref().map(|b| (&b.constrs[..], &b.vars[..])),
                    );
                    let mut stats = sol.stats.clone();
                    stats.solve_time = start.elapsed();
                    let objective = prob.eval_objective(&r.x);
                    let pool = vec![(objective, r.x.clone())];
                    Solution {
                        objective,
                        activities: prob.eval_activities(&r.x),
                        x: r.x,
                        certified: r.duals.as_deref().map(|y| certify::safe_dual_bound(prob, y)).filter(|b| b.is_finite()),
                        duals: r.duals,
                        reduced_costs: r.reduced_costs,
                        basis: r.basis.map(|(constrs, vars)| Basis { constrs, vars }),
                        stats,
                        pool,
                    }
                };
                match solve_problem(&pre.model, &sub) {
                    Ok(Outcome::Optimal(sol)) => {
                        let sol = restore(sol);
                        if lp_needs_cleanup(prob, &sol, opts)
                            && opts.internal.interrupt.is_none()
                            && remaining().is_none_or(|t| !t.is_zero())
                        {
                            let clean_opts = Options {
                                presolve: false,
                                concurrent: false,
                                warm_start: sol.basis.clone(),
                                time_limit: remaining(),
                                ..opts.clone()
                            };
                            if let Ok(Outcome::Optimal(mut csol)) = solve_problem(prob, &clean_opts)
                                && lp_viol_score(prob, &csol, opts) < lp_viol_score(prob, &sol, opts)
                            {
                                csol.stats.iterations += sol.stats.iterations;
                                csol.stats.solve_time = start.elapsed();
                                return Ok(Outcome::Optimal(csol));
                            }
                        }
                        return Ok(Outcome::Optimal(sol));
                    }
                    Ok(Outcome::Stopped { limit, best }) => {
                        return Ok(Outcome::Stopped { limit, best: best.map(restore) });
                    }
                    Ok(other) => return Ok(other),
                    Err(e) if opts.internal.interrupt.is_some() => return Err(e),
                    // numerical trouble on the reduced model: solve the original
                    Err(_) => return solve_problem(prob, &Options { presolve: false, time_limit: remaining(), ..opts.clone() }),
                }
            }
        } else {
            // Alternating MIP <-> LP presolve loop: LP eliminations/aggregations/
            // sparsifications expose new integer-rounding, GCD, coefficient-
            // tightening, dual-fixing, and probing reductions, and vice versa.
            const MAX_OUTER_ROUNDS: usize = 3;
            let pre_deadline = opts.time_limit.and_then(|t| start.checked_add(t / 10));
            let mut cur_owned: Option<Problem> = None;
            let mut pre_stack: Vec<presolve::Presolved> = Vec::new();
            let mut mip_stats = mip_presolve::MipPresolveStats::default();
            let mut any_mip = false;
            let mut cur_debug_x = opts.internal.debug_x.clone();
            for outer in 0..MAX_OUTER_ROUNDS {
                if outer > 0 && pre_deadline.is_some_and(|d| Instant::now() >= d) {
                    break;
                }
                let cur_ref = cur_owned.as_ref().unwrap_or(prob);
                if !cur_ref.has_integers() {
                    break;
                }
                let probe_work = if outer == 0 { 30_000_000 } else { 7_500_000 };
                let mip_changed = match mip_presolve::presolve_with_budget(cur_ref, pre_deadline, probe_work) {
                    mip_presolve::MipPresolve::Reduced(m, st) => {
                        if st.dual_fixed > 0 {
                            // Dual-fixing may select an alternative optimal face away from `cur_debug_x`.
                            if let Some(dx) = cur_debug_x.as_deref()
                                && !debug_point_feasible(&m, dx, opts.int_tol)
                            {
                                cur_debug_x = None;
                            }
                        }
                        #[cfg(any(test, debug_assertions))]
                        if let Some(dx) = cur_debug_x.as_deref()
                            && debug_point_feasible(cur_ref, dx, opts.int_tol)
                        {
                            assert!(
                                debug_point_feasible(&m, dx, opts.int_tol),
                                "DEBUG SOLUTION CUT OFF by MIP presolve (round {outer})"
                            );
                        }
                        mip_stats.bounds += st.bounds;
                        mip_stats.coefs += st.coefs;
                        mip_stats.dual_fixed += st.dual_fixed;
                        mip_stats.probed += st.probed;
                        cur_owned = Some(*m);
                        any_mip = true;
                        true
                    }
                    mip_presolve::MipPresolve::Infeasible if opts.internal.tree.is_none() => {
                        #[cfg(any(test, debug_assertions))]
                        if let Some(dx) = cur_debug_x.as_deref() {
                            assert!(
                                !debug_point_feasible(cur_ref, dx, opts.int_tol),
                                "DEBUG SOLUTION REJECTED AS INFEASIBLE by MIP presolve"
                            );
                        }
                        if opts.verbose {
                            eprintln!("mip presolve: infeasible");
                        }
                        return Ok(Outcome::Infeasible);
                    }
                    _ => false,
                };
                if outer > 0 && !mip_changed {
                    break;
                }
                let base_ref = cur_owned.as_ref().unwrap_or(prob);
                if let Some(mut pre) = presolve::presolve(base_ref, pre_deadline) {
                    if let Some(dx) = cur_debug_x.as_deref() {
                        cur_debug_x = pre.project_debug_solution(dx);
                    }
                    let next = std::mem::replace(&mut pre.model, Problem::new(prob.sense));
                    cur_owned = Some(next);
                    pre_stack.push(pre);
                } else {
                    break;
                }
            }
            if any_mip && opts.verbose {
                eprintln!("mip presolve: {mip_stats:?}");
            }
            if let Some(reduced) = cur_owned {
                if opts.verbose {
                    eprintln!(
                        "presolve: {} rows, {} columns, {} non-zeros -> {} rows, {} columns, {} non-zeros ({} rounds)",
                        prob.num_constrs(),
                        prob.num_vars(),
                        prob.num_nonzeros(),
                        reduced.num_constrs(),
                        reduced.num_vars(),
                        reduced.num_nonzeros(),
                        pre_stack.len().max(1),
                    );
                }
                let mut sub = Options { presolve: false, time_limit: remaining(), ..opts.clone() };
                sub.internal.debug_x = cur_debug_x;
                let restore = |sol: Solution| {
                    let mut x = sol.x;
                    for pre in pre_stack.iter().rev() {
                        x = pre.postsolve(prob, &x, None, None).x;
                    }
                    let mut stats = sol.stats.clone();
                    stats.solve_time = start.elapsed();
                    let objective = prob.eval_objective(&x);
                    let pool = vec![(objective, x.clone())];
                    Solution {
                        objective,
                        activities: prob.eval_activities(&x),
                        x,
                        certified: None,
                        duals: None,
                        reduced_costs: None,
                        basis: None,
                        stats,
                        pool,
                    }
                };
                let tf = ObjTransform::of(prob);
                let beats_cutoff = |z: f64| opts.objective_cutoff.is_none_or(|c| tf.beats_cutoff(z, c, 0.0));
                match solve_problem(&reduced, &sub) {
                    Ok(Outcome::Optimal(sol)) => {
                        let mut sol = restore(sol);
                        sol = mip_postsolve_polish_if_needed(prob, sol, opts, remaining(), start);
                        if beats_cutoff(sol.objective) {
                            return Ok(Outcome::Optimal(sol));
                        }
                        return Ok(Outcome::Infeasible);
                    }
                    Ok(Outcome::Stopped { limit, best }) => {
                        let best = best
                            .map(|s| mip_postsolve_polish_if_needed(prob, restore(s), opts, remaining(), start))
                            .filter(|s| beats_cutoff(s.objective));
                        return Ok(Outcome::Stopped { limit, best });
                    }
                    Ok(other) => return Ok(other),
                    Err(e) if opts.internal.interrupt.is_some() => return Err(e),
                    Err(_) => return solve_problem(prob, &Options { presolve: false, time_limit: remaining(), ..opts.clone() }),
                }
            } else if opts.verbose {
                eprintln!("presolve: no reductions");
            }
        }
    }
    if opts.concurrent
        && opts.method == crate::Method::Auto
        && is_lp
        && threads > 1
        && !valid_warm
        && prob.num_constrs() + prob.num_vars() >= 1000
    {
        // dual simplex vs barrier + crossover on the (already presolved) model
        let mut c_opts = opts.clone();
        c_opts.presolve = false;
        return solve_concurrent(prob, &c_opts, threads.min(2));
    }
    let start = Instant::now();
    let data = LpData::from_model_scaled(prob);
    let params = lp_params(opts, start);
    if prob.has_integers() && !opts.relax_integrality {
        return mip::solve(prob, &data, opts, &params, start, &solve_problem);
    }
    let basis = opts.warm_start.as_ref().and_then(|b| b.to_internal(prob.num_constrs(), prob.num_vars()));
    let res = match solve_lp(&data, &params, None, basis.as_deref(), f64::INFINITY) {
        Ok(r) => r,
        // while racing, a failure just drops this variant
        Err(e) if params.interrupt.is_some() => return Err(e),
        // numerical failure: retry from scratch with another perturbation
        // seed, then with the barrier (which crosses over to a basis)
        Err(_) => {
            let p2 = LpParams { seed: params.seed ^ 0x5DEECE66D, ..params.clone() };
            match solve_lp(&data, &p2, None, None, f64::INFINITY) {
                Ok(r) => r,
                Err(_) => {
                    let p3 = LpParams { method: crate::Method::Barrier, ..params.clone() };
                    solve_lp(&data, &p3, None, None, f64::INFINITY)?
                }
            }
        }
    };
    let stats =
        |res: &LpResult| Stats { iterations: res.iterations, nodes: 0, solve_time: start.elapsed(), best_bound: f64::NAN };
    Ok(match res.status {
        LpStatus::Optimal => {
            let mut st = stats(&res);
            let mut sol = lp_solution(prob, &data, &res, st.clone());
            if lp_needs_cleanup(prob, &sol, opts)
                && params.interrupt.is_none()
                && let Some(clean_sol) = try_unscaled_lp_cleanup(prob, &res.stat, &params, start, &sol, opts)
            {
                sol = clean_sol;
            }
            st = sol.stats.clone();
            st.best_bound = sol.objective;
            Outcome::Optimal(Solution { stats: st, ..sol })
        }
        LpStatus::Infeasible => Outcome::Infeasible,
        LpStatus::Unbounded => Outcome::Unbounded,
        LpStatus::IterationLimit => Outcome::Stopped { limit: Limit::Iterations, best: None },
        LpStatus::TimeLimit | LpStatus::Cutoff => Outcome::Stopped { limit: Limit::Time, best: None },
    })
}

/// MIP solve from a user-provided start: complete it by fixing its
/// integer values and solving the LP, then search with its objective as
/// cutoff; the start is returned if nothing better exists.
fn solve_from_start(prob: &Problem, start: &[f64], opts: &Options) -> Result<Outcome, Error> {
    let t0 = Instant::now();
    let remaining = || opts.time_limit.map(|t| t.saturating_sub(t0.elapsed()));
    let base = Options { mip_start: None, ..opts.clone() };
    if start.len() != prob.num_vars() {
        return solve_problem(prob, &base);
    }
    let mut fixed = prob.clone();
    for v in prob.vars() {
        if prob.is_integer(v) {
            let val = start[v.0];
            if !val.is_finite() {
                return solve_problem(prob, &base);
            }
            let (l, u) = prob.bounds(v);
            let il = (l - opts.primal_tol * (1.0 + l.abs())).ceil();
            let iu = (u + opts.primal_tol * (1.0 + u.abs())).floor();
            if il > iu {
                return solve_problem(prob, &base);
            }
            fixed.set_bounds(v, val.round().clamp(il, iu));
        }
    }
    let lp_opts = Options { relax_integrality: true, ..base.clone() };
    let mut start_sol = match solve_problem(&fixed, &lp_opts)? {
        Outcome::Optimal(sol) => sol,
        _ => return solve_problem(prob, &Options { time_limit: remaining(), ..base }), // infeasible start: ignore it
    };
    let tf = ObjTransform::of(prob);
    let obj = start_sol.objective();
    if let Some(uc) = opts.objective_cutoff {
        let tol = 1e-9 * (1.0 + uc.abs());
        // `objective_cutoff` requires strictly better solutions (`< uc` for Min, `> uc` for Max).
        if !tf.beats_cutoff(obj, uc, -tol) {
            return solve_problem(prob, &Options { time_limit: remaining(), ..base });
        }
    }
    // strip fixed-LP duals/basis before returning as a MIP solution
    start_sol.duals = None;
    start_sol.reduced_costs = None;
    start_sol.basis = None;
    start_sol.certified = None;
    let cutoff = match opts.objective_cutoff {
        Some(uc) => tf.clamp_bound_to_incumbent(uc, obj),
        None => obj,
    };
    let init_bound = -tf.empty_pruned_user_bound();
    let bound_slot = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(init_bound.to_bits()));
    let search = Options {
        objective_cutoff: Some(cutoff),
        time_limit: remaining(),
        internal: Internal { best_bound_out: Some(bound_slot.clone()), ..base.internal.clone() },
        ..base
    };
    Ok(match solve_problem(prob, &search)? {
        Outcome::Infeasible => {
            let b = f64::from_bits(bound_slot.load(std::sync::atomic::Ordering::SeqCst));
            start_sol.stats.best_bound = if b.is_finite() { tf.clamp_bound_to_incumbent(b, obj) } else { obj };
            start_sol.stats.solve_time = t0.elapsed();
            Outcome::Optimal(start_sol)
        }
        Outcome::Stopped { limit, best: None } => {
            let b = f64::from_bits(bound_slot.load(std::sync::atomic::Ordering::SeqCst));
            start_sol.stats.best_bound = tf.clamp_bound_to_incumbent(b, obj);
            start_sol.stats.solve_time = t0.elapsed();
            Outcome::Stopped { limit, best: Some(start_sol) }
        }
        other => other,
    })
}

#[cfg(test)]
thread_local! {
    static CONCURRENT_TLA_TRACE: std::cell::RefCell<Option<Vec<Vec<String>>>> = const { std::cell::RefCell::new(None) };
}

/// Race LP variants in parallel; the first finished result wins and the
/// others are interrupted.
fn solve_concurrent(prob: &Problem, opts: &Options, k: usize) -> Result<Outcome, Error> {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    let flag = Arc::new(AtomicBool::new(false));
    let seeds = [0x2545F4914F6CDD1D_u64, 0x9E3779B97F4A7C15, 0xD1B54A32D192ED03, 0x8CB92BA72F3D8DD7];
    // variants: dual simplex; barrier + crossover; dual simplex without
    // presolve; dual simplex with another perturbation seed
    let avail = crate::time::worker_threads(opts.threads, usize::MAX);
    let barrier_threads = avail.saturating_sub(1).clamp(1, 4);
    let simplex_threads = avail.saturating_sub(barrier_threads).max(1);
    let variants: Vec<Options> = (0..k)
        .map(|v| {
            let method = if v == 1 { crate::Method::Barrier } else { opts.method };
            let lp_threads = if v == 1 { barrier_threads } else { simplex_threads };
            let mut r = opts.for_concurrent_racer(method, lp_threads, seeds[v % seeds.len()], flag.clone());
            r.threads = 1;
            if v == 2 {
                r.presolve = false;
            }
            r.verbose = opts.verbose && v == 0;
            r
        })
        .collect();
    let t0 = Instant::now();
    let (tx, rx) = std::sync::mpsc::channel();
    let res = std::thread::scope(|scope| {
        for (v, o) in variants.iter().enumerate() {
            let tx = tx.clone();
            scope.spawn(move || {
                let _ = tx.send((v, solve_problem(prob, o)));
            });
        }
        drop(tx);
        let mut first: Option<Result<Outcome, Error>> = None;
        let mut stopped_fallback: Option<Result<Outcome, Error>> = None;
        let mut err_fallback: Option<Result<Outcome, Error>> = None;
        #[cfg(test)]
        let mut trace_lines: Option<Vec<String>> = CONCURRENT_TLA_TRACE.with(|t| t.borrow().is_some()).then(Vec::new);
        #[cfg(test)]
        let mut received_cnt = 0usize;
        for (_v, r) in rx.iter() {
            let cancelled = matches!(r, Ok(Outcome::Stopped { limit: crate::Limit::Time, .. })) && flag.load(Ordering::SeqCst);
            let conclusive = matches!(
                r,
                Ok(Outcome::Optimal(_) | Outcome::Infeasible | Outcome::Unbounded)
                    | Ok(Outcome::Stopped { limit: crate::Limit::Time | crate::Limit::Interrupted, .. })
            );
            if first.is_none() && !cancelled && conclusive {
                flag.store(true, Ordering::SeqCst);
                first = Some(r);
            } else if !cancelled && r.is_ok() && stopped_fallback.is_none() {
                stopped_fallback = Some(r);
            } else if err_fallback.is_none() {
                err_fallback = Some(r);
            }
            #[cfg(test)]
            if let Some(lines) = &mut trace_lines {
                received_cnt += 1;
                let fl = flag.load(Ordering::SeqCst);
                let hf = first.is_some();
                let hs = stopped_fallback.is_some();
                lines.push(format!(
                    "{{\"action\":\"CoordReceive\",\"params\":[{_v}],\"state\":{{\"received_cnt\":{received_cnt},\"flag\":{fl},\"has_first\":{hf},\"has_stopped\":{hs}}}}}"
                ));
            }
        }
        #[cfg(test)]
        if let Some(lines) = trace_lines {
            CONCURRENT_TLA_TRACE.with(|t| t.borrow_mut().as_mut().unwrap().push(lines));
        }
        first.or(stopped_fallback).or(err_fallback).expect("at least one variant")
    });
    if res.is_err() && opts.interrupt.as_ref().is_none_or(|i| !i.is_triggered()) {
        // Both racers errored (e.g. Barrier abandoned on flop cap while Simplex
        // hit a single-seed numerical issue): retry sequentially with full fallbacks.
        let rem = opts.time_limit.map(|t| t.saturating_sub(t0.elapsed()));
        return solve_problem(prob, &Options { concurrent: false, time_limit: rem, ..opts.clone() });
    }
    res
}

pub(crate) fn lp_params(opts: &Options, start: Instant) -> LpParams {
    LpParams {
        method: opts.method,
        iteration_limit: opts.iteration_limit.unwrap_or(u64::MAX),
        deadline: opts.time_limit.and_then(|t| start.checked_add(t)),
        tol_bnd: opts.primal_tol,
        tol_dj: opts.dual_tol,
        verbose: opts.verbose,
        seed: opts.seed,
        interrupt: opts.internal.interrupt.clone(),
        stop: opts.interrupt.as_ref().map(|i| i.0.clone()),
        threads: opts.lp_threads(),
        ..LpParams::default()
    }
}

/// Build a public solution (with duals and basis) from an optimal LP result.
pub(crate) fn lp_solution(model: &Problem, data: &LpData, res: &LpResult, stats: Stats) -> Solution {
    let m = data.m;
    let (activities, x) = data.unscale_primal(&res.x);
    let (duals, reduced_costs) = data.unscale_dual(&res.d);
    let objective = model.eval_objective(&x);
    let pool = vec![(objective, x.clone())];
    Solution {
        objective,
        activities,
        x,
        certified: Some(certify::safe_dual_bound(model, &duals)).filter(|b| b.is_finite()),
        duals: Some(duals),
        reduced_costs: Some(reduced_costs),
        basis: Some(Basis { constrs: res.stat[..m].to_vec(), vars: res.stat[m..].to_vec() }),
        stats,
        pool,
    }
}

/// Dimensionless residual score on the original unscaled LP (used to decide
/// whether postsolve or unscaling magnified violations enough to warrant cleanup).
fn lp_viol_score(prob: &Problem, sol: &Solution, opts: &Options) -> f64 {
    let v = crate::Violations::of(prob, sol, true);
    let p = (v.bound_rel / opts.primal_tol.max(1e-12)).max(v.constr_rel / opts.primal_tol.max(1e-12));
    let d_scale = dual_limit(prob, sol, opts) / 100.;
    let d = v.dual.unwrap_or(0.0) / d_scale;
    p.max(d * 0.05)
}

// Adding a constant to the objective cannot change stationarity.
fn dual_limit(prob: &Problem, sol: &Solution, opts: &Options) -> f64 {
    100.0 * opts.dual_tol.max(1e-12) * (1.0 + (sol.objective - prob.obj_offset).abs())
}

fn lp_needs_cleanup(prob: &Problem, sol: &Solution, opts: &Options) -> bool {
    let v = crate::Violations::of(prob, sol, true);
    v.bound_rel > 10.0 * opts.primal_tol
        || v.constr_rel > 10.0 * opts.primal_tol
        || v.dual.unwrap_or(0.0) > dual_limit(prob, sol, opts)
}

/// Escalation cleanup on unscaled `LpData` warm-started from `basis` with
/// forced dual-tolerance polishing and double-double iterative refinement.
fn try_unscaled_lp_cleanup(
    prob: &Problem,
    basis: &[crate::solution::BasisStatus],
    params: &LpParams,
    start: Instant,
    prev: &Solution,
    opts: &Options,
) -> Option<Solution> {
    let rem_iters = params.iteration_limit.saturating_sub(prev.stats.iterations);
    if rem_iters == 0 || params.deadline.is_some_and(|dl| Instant::now() >= dl) {
        return None;
    }
    let unscaled = LpData::from_model(prob);
    let p_clean = LpParams {
        iteration_limit: rem_iters.min(50_000),
        tol_bnd: params.tol_bnd.min(1e-9),
        tol_dj: params.tol_dj.min(1e-9),
        ..params.clone()
    };
    let mut eng = Engine::new(&unscaled, &p_clean, LuFactor::new(), None, Some(basis));
    eng.enable_force_polish();
    eng.request_refinement();
    let Ok(LpStatus::Optimal | LpStatus::Cutoff) = eng.run(f64::MAX) else {
        return None;
    };
    let mut res = eng.into_result(LpStatus::Optimal);
    res.iterations += prev.stats.iterations;
    let st = Stats { iterations: res.iterations, nodes: 0, solve_time: start.elapsed(), best_bound: f64::NAN };
    let cand = lp_solution(prob, &unscaled, &res, st);
    (lp_viol_score(prob, &cand, opts) < lp_viol_score(prob, prev, opts)).then_some(cand)
}

/// Re-polish continuous columns of a postsolved MIP solution on the original
/// un-presolved model when multi-round postsolve magnified primal violations.
fn mip_postsolve_polish_if_needed(
    prob: &Problem,
    sol: Solution,
    opts: &Options,
    rem_time: Option<std::time::Duration>,
    start: Instant,
) -> Solution {
    let v = crate::Violations::of(prob, &sol, false);
    if (v.bound_rel <= 10.0 * opts.primal_tol && v.constr_rel <= 10.0 * opts.primal_tol)
        || rem_time.is_some_and(|t| t.is_zero())
        || prob.cols.iter().all(|c| c.integer)
    {
        return sol;
    }
    let lp_opts = Options {
        relax_integrality: true,
        presolve: false,
        concurrent: false,
        warm_start: None,
        mip_start: None,
        time_limit: rem_time,
        ..opts.clone()
    };
    // The integers rounded, and failing that where they are, only brought within their
    // bounds: under a big-M of 1e6 a binary at 6e-7 is a zero that carries a flux of
    // 0.6, which no rounded point can, while one at -7e-9 breaks its row by 7e-3.
    for round in [true, false] {
        let ints: Vec<f64> = prob
            .cols
            .iter()
            .enumerate()
            .map(|(j, c)| match (c.integer, round) {
                (false, _) => sol.x[j],
                (true, true) => sol.x[j].round().clamp(c.lb.ceil(), c.ub.floor()),
                (true, false) => sol.x[j].clamp(c.lb, c.ub),
            })
            .collect();
        let mut fixed = prob.clone();
        for (j, c) in fixed.cols.iter_mut().enumerate() {
            if c.integer {
                c.lb = ints[j];
                c.ub = ints[j];
                c.integer = false;
            }
        }
        let Ok(Outcome::Optimal(psol)) = solve_problem(&fixed, &lp_opts) else {
            continue;
        };
        let mut cand_x = psol.x;
        for (j, c) in prob.cols.iter().enumerate() {
            if c.integer {
                cand_x[j] = ints[j];
            }
        }
        let mut cand = sol.clone();
        cand.objective = prob.eval_objective(&cand_x);
        cand.activities = prob.eval_activities(&cand_x);
        cand.x = cand_x;
        cand.stats.iterations += psol.stats.iterations;
        cand.stats.solve_time = start.elapsed();
        let vc = crate::Violations::of(prob, &cand, false);
        if vc.bound_rel.max(vc.constr_rel) < v.bound_rel.max(v.constr_rel) {
            return cand;
        }
    }
    sol
}

fn debug_point_feasible(prob: &Problem, x: &[f64], int_tol: f64) -> bool {
    if x.len() != prob.num_vars() {
        return false;
    }
    for (j, c) in prob.cols.iter().enumerate() {
        let v = x[j];
        if !v.is_finite() || v < c.lb - 1e-6 * (1.0 + c.lb.abs()) || v > c.ub + 1e-6 * (1.0 + c.ub.abs()) {
            return false;
        }
        if c.integer && (v - v.round()).abs() > int_tol.max(1e-6) {
            return false;
        }
    }
    let acts = prob.eval_activities(x);
    for (i, r) in prob.rows.iter().enumerate() {
        let a = acts[i];
        if (r.lb.is_finite() && a < r.lb - 1e-6 * (1.0 + r.lb.abs()))
            || (r.ub.is_finite() && a > r.ub + 1e-6 * (1.0 + r.ub.abs()))
        {
            return false;
        }
    }
    true
}

#[cfg(any(test, debug_assertions))]
fn verify_debug_outcome(prob: &Problem, dx: &[f64], opts: &Options, out: &Outcome) {
    let check_int = prob.has_integers() && !opts.relax_integrality;
    let int_tol = if check_int { opts.int_tol } else { f64::INFINITY };
    if !debug_point_feasible(prob, dx, int_tol) {
        return;
    }
    let tf = ObjTransform::of(prob);
    let z_dbg = prob.eval_objective(dx);
    if let Some(uc) = opts.objective_cutoff
        && !tf.beats_cutoff(z_dbg, uc, -1e-6 * (1.0 + uc.abs()))
    {
        return;
    }
    match out {
        Outcome::Infeasible => {
            panic!("DEBUG SOLUTION {z_dbg:.9e} IS FEASIBLE BUT SOLVER RETURNED INFEASIBLE");
        }
        Outcome::Optimal(sol) => {
            let tol = opts.mip_gap * z_dbg.abs().max(1.0) + 1e-5 * (1.0 + z_dbg.abs());
            if tf.better_user(z_dbg, sol.objective) && (z_dbg - sol.objective).abs() > tol {
                panic!("DEBUG SOLUTION HAS BETTER OBJECTIVE ({z_dbg:.9e}) THAN RETURNED OPTIMAL ({:.9e})", sol.objective);
            }
        }
        _ => {}
    }
}

/// Whether `model` has a totally unimodular (TU) network or transpose-network
/// constraint matrix with integral finite bounds and right-hand sides
/// (Hoffman-Kruskal + Heller-Tompkins): every extreme point of its LP
/// relaxation is guaranteed integral, so the MIP is solvable in polynomial
/// time by a single LP solve without branch-and-bound.
fn is_network_tu(model: &Problem) -> bool {
    let m = model.rows.len();
    let n = model.cols.len();
    if m == 0 || n == 0 {
        return false;
    }
    let is_int_bound = |v: f64| !v.is_finite() || (v.abs() < 1e15 && v.fract() == 0.0);
    for r in &model.rows {
        if !is_int_bound(r.lb) || !is_int_bound(r.ub) {
            return false;
        }
    }
    let mut col_le2 = true;
    let mut row_deg = vec![0usize; m];
    for c in &model.cols {
        if !is_int_bound(c.lb) || !is_int_bound(c.ub) {
            return false;
        }
        let mut nz = 0usize;
        for &(i, a) in &c.coefs {
            if a == 0.0 {
                continue;
            }
            if a != 1.0 && a != -1.0 {
                return false;
            }
            nz += 1;
            row_deg[i] += 1;
        }
        if nz > 2 {
            col_le2 = false;
        }
    }
    let row_le2 = row_deg.iter().all(|&d| d <= 2);
    if !col_le2 && !row_le2 {
        return false;
    }
    // Check signed 2-colorability: `s[u] * s[v] == -sign(a_u * a_v)` for every
    // 2-nonzero column (or row for A^T), i.e., equal signs require opposite
    // colors and opposite signs require the same color.
    let two_colorable = |nv: usize, edges: &[(usize, usize, bool)]| -> bool {
        let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); nv];
        for &(u, v, diff) in edges {
            if u == v {
                if diff {
                    return false;
                }
                continue;
            }
            adj[u].push((v, diff));
            adj[v].push((u, diff));
        }
        let mut color = vec![0i8; nv];
        let mut stack = Vec::new();
        for start in 0..nv {
            if color[start] != 0 || adj[start].is_empty() {
                continue;
            }
            color[start] = 1;
            stack.push(start);
            while let Some(u) = stack.pop() {
                let cu = color[u];
                for &(v, diff) in &adj[u] {
                    let want = if diff { -cu } else { cu };
                    if color[v] == 0 {
                        color[v] = want;
                        stack.push(v);
                    } else if color[v] != want {
                        return false;
                    }
                }
            }
        }
        true
    };
    if col_le2 {
        let mut edges = Vec::new();
        for c in &model.cols {
            let mut pair = [(0usize, 0.0f64); 2];
            let mut k = 0;
            for &(i, a) in &c.coefs {
                if a != 0.0 {
                    pair[k] = (i, a);
                    k += 1;
                }
            }
            if k == 2 {
                edges.push((pair[0].0, pair[1].0, pair[0].1 == pair[1].1));
            }
        }
        if two_colorable(m, &edges) {
            return true;
        }
    }
    if row_le2 {
        let mut rpair: Vec<[(usize, f64); 2]> = vec![[(0, 0.0); 2]; m];
        let mut rlen = vec![0usize; m];
        for (j, c) in model.cols.iter().enumerate() {
            for &(i, a) in &c.coefs {
                if a != 0.0 {
                    rpair[i][rlen[i]] = (j, a);
                    rlen[i] += 1;
                }
            }
        }
        let mut edges = Vec::new();
        for i in 0..m {
            if rlen[i] == 2 {
                edges.push((rpair[i][0].0, rpair[i][1].0, rpair[i][0].1 == rpair[i][1].1));
            }
        }
        if two_colorable(n, &edges) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LinExpr, Sense};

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

    #[test]
    fn tu_assignment_solves_in_zero_nodes() {
        // 5x5 bipartite assignment MIP (+1, +1 per column, bipartitionable rows).
        let mut m = Model::new(Sense::Minimize);
        let n = 5;
        let mut x = vec![Vec::new(); n];
        for i in 0..n {
            for j in 0..n {
                let cost = ((i * 7 + j * 13) % 11 + 1) as f64;
                x[i].push(m.add_bin_var(cost));
            }
        }
        for i in 0..n {
            let mut e = LinExpr::new();
            for j in 0..n {
                e.add_term(x[i][j], 1.0);
            }
            m.add_constr(e, 1.0);
        }
        for j in 0..n {
            let mut e = LinExpr::new();
            for i in 0..n {
                e.add_term(x[i][j], 1.0);
            }
            m.add_constr(e, 1.0);
        }
        assert!(is_network_tu(&m.prob));
        let Outcome::Optimal(sol) = m.solve(&Options::default()).unwrap() else { panic!("expected optimal") };
        assert_eq!(sol.stats().nodes, 0);
        for row in &x {
            for &v in row {
                let val = sol.value(v);
                assert!((val - val.round()).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn tu_difference_constraints_transpose_network() {
        // Dual network / job precedence: x_i - x_j <= d_ij (<= 2 nonzeros per row).
        let mut m = Model::new(Sense::Minimize);
        let x: Vec<_> = (0..6).map(|i| m.add_int_var(0.0..=100.0, (i + 1) as f64)).collect();
        m.add_constr(x[0] - x[1], ..=-3.0);
        m.add_constr(x[1] - x[2], ..=-2.0);
        m.add_constr(x[2] - x[3], ..=-4.0);
        m.add_constr(x[0] - x[4], ..=-5.0);
        m.add_constr(x[4] - x[5], ..=-1.0);
        assert!(is_network_tu(&m.prob));
        let Outcome::Optimal(sol) = m.solve(&Options::default()).unwrap() else { panic!("expected optimal") };
        assert_eq!(sol.stats().nodes, 0);
        assert!((sol.value(x[0]) - 0.0).abs() < 1e-9);
        assert!((sol.value(x[1]) - 3.0).abs() < 1e-9);
        assert!((sol.value(x[2]) - 5.0).abs() < 1e-9);
        assert!((sol.value(x[3]) - 9.0).abs() < 1e-9);
    }

    #[test]
    fn odd_cycle_is_rejected_by_tu_check() {
        // Triangle packing: x0+x1 <= 1, x1+x2 <= 1, x2+x0 <= 1 (LP = 1.5, MIP = 1.0).
        let mut m = Model::new(Sense::Maximize);
        let x0 = m.add_bin_var(1.0);
        let x1 = m.add_bin_var(1.0);
        let x2 = m.add_bin_var(1.0);
        m.add_constr(x0 + x1, ..=1.0);
        m.add_constr(x1 + x2, ..=1.0);
        m.add_constr(x2 + x0, ..=1.0);
        assert!(!is_network_tu(&m.prob));
        let Outcome::Optimal(sol) = m.solve(&Options::default()).unwrap() else { panic!("expected optimal") };
        assert!((sol.objective() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn fractional_rhs_is_rejected_by_tu_check() {
        let mut m = Model::new(Sense::Maximize);
        let x = m.add_int_var(0.0..=10.0, 1.0);
        let y = m.add_int_var(0.0..=10.0, 1.0);
        m.add_constr(x - y, ..=1.5);
        m.add_constr(x + y, ..=3.5);
        assert!(!is_network_tu(&m.prob));
    }

    #[test]
    fn concurrent_lp_trace_conforms_to_tla_spec() {
        // Build a 600x600 sparse LP (m + n = 1200 >= 1000) to trigger 2-way `solve_concurrent`.
        let mut m = Model::new(Sense::Minimize);
        let n = 600;
        let x: Vec<_> = (0..n).map(|j| m.add_var(0.0..=10.0, ((j * 7 + 3) % 19) as f64 - 5.0)).collect();
        for i in 0..n {
            m.add_constr(x[i] + 0.5 * x[(i + 1) % n] + 0.25 * x[(i * 3 + 5) % n], 1.0..=8.0);
        }

        super::CONCURRENT_TLA_TRACE.with(|t| *t.borrow_mut() = Some(Vec::new()));
        let out_opt = m.solve(&Options::default().concurrent(true).presolve(false).threads(2)).unwrap();
        assert!(matches!(out_opt, Outcome::Optimal(_)));

        let out_lim = m.solve(&Options::default().concurrent(true).presolve(false).iteration_limit(1).threads(2)).unwrap();
        assert!(matches!(out_lim, Outcome::Stopped { limit: crate::Limit::Iterations, .. } | Outcome::Optimal(_)));

        let traces = super::CONCURRENT_TLA_TRACE.with(|t| t.borrow_mut().take().unwrap());
        assert_eq!(traces.len(), 2, "expected 2 recorded concurrent LP traces");
        for lines in &traces {
            assert_eq!(lines.len(), 2, "expected 2 CoordReceive events per 2-racer run");
        }

        if std::process::Command::new("everystate").arg("--help").output().is_err() {
            return;
        }
        let spec = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("specs/ConcurrentLPTrace.tla");
        if !spec.exists() {
            return;
        }
        for (idx, lines) in traces.iter().enumerate() {
            let path = std::env::temp_dir().join(format!("feasible-conc-lp-trace-{}-{idx}.jsonl", std::process::id()));
            std::fs::write(&path, lines.join("\n") + "\n").unwrap();
            let out = std::process::Command::new("everystate")
                .args(["conform", "-hidden", "1", "-trace"])
                .arg(&path)
                .arg(&spec)
                .output()
                .expect("failed to run everystate conform");
            let _ = std::fs::remove_file(&path);
            assert!(
                out.status.success(),
                "concurrent LP trace {idx} failed everystate conform (status {:?}):\nstdout: {}\nstderr: {}",
                out.status.code(),
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
        }
    }
}
