//! Top-level solve entry point.

use std::time::Instant;

use crate::lpdata::LpData;
use crate::mip;
use crate::mip_presolve;
use crate::presolve;
use crate::model::Model;
use crate::simplex::{LpParams, LpResult, LpStatus, solve_lp};
use crate::solution::{Basis, BasisStatus, Limit, Options, Outcome, Solution, SolveError, Stats};

impl Model {
    /// Solve the model: the simplex method for LPs, branch-and-bound for MIPs.
    ///
    /// Returns `Err` only on unrecoverable numerical failure; infeasibility,
    /// unboundedness and limits are reported through [`Outcome`].
    pub fn solve(&self, opts: &Options) -> Result<Outcome, SolveError> {
        if opts.presolve && opts.warm_start.is_none() {
            let start = Instant::now();
            let sub = Options { presolve: false, ..opts.clone() };
            // MIP reductions keep the variable space: solutions of the
            // tightened model are solutions of this one
            let tightened = if self.has_integers() && !opts.relax_integrality {
                mip_presolve::presolve(self, opts.time_limit.map(|t| start + t / 10))
            } else {
                None
            };
            if let Some((_, st)) = &tightened
                && opts.verbose
            {
                eprintln!("mip presolve: {st:?}");
            }
            let base = tightened.as_ref().map_or(self, |t| &t.0);
            if let Some(pre) = presolve::presolve(base) {
                let restore = |sol: Solution| {
                    let r = pre.postsolve(
                        base,
                        &sol.x,
                        sol.duals.as_deref(),
                        sol.basis.as_ref().map(|b| (&b.constrs[..], &b.vars[..])),
                    );
                    let mut stats = sol.stats.clone();
                    stats.solve_time = start.elapsed();
                    Solution {
                        objective: self.eval_objective(&r.x),
                        activities: self.eval_activities(&r.x),
                        x: r.x,
                        duals: r.duals,
                        reduced_costs: r.reduced_costs,
                        basis: r.basis.map(|(constrs, vars)| Basis { constrs, vars }),
                        stats,
                    }
                };
                return Ok(match pre.model.solve(&sub)? {
                    Outcome::Optimal(sol) => Outcome::Optimal(restore(sol)),
                    Outcome::Stopped { limit, best } => Outcome::Stopped { limit, best: best.map(restore) },
                    other => other,
                });
            }
            if tightened.is_some() {
                let restore = |sol: Solution| Solution {
                    objective: self.eval_objective(&sol.x),
                    activities: self.eval_activities(&sol.x),
                    ..sol
                };
                return Ok(match base.solve(&sub)? {
                    Outcome::Optimal(sol) => Outcome::Optimal(restore(sol)),
                    Outcome::Stopped { limit, best } => Outcome::Stopped { limit, best: best.map(restore) },
                    other => other,
                });
            }
        }
        let start = Instant::now();
        let data = LpData::from_model_scaled(self);
        let params = lp_params(opts, start);
        if self.has_integers() && !opts.relax_integrality {
            return mip::solve(self, &data, opts, &params, start);
        }
        let basis = opts.warm_start.as_ref().and_then(|b| internal_basis(self, b));
        let res = solve_lp(&data, &params, None, basis.as_deref(), f64::INFINITY)?;
        let stats = |res: &LpResult| Stats {
            iterations: res.iterations,
            nodes: 0,
            solve_time: start.elapsed(),
            best_bound: f64::NAN,
        };
        Ok(match res.status {
            LpStatus::Optimal => {
                let mut st = stats(&res);
                let sol = lp_solution(self, &data, &res, st.clone());
                st.best_bound = sol.objective;
                Outcome::Optimal(Solution { stats: st, ..sol })
            }
            LpStatus::Infeasible => Outcome::Infeasible,
            LpStatus::Unbounded => Outcome::Unbounded,
            LpStatus::IterationLimit => Outcome::Stopped { limit: Limit::Iterations, best: None },
            LpStatus::TimeLimit | LpStatus::Cutoff => Outcome::Stopped { limit: Limit::Time, best: None },
        })
    }
}

pub(crate) fn lp_params(opts: &Options, start: Instant) -> LpParams {
    LpParams {
        method: opts.method,
        iteration_limit: opts.iteration_limit.unwrap_or(u64::MAX),
        deadline: opts.time_limit.map(|t| start + t),
        tol_bnd: opts.primal_tol,
        tol_dj: opts.dual_tol,
        verbose: opts.verbose,
        ..LpParams::default()
    }
}

/// Convert a public basis to internal order, if it fits the model.
pub(crate) fn internal_basis(model: &Model, b: &Basis) -> Option<Vec<BasisStatus>> {
    if b.constrs.len() != model.num_constrs() || b.vars.len() != model.num_vars() {
        return None;
    }
    Some(b.constrs.iter().chain(&b.vars).copied().collect())
}

/// Build a public solution (with duals and basis) from an optimal LP result.
pub(crate) fn lp_solution(model: &Model, data: &LpData, res: &LpResult, stats: Stats) -> Solution {
    let m = data.m;
    let (activities, x) = data.unscale_primal(&res.x);
    let (duals, reduced_costs) = data.unscale_dual(&res.d);
    Solution {
        objective: model.eval_objective(&x),
        activities,
        x,
        duals: Some(duals),
        reduced_costs: Some(reduced_costs),
        basis: Some(Basis { constrs: res.stat[..m].to_vec(), vars: res.stat[m..].to_vec() }),
        stats,
    }
}
