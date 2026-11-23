//! Top-level solve entry point.

use std::time::Instant;

use crate::lpdata::LpData;
use crate::mip;
use crate::mip_presolve;
use crate::model::Model;
use crate::presolve;
use crate::simplex::{LpParams, LpResult, LpStatus, solve_lp};
use crate::solution::{Basis, BasisStatus, Error, Internal, Limit, Options, Outcome, Solution, Stats};

impl Model {
    /// Solve the model: the simplex method for LPs, branch-and-bound for MIPs.
    ///
    /// Returns `Err` only on unrecoverable numerical failure; infeasibility,
    /// unboundedness and limits are reported through [`Outcome`].
    pub fn solve(&self, opts: &Options) -> Result<Outcome, Error> {
        let out = if opts.progress.is_some() && opts.internal.started.is_none() {
            let mut o = opts.clone();
            o.internal.started = Some(Instant::now());
            self.solve_impl(&o)?
        } else {
            self.solve_impl(opts)?
        };
        // a stop requested through the interrupt handle surfaces as a time
        // limit from the algorithms
        Ok(match out {
            Outcome::Stopped { limit: Limit::Time, best } if opts.interrupt.as_ref().is_some_and(|i| i.is_triggered()) => {
                Outcome::Stopped { limit: Limit::Interrupted, best }
            }
            other => other,
        })
    }

    fn solve_impl(&self, opts: &Options) -> Result<Outcome, Error> {
        // the relaxation of a MIP is an LP: without the integer flags, which
        // presolve would otherwise use to round bounds
        if opts.relax_integrality && self.has_integers() {
            let mut lp = self.clone();
            for col in &mut lp.cols {
                col.integer = false;
            }
            return lp.solve_impl(opts);
        }
        let threads = match opts.threads {
            0 => std::thread::available_parallelism().map_or(1, |p| p.get()).min(16),
            t => t,
        };
        let is_lp = !self.has_integers() || opts.relax_integrality;
        if !is_lp && let Some(start) = opts.mip_start.as_ref() {
            return self.solve_from_start(start, opts);
        }
        if opts.concurrent && is_lp && threads > 1 && opts.warm_start.is_none() && self.num_constrs() + self.num_vars() >= 1000 {
            // dual simplex vs barrier + crossover (wider races with extra
            // simplex variants only added contention once PAMI landed)
            return self.solve_concurrent(opts, threads.min(2));
        }
        if opts.presolve && opts.warm_start.is_none() {
            let start = Instant::now();
            // MIP reductions keep the variable space: solutions of the
            // tightened model are solutions of this one
            let tightened = if self.has_integers() && !opts.relax_integrality {
                match mip_presolve::presolve(self, opts.time_limit.map(|t| start + t / 10)) {
                    mip_presolve::MipPresolve::Reduced(m, st) => Some((*m, st)),
                    mip_presolve::MipPresolve::Infeasible if opts.internal.tree.is_none() => {
                        if opts.verbose {
                            eprintln!("mip presolve: infeasible");
                        }
                        return Ok(Outcome::Infeasible);
                    }
                    _ => None,
                }
            } else {
                None
            };
            if let Some((_, st)) = &tightened
                && opts.verbose
            {
                eprintln!("mip presolve: {st:?}");
            }
            let base = tightened.as_ref().map_or(self, |t| &t.0);
            let pre = presolve::presolve(base);
            let remaining = || opts.time_limit.map(|t| t.saturating_sub(start.elapsed()));
            let sub = Options { presolve: false, time_limit: remaining(), ..opts.clone() };
            if opts.verbose {
                match &pre {
                    Some(p) => eprintln!(
                        "presolve: {} rows, {} columns, {} non-zeros -> {} rows, {} columns, {} non-zeros",
                        base.num_constrs(),
                        base.num_vars(),
                        base.num_nonzeros(),
                        p.model.num_constrs(),
                        p.model.num_vars(),
                        p.model.num_nonzeros()
                    ),
                    None => eprintln!("presolve: no reductions"),
                }
            }
            if let Some(pre) = pre {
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
                        certified: r.duals.as_deref().map(|y| crate::certify::safe_dual_bound(self, y)).filter(|b| b.is_finite()),
                        duals: r.duals,
                        reduced_costs: r.reduced_costs,
                        basis: r.basis.map(|(constrs, vars)| Basis { constrs, vars }),
                        stats,
                    }
                };
                match pre.model.solve(&sub) {
                    Ok(Outcome::Optimal(sol)) => return Ok(Outcome::Optimal(restore(sol))),
                    Ok(Outcome::Stopped { limit, best }) => {
                        return Ok(Outcome::Stopped { limit, best: best.map(restore) });
                    }
                    Ok(other) => return Ok(other),
                    Err(e) if opts.internal.interrupt.is_some() => return Err(e),
                    // numerical trouble on the reduced model: solve the original
                    Err(_) => return self.solve(&Options { presolve: false, time_limit: remaining(), ..opts.clone() }),
                }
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

impl Model {
    /// MIP solve from a user-provided start: complete it by fixing its
    /// integer values and solving the LP, then search with its objective as
    /// cutoff; the start is returned if nothing better exists.
    fn solve_from_start(&self, start: &[f64], opts: &Options) -> Result<Outcome, Error> {
        let t0 = Instant::now();
        let remaining = || opts.time_limit.map(|t| t.saturating_sub(t0.elapsed()));
        let base = Options { mip_start: None, ..opts.clone() };
        if start.len() != self.num_vars() {
            return self.solve(&base);
        }
        let mut fixed = self.clone();
        for v in self.vars() {
            if self.is_integer(v) {
                let val = start[v.0];
                if !val.is_finite() {
                    return self.solve(&base);
                }
                let (l, u) = self.bounds(v);
                let il = l.ceil();
                let iu = u.floor();
                if il > iu {
                    return self.solve(&base);
                }
                fixed.set_bounds(v, val.round().clamp(il, iu));
            }
        }
        let lp_opts = Options { relax_integrality: true, ..base.clone() };
        let mut start_sol = match fixed.solve(&lp_opts)? {
            Outcome::Optimal(sol) => sol,
            _ => return self.solve(&Options { time_limit: remaining(), ..base }), // infeasible start: ignore it
        };
        let obj = start_sol.objective();
        if let Some(uc) = opts.objective_cutoff {
            let tol = 1e-9 * (1.0 + uc.abs());
            let violates = match self.sense() {
                crate::model::Sense::Minimize => obj > uc + tol,
                crate::model::Sense::Maximize => obj < uc - tol,
            };
            if violates {
                return self.solve(&Options { time_limit: remaining(), ..base });
            }
        }
        // strip fixed-LP duals/basis before returning as a MIP solution
        start_sol.duals = None;
        start_sol.reduced_costs = None;
        start_sol.basis = None;
        start_sol.certified = None;
        let cutoff = match (opts.objective_cutoff, self.sense()) {
            (Some(uc), crate::model::Sense::Minimize) => obj.min(uc),
            (Some(uc), crate::model::Sense::Maximize) => obj.max(uc),
            (None, _) => obj,
        };
        let init_bound = match self.sense() {
            crate::model::Sense::Minimize => f64::NEG_INFINITY,
            crate::model::Sense::Maximize => f64::INFINITY,
        };
        let bound_slot = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(init_bound.to_bits()));
        let search = Options {
            objective_cutoff: Some(cutoff),
            time_limit: remaining(),
            internal: crate::solution::Internal { best_bound_out: Some(bound_slot.clone()), ..base.internal.clone() },
            ..base
        };
        Ok(match self.solve(&search)? {
            Outcome::Infeasible => {
                start_sol.stats.solve_time = t0.elapsed();
                Outcome::Optimal(start_sol)
            }
            Outcome::Stopped { limit, best: None } => {
                let b = f64::from_bits(bound_slot.load(std::sync::atomic::Ordering::SeqCst));
                start_sol.stats.best_bound = match self.sense() {
                    crate::model::Sense::Minimize => b.min(obj),
                    crate::model::Sense::Maximize => b.max(obj),
                };
                start_sol.stats.solve_time = t0.elapsed();
                Outcome::Stopped { limit, best: Some(start_sol) }
            }
            other => other,
        })
    }

    /// Race LP variants in parallel; the first finished result wins and the
    /// others are interrupted.
    fn solve_concurrent(&self, opts: &Options, k: usize) -> Result<Outcome, Error> {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        let flag = Arc::new(AtomicBool::new(false));
        let seeds = [0x2545F4914F6CDD1D_u64, 0x9E3779B97F4A7C15, 0xD1B54A32D192ED03, 0x8CB92BA72F3D8DD7];
        // variants: dual simplex; barrier + crossover; dual simplex without
        // presolve; dual simplex with another perturbation seed
        let avail = match opts.threads {
            0 => std::thread::available_parallelism().map_or(1, |p| p.get()),
            t => t,
        };
        let barrier_threads = avail.saturating_sub(1).clamp(1, 4);
        let simplex_threads = avail.saturating_sub(barrier_threads).max(1);
        let variants: Vec<Options> = (0..k)
            .map(|v| Options {
                concurrent: false,
                method: if v == 1 { crate::Method::Barrier } else { opts.method },
                // partition the cores: the barrier uses up to 4 threads for
                // its dense updates, the simplex (PAMI) gets the rest, so the
                // racers never oversubscribe the machine
                presolve: if v == 2 { false } else { opts.presolve },
                seed: seeds[v % seeds.len()],
                threads: 1,
                internal: Internal {
                    lp_threads: Some(if v == 1 { barrier_threads } else { simplex_threads }),
                    interrupt: Some(flag.clone()),
                    ..opts.internal.clone()
                },
                ..opts.clone()
            })
            .collect();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            for (v, o) in variants.iter().enumerate() {
                let tx = tx.clone();
                scope.spawn(move || {
                    let _ = tx.send((v, self.solve(o)));
                });
            }
            drop(tx);
            let mut first: Option<Result<Outcome, Error>> = None;
            let mut fallback: Option<Result<Outcome, Error>> = None;
            for (_, r) in rx.iter() {
                let interrupted =
                    matches!(r, Ok(Outcome::Stopped { limit: crate::Limit::Time, .. })) && flag.load(Ordering::SeqCst);
                if first.is_none() && !interrupted && r.is_ok() {
                    flag.store(true, Ordering::SeqCst);
                    first = Some(r);
                } else if fallback.is_none() {
                    fallback = Some(r);
                }
            }
            first.or(fallback).expect("at least one variant")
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
        seed: opts.seed,
        interrupt: opts.internal.interrupt.clone(),
        stop: opts.interrupt.as_ref().map(|i| i.0.clone()),
        threads: opts.lp_threads(),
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
        certified: Some(crate::certify::safe_dual_bound(model, &duals)).filter(|b| b.is_finite()),
        duals: Some(duals),
        reduced_costs: Some(reduced_costs),
        basis: Some(Basis { constrs: res.stat[..m].to_vec(), vars: res.stat[m..].to_vec() }),
        stats,
    }
}
