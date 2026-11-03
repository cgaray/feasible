//! LP-based branch-and-bound for mixed-integer programs.

use std::time::Instant;

use crate::lpdata::LpData;
use crate::model::Model;
use crate::simplex::{LpParams, LpStatus, solve_lp};
use crate::solution::{BasisStatus, Branching, Limit, NodeSelection, Options, Outcome, Solution, SolveError, Stats};
use crate::solve::internal_basis;

struct Node {
    /// Bound changes relative to the root: `(col, lb, ub)`.
    changes: Vec<(usize, f64, f64)>,
    basis: Option<Vec<BasisStatus>>,
    /// Lower bound on the internal (minimization) objective of this subtree.
    bound: f64,
    depth: usize,
}

pub(crate) fn solve(
    model: &Model,
    data: &LpData,
    opts: &Options,
    params: &LpParams,
    start: Instant,
) -> Result<Outcome, SolveError> {
    let m = data.m;
    let n = data.n;
    let int_tol = opts.int_tol;
    let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
    // Internal objective z = sign * (objective - offset), minimized.
    let offset = model.obj_offset;
    let to_user = |z: f64| data.sign * z + offset;

    // Root bounds, with integer bounds rounded inwards.
    let mut root_lb: Vec<f64> = data.lb[m..].to_vec();
    let mut root_ub: Vec<f64> = data.ub[m..].to_vec();
    for j in 0..n {
        if is_int[j] {
            root_lb[j] = (root_lb[j] - int_tol).ceil();
            root_ub[j] = (root_ub[j] + int_tol).floor();
            if root_lb[j] > root_ub[j] {
                return Ok(Outcome::Infeasible);
            }
        }
    }

    // With integral objective coefficients on integer columns only, LP
    // bounds can be rounded up.
    let obj_integral = (0..n).all(|j| data.c[m + j] == 0.0 || (is_int[j] && data.c[m + j].fract() == 0.0));

    let mut stats = Stats::default();
    let mut pool: Vec<Node> = vec![Node {
        changes: Vec::new(),
        basis: opts.warm_start.as_ref().and_then(|b| internal_basis(model, b)),
        bound: f64::NEG_INFINITY,
        depth: 0,
    }];
    let mut next: Option<Node> = None;
    let mut incumbent: Option<Vec<f64>> = None;
    let mut z_inc = f64::INFINITY;
    let mut lb = root_lb.clone();
    let mut ub = root_ub.clone();
    let mut root = true;

    let prune_tol = |z_inc: f64| (opts.mip_gap * z_inc.abs()).max(1e-9 * (1.0 + z_inc.abs()));

    let make_solution = |x: &[f64], stats: &Stats, bound: f64| Solution {
        objective: model.eval_objective(x),
        activities: model.eval_activities(x),
        x: x.to_vec(),
        duals: None,
        reduced_costs: None,
        basis: None,
        stats: Stats { best_bound: to_user(bound), solve_time: start.elapsed(), ..stats.clone() },
    };
    let stopped = |limit: Limit, incumbent: &Option<Vec<f64>>, stats: &Stats, pool: &[Node], z: f64| {
        let bound = pool.iter().map(|nd| nd.bound).fold(z, f64::min);
        Ok(Outcome::Stopped { limit, best: incumbent.as_ref().map(|x| make_solution(x, stats, bound)) })
    };

    loop {
        // ---- select a node
        let node = match next.take() {
            Some(nd) => nd,
            None => {
                if pool.is_empty() {
                    break;
                }
                let idx = match opts.node_selection {
                    NodeSelection::DepthFirst => pool.len() - 1,
                    NodeSelection::BestBound | NodeSelection::Hybrid => {
                        let mut best = 0;
                        for (i, nd) in pool.iter().enumerate() {
                            let b = &pool[best];
                            if nd.bound < b.bound || (nd.bound == b.bound && nd.depth > b.depth) {
                                best = i;
                            }
                        }
                        best
                    }
                };
                pool.swap_remove(idx)
            }
        };
        if node.bound >= z_inc - prune_tol(z_inc) {
            continue;
        }
        if opts.node_limit.is_some_and(|l| stats.nodes >= l) {
            pool.push(node);
            return stopped(Limit::Nodes, &incumbent, &stats, &pool, z_inc);
        }
        stats.nodes += 1;

        // ---- solve the node relaxation
        lb.copy_from_slice(&root_lb);
        ub.copy_from_slice(&root_ub);
        for &(j, l, u) in &node.changes {
            lb[j] = l;
            ub[j] = u;
        }
        let cutoff = if z_inc.is_finite() { z_inc - prune_tol(z_inc) } else { f64::INFINITY };
        let mut p = params.clone();
        p.iteration_limit = params.iteration_limit.saturating_sub(stats.iterations);
        let res = solve_lp(data, &p, Some((&lb, &ub)), node.basis.as_deref(), cutoff)?;
        stats.iterations += res.iterations;

        match res.status {
            LpStatus::TimeLimit | LpStatus::IterationLimit => {
                let limit = if res.status == LpStatus::TimeLimit { Limit::Time } else { Limit::Iterations };
                let z = node.bound;
                pool.push(node);
                return stopped(limit, &incumbent, &stats, &pool, z.min(z_inc));
            }
            LpStatus::Unbounded if root => return unbounded_or_infeasible(model, data, opts, params, start),
            LpStatus::Infeasible if root => return Ok(Outcome::Infeasible),
            LpStatus::Optimal => {}
            _ => continue,
        }
        root = false;

        let mut z = res.obj;
        if obj_integral {
            z = (z - 1e-6 * (1.0 + z.abs())).ceil();
        }
        if z >= z_inc - prune_tol(z_inc) {
            continue;
        }

        // ---- choose a branching variable
        let x = &res.x[m..];
        let frac = |j: usize| {
            let f = x[j] - x[j].floor();
            if f.min(1.0 - f) > int_tol { Some(f) } else { None }
        };
        let mut cands = (0..n).filter(|&j| is_int[j] && frac(j).is_some());
        let branch = match opts.branching {
            Branching::FirstFractional => cands.next(),
            Branching::LastFractional => cands.last(),
            Branching::MostFractional => cands.min_by(|&a, &b| {
                let fa = (frac(a).unwrap() - 0.5).abs();
                let fb = (frac(b).unwrap() - 0.5).abs();
                fa.total_cmp(&fb)
            }),
        };

        let Some(j) = branch else {
            // integer feasible: new incumbent
            let mut xi = data.unscale_primal(&res.x).1;
            for (k, v) in xi.iter_mut().enumerate() {
                if is_int[k] {
                    *v = v.round();
                }
            }
            z_inc = (0..n).map(|k| data.c[m + k] * xi[k] / data.col_scale[k]).sum();
            if opts.verbose {
                eprintln!("{:>8} nodes: new incumbent {:+.9e}", stats.nodes, to_user(z_inc));
            }
            incumbent = Some(xi);
            continue;
        };

        // ---- branch
        let v = x[j];
        let child = |l: f64, u: f64| {
            let mut changes = node.changes.clone();
            changes.push((j, l, u));
            Node { changes, basis: Some(res.stat.clone()), bound: z, depth: node.depth + 1 }
        };
        let down = child(lb[j], v.floor());
        let up = child(v.ceil(), ub[j]);
        let (first, second) = if v - v.floor() > 0.5 { (up, down) } else { (down, up) };
        match opts.node_selection {
            NodeSelection::DepthFirst => {
                pool.push(second);
                pool.push(first);
            }
            NodeSelection::BestBound => {
                pool.push(first);
                pool.push(second);
            }
            NodeSelection::Hybrid => {
                pool.push(second);
                next = Some(first);
            }
        }
        if opts.verbose && stats.nodes % 1000 == 0 {
            let bound = pool.iter().map(|nd| nd.bound).fold(z, f64::min);
            eprintln!(
                "{:>8} nodes: incumbent {:+.9e}  bound {:+.9e}  open {}",
                stats.nodes,
                to_user(z_inc),
                to_user(bound),
                pool.len()
            );
        }
    }

    Ok(match incumbent {
        Some(x) => Outcome::Optimal(make_solution(&x, &stats, z_inc)),
        None => Outcome::Infeasible,
    })
}

/// The LP relaxation is unbounded, so the MIP is either unbounded or
/// infeasible (for rational data). Decide by searching for any integer
/// feasible point with a zero objective.
fn unbounded_or_infeasible(
    model: &Model,
    data: &LpData,
    opts: &Options,
    params: &LpParams,
    start: Instant,
) -> Result<Outcome, SolveError> {
    let mut feas = data.clone();
    feas.c.fill(0.0);
    Ok(match solve(model, &feas, opts, params, start)? {
        Outcome::Optimal(_) => Outcome::Unbounded,
        Outcome::Infeasible => Outcome::Infeasible,
        Outcome::Unbounded => unreachable!("zero objective cannot be unbounded"),
        Outcome::Stopped { limit, .. } => Outcome::Stopped { limit, best: None },
    })
}
