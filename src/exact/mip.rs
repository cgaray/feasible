//! Exact rational Mixed-Integer Linear Programming (`Model::solve_exact` on MIPs).
//!
//! Uses hybrid safe-floating-point + exact rational branch-and-bound:
//! 1. Solves the root LP relaxation in exact arithmetic (`solve_exact_lp`),
//!    returning immediately if LP-infeasible or already integral.
//! 2. Seeds an initial exact incumbent by verifying/polishing a floating-point
//!    MIP solve with `solve_exact_lp` on fixed integer assignments.
//! 3. Explores a best-bound tree where nodes are pruned fast whenever
//!    Neumaier–Shcherbina outward-rounded `f64` dual bounds (converted to exact
//!    dyadic `BigRational`s) prove cutoff, escalating to exact rational LP
//!    solving (`solve_exact_lp`) on infeasible, near-cutoff, or integral-looking
//!    nodes so zero `int_tol` or floating-point tolerance approximations remain.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

use super::{ExactOutcome, ExactSolution, ExactStats, InfeasibilityCertificate, UnboundedCertificate, solve_exact_lp};
use crate::lp::certify::safe_dual_bound;
use crate::lp::{LpData, LpStatus, solve_lp};
use crate::problem::{Problem, Sense, Var};
use crate::solution::{Error, Limit, Options, Outcome};
use crate::time::Instant;

#[derive(Clone)]
struct ExactBnbNode {
    /// Variable lower bounds (`None` = `-inf`). Integer columns hold exact integers.
    lb: Vec<Option<BigRational>>,
    /// Variable upper bounds (`None` = `+inf`). Integer columns hold exact integers.
    ub: Vec<Option<BigRational>>,
    /// Proven exact lower bound in internal minimization sense (`sign * obj`).
    bound_min: BigRational,
}

impl PartialEq for ExactBnbNode {
    fn eq(&self, other: &Self) -> bool {
        self.bound_min == other.bound_min
    }
}
impl Eq for ExactBnbNode {}
impl PartialOrd for ExactBnbNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for ExactBnbNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other.bound_min.cmp(&self.bound_min)
    }
}

fn rat_from_f64(v: f64) -> Option<BigRational> {
    if v.is_finite() { BigRational::from_float(v) } else { None }
}

/// Outward-convert a rational lower bound to `f64` (`<= r`) and upper bound (`>= r`)
/// when representable so float LP relaxations stay valid outer relaxations.
fn bounds_to_f64(lb: &[Option<BigRational>], ub: &[Option<BigRational>]) -> Option<(Vec<f64>, Vec<f64>)> {
    let n = lb.len();
    let mut fl = Vec::with_capacity(n);
    let mut fu = Vec::with_capacity(n);
    for j in 0..n {
        let lj = match &lb[j] {
            None => f64::NEG_INFINITY,
            Some(q) => {
                let f = q.to_f64()?;
                if !f.is_finite() {
                    return None;
                }
                if q.is_integer() && f.abs() <= 9_007_199_254_740_992.0 { f } else { return None }
            }
        };
        let uj = match &ub[j] {
            None => f64::INFINITY,
            Some(q) => {
                let f = q.to_f64()?;
                if !f.is_finite() {
                    return None;
                }
                if q.is_integer() && f.abs() <= 9_007_199_254_740_992.0 { f } else { return None }
            }
        };
        fl.push(lj);
        fu.push(uj);
    }
    Some((fl, fu))
}

fn is_mip_integral(prob: &Problem, sol: &ExactSolution) -> Option<(usize, BigRational)> {
    let mut best_frac: Option<(usize, BigRational, BigRational)> = None;
    let half = BigRational::new(BigInt::from(1), BigInt::from(2));
    for (j, col) in prob.cols.iter().enumerate() {
        if !col.integer {
            continue;
        }
        let val = sol.value(Var(j));
        if !val.is_integer() {
            let f = &val - val.floor();
            let dist = if f <= half { f } else { BigRational::one() - f };
            if best_frac.as_ref().is_none_or(|(_, _, bd)| &dist > bd) {
                best_frac = Some((j, val, dist));
            }
        }
    }
    best_frac.map(|(j, val, _)| (j, val))
}

fn accumulate_stats(dst: &mut ExactStats, src: &ExactStats) {
    dst.refinement_rounds += src.refinement_rounds;
    dst.float_solves += src.float_solves;
    dst.simplex_iterations += src.simplex_iterations;
    dst.basis_repairs += src.basis_repairs;
    dst.exact_pivots += src.exact_pivots;
    dst.exact_time += src.exact_time;
}

pub(super) fn solve_exact_mip(prob: &Problem, opts: &Options) -> Result<ExactOutcome, Error> {
    let start = Instant::now();
    let deadline = opts.time_limit.and_then(|d| start.checked_add(d));
    let is_max = prob.sense == Sense::Maximize;
    let to_min_q = |z_user: &BigRational| if is_max { -z_user } else { z_user.clone() };

    let n = prob.num_vars();
    let mut init_lb = Vec::with_capacity(n);
    let mut init_ub = Vec::with_capacity(n);
    let mut stats = ExactStats::default();

    for col in &prob.cols {
        let mut l = rat_from_f64(col.lb);
        let mut u = rat_from_f64(col.ub);
        if col.integer {
            l = l.map(|q| q.ceil());
            u = u.map(|q| q.floor());
        }
        if let (Some(lq), Some(uq)) = (&l, &u)
            && lq > uq
        {
            stats.solve_time = start.elapsed();
            return Ok(ExactOutcome::Infeasible(InfeasibilityCertificate { farkas: Vec::new(), stats }));
        }
        init_lb.push(l);
        init_ub.push(u);
    }

    // 1. Solve continuous LP relaxation with rounded initial integer bounds.
    let Some((root_fl, root_fu)) = bounds_to_f64(&init_lb, &init_ub) else {
        return Err(Error::Unsupported("exact MIP initial integer bounds exceed 2^53".into()));
    };
    let mut root_lp = prob.clone();
    for j in 0..n {
        root_lp.cols[j].integer = false;
        root_lp.cols[j].lb = root_fl[j];
        root_lp.cols[j].ub = root_fu[j];
    }

    let rem_opts = |dl: Option<Instant>| Options {
        time_limit: dl.map(|d| d.saturating_duration_since(Instant::now())),
        relax_integrality: true,
        ..opts.clone()
    };

    let root_exact = solve_exact_lp(&root_lp, &rem_opts(deadline))?;
    let root_bound_min = match root_exact {
        ExactOutcome::Infeasible(mut cert) => {
            cert.stats.solve_time = start.elapsed();
            return Ok(ExactOutcome::Infeasible(cert));
        }
        ExactOutcome::Stopped(l) => return Ok(ExactOutcome::Stopped(l)),
        ExactOutcome::Optimal(mut sol) => {
            accumulate_stats(&mut stats, &sol.stats);
            if is_mip_integral(prob, &sol).is_none() {
                stats.solve_time = start.elapsed();
                sol.stats = stats;
                return Ok(ExactOutcome::Optimal(sol));
            }
            to_min_q(sol.objective())
        }
        ExactOutcome::Unbounded(ub_cert) => {
            accumulate_stats(&mut stats, &ub_cert.stats);
            return resolve_unbounded_mip(prob, &ub_cert, opts, start, deadline, stats);
        }
    };

    // 2. Seed exact incumbent from fast floating-point MIP solve (if within budget).
    let mut best_sol: Option<ExactSolution> = None;
    let mut best_inc_min: Option<BigRational> = None;

    if deadline.is_none_or(|d| Instant::now() < d) {
        let mut f_opts = opts.clone();
        f_opts.time_limit =
            deadline.map(|d| d.saturating_duration_since(Instant::now())).or(Some(std::time::Duration::from_secs(5)));
        if let Ok(Outcome::Optimal(fsol) | Outcome::Stopped { best: Some(fsol), .. }) = crate::solve::solve_problem(prob, &f_opts)
        {
            stats.float_solves += 1;
            if let Some(esol) = verify_fixed_integers(prob, fsol.values(), &rem_opts(deadline), &mut stats)? {
                best_inc_min = Some(to_min_q(esol.objective()));
                best_sol = Some(esol);
            }
        }
    }

    if let Some(inc) = &best_inc_min
        && &root_bound_min >= inc
    {
        let mut sol = best_sol.unwrap();
        stats.solve_time = start.elapsed();
        sol.stats = stats;
        return Ok(ExactOutcome::Optimal(sol));
    }

    // 3. Best-bound exact branch-and-bound.
    let mut heap = BinaryHeap::new();
    heap.push(ExactBnbNode { lb: init_lb, ub: init_ub, bound_min: root_bound_min });
    let mut nodes = 0u64;

    while let Some(node) = heap.pop() {
        if let Some(inc) = &best_inc_min
            && &node.bound_min >= inc
        {
            continue;
        }
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            return Ok(ExactOutcome::Stopped(Limit::Time));
        }
        if opts.interrupt.as_ref().is_some_and(|i| i.is_triggered()) {
            return Ok(ExactOutcome::Stopped(Limit::Interrupted));
        }
        if opts.node_limit.is_some_and(|lim| nodes >= lim) {
            return Ok(ExactOutcome::Stopped(Limit::Nodes));
        }
        nodes += 1;

        let Some((fl, fu)) = bounds_to_f64(&node.lb, &node.ub) else {
            return Err(Error::Unsupported("exact MIP node integer bound exceeds 2^53".into()));
        };
        let mut node_lp = prob.clone();
        for j in 0..n {
            node_lp.cols[j].integer = false;
            node_lp.cols[j].lb = fl[j];
            node_lp.cols[j].ub = fu[j];
        }

        // Fast safe-float screening at non-root nodes (`nodes > 1`).
        let mut branch_from_float: Option<(usize, BigRational, BigRational)> = None;
        if nodes > 1 {
            let sc = LpData::from_model_scaled(&node_lp);
            let params = crate::solve::lp_params(&rem_opts(deadline), start);
            if let Ok(res) = solve_lp(&sc, &params, None, None, f64::INFINITY) {
                stats.float_solves += 1;
                stats.simplex_iterations += res.iterations;
                if res.status == LpStatus::Optimal {
                    let (_, x_f) = sc.unscale_primal(&res.x);
                    let (duals_f, _) = sc.unscale_dual(&res.d);
                    let safe_u = safe_dual_bound(&node_lp, &duals_f);
                    if let Some(safe_q_u) = rat_from_f64(safe_u) {
                        let safe_min = to_min_q(&safe_q_u);
                        if let Some(inc) = &best_inc_min
                            && &safe_min >= inc
                        {
                            // Proven exact cutoff via outward-rounded dyadic dual bound!
                            continue;
                        }
                        // Check if clearly fractional in float and well below `inc` so we can
                        // branch immediately without a redundant exact LP solve at interior nodes.
                        let far_from_cutoff = best_inc_min.as_ref().is_none_or(|inc| {
                            let diff = (inc - &safe_min).to_f64().unwrap_or(1.0);
                            diff > 1e-4 * (1.0 + inc.to_f64().unwrap_or(0.0).abs())
                        });
                        if far_from_cutoff {
                            let mut best_f: Option<(usize, f64, f64)> = None;
                            for (j, col) in prob.cols.iter().enumerate() {
                                if !col.integer {
                                    continue;
                                }
                                let v = x_f[j];
                                let frac = (v - v.floor()).min(v.ceil() - v);
                                if frac > 1e-3 && best_f.is_none_or(|(_, _, bf)| frac > bf) {
                                    best_f = Some((j, v, frac));
                                }
                            }
                            if let Some((j, v, _)) = best_f
                                && let Some(vq) = rat_from_f64(v)
                            {
                                let bnd = if safe_min > node.bound_min { safe_min } else { node.bound_min.clone() };
                                branch_from_float = Some((j, vq, bnd));
                            }
                        }
                    }
                }
            }
        }

        if let Some((col_j, val_q, child_bnd)) = branch_from_float {
            push_exact_children(&node, col_j, &val_q, child_bnd, &mut heap);
            continue;
        }

        // Exact rational LP solve for leaf verification, infeasibility proof, or tight cutoff.
        match solve_exact_lp(&node_lp, &rem_opts(deadline))? {
            ExactOutcome::Infeasible(cert) => {
                accumulate_stats(&mut stats, &cert.stats);
                continue;
            }
            ExactOutcome::Stopped(l) => return Ok(ExactOutcome::Stopped(l)),
            ExactOutcome::Unbounded(ub_cert) => {
                accumulate_stats(&mut stats, &ub_cert.stats);
                // Branch on any unfixed integer variable first; if all integers are fixed,
                // this fixed-integer continuous slice is genuinely unbounded!
                if let Some((j, split_q)) = pick_unfixed_int(prob, &node) {
                    push_exact_children(&node, j, &split_q, node.bound_min.clone(), &mut heap);
                    continue;
                }
                stats.solve_time = start.elapsed();
                return Ok(ExactOutcome::Unbounded(UnboundedCertificate {
                    point: ub_cert.point,
                    ray: scale_ray_integral(&ub_cert.ray),
                    stats,
                }));
            }
            ExactOutcome::Optimal(esol) => {
                accumulate_stats(&mut stats, &esol.stats);
                let z_min = to_min_q(esol.objective());
                if let Some(inc) = &best_inc_min
                    && &z_min >= inc
                {
                    continue;
                }
                match is_mip_integral(prob, &esol) {
                    None => {
                        best_inc_min = Some(z_min);
                        best_sol = Some(esol);
                    }
                    Some((col_j, val_q)) => {
                        let bnd = if z_min > node.bound_min { z_min } else { node.bound_min.clone() };
                        push_exact_children(&node, col_j, &val_q, bnd, &mut heap);
                    }
                }
            }
        }
    }

    stats.solve_time = start.elapsed();
    match best_sol {
        Some(mut sol) => {
            sol.stats = stats;
            Ok(ExactOutcome::Optimal(sol))
        }
        None => Ok(ExactOutcome::Infeasible(InfeasibilityCertificate { farkas: Vec::new(), stats })),
    }
}

fn push_exact_children(
    parent: &ExactBnbNode,
    col: usize,
    val: &BigRational,
    bound_min: BigRational,
    heap: &mut BinaryHeap<ExactBnbNode>,
) {
    let mut k_floor = val.floor();
    if val.is_integer() {
        // Used when splitting an unbounded integer domain around `val`.
        if let Some(u) = &parent.ub[col]
            && &k_floor >= u
        {
            k_floor = u - BigRational::one();
        }
    }
    let k_ceil = &k_floor + BigRational::one();

    // Down child: `x_col <= k_floor`
    let dn_ok = parent.lb[col].as_ref().is_none_or(|l| l <= &k_floor);
    if dn_ok {
        let mut dn = parent.clone();
        dn.bound_min = bound_min.clone();
        dn.ub[col] = Some(match &dn.ub[col] {
            Some(u) if u < &k_floor => u.clone(),
            _ => k_floor,
        });
        heap.push(dn);
    }

    // Up child: `x_col >= k_ceil`
    let up_ok = parent.ub[col].as_ref().is_none_or(|u| &k_ceil <= u);
    if up_ok {
        let mut up = parent.clone();
        up.bound_min = bound_min;
        up.lb[col] = Some(match &up.lb[col] {
            Some(l) if l > &k_ceil => l.clone(),
            _ => k_ceil,
        });
        heap.push(up);
    }
}

fn pick_unfixed_int(prob: &Problem, node: &ExactBnbNode) -> Option<(usize, BigRational)> {
    for (j, col) in prob.cols.iter().enumerate() {
        if !col.integer {
            continue;
        }
        match (&node.lb[j], &node.ub[j]) {
            (Some(l), Some(u)) if l == u => continue,
            (Some(l), Some(u)) => {
                let mid = ((l + u) / BigRational::from_integer(BigInt::from(2))).floor();
                return Some((j, mid));
            }
            (Some(l), None) => return Some((j, l.clone())),
            (None, Some(u)) => return Some((j, u - BigRational::one())),
            (None, None) => return Some((j, BigRational::zero())),
        }
    }
    None
}

fn verify_fixed_integers(
    prob: &Problem,
    x_float: &[f64],
    lp_opts: &Options,
    stats: &mut ExactStats,
) -> Result<Option<ExactSolution>, Error> {
    let mut fixed = prob.clone();
    for (j, col) in fixed.cols.iter_mut().enumerate() {
        if col.integer {
            let v = x_float[j].round();
            if !v.is_finite() || v.abs() > 9_007_199_254_740_992.0 || v < col.lb.ceil() || v > col.ub.floor() {
                return Ok(None);
            }
            col.lb = v;
            col.ub = v;
            col.integer = false;
        }
    }
    match solve_exact_lp(&fixed, lp_opts)? {
        ExactOutcome::Optimal(sol) => {
            accumulate_stats(stats, &sol.stats);
            Ok(Some(sol))
        }
        ExactOutcome::Infeasible(c) => {
            accumulate_stats(stats, &c.stats);
            Ok(None)
        }
        ExactOutcome::Unbounded(c) => {
            accumulate_stats(stats, &c.stats);
            Ok(None)
        }
        ExactOutcome::Stopped(_) => Ok(None),
    }
}

/// Scale rational ray `r` by the positive LCM of all denominators so every
/// component is an exact integer (`r_scaled[j] in Z`), preserving recession
/// cone membership for both continuous and integer variables!
fn scale_ray_integral(ray: &[BigRational]) -> Vec<BigRational> {
    let mut mult = BigInt::one();
    for v in ray {
        if !v.is_zero() {
            mult = mult.lcm(v.denom());
        }
    }
    let mq = BigRational::from_integer(mult);
    ray.iter().map(|v| v * &mq).collect()
}

/// Meyer's theorem for rational data: when the LP relaxation is unbounded, the
/// MIP is unbounded iff an integer-feasible point exists (in which case adding
/// positive integer multiples of the LCM-scaled LP recession ray yields an
/// exact unbounded family of integer-feasible solutions).
fn resolve_unbounded_mip(
    prob: &Problem,
    lp_ub_cert: &UnboundedCertificate,
    opts: &Options,
    start: Instant,
    deadline: Option<Instant>,
    mut stats: ExactStats,
) -> Result<ExactOutcome, Error> {
    let mut feas = prob.clone();
    feas.obj_offset = 0.0;
    for c in &mut feas.cols {
        c.obj = 0.0;
    }
    let rem = Options { time_limit: deadline.map(|d| d.saturating_duration_since(Instant::now())), ..opts.clone() };
    match solve_exact_mip(&feas, &rem)? {
        ExactOutcome::Optimal(feas_sol) => {
            accumulate_stats(&mut stats, &feas_sol.stats);
            stats.solve_time = start.elapsed();
            let point = feas_sol.values();
            let ray = scale_ray_integral(&lp_ub_cert.ray);
            Ok(ExactOutcome::Unbounded(UnboundedCertificate { point, ray, stats }))
        }
        ExactOutcome::Infeasible(c) => {
            accumulate_stats(&mut stats, &c.stats);
            stats.solve_time = start.elapsed();
            Ok(ExactOutcome::Infeasible(InfeasibilityCertificate { farkas: Vec::new(), stats }))
        }
        ExactOutcome::Stopped(l) => Ok(ExactOutcome::Stopped(l)),
        ExactOutcome::Unbounded(_) => unreachable!("zero-objective MIP cannot be unbounded"),
    }
}
