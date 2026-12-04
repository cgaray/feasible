//! Branch-and-bound solver for convex mixed-integer quadratic programs (MIQP):
//!
//! ```text
//!     minimize / maximize   c^T x + 0.5 * x^T Q x + offset
//!     subject to            rl <= A x <= ru,   lb <= x <= ub
//!                           x_j integer for j in I
//! ```
//!
//! Solves continuous convex QP relaxations at each node via [`super::solve_qp_bounds`],
//! with constraint bound propagation, pseudocost branching (with diagonal curvature
//! tie-breaking), best-bound / plunging node selection, and rounding + fixed-integer
//! QP polishing heuristics.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AO};
use std::time::Duration;

use crate::time::Instant;

use super::{MipSolver, solve_qp_bounds};
use crate::problem::{Problem, Row, Sense};
use crate::solution::{
    Branching, Error, Interrupt, LazyCutCallback, LazyCutResult, Limit, NodeSelection, Options, Outcome, Progress, ProgressEvent,
    Solution, Stats,
};

const FEAS_TOL: f64 = 1e-6;
const BOUND_TOL: f64 = 1e-7;

/// A pending branch-and-bound node in the open-node priority queue.
struct Node {
    /// Lower bound on the node's minimization objective (from parent relaxation).
    bound_min: f64,
    /// Parent relaxation objective (for pseudocost updates).
    parent_obj_min: f64,
    /// Branching variable that created this node (`None` for the root).
    branch_var: Option<usize>,
    /// True if this is the upward (`x_j >= ceil`) child, false for downward (`x_j <= floor`).
    branch_up: bool,
    /// Distance `ceil(x_j) - x_j` or `x_j - floor(x_j)` at the parent.
    branch_dist: f64,
    /// Node depth (root = 0).
    depth: u32,
    /// Variable lower and upper bounds at this node.
    lb: Vec<f64>,
    ub: Vec<f64>,
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.bound_min.to_bits() == other.bound_min.to_bits() && self.depth == other.depth
    }
}
impl Eq for Node {}

impl PartialOrd for Node {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Node {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap on `bound_min` (smaller minimization bound has higher priority).
        other.bound_min.total_cmp(&self.bound_min).then_with(|| self.depth.cmp(&other.depth))
    }
}

/// Row-wise constraint matrix used for fast node-level bound propagation.
struct RowView {
    rows: Vec<Vec<(usize, f64)>>,
}

impl RowView {
    fn from_problem(prob: &Problem) -> Self {
        let mut rows = vec![Vec::new(); prob.num_constrs()];
        for (j, col) in prob.cols.iter().enumerate() {
            for &(i, a) in &col.coefs {
                if a != 0.0 {
                    rows[i].push((j, a));
                }
            }
        }
        Self { rows }
    }

    /// Tighten `[lb, ub]` by constraint activity propagation and integer
    /// rounding (`ceil`/`floor`). Returns `false` if infeasibility is detected.
    fn propagate(&self, prob: &Problem, lb: &mut [f64], ub: &mut [f64]) -> bool {
        let n = prob.num_vars();
        for j in 0..n {
            if prob.cols[j].integer {
                if lb[j].is_finite() {
                    lb[j] = (lb[j] - 1e-9).ceil();
                }
                if ub[j].is_finite() {
                    ub[j] = (ub[j] + 1e-9).floor();
                }
            }
            if lb[j] > ub[j] + BOUND_TOL {
                return false;
            }
            if lb[j] > ub[j] {
                let mid = 0.5 * (lb[j] + ub[j]);
                lb[j] = mid;
                ub[j] = mid;
            }
        }

        for _pass in 0..8 {
            let mut changed = false;
            for (i, entries) in self.rows.iter().enumerate() {
                let r = &prob.rows[i];
                if !r.lb.is_finite() && !r.ub.is_finite() {
                    continue;
                }
                let mut min_act = 0.0;
                let mut max_act = 0.0;
                let mut min_inf = 0usize;
                let mut max_inf = 0usize;
                let mut min_inf_j = 0usize;
                let mut max_inf_j = 0usize;
                for &(j, a) in entries {
                    let (lo, hi) = if a > 0.0 { (lb[j], ub[j]) } else { (ub[j], lb[j]) };
                    if lo.is_finite() {
                        min_act += a * lo;
                    } else {
                        min_inf += 1;
                        min_inf_j = j;
                    }
                    if hi.is_finite() {
                        max_act += a * hi;
                    } else {
                        max_inf += 1;
                        max_inf_j = j;
                    }
                }
                if min_inf == 0 && r.ub.is_finite() && min_act > r.ub + 1e-7 * (1.0 + r.ub.abs()) {
                    return false;
                }
                if max_inf == 0 && r.lb.is_finite() && max_act < r.lb - 1e-7 * (1.0 + r.lb.abs()) {
                    return false;
                }

                // Tighten individual variable bounds when at most one infinite term exists.
                if r.ub.is_finite() && min_inf <= 1 {
                    for &(j, a) in entries {
                        let rest_min = if min_inf == 0 {
                            min_act - a * if a > 0.0 { lb[j] } else { ub[j] }
                        } else if min_inf_j == j {
                            min_act
                        } else {
                            continue;
                        };
                        let bound = (r.ub - rest_min) / a;
                        if a > 0.0 {
                            let new_u = if prob.cols[j].integer { (bound + 1e-9).floor() } else { bound };
                            if new_u < ub[j] - 1e-9 * (1.0 + ub[j].abs()) {
                                ub[j] = new_u;
                                changed = true;
                                if lb[j] > ub[j] + BOUND_TOL {
                                    return false;
                                }
                            }
                        } else {
                            let new_l = if prob.cols[j].integer { (bound - 1e-9).ceil() } else { bound };
                            if new_l > lb[j] + 1e-9 * (1.0 + lb[j].abs()) {
                                lb[j] = new_l;
                                changed = true;
                                if lb[j] > ub[j] + BOUND_TOL {
                                    return false;
                                }
                            }
                        }
                    }
                }
                if r.lb.is_finite() && max_inf <= 1 {
                    for &(j, a) in entries {
                        let rest_max = if max_inf == 0 {
                            max_act - a * if a > 0.0 { ub[j] } else { lb[j] }
                        } else if max_inf_j == j {
                            max_act
                        } else {
                            continue;
                        };
                        let bound = (r.lb - rest_max) / a;
                        if a > 0.0 {
                            let new_l = if prob.cols[j].integer { (bound - 1e-9).ceil() } else { bound };
                            if new_l > lb[j] + 1e-9 * (1.0 + lb[j].abs()) {
                                lb[j] = new_l;
                                changed = true;
                                if lb[j] > ub[j] + BOUND_TOL {
                                    return false;
                                }
                            }
                        } else {
                            let new_u = if prob.cols[j].integer { (bound + 1e-9).floor() } else { bound };
                            if new_u < ub[j] - 1e-9 * (1.0 + ub[j].abs()) {
                                ub[j] = new_u;
                                changed = true;
                                if lb[j] > ub[j] + BOUND_TOL {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        // Collapse any tiny `0 < lb - ub <= BOUND_TOL` ULP inversions left by
        // floating-point division so downstream callers always see `lb <= ub`.
        for j in 0..n {
            if lb[j] > ub[j] {
                if prob.cols[j].integer || lb[j] - ub[j] > BOUND_TOL {
                    return false;
                }
                let mid = (0.5 * (lb[j] + ub[j])).clamp(prob.cols[j].lb, prob.cols[j].ub);
                lb[j] = mid;
                ub[j] = mid;
            }
        }
        true
    }
}

/// Check whether `x` satisfies all variable bounds, integrality, and linear constraints.
fn is_mip_feasible(prob: &Problem, x: &[f64], int_tol: f64) -> bool {
    if x.len() != prob.num_vars() {
        return false;
    }
    for (j, col) in prob.cols.iter().enumerate() {
        let xj = x[j];
        if !xj.is_finite() {
            return false;
        }
        if xj < col.lb - FEAS_TOL * (1.0 + col.lb.abs()) || xj > col.ub + FEAS_TOL * (1.0 + col.ub.abs()) {
            return false;
        }
        if col.integer && (xj - xj.round()).abs() > int_tol {
            return false;
        }
    }
    let acts = prob.eval_activities(x);
    for (i, r) in prob.rows.iter().enumerate() {
        let a = acts[i];
        if r.lb.is_finite() && a < r.lb - FEAS_TOL * (1.0 + r.lb.abs()) {
            return false;
        }
        if r.ub.is_finite() && a > r.ub + FEAS_TOL * (1.0 + r.ub.abs()) {
            return false;
        }
    }
    true
}

/// Cutoff threshold in minimization sense below which a node can still improve
/// upon `best_inc_min` beyond `mip_gap`.
fn cutoff_min(best_inc_min: f64, mip_gap: f64) -> f64 {
    if !best_inc_min.is_finite() {
        return f64::INFINITY;
    }
    let tol = (mip_gap * best_inc_min.abs().max(1e-10)).max(1e-9);
    best_inc_min - tol
}

/// Relative gap between `inc_min` and `bound_min` (matching [`Progress::gap`]).
fn rel_gap(inc_min: f64, bound_min: f64) -> f64 {
    if !inc_min.is_finite() || !bound_min.is_finite() {
        return f64::INFINITY;
    }
    if inc_min <= bound_min { 0.0 } else { (inc_min - bound_min) / inc_min.abs().max(bound_min.abs()).max(1e-10) }
}

/// Try to turn a fractional relaxation solution `x_rel` into a feasible integer
/// solution via rounding, falling back to solving the fixed-integer continuous
/// QP subproblem when continuous variables are present.
#[allow(clippy::too_many_arguments)]
fn try_rounding_heuristic(
    prob: &Problem,
    rows: &RowView,
    x_rel: &[f64],
    node_lb: &[f64],
    node_ub: &[f64],
    int_vars: &[usize],
    has_cont: bool,
    int_tol: f64,
    remaining_time: Option<Duration>,
    iter_limit: Option<u64>,
    interrupt: Option<&Interrupt>,
    threads: usize,
) -> Option<(Vec<f64>, u64)> {
    let mut cand = x_rel.to_vec();
    for &j in int_vars {
        let r = x_rel[j].round().clamp(node_lb[j], node_ub[j]);
        cand[j] = r;
    }
    if !has_cont {
        return is_mip_feasible(prob, &cand, int_tol).then_some((cand, 0));
    }
    // Fix integer variables to rounded values and solve the continuous QP for
    // the optimal continuous completion.
    let mut sub_lb = node_lb.to_vec();
    let mut sub_ub = node_ub.to_vec();
    for &j in int_vars {
        sub_lb[j] = cand[j];
        sub_ub[j] = cand[j];
    }
    if !rows.propagate(prob, &mut sub_lb, &mut sub_ub) {
        return None;
    }
    let res = solve_qp_bounds(prob, &sub_lb, &sub_ub, false, remaining_time, iter_limit, interrupt, threads, false).ok()?;
    if let Outcome::Optimal(sol) = res {
        let mut x = sol.x;
        for &j in int_vars {
            x[j] = x[j].round();
        }
        if is_mip_feasible(prob, &x, int_tol) {
            return Some((x, sol.stats.iterations));
        }
    }
    None
}

/// Solve a convex mixed-integer quadratic program via outer approximation
/// with branch-and-bound fallback.
pub(crate) fn solve_miqp(prob: &Problem, opts: &Options, mip_solver: MipSolver<'_>) -> Result<Outcome, Error> {
    let start = Instant::now();
    let deadline = opts.time_limit.and_then(|d| start.checked_add(d));
    let remaining = || deadline.map(|d| d.saturating_duration_since(Instant::now()));
    let sign = if prob.sense == Sense::Maximize { -1.0 } else { 1.0 };

    let n = prob.num_vars();
    let mut root_lb: Vec<f64> = prob.cols.iter().map(|c| c.lb).collect();
    let mut root_ub: Vec<f64> = prob.cols.iter().map(|c| c.ub).collect();

    let rows = RowView::from_problem(prob);
    if !rows.propagate(prob, &mut root_lb, &mut root_ub) {
        return Ok(Outcome::Infeasible);
    }

    let int_vars: Vec<usize> = (0..n).filter(|&j| prob.cols[j].integer && root_lb[j] < root_ub[j]).collect();
    let has_cont = (0..n).any(|j| !prob.cols[j].integer);

    // Diagonal curvature `sign * Q_jj` for tie-breaking uninitialized pseudocosts.
    let mut q_diag = vec![0.0; n];
    for &(i, j, qv) in &prob.quad {
        if i == j {
            q_diag[i] = (sign * qv).max(0.0);
        }
    }

    let mut total_iters = 0u64;
    let mut nodes_done = 0u64;
    let mut best_inc_min = opts.objective_cutoff.map_or(f64::INFINITY, |c| sign * c);
    let mut best_x: Option<Vec<f64>> = None;

    // Seed incumbent from user-supplied `mip_start` if provided.
    if let Some(start_x) = &opts.mip_start
        && start_x.len() == n
    {
        if is_mip_feasible(prob, start_x, opts.int_tol) {
            let z_min = sign * prob.eval_objective(start_x);
            if z_min < best_inc_min {
                best_inc_min = z_min;
                best_x = Some(start_x.clone());
            }
        } else {
            let h_cap = opts.iteration_limit.map(|l| l.min(100)).or(Some(100));
            if let Some((x_h, iters)) = try_rounding_heuristic(
                prob,
                &rows,
                start_x,
                &root_lb,
                &root_ub,
                &int_vars,
                has_cont,
                opts.int_tol,
                remaining(),
                h_cap,
                opts.interrupt.as_ref(),
                opts.threads,
            ) {
                total_iters += iters;
                let z_min = sign * prob.eval_objective(&x_h);
                if z_min < best_inc_min {
                    best_inc_min = z_min;
                    best_x = Some(x_h);
                }
            }
        }
    }

    if opts.node_limit == Some(0) {
        if !super::ldl::is_psd(n, &prob.quad, sign) {
            return Err(Error::Unsupported("non-convex quadratic objective (Q is not positive semidefinite)".into()));
        }
        let best = best_x.map(|x| build_solution(prob, x, total_iters, 0, start, f64::NEG_INFINITY, sign));
        return Ok(Outcome::Stopped { limit: Limit::Nodes, best });
    }

    // Solve root QP relaxation (with PSD convexity verification).
    let root_iter_rem = opts.iteration_limit.map(|l| l.saturating_sub(total_iters));
    let root_out = solve_qp_bounds(
        prob,
        &root_lb,
        &root_ub,
        true,
        remaining(),
        root_iter_rem,
        opts.interrupt.as_ref(),
        opts.threads,
        opts.verbose,
    )?;

    let root_sol = match root_out {
        Outcome::Infeasible => return Ok(Outcome::Infeasible),
        Outcome::Unbounded => {
            // An unbounded continuous QP relaxation does not prove MIQP
            // unboundedness if no integer-feasible point exists.
            let mut feas = prob.clone();
            feas.quad.clear();
            feas.obj_offset = 0.0;
            for c in &mut feas.cols {
                c.obj = 0.0;
            }
            let feas_opts = Options { objective_cutoff: None, mip_start: None, time_limit: remaining(), ..opts.clone() };
            return match mip_solver(&feas, &feas_opts)? {
                Outcome::Infeasible => Ok(Outcome::Infeasible),
                Outcome::Stopped { limit, .. } => Ok(Outcome::Stopped { limit, best: None }),
                Outcome::Optimal(_) | Outcome::Unbounded => Ok(Outcome::Unbounded),
            };
        }
        Outcome::Stopped { limit, .. } => {
            let best = best_x.map(|x| build_solution(prob, x, total_iters, nodes_done, start, f64::NEG_INFINITY, sign));
            return Ok(Outcome::Stopped { limit, best });
        }
        Outcome::Optimal(sol) => sol,
    };

    total_iters += root_sol.stats.iterations;
    nodes_done += 1;
    let root_obj_min = sign * root_sol.objective();
    let mut global_bound_min = root_obj_min;

    let emit_progress = |event: ProgressEvent, nodes: u64, open: usize, iters: u64, inc_min: f64, bnd_min: f64| {
        if let Some(cb) = &opts.progress {
            let p = Progress {
                event,
                elapsed: start.elapsed(),
                nodes,
                open_nodes: open,
                iterations: iters,
                incumbent: if inc_min.is_finite() { Some(sign * inc_min) } else { None },
                bound: sign * bnd_min,
            };
            (cb.0)(&p);
        }
    };

    // Try root rounding / continuous QP completion whether or not integer
    // variables are already within `int_tol`: rounding a variable within
    // `int_tol` that carries a large constraint coefficient can otherwise
    // violate linear constraints or change the objective.
    let h_cap = opts.iteration_limit.map(|l| l.saturating_sub(total_iters).min(100)).or(Some(100));
    if let Some((x_h, iters)) = try_rounding_heuristic(
        prob,
        &rows,
        &root_sol.x,
        &root_lb,
        &root_ub,
        &int_vars,
        has_cont,
        opts.int_tol,
        remaining(),
        h_cap,
        opts.interrupt.as_ref(),
        opts.threads,
    ) {
        total_iters += iters;
        let z_min = sign * prob.eval_objective(&x_h);
        if z_min < best_inc_min {
            best_inc_min = z_min;
            best_x = Some(x_h);
            emit_progress(ProgressEvent::Solution, nodes_done, 0, total_iters, best_inc_min, global_bound_min);
        }
    }
    emit_progress(ProgressEvent::Root, nodes_done, 0, total_iters, best_inc_min, global_bound_min);

    if rel_gap(best_inc_min, global_bound_min) <= opts.mip_gap
        && let Some(x) = best_x
    {
        let bnd = global_bound_min.min(best_inc_min);
        let sol = build_solution(prob, x, total_iters, nodes_done, start, bnd, sign);
        return Ok(Outcome::Optimal(sol));
    }

    let root_branch = select_branch_var(&root_sol.x, &int_vars, &q_diag, &[], &[], &[], &[], opts).or_else(|| {
        int_vars
            .iter()
            .copied()
            .filter(|&j| root_lb[j] < root_ub[j])
            .max_by(|&a, &b| {
                (root_sol.x[a] - root_sol.x[a].round()).abs().total_cmp(&(root_sol.x[b] - root_sol.x[b].round()).abs())
            })
            .map(|j| (j, root_sol.x[j]))
    });

    if let Some((bvar, frac_val)) = root_branch {
        // Outer Approximation (Duran & Grossmann 1986; Fletcher & Leyffer 1994):
        // linearize the convex quadratic term `0.5 * x^T (sign * Q) x <= eta` via
        // globally valid gradient cuts and solve MILP masters with our parallel
        // MIP engine (reusing dual simplex warm-starts, cuts, symmetry, and
        // conflict learning). Falls back to QP branch-and-bound if OA hits its
        // round limit or an unbounded linear master.
        if opts.branching == Branching::Pseudocost
            && opts.node_selection == NodeSelection::Hybrid
            && opts.node_limit.is_none()
            && opts.iteration_limit.is_none()
            && let Some(oa_out) = try_outer_approximation(
                prob,
                &rows,
                &root_lb,
                &root_ub,
                &int_vars,
                has_cont,
                sign,
                &root_sol.x,
                &mut best_inc_min,
                &mut best_x,
                &mut global_bound_min,
                &mut total_iters,
                &mut nodes_done,
                start,
                deadline,
                opts,
                mip_solver,
            )?
        {
            return Ok(oa_out);
        }

        // Initialize pseudocost tables and open-node heap.
        let mut pc_down_sum = vec![0.0; n];
        let mut pc_down_cnt = vec![0u32; n];
        let mut pc_up_sum = vec![0.0; n];
        let mut pc_up_cnt = vec![0u32; n];

        let mut heap: BinaryHeap<Node> = BinaryHeap::new();
        let (left, right) = make_children(&root_lb, &root_ub, bvar, frac_val, root_obj_min, 1);
        heap.push(left);
        heap.push(right);

        let mut current: Option<Node> = None;
        let mut stop_limit: Option<Limit> = None;
        let mut min_pruned_bound = f64::INFINITY;
        let mut last_heartbeat = Instant::now();

        loop {
            let node = match current.take() {
                Some(n) => n,
                None => match heap.pop() {
                    Some(n) => n,
                    None => break,
                },
            };

            // Update global bound from remaining open nodes (including `node`).
            global_bound_min = match heap.peek() {
                Some(top) => node.bound_min.min(top.bound_min),
                None => node.bound_min,
            };
            if best_x.is_some() && rel_gap(best_inc_min, global_bound_min) <= opts.mip_gap {
                break;
            }

            // Check limits.
            if opts.interrupt.as_ref().is_some_and(Interrupt::is_triggered) {
                stop_limit = Some(Limit::Interrupted);
                break;
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                stop_limit = Some(Limit::Time);
                break;
            }
            if opts.node_limit.is_some_and(|l| nodes_done >= l) {
                stop_limit = Some(Limit::Nodes);
                break;
            }
            if opts.iteration_limit.is_some_and(|l| total_iters >= l) {
                stop_limit = Some(Limit::Iterations);
                break;
            }

            // Prune by bound before solving.
            if node.bound_min >= cutoff_min(best_inc_min, opts.mip_gap) {
                min_pruned_bound = min_pruned_bound.min(node.bound_min);
                continue;
            }

            let mut n_lb = node.lb;
            let mut n_ub = node.ub;
            if !rows.propagate(prob, &mut n_lb, &mut n_ub) {
                continue;
            }

            let iter_rem = opts.iteration_limit.map(|l| l.saturating_sub(total_iters));
            let res =
                solve_qp_bounds(prob, &n_lb, &n_ub, false, remaining(), iter_rem, opts.interrupt.as_ref(), opts.threads, false);
            let sol = match res {
                Ok(Outcome::Optimal(s)) => s,
                Ok(Outcome::Infeasible) => continue,
                Ok(Outcome::Unbounded) => continue,
                Ok(Outcome::Stopped { limit, .. }) => {
                    stop_limit = Some(limit);
                    break;
                }
                Err(_) => {
                    // Numerical issue on a child relaxation: do not falsely prune.
                    stop_limit = Some(Limit::Iterations);
                    break;
                }
            };

            total_iters += sol.stats.iterations;
            nodes_done += 1;
            let node_obj_min = sign * sol.objective();

            // Update pseudocost for the variable branched to reach this node.
            if let Some(bv) = node.branch_var {
                let delta = (node_obj_min - node.parent_obj_min).max(0.0);
                let rate = delta / node.branch_dist.max(1e-6);
                if node.branch_up {
                    pc_up_sum[bv] += rate;
                    pc_up_cnt[bv] += 1;
                } else {
                    pc_down_sum[bv] += rate;
                    pc_down_cnt[bv] += 1;
                }
            }

            if node_obj_min >= cutoff_min(best_inc_min, opts.mip_gap) {
                min_pruned_bound = min_pruned_bound.min(node_obj_min);
                continue;
            }

            let mut node_branch =
                select_branch_var(&sol.x, &int_vars, &q_diag, &pc_down_sum, &pc_down_cnt, &pc_up_sum, &pc_up_cnt, opts);
            if node_branch.is_none() {
                // All integer variables are within `int_tol`: solve/verify the exact
                // rounded completion rather than trusting unrounded continuous values.
                let h_cap = opts.iteration_limit.map(|l| l.saturating_sub(total_iters).min(100)).or(Some(100));
                if let Some((x_h, iters)) = try_rounding_heuristic(
                    prob,
                    &rows,
                    &sol.x,
                    &n_lb,
                    &n_ub,
                    &int_vars,
                    has_cont,
                    opts.int_tol,
                    remaining(),
                    h_cap,
                    opts.interrupt.as_ref(),
                    opts.threads,
                ) {
                    total_iters += iters;
                    let z_min = sign * prob.eval_objective(&x_h);
                    if z_min < best_inc_min {
                        best_inc_min = z_min;
                        best_x = Some(x_h);
                        emit_progress(
                            ProgressEvent::Solution,
                            nodes_done,
                            heap.len(),
                            total_iters,
                            best_inc_min,
                            global_bound_min,
                        );
                    }
                }
                if node_obj_min >= cutoff_min(best_inc_min, opts.mip_gap) {
                    min_pruned_bound = min_pruned_bound.min(node_obj_min);
                    continue;
                }
                // If the rounded completion was infeasible or did not close the
                // node's bound gap, split any remaining unfixed integer variable.
                node_branch = int_vars
                    .iter()
                    .copied()
                    .filter(|&j| n_lb[j] < n_ub[j])
                    .max_by(|&a, &b| (sol.x[a] - sol.x[a].round()).abs().total_cmp(&(sol.x[b] - sol.x[b].round()).abs()))
                    .map(|j| (j, sol.x[j]));
            }

            if let Some((cj, cval)) = node_branch {
                // Periodic rounding heuristic.
                if (nodes_done <= 16 || nodes_done.is_multiple_of(8))
                    && let Some((x_h, iters)) = try_rounding_heuristic(
                        prob,
                        &rows,
                        &sol.x,
                        &n_lb,
                        &n_ub,
                        &int_vars,
                        has_cont,
                        opts.int_tol,
                        remaining(),
                        opts.iteration_limit.map(|l| l.saturating_sub(total_iters).min(100)).or(Some(100)),
                        opts.interrupt.as_ref(),
                        opts.threads,
                    )
                {
                    total_iters += iters;
                    let z_min = sign * prob.eval_objective(&x_h);
                    if z_min < best_inc_min {
                        best_inc_min = z_min;
                        best_x = Some(x_h);
                        emit_progress(
                            ProgressEvent::Solution,
                            nodes_done,
                            heap.len(),
                            total_iters,
                            best_inc_min,
                            global_bound_min,
                        );
                        if node_obj_min >= cutoff_min(best_inc_min, opts.mip_gap) {
                            min_pruned_bound = min_pruned_bound.min(node_obj_min);
                            continue;
                        }
                    }
                }

                let (left, right) = make_children(&n_lb, &n_ub, cj, cval, node_obj_min, node.depth + 1);
                match opts.node_selection {
                    NodeSelection::BestBound => {
                        heap.push(left);
                        heap.push(right);
                    }
                    NodeSelection::DepthFirst | NodeSelection::Hybrid => {
                        // Plunge into the child closer to `cval` (or with lower pseudocost estimate).
                        let f = cval - cval.floor();
                        let dive_right = f > 0.5;
                        if dive_right {
                            heap.push(left);
                            current = Some(right);
                        } else {
                            heap.push(right);
                            current = Some(left);
                        }
                    }
                }
            }

            if last_heartbeat.elapsed() >= Duration::from_secs(1) {
                emit_progress(
                    ProgressEvent::Heartbeat,
                    nodes_done,
                    heap.len() + usize::from(current.is_some()),
                    total_iters,
                    best_inc_min,
                    global_bound_min,
                );
                last_heartbeat = Instant::now();
            }
        }

        if let Some(limit) = stop_limit {
            let best = best_x.map(|x| build_solution(prob, x, total_iters, nodes_done, start, global_bound_min, sign));
            return Ok(Outcome::Stopped { limit, best });
        }
        match best_x {
            Some(x) => {
                let open_min = heap
                    .peek()
                    .map_or(f64::INFINITY, |n| n.bound_min)
                    .min(current.as_ref().map_or(f64::INFINITY, |n| n.bound_min));
                let bnd = open_min.min(min_pruned_bound).min(best_inc_min);
                Ok(Outcome::Optimal(build_solution(prob, x, total_iters, nodes_done, start, bnd, sign)))
            }
            None => Ok(Outcome::Infeasible),
        }
    } else {
        // All integer variables were already fixed at the root.
        match best_x {
            Some(x) => {
                let bnd = root_obj_min.min(best_inc_min);
                Ok(Outcome::Optimal(build_solution(prob, x, total_iters, nodes_done, start, bnd, sign)))
            }
            None => Ok(Outcome::Infeasible),
        }
    }
}

fn make_children(lb: &[f64], ub: &[f64], var: usize, val: f64, parent_obj_min: f64, depth: u32) -> (Node, Node) {
    let mut fl = val.floor();
    if lb[var].is_finite() && fl < lb[var] {
        fl = lb[var];
    }
    if ub[var].is_finite() && fl >= ub[var] {
        fl = ub[var] - 1.0;
    }
    let cl = fl + 1.0;
    let mut l_ub = ub.to_vec();
    l_ub[var] = fl;
    let left = Node {
        bound_min: parent_obj_min,
        parent_obj_min,
        branch_var: Some(var),
        branch_up: false,
        branch_dist: (val - fl).max(1e-6),
        depth,
        lb: lb.to_vec(),
        ub: l_ub,
    };
    let mut r_lb = lb.to_vec();
    r_lb[var] = cl;
    let right = Node {
        bound_min: parent_obj_min,
        parent_obj_min,
        branch_var: Some(var),
        branch_up: true,
        branch_dist: (cl - val).max(1e-6),
        depth,
        lb: r_lb,
        ub: ub.to_vec(),
    };
    (left, right)
}

#[allow(clippy::too_many_arguments)]
fn select_branch_var(
    x: &[f64],
    int_vars: &[usize],
    q_diag: &[f64],
    pc_down_sum: &[f64],
    pc_down_cnt: &[u32],
    pc_up_sum: &[f64],
    pc_up_cnt: &[u32],
    opts: &Options,
) -> Option<(usize, f64)> {
    let mut avg_down = 1.0f64;
    let mut avg_up = 1.0f64;
    if !pc_down_cnt.is_empty() {
        let (mut sd, mut cd, mut su, mut cu) = (0.0, 0u32, 0.0, 0u32);
        for &j in int_vars {
            sd += pc_down_sum[j];
            cd += pc_down_cnt[j];
            su += pc_up_sum[j];
            cu += pc_up_cnt[j];
        }
        if cd > 0 {
            avg_down = (sd / cd as f64).max(1e-6);
        }
        if cu > 0 {
            avg_up = (su / cu as f64).max(1e-6);
        }
    }

    let mut best: Option<(usize, f64, f64)> = None;
    for &j in int_vars {
        let xj = x[j];
        let f = xj - xj.floor();
        let dist = f.min(1.0 - f);
        if dist <= opts.int_tol {
            continue;
        }
        match opts.branching {
            Branching::FirstFractional => return Some((j, xj)),
            Branching::LastFractional => best = Some((j, xj, 0.0)),
            Branching::MostFractional => {
                if best.is_none_or(|(_, _, bs)| dist > bs) {
                    best = Some((j, xj, dist));
                }
            }
            Branching::Pseudocost => {
                let d_rate = if pc_down_cnt.get(j).copied().unwrap_or(0) > 0 {
                    pc_down_sum[j] / pc_down_cnt[j] as f64
                } else {
                    avg_down * (1.0 + q_diag[j])
                };
                let u_rate = if pc_up_cnt.get(j).copied().unwrap_or(0) > 0 {
                    pc_up_sum[j] / pc_up_cnt[j] as f64
                } else {
                    avg_up * (1.0 + q_diag[j])
                };
                let est_d = (d_rate * f).max(1e-6);
                let est_u = (u_rate * (1.0 - f)).max(1e-6);
                let score = est_d * est_u;
                if best.is_none_or(|(_, _, bs)| score > bs) {
                    best = Some((j, xj, score));
                }
            }
        }
    }
    best.map(|(j, xj, _)| (j, xj))
}

fn build_solution(
    prob: &Problem,
    x: Vec<f64>,
    iterations: u64,
    nodes: u64,
    start: Instant,
    bound_min: f64,
    sign: f64,
) -> Solution {
    let objective = prob.eval_objective(&x);
    let activities = prob.eval_activities(&x);
    let best_bound = if bound_min.is_finite() { sign * bound_min } else { sign * f64::NEG_INFINITY };
    Solution {
        objective,
        x,
        activities,
        duals: None,
        reduced_costs: None,
        basis: None,
        certified: None,
        stats: Stats { iterations, nodes, solve_time: start.elapsed(), best_bound },
    }
}

/// Evaluate `0.5 * x^T R x` and `rx = R x` for symmetric upper/lower entries `quad`.
fn eval_quad_entries(n: usize, quad: &[(usize, usize, f64)], x: &[f64]) -> (f64, Vec<f64>) {
    let mut qx = vec![0.0; n];
    for &(i, j, qv) in quad {
        qx[i] += qv * x[j];
        if i != j {
            qx[j] += qv * x[i];
        }
    }
    let mut xqx = 0.0;
    for j in 0..n {
        xqx += x[j] * qx[j];
    }
    ((0.5 * xqx).max(0.0), qx)
}

/// Append the globally valid outer-approximation cut
/// `(R * x_k)^T x - eta <= 0.5 * x_k^T R x_k` to `master`.
fn add_oa_cut(master: &mut Problem, n: usize, quad: &[(usize, usize, f64)], eta_col: usize, x_k: &[f64]) {
    let (quad_val, qx) = eval_quad_entries(n, quad, x_k);
    let row_idx = master.rows.len();
    master.rows.push(Row { lb: f64::NEG_INFINITY, ub: quad_val });
    for (j, &g) in qx.iter().enumerate() {
        if g != 0.0 {
            master.cols[j].coefs.push((row_idx, g));
        }
    }
    master.cols[eta_col].coefs.push((row_idx, -1.0));
}

/// Build a `>=`-form lazy OA cut `(coefs, rhs)` representing
/// `eta - (R * x_k)^T x >= -0.5 * x_k^T R x_k`,
/// safely relaxing any tiny coefficients (`|g| < 1e-6 * max(1, |g|_inf)`) using
/// variable bounds so the cut dynamism stays well below `1e7` while remaining
/// 100% globally valid.
fn build_oa_cut_ge(
    n: usize,
    quad: &[(usize, usize, f64)],
    root_lb: &[f64],
    root_ub: &[f64],
    eta_col: usize,
    x_k: &[f64],
) -> (Vec<(usize, f64)>, f64) {
    let (quad_val, qx) = eval_quad_entries(n, quad, x_k);
    let g_max = qx.iter().fold(1.0f64, |m, &g| m.max(g.abs()));
    let tiny = 1e-10 * g_max;
    let max_shift = 1e-8 * quad_val.abs().max(1e-6);
    let mut coefs = Vec::new();
    let mut rhs = -quad_val;
    for (j, &g) in qx.iter().enumerate() {
        if g == 0.0 {
            continue;
        }
        if g.abs() < tiny {
            // Only relax `-g * x_j` to a global bound when the RHS shift at `x_k`
            // is negligible; otherwise keep the term so the cut remains tight at `x_k`.
            let bd = if g > 0.0 { root_lb[j] } else { root_ub[j] };
            if bd.is_finite() && (g * (bd - x_k[j])).abs() <= max_shift {
                rhs += g * bd;
                continue;
            }
        }
        coefs.push((j, -g));
    }
    coefs.push((eta_col, 1.0));
    (coefs, rhs)
}

/// Detect binary indicator variables `z` such that `z = 0 => x_j = 0` for each
/// variable `j`, enabling Frangioni–Gentile (2006) perspective cuts
/// `eta_t >= (q_j * x_bar) * x_j - (0.5 * q_j * x_bar^2) * z`.
fn detect_binary_indicators(prob: &Problem, rows: &RowView, root_lb: &[f64], root_ub: &[f64]) -> Vec<Option<usize>> {
    let n = prob.num_vars();
    let is_bin = |j: usize| prob.cols[j].integer && root_lb[j] >= -1e-9 && root_ub[j] <= 1.0 + 1e-9;

    // For each variable x, track candidate binary z that imply x <= 0 or x >= 0 when z = 0.
    let mut ub_zero: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut lb_zero: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (i, r) in prob.rows.iter().enumerate() {
        let entries = &rows.rows[i];
        if entries.len() != 2 {
            continue;
        }
        let [(c0, a0), (c1, a1)] = [entries[0], entries[1]];
        let pairs = [(c0, a0, c1), (c1, a1, c0)];
        for (x, ax, z) in pairs {
            if x == z || !is_bin(z) || ax.abs() <= 1e-12 {
                continue;
            }
            if r.ub.is_finite() && r.ub.abs() <= 1e-12 * ax.abs() {
                // z = 0 => ax * x <= 0
                if ax > 0.0 {
                    ub_zero[x].push(z);
                } else {
                    lb_zero[x].push(z);
                }
            }
            if r.lb.is_finite() && r.lb.abs() <= 1e-12 * ax.abs() {
                // z = 0 => ax * x >= 0
                if ax > 0.0 {
                    lb_zero[x].push(z);
                } else {
                    ub_zero[x].push(z);
                }
            }
        }
    }

    let mut indicator = vec![None; n];
    for x in 0..n {
        let base_lb = root_lb[x] >= -1e-12;
        let base_ub = root_ub[x] <= 1e-12;
        if base_lb && base_ub {
            continue; // x is already fixed to 0
        }
        if base_lb {
            if let Some(&z) = ub_zero[x].first() {
                indicator[x] = Some(z);
            }
        } else if base_ub {
            if let Some(&z) = lb_zero[x].first() {
                indicator[x] = Some(z);
            }
        } else if let Some(&z) = ub_zero[x].iter().find(|z| lb_zero[x].contains(z)) {
            indicator[x] = Some(z);
        }
    }
    indicator
}

/// Build a `>=`-form 1D OA or perspective cut for `eta_col >= 0.5 * qj * x_j^2`
/// (or `0.5 * qj * x_j^2 / z` when binary indicator `ind = Some(z)` proves `z = 0 => x_j = 0`).
fn build_1d_cut_ge(j: usize, qj: f64, eta_col: usize, ind: Option<usize>, x0: f64) -> Option<(Vec<(usize, f64)>, f64)> {
    let g = qj * x0;
    if g.abs() <= 1e-12 {
        return None;
    }
    let q0 = 0.5 * qj * x0 * x0;
    if let Some(z) = ind {
        let amax = g.abs().max(q0).max(1.0);
        if q0 >= 1e-6 * amax && g.abs() >= 1e-6 * amax {
            return Some((vec![(j, -g), (z, q0), (eta_col, 1.0)], 0.0));
        }
    }
    Some((vec![(j, -g), (eta_col, 1.0)], -q0))
}

/// Single-tree Quesada–Grossmann LP/NLP-based branch-and-bound for convex MIQPs.
///
/// Builds a single linear MILP master with epigraph variable(s) `eta >= 0` and
/// attaches a lazy-cut callback that generates globally valid gradient/perspective
/// cuts and polishes fixed-integer continuous QP completions inside a single
/// parallel MIP tree.
/// Returns `Some(outcome)` when solved/infeasible/stopped, or `None` to fall back
/// to QP branch-and-bound (e.g. if the linearized master is unbounded).
#[allow(clippy::too_many_arguments)]
fn try_outer_approximation(
    prob: &Problem,
    rows: &RowView,
    root_lb: &[f64],
    root_ub: &[f64],
    int_vars: &[usize],
    has_cont: bool,
    sign: f64,
    root_x: &[f64],
    best_inc_min: &mut f64,
    best_x: &mut Option<Vec<f64>>,
    global_bound_min: &mut f64,
    total_iters: &mut u64,
    nodes_done: &mut u64,
    start: Instant,
    deadline: Option<Instant>,
    opts: &Options,
    mip_solver: MipSolver<'_>,
) -> Result<Option<Outcome>, Error> {
    let n = prob.num_vars();
    let remaining = || deadline.map(|d| d.saturating_duration_since(Instant::now()));

    // Decompose `sign * Q = D + R` where `D >= 0` is diagonal and `R >= 0`:
    // 1. Purely diagonal `Q` (>= 2 positive terms): disaggregate completely (`R = 0`)
    //    into sparse per-variable epigraphs `eta_t >= 0.5 q_j x_j^2` (or perspective
    //    cones `0.5 q_j x_j^2 / z_j` when semi-continuous) (Hijazi–Bonami–Ouorou 2014).
    // 2. Diagonally-dominant non-diagonal `Q`: extract Gershgorin diagonal slack
    //    `d_j = max(0, Q_jj - sum_{k != j} |Q_jk|)` for semi-continuous variables so
    //    `D` gets Frangioni–Gentile perspective cuts while `R = Q - D` stays diagonally
    //    dominant (hence guaranteed PSD by Gershgorin's circle theorem).
    // 3. General non-diagonal `Q`: monolithic epigraph on `R = sign * Q`.
    let indicators = detect_binary_indicators(prob, rows, root_lb, root_ub);
    let fixed: Vec<bool> = (0..n).map(|j| root_lb[j].is_finite() && root_lb[j] == root_ub[j]).collect();
    let mut fixed_const = 0.0;
    let mut fixed_lin = vec![0.0; n];
    let mut active_quad: Vec<(usize, usize, f64)> = Vec::with_capacity(prob.quad.len());
    let mut diag = vec![0.0; n];
    let mut off_abs = vec![0.0; n];
    let mut has_off_diag = false;
    for &(i, j, qv) in &prob.quad {
        let sq = sign * qv;
        if sq == 0.0 {
            continue;
        }
        if i == j {
            if fixed[i] {
                fixed_const += 0.5 * sq * root_lb[i] * root_lb[i];
            } else {
                diag[i] += sq;
                active_quad.push((i, j, sq));
            }
        } else if fixed[i] && fixed[j] {
            fixed_const += sq * root_lb[i] * root_lb[j];
        } else if fixed[i] {
            fixed_lin[j] += sq * root_lb[i];
        } else if fixed[j] {
            fixed_lin[i] += sq * root_lb[j];
        } else {
            has_off_diag = true;
            off_abs[i] += sq.abs();
            off_abs[j] += sq.abs();
            active_quad.push((i, j, sq));
        }
    }
    let (diag_terms, rem_quad): (Vec<(usize, f64)>, Vec<(usize, usize, f64)>) = if !has_off_diag {
        let terms: Vec<(usize, f64)> = diag.iter().enumerate().filter(|&(_, &q)| q > 0.0).map(|(j, &q)| (j, q)).collect();
        if terms.len() >= 2 || (terms.len() == 1 && indicators[terms[0].0].is_some()) {
            (terms, Vec::new())
        } else {
            (Vec::new(), active_quad)
        }
    } else {
        let diag_dom = (0..n).all(|i| fixed[i] || diag[i] >= off_abs[i]);
        if diag_dom {
            let mut extracted = Vec::new();
            let mut rem_diag = diag.clone();
            for j in 0..n {
                if !fixed[j] && indicators[j].is_some() {
                    let dj = (diag[j] - off_abs[j]).max(0.0);
                    if dj > 1e-12 {
                        extracted.push((j, dj));
                        rem_diag[j] = (diag[j] - dj).max(0.0);
                    }
                }
            }
            if !extracted.is_empty() {
                let mut rq = Vec::new();
                for (j, &rj) in rem_diag.iter().enumerate() {
                    if !fixed[j] && (rj > 1e-15 || (off_abs[j] > 0.0 && rj > 0.0)) {
                        rq.push((j, j, rj));
                    }
                }
                for &(i, j, sq) in &active_quad {
                    if i != j {
                        rq.push((i, j, sq));
                    }
                }
                (extracted, rq)
            } else {
                (Vec::new(), active_quad)
            }
        } else {
            (Vec::new(), active_quad)
        }
    };
    let has_rem = !rem_quad.is_empty();

    // Build linear MILP master in minimization form with epigraph variable(s) `eta >= 0`.
    let mut master = prob.clone();
    master.sense = Sense::Minimize;
    master.obj_offset = sign * prob.obj_offset + fixed_const;
    master.quad.clear();
    for j in 0..n {
        master.cols[j].obj = master.cols[j].obj * sign + fixed_lin[j];
        master.cols[j].lb = root_lb[j];
        master.cols[j].ub = root_ub[j];
    }

    let n_diag = diag_terms.len();
    let n_eta = n_diag + usize::from(has_rem);
    let eta_cols: Vec<usize> = (0..n_eta).map(|_| master.add_var(0.0.., 1.0).index()).collect();

    // Seed each disaggregated 1D parabola / perspective cone with sparse tangent cuts.
    for (t, &(j, qj)) in diag_terms.iter().enumerate() {
        let ind = indicators[j];
        let mut pts = Vec::with_capacity(4);
        if let Some(z) = ind
            && root_x[z] > 1e-6
        {
            let mut x_ray = root_x[j] / root_x[z];
            if root_lb[j].is_finite() {
                x_ray = x_ray.max(root_lb[j]);
            }
            if root_ub[j].is_finite() {
                x_ray = x_ray.min(root_ub[j]);
            }
            pts.push(x_ray);
        } else {
            pts.push(root_x[j]);
        }
        if let Some(inc) = best_x.as_ref() {
            pts.push(inc[j]);
        }
        if root_lb[j].is_finite() && root_ub[j].is_finite() && root_ub[j] > root_lb[j] + 1e-9 {
            if root_lb[j] < -1e-9 {
                pts.push(root_lb[j]);
            }
            pts.push(0.5 * (root_lb[j] + root_ub[j]));
            pts.push(root_ub[j]);
        }
        let mut seeded: Vec<f64> = Vec::new();
        for x0 in pts {
            if x0.abs() < 1e-9 || seeded.iter().any(|&s| (s - x0).abs() <= 1e-6 * (1.0 + x0.abs())) {
                continue;
            }
            let g = qj * x0;
            let q0 = 0.5 * qj * x0 * x0;
            if g.abs() <= 1e-12 {
                continue;
            }
            if ind.is_some() {
                let amax = g.abs().max(q0).max(1.0);
                if q0 < 1e-6 * amax {
                    continue;
                }
            }
            seeded.push(x0);
            let row_idx = master.rows.len();
            if let Some(z) = ind {
                // Perspective cut: g * x_j - q0 * z - eta_t <= 0
                master.rows.push(Row { lb: f64::NEG_INFINITY, ub: 0.0 });
                master.cols[j].coefs.push((row_idx, g));
                master.cols[z].coefs.push((row_idx, -q0));
                master.cols[eta_cols[t]].coefs.push((row_idx, -1.0));
            } else {
                master.rows.push(Row { lb: f64::NEG_INFINITY, ub: q0 });
                master.cols[j].coefs.push((row_idx, g));
                master.cols[eta_cols[t]].coefs.push((row_idx, -1.0));
            }
        }
    }
    if has_rem {
        let rem_eta_col = eta_cols[n_diag];
        add_oa_cut(&mut master, n, &rem_quad, rem_eta_col, root_x);
        if let Some(inc) = best_x.as_ref() {
            add_oa_cut(&mut master, n, &rem_quad, rem_eta_col, inc);
        }
    }

    // Shared state captured by the thread-safe lazy-cut callback.
    let cb_prob = Arc::new(prob.clone());
    let cb_rows = Arc::new(RowView::from_problem(prob));
    let cb_lb = Arc::new(root_lb.to_vec());
    let cb_ub = Arc::new(root_ub.to_vec());
    let cb_int = Arc::new(int_vars.to_vec());
    let cb_diag = Arc::new(diag_terms.clone());
    let cb_rem = Arc::new(rem_quad.clone());
    let cb_ind = Arc::new(indicators);
    let cb_eta = Arc::new(eta_cols.clone());
    let cb_int_tol = opts.int_tol;
    let cb_interrupt = opts.interrupt.clone();
    let cb_qp_iters = Arc::new(AtomicU64::new(0));
    let cb_qp_iters_ref = Arc::clone(&cb_qp_iters);

    let lazy_cb = LazyCutCallback(Arc::new(move |x_full: &[f64], is_integer: bool| {
        if x_full.len() < n + n_eta {
            return LazyCutResult { cuts: Vec::new(), polished: None, leaf_resolved: false };
        }
        let mut x_k = x_full[..n].to_vec();
        if is_integer {
            for &j in cb_int.iter() {
                x_k[j] = x_k[j].round();
            }
        }

        let eval_epigraph = |xv: &[f64]| -> Vec<f64> {
            let mut xp = Vec::with_capacity(n + n_eta);
            xp.extend_from_slice(xv);
            for &(j, qj) in cb_diag.iter() {
                xp.push(0.5 * qj * xv[j] * xv[j]);
            }
            if has_rem {
                let (qr, _) = eval_quad_entries(n, &cb_rem, xv);
                xp.push(qr);
            }
            xp
        };

        if !is_integer {
            // Cheap globally valid gradient/perspective cuts at fractional node LPs (zero QP solves).
            let mut cuts = Vec::new();
            for (t, &(j, qj)) in cb_diag.iter().enumerate() {
                let xj = x_k[j];
                let et = x_full[n + t];
                if let Some(z) = cb_ind[j] {
                    let zj = x_k[z];
                    if zj > 1e-6 {
                        let mut x_bar = xj / zj;
                        if cb_lb[j].is_finite() {
                            x_bar = x_bar.max(cb_lb[j]);
                        }
                        if cb_ub[j].is_finite() {
                            x_bar = x_bar.min(cb_ub[j]);
                        }
                        let lhs_p = et - (qj * x_bar) * xj + (0.5 * qj * x_bar * x_bar) * zj;
                        let frac_tol = 1e-4 * (1.0 + (0.5 * qj * xj * x_bar).abs() + et.abs());
                        if lhs_p < -frac_tol
                            && let Some(c) = build_1d_cut_ge(j, qj, cb_eta[t], Some(z), x_bar)
                        {
                            cuts.push(c);
                        }
                    }
                } else {
                    let qk = 0.5 * qj * xj * xj;
                    let frac_tol = 1e-4 * (1.0 + qk + et.abs());
                    if qk > et + frac_tol
                        && let Some(c) = build_1d_cut_ge(j, qj, cb_eta[t], None, xj)
                    {
                        cuts.push(c);
                    }
                }
            }
            if has_rem {
                let eta_rem = x_full[n + n_diag];
                let (q_rem, _) = eval_quad_entries(n, &cb_rem, &x_k);
                let frac_tol = 1e-4 * (1.0 + q_rem.abs() + eta_rem.abs());
                if q_rem > eta_rem + frac_tol {
                    cuts.push(build_oa_cut_ge(n, &cb_rem, &cb_lb, &cb_ub, cb_eta[n_diag], &x_k));
                }
            }
            return LazyCutResult { cuts, polished: None, leaf_resolved: false };
        }

        let mut cuts = Vec::new();
        let mut polished = None;
        let mut x_sub_opt = None;
        let mut leaf_resolved = !has_cont;
        if has_cont {
            let mut sub_lb = (*cb_lb).clone();
            let mut sub_ub = (*cb_ub).clone();
            for &j in cb_int.iter() {
                sub_lb[j] = x_k[j];
                sub_ub[j] = x_k[j];
            }
            let rem = deadline.map(|d| d.saturating_duration_since(Instant::now()));
            if !cb_rows.propagate(&cb_prob, &mut sub_lb, &mut sub_ub) {
                leaf_resolved = true;
            } else {
                match solve_qp_bounds(&cb_prob, &sub_lb, &sub_ub, false, rem, None, cb_interrupt.as_ref(), 1, false) {
                    Ok(Outcome::Optimal(sub_sol)) => {
                        cb_qp_iters_ref.fetch_add(sub_sol.stats.iterations, AO::Relaxed);
                        let mut x_sub = sub_sol.x;
                        for &j in cb_int.iter() {
                            x_sub[j] = x_sub[j].round();
                        }
                        if is_mip_feasible(&cb_prob, &x_sub, cb_int_tol) {
                            polished = Some(eval_epigraph(&x_sub));
                            x_sub_opt = Some(x_sub);
                            leaf_resolved = true;
                        }
                    }
                    Ok(Outcome::Infeasible) => {
                        leaf_resolved = true;
                    }
                    _ => {}
                }
            }
        }

        for (t, &(j, qj)) in cb_diag.iter().enumerate() {
            let xj = x_k[j];
            let qk = 0.5 * qj * xj * xj;
            let et = x_full[n + t];
            let ind = cb_ind[j];
            let zj = ind.map_or(1.0, |z| x_k[z]);
            let tol = 1e-7 * (qk + et.abs()).max(1e-6);
            let mut cut_added = false;
            if let Some(ref x_sub) = x_sub_opt {
                let xs = x_sub[j];
                let qs = 0.5 * qj * xs * xs;
                let gs = qj * xs;
                let lhs = if ind.is_some() { et - gs * xj + qs * zj } else { et - gs * xj + qs };
                if gs.abs() > 1e-12
                    && lhs < -tol
                    && let Some(c) = build_1d_cut_ge(j, qj, cb_eta[t], ind, xs)
                {
                    cuts.push(c);
                    cut_added = true;
                }
            }
            if !cut_added
                && qk > et + tol
                && let Some(c) = build_1d_cut_ge(j, qj, cb_eta[t], ind, xj)
            {
                cuts.push(c);
            }
        }

        if has_rem {
            let eta_rem = x_full[n + n_diag];
            let (q_rem, _) = eval_quad_entries(n, &cb_rem, &x_k);
            let tol = 1e-7 * (q_rem.abs() + eta_rem.abs()).max(1e-6);
            let mut rem_cut_added = false;
            if let Some(ref x_sub) = x_sub_opt {
                let (q_sub, qx_sub) = eval_quad_entries(n, &cb_rem, x_sub);
                let lhs_sub: f64 = eta_rem - qx_sub.iter().zip(&x_k).map(|(g, xv)| g * xv).sum::<f64>();
                if lhs_sub < -q_sub - tol {
                    cuts.push(build_oa_cut_ge(n, &cb_rem, &cb_lb, &cb_ub, cb_eta[n_diag], x_sub));
                    rem_cut_added = true;
                }
            }
            if !rem_cut_added && q_rem > eta_rem + tol {
                cuts.push(build_oa_cut_ge(n, &cb_rem, &cb_lb, &cb_ub, cb_eta[n_diag], &x_k));
            }
        }

        if !has_cont && is_mip_feasible(&cb_prob, &x_k, cb_int_tol) {
            polished = Some(eval_epigraph(&x_k));
        }

        LazyCutResult { cuts, polished, leaf_resolved }
    }));

    let bound_slot = Arc::new(AtomicU64::new(f64::NEG_INFINITY.to_bits()));
    let mut master_opts = Options {
        threads: opts.threads,
        int_tol: opts.int_tol,
        primal_tol: opts.primal_tol,
        dual_tol: opts.dual_tol,
        // Disable MIP presolve so model-space columns align 1-to-1 with lazy cuts,
        // and disable linear symmetry detection because `master.quad` is empty
        // (Q may break symmetries of the linear constraints).
        presolve: false,
        cuts: opts.cuts,
        symmetry: false,
        mip_gap: opts.mip_gap,
        verbose: opts.verbose,
        time_limit: remaining(),
        interrupt: opts.interrupt.clone(),
        progress: opts.progress.as_ref().map(|cb| {
            let cb = cb.clone();
            crate::solution::ProgressCallback(Arc::new(move |p: &Progress| {
                if sign > 0.0 {
                    (cb.0)(p);
                } else {
                    let mapped = Progress {
                        event: p.event,
                        elapsed: p.elapsed,
                        nodes: p.nodes,
                        open_nodes: p.open_nodes,
                        iterations: p.iterations,
                        incumbent: p.incumbent.map(|z| -z),
                        bound: -p.bound,
                    };
                    (cb.0)(&mapped);
                }
            }))
        }),
        ..Options::default()
    };
    master_opts.internal.lazy_cuts = Some(lazy_cb);
    master_opts.internal.best_bound_out = Some(Arc::clone(&bound_slot));
    // Install the exact QP-evaluated incumbent objective directly as `objective_cutoff`
    // rather than passing `mip_start` (which would invoke linear `solve_from_start`
    // without `lazy_cuts` and compute an invalid under-approximated LP cutoff).
    if best_x.is_some() {
        master_opts.objective_cutoff = Some(cutoff_min(*best_inc_min, opts.mip_gap));
    } else if best_inc_min.is_finite() {
        master_opts.objective_cutoff = Some(*best_inc_min);
    }

    let mres = mip_solver(&master, &master_opts)?;
    *total_iters += cb_qp_iters.load(AO::Relaxed);
    let slot_bnd = f64::from_bits(bound_slot.load(AO::SeqCst));

    match mres {
        Outcome::Unbounded => {
            // Linearized master is unbounded (e.g. unbounded continuous vars with Q > 0):
            // fall back cleanly to QP branch-and-bound.
            Ok(None)
        }
        Outcome::Infeasible => {
            if master_opts.objective_cutoff.is_some() {
                match best_x.take() {
                    Some(x) => {
                        let proven = if slot_bnd.is_finite() {
                            (*global_bound_min).max(slot_bnd)
                        } else {
                            (*global_bound_min).max(cutoff_min(*best_inc_min, opts.mip_gap))
                        };
                        let bnd = proven.min(*best_inc_min);
                        Ok(Some(Outcome::Optimal(build_solution(prob, x, *total_iters, *nodes_done, start, bnd, sign))))
                    }
                    None => Ok(Some(Outcome::Infeasible)),
                }
            } else if best_x.is_some() {
                // Unexpected infeasibility of the master when a feasible incumbent exists:
                // fall back to QP branch-and-bound rather than falsely certifying 0% gap.
                Ok(None)
            } else {
                Ok(Some(Outcome::Infeasible))
            }
        }
        Outcome::Optimal(msol) => {
            *total_iters += msol.stats.iterations;
            *nodes_done += msol.stats.nodes.max(1);
            let mut x_opt = msol.x[..n].to_vec();
            for &j in int_vars {
                x_opt[j] = x_opt[j].round();
            }
            if is_mip_feasible(prob, &x_opt, opts.int_tol) {
                let z_opt = sign * prob.eval_objective(&x_opt);
                if z_opt < *best_inc_min {
                    *best_inc_min = z_opt;
                    *best_x = Some(x_opt);
                }
            } else if let Some((x_h, iters)) = try_rounding_heuristic(
                prob,
                rows,
                &x_opt,
                root_lb,
                root_ub,
                int_vars,
                has_cont,
                opts.int_tol,
                remaining(),
                Some(100),
                opts.interrupt.as_ref(),
                opts.threads,
            ) {
                *total_iters += iters;
                let z_opt = sign * prob.eval_objective(&x_h);
                if z_opt < *best_inc_min {
                    *best_inc_min = z_opt;
                    *best_x = Some(x_h);
                }
            }
            let lb = msol.stats.best_bound.min(msol.objective());
            if lb.is_finite() {
                *global_bound_min = global_bound_min.max(lb);
            }
            let bnd = (*global_bound_min).min(*best_inc_min);
            match best_x.take() {
                Some(x_best) => {
                    Ok(Some(Outcome::Optimal(build_solution(prob, x_best, *total_iters, *nodes_done, start, bnd, sign))))
                }
                None => Ok(Some(Outcome::Infeasible)),
            }
        }
        Outcome::Stopped { limit, best } => {
            if let Some(msol) = best {
                *total_iters += msol.stats.iterations;
                *nodes_done += msol.stats.nodes;
                let mut x_cand = msol.x[..n].to_vec();
                for &j in int_vars {
                    x_cand[j] = x_cand[j].round();
                }
                if is_mip_feasible(prob, &x_cand, opts.int_tol) {
                    let z_cand = sign * prob.eval_objective(&x_cand);
                    if z_cand < *best_inc_min {
                        *best_inc_min = z_cand;
                        *best_x = Some(x_cand);
                    }
                }
                if msol.stats.best_bound.is_finite() {
                    *global_bound_min = global_bound_min.max(msol.stats.best_bound);
                }
            }
            let best_sol =
                best_x.clone().map(|x| build_solution(prob, x, *total_iters, *nodes_done, start, *global_bound_min, sign));
            Ok(Some(Outcome::Stopped { limit, best: best_sol }))
        }
    }
}
