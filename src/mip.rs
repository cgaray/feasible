//! LP-based branch-and-bound for mixed-integer programs.
//!
//! * domain propagation on integer variables at every node,
//! * pseudocost branching initialized by limited strong branching,
//! * primal heuristics: simple rounding at every node and fractional diving
//!   at the root and periodically,
//! * reduced-cost fixing from the root LP whenever the incumbent improves,
//! * best-bound search with plunging (configurable).
//!
//! Everything works on the scaled internal form of [`LpData`]; integer
//! columns are never scaled, so integrality is checked on internal values.

use std::time::Instant;

use crate::engine::{Engine, Stop};
use crate::lpdata::LpData;
use crate::lu::LuFactor;
use crate::model::Model;
use crate::simplex::{LpParams, LpResult, LpStatus, solve_lp};
use crate::solution::{BasisStatus as St, Branching, Limit, NodeSelection, Options, Outcome, Solution, SolveError, Stats};
use crate::solve::internal_basis;

/// Branching observations before a pseudocost is trusted.
const RELIABILITY: u32 = 4;
/// Strong branching candidates evaluated per node.
const SB_CANDIDATES: usize = 8;
/// Dual simplex iterations per strong branching child.
const SB_ITERATIONS: u64 = 60;

struct Node {
    /// Bound changes relative to the global bounds: `(col, lb, ub)`.
    changes: Vec<(usize, f64, f64)>,
    basis: Option<Vec<St>>,
    /// Lower bound on the internal (minimization) objective of this subtree.
    bound: f64,
    depth: usize,
    /// How this node was created: `(col, up, distance, parent objective)`.
    branch: Option<(usize, bool, f64, f64)>,
}

struct BranchAndBound<'a> {
    /// Model being searched (may contain cuts).
    model: &'a Model,
    /// Model the solution is reported for.
    orig: &'a Model,
    warm: Option<Vec<St>>,
    data: &'a LpData,
    opts: &'a Options,
    params: &'a LpParams,
    start: Instant,
    m: usize,
    n: usize,
    is_int: Vec<bool>,
    int_cols: Vec<usize>,
    /// Global bounds (tightened by reduced-cost fixing).
    glb: Vec<f64>,
    gub: Vec<f64>,
    obj_integral: bool,
    incumbent: Option<Vec<f64>>,
    z_inc: f64,
    pc_sum: [Vec<f64>; 2],
    pc_cnt: [Vec<u32>; 2],
    /// Root LP objective, column values and reduced costs.
    root: Option<(f64, Vec<f64>, Vec<f64>)>,
    stats: Stats,
    dive_iterations: u64,
    pool: Vec<Node>,
    /// Persistent LP engine reused across nodes.
    eng: Engine<'a, LuFactor>,
    /// Nodes between RINS calls (doubled after unsuccessful calls).
    rins_interval: u64,
}

pub(crate) fn solve(
    model: &Model,
    data: &LpData,
    opts: &Options,
    params: &LpParams,
    start: Instant,
) -> Result<Outcome, SolveError> {
    if opts.cuts && data.c.iter().any(|&c| c != 0.0) {
        if let Some((work, basis)) = root_cuts(model, opts, params)? {
            let wdata = LpData::from_model_scaled(&work);
            return branch_and_bound(&work, model, &wdata, opts, params, start, basis);
        }
    }
    let warm = opts.warm_start.as_ref().and_then(|b| internal_basis(model, b));
    branch_and_bound(model, model, data, opts, params, start, warm)
}

/// Rounds of Gomory cuts at the root. Returns the model with the cuts that
/// are tight at the final root LP, plus a warm-start basis, or `None` if no
/// useful cut was found.
fn root_cuts(model: &Model, opts: &Options, params: &LpParams) -> Result<Option<(Model, Option<Vec<St>>)>, SolveError> {
    let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
    let m0 = model.num_constrs();
    let n = model.num_vars();
    let mut cuts: Vec<crate::cuts::Cut> = Vec::new();
    let build = |cuts: &[crate::cuts::Cut]| {
        let mut w = model.clone();
        for cut in cuts {
            let mut e = crate::LinExpr::new();
            for &(j, c) in &cut.coefs {
                e.add_term(crate::Var(j), c);
            }
            w.add_constr(e, (cut.rhs, f64::INFINITY));
        }
        w
    };
    let int_bounds = |d: &LpData| {
        let mut lb = d.lb[d.m..].to_vec();
        let mut ub = d.ub[d.m..].to_vec();
        for j in 0..n {
            if is_int[j] {
                lb[j] = (lb[j] - opts.int_tol).ceil();
                ub[j] = (ub[j] + opts.int_tol).floor();
            }
        }
        (lb, ub)
    };
    let mut basis: Option<Vec<St>> = opts.warm_start.as_ref().and_then(|b| internal_basis(model, b));
    let mut first_obj = f64::NAN;
    let mut last_obj = f64::NEG_INFINITY;
    let mut final_res = None;
    let mut cliques = None;
    let mut weak_prev = false;
    for round in 0..30 {
        if params.deadline.is_some_and(|d| Instant::now() >= d) {
            break;
        }
        let work = build(&cuts);
        let d = LpData::from_model_scaled(&work);
        let m = d.m;
        let (lb, ub) = int_bounds(&d);
        if (0..n).any(|j| lb[j] > ub[j]) {
            return Ok(None);
        }
        let res = solve_lp(&d, params, Some((&lb, &ub)), basis.as_deref(), f64::INFINITY)?;
        if res.status != LpStatus::Optimal {
            return Ok(None);
        }
        let obj = res.obj;
        if round == 0 {
            first_obj = obj;
        }
        let gain = obj - last_obj;
        let total = obj - first_obj;
        final_res = Some((res.stat.clone(), m, ()));
        if opts.verbose {
            let user = |z: f64| d.sign * z + model.obj_offset;
            eprintln!("root lp bound {:+.10e} -> {:+.10e}", user(first_obj), user(obj));
        }
        // stop when the last two rounds contributed little to the total progress
        let weak = gain <= 0.02 * total.max(1e-9 * (1.0 + obj.abs()));
        if round >= 2 && weak && weak_prev {
            break;
        }
        weak_prev = weak;
        last_obj = obj;
        let x_model: Vec<f64> = (0..n).map(|j| res.x[m + j] * d.col_scale[j]).collect();
        let lbm: Vec<f64> = (0..n).map(|j| lb[j] * d.col_scale[j]).collect();
        let ubm: Vec<f64> = (0..n).map(|j| ub[j] * d.col_scale[j]).collect();
        let cliques = cliques.get_or_insert_with(|| crate::cuts::CliqueTable::from_model(model, &lbm, &ubm));
        let mut new = crate::cuts::separate(&d, params, &lb, &ub, &res.stat, &is_int, &x_model, &work, m0, &lbm, &ubm, cliques);
        new.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
        let mut new = crate::cuts::filter_parallel(new, n);
        new.truncate(150);
        if new.is_empty() {
            break;
        }
        if opts.verbose {
            eprintln!("cuts round {round}: bound {obj:+.10e}, +{} cuts", new.len());
        }
        let mut nb = res.stat[..m].to_vec();
        nb.extend(std::iter::repeat_n(St::Basic, new.len()));
        nb.extend_from_slice(&res.stat[m..]);
        basis = Some(nb);
        cuts.extend(new);
    }
    // keep only the cuts that are tight (non-basic) at the final root LP;
    // removing basic rows keeps the basis valid. (Also dropping some tight
    // cuts to shrink the node LPs was tried and weakened bounds, e.g. on pg.)
    let Some((stat, m, ())) = final_res else { return Ok(None) };
    let ncut_rows = m - m0;
    let tight: Vec<usize> = (0..ncut_rows).filter(|&k| stat[m0 + k] != St::Basic).collect();
    if tight.is_empty() {
        return Ok(None);
    }
    let kept: Vec<crate::cuts::Cut> = tight.iter().map(|&k| cuts[k].clone()).collect();
    let mut nb = stat[..m0].to_vec();
    nb.extend(tight.iter().map(|&k| stat[m0 + k]));
    nb.extend_from_slice(&stat[m..]);
    let basis = Some(nb);
    if opts.verbose {
        eprintln!("cuts: kept {} of {} (tight at the root)", kept.len(), cuts.len());
    }
    Ok(Some((build(&kept), basis)))
}

#[allow(clippy::too_many_arguments)]
fn branch_and_bound(
    model: &Model,
    orig: &Model,
    data: &LpData,
    opts: &Options,
    params: &LpParams,
    start: Instant,
    warm: Option<Vec<St>>,
) -> Result<Outcome, SolveError> {
    let (m, n) = (data.m, data.n);
    let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
    let mut glb: Vec<f64> = data.lb[m..].to_vec();
    let mut gub: Vec<f64> = data.ub[m..].to_vec();
    for j in 0..n {
        if is_int[j] {
            glb[j] = (glb[j] - opts.int_tol).ceil();
            gub[j] = (gub[j] + opts.int_tol).floor();
            if glb[j] > gub[j] {
                return Ok(Outcome::Infeasible);
            }
        }
    }
    let obj_integral = (0..n).all(|j| data.c[m + j] == 0.0 || (is_int[j] && data.c[m + j].fract() == 0.0));
    let mut bb = BranchAndBound {
        model,
        orig,
        warm,
        data,
        opts,
        params,
        start,
        m,
        n,
        int_cols: (0..n).filter(|&j| is_int[j]).collect(),
        is_int,
        glb,
        gub,
        obj_integral,
        incumbent: None,
        z_inc: f64::INFINITY,
        pc_sum: [vec![0.0; n], vec![0.0; n]],
        pc_cnt: [vec![0; n], vec![0; n]],
        root: None,
        stats: Stats::default(),
        dive_iterations: 0,
        pool: Vec::new(),
        eng: Engine::new(data, params, LuFactor::new(), None, None),
        rins_interval: 200,
    };
    bb.eng.cheap_terminal = true;
    bb.run()
}

impl<'a> BranchAndBound<'a> {
    fn prune_tol(&self) -> f64 {
        let z = self.z_inc;
        (self.opts.mip_gap * z.abs()).max(1e-9 * (1.0 + z.abs()))
    }

    fn cutoff(&self) -> f64 {
        // A finite cutoff also disables cost perturbation, which keeps the
        // dual objective a valid bound at every iteration.
        if self.z_inc.is_finite() { self.z_inc - self.prune_tol() } else { f64::MAX }
    }

    fn timed_out(&self) -> bool {
        self.params.deadline.is_some_and(|d| Instant::now() >= d)
    }

    fn lp(&mut self, lb: &[f64], ub: &[f64], basis: Option<&[St]>, iter_limit: Option<u64>) -> Result<LpResult, SolveError> {
        let left = self.params.iteration_limit.saturating_sub(self.stats.iterations);
        let limit = iter_limit.map_or(left, |l| l.min(left));
        let cutoff = self.cutoff();
        let r = match self.eng.resolve(lb, ub, basis, cutoff, limit) {
            Ok(status) => self.eng.result(status),
            Err(Stop::IterationLimit) => self.eng.result(LpStatus::IterationLimit),
            Err(Stop::TimeLimit) => self.eng.result(LpStatus::TimeLimit),
            Err(Stop::Numerical) => {
                // fall back to a fresh one-shot solve
                let mut p = self.params.clone();
                p.iteration_limit = limit;
                solve_lp(self.data, &p, Some((lb, ub)), basis, cutoff)?
            }
        };
        self.stats.iterations += r.iterations;
        Ok(r)
    }

    fn to_user(&self, z: f64) -> f64 {
        self.data.sign * z + self.model.obj_offset
    }

    fn internal_obj(&self, x: &[f64]) -> f64 {
        (0..self.n).map(|j| self.data.c[self.m + j] * x[j]).sum()
    }

    fn fractional(&self, x: &[f64]) -> Vec<usize> {
        self.int_cols
            .iter()
            .copied()
            .filter(|&j| {
                let f = x[j] - x[j].floor();
                f.min(1.0 - f) > self.opts.int_tol
            })
            .collect()
    }

    // ----- domain propagation -------------------------------------------------------

    /// Tighten integer bounds from row activity bounds. Returns false if the
    /// bounds are infeasible.
    fn propagate(&self, lb: &mut [f64], ub: &mut [f64]) -> bool {
        let d = self.data;
        for _pass in 0..4 {
            let mut changed = false;
            for i in 0..self.m {
                let (rl, ru) = (d.lb[i], d.ub[i]);
                if !rl.is_finite() && !ru.is_finite() {
                    continue;
                }
                // activity bounds, counting infinite contributions separately
                let (mut lo, mut hi, mut lo_inf, mut hi_inf) = (0.0, 0.0, 0usize, 0usize);
                for p in d.row_start[i]..d.row_start[i + 1] {
                    let (j, a) = (d.col_idx[p], d.row_vals[p]);
                    let (cmin, cmax) = if a > 0.0 { (a * lb[j], a * ub[j]) } else { (a * ub[j], a * lb[j]) };
                    if cmin.is_finite() { lo += cmin } else { lo_inf += 1 }
                    if cmax.is_finite() { hi += cmax } else { hi_inf += 1 }
                }
                let tol = 1e-6 * (1.0 + rl.abs().min(ru.abs()));
                if lo_inf == 0 && lo > ru + tol || hi_inf == 0 && hi < rl - tol {
                    return false;
                }
                for p in d.row_start[i]..d.row_start[i + 1] {
                    let j = d.col_idx[p];
                    if !self.is_int[j] || lb[j] == ub[j] {
                        continue;
                    }
                    let a = d.row_vals[p];
                    let (cmin, cmax) = if a > 0.0 { (a * lb[j], a * ub[j]) } else { (a * ub[j], a * lb[j]) };
                    // a x_j <= ru - (min activity of the rest)
                    if ru.is_finite() {
                        let rest = match (lo_inf, cmin.is_finite()) {
                            (0, _) => Some(lo - cmin),
                            (1, false) => Some(lo),
                            _ => None,
                        };
                        if let Some(rest) = rest {
                            let lim = (ru - rest) / a;
                            if a > 0.0 {
                                let nu = (lim + 1e-6).floor();
                                if nu < ub[j] {
                                    ub[j] = nu;
                                    changed = true;
                                }
                            } else {
                                let nl = (lim - 1e-6).ceil();
                                if nl > lb[j] {
                                    lb[j] = nl;
                                    changed = true;
                                }
                            }
                        }
                    }
                    // a x_j >= rl - (max activity of the rest)
                    if rl.is_finite() {
                        let rest = match (hi_inf, cmax.is_finite()) {
                            (0, _) => Some(hi - cmax),
                            (1, false) => Some(hi),
                            _ => None,
                        };
                        if let Some(rest) = rest {
                            let lim = (rl - rest) / a;
                            if a > 0.0 {
                                let nl = (lim - 1e-6).ceil();
                                if nl > lb[j] {
                                    lb[j] = nl;
                                    changed = true;
                                }
                            } else {
                                let nu = (lim + 1e-6).floor();
                                if nu < ub[j] {
                                    ub[j] = nu;
                                    changed = true;
                                }
                            }
                        }
                    }
                    if lb[j] > ub[j] {
                        return false;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        true
    }

    // ----- incumbents ---------------------------------------------------------------

    /// Check a candidate (internal column values; integers are rounded) and
    /// make it the incumbent if it is feasible and better.
    fn try_incumbent(&mut self, x: &[f64]) -> bool {
        let mut x = x.to_vec();
        for &j in &self.int_cols {
            x[j] = x[j].round();
        }
        for j in 0..self.n {
            let (l, u) = (self.data.lb[self.m + j], self.data.ub[self.m + j]);
            if x[j] < l - 1e-6 * (1.0 + l.abs()) || x[j] > u + 1e-6 * (1.0 + u.abs()) {
                return false;
            }
        }
        let d = self.data;
        let mut act = vec![0.0; self.m];
        for j in 0..self.n {
            if x[j] != 0.0 {
                for p in d.col_start[j]..d.col_start[j + 1] {
                    act[d.row_idx[p]] += d.vals[p] * x[j];
                }
            }
        }
        for i in 0..self.m {
            let tol = 1e-6 * (1.0 + act[i].abs());
            if act[i] < d.lb[i] - tol || act[i] > d.ub[i] + tol {
                return false;
            }
        }
        let z = self.internal_obj(&x);
        if z >= self.z_inc - 1e-9 * (1.0 + z.abs()) {
            return false;
        }
        self.z_inc = z;
        self.incumbent = Some(x);
        if self.opts.verbose {
            eprintln!(
                "{:>8} nodes {:>9} its: incumbent {:+.10e}  ({:.2}s)",
                self.stats.nodes,
                self.stats.iterations,
                self.to_user(z),
                self.start.elapsed().as_secs_f64()
            );
        }
        self.reduced_cost_fixing();
        true
    }

    /// Tighten global bounds of integer columns using the root reduced costs.
    fn reduced_cost_fixing(&mut self) {
        let Some((z_root, x_root, d_root)) = &self.root else { return };
        let gap = self.z_inc - z_root;
        if !gap.is_finite() || gap < 0.0 {
            return;
        }
        for &j in &self.int_cols {
            let dj = d_root[j];
            if dj > 1e-9 {
                let nu = (x_root[j] + gap / dj + 1e-9).floor();
                if nu < self.gub[j] {
                    self.gub[j] = nu.max(self.glb[j]);
                }
            } else if dj < -1e-9 {
                let nl = (x_root[j] - gap / -dj - 1e-9).ceil();
                if nl > self.glb[j] {
                    self.glb[j] = nl.min(self.gub[j]);
                }
            }
        }
    }

    /// Simple rounding: round each fractional integer in the direction in
    /// which it cannot violate any row (if such a direction exists).
    fn simple_rounding(&mut self, x: &[f64]) {
        let d = self.data;
        let mut y = x.to_vec();
        for j in self.fractional(x) {
            // down-locks: rows that may become violated when x_j decreases
            let (mut down_lock, mut up_lock) = (false, false);
            for p in d.col_start[j]..d.col_start[j + 1] {
                let (i, a) = (d.row_idx[p], d.vals[p]);
                if (a > 0.0 && d.lb[i].is_finite()) || (a < 0.0 && d.ub[i].is_finite()) {
                    down_lock = true;
                }
                if (a > 0.0 && d.ub[i].is_finite()) || (a < 0.0 && d.lb[i].is_finite()) {
                    up_lock = true;
                }
            }
            y[j] = match (down_lock, up_lock) {
                (false, _) => x[j].floor(),
                (true, false) => x[j].ceil(),
                (true, true) => return,
            };
        }
        self.try_incumbent(&y);
    }

    /// Fractional diving: repeatedly round the least fractional variable and
    /// re-solve, until the LP solution is integral or the dive fails.
    fn dive(&mut self, lb: &[f64], ub: &[f64], basis: &[St], x: &[f64]) -> Result<(), SolveError> {
        let budget = 5000 + self.stats.iterations / 10;
        if self.dive_iterations > budget {
            return Ok(());
        }
        let (mut lb, mut ub) = (lb.to_vec(), ub.to_vec());
        let mut basis = basis.to_vec();
        let mut x = x.to_vec();
        for _ in 0..self.int_cols.len() {
            if self.timed_out() {
                return Ok(());
            }
            let frac = self.fractional(&x);
            let Some(&j) = frac.iter().min_by(|&&a, &&b| {
                let fa = (x[a] - x[a].round()).abs();
                let fb = (x[b] - x[b].round()).abs();
                fa.total_cmp(&fb)
            }) else {
                self.try_incumbent(&x);
                return Ok(());
            };
            if x[j] - x[j].floor() < 0.5 {
                ub[j] = x[j].floor();
            } else {
                lb[j] = x[j].ceil();
            }
            if !self.propagate(&mut lb, &mut ub) {
                return Ok(());
            }
            let before = self.stats.iterations;
            let r = self.lp(&lb, &ub, Some(&basis), Some(1000))?;
            self.dive_iterations += self.stats.iterations - before;
            if r.status != LpStatus::Optimal {
                return Ok(());
            }
            x = r.x[self.m..].to_vec();
            basis = r.stat;
        }
        Ok(())
    }

    /// Feasibility pump: alternate between rounding the LP point and solving
    /// an LP that minimizes the L1 distance to the rounded point (integer
    /// variables count when the rounded value is at one of their bounds).
    fn feasibility_pump(&mut self, lb: &[f64], ub: &[f64], basis: &[St], x: &[f64]) -> Result<(), SolveError> {
        let m = self.m;
        let mut fp = self.data.clone();
        let mut basis = basis.to_vec();
        let mut x = x.to_vec();
        let mut target: Vec<f64> = x.iter().map(|v| v.round()).collect();
        let mut seed: u64 = 0x9E3779B97F4A7C15;
        for it in 0..100 {
            if self.timed_out() {
                return Ok(());
            }
            for &j in &self.int_cols {
                target[j] = x[j].round().clamp(lb[j], ub[j]);
            }
            // the rounded point itself may already be feasible
            let mut cand = x.clone();
            for &j in &self.int_cols {
                cand[j] = target[j];
            }
            if self.try_incumbent(&cand) {
                return Ok(());
            }
            fp.c.fill(0.0);
            let mut any = false;
            for &j in &self.int_cols {
                if target[j] <= lb[j] {
                    fp.c[m + j] = 1.0;
                    any = true;
                } else if target[j] >= ub[j] {
                    fp.c[m + j] = -1.0;
                    any = true;
                }
            }
            if !any {
                return Ok(());
            }
            let mut p = self.params.clone();
            p.iteration_limit = 2000;
            let r = solve_lp(&fp, &p, Some((lb, ub)), Some(&basis), f64::MAX)?;
            self.stats.iterations += r.iterations;
            if r.status != LpStatus::Optimal {
                return Ok(());
            }
            let new_x = r.x[m..].to_vec();
            basis = r.stat;
            if self.fractional(&new_x).is_empty() {
                self.try_incumbent(&new_x);
                return Ok(());
            }
            // cycle: the rounding did not change, so perturb it by flipping
            // the variables that are farthest from their target
            let same = self.int_cols.iter().all(|&j| new_x[j].round().clamp(lb[j], ub[j]) == target[j]);
            x = new_x;
            if same {
                let mut far: Vec<(usize, f64)> = self.int_cols.iter().map(|&j| (j, (x[j] - target[j]).abs())).collect();
                far.sort_by(|a, b| b.1.total_cmp(&a.1));
                let flips = 10 + (it % 3) * 5;
                for &(j, d) in far.iter().take(flips) {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    if d > 0.0 || seed % 3 == 0 {
                        // push the LP value across the rounding threshold
                        x[j] = if target[j] > x[j] { target[j] - 1.0 } else { target[j] + 1.0 };
                        x[j] = x[j].clamp(lb[j], ub[j]);
                    }
                }
            }
        }
        Ok(())
    }

    /// RINS: fix the integer variables on which the LP solution and the
    /// incumbent agree and solve the remaining sub-MIP with a node limit.
    fn rins(&mut self, x_lp: &[f64]) -> Result<bool, SolveError> {
        if self.opts.heuristic_depth > 0 {
            return Ok(false);
        }
        let Some(inc) = self.incumbent.clone() else { return Ok(false) };
        let mut sub = self.model.clone();
        let mut fixed = 0;
        for &j in &self.int_cols {
            if (x_lp[j] - inc[j]).abs() < 1e-6 {
                sub.set_bounds(crate::Var(j), inc[j]);
                fixed += 1;
            }
        }
        if fixed == self.int_cols.len() || (fixed as f64) < 0.3 * self.int_cols.len() as f64 {
            return Ok(false);
        }
        let elapsed = self.start.elapsed().as_secs_f64();
        let mut budget = (0.1 * elapsed).clamp(0.5, 5.0);
        if let Some(d) = self.params.deadline {
            budget = budget.min(0.5 * d.saturating_duration_since(Instant::now()).as_secs_f64());
        }
        if budget < 0.05 {
            return Ok(false);
        }
        let opts = Options {
            node_limit: Some(500),
            time_limit: Some(std::time::Duration::from_secs_f64(budget)),
            iteration_limit: None,
            heuristic_depth: self.opts.heuristic_depth + 1,
            verbose: false,
            warm_start: None,
            ..self.opts.clone()
        };
        let out = sub.solve(&opts)?;
        let Some(sol) = out.solution() else { return Ok(false) };
        let x: Vec<f64> = (0..self.n).map(|j| sol.values()[j] / self.data.col_scale[j]).collect();
        Ok(self.try_incumbent(&x))
    }

    // ----- branching ----------------------------------------------------------------

    fn pseudocost(&self, j: usize, up: bool) -> f64 {
        let k = up as usize;
        if self.pc_cnt[k][j] > 0 {
            return self.pc_sum[k][j] / self.pc_cnt[k][j] as f64;
        }
        // average over initialized variables
        let (s, c) = self
            .int_cols
            .iter()
            .filter(|&&i| self.pc_cnt[k][i] > 0)
            .fold((0.0, 0u32), |(s, c), &i| (s + self.pc_sum[k][i] / self.pc_cnt[k][i] as f64, c + 1));
        if c > 0 { s / c as f64 } else { 1.0 }
    }

    fn record_pc(&mut self, j: usize, up: bool, dist: f64, gain: f64) {
        if dist > 1e-9 && gain.is_finite() {
            let k = up as usize;
            self.pc_sum[k][j] += gain.max(0.0) / dist;
            self.pc_cnt[k][j] += 1;
        }
    }

    fn score(gd: f64, gu: f64) -> f64 {
        gd.max(1e-6) * gu.max(1e-6)
    }

    /// Choose the branching variable among the fractional ones.
    fn select_branch(
        &mut self,
        frac: &[usize],
        x: &[f64],
        lb: &mut [f64],
        ub: &mut [f64],
        basis: &[St],
        z: f64,
    ) -> Result<usize, SolveError> {
        match self.opts.branching {
            Branching::FirstFractional => return Ok(frac[0]),
            Branching::LastFractional => return Ok(*frac.last().unwrap()),
            Branching::MostFractional => {
                return Ok(*frac
                    .iter()
                    .min_by(|&&a, &&b| {
                        let fa = (x[a] - x[a].floor() - 0.5).abs();
                        let fb = (x[b] - x[b].floor() - 0.5).abs();
                        fa.total_cmp(&fb)
                    })
                    .unwrap());
            }
            Branching::Pseudocost => {}
        }
        let mut scored: Vec<(usize, f64, bool)> = frac
            .iter()
            .map(|&j| {
                let f = x[j] - x[j].floor();
                let reliable = self.pc_cnt[0][j] >= RELIABILITY && self.pc_cnt[1][j] >= RELIABILITY;
                let s = Self::score(f * self.pseudocost(j, false), (1.0 - f) * self.pseudocost(j, true));
                (j, s, reliable)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut best = scored[0].0;
        let mut best_score = scored.iter().filter(|c| c.2).map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
        if best_score > f64::NEG_INFINITY {
            best = scored.iter().find(|c| c.2 && c.1 == best_score).unwrap().0;
        }
        // strong branching on the most promising unreliable candidates
        let mut evaluated = 0;
        for &(j, _, reliable) in &scored {
            if reliable || evaluated >= SB_CANDIDATES || self.timed_out() {
                continue;
            }
            evaluated += 1;
            let f = x[j] - x[j].floor();
            let mut gains = [0.0f64; 2];
            for (k, up) in [false, true].into_iter().enumerate() {
                let (ol, ou) = (lb[j], ub[j]);
                if up {
                    lb[j] = x[j].ceil();
                } else {
                    ub[j] = x[j].floor();
                }
                let r = self.lp(lb, ub, Some(basis), Some(SB_ITERATIONS))?;
                lb[j] = ol;
                ub[j] = ou;
                gains[k] = match r.status {
                    LpStatus::Infeasible | LpStatus::Cutoff => f64::INFINITY,
                    _ => (r.obj - z).max(0.0),
                };
                let dist = if up { 1.0 - f } else { f };
                if gains[k].is_finite() {
                    self.record_pc(j, up, dist, gains[k]);
                }
            }
            // a direction that is infeasible or cut off can be excluded at once
            match (gains[0].is_infinite(), gains[1].is_infinite()) {
                (true, true) => return Ok(j), // both children will be pruned
                (true, false) => lb[j] = x[j].ceil(),
                (false, true) => ub[j] = x[j].floor(),
                _ => {}
            }
            let s = Self::score(gains[0], gains[1]);
            if s > best_score {
                best_score = s;
                best = j;
            }
        }
        Ok(best)
    }

    // ----- main loop ----------------------------------------------------------------

    fn stopped(&self, limit: Limit, extra_bound: f64) -> Outcome {
        let bound = self.pool.iter().map(|nd| nd.bound).fold(extra_bound.min(self.z_inc), f64::min);
        Outcome::Stopped { limit, best: self.incumbent.as_ref().map(|x| self.make_solution(x, bound)) }
    }

    fn make_solution(&self, x_int: &[f64], bound: f64) -> Solution {
        let x: Vec<f64> = (0..self.n).map(|j| x_int[j] * self.data.col_scale[j]).collect();
        let mut stats = self.stats.clone();
        stats.best_bound = self.to_user(bound);
        stats.solve_time = self.start.elapsed();
        Solution {
            objective: self.orig.eval_objective(&x),
            activities: self.orig.eval_activities(&x),
            x,
            duals: None,
            reduced_costs: None,
            basis: None,
            stats,
        }
    }

    fn select_node(&mut self) -> Option<Node> {
        if self.pool.is_empty() {
            return None;
        }
        let idx = match self.opts.node_selection {
            NodeSelection::DepthFirst => self.pool.len() - 1,
            NodeSelection::BestBound | NodeSelection::Hybrid => {
                let mut best = 0;
                for (i, nd) in self.pool.iter().enumerate() {
                    let b = &self.pool[best];
                    if nd.bound < b.bound || (nd.bound == b.bound && nd.depth > b.depth) {
                        best = i;
                    }
                }
                best
            }
        };
        Some(self.pool.swap_remove(idx))
    }

    fn run(&mut self) -> Result<Outcome, SolveError> {
        let warm = self.warm.take();
        self.pool.push(Node { changes: Vec::new(), basis: warm, bound: f64::NEG_INFINITY, depth: 0, branch: None });
        let mut next: Option<Node> = None;
        let (mut lb, mut ub) = (self.glb.clone(), self.gub.clone());

        loop {
            if self.timed_out() {
                if let Some(nd) = next.take() {
                    self.pool.push(nd);
                }
                return Ok(self.stopped(Limit::Time, f64::INFINITY));
            }
            let Some(node) = next.take().or_else(|| self.select_node()) else { break };
            if node.bound >= self.z_inc - self.prune_tol() {
                continue;
            }
            if self.opts.node_limit.is_some_and(|l| self.stats.nodes >= l) {
                self.pool.push(node);
                return Ok(self.stopped(Limit::Nodes, f64::INFINITY));
            }
            self.stats.nodes += 1;
            let is_root = node.depth == 0;

            // node bounds: global bounds intersected with the branching changes
            lb.copy_from_slice(&self.glb);
            ub.copy_from_slice(&self.gub);
            let mut empty = false;
            for &(j, l, u) in &node.changes {
                lb[j] = lb[j].max(l);
                ub[j] = ub[j].min(u);
                empty |= lb[j] > ub[j];
            }
            if empty || !self.propagate(&mut lb, &mut ub) {
                if is_root {
                    return Ok(Outcome::Infeasible);
                }
                continue;
            }

            let r = self.lp(&lb, &ub, node.basis.as_deref(), None)?;
            if let Some((j, up, dist, parent_z)) = node.branch {
                match r.status {
                    LpStatus::Optimal => self.record_pc(j, up, dist, r.obj - parent_z),
                    LpStatus::Infeasible | LpStatus::Cutoff => {}
                    _ => {}
                }
            }
            match r.status {
                LpStatus::TimeLimit => {
                    let b = node.bound;
                    self.pool.push(node);
                    return Ok(self.stopped(Limit::Time, b));
                }
                LpStatus::IterationLimit => {
                    let b = node.bound;
                    self.pool.push(node);
                    return Ok(self.stopped(Limit::Iterations, b));
                }
                LpStatus::Unbounded if is_root => {
                    return unbounded_or_infeasible(self.model, self.data, self.opts, self.params, self.start);
                }
                LpStatus::Infeasible if is_root => return Ok(Outcome::Infeasible),
                LpStatus::Optimal => {}
                _ => continue,
            }

            let mut z = r.obj;
            if self.obj_integral {
                z = (z - 1e-6 * (1.0 + z.abs())).ceil();
            }
            if z >= self.z_inc - self.prune_tol() {
                continue;
            }
            let x = r.x[self.m..].to_vec();
            if is_root {
                self.root = Some((r.obj, x.clone(), r.d[self.m..].to_vec()));
                self.reduced_cost_fixing();
            }

            let frac = self.fractional(&x);
            if frac.is_empty() {
                self.try_incumbent(&x);
                continue;
            }
            self.simple_rounding(&x);
            if is_root || self.stats.nodes % 100 == 0 {
                self.dive(&lb, &ub, &r.stat, &x)?;
                if is_root && self.incumbent.is_none() {
                    self.feasibility_pump(&lb, &ub, &r.stat, &x)?;
                }
            }
            if self.incumbent.is_some() && (is_root || self.stats.nodes % self.rins_interval == 0) {
                if !self.rins(&x)? {
                    self.rins_interval = (self.rins_interval * 2).min(10_000);
                } else if self.opts.verbose {
                    eprintln!("RINS improved the incumbent");
                }
            }
            // heuristics may have found an incumbent that prunes this node
            if z >= self.z_inc - self.prune_tol() {
                continue;
            }

            let j = self.select_branch(&frac, &x, &mut lb, &mut ub, &r.stat, z)?;
            if z >= self.z_inc - self.prune_tol() {
                continue;
            }
            let v = x[j];
            let f = v - v.floor();
            let child = |l: f64, u: f64, up: bool, lb: &[f64], ub: &[f64]| {
                // integer bounds of this node (branching, propagation and
                // strong branching) relative to the global bounds
                let mut changes: Vec<(usize, f64, f64)> = node
                    .changes
                    .iter()
                    .copied()
                    .filter(|&(k, _, _)| !self.is_int[k])
                    .collect();
                for &k in &self.int_cols {
                    if k != j && (lb[k] > self.glb[k] || ub[k] < self.gub[k]) {
                        changes.push((k, lb[k], ub[k]));
                    }
                }
                changes.push((j, l, u));
                Node {
                    changes,
                    basis: Some(r.stat.clone()),
                    bound: z,
                    depth: node.depth + 1,
                    branch: Some((j, up, if up { 1.0 - f } else { f }, r.obj)),
                }
            };
            let down = child(lb[j], v.floor(), false, &lb, &ub);
            let up = child(v.ceil(), ub[j], true, &lb, &ub);
            let (first, second) = if f > 0.5 { (up, down) } else { (down, up) };
            match self.opts.node_selection {
                NodeSelection::DepthFirst => {
                    self.pool.push(second);
                    self.pool.push(first);
                }
                NodeSelection::BestBound => {
                    self.pool.push(first);
                    self.pool.push(second);
                }
                NodeSelection::Hybrid => {
                    self.pool.push(second);
                    next = Some(first);
                }
            }
            if self.opts.verbose && self.stats.nodes % 1000 == 0 {
                let bound = self.pool.iter().map(|nd| nd.bound).fold(z, f64::min);
                eprintln!(
                    "{:>8} nodes {:>9} its: incumbent {:+.10e}  bound {:+.10e}  open {}  ({:.2}s)",
                    self.stats.nodes,
                    self.stats.iterations,
                    self.to_user(self.z_inc),
                    self.to_user(bound),
                    self.pool.len(),
                    self.start.elapsed().as_secs_f64()
                );
            }
        }

        Ok(match &self.incumbent {
            Some(x) => Outcome::Optimal(self.make_solution(x, self.z_inc)),
            None => Outcome::Infeasible,
        })
    }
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
