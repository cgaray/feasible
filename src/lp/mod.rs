//! LP solver stack: internal representation, LU factorization, dual/primal
//! simplex engines, barrier (IPM), crossover, and dual bound certification.

mod basis;
pub(crate) mod certify;
mod crossover;
pub(crate) mod data;
pub(crate) mod engine;
mod ipm;
#[allow(dead_code)]
pub(crate) mod lu;
pub(crate) mod params;
mod pdlp;
mod primal;
pub(crate) mod sensitivity;
pub(crate) mod simd;

pub(crate) use data::LpData;
pub(crate) use engine::{Engine, Stop};
pub(crate) use ipm::chol::{Symbolic, resolve_threads};
pub(crate) use lu::LuFactor;
pub(crate) use params::{LpParams, LpResult, LpStatus};

use crate::solution::{BasisStatus as VarStatus, Error, Method};

/// Solve an LP.
///
/// * `col_bounds` optionally overrides structural bounds (branch-and-bound).
/// * `basis` is an optional warm-start basis in internal order.
/// * `cutoff`: the dual simplex stops once it proves `c^T x > cutoff`.
pub(crate) fn solve_lp(
    data: &LpData,
    params: &LpParams,
    col_bounds: Option<(&[f64], &[f64])>,
    basis: Option<&[VarStatus]>,
    cutoff: f64,
) -> Result<LpResult, Error> {
    if params.method == Method::Pdlp && basis.is_none() && cutoff == f64::INFINITY {
        return pdlp::solve(data, params, col_bounds);
    }
    if params.method == Method::Barrier && basis.is_none() && cutoff == f64::INFINITY {
        return match ipm::solve(data, params, col_bounds) {
            Err(Error::Numerical(ref msg)) if !params.interrupted() && msg.starts_with("barrier abandoned:") => {
                pdlp::solve(data, params, col_bounds)
            }
            other => other,
        };
    }
    // The primal simplex runs on the sparse factorization of the dual engine. The dense
    // one of `primal` is kept behind it for what it is good at: on a program small enough
    // for its `m x m` inverse it settles cases the engine gives up on, an infeasibility
    // proof among them.
    if params.method == Method::Primal
        && cutoff == f64::INFINITY
        && let Some(res) = solve_primal_sparse(data, params, col_bounds, basis)
    {
        return res;
    }
    if params.method == Method::Primal && data.m <= primal::DENSE_MAX_ROWS {
        let spent = match primal::solve_primal(data, params, col_bounds, basis, cutoff)? {
            primal::PrimalEnd::Solved(res) => return Ok(res),
            primal::PrimalEnd::Unproven { iterations } => iterations,
        };
        // The primal simplex found no feasible point and could not prove that there is
        // none. The dual simplex can tell the two apart, so it is given the model.
        let dual = LpParams { method: Method::Auto, ..params.clone() };
        return match solve_lp(data, &dual, col_bounds, basis, cutoff) {
            Ok(mut res) => {
                res.iterations += spent;
                Ok(res)
            }
            Err(Error::Numerical(msg)) => {
                Err(Error::Numerical(format!("infeasibility could not be proven by the primal simplex, and then: {msg}")))
            }
            Err(e) => Err(e),
        };
    }
    if col_bounds.is_none()
        && basis.is_none()
        && cutoff == f64::INFINITY
        && data.m >= 500
        && data.m > 2 * data.n
        && let Some(res) = try_solve_dualized(data, params)
    {
        return Ok(res);
    }
    // A basis handed in is often the optimum of this program under another objective:
    // primal feasible still, and no longer dual feasible. The primal simplex walks on from
    // it, where the dual simplex would first have to make it dual feasible.
    let mut e = if basis.is_some() {
        Engine::new_primal_first(data, params, LuFactor::new(), col_bounds, basis)
    } else {
        Engine::new(data, params, LuFactor::new(), col_bounds, basis)
    };
    let status = match e.run(cutoff) {
        Ok(s) => s,
        Err(Stop::IterationLimit) => LpStatus::IterationLimit,
        Err(Stop::TimeLimit) => LpStatus::TimeLimit,
        Err(Stop::Numerical) => {
            if std::env::var_os("FEASIBLE_DEBUG").is_some() {
                eprintln!("engine: Numerical iterations={} {:?}", e.iterations(), e.diag);
                eprintln!("final: {}", e.quality());
            }
            return Err(Error::Numerical("no acceptable pivot in the dual simplex".into()));
        }
    };
    if std::env::var_os("FEASIBLE_DEBUG").is_some() {
        eprintln!("engine: {status:?} iterations={} {:?}", e.iterations(), e.diag);
        eprintln!("final: {}", e.quality());
    }
    Ok(e.into_result(status))
}

/// The primal simplex on the sparse factorization of the dual engine.
///
/// A feasible basis comes first: the program is solved with every cost at zero, for which
/// any basis is dual feasible, so the dual simplex finds a feasible point or proves there
/// is none. From there the primal simplex optimizes the real objective and keeps the
/// basis feasible on the way. A start basis that is feasible already goes straight to the
/// second step.
///
/// `None` when the simplex failed numerically, which leaves the program to the caller's
/// other ways of solving it.
fn solve_primal_sparse(
    data: &LpData,
    params: &LpParams,
    col_bounds: Option<(&[f64], &[f64])>,
    basis: Option<&[VarStatus]>,
) -> Option<Result<LpResult, Error>> {
    let m = data.m;
    let (col_lb, col_ub) = col_bounds.unwrap_or((&data.lb[m..], &data.ub[m..]));
    let mut e = Engine::new_primal_first(data, params, LuFactor::new(), col_bounds, basis);
    let stopped = |stop: Stop| match stop {
        Stop::IterationLimit => Some(LpStatus::IterationLimit),
        Stop::TimeLimit => Some(LpStatus::TimeLimit),
        Stop::Numerical => None,
    };
    let zero = vec![0.0; data.n];
    let feasible = match e.resolve_with_costs(col_lb, col_ub, &zero, None, f64::INFINITY, params.iteration_limit) {
        Ok(status) => status,
        Err(stop) => stopped(stop)?,
    };
    if feasible != LpStatus::Optimal {
        // infeasible, or out of time or iterations: there is no second step
        return Some(Ok(e.into_result(feasible)));
    }
    let left = params.iteration_limit.saturating_sub(e.iterations());
    let status = match e.resolve(col_lb, col_ub, None, f64::INFINITY, left) {
        Ok(status) => status,
        Err(stop) => stopped(stop)?,
    };
    if std::env::var_os("FEASIBLE_DEBUG").is_some() {
        eprintln!("engine (primal): {status:?} iterations={} {:?}", e.iterations(), e.diag);
    }
    Some(Ok(e.into_result(status)))
}

/// Auto-dualize a tall LP (`m > 2 * n`) so the dual simplex basis has size
/// `n_unfixed` instead of `m`. Returns `None` (falling back to the primal
/// engine) on non-optimal outcomes, degenerate dual-slack bases, or if the
/// mapped primal/dual solution fails KKT residual checks.
fn try_solve_dualized(data: &LpData, params: &LpParams) -> Option<LpResult> {
    const NONE: usize = usize::MAX;
    let (m0, n0) = (data.m, data.n);
    // Reject invalid/inverted bounds early.
    for k in 0..m0 + n0 {
        let (l, u) = (data.lb[k], data.ub[k]);
        if !(l <= u) || l == f64::INFINITY || u == f64::NEG_INFINITY {
            return None;
        }
    }
    let mut contrib = vec![0.0; m0];
    let mut cnt = vec![0usize; m0];
    let mut col_var = vec![NONE; n0];
    let mut md = 0usize; // dual rows = unfixed primal cols
    for j in 0..n0 {
        let (l, u) = (data.lb[m0 + j], data.ub[m0 + j]);
        if l == u {
            for p in data.col_start[j]..data.col_start[j + 1] {
                contrib[data.row_idx[p]] += data.vals[p] * l;
            }
        } else {
            col_var[j] = md;
            md += 1;
            for p in data.col_start[j]..data.col_start[j + 1] {
                if data.vals[p] != 0.0 {
                    cnt[data.row_idx[p]] += 1;
                }
            }
        }
    }
    if md == 0 || m0 <= 2 * md {
        return None;
    }

    let mut d_col_start = vec![0usize];
    let mut d_row_idx = Vec::new();
    let mut d_vals = Vec::new();
    let mut d_lb = Vec::with_capacity(md + m0 + 2 * md);
    let mut d_ub = Vec::with_capacity(md + m0 + 2 * md);
    let mut d_c = Vec::with_capacity(md + m0 + 2 * md);

    // Dual equality rows: (A^T y + zl + zu)_r = c_j.
    for j in 0..n0 {
        if col_var[j] != NONE {
            let cj = data.c[m0 + j];
            d_lb.push(cj);
            d_ub.push(cj);
            d_c.push(0.0);
        }
    }

    let mut row_y = vec![(NONE, NONE); m0];
    let mut entries: Vec<(usize, f64)> = Vec::new();
    let mut nd = 0usize;
    let mut push_col = |ents: &[(usize, f64)], lo: f64, hi: f64, cost: f64| -> usize {
        let id = nd;
        nd += 1;
        for &(r, a) in ents {
            d_row_idx.push(r);
            d_vals.push(a);
        }
        d_col_start.push(d_row_idx.len());
        d_lb.push(lo);
        d_ub.push(hi);
        d_c.push(cost);
        id
    };

    for i in 0..m0 {
        let free = data.lb[i] == f64::NEG_INFINITY && data.ub[i] == f64::INFINITY;
        if free {
            continue;
        }
        if cnt[i] == 0 {
            let ri = data.row_scale[i];
            let act_u = contrib[i] / ri;
            let lb_u = data.lb[i] / ri;
            let ub_u = data.ub[i] / ri;
            if (lb_u.is_finite() && act_u < lb_u - params.tol_bnd * (1.0 + lb_u.abs()))
                || (ub_u.is_finite() && act_u > ub_u + params.tol_bnd * (1.0 + ub_u.abs()))
            {
                return None;
            }
            continue;
        }
        entries.clear();
        for q in data.row_start[i]..data.row_start[i + 1] {
            let r = col_var[data.col_idx[q]];
            let a = data.row_vals[q];
            if r != NONE && a != 0.0 {
                entries.push((r, a));
            }
        }
        if entries.is_empty() {
            continue;
        }
        let rl = data.lb[i] - contrib[i];
        let ru = data.ub[i] - contrib[i];
        if rl == ru {
            let id = push_col(&entries, f64::NEG_INFINITY, f64::INFINITY, -rl);
            row_y[i] = (id, NONE);
        } else if rl.is_finite() && !ru.is_finite() {
            let id = push_col(&entries, 0.0, f64::INFINITY, -rl);
            row_y[i] = (id, NONE);
        } else if !rl.is_finite() && ru.is_finite() {
            let id = push_col(&entries, f64::NEG_INFINITY, 0.0, -ru);
            row_y[i] = (NONE, id);
        } else {
            let id_pos = push_col(&entries, 0.0, f64::INFINITY, -rl);
            let id_neg = push_col(&entries, f64::NEG_INFINITY, 0.0, -ru);
            row_y[i] = (id_pos, id_neg);
        }
    }

    let mut col_z = vec![(NONE, NONE); n0];
    for j in 0..n0 {
        let r = col_var[j];
        if r == NONE {
            continue;
        }
        let (cl, cu) = (data.lb[m0 + j], data.ub[m0 + j]);
        let id_l = if cl.is_finite() { push_col(&[(r, 1.0)], 0.0, f64::INFINITY, -cl) } else { NONE };
        let id_u = if cu.is_finite() { push_col(&[(r, 1.0)], f64::NEG_INFINITY, 0.0, -cu) } else { NONE };
        col_z[j] = (id_l, id_u);
    }

    let mut dual_data = LpData {
        m: md,
        n: nd,
        col_start: d_col_start,
        row_idx: d_row_idx,
        vals: d_vals,
        lb: d_lb,
        ub: d_ub,
        c: d_c,
        sign: 1.0,
        row_scale: vec![1.0; md],
        col_scale: vec![1.0; nd],
        row_start: Vec::new(),
        col_idx: Vec::new(),
        row_vals: Vec::new(),
    };
    dual_data.build_rows();

    let mut e = Engine::new(&dual_data, params, LuFactor::new(), None, None);
    let t0 = crate::time::Instant::now();
    let status = match e.run(f64::INFINITY) {
        Ok(s) => s,
        Err(Stop::IterationLimit) => return Some(e.into_result(LpStatus::IterationLimit)),
        Err(Stop::TimeLimit) => return Some(e.into_result(LpStatus::TimeLimit)),
        Err(Stop::Numerical) => return None,
    };
    if std::env::var_os("FEASIBLE_DEBUG").is_some() {
        eprintln!("dualized: {md}x{nd} -> {status:?} in {:.3}s ({} iters)", t0.elapsed().as_secs_f64(), e.iterations());
    }
    if status != LpStatus::Optimal {
        return None;
    }
    let dres = e.into_result(status);

    // Map dual solution back to primal (x, d, stat).
    let mut x = vec![0.0; m0 + n0];
    let mut d = vec![0.0; m0 + n0];
    let mut stat = vec![VarStatus::Basic; m0 + n0];

    for j in 0..n0 {
        let r = col_var[j];
        if r == NONE {
            x[m0 + j] = data.lb[m0 + j];
            stat[m0 + j] = VarStatus::Fixed;
        } else {
            let xj = -dres.d[r];
            if !xj.is_finite() {
                return None;
            }
            x[m0 + j] = xj;
            let (id_l, id_u) = col_z[j];
            if id_l != NONE && dres.stat[md + id_l] == VarStatus::Basic {
                stat[m0 + j] = VarStatus::AtLower;
            } else if id_u != NONE && dres.stat[md + id_u] == VarStatus::Basic {
                stat[m0 + j] = VarStatus::AtUpper;
            } else if dres.stat[r] == VarStatus::Basic {
                let (cl, cu) = (data.lb[m0 + j], data.ub[m0 + j]);
                let sj = data.col_scale[j];
                let ptol = params.tol_bnd;
                if cl.is_finite() && ((xj - cl) * sj).abs() <= ptol * (1.0 + (cl * sj).abs()) {
                    stat[m0 + j] = VarStatus::AtLower;
                } else if cu.is_finite() && ((xj - cu) * sj).abs() <= ptol * (1.0 + (cu * sj).abs()) {
                    stat[m0 + j] = VarStatus::AtUpper;
                } else if !cl.is_finite() && !cu.is_finite() {
                    stat[m0 + j] = VarStatus::Free;
                } else {
                    return None;
                }
            } else {
                stat[m0 + j] = VarStatus::Basic;
            }
        }
    }
    // Compute primal row activities x[0..m0] = A * x[m0..].
    for j in 0..n0 {
        let xj = x[m0 + j];
        if xj != 0.0 {
            for p in data.col_start[j]..data.col_start[j + 1] {
                x[data.row_idx[p]] += data.vals[p] * xj;
            }
        }
    }
    // Map dual variables y[0..m0] and row basis statuses.
    for i in 0..m0 {
        let (id_p, id_n) = row_y[i];
        let mut yi = 0.0;
        if id_p != NONE {
            yi += dres.x[md + id_p];
        }
        if id_n != NONE {
            yi += dres.x[md + id_n];
        }
        if !yi.is_finite() {
            return None;
        }
        d[i] = yi;
        let rl = data.lb[i];
        let ru = data.ub[i];
        if id_p != NONE && dres.stat[md + id_p] == VarStatus::Basic {
            stat[i] = if rl == ru { VarStatus::Fixed } else { VarStatus::AtLower };
        } else if id_n != NONE && dres.stat[md + id_n] == VarStatus::Basic {
            stat[i] = VarStatus::AtUpper;
        } else {
            stat[i] = VarStatus::Basic;
        }
    }
    // Compute primal reduced costs d[m0 + j] = c_j - (A^T y)_j.
    let mut obj = 0.0;
    for j in 0..n0 {
        let mut s = data.c[m0 + j];
        for p in data.col_start[j]..data.col_start[j + 1] {
            s -= data.vals[p] * d[data.row_idx[p]];
        }
        d[m0 + j] = s;
        obj += data.c[m0 + j] * x[m0 + j];
    }

    // Verify exact basis count and primal/dual feasibility before accepting.
    let n_basic = stat.iter().filter(|&&s| s == VarStatus::Basic).count();
    let dbg = std::env::var_os("FEASIBLE_DEBUG").is_some();
    if n_basic != m0 {
        if dbg {
            eprintln!("dualized reject: n_basic={n_basic} != m0={m0}");
        }
        return None;
    }
    let ptol = params.tol_bnd;
    let dtol = params.tol_dj;
    for k in 0..m0 + n0 {
        let (xk_u, l_u, u_u, dk_u, c_u) = if k < m0 {
            let ri = data.row_scale[k];
            (x[k] / ri, data.lb[k] / ri, data.ub[k] / ri, d[k] * ri, 0.0)
        } else {
            let sj = data.col_scale[k - m0];
            (x[k] * sj, data.lb[k] * sj, data.ub[k] * sj, d[k] / sj, data.c[k] / sj)
        };
        if l_u.is_finite() && xk_u < l_u - ptol * (1.0 + l_u.abs()) {
            if dbg {
                eprintln!("dualized reject: lb viol k={k} x={xk_u} l={l_u}");
            }
            return None;
        }
        if u_u.is_finite() && xk_u > u_u + ptol * (1.0 + u_u.abs()) {
            if dbg {
                eprintln!("dualized reject: ub viol k={k} x={xk_u} u={u_u}");
            }
            return None;
        }
        let scale = 1.0 + c_u.abs();
        match stat[k] {
            VarStatus::AtLower if dk_u < -dtol * scale => {
                if dbg {
                    eprintln!("dualized reject: AtLower d viol k={k} d={dk_u}");
                }
                return None;
            }
            VarStatus::AtUpper if dk_u > dtol * scale => {
                if dbg {
                    eprintln!("dualized reject: AtUpper d viol k={k} d={dk_u}");
                }
                return None;
            }
            VarStatus::Basic | VarStatus::Free if k >= m0 && dk_u.abs() > dtol * scale => {
                if dbg {
                    eprintln!("dualized reject: Basic/Free d viol k={k} d={dk_u}");
                }
                return None;
            }
            _ => {}
        }
    }
    Some(LpResult { status: LpStatus::Optimal, x, d, stat, obj, iterations: dres.iterations })
}
