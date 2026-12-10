//! Convex quadratically constrained programming (QCP / SOCP / MIQCP),
//! big-M-free indicator constraints, and SOS1 / SOS2 special ordered sets.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::Duration;

use crate::lp::certify::Iv;
use crate::problem::{Indicator, LinExpr, Problem, QuadConstr, Sense, Sos, SosKind, Var};
use crate::solution::{Error, Limit, ObjTransform, Options, Outcome, Solution, Stats, Violations};
use crate::time::Instant;

pub(crate) type SubSolver<'a> = &'a dyn Fn(&Problem, &Options) -> Result<Outcome, Error>;

const SAFE_BIG_M: f64 = 1e5;

/// Solve a [`Problem`] containing quadratic/SOCP constraints, indicator
/// constraints, or SOS1/SOS2 sets.
pub(crate) fn solve_extended(prob: &Problem, opts: &Options, solve_sub: SubSolver<'_>) -> Result<Outcome, Error> {
    let start = Instant::now();
    let deadline = opts.time_limit.and_then(|d| start.checked_add(d));
    let qconstrs = canonicalize_qconstrs(prob)?;
    if prob.has_quadratic() {
        let sgn = if prob.sense == Sense::Maximize { -1.0 } else { 1.0 };
        let q_scaled: Vec<(usize, usize, f64)> = prob.quad.iter().map(|&(i, j, q)| (i, j, sgn * q)).collect();
        if !super::is_psd_matrix(prob.num_vars(), &q_scaled) {
            return Err(Error::Unsupported("quadratic objective is not convex (Hessian is not positive semidefinite)".into()));
        }
    }

    // Continuous relaxation (`relax_integrality` drops integrality, indicators, and SOS).
    let has_discrete = !opts.relax_integrality && (prob.has_integers() || !prob.indicators.is_empty() || !prob.sos.is_empty());
    if !has_discrete {
        if qconstrs.is_empty() {
            let mut rel = prob.clone();
            rel.indicators.clear();
            rel.sos.clear();
            rel.qconstrs.clear();
            for c in &mut rel.cols {
                c.integer = false;
            }
            return solve_sub(&rel, opts);
        }
        let lb: Vec<f64> = prob.cols.iter().map(|c| c.lb).collect();
        let ub: Vec<f64> = prob.cols.iter().map(|c| c.ub).collect();
        return solve_continuous_qcp(prob, &qconstrs, &lb, &ub, &[], opts, start, deadline, solve_sub);
    }

    // Fast pure-MIP / pure-MIQP path when all indicators admit tight finite big-M
    // bounds (`<= 1e5`) and there are no SOS sets or quadratic constraints.
    if qconstrs.is_empty()
        && prob.sos.is_empty()
        && let Some(reform) = try_small_bigm_reformulation(prob)
    {
        return solve_sub(&reform, opts);
    }

    solve_discrete_bnb(prob, &qconstrs, opts, start, deadline, solve_sub)
}

/// Validate and canonicalize every quadratic constraint into either a verified
/// PSD quadratic form (`soc_rhs == None`) or a non-negative Lorentz cone
/// (`soc_rhs == Some((t, beta))`).
fn canonicalize_qconstrs(prob: &Problem) -> Result<Vec<QuadConstr>, Error> {
    let n = prob.num_vars();
    let mut out = Vec::with_capacity(prob.qconstrs.len());
    for qc in &prob.qconstrs {
        if let Some((t, beta)) = qc.soc_rhs {
            if prob.cols[t].ub < 0.0 {
                // `x_t >= 0` is required by the Lorentz cone; `ub < 0` makes it infeasible
                // (keep canonical form; variable bound `lb[t] = max(lb[t], 0)` catches infeasibility).
            }
            let _ = beta;
            out.push(qc.clone());
            continue;
        }
        if super::is_psd_matrix(n, &qc.q) {
            out.push(qc.clone());
            continue;
        }
        // Check algebraic Lorentz cone: `sum_{j != t} a_j x_j^2 - b_t x_t^2 <= 0` with `x_t >= 0`.
        if qc.lin.is_empty() && qc.ub.abs() <= 1e-12 && qc.q.iter().all(|&(i, j, _)| i == j) {
            let negs: Vec<(usize, f64)> = qc.q.iter().filter(|&&(_, _, q)| q < 0.0).map(|&(i, _, q)| (i, q)).collect();
            if negs.len() == 1 {
                let (t, q_tt) = negs[0];
                if prob.cols[t].lb >= -1e-12 {
                    let pos_q: Vec<(usize, usize, f64)> = qc.q.iter().copied().filter(|&(_, _, q)| q > 0.0).collect();
                    let beta = (-0.5 * q_tt).sqrt();
                    out.push(QuadConstr { q: pos_q, lin: Vec::new(), ub: 0.0, soc_rhs: Some((t, beta)) });
                    continue;
                }
            }
        }
        return Err(Error::Unsupported(
            "quadratic constraint is not convex (Hessian is neither PSD nor a non-negative Lorentz cone)".into(),
        ));
    }
    Ok(out)
}

/// Convert indicators to linear constraints only when every indicator has finite
/// implied activity bounds with `M <= SAFE_BIG_M`.
fn try_small_bigm_reformulation(prob: &Problem) -> Option<Problem> {
    let lb: Vec<f64> = prob.cols.iter().map(|c| c.lb).collect();
    let ub: Vec<f64> = prob.cols.iter().map(|c| c.ub).collect();
    let mut rows_to_add: Vec<(LinExpr, (f64, f64))> = Vec::new();
    for ind in &prob.indicators {
        let (terms, ilb, iub) = without_own_binary(ind);
        let (min_a, max_a, pad) = implied_activity(&terms, &lb, &ub)?;
        // A side the column bounds already imply needs no row. Writing one would give the
        // binary a coefficient that is nothing but the padding of the activity (`1e-10`
        // beside coefficients of order one), and the LP scaling then blows the row up.
        if iub.is_finite() && max_a - pad > iub {
            let m_u = (max_a - iub).max(0.0);
            if m_u > SAFE_BIG_M {
                return None;
            }
            let mut e = terms_to_expr(&terms);
            if ind.active_val {
                e.add_term(Var(ind.bin), m_u);
                rows_to_add.push((e, (f64::NEG_INFINITY, iub + m_u)));
            } else {
                e.add_term(Var(ind.bin), -m_u);
                rows_to_add.push((e, (f64::NEG_INFINITY, iub)));
            }
        }
        if ilb.is_finite() && min_a + pad < ilb {
            let m_l = (ilb - min_a).max(0.0);
            if m_l > SAFE_BIG_M {
                return None;
            }
            let mut e = terms_to_expr(&terms);
            if ind.active_val {
                e.add_term(Var(ind.bin), -m_l);
                rows_to_add.push((e, (ilb - m_l, f64::INFINITY)));
            } else {
                e.add_term(Var(ind.bin), m_l);
                rows_to_add.push((e, (ilb, f64::INFINITY)));
            }
        }
    }
    let mut out = prob.clone();
    out.indicators.clear();
    for (e, b) in rows_to_add {
        out.add_constr(e, b);
    }
    Some(out)
}

/// The row of an indicator without its own binary: where the row applies the binary has
/// its active value, so its term is a constant and moves into the bounds. Left in, its
/// coefficient would nearly cancel against the big-M one.
fn without_own_binary(ind: &crate::problem::Indicator) -> (Vec<(usize, f64)>, f64, f64) {
    let own: f64 = ind.terms.iter().filter(|&&(j, _)| j == ind.bin).map(|&(_, a)| a).sum();
    let shift = if ind.active_val { own } else { 0.0 };
    let terms = ind.terms.iter().copied().filter(|&(j, _)| j != ind.bin).collect();
    (terms, ind.lb - shift, ind.ub - shift)
}

/// The range of `terms` over the box, widened by a padding for the rounding of the sums,
/// and that padding.
fn implied_activity(terms: &[(usize, f64)], lb: &[f64], ub: &[f64]) -> Option<(f64, f64, f64)> {
    let mut min_a = 0.0f64;
    let mut max_a = 0.0f64;
    let mut mag = 0.0f64;
    for &(j, a) in terms {
        let (lo, hi) = if a > 0.0 { (a * lb[j], a * ub[j]) } else { (a * ub[j], a * lb[j]) };
        if !lo.is_finite() || !hi.is_finite() {
            return None;
        }
        min_a += lo;
        max_a += hi;
        mag += lo.abs() + hi.abs();
    }
    let pad = 1e-11 * mag;
    Some((min_a - pad, max_a + pad, pad))
}

fn terms_to_expr(terms: &[(usize, f64)]) -> LinExpr {
    let mut e = LinExpr::new();
    for &(j, a) in terms {
        e.add_term(Var(j), a);
    }
    e
}

/// Outward-rounded supporting hyperplane `(coefs, rhs)` (`sum c_j x_j <= rhs`)
/// of `qc` at `x_bar`, valid for every `qc`-feasible point in `[lb, ub]`.
fn outer_approx_cut(qc: &QuadConstr, x_bar: &[f64], lb: &[f64], ub: &[f64]) -> Option<(Vec<(usize, f64)>, f64)> {
    if let Some((t, beta)) = qc.soc_rhs {
        let mut sq = 0.0f64;
        for &(j, _, qjj) in &qc.q {
            let u = (0.5 * qjj).sqrt() * x_bar[j];
            sq += u * u;
        }
        let norm = sq.sqrt();
        if norm <= 1e-14 || !norm.is_finite() {
            return None;
        }
        let mut coefs = Vec::with_capacity(qc.q.len() + 1);
        let mut sum_hi = 0.0f64;
        for &(j, _, qjj) in &qc.q {
            let alpha_sq = 0.5 * qjj;
            if alpha_sq <= 0.0 {
                continue;
            }
            let c_j = (alpha_sq * x_bar[j]) / norm;
            if c_j == 0.0 {
                continue;
            }
            if !c_j.is_finite() {
                return None;
            }
            let num_hi = (c_j * c_j).next_up();
            let den_lo = alpha_sq.next_down().max(f64::MIN_POSITIVE);
            sum_hi = (sum_hi + (num_hi / den_lo).next_up()).next_up();
            coefs.push((j, c_j));
        }
        if coefs.is_empty() {
            return None;
        }
        let scale_hi = sum_hi.sqrt().next_up().max(1.0);
        let rhs_coef = -(beta * scale_hi).next_up();
        if !rhs_coef.is_finite() {
            return None;
        }
        if let Some(pos) = coefs.iter().position(|&(j, _)| j == t) {
            coefs[pos].1 += rhs_coef;
        } else {
            coefs.push((t, rhs_coef));
        }
        return Some((coefs, 0.0));
    }

    // PSD quadratic constraint: `(Q x_bar + lin)^T x <= ub + 0.5 * x_bar^T Q x_bar`.
    // Snap `x_bar` to `f32` precision when any active column has infinite bounds so
    // `x_snap[i] * x_snap[j]` is exact in 53-bit `f64` and `Q x_snap` is tight.
    let any_inf =
        qc.q.iter().any(|&(i, j, _)| !lb[i].is_finite() || !ub[i].is_finite() || !lb[j].is_finite() || !ub[j].is_finite());
    let xb: Vec<f64> = if any_inf {
        x_bar.iter().map(|&v| (v.clamp(-1e8, 1e8) as f32) as f64).collect()
    } else {
        x_bar.iter().map(|&v| v.clamp(-1e9, 1e9)).collect()
    };

    let n = xb.len();
    let mut g_iv = vec![Iv::point(0.0); n];
    for &(j, a) in &qc.lin {
        g_iv[j] = g_iv[j].add(Iv::point(a));
    }
    let mut quad_iv = Iv::point(0.0);
    for &(i, j, q) in &qc.q {
        let q_iv = Iv::point(q);
        g_iv[i] = g_iv[i].add(q_iv.mul_point(xb[j]));
        if i != j {
            g_iv[j] = g_iv[j].add(q_iv.mul_point(xb[i]));
            quad_iv = quad_iv.add(q_iv.mul_point(xb[i]).mul_point(xb[j]));
        } else {
            quad_iv = quad_iv.add(Iv::point(0.5).mul_point(q).mul_point(xb[i]).mul_point(xb[i]));
        }
    }
    let mut rhs_iv = Iv::point(qc.ub).add(quad_iv);
    let mut coefs = Vec::new();
    for j in 0..n {
        let gj = g_iv[j];
        if gj.lo == 0.0 && gj.hi == 0.0 {
            continue;
        }
        let mid = gj.midpoint();
        if gj.lo < gj.hi {
            let err = Iv::new((gj.lo - mid).next_down(), (gj.hi - mid).next_up());
            let bnd = err.mul_range(lb[j], ub[j]);
            if bnd.hi.is_finite() {
                rhs_iv = rhs_iv.add(Iv::point(bnd.hi));
            } else {
                // Conservative relative dilation when `lb[j]` or `ub[j]` is infinite.
                rhs_iv = rhs_iv.add(Iv::point(1e-11 * (1.0 + rhs_iv.hi.abs() + mid.abs())));
            }
        }
        if mid != 0.0 {
            coefs.push((j, mid));
        }
    }
    if coefs.is_empty() || !rhs_iv.hi.is_finite() {
        return None;
    }
    Some((coefs, rhs_iv.hi))
}

/// Seed initial axis-bounding outer-approximation cuts so curved directions of
/// `qconstrs` are bounded from Round 0 even when variables are free (`-inf..+inf`).
fn seed_initial_oa_cuts(master: &mut Problem, qconstrs: &[QuadConstr], lb: &[f64], ub: &[f64]) {
    let n = lb.len();
    let x0: Vec<f64> = (0..n)
        .map(|j| {
            let l = if lb[j].is_finite() { lb[j] } else { -1e6 };
            let u = if ub[j].is_finite() { ub[j] } else { 1e6 };
            0.0f64.clamp(l, u)
        })
        .collect();

    for qc in qconstrs {
        if let Some((t, beta)) = qc.soc_rhs {
            for &(j, _, qjj) in &qc.q {
                let alpha = (0.5 * qjj).sqrt().next_down().max(0.0);
                if alpha > 0.0 {
                    // `|alpha * x_j| <= beta * x_t`
                    let mut e1 = LinExpr::new();
                    e1.add_term(Var(j), alpha);
                    e1.add_term(Var(t), -beta.next_up());
                    master.add_constr(e1, ..=0.0);

                    let mut e2 = LinExpr::new();
                    e2.add_term(Var(j), -alpha);
                    e2.add_term(Var(t), -beta.next_up());
                    master.add_constr(e2, ..=0.0);
                }
            }
            if let Some((c, r)) = outer_approx_cut(qc, &x0, lb, ub) {
                master.add_constr(terms_to_expr(&c), ..=r);
            }
        } else {
            if let Some((c, r)) = outer_approx_cut(qc, &x0, lb, ub) {
                master.add_constr(terms_to_expr(&c), ..=r);
            }
            // Add +/- axis tangents along diagonal variables of `qc.q` (up to 32 per row).
            for &(i, j, qii) in qc.q.iter().filter(|&&(i, j, q)| i == j && q > 0.0).take(32) {
                let _ = j;
                let step = (1.0 / qii.sqrt()).clamp(0.25, 10.0);
                for dir in [-step, step] {
                    let mut xp = x0.clone();
                    xp[i] = (x0[i] + dir).clamp(lb[i], ub[i]);
                    if (xp[i] - x0[i]).abs() > 1e-9
                        && let Some((c, r)) = outer_approx_cut(qc, &xp, lb, ub)
                    {
                        master.add_constr(terms_to_expr(&c), ..=r);
                    }
                }
            }
        }
    }
}

fn max_qconstr_viol(qconstrs: &[QuadConstr], x: &[f64]) -> f64 {
    let mut v = 0.0f64;
    for qc in qconstrs {
        if let Some((t, _)) = qc.soc_rhs {
            v = v.max((-x[t]).max(0.0));
        }
        v = v.max((qc.eval(x) - qc.ub).max(0.0));
    }
    v
}

/// Phase-1 Slater / feasibility solver: finds a point `x` satisfying all linear
/// constraints, bounds, and `qconstrs`, or proves the QCP is infeasible.
#[allow(clippy::too_many_arguments)]
fn find_feasible_qcp_point(
    base_lin: &Problem,
    qconstrs: &[QuadConstr],
    lb: &[f64],
    ub: &[f64],
    opts: &Options,
    deadline: Option<Instant>,
    iters_acc: &mut u64,
    solve_sub: SubSolver<'_>,
) -> Result<Result<Vec<f64>, Outcome>, Error> {
    let n = base_lin.num_vars();
    let mut p1 = base_lin.clone();
    p1.sense = Sense::Minimize;
    p1.obj_offset = 0.0;
    p1.quad.clear();
    for j in 0..n {
        p1.cols[j].obj = 0.0;
        p1.cols[j].integer = false;
        p1.cols[j].lb = lb[j];
        p1.cols[j].ub = ub[j];
    }
    // Slack `s in [-1.0, 1e12]` measuring max nonlinear constraint violation.
    let s_var = p1.add_var(-1.0..=1e12, 1.0);
    let mut lb_ext = lb.to_vec();
    let mut ub_ext = ub.to_vec();
    lb_ext.push(-1.0);
    ub_ext.push(1e12);

    // Add initial relaxed tangents `g_k(x0) + grad^T (x - x0) - s <= 0`.
    let x0: Vec<f64> = (0..n)
        .map(|j| {
            let l = if lb[j].is_finite() { lb[j] } else { -1e4 };
            let u = if ub[j].is_finite() { ub[j] } else { 1e4 };
            0.0f64.clamp(l, u)
        })
        .collect();
    for qc in qconstrs {
        if let Some((c, r)) = outer_approx_cut(qc, &x0, lb, ub) {
            let mut e = terms_to_expr(&c);
            e.add_term(s_var, -1.0);
            p1.add_constr(e, ..=r);
        }
        for &(i, j, _qii) in qc.q.iter().filter(|&&(i, j, q)| i == j && q > 0.0).take(16) {
            let _ = j;
            for dir in [-1.0, 1.0] {
                let mut xp = x0.clone();
                xp[i] = (x0[i] + dir).clamp(lb[i], ub[i]);
                if let Some((c, r)) = outer_approx_cut(qc, &xp, lb, ub) {
                    let mut e = terms_to_expr(&c);
                    e.add_term(s_var, -1.0);
                    p1.add_constr(e, ..=r);
                }
            }
        }
    }

    let mut x_prev: Option<Vec<f64>> = None;
    for _round in 0..45 {
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            return Ok(Err(Outcome::Stopped { limit: Limit::Time, best: None }));
        }
        if opts.interrupt.as_ref().is_some_and(|i| i.is_triggered()) {
            return Ok(Err(Outcome::Stopped { limit: Limit::Interrupted, best: None }));
        }
        let rem = deadline.map(|dl| dl.saturating_duration_since(Instant::now()));
        let sub_opts = Options {
            time_limit: rem,
            relax_integrality: true,
            presolve: false,
            concurrent: false,
            threads: 1,
            verbose: false,
            progress: None,
            ..opts.clone()
        };
        match solve_sub(&p1, &sub_opts)? {
            Outcome::Infeasible => return Ok(Err(Outcome::Infeasible)),
            Outcome::Stopped { limit, .. } => return Ok(Err(Outcome::Stopped { limit, best: None })),
            Outcome::Unbounded => {
                // Bound free variables gently in Phase 1 to locate a feasible point.
                for j in 0..n {
                    if !p1.cols[j].lb.is_finite() {
                        p1.cols[j].lb = -1e6;
                    }
                    if !p1.cols[j].ub.is_finite() {
                        p1.cols[j].ub = 1e6;
                    }
                }
                continue;
            }
            Outcome::Optimal(sol) => {
                *iters_acc += sol.stats().iterations;
                let s_lb = sol.certified_bound().unwrap_or(sol.objective()).min(sol.objective());
                if s_lb > opts.primal_tol {
                    return Ok(Err(Outcome::Infeasible));
                }
                let x_cur = sol.values()[..n].to_vec();
                if max_qconstr_viol(qconstrs, &x_cur) <= opts.primal_tol {
                    return Ok(Ok(x_cur));
                }
                if let Some(xp) = &x_prev {
                    let mid: Vec<f64> = (0..n).map(|j| 0.5 * (xp[j] + x_cur[j])).collect();
                    if max_qconstr_viol(qconstrs, &mid) <= opts.primal_tol {
                        return Ok(Ok(mid));
                    }
                    for qc in qconstrs {
                        if qc.eval(&mid) - qc.ub > -1e-3
                            && let Some((c, r)) = outer_approx_cut(qc, &mid, lb, ub)
                        {
                            let mut e = terms_to_expr(&c);
                            e.add_term(s_var, -1.0);
                            p1.add_constr(e, ..=r);
                        }
                    }
                }
                let mut added = 0usize;
                for qc in qconstrs {
                    if qc.eval(&x_cur) - qc.ub > 0.5 * opts.primal_tol
                        && let Some((c, r)) = outer_approx_cut(qc, &x_cur, lb, ub)
                    {
                        let mut e = terms_to_expr(&c);
                        e.add_term(s_var, -1.0);
                        p1.add_constr(e, ..=r);
                        added += 1;
                    }
                }
                x_prev = Some(x_cur);
                if added == 0 {
                    break;
                }
            }
        }
    }

    // Final SQP feasibility polish from `x_prev` if Kelley Phase 1 was slow on curved tangency.
    if let Some(mut xc) = x_prev {
        for _ in 0..8 {
            if max_qconstr_viol(qconstrs, &xc) <= opts.primal_tol {
                return Ok(Ok(xc));
            }
            let mut sqp = base_lin.clone();
            sqp.sense = Sense::Minimize;
            sqp.obj_offset = 0.0;
            sqp.quad.clear();
            for j in 0..n {
                sqp.cols[j].integer = false;
                sqp.cols[j].lb = lb[j];
                sqp.cols[j].ub = ub[j];
                sqp.cols[j].obj = -1e-3 * xc[j];
                sqp.add_hessian_entry(Var(j), Var(j), 1e-3);
            }
            let s_v = sqp.add_var(-1.0..=1e12, 1.0);
            for qc in qconstrs {
                if let Some((c, r)) = outer_approx_cut(qc, &xc, lb, ub) {
                    let mut e = terms_to_expr(&c);
                    e.add_term(s_v, -1.0);
                    sqp.add_constr(e, ..=r);
                }
            }
            let rem = deadline.map(|dl| dl.saturating_duration_since(Instant::now()));
            let sub_opts = Options { time_limit: rem, threads: 1, verbose: false, ..opts.clone() };
            let Outcome::Optimal(sol) = solve_sub(&sqp, &sub_opts)? else { break };
            *iters_acc += sol.stats().iterations;
            if sol.values()[n] > 1e-4 && sol.certified_bound().is_some_and(|b| b > opts.primal_tol) {
                return Ok(Err(Outcome::Infeasible));
            }
            xc = sol.values()[..n].to_vec();
        }
        if max_qconstr_viol(qconstrs, &xc) <= 10.0 * opts.primal_tol {
            return Ok(Ok(xc));
        }
    }
    Ok(Err(Outcome::Infeasible))
}

/// Solve a continuous convex QCP / SOCP on `[lb, ub]` with optional active
/// indicator rows (`active_inds`), returning a primal-feasible solution and an
/// outward-rounded global polyhedral dual bound.
#[allow(clippy::too_many_arguments)]
fn solve_continuous_qcp(
    prob: &Problem,
    qconstrs: &[QuadConstr],
    init_lb: &[f64],
    init_ub: &[f64],
    active_inds: &[usize],
    opts: &Options,
    start: Instant,
    deadline: Option<Instant>,
    solve_sub: SubSolver<'_>,
) -> Result<Outcome, Error> {
    let n = prob.num_vars();
    let mut lb = init_lb.to_vec();
    let ub = init_ub.to_vec();
    for qc in qconstrs {
        if let Some((t, _)) = qc.soc_rhs {
            lb[t] = lb[t].max(0.0);
        }
    }
    for j in 0..n {
        if lb[j] > ub[j] {
            return Ok(Outcome::Infeasible);
        }
    }

    let mut base = prob.clone();
    base.indicators.clear();
    base.sos.clear();
    base.qconstrs.clear();
    for j in 0..n {
        base.cols[j].integer = false;
        base.cols[j].lb = lb[j];
        base.cols[j].ub = ub[j];
    }
    for &idx in active_inds {
        let ind = &prob.indicators[idx];
        base.add_constr(terms_to_expr(&ind.terms), (ind.lb, ind.ub));
    }

    let mut total_iters = 0u64;
    let mut x_feas = match find_feasible_qcp_point(&base, qconstrs, &lb, &ub, opts, deadline, &mut total_iters, solve_sub)? {
        Ok(xf) => xf,
        Err(early) => return Ok(early),
    };

    let tf = ObjTransform::of(prob);
    let eval_min = |x: &[f64]| tf.user_to_min(prob.eval_objective(x));
    let mut z_best = eval_min(&x_feas);
    let mut z_lb = f64::NEG_INFINITY;

    let mut master = base.clone();
    seed_initial_oa_cuts(&mut master, qconstrs, &lb, &ub);
    for qc in qconstrs {
        if let Some((c, r)) = outer_approx_cut(qc, &x_feas, &lb, &ub) {
            master.add_constr(terms_to_expr(&c), ..=r);
        }
    }

    let mut box_r = 1e2f64;
    let mut prev_unbounded_z: Option<f64> = None;
    // The centre the line searches start from: the mean of the feasible points found so
    // far, which is feasible because the region is convex and moves into its interior as
    // points on different parts of the boundary come in. A cut taken where the segment
    // from an interior point to the master's solution leaves the region supports the
    // region there; searching from the incumbent, which is on the boundary, only ever
    // reproduces the tangent at the incumbent.
    let mut centre = Centre { x: x_feas.clone(), count: 1.0 };

    // Cutting planes need more rounds as the dimension grows. The count is capped all the
    // same, because nothing else stops a solve without a time limit; running out of
    // rounds is reported as a limit, with the incumbent and the bound reached.
    let max_rounds = (60 + 20 * n).min(600);
    let converged = 'oa: {
        for round in 0..max_rounds {
            if let Some(dl) = deadline
                && Instant::now() >= dl
            {
                let sol = build_qcp_solution(prob, x_feas, z_lb, total_iters, start);
                return Ok(Outcome::Stopped { limit: Limit::Time, best: Some(sol) });
            }
            if opts.interrupt.as_ref().is_some_and(|i| i.is_triggered()) {
                let sol = build_qcp_solution(prob, x_feas, z_lb, total_iters, start);
                return Ok(Outcome::Stopped { limit: Limit::Interrupted, best: Some(sol) });
            }
            let rem = deadline.map(|dl| dl.saturating_duration_since(Instant::now()));
            let m_opts = Options {
                time_limit: rem,
                relax_integrality: true,
                presolve: false,
                concurrent: false,
                threads: 1,
                verbose: false,
                progress: None,
                ..opts.clone()
            };
            let out = solve_sub(&master, &m_opts)?;
            let sol = match out {
                Outcome::Infeasible => return Ok(Outcome::Infeasible),
                Outcome::Stopped { limit, .. } => {
                    let s = build_qcp_solution(prob, x_feas, z_lb, total_iters, start);
                    return Ok(Outcome::Stopped { limit, best: Some(s) });
                }
                Outcome::Unbounded => {
                    // Solve with a temporary artificial box `[-box_r, box_r]` to distinguish
                    // missing paraboloid OA cuts from true recession unboundedness.
                    let mut boxed = master.clone();
                    for j in 0..n {
                        boxed.cols[j].lb = lb[j].max(centre.x[j] - box_r);
                        boxed.cols[j].ub = ub[j].min(centre.x[j] + box_r).max(boxed.cols[j].lb);
                    }
                    let Outcome::Optimal(bsol) = solve_sub(&boxed, &m_opts)? else {
                        return Ok(Outcome::Unbounded);
                    };
                    total_iters += bsol.stats().iterations;
                    let bx = bsol.values();
                    if max_qconstr_viol(qconstrs, bx) <= opts.primal_tol {
                        let bz = eval_min(bx);
                        if bz < z_best {
                            z_best = bz;
                            x_feas = bx.to_vec();
                        }
                        // (a small box says nothing about the recession of the region)
                        if box_r >= 1e6 {
                            if let Some(pz) = prev_unbounded_z
                                && bz < pz - 1e2
                            {
                                return Ok(Outcome::Unbounded);
                            }
                            prev_unbounded_z = Some(bz);
                        }
                        box_r *= 10.0;
                        if box_r > 1e9 {
                            return Ok(Outcome::Unbounded);
                        }
                        centre.add(bx);
                    } else {
                        let x_bnd = centre.boundary_towards(qconstrs, bx, opts.primal_tol);
                        for qc in qconstrs {
                            if qc.eval(&x_bnd) - qc.ub > -1e-4
                                && let Some((c, r)) = outer_approx_cut(qc, &x_bnd, &lb, &ub)
                            {
                                master.add_constr(terms_to_expr(&c), ..=r);
                            }
                        }
                        centre.add(&x_bnd);
                    }
                    continue;
                }
                Outcome::Optimal(s) => s,
            };
            total_iters += sol.stats().iterations;
            let step_lb = sol.certified_bound().map_or_else(|| tf.user_to_min(sol.objective()), |cb| tf.user_to_min(cb));
            z_lb = z_lb.max(step_lb.min(tf.user_to_min(sol.objective())));

            let x_oa = sol.values();
            let viol = max_qconstr_viol(qconstrs, x_oa);
            if viol <= opts.primal_tol {
                let zo = eval_min(x_oa);
                if zo <= z_best {
                    z_best = zo;
                    x_feas = x_oa.to_vec();
                }
                break 'oa true;
            }

            // Bisection from the centre (`viol <= tol`) to `x_oa` (`viol > tol`).
            let mut x_try = vec![0.0; n];
            let x_bnd = centre.boundary_towards(qconstrs, x_oa, opts.primal_tol);
            centre.add(&x_bnd);
            let zb = eval_min(&x_bnd);
            if zb < z_best && max_qconstr_viol(qconstrs, &x_bnd) <= opts.primal_tol {
                z_best = zb;
                x_feas.clone_from(&x_bnd);
            }

            // Add OA supporting hyperplanes at both `x_oa` and `x_bnd`.
            for pt in [x_oa, x_bnd.as_slice()] {
                for qc in qconstrs {
                    if qc.eval(pt) - qc.ub > -1e-4
                        && let Some((c, r)) = outer_approx_cut(qc, pt, &lb, &ub)
                    {
                        master.add_constr(terms_to_expr(&c), ..=r);
                    }
                }
            }

            let gap = (z_best - z_lb).max(0.0);
            if gap <= 1e-8 * (1.0 + z_best.abs()) {
                break 'oa true;
            }

            // Local SQP step using Lagrangian Hessian `sign * Q_0 + sum_k lam_k grad^2 g_k(x_feas)`
            // for quadratic convergence on curved active sets.
            if (round % 3 == 1 || gap <= 5e-2 * (1.0 + z_best.abs()))
                && let Some(x_sqp) =
                    sqp_polish_step(&base, prob, qconstrs, &x_feas, &lb, &ub, opts, deadline, &mut total_iters, solve_sub)
            {
                // Project `x_sqp` onto QCP feasibility if slightly outside, else accept directly.
                let cand = if max_qconstr_viol(qconstrs, &x_sqp) <= opts.primal_tol {
                    x_sqp.clone()
                } else {
                    let mut lt = 0.0f64;
                    let mut ht = 1.0f64;
                    for _ in 0..28 {
                        let mt = 0.5 * (lt + ht);
                        for j in 0..n {
                            x_try[j] = (1.0 - mt) * x_feas[j] + mt * x_sqp[j];
                        }
                        if max_qconstr_viol(qconstrs, &x_try) <= 0.25 * opts.primal_tol {
                            lt = mt;
                        } else {
                            ht = mt;
                        }
                    }
                    (0..n).map(|j| (1.0 - lt) * x_feas[j] + lt * x_sqp[j]).collect()
                };
                let zc = eval_min(&cand);
                if zc < z_best && max_qconstr_viol(qconstrs, &cand) <= opts.primal_tol {
                    z_best = zc;
                    centre.add(&cand);
                    x_feas = cand;
                }
                for pt in [&x_sqp, &x_feas] {
                    for qc in qconstrs {
                        if qc.eval(pt) - qc.ub > -1e-4
                            && let Some((c, r)) = outer_approx_cut(qc, pt, &lb, &ub)
                        {
                            master.add_constr(terms_to_expr(&c), ..=r);
                        }
                    }
                }
            }
        }
        false
    };

    let sol = build_qcp_solution(prob, x_feas, z_lb.min(z_best), total_iters, start);
    if converged { Ok(Outcome::Optimal(sol)) } else { Ok(Outcome::Stopped { limit: Limit::Iterations, best: Some(sol) }) }
}

/// The mean of the feasible points an outer approximation has found.
struct Centre {
    x: Vec<f64>,
    count: f64,
}

impl Centre {
    /// Take the feasible point `x` into the mean.
    fn add(&mut self, x: &[f64]) {
        self.count += 1.0;
        for (c, &v) in self.x.iter_mut().zip(x) {
            *c += (v - *c) / self.count;
        }
    }

    /// The last point within `tol` of feasible on the segment from the centre to `to`.
    fn boundary_towards(&self, qconstrs: &[QuadConstr], to: &[f64], tol: f64) -> Vec<f64> {
        let at = |t: f64| -> Vec<f64> { self.x.iter().zip(to).map(|(&c, &v)| (1.0 - t) * c + t * v).collect() };
        let (mut lo, mut hi) = (0.0f64, 1.0f64);
        // (the far end can be 1e6 away: enough halvings to place the point to 1e-9)
        for _ in 0..52 {
            let mid = 0.5 * (lo + hi);
            if max_qconstr_viol(qconstrs, &at(mid)) <= 0.25 * tol {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        at(lo)
    }
}

#[allow(clippy::too_many_arguments)]
fn sqp_polish_step(
    base_lin: &Problem,
    orig: &Problem,
    qconstrs: &[QuadConstr],
    x_cur: &[f64],
    lb: &[f64],
    ub: &[f64],
    opts: &Options,
    deadline: Option<Instant>,
    iters_acc: &mut u64,
    solve_sub: SubSolver<'_>,
) -> Option<Vec<f64>> {
    let n = orig.num_vars();
    let sgn = if orig.sense == Sense::Maximize { -1.0 } else { 1.0 };
    let mut sqp = base_lin.clone();
    sqp.sense = Sense::Minimize;
    sqp.obj_offset = 0.0;
    sqp.quad.clear();

    // Linearized objective + original Hessian + mild trust-region proximal regularization.
    let reg = 1e-4;
    for j in 0..n {
        sqp.cols[j].obj = sgn * orig.cols[j].obj - reg * x_cur[j];
        sqp.cols[j].lb = lb[j].max(x_cur[j] - 10.0);
        sqp.cols[j].ub = ub[j].min(x_cur[j] + 10.0);
        sqp.add_hessian_entry(Var(j), Var(j), reg);
    }
    for &(i, j, q) in &orig.quad {
        sqp.add_hessian_entry(Var(i), Var(j), sgn * q);
    }

    // Add linearized constraints and curvature of near-active `qconstrs`.
    for qc in qconstrs {
        let slack = qc.ub - qc.eval(x_cur);
        if let Some((c, r)) = outer_approx_cut(qc, x_cur, lb, ub) {
            sqp.add_constr(terms_to_expr(&c), ..=r);
        }
        if slack <= 0.1 {
            let weight = (0.1 / (slack.abs() + 1e-2)).clamp(0.05, 10.0);
            if qc.soc_rhs.is_none() {
                for &(i, j, q) in &qc.q {
                    let _ = sqp.try_add_hessian_entry(Var(i), Var(j), weight * q);
                    let qv = weight * q;
                    sqp.cols[i].obj -= qv * x_cur[j];
                    if i != j {
                        sqp.cols[j].obj -= qv * x_cur[i];
                    }
                }
            } else {
                // Diagonal curvature proxy for active SOCP cone.
                let mut sq = 0.0f64;
                for &(j, _, qjj) in &qc.q {
                    sq += 0.5 * qjj * x_cur[j] * x_cur[j];
                }
                let norm = sq.sqrt().max(1e-4);
                for &(j, _, qjj) in &qc.q {
                    let h = weight * (0.5 * qjj) / norm;
                    let _ = sqp.try_add_hessian_entry(Var(j), Var(j), h);
                    sqp.cols[j].obj -= h * x_cur[j];
                }
            }
        }
    }

    let rem = deadline.map(|dl| dl.saturating_duration_since(Instant::now()));
    let sub_opts = Options {
        time_limit: rem.map(|r| r.min(Duration::from_millis(500))),
        threads: 1,
        verbose: false,
        progress: None,
        ..opts.clone()
    };
    let Outcome::Optimal(sol) = solve_sub(&sqp, &sub_opts).ok()? else {
        return None;
    };
    *iters_acc += sol.stats().iterations;
    Some(sol.values().to_vec())
}

fn build_qcp_solution(prob: &Problem, x: Vec<f64>, z_lb_min: f64, iterations: u64, start: Instant) -> Solution {
    let tf = ObjTransform::of(prob);
    let objective = prob.eval_objective(&x);
    let activities = prob.eval_activities(&x);
    let cert_user = z_lb_min.is_finite().then(|| tf.clamp_bound_to_incumbent(tf.min_to_user(z_lb_min), objective));
    let best_bound = cert_user.unwrap_or(objective);
    let pool = vec![(objective, x.clone())];
    Solution {
        objective,
        activities,
        x,
        duals: None,
        reduced_costs: None,
        basis: None,
        certified: cert_user,
        stats: Stats { iterations, nodes: 0, solve_time: start.elapsed(), best_bound },
        pool,
    }
}

// ----- Discrete Branch-and-Bound (Indicators, SOS1/SOS2, MIQCP) ----------------

#[derive(Clone)]
struct BnbNode {
    lb: Vec<f64>,
    ub: Vec<f64>,
    active_inds: Vec<usize>,
    bound: f64,
}

impl PartialEq for BnbNode {
    fn eq(&self, other: &Self) -> bool {
        self.bound.to_bits() == other.bound.to_bits()
    }
}
impl Eq for BnbNode {}
impl PartialOrd for BnbNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for BnbNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap on `bound` (`BinaryHeap` pops greatest).
        other.bound.total_cmp(&self.bound)
    }
}

enum DiscreteBranch {
    Indicator(usize),
    Sos { sos_idx: usize, kind: SosKind, split: usize },
    Integer { col: usize, split: f64 },
}

fn solve_discrete_bnb(
    prob: &Problem,
    qconstrs: &[QuadConstr],
    opts: &Options,
    start: Instant,
    deadline: Option<Instant>,
    solve_sub: SubSolver<'_>,
) -> Result<Outcome, Error> {
    let n = prob.num_vars();
    let tf = ObjTransform::of(prob);
    let mut init_lb: Vec<f64> = prob.cols.iter().map(|c| c.lb).collect();
    let mut init_ub: Vec<f64> = prob.cols.iter().map(|c| c.ub).collect();
    for j in 0..n {
        if prob.cols[j].integer {
            if init_lb[j].is_finite() {
                init_lb[j] = (init_lb[j] - opts.int_tol).ceil();
            }
            if init_ub[j].is_finite() {
                init_ub[j] = (init_ub[j] + opts.int_tol).floor();
            }
        }
        if init_lb[j] > init_ub[j] {
            return Ok(Outcome::Infeasible);
        }
    }

    let mut heap = BinaryHeap::new();
    heap.push(BnbNode { lb: init_lb, ub: init_ub, active_inds: Vec::new(), bound: f64::NEG_INFINITY });

    let pool_cap = opts.pool_limit.max(1);
    let mut best_inc_min = opts.objective_cutoff.map_or(f64::INFINITY, |c| tf.user_to_min(c));
    let mut best_sol: Option<Vec<f64>> = None;
    let mut sol_pool: Vec<(f64, Vec<f64>)> = Vec::new();
    let mut pruned_bound = f64::INFINITY;
    let mut nodes = 0u64;
    let mut total_iters = 0u64;

    let make_best =
        |best_x: Option<Vec<f64>>, pool_in: &[(f64, Vec<f64>)], bound_min: f64, nodes: u64, iters: u64| -> Option<Solution> {
            let x = best_x?;
            let objective = prob.eval_objective(&x);
            let activities = prob.eval_activities(&x);
            let best_bound =
                if bound_min.is_finite() { tf.clamp_bound_to_incumbent(tf.min_to_user(bound_min), objective) } else { objective };
            let mut pool: Vec<(f64, Vec<f64>)> = pool_in.iter().map(|(_, xv)| (prob.eval_objective(xv), xv.clone())).collect();
            if pool.is_empty() {
                pool.push((objective, x.clone()));
            }
            Some(Solution {
                objective,
                activities,
                x,
                duals: None,
                reduced_costs: None,
                basis: None,
                certified: None,
                stats: Stats { iterations: iters, nodes, solve_time: start.elapsed(), best_bound },
                pool,
            })
        };

    let record_cand =
        |cand: Vec<f64>, best_inc_min: &mut f64, best_sol: &mut Option<Vec<f64>>, sol_pool: &mut Vec<(f64, Vec<f64>)>| {
            let z_cand = tf.user_to_min(prob.eval_objective(&cand));
            if z_cand < *best_inc_min {
                *best_inc_min = z_cand;
                *best_sol = Some(cand.clone());
            }
            let dup = sol_pool.iter().any(|(_, y)| cand.iter().zip(y).all(|(a, b)| (a - b).abs() <= 1e-5));
            if !dup {
                sol_pool.push((z_cand, cand));
                sol_pool.sort_by(|a, b| a.0.total_cmp(&b.0));
                sol_pool.truncate(pool_cap);
            }
        };

    let pool_prune_min = |best_inc_min: f64, sol_pool: &[(f64, Vec<f64>)]| -> f64 {
        if pool_cap <= 1 {
            best_inc_min
        } else if sol_pool.len() >= pool_cap {
            sol_pool[pool_cap - 1].0
        } else {
            f64::INFINITY
        }
    };

    while let Some(mut node) = heap.pop() {
        let cutoff = ObjTransform::prune_cutoff_min(pool_prune_min(best_inc_min, &sol_pool), opts.mip_gap, 1e-9);
        if node.bound >= cutoff {
            pruned_bound = pruned_bound.min(node.bound);
            continue;
        }
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            let b = node.bound.min(pruned_bound).min(best_inc_min);
            return Ok(Outcome::Stopped { limit: Limit::Time, best: make_best(best_sol, &sol_pool, b, nodes, total_iters) });
        }
        if opts.interrupt.as_ref().is_some_and(|i| i.is_triggered()) {
            let b = node.bound.min(pruned_bound).min(best_inc_min);
            return Ok(Outcome::Stopped {
                limit: Limit::Interrupted,
                best: make_best(best_sol, &sol_pool, b, nodes, total_iters),
            });
        }
        if opts.node_limit.is_some_and(|lim| nodes >= lim) {
            let b = node.bound.min(pruned_bound).min(best_inc_min);
            return Ok(Outcome::Stopped { limit: Limit::Nodes, best: make_best(best_sol, &sol_pool, b, nodes, total_iters) });
        }
        nodes += 1;

        // Auto-activate any indicator whose binary control variable is fixed at `active_val`.
        for (idx, ind) in prob.indicators.iter().enumerate() {
            if node.lb[ind.bin] == node.ub[ind.bin] {
                let is_one = node.lb[ind.bin] >= 0.5;
                if is_one == ind.active_val && !node.active_inds.contains(&idx) {
                    node.active_inds.push(idx);
                }
            }
        }

        let node_out = solve_node_relaxation(prob, qconstrs, &node, opts, start, deadline, solve_sub)?;
        let sol = match node_out {
            Outcome::Infeasible => continue,
            Outcome::Stopped { limit, .. } => {
                let b = node.bound.min(pruned_bound).min(best_inc_min);
                return Ok(Outcome::Stopped { limit, best: make_best(best_sol, &sol_pool, b, nodes, total_iters) });
            }
            Outcome::Unbounded => {
                if let Some(br) = pick_unbounded_branch(prob, &node) {
                    push_children(prob, &node, br, opts.int_tol, &mut heap);
                    continue;
                }
                if check_discrete_unbounded(prob, qconstrs, &node, opts, deadline, solve_sub)? {
                    return Ok(Outcome::Unbounded);
                }
                continue;
            }
            Outcome::Optimal(s) => s,
        };
        total_iters += sol.stats().iterations;
        let z_raw = tf.user_to_min(sol.objective());
        let z_node = sol.certified_bound().map_or(z_raw, |cb| tf.user_to_min(cb).min(z_raw)).max(node.bound);
        if z_node >= ObjTransform::prune_cutoff_min(pool_prune_min(best_inc_min, &sol_pool), opts.mip_gap, 1e-9) {
            pruned_bound = pruned_bound.min(z_node);
            continue;
        }

        let x = sol.values();
        match find_discrete_violation(prob, &node, x, opts) {
            None => {
                let cand = polish_discrete_candidate(prob, qconstrs, &node, x, opts, start, deadline, solve_sub)
                    .unwrap_or_else(|| round_discrete(prob, x));
                if is_full_feasible(prob, &cand, opts) {
                    record_cand(cand, &mut best_inc_min, &mut best_sol, &mut sol_pool);
                }
                if pool_cap > 1
                    && z_node < ObjTransform::prune_cutoff_min(pool_prune_min(best_inc_min, &sol_pool), opts.mip_gap, 1e-9)
                    && let Some(br) = pick_unbounded_branch(prob, &node)
                {
                    let mut parent = node;
                    parent.bound = z_node;
                    push_children(prob, &parent, br, opts.int_tol, &mut heap);
                }
            }
            Some(br) => {
                if nodes == 1
                    && best_sol.is_none()
                    && let Some(cand) = root_heuristic_candidate(prob, qconstrs, &node, x, opts, start, deadline, solve_sub)
                    && is_full_feasible(prob, &cand, opts)
                {
                    record_cand(cand, &mut best_inc_min, &mut best_sol, &mut sol_pool);
                }
                let mut parent = node;
                parent.bound = z_node;
                push_children(prob, &parent, br, opts.int_tol, &mut heap);
            }
        }
    }

    match best_sol {
        Some(x) => {
            let bound_min = pruned_bound.min(best_inc_min);
            Ok(Outcome::Optimal(make_best(Some(x), &sol_pool, bound_min, nodes, total_iters).unwrap()))
        }
        None => Ok(Outcome::Infeasible),
    }
}

fn solve_node_relaxation(
    prob: &Problem,
    qconstrs: &[QuadConstr],
    node: &BnbNode,
    opts: &Options,
    start: Instant,
    deadline: Option<Instant>,
    solve_sub: SubSolver<'_>,
) -> Result<Outcome, Error> {
    if !qconstrs.is_empty() {
        return solve_continuous_qcp(prob, qconstrs, &node.lb, &node.ub, &node.active_inds, opts, start, deadline, solve_sub);
    }

    let n = prob.num_vars();
    let mut rel = prob.clone();
    rel.indicators.clear();
    rel.sos.clear();
    rel.qconstrs.clear();
    for j in 0..n {
        rel.cols[j].integer = false;
        rel.cols[j].lb = node.lb[j];
        rel.cols[j].ub = node.ub[j];
    }
    for &idx in &node.active_inds {
        let ind = &prob.indicators[idx];
        rel.add_constr(terms_to_expr(&ind.terms), (ind.lb, ind.ub));
    }
    // Add tight big-M linear relaxations for unfixed indicators whose local bounds
    // make `M <= SAFE_BIG_M`.
    for (idx, ind) in prob.indicators.iter().enumerate() {
        if node.lb[ind.bin] == node.ub[ind.bin] || node.active_inds.contains(&idx) {
            continue;
        }
        let (terms, ilb, iub) = without_own_binary(ind);
        let Some((min_a, max_a, pad)) = implied_activity(&terms, &node.lb, &node.ub) else {
            continue;
        };
        // (as in `try_small_bigm_reformulation`: no row for a side the bounds imply)
        if iub.is_finite() && max_a - pad > iub {
            let m_u = (max_a - iub).max(0.0);
            if m_u <= SAFE_BIG_M {
                let mut e = terms_to_expr(&terms);
                if ind.active_val {
                    e.add_term(Var(ind.bin), m_u);
                    rel.add_constr(e, ..=iub + m_u);
                } else {
                    e.add_term(Var(ind.bin), -m_u);
                    rel.add_constr(e, ..=iub);
                }
            }
        }
        if ilb.is_finite() && min_a + pad < ilb {
            let m_l = (ilb - min_a).max(0.0);
            if m_l <= SAFE_BIG_M {
                let mut e = terms_to_expr(&terms);
                if ind.active_val {
                    e.add_term(Var(ind.bin), -m_l);
                    rel.add_constr(e, ilb - m_l..);
                } else {
                    e.add_term(Var(ind.bin), m_l);
                    rel.add_constr(e, ilb..);
                }
            }
        }
    }

    let rem = deadline.map(|dl| dl.saturating_duration_since(Instant::now()));
    let sub_opts = Options {
        time_limit: rem,
        relax_integrality: true,
        concurrent: false,
        threads: 1,
        verbose: false,
        progress: None,
        ..opts.clone()
    };
    solve_sub(&rel, &sub_opts)
}

fn indicator_violated(ind: &Indicator, x: &[f64], primal_tol: f64) -> bool {
    let a: f64 = ind.terms.iter().map(|&(j, c)| c * x[j]).sum();
    let tol = primal_tol * (1.0 + a.abs());
    (ind.lb.is_finite() && a < ind.lb - tol) || (ind.ub.is_finite() && a > ind.ub + tol)
}

fn find_discrete_violation(prob: &Problem, node: &BnbNode, x: &[f64], opts: &Options) -> Option<DiscreteBranch> {
    // 1. Violated or fractional indicator binary.
    for (idx, ind) in prob.indicators.iter().enumerate() {
        if node.lb[ind.bin] < node.ub[ind.bin] {
            let z = x[ind.bin];
            let frac = (z - z.round()).abs() > opts.int_tol;
            let active = if ind.active_val { z >= 0.5 } else { z <= 0.5 };
            if frac || (active && indicator_violated(ind, x, opts.primal_tol)) {
                return Some(DiscreteBranch::Indicator(idx));
            }
        }
    }

    // 2. Violated SOS1 / SOS2 set (Beale-Tomlin weighted split).
    for (sos_idx, s) in prob.sos.iter().enumerate() {
        if let Some(split) = find_sos_split(s, x, opts.primal_tol) {
            return Some(DiscreteBranch::Sos { sos_idx, kind: s.kind, split });
        }
    }

    // 3. Most-fractional integer column.
    let mut best_int: Option<(usize, f64, f64)> = None;
    for (j, col) in prob.cols.iter().enumerate() {
        if !col.integer || node.lb[j] >= node.ub[j] {
            continue;
        }
        let v = x[j];
        let f = v - v.floor();
        let dist = f.min(1.0 - f);
        if dist > opts.int_tol {
            let score = dist * (1.0 + col.obj.abs());
            if best_int.is_none_or(|(_, _, bs)| score > bs) {
                let mut sp = v.floor();
                if node.lb[j].is_finite() && sp < node.lb[j] {
                    sp = node.lb[j];
                }
                if node.ub[j].is_finite() && sp >= node.ub[j] {
                    sp = node.ub[j] - 1.0;
                }
                best_int = Some((j, sp, score));
            }
        }
    }
    best_int.map(|(col, split, _)| DiscreteBranch::Integer { col, split })
}

fn find_sos_split(s: &Sos, x: &[f64], tol: f64) -> Option<usize> {
    let nz: Vec<usize> = s.members.iter().enumerate().filter(|&(_, &(j, _))| x[j].abs() > tol).map(|(idx, _)| idx).collect();
    if nz.len() <= 1 {
        return None;
    }
    let first = nz[0];
    let last = *nz.last().unwrap();
    match s.kind {
        SosKind::Sos1 => {}
        SosKind::Sos2 => {
            if last <= first + 1 {
                return None;
            }
        }
    }
    let mut w_sum = 0.0f64;
    let mut v_sum = 0.0f64;
    for &idx in &nz {
        let (j, w) = s.members[idx];
        let v = x[j].abs();
        w_sum += v * w;
        v_sum += v;
    }
    let w_bar = w_sum / v_sum.max(1e-30);
    let raw = s.members.partition_point(|&(_, w)| w <= w_bar).saturating_sub(1);
    let split = match s.kind {
        SosKind::Sos1 => raw.clamp(first, last - 1),
        SosKind::Sos2 => raw.clamp(first + 1, last - 1),
    };
    Some(split)
}

fn push_children(prob: &Problem, parent: &BnbNode, br: DiscreteBranch, int_tol: f64, heap: &mut BinaryHeap<BnbNode>) {
    let fix_zero = |lb: &mut [f64], ub: &mut [f64], cols: &[usize]| -> bool {
        for &j in cols {
            if lb[j] > int_tol || ub[j] < -int_tol {
                return false;
            }
            lb[j] = 0.0;
            ub[j] = 0.0;
        }
        true
    };

    match br {
        DiscreteBranch::Indicator(idx) => {
            let ind = &prob.indicators[idx];
            let b = ind.bin;
            if parent.lb[b] <= 0.0 && parent.ub[b] >= 0.0 {
                let mut c0 = parent.clone();
                c0.lb[b] = 0.0;
                c0.ub[b] = 0.0;
                if !ind.active_val && !c0.active_inds.contains(&idx) {
                    c0.active_inds.push(idx);
                }
                heap.push(c0);
            }
            if parent.lb[b] <= 1.0 && parent.ub[b] >= 1.0 {
                let mut c1 = parent.clone();
                c1.lb[b] = 1.0;
                c1.ub[b] = 1.0;
                if ind.active_val && !c1.active_inds.contains(&idx) {
                    c1.active_inds.push(idx);
                }
                heap.push(c1);
            }
        }
        DiscreteBranch::Sos { sos_idx, kind, split } => {
            let members = &prob.sos[sos_idx].members;
            let right_zeros: Vec<usize> = members[split + 1..].iter().map(|&(j, _)| j).collect();
            let mut left = parent.clone();
            if fix_zero(&mut left.lb, &mut left.ub, &right_zeros) {
                heap.push(left);
            }
            let left_end = match kind {
                SosKind::Sos1 => split + 1,
                SosKind::Sos2 => split,
            };
            let left_zeros: Vec<usize> = members[..left_end].iter().map(|&(j, _)| j).collect();
            let mut right = parent.clone();
            if fix_zero(&mut right.lb, &mut right.ub, &left_zeros) {
                heap.push(right);
            }
        }
        DiscreteBranch::Integer { col, split } => {
            if split >= parent.lb[col] {
                let mut dn = parent.clone();
                dn.ub[col] = dn.ub[col].min(split);
                if dn.lb[col] <= dn.ub[col] {
                    heap.push(dn);
                }
            }
            if split + 1.0 <= parent.ub[col] {
                let mut up = parent.clone();
                up.lb[col] = up.lb[col].max(split + 1.0);
                if up.lb[col] <= up.ub[col] {
                    heap.push(up);
                }
            }
        }
    }
}

fn pick_unbounded_branch(prob: &Problem, node: &BnbNode) -> Option<DiscreteBranch> {
    for (idx, ind) in prob.indicators.iter().enumerate() {
        if node.lb[ind.bin] < node.ub[ind.bin] {
            return Some(DiscreteBranch::Indicator(idx));
        }
    }
    for (sos_idx, s) in prob.sos.iter().enumerate() {
        let free: Vec<usize> = s
            .members
            .iter()
            .enumerate()
            .filter(|&(_, &(j, _))| !(node.lb[j] == 0.0 && node.ub[j] == 0.0))
            .map(|(idx, _)| idx)
            .collect();
        let (Some(&first), Some(&last)) = (free.first(), free.last()) else { continue };
        // The set still leaves a choice open while its members that may be non-zero are
        // more than one (SOS1), or do not all lie in one adjacent pair (SOS2): two members
        // that may be non-zero with a member fixed at zero between them are such a case.
        let open = match s.kind {
            SosKind::Sos1 => last > first,
            SosKind::Sos2 => last > first + 1,
        };
        if open {
            let mid = (first + last) / 2;
            let sp = match s.kind {
                SosKind::Sos1 => mid.clamp(first, last - 1),
                SosKind::Sos2 => mid.clamp(first + 1, last - 1),
            };
            return Some(DiscreteBranch::Sos { sos_idx, kind: s.kind, split: sp });
        }
    }
    for (j, col) in prob.cols.iter().enumerate() {
        if col.integer && node.lb[j] < node.ub[j] {
            let mid = if node.lb[j].is_finite() && node.ub[j].is_finite() {
                ((node.lb[j] + node.ub[j]) * 0.5).floor()
            } else if node.lb[j].is_finite() {
                node.lb[j]
            } else if node.ub[j].is_finite() {
                node.ub[j] - 1.0
            } else {
                0.0
            };
            return Some(DiscreteBranch::Integer { col: j, split: mid });
        }
    }
    None
}

fn check_discrete_unbounded(
    prob: &Problem,
    qconstrs: &[QuadConstr],
    node: &BnbNode,
    opts: &Options,
    deadline: Option<Instant>,
    solve_sub: SubSolver<'_>,
) -> Result<bool, Error> {
    // At this point all indicators and SOS sets are resolved and all integers are fixed!
    // Check whether a feasible point exists on `node` with zero objective; if so, the
    // continuous unbounded relaxation on this fixed discrete slice proves unboundedness.
    let mut feas = prob.clone();
    feas.obj_offset = 0.0;
    feas.quad.clear();
    for c in &mut feas.cols {
        c.obj = 0.0;
    }
    let out = solve_node_relaxation(&feas, qconstrs, node, opts, Instant::now(), deadline, solve_sub)?;
    Ok(matches!(out, Outcome::Optimal(_)))
}

fn round_discrete(prob: &Problem, x: &[f64]) -> Vec<f64> {
    let mut out = x.to_vec();
    for (j, col) in prob.cols.iter().enumerate() {
        if col.integer {
            out[j] = out[j].round();
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn polish_discrete_candidate(
    prob: &Problem,
    qconstrs: &[QuadConstr],
    node: &BnbNode,
    x: &[f64],
    opts: &Options,
    start: Instant,
    deadline: Option<Instant>,
    solve_sub: SubSolver<'_>,
) -> Option<Vec<f64>> {
    let mut fixed = node.clone();
    for (j, col) in prob.cols.iter().enumerate() {
        if col.integer {
            let v = x[j].round();
            if v < fixed.lb[j] - opts.int_tol || v > fixed.ub[j] + opts.int_tol {
                return None;
            }
            let vc = v.clamp(fixed.lb[j], fixed.ub[j]);
            fixed.lb[j] = vc;
            fixed.ub[j] = vc;
        }
    }
    for (idx, ind) in prob.indicators.iter().enumerate() {
        let is_one = fixed.lb[ind.bin] >= 0.5;
        if is_one == ind.active_val && !fixed.active_inds.contains(&idx) {
            fixed.active_inds.push(idx);
        }
    }
    for s in &prob.sos {
        for &(j, _) in &s.members {
            if x[j].abs() <= opts.primal_tol && fixed.lb[j] <= 0.0 && fixed.ub[j] >= 0.0 {
                fixed.lb[j] = 0.0;
                fixed.ub[j] = 0.0;
            }
        }
    }
    let Outcome::Optimal(sol) = solve_node_relaxation(prob, qconstrs, &fixed, opts, start, deadline, solve_sub).ok()? else {
        return None;
    };
    Some(round_discrete(prob, sol.values()))
}

#[allow(clippy::too_many_arguments)]
fn root_heuristic_candidate(
    prob: &Problem,
    qconstrs: &[QuadConstr],
    node: &BnbNode,
    x: &[f64],
    opts: &Options,
    start: Instant,
    deadline: Option<Instant>,
    solve_sub: SubSolver<'_>,
) -> Option<Vec<f64>> {
    let mut fixed = node.clone();
    for (j, col) in prob.cols.iter().enumerate() {
        if col.integer {
            let v = x[j].round().clamp(fixed.lb[j], fixed.ub[j]);
            if v < fixed.lb[j] || v > fixed.ub[j] {
                return None;
            }
            fixed.lb[j] = v;
            fixed.ub[j] = v;
        }
    }
    for (idx, ind) in prob.indicators.iter().enumerate() {
        let is_one = fixed.lb[ind.bin] >= 0.5;
        if is_one == ind.active_val && !fixed.active_inds.contains(&idx) {
            fixed.active_inds.push(idx);
        }
    }
    for s in &prob.sos {
        let k = s.members.len();
        match s.kind {
            SosKind::Sos1 if k > 1 => {
                let best_r = (0..k).max_by(|&a, &b| x[s.members[a].0].abs().total_cmp(&x[s.members[b].0].abs()))?;
                for (r, &(j, _)) in s.members.iter().enumerate() {
                    if r != best_r && fixed.lb[j] <= 0.0 && fixed.ub[j] >= 0.0 {
                        fixed.lb[j] = 0.0;
                        fixed.ub[j] = 0.0;
                    }
                }
            }
            SosKind::Sos2 if k > 2 => {
                let best_p = (0..k - 1).max_by(|&a, &b| {
                    let sa = x[s.members[a].0].abs() + x[s.members[a + 1].0].abs();
                    let sb = x[s.members[b].0].abs() + x[s.members[b + 1].0].abs();
                    sa.total_cmp(&sb)
                })?;
                for (r, &(j, _)) in s.members.iter().enumerate() {
                    if r != best_p && r != best_p + 1 && fixed.lb[j] <= 0.0 && fixed.ub[j] >= 0.0 {
                        fixed.lb[j] = 0.0;
                        fixed.ub[j] = 0.0;
                    }
                }
            }
            _ => {}
        }
    }
    let Outcome::Optimal(sol) = solve_node_relaxation(prob, qconstrs, &fixed, opts, start, deadline, solve_sub).ok()? else {
        return None;
    };
    Some(round_discrete(prob, sol.values()))
}

fn is_full_feasible(prob: &Problem, x: &[f64], opts: &Options) -> bool {
    let dummy = Solution {
        objective: prob.eval_objective(x),
        activities: prob.eval_activities(x),
        x: x.to_vec(),
        duals: None,
        reduced_costs: None,
        basis: None,
        certified: None,
        stats: Stats::default(),
        pool: Vec::new(),
    };
    let v = Violations::of(prob, &dummy, false);
    let b_ok = v.bound <= 10.0 * opts.primal_tol || v.bound_rel <= 10.0 * opts.primal_tol;
    let c_ok = v.constr <= 10.0 * opts.primal_tol || v.constr_rel <= 10.0 * opts.primal_tol;
    let i_ok = v.integrality.is_none_or(|iv| iv <= opts.int_tol);
    b_ok && c_ok && i_ok
}

#[cfg(test)]
mod tests {
    use crate::{Model, Options, Outcome, Sense};

    #[test]
    fn continuous_qcp_and_socp_match_closed_form() {
        // 1) Free-variable circle QCP: min -x - 2*y  s.t.  x^2 + y^2 <= 5.
        //    Analytical KKT optimum: (x, y) = (1, 2), z* = -5.
        let mut m = Model::new(Sense::Minimize);
        let x = m.add_var(.., -1.0);
        let y = m.add_var(.., -2.0);
        m.add_quad_constr(&[(x, x, 1.0), (y, y, 1.0)], 0.0, 5.0);
        let sol = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
        assert!((sol.objective() - (-5.0)).abs() < 1e-5, "got {}", sol.objective());
        assert!((sol[x] - 1.0).abs() < 1e-3);
        assert!((sol[y] - 2.0).abs() < 1e-3);
        assert!(m.violations(&sol, false).max_primal() < 1e-6);
        assert!(sol.certified_bound().unwrap() <= sol.objective() + 1e-7);

        // 2) Second-order cone (SOCP): min t - 3*x - 4*y  s.t.  ||(x, y)||_2 <= t, t <= 2.
        //    For fixed t, min is t - 5*t = -4*t, minimized at t = 2 => (x, y) = (1.2, 1.6), z* = -8.
        let mut s = Model::new(Sense::Minimize);
        let sx = s.add_var(.., -3.0);
        let sy = s.add_var(.., -4.0);
        let st = s.add_var(..=2.0, 1.0);
        s.add_soc_constr(&[(sx, 1.0), (sy, 1.0)], st);
        let s_sol = s.solve(&Options::default()).unwrap().into_optimal().unwrap();
        assert!((s_sol.objective() - (-8.0)).abs() < 1e-5, "got {}", s_sol.objective());
        assert!(s.violations(&s_sol, false).max_primal() < 1e-6);
    }

    #[test]
    fn bigm_free_unbounded_indicator_and_sos2_piecewise() {
        // 1) Indicator on FREE continuous variable (`x in (-inf, +inf)`, no big-M exists!):
        //    min x + 10*z  s.t.  x >= -100 (only if z = 1), z = 0 -> x >= 3.
        //    Wait: z = 0 => x >= 3 => cost 3 + 0 = 3;
        //          z = 1 => x >= -20 => cost -20 + 10 = -10.
        //    Make `x` completely free on `z = 0` (`z = 0 => x >= 3`) and `z = 1 => x >= -20`!
        let mut ind_m = Model::new(Sense::Minimize);
        let x = ind_m.add_var(.., 1.0); // completely unbounded!
        let z = ind_m.add_bin_var(10.0);
        ind_m.add_indicator(z, false, x, 3.0..);
        ind_m.add_indicator(z, true, x, -20.0..);
        let sol = ind_m.solve(&Options::default()).unwrap().into_optimal().unwrap();
        assert!((sol.objective() - (-10.0)).abs() < 1e-6, "got {}", sol.objective());
        assert!((sol[z] - 1.0).abs() < 1e-6);
        assert!((sol[x] - (-20.0)).abs() < 1e-6);
        assert!(ind_m.violations(&sol, false).max_primal() < 1e-6);

        // 2) SOS2 non-convex piecewise-linear maximization:
        //    Breakpoints X = [0, 1, 2, 3], Y = [0, 4, 1, 5], constraint x <= 2.5:
        //    Concave hull LP relaxation would combine lam_1=0.25 (x=1, y=4) and lam_3=0.75 (x=2.5, y=4.75)!
        //    True SOS2 segments on x <= 2.5:
        //      - segment [0, 1]: max y = 4 at x = 1;
        //      - segment [1, 2]: max y = 4 at x = 1;
        //      - segment [2, 3] at x = 2.5 (lam_2 = 0.5, lam_3 = 0.5): y = 0.5*1 + 0.5*5 = 3 < 4!
        //    So true SOS2 maximum is y* = 4 at x = 1 (lam_1 = 1), strictly below LP hull 4.75!
        let mut sos_m = Model::new(Sense::Maximize);
        let l0 = sos_m.add_var(0.0..=1.0, 0.0);
        let l1 = sos_m.add_var(0.0..=1.0, 4.0);
        let l2 = sos_m.add_var(0.0..=1.0, 1.0);
        let l3 = sos_m.add_var(0.0..=1.0, 5.0);
        sos_m.add_constr(l0 + l1 + l2 + l3, 1.0);
        sos_m.add_constr(1.0 * l1 + 2.0 * l2 + 3.0 * l3, ..=2.5);
        sos_m.add_sos2(&[(l0, 0.0), (l1, 1.0), (l2, 2.0), (l3, 3.0)]);
        let s2 = sos_m.solve(&Options::default()).unwrap().into_optimal().unwrap();
        assert!((s2.objective() - 4.0).abs() < 1e-6, "got {}", s2.objective());
        assert!(sos_m.violations(&s2, false).max_primal() < 1e-6);

        // 3) MIQCP: min -x - y  s.t.  x^2 + y^2 <= 10, x, y integer => (3, 1) or (1, 3), z* = -4.
        //    (Continuous optimum is (sqrt(5), sqrt(5)) => -2*sqrt(5) = -4.4721.)
        let mut miqcp = Model::new(Sense::Minimize);
        let ix = miqcp.add_int_var(0.0..=5.0, -1.0);
        let vy = miqcp.add_int_var(0.0..=5.0, -1.0);
        miqcp.add_quad_constr(&[(ix, ix, 1.0), (vy, vy, 1.0)], 0.0, 10.0);
        let msol = miqcp.solve(&Options::default()).unwrap().into_optimal().unwrap();
        assert!((msol.objective() - (-4.0)).abs() < 1e-5, "got {}", msol.objective());
        assert!(miqcp.violations(&msol, false).max_primal() < 1e-6);

        // 4) Non-convex quadratic constraint must be rejected cleanly.
        let mut noncvx = Model::new(Sense::Minimize);
        let u = noncvx.add_var(-5.0..=5.0, 1.0);
        noncvx.add_quad_constr(&[(u, u, -1.0)], 0.0, -1.0);
        assert!(matches!(noncvx.solve(&Options::default()), Err(crate::Error::Unsupported(_))));

        // 5) Infeasible QCP: x^2 + y^2 <= 1 and x + y >= 2 => Infeasible.
        let mut inf_qcp = Model::new(Sense::Minimize);
        let a = inf_qcp.add_var(.., 1.0);
        let b = inf_qcp.add_var(.., 1.0);
        inf_qcp.add_constr(a + b, 2.0..);
        inf_qcp.add_quad_constr(&[(a, a, 1.0), (b, b, 1.0)], 0.0, 1.0);
        assert!(matches!(inf_qcp.solve(&Options::default()).unwrap(), Outcome::Infeasible));
    }
}
