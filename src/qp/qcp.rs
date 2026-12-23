//! Convex quadratically constrained programming (QCP / SOCP / MIQCP),
//! big-M-free indicator constraints, and SOS1 / SOS2 special ordered sets.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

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
        let q_scaled: Vec<(usize, usize, f64)> = prob.hessian_entries().map(|(i, j, q)| (i, j, sgn * q)).collect();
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

/// A factor `F` with `F'F = Q` for the PSD matrix `Q` given by its upper triangle, as
/// sparse rows: the diagonal directly, any other by pivoted Cholesky over the variables
/// `Q` touches.
fn psd_factor(q: &[(usize, usize, f64)]) -> Vec<Vec<(usize, f64)>> {
    if q.iter().all(|&(i, j, _)| i == j) {
        return q.iter().filter(|e| e.2 > 0.0).map(|&(i, _, v)| vec![(i, v.sqrt())]).collect();
    }
    let mut vars: Vec<usize> = q.iter().flat_map(|&(i, j, _)| [i, j]).collect();
    vars.sort_unstable();
    vars.dedup();
    let k = vars.len();
    let pos = |v: usize| vars.binary_search(&v).unwrap();
    let mut s = vec![0.0; k * k];
    for &(i, j, v) in q {
        let (a, b) = (pos(i), pos(j));
        s[a * k + b] += v;
        if a != b {
            s[b * k + a] += v;
        }
    }
    let mut diag: Vec<f64> = (0..k).map(|a| s[a * k + a]).collect();
    let top = diag.iter().fold(0.0f64, |m, &d| m.max(d));
    let mut used = vec![false; k];
    let mut cols: Vec<Vec<f64>> = Vec::new();
    for _ in 0..k {
        let Some(p) = (0..k).filter(|&a| !used[a]).max_by(|&a, &b| diag[a].total_cmp(&diag[b])) else {
            break;
        };
        if diag[p] <= 1e-12 * top {
            break;
        }
        used[p] = true;
        let piv = diag[p].sqrt();
        let mut l = vec![0.0; k];
        l[p] = piv;
        for a in (0..k).filter(|&a| !used[a]) {
            let prev: f64 = cols.iter().map(|c| c[a] * c[p]).sum();
            l[a] = (s[a * k + p] - prev) / piv;
            diag[a] -= l[a] * l[a];
        }
        cols.push(l);
    }
    cols.into_iter().map(|c| c.iter().enumerate().filter(|e| *e.1 != 0.0).map(|(a, &v)| (vars[a], v)).collect()).collect()
}

/// Write `a` as `F'c + a⊥` with `a⊥` orthogonal to the rows of `F` (least squares).
fn split_linear(f: &[Vec<(usize, f64)>], a: &[(usize, f64)]) -> (Vec<f64>, Vec<(usize, f64)>) {
    let r = f.len();
    let lin: std::collections::HashMap<usize, f64> = a.iter().copied().collect();
    // F F' c = F a
    let fa: Vec<f64> = f.iter().map(|row| row.iter().map(|&(j, v)| v * lin.get(&j).copied().unwrap_or(0.0)).sum()).collect();
    let diagonal = f.iter().all(|row| row.len() == 1) && {
        let mut js: Vec<usize> = f.iter().map(|row| row[0].0).collect();
        js.sort_unstable();
        js.windows(2).all(|w| w[0] != w[1])
    };
    let c: Vec<f64> = if diagonal {
        f.iter().zip(&fa).map(|(row, &v)| v / (row[0].1 * row[0].1)).collect()
    } else {
        let mut g = vec![0.0; r * r];
        let cols: Vec<std::collections::HashMap<usize, f64>> = f.iter().map(|row| row.iter().copied().collect()).collect();
        for i in 0..r {
            for k in i..r {
                let v: f64 = f[i].iter().map(|&(j, x)| x * cols[k].get(&j).copied().unwrap_or(0.0)).sum();
                g[i * r + k] = v;
                g[k * r + i] = v;
            }
        }
        // Cholesky of the r × r Gram matrix, positive definite as F has full row rank
        for j in 0..r {
            let d = g[j * r + j] - (0..j).map(|k| g[j * r + k] * g[j * r + k]).sum::<f64>();
            let d = d.max(f64::MIN_POSITIVE).sqrt();
            g[j * r + j] = d;
            for i in j + 1..r {
                g[i * r + j] = (g[i * r + j] - (0..j).map(|k| g[i * r + k] * g[j * r + k]).sum::<f64>()) / d;
            }
        }
        let mut y = fa.clone();
        for i in 0..r {
            y[i] = (y[i] - (0..i).map(|k| g[i * r + k] * y[k]).sum::<f64>()) / g[i * r + i];
        }
        for i in (0..r).rev() {
            y[i] = (y[i] - (i + 1..r).map(|k| g[k * r + i] * y[k]).sum::<f64>()) / g[i * r + i];
        }
        y
    };
    let mut perp = lin;
    for (row, &ci) in f.iter().zip(&c) {
        for &(j, v) in row {
            *perp.entry(j).or_insert(0.0) -= ci * v;
        }
    }
    let scale = a.iter().fold(0.0f64, |m, e| m.max(e.1.abs()));
    let mut perp: Vec<(usize, f64)> = perp.into_iter().filter(|e| e.1.abs() > 1e-12 * scale).collect();
    perp.sort_unstable_by_key(|e| e.0);
    (c, perp)
}

/// Solve the continuous relaxation, quadratic constraints included, with the conic
/// interior-point method: each quadratic constraint becomes a second-order cone.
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
    _solve_sub: SubSolver<'_>,
) -> Result<Outcome, Error> {
    use super::conic::{self, Cone, ConicData, ConicStatus};
    let n = prob.num_vars();
    let mut lb = init_lb.to_vec();
    let ub = init_ub.to_vec();
    for qc in qconstrs {
        if let Some((t, _)) = qc.soc_rhs {
            lb[t] = lb[t].max(0.0);
        }
    }
    if (0..n).any(|j| lb[j] > ub[j]) {
        return Ok(Outcome::Infeasible);
    }

    // Rows `a'x + s = b`: equalities (s = 0), then inequalities (s ≥ 0), then one block per cone.
    type Row = (Vec<(usize, f64)>, f64);
    let (mut zero, mut nonneg): (Vec<Row>, Vec<Row>) = (Vec::new(), Vec::new());
    // which model row each conic row comes from, and whether it is the row's lower side
    let (mut zero_of, mut nonneg_of): (Vec<Option<usize>>, Vec<Option<(usize, bool)>>) = (Vec::new(), Vec::new());
    let mut range = |a: Vec<(usize, f64)>, l: f64, u: f64, row: Option<usize>| {
        if l == u {
            zero.push((a, l));
            zero_of.push(row);
            return;
        }
        if u.is_finite() {
            nonneg.push((a.clone(), u));
            nonneg_of.push(row.map(|i| (i, false)));
        }
        if l.is_finite() {
            nonneg.push((a.into_iter().map(|(j, v)| (j, -v)).collect(), -l));
            nonneg_of.push(row.map(|i| (i, true)));
        }
    };
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); prob.num_constrs()];
    for (j, c) in prob.cols.iter().enumerate() {
        for &(i, v) in &c.coefs {
            if v != 0.0 {
                rows[i].push((j, v));
            }
        }
    }
    for (i, (r, a)) in prob.rows.iter().zip(rows).enumerate() {
        range(a, r.lb, r.ub, Some(i));
    }
    for &idx in active_inds {
        let ind = &prob.indicators[idx];
        range(ind.terms.clone(), ind.lb, ind.ub, None);
    }
    for j in 0..n {
        range(vec![(j, 1.0)], lb[j], ub[j], None);
    }
    // for each cone block: how a multiplier of the cone turns into one of the constraint
    let mut cone_scale: Vec<ConeScale> = Vec::new();
    let mut socs: Vec<Vec<Row>> = Vec::new();
    for qc in qconstrs {
        if let Some((t, beta)) = qc.soc_rhs {
            // ‖(√(q_jj/2) x_j)‖ ≤ β x_t
            let mut block = vec![(vec![(t, -beta)], 0.0)];
            block.extend(qc.q.iter().map(|&(j, _, v)| (vec![(j, -(0.5 * v).sqrt())], 0.0)));
            socs.push(block);
            cone_scale.push(ConeScale::Cone);
        } else {
            // With Q = F'F and a = F'c + a⊥ the constraint is ½‖Fx + c‖² + a⊥'x ≤ u₀ with
            // u₀ = ub + ½‖c‖². Without a⊥ it is a ball, ‖Fx + c‖ ≤ √(2u₀); with one, the
            // rotated cone ‖(Fx + c, w − ½)‖ ≤ w + ½ for w = u₀ − a⊥'x. Completing the square
            // keeps the data at the scale of the ball: expanded, |x − a|² ≤ 4 over 20,000
            // variables has a right-hand side near −30,000.
            let f = psd_factor(&qc.q);
            let (c, perp) = split_linear(&f, &qc.lin);
            let u0 = qc.ub + 0.5 * c.iter().map(|v| v * v).sum::<f64>();
            let rows = f.into_iter().zip(&c).map(|(row, &ci)| (row, -ci));
            if perp.is_empty() {
                // Completing the square cancels: a ball that is one point, like (x - 3)^2 <= 0,
                // can get a u0 just below 0.
                if u0 < -1e-9 * (1.0 + u0 - qc.ub) {
                    return Ok(Outcome::Infeasible);
                }
                let u0 = u0.max(0.0);
                let mut block = vec![(Vec::new(), (2.0 * u0).sqrt())];
                block.extend(rows);
                socs.push(block);
                cone_scale.push(ConeScale::Ball((2.0 * u0).sqrt()));
            } else {
                cone_scale.push(ConeScale::Rotated(perp.clone(), u0 + 0.5));
                let mut block = vec![(perp.clone(), u0 + 0.5)];
                block.extend(rows);
                block.push((perp, u0 - 0.5));
                socs.push(block);
            }
        }
    }
    let block_len: Vec<usize> = socs.iter().map(Vec::len).collect();
    let sgn = if prob.sense == Sense::Maximize { -1.0 } else { 1.0 };
    let mut data = ConicData {
        n,
        p: prob.hessian_entries().map(|(i, j, v)| (i, j, sgn * v)).collect(),
        q: prob.cols.iter().map(|c| sgn * c.obj).collect(),
        a: Vec::new(),
        b: Vec::new(),
        cones: Vec::new(),
    };
    let push = |data: &mut ConicData, rows: &[Row]| {
        for (a, b) in rows {
            let i = data.b.len();
            data.a.extend(a.iter().map(|&(j, v)| (i, j, v)));
            data.b.push(*b);
        }
    };
    push(&mut data, &zero);
    data.cones.push(Cone::Zero(zero.len()));
    push(&mut data, &nonneg);
    data.cones.push(Cone::Nonneg(nonneg.len()));
    for block in &socs {
        push(&mut data, block);
        data.cones.push(Cone::Soc(block.len()));
    }
    data.cones.retain(|c| !matches!(c, Cone::Zero(0) | Cone::Nonneg(0)));

    let limits = conic::Limits {
        time: deadline.map(|d| d.saturating_duration_since(Instant::now())),
        iterations: opts.iteration_limit,
        interrupt: opts.interrupt.as_ref(),
    };
    let res = conic::solve(&data, &limits, opts.verbose);
    match res.status {
        ConicStatus::Optimal => {
            let x: Vec<f64> = res.x.iter().enumerate().map(|(j, &v)| v.clamp(lb[j], ub[j])).collect();
            // the dual bound, in the units of the objective as minimized
            let z_min = ObjTransform::of(prob).user_to_min(prob.eval_objective(&x));
            let bound = z_min - (res.pobj - res.dobj).max(0.0);
            let mut sol = build_qcp_solution(prob, x, bound, res.iterations, start);
            sol.certified = proven_bound(prob, qconstrs, &sol.x, &res.z, &zero_of, &nonneg_of, &cone_scale, &block_len, &lb, &ub);
            Ok(Outcome::Optimal(sol))
        }
        ConicStatus::PrimalInfeasible => Ok(Outcome::Infeasible),
        ConicStatus::DualInfeasible => Ok(Outcome::Unbounded),
        ConicStatus::Stopped(limit) => Ok(Outcome::Stopped { limit, best: None }),
        ConicStatus::Numerical => {
            Err(Error::Numerical(format!("conic interior-point method stalled after {} iterations", res.iterations)))
        }
    }
}

/// How the first multiplier of a cone block becomes the multiplier of its constraint.
enum ConeScale {
    /// `||alpha x|| <= beta x_t`, kept as it is.
    Cone,
    /// `0.5 ||Fx + c||^2 <= u0` as the ball `||Fx + c|| <= r`: divide by `r`.
    Ball(f64),
    /// With `w = u0 - p'x`, the rotated cone `||(Fx + c, w - 1/2)|| <= w + 1/2`:
    /// divide by `w + 1/2` at the point.
    Rotated(Vec<(usize, f64)>, f64),
}

/// A proven bound on the objective of the continuous model (see
/// [`certify::safe_convex_dual_bound_min`](crate::lp::certify::safe_convex_dual_bound_min)), from
/// the conic multipliers `z`; `None` when they give none.
#[allow(clippy::too_many_arguments)]
fn proven_bound(
    prob: &Problem,
    qconstrs: &[QuadConstr],
    x: &[f64],
    z: &[f64],
    zero_of: &[Option<usize>],
    nonneg_of: &[Option<(usize, bool)>],
    cone_scale: &[ConeScale],
    block_len: &[usize],
    lb: &[f64],
    ub: &[f64],
) -> Option<f64> {
    let sgn = if prob.sense == Sense::Maximize { -1.0 } else { 1.0 };
    let mut duals = vec![0.0; prob.num_constrs()];
    // stationarity of the conic program is P x + q + A'z = 0: a row a'x <= u adds +z a,
    // a row -a'x <= -l adds -z a, an equality a'x = b adds z a
    for (k, row) in zero_of.iter().enumerate() {
        if let (Some(i), Some(&zk)) = (row, z.get(k)) {
            duals[*i] -= zk;
        }
    }
    let base = zero_of.len();
    for (k, row) in nonneg_of.iter().enumerate() {
        if let (Some((i, lower)), Some(&zk)) = (row, z.get(base + k)) {
            duals[*i] += if *lower { zk } else { -zk };
        }
    }
    for d in &mut duals {
        *d *= sgn;
    }
    // the cone blocks follow the rows, one per constraint, in order
    let mut at = base + nonneg_of.len();
    let mut lambdas = vec![0.0; prob.qconstrs.len()];
    let mut cone_dirs = vec![Vec::new(); prob.qconstrs.len()];
    for (k, (qc, scale)) in qconstrs.iter().zip(cone_scale).enumerate() {
        let len = block_len[k];
        let mu = z.get(at).copied().unwrap_or(0.0).max(0.0);
        if matches!(scale, ConeScale::Cone) && mu > 0.0 {
            // the block is (beta t, -alpha x): its multiplier (mu, -mu u) gives u
            if let Some(rest) = z.get(at + 1..at + len) {
                cone_dirs[k] = rest.iter().map(|v| -v / mu).collect();
            }
        }
        at += len;
        let lam = match scale {
            ConeScale::Cone => mu,
            ConeScale::Ball(r) => mu / r,
            ConeScale::Rotated(p, u0h) => mu / (u0h - p.iter().map(|&(j, a)| a * x[j]).sum::<f64>()),
        };
        // the original constraint, which a cone may only approximate: a multiplier of 0
        // for one that is not convex as written
        let same_form = prob.qconstrs[k].soc_rhs.is_some() == qc.soc_rhs.is_some();
        lambdas[k] = if same_form && lam.is_finite() && lam > 0.0 { lam } else { 0.0 };
    }
    let b = crate::lp::certify::safe_convex_dual_bound_min(prob, x, &duals, &lambdas, &cone_dirs, lb, ub);
    b.is_finite().then_some(sgn * b)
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
        // a proven bound replaces this where one exists; the interior-point gap is not one
        certified: None,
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
        let z_node = tf.user_to_min(sol.stats.best_bound).min(z_raw).max(node.bound);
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
    feas.clear_quadratic();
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
        // proven, and tight: the bound is the optimum up to the solver's accuracy
        let cb = sol.certified_bound().expect("a proven bound");
        assert!(cb <= -5.0 && cb > -5.0 - 1e-6, "bound {cb}");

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
        let cb = s_sol.certified_bound().expect("a proven bound");
        assert!(cb <= -8.0 && cb > -8.0 - 1e-6, "bound {cb}");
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

    /// On random convex QCP and SOCP models the proven bound never exceeds the
    /// objective found (the optimum up to the solver's accuracy), and it exists for
    /// most of them.
    #[test]
    fn proven_qcp_bounds_hold_on_random_models() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut solved, mut proven, mut worst_gap) = (0, 0, 0.0f64);
        for case in 0..200 {
            let mut m = Model::new(if rand() < 0.5 { Sense::Minimize } else { Sense::Maximize });
            let s = if m.sense() == Sense::Minimize { 1.0 } else { -1.0 };
            let n = 2 + (rand() * 5.0) as usize;
            let vars: Vec<_> = (0..n)
                .map(|_| {
                    let b =
                        if rand() < 0.3 { (f64::NEG_INFINITY, f64::INFINITY) } else { (-1.0 - 3.0 * rand(), 1.0 + 3.0 * rand()) };
                    m.add_var(b, (rand() * 4.0 - 2.0).round())
                })
                .collect();
            if rand() < 0.5 {
                for &v in &vars {
                    m.add_quad_term(v, v, s * (rand() * 2.0).round());
                }
            }
            // a ball keeps every model bounded
            let ball: Vec<_> = vars.iter().map(|&v| (v, v, 1.0 + rand())).collect();
            m.add_quad_constr(&ball, crate::LinExpr::new(), 10.0 + 10.0 * rand());
            if rand() < 0.5 {
                let mut lin = crate::LinExpr::new();
                lin.add_term(vars[0], rand() * 2.0 - 1.0);
                let q = [(vars[1], vars[1], 1.0), (vars[0], vars[1], 0.5 * rand()), (vars[0], vars[0], 1.0)];
                m.add_quad_constr(&q, lin, 2.0 + 3.0 * rand());
            }
            if rand() < 0.5 && n >= 3 {
                let t = m.add_var(..=3.0 + rand(), (rand() * 2.0 - 1.0).round());
                m.add_soc_constr(&[(vars[0], 1.0), (vars[2], 0.5 + rand())], t);
            }
            if rand() < 0.5 {
                let mut e = crate::LinExpr::new();
                for &v in &vars {
                    e.add_term(v, (rand() * 4.0 - 2.0).round());
                }
                m.add_constr(e, ..=1.0 + rand());
            }
            let Ok(Outcome::Optimal(sol)) = m.solve(&Options::default()) else { continue };
            solved += 1;
            if let Some(cb) = sol.certified_bound() {
                proven += 1;
                // minimization sense: the bound is below the optimum
                let gap = s * (sol.objective() - cb);
                assert!(
                    gap >= -1e-7 * (1.0 + sol.objective().abs()),
                    "case {case}: bound {cb} beyond objective {}",
                    sol.objective()
                );
                worst_gap = worst_gap.max(gap / (1.0 + sol.objective().abs()));
            }
        }
        eprintln!("solved {solved}, proven bound for {proven}, worst relative gap {worst_gap:.1e}");
        assert!(solved >= 150 && proven * 10 >= solved * 9, "solved {solved}, proven {proven}");
    }
}
