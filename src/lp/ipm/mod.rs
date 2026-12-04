//! Interior point (barrier) method with crossover.
//!
//! The scaled internal LP (`[I -A] x = 0`, `lb <= x <= ub`) is converted to
//!
//! ```text
//!     minimize c^T x   subject to   A x = b,   l <= x <= u
//! ```
//!
//! where fixed columns are substituted out, free and empty rows are dropped,
//! and every remaining inequality row `i` gets a slack column `-e_i` with
//! the row's bounds. That problem is solved with Mehrotra's
//! predictor–corrector method (Mehrotra, "On the implementation of a
//! primal-dual interior point method", SIAM J. Optim. 2, 1992) plus
//! Gondzio's multiple centrality correctors (Gondzio, "Multiple centrality
//! corrections in a primal-dual method for linear programming", Comput.
//! Optim. Appl. 6, 1996), using the bounded-variable formulation of Lustig,
//! Marsten & Shanno ("Computational experience with a primal-dual interior
//! point method for linear programming", Linear Algebra Appl. 152, 1991)
//! with primal–dual regularization (Altman & Gondzio, "Regularized
//! symmetric indefinite systems in interior point methods for linear and
//! quadratic optimization", Optim. Methods Softw. 11, 1999). The normal
//! equations are solved with a supernodal Cholesky factorization on an
//! approximate minimum degree ordering.
//!
//! The interior solution is then converted to an optimal basis by crossover
//! (Megiddo, "On finding primal- and dual-optimal bases", ORSA J. Comput. 3,
//! 1991; Bixby & Saltzman, "Recovering an optimal LP basis from an interior
//! point solution", Oper. Res. Lett. 15, 1994) and finished with the dual
//! simplex engine, so the result carries a valid basis.

#![allow(clippy::needless_range_loop)]

pub(crate) mod amd;
pub(crate) mod chol;
#[allow(clippy::module_inception)] // the IPM iteration itself; mod.rs is the driver
mod ipm;
mod normal;

use crate::time::Instant;

use super::certify::verify_lpdata_farkas;
use super::crossover;
use super::data::LpData;
use super::engine::{Engine, Stop as EStop};
use super::lu::LuFactor;
use super::params::{LpParams, LpResult, LpStatus, nonbasic_status};
use crate::solution::{BasisStatus, Error};

const NONE: usize = usize::MAX;

/// The LP in interior-point form `min c^T x, A x = b, l <= x <= u`.
pub(crate) struct Problem {
    pub m: usize,
    pub n: usize,
    // column-wise
    pub cp: Vec<usize>,
    pub ri: Vec<usize>,
    pub cv: Vec<f64>,
    // row-wise
    pub rp: Vec<usize>,
    pub ci: Vec<usize>,
    pub rv: Vec<f64>,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub l: Vec<f64>,
    pub u: Vec<f64>,
    /// Interior-point variable of each internal column (`NONE` if fixed).
    col_var: Vec<usize>,
    /// Interior-point row of each internal row (`NONE` if dropped).
    row_of: Vec<usize>,
    /// When `true`, `Problem` is the dual LP (`A^T y + z = c`), so `m` is the
    /// number of unfixed primal columns and `row_y[i]` maps primal row `i` to
    /// its 1 or 2 dual-variable columns in `res.x` (while `x[j] = -res.y[col_var[j]]`).
    dualized: bool,
    row_y: Vec<(usize, usize)>,
}

fn build_row_major(m: usize, n: usize, cp: &[usize], ri: &[usize], cv: &[f64]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut rp = vec![0usize; m + 1];
    for &r in ri {
        rp[r + 1] += 1;
    }
    for i in 0..m {
        rp[i + 1] += rp[i];
    }
    let mut pos = rp.clone();
    let mut ci = vec![0; ri.len()];
    let mut rv = vec![0.0; ri.len()];
    for j in 0..n {
        for q in cp[j]..cp[j + 1] {
            let r = ri[q];
            ci[pos[r]] = j;
            rv[pos[r]] = cv[q];
            pos[r] += 1;
        }
    }
    (rp, ci, rv)
}

impl Problem {
    /// Build from the internal LP; `None` if some bounds are inconsistent.
    fn new(data: &LpData, lb: &[f64], ub: &[f64]) -> Option<Problem> {
        let (m0, n0) = (data.m, data.n);
        if (0..m0 + n0).any(|k| {
            let (l, u) = (lb[k], ub[k]);
            !(l <= u)
                || l == f64::INFINITY
                || u == f64::NEG_INFINITY
                || (l < u && l.is_finite() && u.is_finite() && {
                    let mid = l + 0.5 * (u - l);
                    !(mid > l && mid < u)
                })
        }) {
            return None;
        }
        let mut contrib = vec![0.0; m0];
        let mut cnt = vec![0usize; m0];
        let mut col_var = vec![NONE; n0];
        let mut nv = 0;
        for j in 0..n0 {
            let (l, u) = (lb[m0 + j], ub[m0 + j]);
            if l == u {
                for p in data.col_start[j]..data.col_start[j + 1] {
                    contrib[data.row_idx[p]] += data.vals[p] * l;
                }
            } else {
                col_var[j] = nv;
                nv += 1;
                for p in data.col_start[j]..data.col_start[j + 1] {
                    if data.vals[p] != 0.0 {
                        cnt[data.row_idx[p]] += 1;
                    }
                }
            }
        }
        let mut row_of = vec![NONE; m0];
        let mut m = 0;
        for i in 0..m0 {
            let free = lb[i] == f64::NEG_INFINITY && ub[i] == f64::INFINITY;
            if cnt[i] > 0 && !free {
                row_of[i] = m;
                m += 1;
            }
        }
        let n_struct = nv;
        let mut b = vec![0.0; m];
        let mut l = Vec::new();
        let mut u = Vec::new();
        let mut c = Vec::new();
        for j in 0..n0 {
            if col_var[j] != NONE {
                l.push(lb[m0 + j]);
                u.push(ub[m0 + j]);
                c.push(data.c[m0 + j]);
            }
        }
        // columns
        let mut cp = vec![0usize];
        let mut ri = Vec::new();
        let mut cv = Vec::new();
        for j in 0..n0 {
            if col_var[j] == NONE {
                continue;
            }
            for p in data.col_start[j]..data.col_start[j + 1] {
                let r = row_of[data.row_idx[p]];
                if r != NONE && data.vals[p] != 0.0 {
                    ri.push(r);
                    cv.push(data.vals[p]);
                }
            }
            cp.push(ri.len());
        }
        let mut nslack = 0;
        for i in 0..m0 {
            let r = row_of[i];
            if r == NONE {
                continue;
            }
            if lb[i] == ub[i] {
                b[r] = lb[i] - contrib[i];
            } else {
                b[r] = -contrib[i];
                ri.push(r);
                cv.push(-1.0);
                cp.push(ri.len());
                l.push(lb[i]);
                u.push(ub[i]);
                c.push(0.0);
                nslack += 1;
            }
        }
        let n = n_struct + nslack;
        let (rp, ci, rv) = build_row_major(m, n, &cp, &ri, &cv);
        Some(Problem { m, n, cp, ri, cv, rp, ci, rv, b, c, l, u, col_var, row_of, dualized: false, row_y: Vec::new() })
    }

    /// Build the dual LP (`min -rl^T y^+ - ru^T y^- - cl^T zl - cu^T zu` s.t.
    /// `A^T y + zl + zu = c`) so the normal equations have dimension `n_unfixed`
    /// instead of `m_alive`. Used automatically on tall LPs (`m_alive > 1.5 * n_unfixed`).
    fn new_dual(data: &LpData, lb: &[f64], ub: &[f64], force: bool) -> Option<Problem> {
        let (m0, n0) = (data.m, data.n);
        if (0..m0 + n0).any(|k| {
            let (l, u) = (lb[k], ub[k]);
            !(l <= u)
                || l == f64::INFINITY
                || u == f64::NEG_INFINITY
                || (l < u && l.is_finite() && u.is_finite() && {
                    let mid = l + 0.5 * (u - l);
                    !(mid > l && mid < u)
                })
        }) {
            return None;
        }
        let mut contrib = vec![0.0; m0];
        let mut cnt = vec![0usize; m0];
        let mut col_var = vec![NONE; n0];
        let mut m = 0usize; // number of dual rows = unfixed primal columns
        for j in 0..n0 {
            let (l, u) = (lb[m0 + j], ub[m0 + j]);
            if l == u {
                for p in data.col_start[j]..data.col_start[j + 1] {
                    contrib[data.row_idx[p]] += data.vals[p] * l;
                }
            } else {
                col_var[j] = m;
                m += 1;
                for p in data.col_start[j]..data.col_start[j + 1] {
                    if data.vals[p] != 0.0 {
                        cnt[data.row_idx[p]] += 1;
                    }
                }
            }
        }
        let m_alive = (0..m0).filter(|&i| cnt[i] > 0 && !(lb[i] == f64::NEG_INFINITY && ub[i] == f64::INFINITY)).count();
        if m == 0 || m_alive == 0 || (!force && (m_alive < 200 || 2 * m_alive <= 3 * m)) {
            return None;
        }
        let mut b = vec![0.0; m];
        for j in 0..n0 {
            if col_var[j] != NONE {
                b[col_var[j]] = data.c[m0 + j];
            }
        }
        let mut cp = vec![0usize];
        let mut ri = Vec::new();
        let mut cv = Vec::new();
        let mut c = Vec::new();
        let mut l = Vec::new();
        let mut u = Vec::new();
        let mut row_y = vec![(NONE, NONE); m0];

        let mut push_y_col = |entries: &[(usize, f64)], lo: f64, hi: f64, cost: f64| -> usize {
            let col_id = c.len();
            for &(r, a) in entries {
                ri.push(r);
                cv.push(a);
            }
            cp.push(ri.len());
            l.push(lo);
            u.push(hi);
            c.push(cost);
            col_id
        };

        let mut entries: Vec<(usize, f64)> = Vec::new();
        for i in 0..m0 {
            let free = lb[i] == f64::NEG_INFINITY && ub[i] == f64::INFINITY;
            if cnt[i] == 0 || free {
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
            let rl = lb[i] - contrib[i];
            let ru = ub[i] - contrib[i];
            if rl == ru {
                let id = push_y_col(&entries, f64::NEG_INFINITY, f64::INFINITY, -rl);
                row_y[i] = (id, NONE);
            } else if rl.is_finite() && !ru.is_finite() {
                let id = push_y_col(&entries, 0.0, f64::INFINITY, -rl);
                row_y[i] = (id, NONE);
            } else if !rl.is_finite() && ru.is_finite() {
                let id = push_y_col(&entries, f64::NEG_INFINITY, 0.0, -ru);
                row_y[i] = (id, NONE);
            } else {
                let id_pos = push_y_col(&entries, 0.0, f64::INFINITY, -rl);
                let id_neg = push_y_col(&entries, f64::NEG_INFINITY, 0.0, -ru);
                row_y[i] = (id_pos, id_neg);
            }
        }
        // Singleton dual-slack columns `zl >= 0` and `zu <= 0` for primal column bounds.
        for j in 0..n0 {
            let r = col_var[j];
            if r == NONE {
                continue;
            }
            let (cl, cu) = (lb[m0 + j], ub[m0 + j]);
            if cl.is_finite() {
                ri.push(r);
                cv.push(1.0);
                cp.push(ri.len());
                l.push(0.0);
                u.push(f64::INFINITY);
                c.push(-cl);
            }
            if cu.is_finite() {
                ri.push(r);
                cv.push(1.0);
                cp.push(ri.len());
                l.push(f64::NEG_INFINITY);
                u.push(0.0);
                c.push(-cu);
            }
        }
        let n = c.len();
        let (rp, ci, rv) = build_row_major(m, n, &cp, &ri, &cv);
        Some(Problem { m, n, cp, ri, cv, rp, ci, rv, b, c, l, u, col_var, row_of: Vec::new(), dualized: true, row_y })
    }
}

/// Solve an LP with the barrier method followed by crossover.
pub(crate) fn solve(data: &LpData, params: &LpParams, col_bounds: Option<(&[f64], &[f64])>) -> Result<LpResult, Error> {
    let start = Instant::now();
    let (m0, n0) = (data.m, data.n);
    let mut lb = data.lb.clone();
    let mut ub = data.ub.clone();
    if let Some((l, u)) = col_bounds {
        lb[m0..].copy_from_slice(l);
        ub[m0..].copy_from_slice(u);
    }
    let verbose = std::env::var_os("FEASIBLE_IPM_DEBUG").is_some();
    let prob = Problem::new_dual(data, &lb, &ub, false).or_else(|| Problem::new(data, &lb, &ub));
    if verbose
        && let Some(p) = &prob
        && p.dualized
    {
        eprintln!("ipm: dualized tall LP ({m0} x {n0} -> dual {} x {})", p.m, p.n);
    }
    let run = match &prob {
        Some(p) if p.m > 0 && p.n > 0 && (0..p.n).any(|j| p.l[j].is_finite() || p.u[j].is_finite()) => {
            Some(ipm::run(p, params, verbose))
        }
        _ => None,
    };
    let Some(res) = run else {
        return simplex_finish(data, params, col_bounds, None, 0);
    };
    let p = prob.as_ref().unwrap();
    if verbose {
        eprintln!("ipm: {:?} after {} iterations, {:.3}s", res.status, res.iterations, start.elapsed().as_secs_f64());
    }
    if res.status == ipm::Status::Abandoned {
        // Step aside on fill-prohibitive normal equations; standalone Barrier
        // callers fall back to matrix-free PDLP in `lp::solve_lp`.
        return Err(crate::Error::Numerical("barrier abandoned: normal-equations factor too large".into()));
    }
    if matches!(res.status, ipm::Status::TimeLimit | ipm::Status::IterationLimit) {
        let status = if res.status == ipm::Status::TimeLimit { LpStatus::TimeLimit } else { LpStatus::IterationLimit };
        return Ok(LpResult {
            status,
            obj: f64::NAN,
            x: vec![0.0; m0 + n0],
            d: vec![0.0; m0 + n0],
            stat: (0..m0 + n0)
                .map(|k| if k < m0 { BasisStatus::Basic } else { nonbasic_status(lb[k], ub[k], BasisStatus::AtLower) })
                .collect(),
            iterations: res.iterations as u64,
        });
    }
    let mut rem_params = params.clone();
    rem_params.iteration_limit = params.iteration_limit.saturating_sub(res.iterations as u64);
    if matches!(res.status, ipm::Status::Infeasible | ipm::Status::Unbounded) {
        // Attempt outward-rounded Farkas primal-infeasibility certification on `LpData`
        // directly from the barrier ray before falling back to simplex.
        let mut y_cand = vec![0.0; m0];
        if !p.dualized && res.status == ipm::Status::Infeasible {
            for i in 0..m0 {
                if p.row_of[i] != NONE {
                    y_cand[i] = res.y[p.row_of[i]];
                }
            }
        } else if p.dualized && res.status == ipm::Status::Unbounded {
            for i in 0..m0 {
                let (c1, c2) = p.row_y[i];
                if c1 != NONE {
                    y_cand[i] += res.x[c1];
                }
                if c2 != NONE {
                    y_cand[i] += res.x[c2];
                }
            }
        }
        if verify_lpdata_farkas(data, &lb, &ub, &y_cand) {
            return Ok(LpResult {
                status: LpStatus::Infeasible,
                obj: f64::NAN,
                x: vec![0.0; m0 + n0],
                d: vec![0.0; m0 + n0],
                stat: (0..m0 + n0)
                    .map(|k| if k < m0 { BasisStatus::Basic } else { nonbasic_status(lb[k], ub[k], BasisStatus::AtLower) })
                    .collect(),
                iterations: res.iterations as u64,
            });
        }
        return simplex_finish(data, &rem_params, col_bounds, None, res.iterations as u64);
    }
    if res.status == ipm::Status::Failed {
        let r = simplex_finish(data, &rem_params, col_bounds, None, res.iterations as u64);
        if verbose && let Ok(r) = &r {
            eprintln!("simplex fallback: {:?}", r.status);
        }
        return r;
    }
    // map to the internal space
    let mut x = vec![0.0; m0 + n0];
    let mut y = vec![0.0; m0];
    if p.dualized {
        for j in 0..n0 {
            x[m0 + j] = match p.col_var[j] {
                NONE => lb[m0 + j],
                r => -res.y[r],
            };
        }
        for i in 0..m0 {
            let (c1, c2) = p.row_y[i];
            let mut yi = 0.0;
            if c1 != NONE {
                yi += res.x[c1];
            }
            if c2 != NONE {
                yi += res.x[c2];
            }
            y[i] = yi;
        }
    } else {
        for j in 0..n0 {
            x[m0 + j] = match p.col_var[j] {
                NONE => lb[m0 + j],
                v => res.x[v],
            };
        }
        for i in 0..m0 {
            if p.row_of[i] != NONE {
                y[i] = res.y[p.row_of[i]];
            }
        }
    }
    for j in 0..n0 {
        let v = x[m0 + j];
        if v != 0.0 {
            for q in data.col_start[j]..data.col_start[j + 1] {
                x[data.row_idx[q]] += data.vals[q] * v;
            }
        }
    }
    let mut d = vec![0.0; m0 + n0];
    d[..m0].copy_from_slice(&y);
    for j in 0..n0 {
        let mut s = data.c[m0 + j];
        for q in data.col_start[j]..data.col_start[j + 1] {
            s -= data.vals[q] * y[data.row_idx[q]];
        }
        d[m0 + j] = s;
    }
    let t1 = Instant::now();
    let basis = crossover::crossover(data, &lb, &ub, &x, &d, params, verbose);
    if verbose {
        eprintln!("crossover: {:.3}s", t1.elapsed().as_secs_f64());
    }
    let r = simplex_finish(data, &rem_params, col_bounds, Some(&basis), res.iterations as u64);
    if verbose && let Ok(r) = &r {
        eprintln!("simplex clean-up: {:?}, {} iterations total, {:.3}s", r.status, r.iterations, start.elapsed().as_secs_f64());
    }
    r
}

/// Run the dual simplex engine, optionally from a starting basis.
pub(super) fn simplex_finish(
    data: &LpData,
    params: &LpParams,
    col_bounds: Option<(&[f64], &[f64])>,
    basis: Option<&[crate::solution::BasisStatus]>,
    extra_iterations: u64,
) -> Result<LpResult, Error> {
    let mut e = Engine::new(data, params, LuFactor::new(), col_bounds, basis);
    // From a crossover basis, cost perturbation (enabled by an infinite
    // cutoff) does more harm than good: the basis is nearly optimal.
    e.enable_force_polish();
    let cutoff = if basis.is_some() { f64::MAX } else { f64::INFINITY };
    let status = match e.run(cutoff) {
        Ok(LpStatus::Cutoff) => LpStatus::Optimal,
        Ok(s) => s,
        Err(EStop::IterationLimit) => LpStatus::IterationLimit,
        Err(EStop::TimeLimit) => LpStatus::TimeLimit,
        Err(EStop::Numerical) => {
            return Err(Error::Numerical("no acceptable pivot in the dual simplex".into()));
        }
    };
    if std::env::var_os("FEASIBLE_DEBUG").is_some() {
        eprintln!("engine: {status:?} iterations={} {:?}", e.iterations(), e.diag);
        eprintln!("final: {}", e.quality());
    }
    let mut r = e.into_result(status);
    r.iterations += extra_iterations;
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Model, Sense};

    #[test]
    fn dualized_ipm_matches_primal_across_row_and_bound_types() {
        for sense in [Sense::Minimize, Sense::Maximize] {
            let mut m = Model::new(sense);
            let x0 = m.add_var(0.0..=5.0, 2.0); // boxed
            let x1 = m.add_var(1.0.., -3.0); // lower-bounded
            let x2 = m.add_var(..=4.0, 1.5); // upper-bounded
            let x3 = m.add_var(.., 0.5); // free
            let x4 = m.add_var(2.0..=2.0, 4.0); // fixed
            m.add_constr(x0 + x1 + x2 + x3 + x4, 5.0..=12.0); // ranged
            m.add_constr(2.0 * x0 - x1 + x3, ..=6.0); // <=
            m.add_constr(x0 + 2.0 * x2 - x3, 1.0..); // >=
            m.add_constr(x0 + x1 - x2 + x4, 4.0); // =
            m.add_constr(x1 + x2, ..=8.0); // <=
            m.add_constr(x0 - x2 + x3, -2.0..=7.0); // ranged

            let data = LpData::from_model_scaled(&m.prob);
            let params = LpParams::default();
            let p_prim = Problem::new(&data, &data.lb, &data.ub).unwrap();
            let p_dual = Problem::new_dual(&data, &data.lb, &data.ub, true).unwrap();
            assert!(p_dual.dualized);

            let r_prim = ipm::run(&p_prim, &params, false);
            let r_dual = ipm::run(&p_dual, &params, false);
            assert_eq!(r_prim.status, ipm::Status::Optimal);
            assert_eq!(r_dual.status, ipm::Status::Optimal);

            // Recover unscaled primal solutions and check objectives agree.
            let mut xp = vec![0.0; data.n];
            let mut xd = vec![0.0; data.n];
            for j in 0..data.n {
                xp[j] = match p_prim.col_var[j] {
                    NONE => data.lb[data.m + j],
                    v => r_prim.x[v],
                } * data.col_scale[j];
                xd[j] = match p_dual.col_var[j] {
                    NONE => data.lb[data.m + j],
                    r => -r_dual.y[r],
                } * data.col_scale[j];
            }
            let z_prim = m.prob.eval_objective(&xp);
            let z_dual = m.prob.eval_objective(&xd);
            assert!((z_prim - z_dual).abs() <= 1e-6 * (1.0 + z_prim.abs()), "sense {sense:?}: primal {z_prim} vs dual {z_dual}");
        }
    }

    #[test]
    fn parallel_dense_columns_match_single_threaded() {
        use crate::{LinExpr, Var};
        // Build an LP with m > 200 rows and 8 dense linking columns (> 0.05 * m
        // nonzeros each) so Normal::factor exercises the parallel dense-column
        // triangular-solve path and verify threads=4 matches threads=1.
        let mut m = Model::new(Sense::Minimize);
        let n_rows = 240;
        let x: Vec<Var> = (0..n_rows).map(|i| m.add_var(0.0..=10.0, 1.0 + (i % 7) as f64)).collect();
        let d: Vec<Var> = (0..8).map(|k| m.add_var(0.0..=20.0, 0.5 + k as f64)).collect();
        for i in 0..n_rows {
            let mut e = LinExpr::from(x[i]);
            for (k, &dk) in d.iter().enumerate() {
                if (i + k) % 3 == 0 {
                    e.add_term(dk, 1.0 + 0.1 * k as f64);
                }
            }
            m.add_constr(e, 2.0 + (i % 5) as f64..);
        }
        let data = LpData::from_model_scaled(&m.prob);
        let prob = Problem::new(&data, &data.lb, &data.ub).unwrap();
        let p1 = LpParams { threads: 1, ..LpParams::default() };
        let p4 = LpParams { threads: 4, ..LpParams::default() };
        let r1 = ipm::run(&prob, &p1, false);
        let r4 = ipm::run(&prob, &p4, false);
        assert_eq!(r1.status, ipm::Status::Optimal);
        assert_eq!(r4.status, ipm::Status::Optimal);
        let max_diff = r1.x.iter().zip(&r4.x).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_diff <= 1e-7, "parallel dense-column IPM diverged from single-threaded: max_diff={max_diff}");
    }
}
