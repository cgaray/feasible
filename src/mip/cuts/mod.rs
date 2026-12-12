//! Gomory mixed-integer cuts from optimal simplex tableau rows.
//!
//! For a basic integer variable with fractional value, its tableau row is
//! written in terms of non-negative distances `s_k` of the non-basic
//! variables from their bounds, the mixed-integer rounding (GMI) inequality
//! `sum_k gamma_k s_k >= 1` is derived, and the result is expressed in the
//! original (unscaled) model variables, with row variables substituted out.

use crate::lp::{Engine, LpData, LpParams, LuFactor};
use crate::solution::BasisStatus as St;

mod clique;
mod cover;
mod flow;
mod mir;
mod tableau;
#[cfg(test)]
pub(crate) mod tests;

pub(crate) use clique::CliqueTable;
#[cfg(test)]
pub(crate) use cover::{flow_cover_cuts, knapsack_cover_cuts, mixed_cover_cuts};
use cover::{flow_cover_cuts_rows, knapsack_cover_cuts_rows, mixed_cover_cuts_rows};
pub(crate) use flow::{FlowNetwork, MultiNetwork, cutset_mir_cuts, dicut_cuts};
#[cfg(any(test, feature = "exact"))]
pub(crate) use mir::mir_cuts;
#[cfg(test)]
pub(crate) use mir::zerohalf_cuts;
use mir::{mir_cuts_rows, zerohalf_cuts_rows};
#[cfg(feature = "exact")]
pub(crate) use tableau::gmi_splits_from_engine;
pub(crate) use tableau::{gmi_from_engine, gomory_cuts, tmir_from_engine};

/// A cut `sum_j coefs[j] * x_j >= rhs` over model columns.
#[derive(Debug, Clone)]
pub(crate) struct Cut {
    pub coefs: Vec<(usize, f64)>,
    pub rhs: f64,
    /// Violation by the current LP solution, relative to the coefficient norm.
    pub efficacy: f64,
    /// For split cuts (MIR): the disjunction `pi x <= k | pi x >= k + 1`
    /// (integer `pi` on integer columns, integer `k`) the cut follows from;
    /// certificates prove the cut from it.
    #[cfg_attr(not(feature = "exact"), allow(dead_code))]
    pub split: Option<(Vec<(usize, f64)>, f64)>,
}

/// Row-wise copy of the first `nrows` model rows.
pub(crate) fn row_lists(model: &crate::problem::Problem, nrows: usize) -> Vec<Vec<(usize, f64)>> {
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nrows];
    for (j, col) in model.cols.iter().enumerate() {
        for &(i, a) in &col.coefs {
            if i < nrows {
                rows[i].push((j, a));
            }
        }
    }
    rows
}

/// Variable bound `x <= d + e * y` (upper) or `x >= d + e * y` (lower) of a
/// continuous column `x` on an integer column `y`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VBound {
    pub y: usize,
    pub d: f64,
    pub e: f64,
}

/// Variable lower and upper bounds of continuous columns from two-term rows
/// (one continuous and one bounded integer column); of several, the one
/// tightest at `x` is kept.
pub(super) fn variable_bounds(
    model: &crate::problem::Problem,
    rows: &[Vec<(usize, f64)>],
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    is_int: &[bool],
) -> (Vec<Option<VBound>>, Vec<Option<VBound>>) {
    let n = x.len();
    let mut vlb: Vec<Option<VBound>> = vec![None; n];
    let mut vub: Vec<Option<VBound>> = vec![None; n];
    for (i, r) in rows.iter().enumerate() {
        if r.len() != 2 {
            continue;
        }
        let ((j0, a0), (j1, a1)) = (r[0], r[1]);
        let (xj, a, y, c) = match (is_int[j0], is_int[j1]) {
            (false, true) => (j0, a0, j1, a1),
            (true, false) => (j1, a1, j0, a0),
            _ => continue,
        };
        if !(lb[y].is_finite() && ub[y].is_finite()) || a.abs() < 1e-9 || (c / a).abs() > 1e7 {
            continue;
        }
        for (rhs, upper_row) in [(model.rows[i].ub, true), (model.rows[i].lb, false)] {
            if !rhs.is_finite() {
                continue;
            }
            // a x + c y <= rhs (upper row) or >= rhs; dividing by a flips
            // the direction when a < 0
            let vb = VBound { y, d: rhs / a, e: -c / a };
            let val = vb.d + vb.e * x[y];
            if (a > 0.0) == upper_row {
                if vub[xj].is_none_or(|o| val < o.d + o.e * x[o.y]) {
                    vub[xj] = Some(vb);
                }
            } else if vlb[xj].is_none_or(|o| val > o.d + o.e * x[o.y]) {
                vlb[xj] = Some(vb);
            }
        }
    }
    (vlb, vub)
}

/// Distance of a continuous column from its closest (simple or variable) bound.
pub(super) fn bound_distance(j: usize, x: &[f64], lb: &[f64], ub: &[f64], vlb: &[Option<VBound>], vub: &[Option<VBound>]) -> f64 {
    let mut d = (x[j] - lb[j]).min(ub[j] - x[j]);
    if let Some(v) = vlb[j] {
        d = d.min(x[j] - v.d - v.e * x[v.y]);
    }
    if let Some(v) = vub[j] {
        d = d.min(v.d + v.e * x[v.y] - x[j]);
    }
    d
}

/// Structures built once at the root and reused by every separation round.
pub(crate) struct SepData {
    pub cliques: CliqueTable,
    pub(super) deadline: Option<crate::time::Instant>,
    /// Deduplicated binary literal conflicts `(p, q)` discovered by probing,
    /// where `2j` is `x_j = 1` and `2j + 1` is `x_j = 0`.
    pub probing_conflicts: Vec<(usize, usize)>,
    /// Cached row-wise view of the original `m0` model rows so `separate_global`
    /// avoids transposing and heap-allocating `m0` row Vecs on every call.
    base_rows: Vec<Vec<(usize, f64)>>,
    /// Cached column-wise `(row, coef)` view of `base_rows` for c-MIR aggregation.
    base_col_rows: Vec<Vec<(usize, f64)>>,
    implications: Vec<crate::presolve::mip::Implication>,
    flow: Option<FlowNetwork>,
    multi: Option<MultiNetwork>,
    round: usize,
}

impl SepData {
    pub fn new(model: &crate::problem::Problem, lb: &[f64], ub: &[f64], solve_deadline: Option<crate::time::Instant>) -> SepData {
        let base_rows = row_lists(model, model.rows.len());
        let mut base_col_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); model.cols.len()];
        for (i, r) in base_rows.iter().enumerate() {
            for &(j, a) in r {
                base_col_rows[j].push((i, a));
            }
        }
        let flow = FlowNetwork::from_model(model, lb, ub);
        let multi = MultiNetwork::from_model(model, lb);
        // Probing within a work budget, capped to at most 5s and 10% of any
        // remaining solve time limit so tight time limits are never overrun.
        let now = crate::time::Instant::now();
        let cap = std::time::Duration::from_secs(5);
        let budget = solve_deadline.map_or(cap, |d| d.saturating_duration_since(now).mul_f64(0.10).min(cap));
        let deadline = now + budget;
        let (conflicts, implications) = crate::presolve::mip::probing_info(model, deadline);
        let mut probing_conflicts: Vec<(usize, usize)> =
            conflicts.iter().filter(|&&(p, q)| p / 2 != q / 2).map(|&(p, q)| (p.min(q), p.max(q))).collect();
        probing_conflicts.sort_unstable();
        probing_conflicts.dedup();
        let cliques = CliqueTable::with_conflicts(model, lb, ub, conflicts);
        SepData {
            deadline: solve_deadline,
            cliques,
            probing_conflicts,
            base_rows,
            base_col_rows,
            implications,
            flow,
            multi,
            round: 0,
        }
    }
}

/// Implied bound cuts: probing found that `z = v` implies `x <= b` (or
/// `x >= b`) for binary `z`; with the global bounds `[L, U]` of `x`,
///
/// - `z = 0 => x <= b`:  `x <= b + (U - b) z`
/// - `z = 1 => x <= b`:  `x <= U - (U - b) z`
/// - `z = 0 => x >= b`:  `x >= b - (b - L) z`
/// - `z = 1 => x >= b`:  `x >= L + (b - L) z`
///
/// (exact at both values of `z`). These link continuous columns to the
/// binaries that switch them on, as in fixed-charge and facility models.
fn implied_bound_cuts(
    imps: &[crate::presolve::mip::Implication],
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let mut cuts = Vec::new();
    for im in imps {
        let (z, k, b) = (im.bin, im.col, im.bound);
        // the cut in ">=" form: a_x x + a_z z >= rhs
        let (ax, az, rhs) = match (im.upper, im.val) {
            (true, false) if ub[k].is_finite() && b < ub[k] => (-1.0, ub[k] - b, -b),
            (true, true) if ub[k].is_finite() && b < ub[k] => (-1.0, -(ub[k] - b), -ub[k]),
            (false, false) if lb[k].is_finite() && b > lb[k] => (1.0, b - lb[k], b),
            (false, true) if lb[k].is_finite() && b > lb[k] => (1.0, -(b - lb[k]), lb[k]),
            _ => continue,
        };
        let viol = rhs - (ax * x[k] + az * x[z]);
        let norm = (ax * ax + az * az).sqrt();
        if viol > 1e-6 * (1.0 + rhs.abs()) && viol / norm > 1e-4 {
            cuts.push(Cut {
                coefs: vec![(k.min(z), if k < z { ax } else { az }), (k.max(z), if k < z { az } else { ax })],
                rhs,
                efficacy: viol / norm,
                split: None,
            });
        }
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}

/// Implied bound cuts of a model with the binary each one splits on (for
/// certificates: each is valid on both sides of `z <= 0 | z >= 1`).
#[cfg(feature = "exact")]
pub(crate) fn implied_bound_cuts_with_split(
    model: &crate::problem::Problem,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    max_cuts: usize,
) -> Vec<(Cut, usize)> {
    let deadline = crate::time::Instant::now() + std::time::Duration::from_secs(5);
    let (_, imps) = crate::presolve::mip::probing_info(model, deadline);
    let mut out = Vec::new();
    for im in &imps {
        for c in implied_bound_cuts(std::slice::from_ref(im), x, lb, ub, 1) {
            out.push((c, im.bin));
        }
    }
    out.sort_by(|a, b| b.0.efficacy.total_cmp(&a.0.efficacy));
    out.truncate(max_cuts);
    out
}

/// Whether a cut family is enabled: all are, unless the environment variable
/// `FEASIBLE_CUTS` lists the enabled ones (`gmi,tmir,mir,cover,mixedcover,flowcover,clique,oddhole,implbd,zerohalf,dicut,cutset`;
/// for experiments).
pub(super) fn family_enabled(name: &str) -> bool {
    static SET: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    SET.get_or_init(|| std::env::var("FEASIBLE_CUTS").ok()).as_deref().is_none_or(|s| s.split(',').any(|f| f == name))
}

/// One round of separation of all cut families at an LP optimum. `data`,
/// `lb`, `ub` are internal (scaled), `work` the model with the current cuts
/// (of which the first `m0` rows are original), `lbm`/`ubm` the bounds in
/// model space.
#[allow(clippy::too_many_arguments)]
pub(crate) fn separate(
    data: &LpData,
    params: &LpParams,
    lb: &[f64],
    ub: &[f64],
    basis: &[St],
    is_int: &[bool],
    x: &[f64],
    work: &crate::problem::Problem,
    m0: usize,
    lbm: &[f64],
    ubm: &[f64],
    sep: &mut SepData,
) -> Vec<Cut> {
    let round = sep.round;
    sep.round += 1;
    let mut new = Vec::new();
    if family_enabled("gmi") {
        new.extend(gomory_cuts(data, params, lb, ub, basis, is_int, x, 100));
    }
    new.extend(separate_global(sep, round, is_int, x, work, m0, lbm, ubm));
    new
}

/// One round of separation reusing an already-factored simplex `Engine`
/// (avoids a second LU factorization for GMI/tableau cuts in `root_cuts`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn separate_with_engine(
    eng: &mut Engine<'_, LuFactor>,
    data: &LpData,
    lb: &[f64],
    ub: &[f64],
    is_int: &[bool],
    x: &[f64],
    work: &crate::problem::Problem,
    m0: usize,
    lbm: &[f64],
    ubm: &[f64],
    sep: &mut SepData,
) -> Vec<Cut> {
    let round = sep.round;
    sep.round += 1;
    let mut new = Vec::new();
    if family_enabled("gmi") {
        let m = data.m;
        let mut all_lb = data.lb.clone();
        let mut all_ub = data.ub.clone();
        all_lb[m..].copy_from_slice(lb);
        all_ub[m..].copy_from_slice(ub);
        new.extend(gmi_from_engine(eng, data, &all_lb, &all_ub, is_int, x, 100));
        if family_enabled("tmir") && std::env::var("FEASIBLE_TABLEAU_MIR").is_ok_and(|v| v != "0") {
            new.extend(tmir_from_engine(eng, data, &all_lb, &all_ub, is_int, x, 100));
        }
    }
    new.extend(separate_global(sep, round, is_int, x, work, m0, lbm, ubm));
    new
}

/// The families that depend only on the rows and on `lbm`/`ubm` (not on a
/// simplex tableau): with global bounds their cuts are globally valid, so
/// they can be separated at tree nodes and shared between subtrees.
#[allow(clippy::too_many_arguments)]
pub(crate) fn separate_global(
    sep: &SepData,
    round: usize,
    is_int: &[bool],
    x: &[f64],
    work: &crate::problem::Problem,
    m0: usize,
    lbm: &[f64],
    ubm: &[f64],
) -> Vec<Cut> {
    let mut new = Vec::new();
    let cap = 100;
    let prof = std::env::var_os("FEASIBLE_SEP_PROF").is_some();
    let mut run = |name: &str, f: &mut dyn FnMut() -> Vec<Cut>| {
        if family_enabled(name) && sep.deadline.is_none_or(|d| crate::time::Instant::now() < d) {
            let t = crate::time::Instant::now();
            let c = f();
            if prof {
                eprintln!("sep {name}: {} cuts {:.2?}", c.len(), t.elapsed());
            }
            new.extend(c);
        }
    };
    let use_cached = work.rows.len() == sep.base_rows.len();
    let owned_rows;
    let all_rows: &[Vec<(usize, f64)>] = if use_cached {
        &sep.base_rows
    } else {
        owned_rows = row_lists(work, work.rows.len());
        &owned_rows
    };
    let cached_col_rows = if use_cached { Some(sep.base_col_rows.as_slice()) } else { None };
    let orig_rows: &[Vec<(usize, f64)>] = if sep.base_rows.len() == m0 { &sep.base_rows } else { &all_rows[..m0] };
    run("mir", &mut || mir_cuts_rows(work, all_rows, cached_col_rows, is_int, x, lbm, ubm, cap));
    run("cover", &mut || knapsack_cover_cuts_rows(work, orig_rows, x, lbm, ubm, cap));
    run("mixedcover", &mut || mixed_cover_cuts_rows(work, orig_rows, x, lbm, ubm, cap));
    run("flowcover", &mut || flow_cover_cuts_rows(work, orig_rows, &sep.implications, x, lbm, ubm, cap.min(20)));
    run("clique", &mut || sep.cliques.clique_cuts(x, cap, sep.deadline));
    run("oddhole", &mut || sep.cliques.odd_hole_cuts(x, cap));
    run("implbd", &mut || implied_bound_cuts(&sep.implications, x, lbm, ubm, cap));
    if let Some(net) = &sep.flow {
        run("dicut", &mut || dicut_cuts(net, x, round, cap));
    }
    if let Some(net) = &sep.multi {
        run("cutset", &mut || cutset_mir_cuts(net, x, lbm, ubm, is_int, cap));
    }
    run("zerohalf", &mut || zerohalf_cuts_rows(work, orig_rows, x, lbm, ubm, cap));
    new
}

/// Cut selection for one round: drops overly dense or negligible cuts, scores
/// the rest by efficacy combined with objective parallelism, integer support,
/// and directed cutoff alignment (Wesselmann & Stuhl 2012; Turner et al. 2023),
/// filters near-parallel cuts at `max_cos`, and caps total added non-zeros so
/// node LPs stay fast.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select(
    cuts: Vec<Cut>,
    n: usize,
    nnz: usize,
    max_cuts: usize,
    obj: &[f64],
    is_int: &[bool],
    inc_dir: Option<&[f64]>,
    max_cos: f64,
) -> Vec<Cut> {
    let dense_limit = std::env::var("FEASIBLE_CUT_DENSITY")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .map_or(n / 10, |f| (f * n as f64) as usize)
        .max(500);
    let obj_norm = crate::simd::norm_sq(obj).sqrt();
    let dir_norm = inc_dir.map_or(0.0, |d| crate::simd::norm_sq(d).sqrt());
    // numerical safety: a cut whose coefficients are all negligible is
    // round-off (after row scaling it would read as a real constraint), a cut
    // with extreme coefficient dynamism destabilizes the simplex basis, and
    // every cut is relaxed by a hair so that round-off in its derivation
    // cannot cut off a feasible point.
    let mut scored: Vec<(f64, Cut)> = cuts
        .into_iter()
        .filter(|c| {
            if c.coefs.is_empty() || c.coefs.len() > dense_limit {
                return false;
            }
            let (mut cmin, mut cmax) = (f64::INFINITY, 0.0f64);
            for &(_, a) in &c.coefs {
                let aa = a.abs();
                if aa > 0.0 {
                    cmin = cmin.min(aa);
                    cmax = cmax.max(aa);
                }
            }
            cmax >= 1e-6 && cmax / cmin <= 1e7
        })
        .map(|mut c| {
            c.rhs -= 1e-9 * c.rhs.abs().max(1.0);
            let mut norm_sq = 0.0;
            let mut obj_dot = 0.0;
            let mut dir_dot = 0.0;
            let mut n_int = 0usize;
            for &(j, a) in &c.coefs {
                norm_sq += a * a;
                if obj_norm > 0.0 {
                    obj_dot += a * obj[j];
                }
                if let Some(d) = inc_dir
                    && dir_norm > 0.0
                {
                    dir_dot += a * d[j];
                }
                if is_int[j] {
                    n_int += 1;
                }
            }
            let norm = norm_sq.sqrt().max(1e-12);
            let obp = if obj_norm > 0.0 { (obj_dot / (norm * obj_norm)).abs() } else { 0.0 };
            let dcd = if dir_norm > 0.0 { (dir_dot / (norm * dir_norm)).max(0.0) } else { 0.0 };
            let isp = n_int as f64 / c.coefs.len().max(1) as f64;
            let sparsity = 1.0 - 0.1 * c.coefs.len() as f64 / dense_limit as f64;
            let sc = c.efficacy * (1.0 + 0.1 * obp + 0.1 * isp + 0.5 * dcd) * sparsity;
            (sc, c)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let cuts: Vec<Cut> = scored.into_iter().map(|(_, c)| c).collect();
    let budget = (3 * nnz).max(1000);
    filter_parallel_budget(cuts, n, max_cos, max_cuts, budget)
}

/// Remove cuts that are nearly parallel to a better one (cuts sorted by
/// decreasing score), stopping once `max_cuts` or `nnz_budget` is reached.
fn filter_parallel_budget(cuts: Vec<Cut>, n: usize, max_cos: f64, max_cuts: usize, mut nnz_budget: usize) -> Vec<Cut> {
    let mut kept: Vec<(Cut, f64)> = Vec::with_capacity(max_cuts.min(cuts.len()));
    let mut dense = vec![0.0; n];
    'outer: for c in cuts {
        if kept.len() >= max_cuts || nnz_budget == 0 {
            break;
        }
        if c.coefs.len() > nnz_budget {
            continue;
        }
        let nc = c.coefs.iter().map(|&(_, v)| v * v).sum::<f64>().sqrt();
        for &(j, v) in &c.coefs {
            dense[j] = v;
        }
        for (k, nk) in &kept {
            let dot: f64 = k.coefs.iter().map(|&(j, v)| v * dense[j]).sum();
            if dot / (nc * nk) > max_cos {
                for &(j, _) in &c.coefs {
                    dense[j] = 0.0;
                }
                continue 'outer;
            }
        }
        for &(j, _) in &c.coefs {
            dense[j] = 0.0;
        }
        nnz_budget -= c.coefs.len();
        kept.push((c, nc));
    }
    kept.into_iter().map(|(c, _)| c).collect()
}
