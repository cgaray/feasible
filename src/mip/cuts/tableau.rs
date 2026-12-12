//! Tableau cutting planes: Gomory mixed-integer (GMI) and tableau c-MIR cuts.

use super::mir::{MirScratch, mir_from};
use super::{Cut, VBound, family_enabled};
use crate::lp::certify::Iv;
use crate::lp::{Engine, LpData, LpParams, LuFactor};
use crate::solution::BasisStatus as St;

/// Divide interval `iv` by positive scale factor `s > 0` with outward rounding
/// (bit-exact without ULP widening when `s` is an exact power of two).
#[inline]
fn div_scale_iv(iv: Iv, s: f64) -> Iv {
    if s == 1.0 {
        return iv;
    }
    let lo = iv.lo / s;
    let hi = iv.hi / s;
    Iv { lo: if lo * s == iv.lo { lo } else { lo.next_down() }, hi: if hi * s == iv.hi { hi } else { hi.next_up() } }
}

/// Collapse an interval coefficient `civ` in a `>=` cut (`sum_j c_j x_j >= rhs`)
/// over `x_j in [l, u]` into `(c_j, rhs_penalty >= 0)` such that
/// `c_j * x_j + rhs_penalty >= tilde_c * x_j` for all `tilde_c in civ` and `x_j in [l, u]`.
#[inline]
fn collapse_ge_coef(civ: Iv, l: f64, u: f64) -> Option<(f64, f64)> {
    if !civ.lo.is_finite() || !civ.hi.is_finite() {
        return None;
    }
    if civ.lo == civ.hi {
        return Some((civ.lo, 0.0));
    }
    if l.is_finite() && u.is_finite() {
        let c = civ.midpoint();
        let delta = Iv::new((civ.lo - c).next_down(), (civ.hi - c).next_up()).mul_range(l, u);
        return delta.hi.is_finite().then_some((c, delta.hi.max(0.0)));
    }
    let w = (civ.hi - civ.lo).next_up();
    if l.is_finite() {
        // Choose `c = civ.hi >= tilde_c` so `(tilde_c - c)(x - l) <= 0` for all `x >= l`.
        let delta = Iv::new(-w, 0.0).mul_point(l);
        return delta.hi.is_finite().then_some((civ.hi, delta.hi.max(0.0)));
    }
    if u.is_finite() {
        // Choose `c = civ.lo <= tilde_c` so `(tilde_c - c)(x - u) <= 0` for all `x <= u`.
        let delta = Iv::new(0.0, w).mul_point(u);
        return delta.hi.is_finite().then_some((civ.lo, delta.hi.max(0.0)));
    }
    None
}

/// Finalize structural interval coefficients `pi_struct` and lower-bounded RHS
/// `rhs_iv` (`sum_j pi_j x_j >= rhs`) into a model-space `Cut` by unscaling,
/// absorbing interval widths over global bounds, and outward-relaxing tiny entries.
fn finalize_ge_cut(
    pi_struct: &[Iv],
    rhs_iv: Iv,
    data: &LpData,
    clb: &[f64],
    cub: &[f64],
    x_model: &[f64],
    split: Option<(Vec<(usize, f64)>, f64)>,
) -> Option<Cut> {
    let (m, n) = (data.m, data.n);
    if !rhs_iv.lo.is_finite() {
        return None;
    }
    let mut rhs = rhs_iv.lo;
    let mut coefs: Vec<(usize, f64)> = Vec::new();
    let mut cmax = 0.0f64;
    for jj in 0..n {
        let raw = pi_struct[jj];
        if raw.lo == 0.0 && raw.hi == 0.0 {
            continue;
        }
        let civ = div_scale_iv(raw, data.col_scale[jj]);
        let (l, u) = (clb[m + jj] * data.col_scale[jj], cub[m + jj] * data.col_scale[jj]);
        let (c, penalty) = collapse_ge_coef(civ, l, u)?;
        if penalty > 0.0 {
            rhs = (rhs - penalty).next_down();
        }
        if c != 0.0 {
            coefs.push((jj, c));
            cmax = cmax.max(c.abs());
        }
    }
    if cmax == 0.0 || !rhs.is_finite() {
        return None;
    }
    coefs.retain(|&(jj, c)| {
        if c.abs() > 1e-9 * cmax {
            return true;
        }
        let (l, u) = (clb[m + jj] * data.col_scale[jj], cub[m + jj] * data.col_scale[jj]);
        let hi_term = Iv::point(c).mul_range(l, u).hi;
        if hi_term.is_finite() {
            rhs = (rhs - hi_term).next_down();
            false
        } else {
            // Keep tiny soundness-guard entry when variable is unbounded in `c`'s direction.
            true
        }
    });
    if coefs.is_empty() || !rhs.is_finite() {
        return None;
    }
    let cmin = coefs.iter().filter(|&&(_, c)| c.abs() > 1e-9 * cmax).fold(f64::INFINITY, |a, &(_, c)| a.min(c.abs()));
    if !cmin.is_finite() || cmax / cmin > 1e6 {
        return None;
    }
    let norm = coefs.iter().map(|&(_, c)| c * c).sum::<f64>().sqrt();
    let act: f64 = coefs.iter().map(|&(jj, c)| c * x_model[jj]).sum();
    let efficacy = (rhs - act) / norm;
    (efficacy > 1e-4).then_some(Cut { coefs, rhs, efficacy, split })
}

/// Generate GMI cuts for the LP optimum given by `basis` under column bounds
/// `lb`/`ub` (internal, scaled). `x_model` is the LP solution in model space.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gomory_cuts(
    data: &LpData,
    params: &LpParams,
    lb: &[f64],
    ub: &[f64],
    basis: &[St],
    is_int: &[bool],
    x_model: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let m = data.m;
    let mut eng = Engine::new(data, params, LuFactor::new(), Some((lb, ub)), Some(basis));
    eng.init_tableau();
    let mut all_lb = data.lb.clone();
    let mut all_ub = data.ub.clone();
    all_lb[m..].copy_from_slice(lb);
    all_ub[m..].copy_from_slice(ub);
    let mut cuts = gmi_from_engine(&mut eng, data, &all_lb, &all_ub, is_int, x_model, max_cuts);
    // Opt-in tableau c-MIR: can strengthen bounds on some models at the cost
    // of denser cuts and slower LP re-solves.
    if family_enabled("tmir") && std::env::var("FEASIBLE_TABLEAU_MIR").is_ok_and(|v| v != "0") {
        cuts.extend(tmir_from_engine(&mut eng, data, &all_lb, &all_ub, is_int, x_model, max_cuts));
    }
    cuts
}

/// c-MIR on simplex tableau rows (Marchand & Wolsey 2001 apply their
/// procedure to tableau rows too): the row `x_b + sum alpha_k x_k = 0` of a
/// fractional basic integer column, over the structural columns and the row
/// activities (continuous, bounded by the row sides), goes through the same
/// bound substitution, complementation and divisor search as the
/// aggregated model rows; the row activities are then replaced by their
/// rows. Stronger than the GMI cut of the same row when complementing or
/// another divisor pays off. Works in the scaled space (integer columns are
/// never scaled), the cuts are returned in model space.
pub(crate) fn tmir_from_engine(
    eng: &mut Engine<'_, LuFactor>,
    data: &LpData,
    clb: &[f64],
    cub: &[f64],
    is_int: &[bool],
    x_model: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    let (m, n) = (data.m, data.n);
    let nt = m + n;
    let mut cands: Vec<(usize, f64)> = (0..n)
        .filter(|&j| is_int[j] && eng.status(m + j) == St::Basic)
        .filter_map(|j| {
            let v = eng.value(m + j);
            let f = v - v.floor();
            (f > 0.01 && f < 0.99).then_some((j, (f - 0.5).abs()))
        })
        .collect();
    cands.sort_by(|a, b| a.1.total_cmp(&b.1));
    // the extended column space: row activities first, then the columns
    let x_ext: Vec<f64> = (0..nt).map(|k| eng.value(k)).collect();
    let int_ext: Vec<bool> = (0..nt).map(|k| k >= m && is_int[k - m]).collect();
    let none: Vec<Option<VBound>> = vec![None; nt];
    let mut scratch = MirScratch { extra: Vec::new(), coef: vec![0.0; nt], mark: vec![false; nt], list: Vec::new() };
    let mut agg = vec![0.0; nt];
    let mut touched: Vec<usize> = Vec::new();
    let mut structural = vec![Iv::point(0.0); n];
    let mut cuts = Vec::new();
    let mut rho_buf = vec![0.0; m];
    let mut g_iv = vec![Iv::point(0.0); nt];
    let mut in_touched = vec![false; nt];
    for &(j, _) in cands.iter().take(2 * max_cuts) {
        if eng.timed_out() {
            break;
        }
        for &k in &touched {
            g_iv[k] = Iv::point(0.0);
            in_touched[k] = false;
            agg[k] = 0.0;
        }
        touched.clear();
        let Some((_, rho)) = eng.tableau_multipliers(m + j) else { continue };
        rho_buf.copy_from_slice(rho);
        for i in 0..m {
            if eng.status(i) == St::Basic {
                rho_buf[i] = 0.0;
            }
        }
        in_touched[m + j] = true;
        touched.push(m + j);
        for (i, &ri) in rho_buf.iter().enumerate() {
            if ri == 0.0 {
                continue;
            }
            if !in_touched[i] {
                in_touched[i] = true;
                touched.push(i);
            }
            g_iv[i] = Iv::point(ri);
            let neg_ri = Iv::point(-ri);
            for p in data.row_start[i]..data.row_start[i + 1] {
                let k = m + data.col_idx[p];
                if !in_touched[k] {
                    in_touched[k] = true;
                    touched.push(k);
                }
                g_iv[k] = g_iv[k].add(neg_ri.mul_point(data.row_vals[p]));
            }
        }
        let err_b = Iv::point(1.0).sub(g_iv[m + j]);
        if err_b.lo.abs().max(err_b.hi.abs()) > 1e-5 {
            continue;
        }
        for sign in [1.0, -1.0] {
            for &k in &touched {
                agg[k] = 0.0;
            }
            // Build outward-rounded `sum agg[k] x_k <= rhs_ub` (mir_from takes `<= rhs`).
            let mut rhs_iv = if err_b.lo == 0.0 && err_b.hi == 0.0 {
                Iv::point(0.0)
            } else {
                err_b.mul_point(sign).mul_range(clb[m + j], cub[m + j])
            };
            let mut row_ok = rhs_iv.lo.is_finite() && rhs_iv.hi.is_finite();
            agg[m + j] = sign;
            for &k in &touched {
                if !row_ok || k == m + j {
                    continue;
                }
                let sk = g_iv[k].mul_point(sign);
                if sk.lo == 0.0 && sk.hi == 0.0 {
                    continue;
                }
                if eng.status(k) == St::Basic {
                    let c = sk.neg().mul_range(clb[k], cub[k]);
                    if c.hi.is_finite() {
                        rhs_iv = rhs_iv.add(Iv::point(c.hi));
                        continue;
                    }
                }
                let Some((neg_a, penalty)) = collapse_ge_coef(sk.neg(), clb[k], cub[k]) else {
                    row_ok = false;
                    break;
                };
                agg[k] = -neg_a;
                if penalty > 0.0 {
                    rhs_iv = rhs_iv.add(Iv::point(penalty));
                }
            }
            if !row_ok || !rhs_iv.hi.is_finite() {
                continue;
            }
            scratch.extra.clear();
            let Some(cut) = mir_from(&agg, &touched, rhs_iv.hi, &x_ext, clb, cub, &int_ext, &none, &none, &mut scratch) else {
                continue;
            };
            structural.fill(Iv::point(0.0));
            for &(k, c) in &cut.coefs {
                let civ = Iv::point(c);
                if k < m {
                    for p in data.row_start[k]..data.row_start[k + 1] {
                        let col = data.col_idx[p];
                        structural[col] = structural[col].add(civ.mul_point(data.row_vals[p]));
                    }
                } else {
                    structural[k - m] = structural[k - m].add(civ);
                }
            }
            if let Some(final_cut) = finalize_ge_cut(&structural, Iv::point(cut.rhs), data, clb, cub, x_model, None) {
                cuts.push(final_cut);
            }
        }
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}

/// GMI cuts from the tableau rows of an engine at an LP optimum of `data`.
/// The non-basic variables are complemented with the bounds `clb`/`cub`
/// (all `m + n` variables, internal) rather than with the bounds of the LP
/// that was solved: with global bounds, the cuts from a tree node's tableau
/// are globally valid (a tableau row is a linear combination of the rows;
/// the GMI derivation then only needs `clb <= x <= cub` and integrality).
pub(crate) fn gmi_from_engine(
    eng: &mut Engine<'_, LuFactor>,
    data: &LpData,
    clb: &[f64],
    cub: &[f64],
    is_int: &[bool],
    x_model: &[f64],
    max_cuts: usize,
) -> Vec<Cut> {
    gmi_splits_from_engine(eng, data, clb, cub, is_int, x_model, max_cuts).into_iter().map(|(c, _)| c).collect()
}

/// As [`gmi_from_engine`], with the column whose split (`x_j <= floor`,
/// `x_j >= ceil` of its LP value) each cut comes from.
pub(crate) fn gmi_splits_from_engine(
    eng: &mut Engine<'_, LuFactor>,
    data: &LpData,
    clb: &[f64],
    cub: &[f64],
    is_int: &[bool],
    x_model: &[f64],
    max_cuts: usize,
) -> Vec<(Cut, usize)> {
    let (m, n) = (data.m, data.n);
    let nt = m + n;
    // candidate rows: fractional basic integer columns, most fractional first
    let mut cands: Vec<(usize, f64)> = (0..n)
        .filter(|&j| is_int[j] && eng.status(m + j) == St::Basic)
        .filter_map(|j| {
            let v = eng.value(m + j);
            let f = v - v.floor();
            (f > 0.01 && f < 0.99).then_some((j, (f - 0.5).abs()))
        })
        .collect();
    cands.sort_by(|a, b| a.1.total_cmp(&b.1));

    let mut cuts = Vec::new();
    let mut pi = vec![Iv::point(0.0); nt];
    let mut pi_struct = vec![Iv::point(0.0); n];
    let mut terms: Vec<(usize, Iv, f64, f64)> = Vec::new();
    let mut rho_buf = vec![0.0; m];
    let mut g_iv = vec![Iv::point(0.0); nt];
    let mut touched: Vec<usize> = Vec::new();
    let mut in_touched = vec![false; nt];
    // Lazily cached check for rows whose model-space activity `sum_j a_ij x_j`
    // is guaranteed integral for every integer-feasible point (0 = unknown,
    // 1 = false, 2 = true). Checking lazily avoids scanning all `m` rows of
    // large models when only a handful of row slacks appear in tableau rows.
    let mut row_int = vec![0u8; m];
    'rows: for &(j, _) in cands.iter().take(4 * max_cuts) {
        if eng.timed_out() {
            break;
        }
        for &k in &touched {
            g_iv[k] = Iv::point(0.0);
            in_touched[k] = false;
        }
        touched.clear();
        let Some((_, rho)) = eng.tableau_multipliers(m + j) else { continue };
        rho_buf.copy_from_slice(rho);
        // Zero basic slack multipliers so `rho` defines an exact row aggregation
        // without touching infinite bounds on basic `<=` or `>=` row slacks.
        for i in 0..m {
            if eng.status(i) == St::Basic {
                rho_buf[i] = 0.0;
            }
        }
        in_touched[m + j] = true;
        touched.push(m + j);
        for (i, &ri) in rho_buf.iter().enumerate() {
            if ri == 0.0 {
                continue;
            }
            if !in_touched[i] {
                in_touched[i] = true;
                touched.push(i);
            }
            g_iv[i] = Iv::point(ri);
            let neg_ri = Iv::point(-ri);
            for p in data.row_start[i]..data.row_start[i + 1] {
                let k = m + data.col_idx[p];
                if !in_touched[k] {
                    in_touched[k] = true;
                    touched.push(k);
                }
                g_iv[k] = g_iv[k].add(neg_ri.mul_point(data.row_vals[p]));
            }
        }

        // Exact algebraic identity: `x_{m+j} + sum_{k != m+j} g_k x_k = (1 - g_{m+j}) x_{m+j}`
        // (Cook, Dash, Fukasawa & Goycoolea 2009 safe aggregation).
        let err_b = Iv::point(1.0).sub(g_iv[m + j]);
        if err_b.lo.abs().max(err_b.hi.abs()) > 1e-5 {
            continue;
        }
        let mut beta_iv =
            if err_b.lo == 0.0 && err_b.hi == 0.0 { Iv::point(0.0) } else { err_b.mul_range(clb[m + j], cub[m + j]) };
        if !beta_iv.lo.is_finite() || !beta_iv.hi.is_finite() {
            continue;
        }

        terms.clear();
        for &k in &touched {
            if k == m + j {
                continue;
            }
            let gk = g_iv[k];
            if gk.lo == 0.0 && gk.hi == 0.0 {
                continue;
            }
            let st = eng.status(k);
            let (l, u) = (clb[k], cub[k]);
            if st == St::Basic || l == u {
                if gk.lo.abs().max(gk.hi.abs()) > 1e7 {
                    continue 'rows;
                }
                let contrib = gk.neg().mul_range(l, u);
                if contrib.lo.is_finite() && contrib.hi.is_finite() {
                    beta_iv = beta_iv.add(contrib);
                    continue;
                }
                // Semi-infinite basic variable (e.g. `[0, +inf)`): keep on the LHS
                // via its finite bound `s_k >= 0` (Cook-Dash-Fukasawa-Goycoolea 2009).
            }
            let v = eng.value(k);
            let at_upper = match st {
                St::Basic => !l.is_finite() || (u.is_finite() && (u - v).abs() < (v - l).abs()),
                St::AtLower => false,
                St::AtUpper => true,
                St::Fixed | St::Free => (u - v).abs() < (v - l).abs(),
            };
            let (dir, bound) = match (at_upper, l.is_finite(), u.is_finite()) {
                (false, true, _) | (true, true, false) => (1.0, l),
                (true, _, true) | (false, false, true) => (-1.0, u),
                _ => continue 'rows,
            };
            // Substituting `x_k = bound + dir * s_k` (`s_k >= 0`) moves `-g_k * bound`
            // to `beta_iv` and leaves `a_k = dir * g_k` multiplying `s_k` on the LHS.
            beta_iv = beta_iv.add(gk.neg().mul_point(bound));
            if !beta_iv.lo.is_finite() || !beta_iv.hi.is_finite() {
                continue 'rows;
            }
            let ak = if dir > 0.0 { gk } else { gk.neg() };
            if ak.lo.abs().max(ak.hi.abs()) > 1e7 {
                continue 'rows;
            }
            terms.push((k, ak, dir, bound));
        }

        if beta_iv.hi - beta_iv.lo > 1e-3 {
            continue;
        }
        let k_floor = beta_iv.lo.floor();
        if k_floor != beta_iv.hi.floor() || !k_floor.is_finite() {
            continue;
        }
        let f0_lo = Iv::point(beta_iv.lo).sub(Iv::point(k_floor)).lo;
        let one_minus_f0_lo = Iv::point(k_floor + 1.0).sub(Iv::point(beta_iv.hi)).lo;
        if !(f0_lo >= 0.01 && one_minus_f0_lo >= 0.01) {
            continue;
        }
        let f0_mid = 0.5 * (f0_lo + (1.0 - one_minus_f0_lo));

        pi.fill(Iv::point(0.0));
        let mut rhs_iv = Iv::point(1.0);
        let mut split: Vec<(usize, f64)> = vec![(j, 1.0)];
        let mut split_k = k_floor;
        for &(k, ak, dir, bound) in &terms {
            let gamma = if k >= m && is_int[k - m] && bound.fract() == 0.0 && bound.abs() < 9e15 {
                let amid = ak.midpoint();
                let fk = amid - amid.floor();
                let p = if fk <= f0_mid { amid.floor() } else { amid.ceil() };
                if !p.is_finite() || p.abs() > 9e15 {
                    continue 'rows;
                }
                if p != 0.0 {
                    split.push((k - m, p * dir / data.col_scale[k - m]));
                    split_k += p * dir * bound;
                }
                let num_a = Iv::point(ak.hi).sub(Iv::point(p)).hi.max(0.0);
                let num_b = Iv::point(p).sub(Iv::point(ak.lo)).hi.max(0.0);
                Iv::div_nonneg_pos_hi(num_a, f0_lo).max(Iv::div_nonneg_pos_hi(num_b, one_minus_f0_lo))
            } else if k < m && {
                if row_int[k] == 0 {
                    let rs = data.row_scale[k];
                    let start = data.row_start[k];
                    let end = data.row_start[k + 1];
                    let ok = start < end
                        && rs > 0.0
                        && (start..end).all(|p| {
                            let col = data.col_idx[p];
                            if !is_int[col] || data.col_scale[col] != 1.0 {
                                return false;
                            }
                            let am = data.row_vals[p] / rs;
                            am.is_finite() && am.abs() < 1e9 && am.fract() == 0.0
                        });
                    row_int[k] = if ok { 2 } else { 1 };
                }
                row_int[k] == 2 && {
                    let bm = bound / data.row_scale[k];
                    bm.is_finite() && bm.abs() < 1e9 && bm.fract() == 0.0
                }
            } {
                let rs = data.row_scale[k];
                let a_eff = ak.mul_point(rs);
                let amid = a_eff.midpoint();
                let fk = amid - amid.floor();
                let p = if fk <= f0_mid { amid.floor() } else { amid.ceil() };
                if !p.is_finite() || p.abs() > 9e15 {
                    continue 'rows;
                }
                if p != 0.0 {
                    for pos in data.row_start[k]..data.row_start[k + 1] {
                        split.push((data.col_idx[pos], p * dir * (data.row_vals[pos] / rs)));
                    }
                    split_k += p * dir * (bound / rs);
                }
                let num_a = Iv::point(a_eff.hi).sub(Iv::point(p)).hi.max(0.0);
                let num_b = Iv::point(p).sub(Iv::point(a_eff.lo)).hi.max(0.0);
                let g_eff = Iv::div_nonneg_pos_hi(num_a, f0_lo).max(Iv::div_nonneg_pos_hi(num_b, one_minus_f0_lo));
                Iv::div_nonneg_pos_hi(g_eff, rs)
            } else {
                let ga = Iv::div_nonneg_pos_hi(ak.hi.max(0.0), f0_lo);
                let gb = Iv::div_nonneg_pos_hi((-ak.lo).max(0.0), one_minus_f0_lo);
                ga.max(gb)
            };
            if gamma == 0.0 || !gamma.is_finite() {
                continue;
            }
            let gd = Iv::point(gamma * dir);
            pi[k] = pi[k].add(gd);
            rhs_iv = rhs_iv.add(gd.mul_point(bound));
        }

        pi_struct.copy_from_slice(&pi[m..m + n]);
        for &k in &touched {
            if k < m && (pi[k].lo != 0.0 || pi[k].hi != 0.0) {
                let pk = pi[k];
                for p in data.row_start[k]..data.row_start[k + 1] {
                    let col = data.col_idx[p];
                    pi_struct[col] = pi_struct[col].add(pk.mul_point(data.row_vals[p]));
                }
            }
        }

        let split_opt = (data.col_scale.iter().all(|&c| c == 1.0) && split_k.is_finite()).then(|| {
            split.sort_unstable_by_key(|e| e.0);
            split.dedup_by(|b, a| {
                if a.0 == b.0 {
                    a.1 += b.1;
                }
                a.0 == b.0
            });
            split.retain(|e| e.1 != 0.0);
            (split, split_k)
        });
        if let Some(final_cut) = finalize_ge_cut(&pi_struct, rhs_iv, data, clb, cub, x_model, split_opt) {
            cuts.push((final_cut, j));
        }
    }
    cuts.sort_by(|a, b| b.0.efficacy.total_cmp(&a.0.efficacy));
    cuts.truncate(max_cuts);
    cuts
}
