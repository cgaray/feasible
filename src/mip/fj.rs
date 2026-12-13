//! Feasibility Jump: an LP-free, weighted local-search MIP heuristic
//! (B. Luteberget and G. Sartor, "Feasibility Jump: an LP-free Lagrangian
//! MIP heuristic", Mathematical Programming Computation 15, 2023).
//!
//! Each move sets one variable to the value ("jump") that minimizes the
//! weighted violation of its rows given all other variables; when no move
//! improves, the weights of the violated rows are increased.

use crate::time::Instant;

use crate::problem::Problem;

/// Search for a feasible point of `model` (all rows and bounds within
/// `tol`). Returns column values (integers integral) or `None`.
pub(crate) fn feasibility_jump(
    model: &Problem,
    deadline: Instant,
    max_moves: u64,
    seed: u64,
    abort: &dyn Fn() -> bool,
) -> Option<Vec<f64>> {
    feasibility_jump_or_nearest(model, deadline, max_moves, seed, abort, 0).ok()
}

/// A point that violates few rows, from a search that found no feasible one.
pub(crate) struct Nearest {
    /// Column values (integers integral, within their bounds).
    pub x: Vec<f64>,
    /// The rows it violates.
    pub violated: Vec<usize>,
}

/// As [`feasibility_jump`]; when no feasible point is found, the point seen
/// with the fewest violated rows, if it violates at most `keep_below` rows
/// (0: never kept).
pub(crate) fn feasibility_jump_or_nearest(
    model: &Problem,
    deadline: Instant,
    max_moves: u64,
    seed: u64,
    abort: &dyn Fn() -> bool,
    keep_below: usize,
) -> Result<Vec<f64>, Option<Nearest>> {
    let m = model.rows.len();
    let n = model.cols.len();
    if n == 0 {
        return Err(None);
    }
    let tol = 1e-6;
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    for (j, col) in model.cols.iter().enumerate() {
        for &(i, a) in &col.coefs {
            rows[i].push((j, a));
        }
    }
    let lo: Vec<f64> = model.cols.iter().map(|c| if c.integer { (c.lb - 1e-9).ceil() } else { c.lb }).collect();
    let hi: Vec<f64> = model.cols.iter().map(|c| if c.integer { (c.ub + 1e-9).floor() } else { c.ub }).collect();
    if (0..n).any(|j| lo[j] > hi[j]) {
        return Err(None);
    }
    // start at the bound closest to zero
    let mut x: Vec<f64> = (0..n).map(|j| 0.0f64.clamp(lo[j], hi[j])).collect();
    let mut act = vec![0.0; m];
    for (j, col) in model.cols.iter().enumerate() {
        for &(i, a) in &col.coefs {
            act[i] += a * x[j];
        }
    }
    let viol = |i: usize, a: f64| -> f64 {
        let r = &model.rows[i];
        (r.lb - a).max(a - r.ub).max(0.0)
    };
    let mut w = vec![1.0f64; m];
    // violated rows as an indexed set
    let mut pos = vec![usize::MAX; m];
    let mut violated: Vec<usize> = Vec::new();
    let set = |i: usize, on: bool, pos: &mut Vec<usize>, violated: &mut Vec<usize>| {
        if on && pos[i] == usize::MAX {
            pos[i] = violated.len();
            violated.push(i);
        } else if !on && pos[i] != usize::MAX {
            let p = pos[i];
            let last = *violated.last().unwrap();
            violated.swap_remove(p);
            if p < violated.len() {
                pos[last] = p;
            }
            pos[i] = usize::MAX;
        }
    };
    for i in 0..m {
        if viol(i, act[i]) > tol {
            set(i, true, &mut pos, &mut violated);
        }
    }
    let mut rng = seed | 1;
    let mut rand = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let sign = match model.sense {
        crate::Sense::Minimize => 1.0,
        crate::Sense::Maximize => -1.0,
    };
    let c_scale = model.cols.iter().fold(0.0f64, |a, c| a.max(c.obj.abs()));
    let obj_w = if c_scale > 0.0 { 1e-4 / c_scale } else { 0.0 };
    // weighted violation + mild objective guidance of column j's rows if x_j were v
    let cost_at = |j: usize, v: f64, x: &[f64], act: &[f64], w: &[f64]| -> f64 {
        let mut f = obj_w * sign * model.cols[j].obj * v;
        for &(i, a) in &model.cols[j].coefs {
            f += w[i] * viol(i, act[i] + a * (v - x[j]));
        }
        f
    };
    let mut max_w = 1.0f64;
    let mut ends: Vec<(f64, f64)> = Vec::new();
    // the point with the fewest violated rows (copied only once there are few)
    let mut nearest: Option<Nearest> = None;
    for mv in 0..max_moves {
        if violated.is_empty() {
            return Ok(x);
        }
        if violated.len() <= keep_below && nearest.as_ref().is_none_or(|b| violated.len() < b.violated.len()) {
            nearest = Some(Nearest { x: x.clone(), violated: violated.clone() });
        }
        if mv % 256 == 0 && (Instant::now() >= deadline || abort()) {
            return Err(nearest);
        }
        // candidates: variables of a random violated row
        let r = violated[(rand() % violated.len() as u64) as usize];
        let mut best: Option<(usize, f64, f64)> = None; // (col, value, gain)
        let row = &rows[r];
        let tries = row.len().min(24);
        for t in 0..tries {
            let (j, _) = row[if row.len() <= 24 { t } else { (rand() % row.len() as u64) as usize }];
            if lo[j] == hi[j] {
                continue;
            }
            // weighted median of the intervals where each row is satisfied
            ends.clear();
            let mut slope = obj_w * sign * model.cols[j].obj;
            for &(i, a) in &model.cols[j].coefs {
                let rest = act[i] - a * x[j];
                let (rl, ru) = (model.rows[i].lb, model.rows[i].ub);
                let (mut p, mut q) = ((rl - rest) / a, (ru - rest) / a);
                if a < 0.0 {
                    std::mem::swap(&mut p, &mut q);
                }
                let wt = w[i] * a.abs();
                if p.is_finite() {
                    ends.push((p, wt));
                    slope -= wt;
                }
                if q.is_finite() {
                    ends.push((q, wt));
                }
            }
            ends.sort_by(|a, b| a.0.total_cmp(&b.0));
            // (with no finite lower bound, start from the current value unless
            // all incident rows only bound from above, in which case jump down
            // to the leftmost upper end)
            let mut v = if lo[j].is_finite() {
                lo[j]
            } else if slope >= 0.0 && !ends.is_empty() {
                x[j].min(ends[0].0)
            } else {
                x[j]
            };
            for &(e, wt) in &ends {
                if slope >= 0.0 {
                    break;
                }
                slope += wt;
                v = e;
            }
            let v = v.clamp(lo[j], hi[j]);
            let (c0, c1) = if model.cols[j].integer {
                let f = v.floor().max(lo[j]);
                let c = v.ceil().min(hi[j]);
                (f, if c != f { c } else { f64::NAN })
            } else {
                (v, f64::NAN)
            };
            let valid = |c: f64| c.is_finite() && (c - x[j]).abs() >= 1e-12;
            if !valid(c0) && !valid(c1) {
                continue;
            }
            let now = cost_at(j, x[j], &x, &act, &w);
            for c in [c0, c1] {
                if !valid(c) {
                    continue;
                }
                let gain = now - cost_at(j, c, &x, &act, &w);
                if best.is_none_or(|b| gain > b.2) {
                    best = Some((j, c, gain));
                }
            }
        }
        match best {
            Some((j, v, gain)) if gain > 1e-12 => {
                let d = v - x[j];
                x[j] = v;
                for &(i, a) in &model.cols[j].coefs {
                    act[i] += a * d;
                    let on = viol(i, act[i]) > tol;
                    set(i, on, &mut pos, &mut violated);
                }
            }
            _ => {
                // local minimum: make the violated rows more expensive, with periodic decay
                for &i in &violated {
                    w[i] += 1.0;
                    if w[i] > max_w {
                        max_w = w[i];
                    }
                }
                if max_w > 1e6 {
                    for wi in &mut w {
                        *wi = (*wi * 0.5).max(1.0);
                    }
                    max_w *= 0.5;
                }
            }
        }
    }
    if violated.is_empty() { Ok(x) } else { Err(nearest) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{Problem, Sense};

    #[test]
    fn finds_feasible_points_of_small_models() {
        // x + y + z = 2, x + y <= 1, binaries
        let mut m = Problem::new(Sense::Minimize);
        let v: Vec<_> = (0..3).map(|_| m.add_bin_var(1.0)).collect();
        m.add_constr(v[0] + v[1] + v[2], 2.0);
        m.add_constr(v[0] + v[1], ..=1.0);
        let dl = Instant::now() + std::time::Duration::from_secs(1);
        let x = feasibility_jump(&m, dl, 100_000, 7, &|| false).expect("feasible point");
        assert_eq!(x[2], 1.0);
        assert_eq!(x[0] + x[1], 1.0);
    }

    #[test]
    fn keeps_the_nearest_point_of_an_infeasible_model() {
        // x + y = 3 cannot hold for binaries; x + y <= 1 can
        let mut m = Problem::new(Sense::Minimize);
        let v: Vec<_> = (0..2).map(|_| m.add_bin_var(0.0)).collect();
        m.add_constr(v[0] + v[1], 3.0);
        m.add_constr(v[0] + v[1], ..=1.0);
        let dl = Instant::now() + std::time::Duration::from_secs(1);
        let near = feasibility_jump_or_nearest(&m, dl, 10_000, 7, &|| false, 4).expect_err("no feasible point");
        let near = near.expect("a point violating at most 4 rows");
        assert_eq!(near.violated.len(), 1);
        assert!(feasibility_jump_or_nearest(&m, dl, 10_000, 7, &|| false, 0).is_err_and(|n| n.is_none()));
    }
}
