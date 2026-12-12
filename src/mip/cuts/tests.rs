use super::*;
use crate::problem::Problem;
use crate::{LinExpr, Model, Options, Outcome, Sense, Var};

pub(crate) struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn unif(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unif()
    }
    pub fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
    pub fn chance(&mut self, p: f64) -> bool {
        self.unif() < p
    }
}

/// Small MIPs with knapsack (0), fixed-charge (1), parity (3), network
/// (4), multi-commodity network loading (5), soft-capacity assignment (6)
/// and set-partitioning (other) structure.
pub(crate) fn structured_mip(rng: &mut Rng, kind: usize) -> Model {
    let mut m = Model::new(if rng.chance(0.5) { Sense::Minimize } else { Sense::Maximize });
    match kind {
        0 => {
            // knapsacks over binaries (some complemented), with a general
            // integer and a continuous column
            let nb = rng.int(3, 8) as usize;
            let mut v: Vec<Var> = (0..nb).map(|_| m.add_bin_var(rng.int(-9, 9) as f64)).collect();
            if rng.chance(0.5) {
                v.push(m.add_int_var((0.0, rng.int(1, 3) as f64), rng.int(-5, 5) as f64));
            }
            if rng.chance(0.5) {
                v.push(m.add_var((0.0, rng.int(1, 4) as f64), rng.int(-5, 5) as f64));
            }
            for _ in 0..rng.int(1, 3) {
                let mut e = LinExpr::new();
                let mut tot = 0.0;
                for &x in &v {
                    if rng.chance(0.8) {
                        let a = if rng.chance(0.2) { -rng.int(1, 9) } else { rng.int(1, 19) } as f64;
                        let a = if rng.chance(0.3) { a + 0.5 } else { a };
                        e.add_term(x, a);
                        tot += a.abs();
                    }
                }
                let b = (tot * rng.unif() * 0.7).round();
                if rng.chance(0.8) {
                    m.add_constr(e, ..=b);
                } else {
                    m.add_constr(-1.0 * e, -b..);
                }
            }
        }
        1 => {
            // fixed-charge flows: x_k <= u_k y_k, demand sum x_k >= D
            let k = rng.int(2, 6) as usize;
            let mut xs = Vec::new();
            let mut tot = 0.0;
            for _ in 0..k {
                let u = rng.int(1, 9) as f64;
                let x = m.add_var(0.0.., rng.int(-3, 6) as f64);
                let y = m.add_bin_var(rng.int(0, 15) as f64);
                if rng.chance(0.5) {
                    m.add_constr(x - u * y, ..=0.0);
                } else {
                    m.add_constr(u * y - x, 0.0..);
                }
                xs.push(x);
                tot += u;
            }
            let mut e = LinExpr::new();
            for &x in &xs {
                e.add_term(x, 1.0);
            }
            let d = (tot * rng.range(0.2, 0.8)).round() + 0.5 * rng.int(0, 1) as f64;
            if rng.chance(0.5) {
                m.add_constr(e, d..);
            } else {
                m.add_constr(e, d..=d);
            }
            if k >= 3 && rng.chance(0.5) {
                let mut e2 = LinExpr::new();
                e2.add_term(xs[0], 1.0);
                e2.add_term(xs[1], 1.0);
                m.add_constr(e2, ..=rng.int(1, 8) as f64);
            }
        }
        6 => {
            // assignment with soft bin capacities (GAP-like):
            // sum_b x_ib = 1, sum_i a_i x_ib - s_b <= cap_b, min sum s
            let nitems = rng.int(3, 4) as usize;
            let nbins = 2;
            let x: Vec<Vec<Var>> =
                (0..nitems).map(|_| (0..nbins).map(|_| m.add_bin_var(rng.int(0, 2) as f64)).collect()).collect();
            for it in &x {
                let mut e = LinExpr::new();
                for &v in it {
                    e.add_term(v, 1.0);
                }
                m.add_constr(e, 1.0..=1.0);
            }
            for bin in 0..nbins {
                for _ in 0..rng.int(1, 2) {
                    let s = m.add_var(
                        (rng.int(0, 1) as f64, if rng.chance(0.3) { 20.0 } else { f64::INFINITY }),
                        rng.int(1, 3) as f64,
                    );
                    let mut e = LinExpr::new();
                    for it in &x {
                        let a = rng.int(1, 9) as f64 + if rng.chance(0.3) { 0.3 } else { 0.0 };
                        e.add_term(it[bin], a);
                    }
                    e.add_term(s, -rng.int(1, 2) as f64);
                    m.add_constr(e, ..=rng.int(2, 12) as f64 + 0.5);
                }
            }
            m.set_sense(Sense::Minimize);
        }
        5 => {
            // multi-commodity network loading: per-commodity node rows,
            // shared capacity rows sum_k x_ka <= b + sum_t c_t y_ta with
            // general-integer modules, optional aggregate rows
            let nodes = 3;
            let ncom = rng.int(1, 3) as usize;
            let narcs = rng.int(2, 4) as usize;
            let arcs: Vec<(usize, usize)> = (0..narcs)
                .map(|_| {
                    let t = rng.int(0, 2) as usize;
                    (t, (t + rng.int(1, 2) as usize) % nodes)
                })
                .collect();
            let mut rows: Vec<Vec<LinExpr>> = (0..ncom).map(|_| (0..nodes).map(|_| LinExpr::new()).collect()).collect();
            let mut flows: Vec<Vec<Var>> = vec![Vec::new(); narcs];
            for (a, &(t, h)) in arcs.iter().enumerate() {
                for k in 0..ncom {
                    let x = m.add_var(0.0.., rng.int(0, 2) as f64);
                    rows[k][h].add_term(x, 1.0);
                    rows[k][t].add_term(x, -1.0);
                    flows[a].push(x);
                }
            }
            let mut nint = 0;
            for a in 0..narcs {
                if rng.chance(0.15) {
                    for &x in &flows[a] {
                        m.set_bounds(x, (0.0, rng.int(1, 5) as f64));
                    }
                    continue;
                }
                let mut e = LinExpr::new();
                for &x in &flows[a] {
                    e.add_term(x, 1.0);
                }
                if rng.chance(0.3) {
                    let t = m.add_var(0.0.., 0.0);
                    let mut agg = e.clone();
                    agg.add_term(t, -1.0);
                    m.add_constr(agg, 0.0..=0.0);
                }
                for _ in 0..rng.int(1, 2) {
                    if nint >= 5 {
                        break;
                    }
                    nint += 1;
                    let c = rng.int(1, 7) as f64 + if rng.chance(0.2) { 0.5 } else { 0.0 };
                    let y = m.add_int_var((0.0, rng.int(1, 2) as f64), rng.int(1, 9) as f64);
                    e.add_term(y, -c);
                }
                let b = if rng.chance(0.2) { 1.0 } else { 0.0 };
                if rng.chance(0.5) {
                    m.add_constr(e, ..=b);
                } else {
                    m.add_constr(-1.0 * e, -b..);
                }
            }
            for k in 0..ncom {
                let (src, dst) = (rng.int(0, 2) as usize, rng.int(0, 2) as usize);
                let q = rng.int(1, 6) as f64;
                for (v, e) in std::mem::take(&mut rows[k]).into_iter().enumerate() {
                    let d = if src == dst {
                        0.0
                    } else if v == dst {
                        q
                    } else if v == src {
                        -q
                    } else {
                        0.0
                    };
                    match rng.int(0, 3) {
                        0 if d > 0.0 => m.add_constr(e, d..),
                        1 if d < 0.0 => m.add_constr(e, ..=d),
                        _ => m.add_constr(e, d..=d),
                    };
                }
            }
            m.set_sense(Sense::Minimize);
        }
        4 => {
            // fixed-charge network: node rows in - out in [l, u], arcs
            // with x <= u y, fixed-capacity arcs, arcs from/to outside
            let nodes = rng.int(2, 4) as usize;
            let mut rows: Vec<LinExpr> = (0..nodes).map(|_| LinExpr::new()).collect();
            let mut nbin = 0;
            for a in 0..rng.int(nodes as i64, 8) as usize {
                let tail = if a == 0 || rng.chance(0.15) { None } else { Some(rng.int(0, nodes as i64 - 1) as usize) };
                let mut head = if rng.chance(0.15) { None } else { Some(rng.int(0, nodes as i64 - 1) as usize) };
                if head == tail || (head.is_none() && tail.is_none()) {
                    head = Some((tail.unwrap_or(0) + 1) % nodes);
                }
                let u = rng.int(1, 9) as f64 + if rng.chance(0.2) { 0.5 } else { 0.0 };
                let x = if nbin < 7 && rng.chance(0.8) {
                    nbin += 1;
                    let x = m.add_var((0.0, rng.int(3, 12) as f64), rng.int(0, 3) as f64);
                    let y = m.add_bin_var(rng.int(1, 9) as f64);
                    if rng.chance(0.5) {
                        m.add_constr(x - u * y, ..=0.0);
                    } else {
                        m.add_constr(u * y - x, 0.0..);
                    }
                    x
                } else {
                    m.add_var((0.0, u), rng.int(0, 3) as f64)
                };
                if let Some(h) = head {
                    rows[h].add_term(x, 1.0);
                }
                if let Some(t) = tail {
                    rows[t].add_term(x, -1.0);
                }
            }
            for e in rows {
                let d = rng.int(-6, 6) as f64;
                match rng.int(0, 2) {
                    0 => m.add_constr(e, d..=d),
                    1 => m.add_constr(e, d..),
                    _ => m.add_constr(e, ..=d),
                };
            }
            m.set_sense(Sense::Minimize);
        }
        3 => {
            // parity rows sum_S x - 2 z = b (lights-out like) and odd-cycle
            // packing rows x_i + x_j <= 1
            let nb = rng.int(4, 8) as usize;
            let v: Vec<Var> = (0..nb).map(|_| m.add_bin_var(rng.int(-5, 9) as f64)).collect();
            for _ in 0..rng.int(2, 4) {
                let mut e = LinExpr::new();
                let mut cnt = 0;
                for &x in &v {
                    if rng.chance(0.5) {
                        e.add_term(x, if rng.chance(0.2) { 3.0 } else { 1.0 });
                        cnt += 1;
                    }
                }
                let z = m.add_int_var((0.0, (cnt / 2 + 1) as f64), 0.0);
                e.add_term(z, -2.0);
                let b = rng.int(0, 1) as f64;
                if rng.chance(0.7) {
                    m.add_constr(e, b..=b);
                } else {
                    m.add_constr(e, ..=b);
                }
            }
            for k in 0..nb.min(5) {
                if rng.chance(0.5) {
                    m.add_constr(v[k] + v[(k + 1) % nb.min(5)], ..=1.0);
                }
            }
        }
        _ => {
            // set partitioning / packing / covering
            let nb = rng.int(4, 9) as usize;
            let v: Vec<Var> = (0..nb).map(|_| m.add_bin_var(rng.int(-9, 9) as f64)).collect();
            for _ in 0..rng.int(2, 5) {
                let mut e = LinExpr::new();
                let mut cnt = 0;
                for &x in &v {
                    if rng.chance(0.4) {
                        e.add_term(x, 1.0);
                        cnt += 1;
                    }
                }
                if cnt == 0 {
                    continue;
                }
                match rng.int(0, 2) {
                    0 => m.add_constr(e, 1.0..=1.0),
                    1 => m.add_constr(e, ..=1.0),
                    _ => m.add_constr(e, 1.0..),
                };
            }
        }
    }
    m
}

/// Check that `cut` holds for every feasible point of `model` (integer
/// columns enumerated, continuous ones optimized by LP).
pub(crate) fn assert_valid(model: &Problem, cut: &Cut, what: &str) {
    let n = model.num_vars();
    let ints: Vec<usize> = (0..n).filter(|&j| model.cols[j].integer).collect();
    let cont = ints.len() < n;
    let mut x: Vec<f64> = ints.iter().map(|&j| model.cols[j].lb).collect();
    loop {
        let lhs = if cont {
            let mut fixed = model.clone();
            let mut e = LinExpr::new();
            for &(j, c) in &cut.coefs {
                e.add_term(Var(j), c);
            }
            fixed.set_objective(e);
            fixed.set_sense(Sense::Minimize);
            for (k, &j) in ints.iter().enumerate() {
                fixed.set_bounds(Var(j), (x[k], x[k]));
                fixed.cols[j].integer = false;
            }
            let opts = Options { presolve: false, ..Options::default() };
            match crate::solve::solve_problem(&fixed, &opts).unwrap() {
                Outcome::Optimal(s) => Some(s.objective()),
                Outcome::Infeasible => None,
                o => panic!("{what}: unexpected {o:?}"),
            }
        } else {
            let mut xf = vec![0.0; n];
            for (k, &j) in ints.iter().enumerate() {
                xf[j] = x[k];
            }
            let act = model.eval_activities(&xf);
            let feas = model.rows.iter().zip(&act).all(|(r, &a)| a >= r.lb - 1e-9 && a <= r.ub + 1e-9);
            feas.then(|| cut.coefs.iter().map(|&(j, c)| c * xf[j]).sum())
        };
        if let Some(l) = lhs {
            assert!(l >= cut.rhs - 1e-6 * (1.0 + cut.rhs.abs()), "{what}: invalid cut {cut:?} at {x:?}: lhs {l}");
        }
        let mut k = 0;
        loop {
            if k == ints.len() {
                return;
            }
            if x[k] < model.cols[ints[k]].ub {
                x[k] += 1.0;
                break;
            }
            x[k] = model.cols[ints[k]].lb;
            k += 1;
        }
    }
}

/// Check a batch of cuts against every feasible point of `model` in a single
/// enumeration of the integer columns.
fn assert_all_valid(model: &Problem, cuts: &[(Cut, String)]) {
    if cuts.is_empty() {
        return;
    }
    let n = model.num_vars();
    let m = model.rows.len();
    let ints: Vec<usize> = (0..n).filter(|&j| model.cols[j].integer).collect();
    if ints.iter().any(|&j| model.cols[j].lb > model.cols[j].ub) {
        return;
    }
    let cont = ints.len() < n;
    let mut x: Vec<f64> = ints.iter().map(|&j| model.cols[j].lb).collect();

    if !cont {
        let mut act = vec![0.0; m];
        let mut xf = vec![0.0; n];
        loop {
            act.fill(0.0);
            for (k, &j) in ints.iter().enumerate() {
                let v = x[k];
                xf[j] = v;
                if v != 0.0 {
                    for &(i, a) in &model.cols[j].coefs {
                        act[i] += a * v;
                    }
                }
            }
            if model.rows.iter().zip(&act).all(|(r, &a)| a >= r.lb - 1e-9 && a <= r.ub + 1e-9) {
                for (cut, what) in cuts {
                    let l: f64 = cut.coefs.iter().map(|&(j, c)| c * xf[j]).sum();
                    assert!(l >= cut.rhs - 1e-6 * (1.0 + cut.rhs.abs()), "{what}: invalid cut {cut:?} at {x:?}: lhs {l}");
                }
            }
            let mut k = 0;
            loop {
                if k == ints.len() {
                    return;
                }
                if x[k] < model.cols[ints[k]].ub {
                    x[k] += 1.0;
                    break;
                }
                x[k] = model.cols[ints[k]].lb;
                k += 1;
            }
        }
    }

    // Mixed-integer model: pre-identify rows with no continuous columns so we
    // can skip obviously infeasible integer assignments without an LP solve,
    // and separate pure-integer cuts (constant over continuous columns) from
    // cuts that depend on continuous columns.
    let mut row_has_cont = vec![false; m];
    for col in &model.cols {
        if !col.integer {
            for &(i, a) in &col.coefs {
                if a != 0.0 {
                    row_has_cont[i] = true;
                }
            }
        }
    }
    let pure_int_rows: Vec<usize> = (0..m).filter(|&i| !row_has_cont[i]).collect();
    let mut pure_cuts: Vec<usize> = Vec::new();
    let mut mixed_cuts: Vec<usize> = Vec::new();
    for (idx, (cut, _)) in cuts.iter().enumerate() {
        if cut.coefs.iter().all(|&(j, _)| model.cols[j].integer) {
            pure_cuts.push(idx);
        } else {
            mixed_cuts.push(idx);
        }
    }
    let mut fixed = model.clone();
    fixed.set_sense(Sense::Minimize);
    for &j in &ints {
        fixed.cols[j].integer = false;
    }
    let opts = Options { presolve: false, ..Options::default() };
    let mut act = vec![0.0; m];
    let mut xf = vec![0.0; n];
    loop {
        for (k, &j) in ints.iter().enumerate() {
            xf[j] = x[k];
        }
        let mut int_rows_ok = true;
        if !pure_int_rows.is_empty() {
            act.fill(0.0);
            for (k, &j) in ints.iter().enumerate() {
                let v = x[k];
                if v != 0.0 {
                    for &(i, a) in &model.cols[j].coefs {
                        if !row_has_cont[i] {
                            act[i] += a * v;
                        }
                    }
                }
            }
            int_rows_ok = pure_int_rows.iter().all(|&i| {
                let r = &model.rows[i];
                act[i] >= r.lb - 1e-9 && act[i] <= r.ub + 1e-9
            });
        }
        if int_rows_ok {
            for (k, &j) in ints.iter().enumerate() {
                fixed.set_bounds(Var(j), (x[k], x[k]));
            }
            let mut feasible = true;
            if let Some(&first_idx) = mixed_cuts.first() {
                for &idx in &mixed_cuts {
                    let (cut, what) = &cuts[idx];
                    for c in &mut fixed.cols {
                        c.obj = 0.0;
                    }
                    for &(j, c) in &cut.coefs {
                        fixed.cols[j].obj += c;
                    }
                    match crate::solve::solve_problem(&fixed, &opts).unwrap() {
                        Outcome::Optimal(s) => {
                            let l = s.objective();
                            assert!(l >= cut.rhs - 1e-6 * (1.0 + cut.rhs.abs()), "{what}: invalid cut {cut:?} at {x:?}: lhs {l}");
                        }
                        Outcome::Infeasible => {
                            feasible = false;
                            if idx == first_idx {
                                break;
                            }
                        }
                        o => panic!("{what}: unexpected {o:?}"),
                    }
                }
            } else {
                for c in &mut fixed.cols {
                    c.obj = 0.0;
                }
                match crate::solve::solve_problem(&fixed, &opts).unwrap() {
                    Outcome::Optimal(_) => {}
                    Outcome::Infeasible => feasible = false,
                    o => panic!("unexpected {o:?}"),
                }
            }
            if feasible {
                for &idx in &pure_cuts {
                    let (cut, what) = &cuts[idx];
                    let l: f64 = cut.coefs.iter().map(|&(j, c)| c * xf[j]).sum();
                    assert!(l >= cut.rhs - 1e-6 * (1.0 + cut.rhs.abs()), "{what}: invalid cut {cut:?} at {x:?}: lhs {l}");
                }
            }
        }
        let mut k = 0;
        loop {
            if k == ints.len() {
                return;
            }
            if x[k] < model.cols[ints[k]].ub {
                x[k] += 1.0;
                break;
            }
            x[k] = model.cols[ints[k]].lb;
            k += 1;
        }
    }
}

/// Optimum and an optimal point by enumerating the integer columns (LP
/// over the continuous ones).
pub(crate) fn brute_force(model: &Problem) -> Option<(f64, Vec<f64>)> {
    let n = model.num_vars();
    let m = model.rows.len();
    let ints: Vec<usize> = (0..n).filter(|&j| model.cols[j].integer).collect();
    if ints.iter().any(|&j| model.cols[j].lb > model.cols[j].ub) {
        return None;
    }
    let max = model.sense == Sense::Maximize;
    let mut x: Vec<f64> = ints.iter().map(|&j| model.cols[j].lb).collect();
    let mut best: Option<(f64, Vec<f64>)> = None;

    if ints.len() == n {
        let mut act = vec![0.0; m];
        let mut xf = vec![0.0; n];
        loop {
            act.fill(0.0);
            for (k, &j) in ints.iter().enumerate() {
                let v = x[k];
                xf[j] = v;
                if v != 0.0 {
                    for &(i, a) in &model.cols[j].coefs {
                        act[i] += a * v;
                    }
                }
            }
            if model.rows.iter().zip(&act).all(|(r, &a)| a >= r.lb - 1e-9 && a <= r.ub + 1e-9) {
                let z = model.obj_offset + model.cols.iter().enumerate().map(|(j, c)| c.obj * xf[j]).sum::<f64>();
                if best.as_ref().is_none_or(|(b, _)| if max { z > *b } else { z < *b }) {
                    best = Some((z, xf.clone()));
                }
            }
            let mut k = 0;
            loop {
                if k == ints.len() {
                    return best;
                }
                if x[k] < model.cols[ints[k]].ub {
                    x[k] += 1.0;
                    break;
                }
                x[k] = model.cols[ints[k]].lb;
                k += 1;
            }
        }
    }

    let mut row_has_cont = vec![false; m];
    for col in &model.cols {
        if !col.integer {
            for &(i, a) in &col.coefs {
                if a != 0.0 {
                    row_has_cont[i] = true;
                }
            }
        }
    }
    let pure_int_rows: Vec<usize> = (0..m).filter(|&i| !row_has_cont[i]).collect();
    let mut fixed = model.clone();
    for &j in &ints {
        fixed.cols[j].integer = false;
    }
    let opts = Options { presolve: false, ..Options::default() };
    let mut act = vec![0.0; m];
    loop {
        let mut int_rows_ok = true;
        if !pure_int_rows.is_empty() {
            act.fill(0.0);
            for (k, &j) in ints.iter().enumerate() {
                let v = x[k];
                if v != 0.0 {
                    for &(i, a) in &model.cols[j].coefs {
                        if !row_has_cont[i] {
                            act[i] += a * v;
                        }
                    }
                }
            }
            int_rows_ok = pure_int_rows.iter().all(|&i| {
                let r = &model.rows[i];
                act[i] >= r.lb - 1e-9 && act[i] <= r.ub + 1e-9
            });
        }
        if int_rows_ok {
            for (k, &j) in ints.iter().enumerate() {
                fixed.set_bounds(Var(j), (x[k], x[k]));
            }
            if let Outcome::Optimal(s) = crate::solve::solve_problem(&fixed, &opts).unwrap() {
                let z = s.objective();
                if best.as_ref().is_none_or(|(b, _)| if max { z > *b } else { z < *b }) {
                    best = Some((z, s.x.clone()));
                }
            }
        }
        let mut k = 0;
        loop {
            if k == ints.len() {
                return best;
            }
            if x[k] < model.cols[ints[k]].ub {
                x[k] += 1.0;
                break;
            }
            x[k] = model.cols[ints[k]].lb;
            k += 1;
        }
    }
}

/// Fractional points to separate: LP optima for random objectives.
fn lp_points(model: &Problem, rng: &mut Rng) -> Vec<Vec<f64>> {
    let mut pts = Vec::new();
    for _ in 0..3 {
        let mut lp = model.clone();
        for c in &mut lp.cols {
            c.obj = rng.int(-9, 9) as f64;
            c.integer = false;
        }
        let opts = Options { presolve: false, ..Options::default() };
        if let Outcome::Optimal(s) = crate::solve::solve_problem(&lp, &opts).unwrap() {
            pts.push(s.x);
        }
    }
    pts
}

#[test]
fn separated_cuts_are_valid() {
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let mut counts = [0usize; 8];
    for trial in 0..2100 {
        let model = structured_mip(&mut rng, trial % 7).prob;
        let lb: Vec<f64> = model.cols.iter().map(|c| c.lb).collect();
        let ub: Vec<f64> = model.cols.iter().map(|c| c.ub).collect();
        let ct = CliqueTable::from_model(&model, &lb, &ub);
        let net = FlowNetwork::from_model(&model, &lb, &ub);
        let multi = MultiNetwork::from_model(&model, &lb);
        let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
        let mut cuts: Vec<(Cut, String)> = Vec::new();
        for x in lp_points(&model, &mut rng) {
            for cut in knapsack_cover_cuts(&model, model.num_constrs(), &x, &lb, &ub, 50) {
                assert!(cut.coefs.iter().map(|&(j, c)| c * x[j]).sum::<f64>() < cut.rhs);
                cuts.push((cut, format!("cover trial {trial}")));
                counts[0] += 1;
            }
            for cut in mir_cuts(&model, &x, &lb, &ub, 50) {
                cuts.push((cut, format!("mir trial {trial}")));
                counts[1] += 1;
            }
            for cut in ct.clique_cuts(&x, 50, None) {
                cuts.push((cut, format!("clique trial {trial}")));
                counts[2] += 1;
            }
            for cut in zerohalf_cuts(&model, model.num_constrs(), &x, &lb, &ub, 50) {
                cuts.push((cut, format!("zerohalf trial {trial}")));
                counts[3] += 1;
            }
            for cut in mixed_cover_cuts(&model, model.num_constrs(), &x, &lb, &ub, 50) {
                cuts.push((cut, format!("mixed cover trial {trial}")));
                counts[6] += 1;
            }
            for cut in flow_cover_cuts(&model, model.num_constrs(), &x, &lb, &ub, 50) {
                cuts.push((cut, format!("flow cover trial {trial}")));
                counts[7] += 1;
            }
            if let Some(mn) = &multi {
                for cut in cutset_mir_cuts(mn, &x, &lb, &ub, &is_int, 8) {
                    cuts.push((cut, format!("cutset trial {trial}")));
                    counts[5] += 1;
                }
            }
            if let Some(net) = &net {
                for round in 0..2 {
                    for cut in dicut_cuts(net, &x, round, 50) {
                        cuts.push((cut, format!("dicut trial {trial}")));
                        counts[4] += 1;
                    }
                }
            }
        }
        assert_all_valid(&model, &cuts);
    }
    eprintln!("cuts checked per family (cover, mir, clique, zerohalf, dicut, cutset, mixed cover, flow cover): {counts:?}");
    // the generators must actually exercise every family
    assert!(counts.iter().all(|&c| c >= 20), "cuts per family {counts:?}");
}

/// GMI cuts from the tableau of a "tree node" LP (integer bounds
/// tightened locally), complemented with the global bounds, must be
/// valid for the whole problem, not just for the node.
#[test]
fn node_gmi_cuts_are_globally_valid() {
    let mut rng = Rng(0x2545f4914f6cdd1d);
    let params = LpParams::default();
    let mut checked = 0usize;
    for trial in 0..700 {
        let mut model = structured_mip(&mut rng, trial % 7).prob;
        for c in &mut model.cols {
            c.obj = rng.int(-9, 9) as f64;
        }
        let data = LpData::from_model_scaled(&model);
        let (m, n) = (data.m, data.n);
        let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
        let (glb, gub) = (data.lb[m..].to_vec(), data.ub[m..].to_vec());
        for _ in 0..3 {
            // local bounds: a few integer columns fixed or restricted
            let (mut lb, mut ub) = (glb.clone(), gub.clone());
            for j in 0..n {
                if is_int[j] && gub[j] - glb[j] >= 1.0 && rng.chance(0.25) {
                    let v = rng.int(glb[j] as i64, gub[j].min(glb[j] + 3.0) as i64) as f64;
                    if rng.chance(0.5) { ub[j] = v } else { lb[j] = v.max(glb[j]) }
                }
            }
            let Ok(res) = crate::lp::solve_lp(&data, &params, Some((&lb, &ub)), None, f64::INFINITY) else { continue };
            if res.status != crate::lp::LpStatus::Optimal {
                continue;
            }
            let mut eng = Engine::new(&data, &params, LuFactor::new(), Some((&lb, &ub)), Some(&res.stat));
            eng.init_tableau();
            let mut clb = data.lb.clone();
            let mut cub = data.ub.clone();
            clb[m..].copy_from_slice(&glb);
            cub[m..].copy_from_slice(&gub);
            let x_model: Vec<f64> = (0..n).map(|j| res.x[m + j] * data.col_scale[j]).collect();
            for cut in gmi_from_engine(&mut eng, &data, &clb, &cub, &is_int, &x_model, 20) {
                assert_valid(&model, &cut, &format!("node gmi trial {trial}"));
                checked += 1;
            }
        }
    }
    eprintln!("node GMI cuts checked: {checked}");
    assert!(checked >= 100, "only {checked} node GMI cuts checked");
}

#[test]
fn tableau_mir_cuts_are_valid() {
    let mut rng = Rng(0x51ed_270b_27a3_e9c5);
    let params = LpParams::default();
    let mut checked = 0usize;
    for trial in 0..1400 {
        let mut model = structured_mip(&mut rng, trial % 7).prob;
        for c in &mut model.cols {
            c.obj = rng.int(-9, 9) as f64;
        }
        let data = LpData::from_model_scaled(&model);
        let (m, n) = (data.m, data.n);
        let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
        let (lb, ub) = (data.lb[m..].to_vec(), data.ub[m..].to_vec());
        let Ok(res) = crate::lp::solve_lp(&data, &params, Some((&lb, &ub)), None, f64::INFINITY) else { continue };
        if res.status != crate::lp::LpStatus::Optimal {
            continue;
        }
        let mut eng = Engine::new(&data, &params, LuFactor::new(), Some((&lb, &ub)), Some(&res.stat));
        eng.init_tableau();
        let x_model: Vec<f64> = (0..n).map(|j| res.x[m + j] * data.col_scale[j]).collect();
        for cut in tmir_from_engine(&mut eng, &data, &data.lb, &data.ub, &is_int, &x_model, 20) {
            assert_valid(&model, &cut, &format!("tableau mir trial {trial}"));
            checked += 1;
        }
    }
    eprintln!("tableau MIR cuts checked: {checked}");
    assert!(checked >= 100, "only {checked} tableau MIR cuts checked");
}

/// As in the root cut loop: rounds of tableau MIR and MIR cuts, each
/// round's cuts added as rows; every cut must be valid for the original
/// model.
#[test]
fn tableau_mir_cuts_over_rounds_are_valid() {
    let mut rng = Rng(0x7f4a_7c15_9e37_79b9);
    let params = LpParams::default();
    let mut checked = 0usize;
    for trial in 0..700 {
        let mut orig = structured_mip(&mut rng, trial % 7).prob;
        for c in &mut orig.cols {
            c.obj = rng.int(-9, 9) as f64;
        }
        let mut work = orig.clone();
        let is_int: Vec<bool> = orig.cols.iter().map(|c| c.integer).collect();
        for round in 0..4 {
            let data = LpData::from_model_scaled(&work);
            let (m, n) = (data.m, data.n);
            let (lb, ub) = (data.lb[m..].to_vec(), data.ub[m..].to_vec());
            let Ok(res) = crate::lp::solve_lp(&data, &params, Some((&lb, &ub)), None, f64::INFINITY) else { break };
            if res.status != crate::lp::LpStatus::Optimal {
                break;
            }
            let mut eng = Engine::new(&data, &params, LuFactor::new(), Some((&lb, &ub)), Some(&res.stat));
            eng.init_tableau();
            let x_model: Vec<f64> = (0..n).map(|j| res.x[m + j] * data.col_scale[j]).collect();
            let lbm: Vec<f64> = (0..n).map(|j| lb[j] * data.col_scale[j]).collect();
            let ubm: Vec<f64> = (0..n).map(|j| ub[j] * data.col_scale[j]).collect();
            let mut cuts = tmir_from_engine(&mut eng, &data, &data.lb, &data.ub, &is_int, &x_model, 20);
            let nt = cuts.len();
            cuts.extend(mir_cuts(&work, &x_model, &lbm, &ubm, 20));
            if cuts.is_empty() {
                break;
            }
            for (k, cut) in cuts.iter().enumerate() {
                let what = if k < nt { "tableau mir" } else { "mir" };
                assert_valid(&orig, cut, &format!("{what} trial {trial} round {round}"));
                checked += 1;
            }
            for cut in cuts {
                let mut e = crate::LinExpr::new();
                for &(j, c) in &cut.coefs {
                    e.add_term(crate::Var(j), c);
                }
                work.add_constr(e, (cut.rhs, f64::INFINITY));
            }
        }
    }
    eprintln!("cuts checked over rounds: {checked}");
}

#[test]
fn gmi_from_engine_respects_concurrent_global_fixing() {
    // Basic integer x0 is fractional when non-basic x1 = 1, x2 = 0.
    // If another thread globally fixes x1 = 0 (clb == cub == 0) after
    // the node LP was solved, gmi_from_engine must shift beta by
    // alpha_1 * (v_1 - 0) so every cut remains valid for the fixed model.
    let mut model = Problem::new(Sense::Minimize);
    let x0 = model.add_int_var(0.0..=10.0, 1.0);
    let x1 = model.add_bin_var(-10.0);
    let x2 = model.add_bin_var(1.0);
    // 2*x0 + x1 + 3*x2 >= 2  => LP opt has x1 = 1, x2 = 0, x0 = 0.5
    model.add_constr(2.0 * x0 + x1 + 3.0 * x2, 2.0..);

    let data = LpData::from_model_scaled(&model);
    let (m, n) = (data.m, data.n);
    let is_int = vec![true; n];
    let (lb, ub) = (data.lb[m..].to_vec(), data.ub[m..].to_vec());
    let params = LpParams::default();
    let res = crate::lp::solve_lp(&data, &params, Some((&lb, &ub)), None, f64::INFINITY).unwrap();
    assert_eq!(res.status, crate::lp::LpStatus::Optimal);
    let mut eng = Engine::new(&data, &params, LuFactor::new(), Some((&lb, &ub)), Some(&res.stat));
    eng.init_tableau();

    // Simulate concurrent global fixing of x1 = 0 (while eng still has x1 = 1).
    let mut clb = data.lb.clone();
    let mut cub = data.ub.clone();
    clb[m + x1.index()] = 0.0;
    cub[m + x1.index()] = 0.0;

    let mut fixed_model = model.clone();
    fixed_model.cols[x1.index()].lb = 0.0;
    fixed_model.cols[x1.index()].ub = 0.0;

    let x_model: Vec<f64> = (0..n).map(|j| res.x[m + j] * data.col_scale[j]).collect();
    for cut in gmi_from_engine(&mut eng, &data, &clb, &cub, &is_int, &x_model, 10) {
        assert_valid(&fixed_model, &cut, "concurrent global fixing GMI");
    }
}

#[test]
fn gmi_strengthens_integer_row_slacks() {
    // Pure-integer model whose optimal basis has a fractional basic integer
    // variable and a non-basic integer-coefficient row slack with |a| > 1
    // in the tableau row:
    //   min -x0 - x1
    //   s.t. 2*x0 + 2*x1 <= 3   (slack s0 = 3 - 2*x0 - 2*x1 in Z_+)
    //        x0 <= 1, x1 <= 2, x0, x1 in Z_+
    // Actually let's use a 2-row system where the slack's tableau coefficient
    // has |a| >= 1 so continuous-slack GMI and integer-slack GMI strictly
    // differ:
    //   min -3*x0 - x1
    //   s.t. 2*x0 + x1 <= 3   (row 0: s0 = 3 - 2*x0 - x1 in Z_+)
    //        x0 + 2*x1 <= 3   (row 1: s1 = 3 - x0 - 2*x1 in Z_+)
    // LP opt: x0 = 1, x1 = 1 is integral; shift RHS to 2 and 1:
    //   2*x0 + x1 <= 2, x0 + 2*x1 <= 2 => x0 = 2/3, x1 = 2/3.
    //   Tableau row for x0: x0 + (2/3) s0 - (1/3) s1 = 2/3 (f0 = 2/3).
    //   For s1: a = -1/3.
    //     Continuous GMI: gamma(s1) = (1/3) / (1/3) = 1.0
    //     Integer GMI: fk = 2/3 <= f0 = 2/3 => gamma(s1) = (2/3) / (2/3) = 1.0 (same here).
    //   Now scale row 0 to: 3*x0 + x1 <= 4, x0 + 3*x1 <= 4 => x0 = x1 = 1 (int).
    //   Use 3*x0 + 2*x1 <= 4, 2*x0 + 3*x1 <= 4 => x0 = x1 = 4/5 = 0.8 (f0 = 0.8).
    //   Inverse of [[3,2],[2,3]] is (1/5)[[3,-2],[-2,3]], so:
    //     x0 + (3/5) s0 - (2/5) s1 = 4/5.
    //   For s1 (a = -0.4):
    //     Continuous GMI: gamma(s1) = 0.4 / (1 - 0.8) = 2.0
    //     Integer GMI: fk = 0.6 <= f0 = 0.8 => gamma(s1) = 0.6 / 0.8 = 0.75 (strictly stronger!)
    let mut model = Problem::new(Sense::Minimize);
    let x0 = model.add_int_var(0.0..=10.0, -1.0);
    let x1 = model.add_int_var(0.0..=10.0, -1.0);
    model.add_constr(3.0 * x0 + 2.0 * x1, ..=4.0);
    model.add_constr(2.0 * x0 + 3.0 * x1, ..=4.0);

    // Also test a scaled version (a large-coefficient row forces pow2 row scaling).
    let mut scaled_model = model.clone();
    scaled_model.add_constr(1024.0 * x0 + 1024.0 * x1, ..=10240.0);

    for (label, prob, check_strict) in [("unscaled", &model, true), ("scaled", &scaled_model, false)] {
        let data = LpData::from_model_scaled(prob);
        let (m, n) = (data.m, data.n);
        let is_int = vec![true; n];
        let (lb, ub) = (data.lb[m..].to_vec(), data.ub[m..].to_vec());
        let params = LpParams::default();
        let res = crate::lp::solve_lp(&data, &params, Some((&lb, &ub)), None, f64::INFINITY).unwrap();
        assert_eq!(res.status, crate::lp::LpStatus::Optimal);
        let mut eng = Engine::new(&data, &params, LuFactor::new(), Some((&lb, &ub)), Some(&res.stat));
        eng.init_tableau();
        let x_model: Vec<f64> = (0..n).map(|j| res.x[m + j] * data.col_scale[j]).collect();
        let cuts = gmi_from_engine(&mut eng, &data, &data.lb, &data.ub, &is_int, &x_model, 10);
        assert!(!cuts.is_empty(), "{label}: expected GMI cuts");
        eng.set_deadline(Some(crate::time::Instant::now()));
        assert!(gmi_from_engine(&mut eng, &data, &data.lb, &data.ub, &is_int, &x_model, 10).is_empty());
        for cut in &cuts {
            assert_valid(prob, cut, label);
            if check_strict {
                // With integer-slack strengthening, the cut on x0+x1 <= 1 is
                // -0.75*(3x0+2x1-4) + ... => tight at (1,0) and (0,1):
                // Specifically, (3/5)/0.8 = 0.75 on s0 and 0.6/0.8 = 0.75 on s1:
                // 0.75*(4 - 3x0 - 2x1) + 0.75*(4 - 2x0 - 3x1) >= 1
                // => 6 - 3.75*(x0 + x1) >= 1 => x0 + x1 <= 4/3 (cut off (0.8, 0.8) = 1.6,
                // whereas continuous slack gives 0.75 s0 + 2.0 s1 >= 1 => 6.25 x0 + 7.5 x1 <= 10,
                // which is strictly weaker at (0.8, 0.8) and (1, 0)).
                let lhs_10: f64 = cut.coefs.iter().map(|&(j, c)| c * if j == 0 { 1.0 } else { 0.0 }).sum();
                let lhs_01: f64 = cut.coefs.iter().map(|&(j, c)| c * if j == 1 { 1.0 } else { 0.0 }).sum();
                assert!(lhs_10 >= cut.rhs - 1e-9 && lhs_01 >= cut.rhs - 1e-9);
                // Strictly stronger than continuous-slack GMI: check violation of (0.8, 0.8)
                // and that the two coefficients have equal magnitude (symmetric strengthened cut).
                assert_eq!(cut.coefs.len(), 2);
                assert!(
                    (cut.coefs[0].1 - cut.coefs[1].1).abs() < 1e-9,
                    "expected symmetric strengthened cut, got {:?}",
                    cut.coefs
                );
            }
        }
    }
}

#[test]
fn zerohalf_odd_bound_parity_and_continuous_relaxation() {
    // 1) Odd-bound parity: x0 = 1 (ub = 1, odd), x1 = x2 = x3 = 0.5.
    //    Row 0: x0 + x1 + x2 <= 2  (even RHS, but adding x0 <= 1 makes RHS = 3 odd!)
    //    Row 1: x1 + x3 <= 1
    //    Row 2: x2 + x3 <= 1
    //    Sum of all 3 rows + (x0 <= 1): 2x0 + 2x1 + 2x2 + 2x3 <= 5 => x0+x1+x2+x3 <= 2
    //    Violated at (1, 0.5, 0.5, 0.5) where sum = 2.5 > 2.
    let mut m1 = Model::new(Sense::Maximize);
    let x0 = m1.add_bin_var(1.0);
    let x1 = m1.add_bin_var(1.0);
    let x2 = m1.add_bin_var(1.0);
    let x3 = m1.add_bin_var(1.0);
    m1.add_constr(x0 + x1 + x2, ..=2.0);
    m1.add_constr(x1 + x3, ..=1.0);
    m1.add_constr(x2 + x3, ..=1.0);
    let x = [1.0, 0.5, 0.5, 0.5];
    let lb = [0.0; 4];
    let ub = [1.0; 4];
    let cuts1 = zerohalf_cuts(&m1.prob, 3, &x, &lb, &ub, 10);
    assert!(!cuts1.is_empty(), "expected zero-half cut using odd-bound parity");
    for c in &cuts1 {
        assert_valid(&m1.prob, c, "zerohalf odd-bound parity");
    }

    // 2) Continuous variable relaxed to its lower bound (s >= 0, s = 0):
    //    x0 + x1 + s <= 1, x1 + x2 <= 1, x0 + x2 <= 1 at (0.5, 0.5, 0.5, s=0).
    let mut m2 = Model::new(Sense::Maximize);
    let a = m2.add_bin_var(1.0);
    let b = m2.add_bin_var(1.0);
    let c = m2.add_bin_var(1.0);
    let s = m2.add_var(0.0.., 0.0);
    m2.add_constr(a + b + s, ..=1.0);
    m2.add_constr(b + c, ..=1.0);
    m2.add_constr(a + c, ..=1.0);
    let x2 = [0.5, 0.5, 0.5, 0.0];
    let lb2 = [0.0, 0.0, 0.0, 0.0];
    let ub2 = [1.0, 1.0, 1.0, f64::INFINITY];
    let cuts2 = zerohalf_cuts(&m2.prob, 3, &x2, &lb2, &ub2, 10);
    assert!(!cuts2.is_empty(), "expected zero-half cut after continuous relaxation");
    for cut in &cuts2 {
        assert_valid(&m2.prob, cut, "zerohalf continuous relaxation");
    }
}

#[test]
fn expired_clique_search_skips_violated_cliques() {
    let mut ct = CliqueTable::new(3);
    ct.add(vec![0, 2, 4]);
    let x = [0.5; 3];
    assert_eq!(ct.clique_cuts(&x, 50, None).len(), 1);
    assert!(ct.clique_cuts(&x, 50, Some(crate::time::Instant::now())).is_empty());
}
