use super::*;
use crate::{LinExpr, Model, Options, Outcome, Sense, Var};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
}

fn detect(m: &Model) -> Option<Symmetry> {
    Symmetry::detect(&m.prob, Instant::now() + Duration::from_secs(30), u64::MAX)
}

/// Independent check on the model data: the vertex permutation maps
/// columns to columns and rows to rows, preserving everything (rows with
/// only a lower side compared in negated form).
fn check_automorphism(m: &Model, p: &[u32]) {
    let m = &m.prob;
    let n = m.num_vars();
    let rows = m.num_constrs();
    let norm = |i: usize| -> (f64, f64, f64) {
        let r = &m.rows[i];
        if r.ub == f64::INFINITY && r.lb > f64::NEG_INFINITY { (-1.0, -r.ub, -r.lb) } else { (1.0, r.lb, r.ub) }
    };
    let mut seen = vec![false; n + rows];
    for v in 0..n + rows {
        let w = p[v] as usize;
        assert!(!seen[w], "not a bijection");
        seen[w] = true;
        assert_eq!(v < n, w < n, "column mapped to a row");
    }
    for j in 0..n {
        let (a, b) = (&m.cols[j], &m.cols[p[j] as usize]);
        assert!(a.lb == b.lb && a.ub == b.ub && a.obj == b.obj && a.integer == b.integer);
    }
    for i in 0..rows {
        let pi = p[n + i] as usize - n;
        let (s1, l1, u1) = norm(i);
        let (s2, l2, u2) = norm(pi);
        assert!(l1 == l2 && u1 == u2, "row sides differ");
        for j in 0..n {
            let a = s1 * m.coef(crate::Constr(i), Var(j));
            let b = s2 * m.coef(crate::Constr(pi), Var(p[j] as usize));
            assert_eq!(a, b, "coefficient not preserved");
        }
    }
}

/// Bin packing with groups of identical bins: `y_b` opens bin `b`,
/// `x_ib` puts item `i` into it.
fn bin_packing(rng: &mut Rng, items: usize, groups: &[(usize, f64, f64)]) -> (Model, Vec<Vec<Var>>) {
    let mut m = Model::new(Sense::Minimize);
    // distinct sizes: no item symmetry
    let sizes: Vec<f64> = (0..items).map(|i| (i + 1) as f64 + rng.int(0, 1) as f64 * 0.5).collect();
    let mut x: Vec<Vec<Var>> = vec![Vec::new(); items];
    let mut ys = Vec::new();
    for &(count, cap, cost) in groups {
        for _ in 0..count {
            let y = m.add_bin_var(cost);
            let mut e = LinExpr::new();
            for i in 0..items {
                let v = m.add_bin_var(0.0);
                x[i].push(v);
                e.add_term(v, sizes[i]);
            }
            e.add_term(y, -cap);
            m.add_constr(e, ..=0.0);
            ys.push(y);
        }
    }
    for row in &x {
        let mut e = LinExpr::new();
        for &v in row {
            e.add_term(v, 1.0);
        }
        m.add_constr(e, 1.0);
    }
    (m, x)
}

#[test]
fn identical_bins_give_orbitopes() {
    let mut rng = Rng(7);
    let (m, _) = bin_packing(&mut rng, 5, &[(3, 8.0, 3.0), (2, 10.0, 4.0)]);
    let s = detect(&m).expect("symmetry");
    for p in &s.vertex_generators {
        check_automorphism(&m, p);
    }
    // S_3 x S_2: 2 + 1 generators, both groups found as orbitopes
    assert_eq!(s.stats.generators, 3, "{:?}", s.stats);
    let mut orbs = s.stats.orbitopes.clone();
    orbs.sort();
    assert_eq!(orbs, vec![(5, 2, true), (5, 3, true)]);
    for p in &s.vertex_generators {
        check_automorphism(&m, p);
    }
}

#[test]
fn generators_are_automorphisms_on_random_permuted_copies() {
    // copies of a random block, with columns and rows inserted in random
    // order, plus a linking row: the copies are interchangeable
    let mut rng = Rng(99);
    let mut detected = 0;
    for trial in 0..60 {
        let copies = rng.int(2, 4) as usize;
        let (nc, nr) = (rng.int(2, 5) as usize, rng.int(1, 3) as usize);
        let block: Vec<Vec<f64>> = (0..nr).map(|_| (0..nc).map(|_| rng.int(-2, 3) as f64).collect()).collect();
        let cost: Vec<f64> = (0..nc).map(|_| rng.int(-3, 3) as f64).collect();
        let mut m = Model::new(Sense::Minimize);
        // columns of all copies, shuffled
        let mut order: Vec<(usize, usize)> = (0..copies).flat_map(|c| (0..nc).map(move |j| (c, j))).collect();
        for k in (1..order.len()).rev() {
            let r = rng.int(0, k as i64) as usize;
            order.swap(k, r);
        }
        let mut var = vec![vec![Var(0); nc]; copies];
        for &(c, j) in &order {
            var[c][j] = m.add_bin_var(cost[j]);
        }
        let mut rows: Vec<(usize, usize)> = (0..copies).flat_map(|c| (0..nr).map(move |i| (c, i))).collect();
        for k in (1..rows.len()).rev() {
            let r = rng.int(0, k as i64) as usize;
            rows.swap(k, r);
        }
        for &(c, i) in &rows {
            let mut e = LinExpr::new();
            for j in 0..nc {
                if block[i][j] != 0.0 {
                    e.add_term(var[c][j], block[i][j]);
                }
            }
            m.add_constr(e, ..=1.0);
        }
        let mut e = LinExpr::new();
        for c in 0..copies {
            e.add_term(var[c][0], 1.0);
        }
        m.add_constr(e, 1.0..);
        let Some(s) = detect(&m) else { continue };
        detected += 1;
        assert!(!s.vertex_generators.is_empty(), "trial {trial}");
        for p in &s.vertex_generators {
            check_automorphism(&m, p);
        }
        // propagation never cuts off all optima
        let on = m.solve(&Options { mip_gap: 0.0, cuts: trial % 2 == 0, ..Options::default() }).unwrap();
        let off = m.solve(&Options { mip_gap: 0.0, symmetry: false, ..Options::default() }).unwrap();
        match (on, off) {
            (Outcome::Optimal(a), Outcome::Optimal(b)) => {
                assert!((a.objective() - b.objective()).abs() < 1e-6, "trial {trial}")
            }
            (Outcome::Infeasible, Outcome::Infeasible) => {}
            (a, b) => panic!("trial {trial}: {a:?} vs {b:?}"),
        }
    }
    assert!(detected >= 30, "symmetry found in only {detected} of 60 models");
}

/// Debug check on a real instance: the lexicographically sorted image
/// of a known optimal solution passes the propagation.
#[test]
#[ignore]
fn known_optimum_survives_propagation() {
    let dir = std::env::var("SYM_CHECK").unwrap();
    let text = std::fs::read_to_string(format!("{dir}/neos.mps")).unwrap();
    let m = crate::io::mps::parse(&text, crate::io::MpsFormat::Free).unwrap();
    let sol = std::fs::read_to_string(format!("{dir}/neos.sol")).unwrap();
    let mut x = vec![0.0; m.num_vars()];
    for line in sol.lines() {
        let mut it = line.split_whitespace();
        if let (Some(name), Some(v), None) = (it.next(), it.next(), it.next())
            && let (Some(var), Ok(v)) = (m.var_by_name(name), v.parse::<f64>())
        {
            x[var.index()] = v;
        }
    }
    let s = detect(&m).unwrap();
    eprintln!("{:?}", s.stats);
    for (k, xm) in s.orbitope_matrices.iter().enumerate() {
        let pk = &s.packing[k];
        let q = xm[0].len();
        let first: Vec<usize> = (0..q).map(|j| (0..pk.len()).find(|&i| x[pk[i][j]] > 0.5).unwrap_or(usize::MAX)).collect();
        let mut perm: Vec<usize> = (0..q).collect();
        perm.sort_by_key(|&j| first[j]);
        let old = x.clone();
        for row in xm {
            for c in 0..q {
                x[row[c]] = old[row[perm[c]]];
            }
        }
    }
    let act = m.eval_activities(&x);
    for c in m.constrs() {
        let (l, u) = m.constr_bounds(c);
        assert!(act[c.index()] >= l - 1e-6 && act[c.index()] <= u + 1e-6, "row {}", c.index());
    }
    eprintln!("objective {}", m.eval_objective(&x));
    let mut lb: Vec<f64> = m.prob.cols.iter().map(|c| c.lb).collect();
    let mut ub: Vec<f64> = m.prob.cols.iter().map(|c| c.ub).collect();
    for j in 0..m.num_vars() {
        if is_binary(&m.prob, j) {
            lb[j] = x[j].round();
            ub[j] = x[j].round();
        }
    }
    assert!(s.propagate(&mut lb, &mut ub).is_some(), "canonical optimum cut off");
    for (j, l, u) in s.root_fixings(&m.prob) {
        assert!(x[j] >= l - 1e-9 && x[j] <= u + 1e-9, "root fixing cuts it off");
    }
}

/// Timing comparison on a larger bin packing model (manual).
#[test]
#[ignore]
fn bin_packing_timing() {
    let mut rng = Rng(3);
    let items: usize = std::env::var("ITEMS").ok().and_then(|v| v.parse().ok()).unwrap_or(14);
    let bins: usize = std::env::var("BINS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let mut m = Model::new(Sense::Minimize);
    let sizes: Vec<f64> = (0..items).map(|_| rng.int(20, 60) as f64).collect();
    let mut x = vec![Vec::new(); items];
    for _ in 0..bins {
        let y = m.add_bin_var(1.0);
        let mut e = LinExpr::new();
        for i in 0..items {
            let v = m.add_bin_var(0.0);
            x[i].push(v);
            e.add_term(v, sizes[i]);
        }
        e.add_term(y, -100.0);
        m.add_constr(e, ..=0.0);
    }
    for row in &x {
        let mut e = LinExpr::new();
        for &v in row {
            e.add_term(v, 1.0);
        }
        m.add_constr(e, 1.0);
    }
    for sym in [true, false] {
        let t = Instant::now();
        let o = m.solve(&Options { symmetry: sym, time_limit: Some(Duration::from_secs(60)), ..Options::default() }).unwrap();
        let s = o.solution().map(|s| (s.objective(), s.stats().nodes));
        eprintln!("symmetry {sym}: {:?} {s:?} {:.2?}", o.is_optimal(), t.elapsed());
    }
}

#[test]
fn asymmetric_model_has_no_generators() {
    let mut m = Model::new(Sense::Minimize);
    let v: Vec<Var> = (0..5).map(|k| m.add_bin_var(k as f64)).collect();
    m.add_constr(v[0] + v[1] + v[2] + v[3] + v[4], 2.0..);
    assert!(detect(&m).is_none());
}

#[test]
fn lex_propagation_is_sound() {
    // exhaustive check on 3 pairs over 4 binaries (shared variables)
    let pairs = [(0, 1), (2, 3), (1, 0)];
    for mask in 0..81u32 {
        // each var: 0 = fixed 0, 1 = fixed 1, 2 = free
        let mut lb = vec![0.0; 4];
        let mut ub = vec![1.0; 4];
        let mut mm = mask;
        for v in 0..4 {
            match mm % 3 {
                0 => ub[v] = 0.0,
                1 => lb[v] = 1.0,
                _ => {}
            }
            mm /= 3;
        }
        let lex_ok = |x: &[f64]| {
            for &(a, b) in &pairs {
                if x[a] > x[b] {
                    return true;
                }
                if x[a] < x[b] {
                    return false;
                }
            }
            true
        };
        let feasible = |lb: &[f64], ub: &[f64]| {
            (0..16u32)
                .filter(|bits| {
                    let x: Vec<f64> = (0..4).map(|v| ((bits >> v) & 1) as f64).collect();
                    (0..4).all(|v| x[v] >= lb[v] && x[v] <= ub[v]) && lex_ok(&x)
                })
                .collect::<Vec<_>>()
        };
        let before = feasible(&lb, &ub);
        let (mut l2, mut u2) = (lb.clone(), ub.clone());
        match propagate_lex(&pairs, &mut l2, &mut u2) {
            None => assert!(before.is_empty(), "mask {mask}"),
            Some(_) => assert_eq!(before, feasible(&l2, &u2), "mask {mask}"),
        }
    }
}

#[test]
fn packing_propagation_is_sound() {
    // 3 x 3 matrix, all bound patterns on a random subset
    let x: Vec<Vec<usize>> = (0..3).map(|i| (0..3).map(|j| 3 * i + j).collect()).collect();
    let mut rng = Rng(5);
    for _ in 0..3000 {
        let mut lb = vec![0.0; 9];
        let mut ub = vec![1.0; 9];
        for v in 0..9 {
            match rng.int(0, 4) {
                0 => ub[v] = 0.0,
                1 => lb[v] = 1.0,
                _ => {}
            }
        }
        let ok = |z: &[f64]| {
            // packing rows and strictly increasing first ones
            if (0..3).any(|i| z[3 * i] + z[3 * i + 1] + z[3 * i + 2] > 1.0) {
                return false;
            }
            let first: Vec<usize> = (0..3).map(|j| (0..3).find(|&i| z[3 * i + j] > 0.5).unwrap_or(3)).collect();
            (1..3).all(|j| first[j] == 3 || first[j - 1] < first[j])
        };
        let feasible = |lb: &[f64], ub: &[f64]| {
            (0..512u32)
                .filter(|b| {
                    let z: Vec<f64> = (0..9).map(|v| ((b >> v) & 1) as f64).collect();
                    (0..9).all(|v| z[v] >= lb[v] && z[v] <= ub[v]) && ok(&z)
                })
                .collect::<Vec<_>>()
        };
        let before = feasible(&lb, &ub);
        let (mut l2, mut u2) = (lb.clone(), ub.clone());
        match propagate_packing(&x, &mut l2, &mut u2) {
            None => assert!(before.is_empty()),
            Some(_) => assert_eq!(before, feasible(&l2, &u2)),
        }
    }
}

#[test]
fn sci_cuts_are_valid_and_separate_fractional_orbitope() {
    // 4 x 3 packing orbitope: every separated SCI must be satisfied by all
    // valid canonical matrices, and must separate uniform fractional points.
    let p = 4;
    let q = 3;
    let mat: Vec<Vec<usize>> = (0..p).map(|i| (0..q).map(|j| q * i + j).collect()).collect();
    let mut valid_pts: Vec<Vec<f64>> = Vec::new();
    for bits in 0..(1u32 << (p * q)) {
        let z: Vec<f64> = (0..p * q).map(|v| ((bits >> v) & 1) as f64).collect();
        if (0..p).any(|i| (0..q).map(|j| z[mat[i][j]]).sum::<f64>() > 1.0) {
            continue;
        }
        let first: Vec<usize> = (0..q).map(|j| (0..p).find(|&i| z[mat[i][j]] > 0.5).unwrap_or(p)).collect();
        if (1..q).all(|j| first[j] == p || first[j - 1] < first[j]) {
            valid_pts.push(z);
        }
    }
    // Fractional point satisfying all packing rows and upper-triangle zeros
    // (`x[i][j] = 0` for `j > i`), e.g. `x[0][0] = 0.2`, `x[1][1] = 0.5`,
    // `x[2][2] = 0.6`, which violates `x[0][0] >= x[1][1]` and SCIs.
    let mut x = vec![0.0; p * q];
    x[mat[0][0]] = 0.2;
    x[mat[1][0]] = 0.2;
    x[mat[1][1]] = 0.5;
    x[mat[2][1]] = 0.2;
    x[mat[2][2]] = 0.6;
    x[mat[3][2]] = 0.8;
    let mut cuts = Vec::new();
    separate_sci(&mat, &x, &mut cuts);
    assert!(!cuts.is_empty(), "expected violated SCI cuts on fractional packing point");
    // Also test random fractional points in [0, 1]
    let mut rng = Rng(12345);
    for _ in 0..100 {
        let xr: Vec<f64> = (0..p * q).map(|_| (rng.int(0, 100) as f64) / 100.0).collect();
        separate_sci(&mat, &xr, &mut cuts);
    }
    for cut in &cuts {
        for z in &valid_pts {
            let lhs: f64 = cut.coefs.iter().map(|&(col, a)| a * z[col]).sum();
            assert!(lhs >= cut.rhs - 1e-9, "SCI cut {:?} >= {} violated by valid point {:?}", cut.coefs, cut.rhs, z);
        }
    }
}

#[test]
fn symresack_cuts_are_valid_and_separate() {
    // Cyclic generator with shared variables: (0, 1), (1, 2), (2, 0)
    let pairs = [(0, 1), (1, 2), (2, 0)];
    let lex_ok = |z: &[f64]| {
        for &(a, b) in &pairs {
            if z[a] > z[b] {
                return true;
            }
            if z[a] < z[b] {
                return false;
            }
        }
        true
    };
    let valid_pts: Vec<Vec<f64>> =
        (0..8u32).map(|b| (0..3).map(|v| ((b >> v) & 1) as f64).collect::<Vec<_>>()).filter(|z| lex_ok(z)).collect();
    let mut cuts = Vec::new();
    let mut rng = Rng(777);
    for _ in 0..200 {
        let x: Vec<f64> = (0..3).map(|_| (rng.int(0, 100) as f64) / 100.0).collect();
        separate_symresack(&pairs, &x, &mut cuts);
    }
    assert!(!cuts.is_empty(), "expected violated symresack cuts");
    for cut in &cuts {
        for z in &valid_pts {
            let lhs: f64 = cut.coefs.iter().map(|&(col, a)| a * z[col]).sum();
            assert!(lhs >= cut.rhs - 1e-9, "symresack cut {:?} >= {} violated by {:?}", cut.coefs, cut.rhs, z);
        }
    }
}

#[test]
fn general_integer_lex_propagation_is_sound() {
    // Exhaustive check on 2 pairs over 4 general integers in {-1, 0, 1}
    let pairs = [(0, 1), (2, 3)];
    let mut rng = Rng(42);
    for _ in 0..2000 {
        let mut lb = vec![-1.0; 4];
        let mut ub = vec![1.0; 4];
        for v in 0..4 {
            let a = rng.int(-1, 1) as f64;
            let b = rng.int(-1, 1) as f64;
            lb[v] = a.min(b);
            ub[v] = a.max(b);
        }
        let lex_ok = |x: &[f64]| {
            for &(a, b) in &pairs {
                if x[a] > x[b] {
                    return true;
                }
                if x[a] < x[b] {
                    return false;
                }
            }
            true
        };
        let feasible = |lb: &[f64], ub: &[f64]| {
            let mut pts = Vec::new();
            for a in -1..=1 {
                for b in -1..=1 {
                    for c in -1..=1 {
                        for d in -1..=1 {
                            let x = [a as f64, b as f64, c as f64, d as f64];
                            if (0..4).all(|v| x[v] >= lb[v] && x[v] <= ub[v]) && lex_ok(&x) {
                                pts.push(x);
                            }
                        }
                    }
                }
            }
            pts
        };
        let before = feasible(&lb, &ub);
        let (mut l2, mut u2) = (lb.clone(), ub.clone());
        match propagate_lex(&pairs, &mut l2, &mut u2) {
            None => assert!(before.is_empty()),
            Some(_) => assert_eq!(before, feasible(&l2, &u2)),
        }
    }
}

#[test]
fn dynamic_orbital_fixing_is_sound_on_cyclic_models() {
    // Directed cycle C_k symmetry (pure cyclic rotations, no transpositions ->
    // no orbitope -> handled by DynamicComp orbital fixing).
    let mut rng = Rng(31415);
    let mut dyn_seen = 0;
    for trial in 0..30 {
        let k = rng.int(4, 6) as usize;
        let mut m = Model::new(Sense::Minimize);
        let x: Vec<Var> = (0..k).map(|_| m.add_bin_var(rng.int(-2, 3) as f64)).collect();
        // Same cost on all variables in the cycle
        let c0 = m.obj(x[0]);
        for j in 1..k {
            m.set_obj(x[j], c0);
        }
        // Asymmetric directed edge weights around the cycle break reflections,
        // leaving only cyclic rotations C_k.
        let w0 = rng.int(1, 3) as f64;
        let w1 = w0 + 1.0;
        let rhs = rng.int(1, 3) as f64;
        for i in 0..k {
            let mut e = LinExpr::new();
            e.add_term(x[i], w0);
            e.add_term(x[(i + 1) % k], w1);
            m.add_constr(e, rhs..);
        }
        // Add a symmetric cardinality constraint
        let mut e = LinExpr::new();
        for &v in &x {
            e.add_term(v, 1.0);
        }
        m.add_constr(e, ..=(k as f64 - 1.0));
        if let Some(s) = detect(&m)
            && s.stats.dynamic_components > 0
        {
            dyn_seen += 1;
        }
        let on = m.solve(&Options { mip_gap: 0.0, cuts: trial % 2 == 0, ..Options::default() }).unwrap();
        let off = m.solve(&Options { mip_gap: 0.0, symmetry: false, ..Options::default() }).unwrap();
        match (on, off) {
            (Outcome::Optimal(a), Outcome::Optimal(b)) => {
                assert!((a.objective() - b.objective()).abs() < 1e-6, "trial {trial}: {} vs {}", a.objective(), b.objective());
            }
            (Outcome::Infeasible, Outcome::Infeasible) => {}
            (a, b) => panic!("trial {trial}: {a:?} vs {b:?}"),
        }
    }
    assert!(dyn_seen >= 20, "expected dynamic orbital fixing on cyclic models, got {dyn_seen}");
}

#[test]
fn dyn_orbitope_is_sound_on_non_packing_and_multi_component_models() {
    // Part 1: non-packing S_q orbitopes (q >= 3) with continuous overflow vars
    let mut rng = Rng(271828);
    let mut dyn_nonpack = 0;
    for trial in 0..20 {
        let q = rng.int(3, 4) as usize;
        let p = rng.int(2, 3) as usize;
        let mut m = Model::new(Sense::Minimize);
        let mut x = vec![vec![Var(0); q]; p];
        let costs: Vec<f64> = (0..p).map(|_| rng.int(-3, 4) as f64).collect();
        for i in 0..p {
            for c in 0..q {
                x[i][c] = m.add_bin_var(costs[i]);
            }
        }
        let u: Vec<Var> = (0..q).map(|_| m.add_var(0.0.., 2.0)).collect();
        // Per-column capacity with continuous overflow u_c
        let w: Vec<f64> = (0..p).map(|_| rng.int(1, 5) as f64).collect();
        let cap = rng.int(2, 6) as f64;
        for c in 0..q {
            let mut e = LinExpr::new();
            for i in 0..p {
                e.add_term(x[i][c], w[i]);
            }
            e.add_term(u[c], -1.0);
            m.add_constr(e, ..=cap);
        }
        // Covering (non-packing) row constraints: sum_c x[i, c] >= rhs_i
        for i in 0..p {
            let mut e = LinExpr::new();
            for c in 0..q {
                e.add_term(x[i][c], 1.0);
            }
            let rhs = rng.int(1, (q - 1) as i64) as f64;
            m.add_constr(e, rhs..);
        }
        if let Some(s) = detect(&m)
            && !s.dyn_orbitopes.is_empty()
        {
            dyn_nonpack += 1;
        }
        let on = m.solve(&Options { mip_gap: 0.0, cuts: trial % 2 == 0, ..Options::default() }).unwrap();
        let off = m.solve(&Options { mip_gap: 0.0, symmetry: false, ..Options::default() }).unwrap();
        match (on, off) {
            (Outcome::Optimal(a), Outcome::Optimal(b)) => {
                assert!(
                    (a.objective() - b.objective()).abs() < 1e-6,
                    "non-packing trial {trial}: {} vs {}",
                    a.objective(),
                    b.objective()
                );
            }
            (Outcome::Infeasible, Outcome::Infeasible) => {}
            (a, b) => panic!("non-packing trial {trial}: {a:?} vs {b:?}"),
        }
    }
    assert!(dyn_nonpack >= 15, "expected DynOrbitope on non-packing S_q models, got {dyn_nonpack}");

    // Part 2: multi-component packing orbitopes (2 disjoint bin groups)
    let mut dyn_multi = 0;
    for trial in 0..15 {
        let items = 5usize;
        let mut m = Model::new(Sense::Minimize);
        // 3 bins of capacity A + 3 bins of capacity B (different costs -> 2 components)
        let bins = 6usize;
        let mut x = vec![vec![Var(0); bins]; items];
        for i in 0..items {
            for b in 0..bins {
                let cost = if b < 3 { 1.0 } else { 2.0 };
                x[i][b] = m.add_bin_var(cost * (1 + (i % 3)) as f64);
            }
        }
        let sizes: Vec<f64> = (0..items).map(|_| rng.int(2, 5) as f64).collect();
        for b in 0..bins {
            let cap = if b < 3 { 5.0 } else { 7.0 };
            let mut e = LinExpr::new();
            for i in 0..items {
                e.add_term(x[i][b], sizes[i]);
            }
            m.add_constr(e, ..=cap);
        }
        for i in 0..items {
            let mut e = LinExpr::new();
            for b in 0..bins {
                e.add_term(x[i][b], 1.0);
            }
            m.add_constr(e, 1.0);
        }
        if let Some(s) = detect(&m)
            && s.dyn_orbitopes.len() >= 2
        {
            dyn_multi += 1;
        }
        let on = m.solve(&Options { mip_gap: 0.0, cuts: trial % 2 == 0, ..Options::default() }).unwrap();
        let off = m.solve(&Options { mip_gap: 0.0, symmetry: false, ..Options::default() }).unwrap();
        match (on, off) {
            (Outcome::Optimal(a), Outcome::Optimal(b)) => {
                assert!(
                    (a.objective() - b.objective()).abs() < 1e-6,
                    "multi-comp trial {trial}: {} vs {}",
                    a.objective(),
                    b.objective()
                );
            }
            (Outcome::Infeasible, Outcome::Infeasible) => {}
            (a, b) => panic!("multi-comp trial {trial}: {a:?} vs {b:?}"),
        }
    }
    assert!(dyn_multi >= 10, "expected >= 2 DynOrbitopes on multi-component models, got {dyn_multi}");
}
