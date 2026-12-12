use self::cuts::tests::Rng;
use super::propagate::{Reason, resolve};
use super::*;
use crate::{LinExpr, Model, Sense};

/// Small pure-integer models with enough search to learn from:
/// multi-row knapsacks and covering rows over binaries and small
/// general integers, with conflicting objectives.
fn model(rng: &mut Rng) -> Model {
    let mut m = Model::new(if rng.chance(0.5) { Sense::Minimize } else { Sense::Maximize });
    // binaries, or general integers with domains up to 9 (fewer columns)
    // binaries and small integers; or a few general integers with wide
    // domains, so that branching splits the same domain repeatedly
    let deep = rng.chance(0.3);
    let wide = !deep && rng.chance(0.5);
    let n = if deep {
        3
    } else if wide {
        rng.int(4, 6)
    } else {
        rng.int(10, 15)
    } as usize;
    let v: Vec<crate::Var> = (0..n)
        .map(|_| {
            let obj = rng.int(-20, 20) as f64;
            if deep {
                m.add_int_var((0.0, rng.int(25, 45) as f64), obj)
            } else if wide && rng.chance(0.8) {
                m.add_int_var((rng.int(-4, 0) as f64, rng.int(3, 7) as f64), obj)
            } else if rng.chance(0.75) {
                m.add_bin_var(obj)
            } else {
                m.add_int_var((0.0, rng.int(1, 2) as f64), obj)
            }
        })
        .collect();
    for _ in 0..rng.int(3, 8) {
        let mut e = LinExpr::new();
        let mut tot = 0.0;
        for &x in &v {
            if rng.chance(0.6) {
                let a = rng.int(-6, 15) as f64;
                if a != 0.0 {
                    e.add_term(x, a);
                    tot += a.abs();
                }
            }
        }
        let b = (tot * if deep { 20.0 } else { 1.0 } * rng.range(0.15, 0.6)).round();
        match rng.int(0, 3) {
            0 => m.add_constr(e, b..),
            1 => m.add_constr(e, (b - 4.0)..=b),
            _ => m.add_constr(e, ..=b),
        };
    }
    // Integer columns without an upper bound, which conflict analysis
    // must handle: relaxing their branching bounds to the global ones
    // is impossible (a regression: gen-ip054). The test enumerates
    // only a finite box of them.
    if rng.chance(0.35) {
        for &x in &v {
            if rng.chance(0.5) {
                let (l, _) = m.bounds(x);
                m.set_bounds(x, l..);
            }
        }
    }
    m
}

/// Resolution through a clause with two literals on the propagated
/// column: the other literal on that column is false by the column's
/// other bound, which must enter the conflict (a regression: flugpl).
#[test]
fn resolve_through_clause_on_same_column() {
    let mut t = Trail::default();
    t.reset(3);
    t.push(0, false, 12.0, Reason::Decision); // e0: x0 >= 12
    t.push(1, false, 72.0, Reason::Decision); // e1: x1 >= 72
    t.push(1, true, 73.0, Reason::Decision); // e2: x1 <= 73
    // x0 <= 11 or x1 <= 72 or x1 >= 74: unit, sets x1 <= 72
    let c = std::sync::Arc::new(Clause { lits: vec![(0, false, 11.0), (1, false, 72.0), (1, true, 74.0)] });
    t.push(1, true, 72.0, Reason::Clause(c)); // e3
    // x2 <= 5 by row x1 + x2 <= 77 (min activity from x1 >= 72)
    t.push(2, true, 5.0, Reason::Row(0, true)); // e4
    let row = |_: usize| -> (&[usize], &[f64]) { (&[1, 2], &[1.0, 1.0]) };
    let is_int = [true; 3];
    // conflict: x1 <= 72 (e3) together with x1 >= 72 and x2 <= 5 (e4)
    let cl = resolve(&t, &[3, 4], 10, &is_int, &row).unwrap();
    // e3 resolves to e0 (x0 >= 12) and e2 (x1 <= 73), e4 to e1
    assert_eq!(cl.lits, vec![(0, false, 11.0), (1, false, 71.0), (1, true, 74.0)]);
}

/// Every constraint learned during the search (dual proofs of
/// infeasible and cut-off LPs, clauses from conflict analysis of
/// propagation and of LPs) must hold for every feasible point whose
/// objective is below the cutoff it was derived under; checked by
/// enumeration of the searched model's integer points.
#[test]
fn learned_constraints_are_valid() {
    let (clauses, lins, runs) = check_learned(model, 0x51ed_270b_27a3_4f15, 2500);
    eprintln!("learned constraints checked: {clauses} clauses, {lins} dual proofs in {runs} runs");
    assert!(clauses >= 100 && lins >= 20, "too few learned constraints: {clauses} clauses, {lins} proofs");
}

/// General integers without upper bounds, bounded only through rows with
/// mixed signs (like gen-ip054): conflict analysis must not treat their
/// branching bounds as relaxable, and propagation must not invent huge
/// bounds for them.
#[test]
fn learned_constraints_are_valid_on_unbounded_integers() {
    let (clauses, lins, runs) = check_learned(unbounded_model, 0x9e37_79b9_7f4a_7c15, 4000);
    eprintln!("learned constraints checked: {clauses} clauses, {lins} dual proofs in {runs} runs");
    assert!(clauses >= 50, "too few learned constraints: {clauses} clauses, {lins} proofs");
}

fn unbounded_model(rng: &mut Rng) -> Model {
    let mut m = Model::new(Sense::Minimize);
    let n = rng.int(4, 6) as usize;
    let v: Vec<crate::Var> = (0..n).map(|_| m.add_int_var(0.0.., rng.int(1, 30) as f64)).collect();
    for _ in 0..rng.int(3, 5) {
        let mut e = LinExpr::new();
        for &x in &v {
            if rng.chance(0.7) {
                let a = rng.int(-8, 10) as f64;
                if a != 0.0 {
                    e.add_term(x, a);
                }
            }
        }
        // >= rows with mostly positive coefficients force activity
        m.add_constr(e, rng.int(-10, 25) as f64..);
    }
    m
}

/// Solve random models from `generate` and check every learned constraint
/// against brute-force enumeration; returns (clauses, proofs, runs).
fn check_learned(generate: fn(&mut Rng) -> Model, seed: u64, trials: usize) -> (usize, usize, usize) {
    let mut rng = Rng(seed);
    let (mut clauses, mut lins, mut runs) = (0usize, 0usize, 0usize);
    let trials: usize = std::env::var("TRIALS").ok().and_then(|v| v.parse().ok()).unwrap_or(trials);
    for trial in 0..trials {
        let model = generate(&mut rng);
        let opts = Options {
            mip_gap: 0.0,
            threads: if trial % 4 == 3 { 2 } else { 1 },
            presolve: trial % 2 == 0,
            cuts: trial % 3 != 0,
            symmetry: trial % 5 != 0,
            ..Options::default()
        };
        LEARNED.with(|l| *l.borrow_mut() = Some(Vec::new()));
        let _ = model.solve(&opts).unwrap();
        let recorded = LEARNED.with(|l| l.borrow_mut().take().unwrap());
        for run in recorded {
            let mdl = &run.model;
            let n = mdl.num_vars();
            if run.items.is_empty() || mdl.cols.iter().any(|c| !c.integer) {
                continue;
            }
            runs += 1;
            let lo: Vec<f64> = mdl.cols.iter().map(|c| c.lb.ceil()).collect();
            let mut hi: Vec<f64> = mdl.cols.iter().map(|c| c.ub.floor()).collect();
            // unbounded columns (see `model`): check the points of a box;
            // every feasible point in it is a point of the model
            for j in 0..n {
                if !hi[j].is_finite() {
                    hi[j] = lo[j] + 6.0;
                }
            }
            let size: f64 = (0..n).map(|j| (hi[j] - lo[j] + 1.0).max(0.0)).product();
            if size == 0.0 || size > 150_000.0 {
                continue;
            }
            let mut x = lo.clone();
            loop {
                let act = mdl.eval_activities(&x);
                let feas = mdl.constrs().all(|c| {
                    let (l, u) = mdl.constr_bounds(c);
                    act[c.index()] >= l - 1e-9 && act[c.index()] <= u + 1e-9
                });
                if feas {
                    let xi: Vec<f64> = (0..n).map(|j| x[j] / run.col_scale[j]).collect();
                    let z: f64 = (0..n).map(|j| run.c[j] * xi[j]).sum();
                    for it in &run.items {
                        match it {
                            Learned::Clause(lits, cut) => {
                                if z < cut - 1e-9 * (1.0 + cut.abs()) {
                                    let ok =
                                        lits.iter().any(
                                            |&(j, ge, v)| {
                                                if ge { xi[j as usize] >= v - 1e-9 } else { xi[j as usize] <= v + 1e-9 }
                                            },
                                        );
                                    assert!(ok, "trial {trial}: clause {lits:?} (cutoff {cut}) cuts off {x:?} (objective {z})");
                                }
                            }
                            Learned::Lin(idx, val, l, u, cut) => {
                                if z < cut - 1e-9 * (1.0 + cut.abs()) {
                                    let a: f64 = idx.iter().zip(val).map(|(&j, &v)| v * xi[j]).sum();
                                    let tol = 1e-6 * (1.0 + a.abs());
                                    assert!(
                                        a >= l - tol && a <= u + tol,
                                        "trial {trial}: proof {idx:?} {val:?} in [{l}, {u}] (cutoff {cut}) cuts off {x:?} (activity {a}, objective {z})"
                                    );
                                }
                            }
                        }
                    }
                }
                let mut k = 0;
                while k < n && x[k] >= hi[k] {
                    x[k] = lo[k];
                    k += 1;
                }
                if k == n {
                    break;
                }
                x[k] += 1.0;
            }
            for it in &run.items {
                match it {
                    Learned::Clause(..) => clauses += 1,
                    Learned::Lin(..) => lins += 1,
                }
            }
        }
    }
    (clauses, lins, runs)
}

#[test]
fn obj_step_detects_gcd_and_implied_granular_singletons() {
    // Integer objective with GCD 5
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_bin_var(10.0);
    let y = m.add_bin_var(15.0);
    m.add_constr(x + y, 1.0..);
    let is_int = vec![true, true];
    assert!((super::compute_obj_step(&m.prob, &is_int) - 5.0).abs() < 1e-12);

    // Continuous singleton overflow with 0.01-granular coefficients
    let mut m2 = Model::new(Sense::Minimize);
    let s = m2.add_var(0.0.., 1.0);
    let a = m2.add_bin_var(0.0);
    let b = m2.add_bin_var(0.0);
    m2.add_constr(5.43 * a + 5.56 * b - s, ..=6.5);
    m2.add_constr(a + b, 1.0..);
    let is_int2 = vec![false, true, true];
    assert!((super::compute_obj_step(&m2.prob, &is_int2) - 0.01).abs() < 1e-12);

    // Non-granular continuous variable is rejected
    let mut m3 = Model::new(Sense::Minimize);
    let u = m3.add_var(0.0.., 1.0);
    let z = m3.add_bin_var(0.0);
    m3.add_constr(std::f64::consts::PI * z - u, ..=1.0);
    let is_int3 = vec![false, true];
    assert_eq!(super::compute_obj_step(&m3.prob, &is_int3), 0.0);
}

#[test]
fn polishing_cannot_restart_the_solve_clock() {
    let opts = crate::Options::default().time_limit(std::time::Duration::from_secs(60));
    let now = crate::time::Instant::now();
    assert!(opts.for_fixed_int_polish(Some(now)).is_none());
    let left = std::time::Duration::from_secs(5);
    let polish = opts.for_fixed_int_polish(Some(now + left)).unwrap();
    assert!(polish.time_limit.unwrap() <= left);
    assert!(crate::Options::default().for_fixed_int_polish(None).unwrap().time_limit.is_none());
}
