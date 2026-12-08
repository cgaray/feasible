//! Solver correctness tests: KKT certificates on random LPs, brute force on
//! small MIPs, edge cases, and (when available) differential tests against
//! the HiGHS command-line solver.

#![allow(clippy::needless_range_loop)] // index loops over several arrays at once

use std::process::Command;

use feasible::io::{MpsFormat, mps};
use feasible::{Constr, Method, Model, Options, Outcome, Sense, Var};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unif(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unif()
    }
    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
    fn chance(&mut self, p: f64) -> bool {
        self.unif() < p
    }
}

/// Random feasible LP: rows are built around a known feasible point.
fn random_lp(rng: &mut Rng, m: usize, n: usize, density: f64) -> Model {
    let sense = if rng.chance(0.5) { Sense::Minimize } else { Sense::Maximize };
    let mut model = Model::new(sense);
    let mut x0 = Vec::new();
    let vars: Vec<Var> = (0..n)
        .map(|_| {
            let obj = if rng.chance(0.8) { rng.int(-10, 10) as f64 } else { 0.0 };
            let (l, u) = match rng.int(0, 9) {
                0 => (f64::NEG_INFINITY, f64::INFINITY),
                1 => (rng.int(-5, 0) as f64, f64::INFINITY),
                2 => (f64::NEG_INFINITY, rng.int(0, 5) as f64),
                3 => {
                    let v = rng.int(-3, 3) as f64;
                    (v, v)
                }
                _ => {
                    let l = rng.int(-5, 2) as f64;
                    (l, l + rng.int(1, 8) as f64)
                }
            };
            let lo = if l.is_finite() { l } else { -5.0 };
            let hi = if u.is_finite() { u } else { lo + 10.0 };
            x0.push(rng.range(lo, hi));
            model.add_var((l, u), obj)
        })
        .collect();
    for _ in 0..m {
        let mut expr = feasible::LinExpr::new();
        let mut act = 0.0;
        for (j, &v) in vars.iter().enumerate() {
            if rng.chance(density) {
                let a = rng.int(-9, 9) as f64;
                expr.add_term(v, a);
                act += a * x0[j];
            }
        }
        let slack = rng.range(0.0, 5.0);
        let b = match rng.int(0, 5) {
            0 => (act - slack, f64::INFINITY),
            1 => (f64::NEG_INFINITY, act + slack),
            2 => (act, act),
            3 => (act - slack, act + slack),
            4 => (f64::NEG_INFINITY, f64::INFINITY),
            _ => (f64::NEG_INFINITY, act + slack),
        };
        model.add_constr(expr, b);
    }
    // Keep most problems bounded: box the free / one-sided columns
    // with a big-ish row half the time.
    if rng.chance(0.5) {
        let e: feasible::LinExpr = vars.iter().map(|&v| v * 1.0).sum();
        let s: f64 = x0.iter().sum();
        model.add_constr(e, (s - 1000.0, s + 1000.0));
    }
    model
}

/// Verify primal feasibility and KKT conditions of an LP solution.
fn check_kkt(model: &Model, sol: &feasible::Solution, tol: f64) {
    let sgn = if model.sense() == Sense::Minimize { 1.0 } else { -1.0 };
    let x = sol.values();
    let act = model.eval_activities(x);
    // primal feasibility
    for v in model.vars() {
        let (l, u) = model.bounds(v);
        let xv = sol[v];
        assert!(xv >= l - tol * (1.0 + l.abs()) && xv <= u + tol * (1.0 + u.abs()), "var {v:?}={xv} not in [{l},{u}]");
    }
    for c in model.constrs() {
        let (l, u) = model.constr_bounds(c);
        let a = act[c.index()];
        assert!((a - sol.activity(c)).abs() < 1e-6 * (1.0 + a.abs()), "activity mismatch");
        assert!(a >= l - tol * (1.0 + l.abs()) && a <= u + tol * (1.0 + u.abs()), "row {c:?}={a} not in [{l},{u}]");
    }
    // dual feasibility + complementary slackness (min sense: d >= 0 at lower, <= 0 at upper)
    let sign_ok = |val: f64, l: f64, u: f64, d: f64, what: String| {
        let d = sgn * d;
        let at_l = l.is_finite() && (val - l).abs() <= tol * (1.0 + l.abs());
        let at_u = u.is_finite() && (val - u).abs() <= tol * (1.0 + u.abs());
        let ok = match (at_l, at_u) {
            (true, true) => true,
            (true, false) => d >= -tol * 100.0,
            (false, true) => d <= tol * 100.0,
            (false, false) => d.abs() <= tol * 100.0,
        };
        assert!(ok, "{what}: value {val} in [{l},{u}] with reduced cost {d}");
    };
    for c in model.constrs() {
        let (l, u) = model.constr_bounds(c);
        sign_ok(act[c.index()], l, u, sol.dual(c).unwrap(), format!("row {}", c.index()));
    }
    for v in model.vars() {
        let (l, u) = model.bounds(v);
        // d_j = c_j - sum_i a_ij y_i
        let mut d = model.obj(v);
        for (c, a) in model.column(v) {
            d -= a * sol.dual(c).unwrap();
        }
        let rc = sol.reduced_cost(v).unwrap();
        assert!((d - rc).abs() <= 1e-6 * (1.0 + d.abs()), "reduced cost mismatch for {v:?}: {d} vs {rc}");
        sign_ok(sol[v], l, u, rc, format!("var {}", v.index()));
    }
}

#[test]
fn classic_example() {
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0.., 10.0);
    let y = m.add_var(0.0.., 6.0);
    let z = m.add_var(0.0.., 4.0);
    let p = m.add_constr(x + y + z, ..=100.0);
    let q = m.add_constr(10.0 * x + 4.0 * y + 5.0 * z, ..=600.0);
    let r = m.add_constr(2.0 * x + 2.0 * y + 6.0 * z, ..=300.0);
    let sol = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
    assert!((sol.objective() - 2200.0 / 3.0).abs() < 1e-9);
    assert!((sol[x] - 100.0 / 3.0).abs() < 1e-9);
    assert!((sol[y] - 200.0 / 3.0).abs() < 1e-9);
    assert!(sol[z].abs() < 1e-9);
    assert!((sol.dual(p).unwrap() - 10.0 / 3.0).abs() < 1e-9);
    assert!((sol.dual(q).unwrap() - 2.0 / 3.0).abs() < 1e-9);
    assert!(sol.dual(r).unwrap().abs() < 1e-9);
    check_kkt(&m, &sol, 1e-7);
}

#[test]
fn infeasible_and_unbounded() {
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0.., 1.0);
    m.add_constr(x + 0.0, 2.0..);
    m.add_constr(x + 0.0, ..=1.0);
    assert!(matches!(m.solve(&Options::default()).unwrap(), Outcome::Infeasible));

    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0.., 1.0);
    let y = m.add_var(.., 0.0);
    m.add_constr(x - y, ..=1.0);
    assert!(matches!(m.solve(&Options::default()).unwrap(), Outcome::Unbounded));

    // empty model
    let m = Model::new(Sense::Minimize);
    assert!(m.solve(&Options::default()).unwrap().is_optimal());
}

#[test]
fn warm_start_reuses_basis() {
    let mut rng = Rng(42);
    let mut m = random_lp(&mut rng, 40, 60, 0.2);
    let opts = Options::default();
    let Outcome::Optimal(s1) = m.solve(&opts).unwrap() else { return };
    let it_cold = s1.stats().iterations;
    // re-solving from the optimal basis must take (almost) no iterations
    let warm = Options::default().warm_start(s1.basis().cloned());
    let s2 = m.solve(&warm).unwrap().into_optimal().unwrap();
    assert!(s2.stats().iterations <= 1, "warm start took {} iterations", s2.stats().iterations);
    assert!((s1.objective() - s2.objective()).abs() < 1e-7 * (1.0 + s1.objective().abs()));
    // tighten a bound and re-solve: still correct
    let v = m.vars().next().unwrap();
    let (l, u) = m.bounds(v);
    if l.is_finite() && u.is_finite() && u > l {
        m.set_bounds(v, (l, (l + u) / 2.0));
        let warm = Options::default().warm_start(s1.basis().cloned());
        if let Outcome::Optimal(s3) = m.solve(&warm).unwrap() {
            check_kkt(&m, &s3, 1e-6);
        }
    }
    let _ = it_cold;
}

#[test]
fn presolve_runs_on_a_warm_solve_when_it_is_asked_to() {
    // A chain of doubleton equations, which presolve substitutes out into almost nothing and
    // which the simplex otherwise has to pivot along one row at a time.
    let mut m = Model::new(Sense::Maximize);
    let xs: Vec<Var> = (0..100).map(|_| m.add_var(0.0..=10.0, 0.0)).collect();
    m.set_obj(xs[99], 1.0);
    for k in 0..99 {
        m.add_constr(xs[k + 1] - xs[k], 0.0);
    }
    m.add_constr(xs[0] + 0.0 * xs[99], ..=3.0);

    // the logical basis: a basis of this model, and a poor place to start from
    let logical = feasible::Basis::new(
        vec![feasible::BasisStatus::Basic; m.num_constrs()],
        vec![feasible::BasisStatus::AtLower; m.num_vars()],
    );

    let skipped = m.solve(&Options::default().warm_start(logical.clone())).unwrap().into_optimal().unwrap();
    let presolved = m.solve(&Options::default().warm_start(logical).presolve_warm_start(true)).unwrap().into_optimal().unwrap();

    assert!((skipped.objective() - 3.0).abs() < 1e-9, "warm solve gave {}", skipped.objective());
    assert!((presolved.objective() - 3.0).abs() < 1e-9, "presolved warm solve gave {}", presolved.objective());
    assert!(
        presolved.stats().iterations < skipped.stats().iterations,
        "presolve did not run: {} iterations with it, {} without",
        presolved.stats().iterations,
        skipped.stats().iterations
    );
}

#[test]
fn random_lps_satisfy_kkt() {
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let mut solved = 0;
    for trial in 0..300 {
        let m = rng.int(1, 30) as usize;
        let n = rng.int(1, 30) as usize;
        let density = rng.range(0.1, 0.6);
        let model = random_lp(&mut rng, m, n, density);
        let auto = model.solve(&Options::default()).unwrap();
        let primal = model.solve(&Options::default().method(Method::Primal)).unwrap();
        match (&auto, &primal) {
            (Outcome::Optimal(a), Outcome::Optimal(b)) => {
                check_kkt(&model, a, 1e-7);
                check_kkt(&model, b, 1e-7);
                // a certified bound must bracket the optimum (and be tight)
                if let Some(cb) = a.certified_bound() {
                    let z = a.objective();
                    let tol = 1e-9 * (1.0 + z.abs());
                    match model.sense() {
                        Sense::Minimize => {
                            assert!(cb <= z + tol && z - cb < 1e-6 * (1.0 + z.abs()), "trial {trial}: bound {cb} vs {z}")
                        }
                        Sense::Maximize => {
                            assert!(cb >= z - tol && cb - z < 1e-6 * (1.0 + z.abs()), "trial {trial}: bound {cb} vs {z}")
                        }
                    }
                }
                let tol = 1e-6 * (1.0 + a.objective().abs());
                assert!((a.objective() - b.objective()).abs() < tol, "trial {trial}: dual/primal objectives differ");
                solved += 1;
            }
            (Outcome::Unbounded, Outcome::Unbounded) => {}
            (a, b) => panic!("trial {trial}: methods disagree: {a:?} vs {b:?}"),
        }
    }
    assert!(solved > 100, "too few bounded instances ({solved})");
}

#[test]
fn barrier_random_lps_satisfy_kkt() {
    let mut rng = Rng(0x5DEECE66D1234567);
    let mut solved = 0;
    for trial in 0..300 {
        let (m, n) = if trial % 10 == 9 {
            (rng.int(50, 200) as usize, rng.int(50, 200) as usize)
        } else {
            (rng.int(1, 30) as usize, rng.int(1, 30) as usize)
        };
        let density = if m > 30 { rng.range(0.02, 0.2) } else { rng.range(0.1, 0.6) };
        let model = random_lp(&mut rng, m, n, density);
        let simplex = model.solve(&Options::default()).unwrap();
        for presolve in [true, false] {
            let opts = Options::default().method(Method::Barrier).presolve(presolve).concurrent(false);
            let barrier = model.solve(&opts).unwrap();
            match (&simplex, &barrier) {
                (Outcome::Optimal(a), Outcome::Optimal(b)) => {
                    check_kkt(&model, b, 1e-7);
                    assert!(b.basis().is_some(), "trial {trial}: barrier result has no basis");
                    let tol = 1e-6 * (1.0 + a.objective().abs());
                    assert!(
                        (a.objective() - b.objective()).abs() < tol,
                        "trial {trial}: simplex {} vs barrier {}",
                        a.objective(),
                        b.objective()
                    );
                    solved += 1;
                }
                (Outcome::Unbounded, Outcome::Unbounded) | (Outcome::Infeasible, Outcome::Infeasible) => {}
                (a, b) => panic!("trial {trial} (presolve {presolve}): simplex {a:?} vs barrier {b:?}"),
            }
        }
    }
    assert!(solved > 200, "too few bounded instances ({solved})");
    // infeasible and unbounded models are detected
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0.., 1.0);
    m.add_constr(x + 0.0, 2.0..);
    m.add_constr(x + 0.0, ..=1.0);
    let opts = Options::default().method(Method::Barrier).presolve(false).concurrent(false);
    assert!(matches!(m.solve(&opts).unwrap(), Outcome::Infeasible));
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0.., 1.0);
    let y = m.add_var(.., 0.0);
    m.add_constr(x - y, ..=1.0);
    assert!(matches!(m.solve(&opts).unwrap(), Outcome::Unbounded));
}

#[test]
fn pdlp_random_lps_satisfy_kkt() {
    let mut rng = Rng(0x0DDB1A5E5BAD5EED);
    let mut solved = 0;
    for trial in 0..200 {
        let (m, n) = if trial % 10 == 9 {
            (rng.int(50, 200) as usize, rng.int(50, 200) as usize)
        } else {
            (rng.int(1, 30) as usize, rng.int(1, 30) as usize)
        };
        let density = if m > 30 { rng.range(0.02, 0.2) } else { rng.range(0.1, 0.6) };
        let model = random_lp(&mut rng, m, n, density);
        let simplex = model.solve(&Options::default().concurrent(false)).unwrap();
        for presolve in [true, false] {
            let opts = Options::default().method(Method::Pdlp).presolve(presolve).concurrent(false);
            let pdlp = model.solve(&opts).unwrap();
            match (&simplex, &pdlp) {
                (Outcome::Optimal(a), Outcome::Optimal(b)) => {
                    check_kkt(&model, b, 1e-7);
                    assert!(b.basis().is_some(), "trial {trial}: pdlp result has no basis");
                    let tol = 1e-6 * (1.0 + a.objective().abs());
                    assert!(
                        (a.objective() - b.objective()).abs() < tol,
                        "trial {trial}: simplex {} vs pdlp {}",
                        a.objective(),
                        b.objective()
                    );
                    solved += 1;
                }
                (Outcome::Unbounded, Outcome::Unbounded) | (Outcome::Infeasible, Outcome::Infeasible) => {}
                (a, b) => panic!("trial {trial} (presolve {presolve}): simplex {a:?} vs pdlp {b:?}"),
            }
        }
    }
    assert!(solved > 150, "too few bounded instances ({solved})");
    // infeasible and unbounded models are detected (no presolve)
    let opts = Options::default().method(Method::Pdlp).presolve(false).concurrent(false);
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0.., 1.0);
    let y = m.add_var(0.0..=4.0, 1.0);
    m.add_constr(x + y, 2.0..);
    m.add_constr(x - y, ..=-3.0);
    m.add_constr(x + 2.0 * y, ..=1.0);
    assert!(matches!(m.solve(&opts).unwrap(), Outcome::Infeasible));
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0.., 1.0);
    let y = m.add_var(.., 0.0);
    m.add_constr(x - y, ..=1.0);
    m.add_constr(x + y, 0.0..);
    assert!(matches!(m.solve(&opts).unwrap(), Outcome::Unbounded));
}

/// Exhaustive search over a small pure-integer model.
fn brute_force(model: &Model) -> Option<f64> {
    let n = model.num_vars();
    let ranges: Vec<(i64, i64)> = model.vars().map(|v| (model.bounds(v).0 as i64, model.bounds(v).1 as i64)).collect();
    let mut x: Vec<i64> = ranges.iter().map(|r| r.0).collect();
    let max = model.sense() == Sense::Maximize;
    let mut best: Option<f64> = None;
    loop {
        let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let act = model.eval_activities(&xf);
        let feasible = model.constrs().all(|c| {
            let (l, u) = model.constr_bounds(c);
            act[c.index()] >= l - 1e-9 && act[c.index()] <= u + 1e-9
        });
        if feasible {
            let z = model.eval_objective(&xf);
            best = Some(match best {
                None => z,
                Some(b) if max => b.max(z),
                Some(b) => b.min(z),
            });
        }
        let mut k = 0;
        loop {
            if k == n {
                return best;
            }
            if x[k] < ranges[k].1 {
                x[k] += 1;
                break;
            }
            x[k] = ranges[k].0;
            k += 1;
        }
    }
}

#[test]
fn random_mips_match_brute_force() {
    let mut rng = Rng(7);
    for trial in 0..200 {
        let n = rng.int(1, 5) as usize;
        let m = rng.int(1, 5) as usize;
        let sense = if rng.chance(0.5) { Sense::Minimize } else { Sense::Maximize };
        let mut model = Model::new(sense);
        let vars: Vec<Var> = (0..n)
            .map(|_| {
                let l = rng.int(-3, 1) as f64;
                let u = l + rng.int(0, 5) as f64;
                model.add_int_var((l, u), rng.int(-7, 7) as f64)
            })
            .collect();
        let _rows: Vec<Constr> = (0..m)
            .map(|_| {
                let mut e = feasible::LinExpr::new();
                for &v in &vars {
                    if rng.chance(0.7) {
                        e.add_term(v, rng.int(-6, 6) as f64);
                    }
                }
                let r = rng.int(-10, 10) as f64;
                let b = match rng.int(0, 2) {
                    0 => (f64::NEG_INFINITY, r),
                    1 => (r, f64::INFINITY),
                    _ => (r - rng.int(0, 6) as f64, r),
                };
                model.add_constr(e, b)
            })
            .collect();
        let expected = brute_force(&model);
        // alternate between the serial and the parallel tree search
        let threads = if trial % 2 == 0 { 1 } else { 0 };
        let opts = Options::default().mip_gap(0.0).threads(threads);
        match (model.solve(&opts).unwrap(), expected) {
            (Outcome::Optimal(sol), Some(z)) => {
                assert!((sol.objective() - z).abs() < 1e-6, "trial {trial}: got {} expected {z}", sol.objective());
                for v in model.vars() {
                    assert_eq!(sol[v], sol[v].round(), "non-integral solution");
                }
            }
            (Outcome::Infeasible, None) => {}
            (o, e) => panic!("trial {trial}: solver {o:?}, brute force {e:?}"),
        }
    }
}

fn highs_available() -> bool {
    Command::new("highs").arg("--version").output().is_ok_and(|o| o.status.success())
}

/// Solve with the HiGHS binary; returns (status, objective).
fn highs_solve(model: &Model, tag: &str) -> (String, Option<f64>) {
    let dir = std::env::temp_dir().join(format!("feasible_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{tag}.mps"));
    std::fs::write(&path, mps::to_string(model, MpsFormat::Free)).unwrap();
    let opt_file = dir.join("highs.opt");
    std::fs::write(&opt_file, "mip_rel_gap = 0\nmip_abs_gap = 0\n").unwrap();
    let out = Command::new("highs").arg("--model_file").arg(&path).arg("--options_file").arg(&opt_file).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    let mut status = String::new();
    let mut obj = None;
    for line in text.lines() {
        if let Some(s) = line.strip_prefix("Model status        :") {
            status = s.trim().to_string();
        }
        if let Some(s) = line.strip_prefix("Objective value     :") {
            obj = s.trim().parse().ok();
        }
        // MIP solving report
        if let Some(s) = line.strip_prefix("  Status ") {
            status = s.trim().to_string();
        }
        if let Some(s) = line.strip_prefix("  Primal bound ") {
            obj = s.trim().parse().ok();
        }
    }
    let _ = std::fs::remove_file(&path);
    (status, obj)
}

#[test]
fn differential_vs_highs() {
    if !highs_available() {
        eprintln!("highs not found; skipping");
        return;
    }
    let mut rng = Rng(0xDEADBEEF);
    for trial in 0..400 {
        let (m, n) = (rng.int(5, 40) as usize, rng.int(5, 40) as usize);
        let mut model = random_lp(&mut rng, m, n, 0.3);
        if trial % 2 == 1 {
            for v in model.vars().collect::<Vec<_>>() {
                let (l, u) = model.bounds(v);
                if rng.chance(0.5) && l.is_finite() && u.is_finite() {
                    model.set_integer(v, true);
                    model.set_bounds(v, (l.ceil(), u.floor().max(l.ceil())));
                }
            }
        }
        let (hs, hobj) = highs_solve(&model, &format!("t{trial}"));
        let ours = model.solve(&Options::default().mip_gap(1e-9)).unwrap();
        match (&ours, hs.as_str()) {
            (Outcome::Optimal(s), "Optimal") => {
                let h = hobj.unwrap();
                assert!(
                    (s.objective() - h).abs() <= 1e-6 * (1.0 + h.abs()),
                    "trial {trial}: ours {} vs highs {h}",
                    s.objective()
                );
            }
            (Outcome::Infeasible, "Infeasible") | (Outcome::Unbounded, "Unbounded") => {}
            (Outcome::Unbounded | Outcome::Infeasible, "Primal infeasible or unbounded") => {}
            (o, h) => panic!("trial {trial}: ours {o:?} vs highs {h}"),
        }
    }
}

/// Equivalent model with rows multiplied by `10^k_i` and variables
/// substituted as `x_j = 10^t_j y_j`.
fn badly_scaled(model: &Model, rng: &mut Rng) -> Model {
    let mut out = Model::new(model.sense());
    let t: Vec<f64> = model.vars().map(|_| 10f64.powi(rng.int(-4, 4) as i32)).collect();
    let vars: Vec<Var> = model
        .vars()
        .map(|v| {
            let (l, u) = model.bounds(v);
            out.add_var((l / t[v.index()], u / t[v.index()]), model.obj(v) * t[v.index()])
        })
        .collect();
    let mut rows: Vec<feasible::LinExpr> = model.constrs().map(|_| feasible::LinExpr::new()).collect();
    for v in model.vars() {
        for (c, a) in model.column(v) {
            rows[c.index()].add_term(vars[v.index()], a * t[v.index()]);
        }
    }
    for (c, e) in model.constrs().zip(rows) {
        let k = 10f64.powi(rng.int(-4, 4) as i32);
        let (l, u) = model.constr_bounds(c);
        out.add_constr(e * k, (l * k, u * k));
    }
    out
}

#[test]
fn badly_scaled_lps_match() {
    let mut rng = Rng(12345);
    let mut compared = 0;
    for trial in 0..200 {
        let (m, n) = (rng.int(1, 25) as usize, rng.int(1, 25) as usize);
        let model = random_lp(&mut rng, m, n, 0.4);
        let scaled = badly_scaled(&model, &mut rng);
        let lim = Options::default().time_limit(std::time::Duration::from_secs(5));
        let a = model.solve(&lim).unwrap();
        let b = scaled.solve(&lim).unwrap();
        match (&a, &b) {
            (Outcome::Optimal(sa), Outcome::Optimal(sb)) => {
                check_kkt(&scaled, sb, 1e-6);
                let tol = 1e-6 * (1.0 + sa.objective().abs());
                assert!((sa.objective() - sb.objective()).abs() < tol, "trial {trial}: {} vs {}", sa.objective(), sb.objective());
                compared += 1;
            }
            (Outcome::Unbounded, Outcome::Unbounded) => {}
            (x, y) => {
                let dir = std::env::temp_dir();
                std::fs::write(dir.join("fail_orig.mps"), mps::to_string(&model, MpsFormat::Free)).unwrap();
                std::fs::write(dir.join("fail_scaled.mps"), mps::to_string(&scaled, MpsFormat::Free)).unwrap();
                panic!("trial {trial}: {x:?} vs {y:?} (models written to {})", dir.display())
            }
        }
    }
    assert!(compared > 50);
}

/// Random LP with structure that presolve can remove: singleton rows,
/// fixed and empty columns, free column singletons in equality rows and
/// redundant rows.
fn presolvable_lp(rng: &mut Rng) -> Model {
    let (m, n) = (rng.int(2, 15) as usize, rng.int(2, 15) as usize);
    let mut model = random_lp(rng, m, n, 0.4);
    let vars: Vec<Var> = model.vars().collect();
    // singleton rows
    for _ in 0..rng.int(0, 4) {
        let v = vars[rng.int(0, n as i64 - 1) as usize];
        let a = rng.int(1, 4) as f64 * if rng.chance(0.5) { 1.0 } else { -1.0 };
        let (l, u) = model.bounds(v);
        let mid = if l.is_finite() && u.is_finite() {
            (l + u) / 2.0
        } else if l.is_finite() {
            l + 1.0
        } else if u.is_finite() {
            u - 1.0
        } else {
            0.0
        };
        let b = match rng.int(0, 2) {
            0 => (f64::NEG_INFINITY, a * mid + 1.0),
            1 => (a * mid - 1.0, f64::INFINITY),
            _ => (a * mid - 0.5, a * mid + 0.5),
        };
        model.add_constr(v * a, b);
    }
    // fixed and empty columns
    for _ in 0..rng.int(0, 3) {
        let v = model.add_var(rng.int(-2, 2) as f64, rng.int(-3, 3) as f64);
        if rng.chance(0.5) {
            model.add_constr(v * 2.0 + vars[0], (f64::NEG_INFINITY, 50.0));
        }
    }
    for _ in 0..rng.int(0, 2) {
        model.add_var((rng.int(-3, 0) as f64, rng.int(1, 3) as f64), rng.int(-3, 3) as f64);
    }
    // free column singletons in equality rows
    for _ in 0..rng.int(0, 3) {
        let f = model.add_var(.., rng.int(-3, 3) as f64);
        let k = vars[rng.int(0, n as i64 - 1) as usize];
        model.add_constr(f * rng.int(1, 3) as f64 + k * rng.int(-3, 3) as f64, rng.int(-5, 5) as f64);
    }
    // doubleton equations between continuous columns
    for _ in 0..rng.int(0, 3) {
        let a = vars[rng.int(0, n as i64 - 1) as usize];
        let b = vars[rng.int(0, n as i64 - 1) as usize];
        if a != b {
            let (ca, cb) = (rng.int(1, 4) as f64, rng.int(-4, -1) as f64);
            model.add_constr(a * ca + b * cb, rng.int(-3, 3) as f64);
        }
    }
    // implied free column singletons: wide bounds implied by the row
    for _ in 0..rng.int(0, 2) {
        let s = model.add_var((-1e3, 1e3), rng.int(-3, 3) as f64);
        let k = vars[rng.int(0, n as i64 - 1) as usize];
        if model.bounds(k).0.is_finite() && model.bounds(k).1.is_finite() {
            let b = match rng.int(0, 2) {
                0 => (f64::NEG_INFINITY, 5.0),
                1 => (-5.0, f64::INFINITY),
                _ => (-5.0, 5.0),
            };
            model.add_constr(s + k * rng.int(1, 3) as f64, b);
        }
    }
    // aggregation: a (implied) free column in an equality row with two or
    // three other columns that also appears in other rows (substituted out
    // of them; sometimes with a small pivot or cancelling entries)
    for _ in 0..rng.int(0, 3) {
        let picks: Vec<Var> = (0..rng.int(2, 3)).map(|_| vars[rng.int(0, n as i64 - 1) as usize]).collect();
        if picks.iter().enumerate().any(|(t, v)| picks[..t].contains(v)) {
            continue;
        }
        let free = rng.chance(0.5);
        if !free && !picks.iter().all(|&v| model.bounds(v).0.is_finite() && model.bounds(v).1.is_finite()) {
            continue;
        }
        let s = if free { model.add_var(.., rng.int(-3, 3) as f64) } else { model.add_var((-1e3, 1e3), rng.int(-3, 3) as f64) };
        let piv = [1.0, 2.0, -1.0, 0.5][rng.int(0, 3) as usize];
        let mut e = feasible::LinExpr::new();
        e.add_term(s, piv);
        let coefs: Vec<f64> = picks.iter().map(|_| rng.int(-3, 3) as f64).collect();
        for (&v, &a) in picks.iter().zip(&coefs) {
            e.add_term(v, a);
        }
        model.add_constr(e, rng.int(-4, 4) as f64);
        for _ in 0..rng.int(1, 3) {
            let c = model.constrs().nth(rng.int(0, m as i64 - 1) as usize).unwrap();
            let f = rng.int(-2, 2) as f64;
            if f == 0.0 {
                continue;
            }
            model.set_coef(c, s, f);
            if rng.chance(0.5) {
                // an entry that cancels exactly when s is substituted
                model.set_coef(c, picks[0], f * coefs[0] / piv);
            }
        }
    }
    // forcing rows: activity bound equal to a finite row bound
    for _ in 0..rng.int(0, 2) {
        let picks: Vec<Var> = (0..3).map(|_| vars[rng.int(0, n as i64 - 1) as usize]).collect();
        if picks[0] == picks[1] || picks[1] == picks[2] || picks[0] == picks[2] {
            continue;
        }
        if !picks.iter().all(|&v| model.bounds(v).0.is_finite() && model.bounds(v).1.is_finite()) {
            continue;
        }
        let coefs: Vec<f64> = (0..3).map(|_| rng.int(1, 3) as f64 * if rng.chance(0.5) { 1.0 } else { -1.0 }).collect();
        let (mut lo, mut hi) = (0.0, 0.0);
        let mut e = feasible::LinExpr::new();
        for (&v, &a) in picks.iter().zip(&coefs) {
            let (l, u) = model.bounds(v);
            lo += if a > 0.0 { a * l } else { a * u };
            hi += if a > 0.0 { a * u } else { a * l };
            e.add_term(v, a);
        }
        if rng.chance(0.5) {
            model.add_constr(e, (f64::NEG_INFINITY, lo));
        } else {
            model.add_constr(e, (hi, f64::INFINITY));
        }
    }
    // duplicate columns: k = lambda * j with proportional cost
    for _ in 0..rng.int(0, 2) {
        let j = vars[rng.int(0, n as i64 - 1) as usize];
        let col: Vec<(Constr, f64)> = model.column(j).collect();
        if col.len() < 2 {
            continue;
        }
        let lambda = [2.0, -1.0, 0.5, -3.0][rng.int(0, 3) as usize];
        let b = match rng.int(0, 2) {
            0 => (rng.int(-3, 0) as f64, rng.int(1, 4) as f64),
            1 => (0.0, f64::INFINITY),
            _ => (f64::NEG_INFINITY, f64::INFINITY),
        };
        let k = model.add_var(b, lambda * model.obj(j));
        for (c, a) in col {
            model.set_coef(c, k, lambda * a);
        }
    }
    // dominated column: positive cost, only in <= rows with positive coefficients
    if rng.chance(0.5) {
        let d = model.add_var((0.0, 10.0), rng.int(0, 3) as f64);
        model.add_constr(d * 2.0 + vars[0], (f64::NEG_INFINITY, 100.0));
    }
    // redundant row
    if rng.chance(0.5) {
        let e: feasible::LinExpr = vars.iter().map(|&v| v * 0.0).sum::<feasible::LinExpr>() + vars[0];
        model.add_constr(e, (f64::NEG_INFINITY, 1e6));
    }
    // rows as coefficient lists (structural columns only)
    let row_of = |model: &Model, c: Constr| -> Vec<(Var, f64)> {
        model.vars().filter_map(|v| model.column(v).find(|&(r, _)| r == c).map(|(_, a)| (v, a))).collect()
    };
    let expr_of = |row: &[(Var, f64)], s: f64| -> feasible::LinExpr {
        let mut e = feasible::LinExpr::new();
        for &(v, a) in row {
            e.add_term(v, s * a);
        }
        e
    };
    // parallel rows: a scaled copy of a row with equal, looser, tighter or
    // one-sided bounds
    for _ in 0..rng.int(0, 3) {
        let c = model.constrs().nth(rng.int(0, m as i64 - 1) as usize).unwrap();
        let row = row_of(&model, c);
        if row.len() < 2 {
            continue;
        }
        let (l, u) = model.constr_bounds(c);
        let (nl, nu) = match rng.int(0, 4) {
            0 => (l, u),
            1 => (l - 1.0, u + 1.0),
            2 => (if l.is_finite() { l } else { u - 2.0 }, f64::INFINITY),
            3 => (f64::NEG_INFINITY, if u.is_finite() { u } else { l + 2.0 }),
            _ => {
                let v = if l.is_finite() { l } else { u };
                (v, v)
            }
        };
        let lambda = [2.0, -1.0, 0.5, -3.0, 1.0][rng.int(0, 4) as usize];
        if nl == f64::INFINITY || nu == f64::NEG_INFINITY {
            continue;
        }
        let b = if lambda > 0.0 { (lambda * nl, lambda * nu) } else { (lambda * nu, lambda * nl) };
        model.add_constr(expr_of(&row, lambda), b);
    }
    // non-zero cancellation: a row that is a multiple of an equality row
    // plus a few other entries (subtracting the equality cancels most of it)
    for _ in 0..rng.int(0, 3) {
        let eqs: Vec<Constr> = model.constrs().filter(|&c| model.constr_bounds(c).0 == model.constr_bounds(c).1).collect();
        if eqs.is_empty() {
            continue;
        }
        let q = eqs[rng.int(0, eqs.len() as i64 - 1) as usize];
        let row = row_of(&model, q);
        if row.len() < 2 {
            continue;
        }
        let lambda = [2.0, -1.0, 0.5, -3.0, 1.0][rng.int(0, 4) as usize];
        let mut e = expr_of(&row, lambda);
        for _ in 0..rng.int(1, 2) {
            e.add_term(vars[rng.int(0, n as i64 - 1) as usize], rng.int(-3, 3) as f64);
        }
        let b = lambda * model.constr_bounds(q).0;
        let w = rng.int(1, 6) as f64;
        let bounds = match rng.int(0, 3) {
            0 => (f64::NEG_INFINITY, b + w),
            1 => (b - w, f64::INFINITY),
            2 => (b - w, b + w),
            _ => (b + 1.0, b + 1.0),
        };
        model.add_constr(e, bounds);
    }
    // linearly dependent equations: a combination of two equality rows
    // (sometimes with an inconsistent right-hand side)
    for _ in 0..rng.int(0, 2) {
        let eqs: Vec<Constr> = model.constrs().filter(|&c| model.constr_bounds(c).0 == model.constr_bounds(c).1).collect();
        if eqs.len() < 2 {
            continue;
        }
        let (c1, c2) = (eqs[rng.int(0, eqs.len() as i64 - 1) as usize], eqs[rng.int(0, eqs.len() as i64 - 1) as usize]);
        if c1 == c2 {
            continue;
        }
        let (al, be) = (rng.int(1, 3) as f64, rng.int(-3, -1) as f64);
        let mut e = expr_of(&row_of(&model, c1), al);
        for (v, a) in row_of(&model, c2) {
            e.add_term(v, be * a);
        }
        let mut b = al * model.constr_bounds(c1).0 + be * model.constr_bounds(c2).0;
        if rng.chance(0.1) {
            b += 1.0;
        }
        model.add_constr(e, (b, b));
    }
    // parallel columns with non-proportional costs (dominance) next to a
    // column with a one-sided bound
    for _ in 0..rng.int(0, 2) {
        let j = vars[rng.int(0, n as i64 - 1) as usize];
        let col: Vec<(Constr, f64)> = model.column(j).collect();
        if col.is_empty() {
            continue;
        }
        let lambda = [2.0, -1.0, 0.5, 1.0][rng.int(0, 3) as usize];
        let base = model.add_var(if rng.chance(0.5) { (0.0, f64::INFINITY) } else { (f64::NEG_INFINITY, 1.0) }, model.obj(j));
        let b = match rng.int(0, 2) {
            0 => (rng.int(-3, 0) as f64, rng.int(1, 4) as f64),
            1 => (0.0, f64::INFINITY),
            _ => (f64::NEG_INFINITY, 2.0),
        };
        let delta = [-2.0, -1.0, 1.0, 2.0][rng.int(0, 3) as usize];
        let k = model.add_var(b, lambda * model.obj(j) + delta);
        for (c, a) in col {
            model.set_coef(c, base, a);
            model.set_coef(c, k, lambda * a);
        }
    }
    // columns dominated through propagated dual bounds: unbounded
    // "support" columns in two rows bound the duals, a bounded expensive
    // column in the same rows is then fixed
    if rng.chance(0.5) {
        let picks: Vec<Constr> = (0..2).map(|_| model.constrs().nth(rng.int(0, m as i64 - 1) as usize).unwrap()).collect();
        if picks[0] != picks[1] {
            for _ in 0..rng.int(1, 3) {
                let s = model.add_var((0.0, f64::INFINITY), rng.int(0, 4) as f64);
                for &c in &picks {
                    model.set_coef(c, s, rng.int(-3, 3) as f64);
                }
            }
            let d = model.add_var((rng.int(-2, 0) as f64, rng.int(1, 3) as f64), rng.int(-6, 6) as f64);
            for &c in &picks {
                model.set_coef(c, d, rng.int(-3, 3) as f64);
            }
        }
    }
    model
}

#[test]
fn presolve_matches_and_restores_duals_and_basis() {
    let mut rng = Rng(0xC0FFEE);
    let mut compared = 0;
    let trials = std::env::var("PRESOLVE_TRIALS").ok().and_then(|v| v.parse().ok()).unwrap_or(1000);
    for trial in 0..trials {
        let model = presolvable_lp(&mut rng);
        // generous limit: a stall (no answer) is a failure, not a hang
        let lim = Some(std::time::Duration::from_secs(20));
        if std::env::var_os("TRACE_TRIALS").is_some() {
            eprintln!("trial {trial}");
        }
        let on = match model.solve(&Options::default().time_limit(lim)) {
            Ok(o) => o,
            Err(e) => {
                std::fs::write(std::env::temp_dir().join("numfail.mps"), mps::to_string(&model, MpsFormat::Free)).unwrap();
                panic!("trial {trial}: {e}")
            }
        };
        let off = model.solve(&Options::default().presolve(false).time_limit(lim)).unwrap();
        if matches!(on, Outcome::Stopped { .. }) || matches!(off, Outcome::Stopped { .. }) {
            std::fs::write(std::env::temp_dir().join("stall.mps"), mps::to_string(&model, MpsFormat::Free)).unwrap();
            panic!(
                "trial {trial}: solve stopped (stall) with presolve {} / without {}",
                matches!(on, Outcome::Stopped { .. }),
                matches!(off, Outcome::Stopped { .. })
            );
        }
        match (&on, &off) {
            (Outcome::Optimal(a), Outcome::Optimal(b)) => {
                let tol = 1e-6 * (1.0 + b.objective().abs());
                assert!((a.objective() - b.objective()).abs() < tol, "trial {trial}: {} vs {}", a.objective(), b.objective());
                if std::env::var_os("DUMP_PRESOLVE").is_some() {
                    std::fs::write(std::env::temp_dir().join("presolve_kkt.mps"), mps::to_string(&model, MpsFormat::Free))
                        .unwrap();
                }
                check_kkt(&model, a, 1e-7);
                // the postsolved basis must be a valid optimal basis
                let basis = a.basis().unwrap().clone();
                let nb = model.constrs().filter(|&c| basis.constr_status(c) == feasible::BasisStatus::Basic).count()
                    + model.vars().filter(|&v| basis.var_status(v) == feasible::BasisStatus::Basic).count();
                assert_eq!(nb, model.num_constrs(), "trial {trial}: basis has {nb} basic variables");
                let warm = Options::default().warm_start(basis);
                let w = model.solve(&warm).unwrap().into_optimal().unwrap();
                assert!(
                    w.stats().iterations <= 2,
                    "trial {trial}: warm start from postsolved basis took {} iterations",
                    w.stats().iterations
                );
                compared += 1;
            }
            (Outcome::Infeasible, Outcome::Infeasible) | (Outcome::Unbounded, Outcome::Unbounded) => {}
            (x, y) => {
                std::fs::write(std::env::temp_dir().join("presolve_fail.lp"), feasible::io::lp::to_string(&model)).unwrap();
                std::fs::write(std::env::temp_dir().join("presolve_fail.mps"), mps::to_string(&model, MpsFormat::Free)).unwrap();
                panic!("trial {trial}: presolve {x:?} vs none {y:?}")
            }
        }
    }
    assert!(compared > 100, "only {compared} optimal instances");
}

#[test]
fn presolve_with_a_warm_start_keeps_the_answer() {
    let mut rng = Rng(0xBEEF);
    let mut compared = 0;
    let lim = Some(std::time::Duration::from_secs(20));
    for trial in 0..1000 {
        let model = presolvable_lp(&mut rng);
        // the answer to beat, from the reductions and the basis both left out
        let Ok(Outcome::Optimal(cold)) = model.solve(&Options::default().presolve(false).time_limit(lim)) else {
            continue;
        };
        let Some(basis) = cold.basis().cloned() else { continue };
        let opts = Options::default().warm_start(basis).presolve_warm_start(true).time_limit(lim);
        let Ok(Outcome::Optimal(warm)) = model.solve(&opts) else {
            panic!("trial {trial}: presolve with a warm start lost the optimum");
        };
        let tol = 1e-6 * (1.0 + cold.objective().abs());
        assert!(
            (warm.objective() - cold.objective()).abs() < tol,
            "trial {trial}: {} with the reductions and the basis, {} with neither",
            warm.objective(),
            cold.objective()
        );
        check_kkt(&model, &warm, 1e-7);
        // what comes back is still a basis of the original model, not of the reduced one
        let b = warm.basis().expect("an optimal LP solve has a basis");
        let nb = model.constrs().filter(|&c| b.constr_status(c) == feasible::BasisStatus::Basic).count()
            + model.vars().filter(|&v| b.var_status(v) == feasible::BasisStatus::Basic).count();
        assert_eq!(nb, model.num_constrs(), "trial {trial}: basis has {nb} basic variables");
        compared += 1;
    }
    assert!(compared > 50, "only {compared} of 1000 trials had an optimum to compare");
}

#[test]
fn mip_start_keeps_optimum() {
    let mut rng = Rng(4242);
    for trial in 0..150 {
        let n = rng.int(2, 6) as usize;
        let sense = if rng.chance(0.5) { Sense::Minimize } else { Sense::Maximize };
        let mut model = Model::new(sense);
        let vars: Vec<Var> = (0..n).map(|_| model.add_int_var((-2.0, 4.0), rng.int(-5, 5) as f64)).collect();
        let c = model.add_var((0.0, 10.0), rng.int(-3, 3) as f64);
        for _ in 0..rng.int(1, 4) {
            let mut e = feasible::LinExpr::new();
            for &v in &vars {
                e.add_term(v, rng.int(-4, 4) as f64);
            }
            e.add_term(c, 1.0);
            model.add_constr(e, (f64::NEG_INFINITY, rng.int(0, 12) as f64));
        }
        let base = Options::default().mip_gap(0.0);
        let Outcome::Optimal(opt) = model.solve(&base).unwrap() else { continue };
        // start from the optimum and from an arbitrary (maybe infeasible) point
        for start in [opt.values().to_vec(), vec![1.0; n + 1]] {
            let o = base.clone().mip_start(start);
            let s = model.solve(&o).unwrap().into_optimal().unwrap_or_else(|| panic!("trial {trial}: not optimal"));
            assert!((s.objective() - opt.objective()).abs() < 1e-6, "trial {trial}: {} vs {}", s.objective(), opt.objective());
        }
    }
}

/// Issue #97. `Method::Primal` ran on a dense basis inverse and was two orders of
/// magnitude slower an iteration than the dual simplex by a few hundred rows; it now runs
/// on the engine's factorization. This holds its answers to those of `Method::Auto` on
/// programs of that size, with and without presolve.
#[test]
fn the_primal_simplex_agrees_with_the_dual_on_programs_of_some_size() {
    let mut rng = Rng(0x97_97_97);
    let (mut optimal, mut other) = (0, 0);
    for trial in 0..12 {
        let model = random_lp(&mut rng, 260, 340, 0.03);
        for presolve in [true, false] {
            let opts = |method| Options::default().threads(1).concurrent(false).presolve(presolve).method(method);
            let auto = model.solve(&opts(Method::Auto)).unwrap();
            let primal = model.solve(&opts(Method::Primal)).unwrap();
            match (&auto, &primal) {
                (Outcome::Optimal(a), Outcome::Optimal(b)) => {
                    optimal += 1;
                    check_kkt(&model, b, 1e-6);
                    let scale = 1.0 + a.objective().abs();
                    assert!(
                        (a.objective() - b.objective()).abs() < 1e-6 * scale,
                        "trial {trial}: {} {}",
                        a.objective(),
                        b.objective()
                    );
                }
                (Outcome::Infeasible, Outcome::Infeasible) | (Outcome::Unbounded, Outcome::Unbounded) => other += 1,
                (a, b) => panic!("trial {trial}, presolve {presolve}: {a:?} against {b:?}"),
            }
        }
    }
    assert!(optimal >= 8, "only {optimal} optimal and {other} others: the generator no longer exercises this");
}

/// Issue #97. A basis that was optimal for another objective is primal feasible and only
/// dual infeasible, and a solve started from it walks on with the primal simplex instead
/// of first buying dual feasibility. On the flux variability loop this is taken from, the
/// dual simplex took 373 pivots a solve. Random programs gain far less than that, so this
/// holds only the answers and that the start is worth having.
#[test]
fn a_new_objective_from_the_old_optimal_basis_takes_few_pivots() {
    let mut rng = Rng(0x97);
    let (mut warm_total, mut cold_total, mut solved) = (0u64, 0u64, 0);
    for _ in 0..6 {
        let mut model = random_lp(&mut rng, 150, 220, 0.04);
        let base = || Options::default().threads(1).concurrent(false).presolve(false);
        let Outcome::Optimal(first) = model.solve(&base()).unwrap() else { continue };
        let basis = first.basis().cloned().unwrap();
        let vars: Vec<Var> = model.vars().collect();
        for &v in &vars {
            model.set_obj(v, 0.0);
        }
        for &v in vars.iter().step_by(11) {
            model.set_obj(v, 1.0);
            let cold = model.solve(&base()).unwrap();
            let warm = model.solve(&base().warm_start(basis.clone())).unwrap();
            if let (Outcome::Optimal(c), Outcome::Optimal(w)) = (&cold, &warm) {
                assert!((c.objective() - w.objective()).abs() < 1e-6 * (1.0 + c.objective().abs()));
                check_kkt(&model, w, 1e-6);
                cold_total += c.stats().iterations;
                warm_total += w.stats().iterations;
                solved += 1;
            } else {
                assert_eq!(std::mem::discriminant(&cold), std::mem::discriminant(&warm));
            }
            model.set_obj(v, 0.0);
        }
    }
    assert!(solved >= 20, "{solved} solved");
    // 2995 against 5474 when this was written, and 3672 with the dual simplex doing it
    assert!(warm_total < cold_total, "warm {warm_total} pivots against cold {cold_total} over {solved} solves");
}
