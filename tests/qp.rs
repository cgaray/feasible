//! Convex quadratic programming (QP) correctness tests anchored to KKT
//! optimality conditions (primal feasibility, dual feasibility, stationarity
//! `c + Q x - A^T y = rc`, and complementary slackness).

use feasible::{Error, LinExpr, Model, Options, Outcome, Sense, Var};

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
    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
    fn chance(&mut self, p: f64) -> bool {
        self.unif() < p
    }
}

fn check_qp_kkt(model: &Model, sol: &feasible::Solution, tol: f64) {
    let sgn = if model.sense() == Sense::Minimize { 1.0 } else { -1.0 };
    let x = sol.values();
    let act = model.eval_activities(x);

    // Objective matches direct evaluation.
    let z = model.eval_objective(x);
    assert!((z - sol.objective()).abs() <= tol * (1.0 + z.abs()), "objective mismatch: {z} vs {}", sol.objective());

    // Primal feasibility.
    for v in model.vars() {
        let (l, u) = model.bounds(v);
        let xv = sol[v];
        assert!(xv >= l - tol * (1.0 + l.abs()) && xv <= u + tol * (1.0 + u.abs()), "var {v:?}={xv} not in [{l},{u}]");
    }
    for c in model.constrs() {
        let (l, u) = model.constr_bounds(c);
        let a = act[c.index()];
        assert!((a - sol.activity(c)).abs() <= tol * (1.0 + a.abs()), "activity mismatch");
        assert!(a >= l - tol * (1.0 + l.abs()) && a <= u + tol * (1.0 + u.abs()), "row {c:?}={a} not in [{l},{u}]");
    }

    // Dual feasibility & complementary slackness.
    let sign_ok = |val: f64, l: f64, u: f64, d: f64, what: String| {
        let d = sgn * d;
        let at_l = l.is_finite() && (val - l).abs() <= tol * 10.0 * (1.0 + l.abs());
        let at_u = u.is_finite() && (val - u).abs() <= tol * 10.0 * (1.0 + u.abs());
        let ok = match (at_l, at_u) {
            (true, true) => true,
            (true, false) => d >= -tol * 100.0,
            (false, true) => d <= tol * 100.0,
            (false, false) => d.abs() <= tol * 100.0,
        };
        assert!(ok, "{what}: value {val} in [{l},{u}] with dual/rc {d}");
    };

    for c in model.constrs() {
        let (l, u) = model.constr_bounds(c);
        sign_ok(act[c.index()], l, u, sol.dual(c).unwrap(), format!("row {}", c.index()));
    }

    // Gradient g = c + Q x.
    let mut grad: Vec<f64> = model.vars().map(|v| model.obj(v)).collect();
    for (u, v, q) in model.hessian_entries() {
        grad[u.index()] += q * x[v.index()];
        if u != v {
            grad[v.index()] += q * x[u.index()];
        }
    }
    for v in model.vars() {
        let (l, u) = model.bounds(v);
        let mut d = grad[v.index()];
        for (c, a) in model.column(v) {
            d -= a * sol.dual(c).unwrap();
        }
        let rc = sol.reduced_cost(v).unwrap();
        assert!((d - rc).abs() <= tol * 10.0 * (1.0 + d.abs()), "stationarity mismatch for {v:?}: {d} vs {rc}");
        sign_ok(sol[v], l, u, rc, format!("var {}", v.index()));
    }
}

#[test]
fn analytic_qps_match_closed_form() {
    let opts = Options::default();

    // 1. Unconstrained strictly convex QP: min (x - 3)^2 + (y + 2)^2
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(.., -6.0);
    let y = m.add_var(.., 4.0);
    m.set_obj_offset(13.0);
    m.add_quad_term(x, x, 1.0);
    m.add_quad_term(y, y, 1.0);
    let sol = m.solve(&opts).unwrap().into_optimal().unwrap();
    assert!((sol[x] - 3.0).abs() < 1e-6);
    assert!((sol[y] + 2.0).abs() < 1e-6);
    assert!(sol.objective().abs() < 1e-6);
    check_qp_kkt(&m, &sol, 1e-5);

    // 2. Equality-constrained projection: min 0.5*(x^2 + y^2) s.t. x + y = 2
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(.., 0.0);
    let y = m.add_var(.., 0.0);
    m.add_quad_term(x, x, 0.5);
    m.add_quad_term(y, y, 0.5);
    let c = m.add_constr(x + y, 2.0);
    let sol = m.solve(&opts).unwrap().into_optimal().unwrap();
    assert!((sol[x] - 1.0).abs() < 1e-6);
    assert!((sol[y] - 1.0).abs() < 1e-6);
    assert!((sol.objective() - 1.0).abs() < 1e-6);
    assert!((sol.dual(c).unwrap() - 1.0).abs() < 1e-6);
    check_qp_kkt(&m, &sol, 1e-5);

    // 3. Maximize concave QP: max -(x - 1)^2 - 2(y - 2)^2 + 10 s.t. x + y <= 2, x,y >= 0
    //    Active constraint x + y = 2: substitute y = 2 - x => -(x-1)^2 - 2x^2 + 10 = -3x^2 + 2x + 9
    //    Optimum at x = 1/3, y = 5/3, obj = 9 + 1/3.
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0.., 2.0);
    let y = m.add_var(0.0.., 8.0);
    m.set_obj_offset(1.0);
    m.add_quad_term(x, x, -1.0);
    m.add_quad_term(y, y, -2.0);
    m.add_constr(x + y, ..=2.0);
    let sol = m.solve(&opts).unwrap().into_optimal().unwrap();
    assert!((sol[x] - 1.0 / 3.0).abs() < 1e-5);
    assert!((sol[y] - 5.0 / 3.0).abs() < 1e-5);
    assert!((sol.objective() - (9.0 + 1.0 / 3.0)).abs() < 1e-5);
    check_qp_kkt(&m, &sol, 1e-5);

    // 4. Fixed variable + free row + ranged row + rank-deficient equality + off-diagonal Q.
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0..=5.0, -1.0);
    let y = m.add_var(0.0..=5.0, -2.0);
    let f = m.add_var(2.0, 0.5); // fixed at 2.0
    m.add_quad_term(x, x, 1.0);
    m.add_quad_term(y, y, 2.0);
    m.add_quad_term(x, y, 1.0);
    m.add_quad_term(x, f, 0.5);
    m.add_constr(x + y + f, ..); // free row
    m.add_constr(x + y, 1.0..=3.0); // ranged row
    m.add_constr(x - y, 0.0); // equality
    m.add_constr(2.0 * x - 2.0 * y, 0.0); // duplicate (rank-deficient) equality
    let sol = m.solve(&opts).unwrap().into_optimal().unwrap();
    assert!((sol[f] - 2.0).abs() < 1e-9);
    assert!((sol[x] - sol[y]).abs() < 1e-5);
    check_qp_kkt(&m, &sol, 1e-4);
}

#[test]
fn random_convex_qps_satisfy_kkt() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let opts = Options::default();
    let mut optimal = 0usize;
    for trial in 0..120 {
        let sense = if rng.chance(0.5) { Sense::Minimize } else { Sense::Maximize };
        let sgn = if sense == Sense::Minimize { 1.0 } else { -1.0 };
        let mut m = Model::new(sense);
        let n = rng.int(3, 12) as usize;
        let n_rows = rng.int(2, 8) as usize;

        // Generate a feasible interior point x0 so most models are feasible.
        let x0: Vec<f64> = (0..n).map(|_| rng.int(-2, 4) as f64 + 0.5).collect();
        let vars: Vec<Var> = (0..n)
            .map(|j| {
                let c = rng.int(-5, 5) as f64;
                let (lb, ub) = match rng.int(0, 3) {
                    0 => (x0[j] - rng.int(1, 4) as f64, x0[j] + rng.int(1, 4) as f64),
                    1 => (x0[j] - rng.int(1, 4) as f64, f64::INFINITY),
                    2 => (f64::NEG_INFINITY, x0[j] + rng.int(1, 4) as f64),
                    _ => (f64::NEG_INFINITY, f64::INFINITY),
                };
                m.add_var((lb, ub), c)
            })
            .collect();

        // Build guaranteed PSD Hessian Q = B^T B + diag(d >= 0), scaled by sgn.
        let r = rng.int(2, n as i64) as usize;
        let mut bmat = vec![vec![0.0; n]; r];
        for row in &mut bmat {
            for val in row.iter_mut() {
                if rng.chance(0.45) {
                    *val = rng.int(-3, 3) as f64 / 2.0;
                }
            }
        }
        for i in 0..n {
            for j in i..n {
                let mut qij: f64 = bmat.iter().map(|row| row[i] * row[j]).sum();
                if i == j {
                    qij += 0.25; // strictly positive definite on the active space
                }
                if qij.abs() > 1e-12 {
                    m.add_hessian_entry(vars[i], vars[j], sgn * qij);
                }
            }
        }

        for _ in 0..n_rows {
            let mut e = LinExpr::new();
            let mut ax0 = 0.0;
            for j in 0..n {
                if rng.chance(0.5) {
                    let a = rng.int(-3, 3) as f64;
                    if a != 0.0 {
                        e.add_term(vars[j], a);
                        ax0 += a * x0[j];
                    }
                }
            }
            if e.terms().is_empty() {
                continue;
            }
            match rng.int(0, 3) {
                0 => m.add_constr(e, ..=ax0 + rng.int(0, 3) as f64),
                1 => m.add_constr(e, ax0 - rng.int(0, 3) as f64..),
                2 => m.add_constr(e, ax0),
                _ => m.add_constr(e, ax0 - rng.int(1, 3) as f64..=ax0 + rng.int(1, 3) as f64),
            };
        }

        match m.solve(&opts).unwrap_or_else(|e| panic!("trial {trial} failed: {e}")) {
            Outcome::Optimal(sol) => {
                check_qp_kkt(&m, &sol, 1e-4);
                optimal += 1;
            }
            other => panic!("trial {trial}: expected Optimal for feasible PD QP, got {other:?}"),
        }
    }
    assert_eq!(optimal, 120);
}

#[test]
fn infeasible_unbounded_nonconvex_and_miqp_guard() {
    let opts = Options::default();

    // Infeasible QP: x + y <= 1, x + y >= 3
    let mut inf = Model::new(Sense::Minimize);
    let x = inf.add_var(0.0.., 1.0);
    let y = inf.add_var(0.0.., 1.0);
    inf.add_quad_term(x, x, 1.0);
    inf.add_quad_term(y, y, 1.0);
    inf.add_constr(x + y, ..=1.0);
    inf.add_constr(x + y, 3.0..);
    assert!(matches!(inf.solve(&opts).unwrap(), Outcome::Infeasible));

    // Unbounded convex QP: min 0.5 * x^2 - y, x >= 0, y >= 0
    let mut unb = Model::new(Sense::Minimize);
    let x = unb.add_var(0.0.., 0.0);
    let _y = unb.add_var(0.0.., -1.0);
    unb.add_quad_term(x, x, 0.5);
    assert!(matches!(unb.solve(&opts).unwrap(), Outcome::Unbounded));

    // Non-convex QP (indefinite Hessian [[1, 2], [2, 1]] has eigenvalue -1).
    let mut nc = Model::new(Sense::Minimize);
    let x = nc.add_var(0.0..=5.0, 0.0);
    let y = nc.add_var(0.0..=5.0, 0.0);
    nc.add_hessian_entry(x, x, 1.0);
    nc.add_hessian_entry(y, y, 1.0);
    nc.add_hessian_entry(x, y, 2.0);
    assert!(matches!(nc.solve(&opts), Err(Error::Unsupported(_))));

    // MIQP rejected unless relax_integrality is set.
    let mut miqp = Model::new(Sense::Minimize);
    let x = miqp.add_int_var(0.0..=5.0, -3.0);
    miqp.add_quad_term(x, x, 1.0);
    assert!(matches!(miqp.solve(&opts), Err(Error::Unsupported(_))));
    let relaxed = miqp.solve(&Options::default().relax_integrality(true)).unwrap().into_optimal().unwrap();
    assert!((relaxed[x] - 1.5).abs() < 1e-6);
}

#[test]
fn lp_and_mps_qp_round_trip_solves_identically() {
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0..=10.0, -4.0);
    let y = m.add_var(0.0..=10.0, -2.0);
    m.add_quad_term(x, x, 2.0);
    m.add_quad_term(x, y, 1.0);
    m.add_quad_term(y, y, 3.0);
    m.add_constr(x + y, 1.0..=4.0);

    let opts = Options::default();
    let base = m.solve(&opts).unwrap().into_optimal().unwrap();
    check_qp_kkt(&m, &base, 1e-5);

    let m_lp = feasible::io::lp::parse(&feasible::io::lp::to_string(&m)).unwrap();
    let sol_lp = m_lp.solve(&opts).unwrap().into_optimal().unwrap();
    check_qp_kkt(&m_lp, &sol_lp, 1e-5);
    assert!((base.objective() - sol_lp.objective()).abs() < 1e-6);

    for fmt in [feasible::io::MpsFormat::Free, feasible::io::MpsFormat::Fixed] {
        let m_mps = feasible::io::mps::parse(&feasible::io::mps::to_string(&m, fmt), fmt).unwrap();
        let sol_mps = m_mps.solve(&opts).unwrap().into_optimal().unwrap();
        check_qp_kkt(&m_mps, &sol_mps, 1e-5);
        assert!((base.objective() - sol_mps.objective()).abs() < 1e-6);
    }
}
