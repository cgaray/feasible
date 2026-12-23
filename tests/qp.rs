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
    let sign_ok = |val: f64, l: f64, u: f64, d: f64, scale: f64, what: String| {
        let d = sgn * d;
        let at_l = l.is_finite() && (val - l).abs() <= tol * 10.0 * (1.0 + l.abs());
        let at_u = u.is_finite() && (val - u).abs() <= tol * 10.0 * (1.0 + u.abs());
        let dtol = tol * 100.0 * (1.0 + scale);
        let ok = match (at_l, at_u) {
            (true, true) => true,
            (true, false) => d >= -dtol,
            (false, true) => d <= dtol,
            (false, false) => d.abs() <= dtol,
        };
        assert!(ok, "{what}: value {val} in [{l},{u}] with dual/rc {d} (scale {scale})");
    };

    let y_scale = model.constrs().map(|c| sol.dual(c).unwrap().abs()).fold(0.0f64, f64::max);
    for c in model.constrs() {
        let (l, u) = model.constr_bounds(c);
        sign_ok(act[c.index()], l, u, sol.dual(c).unwrap(), y_scale, format!("row {}", c.index()));
    }

    // Gradient g = c + Q x.
    let mut grad: Vec<f64> = model.vars().map(|v| model.obj(v)).collect();
    for (u, v, q) in model.hessian_entries() {
        grad[u.index()] += q * x[v.index()];
        if u != v {
            grad[v.index()] += q * x[u.index()];
        }
    }
    let g_scale = grad.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    for v in model.vars() {
        let (l, u) = model.bounds(v);
        let mut d = grad[v.index()];
        for (c, a) in model.column(v) {
            d -= a * sol.dual(c).unwrap();
        }
        let rc = sol.reduced_cost(v).unwrap();
        assert!((d - rc).abs() <= tol * 10.0 * (1.0 + d.abs()), "stationarity mismatch for {v:?}: {d} vs {rc}");
        sign_ok(sol[v], l, u, rc, g_scale, format!("var {}", v.index()));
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

    // Non-convex MIQP is still rejected, while convex MIQP solves to integer optimality
    // (and `relax_integrality(true)` solves its continuous QP relaxation).
    let mut nc_miqp = Model::new(Sense::Minimize);
    let a = nc_miqp.add_int_var(0.0..=3.0, 0.0);
    let b = nc_miqp.add_int_var(0.0..=3.0, 0.0);
    nc_miqp.add_hessian_entry(a, a, 1.0);
    nc_miqp.add_hessian_entry(b, b, 1.0);
    nc_miqp.add_hessian_entry(a, b, 2.0);
    assert!(matches!(nc_miqp.solve(&opts), Err(Error::Unsupported(_))));

    let mut miqp = Model::new(Sense::Minimize);
    let x = miqp.add_int_var(0.0..=5.0, -3.0);
    miqp.add_quad_term(x, x, 1.0);
    let int_sol = miqp.solve(&opts).unwrap().into_optimal().unwrap();
    assert!((int_sol[x] - 1.0).abs() < 1e-6 || (int_sol[x] - 2.0).abs() < 1e-6);
    assert!((int_sol.objective() - (-2.0)).abs() < 1e-6);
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

#[test]
fn ill_scaled_qps_satisfy_kkt() {
    // 40 convex QPs with columns, rows, and Hessian scaled across 10^-5..10^5
    // to exercise Ruiz power-of-two equilibration and Gondzio correctors.
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let opts = Options::default();
    for trial in 0..40 {
        let mut m = Model::new(Sense::Minimize);
        let n = rng.int(4, 10) as usize;
        let n_rows = rng.int(2, 6) as usize;
        let col_scale: Vec<f64> = (0..n).map(|_| 10.0_f64.powi(rng.int(-4, 4) as i32)).collect();
        let x0: Vec<f64> = (0..n).map(|j| (rng.int(1, 3) as f64) * col_scale[j]).collect();
        let vars: Vec<Var> = (0..n)
            .map(|j| {
                let c = (rng.int(-5, 5) as f64) / col_scale[j];
                m.add_var((0.0, 5.0 * col_scale[j]), c)
            })
            .collect();
        let r = rng.int(2, n as i64) as usize;
        let mut bmat = vec![vec![0.0; n]; r];
        for row in &mut bmat {
            for j in 0..n {
                if rng.chance(0.45) {
                    row[j] = (rng.int(-3, 3) as f64) / col_scale[j];
                }
            }
        }
        let obj_mult = 10.0_f64.powi(rng.int(-3, 3) as i32);
        for i in 0..n {
            for j in i..n {
                let mut qij: f64 = bmat.iter().map(|row| row[i] * row[j]).sum();
                if i == j {
                    qij += 0.5 / (col_scale[i] * col_scale[i]);
                }
                if qij.abs() > 0.0 {
                    m.add_hessian_entry(vars[i], vars[j], obj_mult * qij);
                }
            }
        }
        for _ in 0..n_rows {
            let row_scale = 10.0_f64.powi(rng.int(-4, 4) as i32);
            let mut e = LinExpr::new();
            let mut ax0 = 0.0;
            for j in 0..n {
                if rng.chance(0.5) {
                    let a = (rng.int(-3, 3) as f64) * row_scale / col_scale[j];
                    if a != 0.0 {
                        e.add_term(vars[j], a);
                        ax0 += a * x0[j];
                    }
                }
            }
            if e.terms().is_empty() {
                continue;
            }
            match rng.int(0, 2) {
                0 => m.add_constr(e, ..=ax0 + row_scale),
                1 => m.add_constr(e, ax0 - row_scale..),
                _ => m.add_constr(e, ax0),
            };
        }
        let sol = m
            .solve(&opts)
            .unwrap_or_else(|e| panic!("ill-scaled trial {trial} failed: {e}"))
            .into_optimal()
            .unwrap_or_else(|| panic!("ill-scaled trial {trial}: expected Optimal"));
        check_qp_kkt(&m, &sol, 1e-3);
    }
}

#[test]
fn large_sparse_factor_model_qp() {
    // Portfolio-style sparse factor-model QP: 150 assets + 10 factors,
    // budget sum(x) = 1, sector caps, diagonal idiosyncratic + factor risk.
    let mut rng = Rng(0x5eed_1234_5678_9abc);
    let mut m = Model::new(Sense::Minimize);
    let n_assets = 150;
    let n_factors = 10;
    let x: Vec<Var> = (0..n_assets).map(|_| m.add_var(0.0..=0.05, -(rng.int(1, 20) as f64) / 100.0)).collect();
    let f: Vec<Var> = (0..n_factors).map(|_| m.add_var(.., 0.0)).collect();

    // Idiosyncratic diagonal variance + factor variance.
    for &xj in &x {
        m.add_quad_term(xj, xj, 0.5 + (rng.int(1, 10) as f64) / 10.0);
    }
    for &fk in &f {
        m.add_quad_term(fk, fk, 1.0);
    }
    // Budget constraint sum x_j = 1.
    let mut budget = LinExpr::new();
    for &xj in &x {
        budget.add_term(xj, 1.0);
    }
    m.add_constr(budget, 1.0);
    // Factor definitions: f_k - sum_j B_{kj} x_j = 0.
    for &fk in &f {
        let mut e = LinExpr::from(fk);
        for &xj in &x {
            if rng.chance(0.2) {
                e.add_term(xj, -(rng.int(-3, 3) as f64) / 10.0);
            }
        }
        m.add_constr(e, 0.0);
    }
    // 5 sector caps <= 0.35.
    for sec in 0..5 {
        let mut e = LinExpr::new();
        for &xj in &x[sec * 30..(sec + 1) * 30] {
            e.add_term(xj, 1.0);
        }
        m.add_constr(e, ..=0.35);
    }
    let sol = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
    check_qp_kkt(&m, &sol, 1e-4);
}

#[test]
fn forcing_rows_and_large_offset_satisfy_kkt() {
    // Exercises: (1) implied-zero forcing equality `z0 + z1 = 0, z >= 0`
    // (violating Slater's condition without presolve), (2) chained singleton
    // equality `z2 = 2` with cross-terms into active quadratic variables, and
    // (3) a large cancelling objective offset so `gap_rel` must account for
    // `obj_offset` to reach 1e-8 objective accuracy.
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0..=10.0, -4.0);
    let y = m.add_var(0.0..=10.0, -6.0);
    let z0 = m.add_var(0.0.., -5.0); // negative cost forces non-zero dual on forcing row
    let z1 = m.add_var(0.0.., -3.0);
    let z2 = m.add_var(0.0..=5.0, 1.0);

    // Objective: (x - 2)^2 + (y - 3)^2 + 10000 - 10000 = x^2 - 4x + y^2 - 6y + 13
    // plus cross terms with forced vars z0=0, z1=0, z2=2.
    m.add_quad_term(x, x, 1.0);
    m.add_quad_term(y, y, 1.0);
    m.add_quad_term(x, z0, 0.5);
    m.add_quad_term(z0, z0, 1.0);
    m.add_quad_term(z2, z2, 1.0);
    // Cancel active optimum (-13 + 2 + 4 = -7) with offset +7.0 so true opt = 0.0
    // (add large constant terms via z2 = 2 and offset so cancellation is exercised).
    m.set_obj_offset(7.0);

    m.add_constr(z0 + z1, 0.0); // forcing row: z0 = z1 = 0
    m.add_constr(z0 + z2, 2.0); // becomes singleton equality z2 = 2 after z0 = 0
    m.add_constr(x + y, ..=10.0);

    let sol = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
    check_qp_kkt(&m, &sol, 1e-5);
    assert!(sol[z0].abs() < 1e-9);
    assert!(sol[z1].abs() < 1e-9);
    assert!((sol[z2] - 2.0).abs() < 1e-9);
    assert!((sol[x] - 2.0).abs() < 1e-6);
    assert!((sol[y] - 3.0).abs() < 1e-6);
    assert!(sol.objective().abs() < 1e-6, "expected opt 0.0, got {}", sol.objective());
}

#[test]
fn random_miqps_match_brute_force() {
    // 30 random convex pure-integer and mixed-integer QPs (Minimize & Maximize,
    // with nonzero offset) checked against exhaustive integer enumeration.
    let mut rng = Rng(0x91a7_3c55_d201_44ef);
    let opts = Options::default();
    for trial in 0..30 {
        let sense = if trial % 2 == 0 { Sense::Minimize } else { Sense::Maximize };
        let sign = if sense == Sense::Maximize { -1.0 } else { 1.0 };
        let n_int = rng.int(2, 4) as usize;
        let n_cont = if trial % 3 == 0 { 0 } else { 2 };
        let n = n_int + n_cont;

        // Build PSD Hessian Q = sign * (L^T L + 0.5 I).
        let mut l = vec![vec![0.0; n]; n];
        for row in &mut l {
            for cell in row {
                *cell = (rng.int(-2, 2) as f64) * 0.5;
            }
        }
        let mut q = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in i..n {
                let mut s = if i == j { 0.5 } else { 0.0 };
                for row in &l {
                    s += row[i] * row[j];
                }
                q[i][j] = sign * s;
                q[j][i] = sign * s;
            }
        }

        let ubs: Vec<i64> = (0..n_int).map(|_| rng.int(1, 3)).collect();
        let cs: Vec<f64> = (0..n).map(|_| rng.int(-5, 5) as f64).collect();
        let offset = (rng.int(-10, 10) as f64) * 1.5;

        let mut m = Model::new(sense);
        m.set_obj_offset(offset);
        let mut vars = Vec::with_capacity(n);
        for j in 0..n_int {
            vars.push(m.add_int_var(0.0..=ubs[j] as f64, cs[j]));
        }
        for &cj in &cs[n_int..n] {
            vars.push(m.add_var(0.0..=3.0, cj));
        }
        for i in 0..n {
            for j in i..n {
                if q[i][j] != 0.0 {
                    m.add_hessian_entry(vars[i], vars[j], q[i][j]);
                }
            }
        }

        // Add 2 linear constraints.
        let mut row_coefs = Vec::new();
        let mut row_rhs = Vec::new();
        for _ in 0..2 {
            let coefs: Vec<f64> = (0..n).map(|_| rng.int(-2, 3) as f64).collect();
            let rhs = rng.int(1, 6) as f64;
            let mut e = LinExpr::new();
            for j in 0..n {
                if coefs[j] != 0.0 {
                    e.add_term(vars[j], coefs[j]);
                }
            }
            m.add_constr(e, ..=rhs);
            row_coefs.push(coefs);
            row_rhs.push(rhs);
        }

        // Brute-force oracle over all integer assignments.
        let total_assign: usize = ubs.iter().map(|&u| (u + 1) as usize).product();
        let mut best_bf = if sense == Sense::Minimize { f64::INFINITY } else { f64::NEG_INFINITY };
        for mut idx in 0..total_assign {
            let mut ivals = vec![0.0; n_int];
            for j in 0..n_int {
                let base = (ubs[j] + 1) as usize;
                ivals[j] = (idx % base) as f64;
                idx /= base;
            }
            let cand_obj = if n_cont == 0 {
                let feas = row_coefs.iter().zip(&row_rhs).all(|(a, &b)| {
                    let s: f64 = a.iter().zip(&ivals).map(|(ai, xi)| ai * xi).sum();
                    s <= b + 1e-9
                });
                if !feas {
                    continue;
                }
                let mut val = offset;
                for i in 0..n {
                    val += cs[i] * ivals[i];
                    for j in 0..n {
                        val += 0.5 * q[i][j] * ivals[i] * ivals[j];
                    }
                }
                val
            } else {
                // Fix integer vars in a continuous QP to get exact continuous completion.
                let mut sub = m.clone();
                for j in 0..n_int {
                    sub.set_bounds(vars[j], ivals[j]..=ivals[j]);
                }
                match sub.solve(&Options::default().relax_integrality(true)).unwrap() {
                    Outcome::Optimal(s) => s.objective(),
                    _ => continue,
                }
            };
            let better = if sense == Sense::Minimize { cand_obj < best_bf } else { cand_obj > best_bf };
            if better {
                best_bf = cand_obj;
            }
        }

        match m.solve(&opts).unwrap() {
            Outcome::Optimal(sol) => {
                assert!(best_bf.is_finite(), "trial {trial}: solver found optimal but brute force infeasible");
                for &v in &vars[..n_int] {
                    assert!((sol[v] - sol[v].round()).abs() < 1e-5, "trial {trial}: non-integral value {}", sol[v]);
                }
                let err = (sol.objective() - best_bf).abs() / best_bf.abs().max(1.0);
                assert!(err < 1e-4, "trial {trial} ({sense:?}): solver={} vs brute_force={}", sol.objective(), best_bf);
            }
            Outcome::Infeasible => {
                assert!(!best_bf.is_finite(), "trial {trial}: solver claimed infeasible but brute force found {best_bf}");
            }
            other => panic!("trial {trial}: unexpected outcome {other:?}"),
        }
    }
}

#[test]
fn cardinality_constrained_portfolio_miqp() {
    // Classic cardinality-constrained Markowitz portfolio MIQP:
    // select at most K = 3 of 8 assets with min-buy-in 0.1 * z_i <= x_i <= 0.6 * z_i,
    // sum x_i = 1, sum z_i <= 3, min 0.5 x^T Q x - r^T x.
    let mut m = Model::new(Sense::Minimize);
    let n = 8usize;
    let ret = [0.12, 0.10, 0.14, 0.08, 0.11, 0.13, 0.09, 0.15];
    let diag = [0.20, 0.15, 0.30, 0.10, 0.18, 0.25, 0.12, 0.35];
    let x: Vec<Var> = (0..n).map(|i| m.add_var(0.0..=0.6, -ret[i])).collect();
    let z: Vec<Var> = (0..n).map(|_| m.add_bin_var(0.0)).collect();

    for i in 0..n {
        m.add_quad_term(x[i], x[i], 0.5 * diag[i]);
        if i + 1 < n {
            m.add_quad_term(x[i], x[i + 1], 0.04);
        }
        m.add_constr(x[i] - 0.1 * z[i], 0.0..);
        m.add_constr(x[i] - 0.6 * z[i], ..=0.0);
    }
    let mut budget = LinExpr::new();
    let mut card = LinExpr::new();
    for i in 0..n {
        budget.add_term(x[i], 1.0);
        card.add_term(z[i], 1.0);
    }
    m.add_constr(budget, 1.0);
    m.add_constr(card, ..=3.0);

    let sol = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
    let chosen: usize = z.iter().filter(|&&zi| sol[zi] > 0.5).count();
    assert!(chosen <= 3, "cardinality violated: {chosen}");
    let sum_x: f64 = x.iter().map(|&xi| sol[xi]).sum();
    assert!((sum_x - 1.0).abs() < 1e-6);
    for i in 0..n {
        let zi = sol[z[i]].round();
        assert!((sol[z[i]] - zi).abs() < 1e-6);
        assert!(sol[x[i]] >= 0.1 * zi - 1e-6 && sol[x[i]] <= 0.6 * zi + 1e-6);
    }

    // Outer Approximation (default) and pure QP branch-and-bound (MostFractional)
    // must agree on the global optimum.
    let bnb_sol = m.solve(&Options::default().branching(feasible::Branching::MostFractional)).unwrap().into_optimal().unwrap();
    assert!((sol.objective() - bnb_sol.objective()).abs() < 1e-5, "OA={} vs BnB={}", sol.objective(), bnb_sol.objective());
}

#[test]
fn large_cardinality_portfolio_miqp_via_outer_approximation() {
    // 50-asset cardinality-constrained Markowitz portfolio MIQP (100 variables:
    // 50 continuous weights + 50 binaries, at most 8 assets chosen, 5-factor
    // covariance model) — exercises Outer Approximation scaling.
    let mut rng = Rng(0x7777_aaaa_3333_cccc);
    let mut m = Model::new(Sense::Minimize);
    let n = 50usize;
    let nf = 5usize;
    let x: Vec<Var> = (0..n).map(|_| m.add_var(0.0..=0.25, -(rng.int(5, 25) as f64) / 100.0)).collect();
    let z: Vec<Var> = (0..n).map(|_| m.add_bin_var(0.0)).collect();
    let f: Vec<Var> = (0..nf).map(|_| m.add_var(-5.0..=5.0, 0.0)).collect();

    for &xj in &x {
        m.add_quad_term(xj, xj, 0.2 + (rng.int(1, 10) as f64) / 20.0);
    }
    for &fk in &f {
        m.add_quad_term(fk, fk, 0.5);
    }
    for i in 0..n {
        m.add_constr(x[i] - 0.05 * z[i], 0.0..);
        m.add_constr(x[i] - 0.25 * z[i], ..=0.0);
    }
    for &fk in &f {
        let mut e = LinExpr::from(fk);
        for &xj in &x {
            if rng.chance(0.3) {
                e.add_term(xj, -(rng.int(-3, 3) as f64) / 10.0);
            }
        }
        m.add_constr(e, 0.0);
    }
    let mut budget = LinExpr::new();
    let mut card = LinExpr::new();
    for i in 0..n {
        budget.add_term(x[i], 1.0);
        card.add_term(z[i], 1.0);
    }
    m.add_constr(budget, 1.0);
    m.add_constr(card, ..=8.0);

    let sol = m.solve(&Options::default().mip_gap(1e-4)).unwrap().into_optimal().unwrap();
    let chosen: usize = z.iter().filter(|&&zi| sol[zi] > 0.5).count();
    assert!(chosen <= 8, "cardinality violated: {chosen}");
    let sum_x: f64 = x.iter().map(|&xi| sol[xi]).sum();
    assert!((sum_x - 1.0).abs() < 1e-5);
    for i in 0..n {
        let zi = sol[z[i]].round();
        assert!((sol[z[i]] - zi).abs() < 1e-5);
        assert!(sol[x[i]] >= 0.05 * zi - 1e-5 && sol[x[i]] <= 0.25 * zi + 1e-5);
    }
}

#[test]
fn perspective_miqp_agrees_with_bnb_and_scales_to_200_assets() {
    // 1. Signed semi-continuous diagonal MIQP (-0.5 z_i <= x_i <= 0.5 z_i):
    //    verify perspective-cut single-tree OA matches pure QP B&B exactly.
    let mut m = Model::new(Sense::Minimize);
    let n_small = 8usize;
    let lin = [-0.15, 0.12, -0.18, 0.14, -0.10, 0.16, -0.13, 0.11];
    let qd = [0.40, 0.30, 0.50, 0.35, 0.25, 0.45, 0.28, 0.32];
    let x: Vec<Var> = (0..n_small).map(|i| m.add_var(-0.5..=0.5, lin[i])).collect();
    let z: Vec<Var> = (0..n_small).map(|_| m.add_bin_var(0.02)).collect();
    for i in 0..n_small {
        m.add_quad_term(x[i], x[i], 0.5 * qd[i]);
        m.add_constr(x[i] - 0.5 * z[i], ..=0.0);
        m.add_constr(x[i] + 0.5 * z[i], 0.0..);
    }
    let mut sum_x = LinExpr::new();
    let mut card = LinExpr::new();
    for i in 0..n_small {
        sum_x.add_term(x[i], 1.0);
        card.add_term(z[i], 1.0);
    }
    m.add_constr(sum_x, 0.2);
    m.add_constr(card, ..=4.0);

    let oa_sol = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
    let bnb_sol = m.solve(&Options::default().branching(feasible::Branching::MostFractional)).unwrap().into_optimal().unwrap();
    assert!(
        (oa_sol.objective() - bnb_sol.objective()).abs() < 1e-5,
        "signed perspective OA={} vs BnB={}",
        oa_sol.objective(),
        bnb_sol.objective()
    );

    // 2. 200-asset 5-factor cardinality-constrained portfolio MIQP
    //    (405 variables, 200 binaries, at most 10 assets chosen).
    let mut rng = Rng(0x200a_55e7_f0c0_1234);
    let mut big = Model::new(Sense::Minimize);
    let n = 200usize;
    let nf = 5usize;
    let bx: Vec<Var> = (0..n).map(|_| big.add_var(0.0..=0.20, -(rng.int(5, 30) as f64) / 100.0)).collect();
    let bz: Vec<Var> = (0..n).map(|_| big.add_bin_var(0.0)).collect();
    let bf: Vec<Var> = (0..nf).map(|_| big.add_var(-5.0..=5.0, 0.0)).collect();
    for &xj in &bx {
        big.add_quad_term(xj, xj, 0.2 + (rng.int(1, 10) as f64) / 20.0);
    }
    for &fk in &bf {
        big.add_quad_term(fk, fk, 0.5);
    }
    for i in 0..n {
        big.add_constr(bx[i] - 0.04 * bz[i], 0.0..);
        big.add_constr(bx[i] - 0.20 * bz[i], ..=0.0);
    }
    for &fk in &bf {
        let mut e = LinExpr::from(fk);
        for &xj in &bx {
            if rng.chance(0.25) {
                e.add_term(xj, -(rng.int(-3, 3) as f64) / 10.0);
            }
        }
        big.add_constr(e, 0.0);
    }
    let mut budget = LinExpr::new();
    let mut card = LinExpr::new();
    for i in 0..n {
        budget.add_term(bx[i], 1.0);
        card.add_term(bz[i], 1.0);
    }
    big.add_constr(budget, 1.0);
    big.add_constr(card, ..=10.0);

    let bsol = big.solve(&Options::default().mip_gap(1e-4)).unwrap().into_optimal().unwrap();
    let chosen: usize = bz.iter().filter(|&&zi| bsol[zi] > 0.5).count();
    assert!(chosen <= 10, "cardinality violated: {chosen}");
    let total_w: f64 = bx.iter().map(|&xi| bsol[xi]).sum();
    assert!((total_w - 1.0).abs() < 1e-5);
    for i in 0..n {
        let zi = bsol[bz[i]].round();
        assert!((bsol[bz[i]] - zi).abs() < 1e-5);
        assert!(bsol[bx[i]] >= 0.04 * zi - 1e-5 && bsol[bx[i]] <= 0.20 * zi + 1e-5);
    }

    // 3. 30-asset non-diagonal diagonally-dominant Markowitz portfolio MIQP
    //    (exercises Gershgorin Q = D + R perspective + remainder OA decomposition).
    let mut nd = Model::new(Sense::Minimize);
    let n_nd = 30usize;
    let nx: Vec<Var> = (0..n_nd).map(|_| nd.add_var(0.0..=0.30, -(rng.int(5, 25) as f64) / 100.0)).collect();
    let nz: Vec<Var> = (0..n_nd).map(|_| nd.add_bin_var(0.0)).collect();
    for i in 0..n_nd {
        nd.add_quad_term(nx[i], nx[i], 0.25 + (rng.int(1, 10) as f64) / 20.0);
        if i + 1 < n_nd {
            nd.add_quad_term(nx[i], nx[i + 1], 0.04);
        }
        nd.add_constr(nx[i] - 0.05 * nz[i], 0.0..);
        nd.add_constr(nx[i] - 0.30 * nz[i], ..=0.0);
    }
    let mut nd_budget = LinExpr::new();
    let mut nd_card = LinExpr::new();
    for i in 0..n_nd {
        nd_budget.add_term(nx[i], 1.0);
        nd_card.add_term(nz[i], 1.0);
    }
    nd.add_constr(nd_budget, 1.0);
    nd.add_constr(nd_card, ..=6.0);
    let nd_sol = nd.solve(&Options::default().mip_gap(1e-4)).unwrap().into_optimal().unwrap();
    let nd_chosen: usize = nz.iter().filter(|&&zi| nd_sol[zi] > 0.5).count();
    assert!(nd_chosen <= 6, "non-diagonal cardinality violated: {nd_chosen}");
    let nd_sum: f64 = nx.iter().map(|&xi| nd_sol[xi]).sum();
    assert!((nd_sum - 1.0).abs() < 1e-5);

    // 4. Small non-diagonal diagonally-dominant MIQP: verify Gershgorin OA matches
    //    exact brute-force enumeration over all binary choices.
    let mut sm = Model::new(Sense::Minimize);
    let n_sm = 6usize;
    let sx: Vec<Var> = (0..n_sm).map(|i| sm.add_var(0.0..=0.5, -(i as f64 + 1.0) * 0.05)).collect();
    let sz: Vec<Var> = (0..n_sm).map(|_| sm.add_bin_var(0.0)).collect();
    for i in 0..n_sm {
        sm.add_quad_term(sx[i], sx[i], 0.4 + 0.05 * (i as f64));
        if i + 1 < n_sm {
            sm.add_quad_term(sx[i], sx[i + 1], 0.06);
        }
        sm.add_constr(sx[i] - 0.1 * sz[i], 0.0..);
        sm.add_constr(sx[i] - 0.5 * sz[i], ..=0.0);
    }
    let mut sm_bud = LinExpr::new();
    let mut sm_card = LinExpr::new();
    for i in 0..n_sm {
        sm_bud.add_term(sx[i], 1.0);
        sm_card.add_term(sz[i], 1.0);
    }
    sm.add_constr(sm_bud, 1.0);
    sm.add_constr(sm_card, ..=3.0);
    let oa_sol = sm.solve(&Options::default().mip_gap(1e-7)).unwrap().into_optimal().unwrap();
    let mut best_bf = f64::INFINITY;
    for mask in 0u32..(1 << n_sm) {
        if mask.count_ones() > 3 {
            continue;
        }
        let mut sub = sm.clone();
        for (i, &zi) in sz.iter().enumerate() {
            let v = if (mask >> i) & 1 == 1 { 1.0 } else { 0.0 };
            sub.set_bounds(zi, v..=v);
        }
        if let Ok(Outcome::Optimal(s)) = sub.solve(&Options::default().relax_integrality(true)) {
            best_bf = best_bf.min(s.objective());
        }
    }
    assert!((oa_sol.objective() - best_bf).abs() < 1e-4, "OA obj {} vs brute-force {best_bf}", oa_sol.objective());

    // 5. MIQP with tight objective_cutoff must not panic (returns Infeasible when no solution beats cutoff).
    let cut_res = sm.solve(&Options::default().objective_cutoff(best_bf - 1.0)).unwrap();
    assert!(matches!(cut_res, Outcome::Infeasible), "expected Infeasible under tight cutoff, got {cut_res:?}");

    // 6. QP IPM must report Limit::Interrupted (not Limit::Time) when interrupted.
    let intr = feasible::Interrupt::new();
    intr.trigger();
    let mut qm = Model::new(Sense::Minimize);
    let qx = qm.add_var(0.0.., -1.0);
    qm.add_quad_term(qx, qx, 1.0);
    let res = qm.solve(&Options::default().interrupt(&intr)).unwrap();
    assert!(
        matches!(res, Outcome::Stopped { limit: feasible::Limit::Interrupted, .. }),
        "expected Limit::Interrupted, got {res:?}"
    );
}

#[test]
fn second_order_cone_survives_a_round_trip_through_a_file() {
    // The cone `|(x, y)| <= t` says `t >= 0`. Written as `x^2 + y^2 - t^2 <= 0` without
    // that bound, it was read back as a non-convex row and refused.
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(.., 1.0);
    let y = m.add_var(.., 1.0);
    let t = m.add_var(..=2.0, 0.0);
    m.add_soc_constr(&[(x, 1.0), (y, 1.0)], t);
    let want = -(8.0f64.sqrt());
    let solve = |m: &Model| m.solve(&Options::default().threads(1)).unwrap().into_optimal().unwrap().objective();
    assert!((solve(&m) - want).abs() < 1e-6);

    let from_lp = feasible::io::lp::parse(&feasible::io::lp::to_string(&m)).unwrap();
    assert!((solve(&from_lp) - want).abs() < 1e-6, "LP: {}", solve(&from_lp));
    for format in [feasible::io::mps::MpsFormat::Free, feasible::io::mps::MpsFormat::Fixed] {
        let from_mps = feasible::io::mps::parse(&feasible::io::mps::to_string(&m, format), format).unwrap();
        assert!((solve(&from_mps) - want).abs() < 1e-6, "MPS {format:?}: {}", solve(&from_mps));
    }
    // the model itself keeps the bounds it was given
    assert_eq!(m.bounds(t), (f64::NEG_INFINITY, 2.0));
}

#[test]
fn qp_and_miqp_invariant_counterexamples() {
    // 1. Indicator detection must not mistake `2e-12 x - 10 z <= 1e-12` for `z = 0 => x <= 0`.
    //    True optimum: (x, z) = (0.5, 0), obj = -4.75.
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0..=10.0, -10.0);
    let z = m.add_bin_var(100.0);
    m.add_quad_term(x, x, 1.0);
    m.add_constr(2e-12 * x - 10.0 * z, ..=1e-12);
    m.add_constr(x - 10.0 * z, ..=0.5);
    let sol = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
    assert!((sol.objective() - (-4.75)).abs() < 1e-4, "expected -4.75, got {}", sol.objective());

    // 2. Infeasible MIQP whose continuous QP relaxation is unbounded must return Infeasible.
    let mut inf_miqp = Model::new(Sense::Minimize);
    let x0 = inf_miqp.add_var(0.0.., -1.0);
    let x1 = inf_miqp.add_bin_var(0.0);
    inf_miqp.add_quad_term(x1, x1, 0.5);
    inf_miqp.add_constr(2.0 * x1, 1.0..=1.0);
    let _ = x0;
    assert!(matches!(inf_miqp.solve(&Options::default()).unwrap(), Outcome::Infeasible));

    // 3. Small-scale strictly negative-definite QP Q = [-1e-9] must be rejected as non-convex.
    let mut nc = Model::new(Sense::Minimize);
    let u = nc.add_var(0.0..=10.0, 0.0);
    nc.add_hessian_entry(u, u, -1e-9);
    assert!(matches!(nc.solve(&Options::default()), Err(feasible::Error::Unsupported(_))));

    // 4. Large finite variable bounds [-1e308, 1e308] must not panic in QP IPM.
    let mut big_b = Model::new(Sense::Minimize);
    let w = big_b.add_var(-1e308..=1e308, -2.0);
    big_b.add_quad_term(w, w, 1.0);
    big_b.add_constr(w, ..=5.0);
    let _ = big_b.solve(&Options::default());

    // 5. Large-norm bounded QP must not falsely report Unbounded.
    let mut big_rhs = Model::new(Sense::Minimize);
    let xb = big_rhs.add_var(0.0.., -1.0);
    let sb = big_rhs.add_var(0.0.., 0.0);
    big_rhs.add_quad_term(xb, xb, 0.5e-20);
    big_rhs.add_constr(xb + sb, 1e11..=1e11);
    let out_rhs = big_rhs.solve(&Options::default()).unwrap();
    assert!(!matches!(out_rhs, Outcome::Unbounded), "bounded QP falsely reported Unbounded");

    // 6. Scale-invariant PSD check: -1e-8 * x^2 + 1e6 * y^2 has a negative
    //    eigenvalue despite the 1e14 diagonal spread and must be rejected.
    let mut mixed_nc = Model::new(Sense::Minimize);
    let mx = mixed_nc.add_var(0.0..=10.0, 0.0);
    let my = mixed_nc.add_var(0.0..=10.0, 0.0);
    mixed_nc.add_quad_term(mx, mx, -1e-8);
    mixed_nc.add_quad_term(my, my, 1e6);
    assert!(matches!(mixed_nc.solve(&Options::default()), Err(Error::Unsupported(_))));

    // 7. Coupled unbounded convex QP: min 0.5 * x^2 - y s.t. x + y >= 1, x, y >= 0
    //    recedes along (0, 1) with Q r = 0 and c^T r = -1 < 0 => Unbounded.
    let mut unb_c = Model::new(Sense::Minimize);
    let ux = unb_c.add_var(0.0.., 0.0);
    let uy = unb_c.add_var(0.0.., -1.0);
    unb_c.add_quad_term(ux, ux, 0.5);
    unb_c.add_constr(ux + uy, 1.0..);
    assert!(matches!(unb_c.solve(&Options::default()).unwrap(), Outcome::Unbounded));

    // 8. Loose int_tol (1e-2) on MIQP with large integer linking coefficient:
    //    relaxation has z = 0.004 (within int_tol=1e-2 of 0), 1000 z + y = 4, y in [0, 3].
    //    z = 0 is infeasible (needs y = 4 > 3); solver must return integral z = 1, y = 0.
    let mut tol_miqp = Model::new(Sense::Minimize);
    let tz = tol_miqp.add_bin_var(10.0);
    let ty = tol_miqp.add_var(0.0..=3.0, 0.0);
    tol_miqp.add_quad_term(ty, ty, 1.0);
    tol_miqp.add_constr(1000.0 * tz + ty, 4.0);
    // Wait: at z=1, 1000 + y = 4 => y = -996, allow y in [-1000, 3] so z=1 is feasible (y = -996)!
    tol_miqp.set_bounds(ty, -1000.0..=3.0);
    let mut t_opts = Options::default();
    t_opts.int_tol = 1e-2;
    let tsol = tol_miqp.solve(&t_opts).unwrap().into_optimal().unwrap();
    assert!((tsol[tz] - 1.0).abs() < 1e-8, "expected z=1, got {}", tsol[tz]);
    assert!((1000.0 * tsol[tz] + tsol[ty] - 4.0).abs() < 1e-5);

    // 9. Single-tree MIQP OA with suboptimal mip_start must not use an under-estimated
    //    linear objective cutoff that prunes the true QP optimum.
    //    min -20 z + 50 x^2 s.t. x >= z, z in {0, 1}, x in [0, 2]:
    //    at z = 0, x = 0 => QP obj = 0; at z = 1, x = 1 => QP obj = 30 (LP part is -20!).
    //    Passing mip_start = [1.0, 1.0] (QP obj 30, LP part -20) must still find z = 0, x = 0 (obj 0).
    let mut oa_start = Model::new(Sense::Minimize);
    let ox = oa_start.add_var(0.0..=2.0, 0.0);
    let oz = oa_start.add_bin_var(-20.0);
    oa_start.add_quad_term(ox, ox, 50.0);
    oa_start.add_constr(ox - oz, 0.0..);
    let osol = oa_start.solve(&Options::default().mip_start(vec![1.0, 1.0])).unwrap().into_optimal().unwrap();
    assert!(osol.objective().abs() < 1e-5, "mip_start pruned true optimum: obj={}", osol.objective());
}

/// Models that were answered wrongly. The optima of the first two come from enumerating the
/// integers exactly, with the QP over the rest solved from its KKT conditions; each quadratic
/// constraint of the other two leaves one point.
#[test]
fn small_quadratic_models_keep_their_true_optimum() {
    let cases = [
        // an incumbent was "repaired" by an LP without the curvature cuts, and pruned the optimum
        (
            -103.0 / 9.0,
            "\
NAME r\n\
OBJSENSE\n\
\x20   MAX\n\
ROWS\n\
\x20N obj\n\
\x20G r0\n\
\x20G r1\n\
\x20L r2\n\
\x20E r3\n\
COLUMNS\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x0 obj -5\n\
\x20x0 r0 -2\n\
\x20x0 r1 -3\n\
\x20x0 r3 7\n\
\x20M 'MARKER' 'INTEND'\n\
\x20x1 obj 1\n\
\x20x1 r2 5\n\
\x20x1 r3 9\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x2 obj 1\n\
\x20x2 r1 9\n\
\x20x2 r3 7\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x3 obj 2\n\
\x20x3 r0 -1\n\
\x20x3 r1 -9\n\
\x20x3 r2 -5\n\
\x20M 'MARKER' 'INTEND'\n\
\x20x4 obj 4\n\
\x20x4 r0 -9\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x5 obj -5\n\
\x20x5 r0 2\n\
\x20x5 r3 9\n\
\x20M 'MARKER' 'INTEND'\n\
RHS\n\
\x20rhs r0 11\n\
\x20rhs r1 -18\n\
\x20rhs r2 -19\n\
\x20rhs r3 11\n\
\x20rhs obj 1\n\
RANGES\n\
\x20rng r0 2\n\
\x20rng r1 -6\n\
BOUNDS\n\
\x20LO b x0 -2\n\
\x20UP b x0 5\n\
\x20FR b x1\n\
\x20LO b x2 -2\n\
\x20UP b x2 5\n\
\x20LO b x3 -2\n\
\x20UP b x3 5\n\
\x20FR b x4\n\
\x20LO b x5 -2\n\
\x20UP b x5 4\n\
QUADOBJ\n\
\x20x0 x0 -10\n\
\x20x0 x1 3\n\
\x20x0 x2 -2\n\
\x20x0 x3 10\n\
\x20x0 x4 3\n\
\x20x0 x5 -3\n\
\x20x1 x1 -5\n\
\x20x1 x2 -4\n\
\x20x1 x3 -3\n\
\x20x1 x4 -3\n\
\x20x1 x5 -2\n\
\x20x2 x2 -8\n\
\x20x2 x3 2\n\
\x20x2 x4 -4\n\
\x20x2 x5 -6\n\
\x20x3 x3 -10\n\
\x20x3 x4 -3\n\
\x20x3 x5 3\n\
\x20x4 x4 -6\n\
\x20x4 x5 -2\n\
\x20x5 x5 -5\n\
ENDATA\n\
",
        ),
        // no QP with fixed integers converged, and their leaves were closed: "infeasible"
        (
            -698.0 / 55.0,
            "\
NAME r\n\
OBJSENSE\n\
\x20   MIN\n\
ROWS\n\
\x20N obj\n\
\x20G r0\n\
\x20G r1\n\
\x20L r2\n\
\x20L r3\n\
\x20L r4\n\
COLUMNS\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x0 obj 5\n\
\x20x0 r1 -6\n\
\x20x0 r2 -3\n\
\x20x0 r4 5\n\
\x20M 'MARKER' 'INTEND'\n\
\x20x1 obj 3\n\
\x20x1 r1 4\n\
\x20x1 r2 5\n\
\x20x1 r3 1\n\
\x20x1 r4 -7\n\
\x20x2 obj -5\n\
\x20x2 r3 -1\n\
\x20x2 r4 -3\n\
\x20x3 obj -5\n\
\x20x3 r3 8\n\
\x20x4 obj -5\n\
\x20x4 r0 -1\n\
\x20x4 r2 -1\n\
\x20x5 obj -4\n\
\x20x5 r0 -3\n\
\x20x5 r3 7\n\
RHS\n\
\x20rhs r0 -15\n\
\x20rhs r1 -39\n\
\x20rhs r2 -23\n\
\x20rhs r3 47\n\
\x20rhs r4 30\n\
RANGES\n\
\x20rng r3 -1\n\
BOUNDS\n\
\x20LO b x0 3\n\
\x20UP b x0 4\n\
\x20FR b x1\n\
\x20LO b x2 1\n\
\x20LO b x3 -6\n\
\x20UP b x3 7\n\
\x20LO b x4 -2\n\
\x20MI b x5\n\
\x20UP b x5 4\n\
QUADOBJ\n\
\x20x0 x0 10\n\
\x20x0 x2 -5\n\
\x20x0 x3 5\n\
\x20x0 x4 1\n\
\x20x1 x1 5\n\
\x20x1 x2 -1\n\
\x20x1 x4 -2\n\
\x20x2 x2 3\n\
\x20x2 x3 -3\n\
\x20x3 x3 5\n\
\x20x4 x4 1\n\
ENDATA\n\
",
        ),
        // (x - 3)^2 <= 0 was infeasible by rounding
        (
            0.0,
            "\
NAME r\n\
OBJSENSE\n\
\x20   MAX\n\
ROWS\n\
\x20N obj\n\
\x20L r0\n\
\x20L r1\n\
COLUMNS\n\
\x20x0 obj 0\n\
\x20x0 r0 -5\n\
\x20x0 r1 -6\n\
RHS\n\
\x20rhs r0 22\n\
\x20rhs r1 -9\n\
BOUNDS\n\
\x20FR b x0\n\
QCMATRIX   r0\n\
\x20x0 x0 4\n\
QCMATRIX   r1\n\
\x20x0 x0 1\n\
ENDATA\n\
",
        ),
        // (x + 1)^2 <= 0, with other rows
        (
            5.0,
            "\
NAME r\n\
OBJSENSE\n\
\x20   MAX\n\
ROWS\n\
\x20N obj\n\
\x20L r0\n\
\x20G r1\n\
\x20L r2\n\
\x20E r3\n\
\x20G r4\n\
\x20G r5\n\
\x20L r6\n\
\x20L r7\n\
COLUMNS\n\
\x20x0 obj 1\n\
\x20x0 r0 8\n\
\x20x0 r4 -2\n\
\x20x0 r5 -7\n\
\x20x0 r6 2\n\
\x20x0 r7 5\n\
RHS\n\
\x20rhs r0 -5\n\
\x20rhs r1 -2\n\
\x20rhs r2 3\n\
\x20rhs r3 0\n\
\x20rhs r4 -1\n\
\x20rhs r5 0\n\
\x20rhs r6 -1\n\
\x20rhs r7 5\n\
\x20rhs obj -6\n\
RANGES\n\
\x20rng r0 5\n\
BOUNDS\n\
\x20FR b x0\n\
QCMATRIX   r6\n\
\x20x0 x0 1\n\
QCMATRIX   r7\n\
\x20x0 x0 4\n\
ENDATA\n\
",
        ),
    ];
    for (want, text) in cases {
        let m = feasible::io::mps::parse(text, feasible::io::MpsFormat::Free).unwrap();
        for threads in [1, 4] {
            for options in [Options::default(), Options::default().node_limit(1_000_000)] {
                match m.solve(&options.threads(threads)).unwrap() {
                    Outcome::Optimal(sol) => {
                        let z = sol.objective();
                        assert!((z - want).abs() <= 1e-4 * (1.0 + want.abs()), "{z} instead of {want}");
                    }
                    other => panic!("{other:?} instead of {want}"),
                }
            }
        }
    }
}
