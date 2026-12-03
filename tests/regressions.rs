//! Regression tests for correctness bugs fixed across simplex, presolve,
//! MIP, IPM, PDLP, IO parsers, and VIPR certification.

use feasible::{Method, Model, Options, Outcome, Sense, io};

#[test]
fn dup_col_mip_postsolve_preserves_primal_feasibility() {
    // Two parallel continuous columns merged by duplicate_columns, then forced
    // to a sum of 10 via a singleton row after fixing the binary variable.
    let mut m = Model::new(Sense::Minimize);
    let x0 = m.add_var(0.0..=10.0, 1.0);
    let x1 = m.add_var(0.0..=10.0, 1.0);
    let y = m.add_bin_var(1.0);
    m.add_constr(x0 + x1 - 10.0 * y, 0.0);
    m.add_constr(y, 1.0..);

    match m.solve(&Options::default().threads(1)).unwrap() {
        Outcome::Optimal(sol) => {
            let v0 = sol.value(x0);
            let v1 = sol.value(x1);
            let vy = sol.value(y);
            assert!((vy - 1.0).abs() < 1e-6, "y={vy}");
            assert!((v0 + v1 - 10.0).abs() < 1e-6, "x0={v0}, x1={v1}, sum={}", v0 + v1);
            assert!((sol.objective() - 11.0).abs() < 1e-6, "obj={}", sol.objective());
        }
        other => panic!("expected Optimal, got {other:?}"),
    }
}

#[test]
fn fractional_infeasible_integer_bounds_detected() {
    // Integer variable with no integer in [0.2, 0.8] must be Infeasible both
    // with and without presolve (tests mip_presolve dual_fixing and presolve).
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_int_var(0.2..=0.8, 1.0);
    let y = m.add_var(0.0..=10.0, 1.0);
    m.add_constr(x + y, ..=10.0);

    for pre in [true, false] {
        let out = m.solve(&Options::default().presolve(pre).threads(1)).unwrap();
        assert!(matches!(out, Outcome::Infeasible), "presolve={pre}: expected Infeasible, got {out:?}");
    }

    // Isolated integer variable with fractional bounds [0.2, 2.8]: optimum must
    // be integer x = 1.0, never fractional 0.2.
    let mut m2 = Model::new(Sense::Minimize);
    let xi = m2.add_int_var(0.2..=2.8, 1.0);
    match m2.solve(&Options::default().threads(1)).unwrap() {
        Outcome::Optimal(sol) => {
            assert!((sol.value(xi) - 1.0).abs() < 1e-6, "got non-integer {}", sol.value(xi));
        }
        other => panic!("expected Optimal(1.0), got {other:?}"),
    }
}

#[test]
fn dependent_equations_preserves_ill_scaled_independent_row() {
    // Row 0: x0 + x2 = 0
    // Row 1: 1e8*x0 + 1e8*x2 + 0.05*x1 = 0  => forces x1 = 0 despite 0.05 < 1e-9 * 1e8
    let mut m = Model::new(Sense::Minimize);
    let x0 = m.add_var(-10.0..=10.0, 0.0);
    let x1 = m.add_var(-10.0..=10.0, -1.0);
    let x2 = m.add_var(-10.0..=10.0, 0.0);
    m.add_constr(x0 + x2, 0.0);
    m.add_constr(1e8 * x0 + 1e8 * x2 + 0.05 * x1, 0.0);

    match m.solve(&Options::default().presolve(true).threads(1)).unwrap() {
        Outcome::Optimal(sol) => {
            assert!(sol.value(x1).abs() < 1e-6, "independent row dropped: x1={}", sol.value(x1));
            assert!(sol.objective().abs() < 1e-6, "obj={}", sol.objective());
        }
        other => panic!("expected Optimal(0), got {other:?}"),
    }
}

#[test]
fn ipm_power_of_two_bounds_no_nan() {
    // Bounds at exact powers of two (-2, -1, 1, 2) where `b ± |b| * 1e-16 == b`.
    let mut m = Model::new(Sense::Minimize);
    let x0 = m.add_var(1.0..=2.0, 1.0);
    let x1 = m.add_var(-2.0..=-1.0, -1.0);
    let x2 = m.add_var(1.0..=1.0 + 1e-12, 1.0);
    m.add_constr(x0 + x1 + x2, ..=5.0);
    m.add_constr(x0 - x1, 2.0..);

    match m.solve(&Options::default().method(Method::Barrier).presolve(false).threads(1)).unwrap() {
        Outcome::Optimal(sol) => {
            assert!(sol.objective().is_finite());
            // min x0 - x1 + x2 with x0=1, x1=-1, x2=1 => 3.0
            assert!((sol.objective() - 3.0).abs() < 1e-6, "obj={}", sol.objective());
        }
        other => panic!("expected Optimal, got {other:?}"),
    }
}

#[test]
fn pdlp_primal_and_dual_infeasible_not_unbounded() {
    // x0 >= 0 with cost -1 gives an immediate primal recession ray, while
    // x1..x3 form an infeasible cycle. Status must be Infeasible, not Unbounded.
    let mut m = Model::new(Sense::Minimize);
    let _x0 = m.add_var(0.0.., -1.0);
    let x1 = m.add_var(0.0.., 0.0);
    let x2 = m.add_var(0.0.., 0.0);
    let x3 = m.add_var(0.0.., 0.0);
    m.add_constr(x1 - x2, 1.0..);
    m.add_constr(x2 - x3, 0.0..);
    m.add_constr(x3 - x1, 0.0..);

    let out = m.solve(&Options::default().method(Method::Pdlp).presolve(false).threads(1)).unwrap();
    assert!(matches!(out, Outcome::Infeasible), "expected Infeasible, got {out:?}");
}

#[test]
fn mip_start_strips_lp_metadata_and_respects_cutoff() {
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_int_var(0.5..=2.5, 1.0); // valid integers: 1, 2
    let y = m.add_var(0.0..=10.0, 0.5);
    let c = m.add_constr(x + y, 2.0..);

    // Passing a fractional/out-of-bounds start (0.0) clamps to integer 1.0 (which
    // is optimal with y = 1.0, obj = 1.5), exercising the path where solve_from_start
    // returns start_sol directly; it must not leak fixed-LP duals/basis/certified_bound.
    let opts = Options::default().mip_start(vec![0.0, 1.0]).threads(1);
    match m.solve(&opts).unwrap() {
        Outcome::Optimal(sol) => {
            assert!((sol.value(x) - 1.0).abs() < 1e-6, "x={}", sol.value(x));
            assert!((sol.objective() - 1.5).abs() < 1e-6, "obj={}", sol.objective());
            assert!(sol.dual(c).is_none());
            assert!(sol.reduced_cost(x).is_none());
            assert!(sol.basis().is_none());
            assert!(sol.certified_bound().is_none());
        }
        other => panic!("expected Optimal, got {other:?}"),
    }

    // NaN start must not panic.
    let out = m.solve(&Options::default().mip_start(vec![f64::NAN, 1.0]).threads(1)).unwrap();
    assert!(matches!(out, Outcome::Optimal(_)));

    // User objective_cutoff tighter than start (1.0 < 1.5) must not return start.
    let out = m.solve(&Options::default().mip_start(vec![1.0, 1.0]).objective_cutoff(1.0).threads(1)).unwrap();
    assert!(matches!(out, Outcome::Infeasible), "expected Infeasible under cutoff 1.0, got {out:?}");
}

#[test]
fn lp_parser_binary_intersects_bounds_and_rejects_overflow() {
    let src = "\
Minimize
 x + y
Subject To
 c1: x + y >= 1
Bounds
 x = 0
Binary
 x y
End
";
    let m = io::lp::parse(src).unwrap();
    assert_eq!(m.bounds(m.var_by_name("x").unwrap()), (0.0, 0.0));
    assert_eq!(m.bounds(m.var_by_name("y").unwrap()), (0.0, 1.0));

    // Overflowed float and invalid infinite constraint RHS must return Err, not panic.
    assert!(io::lp::parse("Minimize\n 1e400\nEnd\n").is_err());
    assert!(io::lp::parse("Minimize\n x\nSubject To\n c1: x = inf\nEnd\n").is_err());
    assert!(io::lp::parse("Minimize\n x\nSubject To\n c1: x <= -inf\nEnd\n").is_err());
}

#[test]
fn mps_parser_mi_and_objsense_col0() {
    let src = "\
NAME T
OBJSENSE
MAX
ROWS
 N OBJ
 L R1
COLUMNS
 X1 OBJ 1
 X1 R1 1
 X2 OBJ 1
 X2 R1 -1
RHS
 RHS R1 5
BOUNDS
 MI BND X1
 FR BND X2
ENDATA
";
    let m = io::mps::parse(src, io::MpsFormat::Free).unwrap();
    assert_eq!(m.sense(), Sense::Maximize);
    assert_eq!(m.bounds(m.var_by_name("X1").unwrap()), (f64::NEG_INFINITY, 0.0));
    assert_eq!(m.bounds(m.var_by_name("X2").unwrap()), (f64::NEG_INFINITY, f64::INFINITY));
}

#[test]
fn mip_prune_tol_with_large_obj_offset() {
    // User optimum is -1.0 while internal obj_offset is -1000.0 (internal z_inc = 1000.0).
    // With mip_gap = 1e-3, a suboptimal 0.0 incumbent must NOT prune the -1.0 optimum.
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_bin_var(-1.0);
    let y = m.add_var(1000.0..=1000.0, 1.0);
    m.set_obj_offset(-1000.0);
    m.add_constr(x + y, ..=1001.0);

    match m.solve(&Options::default().mip_gap(1e-3).presolve(false).threads(1)).unwrap() {
        Outcome::Optimal(sol) => {
            assert!((sol.objective() - (-1.0)).abs() < 1e-6, "pruned optimal node: obj={}", sol.objective());
        }
        other => panic!("expected Optimal(-1.0), got {other:?}"),
    }
}

#[cfg(feature = "exact")]
#[test]
fn vipr_certificate_with_nonzero_obj_offset() {
    use std::process::Command;
    if !Command::new("python3").arg("--version").output().is_ok_and(|o| o.status.success()) {
        return;
    }
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_bin_var(2.0);
    let y = m.add_bin_var(3.0);
    m.set_obj_offset(10.0);
    m.add_constr(x + y, 1.0..);

    let path = std::env::temp_dir().join(format!("feasible-vipr-offset-{}.vipr", std::process::id()));
    let file = std::fs::File::create(&path).unwrap();
    let (out, _) = m.write_certificate(&Options::default().threads(1), file).unwrap();
    assert!(matches!(out, Outcome::Optimal(_)));

    let check = Command::new("python3").arg("tools/vipr_check.py").arg(&path).output().unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(check.status.success(), "vipr_check failed: {}", String::from_utf8_lossy(&check.stdout));
}

#[cfg(feature = "exact")]
#[test]
fn vipr_certificate_multiple_big_m_rows() {
    use feasible::LinExpr;
    use std::process::Command;
    if !Command::new("python3").arg("--version").output().is_ok_and(|o| o.status.success()) {
        return;
    }
    let mut m = Model::new(Sense::Minimize);
    let x1 = m.add_var(0.0..=5.0, 1.0);
    let x2 = m.add_var(0.0..=5.0, 1.0);
    let y1 = m.add_bin_var(2.0);
    let y2 = m.add_bin_var(2.0);
    // Two loose big-M rows tightened in tighten_rows
    m.add_constr(LinExpr::from(x1) - 100.0 * y1, ..=0.0);
    m.add_constr(LinExpr::from(x2) - 100.0 * y2, ..=0.0);
    m.add_constr(x1 + x2, 3.0..);

    let path = std::env::temp_dir().join(format!("feasible-vipr-bigm-{}.vipr", std::process::id()));
    let file = std::fs::File::create(&path).unwrap();
    let (out, _) = m.write_certificate(&Options::default().threads(1), file).unwrap();
    assert!(matches!(out, Outcome::Optimal(_)));

    let check = Command::new("python3").arg("tools/vipr_check.py").arg(&path).output().unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(check.status.success(), "vipr_check failed: {}", String::from_utf8_lossy(&check.stdout));
}

#[test]
fn integer_presolve_aggregate_and_duplicate_cols() {
    use feasible::LinExpr;
    // Exact integer aggregation: z = x + 2*y (z implied free integer),
    // plus duplicate integer columns u, v with lambda = 1 and dominated integer column w.
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_int_var(0.0..=5.0, 2.0);
    let y = m.add_int_var(0.0..=5.0, 3.0);
    let z = m.add_int_var(0.0..=20.0, 1.0);
    let u = m.add_bin_var(4.0);
    let v = m.add_bin_var(4.0);
    let w = m.add_int_var(0.0..=5.0, 10.0); // dominated by u2 (cost 3, unbounded above)
    let u2 = m.add_int_var(0.0.., 3.0);

    // z - x - 2*y = 0 (exact integer aggregation eliminates z)
    m.add_constr(LinExpr::from(z) - x - 2.0 * y, 0.0..=0.0);
    // z + u + v + w + u2 >= 4
    m.add_constr(z + u + v + w + u2, 4.0..);
    // 2*z + u + v + w + u2 >= 7
    m.add_constr(2.0 * z + u + v + w + u2, 7.0..);

    let with_pre = m.solve(&Options::default().presolve(true).threads(1)).unwrap();
    let no_pre = m.solve(&Options::default().presolve(false).threads(1)).unwrap();
    match (with_pre, no_pre) {
        (Outcome::Optimal(s1), Outcome::Optimal(s2)) => {
            assert!((s1.objective() - s2.objective()).abs() < 1e-6, "obj mismatch: {} vs {}", s1.objective(), s2.objective());
            for j in 0..m.num_vars() {
                let v = s1.value(feasible::Var::from_index(j));
                assert!((v - v.round()).abs() < 1e-6, "var {j} not integral: {v}");
            }
        }
        other => panic!("expected Optimal/Optimal, got {other:?}"),
    }
}

#[test]
fn concurrent_lp_matches_simplex_and_restores_duals() {
    // Build a sparse 600-row x 600-col LP (m + n = 1200 >= 1000) so `solve_concurrent`
    // actually races dual simplex against barrier + crossover.
    let mut m = Model::new(Sense::Minimize);
    let n = 600;
    let x: Vec<_> = (0..n).map(|j| m.add_var(0.0..=10.0, ((j * 7 + 3) % 19) as f64 - 5.0)).collect();
    for i in 0..n {
        let j1 = (i + 1) % n;
        let j2 = (i * 3 + 5) % n;
        m.add_constr(x[i] + 0.5 * x[j1] + 0.25 * x[j2], 1.0..=8.0);
    }
    let conc = m.solve(&Options::default().concurrent(true).threads(2)).unwrap();
    let seq = m.solve(&Options::default().concurrent(false).threads(1)).unwrap();
    match (conc, seq) {
        (Outcome::Optimal(s1), Outcome::Optimal(s2)) => {
            assert!((s1.objective() - s2.objective()).abs() <= 1e-6 * (1.0 + s2.objective().abs()));
            assert!(s1.basis().is_some(), "concurrent LP should return a basis");
            assert!(s1.certified_bound().is_some(), "concurrent LP should return a certified dual bound");
        }
        other => panic!("expected Optimal/Optimal, got {other:?}"),
    }
}

#[test]
fn maximize_with_obj_offset_presolve_lp_and_mip() {
    // LP with Maximize + nonzero obj_offset exercising FreeColSingleton, Doubleton,
    // and two-column dominance in presolve + dual/basis postsolve.
    let mut lp = Model::new(Sense::Maximize);
    lp.set_obj_offset(42.5);
    let x0 = lp.add_var(0.0.., 5.0);
    let x1 = lp.add_var(0.0..=4.0, 2.0);
    let x2 = lp.add_var(0.0..=10.0, 3.0);
    let x3 = lp.add_var(0.0..=20.0, 1.0);
    lp.add_constr(x0 + 2.0 * x1 + x2, ..=10.0);
    lp.add_constr(x2 - x3, 0.0);
    let (Outcome::Optimal(p1), Outcome::Optimal(p0)) = (
        lp.solve(&Options::default().presolve(true).threads(1)).unwrap(),
        lp.solve(&Options::default().presolve(false).threads(1)).unwrap(),
    ) else {
        panic!("expected Optimal LP");
    };
    assert!((p1.objective() - p0.objective()).abs() < 1e-6, "LP obj {} vs {}", p1.objective(), p0.objective());
    assert!(p1.basis().is_some() && p1.certified_bound().is_some());

    // MIP with Maximize + nonzero obj_offset exercising alternating MIP<->LP presolve.
    let mut mip = Model::new(Sense::Maximize);
    mip.set_obj_offset(-17.25);
    let b0 = mip.add_bin_var(4.0);
    let b1 = mip.add_bin_var(3.0);
    let s = mip.add_var(0.0..=10.0, 1.0);
    mip.add_constr(s - 2.0 * b0, 0.0);
    mip.add_constr(s + 2.0 * b1, ..=3.0);
    let (Outcome::Optimal(m1), Outcome::Optimal(m0)) = (
        mip.solve(&Options::default().presolve(true).threads(1)).unwrap(),
        mip.solve(&Options::default().presolve(false).threads(1)).unwrap(),
    ) else {
        panic!("expected Optimal MIP");
    };
    assert!((m1.objective() - m0.objective()).abs() < 1e-6, "MIP obj {} vs {}", m1.objective(), m0.objective());
}

#[test]
fn root_heuristics_produce_feasible_integral_incumbent() {
    // Mixed-integer knapsack/linking model stopped at node 1 (no cuts, no presolve):
    // root heuristics (rounding, diving, RENS, FP) must only accept feasible integer solutions.
    let mut m = Model::new(Sense::Minimize);
    let y: Vec<_> = (0..12).map(|i| m.add_bin_var((i % 5 + 1) as f64)).collect();
    let x: Vec<_> = (0..12).map(|i| m.add_var(0.0..=10.0, 0.5 + (i % 3) as f64)).collect();
    for i in 0..12 {
        m.add_constr(x[i] - 5.0 * y[i], ..=0.0);
    }
    m.add_constr(x.iter().copied().sum::<feasible::LinExpr>(), 18.0..);
    let opts = Options::default().presolve(false).cuts(false).node_limit(1).threads(1);
    let best = match m.solve(&opts).unwrap() {
        Outcome::Optimal(s) => Some(s),
        Outcome::Stopped { best, .. } => best,
        other => panic!("unexpected outcome {other:?}"),
    };
    let sol = best.expect("root heuristics should find a feasible incumbent");
    for &yi in &y {
        let v = sol.value(yi);
        assert!((v - v.round()).abs() <= 1e-6 && (-1e-6..=1.0 + 1e-6).contains(&v), "binary {v} invalid");
    }
    let sum_x: f64 = x.iter().map(|&xi| sol.value(xi)).sum();
    assert!(sum_x >= 18.0 - 1e-6, "demand constraint violated: sum_x={sum_x}");
    for i in 0..12 {
        assert!(sol.value(x[i]) <= 5.0 * sol.value(y[i]) + 1e-6, "linking row {i} violated");
    }
}

#[test]
fn crafted_quad_overflow_returns_parse_error() {
    let lp_text = "Minimize\n obj: [ 1e308 x ^ 2 ]\nSubject To\n c1: x >= 0\nEnd\n";
    assert!(matches!(feasible::io::lp::parse(lp_text), Err(feasible::Error::Parse { .. })));

    let mps_text = "NAME Q\nROWS\n N OBJ\n G C1\nCOLUMNS\n X OBJ 0 C1 1\nRHS\n R C1 0\nQUADOBJ\n X X 1e308\n X X 1e308\nENDATA\n";
    assert!(matches!(feasible::io::mps::parse(mps_text, feasible::io::MpsFormat::Free), Err(feasible::Error::Parse { .. })));
}

#[test]
fn set_objective_clears_quadratic_terms() {
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0..=5.0, 0.0);
    m.add_quad_term(x, x, 1.0);
    assert!(m.has_quadratic());
    m.set_objective(-2.0 * x);
    assert!(!m.has_quadratic());
    let sol = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
    assert!((sol.objective() - (-10.0)).abs() < 1e-7);
}

#[test]
fn pdlp_large_rhs_and_adjacent_ipm_bounds_do_not_panic() {
    // PDLP must not overflow `bnorm` to +Inf and panic in `f64::clamp`.
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0.., 1.0);
    m.add_constr(x, 1e155..);
    let sol = m.solve(&Options::default().method(feasible::Method::Pdlp).presolve(false)).unwrap().into_optimal().unwrap();
    assert!((sol[x] - 1e155).abs() <= 1e148);

    // Barrier IPM must handle adjacent f64 bounds [1.0, 1.0.next_up()] cleanly without 0/0 NaN.
    let mut adj = Model::new(Sense::Minimize);
    let a = adj.add_var(1.0..=1.0f64.next_up(), 1.0);
    let b = adj.add_var(0.0..=5.0, 2.0);
    adj.add_constr(a + b, 2.0..);
    let sol_adj =
        adj.solve(&Options::default().method(feasible::Method::Barrier).presolve(false)).unwrap().into_optimal().unwrap();
    assert!((sol_adj.objective() - 3.0).abs() < 1e-7);
}

#[test]
fn mip_unbounded_or_infeasible_with_implied_int_and_cutoff() {
    // 1. Implied integer on unbounded MIP must not infinitely recurse.
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_int_var(0.0.., -1.0);
    let y = m.add_var(0.0.., -1.0);
    m.add_constr(x - y, 0.0..=0.0);
    assert!(matches!(m.solve(&Options::default().presolve(false)).unwrap(), Outcome::Unbounded));

    // 2. Unbounded MIP with objective_cutoff must still return Unbounded (not Infeasible).
    let mut u = Model::new(Sense::Minimize);
    let _z = u.add_int_var(0.0.., -1.0);
    assert!(matches!(u.solve(&Options::default().presolve(false).objective_cutoff(-1.0)).unwrap(), Outcome::Unbounded));
}
