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

/// A leaf with all its integers fixed was given up with "integer leaf failed validation"
/// when its LP point missed a row by an amount that is noise in one of its two scales.
#[test]
fn a_leaf_missed_by_noise_on_a_scaled_row_is_settled() {
    let cases = [
        // the point misses a row that scaling enlarged: the LP over the continuous columns has the answer
        (
            19400.0 / 481.0,
            "\
NAME p\n\
ROWS\n\
\x20N obj\n\
\x20G r0\n\
\x20E r1\n\
\x20G r2\n\
\x20G r3\n\
\x20E r4\n\
\x20G r5\n\
COLUMNS\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x0 r0 20.0\n\
\x20x0 r1 130.0\n\
\x20x0 r2 -200.0\n\
\x20M 'MARKER' 'INTEND'\n\
\x20x1 obj 40.0\n\
\x20x1 r0 -50.0\n\
\x20x1 r3 1.3\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x2 r1 5.0\n\
\x20x2 r2 200.0\n\
\x20x2 r4 -600.0\n\
\x20x2 r5 0.0002\n\
\x20M 'MARKER' 'INTEND'\n\
\x20x3 r0 6000.0\n\
\x20x4 r0 2.0\n\
\x20x4 r4 30.0\n\
\x20x4 r5 -2e-05\n\
\x20x5 r0 -0.0006\n\
\x20x5 r1 0.0296\n\
\x20x5 r3 8e-05\n\
\x20x5 r4 -0.12\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x6 r4 1000.0\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x7 r1 50.0\n\
\x20x7 r2 300.0\n\
\x20x7 r5 -0.0002\n\
\x20M 'MARKER' 'INTEND'\n\
RHS\n\
\x20rhs r1 1130.0\n\
\x20rhs r3 4.0\n\
\x20rhs r4 -2770.0\n\
\x20rhs r5 -0.0004\n\
BOUNDS\n\
ENDATA\n\
",
        ),
        // that LP holds a row that scaling shrank to its tolerance, which is not enough in the row's own units
        (
            0.0,
            "\
NAME p\n\
ROWS\n\
\x20N obj\n\
\x20L r0\n\
\x20G r1\n\
\x20G r2\n\
\x20G r3\n\
\x20G r4\n\
\x20L r5\n\
COLUMNS\n\
\x20x0 r0 40.0\n\
\x20x0 r5 -2000.0\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x1 r1 -200.0\n\
\x20x1 r3 0.28\n\
\x20M 'MARKER' 'INTEND'\n\
\x20x2 r0 -0.8\n\
\x20x2 r1 33.0\n\
\x20x2 r5 470.0\n\
RHS\n\
\x20rhs r1 2000.0\n\
\x20rhs r3 0.142\n\
\x20rhs r5 30000.0\n\
BOUNDS\n\
ENDATA\n\
",
        ),
    ];
    for (want, text) in cases {
        let m = io::mps::parse(text, io::MpsFormat::Free).unwrap();
        for presolve in [false, true] {
            let sol = m.solve(&Options::default().threads(1).presolve(presolve)).unwrap().into_optimal().unwrap();
            assert!((sol.objective() - want).abs() < 1e-6, "presolve {presolve}: {} instead of {want}", sol.objective());
        }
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
    // `MI` moves the lower bound and leaves the upper one alone
    assert_eq!(m.bounds(m.var_by_name("X1").unwrap()), (f64::NEG_INFINITY, f64::INFINITY));
    assert_eq!(m.bounds(m.var_by_name("X2").unwrap()), (f64::NEG_INFINITY, f64::INFINITY));

    // the same on an integer column, which is not made binary; an upper bound given
    // before or after the `MI` stays
    let src = "\
NAME T
ROWS
 N OBJ
 L R1
COLUMNS
 MARKER 'MARKER' 'INTORG'
 X1 OBJ -1 R1 1
 X2 OBJ -1 R1 1
 X3 OBJ -1 R1 1
 X4 OBJ -1 R1 1
 MARKER 'MARKER' 'INTEND'
RHS
 RHS R1 5
BOUNDS
 MI BND X1
 UP BND X2 3
 MI BND X2
 MI BND X3
 UP BND X3 4
ENDATA
";
    let m = io::mps::parse(src, io::MpsFormat::Free).unwrap();
    let bounds = |name: &str| m.bounds(m.var_by_name(name).unwrap());
    assert_eq!(bounds("X1"), (f64::NEG_INFINITY, f64::INFINITY));
    assert_eq!(bounds("X2"), (f64::NEG_INFINITY, 3.0));
    assert_eq!(bounds("X3"), (f64::NEG_INFINITY, 4.0));
    assert_eq!(bounds("X4"), (0.0, 1.0));
    assert!(m.vars().all(|v| m.is_integer(v)));
}

#[test]
fn a_big_m_switch_never_leaves_its_row_broken() {
    // Under a big-M of 1e6 a binary within its tolerance of zero still lets a flux
    // through. Whatever the answer, every row of it must hold: ROOM on iJR904 was
    // reported optimal with rows broken by 0.997 once its binaries were rounded.
    let two = || {
        let mut m = Model::new(Sense::Minimize);
        let x = m.add_var(0.5..=1e6, 0.0);
        let y = m.add_bin_var(1.0);
        m.add_constr(x - 1e6 * y, ..=0.0);
        m
    };
    // a chain of fluxes, each allowed above a small threshold only by its switch
    let chain = || {
        let mut m = Model::new(Sense::Minimize);
        let v: Vec<feasible::Var> = (0..8).map(|_| m.add_var(0.0..=999_999.0, 0.0)).collect();
        let y: Vec<feasible::Var> = (0..8).map(|_| m.add_bin_var(1.0)).collect();
        for j in 0..8 {
            let w = 1e-3 * (j + 1) as f64;
            m.add_constr(v[j] - (999_999.0 - w) * y[j], ..=w);
            if j > 0 {
                m.add_constr(v[j] - v[j - 1], (0.0, 0.0));
            }
        }
        m.add_constr(v[7], 0.9..);
        m
    };
    for (name, m, want) in [("two", two(), 1.0), ("chain", chain(), 8.0)] {
        for presolve in [true, false] {
            for int_tol in [1e-6, 1e-9] {
                let opts = Options::default().threads(1).presolve(presolve).tolerances(1e-7, 1e-7, int_tol);
                let sol = m.solve(&opts).unwrap().into_optimal().unwrap();
                let v = m.violations(&sol, false);
                let at = format!("{name}, presolve {presolve}, integrality {int_tol}");
                assert!(v.constr <= 1e-6 && v.bound <= 1e-6, "{at}: {v:?}");
                assert!(v.integrality.unwrap() <= int_tol, "{at}: {v:?}");
                if int_tol < 1e-6 {
                    // no binary can be a zero that carries flux: every switch the flux
                    // needs is on
                    assert!((sol.objective() - want).abs() < 1e-6, "{at}: {}", sol.objective());
                }
            }
        }
    }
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
fn qcp_is_optimal_only_when_the_gap_is_closed() {
    // min c'x over the ball |x - a| <= 2 has the optimum c'a - 2|c|. The outer
    // approximation stopped after 60 rounds and called whatever it had optimal: from five
    // variables on the objective was off by several percent. Cutting planes then needed
    // seconds at 20 variables and never got close at 80 (#108); the conic interior-point
    // method takes a few dozen iterations at any size.
    for n in [2usize, 5, 8, 20, 80, 1000, 20_000] {
        let c: Vec<f64> = (0..n).map(|j| ((7 * j + 3) % 11) as f64 / 5.0 - 1.0).collect();
        let a: Vec<f64> = (0..n).map(|j| ((5 * j + 1) % 13) as f64 / 2.0 - 3.0).collect();
        let mut m = Model::new(Sense::Minimize);
        let xs: Vec<_> = c.iter().map(|&cj| m.add_var(.., cj)).collect();
        let q: Vec<_> = xs.iter().map(|&x| (x, x, 1.0)).collect();
        let mut lin = feasible::LinExpr::new();
        for (&x, &aj) in xs.iter().zip(&a) {
            lin.add_term(x, -2.0 * aj);
        }
        m.add_quad_constr(&q, lin, 4.0 - a.iter().map(|v| v * v).sum::<f64>());
        let want = c.iter().zip(&a).map(|(c, a)| c * a).sum::<f64>() - 2.0 * c.iter().map(|v| v * v).sum::<f64>().sqrt();
        let tol = 1e-6 * (1.0 + want.abs());
        let s = m.solve(&Options::default().threads(1)).unwrap().into_optimal().unwrap();
        assert!((s.objective() - want).abs() <= tol, "n={n}: {} for {want}", s.objective());
        assert!(s.stats().best_bound <= want + tol, "n={n}: bound {}", s.stats().best_bound);
        assert!(m.violations(&s, false).max_primal() <= 1e-6, "n={n}");
    }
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
fn sos2_with_two_members_apart_is_not_called_unbounded() {
    // The relaxation is unbounded in the free `x2` until the SOS2 set is branched on. With
    // `x3` fixed at zero the set had two members left that may be non-zero, `x2` and `x1`,
    // which are not adjacent; that was taken for a set with nothing left to decide and
    // the model was reported unbounded.
    let mut m = Model::new(Sense::Minimize);
    let x0 = m.add_var(0.0..=2.0, -5.0);
    let x1 = m.add_var(0.5..=3.5, -5.0);
    let x2 = m.add_var(.., 3.0);
    let x3 = m.add_var(0.0, 5.0);
    m.add_constr(4.0 * x2 + 2.0 * x3, ..=4.0);
    m.add_constr(1.0 * x2, ..=2.0);
    m.add_constr(-3.0 * x0 - 4.0 * x1, ..=-6.0);
    m.add_sos2(&[(x2, 1.0), (x3, 2.0), (x1, 3.0)]);
    m.add_sos1(&[(x3, 1.0), (x1, 2.0), (x0, 3.0)]);
    let sol = m.solve(&Options::default().threads(1)).unwrap().into_optimal().unwrap();
    assert!((sol.objective() + 17.5).abs() < 1e-7, "{}", sol.objective());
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

#[test]
fn primal_simplex_small_uniform_coefs_and_farkas_tiny_entry() {
    // 1. Uniform 5e-8 coefficients in primal simplex: bounded LP with unique
    //    optimum -2e7 must not drop pivot column entries as noise and claim Unbounded.
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0.., -1.0);
    let y = m.add_var(0.0.., -1.0);
    m.add_constr(5e-8 * x + 5e-8 * y, ..=1.0);
    let sol = m
        .solve(&Options::default().method(Method::Primal).presolve(false).threads(1))
        .unwrap()
        .into_optimal()
        .expect("bounded small-coef LP must be Optimal");
    assert!((sol.objective() - (-2e7)).abs() <= 1e-5 * 2e7, "obj={}", sol.objective());
    assert!(5e-8 * sol[x] + 5e-8 * sol[y] <= 1.0 + 1e-9);

    // 2. Tiny uncancelled -1e-13 coefficient with huge variable upper bound:
    //    x = 0, x + 1e-13 y >= 1, 0 <= y <= 1e14 is feasible (y = 1e13, obj = 1e13),
    //    so verify_infeasible must not drop the 1e-13 entry and claim Infeasible.
    let mut f = Model::new(Sense::Minimize);
    let fx = f.add_var(0.0..=0.0, 0.0);
    let fy = f.add_var(0.0..=1e14, 1.0);
    f.add_constr(fx + 1e-13 * fy, 1.0..);
    let fsol = f
        .solve(&Options::default().presolve(false).threads(1))
        .unwrap()
        .into_optimal()
        .expect("feasible tiny-coef LP must be Optimal");
    assert!((fsol.objective() - 1e13).abs() <= 1e-4 * 1e13, "obj={}", fsol.objective());
}

#[test]
fn tiny_coefficient_does_not_stop_the_solution_pool() {
    // Issue #111. Scaling turns the 1.05e-10 into the only entry of a row that can
    // restore feasibility, at 2e-8, under a variable whose scaled range is 3e7. Too
    // small to pivot on, and yet a step across the range moves the row by 0.75.
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(-2.0..=-1.5, 2.0);
    let z = m.add_bin_var(0.0);
    m.add_constr(-3.0 * x + 1.05e-10 * z, ..=6.0 + 1.05e-10);
    m.add_constr(-3.0 * x - 1.5000000001 * z, 4.4999999999..);
    for pool in 1..=3 {
        for presolve in [true, false] {
            let opts = Options::default().threads(1).pool_limit(pool).presolve(presolve);
            let sol = m.solve(&opts).unwrap().into_optimal().unwrap();
            assert!((sol.objective() + 3.0).abs() < 1e-6, "pool {pool}, presolve {presolve}: {}", sol.objective());
        }
    }
}

#[test]
fn extreme_scale_lp_and_presolve_domain_costs() {
    // 1. Extreme 1e305 coefficients must not overflow to +/-Inf during geometric equilibration.
    let mut big = Model::new(Sense::Minimize);
    let bx = big.add_var(0.0..=10.0, 1.0);
    big.add_constr(1e305 * bx, 1e305..);
    let bsol = big.solve(&Options::default().presolve(false).threads(1)).unwrap().into_optimal().unwrap();
    assert!((bsol[bx] - 1.0).abs() < 1e-6);

    // 2. Duplicate columns with tiny opposite-sign costs (+4e-13 vs -4e-13) on [0, 1e12]
    //    with x1 + x2 = 1e12 have optimum x1 = 0, x2 = 1e12 (obj = -0.4) and must not be
    //    merged into x1 (which would flip the objective to +0.4).
    let mut dup = Model::new(Sense::Minimize);
    let x1 = dup.add_var(0.0..=1e12, 4e-13);
    let x2 = dup.add_var(0.0..=1e12, -4e-13);
    dup.add_constr(x1 + x2, 1e12);
    let mut d_opts = Options::default().threads(1);
    d_opts.dual_tol = 1e-15;
    let s_pre = dup.solve(&d_opts.clone().presolve(true)).unwrap().into_optimal().unwrap();
    let s_raw = dup.solve(&d_opts.presolve(false)).unwrap().into_optimal().unwrap();
    assert!((s_pre.objective() - (-0.4)).abs() < 1e-6, "presolved obj={}", s_pre.objective());
    assert!((s_pre.objective() - s_raw.objective()).abs() < 1e-6);
}

#[test]
fn pdlp_and_barrier_honor_iteration_limit() {
    let mut m = Model::new(Sense::Minimize);
    let n = 30;
    let xs: Vec<_> = (0..n).map(|i| m.add_var(0.0..=10.0, -((i % 7 + 1) as f64))).collect();
    for i in 0..n {
        m.add_constr(xs[i] + 2.0 * xs[(i + 1) % n] + 0.5 * xs[(i + 3) % n], ..=12.0);
    }
    for method in [Method::Pdlp, Method::Barrier] {
        let out = m.solve(&Options::default().method(method).presolve(false).iteration_limit(1).threads(1)).unwrap();
        match out {
            Outcome::Stopped { limit: feasible::Limit::Iterations, .. } => {}
            Outcome::Optimal(sol) => assert!(sol.stats().iterations <= 1, "{method:?} exceeded iteration_limit=1"),
            other => panic!("{method:?}: expected Stopped(Iterations), got {other:?}"),
        }
    }
}

#[test]
fn mip_distinct_large_costs_best_bound_and_primal_tol() {
    // 1. Nearby large costs (1e7 vs 1e7 + 0.5) are NOT integer multiples of a 1e7 step:
    //    x + y >= 1 with x, y binary must pick x (1e7) rather than stopping at y (1e7 + 0.5).
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_bin_var(10_000_000.0);
    let y = m.add_bin_var(10_000_000.5);
    m.add_constr(x + y, 1.0..);
    let sol = m
        .solve(&Options::default().mip_start(vec![0.0, 1.0]).mip_gap(0.0).presolve(false).threads(1))
        .unwrap()
        .into_optimal()
        .unwrap();
    assert!((sol[x] - 1.0).abs() < 1e-6 && sol[y].abs() < 1e-6, "picked suboptimal binary: x={}, y={}", sol[x], sol[y]);

    // 2. With a loose mip_gap, stats().best_bound must remain a valid global bound (<= true_opt).
    let mut gm = Model::new(Sense::Minimize);
    let b0 = gm.add_bin_var(10.0);
    let b1 = gm.add_bin_var(12.0);
    let b2 = gm.add_bin_var(15.0);
    gm.add_constr(b0 + b1 + b2, 2.0..);
    let true_opt = 22.0;
    let gsol = gm.solve(&Options::default().mip_gap(0.5).presolve(false).threads(1)).unwrap().into_optimal().unwrap();
    assert!(
        gsol.stats().best_bound <= true_opt + 1e-6,
        "best_bound {} exceeded true optimum {true_opt}",
        gsol.stats().best_bound
    );

    // 3. primal_tol > int_tol must terminate cleanly to an integral feasible optimum.
    let mut pm = Model::new(Sense::Minimize);
    let px = pm.add_int_var(0.0..=5.0, 1.0);
    let py = pm.add_int_var(0.0..=5.0, 2.0);
    pm.add_constr(px + py, 3.0..);
    let mut p_opts = Options::default().threads(1);
    p_opts.primal_tol = 1e-4;
    p_opts.int_tol = 1e-6;
    let psol = pm.solve(&p_opts).unwrap().into_optimal().unwrap();
    assert!((psol.objective() - 3.0).abs() < 1e-5);
}

#[test]
fn lp_writer_renames_variables_called_like_a_section() {
    // `sos`, `indicator` and `indicators` open a section when they start a line, as a
    // variable does in the list of integers; written under those names the list was cut
    // short or the file was refused.
    for name in ["sos", "SOS", "indicator", "indicators"] {
        let mut m = Model::new(Sense::Maximize);
        let a = m.add_int_var(0.0..=3.5, 1.0);
        let b = m.add_int_var(0.0..=2.5, 1.0);
        m.set_var_name(a, name);
        m.set_var_name(b, "b");
        m.add_constr(a + b, ..=4.5);
        let text = feasible::io::lp::to_string(&m);
        let back = feasible::io::lp::parse(&text).unwrap_or_else(|e| panic!("{name}: {e}\n{text}"));
        assert_eq!(back.num_vars(), 2, "{name}:\n{text}");
        assert!(back.vars().all(|v| back.is_integer(v)), "{name}:\n{text}");
        let sol = back.solve(&Options::default()).unwrap().into_optimal().unwrap();
        assert!((sol.objective() - 4.0).abs() < 1e-9, "{name}: {}", sol.objective());
    }
}

#[test]
fn lp_and_mps_parser_and_writer_edge_cases() {
    // 1. Order-independent negative bounds, `Subject To:` with colon, `min:` row label,
    //    scalar-multiplied `[ ... ] / 2e-1` quadratic block, and unused [0, +inf) column.
    let lp_src = "\
Minimize
 obj: x + y + 0.5 [ 0.4 x ^ 2 ] / 2e-1
Subject To:
 min: x - y <= 0
Bounds:
 x <= -5
 x >= -10
 y <= -3
 z >= 0
End
";
    let m = io::lp::parse(lp_src).unwrap();
    let vx = m.var_by_name("x").unwrap();
    let vy = m.var_by_name("y").unwrap();
    assert_eq!(m.bounds(vx), (-10.0, -5.0));
    assert_eq!(m.bounds(vy), (f64::NEG_INFINITY, -3.0));
    assert!(m.var_by_name("z").is_some());
    // 0.5 * (0.4 x^2) / 0.2 = 1.0 * x^2; on x in [-10, -5], y in [-4, -3],
    // min (x + y + x^2) is attained at x = -5, y = -4 => -5 - 4 + 25 = 16.0.
    let mut m_bounded = m.clone();
    m_bounded.set_bounds(vy, -4.0..=-3.0);
    let sol = m_bounded.solve(&Options::default()).unwrap().into_optimal().unwrap();
    assert!((sol.objective() - 16.0).abs() < 1e-5, "obj={}", sol.objective());

    // Round-tripping through LP text preserves unused [0, +inf) variable `z`.
    let m_rt = io::lp::parse(&io::lp::to_string(&m_bounded)).unwrap();
    assert_eq!(m_rt.num_vars(), m_bounded.num_vars());

    // Malformed chained bounds must be rejected.
    assert!(io::lp::parse("Minimize\n x\nBounds\n 1 <= x >= 5\nEnd\n").is_err());
    assert!(io::lp::parse("Minimize\n x\nBounds\n 5 = x <= 10\nEnd\n").is_err());

    // 2. Extreme ranged row [-1e308, 1e308] and integer var with lb = 2, ub = +inf round-trip.
    let mut ext = Model::new(Sense::Minimize);
    let ix = ext.add_int_var(2.0.., 1.0);
    let cx = ext.add_var(0.0..=10.0, 1.0);
    ext.add_constr(ix + cx, -1e308..=1e308);
    ext.add_constr(ix, 5.0..); // optimal ix = 5, cx = 0 => obj = 5 (would fail if ub(ix) clamped to 1!)

    let ext_lp = io::lp::parse(&io::lp::to_string(&ext)).unwrap();
    assert!((ext_lp.solve(&Options::default()).unwrap().into_optimal().unwrap().objective() - 5.0).abs() < 1e-6);

    for fmt in [io::MpsFormat::Free, io::MpsFormat::Fixed] {
        let ext_mps = io::mps::parse(&io::mps::to_string(&ext, fmt), fmt).unwrap();
        let msol = ext_mps.solve(&Options::default()).unwrap().into_optimal().unwrap();
        assert!((msol.objective() - 5.0).abs() < 1e-6, "{fmt:?} obj={}", msol.objective());
    }
}

#[test]
fn iis_ignores_objective_cutoff_and_handles_convex_qp() {
    // 1. Feasible LP with a strict objective_cutoff is still feasible (IIS must be None).
    let mut feas = Model::new(Sense::Minimize);
    let x = feas.add_var(0.0..=10.0, 1.0);
    feas.add_constr(x, 5.0..);
    assert!(feas.compute_iis(&Options::default().objective_cutoff(1.0)).unwrap().is_none());

    // 2. Infeasible convex QP: IIS strips quadratic objective and finds minimal linear conflict.
    let mut inf_qp = Model::new(Sense::Minimize);
    let qx = inf_qp.add_var(0.0..=10.0, -2.0);
    inf_qp.add_quad_term(qx, qx, 1.0);
    let c1 = inf_qp.add_constr(qx, 6.0..);
    let c2 = inf_qp.add_constr(qx, ..=3.0);
    let _c_ok = inf_qp.add_constr(qx, ..=9.0);
    let iis = inf_qp.compute_iis(&Options::default()).unwrap().expect("infeasible QP must yield an IIS");
    assert!(iis.minimal);
    assert!(iis.members.contains(&feasible::IisMember::Constr(c1)));
    assert!(iis.members.contains(&feasible::IisMember::Constr(c2)));
    assert_eq!(iis.members.len(), 2);
}

#[test]
fn indicator_implied_by_the_bounds_adds_no_noise_coefficient() {
    // `-3 x <= 6` holds for every `x` in `[-2, -1.5]`, so its big-M is zero. It was written
    // as the padding of the activity, `1e-10`, and the node LPs of the pool search failed
    // on the row ("no acceptable pivot in the dual simplex").
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(-2.0..=-1.5, 2.0);
    let z = m.add_bin_var(0.0);
    m.add_indicator(z, true, -3.0 * x, 6.0);
    for opts in [Options::default().threads(1).pool_limit(3), Options::default().threads(1).presolve(false)] {
        let sol = m.solve(&opts).unwrap().into_optimal().unwrap();
        assert!((sol.objective() + 3.0).abs() < 1e-9, "{}", sol.objective());
    }

    // The binary in its own row: its coefficient and the big-M one nearly cancelled.
    let mut m = Model::new(Sense::Maximize);
    let a = m.add_var(-1.0, 4.0);
    let b = m.add_var(-2.0..=-1.5, 2.0);
    let c = m.add_var(-0.5..=3.0, -4.0);
    let z = m.add_bin_var(-2.0);
    m.add_indicator(z, false, 2.0 * a + b - 2.0 * z, ..=-4.0);
    m.add_indicator(z, true, -1.0 * a - b - z, 2.0);
    let _ = c;
    for opts in [Options::default().threads(1).pool_limit(3), Options::default().threads(1).presolve(false).cuts(false)] {
        let sol = m.solve(&opts).unwrap().into_optimal().unwrap();
        assert!((sol.objective() + 6.0).abs() < 1e-7, "{}", sol.objective());
    }
}

#[test]
fn cancellation_big_m_safe_cuts_and_qp_certified_bound() {
    // 1. Catastrophic cancellation in presolve & Savelsbergh coefficient tightening:
    //    `1e12 * x1 - 1e12 * x2 + 2 * y <= 1` with `x1, x2 in [1, 2]`, `y in {0, 1}`.
    //    At x1 = x2 = 1.0, y = 0 is feasible, and with x1 = 1, x2 = 1 + 1e-12 (continuous),
    //    y = 1 is also feasible (`1e12 * (1) - 1e12 * (1 + 1e-12) + 2 = 1 <= 1`)!
    let mut cm = Model::new(Sense::Maximize);
    let x1 = cm.add_var(1.0..=2.0, 0.0);
    let x2 = cm.add_var(1.0..=2.0, -1.0);
    let y = cm.add_bin_var(10.0);
    cm.add_constr(1e12 * x1 - 1e12 * x2 + 2.0 * y, ..=1.0);
    let sol_pre = cm.solve(&Options::default().threads(1).presolve(true)).unwrap().into_optimal().unwrap();
    let sol_nopre = cm.solve(&Options::default().threads(1).presolve(false)).unwrap().into_optimal().unwrap();
    assert!((sol_pre.value(y) - 1.0).abs() < 1e-5, "cancellation presolve cut off y=1: y={}", sol_pre.value(y));
    assert!((sol_pre.objective() - sol_nopre.objective()).abs() < 1e-4);

    // 2. Big-M MIP (M = 1e7) exercising outward-rounded safe GMI cuts, safe node
    //    dual bounds, and reduced-cost fixing against exact brute-force enumeration:
    let mut bm = Model::new(Sense::Minimize);
    let b0 = bm.add_bin_var(3.0);
    let b1 = bm.add_bin_var(5.0);
    let b2 = bm.add_bin_var(7.0);
    let s = bm.add_var(0.0..=1e7, 1e-6);
    bm.add_constr(2.0 * b0 + 3.0 * b1 + 4.0 * b2, 5.0..);
    bm.add_constr(s - 1e7 * b0, ..=0.0);
    bm.add_constr(s + 1e7 * b1, 1e4..);
    // Brute-force over (b0, b1, b2) in {0,1}^3:
    // - b1 = 0 => need s >= 1e4 => forces b0 = 1 (so s <= 1e7); then 2(1) + 0 + 4 b2 >= 5 => b2 = 1:
    //   cost = 3 + 0 + 7 + 1e-6 * 1e4 = 10.01.
    // - b1 = 1 => s = 0 satisfies s + 1e7 >= 1e4; need 2 b0 + 3 + 4 b2 >= 5 => b0 = 1, b2 = 0:
    //   cost = 3 + 5 + 0 + 0 = 8.0 (unique optimum!).
    let bsol = bm.solve(&Options::default().threads(2)).unwrap().into_optimal().unwrap();
    assert!((bsol.objective() - 8.0).abs() < 1e-5, "big-M MIP wrong optimum: {}", bsol.objective());
    assert!(bsol.stats().best_bound <= 8.0 + 1e-5);
    let bviol = bm.violations(&bsol, false);
    assert!(bviol.bound_rel <= 1e-6 && bviol.constr_rel <= 1e-6 && bviol.integrality.unwrap() <= 1e-6);

    // 3. Rank-deficient duplicate-equality LP and certified Farkas infeasible LP under Barrier,
    //    plus convex QP outward-rounded `certified_bound()` under Minimize and Maximize.
    let mut rdlp = Model::new(Sense::Minimize);
    let u = rdlp.add_var(0.0..=10.0, 2.0);
    let v = rdlp.add_var(0.0..=10.0, 3.0);
    rdlp.add_constr(u + v, 4.0);
    rdlp.add_constr(2.0 * u + 2.0 * v, 8.0); // linearly dependent equality row
    let rd_sol = rdlp
        .solve(&Options::default().method(feasible::Method::Barrier).presolve(false).threads(1))
        .unwrap()
        .into_optimal()
        .unwrap();
    assert!((rd_sol.objective() - 8.0).abs() < 1e-6);

    let mut inf_bar = Model::new(Sense::Minimize);
    let bx = inf_bar.add_var(0.0..=3.0, 1.0);
    let by = inf_bar.add_var(0.0..=3.0, 1.0);
    inf_bar.add_constr(bx + by, 8.0..);
    assert!(matches!(
        inf_bar.solve(&Options::default().method(feasible::Method::Barrier).presolve(false).threads(1)).unwrap(),
        Outcome::Infeasible
    ));

    for sense in [Sense::Minimize, Sense::Maximize] {
        let sgn = if sense == Sense::Maximize { -1.0 } else { 1.0 };
        let mut qp = Model::new(sense);
        qp.set_obj_offset(12.5);
        let q0 = qp.add_var(0.0..=10.0, sgn * (-4.0));
        let q1 = qp.add_var(0.0..=10.0, sgn * (-2.0));
        qp.add_quad_term(q0, q0, sgn * 1.0);
        qp.add_quad_term(q1, q1, sgn * 2.0);
        qp.add_constr(q0 + q1, 3.0..=8.0);
        let qsol = qp.solve(&Options::default().threads(1)).unwrap().into_optimal().unwrap();
        let cert = qsol.certified_bound().expect("convex QP should populate certified_bound");
        if sense == Sense::Minimize {
            assert!(cert <= qsol.objective() + 1e-6 && (qsol.objective() - cert) < 1e-4, "cert={cert} obj={}", qsol.objective());
        } else {
            assert!(cert >= qsol.objective() - 1e-6 && (cert - qsol.objective()) < 1e-4, "cert={cert} obj={}", qsol.objective());
        }
    }
}

/// A small network LP: balance rows over flows bounded at +-999999, sources and sinks, and
/// one column whose coefficients span six orders of magnitude, which is what makes scaling
/// magnify some columns several hundred times. Flux balance models of metabolic networks
/// have this shape, and it is where issue #81 was found.
fn wide_bounded_network_lp(seed: u64, nodes: usize, arcs: usize) -> (Model, Vec<feasible::Var>) {
    use feasible::LinExpr;
    let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    let mut int = |lo: i64, hi: i64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        lo + (state % (hi - lo + 1) as u64) as i64
    };
    let big = 999999.0;
    let mut m = Model::new(Sense::Maximize);
    let mut rows: Vec<LinExpr> = (0..nodes).map(|_| LinExpr::new()).collect();
    let mut vars = Vec::new();
    // sources and sinks: every node can drain, a few can be fed
    for (i, row) in rows.iter_mut().enumerate() {
        let v = m.add_var(if i % 7 == 0 { -10.0 } else { 0.0 }..=big, 0.0);
        row.add_term(v, -1.0);
        vars.push(v);
    }
    // arcs, a third of them reversible
    for _ in 0..arcs {
        let v = m.add_var(if int(0, 2) == 0 { -big } else { 0.0 }..=big, 0.0);
        for t in 0..int(2, 4) {
            let i = int(0, nodes as i64 - 1) as usize;
            let c = [1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 0.5][int(0, 6) as usize];
            rows[i].add_term(v, if t % 2 == 0 { -c } else { c });
        }
        vars.push(v);
    }
    let drain = m.add_var(0.0..=big, 1.0);
    for row in rows.iter_mut() {
        if int(0, 2) == 0 {
            row.add_term(drain, -(int(1, 6000) as f64) / 1000.0 * [1.0, 0.01, 0.0001, 50.0][int(0, 3) as usize]);
        }
    }
    vars.push(drain);
    for row in rows {
        m.add_constr(row, 0.0);
    }
    (m, vars)
}

#[test]
fn magnified_columns_at_wide_bounds_solve_without_presolve() {
    // Issue #81. One column of the network is held at its optimum by an equality row and
    // every other column is then maximised and minimised in turn, without presolve. Some of
    // these solves failed with "no acceptable pivot in the dual simplex". The bound
    // tolerance was applied to scaled values, so a column that scaling had magnified was
    // held to a tighter tolerance than the caller's, below the rounding noise of flows
    // sitting at their +-999999 bounds, and the dual simplex was left with an infeasibility
    // it could neither pivot away nor prove.
    //
    // The tolerance itself is tested in `lp::engine`. This pins one model on which it was
    // the cause. The equality row puts the model exactly on its optimal face, which was a
    // cause of its own on other seeds: see `lp_held_on_its_optimal_face_is_solved`.
    let (mut m, vars) = wide_bounded_network_lp(8, 12, 30);
    let first = m.solve(&Options::default()).unwrap().into_optimal().expect("the network LP has an optimum");
    let held = *vars.last().unwrap();
    m.add_constr(held, first.objective());
    m.set_obj(held, 0.0);
    for sense in [Sense::Maximize, Sense::Minimize] {
        m.set_sense(sense);
        for (t, &v) in vars.iter().enumerate() {
            m.set_obj(v, 1.0);
            let tag = format!("column {t}, {sense:?}");
            let out = m.solve(&Options::default().presolve(false).threads(1)).unwrap_or_else(|e| panic!("{tag}: {e}"));
            // feasible and bounded by construction: anything but an optimum is wrong
            let Outcome::Optimal(sol) = &out else { panic!("{tag}: {out:?}") };
            let viol = m.violations(sol, true);
            assert!(viol.bound_rel <= 1e-7 && viol.constr_rel <= 1e-7, "{tag}: violations {viol:?}");
            m.set_obj(v, 0.0);
        }
    }
}

/// Hold the last column of a network LP at `1 + past` times its optimum with an equality
/// row, then maximise and minimise every column in turn without presolve, handing each
/// outcome to `check`. With `past` zero the model is feasible only on its optimal face,
/// that is, only to within rounding.
fn each_solve_on_the_optimal_face(
    (seed, nodes, arcs): (u64, usize, usize),
    past: f64,
    mut check: impl FnMut(&Model, String, Result<Outcome, feasible::Error>),
) {
    let (mut m, vars) = wide_bounded_network_lp(seed, nodes, arcs);
    let first = m.solve(&Options::default()).unwrap().into_optimal().expect("the network LP has an optimum");
    assert!(first.objective() > 1.0, "seed {seed}: an optimum worth holding");
    let held = *vars.last().unwrap();
    m.add_constr(held, first.objective() * (1.0 + past));
    m.set_obj(held, 0.0);
    for sense in [Sense::Maximize, Sense::Minimize] {
        m.set_sense(sense);
        for (t, &v) in vars.iter().enumerate() {
            m.set_obj(v, 1.0);
            let out = m.solve(&Options::default().presolve(false).threads(1));
            check(&m, format!("seed {seed}, column {t}, {sense:?}"), out);
            m.set_obj(v, 0.0);
        }
    }
}

#[test]
fn lp_held_on_its_optimal_face_is_solved() {
    // Issue #90. On these the dual simplex reached a row that was outside its bound by a
    // little more than the tolerance and had no pivot, could not prove the model
    // infeasible (it is not, to within tolerance), and failed with "no acceptable pivot
    // in the dual simplex". Two shapes of it: a violation the tolerances of the row's
    // other variables take up between them (seeds 16 and 32), and a row whose every
    // candidate is a bound flip, which together bring it back to within rounding (seed
    // 117 has those). The larger models have rows where a step that small is lost in the
    // rounding of the value it moves.
    for shape in [(16, 12, 30), (32, 12, 30), (117, 12, 30), (8, 20, 60), (40, 20, 60)] {
        each_solve_on_the_optimal_face(shape, 0.0, |m, tag, out| {
            let out = out.unwrap_or_else(|e| panic!("{tag}: {e}"));
            // feasible and bounded by construction: anything but an optimum is wrong
            let Outcome::Optimal(sol) = &out else { panic!("{tag}: {out:?}") };
            let viol = m.violations(sol, true);
            assert!(viol.bound_rel <= 1e-7 && viol.constr_rel <= 1e-7, "{tag}: violations {viol:?}");
        });
    }
}

#[test]
fn lp_held_just_past_its_optimum_is_infeasible() {
    // The other side of issue #90: the same models with the column held a billionth
    // beyond its optimum. That is infeasible by thousands of tolerances, and by nothing
    // next to the +-999999 bounds the proof is made of, so the proof was turned down and
    // the solve failed the same way. A proof is now also taken when its margin is more
    // than the tolerances of all the variables in it could make up.
    for shape in [(16, 12, 30), (32, 12, 30), (8, 20, 60)] {
        each_solve_on_the_optimal_face(shape, 1e-9, |_, tag, out| {
            let out = out.unwrap_or_else(|e| panic!("{tag}: {e}"));
            assert!(matches!(out, Outcome::Infeasible), "{tag}: {out:?}");
        });
    }
}

#[test]
fn primal_simplex_does_not_call_a_feasible_program_infeasible() {
    // Issue #79. One column at a time of a small network is fixed at zero (in a flux
    // balance model, a reaction deletion) and the program solved with `Method::Primal`:
    // warm from the basis of the unchanged network, cold, and cold without presolve. Every
    // such program is feasible, since zero flow is, yet some were reported `Infeasible`:
    // phase 1 stopped with violations of rounding-noise size on columns that scaling had
    // magnified, and the verdict was never checked. It is now reported only on a Farkas
    // certificate that holds; without one the dual simplex is given the model.
    for seed in [22, 31, 52] {
        let (base, vars) = wide_bounded_network_lp(seed, 12, 30);
        for tol in [1e-8, 1e-9] {
            let opts = |method| Options::default().method(method).threads(1).concurrent(false).tolerances(tol, tol, 1e-6);
            let wild = base.solve(&opts(Method::Auto)).unwrap().into_optimal().unwrap();
            let basis = wild.basis().cloned().unwrap();
            for (column, &v) in vars.iter().enumerate() {
                let mut m = base.clone();
                m.set_bounds(v, (0.0, 0.0));
                let expected = m.solve(&Options::default()).unwrap().into_optimal().unwrap().objective();
                let runs = [
                    ("warm", opts(Method::Primal).warm_start(basis.clone())),
                    ("cold", opts(Method::Primal)),
                    ("cold, no presolve", opts(Method::Primal).presolve(false)),
                ];
                for (name, o) in runs {
                    let tag = format!("seed {seed}, tolerance {tol:e}, column {column}, {name}");
                    match m.solve(&o) {
                        Ok(Outcome::Optimal(sol)) => {
                            let err = (sol.objective() - expected).abs() / (1.0 + expected.abs());
                            assert!(err < 1e-5, "{tag}: objective {} instead of {expected}", sol.objective());
                        }
                        Ok(other) => panic!("{tag}: {other:?}"),
                        Err(e) => panic!("{tag}: {e}"),
                    }
                }
            }
        }
    }
}

#[test]
fn primal_simplex_proves_infeasibility_with_unbounded_columns() {
    // The other side of issue #79: `Method::Primal` reports `Infeasible` only on a
    // certificate, and the certificate must not be lost to a reduced cost of 1e-16 on a
    // column without an upper bound. Rows `a_i x <= b_i` over `x >= 0`, plus a nonnegative
    // combination of them contradicted by one: infeasible by construction.
    for seed in [41u64, 133, 194] {
        let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
        let mut int = |lo: i64, hi: i64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            lo + (state % (hi - lo + 1) as u64) as i64
        };
        let (rows, cols) = (30, 50);
        let mut m = Model::new(Sense::Minimize);
        let vars: Vec<_> = (0..cols).map(|_| m.add_var(0.0.., int(-3, 3) as f64)).collect();
        let mut combination = vec![0.0; cols];
        let mut rhs = 0.0;
        for _ in 0..rows {
            let mut row = feasible::LinExpr::new();
            let weight = int(0, 3) as f64;
            let b = int(1, 20) as f64;
            for j in 0..cols {
                if int(0, 3) == 0 {
                    let c = int(-4, 4) as f64 * [1.0, 1.0, 0.01, 100.0][int(0, 3) as usize];
                    row.add_term(vars[j], c);
                    combination[j] += weight * c;
                }
            }
            rhs += weight * b;
            m.add_constr(row, ..=b);
        }
        let mut contradiction = feasible::LinExpr::new();
        for j in 0..cols {
            contradiction.add_term(vars[j], combination[j]);
        }
        m.add_constr(contradiction, rhs + 1.0..);
        for presolve in [true, false] {
            let opts = Options::default().method(Method::Primal).threads(1).concurrent(false).presolve(presolve);
            match m.solve(&opts) {
                Ok(Outcome::Infeasible) => {}
                Ok(other) => panic!("seed {seed}, presolve {presolve}: {other:?}"),
                Err(e) => panic!("seed {seed}, presolve {presolve}: {e}"),
            }
        }
    }
}

#[test]
fn warm_start_basis_of_the_wrong_dimensions_is_an_error() {
    // Issue #99. A basis that does not fit the model was dropped without a word and the
    // solve ran cold, so a basis gone stale (a row added since, a model read back in
    // another order) showed only as a loop of solves several times slower than it
    // should be.
    use feasible::{Basis, BasisStatus, Error};
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var((0.0, 1.0), 1.0);
    m.add_constr(x, ..=0.5);
    let first = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
    let fits = first.basis().expect("an LP solve returns a basis").clone();

    let wrong = [
        Basis::new(vec![BasisStatus::Basic; 7], vec![BasisStatus::AtLower; 9]),
        Basis::new(vec![BasisStatus::Basic; 2], vec![BasisStatus::AtLower; 1]),
        Basis::new(vec![BasisStatus::Basic; 1], vec![]),
    ];
    for basis in &wrong {
        let err = m.solve(&Options::default().warm_start(basis.clone())).expect_err("the basis does not fit");
        let Error::InvalidModel(text) = &err else { panic!("{err:?}") };
        assert!(text.contains("1 and 1"), "the message names the model's dimensions: {text}");
        assert!(matches!(m.solver(&Options::default().warm_start(basis.clone())), Err(Error::InvalidModel(_))));
        // with presolve too, which would otherwise never look at the basis
        let o = Options::default().warm_start(basis.clone()).presolve_warm_start(true);
        assert!(matches!(m.solve(&o), Err(Error::InvalidModel(_))));
    }
    // the model's own basis is taken, and stops fitting when the model grows a row
    assert!(m.solve(&Options::default().warm_start(fits.clone())).unwrap().is_optimal());
    m.add_constr(x, ..=0.25);
    assert!(matches!(m.solve(&Options::default().warm_start(fits)), Err(Error::InvalidModel(_))));
}

#[test]
fn reduced_cost_fixing_starts_from_the_bound_of_the_root_lp() {
    // Without presolve the bound of 3.5 on the integer `x3` reaches the search as it is,
    // and the root LP has `x3` at 2, where propagation put its upper bound. Reduced-cost
    // fixing measured its step from the 3.5, fixed `x3 >= 2`, and cut off the optimum
    // at `x3 = 1`: the solve returned 2 as optimal.
    let mut m = Model::new(Sense::Maximize);
    let x0 = m.add_bin_var(-5.0);
    let _x1 = m.add_var(0.0..=2.5, 0.0);
    let x2 = m.add_bin_var(2.0);
    let x3 = m.add_int_var(0.5..=3.5, 5.0);
    let x4 = m.add_var(-1.5..=0.5, 0.0);
    let x5 = m.add_int_var(-3.0..=0.0, 3.0);
    m.add_constr(4.0 * x2 + 3.0 * x3 + 2.0 * x4 + 4.0 * x5, ..=0.5);
    m.add_constr(3.0 * x2 - 3.0 * x5, ..=6.5);
    m.add_constr(-3.0 * x0 - 4.0 * x5, 0.0..=3.0);
    m.add_constr(-3.0 * x0, -6.0..);
    for presolve in [false, true] {
        let opts = Options::default().threads(1).presolve(presolve).cuts(false);
        let sol = m.solve(&opts).unwrap().into_optimal().unwrap();
        assert!((sol.objective() - 5.0).abs() < 1e-9, "presolve {presolve}: {}", sol.objective());
        assert!((sol[x3] - 1.0).abs() < 1e-9);
    }
}

/// Multiplying the rows by a constant changes no answer. With entries around 1e9 a row dual
/// of the wrong sign passed the absolute tolerance, which made a vertex far from the optimum
/// "optimal", and the search closed integral leaves at such a vertex.
#[test]
fn rows_with_only_huge_entries_keep_their_optimum() {
    let inf = f64::INFINITY;
    for scale in [1.0, 3e8] {
        let ten = 10.0 * scale;
        let mut a = Model::new(Sense::Maximize);
        let x0 = a.add_int_var(1.0..=10.0, 0.0);
        let x1 = a.add_int_var(0.0..=7.0, -1.0);
        let x2 = a.add_var(0.0..=9.0, 2.0);
        let x3 = a.add_int_var(1.0..=3.0, 4.0);
        a.add_constr(2.0 * ten * x2 + 6.0 * ten * x3, (18.0 * ten, 18.0 * ten));
        a.add_constr(-7.0 * ten * x0 - 9.0 * ten * x1 - 6.0 * ten * x2, (-inf, -92.0 * ten));
        a.add_constr(2.0 * ten * x0 + 3.0 * ten * x1 - 3.0 * ten * x3, (19.0 * ten, inf));

        let mut b = Model::new(Sense::Maximize);
        let x0 = b.add_var(-1.0..=5.0, -3.0);
        let x1 = b.add_var(-2.0..=3.0, -1.0);
        let x2 = b.add_int_var(-4.0..=2.0, -5.0);
        let x3 = b.add_int_var(-4.0..=5.0, 4.0);
        let x4 = b.add_var(0.0..=7.0, -1.0);
        let row = -5.0 * scale * x0 - 4.0 * scale * x1 - scale * x2 - 9.0 * scale * x3 - 8.0 * scale * x4;
        b.add_constr(row, (-103.0 * scale, inf));
        b.add_constr(7.0 * scale * x2 - 3.0 * scale * x4, (-32.0 * scale, inf));
        b.add_constr(-scale * x0 - 4.0 * scale * x1 - 3.0 * scale * x4, (-14.0 * scale, -14.0 * scale));
        b.add_constr(6.0 * scale * x0 + scale * x1 + 9.0 * scale * x3, (67.0 * scale, 67.0 * scale));

        // (model, optimum, optimum of the relaxation)
        for (k, (m, best, relaxed)) in [(a, 15.0, 46.0 / 3.0), (b, 636.0 / 23.0, 636.0 / 23.0)].iter().enumerate() {
            for presolve in [false, true] {
                for (relax, want) in [(false, best), (true, relaxed)] {
                    let opts = Options::default().threads(1).presolve(presolve).relax_integrality(relax);
                    let got = m.solve(&opts).unwrap().into_optimal().unwrap().objective();
                    assert!((got - want).abs() < 1e-6, "model {k}, {scale:e}, presolve {presolve}, relax {relax}: {got}");
                }
            }
        }
    }
}

/// Issue #138: flux variability over a closed metabolic network, each LP warm-started
/// from the one before, split into chunks the way a 18-thread run splits it. One warm
/// start cycled for ever in the primal simplex: steps of 1e-13 each counted as progress,
/// and under Bland's rule two copies of one column swapped on reduced costs that were
/// rounding noise. Needs a BiGG model: `FEASIBLE_BIGG_JSON=iML1515.json cargo test
/// --release --test regressions -- --ignored closed_network`.
#[test]
#[ignore]
fn closed_network_fva_warm_starts_all_finish() {
    use std::time::{Duration, Instant};
    let Ok(path) = std::env::var("FEASIBLE_BIGG_JSON") else {
        eprintln!("FEASIBLE_BIGG_JSON is not set");
        return;
    };
    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mets: Vec<&str> = j["metabolites"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    let index: std::collections::HashMap<&str, usize> = mets.iter().enumerate().map(|(i, &m)| (m, i)).collect();
    let mut m = Model::new(Sense::Maximize);
    let mut rows = vec![feasible::LinExpr::new(); mets.len()];
    let mut vars = vec![];
    for r in j["reactions"].as_array().unwrap() {
        let st = r["metabolites"].as_object().unwrap();
        let (lb, ub) = (r["lower_bound"].as_f64().unwrap(), r["upper_bound"].as_f64().unwrap());
        // closed: exchanges shut, every other reaction allowed through zero
        let bounds = if st.len() == 1 { (0.0, 0.0) } else { (lb.min(0.0), ub.max(0.0)) };
        let v = m.add_var(bounds, 0.0);
        for (met, a) in st {
            rows[index[met.as_str()]].add_term(v, a.as_f64().unwrap());
        }
        vars.push(v);
    }
    for e in rows {
        m.add_constr(e, (0.0, 0.0));
    }
    let mut opts = Options::default();
    opts.threads = 1;
    opts.concurrent = false;
    let first = m.solve(&opts).unwrap().into_optimal().unwrap();
    let tasks: Vec<(usize, Sense)> =
        [Sense::Minimize, Sense::Maximize].into_iter().flat_map(|s| (0..vars.len()).map(move |k| (k, s))).collect();
    let t = Instant::now();
    for chunk in tasks.chunks(tasks.len().div_ceil(18 * 4)) {
        let mut lp = m.clone();
        let mut basis = first.basis().cloned();
        for &(k, sense) in chunk {
            lp.set_objective(feasible::LinExpr::from(vars[k]));
            lp.set_sense(sense);
            let mut o = opts.clone();
            o.warm_start = basis.clone();
            o.time_limit = Some(Duration::from_secs(10));
            match lp.solve(&o).unwrap() {
                Outcome::Optimal(s) => basis = s.basis().cloned(),
                Outcome::Unbounded => {}
                other => panic!("column {k} {sense:?}: {other:?}"),
            }
        }
    }
    eprintln!("{} solves in {:.1?}", tasks.len(), t.elapsed());
}

/// Integer models whose answer presolve changed by its own rounding. The optima are those of
/// the exact solver.
#[test]
fn presolve_rounding_keeps_the_optimum_of_integer_models() {
    let cases = [
        // an equation `= -2.999999999999999` left by a substitution had one side rounded past the other
        (
            15.0,
            "\
NAME r\n\
OBJSENSE\n\
\x20MIN\n\
ROWS\n\
\x20N obj\n\
\x20E r0\n\
\x20E r1\n\
\x20E r2\n\
\x20L r3\n\
COLUMNS\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x0 obj -2.0\n\
\x20x0 r2 3.0\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x1 obj 3.0\n\
\x20x1 r0 3.0\n\
\x20x1 r1 2.0\n\
\x20x1 r2 -1.0\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x2 obj -3.0\n\
\x20x2 r2 3.0\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x3 obj -1.0\n\
\x20x3 r1 2.0\n\
\x20x3 r3 -1.0\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x4 obj -2.0\n\
\x20x4 r0 1.0\n\
\x20x4 r1 -2.0\n\
\x20x4 r2 3.0\n\
\x20x4 r3 4.0\n\
\x20M 'MARKER' 'INTEND'\n\
\x20x5 obj 0.0\n\
\x20x5 r0 -1.0\n\
\x20x5 r1 -3.0\n\
\x20x5 r2 -3.0\n\
\x20x5 r3 5.0\n\
\x20x6 obj 2.0\n\
\x20x6 r1 -1.0\n\
\x20x6 r2 2.0\n\
\x20x6 r3 -4.0\n\
\x20x7 obj 3.0\n\
\x20x7 r2 -1.0\n\
RHS\n\
\x20rhs r0 2.0\n\
\x20rhs r1 -3.0\n\
\x20rhs r2 -3.0\n\
\x20rhs r3 5.0\n\
RANGES\n\
\x20rng r3 11.0\n\
BOUNDS\n\
\x20LO b x0 -1.0\n\
\x20PL b x0\n\
\x20LO b x1 0.0\n\
\x20UP b x1 2.0\n\
\x20LO b x2 1.0\n\
\x20UP b x2 4.0\n\
\x20LO b x3 -1.0\n\
\x20UP b x3 2.0\n\
\x20MI b x4\n\
\x20UP b x4 2.0\n\
\x20LO b x5 -6.0\n\
\x20UP b x5 2.0\n\
\x20LO b x6 0.0\n\
\x20UP b x6 12.0\n\
\x20LO b x7 -1.6\n\
\x20UP b x7 8.4\n\
ENDATA\n\
",
        ),
        // the same, in a maximization
        (
            205.0 / 3.0,
            "\
NAME r\n\
OBJSENSE\n\
\x20   MAX\n\
ROWS\n\
\x20N obj\n\
\x20G r0\n\
\x20E r1\n\
\x20G r2\n\
\x20E r3\n\
\x20G r4\n\
COLUMNS\n\
\x20x0 obj 4\n\
\x20x0 r4 7\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x1 obj -5\n\
\x20x1 r0 3\n\
\x20x1 r2 1\n\
\x20x1 r3 -7\n\
\x20x1 r4 3\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x2 obj -2\n\
\x20x2 r1 -4\n\
\x20x2 r2 -7\n\
\x20x2 r3 -5\n\
\x20x2 r4 5\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x3 obj 5\n\
\x20x3 r1 -6\n\
\x20x3 r2 -3\n\
\x20x3 r3 -2\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x4 obj -5\n\
\x20x4 r0 8\n\
\x20x4 r2 2\n\
\x20x4 r3 1\n\
\x20x4 r4 -3\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x5 obj -5\n\
\x20x5 r0 8\n\
\x20x5 r2 4\n\
\x20x5 r4 -9\n\
\x20M 'MARKER' 'INTEND'\n\
\x20x6 obj 1\n\
\x20x6 r0 -4\n\
\x20x6 r1 -6\n\
\x20x6 r3 9\n\
RHS\n\
\x20rhs r0 -3\n\
\x20rhs r1 -2\n\
\x20rhs r2 12\n\
\x20rhs r3 18\n\
\x20rhs r4 -10\n\
BOUNDS\n\
\x20MI b x0\n\
\x20UP b x0 8\n\
\x20LO b x1 0\n\
\x20UP b x1 5\n\
\x20LO b x2 -6\n\
\x20UP b x2 9\n\
\x20LO b x3 -4\n\
\x20UP b x3 7\n\
\x20LO b x4 1\n\
\x20UP b x4 9\n\
\x20LO b x5 -4\n\
\x20UP b x5 7\n\
\x20FR b x6\n\
ENDATA\n\
",
        ),
        // a coefficient of 4e-11 that is only rounding became an integer bound
        (
            6.0,
            "\
NAME r\n\
OBJSENSE\n\
\x20MIN\n\
ROWS\n\
\x20N obj\n\
\x20L r0\n\
\x20E r1\n\
\x20G r2\n\
COLUMNS\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x0 obj 3.0\n\
\x20x0 r1 -6.0\n\
\x20x0 r2 -5.0\n\
\x20M 'MARKER' 'INTEND'\n\
\x20x1 obj -3.0\n\
\x20x1 r0 3.0\n\
\x20x1 r1 5.0\n\
\x20x1 r2 4.0\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x2 obj 3.0\n\
\x20x2 r0 -3.0\n\
\x20x2 r1 -5.0\n\
\x20x2 r2 -4.0\n\
\x20M 'MARKER' 'INTEND'\n\
RHS\n\
\x20rhs r0 0.0\n\
\x20rhs r1 -11.0\n\
\x20rhs r2 -9.0\n\
BOUNDS\n\
\x20LO b x0 -1.0\n\
\x20PL b x0\n\
\x20LO b x1 -3.0\n\
\x20UP b x1 -1.0\n\
\x20LO b x2 0.0\n\
\x20UP b x2 0.0\n\
ENDATA\n\
",
        ),
        // a side of 1e10 was moved by whole units
        (
            1e10,
            "\
NAME g\n\
ROWS\n\
\x20N obj\n\
\x20E c\n\
\x20L d\n\
COLUMNS\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x obj 1\n\
\x20x c 2\n\
\x20y obj 1\n\
\x20y c 2\n\
\x20M 'MARKER' 'INTEND'\n\
RHS\n\
\x20rhs c 20000000000\n\
BOUNDS\n\
\x20UP b x 20000000000\n\
\x20UP b y 20000000000\n\
ENDATA\n\
",
        ),
    ];
    for (want, text) in cases {
        let m = feasible::io::mps::parse(text, feasible::io::MpsFormat::Free).unwrap();
        for presolve in [true, false] {
            match m.solve(&Options::default().presolve(presolve)).unwrap() {
                Outcome::Optimal(sol) => {
                    let z = sol.objective();
                    assert!((z - want).abs() <= 1e-9 * (1.0 + want.abs()), "presolve {presolve}: {z} instead of {want}");
                }
                other => panic!("presolve {presolve}: {other:?} instead of {want}"),
            }
        }
    }
}
