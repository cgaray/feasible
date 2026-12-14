//! Small LP/MIP regressions adapted from public issue reports. Numbers
//! identify scipopt/scip (280,305), google/or-tools (57xx) or ERGO-Code/HiGHS.
//! SCIP 280 uses a linear analogue of the narrow continuous domain.
use feasible::{Model, Options, Sense, io::lp::parse};

const CASES: &[(usize, f64, &str)] = &[
    (
        3691,
        1601.,
        r"Minimize
 obj: x - 2 y
Subject To
 r: x - 2 y >= 1601
Bounds
 x >= 1500
 y free
Generals
 x y
End
",
    ),
    (
        3387,
        1.,
        r"Maximize
 obj: g
Subject To
 r - f - 0.000002 g = 0
 r - f - y = 0
 g - v <= 0
 525 z0 + 560 z1 + 779 z2 + 955 z3 + 131 z4 + 229 z5 - 1470 v = 0
Bounds
 g <= 1
 f <= 1000
 r <= 1000
 y <= 1000
Binary
 v z0 z1 z2 z3 z4 z5
End
",
    ),
    (
        280,
        100000000.1_f64,
        r"Maximize
 obj: 100000000 x
Subject To
 x - 0.000000001 b = 1
Bounds
 1 <= x <= 1.000000001
Binary
 b
End
",
    ),
    (
        305,
        19.5_f64,
        r"Maximize
 obj: x1 + 4 x2 + x3
Subject To
 c0: 4 x1 - x3 <= 5
Bounds
 0 <= x1 <= 3
 0 <= x2 <= 3
 0 <= x3 <= 5
Generals
 x2 x3
End
",
    ),
    (
        3617,
        0_f64,
        r"Minimize
 obj: 0 x0
Subject To
 r0: -0.25 x0 + x1 = -1.0000007
Bounds
 -inf <= x0 <= 4
 x1 free
Generals
 x1
End
",
    ),
    (
        3622,
        1.00000006_f64,
        r"Minimize
 obj: - z
Subject To
 r0: x + 0.25 y + 0.5 z = -0.50000003
Bounds
 -inf <= z <= -1
End
",
    ),
    (
        3631,
        1.2500003178914387_f64,
        r"Minimize
 obj: - x0 - x1 + x2 - x3
Subject To
 r0: - x0 - x1 >= 2
 r1a: - 0.25 x0 + 3 x2 + 3 x3 >= 4.0000009536743164
 r1b: - 0.25 x0 + 3 x2 + 3 x3 <= 4.0000017881393433
 r2: x3 - x4 >= -10
Bounds
 x0 free
 x1 >= -1
 x2 >= 0.25
 -inf <= x3 <= 1
 0 <= x4 <= 1
Generals
 x0
End
",
    ),
    (
        3641,
        0.05830255971594577_f64,
        r"Minimize
 obj: -0.0003 x - 0.0024 y
Subject To
 r0: 6708 x - 710 y >= -82006
 r1: -1549 x - 7834 y >= 196201.55
 r2: -8668 x - 942 y >= -68985
bounds
 -83 <= x <= 83
 -83 <= y <= 83
Generals
 y
end
",
    ),
    (
        3644,
        -99.99999_f64,
        r"Minimize
 obj: - 128 x + 0.24 w - 0.49999995 y
Subject To
 r: - 128 x + 0.25 w - 0.5 y >= -100
Bounds
 x >= -99999
 -inf <= w <= 0
Generals
 x
 w
End
",
    ),
    (
        3645,
        0_f64,
        r"Minimize
 obj: 0 x
Subject To
 r0: 3.0000019073486328125 x - y - z <= 0
 r1: y + z <= 3
bounds
 x free
 y >= 0
 z free
Generals
 x
 y
 z
end
",
    ),
    (
        3647,
        1.5_f64,
        r"Minimize
 obj: 1.5 x + 0.50000009 z
Subject To
 r: 3 x + z >= 3
Bounds
 -inf <= x <= 2
 0 <= z <= 99999
Generals
 z
End
",
    ),
    (
        3688,
        -999999999_f64,
        r"Minimize
 obj: y + z
Subject To
 r1: 65536 x + 0.00003 y + 32768 z >= 68304
bounds
 0 <= x <= 1
 y free
 0 <= z <= 1
Generals
 y
end
",
    ),
    (
        5710,
        0_f64,
        r"Minimize
 obj: 0 a
Subject To
 b + 0.5 e <= 0.5
 0.5 d - a <= 0
 a - e >= 0
 400 a + b >= 400
 0.3 a - 0.3 c - 50 d <= -50
 a + b >= 1
 a - e <= 0
Bounds
 a <= 1
 b <= 1
 c <= 1
 d <= 1
 e <= 1
End
",
    ),
    (
        5719,
        0_f64,
        r"Minimize
 obj: 0 x
Subject To
 0.1 <= 0.1 y - w <= 1
 x - 100000 y <= 0
 z - x >= 0
 z - w - x <= 0
Bounds
 x <= 1
 -1 <= y <= 5
 z <= 1
 w <= 1
End
",
    ),
];

#[test]
fn presolve_and_original_units() {
    for &(id, expected, text) in CASES {
        let m = parse(text).unwrap();
        for pre in [false, true] {
            let mut opts = Options::default().threads(1).presolve(pre);
            if id == 3622 {
                opts = opts.tolerances(1e-10, 1e-10, 1e-10);
            }
            let sol = m.solve(&opts).unwrap().into_optimal().unwrap();
            let err = m.violations(&sol, false).max_primal();
            assert!(
                (sol.objective() - expected).abs() < 1e-7 && err < 1e-7,
                "#{id} presolve={pre}: objective {}, violation {err}",
                sol.objective()
            );
        }
    }
}

#[cfg(feature = "exact")]
#[test]
fn exact_optima_match_and_certificates_use_source_rows() {
    for &(id, expected, text) in CASES {
        let m = parse(text).unwrap();
        let opts = Options::default().mip_gap(0.);
        use num_traits::ToPrimitive;
        let feasible::ExactOutcome::Optimal(sol) = m.solve_exact(&opts).unwrap() else { panic!("#{id}") };
        if id == 3688 {
            // The stored binary coefficient is slightly larger than 3/100000.
            // y >= ceil(-30000 / a) is one unit higher than in decimal.
            let q = num_rational::BigRational::from_float(0.00003).unwrap();
            let y = (num_rational::BigRational::from_integer((-30000).into()) / &q).ceil();
            let z = (num_rational::BigRational::from_integer(2768.into()) - &q * &y) / num_bigint::BigInt::from(32768);
            assert_eq!(sol.objective(), &(y + z));
            let feasible::ExactOutcome::Optimal(dec) = m.solve_exact(&opts.exact_decimal(true)).unwrap() else { panic!() };
            assert_eq!(dec.objective().to_string(), "-999999999");
            continue;
        }
        assert!((sol.objective().to_f64().unwrap() - expected).abs() < 1e-6, "#{id}");
        if id == 305 {
            let mut proof = Vec::new();
            m.write_certificate(&opts, &mut proof).unwrap();
            feasible::verify_vipr(&proof[..]).unwrap();
            let proof = String::from_utf8(proof).unwrap();
            assert!(proof.contains("r0l L 5 2 0 4 2 -1"));
            assert!(proof.contains("RTP range 39/2 39/2"));
        }
    }
}

#[test]
fn removing_a_coefficient_really_disconnects_the_column() {
    // HiGHS #669. Exercise the same model through successive edits.
    let mut m = parse("Maximize\n obj: x\nSubject To\n c: x + y <= 1\nBounds\n x <= 3\n y = 1\nEnd\n").unwrap();
    let x = m.vars().next().unwrap();
    let c = m.constrs().next().unwrap();
    for (v, expected) in [(1., 0.), (0., 3.), (-0., 3.), (2., 0.)] {
        m.try_set_coef(c, x, v).unwrap();
        assert_eq!(m.num_nonzeros(), 1 + usize::from(v != 0.));
        for pre in [true, false] {
            let s = m.solve(&Options::default().presolve(pre)).unwrap().into_optimal().unwrap();
            assert_eq!(s[x], expected);
        }
    }
}

#[test]
fn integer_doubleton_in_different_units() {
    // -x/4 + y = -1 - delta, x <= 4 implies y <= -delta.
    // Integer y therefore cannot equal zero, in any units.
    for k in [-4, 0, 4, 12] {
        let a = 2f64.powi(k);
        for d in [0.0000005, 0.0000007, 0.00000095] {
            let mut m = feasible::Model::new(feasible::Sense::Maximize);
            let x = m.add_var(..=4., 0.);
            let y = m.add_int_var(.., 1.);
            m.add_constr(-0.25 * a * x + a * y, (-1. - d) * a);
            for pre in [true, false] {
                let sol = m.solve(&Options::default().presolve(pre)).unwrap().into_optimal().unwrap();
                assert_eq!(sol[y], -1., "{k} {d} {pre}");
            }
        }
    }
}

#[test]
#[ignore = "requires the benchmark data under bench/data/miplib"]
fn dcmulti_preserves_the_reference_objective() {
    let m = feasible::Model::read("bench/data/miplib/dcmulti.mps.gz").unwrap();
    let s = m.solve(&Options::default().threads(1)).unwrap().into_optimal().unwrap();
    assert!((s.objective() - 188182.).abs() < 1e-4);
    assert!(m.violations(&s, false).max_primal() < 1e-5);
}

// Narrow domains reported by DoumarCharles, https://github.com/ERGO-Code/HiGHS/issues/3618
#[test]
fn narrow_intervals_cannot_be_fixed_independently() {
    let mut lp = Model::new(Sense::Minimize);
    let a = lp.add_var(1.0..=1.00000007, 1.);
    let b = lp.add_var(1.0..=1.00000005, 1.);
    lp.add_constr(a + b, 2.00000011..);

    let mut mip = Model::new(Sense::Minimize);
    let n = mip.add_int_var(0.0..=5., 1.);
    let a = mip.add_var(1.0..=1.0000008, 0.);
    let b = mip.add_var(1.0..=1.0000008, 0.);
    mip.add_constr(a + b + n, 3.0000014..=3.0000016);

    for pre in [false, true] {
        let opts = Options::default().presolve(pre).threads(1);
        for (model, expected) in [(&lp, 2.00000011), (&mip, 1.)] {
            let sol = model.solve(&opts).unwrap().into_optimal().unwrap();
            assert!((sol.objective() - expected).abs() < 1e-10);
        }
    }
}

// Wide columns reported by DoumarCharles, https://github.com/ERGO-Code/HiGHS/issues/3646
#[test]
fn mip_gap_does_not_promote_the_incumbent_to_a_proven_bound() {
    // (-4,4,1) is feasible. Supply the weaker incumbent found by parallel
    // heuristics to exercise the same cutoff serially.
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_int_var(-5.0..=60000., 0.25);
    let y = m.add_int_var(-29998.0..=5., 0.49999995);
    let z = m.add_var(1.0..=1.000000002, 2.625);
    m.add_constr(x + 1.9999998 * y + 2. * z, 5.9999992..);
    for pre in [false, true] {
        let opts = Options::default().threads(1).presolve(pre).mip_start(vec![0., 2., 1.]);
        let sol = m.solve(&opts).unwrap().into_optimal().unwrap();
        assert!(sol.stats().best_bound <= 3.6249998 + 1e-12, "{:?}", sol.stats());
    }
}

#[test]
fn parallel_search_keeps_one_unit_improvements_at_large_magnitudes() {
    let end = (1_u64 << 53) as f64;
    for sense in [Sense::Minimize, Sense::Maximize] {
        for optimum in [end - 1., 1. - end] {
            let mut model = Model::new(sense);
            let x = model.add_int_var(-end..=end, 1.);
            match sense {
                Sense::Minimize => model.add_constr(x, optimum..),
                Sense::Maximize => model.add_constr(x, ..=optimum),
            };
            for threads in [4, 1] {
                for pre in [false, true] {
                    let opts = Options::default().threads(threads).presolve(pre).mip_gap(0.);
                    let sol = model.solve(&opts).unwrap().into_optimal().unwrap();
                    assert_eq!(sol[x], optimum);
                    assert_eq!(sol.objective(), optimum);
                    assert_eq!(sol.stats().best_bound, optimum);
                }
            }
        }
    }
}
