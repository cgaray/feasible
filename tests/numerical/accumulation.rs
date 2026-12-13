//! Compare the public API with the terms supplied by the caller, never a
//! reference reconstructed from the already-normalized model.
use feasible::{LinExpr, Model, Options, Sense, Var};

fn expr(x: Var, numbers: &[f64]) -> LinExpr {
    let mut e = LinExpr::new();
    for &v in numbers {
        e.add_term(x, v);
    }
    e
}

#[test]
fn all_orders() {
    let mut bad = 0;
    for terms in
        [[1e16, 1., -1e16], [1e16, -1e16, 1.], [1., 1e16, -1e16], [1., -1e16, 1e16], [-1e16, 1., 1e16], [-1e16, 1e16, 1.]]
    {
        let mut m = Model::new(Sense::Maximize);
        let x = m.add_var(0.0..=2., 1.);
        let c = m.add_constr(expr(x, &terms), ..=1.);
        bad += usize::from(m.coef(c, x) != 1.);
    }
    assert_eq!(bad, 0, "wrong permutations out of 6");
}

#[cfg(feature = "exact")]
#[test]
fn exact_optimum_matches_source() {
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0..=2., 1.);
    m.add_constr(expr(x, &[1e16, 1., -1e16]), ..=1.);
    let feasible::ExactOutcome::Optimal(s) = m.solve_exact(&Options::default()).unwrap() else { panic!() };
    assert_eq!(s.objective().to_string(), "1");
    assert_eq!(m.solve(&Options::default()).unwrap().into_optimal().unwrap()[x], 1.);
}

#[test]
fn powers_of_two() {
    let mut bad = 0;
    for k in 0..1024 {
        let a = f64::from_bits((k + 1023) << 52);
        let mut m = Model::new(Sense::Maximize);
        let x = m.add_var(0.0..=2., 1.);
        let c = m.try_add_constr(expr(x, &[a, 1., -a]), ..=1.).unwrap();
        bad += usize::from(m.coef(c, x) != 1.);
    }
    assert_eq!(bad, 0, "wrong sums out of 1024");
}

#[test]
fn intermediate_overflow() {
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0..=1., 0.);
    let c = m.try_add_constr(expr(x, &[1e308, 1e308, -1e308]), ..=1.).unwrap();
    assert_eq!(m.coef(c, x), 1e308);
}

#[test]
fn constants_and_shifted_bounds() {
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0..=2., 0.);
    m.try_set_objective(x + 1e16 + 1. - 1e16).unwrap();
    assert_eq!(m.obj_offset(), 1.);
    let c = m.try_add_constr(x + 1e16 + 1., ..=1e16).unwrap();
    assert_eq!(m.constr_bounds(c).1, -1.);
}

#[test]
fn finite_bound_never_becomes_infinite() {
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(.., 0.);
    assert!(m.try_add_constr(x - 1e308, ..=1e308).is_err());
    assert_eq!(m.num_constrs(), 0);
}

#[test]
fn activity_and_objective() {
    let mut m = Model::new(Sense::Minimize);
    let mut e = LinExpr::new();
    for a in [1e16, 1., -1e16] {
        e.add_term(m.add_var(.., a), a);
    }
    m.add_constr(e, ..=0.);
    assert_eq!(m.eval_activities(&[1.; 3]), [1.]);
    assert_eq!(m.eval_objective(&[1.; 3]), 1.);
}

#[test]
fn dot_product_cancels_overflow() {
    let mut m = Model::new(Sense::Minimize);
    for a in [1e308, 1., -1e308] {
        m.add_var(.., a);
    }
    assert_eq!(m.eval_objective(&[2., 1., 2.]), 1.);
}

#[test]
fn file_objective() {
    let m = feasible::io::lp::parse("Maximize\n obj: 1e16 x + x - 1e16 x + 1e16 + 1 - 1e16\nBounds\n x <= 2\nEnd\n").unwrap();
    assert_eq!(m.eval_objective(&[2.]), 3.);
}

#[test]
fn hessian_updates() {
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(.., 0.);
    for v in [1e16, 1., -1e16] {
        m.try_add_hessian_entry(x, x, v).unwrap();
    }
    assert_eq!(m.eval_objective(&[2.]), 2.);
}

#[test]
fn fixed_columns_cancel_before_moving_the_row_bound() {
    for side in [0., 1., 2., 3.] {
        let mut m = Model::new(Sense::Maximize);
        let x = m.add_var(-5.0..=5., 1.);
        let a = m.add_var(1., 0.);
        let b = m.add_var(1., 0.);
        let c = m.add_var(1., 0.);
        m.add_constr(1e16 * a + b - 1e16 * c + x, ..=side);
        let s = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
        assert_eq!(s[x], side - 1.);
    }
}

#[test]
fn integer_reductions_preserve_the_optimum() {
    // Enumeration of all bounded points gives these optima. Tightening used
    // to leave tiny coefficients after cancellation, fixing a binary to zero.
    for (text, expected) in [
        (
            r"Maximize
 obj: + 1 a - 2 b - 1 c + 3 d
Subject To
 r0: + 3 a + 1 b + 2 c - 1 d = 5
 r1: + 3 a + 3 b - 5 c - 3 d <= 1
 r2: + 5 a - 3 b - 5 c + 2 d <= 0
 r3: - 5 a - 5 b + 5 c + 1 d >= -6
 r4: - 1 a + 1 b - 1 c - 2 d >= -3
 r5: - 3 a - 5 b - 2 c + 5 d >= -7
Bounds
 0 <= a <= 3
 -1 <= b <= 2
 -2 <= c <= 3
 0 <= d <= 1
Generals
 a b c d
End
",
            1.,
        ),
        (
            r"Maximize
 obj: + 3 a - 1 b - 3 c - 5 d + 2 e
Subject To
 r0: + 2 a - 3 b + 1 c + 3 d + 3 e <= 0
 r1: + 3 a - 2 b - 1 c + 1 d + 1 e >= 0
 r2: + 2 a + 1 b - 2 c - 5 d + 2 e <= 4
Bounds
 0 <= a <= 1
 0 <= b <= 1
 0 <= c <= 1
 0 <= d <= 1
 0 <= e <= 1
Generals
 a b c d e
End
",
            2.,
        ),
        (
            r"Maximize
 obj: + 3 a + 3 b
Subject To
 r0: + 5 a + 2 b <= 8
 r1: + 0.000002 a - 0.000001 b >= -0.000003
Bounds
 -1 <= a <= 1
 -1 <= b <= 4
Generals
 a b
End
",
            9.,
        ),
    ] {
        let model = feasible::io::lp::parse(text).unwrap();
        for on in [false, true] {
            let sol = model.solve(&feasible::Options::default().presolve(on)).unwrap().into_optimal().unwrap();
            assert_eq!(sol.objective(), expected, "presolve={on}: {text}");
        }
    }
}

#[test]
fn checked_and_panicking_apis_agree() {
    use feasible::{sum_coefficients, validate_bounds};
    for v in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
        assert!(sum_coefficients([1., v, -1.]).is_err());
        let mut m = Model::new(Sense::Maximize);
        let x = m.add_var(.., 2.);
        let e = expr(x, &[v, 1.]);
        assert!(m.try_add_constr(e.clone(), ..=1.).is_err());
        assert!(m.try_set_objective(e.clone()).is_err());
        assert_eq!((m.num_constrs(), m.obj(x)), (0, 2.));
        assert!(std::panic::catch_unwind(move || m.add_constr(e, ..=1.)).is_err());
    }
    for bounds in
        [(f64::NAN, 0.), (0., f64::NAN), (2., 1.), (f64::INFINITY, f64::INFINITY), (f64::NEG_INFINITY, f64::NEG_INFINITY)]
    {
        assert!(validate_bounds(bounds).is_err());
        assert!(Model::new(Sense::Minimize).try_add_var(bounds, 0.).is_err());
    }
    assert_eq!(validate_bounds(..).unwrap(), (f64::NEG_INFINITY, f64::INFINITY));
    assert_eq!(validate_bounds(0.).unwrap(), (0., 0.));
    assert!(sum_coefficients([f64::MAX, f64::MAX]).is_err());
    assert_eq!(sum_coefficients([f64::MAX, f64::MAX, -f64::MAX]).unwrap(), f64::MAX);
}

#[test]
fn extremes_and_ties() {
    let tiny = f64::from_bits(1);
    let half = f64::EPSILON * 0.5;
    for (terms, expected) in [
        (vec![1., half], 1.),
        (vec![1., half, tiny], 1_f64.next_up()),
        (vec![1., half, -tiny], 1.),
        (vec![f64::MAX, tiny, -f64::MAX], tiny),
        (vec![f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, tiny], tiny),
        (vec![1e200, 1., -1., -1e200], 0.),
        (vec![f64::MIN_POSITIVE, -f64::MIN_POSITIVE.next_down()], tiny),
    ] {
        assert_eq!(feasible::sum_coefficients(terms.clone()).unwrap(), expected);
        let mut m = Model::new(Sense::Maximize);
        let x = m.add_var(.., 0.);
        let c = m.try_add_constr(expr(x, &terms), ..=1.).unwrap();
        m.set_objective(expr(x, &terms));
        assert_eq!(m.coef(c, x), expected);
        assert_eq!(m.obj(x), expected);
        assert_eq!(m.num_nonzeros(), usize::from(expected != 0.));
    }
    let mut m = Model::new(Sense::Minimize);
    for _ in 0..3 {
        m.add_var(.., tiny);
    }
    assert_eq!(m.eval_objective(&[0.5, 0.5, 0.5]), 2. * tiny);
    assert_eq!(m.eval_objective(&[0.5, 0., 0.]), 0.);
}

#[cfg(feature = "exact")]
#[test]
fn differential_sums_and_products() {
    use feasible::BigRational as Q;
    use num_traits::{Signed, ToPrimitive};
    let q = |v| Q::from_float(v).unwrap();
    // Check the rounding cell independently of num-rational's conversion.
    let rounded = |r: Q| {
        let f = r.to_f64().unwrap();
        if f.is_finite() {
            let err = (&r - q(f)).abs();
            for other in [f.next_down(), f.next_up()].into_iter().filter(|x| x.is_finite()) {
                let d = (&r - q(other)).abs();
                assert!(err < d || (err == d && f.to_bits() & 1 == 0));
            }
        }
        f
    };
    let mut seed = 0xe57ac01u64;
    let mut sample = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let v = f64::from_bits(seed);
        if v.is_finite() { v } else { 0. }
    };
    for i in 0..1024 {
        let (a, b, c, d) = (sample(), sample(), sample(), sample());
        let mut t = [a, b, c, d, -a, -b];
        if i % 2 == 0 {
            t[4] = sample();
            t[5] = sample();
        }
        let expected = rounded(t.iter().map(|&x| q(x)).sum());
        for _ in 0..6 {
            t.rotate_left(1);
            let v = feasible::sum_coefficients(t);
            if expected.is_finite() { assert_eq!(v.unwrap(), expected) } else { assert!(v.is_err()) }
        }
        let p = [sample(), sample(), sample(), sample(), sample(), sample()];
        let actual = rounded(t.iter().zip(p).map(|(&x, y)| q(x) * q(y)).sum());
        let mut m = Model::new(Sense::Minimize);
        let mut e = LinExpr::new();
        for v in t {
            e.add_term(m.add_var(.., v), v);
        }
        m.add_constr(e, ..=1.);
        assert_eq!(m.eval_objective(&p), actual);
        assert_eq!(m.eval_activities(&p), [actual]);
    }
}

#[test]
fn equivalent_file_forms() {
    let m = feasible::io::mps::parse(
        "NAME TEST\nROWS\n N OBJ\n L C\nCOLUMNS\n X OBJ 1e16\n X OBJ 1\n X OBJ -1e16 C 1\nRHS\n B C 2\nENDATA\n",
        feasible::io::MpsFormat::Free,
    )
    .unwrap();
    assert_eq!(m.eval_objective(&[2.]), 2.);
    let m = feasible::io::lp::parse(
        "Maximize\n obj: x\nSubject To\n c: 1e16 x + x - 1e16 x + 1e16 + 1 <= 1e16\nBounds\n x free\nEnd\n",
    )
    .unwrap();
    assert_eq!(m.eval_activities(&[2.]), [2.]);
    assert_eq!(m.constr_bounds(m.constrs().next().unwrap()).1, -1.);
}

#[test]
fn integer_scaling_keeps_original_units_and_relaxation() {
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_int_var(0.0..=4., 1.);
    let c = m.add_constr(0.000002 * x, ..=0.000003);
    let s = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
    assert_eq!(s[x], 1.);
    assert_eq!(s.activity(c), 0.000002);
    let s = m.solve(&Options::default().relax_integrality(true)).unwrap().into_optimal().unwrap();
    assert!((s[x] - 1.5).abs() < 1e-9);
}

#[test]
fn residual_is_computed_before_activity_rounding() {
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(1., 0.);
    let y = m.add_var(1., 0.);
    let c = m.add_constr(x + f64::EPSILON * 0.25 * y, 1.);
    let s = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
    assert_eq!(s.activity(c), 1.);
    assert_eq!(m.violations(&s, false).constr, f64::EPSILON * 0.25);
}

#[cfg(feature = "exact")]
#[test]
fn proof_contains_the_original_cancelling_row() {
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_int_var(0.0..=2., 1.);
    m.add_constr(expr(x, &[1e16, 1., -1e16]), ..=1.);
    let mut proof = Vec::new();
    m.write_certificate(&Options::default().mip_gap(0.), &mut proof).unwrap();
    feasible::verify_vipr(&proof[..]).unwrap();
    let proof = String::from_utf8(proof).unwrap();
    assert!(proof.contains("r0l L 1 1 0 1"));
    assert!(proof.contains("RTP range 1 1"));
}

#[test]
fn integer_variable_bounds_are_not_tolerances() {
    for pre in [true, false] {
        for sign in [1., -1.] {
            for d in [f64::EPSILON, 1e-8, 1e-5] {
                let mut m = Model::new(Sense::Minimize);
                let bounds = if sign == 1. { (1. + d, 3.) } else { (-3., -1. - d) };
                let x = m.add_int_var(bounds, sign);
                let opts = Options::default().presolve(pre);
                let sol = m.solve(&opts).unwrap().into_optimal().unwrap();
                assert_eq!(sol[x], sign * 2.);
                m.set_bounds(x, bounds.0.max(-2.9)..=bounds.1.min(2.9));
                m.add_constr(x, sign * (1. + d));
                assert!(matches!(m.solve(&opts).unwrap(), feasible::Outcome::Infeasible));
            }
        }
    }
}

#[test]
fn elimination_preserves_unit_difference_between_large_terms() {
    for k in [40, 44, 50, 52] {
        let a = 2f64.powi(k);
        for scale in [1., a] {
            let mut m = Model::new(Sense::Maximize);
            let x = m.add_var(0.0..=2., 1.);
            let y = m.add_var(0.0..=2., 0.);
            m.add_constr(scale * x - scale * y, 0.);
            m.add_constr(a * x - (a - 1.) * y, ..=1.);
            #[cfg(feature = "exact")]
            {
                let feasible::ExactOutcome::Optimal(s) = m.solve_exact(&Options::default()).unwrap() else { panic!() };
                assert_eq!(s.objective().to_string(), "1");
            }
            // Substitution leaves x <= 1 exactly.
            let s = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
            assert_eq!((s[x], s[y]), (1., 1.), "{k} {scale}");
        }
    }
}

#[test]
fn a_small_residual_must_not_hide_a_unit_objective_error() {
    for k in [40, 44, 50, 52] {
        let a = 2f64.powi(k);
        for scale in [1., a] {
            for equality in [true, false] {
                let mut m = Model::new(Sense::Maximize);
                let x = m.add_var(0.0..=2., 1.);
                let y = m.add_var(0.0..=2., 0.);
                if equality {
                    m.add_constr(scale * x - scale * y, 0.);
                } else {
                    m.add_constr(scale * y - scale * x, ..=0.);
                }
                m.add_constr(a * x - (a - 1.) * y, ..=1.);
                // y <= x implies x <= 1 and x = y = 1 attains it.
                let opts = Options::default().presolve(false);
                match m.solve(&opts) {
                    Ok(feasible::Outcome::Optimal(s)) => assert_eq!(s.objective(), 1., "{k} {scale} {equality}"),
                    Err(feasible::Error::Numerical(_)) => (),
                    other => panic!("{other:?}"),
                }
            }
        }
    }
}

#[test]
fn a_constant_objective_offset_cannot_hide_a_bad_dual() {
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0..=2., 1.);
    let y = m.add_var(0.0..=2., 0.);
    let a = 2f64.powi(50);
    m.add_constr(a * x - a * y, 0.);
    m.add_constr(a * x - (a - 1.) * y, ..=1.);
    m.set_obj_offset(1e12);
    match m.solve(&Options::default().presolve(false)) {
        Ok(feasible::Outcome::Optimal(s)) => assert_eq!(s[x], 1.),
        Err(feasible::Error::Numerical(_)) => (),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_uniformly_huge_matrix_still_needs_a_valid_dual() {
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0..=10., 1.);
    m.add_constr(1e305 * x, 1e305..);
    let s = m.solve(&Options::default().presolve(false)).unwrap().into_optimal().unwrap();
    assert_eq!(s[x], 1.);
    assert!((s.certified_bound().unwrap() - 1.).abs() < 1e-12);
}

#[test]
fn shrinking_a_row_cannot_turn_zero_into_an_optimum() {
    for a in [1., 1e-10, 1e-16, f64::MIN_POSITIVE, f64::from_bits(1)] {
        let mut m = Model::new(Sense::Minimize);
        let x = m.add_var(0.0..=10., 1.);
        m.add_constr(a * x, a..);
        match m.solve(&Options::default().presolve(false)) {
            Ok(feasible::Outcome::Optimal(s)) => assert_eq!(s[x], 1., "{a}"),
            Err(feasible::Error::Numerical(_)) if a < 1. => (),
            other => panic!("{other:?}"),
        }
    }
}

#[cfg(feature = "exact")]
#[test]
fn rejected_float_optima_recover_from_their_basis() {
    for (a, scale) in [(2f64.powi(44), 1.), (2f64.powi(50), 2f64.powi(50))] {
        for sense in [Sense::Maximize, Sense::Minimize] {
            let mut m = Model::new(sense);
            let sign = if sense == Sense::Maximize { 1. } else { -1. };
            let x = m.add_var(0.0..=2., sign);
            let y = m.add_var(0.0..=2., 0.);
            m.add_constr(scale * x - scale * y, 0.);
            m.add_constr(a * x - (a - 1.) * y, ..=1.);
            let opts = Options::default().presolve(false);
            let s = m.solve(&opts).unwrap().into_optimal().unwrap();
            assert_eq!((s[x], s[y], s.objective()), (1., 1., sign));
            assert_eq!(s.certified_bound(), Some(sign));
            assert!(s.basis().is_some());
            assert_eq!(s.pool(), &[(sign, vec![1., 1.])]);
        }
    }
}

#[cfg(feature = "exact")]
#[test]
fn recovered_fractional_bounds_round_outward() {
    let unit = 2f64.powi(-50);
    for (sense, den) in [(Sense::Minimize, 10.), (Sense::Maximize, 3.)] {
        let mut m = Model::new(sense);
        let x = m.add_var(0.0..=1., 1.);
        m.add_constr((den * unit) * x, unit);
        let opts = Options::default().presolve(false);
        let s = m.solve(&opts).unwrap().into_optimal().unwrap();
        let nearest: f64 = 1. / den;
        assert_eq!(s[x], nearest);
        assert_eq!(s.certified_bound(), Some(if sense == Sense::Minimize { nearest.next_down() } else { nearest.next_up() }));
    }
}

#[test]
fn tiny_prices_can_have_large_or_unbounded_value() {
    for pre in [false, true] {
        let opts = Options::default().presolve(pre);
        for coupled in [false, true] {
            let mut m = Model::new(Sense::Maximize);
            let x = m.add_var(0.0.., 1e-12);
            let y = m.add_var(0.0..=1., 1.);
            m.add_constr(x + y, ..=1e12);
            if coupled {
                let z = m.add_var(0.0.., 0.);
                m.add_constr(x - z, 0.);
            }
            match m.solve(&opts) {
                Ok(feasible::Outcome::Optimal(s)) => assert_eq!(s.objective(), 1. + (1e12 - 1.) * 1e-12),
                Err(feasible::Error::Numerical(_)) if !cfg!(feature = "exact") => (),
                other => panic!("{other:?}"),
            }
        }
        let mut m = Model::new(Sense::Maximize);
        let x = m.add_var(0.0.., 1e-12);
        m.add_constr(x, 0.0..);
        match m.solve(&opts) {
            Ok(feasible::Outcome::Unbounded) => (),
            Err(feasible::Error::Numerical(_)) if !cfg!(feature = "exact") => (),
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn cancellation_in_prices_can_hide_an_improving_ray() {
    for delta in [2f64.powi(-40), 2f64.powi(-53)] {
        for pre in [false, true] {
            for bounded in [false, true] {
                let mut m = Model::new(Sense::Maximize);
                let x = m.add_var(0.0.., 1.);
                let y = m.add_var(0.0.., delta - 1.);
                m.add_constr(x - y, 0.);
                if bounded {
                    m.add_constr(x, ..=1. / delta);
                }
                match m.solve(&Options::default().presolve(pre)) {
                    Ok(feasible::Outcome::Optimal(s)) if bounded => assert_eq!(s.objective(), 1.),
                    Ok(feasible::Outcome::Unbounded) if !bounded => (),
                    Err(feasible::Error::Numerical(_)) if !cfg!(feature = "exact") => (),
                    other => panic!("{other:?}"),
                }
            }
        }
    }
}

#[test]
fn hessian_entries_survive_clone_cancellation_and_failed_updates() {
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(.., 0.);
    let y = m.add_var(.., 0.);
    m.add_hessian_entry(y, x, 1e16);
    m.add_hessian_entry(x, y, 1.);
    m.add_hessian_entry(x, x, f64::MAX);
    let mut copy = m.clone();
    assert!(copy.try_add_hessian_entry(x, x, f64::MAX).is_err());
    copy.add_hessian_entry(y, x, -1e16);
    assert_eq!(copy.hessian_entries().collect::<Vec<_>>(), [(x, x, f64::MAX), (x, y, 1.)]);
    copy.add_hessian_entry(x, y, -1.);
    copy.add_hessian_entry(x, x, -f64::MAX);
    assert_eq!(copy.hessian_entries().count(), 0);
    copy.add_hessian_entry(y, x, 3.);
    assert_eq!(copy.eval_objective(&[2., 4.]), 24.);
    assert_eq!(m.hessian_entries().collect::<Vec<_>>(), [(x, x, f64::MAX), (x, y, 1e16)]);
}

#[test]
fn hessian_prefixes_match_exact_sums() {
    use num_rational::BigRational;
    use num_traits::ToPrimitive;
    let mut model = Model::new(Sense::Minimize);
    let vars: Vec<_> = (0..17).map(|_| model.add_var(.., 0.)).collect();
    let mut sums = std::collections::BTreeMap::new();
    for term in [1e100, 1., f64::from_bits(1), -1e100, -1., -f64::from_bits(1), 3.] {
        for i in (0..17).rev() {
            let j = (7 * i + 2) % 17;
            let key = (i.min(j), i.max(j));
            model.try_add_hessian_entry(vars[j], vars[i], term).unwrap();
            *sums.entry(key).or_insert_with(BigRational::default) += BigRational::from_float(term).unwrap();
            let wanted: Vec<_> = sums
                .iter()
                .filter_map(|(&(a, b), q)| {
                    let v = q.to_f64().unwrap();
                    (v != 0.).then_some((vars[a], vars[b], v))
                })
                .collect();
            assert_eq!(model.hessian_entries().collect::<Vec<_>>(), wanted);
        }
    }
}
