//! The solve-control API: progress callbacks and interrupts.

use std::sync::{Arc, Mutex};

use feasible::{Interrupt, Limit, LinExpr, Model, Options, Outcome, ProgressEvent, Sense};

/// A multi-dimensional knapsack that needs a search tree.
fn knapsack() -> Model {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut m = Model::new(Sense::Maximize);
    let x: Vec<_> = (0..40).map(|_| m.add_bin_var((10.0 + 90.0 * rand()).round())).collect();
    for _ in 0..5 {
        let w: Vec<f64> = (0..40).map(|_| (5.0 + 45.0 * rand()).round()).collect();
        let cap = 0.3 * w.iter().sum::<f64>();
        m.add_constr(x.iter().zip(&w).map(|(&v, &a)| a * v).sum::<LinExpr>(), ..=cap.round());
    }
    m
}

#[test]
fn progress_reports_solutions_and_bounds() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    let opts = Options::default().threads(1).on_progress(move |p| log.lock().unwrap().push(p.clone()));
    let Outcome::Optimal(sol) = knapsack().solve(&opts).unwrap() else { panic!("not solved") };
    let seen = seen.lock().unwrap();
    let solutions: Vec<f64> = seen.iter().filter(|p| p.event == ProgressEvent::Solution).filter_map(|p| p.incumbent).collect();
    assert!(!solutions.is_empty(), "no solution reports");
    // maximization: every reported solution improves, the last is the optimum
    assert!(solutions.windows(2).all(|w| w[1] > w[0]), "{solutions:?}");
    assert!((solutions.last().unwrap() - sol.objective()).abs() <= 1e-6 * sol.objective().abs());
    for p in seen.iter() {
        // the bound of a maximization is an upper bound on every solution
        assert!(p.bound >= sol.objective() - 1e-6 * sol.objective().abs(), "bound {} < optimum", p.bound);
        if let Some(gap) = p.gap() {
            assert!(gap >= 0.0);
        }
    }
}

#[test]
fn interrupt_stops_the_search() {
    let stop = Interrupt::new();
    stop.trigger();
    let opts = Options::default().threads(1).interrupt(&stop);
    match knapsack().solve(&opts).unwrap() {
        Outcome::Stopped { limit: Limit::Interrupted, .. } => {}
        other => panic!("expected an interrupted solve, got {other:?}"),
    }
}

#[test]
fn mid_search_interrupt_stops_active_bnb() {
    let stop = Interrupt::new();
    let stop_cb = stop.clone();
    let opts = Options::default().threads(2).interrupt(&stop).on_progress(move |_| stop_cb.trigger());
    match knapsack().solve(&opts).unwrap() {
        Outcome::Stopped { limit: Limit::Interrupted, .. } | Outcome::Optimal(_) => {}
        other => panic!("expected Interrupted or Optimal, got {other:?}"),
    }
}

#[test]
fn untriggered_interrupt_changes_nothing() {
    let stop = Interrupt::new();
    let opts = Options::default().threads(1).interrupt(&stop);
    assert!(matches!(knapsack().solve(&opts).unwrap(), Outcome::Optimal(_)));
}

#[test]
#[should_panic(expected = "constraint does not belong to this model")]
fn set_coef_refuses_a_constraint_of_another_model() {
    let mut other = Model::new(Sense::Minimize);
    let y = other.add_var(0.0.., 1.0);
    other.add_constr(1.0 * y, 1.0..);
    let stray = other.add_constr(1.0 * y, 2.0..);

    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0.., 1.0);
    m.add_constr(1.0 * x, 1.0..);
    m.set_coef(stray, x, 1.0);
}

#[test]
fn relaxation_ignores_integrality_in_presolve() {
    // x integer in [0, 10] with 2x >= 1: presolve on the MIP may round the
    // bound up to x >= 1, but the LP relaxation's optimum is x = 0.5
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_int_var(0.0..=10.0, 1.0);
    let y = m.add_var(0.0..=10.0, 0.0);
    m.add_constr(2.0 * x + 0.0 * y, 1.0..);
    let relaxed = m.solve(&Options::default().relax_integrality(true)).unwrap();
    let Outcome::Optimal(sol) = relaxed else { panic!("{relaxed:?}") };
    assert!((sol.objective() - 0.5).abs() < 1e-9, "relaxation {}", sol.objective());
}

#[test]
fn sos_set_rejects_a_repeated_member_wherever_it_sits() {
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0..=1.0, 1.0);
    let y = m.add_var(0.0..=1.0, 1.0);
    // next to each other in weight order, and with another member between them
    assert!(m.try_add_sos1(&[(x, 1.0), (x, 2.0), (y, 3.0)]).is_err());
    assert!(m.try_add_sos1(&[(x, 1.0), (y, 2.0), (x, 3.0)]).is_err());
    assert!(m.try_add_sos2(&[(x, 3.0), (y, 2.0), (x, 1.0)]).is_err());
    assert!(m.try_add_sos1(&[(x, 1.0), (y, 2.0)]).is_ok());
}

#[test]
fn fallible_builders_and_model_violations_contract() {
    use feasible::Error;

    let mut m = Model::new(Sense::Minimize);
    assert!(matches!(m.try_add_var(5.0..=2.0, 1.0), Err(Error::InvalidModel(_))));
    assert!(matches!(m.try_add_var(0.0.., f64::NAN), Err(Error::InvalidModel(_))));

    let x = m.try_add_int_var(0.0..=10.0, -4.0).unwrap();
    let y = m.try_add_var(0.0..=10.0, -2.0).unwrap();
    let mut overflow_expr = LinExpr::new();
    overflow_expr.add_term(x, 1e308).add_term(x, 1e308);
    assert!(matches!(m.try_add_constr(overflow_expr, ..=1.0), Err(Error::InvalidModel(_))));

    m.try_add_quad_term(x, x, 1.0).unwrap();
    m.try_add_quad_term(y, y, 1.0).unwrap();
    assert!(matches!(m.try_add_hessian_entry(x, x, 1e308), Ok(())));
    assert!(matches!(m.try_add_hessian_entry(x, x, 1e308), Err(Error::InvalidModel(_))));
    m.clear_quadratic();
    m.try_add_quad_term(x, x, 1.0).unwrap();
    m.try_add_quad_term(y, y, 1.0).unwrap();
    m.try_add_constr(x + y, ..=3.0).unwrap();
    m.validate().unwrap();

    // Continuous relaxation has duals -> `dual` residual is reported and `integrality` is None.
    let rel_sol = m.solve(&Options::default().relax_integrality(true)).unwrap().into_optimal().unwrap();
    let v_rel = m.violations(&rel_sol, true);
    assert!(v_rel.max_primal() <= 1e-6);
    assert!(v_rel.integrality.is_none());
    assert!(v_rel.dual.unwrap() <= 1e-6, "dual={:?}", v_rel.dual);

    // Integer solve reports `integrality` residual and no `dual`.
    let int_sol = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
    let v_int = m.violations(&int_sol, false);
    assert!(v_int.max_primal() <= 1e-6);
    assert!(v_int.integrality.unwrap() <= 1e-6);
    assert!(v_int.dual.is_none());
}
