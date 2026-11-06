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
fn untriggered_interrupt_changes_nothing() {
    let stop = Interrupt::new();
    let opts = Options::default().threads(1).interrupt(&stop);
    assert!(matches!(knapsack().solve(&opts).unwrap(), Outcome::Optimal(_)));
}
