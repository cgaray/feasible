//! The persistent [`Solver`] handle: repeated solves of one LP must agree with solving the
//! edited model from scratch.

use feasible::{Error, IntoBounds, LinExpr, Model, Options, Outcome, Sense, Solver, Var};

/// A feasible, bounded LP with coefficients spread over a few orders of magnitude (so
/// that it is scaled): `rows` rows `a x <= b` with `b > 0` over `0 <= x <= 10`.
fn random_lp(seed: u64, rows: usize, cols: usize) -> (Model, Vec<Var>, impl FnMut(i64, i64) -> i64) {
    let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    let mut int = move |lo: i64, hi: i64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        lo + (state % (hi - lo + 1) as u64) as i64
    };
    let mut m = Model::new(Sense::Maximize);
    let vars: Vec<Var> = (0..cols).map(|_| m.add_var(0.0..=10.0, int(-5, 9) as f64)).collect();
    for _ in 0..rows {
        let mut row = LinExpr::new();
        for &v in &vars {
            if int(0, 2) == 0 {
                row.add_term(v, int(-3, 6) as f64 * [1.0, 1.0, 0.01, 100.0][int(0, 3) as usize]);
            }
        }
        m.add_constr(row, ..=int(1, 40) as f64);
    }
    (m, vars, int)
}

/// A solver and a model kept in step with it, to solve from scratch for comparison.
struct Pair {
    s: Solver,
    m: Model,
}

impl Pair {
    fn new(m: &Model) -> Pair {
        Pair { s: m.solver(&Options::default()).unwrap(), m: m.clone() }
    }
    fn set_obj(&mut self, v: Var, coef: f64) {
        self.s.set_obj(v, coef);
        self.m.set_obj(v, coef);
        assert_eq!(self.s.obj(v), coef);
    }
    fn set_bounds(&mut self, v: Var, bounds: impl IntoBounds + Clone) {
        self.s.set_bounds(v, bounds.clone());
        self.m.set_bounds(v, bounds);
        assert_eq!(self.s.bounds(v), self.m.bounds(v));
    }
    /// The solver's answer against a solve of the edited model from scratch.
    fn assert_agrees(&mut self, tag: &str) {
        let got = self.s.resolve().unwrap_or_else(|e| panic!("{tag}: {e}"));
        let want = self.m.solve(&Options::default()).unwrap_or_else(|e| panic!("{tag}: reference: {e}"));
        match (&got, &want) {
            (Outcome::Optimal(a), Outcome::Optimal(b)) => {
                let err = (a.objective() - b.objective()).abs() / (1.0 + b.objective().abs());
                assert!(err < 1e-7, "{tag}: objective {} instead of {}", a.objective(), b.objective());
                let viol = self.m.violations(a, true);
                assert!(viol.bound_rel <= 1e-6 && viol.constr_rel <= 1e-6, "{tag}: violations {viol:?}");
                assert!(a.basis().is_some() && a.duals().is_some(), "{tag}: a basic solution with duals");
            }
            (Outcome::Infeasible, Outcome::Infeasible) | (Outcome::Unbounded, Outcome::Unbounded) => {}
            _ => panic!("{tag}: {got:?} instead of {want:?}"),
        }
    }
}

#[test]
fn objective_changes_agree_with_solving_from_scratch() {
    for seed in 1..=6 {
        let (m, vars, _) = random_lp(seed, 15, 25);
        let mut s = Pair::new(&m);
        s.assert_agrees(&format!("seed {seed}, as given"));
        for &v in &vars {
            s.set_obj(v, 0.0);
        }
        // one variable at a time, up and then down: the shape of a variability analysis
        for (j, &v) in vars.iter().enumerate() {
            for coef in [1.0, -1.0] {
                s.set_obj(v, coef);
                s.assert_agrees(&format!("seed {seed}, column {j}, coefficient {coef}"));
            }
            s.set_obj(v, 0.0);
        }
    }
}

#[test]
fn bound_changes_agree_with_solving_from_scratch() {
    for seed in 1..=6 {
        let (m, vars, _) = random_lp(seed, 15, 25);
        let mut s = Pair::new(&m);
        let first = s.s.resolve().unwrap().into_optimal().unwrap().objective();
        // take one variable out at a time and put it back: the shape of a deletion scan
        for (j, &v) in vars.iter().enumerate() {
            s.set_bounds(v, (0.0, 0.0));
            s.assert_agrees(&format!("seed {seed}, column {j} fixed at zero"));
            s.set_bounds(v, 0.0..=10.0);
        }
        let last = s.s.resolve().unwrap().into_optimal().unwrap().objective();
        assert!((first - last).abs() <= 1e-7 * (1.0 + first.abs()), "seed {seed}: {last} after restoring, {first} before");
    }
}

#[test]
fn mixed_edits_agree_with_solving_from_scratch() {
    for seed in 1..=4 {
        let (m, vars, mut int) = random_lp(seed, 20, 30);
        let mut s = Pair::new(&m);
        for step in 0..60 {
            let v = vars[int(0, vars.len() as i64 - 1) as usize];
            match int(0, 3) {
                0 => s.set_obj(v, int(-5, 9) as f64),
                1 => s.set_bounds(v, (0.0, int(0, 10) as f64)),
                2 => s.set_bounds(v, (int(-4, 0) as f64, int(1, 10) as f64)),
                _ => s.set_bounds(v, int(0, 5) as f64..),
            }
            s.assert_agrees(&format!("seed {seed}, step {step}"));
        }
    }
}

#[test]
fn recovers_from_infeasible_and_unbounded_programs() {
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0..=4.0, 1.0);
    let y = m.add_var(0.0..=4.0, 1.0);
    m.add_constr(x + y, ..=6.0);
    m.add_constr(x - y, 1.0..);
    let mut s = m.solver(&Options::default()).unwrap();
    assert_eq!(s.resolve().unwrap().into_optimal().unwrap().objective(), 6.0);

    // x <= 0.5 contradicts x - y >= 1 with y >= 0
    s.set_bounds(x, (0.0, 0.5));
    assert!(matches!(s.resolve().unwrap(), Outcome::Infeasible));
    s.set_bounds(x, 0.0..=4.0);
    assert_eq!(s.resolve().unwrap().into_optimal().unwrap().objective(), 6.0);

    // without its upper bound x grows forever along x - y >= 1 ... but x + y <= 6 holds it;
    // free y downwards instead and reward that
    s.set_bounds(y, ..=4.0);
    s.set_obj(y, -1.0);
    let out = s.resolve().unwrap();
    assert!(matches!(out, Outcome::Unbounded), "{out:?}");
    s.set_bounds(y, 0.0..=4.0);
    s.set_obj(y, 1.0);
    assert_eq!(s.resolve().unwrap().into_optimal().unwrap().objective(), 6.0);
}

#[test]
fn an_unchanged_program_costs_no_iterations() {
    let (m, vars, _) = random_lp(3, 15, 25);
    let mut s = m.solver(&Options::default()).unwrap();
    let first = s.resolve().unwrap().into_optimal().unwrap();
    assert!(first.stats().iterations > 0);
    let again = s.resolve().unwrap().into_optimal().unwrap();
    assert_eq!(again.stats().iterations, 0);
    assert_eq!(again.objective(), first.objective());

    // an edit that is undone before solving is no change either
    s.set_bounds(vars[0], (0.0, 0.0));
    s.set_bounds(vars[0], 0.0..=10.0);
    assert_eq!(s.resolve().unwrap().into_optimal().unwrap().stats().iterations, 0);
}

#[test]
fn starts_from_a_warm_start_basis() {
    let (m, _, _) = random_lp(5, 15, 25);
    let cold = m.solve(&Options::default().presolve(false)).unwrap().into_optimal().unwrap();
    let basis = cold.basis().cloned().unwrap();
    let mut s = m.solver(&Options::default().warm_start(basis)).unwrap();
    let warm = s.resolve().unwrap().into_optimal().unwrap();
    assert_eq!(warm.stats().iterations, 0, "the optimal basis needs no pivots");
    assert!((warm.objective() - cold.objective()).abs() <= 1e-9 * (1.0 + cold.objective().abs()));
}

#[test]
fn limits_count_for_each_solve() {
    let (m, vars, _) = random_lp(2, 15, 25);
    let mut s = m.solver(&Options::default().iteration_limit(1)).unwrap();
    assert!(matches!(s.resolve().unwrap(), Outcome::Stopped { .. }), "one iteration does not solve it");
    // each call gets its own allowance, so repeated calls get there
    let mut solved = None;
    for _ in 0..500 {
        if let Outcome::Optimal(sol) = s.resolve().unwrap() {
            solved = Some(sol);
            break;
        }
    }
    let want = m.solve(&Options::default()).unwrap().into_optimal().unwrap().objective();
    let got = solved.expect("optimal within 500 single-iteration solves").objective();
    assert!((got - want).abs() <= 1e-7 * (1.0 + want.abs()));
    let _ = vars;
}

#[test]
fn takes_linear_programs_only() {
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_int_var(0.0..=4.0, 1.0);
    m.add_constr(x, ..=3.5);
    assert!(matches!(m.solver(&Options::default()), Err(Error::Unsupported(_))));
}

#[test]
fn edits_are_kept_and_the_model_is_left_alone() {
    let (m, vars, _) = random_lp(1, 5, 6);
    let mut s = m.solver(&Options::default()).unwrap();
    s.set_obj(vars[2], 7.5);
    s.set_bounds(vars[3], (1.0, 2.0));
    assert_eq!(s.obj(vars[2]), 7.5);
    assert_eq!(s.bounds(vars[3]), (1.0, 2.0));
    // the caller's model is untouched
    assert_eq!(m.bounds(vars[3]), (0.0, 10.0));
}
