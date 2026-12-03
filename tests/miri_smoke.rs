//! Tiny solves through every code path that uses `unsafe` (dual simplex,
//! barrier Cholesky, PDLP kernels and thread pool, branch-and-bound), small
//! enough to run under Miri: `cargo +nightly miri test --test miri_smoke`
//! (see .github/workflows/miri.yml). Also a fast regular test.

#![allow(clippy::needless_range_loop)] // index loops over several arrays at once

use feasible::{Method, Model, Options, Outcome, Sense};

/// max 5x + 4y, 6x + 4y <= 24, x + 2y <= 6, x, y >= 0: optimum 21 at (3, 1.5).
fn small_lp() -> Model {
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0.., 5.0);
    let y = m.add_var(0.0.., 4.0);
    m.add_constr(6.0 * x + 4.0 * y, ..=24.0);
    m.add_constr(x + 2.0 * y, ..=6.0);
    m
}

fn objective(out: Outcome) -> f64 {
    match out {
        Outcome::Optimal(s) => s.objective(),
        other => panic!("expected an optimal solution, got {other:?}"),
    }
}

#[test]
fn simplex() {
    let opts = Options::default().threads(1);
    assert!((objective(small_lp().solve(&opts).unwrap()) - 21.0).abs() < 1e-7);
}

#[test]
fn barrier() {
    let opts = Options::default().method(Method::Barrier).threads(1);
    assert!((objective(small_lp().solve(&opts).unwrap()) - 21.0).abs() < 1e-7);
}

#[test]
fn pdlp() {
    // two threads so that the PDLP worker pool runs (with
    // FEASIBLE_PDLP_THREADS=2 forwarded under Miri; see miri.yml)
    let opts = Options::default().method(Method::Pdlp).threads(2);
    assert!((objective(small_lp().solve(&opts).unwrap()) - 21.0).abs() < 1e-7);
}

#[test]
fn branch_and_bound() {
    // the same constraints with integer x, y: optimum 20 at (4, 0)
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_int_var(0.0.., 5.0);
    let y = m.add_int_var(0.0.., 4.0);
    m.add_constr(6.0 * x + 4.0 * y, ..=24.0);
    m.add_constr(x + 2.0 * y, ..=6.0);
    let opts = Options::default().threads(1).presolve(false);
    assert!((objective(m.solve(&opts).unwrap()) - 20.0).abs() < 1e-7);
}

#[test]
fn qp() {
    // min x^2 + y^2 - 2x - 4y s.t. x + y = 3, x, y >= 0 -> x = 1, y = 2, obj = -5
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0.., -2.0);
    let y = m.add_var(0.0.., -4.0);
    m.add_quad_term(x, x, 1.0);
    m.add_quad_term(y, y, 1.0);
    m.add_constr(x + y, 3.0..=3.0);
    let opts = Options::default().threads(1);
    assert!((objective(m.solve(&opts).unwrap()) - (-5.0)).abs() < 1e-6);
}
