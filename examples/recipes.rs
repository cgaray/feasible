//! Modeling recipes: common business rules written as linear constraints.
//! Each recipe builds a small model, solves it and checks the answer.
//!
//! Run with `cargo run --release --example recipes`.

use feasible::{LinExpr, Model, Options, Outcome, Sense, Var};

fn solve(m: &Model) -> feasible::Solution {
    match m.solve(&Options::default()).expect("solver error") {
        Outcome::Optimal(sol) => sol,
        other => panic!("not optimal: {other:?}"),
    }
}

fn main() {
    fixed_charge();
    lateness();
    either_or();
    piecewise_cost();
    volume_discount();
    soft_constraint();
    println!("all recipes solved");
}

/// A machine that is used at all costs a setup; production needs the setup.
fn fixed_charge() {
    // ANCHOR: fixed_charge
    let mut m = Model::new(Sense::Maximize);
    let units = m.add_var(0.0..=120.0, 7.0); // profit 7 per unit
    let setup = m.add_bin_var(-400.0); // setup cost 400 if used
    // units <= 120 * setup: no production without the setup ("big-M"; use
    // the tightest bound you know for M, here the machine's capacity)
    m.add_constr(units - 120.0 * setup, ..=0.0);
    // ANCHOR_END: fixed_charge
    let sol = solve(&m);
    assert_eq!(sol.objective(), 7.0 * 120.0 - 400.0);
}

/// Each day of delay costs a penalty, finishing early is not allowed.
fn lateness() {
    // ANCHOR: lateness
    let (due, duration) = ([4.0, 6.0, 7.0], [3.0, 2.0, 4.0]);
    let mut m = Model::new(Sense::Minimize);
    // jobs run one after another in this order: start times and delays
    let start: Vec<Var> = (0..3).map(|_| m.add_var(0.0.., 0.0)).collect();
    let late: Vec<Var> = (0..3).map(|_| m.add_var(0.0.., 100.0)).collect(); // 100 per day late
    for j in 0..3 {
        // finish = start + duration; late >= finish - due (and late >= 0)
        m.add_constr(start[j] + duration[j] - late[j], ..=due[j]);
        // "no early production": the job may not finish before its due date
        m.add_constr(LinExpr::from(start[j]), (due[j] - duration[j])..);
        if j > 0 {
            // one machine: a job starts after the previous one finishes
            m.add_constr(start[j] - start[j - 1], duration[j - 1]..);
        }
    }
    // ANCHOR_END: lateness
    let sol = solve(&m);
    // job 1 starts at 1, ends 4; job 2 starts 4, ends 6; job 3 starts 6, ends 10: 3 days late
    assert!((sol.objective() - 300.0).abs() < 1e-6, "{}", sol.objective());
}

/// Either constraint A or constraint B must hold (not necessarily both).
fn either_or() {
    // ANCHOR: either_or
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0..=10.0, 1.0);
    let y = m.add_var(0.0..=10.0, 1.0);
    let pick_a = m.add_bin_var(0.0); // 1: enforce A, 0: enforce B
    // A: x + 2y <= 8, relaxed by M = 22 (its largest possible violation) when pick_a = 0
    m.add_constr(x + 2.0 * y + 22.0 * pick_a, ..=8.0 + 22.0);
    // B: 3x + y <= 9, relaxed by M = 31 when pick_a = 1
    m.add_constr(3.0 * x + y - 31.0 * pick_a, ..=9.0);
    // ANCHOR_END: either_or
    let sol = solve(&m);
    // with A alone the best is x = 8, y = 0 (8); with B alone x = 0, y = 9 (9)
    assert!((sol.objective() - 9.0).abs() < 1e-6, "{}", sol.objective());
}

/// A convex piecewise-linear cost: cheaper up to a volume, then pricier.
fn piecewise_cost() {
    // ANCHOR: piecewise
    let mut m = Model::new(Sense::Minimize);
    // buy 70 units: the first 50 cost 2 each, beyond that 3 each
    let cheap = m.add_var(0.0..=50.0, 2.0);
    let dear = m.add_var(0.0.., 3.0);
    m.add_constr(cheap + dear, 70.0..);
    // with increasing slopes the LP fills the cheap segment first by itself;
    // decreasing slopes (volume discounts) need a binary per segment
    // ANCHOR_END: piecewise
    let sol = solve(&m);
    assert!((sol.objective() - (50.0 * 2.0 + 20.0 * 3.0)).abs() < 1e-6);
}

/// A non-convex piecewise-linear cost (volume discounts), with the
/// incremental formulation: locally ideal, so its LP relaxation is as strong
/// as possible (Vielma 2015, "Mixed Integer Linear Programming Formulation
/// Techniques", section 6).
fn volume_discount() {
    // ANCHOR: volume_discount
    // unit price 5 up to 40 units, 3 from 40 to 100, 2 above 100 (up to 200)
    let breaks = [0.0, 40.0, 100.0, 200.0];
    let price = [5.0, 3.0, 2.0];
    let mut m = Model::new(Sense::Minimize);
    // delta[i]: amount bought in segment i
    let delta: Vec<Var> = (0..3).map(|i| m.add_var(0.0..=(breaks[i + 1] - breaks[i]), price[i])).collect();
    // full[i] = 1: segment i is used up, so segment i + 1 may be used
    let full: Vec<Var> = (0..2).map(|_| m.add_bin_var(0.0)).collect();
    for i in 0..2 {
        let len = breaks[i + 1] - breaks[i];
        let next = breaks[i + 2] - breaks[i + 1];
        m.add_constr(delta[i] - len * full[i], 0.0..); // full[i] => segment i full
        m.add_constr(delta[i + 1] - next * full[i], ..=0.0); // segment i + 1 only if segment i is full
    }
    let bought = m.add_var(0.0.., 0.0);
    m.add_constr(delta.iter().copied().sum::<LinExpr>() - bought, 0.0);
    m.add_constr(LinExpr::from(bought), 120.0..); // need at least 120 units
    // ANCHOR_END: volume_discount
    let sol = solve(&m);
    // 40 * 5 + 60 * 3 + 20 * 2
    assert!((sol.objective() - 420.0).abs() < 1e-6, "{}", sol.objective());
}

/// A soft constraint: allowed to be violated at a price.
fn soft_constraint() {
    // ANCHOR: soft
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_int_var(0.0..=10.0, 5.0);
    let overtime = m.add_var(0.0..=4.0, -8.0); // each overtime hour costs 8
    // regular capacity of 6 hours, extendable by paid overtime
    m.add_constr(x - overtime, ..=6.0);
    // ANCHOR_END: soft
    let sol = solve(&m);
    // overtime costs more than a unit earns: produce 6, no overtime
    assert!((sol.objective() - 30.0).abs() < 1e-6, "{}", sol.objective());
}
