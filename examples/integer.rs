//! A mixed-integer program: a knapsack with a side constraint, solved with a
//! time limit, a MIP gap and a starting solution.
//!
//! Run with `cargo run --release --example integer`.

use std::time::Duration;

use feasible::{LinExpr, Model, Options, Outcome, Sense};

fn main() {
    // ANCHOR: model
    // Pick items to maximize value within a weight budget; at most 3 items.
    let value = [10.0, 13.0, 7.0, 8.0, 12.0, 5.0];
    let weight = [5.0, 7.0, 3.0, 4.0, 6.0, 2.0];

    let mut m = Model::new(Sense::Maximize);
    let pick: Vec<_> = value.iter().map(|&v| m.add_bin_var(v)).collect();
    let total_weight: LinExpr = pick.iter().zip(weight).map(|(&p, w)| w * p).sum();
    let budget = m.add_constr(total_weight, ..=15.0);
    m.add_constr(pick.iter().copied().sum::<LinExpr>(), ..=3.0);

    // A general integer variable: crates of filler, 0..=4 of them, each
    // worth 1.5 and weighing 1 (added to the weight budget afterwards).
    let filler = m.add_int_var(0.0..=4.0, 1.5);
    m.set_coef(budget, filler, 1.0);

    let opts = Options {
        time_limit: Some(Duration::from_secs(10)),
        mip_gap: 1e-4,                                            // stop within 0.01% of optimal
        mip_start: Some(vec![1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]), // a known feasible plan
        ..Options::default()
    };

    match m.solve(&opts).expect("solver error") {
        Outcome::Optimal(sol) => {
            let chosen: Vec<usize> = (0..pick.len()).filter(|&i| sol[pick[i]] > 0.5).collect();
            println!("value {}  items {:?}  filler {}", sol.objective(), chosen, sol[filler]);
            println!("nodes {}  bound {}", sol.stats().nodes, sol.stats().best_bound);
        }
        Outcome::Stopped { best: Some(sol), .. } => {
            println!("time limit: best found {} (bound {})", sol.objective(), sol.stats().best_bound)
        }
        other => println!("{other:?}"),
        // ANCHOR_END: model
    }
}
