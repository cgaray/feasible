//! Watching a MIP solve and stopping it early: a progress callback that
//! prints the gap and triggers an `Interrupt` once the gap is small enough.
//!
//! Run with `cargo run --release --example progress`.

use feasible::{Interrupt, Limit, LinExpr, Model, Options, Outcome, Sense};

fn main() {
    // a multi-dimensional knapsack with enough items to need a search tree
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut m = Model::new(Sense::Maximize);
    let pick: Vec<_> = (0..60).map(|_| m.add_bin_var((10.0 + 90.0 * rand()).round())).collect();
    for _ in 0..8 {
        let w: Vec<f64> = (0..60).map(|_| (5.0 + 45.0 * rand()).round()).collect();
        let cap = (0.3 * w.iter().sum::<f64>()).round();
        m.add_constr(pick.iter().zip(&w).map(|(&p, &a)| a * p).sum::<LinExpr>(), ..=cap);
    }

    // ANCHOR: progress
    let stop = Interrupt::new();
    let watcher = stop.clone();
    let opts = Options::default().interrupt(&stop).on_progress(move |p| {
        let best = p.incumbent.map_or("-".into(), |z| z.to_string());
        let gap = p.gap().map_or("-".into(), |g| format!("{:.3}%", 100.0 * g));
        println!("{:>8.3}s {:>8} nodes  best {best:>8}  bound {:>10.2}  gap {gap}", p.elapsed.as_secs_f64(), p.nodes, p.bound);
        // good enough for this application: stop within 0.1% of optimal
        if p.gap().is_some_and(|g| g < 1e-3) {
            watcher.trigger();
        }
    });
    match m.solve(&opts).expect("solver error") {
        Outcome::Optimal(sol) => println!("optimal: {}", sol.objective()),
        Outcome::Stopped { limit: Limit::Interrupted, best: Some(sol) } => {
            println!("stopped at a small gap: {} (bound {:.2})", sol.objective(), sol.stats().best_bound)
        }
        other => println!("{other:?}"),
    }
    // ANCHOR_END: progress
}
