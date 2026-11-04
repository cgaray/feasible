//! A first linear program: build, solve, read the answer.
//!
//! Run with `cargo run --example quickstart`.

use feasible::{Model, Options, Outcome, Sense};

fn main() {
    // ANCHOR: model
    // A furniture shop makes tables (x) and chairs (y).
    //   maximize profit   5x + 4y
    //   wood:             6x + 4y <= 24
    //   labour hours:      x + 2y <= 6
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0.., 5.0); // bounds, objective coefficient
    let y = m.add_var(0.0.., 4.0);
    let wood = m.add_constr(6.0 * x + 4.0 * y, ..=24.0);
    let labour = m.add_constr(x + 2.0 * y, ..=6.0);
    // ANCHOR_END: model

    match m.solve(&Options::default()).expect("solver error") {
        Outcome::Optimal(sol) => {
            println!("profit  {:.4}", sol.objective());
            println!("tables  {:.4}", sol[x]);
            println!("chairs  {:.4}", sol[y]);
            // what one more unit of each resource would be worth
            println!("wood    {:.4}", sol.dual(wood).unwrap());
            println!("labour  {:.4}", sol.dual(labour).unwrap());
            // an upper bound on the profit that holds despite rounding errors
            println!("bound   {:?}", sol.certified_bound());
            assert!((sol.objective() - 21.0).abs() < 1e-9);
        }
        Outcome::Infeasible => println!("no feasible plan"),
        Outcome::Unbounded => println!("profit is unbounded"),
        Outcome::Stopped { limit, .. } => println!("stopped by the {limit:?} limit"),
    }
}
