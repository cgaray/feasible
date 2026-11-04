//! Exact rational solving of an LP whose data are not exact in binary.
//!
//! Run with `cargo run --example exact --features exact`.

use feasible::{ExactOutcome, Model, Options, Sense};

fn main() {
    // ANCHOR: solve
    // minimize x + y  subject to  x/3 + y >= 1,  x - y = 0.1
    // (0.1 and 1/3 have no exact binary representation; the solver takes
    // the f64 values in the model as the exact rationals they denote)
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0.., 1.0);
    let y = m.add_var(0.0.., 1.0);
    m.add_constr((1.0 / 3.0) * x + y, 1.0..);
    m.add_constr(x - y, 0.1);

    match m.solve_exact(&Options::default()).expect("exact solve") {
        ExactOutcome::Optimal(sol) => {
            println!("objective (exact)  {}", sol.objective());
            println!("objective (f64)    {}", sol.objective_f64());
            println!("x = {}", sol.value(x));
        }
        ExactOutcome::Infeasible(cert) => println!("infeasible, certificate {:?}", cert),
        ExactOutcome::Unbounded(_) => println!("unbounded"),
        ExactOutcome::Stopped(limit) => println!("stopped: {limit:?}"),
    }
    // ANCHOR_END: solve
}
