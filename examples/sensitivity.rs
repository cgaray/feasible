//! Duals, reduced costs, basis status, and a warm-started re-solve after a
//! change to the model.
//!
//! Run with `cargo run --example sensitivity`.

use feasible::{BasisStatus, Model, Options, Sense};

fn main() {
    // ANCHOR: duals
    // minimize cost of a diet: 2 foods, 2 nutrient minimums
    let mut m = Model::new(Sense::Minimize);
    let bread = m.add_var(0.0.., 0.6);
    let milk = m.add_var(0.0.., 0.9);
    let energy = m.add_constr(4.0 * bread + 2.0 * milk, 10.0..);
    let protein = m.add_constr(1.0 * bread + 3.0 * milk, 6.0..);
    m.set_var_name(bread, "bread");
    m.set_var_name(milk, "milk");

    let sol = m.solve(&Options::default()).unwrap().into_optimal().expect("optimal");
    println!("cost {:.4}", sol.objective());
    for v in [bread, milk] {
        let basis = sol.basis().unwrap();
        println!(
            "{:6} = {:.4}  reduced cost {:.4}  {:?}",
            m.var_name(v).unwrap(),
            sol[v],
            sol.reduced_cost(v).unwrap(),
            basis.var_status(v)
        );
    }
    // Shadow prices: the cost of one more unit of each requirement.
    println!("energy  dual {:.4}", sol.dual(energy).unwrap());
    println!("protein dual {:.4}", sol.dual(protein).unwrap());
    // The duals certify the optimum: b'y equals the cost.
    let bound = 10.0 * sol.dual(energy).unwrap() + 6.0 * sol.dual(protein).unwrap();
    assert!((bound - sol.objective()).abs() < 1e-9);
    // ANCHOR_END: duals

    // ANCHOR: warm
    // Raise the protein requirement and re-solve from the previous basis.
    // Here the same basis stays optimal, so no pivot is needed at all; a
    // larger change usually takes a few pivots instead of a full solve.
    m.set_constr_bounds(protein, 8.0..);
    let opts = Options { warm_start: sol.basis().cloned(), ..Options::default() };
    let sol2 = m.solve(&opts).unwrap().into_optimal().expect("optimal");
    println!("new cost {:.4} after {} iterations", sol2.objective(), sol2.stats().iterations);
    assert_eq!(sol2.basis().unwrap().var_status(milk), BasisStatus::Basic);
    // ANCHOR_END: warm
}
