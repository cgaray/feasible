//! Solving one linear program many times with a [`Solver`](feasible::Solver): the
//! range of each variable over the optimal face, then the effect of removing each one.
//!
//! Run with `cargo run --example resolve`.

use feasible::{Error, Model, Options, Sense};

fn main() -> Result<(), Error> {
    // a small blending problem: three inputs, two capacity rows
    let mut m = Model::new(Sense::Maximize);
    let a = m.add_var(0.0..=40.0, 3.0);
    let b = m.add_var(0.0..=40.0, 3.0);
    let c = m.add_var(0.0..=40.0, 1.0);
    m.add_constr(a + b + c, ..=60.0);
    m.add_constr(a + b, ..=50.0);
    let vars = [("a", a), ("b", b), ("c", c)];
    let best = m.solve(&Options::default())?.into_optimal().expect("feasible and bounded");
    println!("optimum {}", best.objective());

    // ANCHOR: variability
    // hold the objective at its optimum, then ask how far each variable can move
    let mut on_face = m.clone();
    on_face.add_constr(3.0 * a + 3.0 * b + c, best.objective()..);
    let mut s = on_face.solver(&Options::default())?;
    for (_, v) in vars {
        s.set_obj(v, 0.0);
    }
    for (name, v) in vars {
        s.set_obj(v, 1.0);
        let hi = s.resolve()?.into_optimal().expect("the face is bounded").objective();
        // the sense is fixed: minimize by maximizing the negative
        s.set_obj(v, -1.0);
        let lo = -s.resolve()?.into_optimal().expect("the face is bounded").objective();
        s.set_obj(v, 0.0);
        println!("{name} ranges over [{lo}, {hi}] at the optimum");
    }
    // ANCHOR_END: variability

    // ANCHOR: deletion
    // take each variable out in turn and put it back
    let mut s = m.solver(&Options::default())?;
    for (name, v) in vars {
        let bounds = s.bounds(v);
        s.set_bounds(v, (0.0, 0.0));
        let without = s.resolve()?.into_optimal().expect("still feasible").objective();
        s.set_bounds(v, bounds);
        println!("without {name} the optimum is {without}");
    }
    // ANCHOR_END: deletion
    Ok(())
}
