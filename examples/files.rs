//! Write a model to MPS and LP files, read it back, and solve it.
//!
//! Run with `cargo run --example files`.

use feasible::io::MpsFormat;
use feasible::{Model, Options, Sense};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // ANCHOR: roundtrip
    let mut m = Model::new(Sense::Maximize);
    m.set_name("shop");
    let x = m.add_var(0.0.., 5.0);
    let y = m.add_int_var(0.0..=10.0, 4.0);
    m.set_var_name(x, "tables");
    m.set_var_name(y, "chairs");
    let c = m.add_constr(6.0 * x + 4.0 * y, ..=24.0);
    m.set_constr_name(c, "wood");

    let dir = std::env::temp_dir();
    let mps = dir.join("shop.mps");
    let lp = dir.join("shop.lp");
    m.write_mps(&mps, MpsFormat::Free)?;
    m.write_lp(&lp)?;
    println!("{}", std::fs::read_to_string(&lp)?);

    // `Model::read` picks the format from the extension (.lp, else MPS).
    for path in [&mps, &lp] {
        let back = Model::read(path)?;
        let tables = back.var_by_name("tables").expect("names are kept");
        let sol = back.solve(&Options::default())?.into_optimal().expect("optimal");
        println!("{}: objective {}, tables {}", path.display(), sol.objective(), sol[tables]);
    }
    Ok(())
    // ANCHOR_END: roundtrip
}
