//! Run with cargo run --release --example bench_accumulation -- [MPS files...]
use feasible::{LinExpr, Model, Options, Sense};
use std::{hint::black_box, time::Instant};
fn median(name: &str, n: usize, mut f: impl FnMut()) {
    f();
    let mut times = Vec::new();
    for _ in 0..7 {
        let t = Instant::now();
        for _ in 0..n {
            f();
        }
        times.push(t.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    times.sort_by(f64::total_cmp);
    println!("{name} {:.3} us", times[3]);
}
fn main() {
    for (label, terms) in [
        ("unique", &[1.0][..]),
        ("duplicates", &[1., 2., -1.]),
        ("cancellation", &[1e16, 1., -1e16]),
        ("wide", &[1e308, 1., -1e308]),
    ] {
        median(label, 4, || {
            let mut model = Model::new(Sense::Minimize);
            let x = model.add_var(.., 1.);
            for _ in 0..10000 {
                let mut row = LinExpr::new();
                for &a in black_box(terms) {
                    row.add_term(x, a);
                }
                model.add_constr(row, ..=1.);
            }
            black_box(model);
        });
    }
    for path in std::env::args().skip(1) {
        let input = feasible::io::read_to_string(&path).unwrap();
        let parse = || feasible::io::mps::parse(&input, feasible::io::MpsFormat::Free).unwrap();
        median(&format!("{path} parse"), 1, || {
            black_box(parse());
        });
        let model = parse();
        let opts = Options::default().threads(1);
        median(&format!("{path} solve"), 1, || {
            black_box(model.solve(&opts).unwrap().into_optimal().unwrap());
        });
    }
}
