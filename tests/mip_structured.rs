//! MIP correctness on small structured mixed-integer models (knapsacks,
//! fixed-charge networks with variable upper bounds, set partitioning),
//! against exhaustive enumeration of the integer columns with an LP over the
//! continuous ones. Every combination of cuts and presolve must agree: an
//! invalid cut or MIP presolve reduction shows up as a wrong optimum.

use glpk_rs::{LinExpr, Model, Options, Outcome, Sense, Var};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unif(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
    fn chance(&mut self, p: f64) -> bool {
        self.unif() < p
    }
}

fn sense(rng: &mut Rng) -> Sense {
    if rng.chance(0.5) { Sense::Minimize } else { Sense::Maximize }
}

/// Knapsack rows over binaries, a general integer and a continuous column.
fn knapsack(rng: &mut Rng) -> Model {
    let mut m = Model::new(sense(rng));
    let nb = rng.int(4, 9) as usize;
    let mut v: Vec<Var> = (0..nb).map(|_| m.add_bin_var(rng.int(-9, 9) as f64)).collect();
    if rng.chance(0.5) {
        v.push(m.add_int_var((rng.int(-1, 0) as f64, rng.int(1, 2) as f64), rng.int(-5, 5) as f64));
    }
    if rng.chance(0.5) {
        v.push(m.add_var((0.0, rng.int(1, 4) as f64), rng.int(-5, 5) as f64));
    }
    for _ in 0..rng.int(1, 4) {
        let mut e = LinExpr::new();
        let mut tot = 0.0;
        for &x in &v {
            if rng.chance(0.75) {
                let a = if rng.chance(0.2) { -rng.int(1, 9) } else { rng.int(1, 25) } as f64;
                let a = if rng.chance(0.3) { a + 0.5 } else { a };
                e.add_term(x, a);
                tot += a.abs();
            }
        }
        let b = (tot * rng.unif() * 0.7).round();
        match rng.int(0, 5) {
            0 => m.add_constr(-1.0 * e, -b..),
            1 => m.add_constr(e, (b - 3.0)..=b),
            _ => m.add_constr(e, ..=b),
        };
    }
    m
}

/// Fixed-charge network: arcs with flow `x <= u y` (often with a loose
/// big-M `u`), node balance rows, and an optional arc capacity.
fn fixed_charge(rng: &mut Rng) -> Model {
    let mut m = Model::new(Sense::Minimize);
    let nodes = rng.int(2, 4) as usize;
    let arcs = rng.int(nodes as i64, 7) as usize;
    let mut balance: Vec<LinExpr> = (0..nodes).map(|_| LinExpr::new()).collect();
    let mut demand = vec![0.0; nodes];
    for k in 1..nodes {
        demand[k] = rng.int(0, 6) as f64;
    }
    demand[0] = -demand.iter().sum::<f64>(); // node 0 supplies
    let big = demand.iter().map(|d| d.abs()).sum::<f64>() + rng.int(0, 20) as f64;
    for a in 0..arcs {
        let (from, to) = if a < nodes - 1 {
            (0, a + 1)
        } else {
            let f = rng.int(0, nodes as i64 - 1) as usize;
            let mut t = rng.int(0, nodes as i64 - 1) as usize;
            if t == f {
                t = (t + 1) % nodes;
            }
            (f, t)
        };
        let u = if rng.chance(0.5) { big } else { rng.int(1, 8) as f64 };
        let x = m.add_var(0.0.., rng.int(0, 4) as f64);
        let y = m.add_bin_var(rng.int(1, 12) as f64);
        if rng.chance(0.5) {
            m.add_constr(x - u * y, ..=0.0);
        } else {
            m.add_constr(u * y - x, 0.0..);
        }
        // inflow - outflow = demand
        balance[to].add_term(x, 1.0);
        balance[from].add_term(x, -1.0);
    }
    for (k, e) in balance.into_iter().enumerate() {
        if rng.chance(0.3) && demand[k] > 0.0 {
            m.add_constr(e, demand[k]..);
        } else {
            m.add_constr(e, demand[k]..=demand[k]);
        }
    }
    if rng.chance(0.3) {
        // budget on the number of open arcs
        let mut e = LinExpr::new();
        for j in 0..m.num_vars() {
            if m.is_integer(Var::from_index(j)) {
                e.add_term(Var::from_index(j), 1.0);
            }
        }
        m.add_constr(e, ..=rng.int(1, arcs as i64) as f64);
    }
    m
}

/// Set partitioning / packing / covering rows plus a knapsack side row.
fn set_partitioning(rng: &mut Rng) -> Model {
    let mut m = Model::new(sense(rng));
    let nb = rng.int(5, 10) as usize;
    let v: Vec<Var> = (0..nb).map(|_| m.add_bin_var(rng.int(-9, 9) as f64)).collect();
    for _ in 0..rng.int(2, 6) {
        let mut e = LinExpr::new();
        let mut cnt = 0;
        for &x in &v {
            if rng.chance(0.4) {
                e.add_term(x, 1.0);
                cnt += 1;
            }
        }
        if cnt == 0 {
            continue;
        }
        match rng.int(0, 3) {
            0 | 1 => m.add_constr(e, 1.0..=1.0),
            2 => m.add_constr(e, ..=1.0),
            _ => m.add_constr(e, 1.0..),
        };
    }
    if rng.chance(0.5) {
        let mut e = LinExpr::new();
        for &x in &v {
            e.add_term(x, rng.int(1, 9) as f64);
        }
        m.add_constr(e, ..=rng.int(5, 20) as f64);
    }
    m
}

/// Parity rows `sum_S x - 2 z = b` (lights-out like) plus a knapsack.
fn parity(rng: &mut Rng) -> Model {
    let mut m = Model::new(sense(rng));
    let nb = rng.int(4, 8) as usize;
    let v: Vec<Var> = (0..nb).map(|_| m.add_bin_var(rng.int(-5, 9) as f64)).collect();
    for _ in 0..rng.int(2, 4) {
        let mut e = LinExpr::new();
        let mut cnt = 0;
        for &x in &v {
            if rng.chance(0.5) {
                e.add_term(x, if rng.chance(0.2) { 3.0 } else { 1.0 });
                cnt += 1;
            }
        }
        let z = m.add_int_var((0.0, (cnt / 2 + 1) as f64), rng.int(-1, 1) as f64);
        e.add_term(z, -2.0);
        let b = rng.int(0, 1) as f64;
        m.add_constr(e, b..=b);
    }
    if rng.chance(0.5) {
        let mut e = LinExpr::new();
        for &x in &v {
            e.add_term(x, rng.int(1, 9) as f64);
        }
        m.add_constr(e, ..=rng.int(5, 20) as f64);
    }
    m
}

/// Multi-commodity network loading: per-commodity node rows and shared
/// capacity rows `sum_k x_ka <= b + sum_t c_t y_ta` with integer modules.
fn network_loading(rng: &mut Rng) -> Model {
    let mut m = Model::new(Sense::Minimize);
    let nodes = 3;
    let ncom = rng.int(1, 3) as usize;
    let narcs = rng.int(2, 4) as usize;
    let mut rows: Vec<Vec<LinExpr>> = (0..ncom).map(|_| (0..nodes).map(|_| LinExpr::new()).collect()).collect();
    let mut nint = 0;
    for _ in 0..narcs {
        let t = rng.int(0, 2) as usize;
        let h = (t + rng.int(1, 2) as usize) % nodes;
        let mut e = LinExpr::new();
        for row in rows.iter_mut() {
            let x = m.add_var(0.0.., rng.int(0, 2) as f64);
            row[h].add_term(x, 1.0);
            row[t].add_term(x, -1.0);
            e.add_term(x, 1.0);
        }
        for _ in 0..rng.int(1, 2) {
            if nint >= 5 {
                break;
            }
            nint += 1;
            let c = rng.int(1, 7) as f64;
            let y = m.add_int_var((0.0, rng.int(1, 2) as f64), rng.int(1, 9) as f64);
            e.add_term(y, -c);
        }
        m.add_constr(e, ..=0.0);
    }
    for row in rows {
        let (src, dst) = (rng.int(0, 2) as usize, rng.int(0, 2) as usize);
        let q = rng.int(1, 6) as f64;
        for (v, e) in row.into_iter().enumerate() {
            let d = if src == dst { 0.0 } else if v == dst { q } else if v == src { -q } else { 0.0 };
            m.add_constr(e, d..=d);
        }
    }
    m
}

/// Optimum by enumerating the integer columns (LP over the continuous ones).
fn brute_force(model: &Model) -> Option<f64> {
    let ints: Vec<Var> = model.vars().filter(|&v| model.is_integer(v)).collect();
    let cont = ints.len() < model.num_vars();
    let max = model.sense() == Sense::Maximize;
    let mut x: Vec<f64> = ints.iter().map(|&v| model.bounds(v).0).collect();
    let mut best: Option<f64> = None;
    loop {
        let z = if cont {
            let mut fixed = model.clone();
            for (k, &v) in ints.iter().enumerate() {
                fixed.set_bounds(v, (x[k], x[k]));
                fixed.set_integer(v, false);
            }
            let opts = Options { presolve: false, ..Options::default() };
            match fixed.solve(&opts).unwrap() {
                Outcome::Optimal(s) => Some(s.objective()),
                Outcome::Infeasible => None,
                o => panic!("unexpected LP outcome {o:?}"),
            }
        } else {
            let mut xf = vec![0.0; model.num_vars()];
            for (k, &v) in ints.iter().enumerate() {
                xf[v.index()] = x[k];
            }
            let act = model.eval_activities(&xf);
            let feas = model.constrs().all(|c| {
                let (l, u) = model.constr_bounds(c);
                act[c.index()] >= l - 1e-9 && act[c.index()] <= u + 1e-9
            });
            feas.then(|| model.eval_objective(&xf))
        };
        if let Some(z) = z {
            best = Some(match best {
                None => z,
                Some(b) if max => b.max(z),
                Some(b) => b.min(z),
            });
        }
        let mut k = 0;
        loop {
            if k == ints.len() {
                return best;
            }
            if x[k] < model.bounds(ints[k]).1 {
                x[k] += 1.0;
                break;
            }
            x[k] = model.bounds(ints[k]).0;
            k += 1;
        }
    }
}

fn check_family(name: &str, seed: u64, trials: usize, generate: fn(&mut Rng) -> Model) {
    let mut rng = Rng(seed);
    for trial in 0..trials {
        let model = generate(&mut rng);
        if let Ok(path) = std::env::var("DUMP_TRIAL") {
            if path.ends_with(&format!("{name}-{trial}.mps")) {
                std::fs::write(&path, glpk_rs::io::mps::to_string(&model, glpk_rs::io::MpsFormat::Free)).unwrap();
            }
        }
        let expected = brute_force(&model);
        for (cuts, presolve) in [(true, true), (false, true), (true, false), (false, false)] {
            let opts = Options { mip_gap: 0.0, cuts, presolve, ..Options::default() };
            let what = format!("{name} trial {trial} (cuts {cuts}, presolve {presolve})");
            match (model.solve(&opts).unwrap(), expected) {
                (Outcome::Optimal(sol), Some(z)) => {
                    assert!((sol.objective() - z).abs() < 1e-6 * (1.0 + z.abs()), "{what}: got {} expected {z}", sol.objective());
                    // the reported point must be feasible for the original model
                    let act = model.eval_activities(sol.values());
                    for c in model.constrs() {
                        let (l, u) = model.constr_bounds(c);
                        let a = act[c.index()];
                        assert!(a >= l - 1e-6 && a <= u + 1e-6, "{what}: row {} violated", c.index());
                    }
                    for v in model.vars() {
                        let (l, u) = model.bounds(v);
                        assert!(sol[v] >= l - 1e-6 && sol[v] <= u + 1e-6, "{what}: bound violated");
                        if model.is_integer(v) {
                            assert!((sol[v] - sol[v].round()).abs() < 1e-6, "{what}: non-integral");
                        }
                    }
                }
                (Outcome::Infeasible, None) => {}
                (o, e) => panic!("{what}: solver {o:?}, brute force {e:?}"),
            }
        }
    }
}

#[test]
fn knapsack_mips_match_brute_force() {
    check_family("knapsack", 11, 500, knapsack);
}

#[test]
fn fixed_charge_mips_match_brute_force() {
    check_family("fixed charge", 23, 500, fixed_charge);
}

#[test]
fn set_partitioning_mips_match_brute_force() {
    check_family("set partitioning", 37, 500, set_partitioning);
}

#[test]
fn parity_mips_match_brute_force() {
    check_family("parity", 41, 500, parity);
}

#[test]
fn network_loading_mips_match_brute_force() {
    check_family("network loading", 53, 300, network_loading);
}
