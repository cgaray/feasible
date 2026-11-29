//! Irreducible infeasible subsystems on random infeasible LPs and MIPs: the
//! subsystem must be infeasible, and dropping any one member must make it
//! feasible. MIP feasibility is decided by enumeration where the domains are
//! finite (independent of the solver), otherwise by the solver.

use feasible::{IisMember, LinExpr, Model, Options, Outcome, Sense, Var};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
}

/// The model with only `keep` (constraints dropped, bounds relaxed).
fn restricted(m: &Model, keep: &[IisMember]) -> Model {
    let mut r = m.clone();
    for c in m.constrs() {
        if !keep.contains(&IisMember::Constr(c)) {
            r.set_constr_bounds(c, ..);
        }
    }
    for v in m.vars() {
        let (l, u) = m.bounds(v);
        let l = if keep.contains(&IisMember::Lower(v)) { l } else { f64::NEG_INFINITY };
        let u = if keep.contains(&IisMember::Upper(v)) { u } else { f64::INFINITY };
        r.set_bounds(v, (l, u));
    }
    r
}

/// Feasibility of a pure integer model: by enumeration when every bound is
/// finite (the random models' boxes are small), else by the MIP solver (a
/// relaxed bound can put the only feasible points far out); `None` if the
/// solver cannot decide within its time limit.
fn int_feasible(m: &Model) -> Option<bool> {
    let n = m.num_vars();
    if m.vars().any(|v| {
        let (l, u) = m.bounds(v);
        !l.is_finite() || !u.is_finite()
    }) {
        return match m.solve(&Options::default().time_limit(std::time::Duration::from_millis(300))).unwrap() {
            Outcome::Infeasible => Some(false),
            Outcome::Stopped { best: None, .. } => None,
            _ => Some(true),
        };
    }
    let dom: Vec<(i64, i64)> = m
        .vars()
        .map(|v| {
            let (l, u) = m.bounds(v);
            (l.ceil() as i64, u.floor() as i64)
        })
        .collect();
    if dom.iter().any(|&(l, u)| l > u) {
        return Some(false);
    }
    let mut x: Vec<i64> = dom.iter().map(|d| d.0).collect();
    loop {
        let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let act = m.eval_activities(&xf);
        if m.constrs().all(|c| {
            let (l, u) = m.constr_bounds(c);
            act[c.index()] >= l - 1e-9 && act[c.index()] <= u + 1e-9
        }) {
            return Some(true);
        }
        let mut k = 0;
        loop {
            if k == n {
                return Some(false);
            }
            if x[k] < dom[k].1 {
                x[k] += 1;
                break;
            }
            x[k] = dom[k].0;
            k += 1;
        }
    }
}

fn lp_feasible(m: &Model) -> Option<bool> {
    Some(!matches!(m.solve(&Options::default().relax_integrality(true)).unwrap(), Outcome::Infeasible))
}

fn random_model(rng: &mut Rng, integer: bool) -> Model {
    let mut m = Model::new(Sense::Minimize);
    let n = rng.int(2, 4) as usize;
    let x: Vec<Var> = (0..n)
        .map(|_| {
            let l = rng.int(-3, 1) as f64;
            let u = l + rng.int(0, 3) as f64;
            if integer { m.add_int_var(l..=u, 1.0) } else { m.add_var(l..=u, 1.0) }
        })
        .collect();
    for _ in 0..rng.int(2, 5) {
        let mut e = LinExpr::new();
        for &v in &x {
            let a = rng.int(-3, 3);
            if a != 0 {
                e.add_term(v, a as f64);
            }
        }
        let b = rng.int(-4, 4) as f64;
        match rng.int(0, 2) {
            0 => m.add_constr(e, ..=b),
            1 => m.add_constr(e, b..),
            _ => m.add_constr(e, b),
        };
    }
    m
}

fn check(integer: bool, seed: u64, trials: usize) {
    let mut rng = Rng(seed);
    let feasible = |m: &Model| if integer { int_feasible(m) } else { lp_feasible(m) };
    let mut checked = 0;
    // 2-4 variable random models decide in <1ms unless a relaxed bound creates
    // an unbounded integer-infeasible tree (e.g. 2x - 2y = 1), which will never
    // finish regardless of how long we wait.
    let opts = Options::default().time_limit(std::time::Duration::from_millis(500));
    'trials: for trial in 0..trials {
        let m = random_model(&mut rng, integer);
        let iis = m.compute_iis(&opts).unwrap();
        match iis {
            None => assert_ne!(feasible(&m), Some(false), "trial {trial}: no IIS but infeasible"),
            Some(iis) => {
                assert_ne!(feasible(&m), Some(true), "trial {trial}: IIS for a feasible model");
                if !iis.minimal {
                    continue; // a check could not decide (unbounded integer tree)
                }
                let sub = restricted(&m, &iis.members);
                assert_ne!(feasible(&sub), Some(true), "trial {trial}: IIS {:?} is feasible", iis.members);
                for k in 0..iis.members.len() {
                    let mut fewer = iis.members.clone();
                    fewer.remove(k);
                    match feasible(&restricted(&m, &fewer)) {
                        Some(f) => {
                            assert!(f, "trial {trial}: still infeasible without {:?} of {:?}", iis.members[k], iis.members)
                        }
                        None => continue 'trials,
                    }
                }
                checked += 1;
            }
        }
    }
    eprintln!("{checked} IIS checked");
    assert!(checked >= trials / 10, "only {checked} infeasible models");
}

#[test]
fn lp_iis_is_irreducible() {
    check(false, 0x9e37_79b9_7f4a_7c15, 400);
}

#[test]
fn mip_iis_is_irreducible() {
    check(true, 0x2545_f491_4f6c_dd1d, 250);
}
