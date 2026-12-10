//! Differential tests against a brute-force oracle.
//!
//! Small random models are solved under several option sets, and each answer is compared
//! with one found by enumeration: every assignment of the integer columns, every
//! activation of the indicators and every support the SOS sets allow, with the linear
//! program that is left solved in exact rational arithmetic. The models are tiny, so the
//! enumeration is cheap; the option sets include the ones the benchmarks never run
//! (presolve, cuts and symmetry off, a solution pool, other branching rules). Each model
//! is also written as an LP and as an MPS file, read back, and solved again.
//!
//! The seeds are fixed, so a failure names a case that fails again on the next run.

#![cfg(feature = "exact")]

use feasible::io::mps::MpsFormat;
use feasible::{Basis, Branching, ExactOutcome, LinExpr, Method, Model, NodeSelection, Options, Outcome, Sense, Solution, Var};
use std::panic::{AssertUnwindSafe, catch_unwind};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, k: u64) -> u64 {
        self.next() % k
    }
    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo + 1) as u64) as i64
    }
    fn chance(&mut self, num: u64, den: u64) -> bool {
        self.below(den) < num
    }
}

type Terms = Vec<(usize, f64)>;
/// Terms, lower bound, upper bound.
type Row = (Terms, f64, f64);

#[derive(Clone, Debug)]
struct Spec {
    max: bool,
    // (lb, ub, obj, integer)
    cols: Vec<(f64, f64, f64, bool)>,
    rows: Vec<Row>,
    offset: f64,
    indicators: Vec<(usize, bool, Terms, f64, f64)>,
    sos: Vec<(bool, Vec<usize>)>, // (is_sos2, members in weight order)
}

impl Spec {
    fn model(&self) -> Model {
        let mut m = Model::new(if self.max { Sense::Maximize } else { Sense::Minimize });
        let vars: Vec<Var> =
            self.cols.iter().map(|&(l, u, c, int)| if int { m.add_int_var((l, u), c) } else { m.add_var((l, u), c) }).collect();
        for (terms, l, u) in &self.rows {
            let mut e = LinExpr::new();
            for &(j, a) in terms {
                e.add_term(vars[j], a);
            }
            m.add_constr(e, (*l, *u));
        }
        m.set_obj_offset(self.offset);
        for (b, av, terms, l, u) in &self.indicators {
            let mut e = LinExpr::new();
            for &(j, a) in terms {
                e.add_term(vars[j], a);
            }
            m.add_indicator(vars[*b], *av, e, (*l, *u));
        }
        for (s2, mem) in &self.sos {
            let mv: Vec<(Var, f64)> = mem.iter().enumerate().map(|(k, &j)| (vars[j], (k + 1) as f64)).collect();
            if *s2 { m.add_sos2(&mv) } else { m.add_sos1(&mv) }
        }
        m
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Res {
    Opt(f64),
    Inf,
    Unb,
    Other(String),
}

fn exact_lp(m: &Model) -> Res {
    match m.solve_exact(&Options::default().threads(1)) {
        Ok(ExactOutcome::Optimal(s)) => Res::Opt(s.objective_f64()),
        Ok(ExactOutcome::Infeasible(_)) => Res::Inf,
        Ok(ExactOutcome::Unbounded(_)) => Res::Unb,
        Ok(ExactOutcome::Stopped(l)) => Res::Other(format!("stopped {l:?}")),
        Err(e) => Res::Other(format!("err {e}")),
    }
}

fn better(max: bool, a: f64, b: f64) -> bool {
    if max { a > b } else { a < b }
}

/// Brute force: enumerate integer assignments, indicator activation and SOS support; exact LP for the rest.
fn oracle(s: &Spec) -> Res {
    let n = s.cols.len();
    let int_idx: Vec<usize> = (0..n).filter(|&j| s.cols[j].3).collect();
    let ranges: Vec<(i64, i64)> = int_idx.iter().map(|&j| (s.cols[j].0.ceil() as i64, s.cols[j].1.floor() as i64)).collect();
    if ranges.iter().any(|&(l, u)| l > u) {
        return Res::Inf;
    }
    // SOS supports: for each set, list of allowed-nonzero index sets
    let mut sos_choices: Vec<Vec<Vec<usize>>> = Vec::new();
    for (s2, mem) in &s.sos {
        let mut ch = Vec::new();
        if *s2 {
            if mem.len() == 1 {
                ch.push(vec![mem[0]]);
            }
            for k in 0..mem.len().saturating_sub(1) {
                ch.push(vec![mem[k], mem[k + 1]]);
            }
        } else {
            for &j in mem {
                ch.push(vec![j]);
            }
        }
        sos_choices.push(ch);
    }
    let mut best: Option<f64> = None;
    let mut unb = false;
    let mut cur: Vec<i64> = ranges.iter().map(|r| r.0).collect();
    let mut sos_cur = vec![0usize; sos_choices.len()];
    loop {
        // build LP
        let mut t = s.clone();
        t.indicators.clear();
        t.sos.clear();
        for (k, &j) in int_idx.iter().enumerate() {
            t.cols[j].0 = cur[k] as f64;
            t.cols[j].1 = cur[k] as f64;
            t.cols[j].3 = false;
        }
        for (b, av, terms, l, u) in &s.indicators {
            let z = t.cols[*b].0;
            if (z == 1.0) == *av {
                t.rows.push((terms.clone(), *l, *u));
            }
        }
        let mut ok = true;
        for (si, (_, mem)) in s.sos.iter().enumerate() {
            let allowed = &sos_choices[si][sos_cur[si]];
            for &j in mem {
                if !allowed.contains(&j) {
                    if t.cols[j].0 > 0.0 || t.cols[j].1 < 0.0 {
                        ok = false;
                    }
                    t.cols[j].0 = 0.0;
                    t.cols[j].1 = 0.0;
                }
            }
        }
        if ok {
            match exact_lp(&t.model()) {
                Res::Opt(z) => {
                    if best.is_none_or(|b| better(s.max, z, b)) {
                        best = Some(z);
                    }
                }
                Res::Unb => unb = true,
                Res::Inf => {}
                Res::Other(e) => return Res::Other(format!("oracle: {e}")),
            }
        }
        // advance sos then ints
        let mut k = 0;
        loop {
            if k < sos_cur.len() {
                sos_cur[k] += 1;
                if sos_cur[k] < sos_choices[k].len() {
                    break;
                }
                sos_cur[k] = 0;
                k += 1;
            } else {
                let ki = k - sos_cur.len();
                if ki >= cur.len() {
                    return if unb { Res::Unb } else { best.map_or(Res::Inf, Res::Opt) };
                }
                cur[ki] += 1;
                if cur[ki] <= ranges[ki].1 {
                    break;
                }
                cur[ki] = ranges[ki].0;
                k += 1;
            }
        }
    }
}

fn run(m: &Model, o: &Options) -> (Res, Option<Solution>) {
    match catch_unwind(AssertUnwindSafe(|| m.solve(o))) {
        Ok(Ok(Outcome::Optimal(s))) => (Res::Opt(s.objective()), Some(s)),
        Ok(Ok(Outcome::Infeasible)) => (Res::Inf, None),
        Ok(Ok(Outcome::Unbounded)) => (Res::Unb, None),
        Ok(Ok(Outcome::Stopped { limit, .. })) => (Res::Other(format!("stopped {limit:?}")), None),
        Ok(Err(e)) => (Res::Other(format!("err {e}")), None),
        Err(_) => (Res::Other("PANIC".into()), None),
    }
}

fn agree(a: &Res, b: &Res) -> bool {
    match (a, b) {
        (Res::Opt(x), Res::Opt(y)) => (x - y).abs() <= 1e-5 * (1.0 + x.abs().max(y.abs())),
        (x, y) => x == y,
    }
}

fn gen_spec(r: &mut Rng, mode: &str) -> Spec {
    let n = r.int(1, 6) as usize;
    let m = r.int(0, 5) as usize;
    let lp_only = mode == "lp";
    let mut cols = Vec::new();
    let mut int_card = 1u64;
    for _ in 0..n {
        let kind = r.below(10);
        let obj = if r.chance(1, 5) { 0.0 } else { r.int(-5, 5) as f64 };
        let col = if !lp_only && kind < 3 && int_card < 400 {
            int_card *= 2;
            (0.0, 1.0, obj, true)
        } else if !lp_only && kind < 5 && int_card < 400 {
            let l = r.int(-3, 2);
            let u = l + r.int(0, 4);
            int_card *= (u - l + 1) as u64;
            // sometimes fractional bounds on integers
            if r.chance(1, 4) { (l as f64 - 0.5, u as f64 + 0.5, obj, true) } else { (l as f64, u as f64, obj, true) }
        } else {
            match r.below(8) {
                0 => (f64::NEG_INFINITY, f64::INFINITY, obj, false),
                1 => (0.0, f64::INFINITY, obj, false),
                2 => (f64::NEG_INFINITY, r.int(-2, 4) as f64, obj, false),
                3 => {
                    let v = r.int(-2, 3) as f64;
                    (v, v, obj, false)
                }
                _ => {
                    let l = r.int(-4, 2) as f64 / 2.0;
                    (l, l + r.int(0, 8) as f64 / 2.0, obj, false)
                }
            }
        };
        cols.push(col);
    }
    // reference point to bias feasibility
    let x0: Vec<f64> = cols
        .iter()
        .map(|&(l, u, _, _)| {
            let lo = if l.is_finite() { l.ceil() } else { -2.0 };
            let hi = if u.is_finite() { u.floor() } else { lo.max(-2.0) + 3.0 };
            if hi < lo { lo } else { lo + r.below((hi - lo) as u64 + 1) as f64 }
        })
        .collect();
    let mut rows = Vec::new();
    let mk_terms = |r: &mut Rng| -> Vec<(usize, f64)> {
        let mut t = Vec::new();
        for j in 0..n {
            if r.chance(1, 2) {
                let a = r.int(-4, 4);
                if a != 0 {
                    t.push((j, a as f64));
                }
            }
        }
        t
    };
    let mk_bounds = |r: &mut Rng, act: f64| -> (f64, f64) {
        let slack = r.int(0, 3) as f64;
        let feasible = r.chance(5, 6);
        let shift = if feasible { 0.0 } else { r.int(1, 4) as f64 };
        match r.below(5) {
            0 => (f64::NEG_INFINITY, act + slack - shift),
            1 => (act - slack + shift, f64::INFINITY),
            2 => (act + shift, act + shift),
            3 => (act - slack + shift, act + r.int(0, 3) as f64 + shift),
            _ => (f64::NEG_INFINITY, act + slack + 0.5),
        }
    };
    for _ in 0..m {
        let t = mk_terms(r);
        let act: f64 = t.iter().map(|&(j, a)| a * x0[j]).sum();
        let (l, u) = mk_bounds(r, act);
        rows.push((t, l, u));
    }
    let mut indicators = Vec::new();
    let mut sos = Vec::new();
    if mode == "ext" {
        let bins: Vec<usize> = (0..n).filter(|&j| cols[j].3 && cols[j].0 == 0.0 && cols[j].1 == 1.0).collect();
        if !bins.is_empty() {
            for _ in 0..r.below(3) {
                let b = bins[r.below(bins.len() as u64) as usize];
                let t = mk_terms(r);
                let act: f64 = t.iter().map(|&(j, a)| a * x0[j]).sum();
                let (l, u) = mk_bounds(r, act);
                indicators.push((b, r.chance(1, 2), t, l, u));
            }
        }
        if n >= 2 {
            for _ in 0..r.below(3) {
                let k = r.int(1, n.min(4) as i64) as usize;
                let mut mem: Vec<usize> = (0..n).collect();
                for i in (1..n).rev() {
                    mem.swap(i, r.below(i as u64 + 1) as usize);
                }
                mem.truncate(k);
                sos.push((r.chance(1, 2), mem));
            }
        }
    }
    Spec { max: r.chance(1, 2), cols, rows, offset: if r.chance(1, 4) { r.int(-9, 9) as f64 } else { 0.0 }, indicators, sos }
}

/// Run `cases` models of `mode` (`lp`, `mip`, or `ext` for indicators and SOS sets) and
/// return a description of each answer that disagrees with the oracle.
fn disagreements(mode: &str, seed0: u64, cases: u64) -> Vec<String> {
    let mut fails = Vec::new();
    for case in 0..cases {
        let mut r = Rng(seed0.wrapping_mul(1_000_003).wrapping_add(case));
        let spec = gen_spec(&mut r, mode);
        let want = oracle(&spec);
        if let Res::Other(e) = &want {
            fails.push(format!("case {case}: the oracle failed: {e}\n  {spec:?}"));
            continue;
        }
        let model = spec.model();
        let base = Options::default().threads(1);
        let mut variants: Vec<(&str, Options)> = vec![("default", base.clone()), ("nopresolve", base.clone().presolve(false))];
        if mode == "lp" {
            variants.push(("primal", base.clone().method(Method::Primal)));
            variants.push(("barrier", base.clone().method(Method::Barrier)));
            variants.push(("pdlp", base.clone().method(Method::Pdlp)));
            variants.push(("primal-nopre", base.clone().method(Method::Primal).presolve(false)));
            variants.push(("barrier-nopre", base.clone().method(Method::Barrier).presolve(false)));
        } else {
            variants.push(("nocuts", base.clone().cuts(false)));
            variants.push(("nosym-nocuts-nopre", base.clone().cuts(false).symmetry(false).presolve(false)));
            variants.push(("pool3", base.clone().pool_limit(3)));
            variants.push(("threads3", base.clone().threads(3)));
            variants.push((
                "dfs-mostfrac",
                base.clone().node_selection(NodeSelection::DepthFirst).branching(Branching::MostFractional),
            ));
            variants
                .push(("bb-first", base.clone().node_selection(NodeSelection::BestBound).branching(Branching::FirstFractional)));
        }
        for (tag, o) in &variants {
            let (got, sol) = run(&model, o);
            let mut bad = !agree(&got, &want);
            // documented: MIP reports Unbounded when its relaxation is
            if bad && mode != "lp" && got == Res::Unb && want == Res::Inf {
                bad = false;
            }
            let mut why = String::new();
            if let Some(s) = &sol {
                let v = model.violations(s, false);
                if v.max_primal() > 1e-5 {
                    bad = true;
                    why = format!(" viol={v:?}");
                }
                if mode == "lp" {
                    if let Some(d) = v.dual
                        && d > 1e-5
                    {
                        bad = true;
                        why += &format!(" dualviol={d}");
                    }
                    if s.duals().is_none() || s.basis().is_none() {
                        bad = true;
                        why += " missing duals/basis";
                    }
                    if let Some(cb) = s.certified_bound() {
                        let z = s.objective();
                        let wrong = if spec.max { cb < z - 1e-6 * (1.0 + z.abs()) } else { cb > z + 1e-6 * (1.0 + z.abs()) };
                        if wrong {
                            bad = true;
                            why += &format!(" certified_bound {cb} vs {z}");
                        }
                    }
                    match catch_unwind(AssertUnwindSafe(|| model.sensitivity(s))) {
                        Ok(Ok(_)) => {}
                        Ok(Err(e)) => {
                            bad = true;
                            why += &format!(" sens err {e}");
                        }
                        Err(_) => {
                            bad = true;
                            why += " sens PANIC";
                        }
                    }
                }
                if *tag == "pool3" {
                    for (z, x) in s.pool() {
                        let zz = model.eval_objective(x);
                        if (zz - z).abs() > 1e-6 * (1.0 + z.abs()) {
                            bad = true;
                            why += " pool obj mismatch";
                        }
                    }
                }
            }
            if bad {
                fails.push(format!("case {case} [{tag}]: got {got:?} want {want:?}{why}\n  {spec:?}"));
            }
        }
        // the model written to a file and read back is the same model
        let lp = feasible::io::lp::to_string(&model);
        let mps = feasible::io::mps::to_string(&model, MpsFormat::Free);
        for (tag, back) in
            [("via-lp", feasible::io::lp::parse(&lp)), ("via-mps", feasible::io::mps::parse(&mps, MpsFormat::Free))]
        {
            let got = match back {
                Ok(back) => run(&back, &base).0,
                Err(e) => Res::Other(format!("unreadable: {e}")),
            };
            let unbounded_for_infeasible = mode != "lp" && got == Res::Unb && want == Res::Inf;
            if !agree(&got, &want) && !unbounded_for_infeasible {
                fails.push(format!("case {case} [{tag}]: got {got:?} want {want:?}\n  {spec:?}"));
            }
        }
    }
    fails
}

/// Repeated solves of one linear program, the way a caller sweeps objectives or bounds
/// over a fixed matrix: after each edit the persistent solver, a warm start from the
/// last basis, and that warm start with presolve must all give the oracle's answer.
fn repeated_solve_disagreements(seed0: u64, cases: u64, edits: usize) -> Vec<String> {
    let mut fails = Vec::new();
    for case in 0..cases {
        let mut r = Rng(seed0.wrapping_mul(1_000_003).wrapping_add(case));
        let mut spec = gen_spec(&mut r, "lp");
        let n = spec.cols.len();
        let base = Options::default().threads(1);
        let mut solver = spec.model().solver(&base).expect("a linear program");
        let mut basis: Option<Basis> = None;
        for step in 0..=edits {
            if step > 0 {
                let j = r.below(n as u64) as usize;
                let v = Var::from_index(j);
                if r.chance(1, 2) {
                    spec.cols[j].2 = r.int(-5, 5) as f64;
                    solver.set_obj(v, spec.cols[j].2);
                } else {
                    let l = r.int(-4, 2) as f64 / 2.0;
                    let (l, u) = match r.below(4) {
                        0 => (l, f64::INFINITY),
                        1 => (f64::NEG_INFINITY, l),
                        2 => (l, l),
                        _ => (l, l + r.int(0, 8) as f64 / 2.0),
                    };
                    (spec.cols[j].0, spec.cols[j].1) = (l, u);
                    solver.set_bounds(v, (l, u));
                }
            }
            let want = oracle(&spec);
            let model = spec.model();
            let handle = match catch_unwind(AssertUnwindSafe(|| solver.resolve())) {
                Ok(Ok(Outcome::Optimal(s))) => Res::Opt(s.objective()),
                Ok(Ok(Outcome::Infeasible)) => Res::Inf,
                Ok(Ok(Outcome::Unbounded)) => Res::Unb,
                Ok(Ok(Outcome::Stopped { limit, .. })) => Res::Other(format!("stopped {limit:?}")),
                Ok(Err(e)) => Res::Other(format!("err {e}")),
                Err(_) => Res::Other("PANIC".into()),
            };
            let (warm, warm_sol) = run(&model, &base.clone().warm_start(basis.clone()));
            let (warm_pre, _) = run(&model, &base.clone().warm_start(basis.clone()).presolve_warm_start(true));
            for (tag, got) in [("solver", &handle), ("warm", &warm), ("warm-presolve", &warm_pre)] {
                if !agree(got, &want) {
                    fails.push(format!("case {case} step {step} [{tag}]: got {got:?} want {want:?}\n  {spec:?}"));
                }
            }
            if let Some(s) = &warm_sol {
                let v = model.violations(s, false);
                if v.max_primal() > 1e-5 {
                    fails.push(format!("case {case} step {step} [warm]: viol={v:?}\n  {spec:?}"));
                }
                basis = s.basis().cloned();
            }
        }
    }
    fails
}

fn check(mode: &str, seed: u64, cases: u64) {
    let fails = disagreements(mode, seed, cases);
    assert!(fails.is_empty(), "{} of {cases} `{mode}` cases disagree with the oracle:\n{}", fails.len(), fails.join("\n"));
}

#[test]
fn linear_programs_match_the_oracle() {
    check("lp", 1, 1500);
}

#[test]
fn integer_programs_match_the_oracle() {
    check("mip", 1, 2500);
}

#[test]
fn indicators_and_sos_sets_match_the_oracle() {
    check("ext", 1, 2500);
}

#[test]
fn repeated_solves_of_an_edited_program_match_the_oracle() {
    let fails = repeated_solve_disagreements(1, 1500, 6);
    assert!(fails.is_empty(), "{} repeated solves disagree with the oracle:\n{}", fails.len(), fails.join("\n"));
}
