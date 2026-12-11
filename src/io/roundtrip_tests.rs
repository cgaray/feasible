//! Writing a model to an LP or MPS file and reading it back must give the same model.
//!
//! "The same" is checked by meaning, not by form: both models are evaluated at random
//! points: the objective, every row, and the bound and integrality violations must
//! give the same values, and the point must be feasible for both or for neither; integrality and the objective
//! sense must match too, and so must every name the format can write (the first time
//! it occurs: a writer renames the others). A writer may choose another form for a
//! constraint (a cone as a quadratic row, say) as long as it means the same.

use crate::io::{MpsFormat, lp, mps};
use crate::solution::{Solution, Stats, Violations};
use crate::{LinExpr, Model, Sense, Var};

/// Random numbers; `exact` keeps to numbers fixed MPS writes without rounding
/// (its fields are 12 characters wide, so 1/3 cannot be written exactly).
struct Rng(u64, bool);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn coin(&mut self) -> bool {
        self.next() & 1 == 1
    }
    /// A small number that is not always a round one.
    fn num(&mut self) -> f64 {
        let k = self.below(21) as f64 - 10.0;
        match self.below(if self.1 { 3 } else { 4 }) {
            0 => k,
            1 => k / 4.0,
            2 => k * 1000.0 + 0.125,
            _ => k / 3.0,
        }
    }
}

/// Names a careless writer gets wrong: words the LP format reserves, names that look
/// like numbers, and characters with a meaning in one of the formats.
const NAMES: &[&str] = &[
    "sos",
    "indicator",
    "st",
    "end",
    "free",
    "bin",
    "inf",
    "infinity",
    "e1",
    "x.1",
    "obj",
    "R0",
    "C0",
    "bounds",
    "general",
    "minimize",
    "a_b",
    "y[2]",
    "z'",
    "q#1",
];

fn random_model(rng: &mut Rng, short_names: bool) -> Model {
    let mut m = Model::new(if rng.coin() { Sense::Minimize } else { Sense::Maximize });
    let n = 2 + rng.below(6);
    let mut vars = Vec::new();
    let mut used = std::collections::HashSet::new();
    for j in 0..n {
        let a = rng.num();
        let b = a + rng.below(5) as f64;
        let bounds = match rng.below(8) {
            0 => (f64::NEG_INFINITY, f64::INFINITY),
            1 => (f64::NEG_INFINITY, b), // MPS MI with an upper bound
            2 => (f64::NEG_INFINITY, -1.0 - rng.below(3) as f64),
            3 => (a, f64::INFINITY),
            4 => (a, a),
            5 => (0.0, f64::INFINITY),
            _ => (a, b),
        };
        let v = match rng.below(4) {
            0 => m.add_bin_var(rng.num()),
            1 => m.add_int_var((bounds.0.floor(), bounds.1.ceil()), rng.num()),
            _ => m.add_var(bounds, rng.num()),
        };
        if rng.below(3) > 0 {
            let name = if short_names {
                format!("v{j}")
            } else {
                let base = NAMES[rng.below(NAMES.len())];
                if used.insert(base) { base.to_string() } else { format!("{base}_{j}") }
            };
            m.set_var_name(v, name);
        }
        vars.push(v);
    }
    let pick = |rng: &mut Rng, vars: &[Var]| vars[rng.below(vars.len())];
    for i in 0..1 + rng.below(4) {
        let mut e = LinExpr::new();
        for _ in 0..rng.below(4) {
            // possibly empty, possibly with a repeated variable
            e.add_term(pick(rng, &vars), rng.num());
        }
        let r = rng.num();
        let c = match rng.below(4) {
            0 => m.add_constr(e, ..=r),
            1 => m.add_constr(e, r..),
            2 => m.add_constr(e, r),
            _ => m.add_constr(e, r..=r + 1.0 + rng.below(4) as f64),
        };
        if rng.coin() {
            m.set_constr_name(c, if short_names { format!("r{i}") } else { format!("{}_r{i}", NAMES[rng.below(NAMES.len())]) });
        }
    }
    if rng.coin() {
        m.set_obj_offset(rng.num());
    }
    if rng.coin() {
        // a convex objective: positive diagonal, in the direction of the sense
        let s = if m.sense() == Sense::Minimize { 1.0 } else { -1.0 };
        for _ in 0..1 + rng.below(2) {
            let v = pick(rng, &vars);
            m.add_quad_term(v, v, s * (1 + rng.below(3)) as f64);
        }
    }
    if rng.coin() {
        let (u, v) = (pick(rng, &vars), pick(rng, &vars));
        let mut lin = LinExpr::new();
        lin.add_term(pick(rng, &vars), rng.num());
        m.add_quad_constr(&[(u, u, 1.0), (v, v, 2.0)], lin, 5.0 + rng.below(10) as f64);
    }
    if rng.coin() && n >= 3 {
        let t = vars[n - 1];
        m.add_soc_constr(&[(vars[0], 1.0), (vars[1], 0.5 + rng.below(3) as f64)], t);
    }
    let bins: Vec<Var> = vars.iter().copied().filter(|&v| m.is_integer(v) && m.bounds(v) == (0.0, 1.0)).collect();
    if let Some(&z) = bins.first() {
        let mut e = LinExpr::new();
        e.add_term(pick(rng, &vars), 1.0);
        e.add_term(pick(rng, &vars), -2.0);
        let r = rng.num();
        match rng.below(3) {
            0 => m.add_indicator(z, rng.coin(), e, ..=r),
            1 => m.add_indicator(z, rng.coin(), e, r..),
            _ => m.add_indicator(z, rng.coin(), e, r),
        }
    }
    if rng.coin() && n >= 3 {
        let mut members: Vec<(Var, f64)> = Vec::new();
        for (k, &v) in vars.iter().take(3).enumerate() {
            members.push((v, (k + 1) as f64));
        }
        if rng.coin() { m.add_sos1(&members) } else { m.add_sos2(&members) }
    }
    m
}

/// Everything a model says about the point `x`.
fn evaluate(m: &Model, x: &[f64]) -> (f64, Vec<f64>, [f64; 3]) {
    let sol = Solution {
        objective: 0.0,
        x: x.to_vec(),
        activities: Vec::new(),
        duals: None,
        reduced_costs: None,
        basis: None,
        stats: Stats::default(),
        certified: None,
        pool: Vec::new(),
    };
    let v: Violations = Violations::of(&m.prob, &sol, false);
    (m.eval_objective(x), m.eval_activities(x), [v.bound, v.constr, v.integrality.unwrap_or(0.0)])
}

fn close(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
}

/// The names of `names` a writer must keep: those it can write, and not seen before.
fn kept_names(names: impl Iterator<Item = Option<String>>, writable: &dyn Fn(&str) -> bool) -> Vec<Option<String>> {
    let mut seen = std::collections::HashSet::new();
    names.map(|n| n.filter(|n| writable(n) && seen.insert(n.clone()))).collect()
}

fn same_model(a: &Model, b: &Model, writable: &dyn Fn(&str) -> bool, rng: &mut Rng) -> Result<(), String> {
    if a.num_vars() != b.num_vars() || a.num_constrs() != b.num_constrs() {
        return Err(format!("{}x{} became {}x{}", a.num_constrs(), a.num_vars(), b.num_constrs(), b.num_vars()));
    }
    if a.sense() != b.sense() {
        return Err("the sense changed".into());
    }
    let var_names = kept_names(a.vars().map(|v| a.var_name(v).map(str::to_string)), writable);
    let constr_names = kept_names(a.constrs().map(|c| a.constr_name(c).map(str::to_string)), writable);
    for v in a.vars() {
        let w = Var::from_index(v.index());
        if let Some(n) = &var_names[v.index()]
            && b.var_name(w) != Some(n.as_str())
        {
            return Err(format!("variable {} is named {:?}, was {n:?}", v.index(), b.var_name(w)));
        }
        if a.is_integer(v) != b.is_integer(w) || a.bounds(v) != b.bounds(w) {
            return Err(format!(
                "variable {:?}: integer {} bounds {:?} became integer {} bounds {:?}",
                a.var_name(v),
                a.is_integer(v),
                a.bounds(v),
                b.is_integer(w),
                b.bounds(w)
            ));
        }
    }
    for c in a.constrs() {
        if let Some(n) = &constr_names[c.index()]
            && b.constr_name(c) != Some(n.as_str())
        {
            return Err(format!("row {} is named {:?}, was {n:?}", c.index(), b.constr_name(c)));
        }
        let (al, au) = a.constr_bounds(c);
        let (bl, bu) = b.constr_bounds(c);
        if !close(al, bl) || !close(au, bu) {
            return Err(format!("row {:?}: bounds [{al}, {au}] became [{bl}, {bu}]", a.constr_name(c)));
        }
    }
    for _ in 0..20 {
        let x: Vec<f64> = a
            .vars()
            .map(|v| {
                let (l, u) = a.bounds(v);
                let r = rng.num();
                // inside the bounds, outside them, or on one
                match rng.below(3) {
                    0 if l.is_finite() => l,
                    1 if u.is_finite() => u + 0.5,
                    _ => r,
                }
            })
            .collect();
        let (oa, ra, va) = evaluate(a, &x);
        let (ob, rb, vb) = evaluate(b, &x);
        if !close(oa, ob) {
            return Err(format!("objective at {x:?}: {oa} became {ob}"));
        }
        for (i, (p, q)) in ra.iter().zip(&rb).enumerate() {
            if !close(*p, *q) {
                return Err(format!("row {i} at {x:?}: {p} became {q}"));
            }
        }
        for (k, what) in ["bound", "integrality"].iter().enumerate().map(|(k, w)| (2 * k, w)) {
            if !close(va[k], vb[k]) {
                return Err(format!("{what} violation at {x:?}: {} became {}", va[k], vb[k]));
            }
        }
        // a constraint written in another form (a cone as a quadratic row) is
        // violated in other units, and may mean the same only within the bounds,
        // so only whether the point is feasible must agree
        if (va[0] <= 1e-9 && va[1] <= 1e-9) != (vb[0] <= 1e-9 && vb[1] <= 1e-9) {
            return Err(format!("constraints at {x:?}: violation {} became {}", va[1], vb[1]));
        }
    }
    Ok(())
}

/// The LP writer gives each ranged row `l <= a x <= u` a slack column: `a x - s = 0`
/// with `l <= s <= u`, after the model's own columns. Fold those slacks back into
/// their rows, so the model read back can be compared with the one written.
fn fold_range_slacks(b: &mut Model, n: usize) -> Result<(), String> {
    for k in n..b.prob.cols.len() {
        let name = b.var_name(Var::from_index(k)).unwrap_or_default().to_string();
        let col = &b.prob.cols[k];
        let &[(i, a)] = col.coefs.as_slice() else {
            return Err(format!("extra column {name:?} is in {} rows", col.coefs.len()));
        };
        let row = &b.prob.rows[i];
        if !name.starts_with("~r_") || a != -1.0 || row.lb != 0.0 || row.ub != 0.0 || col.obj != 0.0 || col.integer {
            return Err(format!("extra column {name:?} is not the slack of a ranged row"));
        }
        let (lb, ub) = (col.lb, col.ub);
        b.prob.rows[i].lb = lb;
        b.prob.rows[i].ub = ub;
    }
    b.prob.cols.truncate(n);
    b.names.var_names.retain(|&j, _| j < n);
    Ok(())
}

/// Whether `x` is feasible for `m`.
fn feasible(m: &Model, x: &[f64]) -> bool {
    let (_, _, v) = evaluate(m, x);
    v.iter().all(|&v| v <= 1e-9)
}

/// The model read back must have the feasible points of the model written, also
/// where the writer stated a constraint another way.
fn same_feasible_points(a: &Model, b: &Model, rng: &mut Rng) -> Result<(), String> {
    for _ in 0..20 {
        let x: Vec<f64> =
            a.vars().map(|v| if rng.coin() { a.bounds(v).0.max(-5.0).min(a.bounds(v).1) } else { rng.num() }).collect();
        if feasible(a, &x) != feasible(b, &x) {
            return Err(format!("feasibility at {x:?} changed"));
        }
    }
    Ok(())
}

fn check_round_trips(seed: u64, cases: usize) {
    let mut failures = Vec::new();
    for case in 0..cases {
        let mut rng = Rng(seed.wrapping_add(case as u64), false);
        for (fmt, short) in [("lp", false), ("free mps", false), ("fixed mps", true)] {
            rng.1 = short;
            let m = random_model(&mut rng, short);
            let (text, back) = match fmt {
                "lp" => {
                    let t = lp::to_string(&m);
                    let b = lp::parse(&t)
                        .map_err(|e| e.to_string())
                        .and_then(|mut b| fold_range_slacks(&mut b, m.num_vars()).map(|()| b));
                    (t, b)
                }
                "free mps" => {
                    let t = mps::to_string(&m, MpsFormat::Free);
                    let b = mps::parse(&t, MpsFormat::Free).map_err(|e| e.to_string());
                    (t, b)
                }
                _ => {
                    let t = mps::to_string(&m, MpsFormat::Fixed);
                    let b = mps::parse(&t, MpsFormat::Fixed).map_err(|e| e.to_string());
                    (t, b)
                }
            };
            let writable = |n: &str| match fmt {
                "lp" => lp::valid_name(n),
                "free mps" => mps::writable_name(n, false),
                _ => mps::writable_name(n, true),
            };
            // the writers state the sign a cone puts on its right-hand side as a bound
            let written = match m.prob.with_cone_signs_as_bounds() {
                Some(p) => Model::from_parts(p, m.names.clone()),
                None => m.clone(),
            };
            let result = back.map_err(|e| format!("does not read back: {e}")).and_then(|b| {
                same_model(&written, &b, &writable, &mut rng).and_then(|()| same_feasible_points(&m, &b, &mut rng))
            });
            if let Err(e) = result {
                failures.push(format!("case {case}, {fmt}: {e}\n{text}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} round trips changed the model; the first:\n{}",
        failures.len(),
        3 * cases,
        failures[0]
    );
}

#[test]
fn files_round_trip_every_feature() {
    let cases = std::env::var("FEASIBLE_PBT_CASES").ok().and_then(|s| s.parse().ok()).unwrap_or(300);
    check_round_trips(0x000F_11E5, cases);
}

/// A cone whose right-hand side cannot be non-negative makes the model infeasible,
/// and the file must say so too: the written form of the cone alone, the quadratic
/// row `x^2 - t^2 <= 0`, holds at `x = 0, t = -1`.
#[test]
fn an_infeasible_cone_stays_infeasible_in_a_file() {
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(-1.0..=1.0, 1.0);
    let t = m.add_var(-3.0..=-1.0, 0.0);
    m.add_soc_constr(&[(x, 1.0)], t);
    assert!(matches!(m.solve(&crate::Options::default()), Ok(crate::Outcome::Infeasible)));
    let from_lp = lp::parse(&lp::to_string(&m)).unwrap();
    let from_mps = mps::parse(&mps::to_string(&m, MpsFormat::Free), MpsFormat::Free).unwrap();
    for back in [from_lp, from_mps] {
        for p in [[0.0, -1.0], [0.0, -3.0], [1.0, -1.0], [-1.0, -2.0]] {
            assert!(!feasible(&back, &p), "{p:?} is feasible in\n{}", lp::to_string(&back));
        }
        // the solver does not take `t >= 0` from a row as the sign of a cone, so it
        // may refuse the model; it must not solve it
        assert!(!matches!(back.solve(&crate::Options::default()), Ok(crate::Outcome::Optimal(_))));
    }
}
