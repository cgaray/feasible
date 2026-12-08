//! Tests of the exact rational LP solver. Every result is checked here in
//! plain `BigRational` arithmetic, independently of the solver's own
//! verification code: primal feasibility, dual feasibility, complementary
//! slackness and strong duality for optima; the defining inequalities for
//! Farkas and unboundedness certificates.

#![allow(clippy::needless_range_loop)] // index loops over several arrays at once
#![cfg(feature = "exact")]

use feasible::{BigInt, BigRational, ExactOutcome, ExactSolution, Model, Options, Outcome, Sense};
use num_traits::{FromPrimitive, One, Signed, Zero};

thread_local! {
    /// How the checks below read the model's numbers: as the binary rationals the `f64`s
    /// are (the default), or as the decimals they print as.
    static DECIMAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn q(v: f64) -> BigRational {
    if DECIMAL.get() { decimal(v) } else { BigRational::from_f64(v).expect("finite") }
}

/// The decimal `v` prints as, which is the shortest that rounds to it. Written here from
/// the plain `Display` text, independently of the solver's own reading.
fn decimal(v: f64) -> BigRational {
    let text = format!("{v}");
    assert!(!text.contains(['e', 'E', 'n', 'i']), "a plain decimal: {text}");
    let (int, frac) = text.split_once('.').unwrap_or((&text, ""));
    let digits: BigInt = format!("{int}{frac}").parse().expect("digits");
    BigRational::new(digits, num_traits::pow(BigInt::from(10), frac.len()))
}

fn frac(n: i64, d: i64) -> BigRational {
    BigRational::new(BigInt::from(n), BigInt::from(d))
}

fn opts() -> Options {
    Options::default().threads(1)
}

/// Columns of the model as exact rationals.
fn columns(m: &Model) -> Vec<Vec<(usize, BigRational)>> {
    m.vars().map(|v| m.column(v).map(|(c, a)| (c.index(), q(a))).collect()).collect()
}

fn activities(m: &Model, x: &[BigRational]) -> Vec<BigRational> {
    let mut act = vec![BigRational::zero(); m.num_constrs()];
    for (j, col) in columns(m).iter().enumerate() {
        for (i, a) in col {
            act[*i] += a * &x[j];
        }
    }
    act
}

fn within(v: &BigRational, (l, u): (f64, f64)) -> bool {
    (l == f64::NEG_INFINITY || q(l) <= *v) && (u == f64::INFINITY || *v <= q(u))
}

/// Full independent optimality check of an exact solution.
fn check_optimal(m: &Model, sol: &ExactSolution) {
    let x = &sol.values();
    let y = &sol.duals();
    let sgn = if m.sense() == Sense::Minimize { BigRational::one() } else { -BigRational::one() };
    // primal feasibility
    for v in m.vars() {
        assert!(within(&x[v.index()], m.bounds(v)), "bound violated for {v:?}");
    }
    let act = activities(m, x);
    for c in m.constrs() {
        assert_eq!(act[c.index()], sol.activity(c), "activity mismatch");
        assert!(within(&act[c.index()], m.constr_bounds(c)), "row {c:?} violated");
    }
    // objective
    let mut obj = q(m.obj_offset());
    for v in m.vars() {
        obj += q(m.obj(v)) * &x[v.index()];
    }
    assert_eq!(obj, *sol.objective(), "objective mismatch");
    // reduced costs, dual feasibility (min-sense signs), complementary
    // slackness, and the dual objective
    let cols = columns(m);
    let mut dual_obj = q(m.obj_offset());
    let pick = |s: &BigRational, (l, u): (f64, f64), val: &BigRational| -> BigRational {
        // a non-zero (min-sense) multiplier must sit at the matching bound
        if s.is_positive() {
            assert!(l.is_finite() && q(l) == *val, "complementary slackness (lower)");
            q(l)
        } else if s.is_negative() {
            assert!(u.is_finite() && q(u) == *val, "complementary slackness (upper)");
            q(u)
        } else {
            BigRational::zero()
        }
    };
    for v in m.vars() {
        let j = v.index();
        let mut d = q(m.obj(v));
        for (i, a) in &cols[j] {
            d -= a * &y[*i];
        }
        assert_eq!(d, sol.reduced_cost(v), "reduced cost mismatch");
        let b = pick(&(&sgn * &d), m.bounds(v), &x[j]);
        dual_obj += &d * b;
    }
    for c in m.constrs() {
        let i = c.index();
        let b = pick(&(&sgn * &y[i]), m.constr_bounds(c), &act[i]);
        dual_obj += &y[i] * b;
    }
    assert_eq!(dual_obj, obj, "strong duality");
}

/// Independent check of a Farkas certificate.
fn check_farkas(m: &Model, y: &[BigRational]) {
    let mut lhs = BigRational::zero();
    for c in m.constrs() {
        let yi = &y[c.index()];
        let (l, u) = m.constr_bounds(c);
        if yi.is_positive() {
            assert!(l.is_finite());
            lhs += yi * q(l);
        } else if yi.is_negative() {
            assert!(u.is_finite());
            lhs += yi * q(u);
        }
    }
    for (j, col) in columns(m).iter().enumerate() {
        let mut g = BigRational::zero();
        for (i, a) in col {
            g += a * &y[*i];
        }
        // subtract max over the box of g x
        let (l, u) = m.bounds(feasible::Var::from_index(j));
        if g.is_positive() {
            assert!(u.is_finite());
            lhs -= &g * q(u);
        } else if g.is_negative() {
            assert!(l.is_finite());
            lhs -= &g * q(l);
        }
    }
    assert!(lhs.is_positive(), "Farkas certificate does not prove infeasibility");
}

fn check_unbounded(m: &Model, point: &[BigRational], ray: &[BigRational]) {
    for v in m.vars() {
        assert!(within(&point[v.index()], m.bounds(v)));
        let (l, u) = m.bounds(v);
        let w = &ray[v.index()];
        assert!(!(l.is_finite() && w.is_negative()) && !(u.is_finite() && w.is_positive()));
    }
    let act = activities(m, point);
    let ract = activities(m, ray);
    for c in m.constrs() {
        assert!(within(&act[c.index()], m.constr_bounds(c)));
        let (l, u) = m.constr_bounds(c);
        let w = &ract[c.index()];
        assert!(!(l.is_finite() && w.is_negative()) && !(u.is_finite() && w.is_positive()));
    }
    let mut slope = BigRational::zero();
    for v in m.vars() {
        slope += q(m.obj(v)) * &ray[v.index()];
    }
    match m.sense() {
        Sense::Minimize => assert!(slope.is_negative()),
        Sense::Maximize => assert!(slope.is_positive()),
    }
}

/// Solve exactly, check whatever comes back, and return it.
fn solve_checked(m: &Model) -> ExactOutcome {
    solve_checked_with(m, &opts())
}

fn solve_checked_with(m: &Model, o: &Options) -> ExactOutcome {
    let out = m.solve_exact(&o.clone().verbose(std::env::var_os("EXACT_VERBOSE").is_some())).expect("exact solve failed");
    match &out {
        ExactOutcome::Optimal(sol) => check_optimal(m, sol),
        ExactOutcome::Infeasible(c) => check_farkas(m, c.farkas()),
        ExactOutcome::Unbounded(c) => check_unbounded(m, c.point(), c.ray()),
        ExactOutcome::Stopped(l) => panic!("stopped: {l:?}"),
    }
    out
}

fn optimum(m: &Model) -> ExactSolution {
    match solve_checked(m) {
        ExactOutcome::Optimal(s) => s,
        other => panic!("expected optimal, got {other:?}"),
    }
}

#[test]
fn textbook_lp() {
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0.., 10.0);
    let y = m.add_var(0.0.., 6.0);
    let z = m.add_var(0.0.., 4.0);
    let p = m.add_constr(x + y + z, ..=100.0);
    m.add_constr(10.0 * x + 4.0 * y + 5.0 * z, ..=600.0);
    m.add_constr(2.0 * x + 2.0 * y + 6.0 * z, ..=300.0);
    let sol = optimum(&m);
    assert_eq!(*sol.objective(), frac(2200, 3));
    assert_eq!(sol.value(x), frac(100, 3));
    assert_eq!(sol.value(y), frac(200, 3));
    assert_eq!(sol.value(z), BigRational::zero());
    assert_eq!(sol.dual(p), frac(10, 3));
    assert!((sol.objective_f64() - 2200.0 / 3.0).abs() < 1e-12);
}

#[test]
fn integral_vertex() {
    // max 3x + 2y: x + y <= 4, x + 3y <= 6, x <= 3  ->  (3, 1), 11
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0..=3.0, 3.0);
    let y = m.add_var(0.0.., 2.0);
    m.add_constr(x + y, ..=4.0);
    m.add_constr(x + 3.0 * y, ..=6.0);
    let sol = optimum(&m);
    assert_eq!(*sol.objective(), frac(11, 1));
    assert_eq!(sol.value(x), frac(3, 1));
    assert_eq!(sol.value(y), frac(1, 1));
}

#[test]
fn float_data_is_taken_exactly() {
    // min x s.t. (1/3) x >= 1: the coefficient is the f64 nearest 1/3,
    // 6004799503160661 / 2^54, so x = 2^54 / 6004799503160661 exactly
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0.., 1.0);
    m.add_constr((1.0 / 3.0) * x, 1.0..);
    let sol = optimum(&m);
    let expect = BigRational::new(BigInt::from(1u64 << 54), BigInt::from(6004799503160661u64));
    assert_eq!(sol.value(x), expect);
    assert_ne!(sol.value(x), frac(3, 1));
    assert_eq!(q(1.0 / 3.0), BigRational::new(BigInt::from(6004799503160661u64), BigInt::from(1u64 << 54)));
}

#[test]
fn rational_data_three_ways() {
    // x + y + z = 1, x = 0.1 + y, y = 0.2 + z (decimal data as f64)
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(.., 1.0);
    let y = m.add_var(.., 1.0);
    let z = m.add_var(.., 0.0);
    m.add_constr(x + y + z, 1.0);
    m.add_constr(x - y, 0.1);
    m.add_constr(y - z, 0.2);
    let sol = optimum(&m);
    // solve by hand in exact arithmetic on the f64 values
    let (a, b) = (q(0.1), q(0.2));
    let zz = (BigRational::one() - &a - &b * BigRational::from_integer(2.into())) / BigRational::from_integer(3.into());
    let yy = &zz + &b;
    let xx = &yy + &a;
    assert_eq!(sol.value(x), xx);
    assert_eq!(sol.value(y), yy);
    assert_eq!(sol.value(z), zz);
}

#[test]
fn degenerate_vertex() {
    // many constraints active at the optimum (0,0,...) plus a redundant one;
    // optimum of min -x - y with x + y <= 1, x - y <= 0... at (1/2, 1/2)
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0.., -1.0);
    let y = m.add_var(0.0.., -1.0);
    m.add_constr(x + y, ..=1.0);
    m.add_constr(x - y, ..=0.0);
    m.add_constr(-x + y, ..=0.0);
    m.add_constr(2.0 * x + 2.0 * y, ..=2.0);
    m.add_constr(3.0 * x + y, ..=2.0);
    let sol = optimum(&m);
    assert_eq!(*sol.objective(), frac(-1, 1));
    assert_eq!(sol.value(x), frac(1, 2));
    assert_eq!(sol.value(y), frac(1, 2));

    // Beale-style degenerate LP (cycles with naive pivoting)
    let mut m = Model::new(Sense::Minimize);
    let x4 = m.add_var(0.0.., -0.75);
    let x5 = m.add_var(0.0.., 20.0);
    let x6 = m.add_var(0.0.., -0.5);
    let x7 = m.add_var(0.0.., 6.0);
    m.add_constr(0.25 * x4 - 8.0 * x5 - x6 + 9.0 * x7, ..=0.0);
    m.add_constr(0.5 * x4 - 12.0 * x5 - 0.5 * x6 + 3.0 * x7, ..=0.0);
    m.add_constr(LinExprHelper::one(x6), ..=1.0);
    let sol = optimum(&m);
    assert_eq!(*sol.objective(), frac(-5, 4));
}

struct LinExprHelper;
impl LinExprHelper {
    fn one(v: feasible::Var) -> feasible::LinExpr {
        v.into()
    }
}

#[test]
fn badly_scaled() {
    // coefficients across 16 orders of magnitude
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0.., 1e8);
    let y = m.add_var(0.0.., 1e-8);
    let z = m.add_var(0.0..=1e6, 1.0);
    m.add_constr(1e-6 * x + 1e6 * y, ..=1.0);
    m.add_constr(1e4 * x + 1e-4 * y + z, ..=3e5);
    m.add_constr(x - 1e7 * y, ..=1e-3);
    let sol = optimum(&m);
    let f = m.solve(&opts()).unwrap().into_optimal().unwrap();
    assert!((sol.objective_f64() - f.objective()).abs() <= 1e-6 * f.objective().abs().max(1.0));
}

#[test]
fn ranged_rows_free_and_fixed_vars() {
    let mut m = Model::new(Sense::Minimize);
    let a = m.add_var(.., 1.0);
    let b = m.add_var(-2.0..=5.0, -1.0);
    let c = m.add_var(0.75, 2.0); // fixed
    let d = m.add_var(..=4.0, -0.5);
    m.add_constr(a + b + c + d, 1.0..=3.0);
    m.add_constr(a - b, -1.5..=10.0);
    m.add_constr(2.0 * a + d, 0.0..);
    let sol = optimum(&m);
    assert_eq!(sol.value(c), q(0.75));
}

#[test]
fn infeasible_lp() {
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0.., 1.0);
    let y = m.add_var(0.0.., 1.0);
    m.add_constr(x + y, 3.0..);
    m.add_constr(x + 2.0 * y, ..=2.0);
    match solve_checked(&m) {
        ExactOutcome::Infeasible(_) => {}
        other => panic!("expected infeasible, got {other:?}"),
    }
    // infeasible only by 2^-40: floating point may well call it feasible
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0..=1.0, 1.0);
    let y = m.add_var(0.0..=1.0, 1.0);
    m.add_constr(x + y, (2.0 + 2f64.powi(-40))..);
    match solve_checked(&m) {
        ExactOutcome::Infeasible(_) => {}
        other => panic!("expected infeasible, got {other:?}"),
    }
}

#[test]
fn barely_feasible_lp() {
    // feasible only at a single point (x = y = 1) after a 2^-45 shift
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0..=1.0, 1.0);
    let y = m.add_var(0.0..=1.0 + 2f64.powi(-45), 1.0);
    m.add_constr(x + y, (2.0 + 2f64.powi(-45))..);
    let sol = optimum(&m);
    assert_eq!(sol.value(x), frac(1, 1));
    assert_eq!(sol.value(y), q(1.0 + 2f64.powi(-45)));
}

#[test]
fn unbounded_lp() {
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0.., 1.0);
    let y = m.add_var(0.0.., 1.0);
    m.add_constr(x - y, ..=1.0);
    m.add_constr(-x + 2.0 * y, ..=4.0);
    m.add_constr(x - 3.0 * y, 0.5..);
    // unbounded? x - 3y >= 0.5 with x - y <= 1 bounds x; check the result
    match solve_checked(&m) {
        ExactOutcome::Optimal(_) | ExactOutcome::Unbounded(_) | ExactOutcome::Infeasible(_) => {}
        ExactOutcome::Stopped(_) => unreachable!(),
    }
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0.., 1.0);
    let y = m.add_var(0.0.., 1.0);
    m.add_constr(x - y, ..=1.0);
    m.add_constr(x + y, 2.0..);
    match solve_checked(&m) {
        ExactOutcome::Unbounded(_) => {}
        other => panic!("expected unbounded, got {other:?}"),
    }
    // free variable with a tiny improving cost
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(.., 2f64.powi(-50));
    let y = m.add_var(0.0..=1.0, 1.0);
    m.add_constr(x - y, ..=0.0);
    match solve_checked(&m) {
        ExactOutcome::Unbounded(c) => assert!(c.ray()[x.index()].is_negative()),
        other => panic!("expected unbounded, got {other:?}"),
    }
}

#[test]
fn exact_mip_and_lp_relaxation() {
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_int_var(0.0..=10.0, 1.0);
    m.add_constr(2.0 * x, ..=7.0);
    let mip_sol = m.solve_exact(&opts()).unwrap().into_optimal().unwrap();
    assert_eq!(mip_sol.value(x), frac(3, 1));
    assert_eq!(*mip_sol.objective(), frac(3, 1));

    let o = opts().relax_integrality(true);
    let sol = m.solve_exact(&o).unwrap().into_optimal().unwrap();
    assert_eq!(sol.value(x), frac(7, 2));

    // Mixed-integer exact solve with continuous slack + sub-ULP fractionality:
    // min -x - 0.5*y  s.t.  3*x + 2*y <= 10, x integer, y >= 0 => x=0..3:
    //   x=0 => y=5 => -2.5;  x=1 => y=3.5 => -2.75;  x=2 => y=2 => -3.0;  x=3 => y=0.5 => -3.25!
    let mut m2 = Model::new(Sense::Minimize);
    let ix = m2.add_int_var(0.0..=10.0, -1.0);
    let cy = m2.add_var(0.0.., -0.5);
    m2.add_constr(3.0 * ix + 2.0 * cy, ..=10.0);
    let s2 = m2.solve_exact(&opts()).unwrap().into_optimal().unwrap();
    assert_eq!(s2.value(ix), frac(3, 1));
    assert_eq!(s2.value(cy), frac(1, 2));
    assert_eq!(*s2.objective(), frac(-13, 4));

    // Integer-infeasible MIP whose LP relaxation is feasible (`2*x = 1`, x integer).
    let mut inf_m = Model::new(Sense::Minimize);
    let z = inf_m.add_int_var(0.0..=5.0, 1.0);
    inf_m.add_constr(2.0 * z, 1.0);
    assert!(matches!(inf_m.solve_exact(&opts()).unwrap(), ExactOutcome::Infeasible(_)));
}

#[test]
fn near_tie_is_resolved_exactly() {
    // two vertices whose objectives differ by 2^-42: below any floating
    // point dual tolerance, but the exact optimum is unique
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0.., -1.0);
    let y = m.add_var(0.0.., -(1.0 + 2f64.powi(-42)));
    m.add_constr(x + y, ..=1.0);
    let sol = optimum(&m);
    assert_eq!(sol.value(y), frac(1, 1));
    assert_eq!(sol.value(x), frac(0, 1));
}

#[test]
fn ill_conditioned_float_is_wrong_exact_is_right() {
    for n in 7..=12 {
        let (float_optimal, err) = hilbert(n);
        if n == 11 {
            // the floating-point solver either fails or returns values off
            // by far more than its tolerances (2.8e-3 at the time of writing)
            assert!(!float_optimal || err > 1e-6, "floating point unexpectedly accurate: {err:e}");
        }
    }
}

/// Hilbert system H x = H 1 (cond ~ 5e14 for n = 11) as equality rows over
/// free variables, minimize sum x: the vertex is unique and floating point
/// loses most digits of it. Returns whether floating point claimed an
/// optimum and its largest error against the exact solution.
fn hilbert(n: usize) -> (bool, f64) {
    let mut m = Model::new(Sense::Minimize);
    let xs: Vec<_> = (0..n).map(|_| m.add_var(.., 1.0)).collect();
    for i in 0..n {
        let mut e = feasible::LinExpr::new();
        let mut rhs = 0.0;
        for (j, &v) in xs.iter().enumerate() {
            let h = 1.0 / (i + j + 1) as f64;
            e.add_term(v, h);
            rhs += h;
        }
        m.add_constr(e, rhs);
    }
    let sol = optimum(&m);
    // independent exact solve of the square system by Gaussian elimination
    let mut a: Vec<Vec<BigRational>> = (0..n)
        .map(|i| {
            let mut row: Vec<BigRational> = (0..n).map(|j| q(1.0 / (i + j + 1) as f64)).collect();
            row.push(q(m.constr_bounds(feasible::Constr::from_index(i)).0));
            row
        })
        .collect();
    for c in 0..n {
        let p = (c..n).find(|&r| !a[r][c].is_zero()).unwrap();
        a.swap(c, p);
        for r in 0..n {
            if r != c && !a[r][c].is_zero() {
                let f = &a[r][c] / &a[c][c];
                for k in c..=n {
                    let t = &f * &a[c][k];
                    a[r][k] -= t;
                }
            }
        }
    }
    let mut max_err = 0.0f64;
    let float = Model::solve(&m, &opts());
    for (j, &v) in xs.iter().enumerate() {
        let exact = &a[j][n] / &a[j][j];
        assert_eq!(sol.value(v), exact);
        if let Ok(Outcome::Optimal(f)) = &float {
            max_err = max_err.max((f[v] - sol.values_f64()[j]).abs());
        }
    }
    // the floating-point solver fails here: an error, a wrong status, or
    // visibly wrong values
    eprintln!("n={n} floating point: {:?} err {max_err:e}", float.as_ref().map(|o| o.is_optimal()));
    (matches!(float, Ok(Outcome::Optimal(_))), max_err)
}

/// Small deterministic generator.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn coef(&mut self) -> f64 {
        // integers, simple fractions, and arbitrary doubles
        match self.below(4) {
            0 => self.below(19) as f64 - 9.0,
            1 => (self.below(41) as f64 - 20.0) / 8.0,
            2 => (self.below(1000) as f64 - 500.0) / 7.0,
            _ => (self.below(1 << 30) as f64 / (1u64 << 30) as f64 - 0.5) * 10.0,
        }
    }
}

fn random_lp(seed: u64) -> Model {
    let mut r = Rng(seed);
    let (rows, cols) = (2 + r.below(14) as usize, 2 + r.below(14) as usize);
    let mut m = Model::new(if r.below(2) == 0 { Sense::Minimize } else { Sense::Maximize });
    let mut x0 = Vec::new();
    for _ in 0..cols {
        let c = r.coef();
        let (l, u, v) = match r.below(6) {
            0 => (f64::NEG_INFINITY, f64::INFINITY, r.coef()),
            1 => (0.0, f64::INFINITY, r.below(5) as f64),
            2 => (-(r.below(5) as f64), r.below(5) as f64 + 0.5, 0.0),
            3 => (r.coef().min(0.0), f64::INFINITY, 1.0),
            4 => {
                let v = r.coef();
                (v, v, v)
            }
            _ => (f64::NEG_INFINITY, 3.0, 1.0),
        };
        let v = v.clamp(l, u);
        m.add_var((l, u), c);
        x0.push(v);
    }
    let infeasible = r.below(8) == 0;
    for _ in 0..rows {
        let mut e = feasible::LinExpr::new();
        let mut act = 0.0;
        for j in 0..cols {
            if r.below(3) == 0 {
                let a = r.coef();
                e.add_term(feasible::Var::from_index(j), a);
                act += a * x0[j];
            }
        }
        let slack = r.below(4) as f64;
        let b = match r.below(4) {
            0 => (act - slack, f64::INFINITY),
            1 => (f64::NEG_INFINITY, act + slack),
            2 => (act - slack, act + slack + 1.0),
            _ => (act, act),
        };
        m.add_constr(e, b);
    }
    if infeasible {
        // contradict a random row with a parallel one
        let mut e = feasible::LinExpr::new();
        for j in 0..cols {
            e.add_term(feasible::Var::from_index(j), 1.0);
        }
        m.add_constr(e.clone(), 1.0..);
        m.add_constr(e, ..=1.0 - 2f64.powi(-30));
    }
    m
}

#[test]
fn random_lps() {
    let mut counts = [0usize; 3];
    for seed in 1..=400u64 {
        let m = random_lp(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
        let out = solve_checked(&m);
        let float = m.solve(&opts()).unwrap();
        match &out {
            ExactOutcome::Optimal(sol) => {
                counts[0] += 1;
                if let Outcome::Optimal(f) = &float {
                    let tol = 1e-6 * (1.0 + f.objective().abs());
                    assert!(
                        (sol.objective_f64() - f.objective()).abs() <= tol,
                        "seed {seed}: float {} exact {}",
                        f.objective(),
                        sol.objective_f64()
                    );
                }
            }
            ExactOutcome::Infeasible(_) => counts[1] += 1,
            ExactOutcome::Unbounded(_) => counts[2] += 1,
            ExactOutcome::Stopped(_) => unreachable!(),
        }
    }
    // the generator produces all three kinds
    assert!(counts.iter().all(|&c| c > 10), "{counts:?}");
}

#[test]
fn exact_basis_matches_reported_statuses() {
    let m = random_lp(77);
    if let ExactOutcome::Optimal(sol) = solve_checked(&m) {
        let basic = m.vars().filter(|&v| sol.basis().var_status(v) == feasible::BasisStatus::Basic).count()
            + m.constrs().filter(|&c| sol.basis().constr_status(c) == feasible::BasisStatus::Basic).count();
        assert_eq!(basic, m.num_constrs());
    }
}

#[test]
fn dixon_handles_basis_divisible_by_initial_primes() {
    // Diagonal entries equal to the first three 31-bit Dixon primes (all exact f64):
    // must fall back to additional primes rather than failing with repeated singular bases.
    let mut m = Model::new(Sense::Minimize);
    let primes = [2_147_483_647.0, 2_147_483_629.0, 2_147_483_587.0];
    let vars: Vec<_> = primes.iter().map(|_| m.add_var(0.0.., 1.0)).collect();
    for (&p, &v) in primes.iter().zip(&vars) {
        m.add_constr(p * v, p..=p);
    }
    let ExactOutcome::Optimal(sol) = solve_checked(&m) else {
        panic!("expected exact optimal solution");
    };
    assert_eq!(sol.objective(), &BigRational::from_integer(3.into()));
}

#[test]
fn large_inactive_bound_does_not_mask_tiny_violation_and_interrupt_stops() {
    // 1. An inactive 1e280 upper bound on `z` must not clamp `max_abs_shift` and
    //    mask a 2^-40 infeasibility on `x + y >= 2 + 2^-40` (`x, y in [0, 1]`).
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_var(0.0..=1.0, 1.0);
    let y = m.add_var(0.0..=1.0, 1.0);
    let z = m.add_var(0.0..=1e280, 0.0);
    m.add_constr(x + y, (2.0 + 2f64.powi(-40))..);
    m.add_constr(z, ..=10.0);
    match solve_checked(&m) {
        ExactOutcome::Infeasible(_) => {}
        other => panic!("expected exact Infeasible, got {other:?}"),
    }

    // 2. Pre-triggered Interrupt returns ExactOutcome::Stopped(Limit::Interrupted).
    let stop = feasible::Interrupt::new();
    stop.trigger();
    let out = m.solve_exact(&opts().interrupt(&stop)).unwrap();
    assert!(matches!(out, ExactOutcome::Stopped(feasible::Limit::Interrupted)), "got {out:?}");
}

/// Independent checks on MPS files: `EXACT_MPS="a.mps b.mps" (or
/// EXACT_MPS=@list.txt) cargo test
/// --release --features exact --test exact mps_files -- --ignored`.
#[test]
#[ignore]
fn mps_files() {
    // a list of paths, or `@file` holding one
    let mut files = std::env::var("EXACT_MPS").unwrap_or_default();
    if let Some(list) = files.strip_prefix('@') {
        files = std::fs::read_to_string(list).unwrap();
    }
    for f in files.split_whitespace() {
        let text = std::fs::read_to_string(f).unwrap();
        let m = feasible::io::mps::parse(&text, feasible::io::MpsFormat::Free).unwrap();
        let t = std::time::Instant::now();
        let out = solve_checked(&m);
        let kind = match &out {
            ExactOutcome::Optimal(s) => format!("optimal {:.17e}", s.objective_f64()),
            ExactOutcome::Infeasible(_) => "infeasible".to_string(),
            ExactOutcome::Unbounded(_) => "unbounded".to_string(),
            ExactOutcome::Stopped(l) => format!("stopped {l:?}"),
        };
        eprintln!("{f}: {kind} (independently verified) in {:.2}s", t.elapsed().as_secs_f64());
    }
}

/// Solve exactly with the numbers read as decimals, and check whatever comes back against
/// the decimal model.
fn solve_checked_decimal(m: &Model) -> ExactOutcome {
    DECIMAL.set(true);
    let out = solve_checked_with(m, &opts().exact_decimal(true));
    DECIMAL.set(false);
    out
}

#[test]
fn decimal_cancellation_is_kept_with_exact_decimal() {
    // Issue #93. Three balance rows whose coefficients on `p` cancel as written,
    // 0.1 + 0.2 - 0.3 = 0, and not as stored: in binary the rows sum to 5.6e-17 p = 0,
    // which fixes p at zero. Exact for the binary data, and not the model that was meant.
    let mut m = Model::new(Sense::Maximize);
    let p = m.add_var((0.0, 10.0), 1.0);
    let x12 = m.add_var((-1000.0, 1000.0), 0.0);
    let x23 = m.add_var((-1000.0, 1000.0), 0.0);
    m.add_constr(0.1 * p - x12, 0.0);
    m.add_constr(0.2 * p + x12 - x23, 0.0);
    m.add_constr(-0.3 * p + x23, 0.0);

    let binary = optimum(&m);
    assert_eq!(*binary.objective(), frac(0, 1), "the binary model pins p at zero");

    let ExactOutcome::Optimal(sol) = solve_checked_decimal(&m) else { panic!("not optimal") };
    assert_eq!(*sol.objective(), frac(10, 1));
    assert_eq!(sol.value(p), frac(10, 1));
    assert_eq!(sol.value(x12), frac(1, 1));
    assert_eq!(sol.value(x23), frac(3, 1));
    let float = m.solve(&opts()).unwrap().into_optimal().unwrap();
    assert!((float.objective() - 10.0).abs() < 1e-6, "and it is what the floating-point solve finds");
}

/// A random LP whose numbers are all short decimals, built in integers so that every
/// `f64` in it is the nearest one to the decimal meant.
fn random_decimal_lp(seed: u64) -> Model {
    let mut r = Rng(seed);
    let (rows, cols) = (2 + r.below(10) as usize, 2 + r.below(10) as usize);
    let mut m = Model::new(if r.below(2) == 0 { Sense::Minimize } else { Sense::Maximize });
    // a point in tenths, to build feasible rows around
    let mut x0 = Vec::new();
    for _ in 0..cols {
        let v = r.below(61) as i64 - 30;
        let (l, u) = match r.below(4) {
            0 => (f64::NEG_INFINITY, f64::INFINITY),
            1 => ((v - r.below(20) as i64) as f64 / 10.0, f64::INFINITY),
            2 => ((v - r.below(20) as i64) as f64 / 10.0, (v + r.below(20) as i64) as f64 / 10.0),
            _ => (f64::NEG_INFINITY, (v + r.below(20) as i64) as f64 / 10.0),
        };
        m.add_var((l, u), (r.below(41) as f64 - 20.0) / 100.0);
        x0.push(v);
    }
    let infeasible = r.below(8) == 0;
    for _ in 0..rows {
        let mut e = feasible::LinExpr::new();
        let mut act = 0i64; // in thousandths
        for j in 0..cols {
            if r.below(3) == 0 {
                let a = r.below(401) as i64 - 200; // hundredths
                if a != 0 {
                    e.add_term(feasible::Var::from_index(j), a as f64 / 100.0);
                    act += a * x0[j];
                }
            }
        }
        let slack = r.below(4000) as i64;
        let at = |t: i64| t as f64 / 1000.0;
        let b = match r.below(4) {
            0 => (at(act - slack), f64::INFINITY),
            1 => (f64::NEG_INFINITY, at(act + slack)),
            2 => (at(act - slack), at(act + slack + 1)),
            _ => (at(act), at(act)),
        };
        m.add_constr(e, b);
    }
    if infeasible {
        let mut e = feasible::LinExpr::new();
        for j in 0..cols {
            e.add_term(feasible::Var::from_index(j), 0.1);
        }
        m.add_constr(e.clone(), 0.3..);
        m.add_constr(e, ..=0.299);
    }
    m
}

#[test]
fn random_decimal_lps() {
    // every outcome is checked in rationals against the model read as decimals
    let mut counts = [0usize; 3];
    for seed in 1..=300u64 {
        let m = random_decimal_lp(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
        match solve_checked_decimal(&m) {
            ExactOutcome::Optimal(sol) => {
                counts[0] += 1;
                if let Outcome::Optimal(f) = m.solve(&opts()).unwrap() {
                    let tol = 1e-6 * (1.0 + f.objective().abs());
                    assert!((sol.objective_f64() - f.objective()).abs() <= tol, "seed {seed}");
                }
            }
            ExactOutcome::Infeasible(_) => counts[1] += 1,
            ExactOutcome::Unbounded(_) => counts[2] += 1,
            ExactOutcome::Stopped(_) => unreachable!(),
        }
    }
    assert!(counts.iter().all(|&c| c > 5), "{counts:?}");
}

#[test]
fn exact_decimal_agrees_with_binary_on_binary_data() {
    // integers and halves are the same number read either way
    for seed in 1..=60u64 {
        let mut r = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
        let mut m = Model::new(Sense::Maximize);
        let vars: Vec<_> = (0..6).map(|_| m.add_var(0.0..=(r.below(20) as f64) / 2.0, r.below(9) as f64 - 4.0)).collect();
        for _ in 0..5 {
            let mut e = feasible::LinExpr::new();
            for &v in &vars {
                e.add_term(v, (r.below(13) as f64 - 6.0) / 2.0);
            }
            m.add_constr(e, ..=r.below(30) as f64 / 4.0);
        }
        let binary = optimum(&m);
        let ExactOutcome::Optimal(dec) = solve_checked_decimal(&m) else { panic!("seed {seed}: not optimal") };
        // the optimum need not be unique, so only its value is compared; the point and
        // the duals were checked against the model by `solve_checked_decimal`
        assert_eq!(dec.objective(), binary.objective(), "seed {seed}");
    }
}

#[test]
fn exact_decimal_mip() {
    // maximize 0.7 x + 0.5 y with 0.3 x + 0.2 y <= 1.1, x and y integer and at most 3:
    // 0.3 x + 0.2 y = 1.1 at (x, y) = (1, 4) is out of bounds; the best is (3, 1) at 2.6
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_int_var(0.0..=3.0, 0.7);
    let y = m.add_int_var(0.0..=3.0, 0.5);
    m.add_constr(0.3 * x + 0.2 * y, ..=1.1);
    let sol = m.solve_exact(&opts().exact_decimal(true)).unwrap().into_optimal().unwrap();
    assert_eq!((sol.value(x), sol.value(y)), (frac(3, 1), frac(1, 1)));
    assert_eq!(*sol.objective(), frac(13, 5));

    // relaxed, an integer column is a column like any other, fractional bounds and all
    let mut r = Model::new(Sense::Maximize);
    let z = r.add_int_var(0.0..=2.7, 0.1);
    let o = opts().exact_decimal(true).relax_integrality(true);
    let sol = r.solve_exact(&o).unwrap().into_optimal().unwrap();
    assert_eq!((sol.value(z), sol.objective().clone()), (frac(27, 10), frac(27, 100)));
    let sol = r.solve_exact(&opts().exact_decimal(true)).unwrap().into_optimal().unwrap();
    assert_eq!((sol.value(z), sol.objective().clone()), (frac(2, 1), frac(1, 5)));
}

#[test]
fn exact_decimal_refuses_what_it_cannot_represent() {
    // 1e-12 next to 1e9 in one row needs integers of 1e21
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0..=1.0, 1.0);
    let y = m.add_var(0.0..=1.0, 1.0);
    m.add_constr(1e-12 * x + 1e9 * y, ..=1.0);
    assert!(matches!(m.solve_exact(&opts().exact_decimal(true)), Err(feasible::Error::Unsupported(_))));
    // the binary reading has no such limit
    assert!(m.solve_exact(&opts()).unwrap().into_optimal().is_some());
}

/// The kind of an outcome and, for an optimum, its exact objective.
fn verdict(out: &ExactOutcome) -> (&'static str, Option<BigRational>) {
    match out {
        ExactOutcome::Optimal(s) => ("optimal", Some(s.objective().clone())),
        ExactOutcome::Infeasible(_) => ("infeasible", None),
        ExactOutcome::Unbounded(_) => ("unbounded", None),
        ExactOutcome::Stopped(_) => ("stopped", None),
    }
}

#[test]
fn warm_start_from_the_optimal_basis_runs_no_simplex() {
    // Issue #92: the basis given in `Options::warm_start` used to be dropped. It is now
    // checked exactly before anything else, and an optimal one is the answer as it stands.
    let mut optimal = 0;
    for seed in 1..=60u64 {
        let m = random_lp(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
        let ExactOutcome::Optimal(cold) = solve_checked(&m) else { continue };
        optimal += 1;
        let ExactOutcome::Optimal(warm) = solve_checked_with(&m, &opts().warm_start(cold.basis().clone())) else {
            panic!("seed {seed}: not optimal from its own optimal basis")
        };
        assert_eq!(warm.objective(), cold.objective(), "seed {seed}");
        assert_eq!(warm.stats().float_solves, 0, "seed {seed}: no floating-point solve");
        assert_eq!(warm.stats().simplex_iterations, 0, "seed {seed}");
        assert_eq!(warm.stats().refinement_rounds, 1, "seed {seed}: one exact check of the basis");
    }
    assert!(optimal > 20, "{optimal}");
}

#[test]
fn warm_start_from_a_changed_models_basis_gives_the_same_answer() {
    // The repeated-solve workload: the basis of one model, given to the model after a few
    // bounds and objective coefficients have moved. Whatever that does to the basis (still
    // optimal, primal or dual infeasible, or the model now infeasible or unbounded), the
    // answer must be the one a solve without it gives.
    let mut kinds = std::collections::BTreeMap::new();
    let mut cheaper = 0;
    for seed in 1..=150u64 {
        let m = random_lp(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
        let ExactOutcome::Optimal(first) = solve_checked(&m) else { continue };
        let mut r = Rng(seed ^ 0xABCDEF);
        let mut changed = m.clone();
        for v in m.vars() {
            match r.below(5) {
                0 => changed.set_obj(v, m.obj(v) + r.coef()),
                1 => {
                    let (l, u) = m.bounds(v);
                    changed.set_bounds(v, (l - 1.0, u));
                }
                2 => {
                    let (l, u) = m.bounds(v);
                    if l.is_finite() {
                        changed.set_bounds(v, (l, l.max(u - 2.0)));
                    }
                }
                _ => {}
            }
        }
        let cold = solve_checked(&changed);
        let warm = solve_checked_with(&changed, &opts().warm_start(first.basis().clone()));
        assert_eq!(verdict(&warm), verdict(&cold), "seed {seed}");
        *kinds.entry(verdict(&cold).0).or_insert(0) += 1;
        if let (ExactOutcome::Optimal(w), ExactOutcome::Optimal(c)) = (&warm, &cold) {
            cheaper += usize::from(w.stats().float_solves < c.stats().float_solves);
        }
    }
    assert!(kinds.get("optimal").is_some_and(|&n| n > 20), "{kinds:?}");
    assert!(kinds.len() >= 2, "more than one kind of outcome: {kinds:?}");
    assert!(cheaper > 0, "a warm start saves floating-point solves somewhere");
}

#[test]
fn a_poor_warm_start_basis_does_not_change_the_answer() {
    // the all-slack basis is a valid basis of any model, and nowhere near most optima
    for seed in 1..=80u64 {
        let m = random_lp(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
        let slack = feasible::Basis::new(
            vec![feasible::BasisStatus::Basic; m.num_constrs()],
            vec![feasible::BasisStatus::AtLower; m.num_vars()],
        );
        let cold = solve_checked(&m);
        let warm = solve_checked_with(&m, &opts().warm_start(slack));
        assert_eq!(verdict(&warm), verdict(&cold), "seed {seed}");
    }
    // a basis of the wrong size is ignored, as in a floating-point solve
    let m = random_lp(77);
    let wrong = feasible::Basis::new(vec![feasible::BasisStatus::Basic; 1], vec![]);
    assert_eq!(verdict(&solve_checked_with(&m, &opts().warm_start(wrong))), verdict(&solve_checked(&m)));
}

#[test]
fn simplex_iterations_count_every_float_solve() {
    // the first floating-point solve used to be left out of the count
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0.., 30.0);
    let y = m.add_var(0.0.., 20.0);
    m.add_constr(x + y, ..=100.0);
    m.add_constr(10.0 * x + 4.0 * y, ..=600.0);
    let sol = optimum_with(&m, &opts().presolve(false));
    assert_eq!(sol.stats().float_solves, 1);
    assert!(sol.stats().simplex_iterations > 0);
}

#[test]
fn warm_start_and_decimal_reading_go_together() {
    // the decimal reading rescales rows and columns by positive factors, which leaves a
    // basis what it was
    let m = random_decimal_lp(0x9E3779B97F4A7C15 | 1);
    let o = opts().exact_decimal(true);
    let ExactOutcome::Optimal(cold) = m.solve_exact(&o).unwrap() else { panic!("not optimal") };
    let ExactOutcome::Optimal(warm) = m.solve_exact(&o.warm_start(cold.basis().clone())).unwrap() else {
        panic!("not optimal from its own basis")
    };
    assert_eq!(warm.objective(), cold.objective());
    assert_eq!(warm.stats().float_solves, 0);
}

fn optimum_with(m: &Model, o: &Options) -> ExactSolution {
    match solve_checked_with(m, o) {
        ExactOutcome::Optimal(s) => s,
        other => panic!("expected optimal, got {other:?}"),
    }
}
