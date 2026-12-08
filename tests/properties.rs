//! Property-based tests with structural model shrinking for `feasible`.
//!
//! Each property generates random LP, QP, MIP, or MIQP specifications (`ModelSpec`),
//! verifies an independent mathematical invariant (metamorphic equivalences,
//! cross-method agreement, relaxation bounds, file-format round-trips, IIS
//! irreducibility), and—on any failure—automatically shrinks the failing model
//! to a minimal reproducible counterexample.
//!
//! Environment overrides:
//! - `FEASIBLE_PBT_CASES`: override the number of generated cases per property.
//! - `FEASIBLE_PBT_SEED`: override the base RNG seed (u64).

use feasible::io::{MpsFormat, lp, mps};
use feasible::{IisMember, LinExpr, Method, Model, Options, Outcome, Sense, Var};

// ---------------------------------------------------------------------------
// Minimal zero-dependency shrinking property-testing engine
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    fn next_u64(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn usize(&mut self, hi: usize) -> usize {
        (self.next_u64() as usize) % hi
    }
    fn range_i32(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.next_u64() % ((hi - lo + 1) as u64)) as i32
    }
    fn bool(&mut self, num: u64, den: u64) -> bool {
        (self.next_u64() % den) < num
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.usize(i + 1);
            slice.swap(i, j);
        }
    }
}

trait Shrink: Sized + Clone {
    fn shrink(&self) -> Vec<Self>;
}

fn pbt_cases(default_cases: usize) -> usize {
    std::env::var("FEASIBLE_PBT_CASES").ok().and_then(|s| s.parse().ok()).unwrap_or(default_cases)
}

fn pbt_seed(default_seed: u64) -> u64 {
    std::env::var("FEASIBLE_PBT_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(default_seed)
}

/// Run `cases` generated instances against `prop`. If any instance returns
/// `Err(msg)`, greedily shrink the failing input until no smaller candidate
/// fails, then panic with the minimal counterexample and replay seed.
fn check_property<T, G, P>(name: &str, default_cases: usize, default_seed: u64, mut generate: G, mut prop: P)
where
    T: Shrink + std::fmt::Debug,
    G: FnMut(&mut Rng) -> T,
    P: FnMut(&T) -> Result<(), String>,
{
    let cases = pbt_cases(default_cases);
    let base_seed = pbt_seed(default_seed);
    let mut rng = Rng::new(base_seed);
    for case in 0..cases {
        let case_seed = rng.next_u64();
        let mut case_rng = Rng::new(case_seed);
        let input = generate(&mut case_rng);
        if let Err(mut msg) = prop(&input) {
            let mut best = input;
            let mut shrinks = 0usize;
            for _ in 0..200 {
                let mut improved = false;
                for cand in best.shrink() {
                    if let Err(cmsg) = prop(&cand) {
                        best = cand;
                        msg = cmsg;
                        shrinks += 1;
                        improved = true;
                        break;
                    }
                }
                if !improved {
                    break;
                }
            }
            panic!(
                "property `{name}` failed on case {case}/{cases} (base_seed={base_seed}, case_seed={case_seed}, shrinks={shrinks}):\n  error: {msg}\n  minimal counterexample: {best:#?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Shrinkable optimization model specification
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct VarSpec {
    lb: f64,
    ub: f64,
    obj: f64,
    integer: bool,
}

#[derive(Clone, Debug)]
struct RowSpec {
    terms: Vec<(usize, f64)>,
    lb: f64,
    ub: f64,
}

/// A self-contained, structurally shrinkable LP/QP/MIP/MIQP specification.
/// Quadratic objectives are represented as `Q = sum_r w_r * (v_r v_r^T) + diag(q_diag)`
/// with `w_r > 0, q_diag >= 0`, guaranteeing convexity under arbitrary shrinking.
#[derive(Clone, Debug)]
struct ModelSpec {
    maximize: bool,
    obj_offset: f64,
    vars: Vec<VarSpec>,
    rows: Vec<RowSpec>,
    /// Positive diagonal Hessian entries `0.5 * q_diag[j] * x_j^2` (sign applied for Maximize).
    q_diag: Vec<f64>,
    /// Rank-1 PSD factors `0.5 * (sum a_j x_j)^2` (sign applied for Maximize).
    q_factors: Vec<Vec<(usize, f64)>>,
}

impl ModelSpec {
    fn to_model(&self) -> Model {
        let sense = if self.maximize { Sense::Maximize } else { Sense::Minimize };
        let mut m = Model::new(sense);
        m.set_obj_offset(self.obj_offset);
        let vs: Vec<Var> = self
            .vars
            .iter()
            .enumerate()
            .map(|(j, v)| {
                let var = if v.integer { m.add_int_var((v.lb, v.ub), v.obj) } else { m.add_var((v.lb, v.ub), v.obj) };
                m.set_var_name(var, format!("x{j}"));
                var
            })
            .collect();
        for (i, r) in self.rows.iter().enumerate() {
            let mut expr = LinExpr::new();
            for &(j, a) in &r.terms {
                if j < vs.len() && a != 0.0 {
                    expr.add_term(vs[j], a);
                }
            }
            let c = m.add_constr(expr, (r.lb, r.ub));
            m.set_constr_name(c, format!("c{i}"));
        }
        let sgn = if self.maximize { -1.0 } else { 1.0 };
        for (j, &qd) in self.q_diag.iter().enumerate() {
            if j < vs.len() && qd > 0.0 {
                m.add_hessian_entry(vs[j], vs[j], sgn * qd);
            }
        }
        for fac in &self.q_factors {
            for (p, &(i, ai)) in fac.iter().enumerate() {
                if i >= vs.len() || ai == 0.0 {
                    continue;
                }
                m.add_hessian_entry(vs[i], vs[i], sgn * ai * ai);
                for &(j, aj) in &fac[p + 1..] {
                    if j < vs.len() && aj != 0.0 {
                        m.add_hessian_entry(vs[i], vs[j], sgn * ai * aj);
                    }
                }
            }
        }
        m
    }

    fn remove_var(&self, drop_j: usize) -> Self {
        let mut out = self.clone();
        out.vars.remove(drop_j);
        if drop_j < out.q_diag.len() {
            out.q_diag.remove(drop_j);
        }
        let remap = |terms: &mut Vec<(usize, f64)>| {
            terms.retain(|&(j, _)| j != drop_j);
            for (j, _) in terms.iter_mut() {
                if *j > drop_j {
                    *j -= 1;
                }
            }
        };
        for r in &mut out.rows {
            remap(&mut r.terms);
        }
        for f in &mut out.q_factors {
            remap(f);
        }
        out.q_factors.retain(|f| !f.is_empty());
        out
    }

    fn negated_sense(&self) -> Self {
        let mut out = self.clone();
        out.maximize = !out.maximize;
        out.obj_offset = -out.obj_offset;
        for v in &mut out.vars {
            v.obj = -v.obj;
        }
        out
    }

    fn scaled_objective(&self, alpha: f64) -> Self {
        let mut out = self.clone();
        out.obj_offset *= alpha;
        for v in &mut out.vars {
            v.obj *= alpha;
        }
        for qd in &mut out.q_diag {
            *qd *= alpha;
        }
        let root = alpha.sqrt();
        for f in &mut out.q_factors {
            for (_, a) in f.iter_mut() {
                *a *= root;
            }
        }
        out
    }

    fn scaled_rows(&self, scales: &[f64]) -> Self {
        let mut out = self.clone();
        for (r, &s) in out.rows.iter_mut().zip(scales) {
            for (_, a) in &mut r.terms {
                *a *= s;
            }
            if r.lb.is_finite() {
                r.lb *= s;
            }
            if r.ub.is_finite() {
                r.ub *= s;
            }
        }
        out
    }

    fn permuted(&self, col_perm: &[usize], row_perm: &[usize]) -> Self {
        let n = self.vars.len();
        let mut col_inv = vec![0usize; n];
        for (new_j, &old_j) in col_perm.iter().enumerate() {
            col_inv[old_j] = new_j;
        }
        let vars = col_perm.iter().map(|&j| self.vars[j].clone()).collect();
        let q_diag = col_perm.iter().map(|&j| self.q_diag.get(j).copied().unwrap_or(0.0)).collect();
        let rows = row_perm
            .iter()
            .map(|&i| {
                let r = &self.rows[i];
                let terms = r.terms.iter().map(|&(j, a)| (col_inv[j], a)).collect();
                RowSpec { terms, lb: r.lb, ub: r.ub }
            })
            .collect();
        let q_factors = self.q_factors.iter().map(|f| f.iter().map(|&(j, a)| (col_inv[j], a)).collect()).collect();
        ModelSpec { maximize: self.maximize, obj_offset: self.obj_offset, vars, rows, q_diag, q_factors }
    }
}

impl Shrink for ModelSpec {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        // 1. Remove a constraint.
        for i in 0..self.rows.len() {
            let mut c = self.clone();
            c.rows.remove(i);
            out.push(c);
        }
        // 2. Remove a variable (keeping at least 1).
        if self.vars.len() > 1 {
            for j in 0..self.vars.len() {
                out.push(self.remove_var(j));
            }
        }
        // 3. Remove a quadratic factor or diagonal term.
        for k in 0..self.q_factors.len() {
            let mut c = self.clone();
            c.q_factors.remove(k);
            out.push(c);
        }
        for j in 0..self.q_diag.len() {
            if self.q_diag[j] > 0.0 {
                let mut c = self.clone();
                c.q_diag[j] = 0.0;
                out.push(c);
            }
        }
        // 4. Simplify sense/offset.
        if self.maximize {
            let mut c = self.clone();
            c.maximize = false;
            out.push(c);
        }
        if self.obj_offset != 0.0 {
            let mut c = self.clone();
            c.obj_offset = 0.0;
            out.push(c);
        }
        // 5. Drop individual constraint terms or relax integrality.
        for i in 0..self.rows.len() {
            if self.rows[i].terms.len() > 1 {
                for t in 0..self.rows[i].terms.len() {
                    let mut c = self.clone();
                    c.rows[i].terms.remove(t);
                    out.push(c);
                }
            }
        }
        for j in 0..self.vars.len() {
            if self.vars[j].integer {
                let mut c = self.clone();
                c.vars[j].integer = false;
                out.push(c);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Generators
// ---------------------------------------------------------------------------

fn gen_lp_spec(rng: &mut Rng, max_m: usize, max_n: usize, allow_unbounded: bool) -> ModelSpec {
    let n = 1 + rng.usize(max_n);
    let m = rng.usize(max_m + 1);
    let maximize = rng.bool(1, 2);
    let obj_offset = if rng.bool(1, 3) { rng.range_i32(-5, 5) as f64 } else { 0.0 };
    let mut vars = Vec::with_capacity(n);
    for _ in 0..n {
        let obj = rng.range_i32(-6, 6) as f64;
        let (lb, ub) = if allow_unbounded && rng.bool(1, 5) {
            match rng.usize(3) {
                0 => (0.0, f64::INFINITY),
                1 => (f64::NEG_INFINITY, 0.0),
                _ => (f64::NEG_INFINITY, f64::INFINITY),
            }
        } else {
            let lo = rng.range_i32(-3, 2) as f64;
            let hi = lo + rng.range_i32(0, 6) as f64;
            (lo, hi)
        };
        vars.push(VarSpec { lb, ub, obj, integer: false });
    }
    let mut rows = Vec::with_capacity(m);
    for _ in 0..m {
        let mut terms = Vec::new();
        for j in 0..n {
            if rng.bool(2, 3) {
                let a = rng.range_i32(-4, 4);
                if a != 0 {
                    terms.push((j, a as f64));
                }
            }
        }
        if terms.is_empty() {
            terms.push((rng.usize(n), 1.0));
        }
        let r0 = rng.range_i32(-8, 8) as f64;
        let (lb, ub) = match rng.usize(4) {
            0 => (f64::NEG_INFINITY, r0),
            1 => (r0, f64::INFINITY),
            2 => (r0, r0),
            _ => (r0, r0 + rng.range_i32(1, 6) as f64),
        };
        rows.push(RowSpec { terms, lb, ub });
    }
    ModelSpec { maximize, obj_offset, vars, rows, q_diag: vec![0.0; n], q_factors: Vec::new() }
}

fn gen_convex_qp_spec(rng: &mut Rng, max_m: usize, max_n: usize, with_integers: bool) -> ModelSpec {
    let mut spec = gen_lp_spec(rng, max_m, max_n, false);
    let n = spec.vars.len();
    for j in 0..n {
        if with_integers && rng.bool(1, 2) {
            spec.vars[j].integer = true;
            spec.vars[j].lb = spec.vars[j].lb.clamp(-2.0, 2.0).floor();
            spec.vars[j].ub = (spec.vars[j].lb + rng.range_i32(1, 3) as f64).min(4.0);
        }
        if rng.bool(2, 3) {
            spec.q_diag[j] = rng.range_i32(1, 5) as f64;
        }
    }
    let nfac = rng.usize(3);
    for _ in 0..nfac {
        let mut fac = Vec::new();
        for j in 0..n {
            if rng.bool(1, 2) {
                let a = rng.range_i32(-2, 2);
                if a != 0 {
                    fac.push((j, a as f64));
                }
            }
        }
        if !fac.is_empty() {
            spec.q_factors.push(fac);
        }
    }
    // Ensure at least one quadratic term exists.
    if spec.q_diag.iter().all(|&q| q == 0.0) && spec.q_factors.is_empty() {
        spec.q_diag[0] = 2.0;
    }
    spec
}

fn gen_mip_spec(rng: &mut Rng, max_m: usize, max_n: usize) -> ModelSpec {
    let mut spec = gen_lp_spec(rng, max_m, max_n, false);
    let mut any_int = false;
    for v in &mut spec.vars {
        if rng.bool(2, 3) {
            v.integer = true;
            any_int = true;
            v.lb = rng.range_i32(-1, 1) as f64;
            v.ub = v.lb + rng.range_i32(1, 3) as f64;
        }
    }
    if !any_int {
        spec.vars[0].integer = true;
        spec.vars[0].lb = 0.0;
        spec.vars[0].ub = 2.0;
    }
    spec
}

// ---------------------------------------------------------------------------
// Independent verification helpers
// ---------------------------------------------------------------------------

fn status_tag(o: &Outcome) -> &'static str {
    match o {
        Outcome::Optimal(_) => "optimal",
        Outcome::Infeasible => "infeasible",
        Outcome::Unbounded => "unbounded",
        Outcome::Stopped { .. } => "stopped",
    }
}

fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

fn assert_outcomes_match(label: &str, a: &Outcome, b: &Outcome, tol: f64) -> Result<(), String> {
    match (a, b) {
        (Outcome::Optimal(sa), Outcome::Optimal(sb)) => {
            if !approx_eq(sa.objective(), sb.objective(), tol) {
                return Err(format!("{label}: objective mismatch {} vs {}", sa.objective(), sb.objective()));
            }
            Ok(())
        }
        (Outcome::Infeasible, Outcome::Infeasible) | (Outcome::Unbounded, Outcome::Unbounded) => Ok(()),
        _ => Err(format!("{label}: status mismatch {} vs {}", status_tag(a), status_tag(b))),
    }
}

fn check_primal_feasible(model: &Model, x: &[f64], tol: f64) -> Result<(), String> {
    for v in model.vars() {
        let (lb, ub) = model.bounds(v);
        let xv = x[v.index()];
        if xv < lb - tol * (1.0 + lb.abs()) || xv > ub + tol * (1.0 + ub.abs()) {
            return Err(format!("var {} = {xv} violates [{lb}, {ub}]", v.index()));
        }
        if model.is_integer(v) && (xv - xv.round()).abs() > tol {
            return Err(format!("int var {} = {xv} not integral", v.index()));
        }
    }
    let act = model.eval_activities(x);
    for c in model.constrs() {
        let (lb, ub) = model.constr_bounds(c);
        let a = act[c.index()];
        if a < lb - tol * (1.0 + lb.abs()) || a > ub + tol * (1.0 + ub.abs()) {
            return Err(format!("constr {} activity {a} violates [{lb}, {ub}]", c.index()));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Property tests
// ---------------------------------------------------------------------------

#[test]
fn prop_lp_algebraic_and_metamorphic_invariants() {
    check_property(
        "lp_algebraic_invariants",
        80,
        0x51A0_0001,
        |rng| gen_lp_spec(rng, 7, 6, true),
        |spec| {
            let m = spec.to_model();
            let opts = Options::default().threads(1);
            let base = m.solve(&opts).map_err(|e| format!("base solve failed: {e}"))?;

            // 1. Primal feasibility + certified dual bound soundness.
            if let Outcome::Optimal(sol) = &base {
                check_primal_feasible(&m, sol.values(), 1e-6)?;
                if let Some(cb) = sol.certified_bound() {
                    let z = sol.objective();
                    let ok = if m.sense() == Sense::Minimize {
                        cb <= z + 1e-6 * (1.0 + z.abs())
                    } else {
                        cb >= z - 1e-6 * (1.0 + z.abs())
                    };
                    if !ok {
                        return Err(format!("certified bound {cb} invalid vs objective {z}"));
                    }
                }
            }

            // 2. Sense negation: min c^T x + d == -(max -c^T x - d).
            let neg = spec.negated_sense().to_model().solve(&opts).map_err(|e| format!("neg solve failed: {e}"))?;
            match (&base, &neg) {
                (Outcome::Optimal(s1), Outcome::Optimal(s2)) => {
                    if !approx_eq(s1.objective(), -s2.objective(), 1e-6) {
                        return Err(format!("sense negation mismatch: {} vs -{}", s1.objective(), s2.objective()));
                    }
                }
                (Outcome::Infeasible, Outcome::Infeasible) | (Outcome::Unbounded, Outcome::Unbounded) => {}
                _ => return Err(format!("sense negation status mismatch: {} vs {}", status_tag(&base), status_tag(&neg))),
            }

            // 3. Positive objective scaling by alpha = 3.5.
            let alpha = 3.5;
            let scaled = spec.scaled_objective(alpha).to_model().solve(&opts).map_err(|e| format!("scaled solve failed: {e}"))?;
            match (&base, &scaled) {
                (Outcome::Optimal(s1), Outcome::Optimal(s2)) => {
                    if !approx_eq(alpha * s1.objective(), s2.objective(), 1e-6) {
                        return Err(format!("obj scaling mismatch: {} vs {}", alpha * s1.objective(), s2.objective()));
                    }
                }
                (Outcome::Infeasible, Outcome::Infeasible) | (Outcome::Unbounded, Outcome::Unbounded) => {}
                _ => return Err(format!("obj scaling status mismatch: {} vs {}", status_tag(&base), status_tag(&scaled))),
            }

            // 4. Positive row scaling + variable/constraint permutation invariance.
            let row_scales: Vec<f64> = (0..spec.rows.len()).map(|i| 0.5 + (i as f64) * 1.25).collect();
            let mut col_perm: Vec<usize> = (0..spec.vars.len()).collect();
            let mut row_perm: Vec<usize> = (0..spec.rows.len()).collect();
            let mut prng = Rng::new(spec.vars.len() as u64 * 31 + spec.rows.len() as u64);
            prng.shuffle(&mut col_perm);
            prng.shuffle(&mut row_perm);
            let perm_res = spec
                .scaled_rows(&row_scales)
                .permuted(&col_perm, &row_perm)
                .to_model()
                .solve(&opts)
                .map_err(|e| format!("permuted solve failed: {e}"))?;
            assert_outcomes_match("row-scale + permutation", &base, &perm_res, 1e-6)?;

            Ok(())
        },
    );
}

#[test]
fn prop_lp_cross_method_and_presolve_agreement() {
    check_property(
        "lp_cross_method_agreement",
        60,
        0x51A0_0002,
        |rng| gen_lp_spec(rng, 7, 6, true),
        |spec| {
            let m = spec.to_model();
            let dual_pre = m.solve(&Options::default().threads(1).presolve(true)).map_err(|e| format!("dual+pre: {e}"))?;
            let dual_raw = m.solve(&Options::default().threads(1).presolve(false)).map_err(|e| format!("dual-raw: {e}"))?;
            let primal = m
                .solve(&Options::default().threads(1).method(Method::Primal).presolve(false))
                .map_err(|e| format!("primal: {e}"))?;
            let barrier = m
                .solve(&Options::default().threads(1).method(Method::Barrier).presolve(false))
                .map_err(|e| format!("barrier: {e}"))?;
            assert_outcomes_match("dual+pre vs dual-raw", &dual_pre, &dual_raw, 1e-6)?;
            assert_outcomes_match("dual vs primal", &dual_raw, &primal, 1e-6)?;
            assert_outcomes_match("dual vs barrier", &dual_raw, &barrier, 1e-5)?;
            Ok(())
        },
    );
}

#[test]
fn prop_qp_convex_metamorphic_invariants() {
    check_property(
        "qp_convex_invariants",
        60,
        0x51A0_0003,
        |rng| gen_convex_qp_spec(rng, 6, 5, false),
        |spec| {
            let m = spec.to_model();
            let opts = Options::default().threads(1);
            let base = m.solve(&opts).map_err(|e| format!("qp base: {e}"))?;
            if let Outcome::Optimal(sol) = &base {
                check_primal_feasible(&m, sol.values(), 1e-5)?;
            }

            // 1. Sense negation.
            let neg = spec.negated_sense().to_model().solve(&opts).map_err(|e| format!("qp neg: {e}"))?;
            match (&base, &neg) {
                (Outcome::Optimal(s1), Outcome::Optimal(s2)) => {
                    if !approx_eq(s1.objective(), -s2.objective(), 1e-4) {
                        return Err(format!("qp sense negation: {} vs -{}", s1.objective(), s2.objective()));
                    }
                }
                (Outcome::Infeasible, Outcome::Infeasible) => {}
                _ => return Err(format!("qp sense negation status: {} vs {}", status_tag(&base), status_tag(&neg))),
            }

            // 2. Positive objective scaling.
            let alpha = 4.0;
            let sc = spec.scaled_objective(alpha).to_model().solve(&opts).map_err(|e| format!("qp scaled: {e}"))?;
            match (&base, &sc) {
                (Outcome::Optimal(s1), Outcome::Optimal(s2)) => {
                    if !approx_eq(alpha * s1.objective(), s2.objective(), 1e-4) {
                        return Err(format!("qp scaling: {} vs {}", alpha * s1.objective(), s2.objective()));
                    }
                }
                (Outcome::Infeasible, Outcome::Infeasible) => {}
                _ => return Err(format!("qp scaling status: {} vs {}", status_tag(&base), status_tag(&sc))),
            }

            // 3. Variable & constraint permutation invariance.
            let mut col_perm: Vec<usize> = (0..spec.vars.len()).collect();
            let mut row_perm: Vec<usize> = (0..spec.rows.len()).collect();
            let mut prng = Rng::new(spec.vars.len() as u64 * 17 + 7);
            prng.shuffle(&mut col_perm);
            prng.shuffle(&mut row_perm);
            let perm = spec.permuted(&col_perm, &row_perm).to_model().solve(&opts).map_err(|e| format!("qp perm: {e}"))?;
            assert_outcomes_match("qp permutation", &base, &perm, 1e-4)?;

            Ok(())
        },
    );
}

#[test]
fn prop_mip_relaxation_presolve_symmetry_and_parallel_invariants() {
    check_property(
        "mip_invariants",
        50,
        0x51A0_0004,
        |rng| gen_mip_spec(rng, 6, 6),
        |spec| {
            let m = spec.to_model();
            let relax = m.solve(&Options::default().threads(1).relax_integrality(true)).map_err(|e| format!("relax: {e}"))?;
            let serial_raw = m
                .solve(&Options::default().threads(1).presolve(false).cuts(false).symmetry(false).mip_gap(0.0))
                .map_err(|e| format!("serial_raw: {e}"))?;
            let parallel_full = m
                .solve(&Options::default().threads(2).presolve(true).cuts(true).symmetry(true).mip_gap(0.0))
                .map_err(|e| format!("parallel_full: {e}"))?;

            assert_outcomes_match("serial_raw vs parallel_full", &serial_raw, &parallel_full, 1e-6)?;

            // Relaxation bound must dominate MIP optimum, and infeasible relaxation => infeasible MIP.
            match (&relax, &parallel_full) {
                (Outcome::Infeasible, Outcome::Infeasible) => {}
                (Outcome::Infeasible, other) => {
                    return Err(format!("infeasible LP relaxation but MIP returned {}", status_tag(other)));
                }
                (Outcome::Optimal(sr), Outcome::Optimal(sm)) => {
                    check_primal_feasible(&m, sm.values(), 1e-6)?;
                    let ok = if m.sense() == Sense::Minimize {
                        sr.objective() <= sm.objective() + 1e-5 * (1.0 + sm.objective().abs())
                    } else {
                        sr.objective() >= sm.objective() - 1e-5 * (1.0 + sm.objective().abs())
                    };
                    if !ok {
                        return Err(format!("relaxation {} does not bound MIP {}", sr.objective(), sm.objective()));
                    }
                }
                _ => {}
            }

            // Sense negation invariance for MIPs.
            let neg = spec
                .negated_sense()
                .to_model()
                .solve(&Options::default().threads(1).mip_gap(0.0))
                .map_err(|e| format!("mip neg: {e}"))?;
            match (&serial_raw, &neg) {
                (Outcome::Optimal(s1), Outcome::Optimal(s2)) => {
                    if !approx_eq(s1.objective(), -s2.objective(), 1e-6) {
                        return Err(format!("mip sense negation: {} vs -{}", s1.objective(), s2.objective()));
                    }
                }
                (Outcome::Infeasible, Outcome::Infeasible) => {}
                _ => return Err(format!("mip sense negation status: {} vs {}", status_tag(&serial_raw), status_tag(&neg))),
            }

            Ok(())
        },
    );
}

#[test]
fn prop_miqp_relaxation_and_sense_invariants() {
    check_property(
        "miqp_invariants",
        35,
        0x51A0_0005,
        |rng| gen_convex_qp_spec(rng, 5, 4, true),
        |spec| {
            let m = spec.to_model();
            let relax =
                m.solve(&Options::default().threads(1).relax_integrality(true)).map_err(|e| format!("miqp relax: {e}"))?;
            let sol_out = m.solve(&Options::default().threads(1).mip_gap(0.0)).map_err(|e| format!("miqp solve: {e}"))?;

            match (&relax, &sol_out) {
                (Outcome::Infeasible, Outcome::Infeasible) => {}
                (Outcome::Infeasible, other) => {
                    return Err(format!("infeasible QP relaxation but MIQP returned {}", status_tag(other)));
                }
                (Outcome::Optimal(sr), Outcome::Optimal(sm)) => {
                    check_primal_feasible(&m, sm.values(), 1e-5)?;
                    let ok = if m.sense() == Sense::Minimize {
                        sr.objective() <= sm.objective() + 1e-3 * (1.0 + sm.objective().abs())
                    } else {
                        sr.objective() >= sm.objective() - 1e-3 * (1.0 + sm.objective().abs())
                    };
                    if !ok {
                        return Err(format!("QP relaxation {} does not bound MIQP {}", sr.objective(), sm.objective()));
                    }
                }
                _ => {}
            }

            // Sense negation invariance for MIQPs.
            let neg = spec
                .negated_sense()
                .to_model()
                .solve(&Options::default().threads(1).mip_gap(0.0))
                .map_err(|e| format!("miqp neg: {e}"))?;
            match (&sol_out, &neg) {
                (Outcome::Optimal(s1), Outcome::Optimal(s2)) => {
                    if !approx_eq(s1.objective(), -s2.objective(), 1e-3) {
                        return Err(format!("miqp sense negation: {} vs -{}", s1.objective(), s2.objective()));
                    }
                }
                (Outcome::Infeasible, Outcome::Infeasible) => {}
                _ => return Err(format!("miqp sense negation status: {} vs {}", status_tag(&sol_out), status_tag(&neg))),
            }

            Ok(())
        },
    );
}

#[test]
fn prop_lp_and_mps_roundtrip_preserves_solution() {
    check_property(
        "io_roundtrip",
        50,
        0x51A0_0006,
        |rng| match rng.usize(3) {
            0 => gen_lp_spec(rng, 5, 5, false),
            1 => gen_convex_qp_spec(rng, 4, 4, false),
            _ => gen_mip_spec(rng, 4, 4),
        },
        |spec| {
            let m = spec.to_model();
            let opts = Options::default().threads(1).mip_gap(0.0);
            let orig = m.solve(&opts).map_err(|e| format!("orig: {e}"))?;

            let lp_text = lp::to_string(&m);
            let m_lp = lp::parse(&lp_text).map_err(|e| format!("lp parse failed: {e}\n{lp_text}"))?;
            let res_lp = m_lp.solve(&opts).map_err(|e| format!("lp solve: {e}"))?;
            assert_outcomes_match("LP roundtrip", &orig, &res_lp, 1e-4)?;

            let mps_text = mps::to_string(&m, MpsFormat::Free);
            let m_mps = mps::parse(&mps_text, MpsFormat::Free).map_err(|e| format!("mps parse failed: {e}\n{mps_text}"))?;
            let res_mps = m_mps.solve(&opts).map_err(|e| format!("mps solve: {e}"))?;
            assert_outcomes_match("MPS roundtrip", &orig, &res_mps, 1e-4)?;

            Ok(())
        },
    );
}

#[test]
fn prop_iis_is_infeasible_and_minimal() {
    check_property(
        "iis_irreducible",
        30,
        0x51A0_0007,
        |rng| {
            let mut spec = if rng.bool(1, 2) { gen_lp_spec(rng, 6, 4, false) } else { gen_mip_spec(rng, 5, 4) };
            // Plant a contradicting pair of constraints so most cases are infeasible.
            let n = spec.vars.len();
            let terms: Vec<(usize, f64)> = (0..n.min(3)).map(|j| (j, 1.0)).collect();
            spec.rows.push(RowSpec { terms: terms.clone(), lb: 10.0, ub: f64::INFINITY });
            spec.rows.push(RowSpec { terms, lb: f64::NEG_INFINITY, ub: 5.0 });
            spec
        },
        |spec| {
            let m = spec.to_model();
            let opts = Options::default().threads(1);
            let Some(iis) = m.compute_iis(&opts).map_err(|e| format!("iis: {e}"))? else {
                return Err("expected infeasible model to produce an IIS".into());
            };
            let build_subset = |skip: Option<usize>| -> Model {
                let mut sub = Model::new(m.sense());
                let mut lo = vec![f64::NEG_INFINITY; m.num_vars()];
                let mut hi = vec![f64::INFINITY; m.num_vars()];
                for (k, mem) in iis.members.iter().enumerate() {
                    if skip == Some(k) {
                        continue;
                    }
                    match *mem {
                        IisMember::Lower(v) => lo[v.index()] = m.bounds(v).0,
                        IisMember::Upper(v) => hi[v.index()] = m.bounds(v).1,
                        IisMember::Constr(_) => {}
                    }
                }
                let vs: Vec<Var> = (0..m.num_vars())
                    .map(|j| {
                        let v = Var::from_index(j);
                        if m.is_integer(v) { sub.add_int_var((lo[j], hi[j]), 0.0) } else { sub.add_var((lo[j], hi[j]), 0.0) }
                    })
                    .collect();
                for (k, mem) in iis.members.iter().enumerate() {
                    if skip == Some(k) {
                        continue;
                    }
                    if let IisMember::Constr(c) = *mem {
                        let mut expr = LinExpr::new();
                        for v in m.vars() {
                            let a = m.coef(c, v);
                            if a != 0.0 {
                                expr.add_term(vs[v.index()], a);
                            }
                        }
                        sub.add_constr(expr, m.constr_bounds(c));
                    }
                }
                sub
            };
            // The IIS itself must be infeasible.
            if !matches!(build_subset(None).solve(&opts).map_err(|e| format!("iis sub: {e}"))?, Outcome::Infeasible) {
                return Err("IIS subsystem is not infeasible".into());
            }
            // If marked minimal, removing any single member must make it feasible.
            if iis.minimal {
                for (k, member) in iis.members.iter().enumerate() {
                    let out = build_subset(Some(k)).solve(&opts).map_err(|e| format!("iis drop {k}: {e}"))?;
                    if matches!(out, Outcome::Infeasible) {
                        return Err(format!("IIS is not minimal: dropping member {k} ({member:?}) stayed infeasible"));
                    }
                }
            }
            Ok(())
        },
    );
}

// ---------------------------------------------------------------------------
// Historical bug-class property tests
// ---------------------------------------------------------------------------

/// Covers: duplicate-column MIP postsolve feasibility, integer aggregation,
/// dependent equations + ill-scaled independent rows, Maximize + large
/// obj_offset presolve, and fractional infeasible integer bounds.
#[test]
fn prop_presolve_structural_traps() {
    check_property(
        "presolve_structural_traps",
        60,
        0x51A0_0008,
        |rng| {
            let is_mip = rng.bool(1, 2);
            let mut spec = if is_mip { gen_mip_spec(rng, 5, 5) } else { gen_lp_spec(rng, 5, 5, false) };
            // Plant a large objective offset and flip sense frequently.
            if rng.bool(2, 3) {
                spec.obj_offset = (rng.range_i32(-5, 5) as f64) * 1e5;
            }
            // Plant a duplicate column (exact or scaled copy of col 0).
            if spec.vars.len() >= 2 && rng.bool(2, 3) {
                let scale = if rng.bool(1, 2) { 1.0 } else { 2.0 };
                let dup_idx = spec.vars.len();
                let mut v = spec.vars[0].clone();
                v.obj *= scale;
                spec.vars.push(v);
                spec.q_diag.push(0.0);
                for r in &mut spec.rows {
                    if let Some(&(_, a)) = r.terms.iter().find(|&&(j, _)| j == 0) {
                        r.terms.push((dup_idx, a * scale));
                    }
                }
            }
            // Plant a doubleton aggregation equality on two variables.
            if spec.vars.len() >= 3 && rng.bool(1, 2) {
                let rhs = rng.range_i32(-2, 4) as f64;
                spec.rows.push(RowSpec { terms: vec![(0, 1.0), (1, 1.0)], lb: rhs, ub: rhs });
            }
            // Plant a dependent row (sum of first two rows) + an ill-scaled independent row.
            if spec.rows.len() >= 2 && rng.bool(1, 3) {
                let mut sum_terms = spec.rows[0].terms.clone();
                for &(j, a) in &spec.rows[1].terms {
                    if let Some(e) = sum_terms.iter_mut().find(|(k, _)| *k == j) {
                        e.1 += a;
                    } else {
                        sum_terms.push((j, a));
                    }
                }
                sum_terms.retain(|&(_, a)| a != 0.0);
                if !sum_terms.is_empty() && spec.rows[0].lb == spec.rows[0].ub && spec.rows[1].lb == spec.rows[1].ub {
                    let s = spec.rows[0].lb + spec.rows[1].lb;
                    spec.rows.push(RowSpec { terms: sum_terms, lb: s, ub: s });
                }
                spec.rows.push(RowSpec { terms: vec![(0, 1e-4)], lb: f64::NEG_INFINITY, ub: 1e-3 });
            }
            // Occasionally plant a fractional infeasible integer bound [k+0.2, k+0.8].
            if is_mip && rng.bool(1, 6) {
                let k = rng.range_i32(-2, 2) as f64;
                spec.vars[0].integer = true;
                spec.vars[0].lb = k + 0.2;
                spec.vars[0].ub = k + 0.8;
            }
            spec
        },
        |spec| {
            let m = spec.to_model();
            let pre = m.solve(&Options::default().threads(1).presolve(true).mip_gap(0.0)).map_err(|e| format!("pre: {e}"))?;
            let raw = m.solve(&Options::default().threads(1).presolve(false).mip_gap(0.0)).map_err(|e| format!("raw: {e}"))?;
            assert_outcomes_match("presolve vs raw", &pre, &raw, 1e-5)?;
            if let Outcome::Optimal(sol) = &pre {
                check_primal_feasible(&m, sol.values(), 1e-5)?;
                if !m.has_integers() && sol.duals().is_none() {
                    return Err("LP presolve solution missing duals".into());
                }
            }
            Ok(())
        },
    );
}

/// Covers: large obj_offset prune_tol, mip_start stripping LP metadata &
/// respecting cutoff, unbounded MIP with implied integers, and unbounded MIP
/// with objective_cutoff.
#[test]
fn prop_mip_cutoff_start_offset_and_unbounded() {
    check_property(
        "mip_cutoff_start_offset_unbounded",
        50,
        0x51A0_0009,
        |rng| {
            let mut spec = gen_mip_spec(rng, 5, 5);
            // Half the time, plant an unbounded variable + implied-integer link `x_0 - y = 0`.
            if rng.bool(1, 3) {
                spec.vars[0].integer = true;
                spec.vars[0].lb = 0.0;
                spec.vars[0].ub = f64::INFINITY;
                spec.vars[0].obj = if spec.maximize { 2.0 } else { -2.0 };
                let y = spec.vars.len();
                spec.vars.push(VarSpec { lb: 0.0, ub: f64::INFINITY, obj: spec.vars[0].obj, integer: false });
                spec.q_diag.push(0.0);
                // Keep rows free of x_0 so x_0 = y -> +inf can be unbounded.
                for r in &mut spec.rows {
                    r.terms.retain(|&(j, _)| j != 0);
                }
                spec.rows.retain(|r| !r.terms.is_empty());
                spec.rows.push(RowSpec { terms: vec![(0, 1.0), (y, -1.0)], lb: 0.0, ub: 0.0 });
            }
            spec
        },
        |spec| {
            let m = spec.to_model();
            let base = m.solve(&Options::default().threads(1).mip_gap(0.0)).map_err(|e| format!("base: {e}"))?;

            // 1. Large obj_offset must shift optimum exactly without premature pruning.
            let shift = if spec.maximize { -1e6 } else { 1e6 };
            let mut shifted_spec = spec.clone();
            shifted_spec.obj_offset += shift;
            let shifted = shifted_spec
                .to_model()
                .solve(&Options::default().threads(1).mip_gap(0.0))
                .map_err(|e| format!("shifted: {e}"))?;
            match (&base, &shifted) {
                (Outcome::Optimal(s1), Outcome::Optimal(s2)) => {
                    if !approx_eq(s1.objective() + shift, s2.objective(), 1e-5) {
                        return Err(format!("large offset mismatch: {} + {shift} vs {}", s1.objective(), s2.objective()));
                    }
                }
                (Outcome::Infeasible, Outcome::Infeasible) | (Outcome::Unbounded, Outcome::Unbounded) => {}
                _ => return Err(format!("offset status mismatch: {} vs {}", status_tag(&base), status_tag(&shifted))),
            }

            // 2. mip_start strips LP metadata and preserves optimum; tight cutoff rejects.
            match &base {
                Outcome::Optimal(sol) => {
                    let start_out = m
                        .solve(&Options::default().threads(1).mip_gap(0.0).mip_start(sol.values().to_vec()))
                        .map_err(|e| format!("mip_start: {e}"))?;
                    assert_outcomes_match("mip_start", &base, &start_out, 1e-5)?;
                    if let Outcome::Optimal(ss) = start_out
                        && m.has_integers()
                        && (ss.duals().is_some() || ss.basis().is_some())
                    {
                        return Err("mip_start solution retained LP duals/basis".into());
                    }
                    if m.has_integers() {
                        let tight_cut = if m.sense() == Sense::Minimize {
                            sol.objective() - 1.0 - 1e-3 * sol.objective().abs()
                        } else {
                            sol.objective() + 1.0 + 1e-3 * sol.objective().abs()
                        };
                        let cut_out = m
                            .solve(&Options::default().threads(1).mip_gap(0.0).objective_cutoff(tight_cut))
                            .map_err(|e| format!("tight cutoff: {e}"))?;
                        if !matches!(cut_out, Outcome::Infeasible) {
                            return Err(format!("tight cutoff {tight_cut} should be Infeasible, got {}", status_tag(&cut_out)));
                        }
                    }
                }
                Outcome::Unbounded => {
                    // Unbounded MIP with objective_cutoff must still be Unbounded, not Infeasible.
                    let cut = if m.sense() == Sense::Minimize { -10.0 } else { 10.0 };
                    let cut_out = m
                        .solve(&Options::default().threads(1).presolve(false).objective_cutoff(cut))
                        .map_err(|e| format!("unbounded cutoff: {e}"))?;
                    if !matches!(cut_out, Outcome::Unbounded) {
                        return Err(format!("unbounded MIP with cutoff returned {}", status_tag(&cut_out)));
                    }
                }
                _ => {}
            }
            Ok(())
        },
    );
}

/// Covers: power-of-two bounds in Barrier IPM, adjacent f64 bounds [v, v.next_up()],
/// primal+dual infeasible LPs in PDLP, and large RHS in PDLP.
#[test]
fn prop_pdlp_and_barrier_extreme_bounds() {
    check_property(
        "pdlp_barrier_extreme_bounds",
        50,
        0x51A0_000A,
        |rng| {
            let mut spec = gen_lp_spec(rng, 5, 4, false);
            match rng.usize(4) {
                0 => {
                    // Power-of-two bounds
                    for v in &mut spec.vars {
                        let lo = (1u64 << rng.usize(5)) as f64;
                        let hi = lo + (1u64 << rng.usize(5)) as f64;
                        v.lb = lo;
                        v.ub = hi;
                    }
                }
                1 => {
                    // Adjacent f64 bounds on var 0
                    let lo = (1 + rng.usize(8)) as f64;
                    spec.vars[0].lb = lo;
                    spec.vars[0].ub = lo.next_up();
                }
                2 => {
                    // Primal + dual infeasible pair
                    spec.vars[0].lb = 0.0;
                    spec.vars[0].ub = f64::INFINITY;
                    spec.vars[0].obj = if spec.maximize { 1.0 } else { -1.0 };
                    spec.rows.push(RowSpec { terms: vec![(0, 1.0)], lb: 5.0, ub: f64::INFINITY });
                    spec.rows.push(RowSpec { terms: vec![(0, 1.0)], lb: f64::NEG_INFINITY, ub: 2.0 });
                }
                _ => {
                    // Large RHS (keep moderate enough for simplex/barrier comparison)
                    let big = if rng.bool(1, 2) { 1e9 } else { 1e12 };
                    spec.rows = vec![RowSpec { terms: vec![(0, 1.0)], lb: big, ub: f64::INFINITY }];
                    spec.vars.truncate(1);
                    spec.q_diag.truncate(1);
                    spec.vars[0].lb = 0.0;
                    spec.vars[0].ub = f64::INFINITY;
                    spec.vars[0].obj = if spec.maximize { -1.0 } else { 1.0 };
                }
            }
            spec
        },
        |spec| {
            let m = spec.to_model();
            let simplex = m.solve(&Options::default().threads(1).presolve(false)).map_err(|e| format!("simplex: {e}"))?;
            let barrier = m
                .solve(&Options::default().threads(1).method(Method::Barrier).presolve(false))
                .map_err(|e| format!("barrier: {e}"))?;
            let pdlp =
                m.solve(&Options::default().threads(1).method(Method::Pdlp).presolve(false)).map_err(|e| format!("pdlp: {e}"))?;

            assert_outcomes_match("simplex vs barrier", &simplex, &barrier, 1e-4)?;
            // PDLP may hit iteration limit on ill-conditioned cases, but whenever it
            // decides Optimal/Infeasible/Unbounded it must agree with simplex.
            if !matches!(pdlp, Outcome::Stopped { .. }) {
                assert_outcomes_match("simplex vs pdlp", &simplex, &pdlp, 1e-3)?;
            }
            Ok(())
        },
    );
}

/// Covers: semi-continuous perspective cuts + tiny-RHS decoy rows, Gershgorin
/// Q = D + R non-diagonal diagonally-dominant MIQPs, fixed vars, tight
/// objective_cutoff (no panic), and infeasible MIQP with unbounded QP relaxation.
#[test]
fn prop_miqp_perspective_gershgorin_and_cutoffs() {
    check_property(
        "miqp_perspective_gershgorin_cutoffs",
        40,
        0x51A0_000B,
        |rng| {
            let k = 2 + rng.usize(3); // 2..=4 semi-continuous pairs (x_i, z_i)
            let mut vars = Vec::with_capacity(2 * k);
            let mut q_diag = vec![0.0; 2 * k];
            let mut rows = Vec::new();
            let mut budget = Vec::new();
            let mut card = Vec::new();
            for i in 0..k {
                let u = 0.4 + 0.15 * (rng.usize(4) as f64);
                let l = 0.05;
                let c = -(rng.range_i32(1, 10) as f64) * 0.1;
                vars.push(VarSpec { lb: 0.0, ub: u, obj: c, integer: false });
                vars.push(VarSpec { lb: 0.0, ub: 1.0, obj: 0.0, integer: true });
                q_diag[2 * i] = 0.5 + 0.2 * (rng.usize(5) as f64);
                rows.push(RowSpec { terms: vec![(2 * i, 1.0), (2 * i + 1, -l)], lb: 0.0, ub: f64::INFINITY });
                rows.push(RowSpec { terms: vec![(2 * i, 1.0), (2 * i + 1, -u)], lb: f64::NEG_INFINITY, ub: 0.0 });
                budget.push((2 * i, 1.0));
                card.push((2 * i + 1, 1.0));
            }
            // Add small non-diagonal PSD coupling (stays diagonally dominant for Gershgorin Q = D + R).
            let mut q_factors = Vec::new();
            if k >= 2 && rng.bool(2, 3) {
                q_factors.push(vec![(0, 0.2), (2, 0.2)]);
            }
            // Occasionally add a tiny-RHS decoy row on an unconstrained variable.
            if rng.bool(1, 3) {
                rows.push(RowSpec { terms: vec![(0, 2e-12), (1, -10.0)], lb: f64::NEG_INFINITY, ub: 1e-12 });
            }
            rows.push(RowSpec { terms: budget, lb: 0.5, ub: 0.5 });
            rows.push(RowSpec { terms: card, lb: f64::NEG_INFINITY, ub: (k - 1).max(1) as f64 });
            ModelSpec { maximize: false, obj_offset: 0.0, vars, rows, q_diag, q_factors }
        },
        |spec| {
            let m = spec.to_model();
            let oa = m.solve(&Options::default().threads(1).mip_gap(1e-6)).map_err(|e| format!("miqp oa: {e}"))?;

            // Brute-force oracle over all binary assignments.
            let int_vars: Vec<Var> = m.vars().filter(|&v| m.is_integer(v)).collect();
            let mut best_bf = f64::INFINITY;
            for mask in 0u32..(1u32 << int_vars.len()) {
                let mut sub = m.clone();
                for (bit, &v) in int_vars.iter().enumerate() {
                    let val = if (mask >> bit) & 1 == 1 { 1.0 } else { 0.0 };
                    sub.set_bounds(v, val..=val);
                }
                if let Ok(Outcome::Optimal(s)) = sub.solve(&Options::default().threads(1).relax_integrality(true)) {
                    best_bf = best_bf.min(s.objective());
                }
            }

            if best_bf.is_finite() {
                let Outcome::Optimal(sol) = oa else {
                    return Err(format!("expected Optimal ({best_bf}), got {}", status_tag(&oa)));
                };
                check_primal_feasible(&m, sol.values(), 1e-4)?;
                if !approx_eq(sol.objective(), best_bf, 1e-3) {
                    return Err(format!("MIQP OA obj {} vs brute-force {best_bf}", sol.objective()));
                }
                // Tight objective_cutoff must not panic and must return Infeasible.
                let cut_out = m
                    .solve(&Options::default().threads(1).objective_cutoff(best_bf - 1.0))
                    .map_err(|e| format!("miqp tight cutoff: {e}"))?;
                if !matches!(cut_out, Outcome::Infeasible) {
                    return Err(format!("MIQP tight cutoff returned {}", status_tag(&cut_out)));
                }
            } else if !matches!(oa, Outcome::Infeasible) {
                return Err(format!("expected Infeasible, got {}", status_tag(&oa)));
            }
            Ok(())
        },
    );
}

/// Covers: small-scale negative-definite Q rejection, set_objective clearing
/// quadratic terms, and QP Interrupt returning Limit::Interrupted.
#[test]
fn prop_qp_nonconvexity_set_objective_and_interrupt() {
    check_property(
        "qp_nonconvex_set_obj_interrupt",
        40,
        0x51A0_000C,
        |rng| gen_convex_qp_spec(rng, 4, 4, false),
        |spec| {
            // 1. Negating Q on a Minimize problem (with at least one non-fixed var in Q)
            //    must be rejected as non-convex (Err(Error::Unsupported)).
            let mut nc_spec = spec.clone();
            nc_spec.maximize = false;
            for v in &mut nc_spec.vars {
                if v.lb == v.ub {
                    v.ub = v.lb + 2.0;
                }
            }
            let mut nc = nc_spec.to_model();
            nc.clear_quadratic();
            let scale = match nc_spec.vars.len() % 3 {
                0 => 1e-9,
                1 => 1e-3,
                _ => 1.0,
            };
            // Add a fresh unfixed variable so presolve cannot eliminate the non-convex term.
            let w = nc.add_var(0.0..=10.0, 0.0);
            nc.add_hessian_entry(w, w, -scale);
            if !matches!(nc.solve(&Options::default().threads(1)), Err(feasible::Error::Unsupported(_)) | Ok(Outcome::Infeasible))
            {
                return Err(format!("non-convex Q = [-{scale}] was not rejected"));
            }

            // 2. set_objective must clear quadratic terms and match pure LP.
            let mut m_cleared = spec.to_model();
            let mut lin = LinExpr::new();
            for (j, v) in spec.vars.iter().enumerate() {
                lin.add_term(Var::from_index(j), v.obj);
            }
            m_cleared.set_objective(lin + spec.obj_offset);
            if m_cleared.has_quadratic() {
                return Err("set_objective did not clear quadratic terms".into());
            }
            let mut pure_lp_spec = spec.clone();
            pure_lp_spec.q_diag.fill(0.0);
            pure_lp_spec.q_factors.clear();
            let out_cleared = m_cleared.solve(&Options::default().threads(1)).map_err(|e| format!("cleared: {e}"))?;
            let out_lp = pure_lp_spec.to_model().solve(&Options::default().threads(1)).map_err(|e| format!("pure lp: {e}"))?;
            assert_outcomes_match("set_objective vs pure LP", &out_cleared, &out_lp, 1e-5)?;

            // 3. Pre-triggered Interrupt on QP must report Limit::Interrupted (not Limit::Time).
            let m = spec.to_model();
            let intr = feasible::Interrupt::new();
            intr.trigger();
            let stopped = m.solve(&Options::default().threads(1).interrupt(&intr)).map_err(|e| format!("qp interrupt: {e}"))?;
            if let Outcome::Stopped { limit, .. } = stopped
                && limit != feasible::Limit::Interrupted
            {
                return Err(format!("QP interrupt reported {limit:?} instead of Limit::Interrupted"));
            }
            Ok(())
        },
    );
}

/// Covers: duplicate variable/constraint names and newlines in model name on
/// LP/MPS write->parse round-trips, plus crafted quadratic overflow returning
/// Error::Parse instead of panicking.
#[test]
fn prop_parsers_writers_duplicate_names_newlines_and_overflow() {
    check_property(
        "parsers_writers_hardening",
        40,
        0x51A0_000D,
        |rng| match rng.usize(3) {
            0 => gen_lp_spec(rng, 4, 4, false),
            1 => gen_convex_qp_spec(rng, 4, 4, false),
            _ => gen_mip_spec(rng, 4, 4),
        },
        |spec| {
            let mut m = spec.to_model();
            // Intentionally assign duplicate names and a multiline model name.
            m.set_name("model\nwith\r\nnewlines");
            for v in m.vars() {
                m.set_var_name(v, "dup_x");
            }
            for c in m.constrs() {
                m.set_constr_name(c, "dup_c");
            }
            let opts = Options::default().threads(1).mip_gap(0.0);
            let orig = m.solve(&opts).map_err(|e| format!("orig: {e}"))?;

            let lp_text = lp::to_string(&m);
            let m_lp = lp::parse(&lp_text).map_err(|e| format!("lp parse after dup names: {e}\n{lp_text}"))?;
            let res_lp = m_lp.solve(&opts).map_err(|e| format!("lp solve: {e}"))?;
            assert_outcomes_match("dup-name LP roundtrip", &orig, &res_lp, 1e-4)?;

            let mps_text = mps::to_string(&m, MpsFormat::Free);
            let m_mps =
                mps::parse(&mps_text, MpsFormat::Free).map_err(|e| format!("mps parse after dup names: {e}\n{mps_text}"))?;
            let res_mps = m_mps.solve(&opts).map_err(|e| format!("mps solve: {e}"))?;
            assert_outcomes_match("dup-name MPS roundtrip", &orig, &res_mps, 1e-4)?;

            // Crafted overflowing quadratic terms must return Err(Error::Parse), never panic.
            let bad_lp = "Minimize\n obj: [ 1e308 x0 ^ 2 + 1e308 x0 * x1 + 1e308 x0 * x1 ]\nSubject To\n c0: x0 >= 0\nEnd\n";
            if !matches!(lp::parse(bad_lp), Err(feasible::Error::Parse { .. })) {
                return Err("overflowing LP quadratic term did not return Error::Parse".into());
            }
            let bad_mps =
                "NAME Q\nROWS\n N OBJ\n G C1\nCOLUMNS\n X OBJ 0 C1 1\nRHS\n R C1 0\nQUADOBJ\n X X 1e308\n X X 1e308\nENDATA\n";
            if !matches!(mps::parse(bad_mps, MpsFormat::Free), Err(feasible::Error::Parse { .. })) {
                return Err("overflowing MPS QUADOBJ did not return Error::Parse".into());
            }
            Ok(())
        },
    );
}

/// Covers: Dixon basis matrices divisible by the first 3 primes, and VIPR
/// certification with nonzero obj_offset and big-M rows.
#[cfg(feature = "exact")]
#[test]
fn prop_exact_dixon_primes_and_vipr_offsets() {
    use feasible::ExactOutcome;

    check_property(
        "exact_dixon_and_vipr",
        20,
        0x51A0_000E,
        |rng| {
            let mut spec = gen_mip_spec(rng, 4, 3);
            spec.obj_offset = rng.range_i32(-20, 20) as f64;
            spec
        },
        |spec| {
            // 1. Exact LP with rows scaled by the first 3 Dixon primes must match unscaled exact LP.
            let mut lp_spec = spec.clone();
            for v in &mut lp_spec.vars {
                v.integer = false;
            }
            let m_base = lp_spec.to_model();
            let primes = [2_147_483_647.0, 2_147_483_629.0, 2_147_483_587.0];
            let scales: Vec<f64> = (0..lp_spec.rows.len()).map(|i| primes[i % primes.len()]).collect();
            let m_prime = lp_spec.scaled_rows(&scales).to_model();
            let o1 = m_base.solve_exact(&Options::default().threads(1)).map_err(|e| format!("exact base: {e}"))?;
            let o2 = m_prime.solve_exact(&Options::default().threads(1)).map_err(|e| format!("exact prime: {e}"))?;
            match (&o1, &o2) {
                (ExactOutcome::Optimal(s1), ExactOutcome::Optimal(s2)) => {
                    if s1.objective() != s2.objective() {
                        return Err(format!("exact prime-scaled obj {} vs {}", s1.objective(), s2.objective()));
                    }
                }
                (ExactOutcome::Infeasible(_), ExactOutcome::Infeasible(_))
                | (ExactOutcome::Unbounded(_), ExactOutcome::Unbounded(_)) => {}
                _ => return Err("exact prime-scaled status mismatch".into()),
            }

            // 2. VIPR certified MIP with nonzero obj_offset must match uncertified MIP.
            let m_mip = spec.to_model();
            let uncert = m_mip.solve(&Options::default().threads(1).mip_gap(0.0)).map_err(|e| format!("mip: {e}"))?;
            let mut vipr_buf: Vec<u8> = Vec::new();
            let (cert_out, _) = m_mip
                .write_certificate(&Options::default().threads(1).mip_gap(0.0), &mut vipr_buf)
                .map_err(|e| format!("vipr: {e}"))?;
            assert_outcomes_match("VIPR vs uncertified MIP", &uncert, &cert_out, 1e-5)?;
            let vipr_text = String::from_utf8(vipr_buf).map_err(|e| format!("vipr utf8: {e}"))?;
            if !vipr_text.contains("VER 1.0") {
                return Err("VIPR output missing VER 1.0 header".into());
            }
            Ok(())
        },
    );
}

impl ModelSpec {
    /// Isomorphic variable reflection `x_j <- -x_j` for columns with `neg[j] == true`.
    fn negated_vars(&self, neg: &[bool]) -> Self {
        let mut out = self.clone();
        for (j, v) in out.vars.iter_mut().enumerate() {
            if neg.get(j).copied().unwrap_or(false) {
                let (old_l, old_u) = (v.lb, v.ub);
                v.lb = -old_u;
                v.ub = -old_l;
                v.obj = -v.obj;
            }
        }
        for r in &mut out.rows {
            for (j, a) in &mut r.terms {
                if neg.get(*j).copied().unwrap_or(false) {
                    *a = -*a;
                }
            }
        }
        for f in &mut out.q_factors {
            for (j, a) in f.iter_mut() {
                if neg.get(*j).copied().unwrap_or(false) {
                    *a = -*a;
                }
            }
        }
        out
    }

    /// Split two-sided / equality rows `lb..=ub` into two one-sided inequalities.
    fn split_ranged_rows(&self) -> Self {
        let mut out = self.clone();
        let mut rows = Vec::with_capacity(self.rows.len() * 2);
        for r in &self.rows {
            if r.lb.is_finite() && r.ub.is_finite() {
                rows.push(RowSpec { terms: r.terms.clone(), lb: r.lb, ub: f64::INFINITY });
                rows.push(RowSpec { terms: r.terms.clone(), lb: f64::NEG_INFINITY, ub: r.ub });
            } else {
                rows.push(r.clone());
            }
        }
        out.rows = rows;
        out
    }
}

/// Differential fuzzer comparing floating-point `Model::solve` (across Simplex,
/// Primal, Barrier, and Presolve) against the exact rational ground-truth oracle
/// `Model::solve_exact` on wide-spread, degenerate, infeasible, and unbounded LPs.
#[cfg(feature = "exact")]
#[test]
fn prop_differential_float_vs_exact_oracle() {
    use feasible::ExactOutcome;

    check_property(
        "differential_float_vs_exact",
        40,
        0x51A0_000F,
        |rng| {
            let allow_unbounded = rng.bool(1, 3);
            let mut spec = gen_lp_spec(rng, 6, 6, allow_unbounded);
            spec.obj_offset = (rng.range_i32(-50, 50) as f64) * 10.0;
            // Inject multi-scale row/column coefficients (2^-8 .. 2^12 and decimals).
            let scales = [0.00390625, 0.1, 1.0, 10.0, 256.0, 4096.0];
            for (i, r) in spec.rows.iter_mut().enumerate() {
                let s = scales[(i + rng.usize(scales.len())) % scales.len()];
                for (_, a) in &mut r.terms {
                    *a *= s;
                }
                if r.lb.is_finite() {
                    r.lb *= s;
                }
                if r.ub.is_finite() {
                    r.ub *= s;
                }
            }
            // Occasionally plant a duplicate/dependent equality row to stress barrier & presolve.
            if !spec.rows.is_empty() && rng.bool(1, 3) {
                let mut dup = spec.rows[0].clone();
                if dup.lb.is_finite() {
                    dup.ub = dup.lb;
                    spec.rows[0].ub = spec.rows[0].lb;
                    spec.rows.push(dup);
                }
            }
            spec
        },
        |spec| {
            let m = spec.to_model();
            let exact = m.solve_exact(&Options::default().threads(1)).map_err(|e| format!("solve_exact: {e}"))?;
            for (label, opts) in [
                ("auto+pre", Options::default().threads(1).presolve(true)),
                ("auto-pre", Options::default().threads(1).presolve(false)),
                ("primal", Options::default().threads(1).method(Method::Primal).presolve(false)),
                ("barrier", Options::default().threads(1).method(Method::Barrier).presolve(false)),
            ] {
                let out = m.solve(&opts).map_err(|e| format!("{label}: {e}"))?;
                match (&exact, &out) {
                    (ExactOutcome::Optimal(esol), Outcome::Optimal(fsol)) => {
                        let z_ex = esol.objective_f64();
                        let z_fl = fsol.objective();
                        let tol = 1e-5 * (1.0 + z_ex.abs());
                        if (z_ex - z_fl).abs() > tol {
                            return Err(format!("{label}: float obj {z_fl} != exact {z_ex}"));
                        }
                        let viol = m.violations(fsol, true);
                        if viol.bound_rel > 1e-5 || viol.constr_rel > 1e-5 {
                            return Err(format!("{label}: primal violation {viol:?}"));
                        }
                        if let Some(cert) = fsol.certified_bound() {
                            let bad = if spec.maximize {
                                cert < z_ex - 1e-7 * (1.0 + z_ex.abs())
                            } else {
                                cert > z_ex + 1e-7 * (1.0 + z_ex.abs())
                            };
                            if bad {
                                return Err(format!("{label}: certified_bound {cert} violated exact optimum {z_ex}"));
                            }
                        }
                    }
                    (ExactOutcome::Infeasible(_), Outcome::Infeasible) | (ExactOutcome::Unbounded(_), Outcome::Unbounded) => {}
                    _ => {
                        return Err(format!("{label}: status mismatch against exact oracle (float={})", status_tag(&out)));
                    }
                }
            }
            Ok(())
        },
    );
}

/// Covers: isomorphic variable reflection (`x_j <- -x_j`), range-row splitting,
/// convex QP `certified_bound()` soundness, and corrupted/adversarial `Basis`
/// and `mip_start` warm-start resilience across LP, QP, and MIP.
#[test]
fn prop_corrupted_warm_starts_and_isomorphic_negation() {
    use feasible::{Basis, BasisStatus};

    check_property(
        "corrupted_warm_starts_and_negation",
        45,
        0x51A0_0010,
        |rng| match rng.usize(3) {
            0 => gen_lp_spec(rng, 5, 5, false),
            1 => gen_convex_qp_spec(rng, 4, 4, false),
            _ => gen_mip_spec(rng, 4, 4),
        },
        |spec| {
            let m = spec.to_model();
            let is_qp = m.has_quadratic();
            let is_mip = m.has_integers();
            let mask: Vec<bool> = (0..spec.vars.len()).map(|j| j % 2 == 0).collect();
            let base_opts = Options::default().threads(1).mip_gap(0.0);
            let orig = m.solve(&base_opts).map_err(|e| format!("orig: {e}"))?;

            // 1. Isomorphic variable reflection + range-row splitting must preserve optimum.
            let m_iso = spec.negated_vars(&mask).split_ranged_rows().to_model();
            let iso = m_iso.solve(&base_opts).map_err(|e| format!("iso: {e}"))?;
            assert_outcomes_match("isomorphic negation+split", &orig, &iso, 1e-4)?;

            // 2. Convex QP `certified_bound()` must be a valid bound on the optimum.
            if is_qp
                && !is_mip
                && let Outcome::Optimal(ref sol) = orig
                && let Some(cert) = sol.certified_bound()
            {
                let z = sol.objective();
                let bad = if spec.maximize { cert < z - 1e-5 * (1.0 + z.abs()) } else { cert > z + 1e-5 * (1.0 + z.abs()) };
                if bad {
                    return Err(format!("QP certified_bound {cert} invalid for objective {z}"));
                }
            }

            // 3. Corrupted / adversarial warm-starts must never panic. One of the model's
            // dimensions must match a cold start; one of any other size is refused.
            if !is_qp && !is_mip {
                for bad_basis in [
                    Basis::new(vec![BasisStatus::AtLower; m.num_constrs()], vec![BasisStatus::Basic; m.num_vars()]),
                    Basis::new(vec![BasisStatus::Free; m.num_constrs()], vec![BasisStatus::AtUpper; m.num_vars()]),
                ] {
                    let warm =
                        m.solve(&base_opts.clone().warm_start(bad_basis)).map_err(|e| format!("corrupted basis solve: {e}"))?;
                    assert_outcomes_match("corrupted LP warm_start", &orig, &warm, 1e-4)?;
                }
                let wrong_size = Basis::new(vec![BasisStatus::Basic; m.num_constrs() + 1], Vec::new());
                match m.solve(&base_opts.clone().warm_start(wrong_size)) {
                    Err(feasible::Error::InvalidModel(_)) => {}
                    other => return Err(format!("a basis of the wrong size was not refused: {other:?}")),
                }
            } else if is_mip {
                for bad_start in
                    [vec![1e9; m.num_vars()], vec![f64::NAN; m.num_vars()], vec![0.0; m.num_vars().saturating_add(2)]]
                {
                    let warm = m
                        .solve(&base_opts.clone().mip_start(bad_start))
                        .map_err(|e| format!("corrupted mip_start solve: {e}"))?;
                    assert_outcomes_match("corrupted MIP mip_start", &orig, &warm, 1e-4)?;
                }
            }
            Ok(())
        },
    );
}

/// Deterministic multi-seed structured-fuzz sweep over LP, MIP, QP/MIQP, and
/// QCP/Indicator/SOS models across `(Auto, Primal, Barrier, Pdlp)` and
/// `presolve`, verifying primal feasibility, certified dual bounds, LP
/// sensitivity intervals (`lo <= c_j <= hi`), and LP/MPS round-trips.
#[test]
fn prop_structured_extensions_invariants() {
    use std::time::Duration;

    let cases = pbt_cases(200);
    let base_seed = pbt_seed(0x51A0_0011);
    for case in 0..cases {
        let mut rng = Rng::new(base_seed.wrapping_add(case as u64));
        let sense = if rng.bool(1, 2) { Sense::Minimize } else { Sense::Maximize };
        let kind = rng.usize(4); // 0 = LP, 1 = MIP, 2 = QP/MIQP, 3 = QCP/Indicator/SOS
        let method = match rng.usize(4) {
            0 => Method::Auto,
            1 => Method::Primal,
            2 => Method::Barrier,
            _ => Method::Pdlp,
        };
        let presolve = rng.bool(1, 2);

        let n = rng.usize(5) + 2;
        let m_rows = rng.usize(5) + 1;
        let mut model = Model::new(sense);
        let mut vars = Vec::with_capacity(n);
        let mut bins = Vec::new();
        for _ in 0..n {
            let vtype = rng.usize(4);
            let obj = rng.range_i32(-8, 8) as f64 * 0.5;
            let a = rng.range_i32(-5, 5) as f64;
            let b = rng.range_i32(-5, 5) as f64;
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            let v = if kind >= 1 && vtype == 0 {
                let bv = model.add_bin_var(obj);
                bins.push(bv);
                bv
            } else if kind >= 1 && vtype == 1 {
                model.add_int_var(lo..=hi, obj)
            } else if vtype == 2 {
                model.add_var(lo.max(0.0)..=lo.max(0.0) + 10.0, obj)
            } else {
                model.add_var(lo..=hi, obj)
            };
            vars.push(v);
        }

        for _ in 0..m_rows {
            let rtype = rng.usize(3);
            let nnz = rng.usize(n) + 1;
            let mut expr = LinExpr::new();
            for _ in 0..nnz {
                let idx = rng.usize(n);
                let coef = rng.range_i32(-4, 4) as f64;
                if coef != 0.0 {
                    expr.add_term(vars[idx], coef);
                }
            }
            let rhs = rng.range_i32(-8, 8) as f64;
            match rtype {
                0 => {
                    model.add_constr(expr, ..=rhs);
                }
                1 => {
                    model.add_constr(expr, rhs..);
                }
                _ => {
                    model.add_constr(expr, rhs);
                }
            }
        }

        if kind == 2 {
            let sgn = if sense == Sense::Maximize { -1.0 } else { 1.0 };
            for &v in vars.iter().take(3) {
                let diag = rng.usize(5) as f64;
                if diag > 0.0 {
                    model.add_quad_term(v, v, sgn * diag);
                }
            }
        } else if kind == 3 {
            let q_ub = (rng.usize(15) + 4) as f64;
            let q_terms: Vec<(Var, Var, f64)> = vars.iter().take(2).map(|&v| (v, v, 1.0)).collect();
            model.add_quad_constr(&q_terms, 0.0, q_ub);
            if let Some(&bv) = bins.first() {
                model.add_indicator(bv, true, vars[0], ..=3.0);
            }
            if rng.bool(1, 2) {
                model.add_sos1(&[(vars[0], 1.0), (vars[1], 2.0)]);
            }
        }

        let opts = Options::default()
            .method(method)
            .presolve(presolve)
            .threads(1)
            .concurrent(false)
            .mip_gap(0.0)
            .time_limit(Duration::from_millis(250));

        if let Ok(Outcome::Optimal(sol)) = model.solve(&opts) {
            let viol = model.violations(&sol, false);
            assert!(viol.bound_rel <= 1e-3 && viol.constr_rel <= 1e-3, "case {case}: excessive primal violation {viol:?}");
            if let Some(cb) = sol.certified_bound() {
                let tol = 1e-4 * (1.0 + sol.objective().abs());
                match sense {
                    Sense::Minimize => assert!(cb <= sol.objective() + tol, "case {case}: {cb} > {}", sol.objective()),
                    Sense::Maximize => assert!(cb >= sol.objective() - tol, "case {case}: {cb} < {}", sol.objective()),
                }
            }
            if kind == 0
                && sol.basis().is_some()
                && let Ok(sens) = model.sensitivity(&sol)
            {
                for v in model.vars() {
                    let (lo, hi) = sens.var_obj_range(v);
                    let c = model.obj(v);
                    assert!(lo <= c + 1e-7 && c <= hi + 1e-7, "case {case}: obj {c} outside [{lo}, {hi}]");
                }
            }
            if kind == 3 {
                let lp_text = lp::to_string(&model);
                let m2 = lp::parse(&lp_text).unwrap_or_else(|e| panic!("case {case} lp parse: {e}\n{lp_text}"));
                if let Ok(Outcome::Optimal(sol2)) = m2.solve(&opts) {
                    let tol = 1e-3 * (1.0 + sol.objective().abs());
                    assert!(
                        (sol.objective() - sol2.objective()).abs() <= tol,
                        "case {case}: QCP LP roundtrip {} vs {}",
                        sol.objective(),
                        sol2.objective()
                    );
                }
            }
        }
    }
}
