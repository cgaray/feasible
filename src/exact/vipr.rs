//! Verifiable MILP certificates in the VIPR 1.0 format (Cheung, Gleixner &
//! Steffy, "Verifying Integer Programming Results", IPCO 2017).
//!
//! The model is solved as usual; then a deliberately simple *certifying*
//! branch-and-bound re-proves the result with only steps a VIPR checker can
//! verify: LP bounds (a linear combination of rows and bounds that equals
//! the objective exactly), branching assumptions and their unsplitting. No
//! presolve, cuts, conflicts or heuristics take part, so the proof does not
//! depend on them being correct.
//!
//! LP bounds come from the floating-point duals, read as the exact
//! rationals they are; the mismatch `c - A^T y` is absorbed exactly by the
//! node's variable bounds, which makes every leaf bound valid by
//! construction (only its strength depends on the duals). When the result
//! falls short of the target, the node LP is solved exactly instead.
//! Infeasible nodes get an exact Farkas proof. The listed solution is made
//! exactly feasible by re-solving its continuous part exactly.

use std::fmt::Write as _;
use std::io::Write;

use num_rational::BigRational;
use num_traits::{Signed, Zero};

use crate::lpdata::LpData;
use crate::model::{Model, Sense, Var};
use crate::simplex::{LpParams, LpStatus, solve_lp};
use crate::solution::{BasisStatus as St, Error, Options, Outcome};

use super::ExactOutcome;

type Q = BigRational;

/// A model number as the exact rational it was written as: the shortest
/// decimal that rounds to the `f64` (0.9 is 9/10, not the binary value
/// nearest to it, so decimal data keeps its exact solutions).
fn q(v: f64) -> Q {
    assert!(v.is_finite(), "certificate: non-finite number");
    let s = format!("{v}");
    let (neg, s) = s.strip_prefix('-').map_or((false, s.as_str()), |r| (true, r));
    let (int, frac) = s.split_once('.').unwrap_or((s, ""));
    let digits: num_bigint::BigInt = format!("{int}{frac}").parse().expect("decimal digits");
    let den = num_bigint::BigInt::from(10u32).pow(frac.len() as u32);
    let r = Q::new(digits, den);
    if neg { -r } else { r }
}

/// One constraint of the certificate, in "sense rhs coefs" form.
struct Line {
    name: String,
    sense: char,
    rhs: Q,
    /// `None`: the objective (`OBJ`).
    coefs: Option<Vec<(usize, Q)>>,
    reason: String,
    /// Indices this derivation refers to (for the last-use field).
    refs: Vec<usize>,
}

/// Statistics of a certified solve.
#[derive(Debug, Clone, Default)]
pub struct CertificateStats {
    /// Nodes of the certifying branch-and-bound.
    pub nodes: u64,
    /// Node LPs that had to be solved exactly.
    pub exact_lps: u64,
    /// Derived constraints in the certificate.
    pub derivations: usize,
}

impl Model {
    /// Solve the model and write a VIPR certificate of the result to `out`:
    /// a proof that an independent checker (such as `tools/vipr_check.py`)
    /// can verify in exact arithmetic. For an optimal MIP it proves that no
    /// solution is better than the reported one by more than `opts.mip_gap`
    /// (relative; exactly optimal when the objective is integral); for an
    /// infeasible one that no solution exists.
    ///
    /// The proof is a separate, simple branch-and-bound without cuts, so it
    /// can take much longer than the solve itself on hard models;
    /// `opts.node_limit` bounds it.
    pub fn write_certificate(&self, opts: &Options, mut out: impl Write) -> Result<(Outcome, CertificateStats), Error> {
        let outcome = self.solve(opts)?;
        // the certifying search recurses once per tree level: a big stack
        let (text, stats) = std::thread::scope(|s| {
            std::thread::Builder::new()
                .stack_size(1 << 30)
                .spawn_scoped(s, || {
                    let mut c = Certifier::new(self, opts);
                    let text = match &outcome {
                        Outcome::Optimal(sol) => c.certify_optimal(sol.values())?,
                        Outcome::Infeasible => c.certify_infeasible()?,
                        _ => return Err(Error::Unsupported("certificates need an optimal or infeasible result".into())),
                    };
                    Ok((text, c.stats))
                })
                .expect("spawn certifier")
                .join()
                .expect("certifier panicked")
        })?;
        out.write_all(text.as_bytes())?;
        Ok((outcome, stats))
    }
}

struct Certifier<'a> {
    model: &'a Model,
    opts: &'a Options,
    data: LpData,
    params: LpParams,
    rows: Vec<Vec<(usize, f64)>>,
    /// Constraint index of each column's global lower/upper bound.
    glo: Vec<Option<usize>>,
    gup: Vec<Option<usize>>,
    /// Constraint indices of each row's ">=" / "<=" side (both for "=").
    row_ge: Vec<Option<usize>>,
    row_le: Vec<Option<usize>>,
    row_eq: Vec<bool>,
    con: Vec<Line>,
    der: Vec<Line>,
    /// Internal objective (minimization): `sign * c`.
    sign: f64,
    stats: CertificateStats,
}

impl<'a> Certifier<'a> {
    fn new(model: &'a Model, opts: &'a Options) -> Self {
        let n = model.num_vars();
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); model.num_constrs()];
        for (j, col) in model.cols.iter().enumerate() {
            for &(i, a) in &col.coefs {
                if a != 0.0 {
                    rows[i].push((j, a));
                }
            }
        }
        let mut c = Certifier {
            model,
            opts,
            data: LpData::from_model(model),
            params: LpParams { threads: 1, ..LpParams::default() },
            rows,
            glo: vec![None; n],
            gup: vec![None; n],
            row_ge: vec![None; model.num_constrs()],
            row_le: vec![None; model.num_constrs()],
            row_eq: vec![false; model.num_constrs()],
            con: Vec::new(),
            der: Vec::new(),
            sign: if model.sense() == Sense::Maximize { -1.0 } else { 1.0 },
            stats: CertificateStats::default(),
        };
        // bound constraints first, then the rows
        for j in 0..n {
            let (l, u) = model.bounds(Var(j));
            if l.is_finite() {
                c.glo[j] = Some(c.con.len());
                c.con.push(Line {
                    name: format!("lb{j}"),
                    sense: 'G',
                    rhs: q(l),
                    coefs: Some(vec![(j, Q::from_integer(1.into()))]),
                    reason: String::new(),
                    refs: vec![],
                });
            }
            if u.is_finite() {
                c.gup[j] = Some(c.con.len());
                c.con.push(Line {
                    name: format!("ub{j}"),
                    sense: 'L',
                    rhs: q(u),
                    coefs: Some(vec![(j, Q::from_integer(1.into()))]),
                    reason: String::new(),
                    refs: vec![],
                });
            }
        }
        for i in 0..model.num_constrs() {
            let (l, u) = (model.rows[i].lb, model.rows[i].ub);
            let coefs: Vec<(usize, Q)> = c.rows[i].iter().map(|&(j, a)| (j, q(a))).collect();
            if l == u {
                c.row_eq[i] = true;
                c.row_ge[i] = Some(c.con.len());
                c.row_le[i] = Some(c.con.len());
                c.con.push(Line {
                    name: format!("r{i}"),
                    sense: 'E',
                    rhs: q(l),
                    coefs: Some(coefs),
                    reason: String::new(),
                    refs: vec![],
                });
                continue;
            }
            if l.is_finite() {
                c.row_ge[i] = Some(c.con.len());
                c.con.push(Line {
                    name: format!("r{i}g"),
                    sense: 'G',
                    rhs: q(l),
                    coefs: Some(coefs.clone()),
                    reason: String::new(),
                    refs: vec![],
                });
            }
            if u.is_finite() {
                c.row_le[i] = Some(c.con.len());
                c.con.push(Line {
                    name: format!("r{i}l"),
                    sense: 'L',
                    rhs: q(u),
                    coefs: Some(coefs),
                    reason: String::new(),
                    refs: vec![],
                });
            }
        }
        c
    }

    fn n(&self) -> usize {
        self.model.num_vars()
    }

    /// Index the next derivation will get.
    fn next_index(&self) -> usize {
        self.con.len() + self.der.len()
    }

    fn integral_objective(&self) -> bool {
        self.model.cols.iter().all(|c| c.obj == 0.0 || (c.integer && c.obj.fract() == 0.0))
    }

    fn certify_optimal(&mut self, x: &[f64]) -> Result<String, Error> {
        let sol = self.exact_solution(x)?;
        let n = self.n();
        let zq: Q = (0..n).map(|j| q(self.model.cols[j].obj) * &sol[j]).sum::<Q>() + q(self.model.obj_offset());
        let z = num_traits::ToPrimitive::to_f64(&zq).unwrap_or(f64::NAN);
        // internal (minimization) objective value and the target bound
        let zi = self.sign * (z - self.model.obj_offset());
        let integral = self.integral_objective();
        let target = if integral { zi - 1.0 + 1e-6 } else { zi - self.opts.mip_gap.max(1e-9) * zi.abs().max(1.0) };
        let lbs: Vec<f64> = self.data.lb[self.data.m..].to_vec();
        let ubs: Vec<f64> = self.data.ub[self.data.m..].to_vec();
        let root = self.bnb(lbs, ubs, &mut Vec::new(), &mut Vec::new(), Some(target), None)?;
        // the final constraint: OBJ >= bound (min) / OBJ <= bound (max), in
        // the model's objective (without the constant offset)
        let off = q(self.model.obj_offset());
        let mut proven_internal = q(target);
        let mut last = root;
        if integral {
            // round the internal bound up: OBJ >= ceil (min), <= floor (max)
            let up = q(target).ceil();
            let (sense, rhs) = self.objective_constraint(&up);
            let idx = self.next_index();
            self.der.push(Line {
                name: "round".into(),
                sense,
                rhs,
                coefs: None,
                reason: format!("rnd 1 {last} 1"),
                refs: vec![last],
            });
            last = idx;
            proven_internal = up;
        }
        let _ = last;
        // claim: model objective (with offset) in [lb, ub]
        let bound = if self.sign > 0.0 { proven_internal.clone() + &off } else { -proven_internal.clone() + &off };
        let (lb, ub) = if self.sign > 0.0 { (fmt(&bound), fmt(&zq)) } else { (fmt(&zq), fmt(&bound)) };
        Ok(self.render(&format!("range {lb} {ub}"), Some(&sol)))
    }

    fn certify_infeasible(&mut self) -> Result<String, Error> {
        let lbs: Vec<f64> = self.data.lb[self.data.m..].to_vec();
        let ubs: Vec<f64> = self.data.ub[self.data.m..].to_vec();
        self.bnb(lbs, ubs, &mut Vec::new(), &mut Vec::new(), None, None)?;
        Ok(self.render("infeas", None))
    }

    /// `(sense, rhs)` of the model-objective constraint equivalent to the
    /// internal bound `c_int x >= b` (model objective without offset).
    fn objective_constraint(&self, b: &Q) -> (char, Q) {
        if self.sign > 0.0 { ('G', b.clone()) } else { ('L', -b.clone()) }
    }

    /// An exactly feasible solution: the integers rounded and the
    /// continuous values read as decimals; if that misses a constraint
    /// exactly, the continuous part is re-solved exactly with the integers
    /// fixed.
    fn exact_solution(&self, x: &[f64]) -> Result<Vec<Q>, Error> {
        let n = self.n();
        let rounded: Vec<f64> = (0..n).map(|j| if self.model.cols[j].integer { x[j].round() } else { x[j] }).collect();
        let cand: Vec<Q> = rounded.iter().map(|&v| q(v)).collect();
        if self.exactly_feasible(&cand) {
            return Ok(cand);
        }
        let mut fixed = self.model.clone();
        for j in 0..n {
            if self.model.cols[j].integer {
                fixed.set_bounds(Var(j), rounded[j]);
            }
        }
        let o = Options { relax_integrality: true, mip_start: None, warm_start: None, progress: None, ..self.opts.clone() };
        if let ExactOutcome::Optimal(sol) = fixed.solve_exact(&o)? {
            let v = sol.values();
            if self.exactly_feasible(&v) {
                return Ok(v);
            }
        }
        Err(Error::Numerical("certificate: no exactly feasible version of the solution".into()))
    }

    /// Whether `x` satisfies every bound and row exactly (with the
    /// certificate's numbers).
    fn exactly_feasible(&self, x: &[Q]) -> bool {
        let bounds_ok = (0..self.n()).all(|j| {
            let (l, u) = self.model.bounds(Var(j));
            (!l.is_finite() || x[j] >= q(l)) && (!u.is_finite() || x[j] <= q(u))
        });
        bounds_ok
            && self.rows.iter().enumerate().all(|(i, row)| {
                let act: Q = row.iter().map(|&(j, a)| q(a) * &x[j]).sum();
                let (l, u) = (self.model.rows[i].lb, self.model.rows[i].ub);
                (!l.is_finite() || act >= q(l)) && (!u.is_finite() || act <= q(u))
            })
    }

    /// Certifying branch-and-bound on the node `[lb, ub]`; `asm_lo/asm_up`
    /// hold the branching assumptions on the path `(column, constraint
    /// index)`. With a `target` it derives `c_int x >= target`, else an
    /// absurdity (infeasibility). Returns the index of the derived
    /// constraint, valid under the path's assumptions.
    #[allow(clippy::too_many_arguments)]
    fn bnb(
        &mut self,
        lb: Vec<f64>,
        ub: Vec<f64>,
        asm_lo: &mut Vec<(usize, usize)>,
        asm_up: &mut Vec<(usize, usize)>,
        target: Option<f64>,
        basis: Option<Vec<St>>,
    ) -> Result<usize, Error> {
        self.stats.nodes += 1;
        if self.opts.node_limit.is_some_and(|l| self.stats.nodes > l) {
            return Err(Error::Unsupported("certificate: node limit reached".into()));
        }
        let r = solve_lp(&self.data, &self.params, Some((&lb, &ub)), basis.as_deref(), f64::INFINITY)?;
        let m = self.data.m;
        match r.status {
            LpStatus::Infeasible => return self.leaf_infeasible(&lb, &ub, asm_lo, asm_up, target),
            LpStatus::Optimal => {}
            _ => return Err(Error::Unsupported("certificate: node LP neither optimal nor infeasible".into())),
        }
        if let Some(t) = target
            && r.obj >= t - 1e-9 * (1.0 + t.abs())
        {
            // exact duals of the optimal basis (in the certificate's
            // numbers): basic columns then have exactly zero reduced cost
            self.stats.exact_lps += 1;
            let cost: Vec<Q> = self.model.cols.iter().map(|c| q(self.sign * c.obj)).collect();
            let cols: Vec<Vec<(usize, Q)>> =
                self.model.cols.iter().map(|c| c.coefs.iter().map(|&(i, a)| (i, q(a))).collect()).collect();
            if let Some(y) = exact_duals(m, &r.stat, &cols, &cost)
                && let Some(idx) = self.try_bound(&[y], &lb, &ub, asm_lo, asm_up, t)
            {
                return Ok(idx);
            }
        }
        // branching: strong branching on the most fractional candidates
        // (only the choice of column matters to the proof, which records
        // the branching itself)
        let x = r.x[m..].to_vec();
        let mut cands: Vec<(usize, f64)> = (0..self.n())
            .filter(|&j| self.model.cols[j].integer)
            .map(|j| (j, (x[j] - x[j].floor() - 0.5).abs()))
            .filter(|&(_, d)| d < 0.5 - 1e-6)
            .collect();
        cands.sort_by(|a, b| a.1.total_cmp(&b.1));
        let j = self.strong_branch(&cands, &x, &lb, &ub, &r.stat, r.obj, target);
        let Some(j) = j else {
            // integral LP solution below the target: the claimed bound is wrong
            return Err(Error::Numerical("certificate: an integral node beats the incumbent".into()));
        };
        let k = x[j].floor();
        let one = Q::from_integer(1.into());
        // left: x_j <= k
        let a_left = self.next_index();
        self.der.push(Line {
            name: format!("a{a_left}"),
            sense: 'L',
            rhs: q(k),
            coefs: Some(vec![(j, one.clone())]),
            reason: "asm".into(),
            refs: vec![],
        });
        let (mut lb2, mut ub2) = (lb.clone(), ub.clone());
        ub2[j] = k;
        asm_up.push((j, a_left));
        let left = self.bnb(lb.clone(), ub2, asm_lo, asm_up, target, Some(r.stat.clone()))?;
        asm_up.pop();
        // right: x_j >= k + 1
        let a_right = self.next_index();
        self.der.push(Line {
            name: format!("a{a_right}"),
            sense: 'G',
            rhs: q(k + 1.0),
            coefs: Some(vec![(j, one)]),
            reason: "asm".into(),
            refs: vec![],
        });
        lb2[j] = k + 1.0;
        asm_lo.push((j, a_right));
        let right = self.bnb(lb2, ub, asm_lo, asm_up, target, Some(r.stat.clone()))?;
        asm_lo.pop();
        // unsplit
        let idx = self.next_index();
        let (sense, rhs, coefs) = match target {
            Some(t) => {
                let (s, b) = self.objective_constraint(&q(t));
                (s, b, None)
            }
            None => ('G', Q::from_integer(1.into()), Some(vec![])),
        };
        self.der.push(Line {
            name: format!("u{idx}"),
            sense,
            rhs,
            coefs,
            reason: format!("uns {left} {a_left} {right} {a_right}"),
            refs: vec![left, a_left, right, a_right],
        });
        Ok(idx)
    }

    /// Strong branching over up to 10 candidates: the column whose two
    /// children raise the LP bound most (product score); a child that is
    /// infeasible or reaches the target scores as a large gain.
    #[allow(clippy::too_many_arguments)]
    fn strong_branch(
        &self,
        cands: &[(usize, f64)],
        x: &[f64],
        lb: &[f64],
        ub: &[f64],
        basis: &[St],
        z: f64,
        target: Option<f64>,
    ) -> Option<usize> {
        let first = cands.first()?.0;
        let params = LpParams { iteration_limit: 500, ..self.params.clone() };
        let big = target.map_or(1e6, |t| (t - z).abs().max(1e-6) * 10.0 + 1.0);
        let mut best = (f64::NEG_INFINITY, first);
        for &(j, _) in cands.iter().take(10) {
            let mut gain = [0.0f64; 2];
            for (k, up) in [false, true].into_iter().enumerate() {
                let (mut l2, mut u2) = (lb.to_vec(), ub.to_vec());
                if up {
                    l2[j] = x[j].ceil();
                } else {
                    u2[j] = x[j].floor();
                }
                gain[k] = match solve_lp(&self.data, &params, Some((&l2, &u2)), Some(basis), f64::INFINITY) {
                    Ok(c) if c.status == LpStatus::Infeasible => big,
                    Ok(c) if c.status == LpStatus::Optimal => {
                        if target.is_some_and(|t| c.obj >= t) {
                            big
                        } else {
                            (c.obj - z).max(0.0)
                        }
                    }
                    _ => 0.0,
                };
            }
            let score = gain[0].max(1e-6) * gain[1].max(1e-6);
            if score > best.0 {
                best = (score, j);
            }
        }
        Some(best.1)
    }

    /// The constraint index providing the node's lower (`upper = false`)
    /// or upper bound of column `j`: the latest assumption, else the
    /// global bound.
    fn bound_index(&self, j: usize, upper: bool, asm_lo: &[(usize, usize)], asm_up: &[(usize, usize)]) -> Option<usize> {
        let asm = if upper { asm_up } else { asm_lo };
        asm.iter().rev().find(|&&(k, _)| k == j).map(|&(_, i)| i).or(if upper { self.gup[j] } else { self.glo[j] })
    }

    /// Derive `t x >= beta` from row multipliers `y` (any values: the
    /// mismatch `t - A^T y` is absorbed by the node's bounds, exactly).
    /// Returns the lin pairs and beta, or `None` if a needed bound is
    /// missing.
    fn derive(&self, t: &[Q], y: &[Q], asm_lo: &[(usize, usize)], asm_up: &[(usize, usize)]) -> Option<(Vec<(usize, Q)>, Q)> {
        let n = self.n();
        let mut pairs: Vec<(usize, Q)> = Vec::new();
        let mut beta = Q::zero();
        let mut g: Vec<Q> = t.to_vec();
        for (i, yi) in y.iter().enumerate() {
            if yi.is_zero() {
                continue;
            }
            // ">=" side for y > 0, "<=" side for y < 0 (any for equalities)
            let idx = if self.row_eq[i] || yi.is_positive() { self.row_ge[i] } else { self.row_le[i] };
            let Some(idx) = idx else { continue }; // wrong-signed dual of a one-sided row: drop it
            beta += yi * &self.con[idx].rhs;
            for &(j, a) in &self.rows[i] {
                g[j] -= yi * q(a);
            }
            pairs.push((idx, yi.clone()));
        }
        for j in 0..n {
            if g[j].is_zero() {
                continue;
            }
            let idx = self.bound_index(j, g[j].is_negative(), asm_lo, asm_up)?;
            let b = self.line_rhs(idx);
            beta += &g[j] * b;
            pairs.push((idx, g[j].clone()));
        }
        Some((pairs, beta))
    }

    fn line_rhs(&self, idx: usize) -> &Q {
        if idx < self.con.len() { &self.con[idx].rhs } else { &self.der[idx - self.con.len()].rhs }
    }

    /// A leaf whose LP bound reaches the target: derive `OBJ >= target`.
    fn try_bound(
        &mut self,
        ys: &[Vec<Q>],
        _lb: &[f64],
        _ub: &[f64],
        asm_lo: &[(usize, usize)],
        asm_up: &[(usize, usize)],
        target: f64,
    ) -> Option<usize> {
        let t: Vec<Q> = self.model.cols.iter().map(|c| q(self.sign * c.obj)).collect();
        let tq = q(target);
        let best = ys
            .iter()
            .filter_map(|y| self.derive(&t, y, asm_lo, asm_up))
            .filter(|(_, b)| *b >= tq)
            .max_by(|a, b| a.1.cmp(&b.1))?;
        let (pairs, _) = best;
        // the combination yields c_int x >= beta; in the model's objective
        // (OBJ = c x), for maximization the multipliers are negated
        let flip = if self.sign > 0.0 { Q::from_integer(1.into()) } else { Q::from_integer((-1).into()) };
        let (sense, rhs) = self.objective_constraint(&tq);
        let idx = self.next_index();
        let mut reason = format!("lin {}", pairs.len());
        for (i, l) in &pairs {
            let _ = write!(reason, " {i} {}", fmt(&(l * &flip)));
        }
        self.der.push(Line {
            name: format!("b{idx}"),
            sense,
            rhs,
            coefs: None,
            reason,
            refs: pairs.iter().map(|p| p.0).collect(),
        });
        Some(idx)
    }

    /// An infeasible leaf: an absurdity `0 >= beta > 0`. The multipliers
    /// are the exact duals of an optimal basis of the node's *elastic* LP
    /// (every row may be violated at unit cost; its optimum is positive):
    /// they combine the rows into a Farkas proof whose mismatch lies on
    /// nonbasic columns only, which sit at finite bounds.
    fn leaf_infeasible(
        &mut self,
        lb: &[f64],
        ub: &[f64],
        asm_lo: &[(usize, usize)],
        asm_up: &[(usize, usize)],
        _target: Option<f64>,
    ) -> Result<usize, Error> {
        self.stats.exact_lps += 1;
        let (m, n) = (self.data.m, self.n());
        // elastic model: the node's columns (cost 0), then violation columns
        let mut e = Model::new(Sense::Minimize);
        for j in 0..n {
            e.add_var((lb[j], ub[j]), 0.0);
        }
        let mut cols: Vec<Vec<(usize, Q)>> =
            self.model.cols.iter().map(|c| c.coefs.iter().map(|&(i, a)| (i, q(a))).collect()).collect();
        let mut cost: Vec<Q> = vec![Q::zero(); n];
        let mut exprs: Vec<crate::LinExpr> = self.rows.iter().map(|row| row.iter().map(|&(j, a)| a * Var(j)).sum()).collect();
        for i in 0..m {
            let (l, u) = (self.model.rows[i].lb, self.model.rows[i].ub);
            for (dir, side) in [(1.0, l), (-1.0, u)] {
                if side.is_finite() {
                    let v = e.add_var(0.0.., 1.0);
                    exprs[i].add_term(v, dir);
                    cols.push(vec![(i, q(dir))]);
                    cost.push(Q::from_integer(1.into()));
                }
            }
        }
        for (i, ex) in exprs.into_iter().enumerate() {
            e.add_constr(ex, (self.model.rows[i].lb, self.model.rows[i].ub));
        }
        let ed = LpData::from_model(&e);
        let elb = ed.lb[ed.m..].to_vec();
        let eub = ed.ub[ed.m..].to_vec();
        let r = solve_lp(&ed, &self.params, Some((&elb, &eub)), None, f64::INFINITY)?;
        if r.status != LpStatus::Optimal {
            return Err(Error::Numerical("certificate: elastic LP of an infeasible node not solved".into()));
        }
        let Some(y) = exact_duals(m, &r.stat, &cols, &cost) else {
            return Err(Error::Numerical("certificate: singular basis".into()));
        };
        let zero: Vec<Q> = vec![Q::zero(); n];
        let Some((pairs, beta)) = self.derive(&zero, &y, asm_lo, asm_up).filter(|(_, b)| b.is_positive()) else {
            return Err(Error::Numerical("certificate: no Farkas proof for an infeasible node".into()));
        };
        let idx = self.next_index();
        let mut reason = format!("lin {}", pairs.len());
        for (i, l) in &pairs {
            let _ = write!(reason, " {i} {}", fmt(l));
        }
        self.der.push(Line {
            name: format!("f{idx}"),
            sense: 'G',
            rhs: beta,
            coefs: Some(vec![]),
            reason,
            refs: pairs.iter().map(|p| p.0).collect(),
        });
        Ok(idx)
    }

    fn render(&mut self, rtp: &str, sol: Option<&[Q]>) -> String {
        self.stats.derivations = self.der.len();
        let n = self.n();
        let mut s = String::new();
        let _ = writeln!(s, "% VIPR certificate written by feasible {}", env!("CARGO_PKG_VERSION"));
        let _ = writeln!(s, "VER 1.0");
        let _ = writeln!(s, "VAR {n}");
        for j in 0..n {
            let _ = writeln!(s, "x{j}");
        }
        let ints: Vec<usize> = (0..n).filter(|&j| self.model.cols[j].integer).collect();
        let _ = writeln!(s, "INT {}", ints.len());
        let _ = writeln!(s, "{}", ints.iter().map(|j| j.to_string()).collect::<Vec<_>>().join(" "));
        let obj: Vec<(usize, Q)> =
            (0..n).filter(|&j| self.model.cols[j].obj != 0.0).map(|j| (j, q(self.model.cols[j].obj))).collect();
        let _ = writeln!(s, "OBJ {}", if self.sign > 0.0 { "min" } else { "max" });
        let _ = writeln!(s, "{}", sparse(&obj));
        let nb = self.glo.iter().chain(&self.gup).filter(|b| b.is_some()).count();
        let _ = writeln!(s, "CON {} {nb}", self.con.len());
        for l in &self.con {
            let _ = writeln!(s, "{} {} {} {}", l.name, l.sense, fmt(&l.rhs), sparse(l.coefs.as_ref().unwrap()));
        }
        let _ = writeln!(s, "RTP {rtp}");
        match sol {
            Some(x) => {
                let nz: Vec<(usize, Q)> =
                    x.iter().enumerate().filter(|(_, v)| !v.is_zero()).map(|(j, v)| (j, v.clone())).collect();
                let _ = writeln!(s, "SOL 1\nbest {}", sparse(&nz));
            }
            None => {
                let _ = writeln!(s, "SOL 0");
            }
        }
        // last use of every constraint (the checker may drop it after that)
        let total = self.con.len() + self.der.len();
        let mut last = vec![-1i64; total];
        for (k, l) in self.der.iter().enumerate() {
            for &r in &l.refs {
                last[r] = (self.con.len() + k) as i64;
            }
        }
        let _ = writeln!(s, "DER {}", self.der.len());
        for (k, l) in self.der.iter().enumerate() {
            let lhs = match &l.coefs {
                None => "OBJ".to_string(),
                Some(c) => sparse(c),
            };
            let _ = writeln!(s, "{} {} {} {} {{ {} }} {}", l.name, l.sense, fmt(&l.rhs), lhs, l.reason, last[self.con.len() + k]);
        }
        s
    }
}

fn fmt(v: &Q) -> String {
    v.to_string()
}

fn sparse(c: &[(usize, Q)]) -> String {
    let mut s = c.len().to_string();
    for (j, v) in c {
        let _ = write!(s, " {j} {}", fmt(v));
    }
    s
}

/// Exact duals `y` of a basis (`stat`: rows first, then columns): `y_i = 0`
/// for basic rows and `sum_i a_ij y_i = c_j` for basic columns, solved in
/// rational arithmetic (dense elimination; the certified models are small).
/// `None` if the basis is singular in exact arithmetic.
fn exact_duals(m: usize, stat: &[St], cols: &[Vec<(usize, Q)>], cost: &[Q]) -> Option<Vec<Q>> {
    // equations: rows of an m x (m + 1) matrix [M | rhs]
    let mut eqs: Vec<Vec<Q>> = Vec::with_capacity(m);
    for (k, st) in stat.iter().enumerate() {
        if *st != St::Basic {
            continue;
        }
        let mut row = vec![Q::zero(); m + 1];
        if k < m {
            row[k] = Q::from_integer(1.into());
        } else {
            for (i, a) in &cols[k - m] {
                row[*i] += a;
            }
            row[m] = cost[k - m].clone();
        }
        eqs.push(row);
    }
    if eqs.len() != m {
        return None;
    }
    // Gauss-Jordan elimination
    for c in 0..m {
        let p = (c..m).find(|&r| !eqs[r][c].is_zero())?;
        eqs.swap(c, p);
        let piv = eqs[c][c].clone();
        for v in eqs[c].iter_mut() {
            *v /= &piv;
        }
        let pivot_row = eqs[c].clone();
        for (r, row) in eqs.iter_mut().enumerate() {
            if r != c && !row[c].is_zero() {
                let f = row[c].clone();
                for (v, pv) in row.iter_mut().zip(&pivot_row) {
                    if !pv.is_zero() {
                        *v -= &f * pv;
                    }
                }
            }
        }
    }
    Some(eqs.into_iter().map(|row| row[m].clone()).collect())
}
