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
use num_traits::{One, Signed, Zero};

use crate::lpdata::LpData;
use crate::model::{Model, Sense, Var};
use crate::simplex::{LpParams, LpStatus, solve_lp};
use crate::solution::{BasisStatus as St, Error, Options, Outcome};

use super::ExactOutcome;

type Q = BigRational;

/// Maximum rounds of certified cuts at the root of the certifying search
/// (they stop earlier once a round improves the bound by less than 0.1% of
/// the progress so far).
const CUT_ROUNDS: usize = 40;

/// A model number as the exact rational it was written as: the shortest
/// decimal that rounds to the `f64` (0.9 is 9/10, not the binary value
/// nearest to it, so decimal data keeps its exact solutions).
fn q(v: f64) -> Q {
    assert!(v.is_finite(), "certificate: non-finite number");
    if v.fract() == 0.0 && v.abs() < 9e15 {
        return Q::from_integer((v as i64).into());
    }
    let s = format!("{v}");
    let (neg, s) = s.strip_prefix('-').map_or((false, s.as_str()), |r| (true, r));
    let (int, frac) = s.split_once('.').unwrap_or((s, ""));
    let digits: num_bigint::BigInt = format!("{int}{frac}").parse().expect("decimal digits");
    let den = num_bigint::BigInt::from(10u32).pow(frac.len() as u32);
    let r = Q::new(digits, den);
    if neg { -r } else { r }
}

/// The branchings of a search by the solver restricted to steps a
/// certificate can follow: no presolve (the columns stay the model's),
/// symmetry handling or restarts, one thread, started from the solution.
/// Limited to ten times the first solve (plus 30 s) and the deadline; a
/// search stopped early still guides the certificate where it got to.
fn record_tree(
    model: &Model,
    opts: &Options,
    outcome: &Outcome,
    solve_time: std::time::Duration,
    deadline: Option<std::time::Instant>,
) -> std::collections::HashMap<u64, (usize, f64, u64, u64)> {
    if !model.has_integers() {
        return Default::default();
    }
    let tree = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut limit = 10 * solve_time + std::time::Duration::from_secs(30);
    if let Some(d) = deadline {
        limit = limit.min(d.saturating_duration_since(std::time::Instant::now()));
    }
    let o = Options {
        presolve: false,
        symmetry: false,
        concurrent: false,
        threads: 1,
        verbose: false,
        progress: None,
        warm_start: None,
        time_limit: Some(limit),
        mip_start: match outcome {
            Outcome::Optimal(sol) => Some(sol.values().to_vec()),
            _ => None,
        },
        internal: crate::solution::Internal { restart_depth: u8::MAX, tree: Some(tree.clone()), ..opts.internal.clone() },
        ..opts.clone()
    };
    let _ = model.solve(&o);
    let splits = std::mem::take(&mut *tree.lock().unwrap());
    if opts.verbose {
        eprintln!("certificate: the solver's search recorded {} splits", splits.len());
    }
    splits.into_iter().map(|b| (b.node, (b.col, b.k, b.down, b.up))).collect()
}

/// Sends written bytes to the caller's thread (see `write_certificate`).
struct Chunks(std::sync::mpsc::SyncSender<Vec<u8>>);

impl Write for Chunks {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.send(buf.to_vec()).map_err(|_| std::io::Error::other("certificate receiver gone"))?;
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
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
    /// The proof is a separate branch-and-bound (with certified root cuts),
    /// so it can take much longer than the solve itself on hard models.
    /// `opts.time_limit` bounds the solve and the proof together,
    /// `opts.node_limit` the proof's nodes, and `opts.interrupt` stops it;
    /// a proof that stops early returns an error and writes nothing.
    pub fn write_certificate(&self, opts: &Options, mut out: impl Write) -> Result<(Outcome, CertificateStats), Error> {
        let started = std::time::Instant::now();
        let outcome = self.solve(opts)?;
        let solve_time = started.elapsed();
        // the certifying search recurses once per tree level: a big stack;
        // the certificate streams back in chunks (it can be gigabytes)
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(8);
        let stats = std::thread::scope(|s| {
            let worker = std::thread::Builder::new()
                .stack_size(1 << 30)
                .spawn_scoped(s, || {
                    let mut c = Certifier::new(self, opts);
                    // a safety cap on the root cut rounds (their progress
                    // decides when they stop; certifying a cut costs two
                    // LPs, so a round can take seconds)
                    c.cut_budget = (2 * solve_time).max(std::time::Duration::from_secs(300));
                    c.deadline = opts.time_limit.map(|t| started + t);
                    c.tree = record_tree(self, opts, &outcome, solve_time, c.deadline);
                    let mut w = std::io::BufWriter::with_capacity(1 << 20, Chunks(tx));
                    match &outcome {
                        Outcome::Optimal(sol) => c.certify_optimal(sol.values(), &mut w)?,
                        Outcome::Infeasible => c.certify_infeasible(&mut w)?,
                        _ => return Err(Error::Unsupported("certificates need an optimal or infeasible result".into())),
                    };
                    w.flush()?;
                    Ok(c.stats)
                })
                .expect("spawn certifier");
            let mut written: std::io::Result<()> = Ok(());
            for chunk in rx {
                if written.is_ok() {
                    written = out.write_all(&chunk);
                }
            }
            let stats = worker.join().expect("certifier panicked")?;
            written.and_then(|()| out.flush())?;
            Ok::<_, Error>(stats)
        })?;
        Ok((outcome, stats))
    }
}

struct Certifier<'a> {
    model: &'a Model,
    /// The model with the certified cuts as extra rows (LPs are solved on
    /// it; `rows`, `row_ge`, ... cover its rows).
    work: Model,
    opts: &'a Options,
    data: LpData,
    params: LpParams,
    rows: Vec<Vec<(usize, f64)>>,
    /// `rows` in the certificate's numbers (converted once).
    rows_q: Vec<Vec<(usize, Q)>>,
    /// Internal objective `sign * c` in the certificate's numbers (converted once).
    cost_q: Vec<Q>,
    /// Number of original bound constraints at the start of `con`.
    num_con_bounds: usize,
    /// Fast path of `derive`: the rows and objective scaled by a common
    /// denominator `scale` to 128-bit integers (`None` if they do not fit).
    ints: Option<IntRows>,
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
    /// Pseudocosts (gain per unit of change, down/up) and their counts.
    pc_sum: Vec<[f64; 2]>,
    pc_cnt: Vec<[u32; 2]>,
    /// The elastic LP of `leaf_infeasible` for the current rows (built on
    /// first use) and its columns' bounds past the model's.
    elastic: Option<(LpData, Vec<f64>, Vec<f64>)>,
    /// The working model's columns in exact numbers (built on first use).
    cols_q: Option<std::rc::Rc<Vec<Vec<(usize, Q)>>>>,
    /// The current cut round's LP basis (warm start of the split LPs).
    round_basis: Option<Vec<St>>,
    /// Time budget of the root cut rounds.
    cut_budget: std::time::Duration,
    /// End of `opts.time_limit` (counted from the start of the solve).
    deadline: Option<std::time::Instant>,
    /// The solver's recorded splits by node id: `(column, k, down, up)`.
    tree: std::collections::HashMap<u64, (usize, f64, u64, u64)>,
    /// A simplex engine on `data` kept across the search's LPs (warm
    /// starts reuse its factorization; built on first use).
    eng: Option<crate::engine::Engine<'static, crate::lu::LuFactor>>,
}

/// See `Certifier::objective_lattice`: `w` the integer coefficients, `row`
/// the defining equality `(constraint index, multiplier, rhs)`.
struct Lattice {
    step: Q,
    w: Vec<(usize, Q)>,
    row: Option<(usize, Q, Q)>,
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
        let sign = if model.sense() == Sense::Maximize { -1.0 } else { 1.0 };
        let cost_q: Vec<Q> = model.cols.iter().map(|c| q(sign * c.obj)).collect();
        let mut c = Certifier {
            model,
            work: model.clone(),
            opts,
            data: LpData::from_model(model),
            params: LpParams { threads: 1, ..LpParams::default() },
            rows_q: rows.iter().map(|r| r.iter().map(|&(j, a)| (j, q(a))).collect()).collect(),
            cost_q,
            num_con_bounds: 0,
            ints: None,
            rows,
            glo: vec![None; n],
            gup: vec![None; n],
            row_ge: vec![None; model.num_constrs()],
            row_le: vec![None; model.num_constrs()],
            row_eq: vec![false; model.num_constrs()],
            con: Vec::new(),
            der: Vec::new(),
            sign,
            stats: CertificateStats::default(),
            pc_sum: vec![[0.0; 2]; n],
            pc_cnt: vec![[0; 2]; n],
            elastic: None,
            cols_q: None,
            round_basis: None,
            cut_budget: std::time::Duration::from_secs(1),
            deadline: None,
            tree: Default::default(),
            eng: None,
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
        c.num_con_bounds = c.con.len();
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
        c.ints = IntRows::new(&c.rows_q, model);
        c
    }

    fn n(&self) -> usize {
        self.model.num_vars()
    }

    /// The working model's columns in the certificate's numbers.
    /// An LP of the search on the working model: `node_lp` re-solves on
    /// the kept engine, falling back to a fresh solve on numerical trouble.
    fn node_lp(&mut self, lb: &[f64], ub: &[f64], basis: Option<&[St]>, limit: u64) -> Result<crate::simplex::LpResult, Error> {
        use crate::engine::Stop;
        let eng = self.eng.get_or_insert_with(|| {
            let data = std::sync::Arc::new(self.data.clone());
            crate::engine::Engine::new(data, &self.params, crate::lu::LuFactor::new(), Some((lb, ub)), basis)
        });
        match eng.resolve(lb, ub, basis, f64::INFINITY, limit) {
            Ok(status) => Ok(eng.result(status)),
            Err(Stop::IterationLimit) => Ok(eng.result(LpStatus::IterationLimit)),
            Err(Stop::TimeLimit) => Ok(eng.result(LpStatus::TimeLimit)),
            Err(Stop::Numerical) => {
                self.eng = None;
                let params = LpParams { iteration_limit: limit, ..self.params.clone() };
                solve_lp(&self.data, &params, Some((lb, ub)), basis, f64::INFINITY)
            }
        }
    }

    fn work_cols(&mut self) -> std::rc::Rc<Vec<Vec<(usize, Q)>>> {
        let work = &self.work;
        self.cols_q
            .get_or_insert_with(|| {
                std::rc::Rc::new(work.cols.iter().map(|c| c.coefs.iter().map(|&(i, a)| (i, q(a))).collect()).collect())
            })
            .clone()
    }

    /// Rounds of certified GMI cuts at the root: each cut comes from the
    /// split `x_j <= k | x_j >= k + 1` of a fractional basic column; on each
    /// side the LP `min alpha x` (with the side's bound) proves
    /// `alpha x >= beta_side` (or the side is infeasible), and unsplitting
    /// gives `alpha x >= min(beta)` without assumptions: exactly valid
    /// whatever the floating-point cut's accuracy. Certified cuts become
    /// rows of the working model.
    /// Coefficient tightening as cuts: in a row `r(x) + c_y y <= b` with a
    /// binary `y` and `c_y < 0` whose rest is at most `M = max r(x) < b -
    /// c_y`, the coefficient can be `b - M`: `r(x) + (b - M) y <= b` (both
    /// sides of the split on `y` hold it). Violated ones, as `>=` cuts.
    fn big_m_cuts(&self, x: &[f64], lb: &[f64], ub: &[f64]) -> Vec<(crate::cuts::Cut, usize)> {
        let mut cuts: Vec<(crate::cuts::Cut, usize)> =
            self.big_m_rows(Some(x), lb, ub).into_iter().map(|(c, y, _, _)| (c, y)).collect();
        cuts.sort_by(|a, b| b.0.efficacy.total_cmp(&a.0.efficacy));
        cuts.truncate(200);
        cuts
    }

    /// The tightenings of `big_m_cuts` (all of them without `x`, else the
    /// violated ones), with their binary, row and side (`1` for `<=`).
    fn big_m_rows(&self, x: Option<&[f64]>, lb: &[f64], ub: &[f64]) -> Vec<(crate::cuts::Cut, usize, usize, f64)> {
        let mut cuts = Vec::new();
        for i in 0..self.model.num_constrs() {
            let (rl, ru) = (self.work.rows[i].lb, self.work.rows[i].ub);
            for (sign, b) in [(1.0, ru), (-1.0, -rl)] {
                if !b.is_finite() {
                    continue;
                }
                let row: Vec<(usize, f64)> = self.rows[i].iter().map(|&(j, a)| (j, sign * a)).collect();
                let maxc = |j: usize, a: f64| if a > 0.0 { a * ub[j] } else { a * lb[j] };
                let total: f64 = row.iter().map(|&(j, a)| maxc(j, a)).sum();
                if !total.is_finite() {
                    continue;
                }
                for &(y, cy) in &row {
                    let binary = self.model.cols[y].integer && lb[y] == 0.0 && ub[y] == 1.0;
                    if !binary || cy >= 0.0 {
                        continue;
                    }
                    let m = total - maxc(y, cy);
                    let tol = 1e-6 * (1.0 + b.abs());
                    if !(m < b - cy - tol && m > b + tol) {
                        continue;
                    }
                    let cy2 = b - m;
                    let act: f64 =
                        x.map_or(f64::INFINITY, |x| row.iter().map(|&(j, a)| if j == y { cy2 * x[j] } else { a * x[j] }).sum());
                    if act <= b + 1e-6 * (1.0 + b.abs()) {
                        continue;
                    }
                    let coefs: Vec<(usize, f64)> = row.iter().map(|&(j, a)| (j, if j == y { -cy2 } else { -a })).collect();
                    let norm = coefs.iter().map(|c| c.1 * c.1).sum::<f64>().sqrt();
                    cuts.push((crate::cuts::Cut { coefs, rhs: -b, efficacy: (act - b) / norm, split: None }, y, i, sign));
                }
            }
        }
        cuts
    }

    /// Presolve-style coefficient tightening, certified: each big-M row
    /// `r(x) + c_y y <= b` that can be tightened (see `big_m_cuts`) is
    /// proven in its tightened form by the split on `y` and replaces the
    /// row in the working model (one tightening per row and side; rows
    /// with both sides finite are left alone).
    fn tighten_rows(&mut self) -> Result<(), Error> {
        let lb: Vec<f64> = self.data.lb[self.data.m..].to_vec();
        let ub: Vec<f64> = self.data.ub[self.data.m..].to_vec();
        let mut done = vec![false; self.model.num_constrs()];
        // Defer row mutations until after all splits are certified so `ints`,
        // `data`, `rows_q`, `row_le`/`row_ge`, and caches stay consistent
        // throughout the loop.
        let mut pending: Vec<(usize, usize, f64, f64, usize, Q)> = Vec::new();
        for (cut, y, i, sign) in self.big_m_rows(None, &lb, &ub) {
            let (rl, ru) = (self.work.rows[i].lb, self.work.rows[i].ub);
            if done[i] || (rl.is_finite() && ru.is_finite()) {
                continue;
            }
            let Some((idx, beta)) = self.certify_split(&cut.coefs, &[(y, 1.0)], 0.0, &lb, &ub)? else { continue };
            done[i] = true;
            // the row becomes sign * (-alpha) x <= -beta: only y's
            // coefficient changes (the rest of alpha is the row's)
            let cy = -sign * cut.coefs.iter().find(|e| e.0 == y).expect("y in the cut").1;
            pending.push((i, y, sign, cy, idx, beta));
        }
        if !pending.is_empty() {
            for (i, y, sign, cy, idx, beta) in pending {
                let beta_f = num_traits::ToPrimitive::to_f64(&beta).unwrap_or(f64::NEG_INFINITY);
                for e in &mut self.work.cols[y].coefs {
                    if e.0 == i {
                        e.1 = cy;
                    }
                }
                for e in &mut self.rows[i] {
                    if e.0 == y {
                        e.1 = cy;
                    }
                }
                for e in &mut self.rows_q[i] {
                    if e.0 == y {
                        e.1 = q(cy);
                    }
                }
                // (the LP side a hair looser than the exact one)
                let side = -beta_f + 1e-9 * (1.0 + beta_f.abs());
                if sign > 0.0 {
                    // the "<=" form with the row's coefficients: -alpha x <= -beta
                    let le = self.next_index();
                    self.der.push(Line {
                        name: format!("ct{le}"),
                        sense: 'L',
                        rhs: -beta,
                        coefs: Some(self.rows_q[i].clone()),
                        reason: format!("lin 1 {idx} -1"),
                        refs: vec![idx],
                    });
                    self.work.rows[i].ub = side;
                    self.row_le[i] = Some(le);
                } else {
                    self.work.rows[i].lb = -side;
                    self.row_ge[i] = Some(idx);
                }
            }
            self.ints = IntRows::new(&self.rows_q, self.model);
            self.data = LpData::from_model(&self.work);
            self.invalidate();
        }
        Ok(())
    }

    /// Domain propagation on the original rows: whenever a row and the
    /// other columns' bounds imply a tighter bound for a column (or one
    /// where it has none), the bound is derived exactly (a `lin`
    /// combination of the row and those bounds, rounded for integer
    /// columns) and replaces the column's bound in the working model.
    /// Tight bounds strengthen the LPs and the cuts, and give float duals'
    /// tiny mismatches a bound to be absorbed by.
    fn propagate_bounds(&mut self) {
        let n = self.n();
        let m0 = self.model.num_constrs();
        let mut lo: Vec<f64> = self.work.cols.iter().map(|c| c.lb).collect();
        let mut up: Vec<f64> = self.work.cols.iter().map(|c| c.ub).collect();
        let mut changed_any = false;
        for _pass in 0..10 {
            let mut changed = false;
            for i in 0..m0 {
                let (rl, ru) = (self.work.rows[i].lb, self.work.rows[i].ub);
                let row = self.rows[i].clone();
                // activity bounds: finite part and number of infinite terms
                let (mut mn, mut mn_inf, mut mx, mut mx_inf) = (0.0, 0, 0.0, 0);
                let cmin = |j: usize, a: f64, lo: &[f64], up: &[f64]| if a > 0.0 { a * lo[j] } else { a * up[j] };
                let cmax = |j: usize, a: f64, lo: &[f64], up: &[f64]| if a > 0.0 { a * up[j] } else { a * lo[j] };
                for &(j, a) in &row {
                    let (c1, c2) = (cmin(j, a, &lo, &up), cmax(j, a, &lo, &up));
                    if c1.is_finite() {
                        mn += c1
                    } else {
                        mn_inf += 1
                    }
                    if c2.is_finite() { mx += c2 } else { mx_inf += 1 }
                }
                for &(j, a) in &row {
                    // a x_j <= ru - min(rest), a x_j >= rl - max(rest)
                    let (c1, c2) = (cmin(j, a, &lo, &up), cmax(j, a, &lo, &up));
                    let rest_min = match (c1.is_finite(), mn_inf) {
                        (true, 0) => Some(mn - c1),
                        (false, 1) => Some(mn),
                        _ => None,
                    };
                    let rest_max = match (c2.is_finite(), mx_inf) {
                        (true, 0) => Some(mx - c2),
                        (false, 1) => Some(mx),
                        _ => None,
                    };
                    let mut cands: Vec<(bool, f64)> = Vec::new();
                    if let (true, Some(r)) = (ru.is_finite(), rest_min) {
                        cands.push((a > 0.0, (ru - r) / a));
                    }
                    if let (true, Some(r)) = (rl.is_finite(), rest_max) {
                        cands.push((a < 0.0, (rl - r) / a));
                    }
                    for (upper, v) in cands {
                        let int = self.model.cols[j].integer;
                        let cur = if upper { up[j] } else { lo[j] };
                        let v = if !int {
                            v
                        } else if upper {
                            (v + 1e-6).floor()
                        } else {
                            (v - 1e-6).ceil()
                        };
                        // a clear improvement (continuous: 0.1% of the
                        // value), not crossing the other bound
                        let gain = if upper { cur - v } else { v - cur };
                        let need = if int { 0.5 } else { 1e-3 * v.abs().max(1.0) };
                        let other = if upper { lo[j] } else { up[j] };
                        if !(gain > need) || (upper && v < other - 1e-9) || (!upper && v > other + 1e-9) {
                            continue;
                        }
                        if let Some(b) = self.derive_bound(i, j, a, upper) {
                            if (upper && b < lo[j]) || (!upper && b > up[j]) {
                                continue;
                            }
                            if upper {
                                up[j] = b
                            } else {
                                lo[j] = b
                            }
                            changed = true;
                        }
                    }
                }
            }
            changed_any |= changed;
            if !changed {
                break;
            }
        }
        if self.opts.verbose {
            let tightened = (0..n).filter(|&j| lo[j] > self.work.cols[j].lb || up[j] < self.work.cols[j].ub).count();
            eprintln!("certificate: propagation tightened {tightened} columns' bounds");
        }
        if changed_any {
            for j in 0..n {
                if lo[j] <= up[j] {
                    self.work.set_bounds(Var(j), (lo[j], up[j]));
                }
            }
            self.data = LpData::from_model(&self.work);
            self.invalidate();
        }
    }

    /// Derive the bound of column `j` implied by row `i` (coefficient `a`)
    /// and the other columns' bounds (rounded for an integer column);
    /// records it as the column's bound and returns it as a float no
    /// tighter than the exact value. `None` if a needed bound is missing.
    fn derive_bound(&mut self, i: usize, j: usize, a: f64, upper: bool) -> Option<f64> {
        let one = Q::one();
        let n = self.n();
        // t = -e_j (upper: -x_j >= beta) or e_j (lower), y_i = t_j / a
        let mut t = vec![Q::zero(); n];
        t[j] = if upper { -one.clone() } else { one.clone() };
        let mut y = vec![Q::zero(); i + 1];
        y[i] = &t[j] / q(a);
        let (pairs, beta) = self.derive(&t, &y, &[], &[])?;
        // upper: -x_j >= beta, written as x_j <= -beta with the multipliers
        // negated (a "<=" combination)
        let (sense, mut rhs) = if upper { ('L', -beta) } else { ('G', beta) };
        let idx = self.next_index();
        let mut reason = format!("lin {}", pairs.len());
        for (k, l) in &pairs {
            let _ = if upper { write!(reason, " {k} {}", fmt(&-l)) } else { write!(reason, " {k} {}", fmt(l)) };
        }
        self.der.push(Line {
            name: format!("ib{idx}"),
            sense,
            rhs: rhs.clone(),
            coefs: Some(vec![(j, one.clone())]),
            reason,
            refs: pairs.iter().map(|p| p.0).collect(),
        });
        let mut last = idx;
        if self.model.cols[j].integer && !rhs.is_integer() {
            rhs = if upper { rhs.floor() } else { rhs.ceil() };
            last = self.next_index();
            self.der.push(Line {
                name: format!("ibr{last}"),
                sense,
                rhs: rhs.clone(),
                coefs: Some(vec![(j, one)]),
                reason: format!("rnd 1 {idx} 1"),
                refs: vec![idx],
            });
        }
        let current = if upper { self.gup[j] } else { self.glo[j] };
        if current.is_some_and(|c| if upper { self.line_rhs(c) <= &rhs } else { self.line_rhs(c) >= &rhs }) {
            return None; // (round-off: no better than the bound in place)
        }
        if upper {
            self.gup[j] = Some(last)
        } else {
            self.glo[j] = Some(last)
        }
        let f = num_traits::ToPrimitive::to_f64(&rhs)?;
        // (a float no tighter than the exact bound)
        let slack = if rhs.is_integer() { 0.0 } else { 1e-9 * (1.0 + f.abs()) };
        Some(if upper { f + slack } else { f - slack })
    }

    fn root_cuts(&mut self, rounds: usize, target: Option<f64>) -> Result<(), Error> {
        let started = std::time::Instant::now();
        if !self.model.has_integers() {
            return Ok(());
        }
        let is_int: Vec<bool> = self.model.cols.iter().map(|c| c.integer).collect();
        let mut last_obj = f64::NEG_INFINITY;
        let mut first_obj = f64::NEG_INFINITY;
        let mut weak = 0;
        // rounds each row has not been binding
        let mut age: Vec<u32> = Vec::new();
        // network structure for cutset cuts (original rows, current bounds)
        let multi = crate::cuts::MultiNetwork::from_model(self.model, &self.data.lb[self.data.m..]);
        for round in 0..rounds {
            let lb: Vec<f64> = self.data.lb[self.data.m..].to_vec();
            let ub: Vec<f64> = self.data.ub[self.data.m..].to_vec();
            // (numerical trouble just ends the cut rounds)
            let mut r = match solve_lp(&self.data, &self.params, Some((&lb, &ub)), None, f64::INFINITY) {
                Ok(r) if r.status == LpStatus::Optimal => r,
                r => {
                    if self.opts.verbose {
                        eprintln!("certificate: cut rounds end: LP {:?}", r.map(|r| r.status));
                    }
                    break;
                }
            };
            // stop when the bound stops moving, after 3 weak rounds in a row
            // (each gaining under 5% of the gap to the target, or 0.1% of
            // the progress so far without one), or out of time
            let weak_round = first_obj.is_finite()
                && match target {
                    Some(t) => r.obj - last_obj < 5e-2 * (t - first_obj).max(0.0),
                    None => r.obj - last_obj < 1e-3 * (r.obj - first_obj),
                };
            weak = if weak_round { weak + 1 } else { 0 };
            if r.obj <= last_obj + 1e-7 * (1.0 + r.obj.abs())
                || weak >= 3
                || target.is_some_and(|t| r.obj >= t)
                || started.elapsed() > self.cut_budget
            {
                if self.opts.verbose {
                    let why = if target.is_some_and(|t| r.obj >= t) {
                        "reaches the target"
                    } else if started.elapsed() > self.cut_budget {
                        "out of time"
                    } else {
                        "stalls"
                    };
                    eprintln!("certificate: cut rounds end: LP bound {:.6} {why}", r.obj);
                }
                break;
            }
            if !first_obj.is_finite() {
                first_obj = r.obj;
            }
            last_obj = r.obj;
            // cut rows whose slack is basic do not bind: drop them from the
            // LP (their derivations stay in the certificate); the basis
            // stays optimal without them
            // (after 3 rounds in a row without binding)
            let m0 = self.model.num_constrs();
            age.resize(self.data.m, 0);
            for (i, a) in age.iter_mut().enumerate() {
                *a = if r.stat[i] == St::Basic { *a + 1 } else { 0 };
            }
            let keep: Vec<bool> = (0..self.data.m).map(|i| i < m0 || age[i] < 3).collect();
            if keep.iter().any(|k| !k) {
                retain_mask(&mut age, &keep);
                // (rows come first in the LP's vectors; every column is kept)
                let all: Vec<bool> = keep.iter().copied().chain(std::iter::repeat_n(true, self.n())).collect();
                retain_mask(&mut r.stat, &all);
                retain_mask(&mut r.x, &all);
                self.drop_rows(&keep);
            }
            let m = self.data.m;
            let x: Vec<f64> = r.x[m..].to_vec();
            self.round_basis = Some(r.stat.clone());
            let cuts = {
                let mut eng = crate::engine::Engine::new(
                    &self.data,
                    &self.params,
                    crate::lu::LuFactor::new(),
                    Some((&lb, &ub)),
                    Some(&r.stat),
                );
                eng.init_tableau();
                crate::cuts::gmi_splits_from_engine(&mut eng, &self.data, &self.data.lb, &self.data.ub, &is_int, &x, 100)
            };
            // certified against this round's model, added after the round
            // implied bound cuts split on their binary (at 0 | 1)
            let lbm: Vec<f64> = lb.clone();
            let ubm: Vec<f64> = ub.clone();
            let n_gmi = cuts.len();
            // (cut, split pi x <= k | >= k + 1)
            let cuts: Vec<(crate::cuts::Cut, Vec<(usize, f64)>, f64)> = cuts
                .into_iter()
                .map(|(mut c, j)| match c.split.take() {
                    Some((pi, k)) => (c, pi, k),
                    None => (c, vec![(j, 1.0)], x[j].floor()),
                })
                .chain(
                    crate::cuts::implied_bound_cuts_with_split(&self.work, &x, &lbm, &ubm, 100)
                        .into_iter()
                        .map(|(c, z)| (c, vec![(z, 1.0)], 0.0)),
                )
                .chain(self.big_m_cuts(&x, &lbm, &ubm).into_iter().map(|(c, y)| (c, vec![(y, 1.0)], 0.0)))
                .chain(
                    crate::cuts::mir_cuts(&self.work, &x, &lbm, &ubm, 150)
                        .into_iter()
                        .chain(
                            multi
                                .as_ref()
                                .map_or_else(Vec::new, |net| crate::cuts::cutset_mir_cuts(net, &x, &lbm, &ubm, &is_int, 100)),
                        )
                        .filter_map(|mut c| {
                            let (pi, k) = c.split.take()?;
                            Some((c, pi, k))
                        }),
                )
                .collect();
            let mut pending: Vec<(Vec<(usize, f64)>, usize, f64)> = Vec::new();
            let (tried, mut general) = (cuts.len(), 0);
            for (cut, pi, k) in cuts {
                let Some((idx, rhs)) = self.certify_split(&cut.coefs, &pi, k, &lb, &ub)? else { continue };
                // keep only cuts that still cut off the LP point
                let act: f64 = cut.coefs.iter().map(|&(jj, a)| a * x[jj]).sum();
                let rhs_f = num_traits::ToPrimitive::to_f64(&rhs).unwrap_or(f64::NEG_INFINITY);
                if rhs_f <= act + 1e-6 * (1.0 + act.abs()) {
                    continue;
                }
                general += usize::from(pi.len() > 1);
                pending.push((cut.coefs, idx, rhs_f));
            }
            if self.opts.verbose {
                eprintln!(
                    "certificate: cut round {round}: LP bound {:.6}, {} of {tried} cuts certified ({n_gmi} GMI tried, {general} on general splits)",
                    r.obj,
                    pending.len()
                );
            }
            if pending.is_empty() {
                break;
            }
            for (coefs, idx, rhs_f) in pending {
                // the LP row gets a bound just below the exact one (weaker is
                // safe); proofs refer to the exact derived constraint
                let e: crate::LinExpr = coefs.iter().map(|&(jj, a)| a * Var(jj)).sum();
                self.work.add_constr(e, (rhs_f - 1e-9 * (1.0 + rhs_f.abs()), f64::INFINITY));
                self.rows_q.push(coefs.iter().map(|&(j, a)| (j, q(a))).collect());
                self.rows.push(coefs);
                self.ints_push_last();
                self.row_ge.push(Some(idx));
                self.row_le.push(None);
                self.row_eq.push(false);
            }
            self.data = LpData::from_model(&self.work);
            self.invalidate();
        }
        self.round_basis = None;
        Ok(())
    }

    /// Certify `alpha x >= beta` from the split of column `j` at `k` (see
    /// `root_cuts`); returns the derived constraint and its exact `beta`.
    /// The split is `pi x <= k | pi x >= k + 1` (integer `pi` on integer
    /// columns, integer `k`): a single column is split by its bounds,
    /// anything else by a temporary row of the working model.
    fn certify_split(
        &mut self,
        alpha: &[(usize, f64)],
        pi: &[(usize, f64)],
        k: f64,
        lb: &[f64],
        ub: &[f64],
    ) -> Result<Option<(usize, Q)>, Error> {
        if !k.is_finite() || pi.iter().any(|&(j, p)| !self.model.cols[j].integer || p.fract() != 0.0) || k.fract() != 0.0 {
            return Ok(None);
        }
        let unit = match pi {
            [(j, p)] if *p == 1.0 => Some(*j),
            _ => None,
        };
        let coefs: Vec<(usize, Q)> = alpha.iter().map(|&(jj, a)| (jj, q(a))).collect();
        let mut t = vec![Q::zero(); self.n()];
        for (jj, a) in &coefs {
            t[*jj] = a.clone();
        }
        // per side: (derived constraint, assumption, proven beta or None if
        // the side is infeasible)
        let mut sides: Vec<(usize, usize, Option<Q>)> = Vec::new();
        for up in [false, true] {
            let a_idx = self.next_index();
            let (sense, rhs) = if up { ('G', q(k + 1.0)) } else { ('L', q(k)) };
            self.der.push(Line {
                name: format!("s{a_idx}"),
                sense,
                rhs,
                coefs: Some(pi.iter().map(|&(j, p)| (j, q(p))).collect()),
                reason: "asm".into(),
                refs: vec![],
            });
            let (mut l2, mut u2) = (lb.to_vec(), ub.to_vec());
            let (mut asm_lo, mut asm_up) = (Vec::new(), Vec::new());
            let saved = match unit {
                Some(j) if up => {
                    l2[j] = k + 1.0;
                    asm_lo.push((j, a_idx));
                    None
                }
                Some(j) => {
                    u2[j] = k;
                    asm_up.push((j, a_idx));
                    None
                }
                None => Some(self.push_temp_row(pi, if up { (k + 1.0, f64::INFINITY) } else { (f64::NEG_INFINITY, k) }, a_idx)),
            };
            let side = self.prove_side(alpha, &coefs, &t, &l2, &u2, &asm_lo, &asm_up);
            if let Some(saved) = saved {
                self.pop_temp_row(saved);
            }
            match side? {
                Some((d, beta)) => sides.push((d, a_idx, beta)),
                None => return Ok(None),
            }
        }
        self.finish_split(sides, coefs)
    }

    /// One side of a split: `alpha x >= beta` (`Some(beta)`) or an
    /// absurdity (`None`) under the side's assumption, from the LP
    /// `min alpha x` over the working model; `Ok(None)` if not proven.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn prove_side(
        &mut self,
        alpha: &[(usize, f64)],
        coefs: &[(usize, Q)],
        t: &[Q],
        l2: &[f64],
        u2: &[f64],
        asm_lo: &[(usize, usize)],
        asm_up: &[(usize, usize)],
    ) -> Result<Option<(usize, Option<Q>)>, Error> {
        // the working LP with objective alpha (unscaled data: plain costs),
        // warm started from the round's basis when the rows are the same
        let mut sd = self.data.clone();
        sd.sign = 1.0;
        sd.c.fill(0.0);
        for &(jj, a) in alpha {
            sd.c[sd.m + jj] = a;
        }
        let basis = self.round_basis.as_deref().filter(|b| b.len() == sd.m + sd.n);
        let r = match solve_lp(&sd, &self.params, Some((l2, u2)), basis, f64::INFINITY) {
            Ok(r) => r,
            Err(_) if basis.is_some() => match solve_lp(&sd, &self.params, Some((l2, u2)), None, f64::INFINITY) {
                Ok(r) => r,
                Err(_) => return Ok(None),
            },
            Err(_) => return Ok(None),
        };
        match r.status {
            LpStatus::Infeasible => Ok(Some((self.leaf_infeasible(l2, u2, asm_lo, asm_up, None)?, None))),
            LpStatus::Optimal => {
                // the side's bound: float duals (the better of the two sign
                // conventions), else exact basis duals
                let mut found = float_duals(&r.d[..sd.m], 32)
                    .into_iter()
                    .filter_map(|y| self.derive(t, &y, asm_lo, asm_up))
                    .max_by(|a, b| a.1.cmp(&b.1))
                    .filter(|(_, b)| {
                        num_traits::ToPrimitive::to_f64(b).unwrap_or(f64::NEG_INFINITY) >= r.obj - 1e-6 * (1.0 + r.obj.abs())
                    });
                if found.is_none() {
                    let cols = self.work_cols();
                    let Some(y) = exact_duals(sd.m, &r.stat, &cols, t) else { return Ok(None) };
                    found = self
                        .derive(t, &y, asm_lo, asm_up)
                        .or_else(|| self.derive(t, &self.repair(t, y, asm_lo, asm_up), asm_lo, asm_up));
                }
                let Some((pairs, beta)) = found else { return Ok(None) };
                let idx = self.next_index();
                let mut reason = format!("lin {}", pairs.len());
                for (i, l) in &pairs {
                    let _ = write!(reason, " {i} {}", fmt(l));
                }
                self.der.push(Line {
                    name: format!("c{idx}"),
                    sense: 'G',
                    rhs: beta.clone(),
                    coefs: Some(coefs.to_vec()),
                    reason,
                    refs: pairs.iter().map(|p| p.0).collect(),
                });
                Ok(Some((idx, Some(beta))))
            }
            _ => Ok(None),
        }
    }

    /// Add `l <= pi x <= u` as a row of the working model whose side is the
    /// derived constraint `idx` (an assumption); `pop_temp_row` undoes it.
    fn push_temp_row(&mut self, pi: &[(usize, f64)], (l, u): (f64, f64), idx: usize) -> LpData {
        let (cols, vals): (Vec<usize>, Vec<f64>) = pi.iter().copied().unzip();
        let data = LpData::with_rows(&self.data, std::iter::once((&cols[..], &vals[..], l, u)));
        let saved = std::mem::replace(&mut self.data, data);
        let e: crate::LinExpr = pi.iter().map(|&(j, a)| a * Var(j)).sum();
        self.work.add_constr(e, (l, u));
        self.rows_q.push(pi.iter().map(|&(j, a)| (j, q(a))).collect());
        self.rows.push(pi.to_vec());
        self.ints_push_last();
        self.row_ge.push(l.is_finite().then_some(idx));
        self.row_le.push(u.is_finite().then_some(idx));
        self.row_eq.push(false);
        // (the exact columns gain the row's entries; the round's basis its
        // slack as basic)
        let i = self.rows.len() - 1;
        if let Some(c) = &mut self.cols_q {
            let c = std::rc::Rc::make_mut(c);
            for &(j, a) in pi {
                c[j].push((i, q(a)));
            }
        }
        if let Some(b) = &mut self.round_basis {
            b.insert(i, St::Basic);
        }
        self.elastic = None;
        self.eng = None;
        saved
    }

    fn pop_temp_row(&mut self, data: LpData) {
        // the temporary row is the working model's last
        let i = self.work.rows.len() - 1;
        self.work.rows.pop();
        for col in &mut self.work.cols {
            if col.coefs.last().is_some_and(|e| e.0 == i) {
                col.coefs.pop();
            }
        }
        self.data = data;
        if let Some(c) = &mut self.cols_q {
            for col in std::rc::Rc::make_mut(c) {
                if col.last().is_some_and(|e| e.0 == i) {
                    col.pop();
                }
            }
        }
        if let Some(b) = &mut self.round_basis {
            b.remove(i);
        }
        for v in [&mut self.row_ge, &mut self.row_le] {
            v.pop();
        }
        self.row_eq.pop();
        self.rows.pop();
        self.rows_q.pop();
        if let Some(ir) = &mut self.ints {
            ir.rows.truncate(self.rows_q.len());
        }
        self.elastic = None;
        self.eng = None;
    }

    /// Keep only the working model's rows with `keep[i]` (the original
    /// rows are always kept), with everything indexed by row.
    fn drop_rows(&mut self, keep: &[bool]) {
        let mut new_index = vec![usize::MAX; keep.len()];
        let mut k = 0;
        for (i, &kp) in keep.iter().enumerate() {
            if kp {
                new_index[i] = k;
                k += 1;
            }
        }
        retain_mask(&mut self.work.rows, keep);
        for col in &mut self.work.cols {
            col.coefs.retain(|e| keep[e.0]);
            for e in &mut col.coefs {
                e.0 = new_index[e.0];
            }
        }
        retain_mask(&mut self.rows, keep);
        retain_mask(&mut self.rows_q, keep);
        retain_mask(&mut self.row_ge, keep);
        retain_mask(&mut self.row_le, keep);
        retain_mask(&mut self.row_eq, keep);
        self.ints = IntRows::new(&self.rows_q, self.model);
        self.data = LpData::from_model(&self.work);
        self.invalidate();
    }

    /// Extend the integer rows by the last row of `rows_q` (rebuilt if it
    /// does not fit their scale; without integer rows, nothing to do).
    fn ints_push_last(&mut self) {
        let row = self.rows_q.last().expect("a row");
        if self.ints.as_mut().is_some_and(|ir| !ir.push(row)) {
            self.ints = IntRows::new(&self.rows_q, self.model);
        }
    }

    /// Drop the caches built from the working model.
    fn invalidate(&mut self) {
        self.elastic = None;
        self.cols_q = None;
        self.eng = None;
    }

    /// Unsplit the two sides of `certify_split` into the cut.
    fn finish_split(
        &mut self,
        sides: Vec<(usize, usize, Option<Q>)>,
        coefs: Vec<(usize, Q)>,
    ) -> Result<Option<(usize, Q)>, Error> {
        let beta = match (&sides[0].2, &sides[1].2) {
            (Some(a), Some(b)) => a.min(b).clone(),
            (Some(a), None) | (None, Some(a)) => a.clone(),
            (None, None) => return Ok(None), // both sides infeasible: no use as a cut
        };
        let idx = self.next_index();
        self.der.push(Line {
            name: format!("cut{idx}"),
            sense: 'G',
            rhs: beta.clone(),
            coefs: Some(coefs),
            reason: format!("uns {} {} {} {}", sides[0].0, sides[0].1, sides[1].0, sides[1].1),
            refs: vec![sides[0].0, sides[0].1, sides[1].0, sides[1].1],
        });
        Ok(Some((idx, beta)))
    }

    /// Index the next derivation will get.
    fn next_index(&self) -> usize {
        self.con.len() + self.der.len()
    }

    /// The objective's lattice, if its values at integer points lie on one:
    /// `c x = step * (w x) + const` with integer `w` on integer columns,
    /// read directly or through an equality row that defines a single
    /// objective column (`z = sum a_i x_i + b`). `row` is the equality's
    /// constraint index and the multiplier that eliminates `z` from
    /// `c x / step`.
    fn objective_lattice(&self) -> Option<Lattice> {
        let cols = &self.model.cols;
        let gcd_all = |v: &[(usize, Q)]| -> Option<Q> {
            let (mut num, mut den) = (num_bigint::BigInt::zero(), num_bigint::BigInt::one());
            for (_, a) in v {
                num = num_integer::Integer::gcd(&num, a.numer());
                den = num_integer::Integer::lcm(&den, a.denom());
            }
            (!num.is_zero()).then(|| Q::new(num, den))
        };
        let obj: Vec<(usize, Q)> = (0..cols.len()).filter(|&j| cols[j].obj != 0.0).map(|j| (j, q(cols[j].obj))).collect();
        if obj.iter().all(|&(j, _)| cols[j].integer) {
            let step = gcd_all(&obj)?;
            let w = obj.iter().map(|(j, a)| (*j, a / &step)).collect();
            return Some(Lattice { step, w, row: None });
        }
        let [(z, c0)] = obj.as_slice() else { return None };
        // an equality row through z whose other entries are integer columns
        'rows: for &(i, az) in &cols[*z].coefs {
            let (l, u) = (self.model.rows[i].lb, self.model.rows[i].ub);
            if l != u || !l.is_finite() || az == 0.0 {
                continue;
            }
            let mut terms = Vec::new();
            for (j, c) in cols.iter().enumerate() {
                if j == *z {
                    continue;
                }
                if let Some(&(_, a)) = c.coefs.iter().find(|e| e.0 == i) {
                    if !c.integer {
                        continue 'rows;
                    }
                    terms.push((j, q(a)));
                }
            }
            let (az, b) = (q(az), q(l));
            // c0 z = -(c0/az) sum a_i x_i + (c0/az) b
            let r = c0 / &az;
            let u: Vec<(usize, Q)> = terms.iter().map(|(j, a)| (*j, -(&r * a))).collect();
            let step = gcd_all(&u)?;
            let w = u.iter().map(|(j, a)| (*j, a / &step)).collect();
            let nu = -(&r / &step);
            return Some(Lattice { step, w, row: Some((self.row_ge[i]?, nu, b)) });
        }
        None
    }

    fn certify_optimal(&mut self, x: &[f64], w: &mut impl Write) -> Result<(), Error> {
        let sol = self.exact_solution(x)?;
        let n = self.n();
        // VIPR 1.0 OBJ has no constant offset; all derivations and RTP range
        // bounds are in terms of `c^T x` without `obj_offset`.
        let zq: Q = (0..n).map(|j| q(self.model.cols[j].obj) * &sol[j]).sum();
        let z = num_traits::ToPrimitive::to_f64(&zq).unwrap_or(f64::NAN);
        // internal (minimization) objective value and the target bound
        let zi = self.sign * z;
        // on a lattice of step F the bound only has to pass the point below
        // the optimum (rounded up after the search), when that is no
        // stricter than the gap (or F >= 1)
        let slack = self.opts.mip_gap.max(1e-9) * zi.abs().max(1.0);
        let lattice = self.objective_lattice().filter(|l| {
            let f = num_traits::ToPrimitive::to_f64(&l.step).unwrap_or(0.0);
            f >= slack.min(1.0)
        });
        let target = match &lattice {
            Some(l) => zi - num_traits::ToPrimitive::to_f64(&l.step).unwrap_or(0.0) * (1.0 - 1e-6),
            None => zi - slack,
        };
        self.propagate_bounds();
        self.tighten_rows()?;
        self.root_cuts(CUT_ROUNDS, Some(target))?;
        let lbs: Vec<f64> = self.data.lb[self.data.m..].to_vec();
        let ubs: Vec<f64> = self.data.ub[self.data.m..].to_vec();
        let root = self.bnb(lbs, ubs, &mut Vec::new(), &mut Vec::new(), Some(target), None, Some(0))?;
        // the final constraint: OBJ >= bound (min) / OBJ <= bound (max), in
        // the model's objective (without the constant offset)
        let mut proven_internal = q(target);
        let mut last = root;
        if let Some(l) = lattice {
            // (c/F) x + nu * row = w x >= T/F + nu b, rounded; then back:
            // F * (w x) - F nu * row = c x
            let (sense, t_model) = self.objective_constraint(&q(target));
            let (row_idx, nu, b) = match &l.row {
                Some((i, nu, b)) => (Some(*i), nu.clone(), b.clone()),
                None => (None, Q::zero(), Q::zero()),
            };
            let r = &t_model / &l.step + &nu * &b;
            let r = if sense == 'G' { r.ceil() } else { r.floor() };
            let idx = self.next_index();
            let mut reason = format!("rnd {} {last} {}", 1 + usize::from(row_idx.is_some()), fmt(&(Q::one() / &l.step)));
            let mut refs = vec![last];
            if let Some(i) = row_idx {
                let _ = write!(reason, " {i} {}", fmt(&nu));
                refs.push(i);
            }
            self.der.push(Line { name: "round".into(), sense, rhs: r.clone(), coefs: Some(l.w.clone()), reason, refs });
            let model_bound = &l.step * &r - &l.step * &nu * &b;
            if !l.step.is_one() || row_idx.is_some() {
                let back = self.next_index();
                let mut reason = format!("lin {} {idx} {}", 1 + usize::from(row_idx.is_some()), fmt(&l.step));
                let mut refs = vec![idx];
                if let Some(i) = row_idx {
                    let _ = write!(reason, " {i} {}", fmt(&-(&l.step * &nu)));
                    refs.push(i);
                }
                self.der.push(Line { name: "lattice".into(), sense, rhs: model_bound.clone(), coefs: None, reason, refs });
                last = back;
            } else {
                last = idx;
            }
            proven_internal = if self.sign > 0.0 { model_bound } else { -model_bound };
        }
        let _ = last;
        // claim: model objective (without offset) in [lb, ub]
        let bound = if self.sign > 0.0 { proven_internal } else { -proven_internal };
        let (lb, ub) = if self.sign > 0.0 { (fmt(&bound), fmt(&zq)) } else { (fmt(&zq), fmt(&bound)) };
        Ok(self.render(&format!("range {lb} {ub}"), Some(&sol), w)?)
    }

    fn certify_infeasible(&mut self, w: &mut impl Write) -> Result<(), Error> {
        self.propagate_bounds();
        self.tighten_rows()?;
        self.root_cuts(CUT_ROUNDS, None)?;
        let lbs: Vec<f64> = self.data.lb[self.data.m..].to_vec();
        let ubs: Vec<f64> = self.data.ub[self.data.m..].to_vec();
        self.bnb(lbs, ubs, &mut Vec::new(), &mut Vec::new(), None, None, Some(0))?;
        Ok(self.render("infeas", None, w)?)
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
        // the basic solution of the fixed-integer LP's optimal basis,
        // solved exactly in the certificate's numbers
        let fd = LpData::from_model(&fixed);
        let flb = fd.lb[fd.m..].to_vec();
        let fub = fd.ub[fd.m..].to_vec();
        if let Ok(r) = solve_lp(&fd, &self.params, Some((&flb, &fub)), None, f64::INFINITY)
            && r.status == LpStatus::Optimal
            && let Some(v) = self.exact_primal(&fixed, &r.stat)
            && self.exactly_feasible(&v)
        {
            return Ok(v);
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

    /// The exact basic solution of a basis of `m` (rows first in `stat`):
    /// nonbasic columns and row activities at their bounds, the basic ones
    /// from `A x - r = 0` by rational elimination.
    fn exact_primal(&self, m: &Model, stat: &[St]) -> Option<Vec<Q>> {
        let (nr, n) = (m.num_constrs(), m.num_vars());
        // unknowns: basic columns and basic row activities, in stat order
        let mut unk = vec![usize::MAX; nr + n];
        let mut k = 0;
        for (v, st) in stat.iter().enumerate() {
            if *st == St::Basic {
                unk[v] = k;
                k += 1;
            }
        }
        if k != nr {
            return None;
        }
        let at = |l: f64, u: f64, st: St| -> Q {
            match st {
                St::AtUpper => q(u),
                St::AtLower | St::Fixed => q(l),
                _ => {
                    if l.is_finite() {
                        q(l)
                    } else if u.is_finite() {
                        q(u)
                    } else {
                        Q::zero()
                    }
                }
            }
        };
        // row i: sum_j a_ij x_j - r_i = 0
        let mut rows: Vec<Vec<(usize, Q)>> = vec![Vec::new(); nr];
        let mut rhs: Vec<Q> = vec![Q::zero(); nr];
        for (j, col) in m.cols.iter().enumerate() {
            let v = nr + j;
            if unk[v] != usize::MAX {
                let u = unk[v];
                for &(i, a) in &col.coefs {
                    if a != 0.0 {
                        rows[i].push((u, q(a)));
                    }
                }
            } else {
                let xv = at(col.lb, col.ub, stat[v]);
                if !xv.is_zero() {
                    for &(i, a) in &col.coefs {
                        if a != 0.0 {
                            rhs[i] -= q(a) * &xv;
                        }
                    }
                }
            }
        }
        let neg_one = Q::from_integer((-1).into());
        for i in 0..nr {
            if unk[i] != usize::MAX {
                rows[i].push((unk[i], neg_one.clone()));
            } else {
                let rv = at(m.rows[i].lb, m.rows[i].ub, stat[i]);
                if !rv.is_zero() {
                    rhs[i] += rv;
                }
            }
        }
        let sol = solve_sparse(rows, rhs, nr)?;
        Some(
            (0..n)
                .map(|j| {
                    let v = nr + j;
                    if unk[v] != usize::MAX { sol[unk[v]].clone() } else { at(m.cols[j].lb, m.cols[j].ub, stat[v]) }
                })
                .collect(),
        )
    }

    /// Whether `x` satisfies every bound and row exactly (with the
    /// certificate's numbers).
    fn exactly_feasible(&self, x: &[Q]) -> bool {
        let bounds_ok = (0..self.n()).all(|j| {
            let (l, u) = self.model.bounds(Var(j));
            (!l.is_finite() || x[j] >= q(l)) && (!u.is_finite() || x[j] <= q(u))
        });
        bounds_ok
            && self.rows.iter().take(self.model.num_constrs()).enumerate().all(|(i, row)| {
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
        tid: Option<u64>,
    ) -> Result<usize, Error> {
        self.stats.nodes += 1;
        if self.opts.node_limit.is_some_and(|l| self.stats.nodes > l) {
            return Err(Error::Unsupported("certificate: node limit reached before the proof was complete".into()));
        }
        if self.stats.nodes.is_multiple_of(32) {
            if self.deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                return Err(Error::Unsupported("certificate: time limit reached before the proof was complete".into()));
            }
            if self.opts.interrupt.as_ref().is_some_and(|i| i.is_triggered()) {
                return Err(Error::Unsupported("certificate: interrupted before the proof was complete".into()));
            }
        }
        // numerical trouble from the warm start: retry from scratch
        let r = match self.node_lp(&lb, &ub, basis.as_deref(), u64::MAX) {
            Ok(r) => r,
            Err(_) => match solve_lp(&self.data, &self.params, Some((&lb, &ub)), None, f64::INFINITY) {
                Ok(r) => r,
                // still failing: split blindly
                Err(e) => return self.blind_split(lb, ub, asm_lo, asm_up, target, e),
            },
        };
        let m = self.data.m;
        match r.status {
            LpStatus::Infeasible => {
                let ray = self.eng.as_mut().and_then(|e| e.farkas.take());
                return match self.leaf_infeasible(&lb, &ub, asm_lo, asm_up, ray.as_deref()) {
                    Ok(idx) => Ok(idx),
                    Err(e) => self.blind_split(lb, ub, asm_lo, asm_up, target, e),
                };
            }
            LpStatus::Optimal => {}
            _ => return Err(Error::Unsupported("certificate: node LP neither optimal nor infeasible".into())),
        }
        if let Some(t) = target
            && r.obj >= t - 1e-9 * (1.0 + t.abs())
        {
            // cheapest first: the float duals as the exact binary fractions
            // they are (valid by construction when every mismatch has a
            // bound to absorb it), then repaired, then exact basis duals
            // (coarse duals first: shorter numbers when they suffice)
            if let Some(idx) = self.try_bound(&float_duals(&r.d[..m], 12), &lb, &ub, asm_lo, asm_up, t) {
                return Ok(idx);
            }
            let ys = float_duals(&r.d[..m], 32);
            if let Some(idx) = self.try_bound(&ys, &lb, &ub, asm_lo, asm_up, t) {
                return Ok(idx);
            }
            let repaired: Vec<Vec<Q>> = ys.into_iter().map(|y| self.repair(&self.cost_q, y, asm_lo, asm_up)).collect();
            if let Some(idx) = self.try_bound(&repaired, &lb, &ub, asm_lo, asm_up, t) {
                return Ok(idx);
            }
            self.stats.exact_lps += 1;
            let cols = self.work_cols();
            if let Some(y) = exact_duals(m, &r.stat, &cols, &self.cost_q) {
                if let Some(idx) = self.try_bound(std::slice::from_ref(&y), &lb, &ub, asm_lo, asm_up, t) {
                    return Ok(idx);
                }
                // repair only when the plain duals fail (rational work)
                let y = self.repair(&self.cost_q, y, asm_lo, asm_up);
                if let Some(idx) = self.try_bound(&[y], &lb, &ub, asm_lo, asm_up, t) {
                    return Ok(idx);
                }
            }
        }
        // branching: the solver's own split at this node when it was
        // recorded (`record_tree`), else strong branching on the most
        // fractional candidates (only the choice of column matters to the
        // proof, which records the branching itself)
        if let Some(&(j, k, down, up)) = tid.and_then(|id| self.tree.get(&id))
            && self.model.cols[j].integer
            && k.is_finite()
            && k.fract() == 0.0
            && lb[j] <= k
            && k + 1.0 <= ub[j]
        {
            return self.split(j, k, lb, ub, asm_lo, asm_up, target, Some(r.stat), [Some(down), Some(up)]);
        }
        let x = r.x[m..].to_vec();
        let mut cands: Vec<(usize, f64)> = (0..self.n())
            .filter(|&j| self.model.cols[j].integer)
            .map(|j| (j, (x[j] - x[j].floor() - 0.5).abs()))
            .filter(|&(_, d)| d < 0.5 - 1e-6)
            .collect();
        cands.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut j = self.strong_branch(&cands, &x, &lb, &ub, &r.stat, r.obj, target);
        if j.is_none() {
            // integral LP solution whose bound could not be proven (a
            // numerically awkward basis): split an unfixed integer domain
            // anyway, which changes the children's LPs
            j = (0..self.n()).find(|&k| self.model.cols[k].integer && lb[k] < ub[k]);
        }
        let Some(j) = j else {
            // every integer fixed: prove the bound from the original rows
            // alone (the fixed-integer LP is bounded by the optimum too)
            if let Some(t) = target
                && let Some(idx) = self.prove_fixed(&lb, &ub, asm_lo, asm_up, t)?
            {
                return Ok(idx);
            }
            return Err(Error::Numerical("certificate: an integral node beats the incumbent".into()));
        };
        // (an integral value at the upper bound is split below it; always an
        // integer even if ub[j] is fractional)
        let mut k = x[j].floor();
        if k >= ub[j] {
            k = (ub[j] - 1.0).ceil();
        }
        if !k.is_finite() || k.fract() != 0.0 {
            return Err(Error::Numerical("certificate: non-integer split value".into()));
        }
        self.split(j, k, lb, ub, asm_lo, asm_up, target, Some(r.stat), [None, None])
    }

    /// Split the widest unfixed integer domain without LP guidance (when
    /// the node's LPs fail numerically): any split is a valid proof step,
    /// and the children's LPs differ. `err` is returned if every integer is
    /// fixed.
    fn blind_split(
        &mut self,
        lb: Vec<f64>,
        ub: Vec<f64>,
        asm_lo: &mut Vec<(usize, usize)>,
        asm_up: &mut Vec<(usize, usize)>,
        target: Option<f64>,
        err: Error,
    ) -> Result<usize, Error> {
        let Some(j) = (0..self.n())
            .filter(|&k| self.model.cols[k].integer && lb[k] < ub[k])
            .max_by(|&a, &b| {
                let fa = u8::from(lb[a].is_finite()) + u8::from(ub[a].is_finite());
                let fb = u8::from(lb[b].is_finite()) + u8::from(ub[b].is_finite());
                fa.cmp(&fb).then_with(|| (ub[a] - lb[a]).total_cmp(&(ub[b] - lb[b])))
            })
        else {
            return Err(err);
        };
        let mut k = match (lb[j].is_finite(), ub[j].is_finite()) {
            (true, true) => (lb[j] * 0.5 + ub[j] * 0.5).floor(),
            (true, false) => lb[j].floor(),
            (false, true) => (ub[j] - 1.0).ceil(),
            (false, false) => 0.0,
        };
        if k >= ub[j] {
            k = (ub[j] - 1.0).ceil();
        }
        if !k.is_finite() || k.fract() != 0.0 {
            return Err(err);
        }
        self.split(j, k, lb, ub, asm_lo, asm_up, target, None, [None, None])
    }

    /// Branch on `x_j <= k | x_j >= k + 1` and combine the children's
    /// proofs with an unsplit.
    #[allow(clippy::too_many_arguments)]
    fn split(
        &mut self,
        j: usize,
        k: f64,
        lb: Vec<f64>,
        ub: Vec<f64>,
        asm_lo: &mut Vec<(usize, usize)>,
        asm_up: &mut Vec<(usize, usize)>,
        target: Option<f64>,
        basis: Option<Vec<St>>,
        tids: [Option<u64>; 2],
    ) -> Result<usize, Error> {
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
        // (the left child goes first: the engine's current state is warm enough)
        let left = self.bnb(lb.clone(), ub2, asm_lo, asm_up, target, None, tids[0])?;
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
        let right = self.bnb(lb2, ub, asm_lo, asm_up, target, basis, tids[1])?;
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

    /// The bound of a node with every integer fixed, from the original
    /// rows only (no cut rows, whose bases can be numerically awkward).
    fn prove_fixed(
        &mut self,
        lb: &[f64],
        ub: &[f64],
        asm_lo: &[(usize, usize)],
        asm_up: &[(usize, usize)],
        t: f64,
    ) -> Result<Option<usize>, Error> {
        let orig = LpData::from_model(self.model);
        let Ok(r) = solve_lp(&orig, &self.params, Some((lb, ub)), None, f64::INFINITY) else { return Ok(None) };
        if r.status != LpStatus::Optimal {
            return Ok(None);
        }
        let cols: Vec<Vec<(usize, Q)>> =
            self.model.cols.iter().map(|c| c.coefs.iter().map(|&(i, a)| (i, q(a))).collect()).collect();
        let Some(y) = exact_duals(orig.m, &r.stat, &cols, &self.cost_q) else { return Ok(None) };
        if let Some(idx) = self.try_bound(std::slice::from_ref(&y), lb, ub, asm_lo, asm_up, t) {
            return Ok(Some(idx));
        }
        let y = self.repair(&self.cost_q, y, asm_lo, asm_up);
        Ok(self.try_bound(&[y], lb, ub, asm_lo, asm_up, t))
    }

    /// Strong branching over up to 10 candidates: the column whose two
    /// children raise the LP bound most (product score); a child that is
    /// infeasible or reaches the target scores as a large gain.
    #[allow(clippy::too_many_arguments)]
    fn strong_branch(
        &mut self,
        cands: &[(usize, f64)],
        x: &[f64],
        lb: &[f64],
        ub: &[f64],
        basis: &[St],
        z: f64,
        target: Option<f64>,
    ) -> Option<usize> {
        let first = cands.first()?.0;
        let big = target.map_or(1e6, |t| (t - z).abs().max(1e-6) * 10.0 + 1.0);
        let mut best = (f64::NEG_INFINITY, first);
        let mut evaluated = 0;
        for &(j, _) in cands.iter().take(40) {
            let f = x[j] - x[j].floor();
            let dist = [f, 1.0 - f];
            // reliable pseudocosts replace the two LPs
            if self.pc_cnt[j].iter().all(|&c| c >= 2) {
                let est = [0, 1].map(|k| dist[k] * self.pc_sum[j][k] / self.pc_cnt[j][k] as f64);
                let score = est[0].max(1e-6) * est[1].max(1e-6);
                if score > best.0 {
                    best = (score, j);
                }
                continue;
            }
            if evaluated >= 8 {
                continue;
            }
            evaluated += 1;
            let mut gain = [0.0f64; 2];
            for (k, up) in [false, true].into_iter().enumerate() {
                let (mut l2, mut u2) = (lb.to_vec(), ub.to_vec());
                if up {
                    l2[j] = x[j].ceil();
                } else {
                    u2[j] = x[j].floor();
                }
                gain[k] = match self.node_lp(&l2, &u2, Some(basis), 500) {
                    Ok(c) if c.status == LpStatus::Infeasible => big,
                    Ok(c) if c.status == LpStatus::Optimal => {
                        let g = (c.obj - z).max(0.0);
                        if dist[k] > 1e-9 {
                            self.pc_sum[j][k] += g / dist[k];
                            self.pc_cnt[j][k] += 1;
                        }
                        if target.is_some_and(|t| c.obj >= t) { big } else { g }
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
        // rows used, with their sides
        let mut used: Vec<(usize, usize)> = Vec::new();
        for (i, yi) in y.iter().enumerate() {
            if yi.is_zero() {
                continue;
            }
            // ">=" side for y > 0, "<=" side for y < 0 (any for equalities)
            let idx = if self.row_eq[i] || yi.is_positive() { self.row_ge[i] } else { self.row_le[i] };
            let Some(idx) = idx else { continue }; // wrong-signed dual of a one-sided row: drop it
            used.push((i, idx));
        }
        // beta over LCM common denominators (the float duals share 2^32),
        // reduced once
        use num_integer::Integer;
        let (mut bn, mut bd) = (num_bigint::BigInt::zero(), num_bigint::BigInt::one());
        for &(i, idx) in &used {
            let b = self.line_rhs(idx);
            if !b.is_zero() {
                let (tn, td) = (y[i].numer() * b.numer(), y[i].denom() * b.denom());
                if td == bd {
                    bn += tn;
                } else {
                    let g = bd.gcd(&td);
                    let t_mul = &td / &g;
                    let b_mul = &bd / &g;
                    if !t_mul.is_one() {
                        bn *= &t_mul;
                        bd *= t_mul;
                    }
                    if b_mul.is_one() {
                        bn += tn;
                    } else {
                        bn += tn * b_mul;
                    }
                }
            }
            pairs.push((idx, y[i].clone()));
        }
        beta += Q::new(bn, bd);
        // the mismatch t - A^T y, absorbed by bounds: in scaled integers
        // when possible (rational arithmetic normalizes after every
        // operation), with the bound terms summed over one common
        // denominator and the multipliers left unreduced
        if let Some((gi, den)) = self.ints.as_ref().and_then(|ir| ir.mismatch(t, y, &used, n)) {
            let mut terms: Vec<(i128, &Q)> = Vec::new();
            let mut lcm = num_bigint::BigInt::from(1);
            let den_b = num_bigint::BigInt::from(den);
            for (j, &v) in gi.iter().enumerate() {
                if v == 0 {
                    continue;
                }
                let idx = self.bound_index(j, v < 0, asm_lo, asm_up)?;
                let b = self.line_rhs(idx);
                if !b.denom().is_one() {
                    lcm = lcm.lcm(b.denom());
                }
                terms.push((v, b));
                pairs.push((idx, Q::new_raw(num_bigint::BigInt::from(v), den_b.clone())));
            }
            let mut num = num_bigint::BigInt::zero();
            for (v, b) in terms {
                num += num_bigint::BigInt::from(v) * b.numer() * (&lcm / b.denom());
            }
            beta += Q::new(num, den_b * lcm);
            return Some((pairs, beta));
        }
        let mut g: Vec<Q> = t.to_vec();
        for &(i, _) in &used {
            for (j, a) in &self.rows_q[i] {
                g[*j] -= &y[i] * a;
            }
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

    /// Repair duals whose mismatch `t - A^T y` would need a bound the node
    /// lacks (round-off leaves a basis slightly dual infeasible): shift the
    /// multiplier of a row of that column (an equality row if possible) to
    /// zero the column's mismatch exactly. Validity never depends on `y`;
    /// this keeps the proof possible at a slight cost in strength.
    fn repair(&self, t: &[Q], mut y: Vec<Q>, asm_lo: &[(usize, usize)], asm_up: &[(usize, usize)]) -> Vec<Q> {
        let n = self.n();
        let mut col_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for (i, row) in self.rows.iter().enumerate() {
            for &(j, a) in row {
                col_rows[j].push((i, a));
            }
        }
        // whether a multiplier of row i is usable (has a side of its sign);
        // `derive` drops the others
        let usable = |i: usize, v: &Q| {
            v.is_zero() || self.row_eq[i] || if v.is_positive() { self.row_ge[i].is_some() } else { self.row_le[i].is_some() }
        };
        for i in 0..y.len() {
            if !usable(i, &y[i]) {
                y[i] = Q::zero();
            }
        }
        for _pass in 0..10 {
            let mut g: Vec<Q> = t.to_vec();
            for (i, yi) in y.iter().enumerate() {
                if !yi.is_zero() {
                    for (j, a) in &self.rows_q[i] {
                        g[*j] -= yi * a;
                    }
                }
            }
            let mut changed = false;
            for j in 0..n {
                if g[j].is_zero() || self.bound_index(j, g[j].is_negative(), asm_lo, asm_up).is_some() {
                    continue;
                }
                // a row through j whose shifted multiplier stays usable: an
                // equality first, else the largest entry
                let pick = col_rows[j]
                    .iter()
                    .filter(|&&(i, a)| i < y.len() && usable(i, &(&y[i] + &g[j] / q(a))))
                    .max_by(|a, b| (self.row_eq[a.0], a.1.abs()).partial_cmp(&(self.row_eq[b.0], b.1.abs())).unwrap());
                if let Some(&(i, a)) = pick {
                    y[i] += &g[j] / q(a);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        y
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
        let tq = q(target);
        let best = ys
            .iter()
            .filter_map(|y| self.derive(&self.cost_q, y, asm_lo, asm_up))
            .filter(|(_, b)| *b >= tq)
            .max_by(|a, b| a.1.cmp(&b.1))?;
        let (pairs, _) = best;
        // the combination yields c_int x >= beta; in the model's objective
        // (OBJ = c x), for maximization the multipliers are negated
        let (sense, rhs) = self.objective_constraint(&tq);
        let idx = self.next_index();
        let mut reason = format!("lin {}", pairs.len());
        for (i, l) in &pairs {
            let _ = if self.sign > 0.0 { write!(reason, " {i} {}", fmt(l)) } else { write!(reason, " {i} {}", fmt(&-l)) };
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
        ray: Option<&[f64]>,
    ) -> Result<usize, Error> {
        let (m, n) = (self.data.m, self.n());
        let zero: Vec<Q> = vec![Q::zero(); n];
        let farkas = |c: &Self, y: &[Q]| c.derive(&zero, y, asm_lo, asm_up).filter(|(_, b)| b.is_positive());
        // the node LP's own dual ray first (either sign): no extra LP
        let mut found = ray.filter(|r| r.len() >= m).and_then(|r| {
            [1.0, -1.0].into_iter().find_map(|sg| {
                let y: Vec<f64> = r[..m].iter().map(|v| sg * v).collect();
                [12, 32].into_iter().flat_map(|bits| float_duals(&y, bits)).find_map(|y| farkas(self, &y))
            })
        });
        if found.is_none() {
            found = self.elastic_farkas(lb, ub, asm_lo, asm_up)?;
        }
        let Some((pairs, beta)) = found else {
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

    /// A Farkas proof of an infeasible node from the elastic LP (row
    /// violations at unit cost), solved from scratch.
    #[allow(clippy::type_complexity)]
    fn elastic_farkas(
        &mut self,
        lb: &[f64],
        ub: &[f64],
        asm_lo: &[(usize, usize)],
        asm_up: &[(usize, usize)],
    ) -> Result<Option<(Vec<(usize, Q)>, Q)>, Error> {
        self.stats.exact_lps += 1;
        let (m, n) = (self.data.m, self.n());
        if self.elastic.is_none() {
            // elastic model: the columns (cost 0), then violation columns
            let mut e = Model::new(Sense::Minimize);
            for _ in 0..n {
                e.add_var(.., 0.0);
            }
            let mut exprs: Vec<crate::LinExpr> = self.rows.iter().map(|row| row.iter().map(|&(j, a)| a * Var(j)).sum()).collect();
            for (i, ex) in exprs.iter_mut().enumerate() {
                let (l, u) = (self.work.rows[i].lb, self.work.rows[i].ub);
                for (dir, side) in [(1.0, l), (-1.0, u)] {
                    if side.is_finite() {
                        ex.add_term(e.add_var(0.0.., 1.0), dir);
                    }
                }
            }
            for (i, ex) in exprs.into_iter().enumerate() {
                e.add_constr(ex, (self.work.rows[i].lb, self.work.rows[i].ub));
            }
            let ed = LpData::from_model(&e);
            let tail_lb = ed.lb[ed.m + n..].to_vec();
            let tail_ub = ed.ub[ed.m + n..].to_vec();
            self.elastic = Some((ed, tail_lb, tail_ub));
        }
        let (ed, tail_lb, tail_ub) = self.elastic.as_ref().unwrap();
        let elb: Vec<f64> = lb.iter().chain(tail_lb).copied().collect();
        let eub: Vec<f64> = ub.iter().chain(tail_ub).copied().collect();
        let r = solve_lp(ed, &self.params, Some((&elb, &eub)), None, f64::INFINITY)?;
        if r.status != LpStatus::Optimal {
            return Err(Error::Numerical("certificate: elastic LP of an infeasible node not solved".into()));
        }
        let zero: Vec<Q> = vec![Q::zero(); n];
        let farkas = |c: &Self, y: &[Q]| c.derive(&zero, y, asm_lo, asm_up).filter(|(_, b)| b.is_positive());
        let mut found = [12, 32].into_iter().flat_map(|bits| float_duals(&r.d[..m], bits)).find_map(|y| farkas(self, &y));
        if found.is_none() {
            // the elastic columns in exact numbers (rarely needed)
            let mut cols: Vec<Vec<(usize, Q)>> = self.work_cols().as_ref().clone();
            let mut cost: Vec<Q> = vec![Q::zero(); n];
            for i in 0..m {
                let (l, u) = (self.work.rows[i].lb, self.work.rows[i].ub);
                for (dir, side) in [(1, l), (-1, u)] {
                    if side.is_finite() {
                        cols.push(vec![(i, Q::from_integer(dir.into()))]);
                        cost.push(Q::one());
                    }
                }
            }
            if let Some(y) = exact_duals(m, &r.stat, &cols, &cost) {
                found = farkas(self, &y).or_else(|| farkas(self, &self.repair(&zero, y, asm_lo, asm_up)));
            }
        }
        Ok(found)
    }

    fn render(&mut self, rtp: &str, sol: Option<&[Q]>, s: &mut impl Write) -> std::io::Result<()> {
        self.stats.derivations = self.der.len();
        let n = self.n();
        writeln!(s, "% VIPR certificate written by feasible {}", env!("CARGO_PKG_VERSION"))?;
        writeln!(s, "VER 1.0")?;
        writeln!(s, "VAR {n}")?;
        for j in 0..n {
            writeln!(s, "x{j}")?;
        }
        let ints: Vec<usize> = (0..n).filter(|&j| self.model.cols[j].integer).collect();
        writeln!(s, "INT {}", ints.len())?;
        writeln!(s, "{}", ints.iter().map(|j| j.to_string()).collect::<Vec<_>>().join(" "))?;
        let obj: Vec<(usize, Q)> =
            (0..n).filter(|&j| self.model.cols[j].obj != 0.0).map(|j| (j, q(self.model.cols[j].obj))).collect();
        writeln!(s, "OBJ {}", if self.sign > 0.0 { "min" } else { "max" })?;
        writeln!(s, "{}", sparse(&obj))?;
        // (bound constraints of the CON section; derived implied bounds
        // are DER entries)
        writeln!(s, "CON {} {}", self.con.len(), self.num_con_bounds)?;
        for l in &self.con {
            writeln!(s, "{} {} {} {}", l.name, l.sense, fmt(&l.rhs), sparse(l.coefs.as_ref().unwrap()))?;
        }
        writeln!(s, "RTP {rtp}")?;
        match sol {
            Some(x) => {
                let nz: Vec<(usize, Q)> =
                    x.iter().enumerate().filter(|(_, v)| !v.is_zero()).map(|(j, v)| (j, v.clone())).collect();
                writeln!(s, "SOL 1\nbest {}", sparse(&nz))?;
            }
            None => {
                writeln!(s, "SOL 0")?;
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
        writeln!(s, "DER {}", self.der.len())?;
        for (k, l) in self.der.iter().enumerate() {
            let lhs = match &l.coefs {
                None => "OBJ".to_string(),
                Some(c) => sparse(c),
            };
            writeln!(s, "{} {} {} {} {{ {} }} {}", l.name, l.sense, fmt(&l.rhs), lhs, l.reason, last[self.con.len() + k])?;
        }
        Ok(())
    }
}

/// Keep the entries `v[i]` with `keep[i]`.
fn retain_mask<T>(v: &mut Vec<T>, keep: &[bool]) {
    let mut i = 0;
    v.retain(|_| {
        i += 1;
        keep[i - 1]
    });
}

fn fmt(v: &Q) -> String {
    // (multipliers may be unreduced)
    if v.denom().is_one() { v.numer().to_string() } else { v.reduced().to_string() }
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
    if stat.iter().filter(|s| **s == St::Basic).count() != m {
        return None;
    }
    // a basic slack's equation is y_i = 0: only the rows with nonbasic
    // slacks are unknowns, one equation per basic structural column
    let mut unk = vec![usize::MAX; m];
    let mut rows_of = Vec::new();
    for i in 0..m {
        if stat[i] != St::Basic {
            unk[i] = rows_of.len();
            rows_of.push(i);
        }
    }
    let (mut eqs, mut rhs) = (Vec::new(), Vec::new());
    for k in m..stat.len() {
        if stat[k] == St::Basic {
            eqs.push(cols[k - m].iter().filter(|(i, _)| unk[*i] != usize::MAX).map(|(i, a)| (unk[*i], a.clone())).collect());
            rhs.push(cost[k - m].clone());
        }
    }
    let sol = solve_sparse(eqs, rhs, rows_of.len())?;
    let mut y = vec![Q::zero(); m];
    for (u, i) in rows_of.into_iter().enumerate() {
        y[i] = sol[u].clone();
    }
    Some(y)
}

/// Solve the square sparse system `rows[r] . x = rhs[r]` (`n` unknowns) by
/// Gaussian elimination in rational arithmetic, pivoting on the sparsest
/// row and, in it, the sparsest column (bases are mostly triangular, so
/// fill-in stays small); `None` if singular.
fn solve_sparse(rows: Vec<Vec<(usize, Q)>>, mut rhs: Vec<Q>, n: usize) -> Option<Vec<Q>> {
    use std::collections::HashMap;
    if rows.len() != n {
        return None;
    }
    let mut rows: Vec<HashMap<usize, Q>> = rows
        .into_iter()
        .map(|r| {
            let mut h: HashMap<usize, Q> = HashMap::with_capacity(r.len());
            for (j, a) in r {
                *h.entry(j).or_insert_with(Q::zero) += a;
            }
            h.retain(|_, v| !v.is_zero());
            h
        })
        .collect();
    let mut col_rows: Vec<std::collections::HashSet<usize>> = vec![Default::default(); n];
    for (r, row) in rows.iter().enumerate() {
        for &j in row.keys() {
            col_rows[j].insert(r);
        }
    }
    let mut done = vec![false; n];
    // rows by count, lazily (stale entries skipped)
    let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(usize, usize)>> =
        rows.iter().enumerate().map(|(r, row)| std::cmp::Reverse((row.len(), r))).collect();
    let mut order: Vec<(usize, usize)> = Vec::with_capacity(n);
    while let Some(std::cmp::Reverse((len, r))) = heap.pop() {
        if done[r] || len != rows[r].len() {
            continue;
        }
        let &c = rows[r].keys().min_by_key(|&&j| (col_rows[j].len(), j))?;
        done[r] = true;
        order.push((r, c));
        let piv = rows[r][&c].clone();
        let others: Vec<usize> = col_rows[c].iter().copied().filter(|&o| !done[o]).collect();
        let prow: Vec<(usize, Q)> = rows[r].iter().map(|(j, v)| (*j, v.clone())).collect();
        for &j in rows[r].keys() {
            col_rows[j].remove(&r);
        }
        for o in others {
            let f = &rows[o][&c] / &piv;
            for (j, v) in &prow {
                let e = rows[o].entry(*j).or_insert_with(Q::zero);
                *e -= &f * v;
                if e.is_zero() {
                    rows[o].remove(j);
                    col_rows[*j].remove(&o);
                } else {
                    col_rows[*j].insert(o);
                }
            }
            let d = &f * &rhs[r];
            rhs[o] -= d;
            heap.push(std::cmp::Reverse((rows[o].len(), o)));
        }
    }
    if order.len() != n {
        return None;
    }
    // back substitution: a pivot row holds its column and later ones
    let mut x = vec![Q::zero(); n];
    for &(r, c) in order.iter().rev() {
        let mut v = rhs[r].clone();
        for (j, a) in &rows[r] {
            if *j != c {
                v -= a * &x[*j];
            }
        }
        x[c] = v / &rows[r][&c];
    }
    Some(x)
}

/// The LP's row duals as exact binary fractions, in both sign conventions
/// (the proof's validity does not depend on which is right).
/// They are rounded to multiples of `2^-bits`: any multipliers give a valid
/// proof, and short fractions keep the rational arithmetic cheap and the
/// certificate small.
fn float_duals(d: &[f64], bits: u32) -> Vec<Vec<Q>> {
    // unreduced k / 2^bits: sums over the common denominator need no gcd
    let scale = num_bigint::BigInt::from(1u64 << bits);
    let f = (1u64 << bits) as f64;
    let y: Vec<Q> = d
        .iter()
        .map(|&v| {
            let k = (v * f).round();
            if k == 0.0 || !k.is_finite() {
                Q::zero()
            } else if k.abs() < 9e18 {
                Q::new_raw(num_bigint::BigInt::from(k as i64), scale.clone())
            } else {
                Q::from_float(k).map_or_else(Q::zero, |n| n / Q::from_integer(scale.clone()))
            }
        })
        .collect();
    let neg: Vec<Q> = y.iter().map(|v| Q::new_raw(-v.numer(), v.denom().clone())).collect();
    vec![neg, y]
}

/// Rows (and the objective) scaled to 128-bit integers by a common
/// denominator, for the exact mismatch `t - A^T y` without rational
/// normalization after every operation.
struct IntRows {
    scale: i128,
    rows: Vec<Vec<(usize, i128)>>,
}

impl IntRows {
    fn new(rows_q: &[Vec<(usize, Q)>], model: &Model) -> Option<IntRows> {
        use num_integer::Integer;
        use num_traits::ToPrimitive;
        // common denominator of the row coefficients and the costs
        let mut scale = num_bigint::BigInt::from(1);
        let objs: Vec<Q> = model.cols.iter().map(|c| q(c.obj)).collect();
        for v in rows_q.iter().flatten().map(|(_, a)| a).chain(&objs) {
            scale = scale.lcm(v.denom());
            if scale.bits() > 70 {
                return None;
            }
        }
        let s = Q::from_integer(scale.clone());
        let rows = rows_q
            .iter()
            .map(|r| r.iter().map(|(j, a)| Some((*j, (a * &s).to_integer().to_i128()?))).collect::<Option<Vec<_>>>())
            .collect::<Option<Vec<_>>>()?;
        Some(IntRows { scale: scale.to_i128()?, rows })
    }

    /// Append a row if it fits the common scale (else the caller rebuilds).
    fn push(&mut self, row: &[(usize, Q)]) -> bool {
        use num_traits::ToPrimitive;
        let s = Q::from_integer(self.scale.into());
        let scaled: Option<Vec<(usize, i128)>> = row
            .iter()
            .map(|(j, a)| {
                let v = a * &s;
                if v.is_integer() { Some((*j, v.to_integer().to_i128()?)) } else { None }
            })
            .collect();
        scaled.map(|r| self.rows.push(r)).is_some()
    }

    /// `t - A^T y` over the rows `used` (row, side), exactly; `None` when
    /// the numbers do not fit 128-bit integers (the caller then uses
    /// rationals).
    fn mismatch(&self, t: &[Q], y: &[Q], used: &[(usize, usize)], n: usize) -> Option<(Vec<i128>, i128)> {
        use num_integer::Integer;
        use num_traits::ToPrimitive;
        // common denominator of the multipliers
        let mut yd = num_bigint::BigInt::from(1);
        for &(i, _) in used {
            yd = yd.lcm(y[i].denom());
            if yd.bits() > 40 {
                return None;
            }
        }
        // (integer operations only: y may be unreduced)
        let ys: Vec<(usize, i128)> =
            used.iter().map(|&(i, _)| Some((i, (y[i].numer() * (&yd / y[i].denom())).to_i128()?))).collect::<Option<Vec<_>>>()?;
        let yd = yd.to_i128()?;
        // g * scale * yd = t * scale * yd - sum_i (y_i yd) (a_ij scale)
        let mut g: Vec<i128> = Vec::with_capacity(n);
        for tj in t {
            let (tn, td) = (tj.numer().to_i128()?, tj.denom().to_i128()?);
            let ts = tn.checked_mul(self.scale)?;
            if ts % td != 0 {
                return None;
            }
            g.push((ts / td).checked_mul(yd)?);
        }
        for &(i, yi) in &ys {
            for &(j, a) in &self.rows[i] {
                g[j] = g[j].checked_sub(yi.checked_mul(a)?)?;
            }
        }
        Some((g, self.scale.checked_mul(yd)?))
    }
}
