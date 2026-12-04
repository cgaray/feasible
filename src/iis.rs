//! Irreducible infeasible subsystems: for an infeasible model, a set of its
//! constraints and variable bounds that is infeasible by itself and becomes
//! feasible when any one of them is dropped.
//!
//! 1. An *elastic* LP lets every constraint and finite bound be violated at
//!    unit cost. If its optimum is positive the LP relaxation is infeasible,
//!    and the constraints and bounds with non-zero duals carry a Farkas
//!    proof: an IIS lies among them (for MIPs whose relaxation is feasible,
//!    every constraint and bound is a candidate).
//! 2. QuickXplain (Junker 2004) shrinks the candidates to an irreducible set
//!    with `O(k log n)` feasibility checks (`k` the IIS size), each a solve of
//!    the model restricted to a subset (integrality included).
//!
//! If a feasibility check cannot decide (time limit), the element is kept:
//! the result is still infeasible but not proven irreducible
//! ([`Iis::minimal`]).

use std::time::Duration;

use crate::time::Instant;

use crate::problem::{Constr, LinExpr, Problem, Sense, Var};
use crate::solve::solve_problem;
use crate::{Error, Model, Options, Outcome};

/// One member of an infeasible subsystem.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IisMember {
    /// A constraint (both of its sides, for a ranged row).
    Constr(Constr),
    /// The lower bound of a variable.
    Lower(Var),
    /// The upper bound of a variable.
    Upper(Var),
}

/// An irreducible infeasible subsystem (see [`Model::compute_iis`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Iis {
    /// The constraints and variable bounds of the subsystem. Integrality
    /// restrictions are always part of it.
    pub members: Vec<IisMember>,
    /// Whether every member was proven necessary (false if a feasibility
    /// check hit the time limit; the subsystem is infeasible either way).
    pub minimal: bool,
}

impl Iis {
    /// The constraints of the subsystem.
    pub fn constrs(&self) -> impl Iterator<Item = Constr> + '_ {
        self.members.iter().filter_map(|m| if let IisMember::Constr(c) = m { Some(*c) } else { None })
    }
}

impl Model {
    /// Find an irreducible infeasible subsystem (IIS) of an infeasible model:
    /// constraints and variable bounds that cannot hold together, each one
    /// needed for that. Returns `Ok(None)` if the model is feasible.
    ///
    /// `opts.time_limit` bounds the whole search; without it each
    /// feasibility check is limited to 5 seconds (with relaxed bounds an
    /// integer-infeasible subsystem can have an unbounded search tree).
    /// Other options apply to every check.
    ///
    /// ```
    /// use feasible::{Model, Sense, Options, IisMember};
    /// let mut m = Model::new(Sense::Minimize);
    /// let x = m.add_var(0.0..=10.0, 1.0);
    /// let y = m.add_var(0.0..=10.0, 1.0);
    /// let budget = m.add_constr(x + y, ..=5.0);
    /// let need = m.add_constr(x + 2.0 * y, 12.0..);
    /// m.add_constr(x - y, ..=100.0); // irrelevant
    /// let iis = m.compute_iis(&Options::default()).unwrap().expect("infeasible");
    /// // x + y <= 5, x + 2y >= 12 and y <= 10 cannot hold together
    /// assert!(iis.members.contains(&IisMember::Constr(budget)));
    /// assert!(iis.members.contains(&IisMember::Constr(need)));
    /// assert!(iis.minimal);
    /// ```
    pub fn compute_iis(&self, opts: &Options) -> Result<Option<Iis>, Error> {
        compute_iis_problem(&self.prob, opts)
    }
}

fn compute_iis_problem(prob: &Problem, opts: &Options) -> Result<Option<Iis>, Error> {
    let start = Instant::now();
    let deadline = opts.time_limit.and_then(|t| start.checked_add(t));
    let all = all_members(prob);
    let mut oracle = Oracle { prob, opts, deadline, undecided: false, checks: 0 };
    if oracle.feasible(&all)? {
        if oracle.undecided {
            return Err(Error::Unsupported("iis: limit reached before feasibility could be decided".into()));
        }
        return Ok(None);
    }
    // candidates: the support of an elastic LP's duals when the LP
    // relaxation is infeasible, everything otherwise
    let cands = match elastic_support(prob, opts)? {
        Some(support) if !oracle.feasible(&support)? => support,
        _ => all,
    };
    oracle.undecided = false;
    let members = quickxplain(&mut oracle, &[], &cands, false)?;
    let minimal = !oracle.undecided;
    if opts.verbose {
        eprintln!(
            "iis: {} of {} candidates, {} feasibility checks, {:.2?}{}",
            members.len(),
            cands.len(),
            oracle.checks,
            start.elapsed(),
            if minimal { "" } else { " (not proven irreducible)" }
        );
    }
    let mut members = members;
    members.sort();
    Ok(Some(Iis { members, minimal }))
}

/// Every constraint and finite variable bound.
fn all_members(prob: &Problem) -> Vec<IisMember> {
    let mut all: Vec<IisMember> = prob.constrs().map(IisMember::Constr).collect();
    for v in prob.vars() {
        let (l, u) = prob.bounds(v);
        // binary/integer domains: a bound only matters if it is finite
        if l.is_finite() {
            all.push(IisMember::Lower(v));
        }
        if u.is_finite() {
            all.push(IisMember::Upper(v));
        }
    }
    all
}

/// The problem restricted to `keep`: other constraints are dropped (made
/// free) and other bounds relaxed to infinity; the objective is zero.
fn restricted(prob: &Problem, keep: &[IisMember]) -> Problem {
    let mut m = prob.clone();
    let mut row = vec![false; prob.num_constrs()];
    let (mut lo, mut up) = (vec![false; prob.num_vars()], vec![false; prob.num_vars()]);
    for k in keep {
        match *k {
            IisMember::Constr(c) => row[c.index()] = true,
            IisMember::Lower(v) => lo[v.index()] = true,
            IisMember::Upper(v) => up[v.index()] = true,
        }
    }
    for c in prob.constrs() {
        if !row[c.index()] {
            m.set_constr_bounds(c, (f64::NEG_INFINITY, f64::INFINITY));
        }
    }
    for v in prob.vars() {
        let (l, u) = prob.bounds(v);
        let l = if lo[v.index()] { l } else { f64::NEG_INFINITY };
        let u = if up[v.index()] { u } else { f64::INFINITY };
        m.set_bounds(v, (l, u));
        m.set_obj(v, 0.0);
    }
    m.set_obj_offset(0.0);
    m.quad.clear();
    m
}

/// Elastic LP: every row and finite bound may be violated at unit cost.
/// Returns the members with non-zero duals if the LP relaxation is
/// infeasible (positive optimum), `None` if it is feasible.
fn elastic_support(prob: &Problem, opts: &Options) -> Result<Option<Vec<IisMember>>, Error> {
    let mut e = Problem::new(Sense::Minimize);
    let x: Vec<Var> = prob.vars().map(|_| e.add_var(.., 0.0)).collect();
    let mut owner: Vec<IisMember> = Vec::new();
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); prob.num_constrs()];
    for (j, col) in prob.cols.iter().enumerate() {
        for &(i, a) in &col.coefs {
            rows[i].push((j, a));
        }
    }
    for c in prob.constrs() {
        let mut expr = LinExpr::new();
        for &(j, a) in &rows[c.index()] {
            expr.add_term(x[j], a);
        }
        let (l, u) = prob.constr_bounds(c);
        if l.is_finite() {
            expr.add_term(e.add_var(0.0.., 1.0), 1.0);
        }
        if u.is_finite() {
            expr.add_term(e.add_var(0.0.., 1.0), -1.0);
        }
        e.add_constr(expr, (l, u));
        owner.push(IisMember::Constr(c));
    }
    for v in prob.vars() {
        let (l, u) = prob.bounds(v);
        if l.is_finite() {
            let r = e.add_var(0.0.., 1.0);
            e.add_constr(x[v.index()] + r, l..);
            owner.push(IisMember::Lower(v));
        }
        if u.is_finite() {
            let t = e.add_var(0.0.., 1.0);
            e.add_constr(x[v.index()] - t, ..=u);
            owner.push(IisMember::Upper(v));
        }
    }
    let o = Options {
        relax_integrality: true,
        objective_cutoff: None,
        mip_start: None,
        warm_start: None,
        progress: None,
        ..opts.clone()
    };
    let Outcome::Optimal(sol) = solve_problem(&e, &o)? else { return Ok(None) };
    if sol.objective() <= 1e-7 {
        return Ok(None);
    }
    let support =
        e.constrs().zip(&owner).filter(|(c, _)| sol.dual(*c).is_some_and(|y| y.abs() > 1e-9)).map(|(_, &m)| m).collect();
    Ok(Some(support))
}

/// Time limit of one feasibility check when the search has no overall limit.
const CHECK_TIME: Duration = Duration::from_secs(5);

/// Feasibility checks of restricted models.
struct Oracle<'a> {
    prob: &'a Problem,
    opts: &'a Options,
    deadline: Option<Instant>,
    /// Set when a check could not decide (counted as feasible).
    undecided: bool,
    checks: usize,
}

impl Oracle<'_> {
    fn feasible(&mut self, keep: &[IisMember]) -> Result<bool, Error> {
        if self.opts.interrupt.as_ref().is_some_and(|i| i.is_triggered()) {
            self.undecided = true;
            return Ok(true);
        }
        let time_limit = Some(match self.deadline {
            Some(d) => {
                let now = Instant::now();
                if now >= d {
                    self.undecided = true;
                    return Ok(true);
                }
                d.saturating_duration_since(now)
            }
            None => CHECK_TIME,
        });
        self.checks += 1;
        let sub = restricted(self.prob, keep);
        let o = Options {
            time_limit,
            objective_cutoff: None,
            mip_start: None,
            warm_start: None,
            progress: None,
            verbose: false,
            ..self.opts.clone()
        };
        Ok(match solve_problem(&sub, &o)? {
            Outcome::Infeasible => false,
            Outcome::Optimal(_) | Outcome::Unbounded | Outcome::Stopped { best: Some(_), .. } => true,
            Outcome::Stopped { best: None, .. } => {
                self.undecided = true;
                true
            }
        })
    }
}

/// QuickXplain: a minimal subset of `cands` that is infeasible together with
/// `base` (which is assumed feasible when `checked` is false at the top
/// level; `base + cands` is infeasible).
fn quickxplain(o: &mut Oracle, base: &[IisMember], cands: &[IisMember], delta: bool) -> Result<Vec<IisMember>, Error> {
    if delta && !o.feasible(base)? {
        return Ok(Vec::new());
    }
    if cands.is_empty() {
        return Ok(Vec::new());
    }
    if cands.len() == 1 {
        return Ok(cands.to_vec());
    }
    let (c1, c2) = cands.split_at(cands.len() / 2);
    let b1: Vec<IisMember> = base.iter().chain(c1).copied().collect();
    let d2 = quickxplain(o, &b1, c2, !c1.is_empty())?;
    let b2: Vec<IisMember> = base.iter().chain(&d2).copied().collect();
    let d1 = quickxplain(o, &b2, c1, !d2.is_empty())?;
    Ok(d1.into_iter().chain(d2).collect())
}
