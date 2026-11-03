//! Solver options and results.

use std::ops::Index;
use std::time::Duration;

use crate::model::{Constr, Var};

/// Simplex variant used for LPs (and for MIP node relaxations).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Method {
    /// Dual simplex when the start basis is dual feasible, primal otherwise.
    #[default]
    Auto,
    /// Primal simplex only.
    Primal,
    /// Interior point (barrier) method followed by crossover to an optimal
    /// basis. Falls back to the dual simplex when warm starting.
    Barrier,
    /// First-order restarted PDHG (PDLP) followed by crossover to an
    /// optimal basis. Falls back to the dual simplex when warm starting.
    Pdlp,
}

/// Branching variable selection for MIPs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Branching {
    FirstFractional,
    LastFractional,
    MostFractional,
    /// Pseudocost branching initialized by strong branching.
    #[default]
    Pseudocost,
}

/// Node selection for MIPs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NodeSelection {
    DepthFirst,
    BestBound,
    /// Dive after branching, backtrack to the best-bound node.
    #[default]
    Hybrid,
}

/// Solver options. Construct with `Options::default()` and adjust fields.
#[derive(Debug, Clone)]
pub struct Options {
    pub time_limit: Option<Duration>,
    pub iteration_limit: Option<u64>,
    pub node_limit: Option<u64>,
    /// Relative MIP gap at which branch-and-bound stops.
    pub mip_gap: f64,
    /// Tolerance used to decide integrality.
    pub int_tol: f64,
    /// Primal feasibility tolerance (relative to bound magnitude).
    pub primal_tol: f64,
    /// Dual feasibility tolerance.
    pub dual_tol: f64,
    pub method: Method,
    pub branching: Branching,
    pub node_selection: NodeSelection,
    /// Starting basis (e.g. from a previous [`Solution::basis`]).
    pub warm_start: Option<Basis>,
    /// Ignore integrality and solve the LP relaxation.
    pub relax_integrality: bool,
    /// Simplify the model before solving (skipped when warm starting).
    pub presolve: bool,
    /// Add Gomory cuts at the root of the MIP search.
    pub cuts: bool,
    /// Worker threads for the MIP tree search (0 = number of cores, max 16).
    pub threads: usize,
    /// A known solution (values for all variables, model order) to start the
    /// MIP search from. Its integer values are fixed and the remaining LP is
    /// solved to complete it; if feasible, it serves as the initial incumbent.
    pub mip_start: Option<Vec<f64>>,
    /// Objective cutoff for the MIP search, in the model's sense (internal).
    #[doc(hidden)]
    pub cutoff: Option<f64>,
    /// Race several LP variants (presolve on/off, perturbation seeds) in
    /// parallel threads and return the first result (LPs only).
    pub concurrent: bool,
    /// Thread budget of one LP solve (internal; 0 = all cores).
    #[doc(hidden)]
    pub lp_threads: usize,
    /// Perturbation seed of the simplex (internal).
    #[doc(hidden)]
    pub lp_seed: u64,
    /// External interruption flag (internal).
    #[doc(hidden)]
    pub interrupt: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Number of root restarts already performed (internal).
    #[doc(hidden)]
    pub restart_depth: u8,
    /// Nesting depth of sub-MIP heuristics (internal; leave at 0).
    #[doc(hidden)]
    pub heuristic_depth: u8,
    /// Detect formulation symmetry of MIPs and prune symmetric parts of the
    /// search (orbitopal fixing, lexicographic leader constraints).
    pub symmetry: bool,
    /// Print progress to stderr.
    pub verbose: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            time_limit: None,
            iteration_limit: None,
            node_limit: None,
            mip_gap: 1e-6,
            int_tol: 1e-6,
            primal_tol: 1e-7,
            dual_tol: 1e-7,
            method: Method::Auto,
            branching: Branching::default(),
            node_selection: NodeSelection::default(),
            warm_start: None,
            relax_integrality: false,
            presolve: true,
            cuts: true,
            threads: 0,
            heuristic_depth: 0,
            restart_depth: 0,
            concurrent: true,
            mip_start: None,
            cutoff: None,
            lp_seed: 0x2545F4914F6CDD1D,
            lp_threads: 0,
            interrupt: None,
            symmetry: true,
            verbose: false,
        }
    }
}

/// Which limit stopped the solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Limit {
    Time,
    Iterations,
    Nodes,
}

/// Result of [`Model::solve`](crate::Model::solve).
#[derive(Debug, Clone)]
pub enum Outcome {
    /// Proven optimal (for MIPs: within the requested gap).
    Optimal(Solution),
    /// The model has no feasible solution.
    Infeasible,
    /// The objective is unbounded (for MIPs: the LP relaxation is unbounded).
    Unbounded,
    /// A limit was hit; contains the best solution found, if any.
    Stopped { limit: Limit, best: Option<Solution> },
}

impl Outcome {
    /// The optimal solution, if the model was solved to optimality.
    pub fn into_optimal(self) -> Option<Solution> {
        match self {
            Outcome::Optimal(s) => Some(s),
            _ => None,
        }
    }

    /// The best solution available (optimal or the incumbent at a limit).
    pub fn solution(&self) -> Option<&Solution> {
        match self {
            Outcome::Optimal(s) => Some(s),
            Outcome::Stopped { best, .. } => best.as_ref(),
            _ => None,
        }
    }

    pub fn is_optimal(&self) -> bool {
        matches!(self, Outcome::Optimal(_))
    }
}

/// Status of a variable or constraint in a simplex basis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BasisStatus {
    Basic,
    AtLower,
    AtUpper,
    /// Non-basic free variable at zero.
    Free,
    /// Non-basic fixed variable.
    Fixed,
}

/// A simplex basis, usable as a warm start for a modified model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Basis {
    pub(crate) constrs: Vec<BasisStatus>,
    pub(crate) vars: Vec<BasisStatus>,
}

impl Basis {
    pub fn var_status(&self, v: Var) -> BasisStatus {
        self.vars[v.0]
    }

    pub fn constr_status(&self, c: Constr) -> BasisStatus {
        self.constrs[c.0]
    }
}

/// Solver statistics.
#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub iterations: u64,
    pub nodes: u64,
    pub solve_time: Duration,
    /// Best proven bound on the objective (MIP); equals the objective for LPs.
    pub best_bound: f64,
}

/// A primal (and for LPs, dual) solution.
#[derive(Debug, Clone)]
pub struct Solution {
    pub(crate) objective: f64,
    pub(crate) x: Vec<f64>,
    pub(crate) activities: Vec<f64>,
    pub(crate) duals: Option<Vec<f64>>,
    pub(crate) reduced_costs: Option<Vec<f64>>,
    pub(crate) basis: Option<Basis>,
    pub(crate) stats: Stats,
    /// Proven bound on the optimal value (LP only), see [`Solution::certified_bound`].
    pub(crate) certified: Option<f64>,
}

impl Solution {
    pub fn objective(&self) -> f64 {
        self.objective
    }

    pub fn value(&self, v: Var) -> f64 {
        self.x[v.0]
    }

    /// Values of all variables, indexed by [`Var::index`].
    pub fn values(&self) -> &[f64] {
        &self.x
    }

    /// Value of the constraint's linear expression.
    pub fn activity(&self, c: Constr) -> f64 {
        self.activities[c.0]
    }

    /// Dual value (shadow price) of a constraint; `None` for MIP solutions.
    pub fn dual(&self, c: Constr) -> Option<f64> {
        self.duals.as_ref().map(|d| d[c.0])
    }

    /// Reduced cost of a variable; `None` for MIP solutions.
    pub fn reduced_cost(&self, v: Var) -> Option<f64> {
        self.reduced_costs.as_ref().map(|d| d[v.0])
    }

    /// Optimal basis (LP only).
    pub fn basis(&self) -> Option<&Basis> {
        self.basis.as_ref()
    }

    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// A mathematically proven bound on the optimal value of an LP (lower
    /// bound when minimizing, upper bound when maximizing), computed from
    /// the duals with outward-rounded arithmetic, so it holds regardless of
    /// floating-point error in the solver (Neumaier & Shcherbina 2004).
    /// Together with [`Solution::objective`] it brackets the true optimum.
    /// `None` for MIP solutions, and when no finite proven bound could be
    /// derived (e.g. a column without finite implied bounds whose computed
    /// reduced cost has the wrong sign by round-off).
    pub fn certified_bound(&self) -> Option<f64> {
        self.certified
    }
}

impl Index<Var> for Solution {
    type Output = f64;
    fn index(&self, v: Var) -> &f64 {
        &self.x[v.0]
    }
}

/// Unrecoverable solver failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolveError {
    /// Numerical difficulties the solver could not recover from.
    Numerical(String),
    /// The requested operation is not supported for this model (e.g. exact
    /// solving of a MIP).
    Unsupported(String),
}

impl std::fmt::Display for SolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SolveError::Numerical(s) => write!(f, "numerical failure: {s}"),
            SolveError::Unsupported(s) => write!(f, "unsupported: {s}"),
        }
    }
}

impl std::error::Error for SolveError {}
