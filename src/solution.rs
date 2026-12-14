//! Solver options and results.

use std::ops::Index;
use std::time::Duration;

use crate::problem::{Constr, Var};

/// Simplex variant used for LPs (and for MIP node relaxations).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Method {
    /// Dual simplex, except from a [warm start](Options::warm_start) basis that is primal
    /// feasible and only dual infeasible, as the optimal basis of the same model under
    /// another objective is: the primal simplex walks on from that one.
    #[default]
    Auto,
    /// Primal simplex.
    ///
    /// A feasible basis comes first, found by the dual simplex on the model with its
    /// objective set aside, unless the start basis is feasible already. The primal simplex
    /// then optimizes from it.
    ///
    /// It reports a model infeasible only when it can prove it. If no feasible point is
    /// found and the proof does not hold, as happens when the violations left are rounding
    /// noise, the dual simplex solves the model instead.
    Primal,
    /// Interior point (barrier) method followed by crossover to an optimal
    /// basis. Falls back to the dual simplex when warm starting.
    Barrier,
    /// Matrix-free restarted Primal–Dual Hybrid Gradient (PDLP) method followed
    /// by crossover + simplex clean-up to an optimal basis.
    Pdlp,
}

/// Branching variable selection for MIPs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Branching {
    /// Branch on the first fractional integer variable in column order.
    FirstFractional,
    /// Branch on the last fractional integer variable in column order.
    LastFractional,
    /// Branch on the variable whose fractional part is closest to `0.5`.
    MostFractional,
    /// Pseudocost branching initialized by strong branching.
    #[default]
    Pseudocost,
}

/// Node selection for MIPs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NodeSelection {
    /// Explore the deepest open node first.
    DepthFirst,
    /// Always explore the open node with the best relaxation bound.
    BestBound,
    /// Dive after branching, backtrack to the best-bound node.
    #[default]
    Hybrid,
}

/// Solver options.
///
/// Start from the defaults and chain the settings you need:
///
/// ```
/// use std::time::Duration;
/// use feasible::Options;
///
/// let opts = Options::default().time_limit(Duration::from_secs(60)).threads(4).mip_gap(1e-4);
/// assert_eq!(opts.threads, 4);
/// ```
///
/// Setters of optional settings take a value or an `Option` (`None` clears
/// the setting). The fields are public for reading and can also be
/// assigned directly;
/// the struct is `#[non_exhaustive]` so that new options can be added
/// without breaking code.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Options {
    /// Stop after this long and return the best solution found.
    pub time_limit: Option<Duration>,
    /// Stop after this many simplex iterations (in total, for a MIP).
    pub iteration_limit: Option<u64>,
    /// Stop the MIP search after this many nodes.
    pub node_limit: Option<u64>,
    /// Relative gap between the best solution and the proven bound at which
    /// a MIP counts as solved (default `1e-6`).
    pub mip_gap: f64,
    /// A MIP value counts as integral within this distance (default `1e-6`).
    pub int_tol: f64,
    /// Primal feasibility tolerance, relative to bound magnitudes (default `1e-7`).
    pub primal_tol: f64,
    /// Dual feasibility (optimality) tolerance (default `1e-7`).
    pub dual_tol: f64,
    /// LP algorithm (default [`Method::Auto`]).
    pub method: Method,
    /// MIP branching rule (default pseudocost with strong branching).
    pub branching: Branching,
    /// MIP node selection (default: best bound with diving).
    pub node_selection: NodeSelection,
    /// Start the simplex from this basis, e.g. [`Solution::basis`] of an
    /// earlier solve of a slightly different model.
    ///
    /// The basis must have one status for each constraint and each variable of the
    /// model being solved; a solve given one of any other size returns
    /// [`Error::InvalidModel`]. A basis stops fitting when the model changes shape: a
    /// row or column added after it was taken, or a model read back from a file that
    /// does not keep the order.
    pub warm_start: Option<Basis>,
    /// Ignore integrality and solve the LP relaxation.
    pub relax_integrality: bool,
    /// Simplify the model before solving (default on; skipped when warm
    /// starting, unless [`Options::presolve_warm_start`] is set).
    pub presolve: bool,
    /// Presolve even when a warm basis is given (default off).
    ///
    /// A warm basis belongs to the model as it stands and presolve changes the model, so a
    /// warm start ordinarily turns presolve off. On a model the reductions cut down sharply
    /// that is a poor trade: the reduced model can be cheap enough to solve from scratch that
    /// it beats solving the whole one from a good basis. With this set, presolve runs anyway
    /// and the basis is projected onto the reduced model, which makes it a starting point
    /// rather than the optimal basis it was.
    pub presolve_warm_start: bool,
    /// Read the model's numbers as decimals in an exact solve (default off).
    ///
    /// `Model::solve_exact` takes every `f64` as the rational it is. A model typed or
    /// parsed from decimals is a slightly different model once it is in `f64`s: `0.1`,
    /// `0.2` and `-0.3` sum to zero as written and to `5.6e-17` as stored, which is
    /// enough to turn a free variable into one fixed at zero. With this set, each
    /// `f64` is read as the shortest decimal that rounds to it, which is the number
    /// that was written, and the answer is exact for that model. Numbers that are
    /// the result of floating-point arithmetic, rather than typed or parsed, have
    /// no shorter decimal and are read as themselves.
    ///
    /// The solve fails with `Error::Unsupported` if the model cannot be made
    /// integral within `2^53` by powers of ten (numbers with many decimal places
    /// next to large ones). Floating-point solves ignore this option.
    pub exact_decimal: bool,
    /// Generate cutting planes for MIPs (default on).
    pub cuts: bool,
    /// Threads to use in total: MIP tree-search workers and the threads of
    /// a single LP solve. `0` (the default) uses all cores (at most 16
    /// MIP workers); `1` runs fully serially.
    pub threads: usize,
    /// A known solution (one value per variable, in model order) to start
    /// the MIP search from. Its integer values are fixed and the remaining
    /// LP is solved to complete it; if feasible, it becomes the first
    /// incumbent.
    pub mip_start: Option<Vec<f64>>,
    /// Only solutions strictly better than this objective value are of
    /// interest: the MIP search prunes everything that cannot beat it.
    pub objective_cutoff: Option<f64>,
    /// On multi-core machines, race the simplex against the barrier method
    /// on large LPs and use the first result (default on).
    pub concurrent: bool,
    /// Seed of the random perturbations of the simplex method. Different
    /// seeds give different (equally valid) solution paths.
    pub seed: u64,
    /// Detect symmetric MIP formulations and skip symmetric parts of the
    /// search (default on).
    pub symmetry: bool,
    /// Maximum number of distinct feasible MIP solutions retained in
    /// [`Solution::pool`] (default `1`, keeping only the best incumbent).
    pub pool_limit: usize,
    /// Print progress to stderr.
    pub verbose: bool,
    /// Stop the solve when this handle is triggered (from another thread);
    /// see [`Interrupt`].
    pub interrupt: Option<Interrupt>,
    /// Called with a [`Progress`] snapshot when the MIP search finds a new
    /// solution and about once a second while it runs.
    pub progress: Option<ProgressCallback>,
    pub(crate) internal: Internal,
}

/// Stops a running solve from another thread (or a Ctrl-C handler): the
/// solve returns [`Outcome::Stopped`] with [`Limit::Interrupted`] and the
/// best solution found so far.
///
/// ```
/// let stop = feasible::Interrupt::new();
/// let opts = feasible::Options::default().interrupt(&stop);
/// // ... in another thread, while `model.solve(&opts)` runs:
/// stop.trigger();
/// # assert!(stop.is_triggered());
/// ```
#[derive(Debug, Clone, Default)]
pub struct Interrupt(pub(crate) std::sync::Arc<std::sync::atomic::AtomicBool>);

impl Interrupt {
    /// A new, untriggered handle.
    pub fn new() -> Self {
        Self::default()
    }
    /// Ask every solve using this handle to stop as soon as possible.
    pub fn trigger(&self) {
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
    }
    /// Whether [`trigger`](Self::trigger) has been called.
    pub fn is_triggered(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// What prompted a [`Progress`] report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProgressEvent {
    /// The root node is solved (cuts included).
    Root,
    /// A new best solution was found.
    Solution,
    /// Periodic report while the search runs.
    Heartbeat,
}

/// A snapshot of a running MIP solve, passed to [`Options::on_progress`].
/// Objective values are in the model's own sense and scale.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Progress {
    /// Reason this progress callback was invoked.
    pub event: ProgressEvent,
    /// Time since the solve started.
    pub elapsed: Duration,
    /// Branch-and-bound nodes processed.
    pub nodes: u64,
    /// Nodes waiting to be processed.
    pub open_nodes: usize,
    /// Simplex iterations so far.
    pub iterations: u64,
    /// Objective of the best solution found, if any.
    pub incumbent: Option<f64>,
    /// Proven bound on the optimal objective.
    pub bound: f64,
}

impl Progress {
    /// Relative gap between the incumbent and the bound (`None` without a
    /// solution or finite bound).
    pub fn gap(&self) -> Option<f64> {
        let z = self.incumbent?;
        if !z.is_finite() || !self.bound.is_finite() {
            return None;
        }
        Some(if z == self.bound { 0.0 } else { (z - self.bound).abs() / z.abs().max(self.bound.abs()).max(1e-10) })
    }
}

/// A progress callback (see [`Options::on_progress`]).
#[derive(Clone)]
pub struct ProgressCallback(pub(crate) std::sync::Arc<dyn Fn(&Progress) + Send + Sync>);

impl std::fmt::Debug for ProgressCallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ProgressCallback")
    }
}

/// One branching step of the MIP search tree (recorded when requested, so
/// certificate verification can follow the same tree).
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)] // fields are read under the `exact` feature
pub(crate) struct TreeSplit {
    pub node: u64,
    pub col: usize,
    pub k: f64,
    pub down: u64,
    pub up: u64,
}

/// Result of an internal lazy-cut callback (used by single-tree MIQP outer
/// approximation) evaluated at an integer-feasible model-space candidate `x`.
pub(crate) struct LazyCutResult {
    /// Globally valid linear cuts `sum a_j x_j >= rhs` in model space.
    pub cuts: Vec<(Vec<(usize, f64)>, f64)>,
    /// Optional polished feasible solution in model space that satisfies all
    /// lazy constraints (e.g. from fixed-integer QP polishing).
    pub polished: Option<Vec<f64>>,
    /// True when the callback conclusively resolved an integer leaf (either
    /// proved it infeasible or evaluated/solved its exact completion).
    pub leaf_resolved: bool,
}

/// Thread-safe lazy-cut callback invoked with model-space `x` and `is_integer`
/// (`true` at integer-feasible solutions for exact separation + polishing,
/// `false` at fractional node LPs for cheap globally valid gradient cuts).
#[derive(Clone)]
pub(crate) struct LazyCutCallback(pub(crate) std::sync::Arc<dyn Fn(&[f64], bool) -> LazyCutResult + Send + Sync>);

impl std::fmt::Debug for LazyCutCallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LazyCutCallback")
    }
}

/// Coupling structure of a MIP master problem.
#[derive(Debug, Clone, Default)]
pub(crate) enum MasterKind {
    /// Pure linear MIP (`Problem` contains the complete objective and constraints).
    #[default]
    Linear,
    /// Single-tree outer-approximation master whose continuous epigraph /
    /// nonlinear coupling is enforced dynamically by a lazy-cut callback.
    LazyOuterApprox(LazyCutCallback),
}

impl MasterKind {
    /// True when dual-based linear reductions (TU shortcut, dual-singleton
    /// implied integers, linear symmetry, LP polishing) are sound.
    #[inline]
    pub(crate) fn allows_linear_dual_reductions(&self) -> bool {
        matches!(self, MasterKind::Linear)
    }

    /// Underlying lazy-cut callback when in outer-approximation mode.
    #[inline]
    pub(crate) fn lazy_callback(&self) -> Option<&LazyCutCallback> {
        match self {
            MasterKind::Linear => None,
            MasterKind::LazyOuterApprox(cb) => Some(cb),
        }
    }
}

/// Settings used by the solver itself (race variants, sub-MIP heuristics,
/// restarts); not part of the public API.
#[derive(Debug, Clone, Default)]
pub(crate) struct Internal {
    /// Thread budget of one LP solve; `None` means `Options::threads`.
    pub lp_threads: Option<usize>,
    /// Set from outside to stop the solve (LP races).
    pub interrupt: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Root restarts already performed.
    pub restart_depth: u8,
    /// Nesting depth of sub-MIP heuristics.
    pub heuristic_depth: u8,
    /// Start of the user's solve call (progress reports time from here).
    pub started: Option<crate::time::Instant>,
    /// Records the branchings of the search (certificates follow them).
    pub tree: Option<std::sync::Arc<std::sync::Mutex<Vec<TreeSplit>>>>,
    /// Optional out-slot for the proven user-space dual bound when a MIP stops
    /// without an incumbent (used by `solve_from_start` and restarts).
    pub best_bound_out: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
    /// Debug solution loaded from `FEASIBLE_DEBUG_SOLUTION` (model space).
    pub debug_x: Option<Vec<f64>>,
    /// MIP master coupling kind (`Linear` vs. `LazyOuterApprox`).
    pub master: MasterKind,
}

impl Options {
    /// Thread budget of one LP solve.
    pub(crate) fn lp_threads(&self) -> usize {
        self.internal.lp_threads.unwrap_or(self.threads)
    }

    /// Derive options for an auxiliary feasibility sub-solve: strips any user
    /// objective cutoff, warm/MIP start, progress callback, and internal hooks.
    pub(crate) fn for_feasibility_check(&self, time_limit: Option<Duration>) -> Self {
        Options {
            time_limit,
            objective_cutoff: None,
            mip_start: None,
            warm_start: None,
            progress: None,
            verbose: false,
            internal: Internal::default(),
            ..self.clone()
        }
    }

    /// Derive options for re-solving continuous columns with integers fixed.
    pub(crate) fn for_fixed_int_polish(&self) -> Self {
        Options {
            relax_integrality: true,
            mip_start: None,
            warm_start: None,
            concurrent: false,
            threads: 1,
            verbose: false,
            progress: None,
            internal: Internal { lp_threads: None, ..self.internal.clone() },
            ..self.clone()
        }
    }

    /// Derive options for one LP racer inside `solve_concurrent`.
    pub(crate) fn for_concurrent_racer(
        &self,
        method: Method,
        lp_threads: usize,
        seed: u64,
        flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> Self {
        Options {
            method,
            seed,
            concurrent: false,
            verbose: false,
            internal: Internal { lp_threads: Some(lp_threads), interrupt: Some(flag), ..self.internal.clone() },
            ..self.clone()
        }
    }

    /// Derive options for a single-tree outer-approximation MILP master.
    pub(crate) fn for_oa_master(
        &self,
        time_limit: Option<Duration>,
        objective_cutoff: Option<f64>,
        cb: LazyCutCallback,
        bound_out: std::sync::Arc<std::sync::atomic::AtomicU64>,
        progress: Option<ProgressCallback>,
    ) -> Self {
        Options {
            threads: self.threads,
            int_tol: self.int_tol,
            primal_tol: self.primal_tol,
            dual_tol: self.dual_tol,
            presolve: false,
            presolve_warm_start: false,
            exact_decimal: self.exact_decimal,
            cuts: self.cuts,
            symmetry: false,
            mip_gap: self.mip_gap,
            verbose: self.verbose,
            time_limit,
            objective_cutoff,
            interrupt: self.interrupt.clone(),
            progress,
            internal: Internal {
                master: MasterKind::LazyOuterApprox(cb),
                best_bound_out: Some(bound_out),
                ..Internal::default()
            },
            ..Options::default()
        }
    }

    /// Stop after `limit` and return the best solution found.
    pub fn time_limit(mut self, limit: impl Into<Option<Duration>>) -> Self {
        self.time_limit = limit.into();
        self
    }
    /// Stop when `handle` is triggered (see [`Interrupt`]).
    pub fn interrupt(mut self, handle: &Interrupt) -> Self {
        self.interrupt = Some(handle.clone());
        self
    }
    /// Call `f` with a [`Progress`] snapshot when a MIP solve finds a new
    /// solution and about once a second while it runs. `f` runs on solver
    /// threads, so it should be quick.
    ///
    /// ```
    /// let opts = feasible::Options::default().on_progress(|p| {
    ///     if let Some(gap) = p.gap() {
    ///         eprintln!("{:>8} nodes  gap {:.2}%", p.nodes, 100.0 * gap);
    ///     }
    /// });
    /// # let _ = opts;
    /// ```
    pub fn on_progress(mut self, f: impl Fn(&Progress) + Send + Sync + 'static) -> Self {
        self.progress = Some(ProgressCallback(std::sync::Arc::new(f)));
        self
    }
    /// Stop after this many simplex iterations.
    pub fn iteration_limit(mut self, limit: impl Into<Option<u64>>) -> Self {
        self.iteration_limit = limit.into();
        self
    }
    /// Stop the MIP search after this many nodes.
    pub fn node_limit(mut self, limit: impl Into<Option<u64>>) -> Self {
        self.node_limit = limit.into();
        self
    }
    /// Relative MIP gap at which to stop.
    pub fn mip_gap(mut self, gap: f64) -> Self {
        assert!(gap >= 0.0 && gap.is_finite(), "mip_gap must be finite and non-negative");
        self.mip_gap = gap;
        self
    }
    /// LP algorithm.
    pub fn method(mut self, method: Method) -> Self {
        self.method = method;
        self
    }
    /// Threads to use in total (`0` = all cores, `1` = serial).
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }
    /// Start the simplex from this basis, which must have the dimensions of the model.
    ///
    /// An exact solve (`Model::solve_exact`) checks the basis exactly first: if it is
    /// optimal for the model as it now is, its exact basic solution is returned without
    /// running the simplex; otherwise the refinement starts from it.
    pub fn warm_start(mut self, basis: impl Into<Option<Basis>>) -> Self {
        self.warm_start = basis.into();
        self
    }
    /// Start the MIP search from this solution (one value per variable).
    pub fn mip_start(mut self, values: impl Into<Option<Vec<f64>>>) -> Self {
        self.mip_start = values.into();
        self
    }
    /// Only look for solutions better than this objective value.
    pub fn objective_cutoff(mut self, value: impl Into<Option<f64>>) -> Self {
        let v = value.into();
        if let Some(c) = v {
            assert!(c.is_finite(), "objective_cutoff must be finite");
        }
        self.objective_cutoff = v;
        self
    }
    /// Ignore integrality and solve the LP relaxation.
    pub fn relax_integrality(mut self, relax: bool) -> Self {
        self.relax_integrality = relax;
        self
    }
    /// Simplify the model before solving.
    pub fn presolve(mut self, presolve: bool) -> Self {
        self.presolve = presolve;
        self
    }
    /// Presolve even when a warm basis is given.
    pub fn presolve_warm_start(mut self, presolve_warm_start: bool) -> Self {
        self.presolve_warm_start = presolve_warm_start;
        self
    }
    /// Read the model's numbers as decimals in an exact solve.
    pub fn exact_decimal(mut self, exact_decimal: bool) -> Self {
        self.exact_decimal = exact_decimal;
        self
    }
    /// Generate cutting planes for MIPs.
    pub fn cuts(mut self, cuts: bool) -> Self {
        self.cuts = cuts;
        self
    }
    /// Race LP methods on multi-core machines.
    pub fn concurrent(mut self, concurrent: bool) -> Self {
        self.concurrent = concurrent;
        self
    }
    /// Exploit MIP symmetry.
    pub fn symmetry(mut self, symmetry: bool) -> Self {
        self.symmetry = symmetry;
        self
    }
    /// Seed of the simplex perturbations.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
    /// Feasibility, optimality and integrality tolerances.
    pub fn tolerances(mut self, primal: f64, dual: f64, integrality: f64) -> Self {
        assert!(primal >= 0.0 && primal.is_finite(), "primal tolerance must be finite and non-negative");
        assert!(dual >= 0.0 && dual.is_finite(), "dual tolerance must be finite and non-negative");
        assert!(integrality >= 0.0 && integrality.is_finite(), "integrality tolerance must be finite and non-negative");
        self.primal_tol = primal;
        self.dual_tol = dual;
        self.int_tol = integrality;
        self
    }
    /// MIP branching rule.
    pub fn branching(mut self, branching: Branching) -> Self {
        self.branching = branching;
        self
    }
    /// MIP node selection.
    pub fn node_selection(mut self, selection: NodeSelection) -> Self {
        self.node_selection = selection;
        self
    }
    /// Maximum number of distinct feasible MIP solutions retained in [`Solution::pool`].
    pub fn pool_limit(mut self, limit: usize) -> Self {
        assert!(limit >= 1, "pool_limit must be at least 1");
        self.pool_limit = limit;
        self
    }
    /// Print progress to stderr.
    pub fn verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }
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
            presolve_warm_start: false,
            exact_decimal: false,
            cuts: true,
            threads: 0,
            concurrent: true,
            mip_start: None,
            objective_cutoff: None,
            seed: 0x2545F4914F6CDD1D,
            symmetry: true,
            pool_limit: 1,
            verbose: false,
            interrupt: None,
            progress: None,
            internal: Internal::default(),
        }
    }
}

/// Which limit stopped the solver.
/// Which limit caused a solve to stop early.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Limit {
    /// Wall-clock [`Options::time_limit`] was reached.
    Time,
    /// Simplex / IPM [`Options::iteration_limit`] was reached.
    Iterations,
    /// Branch-and-bound [`Options::node_limit`] was reached.
    Nodes,
    /// An [`Interrupt`] was triggered.
    Interrupted,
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
    Stopped {
        /// Which limit stopped the solve.
        limit: Limit,
        /// Best feasible solution found before stopping, if any.
        best: Option<Solution>,
    },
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

    /// Whether the solve proved optimality (`matches!(self, Outcome::Optimal(_))`).
    pub fn is_optimal(&self) -> bool {
        matches!(self, Outcome::Optimal(_))
    }
}

/// Status of a variable or constraint in a simplex basis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BasisStatus {
    /// Basic variable or constraint slack.
    Basic,
    /// Non-basic variable or constraint slack at its lower bound.
    AtLower,
    /// Non-basic variable or constraint slack at its upper bound.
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
    /// Construct a simplex warm-start basis from constraint-slack and variable statuses.
    pub fn new(constrs: Vec<BasisStatus>, vars: Vec<BasisStatus>) -> Self {
        Self { constrs, vars }
    }

    /// Basis status of variable `v`.
    pub fn var_status(&self, v: Var) -> BasisStatus {
        self.vars[v.0]
    }

    /// Basis status of constraint `c`'s slack variable.
    pub fn constr_status(&self, c: Constr) -> BasisStatus {
        self.constrs[c.0]
    }

    /// `Err` unless the basis has one status for each of the model's `num_constrs`
    /// constraints and `num_vars` variables.
    pub(crate) fn check_dimensions(&self, num_constrs: usize, num_vars: usize) -> Result<(), Error> {
        if self.constrs.len() == num_constrs && self.vars.len() == num_vars {
            return Ok(());
        }
        Err(Error::InvalidModel(format!(
            "the warm start basis is for {} constraints and {} variables, and the model has {num_constrs} and {num_vars}",
            self.constrs.len(),
            self.vars.len()
        )))
    }

    /// Convert a public basis to internal order, if it fits the dimensions.
    pub(crate) fn to_internal(&self, num_constrs: usize, num_vars: usize) -> Option<Vec<BasisStatus>> {
        if self.constrs.len() != num_constrs || self.vars.len() != num_vars {
            return None;
        }
        Some(self.constrs.iter().chain(&self.vars).copied().collect())
    }
}

/// Solver statistics.
#[derive(Debug, Clone, Default)]
pub struct Stats {
    /// Total simplex or interior-point iterations performed.
    pub iterations: u64,
    /// Total branch-and-bound nodes explored (`0` for continuous LPs/QPs).
    pub nodes: u64,
    /// Wall-clock duration of the solve.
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
    /// Retained feasible solutions `(objective, values)` ordered best-first.
    pub(crate) pool: Vec<(f64, Vec<f64>)>,
}

impl Solution {
    /// Objective value of the solution (in the model's original sense and offset).
    pub fn objective(&self) -> f64 {
        self.objective
    }

    /// Primal value of variable `v` (equivalent to `sol[v]`).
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

    /// Activities of all constraints, indexed by [`Constr::index`].
    pub fn activities(&self) -> &[f64] {
        &self.activities
    }

    /// Dual value (shadow price) of a constraint; `None` for MIP solutions.
    pub fn dual(&self, c: Constr) -> Option<f64> {
        self.duals.as_ref().map(|d| d[c.0])
    }

    /// Dual values (shadow prices) of all constraints; `None` for MIP solutions.
    pub fn duals(&self) -> Option<&[f64]> {
        self.duals.as_deref()
    }

    /// Reduced cost of a variable; `None` for MIP solutions.
    pub fn reduced_cost(&self, v: Var) -> Option<f64> {
        self.reduced_costs.as_ref().map(|d| d[v.0])
    }

    /// Reduced costs of all variables; `None` for MIP solutions.
    pub fn reduced_costs(&self) -> Option<&[f64]> {
        self.reduced_costs.as_deref()
    }

    /// Optimal basis (LP only).
    pub fn basis(&self) -> Option<&Basis> {
        self.basis.as_ref()
    }

    /// Solve statistics (iterations, nodes, elapsed time, best bound).
    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// A mathematically proven bound on the optimal value of an LP (lower
    /// bound when minimizing, upper bound when maximizing), computed from
    /// the duals with outward-rounded arithmetic, so it holds regardless of
    /// floating-point error in the solver (Neumaier & Shcherbina 2004).
    /// The reported objective gives the opposite bound only if the point
    /// is mathematically feasible. Passing floating tolerances alone does
    /// not establish this, especially for ill-conditioned models.
    /// `None` for MIP solutions, and when no finite proven bound could be
    /// derived (e.g. a column without finite implied bounds whose computed
    /// reduced cost has the wrong sign by round-off).
    pub fn certified_bound(&self) -> Option<f64> {
        self.certified
    }

    /// Pool of feasible solutions `(objective, variable_values)` found during
    /// the solve, ordered from best to worst objective (up to [`Options::pool_limit`]).
    pub fn pool(&self) -> &[(f64, Vec<f64>)] {
        &self.pool
    }
}

impl Index<Var> for Solution {
    type Output = f64;
    fn index(&self, v: Var) -> &f64 {
        &self.x[v.0]
    }
}

/// Unscaled primal, integrality, and dual KKT residuals of a [`Solution`]
/// evaluated directly against a [`Model`](crate::Model).
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct Violations {
    /// Largest absolute variable bound violation `max(lb - x_j, x_j - ub, 0)`.
    pub bound: f64,
    /// Largest relative variable bound violation `bound_viol / (1 + |x_j|)`.
    pub bound_rel: f64,
    /// Largest absolute constraint bound violation `max(lb - (A x)_i, (A x)_i - ub, 0)`.
    pub constr: f64,
    /// Largest relative constraint bound violation `constr_viol / (1 + |(A x)_i|)`.
    pub constr_rel: f64,
    /// Largest distance to the nearest integer across integer variables
    /// (`None` when the model is continuous or `relax_integrality` is `true`).
    pub integrality: Option<f64>,
    /// Largest KKT dual sign, complementary-slackness, and stationarity
    /// (`c + Q x - A^T y`) residual (`None` when the solution has no duals).
    pub dual: Option<f64>,
}

impl Violations {
    /// Largest absolute primal violation across variable bounds, constraints,
    /// and (when present) integrality.
    pub fn max_primal(&self) -> f64 {
        self.bound.max(self.constr).max(self.integrality.unwrap_or(0.0))
    }

    pub(crate) fn of(prob: &crate::problem::Problem, sol: &Solution, relax_integrality: bool) -> Self {
        Residuals::measure(prob, sol, relax_integrality).violations
    }
}

/// Measurements for one point in one model. Keep the unrounded sums
/// for checking implied rows, even when the returned activities round.
pub(crate) struct Residuals {
    pub sums: Vec<crate::accum::Sum>,
    pub violations: crate::Violations,
    pub dual_sign: bool,
}

impl Residuals {
    pub(crate) fn measure(prob: &crate::problem::Problem, sol: &Solution, relax_integrality: bool) -> Self {
        let sums = prob.activity_sums(sol.values());
        let x = sol.values();
        let act: Vec<_> = sums.iter().map(crate::accum::Sum::value).collect();
        let (mut bv, mut bvr, mut rv, mut rvr) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut iv = 0.0f64;
        let check_int = prob.has_integers() && !relax_integrality;
        for (j, col) in prob.cols.iter().enumerate() {
            let xv = x[j];
            let e = box_viol(xv, col.lb, col.ub);
            bv = bv.max(e);
            bvr = bvr.max(e / (1.0 + xv.abs()));
            if check_int && col.integer {
                iv = iv.max((xv - xv.round()).abs());
            }
        }
        for (i, row) in prob.rows.iter().enumerate() {
            let a = act[i];
            let e = row.correction(&sums[i]).abs();
            rv = rv.max(e);
            rvr = rvr.max(e / (1.0 + a.abs()));
        }
        for qc in &prob.qconstrs {
            if let Some((t, _)) = qc.soc_rhs {
                let te = (-x[t]).max(0.0);
                rv = rv.max(te);
                rvr = rvr.max(te / (1.0 + x[t].abs()));
            }
            let val = qc.eval(x);
            let e = box_viol(val, f64::NEG_INFINITY, qc.ub);
            rv = rv.max(e);
            rvr = rvr.max(e / (1.0 + val.abs().max(qc.ub.abs())));
        }
        if !relax_integrality {
            for ind in &prob.indicators {
                let z = x[ind.bin];
                let active = if ind.active_val { z >= 0.5 } else { z <= 0.5 };
                if active {
                    let mut sum = crate::accum::Sum::default();
                    for &(j, c) in &ind.terms {
                        sum.product(c, x[j]);
                    }
                    let a = sum.value();
                    let e = box_viol(a, ind.lb, ind.ub);
                    rv = rv.max(e);
                    rvr = rvr.max(e / (1.0 + a.abs()));
                }
            }
            for s in &prob.sos {
                let e = sos_viol(s, x);
                rv = rv.max(e);
                let scale: f64 = s.members.iter().fold(0.0f64, |m, &(j, _)| m.max(x[j].abs()));
                rvr = rvr.max(e / (1.0 + scale));
            }
        }
        if !bv.is_finite() {
            bvr = f64::INFINITY;
        }
        if !rv.is_finite() {
            rvr = f64::INFINITY;
        }
        let (dual, sign) = sol.duals().map(|duals| eval_dual_viol(prob, x, &act, duals, sol.basis())).unzip();
        Self {
            sums,
            violations: Violations {
                bound: bv,
                bound_rel: bvr,
                constr: rv,
                constr_rel: rvr,
                integrality: check_int.then_some(iv),
                dual,
            },
            dual_sign: sign.unwrap_or(false),
        }
    }
}

fn sos_viol(s: &crate::problem::Sos, x: &[f64]) -> f64 {
    let k = s.members.len();
    match s.kind {
        crate::problem::SosKind::Sos1 => {
            if k <= 1 {
                return 0.0;
            }
            let mut max1 = 0.0f64;
            let mut max2 = 0.0f64;
            for &(j, _) in &s.members {
                let v = x[j].abs();
                if v >= max1 {
                    max2 = max1;
                    max1 = v;
                } else if v > max2 {
                    max2 = v;
                }
            }
            max2
        }
        crate::problem::SosKind::Sos2 => {
            if k <= 2 {
                return 0.0;
            }
            let mut best_outside = f64::INFINITY;
            for pair in 0..k - 1 {
                let mut outside = 0.0f64;
                for (idx, &(j, _)) in s.members.iter().enumerate() {
                    if idx != pair && idx != pair + 1 {
                        outside = outside.max(x[j].abs());
                    }
                }
                best_outside = best_outside.min(outside);
            }
            best_outside
        }
    }
}

#[inline]
fn box_viol(v: f64, l: f64, u: f64) -> f64 {
    if v.is_finite() { (l - v).max(v - u).max(0.0) } else { f64::INFINITY }
}

#[inline]
fn kkt_side_viol(val: f64, l: f64, u: f64, ds: f64) -> f64 {
    if !val.is_finite() || !ds.is_finite() {
        return f64::INFINITY;
    }
    let dl = ds.max(0.0);
    let du = (-ds).max(0.0);
    let vl = if l.is_finite() { (val - l).max(0.0) * dl } else { dl };
    let vu = if u.is_finite() { (u - val).max(0.0) * du } else { du };
    vl.max(vu)
}

fn eval_dual_viol(prob: &crate::problem::Problem, x: &[f64], act: &[f64], duals: &[f64], basis: Option<&Basis>) -> (f64, bool) {
    let sgn = match prob.sense {
        crate::problem::Sense::Minimize => 1.0,
        crate::problem::Sense::Maximize => -1.0,
    };
    let grad = prob.has_quadratic().then(|| prob.eval_gradient(x));
    let mut dv = 0.0f64;
    let mut dual_sign = false;
    let mut basic_error = false;
    let mut significant = false;
    for (i, row) in prob.rows.iter().enumerate() {
        basic_error |= duals[i] != 0. && basis.is_some_and(|b| b.constrs[i] == BasisStatus::Basic);
        dv = dv.max(kkt_side_viol(act[i], row.lb, row.ub, sgn * duals[i]));
    }
    for (j, col) in prob.cols.iter().enumerate() {
        let cost = grad.as_ref().map_or(col.obj, |g| g[j]);
        let mut d = crate::accum::Sum::from(cost);
        let mut magnitude = cost.abs();
        for &(i, a) in &col.coefs {
            d.product(-a, duals[i]);
            magnitude += (a * duals[i]).abs();
        }
        let price = sgn * d.value();
        // A basic column has zero reduced cost in exact arithmetic.
        // For other columns even a tiny wrong sign can permit unbounded
        // improvement when there is no finite bound in that direction.
        if basis.is_some_and(|b| b.vars[j] == BasisStatus::Basic) {
            basic_error |= price != 0.;
        } else if (price > 0. && !col.lb.is_finite()) || (price < 0. && !col.ub.is_finite()) {
            let noise = f64::EPSILON * (col.coefs.len() + 1) as f64 * magnitude;
            dual_sign = true;
            significant |= cost != 0. && price.abs() > noise;
        }
        dv = dv.max(kkt_side_viol(x[j], col.lb, col.ub, price));
    }
    // If the prices satisfy the basic equations exactly, even a one-bit
    // difference is meaningful. Otherwise allow for rounding in the duals.
    (dv, significant || (dual_sign && basis.is_some() && !basic_error))
}

pub(crate) use crate::error::Error;

/// Canonical mapping between user-space objectives (`Sense`, `obj_offset`)
/// and internal minimization space (`sign * (z_user - offset)`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ObjTransform {
    sense: crate::problem::Sense,
    offset: f64,
}

impl ObjTransform {
    #[inline]
    pub(crate) fn of(prob: &crate::problem::Problem) -> Self {
        Self { sense: prob.sense, offset: prob.obj_offset }
    }

    #[inline]
    pub(crate) fn sign(self) -> f64 {
        match self.sense {
            crate::problem::Sense::Minimize => 1.0,
            crate::problem::Sense::Maximize => -1.0,
        }
    }

    #[inline]
    pub(crate) fn min_to_user(self, z_min: f64) -> f64 {
        self.sign() * z_min + self.offset
    }

    #[inline]
    pub(crate) fn user_to_min(self, z_user: f64) -> f64 {
        self.sign() * (z_user - self.offset)
    }

    #[inline]
    pub(crate) fn signed_user_to_min(self, z_user: f64) -> f64 {
        self.sign() * z_user
    }

    #[inline]
    pub(crate) fn signed_min_to_user(self, z_min: f64) -> f64 {
        self.sign() * z_min
    }

    #[inline]
    pub(crate) fn beats_cutoff(self, z: f64, cutoff: f64, abs_slack: f64) -> bool {
        let tol = 1e-6 * (1.0 + cutoff.abs()) + abs_slack;
        match self.sense {
            crate::problem::Sense::Minimize => z <= cutoff + tol,
            crate::problem::Sense::Maximize => z >= cutoff - tol,
        }
    }

    #[inline]
    pub(crate) fn better_user(self, a: f64, b: f64) -> bool {
        match self.sense {
            crate::problem::Sense::Minimize => a < b,
            crate::problem::Sense::Maximize => a > b,
        }
    }

    #[inline]
    pub(crate) fn clamp_bound_to_incumbent(self, bound: f64, inc_obj: f64) -> f64 {
        match self.sense {
            crate::problem::Sense::Minimize => bound.min(inc_obj),
            crate::problem::Sense::Maximize => bound.max(inc_obj),
        }
    }

    #[inline]
    pub(crate) fn empty_pruned_user_bound(self) -> f64 {
        self.sign() * f64::INFINITY
    }

    #[inline]
    pub(crate) fn prune_cutoff_min(best_inc_min: f64, mip_gap: f64, abs_eps: f64) -> f64 {
        if !best_inc_min.is_finite() { f64::INFINITY } else { best_inc_min - mip_gap * best_inc_min.abs().max(1.0) - abs_eps }
    }

    #[inline]
    pub(crate) fn rel_gap_min(inc_min: f64, bound_min: f64) -> f64 {
        if !inc_min.is_finite() || !bound_min.is_finite() {
            f64::INFINITY
        } else {
            (inc_min - bound_min).max(0.0) / inc_min.abs().max(1.0)
        }
    }
}
