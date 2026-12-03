//! Shared internal LP solver parameters, status, result, and basis helpers.

use crate::time::Instant;

use crate::solution::{BasisStatus as VarStatus, Method};

/// Internal simplex / LP solver parameters.
#[derive(Debug, Clone)]
pub(crate) struct LpParams {
    pub method: Method,
    pub iteration_limit: u64,
    pub deadline: Option<Instant>,
    /// Relative primal feasibility tolerance.
    pub tol_bnd: f64,
    /// Relative dual feasibility tolerance.
    pub tol_dj: f64,
    /// Minimal magnitude of a pivot element.
    pub tol_piv: f64,
    /// Number of updates after which the basis inverse is rebuilt.
    pub refactor_interval: usize,
    pub verbose: bool,
    /// Seed of the cost perturbation.
    pub seed: u64,
    /// External interruption request (concurrent solves).
    pub interrupt: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// The user's [`Interrupt`](crate::Interrupt).
    pub stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Threads one dual simplex solve may use (helper threads for the
    /// concurrent FTRANs and PAMI); 0 = automatic, 1 = serial.
    pub threads: usize,
}

impl Default for LpParams {
    fn default() -> Self {
        LpParams {
            method: Method::Auto,
            iteration_limit: u64::MAX,
            deadline: None,
            tol_bnd: 1e-7,
            tol_dj: 1e-7,
            tol_piv: 1e-7,
            refactor_interval: 64,
            verbose: false,
            seed: 0x2545F4914F6CDD1D,
            interrupt: None,
            stop: None,
            threads: 0,
        }
    }
}

impl LpParams {
    /// Whether the race or the user asked the solve to stop.
    pub(crate) fn interrupted(&self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        self.interrupt.as_ref().is_some_and(|f| f.load(Relaxed)) || self.stop.as_ref().is_some_and(|f| f.load(Relaxed))
    }
}

/// Outcome of an LP solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LpStatus {
    Optimal,
    Infeasible,
    Unbounded,
    /// Dual simplex proved the objective exceeds the cutoff.
    Cutoff,
    IterationLimit,
    TimeLimit,
}

/// Basic solution in internal variable order (rows first, then columns), in
/// the internal minimization sense.
#[derive(Debug, Clone)]
pub(crate) struct LpResult {
    pub status: LpStatus,
    /// Internal (minimization) objective `c^T x`, without offset.
    pub obj: f64,
    pub x: Vec<f64>,
    pub d: Vec<f64>,
    pub stat: Vec<VarStatus>,
    pub iterations: u64,
}

/// A valid non-basic status for a variable with bounds `[l, u]`, keeping
/// `prev` when it is still meaningful.
pub(crate) fn nonbasic_status(l: f64, u: f64, prev: VarStatus) -> VarStatus {
    match (l.is_finite(), u.is_finite()) {
        (false, false) => VarStatus::Free,
        (true, false) => VarStatus::AtLower,
        (false, true) => VarStatus::AtUpper,
        (true, true) if l == u => VarStatus::Fixed,
        (true, true) if prev == VarStatus::AtUpper => VarStatus::AtUpper,
        (true, true) => VarStatus::AtLower,
    }
}
