//! Pure-Rust [`good_lp`] solver backend powered by [`feasible`].
//!
//! Runs completely in-process with `#![forbid(unsafe_code)]` and zero C/FFI or
//! temporary-file overhead.
//!
//! ```
//! use feasible_good_lp::feasible_solver;
//! use good_lp::{Solution, SolverModel, constraint, variable, variables};
//!
//! variables! {
//!     vars:
//!         a <= 1;
//!         2 <= b <= 4;
//! }
//! let solution = vars
//!     .maximise(10 * (a - b / 5) - b)
//!     .using(feasible_solver)
//!     .with(constraint!(a + 2 <= b))
//!     .solve()
//!     .unwrap();
//! assert!((solution.value(a) - 1.0).abs() < 1e-5);
//! assert!((solution.value(b) - 3.0).abs() < 1e-5);
//! ```

#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt::{self, Write as _};
use std::time::Duration;

use feasible::{LinExpr, Method, Model, Options, Outcome, Sense, Var};
use good_lp::Solver as _;
use good_lp::solvers::lp_solvers::{LpSolver, Model as LpSolverModel};
use good_lp::variable::UnsolvedProblem;
use lp_solvers::lp_format::{AsVariable, LpObjective, LpProblem, WriteToLpFileFormat};
use lp_solvers::solvers::{
    Solution as LpRawSolution, SolverTrait, Status, WithMaxSeconds, WithMipGap, WithMipStart, WithNbThreads,
};

/// Create a [`good_lp`] solver model backed in-memory by [`feasible`].
pub fn feasible_solver(problem: UnsolvedProblem) -> LpSolverModel<FeasibleSolver> {
    LpSolver(FeasibleSolver::default()).create_model(problem)
}

/// Configurable in-process [`feasible`] solver adapter implementing
/// [`lp_solvers::solvers::SolverTrait`] for [`good_lp`].
#[derive(Debug, Clone)]
pub struct FeasibleSolver {
    max_seconds: Option<u32>,
    threads: Option<u32>,
    mip_gap: Option<f32>,
    mip_start: Option<HashMap<String, f32>>,
    method: Method,
    presolve: bool,
}

impl Default for FeasibleSolver {
    fn default() -> Self {
        Self { max_seconds: None, threads: None, mip_gap: None, mip_start: None, method: Method::Auto, presolve: true }
    }
}

impl FeasibleSolver {
    /// Create a new [`FeasibleSolver`] with default [`feasible::Options`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Select the LP algorithm ([`Method::Auto`], [`Method::Primal`], [`Method::Barrier`], [`Method::Pdlp`]).
    pub fn with_method(mut self, method: Method) -> Self {
        self.method = method;
        self
    }

    /// Enable or disable presolve (enabled by default).
    pub fn with_presolve(mut self, presolve: bool) -> Self {
        self.presolve = presolve;
        self
    }
}

struct ExprText<'a, E>(&'a E);

impl<E: WriteToLpFileFormat> fmt::Display for ExprText<'_, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.to_lp_file_format(f)
    }
}

/// Parse a `good_lp` / `lp_solvers` formatted linear expression (`"+2 v0 - 1.5 v1"`)
/// directly into `(Var, coef)` terms and a constant offset.
fn parse_linear_expr(raw: &str, vars: &HashMap<String, Var>) -> Result<(LinExpr, f64), String> {
    let mut expr = LinExpr::new();
    let mut constant = 0.0f64;
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    let mut i = 0usize;
    while i < tokens.len() {
        let mut sign = 1.0f64;
        while i < tokens.len() {
            if tokens[i] == "+" {
                i += 1;
            } else if tokens[i] == "-" {
                sign = -sign;
                i += 1;
            } else {
                break;
            }
        }
        if i >= tokens.len() {
            break;
        }
        let tok = tokens[i];
        if let Some(&v) = vars.get(tok) {
            expr.add_term(v, sign);
            i += 1;
            continue;
        }
        let num: f64 = tok.parse().map_err(|_| format!("invalid expression token '{tok}'"))?;
        let val = sign * num;
        i += 1;
        if i < tokens.len() {
            if tokens[i] == "*" {
                i += 1;
            }
            if i < tokens.len()
                && let Some(&v) = vars.get(tokens[i])
            {
                expr.add_term(v, val);
                i += 1;
                continue;
            }
        }
        constant += val;
    }
    Ok((expr, constant))
}

impl SolverTrait for FeasibleSolver {
    fn run<'a, P: LpProblem<'a>>(&self, problem: &'a P) -> Result<LpRawSolution, String> {
        let sense = match problem.sense() {
            LpObjective::Minimize => Sense::Minimize,
            LpObjective::Maximize => Sense::Maximize,
        };
        let mut model = Model::new(sense);
        let mut var_map: HashMap<String, Var> = HashMap::new();
        let mut var_order: Vec<(String, Var)> = Vec::new();

        for v in problem.variables() {
            let name = v.name().to_string();
            let lb = v.lower_bound();
            let ub = v.upper_bound();
            let fv = if v.is_integer() { model.add_int_var((lb, ub), 0.0) } else { model.add_var((lb, ub), 0.0) };
            model.set_var_name(fv, &name);
            var_map.insert(name.clone(), fv);
            var_order.push((name, fv));
        }

        let mut obj_str = String::new();
        let _ = write!(obj_str, "{}", ExprText(&problem.objective()));
        let (obj_expr, obj_const) = parse_linear_expr(&obj_str, &var_map)?;
        model.set_objective(obj_expr + obj_const);

        for c in problem.constraints() {
            let mut lhs_str = String::new();
            let _ = write!(lhs_str, "{}", ExprText(&c.lhs));
            let (lhs_expr, lhs_const) = parse_linear_expr(&lhs_str, &var_map)?;
            let rhs = c.rhs - lhs_const;
            match c.operator {
                Ordering::Less => {
                    model.add_constr(lhs_expr, ..=rhs);
                }
                Ordering::Equal => {
                    model.add_constr(lhs_expr, rhs);
                }
                Ordering::Greater => {
                    model.add_constr(lhs_expr, rhs..);
                }
            }
        }

        let mut opts = Options::default().method(self.method).presolve(self.presolve);
        if let Some(secs) = self.max_seconds {
            opts = opts.time_limit(Duration::from_secs(u64::from(secs)));
        }
        if let Some(nt) = self.threads {
            opts = opts.threads(nt as usize);
        }
        if let Some(gap) = self.mip_gap {
            opts = opts.mip_gap(f64::from(gap));
        }
        if let Some(start_map) = &self.mip_start {
            let mut init_vec = vec![0.0; var_order.len()];
            for (idx, (name, fv)) in var_order.iter().enumerate() {
                let (lb, ub) = model.bounds(*fv);
                let default_v = 0.0f64.clamp(lb, ub);
                init_vec[idx] = start_map.get(name).map_or(default_v, |&v| f64::from(v));
            }
            opts = opts.mip_start(init_vec);
        }

        let outcome = model.solve(&opts).map_err(|e| e.to_string())?;
        match outcome {
            Outcome::Optimal(sol) => {
                let mut results = HashMap::with_capacity(var_order.len());
                for (name, fv) in &var_order {
                    results.insert(name.clone(), sol.value(*fv) as f32);
                }
                let status = if self.mip_gap.is_some_and(|g| g > 0.0)
                    && (sol.objective() - sol.stats().best_bound).abs() > 1e-6 * (1.0 + sol.objective().abs())
                {
                    Status::MipGap
                } else {
                    Status::Optimal
                };
                Ok(LpRawSolution::new(status, results))
            }
            Outcome::Infeasible => Ok(LpRawSolution::new(Status::Infeasible, HashMap::new())),
            Outcome::Unbounded => Ok(LpRawSolution::new(Status::Unbounded, HashMap::new())),
            Outcome::Stopped { best: Some(sol), .. } => {
                let mut results = HashMap::with_capacity(var_order.len());
                for (name, fv) in &var_order {
                    results.insert(name.clone(), sol.value(*fv) as f32);
                }
                Ok(LpRawSolution::new(Status::TimeLimit, results))
            }
            Outcome::Stopped { best: None, .. } => Ok(LpRawSolution::new(Status::NotSolved, HashMap::new())),
        }
    }
}

impl WithMaxSeconds<FeasibleSolver> for FeasibleSolver {
    fn max_seconds(&self) -> Option<u32> {
        self.max_seconds
    }

    fn with_max_seconds(&self, seconds: u32) -> FeasibleSolver {
        let mut next = self.clone();
        next.max_seconds = Some(seconds);
        next
    }
}

impl WithNbThreads<FeasibleSolver> for FeasibleSolver {
    fn nb_threads(&self) -> Option<u32> {
        self.threads
    }

    fn with_nb_threads(&self, threads: u32) -> FeasibleSolver {
        let mut next = self.clone();
        next.threads = Some(threads);
        next
    }
}

impl WithMipGap<FeasibleSolver> for FeasibleSolver {
    fn mip_gap(&self) -> Option<f32> {
        self.mip_gap
    }

    fn with_mip_gap(&self, mipgap: f32) -> Result<FeasibleSolver, String> {
        if mipgap.is_sign_negative() || !mipgap.is_finite() {
            return Err(format!("invalid MIP gap: {mipgap}"));
        }
        let mut next = self.clone();
        next.mip_gap = Some(mipgap);
        Ok(next)
    }
}

impl WithMipStart<FeasibleSolver> for FeasibleSolver {
    fn with_mip_start(&self, assignments: &HashMap<String, f32>) -> Result<FeasibleSolver, String> {
        let mut next = self.clone();
        next.mip_start = Some(assignments.clone());
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::{FeasibleSolver, feasible_solver};
    use good_lp::solvers::lp_solvers::LpSolver;
    use good_lp::{
        Expression, ResolutionError, Solution, SolverModel, WithInitialSolution, WithMipGap, WithTimeLimit, constraint, variable,
        variables,
    };

    #[test]
    fn solves_continuous_lp_and_mip_knapsack() {
        variables! {
            vars:
                0 <= x <= 10;
                0 <= y <= 10;
        }
        let sol = vars
            .maximise(3 * x + 2 * y)
            .using(feasible_solver)
            .with(constraint!(2 * x + y <= 10))
            .with(constraint!(x + 2 * y <= 8))
            .solve()
            .unwrap();
        // Optimum: x = 4, y = 2, obj = 16
        assert!((sol.value(x) - 4.0).abs() < 1e-4);
        assert!((sol.value(y) - 2.0).abs() < 1e-4);

        // Integer knapsack with MIP gap + initial solution + time limit
        let items = [(8.0, 3.0), (5.0, 2.0), (4.0, 2.0), (2.0, 1.0)];
        let mut pvars = variables!();
        let mut obj = Expression::with_capacity(items.len());
        let mut cap = Expression::with_capacity(items.len());
        let mut ivars = Vec::new();
        for (val, wt) in items {
            let v = pvars.add(variable().binary());
            obj.add_mul(val, v);
            cap.add_mul(wt, v);
            ivars.push(v);
        }
        let mip_sol = pvars
            .maximise(obj.clone())
            .using(LpSolver(FeasibleSolver::new()))
            .with(cap.leq(4.0))
            .with_mip_gap(1e-6)
            .unwrap()
            .with_time_limit(10.0)
            .with_initial_solution([(ivars[0], 1.0), (ivars[3], 1.0)])
            .solve()
            .unwrap();
        assert!((obj.eval_with(&mip_sol) - 10.0).abs() < 1e-4);
    }

    #[test]
    fn detects_infeasible_and_unbounded() {
        let mut vars = variables!();
        let x = vars.add(variable().min(0.0));
        let inf_res = vars.minimise(x).using(feasible_solver).with(constraint!(x <= 2)).with(constraint!(x >= 5)).solve();
        assert!(matches!(inf_res, Err(ResolutionError::Infeasible)));

        let mut uvars = variables!();
        let y = uvars.add(variable().min(0.0));
        let unb_res = uvars.maximise(y).using(feasible_solver).solve();
        assert!(matches!(unb_res, Err(ResolutionError::Unbounded)));
    }
}
