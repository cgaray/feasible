//! PyO3 native extension (`feasible._core`) wrapping the `feasible` Rust solver.

use std::time::Duration;

use ::feasible::{
    Basis as RsBasis, Constr as RsConstr, ExactOutcome, Iis as RsIis, IisMember as RsIisMember, Limit, LinExpr, Method,
    Model as RsModel, Options, Outcome, Sense, Sensitivity as RsSensitivity, Solution as RsSolution, Var as RsVar, ViprClaim,
    ViprVerifySummary,
};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

fn parse_sense(s: &str) -> PyResult<Sense> {
    match s.to_ascii_lowercase().as_str() {
        "min" | "minimize" | "minimise" => Ok(Sense::Minimize),
        "max" | "maximize" | "maximise" => Ok(Sense::Maximize),
        _ => Err(PyValueError::new_err(format!("unknown sense {s:?}: expected 'minimize' or 'maximize'"))),
    }
}

fn parse_method(s: &str) -> PyResult<(Method, bool)> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok((Method::Auto, true)),
        "dual" | "simplex" => Ok((Method::Auto, false)),
        "primal" => Ok((Method::Primal, false)),
        "barrier" | "ipm" => Ok((Method::Barrier, false)),
        "pdlp" => Ok((Method::Pdlp, false)),
        _ => Err(PyValueError::new_err(format!(
            "unknown method {s:?}: expected 'auto', 'simplex', 'primal', 'barrier', or 'pdlp'"
        ))),
    }
}

fn map_err(e: ::feasible::Error) -> PyErr {
    match e {
        ::feasible::Error::InvalidModel(s) => PyValueError::new_err(s),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

/// Opaque simplex basis handle usable as a warm start for subsequent LP solves.
#[pyclass(name = "Basis", frozen)]
#[derive(Clone)]
struct PyBasis {
    inner: RsBasis,
}

#[pymethods]
impl PyBasis {
    fn __repr__(&self) -> String {
        "<feasible.Basis>".to_string()
    }
}

/// Irreducible infeasible subsystem (IIS) returned by `Model.compute_iis`.
#[pyclass(name = "Iis", frozen)]
struct PyIis {
    #[pyo3(get)]
    minimal: bool,
    #[pyo3(get)]
    constrs: Vec<usize>,
    #[pyo3(get)]
    lower_bounds: Vec<usize>,
    #[pyo3(get)]
    upper_bounds: Vec<usize>,
}

impl From<RsIis> for PyIis {
    fn from(iis: RsIis) -> Self {
        let mut constrs = Vec::new();
        let mut lower_bounds = Vec::new();
        let mut upper_bounds = Vec::new();
        for m in iis.members {
            match m {
                RsIisMember::Constr(c) => constrs.push(c.index()),
                RsIisMember::Lower(v) => lower_bounds.push(v.index()),
                RsIisMember::Upper(v) => upper_bounds.push(v.index()),
            }
        }
        PyIis { minimal: iis.minimal, constrs, lower_bounds, upper_bounds }
    }
}

#[pymethods]
impl PyIis {
    fn __repr__(&self) -> String {
        format!(
            "Iis(minimal={}, constrs={}, lower_bounds={}, upper_bounds={})",
            self.minimal,
            self.constrs.len(),
            self.lower_bounds.len(),
            self.upper_bounds.len()
        )
    }
}

/// Post-optimality LP basis stability ranges returned by `Model.sensitivity`.
#[pyclass(name = "Sensitivity", frozen)]
struct PySensitivity {
    #[pyo3(get)]
    obj_range: Vec<(f64, f64)>,
    #[pyo3(get)]
    constr_range: Vec<(f64, f64)>,
}

impl From<RsSensitivity> for PySensitivity {
    fn from(s: RsSensitivity) -> Self {
        PySensitivity { obj_range: s.obj_range, constr_range: s.constr_range }
    }
}

#[pymethods]
impl PySensitivity {
    fn var_obj_range(&self, index: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
        let idx = extract_index(index)?;
        self.obj_range.get(idx).copied().ok_or_else(|| PyIndexError::new_err("variable index out of range"))
    }

    fn constr_rhs_range(&self, index: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
        let idx = extract_index(index)?;
        self.constr_range.get(idx).copied().ok_or_else(|| PyIndexError::new_err("constraint index out of range"))
    }

    fn __repr__(&self) -> String {
        format!("Sensitivity(vars={}, constrs={})", self.obj_range.len(), self.constr_range.len())
    }
}

/// Exact rational solve result returned by `Model.solve_exact`.
#[pyclass(name = "ExactResult", frozen)]
struct PyExactResult {
    #[pyo3(get)]
    status: String,
    #[pyo3(get)]
    objective_exact: Option<String>,
    #[pyo3(get)]
    objective: Option<f64>,
    #[pyo3(get)]
    values_exact: Option<Vec<String>>,
    #[pyo3(get)]
    values: Option<Vec<f64>>,
    #[pyo3(get)]
    refinement_rounds: Option<usize>,
    #[pyo3(get)]
    float_solves: Option<usize>,
    #[pyo3(get)]
    basis_repairs: Option<usize>,
}

impl PyExactResult {
    fn from_exact(outcome: ExactOutcome, n: usize) -> Self {
        match outcome {
            ExactOutcome::Optimal(sol) => {
                let mut vals_ex = Vec::with_capacity(n);
                let mut vals_f = Vec::with_capacity(n);
                for j in 0..n {
                    let v = RsVar::from_index(j);
                    vals_ex.push(sol.value(v).to_string());
                    vals_f.push(sol.value_f64(v));
                }
                let st = sol.stats();
                PyExactResult {
                    status: "optimal".into(),
                    objective_exact: Some(sol.objective().to_string()),
                    objective: Some(sol.objective_f64()),
                    values_exact: Some(vals_ex),
                    values: Some(vals_f),
                    refinement_rounds: Some(st.refinement_rounds),
                    float_solves: Some(st.float_solves),
                    basis_repairs: Some(st.basis_repairs),
                }
            }
            ExactOutcome::Infeasible(cert) => {
                let st = cert.stats();
                PyExactResult {
                    status: "infeasible".into(),
                    objective_exact: None,
                    objective: None,
                    values_exact: None,
                    values: None,
                    refinement_rounds: Some(st.refinement_rounds),
                    float_solves: Some(st.float_solves),
                    basis_repairs: Some(st.basis_repairs),
                }
            }
            ExactOutcome::Unbounded(cert) => {
                let st = cert.stats();
                PyExactResult {
                    status: "unbounded".into(),
                    objective_exact: None,
                    objective: None,
                    values_exact: None,
                    values: None,
                    refinement_rounds: Some(st.refinement_rounds),
                    float_solves: Some(st.float_solves),
                    basis_repairs: Some(st.basis_repairs),
                }
            }
            ExactOutcome::Stopped(lim) => {
                let s = match lim {
                    Limit::Time => "time_limit",
                    Limit::Iterations => "iteration_limit",
                    Limit::Nodes => "node_limit",
                    Limit::Interrupted => "interrupted",
                    _ => "stopped",
                };
                PyExactResult {
                    status: s.into(),
                    objective_exact: None,
                    objective: None,
                    values_exact: None,
                    values: None,
                    refinement_rounds: None,
                    float_solves: None,
                    basis_repairs: None,
                }
            }
        }
    }
}

#[pymethods]
impl PyExactResult {
    #[getter]
    fn is_optimal(&self) -> bool {
        self.status == "optimal"
    }

    fn value(&self, index: &Bound<'_, PyAny>) -> PyResult<f64> {
        let idx = extract_index(index)?;
        let vals = self.values.as_ref().ok_or_else(|| PyValueError::new_err("no primal solution available"))?;
        vals.get(idx).copied().ok_or_else(|| PyIndexError::new_err("variable index out of range"))
    }

    fn value_exact(&self, index: &Bound<'_, PyAny>) -> PyResult<String> {
        let idx = extract_index(index)?;
        let vals = self.values_exact.as_ref().ok_or_else(|| PyValueError::new_err("no primal solution available"))?;
        vals.get(idx).cloned().ok_or_else(|| PyIndexError::new_err("variable index out of range"))
    }

    fn __repr__(&self) -> String {
        match &self.objective_exact {
            Some(obj) => format!("ExactResult(status={:?}, objective_exact={obj:?})", self.status),
            None => format!("ExactResult(status={:?})", self.status),
        }
    }
}

/// Summary returned by `verify_vipr` after checking a VIPR 1.0 proof certificate.
#[pyclass(name = "ViprSummary", frozen)]
struct PyViprSummary {
    #[pyo3(get)]
    infeasible: bool,
    #[pyo3(get)]
    lower_bound: Option<String>,
    #[pyo3(get)]
    upper_bound: Option<String>,
    #[pyo3(get)]
    best_objective: Option<String>,
    #[pyo3(get)]
    derivations: usize,
}

impl From<ViprVerifySummary> for PyViprSummary {
    fn from(sum: ViprVerifySummary) -> Self {
        let (infeasible, lower_bound, upper_bound) = match sum.claim {
            ViprClaim::Infeasible => (true, None, None),
            ViprClaim::Range { lower, upper } => (false, lower.map(|v| v.to_string()), upper.map(|v| v.to_string())),
        };
        PyViprSummary {
            infeasible,
            lower_bound,
            upper_bound,
            best_objective: sum.best_objective.map(|v| v.to_string()),
            derivations: sum.derivations,
        }
    }
}

#[pymethods]
impl PyViprSummary {
    fn __repr__(&self) -> String {
        if self.infeasible {
            format!("ViprSummary(infeasible=True, derivations={})", self.derivations)
        } else {
            format!(
                "ViprSummary(lower={:?}, upper={:?}, best={:?}, derivations={})",
                self.lower_bound, self.upper_bound, self.best_objective, self.derivations
            )
        }
    }
}

#[pyfunction]
fn verify_vipr_text(py: Python<'_>, text: &str) -> PyResult<PyViprSummary> {
    let sum = py.allow_threads(|| ::feasible::verify_vipr(std::io::Cursor::new(text.as_bytes()))).map_err(map_err)?;
    Ok(PyViprSummary::from(sum))
}

#[pyfunction]
fn verify_vipr_path(py: Python<'_>, path: &str) -> PyResult<PyViprSummary> {
    let sum = py
        .allow_threads(|| -> Result<ViprVerifySummary, ::feasible::Error> {
            let f = std::fs::File::open(path)?;
            ::feasible::verify_vipr(std::io::BufReader::new(f))
        })
        .map_err(map_err)?;
    Ok(PyViprSummary::from(sum))
}

/// Result of solving a model.
#[pyclass(name = "SolveResult", frozen)]
struct PySolveResult {
    #[pyo3(get)]
    status: String,
    #[pyo3(get)]
    objective: Option<f64>,
    #[pyo3(get)]
    values: Option<Vec<f64>>,
    #[pyo3(get)]
    activities: Option<Vec<f64>>,
    #[pyo3(get)]
    duals: Option<Vec<f64>>,
    #[pyo3(get)]
    reduced_costs: Option<Vec<f64>>,
    #[pyo3(get)]
    certified_bound: Option<f64>,
    #[pyo3(get)]
    best_bound: Option<f64>,
    #[pyo3(get)]
    iterations: Option<u64>,
    #[pyo3(get)]
    nodes: Option<u64>,
    #[pyo3(get)]
    solve_time: Option<f64>,
    #[pyo3(get)]
    pool: Option<Vec<(f64, Vec<f64>)>>,
    basis_inner: Option<RsBasis>,
    sol_inner: Option<RsSolution>,
}

impl PySolveResult {
    fn from_outcome(outcome: Outcome) -> Self {
        let (status, sol): (&str, Option<RsSolution>) = match outcome {
            Outcome::Optimal(s) => ("optimal", Some(s)),
            Outcome::Infeasible => ("infeasible", None),
            Outcome::Unbounded => ("unbounded", None),
            Outcome::Stopped { limit, best } => {
                let s = match limit {
                    Limit::Time => "time_limit",
                    Limit::Iterations => "iteration_limit",
                    Limit::Nodes => "node_limit",
                    Limit::Interrupted => "interrupted",
                    _ => "stopped",
                };
                (s, best)
            }
        };
        if let Some(s) = sol {
            let activities = s.activities().to_vec();
            let duals = s.duals().map(|d| d.to_vec());
            let reduced_costs = s.reduced_costs().map(|rc| rc.to_vec());
            let stats = s.stats();
            let pool = s.pool().to_vec();
            let objective = s.objective();
            let values = s.values().to_vec();
            let certified_bound = s.certified_bound();
            let best_bound = stats.best_bound;
            let iterations = stats.iterations;
            let nodes = stats.nodes;
            let solve_time = stats.solve_time.as_secs_f64();
            let basis_inner = s.basis().cloned();
            PySolveResult {
                status: status.to_string(),
                objective: Some(objective),
                values: Some(values),
                activities: Some(activities),
                duals,
                reduced_costs,
                certified_bound,
                best_bound: Some(best_bound),
                iterations: Some(iterations),
                nodes: Some(nodes),
                solve_time: Some(solve_time),
                pool: Some(pool),
                basis_inner,
                sol_inner: Some(s),
            }
        } else {
            PySolveResult {
                status: status.to_string(),
                objective: None,
                values: None,
                activities: None,
                duals: None,
                reduced_costs: None,
                certified_bound: None,
                best_bound: None,
                iterations: None,
                nodes: None,
                solve_time: None,
                pool: None,
                basis_inner: None,
                sol_inner: None,
            }
        }
    }
}

fn extract_index(obj: &Bound<'_, PyAny>) -> PyResult<usize> {
    if let Ok(idx) = obj.extract::<usize>() {
        return Ok(idx);
    }
    if let Ok(attr) = obj.getattr("index") {
        return attr.extract::<usize>();
    }
    Err(PyValueError::new_err("expected an integer index or Var/Constr handle"))
}

#[pymethods]
impl PySolveResult {
    #[getter]
    fn is_optimal(&self) -> bool {
        self.status == "optimal"
    }

    #[getter]
    fn basis(&self) -> Option<PyBasis> {
        self.basis_inner.clone().map(|inner| PyBasis { inner })
    }

    fn value(&self, index: &Bound<'_, PyAny>) -> PyResult<f64> {
        let index = extract_index(index)?;
        let vals = self.values.as_ref().ok_or_else(|| PyValueError::new_err("no primal solution available"))?;
        vals.get(index).copied().ok_or_else(|| PyIndexError::new_err("variable index out of range"))
    }

    fn dual(&self, index: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
        let index = extract_index(index)?;
        match &self.duals {
            None => Ok(None),
            Some(d) => d.get(index).copied().map(Some).ok_or_else(|| PyIndexError::new_err("constraint index out of range")),
        }
    }

    fn reduced_cost(&self, index: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
        let index = extract_index(index)?;
        match &self.reduced_costs {
            None => Ok(None),
            Some(rc) => rc.get(index).copied().map(Some).ok_or_else(|| PyIndexError::new_err("variable index out of range")),
        }
    }

    fn __repr__(&self) -> String {
        match self.objective {
            Some(obj) => format!("SolveResult(status={:?}, objective={obj})", self.status),
            None => format!("SolveResult(status={:?})", self.status),
        }
    }
}

/// Low-level Rust LP/QP/MIP/MIQP model backing the Python `feasible.Model` class.
#[pyclass(name = "_Model")]
struct PyModel {
    inner: RsModel,
}

#[pymethods]
impl PyModel {
    #[new]
    #[pyo3(signature = (sense="minimize"))]
    fn new(sense: &str) -> PyResult<Self> {
        Ok(PyModel { inner: RsModel::new(parse_sense(sense)?) })
    }

    #[staticmethod]
    #[pyo3(signature = (sense, c, lb, ub, col_start, row_idx, vals, row_lb, row_ub, integer=None))]
    #[allow(clippy::too_many_arguments)]
    fn from_csc(
        sense: &str,
        c: Vec<f64>,
        lb: Vec<f64>,
        ub: Vec<f64>,
        col_start: Vec<usize>,
        row_idx: Vec<usize>,
        vals: Vec<f64>,
        row_lb: Vec<f64>,
        row_ub: Vec<f64>,
        integer: Option<Vec<bool>>,
    ) -> PyResult<Self> {
        let sense = parse_sense(sense)?;
        let n = c.len();
        let m = row_lb.len();
        if lb.len() != n || ub.len() != n {
            return Err(PyValueError::new_err("lb and ub must have the same length as c"));
        }
        if row_ub.len() != m {
            return Err(PyValueError::new_err("row_lb and row_ub must have the same length"));
        }
        if col_start.len() != n + 1 {
            return Err(PyValueError::new_err(format!("col_start must have length n + 1 ({}), got {}", n + 1, col_start.len())));
        }
        if row_idx.len() != vals.len() {
            return Err(PyValueError::new_err("row_idx and vals must have the same length"));
        }
        if let Some(ref ints) = integer
            && ints.len() != n
        {
            return Err(PyValueError::new_err("integer mask must have the same length as c"));
        }
        let mut model = RsModel::new(sense);
        for j in 0..n {
            let is_int = integer.as_ref().is_some_and(|v| v[j]);
            if is_int {
                model.try_add_int_var((lb[j], ub[j]), c[j]).map_err(map_err)?;
            } else {
                model.try_add_var((lb[j], ub[j]), c[j]).map_err(map_err)?;
            }
        }
        // Build rows from CSC columns in O(nnz + m + n).
        let mut row_terms: Vec<Vec<(RsVar, f64)>> = vec![Vec::new(); m];
        for j in 0..n {
            let s = col_start[j];
            let e = col_start[j + 1];
            if s > e || e > row_idx.len() {
                return Err(PyValueError::new_err(format!("invalid col_start range [{s}, {e}) for column {j}")));
            }
            for p in s..e {
                let i = row_idx[p];
                let a = vals[p];
                if i >= m {
                    return Err(PyValueError::new_err(format!("row index {i} out of range (m={m})")));
                }
                if !a.is_finite() {
                    return Err(PyValueError::new_err("matrix coefficients must be finite"));
                }
                if a != 0.0 {
                    row_terms[i].push((RsVar::from_index(j), a));
                }
            }
        }
        for i in 0..m {
            let mut expr = LinExpr::new();
            for (v, a) in std::mem::take(&mut row_terms[i]) {
                expr.add_term(v, a);
            }
            model.try_add_constr(expr, (row_lb[i], row_ub[i])).map_err(map_err)?;
        }
        Ok(PyModel { inner: model })
    }

    #[staticmethod]
    fn from_lp(text: &str) -> PyResult<Self> {
        let inner = ::feasible::io::lp::parse(text).map_err(map_err)?;
        Ok(PyModel { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (text, fixed=false))]
    fn from_mps(text: &str, fixed: bool) -> PyResult<Self> {
        let fmt = if fixed { ::feasible::io::MpsFormat::Fixed } else { ::feasible::io::MpsFormat::Free };
        let inner = ::feasible::io::mps::parse(text, fmt).map_err(map_err)?;
        Ok(PyModel { inner })
    }

    #[staticmethod]
    fn read(path: &str) -> PyResult<Self> {
        let inner = RsModel::read(path).map_err(map_err)?;
        Ok(PyModel { inner })
    }

    fn to_lp(&self) -> String {
        ::feasible::io::lp::to_string(&self.inner)
    }

    #[pyo3(signature = (fixed=false))]
    fn to_mps(&self, fixed: bool) -> String {
        let fmt = if fixed { ::feasible::io::MpsFormat::Fixed } else { ::feasible::io::MpsFormat::Free };
        ::feasible::io::mps::to_string(&self.inner, fmt)
    }

    #[pyo3(signature = (lb=0.0, ub=f64::INFINITY, obj=0.0, integer=false, name=None))]
    fn add_var(&mut self, lb: f64, ub: f64, obj: f64, integer: bool, name: Option<&str>) -> PyResult<usize> {
        let v = if integer {
            self.inner.try_add_int_var((lb, ub), obj).map_err(map_err)?
        } else {
            self.inner.try_add_var((lb, ub), obj).map_err(map_err)?
        };
        if let Some(nm) = name {
            self.inner.set_var_name(v, nm);
        }
        Ok(v.index())
    }

    #[pyo3(signature = (terms, lb=f64::NEG_INFINITY, ub=f64::INFINITY, name=None))]
    fn add_constr(&mut self, terms: Vec<(usize, f64)>, lb: f64, ub: f64, name: Option<&str>) -> PyResult<usize> {
        let n = self.inner.num_vars();
        let mut expr = LinExpr::new();
        for (j, a) in terms {
            if j >= n {
                return Err(PyIndexError::new_err(format!("variable index {j} out of range (n={n})")));
            }
            if !a.is_finite() {
                return Err(PyValueError::new_err("constraint coefficient must be finite"));
            }
            expr.add_term(RsVar::from_index(j), a);
        }
        let c = self.inner.try_add_constr(expr, (lb, ub)).map_err(map_err)?;
        if let Some(nm) = name {
            self.inner.set_constr_name(c, nm);
        }
        Ok(c.index())
    }

    fn set_bounds(&mut self, var: usize, lb: f64, ub: f64) -> PyResult<()> {
        if var >= self.inner.num_vars() {
            return Err(PyIndexError::new_err("variable index out of range"));
        }
        self.inner.try_set_bounds(RsVar::from_index(var), (lb, ub)).map_err(map_err)
    }

    fn set_obj(&mut self, var: usize, coef: f64) -> PyResult<()> {
        if var >= self.inner.num_vars() {
            return Err(PyIndexError::new_err("variable index out of range"));
        }
        self.inner.try_set_obj(RsVar::from_index(var), coef).map_err(map_err)
    }

    fn set_obj_offset(&mut self, offset: f64) -> PyResult<()> {
        self.inner.try_set_obj_offset(offset).map_err(map_err)
    }

    fn add_quad_term(&mut self, u: usize, v: usize, coef: f64) -> PyResult<()> {
        let n = self.inner.num_vars();
        if u >= n || v >= n {
            return Err(PyIndexError::new_err("variable index out of range"));
        }
        self.inner.try_add_quad_term(RsVar::from_index(u), RsVar::from_index(v), coef).map_err(map_err)
    }

    fn add_hessian_entry(&mut self, u: usize, v: usize, q: f64) -> PyResult<()> {
        let n = self.inner.num_vars();
        if u >= n || v >= n {
            return Err(PyIndexError::new_err("variable index out of range"));
        }
        self.inner.try_add_hessian_entry(RsVar::from_index(u), RsVar::from_index(v), q).map_err(map_err)
    }

    fn clear_quadratic(&mut self) {
        self.inner.clear_quadratic();
    }

    #[getter]
    fn has_quadratic(&self) -> bool {
        self.inner.has_quadratic()
    }

    fn set_constr_bounds(&mut self, constr: usize, lb: f64, ub: f64) -> PyResult<()> {
        if constr >= self.inner.num_constrs() {
            return Err(PyIndexError::new_err("constraint index out of range"));
        }
        self.inner.try_set_constr_bounds(RsConstr::from_index(constr), (lb, ub)).map_err(map_err)
    }

    #[getter]
    fn num_vars(&self) -> usize {
        self.inner.num_vars()
    }

    #[getter]
    fn num_constrs(&self) -> usize {
        self.inner.num_constrs()
    }

    #[getter]
    fn num_nonzeros(&self) -> usize {
        self.inner.num_nonzeros()
    }

    #[getter]
    fn num_indicators(&self) -> usize {
        self.inner.num_indicators()
    }

    #[getter]
    fn num_sos(&self) -> usize {
        self.inner.num_sos()
    }

    #[getter]
    fn num_quad_constrs(&self) -> usize {
        self.inner.num_quad_constrs()
    }

    #[pyo3(signature = (bin_var, active_val, terms, lb=f64::NEG_INFINITY, ub=f64::INFINITY))]
    fn add_indicator(&mut self, bin_var: usize, active_val: bool, terms: Vec<(usize, f64)>, lb: f64, ub: f64) -> PyResult<()> {
        let n = self.inner.num_vars();
        if bin_var >= n {
            return Err(PyIndexError::new_err("binary variable index out of range"));
        }
        let mut expr = LinExpr::new();
        for (j, a) in terms {
            if j >= n {
                return Err(PyIndexError::new_err(format!("variable index {j} out of range (n={n})")));
            }
            if !a.is_finite() {
                return Err(PyValueError::new_err("indicator coefficient must be finite"));
            }
            expr.add_term(RsVar::from_index(j), a);
        }
        self.inner.try_add_indicator(RsVar::from_index(bin_var), active_val, expr, (lb, ub)).map_err(map_err)
    }

    fn add_sos1(&mut self, members: Vec<(usize, f64)>) -> PyResult<()> {
        let n = self.inner.num_vars();
        let mut rs = Vec::with_capacity(members.len());
        for (j, w) in members {
            if j >= n {
                return Err(PyIndexError::new_err(format!("variable index {j} out of range (n={n})")));
            }
            rs.push((RsVar::from_index(j), w));
        }
        self.inner.try_add_sos1(&rs).map_err(map_err)
    }

    fn add_sos2(&mut self, members: Vec<(usize, f64)>) -> PyResult<()> {
        let n = self.inner.num_vars();
        let mut rs = Vec::with_capacity(members.len());
        for (j, w) in members {
            if j >= n {
                return Err(PyIndexError::new_err(format!("variable index {j} out of range (n={n})")));
            }
            rs.push((RsVar::from_index(j), w));
        }
        self.inner.try_add_sos2(&rs).map_err(map_err)
    }

    fn add_quad_constr(&mut self, quad_terms: Vec<(usize, usize, f64)>, lin_terms: Vec<(usize, f64)>, ub: f64) -> PyResult<()> {
        let n = self.inner.num_vars();
        let mut qt = Vec::with_capacity(quad_terms.len());
        for (u, v, c) in quad_terms {
            if u >= n || v >= n {
                return Err(PyIndexError::new_err("variable index out of range"));
            }
            qt.push((RsVar::from_index(u), RsVar::from_index(v), c));
        }
        let mut lin = LinExpr::new();
        for (j, a) in lin_terms {
            if j >= n {
                return Err(PyIndexError::new_err("variable index out of range"));
            }
            if !a.is_finite() {
                return Err(PyValueError::new_err("linear coefficient must be finite"));
            }
            lin.add_term(RsVar::from_index(j), a);
        }
        self.inner.try_add_quad_constr(&qt, lin, ub).map_err(map_err)
    }

    fn add_soc_constr(&mut self, terms: Vec<(usize, f64)>, rhs: usize) -> PyResult<()> {
        let n = self.inner.num_vars();
        if rhs >= n {
            return Err(PyIndexError::new_err("rhs variable index out of range"));
        }
        let mut rs = Vec::with_capacity(terms.len());
        for (j, a) in terms {
            if j >= n {
                return Err(PyIndexError::new_err("variable index out of range"));
            }
            rs.push((RsVar::from_index(j), a));
        }
        self.inner.try_add_soc_constr(&rs, RsVar::from_index(rhs)).map_err(map_err)
    }

    #[pyo3(signature = (
        *,
        time_limit=None,
        iteration_limit=None,
        node_limit=None,
        pool_limit=None,
        mip_gap=None,
        int_tol=None,
        primal_tol=None,
        dual_tol=None,
        method=None,
        presolve=None,
        cuts=None,
        threads=None,
        concurrent=None,
        symmetry=None,
        relax_integrality=None,
        seed=None,
        verbose=None,
        mip_start=None,
        objective_cutoff=None,
        warm_start=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve(
        &self,
        py: Python<'_>,
        time_limit: Option<f64>,
        iteration_limit: Option<u64>,
        node_limit: Option<u64>,
        pool_limit: Option<usize>,
        mip_gap: Option<f64>,
        int_tol: Option<f64>,
        primal_tol: Option<f64>,
        dual_tol: Option<f64>,
        method: Option<&str>,
        presolve: Option<bool>,
        cuts: Option<bool>,
        threads: Option<usize>,
        concurrent: Option<bool>,
        symmetry: Option<bool>,
        relax_integrality: Option<bool>,
        seed: Option<u64>,
        verbose: Option<bool>,
        mip_start: Option<Vec<f64>>,
        objective_cutoff: Option<f64>,
        warm_start: Option<PyRef<'_, PyBasis>>,
    ) -> PyResult<PySolveResult> {
        let mut opts = Options::default();
        if let Some(secs) = time_limit {
            let dur = Duration::try_from_secs_f64(secs)
                .map_err(|_| PyValueError::new_err("time_limit must be finite, non-negative, and representable"))?;
            opts.time_limit = Some(dur);
        }
        opts.iteration_limit = iteration_limit;
        opts.node_limit = node_limit;
        if let Some(pl) = pool_limit {
            if pl == 0 {
                return Err(PyValueError::new_err("pool_limit must be at least 1"));
            }
            opts.pool_limit = pl;
        }
        if let Some(v) = mip_gap {
            if !v.is_finite() || v < 0.0 {
                return Err(PyValueError::new_err("mip_gap must be finite and non-negative"));
            }
            opts.mip_gap = v;
        }
        if let Some(v) = int_tol {
            if !v.is_finite() || v < 0.0 {
                return Err(PyValueError::new_err("int_tol must be finite and non-negative"));
            }
            opts.int_tol = v;
        }
        if let Some(v) = primal_tol {
            if !v.is_finite() || v < 0.0 {
                return Err(PyValueError::new_err("primal_tol must be finite and non-negative"));
            }
            opts.primal_tol = v;
        }
        if let Some(v) = dual_tol {
            if !v.is_finite() || v < 0.0 {
                return Err(PyValueError::new_err("dual_tol must be finite and non-negative"));
            }
            opts.dual_tol = v;
        }
        if let Some(m) = method {
            let (parsed, default_conc) = parse_method(m)?;
            opts.method = parsed;
            if concurrent.is_none() {
                opts.concurrent = default_conc;
            }
        }
        if let Some(v) = presolve {
            opts.presolve = v;
        }
        if let Some(v) = cuts {
            opts.cuts = v;
        }
        if let Some(v) = threads {
            opts.threads = v;
        }
        if let Some(v) = concurrent {
            opts.concurrent = v;
        }
        if let Some(v) = symmetry {
            opts.symmetry = v;
        }
        if let Some(v) = relax_integrality {
            opts.relax_integrality = v;
        }
        if let Some(v) = seed {
            opts.seed = v;
        }
        if let Some(v) = verbose {
            opts.verbose = v;
        }
        if let Some(ms) = mip_start {
            if ms.len() != self.inner.num_vars() {
                return Err(PyValueError::new_err(format!(
                    "mip_start length {} does not match num_vars {}",
                    ms.len(),
                    self.inner.num_vars()
                )));
            }
            if ms.iter().any(|v| !v.is_finite()) {
                return Err(PyValueError::new_err("mip_start values must be finite"));
            }
            opts.mip_start = Some(ms);
        }
        if let Some(oc) = objective_cutoff {
            if !oc.is_finite() {
                return Err(PyValueError::new_err("objective_cutoff must be finite"));
            }
            opts.objective_cutoff = Some(oc);
        }
        if let Some(ws) = warm_start {
            opts.warm_start = Some(ws.inner.clone());
        }
        let outcome = py.allow_threads(|| self.inner.solve(&opts)).map_err(map_err)?;
        py.check_signals()?;
        Ok(PySolveResult::from_outcome(outcome))
    }

    #[pyo3(signature = (*, time_limit=None, threads=None))]
    fn compute_iis(&self, py: Python<'_>, time_limit: Option<f64>, threads: Option<usize>) -> PyResult<Option<PyIis>> {
        let mut opts = Options::default();
        if let Some(secs) = time_limit {
            let dur = Duration::try_from_secs_f64(secs)
                .map_err(|_| PyValueError::new_err("time_limit must be finite, non-negative, and representable"))?;
            opts.time_limit = Some(dur);
        }
        if let Some(t) = threads {
            opts.threads = t;
        }
        let iis = py.allow_threads(|| self.inner.compute_iis(&opts)).map_err(map_err)?;
        Ok(iis.map(PyIis::from))
    }

    fn sensitivity(&self, py: Python<'_>, result: PyRef<'_, PySolveResult>) -> PyResult<PySensitivity> {
        let sol = result.sol_inner.as_ref().ok_or_else(|| PyValueError::new_err("SolveResult does not contain a solution"))?;
        let sens = py.allow_threads(|| self.inner.sensitivity(sol)).map_err(map_err)?;
        Ok(PySensitivity::from(sens))
    }

    #[pyo3(signature = (*, time_limit=None, iteration_limit=None, threads=None))]
    fn solve_exact(
        &self,
        py: Python<'_>,
        time_limit: Option<f64>,
        iteration_limit: Option<u64>,
        threads: Option<usize>,
    ) -> PyResult<PyExactResult> {
        let mut opts = Options::default();
        if let Some(secs) = time_limit {
            let dur = Duration::try_from_secs_f64(secs)
                .map_err(|_| PyValueError::new_err("time_limit must be finite, non-negative, and representable"))?;
            opts.time_limit = Some(dur);
        }
        opts.iteration_limit = iteration_limit;
        if let Some(t) = threads {
            opts.threads = t;
        }
        let outcome = py.allow_threads(|| self.inner.solve_exact(&opts)).map_err(map_err)?;
        py.check_signals()?;
        Ok(PyExactResult::from_exact(outcome, self.inner.num_vars()))
    }

    #[pyo3(signature = (path=None, *, time_limit=None, threads=None))]
    fn write_certificate(
        &self,
        py: Python<'_>,
        path: Option<&str>,
        time_limit: Option<f64>,
        threads: Option<usize>,
    ) -> PyResult<(PySolveResult, Option<String>)> {
        let mut opts = Options::default();
        if let Some(secs) = time_limit {
            let dur = Duration::try_from_secs_f64(secs)
                .map_err(|_| PyValueError::new_err("time_limit must be finite, non-negative, and representable"))?;
            opts.time_limit = Some(dur);
        }
        if let Some(t) = threads {
            opts.threads = t;
        }
        if let Some(p) = path {
            let outcome = py
                .allow_threads(|| -> Result<Outcome, ::feasible::Error> {
                    let f = std::io::BufWriter::new(std::fs::File::create(p)?);
                    let (out, _) = self.inner.write_certificate(&opts, f)?;
                    Ok(out)
                })
                .map_err(map_err)?;
            py.check_signals()?;
            Ok((PySolveResult::from_outcome(outcome), None))
        } else {
            let (outcome, text) = py
                .allow_threads(|| -> Result<(Outcome, String), ::feasible::Error> {
                    let mut buf = Vec::new();
                    let (out, _) = self.inner.write_certificate(&opts, &mut buf)?;
                    let s = String::from_utf8(buf)
                        .map_err(|e| ::feasible::Error::InvalidModel(format!("invalid UTF-8 certificate: {e}")))?;
                    Ok((out, s))
                })
                .map_err(map_err)?;
            py.check_signals()?;
            Ok((PySolveResult::from_outcome(outcome), Some(text)))
        }
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyModel>()?;
    m.add_class::<PySolveResult>()?;
    m.add_class::<PyBasis>()?;
    m.add_class::<PyIis>()?;
    m.add_class::<PySensitivity>()?;
    m.add_class::<PyExactResult>()?;
    m.add_class::<PyViprSummary>()?;
    m.add_function(wrap_pyfunction!(verify_vipr_text, m)?)?;
    m.add_function(wrap_pyfunction!(verify_vipr_path, m)?)?;
    Ok(())
}
