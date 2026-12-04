//! PyO3 native extension (`feasible._core`) wrapping the `feasible` Rust solver.

use std::time::Duration;

use ::feasible::{
    Basis as RsBasis, Constr as RsConstr, Iis as RsIis, IisMember as RsIisMember, Limit, LinExpr, Method, Model as RsModel,
    Options, Outcome, Sense, Solution as RsSolution, Var as RsVar,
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

fn validate_bounds(lb: f64, ub: f64) -> PyResult<(f64, f64)> {
    if lb.is_nan() || ub.is_nan() {
        return Err(PyValueError::new_err("bounds must not be NaN"));
    }
    if lb == f64::INFINITY || ub == f64::NEG_INFINITY {
        return Err(PyValueError::new_err("invalid infinite bound"));
    }
    if lb > ub {
        return Err(PyValueError::new_err(format!("lower bound {lb} exceeds upper bound {ub}")));
    }
    Ok((lb, ub))
}

fn map_err(e: ::feasible::Error) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn sum_terms(mut terms: Vec<(usize, f64)>) -> PyResult<LinExpr> {
    terms.sort_by_key(|&(j, _)| j);
    let mut expr = LinExpr::new();
    let mut cur: Option<(usize, f64)> = None;
    for (j, a) in terms {
        if a == 0.0 {
            continue;
        }
        match &mut cur {
            Some((cj, ca)) if *cj == j => {
                *ca += a;
                if !ca.is_finite() {
                    return Err(PyValueError::new_err("summed constraint coefficient overflowed"));
                }
            }
            Some((cj, ca)) => {
                if *ca != 0.0 {
                    expr.add_term(RsVar::from_index(*cj), *ca);
                }
                cur = Some((j, a));
            }
            None => cur = Some((j, a)),
        }
    }
    if let Some((cj, ca)) = cur
        && ca != 0.0
    {
        expr.add_term(RsVar::from_index(cj), ca);
    }
    Ok(expr)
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
    basis_inner: Option<RsBasis>,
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
            PySolveResult {
                status: status.to_string(),
                objective: Some(s.objective()),
                values: Some(s.values().to_vec()),
                activities: Some(activities),
                duals,
                reduced_costs,
                certified_bound: s.certified_bound(),
                best_bound: Some(stats.best_bound),
                iterations: Some(stats.iterations),
                nodes: Some(stats.nodes),
                solve_time: Some(stats.solve_time.as_secs_f64()),
                basis_inner: s.basis().cloned(),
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
                basis_inner: None,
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
            if !c[j].is_finite() {
                return Err(PyValueError::new_err(format!("objective coefficient {j} must be finite")));
            }
            let (l, u) = validate_bounds(lb[j], ub[j])?;
            let is_int = integer.as_ref().is_some_and(|v| v[j]);
            if is_int {
                model.add_int_var((l, u), c[j]);
            } else {
                model.add_var((l, u), c[j]);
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
            let (l, u) = validate_bounds(row_lb[i], row_ub[i])?;
            let expr = sum_terms(std::mem::take(&mut row_terms[i]).into_iter().map(|(v, a)| (v.index(), a)).collect())?;
            model.add_constr(expr, (l, u));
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
        let (l, u) = validate_bounds(lb, ub)?;
        if !obj.is_finite() {
            return Err(PyValueError::new_err("objective coefficient must be finite"));
        }
        let v = if integer { self.inner.add_int_var((l, u), obj) } else { self.inner.add_var((l, u), obj) };
        if let Some(nm) = name {
            self.inner.set_var_name(v, nm);
        }
        Ok(v.index())
    }

    #[pyo3(signature = (terms, lb=f64::NEG_INFINITY, ub=f64::INFINITY, name=None))]
    fn add_constr(&mut self, terms: Vec<(usize, f64)>, lb: f64, ub: f64, name: Option<&str>) -> PyResult<usize> {
        let (l, u) = validate_bounds(lb, ub)?;
        let n = self.inner.num_vars();
        for &(j, a) in &terms {
            if j >= n {
                return Err(PyIndexError::new_err(format!("variable index {j} out of range (n={n})")));
            }
            if !a.is_finite() {
                return Err(PyValueError::new_err("constraint coefficient must be finite"));
            }
        }
        let expr = sum_terms(terms)?;
        let c = self.inner.add_constr(expr, (l, u));
        if let Some(nm) = name {
            self.inner.set_constr_name(c, nm);
        }
        Ok(c.index())
    }

    fn set_bounds(&mut self, var: usize, lb: f64, ub: f64) -> PyResult<()> {
        if var >= self.inner.num_vars() {
            return Err(PyIndexError::new_err("variable index out of range"));
        }
        let (l, u) = validate_bounds(lb, ub)?;
        self.inner.set_bounds(RsVar::from_index(var), (l, u));
        Ok(())
    }

    fn set_obj(&mut self, var: usize, coef: f64) -> PyResult<()> {
        if var >= self.inner.num_vars() {
            return Err(PyIndexError::new_err("variable index out of range"));
        }
        if !coef.is_finite() {
            return Err(PyValueError::new_err("objective coefficient must be finite"));
        }
        self.inner.set_obj(RsVar::from_index(var), coef);
        Ok(())
    }

    fn set_obj_offset(&mut self, offset: f64) -> PyResult<()> {
        if !offset.is_finite() {
            return Err(PyValueError::new_err("objective offset must be finite"));
        }
        self.inner.set_obj_offset(offset);
        Ok(())
    }

    fn add_quad_term(&mut self, u: usize, v: usize, coef: f64) -> PyResult<()> {
        let q = if u == v { 2.0 * coef } else { coef };
        self.add_hessian_entry(u, v, q)
    }

    fn add_hessian_entry(&mut self, u: usize, v: usize, q: f64) -> PyResult<()> {
        let n = self.inner.num_vars();
        if u >= n || v >= n {
            return Err(PyIndexError::new_err("variable index out of range"));
        }
        if !q.is_finite() {
            return Err(PyValueError::new_err("quadratic objective coefficient must be finite"));
        }
        let (lo, hi) = if u <= v { (u, v) } else { (v, u) };
        if let Some((_, _, old)) = self.inner.hessian_entries().find(|&(a, b, _)| a.index() == lo && b.index() == hi)
            && !(old + q).is_finite()
        {
            return Err(PyValueError::new_err("accumulated quadratic objective coefficient overflowed"));
        }
        self.inner.add_hessian_entry(RsVar::from_index(u), RsVar::from_index(v), q);
        Ok(())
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
        let (l, u) = validate_bounds(lb, ub)?;
        self.inner.set_constr_bounds(RsConstr::from_index(constr), (l, u));
        Ok(())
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

    #[pyo3(signature = (
        *,
        time_limit=None,
        iteration_limit=None,
        node_limit=None,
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
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyModel>()?;
    m.add_class::<PySolveResult>()?;
    m.add_class::<PyBasis>()?;
    m.add_class::<PyIis>()?;
    Ok(())
}
