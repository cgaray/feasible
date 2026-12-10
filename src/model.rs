//! Model building: public [`Model`] handle over [`Problem`] and [`Names`].

pub use crate::problem::{Constr, IntoBounds, LinExpr, Sense, SosKind, Var};
use crate::problem::{Names, Problem};

/// A linear, quadratic, or mixed-integer optimization model.
///
/// ```
/// use feasible::{Model, Options, Sense};
///
/// let mut m = Model::new(Sense::Maximize);
/// let x = m.add_var(0.0.., 10.0);
/// let y = m.add_var(0.0.., 6.0);
/// m.add_constr(x + y, ..=100.0);
/// m.add_constr(10.0 * x + 4.0 * y, ..=600.0);
/// let sol = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
/// assert!((sol.objective() - 733.0 - 1.0 / 3.0).abs() < 1e-6);
/// assert!((sol[x] - 100.0 / 3.0).abs() < 1e-6);
/// ```
#[derive(Debug, Clone, Default)]
pub struct Model {
    pub(crate) prob: Problem,
    pub(crate) names: Names,
}

impl Model {
    /// Create an empty model with the given optimization [`Sense`].
    pub fn new(sense: Sense) -> Model {
        Model { prob: Problem::new(sense), names: Names::default() }
    }

    pub(crate) fn from_parts(prob: Problem, names: Names) -> Model {
        Model { prob, names }
    }

    // ----- variables ----------------------------------------------------------------

    /// Add a continuous variable with the given bounds and objective coefficient.
    pub fn add_var(&mut self, bounds: impl IntoBounds, obj: f64) -> Var {
        self.prob.add_var(bounds, obj)
    }

    /// Add an integer variable.
    pub fn add_int_var(&mut self, bounds: impl IntoBounds, obj: f64) -> Var {
        self.prob.add_int_var(bounds, obj)
    }

    /// Add a binary (0/1) variable.
    pub fn add_bin_var(&mut self, obj: f64) -> Var {
        self.prob.add_bin_var(obj)
    }

    /// Number of variables in the model.
    pub fn num_vars(&self) -> usize {
        self.prob.num_vars()
    }

    /// Iterator over all variable handles in creation order.
    pub fn vars(&self) -> impl ExactSizeIterator<Item = Var> + use<> {
        self.prob.vars()
    }

    /// Set the `(lower, upper)` bounds of variable `v`.
    pub fn set_bounds(&mut self, v: Var, bounds: impl IntoBounds) {
        self.prob.set_bounds(v, bounds);
    }

    /// `(lower, upper)` bounds of a variable; infinite when absent.
    pub fn bounds(&self, v: Var) -> (f64, f64) {
        self.prob.bounds(v)
    }

    /// Set the linear objective coefficient of variable `v`.
    pub fn set_obj(&mut self, v: Var, coef: f64) {
        self.prob.set_obj(v, coef);
    }

    /// Linear objective coefficient of variable `v`.
    pub fn obj(&self, v: Var) -> f64 {
        self.prob.obj(v)
    }

    /// Mark variable `v` as integer (`true`) or continuous (`false`).
    pub fn set_integer(&mut self, v: Var, integer: bool) {
        self.prob.set_integer(v, integer);
    }

    /// Whether variable `v` is constrained to take integer values.
    pub fn is_integer(&self, v: Var) -> bool {
        self.prob.is_integer(v)
    }

    /// Non-zeros of a variable's column: `(constraint, coefficient)`.
    pub fn column(&self, v: Var) -> impl Iterator<Item = (Constr, f64)> + '_ {
        self.prob.column(v)
    }

    /// Assign a display/file-export name to variable `v`.
    pub fn set_var_name(&mut self, v: Var, name: impl Into<String>) {
        assert!(v.0 < self.num_vars(), "variable does not belong to this model");
        self.names.var_names.insert(v.0, name.into());
    }

    /// Assigned name of variable `v`, if any.
    pub fn var_name(&self, v: Var) -> Option<&str> {
        self.names.var_names.get(&v.0).map(String::as_str)
    }

    /// Find a variable by name (linear scan).
    pub fn var_by_name(&self, name: &str) -> Option<Var> {
        self.names.var_names.iter().find(|(_, n)| *n == name).map(|(&j, _)| Var(j))
    }

    // ----- constraints --------------------------------------------------------------

    /// Add the constraint `lb <= expr <= ub`. A constant in `expr` is moved
    /// into the bounds.
    pub fn add_constr(&mut self, expr: impl Into<LinExpr>, bounds: impl IntoBounds) -> Constr {
        self.prob.add_constr(expr, bounds)
    }

    /// Number of linear constraints in the model.
    pub fn num_constrs(&self) -> usize {
        self.prob.num_constrs()
    }

    /// Iterator over all constraint handles in creation order.
    pub fn constrs(&self) -> impl ExactSizeIterator<Item = Constr> + use<> {
        self.prob.constrs()
    }

    /// Set the `(lower, upper)` bounds of constraint `c`.
    pub fn set_constr_bounds(&mut self, c: Constr, bounds: impl IntoBounds) {
        self.prob.set_constr_bounds(c, bounds);
    }

    /// `(lower, upper)` bounds of constraint `c`; infinite when absent.
    pub fn constr_bounds(&self, c: Constr) -> (f64, f64) {
        self.prob.constr_bounds(c)
    }

    /// Set (or, with `0.0`, remove) a single constraint coefficient.
    ///
    /// # Panics
    ///
    /// If `c` or `v` does not belong to this model, or `value` is not finite.
    pub fn set_coef(&mut self, c: Constr, v: Var, value: f64) {
        self.prob.set_coef(c, v, value);
    }

    /// Matrix coefficient of variable `v` in constraint `c` (`0.0` if absent).
    pub fn coef(&self, c: Constr, v: Var) -> f64 {
        self.prob.coef(c, v)
    }

    /// Assign a display/file-export name to constraint `c`.
    pub fn set_constr_name(&mut self, c: Constr, name: impl Into<String>) {
        assert!(c.0 < self.num_constrs(), "constraint does not belong to this model");
        self.names.constr_names.insert(c.0, name.into());
    }

    /// Assigned name of constraint `c`, if any.
    pub fn constr_name(&self, c: Constr) -> Option<&str> {
        self.names.constr_names.get(&c.0).map(String::as_str)
    }

    /// Find a constraint by name (linear scan).
    pub fn constr_by_name(&self, name: &str) -> Option<Constr> {
        self.names.constr_names.iter().find(|(_, n)| *n == name).map(|(&i, _)| Constr(i))
    }

    // ----- objective and model attributes -------------------------------------------

    /// Optimization direction (`Minimize` or `Maximize`).
    pub fn sense(&self) -> Sense {
        self.prob.sense()
    }

    /// Change the optimization direction (`Minimize` or `Maximize`).
    pub fn set_sense(&mut self, sense: Sense) {
        self.prob.set_sense(sense);
    }

    /// Replace the objective by `expr` (clears any quadratic terms; the
    /// constant becomes the offset).
    pub fn set_objective(&mut self, expr: impl Into<LinExpr>) {
        self.prob.set_objective(expr);
    }

    /// Constant term of the objective.
    pub fn obj_offset(&self) -> f64 {
        self.prob.obj_offset()
    }

    /// Set the constant term added to the objective value.
    pub fn set_obj_offset(&mut self, offset: f64) {
        self.prob.set_obj_offset(offset);
    }

    /// Add `coef * u * v` to the quadratic objective.
    ///
    /// Under the canonical objective `c^T x + 0.5 * x^T Q x + offset`, this
    /// adds `2 * coef` to `Q[u, u]` when `u == v`, or `coef` to `Q[u, v] = Q[v, u]`
    /// when `u != v`.
    pub fn add_quad_term(&mut self, u: Var, v: Var, coef: f64) {
        self.prob.add_quad_term(u, v, coef);
    }

    /// Add `q` to the symmetric Hessian entry `Q[u, v] = Q[v, u]` of the
    /// quadratic objective `0.5 * x^T Q x`.
    pub fn add_hessian_entry(&mut self, u: Var, v: Var, q: f64) {
        self.prob.add_hessian_entry(u, v, q);
    }

    /// Remove all quadratic objective terms.
    pub fn clear_quadratic(&mut self) {
        self.prob.clear_quadratic();
    }

    /// Whether the model has any quadratic objective terms.
    pub fn has_quadratic(&self) -> bool {
        self.prob.has_quadratic()
    }

    /// Upper-triangular entries `(u, v, Q[u, v])` (`u <= v`) of the symmetric
    /// Hessian `Q` in `0.5 * x^T Q x`.
    pub fn hessian_entries(&self) -> impl Iterator<Item = (Var, Var, f64)> + '_ {
        self.prob.hessian_entries()
    }

    /// Model name (e.g. from the MPS `NAME` header), if set.
    pub fn name(&self) -> Option<&str> {
        self.names.name.as_deref()
    }

    /// Set the model name used when writing MPS or LP files.
    pub fn set_name(&mut self, name: impl Into<String>) {
        self.names.name = Some(name.into());
    }

    /// Objective row name (used when writing MPS or LP files), if set.
    pub fn obj_name(&self) -> Option<&str> {
        self.names.obj_name.as_deref()
    }

    /// Set the objective row name used when writing MPS or LP files.
    pub fn set_obj_name(&mut self, name: impl Into<String>) {
        self.names.obj_name = Some(name.into());
    }

    /// Total number of non-zero entries in the linear constraint matrix.
    pub fn num_nonzeros(&self) -> usize {
        self.prob.num_nonzeros()
    }

    // ----- indicators, SOS, and quadratic / SOCP constraints ------------------------

    /// Add an indicator constraint: `bin == active_val  ==>  bounds` on `expr`
    /// (`bin` must be a binary variable).
    pub fn add_indicator(&mut self, bin: Var, active_val: bool, expr: impl Into<LinExpr>, bounds: impl IntoBounds) {
        if let Err(msg) = self.prob.try_add_indicator(bin, active_val, expr.into(), bounds.into_bounds()) {
            panic!("{msg}");
        }
    }

    /// Number of indicator constraints in the model.
    pub fn num_indicators(&self) -> usize {
        self.prob.indicators.len()
    }

    /// Add a Special Ordered Set of type 1 (`SOS1`): at most one variable in
    /// `members` may be non-zero (`(variable, distinct_weight)` pairs).
    pub fn add_sos1(&mut self, members: &[(Var, f64)]) {
        if let Err(msg) = self.prob.try_add_sos(SosKind::Sos1, members) {
            panic!("{msg}");
        }
    }

    /// Add a Special Ordered Set of type 2 (`SOS2`): at most two variables in
    /// `members` may be non-zero, and any two non-zero variables must be
    /// adjacent in ascending weight order.
    pub fn add_sos2(&mut self, members: &[(Var, f64)]) {
        if let Err(msg) = self.prob.try_add_sos(SosKind::Sos2, members) {
            panic!("{msg}");
        }
    }

    /// Number of SOS1/SOS2 sets in the model.
    pub fn num_sos(&self) -> usize {
        self.prob.sos.len()
    }

    /// Add a convex quadratic constraint `sum_k coef_k * u_k * v_k + lin <= ub`.
    pub fn add_quad_constr(&mut self, quad_terms: &[(Var, Var, f64)], lin: impl Into<LinExpr>, ub: f64) {
        if let Err(msg) = self.prob.try_add_quad_constr(quad_terms, lin.into(), ub) {
            panic!("{msg}");
        }
    }

    /// Add a second-order cone (Lorentz) constraint `|| (alpha_1 x_1, ..., alpha_k x_k) ||_2 <= rhs`
    /// (with `rhs >= 0` enforced automatically).
    pub fn add_soc_constr(&mut self, terms: &[(Var, f64)], rhs: Var) {
        if let Err(msg) = self.prob.try_add_soc_constr(terms, rhs, 1.0) {
            panic!("{msg}");
        }
    }

    /// Number of quadratic and second-order cone constraints in the model.
    pub fn num_quad_constrs(&self) -> usize {
        self.prob.qconstrs.len()
    }

    /// Whether the model contains any integer or binary variables.
    pub fn has_integers(&self) -> bool {
        self.prob.has_integers()
    }

    // ----- evaluation ---------------------------------------------------------------

    /// Objective value at the point `x` (indexed by variable).
    pub fn eval_objective(&self, x: &[f64]) -> f64 {
        self.prob.eval_objective(x)
    }

    /// Constraint activities at the point `x`.
    pub fn eval_activities(&self, x: &[f64]) -> Vec<f64> {
        self.prob.eval_activities(x)
    }

    /// Evaluate unscaled primal bound, constraint, integrality, and dual KKT
    /// residuals of `sol` directly against this model.
    pub fn violations(&self, sol: &crate::Solution, relax_integrality: bool) -> crate::Violations {
        crate::Violations::of(&self.prob, sol, relax_integrality)
    }

    // ----- fallible builders & model validation -------------------------------------

    /// Fallible counterpart to [`Model::add_var`]; returns [`Error::InvalidModel`](crate::Error::InvalidModel)
    /// instead of panicking when bounds or `obj` are invalid.
    pub fn try_add_var(&mut self, bounds: impl IntoBounds, obj: f64) -> Result<Var, crate::Error> {
        let (lb, ub) = check_bounds(bounds)?;
        check_finite(obj, "objective coefficient must be finite")?;
        Ok(self.prob.add_var((lb, ub), obj))
    }

    /// Fallible counterpart to [`Model::add_int_var`].
    pub fn try_add_int_var(&mut self, bounds: impl IntoBounds, obj: f64) -> Result<Var, crate::Error> {
        let (lb, ub) = check_bounds(bounds)?;
        check_finite(obj, "objective coefficient must be finite")?;
        Ok(self.prob.add_int_var((lb, ub), obj))
    }

    /// Fallible counterpart to [`Model::add_constr`]; returns [`Error::InvalidModel`](crate::Error::InvalidModel)
    /// on NaN/infinite summed coefficients, invalid bounds, or out-of-range variables.
    pub fn try_add_constr(&mut self, expr: impl Into<LinExpr>, bounds: impl IntoBounds) -> Result<Constr, crate::Error> {
        let (terms, constant) = check_expr(&self.prob, expr.into())?;
        let (lb, ub) = check_bounds(bounds)?;
        let (lb, ub) = check_bounds((lb - constant, ub - constant))?;
        let mut norm = LinExpr::new();
        for (j, a) in terms {
            norm.add_term(Var(j), a);
        }
        Ok(self.prob.add_constr(norm, (lb, ub)))
    }

    /// Fallible counterpart to [`Model::set_bounds`].
    pub fn try_set_bounds(&mut self, v: Var, bounds: impl IntoBounds) -> Result<(), crate::Error> {
        check_var(&self.prob, v)?;
        let (lb, ub) = check_bounds(bounds)?;
        self.prob.set_bounds(v, (lb, ub));
        Ok(())
    }

    /// Fallible counterpart to [`Model::set_constr_bounds`].
    pub fn try_set_constr_bounds(&mut self, c: Constr, bounds: impl IntoBounds) -> Result<(), crate::Error> {
        check_constr(&self.prob, c)?;
        let (lb, ub) = check_bounds(bounds)?;
        self.prob.set_constr_bounds(c, (lb, ub));
        Ok(())
    }

    /// Fallible counterpart to [`Model::set_obj`].
    pub fn try_set_obj(&mut self, v: Var, coef: f64) -> Result<(), crate::Error> {
        check_var(&self.prob, v)?;
        check_finite(coef, "objective coefficient must be finite")?;
        self.prob.set_obj(v, coef);
        Ok(())
    }

    /// Fallible counterpart to [`Model::set_obj_offset`].
    pub fn try_set_obj_offset(&mut self, offset: f64) -> Result<(), crate::Error> {
        check_finite(offset, "objective offset must be finite")?;
        self.prob.set_obj_offset(offset);
        Ok(())
    }

    /// Fallible counterpart to [`Model::set_objective`].
    pub fn try_set_objective(&mut self, expr: impl Into<LinExpr>) -> Result<(), crate::Error> {
        let (terms, constant) = check_expr(&self.prob, expr.into())?;
        let mut norm = LinExpr::from(constant);
        for (j, a) in terms {
            norm.add_term(Var(j), a);
        }
        self.prob.set_objective(norm);
        Ok(())
    }

    /// Fallible counterpart to [`Model::set_coef`].
    pub fn try_set_coef(&mut self, c: Constr, v: Var, value: f64) -> Result<(), crate::Error> {
        check_constr(&self.prob, c)?;
        check_var(&self.prob, v)?;
        check_finite(value, "coefficient must be finite")?;
        self.prob.set_coef(c, v, value);
        Ok(())
    }

    /// Fallible counterpart to [`Model::add_quad_term`].
    pub fn try_add_quad_term(&mut self, u: Var, v: Var, coef: f64) -> Result<(), crate::Error> {
        let q = if u == v { 2.0 * coef } else { coef };
        self.try_add_hessian_entry(u, v, q)
    }

    /// Fallible counterpart to [`Model::add_hessian_entry`].
    pub fn try_add_hessian_entry(&mut self, u: Var, v: Var, q: f64) -> Result<(), crate::Error> {
        self.prob.try_add_hessian_entry(u, v, q).map_err(|s| crate::Error::InvalidModel(s.into()))
    }

    /// Fallible counterpart to [`Model::add_indicator`].
    pub fn try_add_indicator(
        &mut self,
        bin: Var,
        active_val: bool,
        expr: impl Into<LinExpr>,
        bounds: impl IntoBounds,
    ) -> Result<(), crate::Error> {
        self.prob.try_add_indicator(bin, active_val, expr.into(), bounds.into_bounds()).map_err(invalid_model)
    }

    /// Fallible counterpart to [`Model::add_sos1`].
    pub fn try_add_sos1(&mut self, members: &[(Var, f64)]) -> Result<(), crate::Error> {
        self.prob.try_add_sos(SosKind::Sos1, members).map_err(invalid_model)
    }

    /// Fallible counterpart to [`Model::add_sos2`].
    pub fn try_add_sos2(&mut self, members: &[(Var, f64)]) -> Result<(), crate::Error> {
        self.prob.try_add_sos(SosKind::Sos2, members).map_err(invalid_model)
    }

    /// Fallible counterpart to [`Model::add_quad_constr`].
    pub fn try_add_quad_constr(
        &mut self,
        quad_terms: &[(Var, Var, f64)],
        lin: impl Into<LinExpr>,
        ub: f64,
    ) -> Result<(), crate::Error> {
        self.prob.try_add_quad_constr(quad_terms, lin.into(), ub).map_err(invalid_model)
    }

    /// Fallible counterpart to [`Model::add_soc_constr`].
    pub fn try_add_soc_constr(&mut self, terms: &[(Var, f64)], rhs: Var) -> Result<(), crate::Error> {
        self.prob.try_add_soc_constr(terms, rhs, 1.0).map_err(invalid_model)
    }

    /// Validate that all bounds, objective coefficients, matrix entries, and
    /// quadratic Hessian entries of this model are well-formed and finite.
    pub fn validate(&self) -> Result<(), crate::Error> {
        validate_problem(&self.prob)
    }
}

fn invalid_model(msg: impl Into<String>) -> crate::Error {
    crate::Error::InvalidModel(msg.into())
}

fn check_finite(v: f64, msg: &'static str) -> Result<(), crate::Error> {
    if v.is_finite() { Ok(()) } else { Err(invalid_model(msg)) }
}

fn check_var(prob: &Problem, v: Var) -> Result<(), crate::Error> {
    if v.0 < prob.num_vars() { Ok(()) } else { Err(invalid_model("variable does not belong to this model")) }
}

fn check_constr(prob: &Problem, c: Constr) -> Result<(), crate::Error> {
    if c.0 < prob.num_constrs() { Ok(()) } else { Err(invalid_model("constraint does not belong to this model")) }
}

fn check_bounds(b: impl IntoBounds) -> Result<(f64, f64), crate::Error> {
    let (l, u) = b.into_bounds();
    if l.is_nan() || u.is_nan() {
        return Err(invalid_model("bounds must not be NaN"));
    }
    if l == f64::INFINITY || u == f64::NEG_INFINITY {
        return Err(invalid_model("invalid infinite bound"));
    }
    if l > u {
        return Err(invalid_model(format!("lower bound {l} exceeds upper bound {u}")));
    }
    Ok((l, u))
}

fn check_expr(prob: &Problem, expr: LinExpr) -> Result<(Vec<(usize, f64)>, f64), crate::Error> {
    let (terms, constant) = expr.normalized();
    check_finite(constant, "constant must be finite")?;
    for &(j, a) in &terms {
        if j >= prob.num_vars() {
            return Err(invalid_model("variable does not belong to this model"));
        }
        check_finite(a, "coefficient must be finite")?;
    }
    Ok((terms, constant))
}

fn validate_problem(prob: &Problem) -> Result<(), crate::Error> {
    check_finite(prob.obj_offset, "objective offset must be finite")?;
    for (j, col) in prob.cols.iter().enumerate() {
        let _ = check_bounds((col.lb, col.ub)).map_err(|e| invalid_model(format!("variable {j}: {e}")))?;
        check_finite(col.obj, "objective coefficient must be finite")?;
        for &(i, a) in &col.coefs {
            if i >= prob.rows.len() {
                return Err(invalid_model(format!("variable {j}: row index {i} out of range")));
            }
            check_finite(a, "matrix coefficient must be finite")?;
        }
    }
    for (i, row) in prob.rows.iter().enumerate() {
        let _ = check_bounds((row.lb, row.ub)).map_err(|e| invalid_model(format!("constraint {i}: {e}")))?;
    }
    for &(u, v, q) in &prob.quad {
        if u >= prob.cols.len() || v >= prob.cols.len() {
            return Err(invalid_model(format!("quadratic entry ({u}, {v}) out of range")));
        }
        check_finite(q, "quadratic coefficient must be finite")?;
    }
    Ok(())
}
