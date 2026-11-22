//! Model building: variables, constraints, linear expressions and bounds.

use std::collections::HashMap;
use std::ops::{Add, AddAssign, Mul, Neg, RangeFrom, RangeFull, RangeInclusive, RangeToInclusive, Sub, SubAssign};

/// Handle to a variable (column) of a [`Model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Var(pub(crate) usize);

impl Var {
    /// Handle of the variable with the given index.
    pub fn from_index(j: usize) -> Var {
        Var(j)
    }

    /// Zero-based index of the variable in its model.
    pub fn index(self) -> usize {
        self.0
    }
}

/// Handle to a constraint (row) of a [`Model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Constr(pub(crate) usize);

impl Constr {
    /// Handle of the constraint with the given index.
    pub fn from_index(i: usize) -> Constr {
        Constr(i)
    }

    /// Zero-based index of the constraint in its model.
    pub fn index(self) -> usize {
        self.0
    }
}

/// Optimization direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Sense {
    #[default]
    Minimize,
    Maximize,
}

/// Anything that describes an interval `[lb, ub]`, where infinite values mean
/// "unbounded": `..`, `a..`, `..=b`, `a..=b`, a single value (fixed) or a
/// `(lb, ub)` pair.
pub trait IntoBounds {
    fn into_bounds(self) -> (f64, f64);
}

impl IntoBounds for RangeFull {
    fn into_bounds(self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }
}

impl IntoBounds for RangeFrom<f64> {
    fn into_bounds(self) -> (f64, f64) {
        (self.start, f64::INFINITY)
    }
}

impl IntoBounds for RangeToInclusive<f64> {
    fn into_bounds(self) -> (f64, f64) {
        (f64::NEG_INFINITY, self.end)
    }
}

impl IntoBounds for RangeInclusive<f64> {
    fn into_bounds(self) -> (f64, f64) {
        (*self.start(), *self.end())
    }
}

impl IntoBounds for f64 {
    fn into_bounds(self) -> (f64, f64) {
        (self, self)
    }
}

impl IntoBounds for (f64, f64) {
    fn into_bounds(self) -> (f64, f64) {
        self
    }
}

fn checked_bounds(b: impl IntoBounds) -> (f64, f64) {
    let (l, u) = b.into_bounds();
    assert!(!l.is_nan() && !u.is_nan(), "bounds must not be NaN");
    assert!(l != f64::INFINITY && u != f64::NEG_INFINITY, "invalid infinite bound");
    assert!(l <= u, "lower bound {l} exceeds upper bound {u}");
    (l, u)
}

/// A linear expression `sum a_k x_k + constant`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LinExpr {
    pub(crate) terms: Vec<(Var, f64)>,
    pub(crate) constant: f64,
}

impl LinExpr {
    pub fn new() -> LinExpr {
        LinExpr::default()
    }

    /// Add `coef * var` to the expression.
    pub fn add_term(&mut self, var: Var, coef: f64) -> &mut Self {
        self.terms.push((var, coef));
        self
    }

    pub fn terms(&self) -> &[(Var, f64)] {
        &self.terms
    }

    pub fn constant(&self) -> f64 {
        self.constant
    }

    /// Merge duplicate variables and drop zero coefficients.
    pub(crate) fn normalized(mut self) -> (Vec<(usize, f64)>, f64) {
        self.terms.sort_unstable_by_key(|&(v, _)| v);
        let mut out: Vec<(usize, f64)> = Vec::with_capacity(self.terms.len());
        for (v, a) in self.terms {
            match out.last_mut() {
                Some(last) if last.0 == v.0 => last.1 += a,
                _ => out.push((v.0, a)),
            }
        }
        out.retain(|&(_, a)| a != 0.0);
        (out, self.constant)
    }
}

impl From<Var> for LinExpr {
    fn from(v: Var) -> LinExpr {
        LinExpr { terms: vec![(v, 1.0)], constant: 0.0 }
    }
}

impl From<f64> for LinExpr {
    fn from(c: f64) -> LinExpr {
        LinExpr { terms: Vec::new(), constant: c }
    }
}

impl<E: Into<LinExpr>> AddAssign<E> for LinExpr {
    fn add_assign(&mut self, rhs: E) {
        let rhs = rhs.into();
        self.terms.extend(rhs.terms);
        self.constant += rhs.constant;
    }
}

impl<E: Into<LinExpr>> SubAssign<E> for LinExpr {
    fn sub_assign(&mut self, rhs: E) {
        let rhs = rhs.into();
        self.terms.extend(rhs.terms.into_iter().map(|(v, a)| (v, -a)));
        self.constant -= rhs.constant;
    }
}

impl Neg for LinExpr {
    type Output = LinExpr;
    fn neg(mut self) -> LinExpr {
        for t in &mut self.terms {
            t.1 = -t.1;
        }
        self.constant = -self.constant;
        self
    }
}

impl Neg for Var {
    type Output = LinExpr;
    fn neg(self) -> LinExpr {
        LinExpr { terms: vec![(self, -1.0)], constant: 0.0 }
    }
}

impl Mul<f64> for LinExpr {
    type Output = LinExpr;
    fn mul(mut self, k: f64) -> LinExpr {
        for t in &mut self.terms {
            t.1 *= k;
        }
        self.constant *= k;
        self
    }
}

impl Mul<LinExpr> for f64 {
    type Output = LinExpr;
    fn mul(self, e: LinExpr) -> LinExpr {
        e * self
    }
}

impl Mul<f64> for Var {
    type Output = LinExpr;
    fn mul(self, k: f64) -> LinExpr {
        LinExpr { terms: vec![(self, k)], constant: 0.0 }
    }
}

impl Mul<Var> for f64 {
    type Output = LinExpr;
    fn mul(self, v: Var) -> LinExpr {
        v * self
    }
}

macro_rules! impl_add_sub {
    ($lhs:ty) => {
        impl<E: Into<LinExpr>> Add<E> for $lhs {
            type Output = LinExpr;
            fn add(self, rhs: E) -> LinExpr {
                let mut e: LinExpr = self.into();
                e += rhs;
                e
            }
        }
        impl<E: Into<LinExpr>> Sub<E> for $lhs {
            type Output = LinExpr;
            fn sub(self, rhs: E) -> LinExpr {
                let mut e: LinExpr = self.into();
                e -= rhs;
                e
            }
        }
    };
}
impl_add_sub!(LinExpr);
impl_add_sub!(Var);

impl Add<LinExpr> for f64 {
    type Output = LinExpr;
    fn add(self, e: LinExpr) -> LinExpr {
        e + self
    }
}

impl Add<Var> for f64 {
    type Output = LinExpr;
    fn add(self, v: Var) -> LinExpr {
        LinExpr::from(v) + self
    }
}

impl Sub<LinExpr> for f64 {
    type Output = LinExpr;
    fn sub(self, e: LinExpr) -> LinExpr {
        -e + self
    }
}

impl Sub<Var> for f64 {
    type Output = LinExpr;
    fn sub(self, v: Var) -> LinExpr {
        -v + self
    }
}

impl<E: Into<LinExpr>> std::iter::Sum<E> for LinExpr {
    fn sum<I: Iterator<Item = E>>(iter: I) -> LinExpr {
        let mut acc = LinExpr::new();
        for e in iter {
            acc += e;
        }
        acc
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Column {
    pub lb: f64,
    pub ub: f64,
    pub obj: f64,
    pub integer: bool,
    /// Sparse column `(row, value)`; rows are appended in increasing order.
    pub coefs: Vec<(usize, f64)>,
}

#[derive(Debug, Clone)]
pub(crate) struct Row {
    pub lb: f64,
    pub ub: f64,
}

/// A linear or mixed-integer optimization model.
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
    pub(crate) sense: Sense,
    pub(crate) obj_offset: f64,
    pub(crate) cols: Vec<Column>,
    pub(crate) rows: Vec<Row>,
    name: Option<String>,
    obj_name: Option<String>,
    var_names: HashMap<usize, String>,
    constr_names: HashMap<usize, String>,
}

impl Model {
    pub fn new(sense: Sense) -> Model {
        Model { sense, ..Model::default() }
    }

    // ----- variables ----------------------------------------------------------------

    /// Add a continuous variable with the given bounds and objective coefficient.
    pub fn add_var(&mut self, bounds: impl IntoBounds, obj: f64) -> Var {
        let (lb, ub) = checked_bounds(bounds);
        assert!(obj.is_finite(), "objective coefficient must be finite");
        self.cols.push(Column { lb, ub, obj, integer: false, coefs: Vec::new() });
        Var(self.cols.len() - 1)
    }

    /// Add an integer variable.
    pub fn add_int_var(&mut self, bounds: impl IntoBounds, obj: f64) -> Var {
        let v = self.add_var(bounds, obj);
        self.cols[v.0].integer = true;
        v
    }

    /// Add a binary (0/1) variable.
    pub fn add_bin_var(&mut self, obj: f64) -> Var {
        self.add_int_var(0.0..=1.0, obj)
    }

    pub fn num_vars(&self) -> usize {
        self.cols.len()
    }

    pub fn vars(&self) -> impl ExactSizeIterator<Item = Var> + use<> {
        (0..self.cols.len()).map(Var)
    }

    pub fn set_bounds(&mut self, v: Var, bounds: impl IntoBounds) {
        let (lb, ub) = checked_bounds(bounds);
        let c = &mut self.cols[v.0];
        c.lb = lb;
        c.ub = ub;
    }

    /// `(lower, upper)` bounds of a variable; infinite when absent.
    pub fn bounds(&self, v: Var) -> (f64, f64) {
        (self.cols[v.0].lb, self.cols[v.0].ub)
    }

    pub fn set_obj(&mut self, v: Var, coef: f64) {
        assert!(coef.is_finite(), "objective coefficient must be finite");
        self.cols[v.0].obj = coef;
    }

    pub fn obj(&self, v: Var) -> f64 {
        self.cols[v.0].obj
    }

    pub fn set_integer(&mut self, v: Var, integer: bool) {
        self.cols[v.0].integer = integer;
    }

    pub fn is_integer(&self, v: Var) -> bool {
        self.cols[v.0].integer
    }

    /// Non-zeros of a variable's column: `(constraint, coefficient)`.
    pub fn column(&self, v: Var) -> impl Iterator<Item = (Constr, f64)> + '_ {
        self.cols[v.0].coefs.iter().map(|&(i, a)| (Constr(i), a))
    }

    pub fn set_var_name(&mut self, v: Var, name: impl Into<String>) {
        self.var_names.insert(v.0, name.into());
    }

    pub fn var_name(&self, v: Var) -> Option<&str> {
        self.var_names.get(&v.0).map(String::as_str)
    }

    /// Find a variable by name (linear scan).
    pub fn var_by_name(&self, name: &str) -> Option<Var> {
        self.var_names.iter().find(|(_, n)| *n == name).map(|(&j, _)| Var(j))
    }

    // ----- constraints --------------------------------------------------------------

    /// Add the constraint `lb <= expr <= ub`. A constant in `expr` is moved
    /// into the bounds.
    pub fn add_constr(&mut self, expr: impl Into<LinExpr>, bounds: impl IntoBounds) -> Constr {
        let (terms, constant) = expr.into().normalized();
        assert!(constant.is_finite(), "constant must be finite");
        let (lb, ub) = checked_bounds(bounds);
        let (lb, ub) = checked_bounds((lb - constant, ub - constant));
        for &(j, a) in &terms {
            assert!(j < self.cols.len(), "variable does not belong to this model");
            assert!(a.is_finite(), "coefficient must be finite");
        }
        let i = self.rows.len();
        self.rows.push(Row { lb, ub });
        for (j, a) in terms {
            self.cols[j].coefs.push((i, a));
        }
        Constr(i)
    }

    pub fn num_constrs(&self) -> usize {
        self.rows.len()
    }

    pub fn constrs(&self) -> impl ExactSizeIterator<Item = Constr> + use<> {
        (0..self.rows.len()).map(Constr)
    }

    pub fn set_constr_bounds(&mut self, c: Constr, bounds: impl IntoBounds) {
        let (lb, ub) = checked_bounds(bounds);
        self.rows[c.0] = Row { lb, ub };
    }

    pub fn constr_bounds(&self, c: Constr) -> (f64, f64) {
        (self.rows[c.0].lb, self.rows[c.0].ub)
    }

    /// Set (or, with `0.0`, remove) a single constraint coefficient.
    pub fn set_coef(&mut self, c: Constr, v: Var, value: f64) {
        assert!(value.is_finite(), "coefficient must be finite");
        let coefs = &mut self.cols[v.0].coefs;
        match coefs.binary_search_by_key(&c.0, |&(i, _)| i) {
            Ok(p) if value == 0.0 => {
                coefs.remove(p);
            }
            Ok(p) => coefs[p].1 = value,
            Err(_) if value == 0.0 => {}
            Err(p) => coefs.insert(p, (c.0, value)),
        }
    }

    pub fn coef(&self, c: Constr, v: Var) -> f64 {
        let coefs = &self.cols[v.0].coefs;
        coefs.binary_search_by_key(&c.0, |&(i, _)| i).map(|p| coefs[p].1).unwrap_or(0.0)
    }

    pub fn set_constr_name(&mut self, c: Constr, name: impl Into<String>) {
        self.constr_names.insert(c.0, name.into());
    }

    pub fn constr_name(&self, c: Constr) -> Option<&str> {
        self.constr_names.get(&c.0).map(String::as_str)
    }

    /// Find a constraint by name (linear scan).
    pub fn constr_by_name(&self, name: &str) -> Option<Constr> {
        self.constr_names.iter().find(|(_, n)| *n == name).map(|(&i, _)| Constr(i))
    }

    // ----- objective and model attributes -------------------------------------------

    pub fn sense(&self) -> Sense {
        self.sense
    }

    pub fn set_sense(&mut self, sense: Sense) {
        self.sense = sense;
    }

    /// Replace the objective by `expr` (its constant becomes the offset).
    pub fn set_objective(&mut self, expr: impl Into<LinExpr>) {
        let (terms, constant) = expr.into().normalized();
        assert!(constant.is_finite(), "objective offset must be finite");
        for &(j, a) in &terms {
            assert!(j < self.cols.len(), "variable does not belong to this model");
            assert!(a.is_finite(), "objective coefficient must be finite");
        }
        for c in &mut self.cols {
            c.obj = 0.0;
        }
        for (j, a) in terms {
            self.cols[j].obj = a;
        }
        self.obj_offset = constant;
    }

    /// Constant term of the objective.
    pub fn obj_offset(&self) -> f64 {
        self.obj_offset
    }

    pub fn set_obj_offset(&mut self, offset: f64) {
        assert!(offset.is_finite(), "objective offset must be finite");
        self.obj_offset = offset;
    }

    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    pub fn set_name(&mut self, name: impl Into<String>) {
        self.name = Some(name.into());
    }

    pub fn obj_name(&self) -> Option<&str> {
        self.obj_name.as_deref()
    }

    pub fn set_obj_name(&mut self, name: impl Into<String>) {
        self.obj_name = Some(name.into());
    }

    pub fn num_nonzeros(&self) -> usize {
        self.cols.iter().map(|c| c.coefs.len()).sum()
    }

    pub fn has_integers(&self) -> bool {
        self.cols.iter().any(|c| c.integer)
    }

    // ----- evaluation ---------------------------------------------------------------

    /// Objective value at the point `x` (indexed by variable).
    pub fn eval_objective(&self, x: &[f64]) -> f64 {
        self.obj_offset + self.cols.iter().zip(x).map(|(c, &v)| c.obj * v).sum::<f64>()
    }

    /// Constraint activities at the point `x`.
    pub fn eval_activities(&self, x: &[f64]) -> Vec<f64> {
        let mut r = vec![0.0; self.rows.len()];
        for (col, &v) in self.cols.iter().zip(x) {
            if v != 0.0 {
                for &(i, a) in &col.coefs {
                    r[i] += a * v;
                }
            }
        }
        r
    }
}
