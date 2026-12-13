//! Internal mathematical optimization problem representation and model handles.
//!
//! [`Problem`] carries only the mathematical LP/QP/MIP/MIQP data (sense, objective
//! offset, columns, rows) with zero dependencies on I/O or solver pipelines.
//! [`Names`] carries optional human-readable metadata used by [`crate::Model`]
//! and [`crate::io`].

use crate::accum::Sum;
use std::collections::{BTreeMap, HashMap};
use std::ops::{Add, AddAssign, Mul, Neg, RangeFrom, RangeFull, RangeInclusive, RangeToInclusive, Sub, SubAssign};

/// Handle to a variable (column) of a [`Model`](crate::Model).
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

/// Handle to a constraint (row) of a [`Model`](crate::Model).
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
    /// Minimize the objective function.
    #[default]
    Minimize,
    /// Maximize the objective function.
    Maximize,
}

/// Anything that describes an interval `[lb, ub]`, where infinite values mean
/// "unbounded": `..`, `a..`, `..=b`, `a..=b`, a single value (fixed) or a
/// `(lb, ub)` pair.
pub trait IntoBounds {
    /// Convert into an explicit `(lower, upper)` bound pair.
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

pub(crate) fn invalid_model(msg: impl Into<String>) -> crate::Error {
    crate::Error::InvalidModel(msg.into())
}

pub(crate) fn check_finite(v: f64, msg: &'static str) -> Result<(), crate::Error> {
    if v.is_finite() { Ok(()) } else { Err(invalid_model(msg)) }
}

/// Validate a variable or constraint interval using the model's bound rules.
/// Infinite endpoints must point outwards. Equal finite endpoints are allowed.
pub fn validate_bounds(b: impl IntoBounds) -> Result<(f64, f64), crate::Error> {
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

pub(crate) fn check_expr(prob: &Problem, expr: LinExpr) -> Result<(Vec<(usize, f64)>, crate::accum::Sum), crate::Error> {
    let (terms, constant) = expr.normalized();
    check_finite(constant.value(), "constant must be finite")?;
    for &(j, a) in &terms {
        if j >= prob.num_vars() {
            return Err(invalid_model("variable does not belong to this model"));
        }
        check_finite(a, "coefficient must be finite")?;
    }
    Ok((terms, constant))
}

fn checked_bounds(b: impl IntoBounds) -> (f64, f64) {
    validate_bounds(b).unwrap_or_else(|e| panic!("{e}"))
}

/// A linear expression `sum a_k x_k + constant`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LinExpr {
    pub(crate) terms: Vec<(Var, f64)>,
    pub(crate) constant: Sum,
}

impl LinExpr {
    /// Create an empty linear expression (`0.0`).
    pub fn new() -> LinExpr {
        LinExpr::default()
    }

    /// Add `coef * var` to the expression.
    pub fn add_term(&mut self, var: Var, coef: f64) -> &mut Self {
        self.terms.push((var, coef));
        self
    }

    /// Linear `(variable, coefficient)` terms in insertion order.
    pub fn terms(&self) -> &[(Var, f64)] {
        &self.terms
    }

    /// Constant offset of the linear expression.
    pub fn constant(&self) -> f64 {
        self.constant.value()
    }

    /// Merge duplicate variables, rounding only after the whole group.
    pub(crate) fn normalized(mut self) -> (Vec<(usize, f64)>, Sum) {
        self.terms.sort_unstable_by_key(|&(v, _)| v);
        let mut out = Vec::with_capacity(self.terms.len());
        for group in self.terms.chunk_by(|a, b| a.0 == b.0) {
            let (v, first) = group[0];
            let mut sum = Sum::from(first);
            for &(_, a) in &group[1..] {
                sum.add(a);
            }
            let a = sum.value();
            if a != 0.0 {
                out.push((v.0, a));
            }
        }
        (out, self.constant)
    }
}

impl From<Var> for LinExpr {
    fn from(v: Var) -> LinExpr {
        LinExpr { terms: vec![(v, 1.0)], constant: Sum::default() }
    }
}

impl From<f64> for LinExpr {
    fn from(c: f64) -> LinExpr {
        LinExpr { terms: Vec::new(), constant: c.into() }
    }
}

impl<E: Into<LinExpr>> AddAssign<E> for LinExpr {
    fn add_assign(&mut self, rhs: E) {
        let rhs = rhs.into();
        self.terms.extend(rhs.terms);
        self.constant.merge(rhs.constant);
    }
}

impl<E: Into<LinExpr>> SubAssign<E> for LinExpr {
    fn sub_assign(&mut self, rhs: E) {
        let rhs = rhs.into();
        self.terms.extend(rhs.terms.into_iter().map(|(v, a)| (v, -a)));
        let mut c = rhs.constant;
        c.scale(-1.);
        self.constant.merge(c);
    }
}

impl Neg for LinExpr {
    type Output = LinExpr;
    fn neg(mut self) -> LinExpr {
        for t in &mut self.terms {
            t.1 = -t.1;
        }
        self.constant.scale(-1.);
        self
    }
}

impl Neg for Var {
    type Output = LinExpr;
    fn neg(self) -> LinExpr {
        LinExpr { terms: vec![(self, -1.0)], constant: Sum::default() }
    }
}

impl Mul<f64> for LinExpr {
    type Output = LinExpr;
    fn mul(mut self, k: f64) -> LinExpr {
        for t in &mut self.terms {
            t.1 *= k;
        }
        self.constant.scale(k);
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
        LinExpr { terms: vec![(self, k)], constant: Sum::default() }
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

/// Special Ordered Set kind ([`SosKind::Sos1`] or [`SosKind::Sos2`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SosKind {
    /// At most one variable in the set may take a non-zero value.
    Sos1,
    /// At most two variables in the set may take non-zero values, and any two
    /// non-zero variables must be adjacent in weight order.
    Sos2,
}

/// Indicator constraint: `bin == active_val  ==>  lb <= sum a_j x_j <= ub`.
#[derive(Debug, Clone)]
pub(crate) struct Indicator {
    pub bin: usize,
    pub active_val: bool,
    pub terms: Vec<(usize, f64)>,
    pub lb: f64,
    pub ub: f64,
}

/// Special Ordered Set (`members` sorted by strictly increasing weight).
#[derive(Debug, Clone)]
pub(crate) struct Sos {
    pub kind: SosKind,
    pub members: Vec<(usize, f64)>,
}

/// Convex quadratic or second-order cone constraint:
/// - `soc_rhs == None`: `0.5 * x^T Q x + lin^T x <= ub` (`Q` symmetric PSD, upper-triangular `(i, j, q_ij)`).
/// - `soc_rhs == Some((t, beta))`: `sqrt(sum_k (alpha_k x_{j_k})^2) <= beta * x_t` (`x_t >= 0`),
///   with `(j_k, j_k, 2 * alpha_k^2)` stored in `q` (or `lin` unused, `ub == 0.0`).
#[derive(Debug, Clone)]
pub(crate) struct QuadConstr {
    pub q: Vec<(usize, usize, f64)>,
    pub lin: Vec<(usize, f64)>,
    pub ub: f64,
    pub soc_rhs: Option<(usize, f64)>,
}

impl QuadConstr {
    /// Evaluate lhs value (constrained to be `<= self.ub`).
    pub(crate) fn eval(&self, x: &[f64]) -> f64 {
        let mut s = Sum::default();
        for &(i, j, q) in &self.q {
            s.quadratic(i, j, q, x);
        }
        if let Some((t, beta)) = self.soc_rhs {
            s.value().sqrt() - beta * x[t]
        } else {
            for &(j, a) in &self.lin {
                s.product(a, x[j]);
            }
            s.value()
        }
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

impl Row {
    /// Signed change needed to reach the nearest feasible side. Subtract
    /// before rounding, even when the rounded activity equals a bound.
    pub(crate) fn correction(&self, sum: &Sum) -> f64 {
        let a = sum.value();
        if !a.is_finite() {
            f64::INFINITY
        } else if self.lb == self.ub {
            sum.difference(self.lb)
        } else if a <= self.lb {
            sum.difference(self.lb).max(0.)
        } else if a >= self.ub {
            sum.difference(self.ub).min(0.)
        } else {
            0.
        }
    }
}

/// Optional human-readable names attached to a [`Problem`].
#[derive(Debug, Clone, Default)]
pub(crate) struct Names {
    pub name: Option<String>,
    pub obj_name: Option<String>,
    pub var_names: HashMap<usize, String>,
    pub constr_names: HashMap<usize, String>,
}

/// The usual entry fits in three machine words on 64-bit targets. Keep
/// the full sum when rounding would discard information, and the full
/// indices when the smaller column cannot fit beside the enum tag.
#[derive(Debug, Clone)]
pub(crate) enum HessianEntry {
    Inline(u32, usize, f64),
    Full(Box<(usize, usize, Sum)>),
}

impl HessianEntry {
    fn new(i: usize, j: usize, sum: Sum) -> Self {
        if let (Ok(row), Sum::Pair(value, 0.)) = (u32::try_from(i), &sum) {
            return Self::Inline(row, j, *value);
        }
        Self::Full(Box::new((i, j, sum)))
    }

    fn key(&self) -> (usize, usize) {
        match self {
            Self::Inline(i, j, _) => (*i as usize, *j),
            Self::Full(entry) => (entry.0, entry.1),
        }
    }

    fn total(&self) -> Sum {
        match self {
            Self::Inline(_, _, value) => Sum::from(*value),
            Self::Full(entry) => entry.2.clone(),
        }
    }
}

/// Internal mathematical LP/QP/MIP data (no names, no solver/I/O methods).
#[derive(Debug, Clone, Default)]
pub(crate) struct Problem {
    pub sense: Sense,
    pub obj_offset: f64,
    pub cols: Vec<Column>,
    pub rows: Vec<Row>,
    /// Sparse upper-triangular symmetric Hessian `Q` of the quadratic
    /// objective `0.5 * x^T Q x`: sorted `(i, j, q_ij)` with `i <= j` and
    /// `q_ij != 0.0`.
    /// Each entry keeps its sum across updates. Round only for readers.
    pub quad: Vec<HessianEntry>,
    pub indicators: Vec<Indicator>,
    pub sos: Vec<Sos>,
    pub qconstrs: Vec<QuadConstr>,
}

impl Problem {
    pub fn new(sense: Sense) -> Problem {
        Problem { sense, ..Problem::default() }
    }

    pub fn add_var(&mut self, bounds: impl IntoBounds, obj: f64) -> Var {
        let (lb, ub) = checked_bounds(bounds);
        assert!(obj.is_finite(), "objective coefficient must be finite");
        self.cols.push(Column { lb, ub, obj, integer: false, coefs: Vec::new() });
        Var(self.cols.len() - 1)
    }

    pub fn add_int_var(&mut self, bounds: impl IntoBounds, obj: f64) -> Var {
        let v = self.add_var(bounds, obj);
        self.cols[v.0].integer = true;
        v
    }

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

    pub fn column(&self, v: Var) -> impl Iterator<Item = (Constr, f64)> + '_ {
        self.cols[v.0].coefs.iter().map(|&(i, a)| (Constr(i), a))
    }

    pub fn add_constr(&mut self, expr: impl Into<LinExpr>, bounds: impl IntoBounds) -> Constr {
        self.try_add_constr(expr.into(), bounds).unwrap_or_else(|e| panic!("{e}"))
    }

    pub(crate) fn try_add_constr(&mut self, expr: LinExpr, bounds: impl IntoBounds) -> Result<Constr, crate::Error> {
        let (terms, constant) = check_expr(self, expr)?;
        let (l, u) = validate_bounds(bounds)?;
        let (lb, ub) = validate_bounds((constant.shift(l), constant.shift(u)))?;
        let i = self.rows.len();
        self.rows.push(Row { lb, ub });
        for (j, a) in terms {
            self.cols[j].coefs.push((i, a));
        }
        Ok(Constr(i))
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

    pub fn set_coef(&mut self, c: Constr, v: Var, value: f64) {
        assert!(value.is_finite(), "coefficient must be finite");
        assert!(c.0 < self.rows.len(), "constraint does not belong to this model");
        assert!(v.0 < self.cols.len(), "variable does not belong to this model");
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

    pub fn sense(&self) -> Sense {
        self.sense
    }

    pub fn set_sense(&mut self, sense: Sense) {
        self.sense = sense;
    }

    pub fn set_objective(&mut self, expr: impl Into<LinExpr>) {
        self.try_set_objective(expr.into()).unwrap_or_else(|e| panic!("{e}"))
    }

    pub(crate) fn try_set_objective(&mut self, expr: LinExpr) -> Result<(), crate::Error> {
        let (terms, constant) = check_expr(self, expr)?;
        for c in &mut self.cols {
            c.obj = 0.0;
        }
        for (j, a) in terms {
            self.cols[j].obj = a;
        }
        self.clear_quadratic();
        self.obj_offset = constant.value();
        Ok(())
    }

    pub fn obj_offset(&self) -> f64 {
        self.obj_offset
    }

    pub fn set_obj_offset(&mut self, offset: f64) {
        assert!(offset.is_finite(), "objective offset must be finite");
        self.obj_offset = offset;
    }

    /// Fallible internal helper for parsers: adds `q` to `Q[u, v] = Q[v, u]`.
    pub(crate) fn try_add_hessian_entry(&mut self, u: Var, v: Var, q: f64) -> Result<(), &'static str> {
        if u.0 >= self.cols.len() || v.0 >= self.cols.len() {
            return Err("variable does not belong to this model");
        }
        if !q.is_finite() {
            return Err("quadratic objective coefficient must be finite");
        }
        if q == 0.0 {
            return Ok(());
        }
        let (i, j) = if u.0 <= v.0 { (u.0, v.0) } else { (v.0, u.0) };
        match self.quad.binary_search_by_key(&(i, j), HessianEntry::key) {
            Ok(p) => {
                let mut total = self.quad[p].total();
                total.add(q);
                let sum = total.value();
                if !sum.is_finite() {
                    return Err("quadratic objective coefficient must be finite");
                }
                if sum == 0.0 {
                    self.quad.remove(p);
                } else {
                    self.quad[p] = HessianEntry::new(i, j, total);
                }
            }
            Err(p) => self.quad.insert(p, HessianEntry::new(i, j, q.into())),
        }
        Ok(())
    }

    /// Add `q` to the symmetric Hessian entry `Q[u, v] = Q[v, u]` of the
    /// quadratic objective `0.5 * x^T Q x`.
    pub fn add_hessian_entry(&mut self, u: Var, v: Var, q: f64) {
        if let Err(msg) = self.try_add_hessian_entry(u, v, q) {
            panic!("{msg}");
        }
    }

    /// Add `coef * u * v` to the objective (for `u == v`, adds `2 * coef` to
    /// the diagonal Hessian entry `Q[u, u]`; for `u != v`, adds `coef` to
    /// `Q[u, v] = Q[v, u]`).
    pub fn add_quad_term(&mut self, u: Var, v: Var, coef: f64) {
        let q = if u == v { 2.0 * coef } else { coef };
        self.add_hessian_entry(u, v, q);
    }

    pub fn clear_quadratic(&mut self) {
        self.quad.clear();
    }

    pub fn has_quadratic(&self) -> bool {
        !self.quad.is_empty()
    }

    pub fn hessian_entries(&self) -> impl ExactSizeIterator<Item = (usize, usize, f64)> + '_ {
        self.quad.iter().map(|entry| match entry {
            HessianEntry::Inline(i, j, v) => (*i as usize, *j, *v),
            HessianEntry::Full(e) => (e.0, e.1, e.2.value()),
        })
    }

    pub fn num_nonzeros(&self) -> usize {
        self.cols.iter().map(|c| c.coefs.len()).sum()
    }

    pub fn has_integers(&self) -> bool {
        self.cols.iter().any(|c| c.integer)
    }

    pub(crate) fn has_extensions(&self) -> bool {
        !self.indicators.is_empty() || !self.sos.is_empty() || !self.qconstrs.is_empty()
    }

    pub(crate) fn try_add_indicator(
        &mut self,
        bin: Var,
        active_val: bool,
        expr: LinExpr,
        bounds: (f64, f64),
    ) -> Result<(), &'static str> {
        if bin.0 >= self.cols.len() {
            return Err("indicator binary variable does not belong to this model");
        }
        let bc = &self.cols[bin.0];
        if !bc.integer || bc.lb < 0.0 || bc.ub > 1.0 {
            return Err("indicator control variable must be binary (integer in [0, 1])");
        }
        let (terms, constant) = expr.normalized();
        if !constant.value().is_finite() {
            return Err("indicator constant must be finite");
        }
        for &(j, a) in &terms {
            if j >= self.cols.len() {
                return Err("variable in indicator constraint does not belong to this model");
            }
            if !a.is_finite() {
                return Err("indicator coefficient must be finite");
            }
        }
        let (lb, ub) = (constant.shift(bounds.0), constant.shift(bounds.1));
        if lb.is_nan() || ub.is_nan() || lb == f64::INFINITY || ub == f64::NEG_INFINITY || lb > ub {
            return Err("inconsistent indicator constraint bounds");
        }
        self.indicators.push(Indicator { bin: bin.0, active_val, terms, lb, ub });
        Ok(())
    }

    pub(crate) fn try_add_sos(&mut self, kind: SosKind, members: &[(Var, f64)]) -> Result<(), &'static str> {
        if members.is_empty() {
            return Err("SOS set must not be empty");
        }
        let mut sorted: Vec<(usize, f64)> = Vec::with_capacity(members.len());
        for &(v, w) in members {
            if v.0 >= self.cols.len() {
                return Err("SOS member variable does not belong to this model");
            }
            if !w.is_finite() {
                return Err("SOS weight must be finite");
            }
            sorted.push((v.0, w));
        }
        let mut vars: Vec<usize> = sorted.iter().map(|&(j, _)| j).collect();
        vars.sort_unstable();
        if vars.windows(2).any(|w| w[0] == w[1]) {
            return Err("duplicate variable in SOS set");
        }
        sorted.sort_by(|a, b| a.1.total_cmp(&b.1));
        for w in sorted.windows(2) {
            if (w[1].1 - w[0].1).abs() <= 0.0 {
                return Err("SOS weights must be distinct");
            }
        }
        self.sos.push(Sos { kind, members: sorted });
        Ok(())
    }

    pub(crate) fn try_add_quad_constr(
        &mut self,
        quad_terms: &[(Var, Var, f64)],
        lin: LinExpr,
        ub: f64,
    ) -> Result<(), &'static str> {
        if !ub.is_finite() {
            return Err("quadratic constraint right-hand side must be finite");
        }
        let (lin_terms, constant) = lin.normalized();
        if !constant.value().is_finite() {
            return Err("quadratic constraint constant must be finite");
        }
        for &(j, a) in &lin_terms {
            if j >= self.cols.len() {
                return Err("variable in quadratic constraint does not belong to this model");
            }
            if !a.is_finite() {
                return Err("quadratic constraint linear coefficient must be finite");
            }
        }
        let rhs = constant.shift(ub);
        if !rhs.is_finite() {
            return Err("quadratic constraint right-hand side must be finite");
        }
        let mut grouped = BTreeMap::<(usize, usize), Sum>::new();
        for &(u, v, coef) in quad_terms {
            if u.0 >= self.cols.len() || v.0 >= self.cols.len() {
                return Err("variable in quadratic constraint does not belong to this model");
            }
            if !coef.is_finite() {
                return Err("quadratic constraint coefficient must be finite");
            }
            if coef == 0.0 {
                continue;
            }
            let (i, j) = if u.0 <= v.0 { (u.0, v.0) } else { (v.0, u.0) };
            grouped.entry((i, j)).or_default().add(coef);
        }
        let q = quadratic_entries(grouped)?;
        self.qconstrs.push(QuadConstr { q, lin: lin_terms, ub: rhs, soc_rhs: None });
        Ok(())
    }

    /// This problem as a file can say it. A second-order cone is written as the quadratic
    /// row `sum (a_k x_k)^2 - (b t)^2 <= 0`, which is the cone only for `t >= 0`; in the
    /// model that sign is part of the constraint, in the file it has to be a bound of
    /// `t`. A `t` that cannot be non-negative (its upper bound is below zero) would get
    /// bounds that cross, which no reader takes, so it gets the row `t >= 0` instead,
    /// after the model's own rows: the model is infeasible, and so is the file. `None`
    /// when nothing needs to change.
    pub(crate) fn with_cone_signs_as_bounds(&self) -> Option<Problem> {
        let mut heads: Vec<usize> =
            self.qconstrs.iter().filter_map(|qc| qc.soc_rhs).map(|(t, _)| t).filter(|&t| self.cols[t].lb < 0.0).collect();
        if heads.is_empty() {
            return None;
        }
        heads.sort_unstable();
        heads.dedup();
        let mut out = self.clone();
        for t in heads {
            if out.cols[t].ub >= 0.0 {
                out.cols[t].lb = 0.0;
            } else {
                out.cols[t].coefs.push((out.rows.len(), 1.0));
                out.rows.push(Row { lb: 0.0, ub: f64::INFINITY });
            }
        }
        Some(out)
    }

    pub(crate) fn try_add_soc_constr(&mut self, terms: &[(Var, f64)], rhs: Var, rhs_scale: f64) -> Result<(), &'static str> {
        if rhs.0 >= self.cols.len() {
            return Err("SOC right-hand variable does not belong to this model");
        }
        if !rhs_scale.is_finite() || rhs_scale <= 0.0 {
            return Err("SOC right-hand scale must be finite and positive");
        }
        let mut grouped = BTreeMap::<(usize, usize), Sum>::new();
        for &(v, alpha) in terms {
            if v.0 >= self.cols.len() {
                return Err("SOC variable does not belong to this model");
            }
            if !alpha.is_finite() {
                return Err("SOC coefficient must be finite");
            }
            if alpha == 0.0 {
                continue;
            }
            grouped.entry((v.0, v.0)).or_default().product(alpha, alpha);
        }
        let q = quadratic_entries(grouped)?;
        self.qconstrs.push(QuadConstr { q, lin: Vec::new(), ub: 0.0, soc_rhs: Some((rhs.0, rhs_scale)) });
        Ok(())
    }

    pub fn eval_objective(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.cols.len(), "solution length mismatch");
        let mut z = Sum::from(self.obj_offset);
        for (c, &v) in self.cols.iter().zip(x) {
            z.product(c.obj, v);
        }
        for (i, j, q) in self.hessian_entries() {
            z.quadratic(i, j, q, x);
        }
        z.value()
    }

    /// Objective gradient `c + Q x` at `x`.
    pub fn eval_gradient(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.cols.len(), "solution length mismatch");
        let mut g: Vec<Sum> = self.cols.iter().map(|c| c.obj.into()).collect();
        for (i, j, q) in self.hessian_entries() {
            g[i].product(q, x[j]);
            if i != j {
                g[j].product(q, x[i]);
            }
        }
        g.iter().map(Sum::value).collect()
    }

    pub fn eval_activities(&self, x: &[f64]) -> Vec<f64> {
        self.activity_sums(x).iter().map(Sum::value).collect()
    }

    pub(crate) fn activity_sums(&self, x: &[f64]) -> Vec<Sum> {
        assert_eq!(x.len(), self.cols.len(), "solution length mismatch");
        let mut r = vec![Sum::default(); self.rows.len()];
        for (col, &v) in self.cols.iter().zip(x) {
            if v != 0.0 {
                for &(i, a) in &col.coefs {
                    r[i].product(a, v);
                }
            }
        }
        r
    }
}

fn quadratic_entries(grouped: BTreeMap<(usize, usize), Sum>) -> Result<Vec<(usize, usize, f64)>, &'static str> {
    let mut q = Vec::with_capacity(grouped.len());
    for ((i, j), mut sum) in grouped {
        if i == j {
            sum.scale(2.0);
        }
        let v = sum.value();
        if !v.is_finite() {
            return Err("quadratic constraint coefficient overflow");
        }
        if v != 0.0 {
            q.push((i, j, v));
        }
    }
    Ok(q)
}

#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn hessian_indices_keep_their_full_width() {
    for i in [u32::MAX as usize, u32::MAX as usize + 1] {
        let entry = HessianEntry::new(i, i + 1, Sum::from(3.));
        assert_eq!(entry.key(), (i, i + 1));
        assert_eq!(entry.total().value(), 3.);
    }
}
