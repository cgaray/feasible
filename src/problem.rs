//! Internal mathematical optimization problem representation and model handles.
//!
//! [`Problem`] carries only the mathematical LP/QP/MIP/MIQP data (sense, objective
//! offset, columns, rows) with zero dependencies on I/O or solver pipelines.
//! [`Names`] carries optional human-readable metadata used by [`crate::Model`]
//! and [`crate::io`].

use std::collections::HashMap;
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

fn try_checked_bounds(b: impl IntoBounds) -> Result<(f64, f64), String> {
    let (l, u) = b.into_bounds();
    if l.is_nan() || u.is_nan() {
        return Err("bounds must not be NaN".into());
    }
    if l == f64::INFINITY || u == f64::NEG_INFINITY {
        return Err("invalid infinite bound".into());
    }
    if l > u {
        return Err(format!("lower bound {l} exceeds upper bound {u}"));
    }
    Ok((l, u))
}

/// Canonical conversion between user-space objectives (`Sense` + `obj_offset`)
/// and internal minimization-space objectives (`sign * (z - offset)` or `sign * z`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ObjTransform {
    pub sense: Sense,
    pub offset: f64,
}

impl ObjTransform {
    #[inline]
    pub fn sign(self) -> f64 {
        match self.sense {
            Sense::Minimize => 1.0,
            Sense::Maximize => -1.0,
        }
    }

    /// Map a user-space objective value to offset-free internal minimization space.
    #[inline]
    pub fn user_to_min(self, z_user: f64) -> f64 {
        self.sign() * (z_user - self.offset)
    }

    /// Map an offset-free internal minimization value back to user space.
    #[inline]
    pub fn min_to_user(self, z_min: f64) -> f64 {
        self.sign() * z_min + self.offset
    }

    /// Map a user-space objective value to offset-preserving minimization space (`sign * z`).
    #[inline]
    pub fn signed_user_to_min(self, z_user: f64) -> f64 {
        self.sign() * z_user
    }

    /// Map an offset-preserving minimization value back to user space (`sign * z_min`).
    #[inline]
    pub fn signed_min_to_user(self, z_min: f64) -> f64 {
        self.sign() * z_min
    }

    /// True when `obj_user` is strictly better than `cutoff_user` beyond `tol`.
    #[inline]
    pub fn beats_cutoff(self, obj_user: f64, cutoff_user: f64, tol: f64) -> bool {
        match self.sense {
            Sense::Minimize => obj_user < cutoff_user - tol,
            Sense::Maximize => obj_user > cutoff_user + tol,
        }
    }

    /// True when `a` is strictly better than `b` in user space.
    #[inline]
    pub fn better_user(self, a: f64, b: f64) -> bool {
        match self.sense {
            Sense::Minimize => a < b,
            Sense::Maximize => a > b,
        }
    }

    /// Clamp a user-space dual bound so it never crosses `inc_user`.
    #[inline]
    pub fn clamp_bound_to_incumbent(self, bound_user: f64, inc_user: f64) -> f64 {
        match self.sense {
            Sense::Minimize => bound_user.min(inc_user),
            Sense::Maximize => bound_user.max(inc_user),
        }
    }

    /// Worst-case initial user-space dual bound (`+inf` for Min, `-inf` for Max).
    #[inline]
    pub fn empty_pruned_user_bound(self) -> f64 {
        match self.sense {
            Sense::Minimize => f64::INFINITY,
            Sense::Maximize => f64::NEG_INFINITY,
        }
    }

    /// Relative gap in minimization space (matching [`crate::Progress::gap`]).
    #[inline]
    pub fn rel_gap_min(inc_min: f64, bound_min: f64) -> f64 {
        if !inc_min.is_finite() || !bound_min.is_finite() {
            return f64::INFINITY;
        }
        if inc_min <= bound_min { 0.0 } else { (inc_min - bound_min) / inc_min.abs().max(bound_min.abs()).max(1e-10) }
    }

    /// Pruning threshold in minimization space below which a node can still
    /// improve upon `best_inc_min` beyond `mip_gap`.
    #[inline]
    pub fn prune_cutoff_min(best_inc_min: f64, mip_gap: f64, floor: f64) -> f64 {
        if !best_inc_min.is_finite() {
            return f64::INFINITY;
        }
        let tol = (mip_gap * best_inc_min.abs().max(1e-10)).max(floor);
        best_inc_min - tol
    }
}

/// A linear expression `sum a_k x_k + constant`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LinExpr {
    pub(crate) terms: Vec<(Var, f64)>,
    pub(crate) constant: f64,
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

/// Optional human-readable names attached to a [`Problem`].
#[derive(Debug, Clone, Default)]
pub(crate) struct Names {
    pub name: Option<String>,
    pub obj_name: Option<String>,
    pub var_names: HashMap<usize, String>,
    pub constr_names: HashMap<usize, String>,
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
    pub quad: Vec<(usize, usize, f64)>,
}

impl Problem {
    pub fn new(sense: Sense) -> Problem {
        Problem { sense, ..Problem::default() }
    }

    #[inline]
    pub fn obj_transform(&self) -> ObjTransform {
        ObjTransform { sense: self.sense, offset: self.obj_offset }
    }

    pub fn try_add_var(&mut self, bounds: impl IntoBounds, obj: f64) -> Result<Var, String> {
        let (lb, ub) = try_checked_bounds(bounds)?;
        if !obj.is_finite() {
            return Err("objective coefficient must be finite".into());
        }
        self.cols.push(Column { lb, ub, obj, integer: false, coefs: Vec::new() });
        Ok(Var(self.cols.len() - 1))
    }

    pub fn add_var(&mut self, bounds: impl IntoBounds, obj: f64) -> Var {
        self.try_add_var(bounds, obj).unwrap_or_else(|msg| panic!("{msg}"))
    }

    pub fn try_add_int_var(&mut self, bounds: impl IntoBounds, obj: f64) -> Result<Var, String> {
        let v = self.try_add_var(bounds, obj)?;
        self.cols[v.0].integer = true;
        Ok(v)
    }

    pub fn add_int_var(&mut self, bounds: impl IntoBounds, obj: f64) -> Var {
        self.try_add_int_var(bounds, obj).unwrap_or_else(|msg| panic!("{msg}"))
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

    pub fn try_set_bounds(&mut self, v: Var, bounds: impl IntoBounds) -> Result<(), String> {
        if v.0 >= self.cols.len() {
            return Err("variable does not belong to this model".into());
        }
        let (lb, ub) = try_checked_bounds(bounds)?;
        let c = &mut self.cols[v.0];
        c.lb = lb;
        c.ub = ub;
        Ok(())
    }

    pub fn set_bounds(&mut self, v: Var, bounds: impl IntoBounds) {
        self.try_set_bounds(v, bounds).unwrap_or_else(|msg| panic!("{msg}"));
    }

    pub fn bounds(&self, v: Var) -> (f64, f64) {
        (self.cols[v.0].lb, self.cols[v.0].ub)
    }

    pub fn try_set_obj(&mut self, v: Var, coef: f64) -> Result<(), String> {
        if v.0 >= self.cols.len() {
            return Err("variable does not belong to this model".into());
        }
        if !coef.is_finite() {
            return Err("objective coefficient must be finite".into());
        }
        self.cols[v.0].obj = coef;
        Ok(())
    }

    pub fn set_obj(&mut self, v: Var, coef: f64) {
        self.try_set_obj(v, coef).unwrap_or_else(|msg| panic!("{msg}"));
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

    pub fn try_add_constr(&mut self, expr: impl Into<LinExpr>, bounds: impl IntoBounds) -> Result<Constr, String> {
        let (terms, constant) = expr.into().normalized();
        if !constant.is_finite() {
            return Err("constant must be finite".into());
        }
        let (lb, ub) = try_checked_bounds(bounds)?;
        let (lb, ub) = try_checked_bounds((lb - constant, ub - constant))?;
        for &(j, a) in &terms {
            if j >= self.cols.len() {
                return Err("variable does not belong to this model".into());
            }
            if !a.is_finite() {
                return Err("coefficient must be finite".into());
            }
        }
        let i = self.rows.len();
        self.rows.push(Row { lb, ub });
        for (j, a) in terms {
            self.cols[j].coefs.push((i, a));
        }
        Ok(Constr(i))
    }

    pub fn add_constr(&mut self, expr: impl Into<LinExpr>, bounds: impl IntoBounds) -> Constr {
        self.try_add_constr(expr, bounds).unwrap_or_else(|msg| panic!("{msg}"))
    }

    pub fn num_constrs(&self) -> usize {
        self.rows.len()
    }

    pub fn constrs(&self) -> impl ExactSizeIterator<Item = Constr> + use<> {
        (0..self.rows.len()).map(Constr)
    }

    pub fn try_set_constr_bounds(&mut self, c: Constr, bounds: impl IntoBounds) -> Result<(), String> {
        if c.0 >= self.rows.len() {
            return Err("constraint does not belong to this model".into());
        }
        let (lb, ub) = try_checked_bounds(bounds)?;
        self.rows[c.0] = Row { lb, ub };
        Ok(())
    }

    pub fn set_constr_bounds(&mut self, c: Constr, bounds: impl IntoBounds) {
        self.try_set_constr_bounds(c, bounds).unwrap_or_else(|msg| panic!("{msg}"));
    }

    pub fn constr_bounds(&self, c: Constr) -> (f64, f64) {
        (self.rows[c.0].lb, self.rows[c.0].ub)
    }

    pub fn try_set_coef(&mut self, c: Constr, v: Var, value: f64) -> Result<(), String> {
        if c.0 >= self.rows.len() {
            return Err("constraint does not belong to this model".into());
        }
        if v.0 >= self.cols.len() {
            return Err("variable does not belong to this model".into());
        }
        if !value.is_finite() {
            return Err("coefficient must be finite".into());
        }
        let coefs = &mut self.cols[v.0].coefs;
        match coefs.binary_search_by_key(&c.0, |&(i, _)| i) {
            Ok(p) if value == 0.0 => {
                coefs.remove(p);
            }
            Ok(p) => coefs[p].1 = value,
            Err(_) if value == 0.0 => {}
            Err(p) => coefs.insert(p, (c.0, value)),
        }
        Ok(())
    }

    pub fn set_coef(&mut self, c: Constr, v: Var, value: f64) {
        self.try_set_coef(c, v, value).unwrap_or_else(|msg| panic!("{msg}"));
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

    pub fn try_set_objective(&mut self, expr: impl Into<LinExpr>) -> Result<(), String> {
        let (terms, constant) = expr.into().normalized();
        if !constant.is_finite() {
            return Err("objective offset must be finite".into());
        }
        for &(j, a) in &terms {
            if j >= self.cols.len() {
                return Err("variable does not belong to this model".into());
            }
            if !a.is_finite() {
                return Err("objective coefficient must be finite".into());
            }
        }
        for c in &mut self.cols {
            c.obj = 0.0;
        }
        for (j, a) in terms {
            self.cols[j].obj = a;
        }
        self.quad.clear();
        self.obj_offset = constant;
        Ok(())
    }

    pub fn set_objective(&mut self, expr: impl Into<LinExpr>) {
        self.try_set_objective(expr).unwrap_or_else(|msg| panic!("{msg}"));
    }

    pub fn obj_offset(&self) -> f64 {
        self.obj_offset
    }

    pub fn try_set_obj_offset(&mut self, offset: f64) -> Result<(), String> {
        if !offset.is_finite() {
            return Err("objective offset must be finite".into());
        }
        self.obj_offset = offset;
        Ok(())
    }

    pub fn set_obj_offset(&mut self, offset: f64) {
        self.try_set_obj_offset(offset).unwrap_or_else(|msg| panic!("{msg}"));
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
        match self.quad.binary_search_by_key(&(i, j), |&(a, b, _)| (a, b)) {
            Ok(p) => {
                let sum = self.quad[p].2 + q;
                if !sum.is_finite() {
                    return Err("quadratic objective coefficient must be finite");
                }
                if sum == 0.0 {
                    self.quad.remove(p);
                } else {
                    self.quad[p].2 = sum;
                }
            }
            Err(p) => self.quad.insert(p, (i, j, q)),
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
    pub fn try_add_quad_term(&mut self, u: Var, v: Var, coef: f64) -> Result<(), &'static str> {
        let q = if u == v { 2.0 * coef } else { coef };
        self.try_add_hessian_entry(u, v, q)
    }

    pub fn add_quad_term(&mut self, u: Var, v: Var, coef: f64) {
        if let Err(msg) = self.try_add_quad_term(u, v, coef) {
            panic!("{msg}");
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.obj_offset.is_finite() {
            return Err("objective offset must be finite".into());
        }
        for (j, col) in self.cols.iter().enumerate() {
            let _ = try_checked_bounds((col.lb, col.ub)).map_err(|e| format!("variable {j}: {e}"))?;
            if !col.obj.is_finite() {
                return Err(format!("variable {j}: objective coefficient must be finite"));
            }
            for &(i, a) in &col.coefs {
                if i >= self.rows.len() {
                    return Err(format!("variable {j}: row index {i} out of range"));
                }
                if !a.is_finite() {
                    return Err(format!("variable {j}: matrix coefficient must be finite"));
                }
            }
        }
        for (i, row) in self.rows.iter().enumerate() {
            let _ = try_checked_bounds((row.lb, row.ub)).map_err(|e| format!("constraint {i}: {e}"))?;
        }
        for &(u, v, q) in &self.quad {
            if u >= self.cols.len() || v >= self.cols.len() {
                return Err(format!("quadratic entry ({u}, {v}) out of range"));
            }
            if !q.is_finite() {
                return Err(format!("quadratic entry ({u}, {v}) must be finite"));
            }
        }
        Ok(())
    }

    pub fn clear_quadratic(&mut self) {
        self.quad.clear();
    }

    pub fn has_quadratic(&self) -> bool {
        !self.quad.is_empty()
    }

    pub fn hessian_entries(&self) -> impl Iterator<Item = (Var, Var, f64)> + '_ {
        self.quad.iter().map(|&(i, j, q)| (Var(i), Var(j), q))
    }

    pub fn num_nonzeros(&self) -> usize {
        self.cols.iter().map(|c| c.coefs.len()).sum()
    }

    pub fn has_integers(&self) -> bool {
        self.cols.iter().any(|c| c.integer)
    }

    pub fn eval_objective(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.cols.len(), "solution length mismatch");
        let mut z = self.obj_offset + self.cols.iter().zip(x).map(|(c, &v)| c.obj * v).sum::<f64>();
        for &(i, j, q) in &self.quad {
            z += if i == j { 0.5 * q * x[i] * x[i] } else { q * x[i] * x[j] };
        }
        z
    }

    /// Objective gradient `c + Q x` at `x`.
    pub fn eval_gradient(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.cols.len(), "solution length mismatch");
        let mut g: Vec<f64> = self.cols.iter().map(|c| c.obj).collect();
        for &(i, j, q) in &self.quad {
            g[i] += q * x[j];
            if i != j {
                g[j] += q * x[i];
            }
        }
        g
    }

    pub fn eval_activities(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.cols.len(), "solution length mismatch");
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

    /// Evaluate unscaled primal, integrality, and dual KKT residuals at `(x, duals)`.
    pub fn violations(&self, x: &[f64], duals: Option<&[f64]>, relax_integrality: bool) -> crate::Violations {
        let act = self.eval_activities(x);
        let viol = |v: f64, l: f64, u: f64| (l - v).max(v - u).max(0.0);
        let (mut bv, mut bvr, mut rv, mut rvr) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut iv = 0.0f64;
        let check_int = self.has_integers() && !relax_integrality;
        for (j, col) in self.cols.iter().enumerate() {
            let xv = x[j];
            let e = viol(xv, col.lb, col.ub);
            bv = bv.max(e);
            bvr = bvr.max(e / (1.0 + xv.abs()));
            if check_int && col.integer {
                iv = iv.max((xv - xv.round()).abs());
            }
        }
        for (i, row) in self.rows.iter().enumerate() {
            let a = act[i];
            let e = viol(a, row.lb, row.ub);
            rv = rv.max(e);
            rvr = rvr.max(e / (1.0 + a.abs()));
        }
        let dual = duals.map(|duals| {
            let sgn = self.obj_transform().sign();
            let grad = self.eval_gradient(x);
            let kkt_viol = |val: f64, l: f64, u: f64, ds: f64| -> f64 {
                let dl = ds.max(0.0);
                let du = (-ds).max(0.0);
                let vl = if l.is_finite() { (val - l).max(0.0) * dl } else { dl };
                let vu = if u.is_finite() { (u - val).max(0.0) * du } else { du };
                vl.max(vu)
            };
            let mut dv = 0.0f64;
            for (i, row) in self.rows.iter().enumerate() {
                dv = dv.max(kkt_viol(act[i], row.lb, row.ub, sgn * duals[i]));
            }
            for (j, col) in self.cols.iter().enumerate() {
                let mut d = grad[j];
                for &(i, a) in &col.coefs {
                    d -= a * duals[i];
                }
                dv = dv.max(kkt_viol(x[j], col.lb, col.ub, sgn * d));
            }
            dv
        });
        crate::Violations { bound: bv, bound_rel: bvr, constr: rv, constr_rel: rvr, integrality: check_int.then_some(iv), dual }
    }
}

/// Overflow-, NaN-, and ULP-hardened domain arithmetic and linear row propagation
/// shared across presolve, MIP, and MIQP subsystems.
pub(crate) mod domain {
    use super::Problem;

    /// Divide `num / den`, returning `None` if `den == 0.0` or the quotient is non-finite.
    #[inline]
    pub fn safe_div_bound(num: f64, den: f64) -> Option<f64> {
        if den == 0.0 {
            return None;
        }
        let q = num / den;
        q.is_finite().then_some(q)
    }

    /// True when `v` is an exact integer within `1e-12` across the variable's `[lb, ub]` domain.
    #[inline]
    pub fn is_exact_int_on_domain(v: f64, lb: f64, ub: f64) -> bool {
        if !v.is_finite() || v.abs() >= 4_503_599_627_370_496.0 {
            return false;
        }
        let dom = lb.abs().max(ub.abs());
        if !dom.is_finite() { v.fract() == 0.0 } else { (v - v.round()).abs() * dom.max(1.0) <= 1e-12 }
    }

    /// Tighten `[lb, ub]` by constraint activity propagation and integer rounding.
    /// Collapses tiny ULP inversions (`0 < lb - ub <= 1e-7`) on continuous columns
    /// and returns `false` if infeasibility is detected.
    pub fn propagate_linear_rows(
        prob: &Problem,
        rows: &[Vec<(usize, f64)>],
        lb: &mut [f64],
        ub: &mut [f64],
        max_passes: usize,
    ) -> bool {
        const BOUND_TOL: f64 = 1e-7;
        let n = prob.num_vars();
        for j in 0..n {
            if prob.cols[j].integer {
                if lb[j].is_finite() {
                    lb[j] = (lb[j] - 1e-9).ceil();
                }
                if ub[j].is_finite() {
                    ub[j] = (ub[j] + 1e-9).floor();
                }
            }
            if lb[j] > ub[j] + BOUND_TOL {
                return false;
            }
            if lb[j] > ub[j] {
                if prob.cols[j].integer {
                    return false;
                }
                let mid = (0.5 * (lb[j] + ub[j])).clamp(prob.cols[j].lb, prob.cols[j].ub);
                lb[j] = mid;
                ub[j] = mid;
            }
        }

        for _ in 0..max_passes {
            let mut changed = false;
            for (i, entries) in rows.iter().enumerate() {
                let r = &prob.rows[i];
                if !r.lb.is_finite() && !r.ub.is_finite() {
                    continue;
                }
                let (mut min_act, mut max_act) = (0.0, 0.0);
                let (mut min_inf, mut max_inf) = (0usize, 0usize);
                let (mut min_inf_j, mut max_inf_j) = (0usize, 0usize);
                for &(j, a) in entries {
                    let (lo, hi) = if a > 0.0 { (lb[j], ub[j]) } else { (ub[j], lb[j]) };
                    if lo.is_finite() {
                        min_act += a * lo;
                    } else {
                        min_inf += 1;
                        min_inf_j = j;
                    }
                    if hi.is_finite() {
                        max_act += a * hi;
                    } else {
                        max_inf += 1;
                        max_inf_j = j;
                    }
                }
                if min_inf == 0 && r.ub.is_finite() && min_act > r.ub + 1e-7 * (1.0 + r.ub.abs()) {
                    return false;
                }
                if max_inf == 0 && r.lb.is_finite() && max_act < r.lb - 1e-7 * (1.0 + r.lb.abs()) {
                    return false;
                }

                if r.ub.is_finite() && min_inf <= 1 {
                    for &(j, a) in entries {
                        let rest_min = if min_inf == 0 {
                            min_act - a * if a > 0.0 { lb[j] } else { ub[j] }
                        } else if min_inf_j == j {
                            min_act
                        } else {
                            continue;
                        };
                        let Some(bound) = safe_div_bound(r.ub - rest_min, a) else { continue };
                        if a > 0.0 {
                            let new_u = if prob.cols[j].integer { (bound + 1e-9).floor() } else { bound };
                            if new_u < ub[j] - 1e-9 * (1.0 + ub[j].abs()) {
                                ub[j] = new_u;
                                changed = true;
                                if lb[j] > ub[j] + BOUND_TOL {
                                    return false;
                                }
                            }
                        } else {
                            let new_l = if prob.cols[j].integer { (bound - 1e-9).ceil() } else { bound };
                            if new_l > lb[j] + 1e-9 * (1.0 + lb[j].abs()) {
                                lb[j] = new_l;
                                changed = true;
                                if lb[j] > ub[j] + BOUND_TOL {
                                    return false;
                                }
                            }
                        }
                    }
                }
                if r.lb.is_finite() && max_inf <= 1 {
                    for &(j, a) in entries {
                        let rest_max = if max_inf == 0 {
                            max_act - a * if a > 0.0 { ub[j] } else { lb[j] }
                        } else if max_inf_j == j {
                            max_act
                        } else {
                            continue;
                        };
                        let Some(bound) = safe_div_bound(r.lb - rest_max, a) else { continue };
                        if a > 0.0 {
                            let new_l = if prob.cols[j].integer { (bound - 1e-9).ceil() } else { bound };
                            if new_l > lb[j] + 1e-9 * (1.0 + lb[j].abs()) {
                                lb[j] = new_l;
                                changed = true;
                                if lb[j] > ub[j] + BOUND_TOL {
                                    return false;
                                }
                            }
                        } else {
                            let new_u = if prob.cols[j].integer { (bound + 1e-9).floor() } else { bound };
                            if new_u < ub[j] - 1e-9 * (1.0 + ub[j].abs()) {
                                ub[j] = new_u;
                                changed = true;
                                if lb[j] > ub[j] + BOUND_TOL {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for j in 0..n {
            if lb[j] > ub[j] {
                if prob.cols[j].integer || lb[j] - ub[j] > BOUND_TOL {
                    return false;
                }
                let mid = (0.5 * (lb[j] + ub[j])).clamp(prob.cols[j].lb, prob.cols[j].ub);
                lb[j] = mid;
                ub[j] = mid;
            }
        }
        true
    }
}
