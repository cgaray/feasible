//! Check the decimal input before the solver loses access to the original tokens.
use super::decimal::{literal, rational};
use crate::Error;
use num_rational::BigRational as Q;
use num_traits::{Signed, ToPrimitive};
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct Numbers {
    pub strict: bool,
    preserve: bool,
    tokens: HashMap<usize, Q>,
    rows: HashMap<usize, Q>,
}

fn precision() -> Error {
    Error::Unsupported("exact input would lose decimal precision".into())
}

impl Numbers {
    pub fn check(strict: bool, s: &str, v: f64) -> Result<(), Error> {
        if strict && literal(s)? != rational(v) {
            return Err(precision());
        }

        Ok(())
    }

    // LP numbers are indexed by token position, MPS right-hand sides by row.
    pub fn token(&mut self, index: usize, s: &str, v: f64) -> Result<(), Error> {
        if !self.tokens.is_empty() {
            self.tokens.remove(&index);
        }
        if self.strict || (self.preserve && v.fract() == 0. && (s.len() > 15 || s.contains(['e', 'E']))) {
            let value = literal(s)?;
            if value != rational(v) {
                self.tokens.insert(index, value);
            }
        }

        Ok(())
    }

    pub fn row(&mut self, index: usize, row: usize) {
        if let Some(value) = self.tokens.remove(&index) {
            self.rows.insert(row, value);
        }
    }

    pub fn sum(&self, terms: impl IntoIterator<Item = f64>) -> Result<crate::accum::Sum, Error> {
        let mut sum = crate::accum::Sum::default();
        if self.strict {
            let mut q = Q::default();
            for v in terms {
                if !v.is_finite() {
                    return Err(precision());
                }
                q += rational(v);
            }
            let v = q.to_f64().filter(|x| x.is_finite()).ok_or_else(precision)?;
            if rational(v) != q {
                return Err(precision());
            }
            sum.add(v);
        } else {
            for v in terms {
                sum.add(v);
            }
        }
        Ok(sum)
    }

    pub fn add(&self, a: f64, b: f64) -> Result<f64, Error> {
        let v = self.sum([a, b])?.value();
        if !v.is_finite() {
            return Err(precision());
        }
        Ok(v)
    }

    pub fn shift(&self, b: f64, c: &crate::accum::Sum) -> Result<f64, Error> {
        if self.strict {
            return self.add(b, -c.value());
        }
        let v = c.shift(b);
        if v.is_nan() {
            return Err(Error::InvalidModel("constraint bound overflow".into()));
        }
        Ok(v)
    }

    pub fn group(&self, e: &mut crate::LinExpr) -> Result<(), Error> {
        if self.strict {
            e.terms.sort_unstable_by_key(|t| t.0.0);
            for group in e.terms.chunk_by_mut(|a, b| a.0 == b.0) {
                if group.len() > 1 {
                    group[0].1 = self.sum(group.iter().map(|t| t.1))?.value();
                    for t in &mut group[1..] {
                        t.1 = 0.;
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn new(strict: bool, relaxed: bool) -> Self {
        Self { strict, preserve: !relaxed, ..Default::default() }
    }
    pub(super) fn finish(mut self, p: &mut crate::problem::Problem) -> Result<HashMap<usize, Q>, Error> {
        if !self.strict && self.rows.is_empty() {
            return Ok(HashMap::new());
        }
        if self.strict && !self.tokens.is_empty() {
            return Err(precision());
        }
        let mut integral = vec![self.preserve; p.rows.len()];
        for col in &p.cols {
            for &(i, a) in &col.coefs {
                integral[i] &= col.integer && a.fract() == 0.;
            }
        }
        let mut original = HashMap::new();
        for (i, row) in p.rows.iter_mut().enumerate() {
            if row.lb.is_finite() == row.ub.is_finite() {
                continue;
            }
            let lower = row.lb.is_finite();
            let bound = if lower { &mut row.lb } else { &mut row.ub };
            let source = self.rows.remove(&i);
            if !integral[i] {
                if self.strict && source.is_some() {
                    return Err(precision());
                }
                continue;
            }
            if (!self.strict || bound.fract() == 0.) && source.is_none() {
                continue;
            }
            // LP signs are separate tokens. MPS signs are part of the value.
            let value = source.map_or_else(|| rational(*bound), |v| if bound.is_sign_negative() { -v.abs() } else { v.abs() });
            let rounded = if lower { value.ceil() } else { value.floor() };
            *bound = rounded.to_f64().filter(|v| v.abs() <= (1u64 << 53) as f64).ok_or_else(precision)?;
            if self.strict {
                original.insert(i, value);
            }
        }
        if self.strict && !self.rows.is_empty() {
            return Err(precision());
        }
        Ok(original)
    }
}
