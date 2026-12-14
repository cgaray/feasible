//! Check the decimal input before the solver loses access to the original tokens.
use super::decimal::{literal, rational};
use crate::Error;
use num_rational::BigRational as Q;
use num_traits::{Signed, ToPrimitive, Zero};
use std::collections::HashMap;

// For a nonzero literal that underflows even the smallest subnormal,
// its sign suffices to determine both integer limits. Never expand an
// unbounded exponent into a power of ten just to compare against zero.
#[derive(Clone)]
pub(super) enum Source {
    Decimal(Q),
    Tiny { negative: bool },
}

impl Source {
    fn signed(self, negative: bool) -> Self {
        if !negative {
            return self;
        }
        match self {
            Self::Decimal(q) => Self::Decimal(-q),
            Self::Tiny { negative } => Self::Tiny { negative: !negative },
        }
    }

    fn decimal(self) -> Result<Q, Error> {
        match self {
            Self::Decimal(q) => Ok(q),
            Self::Tiny { .. } => Err(precision()),
        }
    }

    fn underflows(&self) -> bool {
        match self {
            Self::Tiny { .. } => true,
            Self::Decimal(q) => !q.is_zero() && q.to_f64() == Some(0.),
        }
    }

    fn limit(&self, lower: bool) -> Result<f64, Error> {
        match self {
            Self::Decimal(q) => integer_limit(q, lower),
            Self::Tiny { negative: true } => Ok(if lower { 0. } else { -1. }),
            Self::Tiny { negative: false } => Ok(if lower { 1. } else { 0. }),
        }
    }
}

#[derive(Default)]
pub(super) struct Numbers {
    pub strict: bool,
    preserve: bool,
    tokens: HashMap<usize, Source>,
    rows: HashMap<(usize, bool), Source>,
    columns: HashMap<(usize, bool), Source>,
    ranges: HashMap<usize, Q>,
}

fn precision() -> Error {
    Error::Unsupported("exact input would lose decimal precision".into())
}

fn nonzero(s: &str) -> bool {
    s.bytes().take_while(|c| !matches!(c, b'e' | b'E')).any(|c| matches!(c, b'1'..=b'9'))
}

impl Numbers {
    pub fn check(strict: bool, s: &str, v: f64) -> Result<(), Error> {
        if (v == 0. && nonzero(s)) || (strict && literal(s)? != rational(v)) {
            return Err(precision());
        }
        Ok(())
    }

    pub fn source(&self, s: &str, v: f64) -> Result<Option<Source>, Error> {
        if !self.strict && !self.preserve {
            Self::check(false, s, v)?;
            return Ok(None);
        }
        if !self.strict && s.len() <= 15 && !s.contains(['e', 'E']) {
            return Ok(None);
        }
        match literal(s) {
            Ok(q) => Ok((q != rational(v) || (!self.strict && v.abs() > (1u64 << 53) as f64)).then_some(Source::Decimal(q))),
            Err(_) if !self.strict && v == 0. => Ok(nonzero(s).then_some(Source::Tiny { negative: v.is_sign_negative() })),
            Err(e) => Err(e),
        }
    }

    // LP numbers are indexed by token position, MPS right-hand sides by row.
    pub fn token(&mut self, index: usize, s: &str, v: f64) -> Result<(), Error> {
        if let Some(q) = self.source(s, v)? {
            self.tokens.insert(index, q);
        } else if !self.tokens.is_empty() {
            self.tokens.remove(&index);
        }
        Ok(())
    }

    pub fn consumed(&mut self, index: usize) {
        if !self.strict && !self.tokens.is_empty() {
            self.tokens.remove(&index);
        }
    }

    pub fn lp_source(&mut self, index: usize, v: f64) -> Option<Source> {
        let source = if self.strict { self.tokens.remove(&index) } else { self.tokens.get(&index).cloned() };
        source.map(|q| q.signed(v.is_sign_negative()))
    }

    pub fn lp_row(&mut self, row: usize, lower: bool, index: usize, v: f64, constants: &[(usize, f64)]) -> Result<(), Error> {
        if !v.is_finite() || (!self.preserve && !self.strict) {
            return Ok(());
        }
        let source = self.lp_source(index, v);
        if constants.is_empty() {
            if let Some(q) = source {
                self.rows.insert((row, lower), q);
            }
        } else if !self.strict || source.is_some() || constants.iter().any(|(i, _)| self.tokens.contains_key(i)) {
            // Shift before rounding, including constants that underflowed to zero.
            let mut rhs = source.map_or_else(|| Ok(rational(v)), Source::decimal)?;
            for &(i, c) in constants {
                rhs -= self.lp_source(i, c).map_or_else(|| Ok(rational(c)), Source::decimal)?;
            }
            self.rows.insert((row, lower), Source::Decimal(rhs));
        }
        Ok(())
    }

    pub fn range(&mut self, index: usize, s: &str, v: f64) -> Result<(), Error> {
        if self.preserve && !self.strict {
            self.ranges.insert(index, literal(s)?);
        } else {
            Self::check(self.strict, s, v)?;
        }
        Ok(())
    }

    pub fn mps_row(&mut self, index: usize, row: usize, kind: char, rhs: f64, ranged: bool) -> Result<(), Error> {
        if let Some(width) = self.ranges.remove(&index) {
            let value = self.tokens.remove(&index).map_or_else(|| Ok(rational(rhs)), Source::decimal)?;
            let lower = kind == 'G' || (kind == 'E' && !width.is_negative());
            let other = if lower { &value + width.abs() } else { &value - width.abs() };
            self.rows.insert((row, lower), Source::Decimal(value));
            self.rows.insert((row, !lower), Source::Decimal(other));
        } else if !ranged && let Some(value) = self.tokens.remove(&index) {
            if kind == 'E' {
                self.rows.insert((row, false), value.clone());
            }
            self.rows.insert((row, kind != 'L'), value);
        }
        Ok(())
    }

    pub fn column(&mut self, j: usize, lower: bool, value: Option<Source>) {
        if let Some(q) = value {
            self.columns.insert((j, lower), q);
        } else {
            self.columns.remove(&(j, lower));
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
        for ((j, lower), q) in self.columns {
            let col = &mut p.cols[j];
            if !col.integer && q.underflows() {
                return Err(precision());
            }
            if col.integer {
                let v = q.limit(lower)?;
                if lower {
                    col.lb = col.lb.max(v);
                } else {
                    col.ub = col.ub.min(v);
                }
                if col.lb > col.ub {
                    return Err(precision());
                }
            }
        }
        if self.tokens.values().any(Source::underflows) {
            return Err(precision());
        }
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
            // The certificate format records one original inequality per row.
            if self.strict && row.lb.is_finite() == row.ub.is_finite() {
                continue;
            }
            for (lower, bound) in [(true, &mut row.lb), (false, &mut row.ub)] {
                if !bound.is_finite() {
                    continue;
                }
                let source = self.rows.remove(&(i, lower));
                if !integral[i] {
                    if (self.strict && source.is_some()) || source.as_ref().is_some_and(Source::underflows) {
                        return Err(precision());
                    }
                    continue;
                }
                if source.is_none() && (!self.strict || bound.fract() == 0.) {
                    continue;
                }
                let value = source.unwrap_or_else(|| Source::Decimal(rational(*bound)));
                *bound = value.limit(lower)?;
                if self.strict {
                    if bound.abs() > (1u64 << 53) as f64 {
                        return Err(precision());
                    }
                    original.insert(i, value.decimal()?);
                }
            }
            if row.lb > row.ub {
                return Err(precision());
            }
        }
        if self.strict && !self.rows.is_empty() {
            return Err(precision());
        }
        Ok(original)
    }
}

// Above 2^53 some integers are still representable. Check the actual
// binary value instead of imposing a magnitude cutoff or rounding outward.
fn integer_limit(value: &Q, lower: bool) -> Result<f64, Error> {
    let rounded = if lower { value.ceil() } else { value.floor() };
    let v = rounded.to_f64().filter(|v| v.is_finite()).ok_or_else(precision)?;
    // The first unrepresentable integer, 2^53 + 1, rounds back to 2^53.
    if v.abs() >= (1u64 << 53) as f64 && Q::from_float(v).as_ref() != Some(&rounded) {
        return Err(precision());
    }
    Ok(v)
}
