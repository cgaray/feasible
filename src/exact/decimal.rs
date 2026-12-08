//! Exact solving of a model whose numbers are meant as decimals.
//!
//! The exact solver works in binary: it takes every `f64` as the rational it is. A model
//! typed or parsed from decimals is a slightly different model once it is in `f64`s, and
//! the difference can decide the answer. The rows `0.1 p - x = 0`, `0.2 p + x - y = 0`,
//! `-0.3 p + y = 0` sum to zero in decimal and leave `p` free; in binary they sum to
//! `5.6e-17 p = 0` and force `p = 0`.
//!
//! Here every `f64` is read as its shortest decimal that rounds to it, which is the number
//! that was written for anything typed or parsed as a decimal. The decimal model is then
//! made integral, which changes nothing about it: each column is counted in units of
//! `10^-p`, and each row and the objective are multiplied by a power of ten. Integers are
//! exact in `f64`, so the solver proper gets a model it reads as meant, and its answer is
//! scaled back.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

use super::{ExactOutcome, solve_exact_scaled};
use crate::problem::Problem;
use crate::solution::{Error, Options};

/// A decimal number `digits / 10^places`.
#[derive(Clone, Debug)]
struct Dec {
    digits: BigInt,
    places: u32,
}

impl Dec {
    /// The shortest decimal that rounds to `v` (finite).
    fn of(v: f64) -> Dec {
        // `{:e}` prints the shortest digits that round-trip: `-1.2345e-3`
        let text = format!("{v:e}");
        let (mantissa, exp) = text.split_once('e').expect("an exponent");
        let exp: i64 = exp.parse().expect("a decimal exponent");
        let frac_len = mantissa.split_once('.').map_or(0, |(_, f)| f.len()) as i64;
        let digits: BigInt = mantissa.replace('.', "").parse().expect("decimal digits");
        // value = digits * 10^(exp - frac_len)
        let shift = exp - frac_len;
        if shift >= 0 || digits.is_zero() {
            Dec { digits: digits * pow10(shift.max(0) as u32), places: 0 }
        } else {
            Dec { digits, places: (-shift) as u32 }
        }
    }

    /// `self * 10^k` as an integer; `k` must be at least `self.places`.
    fn times_pow10(&self, k: u32) -> BigInt {
        &self.digits * pow10(k - self.places)
    }

    fn to_ratio(&self) -> BigRational {
        BigRational::new(self.digits.clone(), pow10(self.places))
    }
}

fn pow10(k: u32) -> BigInt {
    num_traits::pow(BigInt::from(10), k as usize)
}

/// An integer as an `f64`, if it is one exactly.
fn exact_f64(v: &BigInt) -> Result<f64, Error> {
    // every integer up to 2^53 in size is an f64
    if v.abs() <= BigInt::from(1u64 << 53) {
        Ok(v.to_f64().expect("within range"))
    } else {
        Err(Error::Unsupported(
            "exact decimal solve: the model cannot be made integral within 2^53 (too many decimal places for its magnitudes)"
                .into(),
        ))
    }
}

/// A bound as a decimal; `None` for an infinite one.
fn bound(v: f64) -> Option<Dec> {
    v.is_finite().then(|| Dec::of(v))
}

/// The integral model and the powers of ten that made it.
struct Scaled {
    prob: Problem,
    /// Column `j` is counted in units of `10^-col[j]`.
    col: Vec<u32>,
    /// Row `i` is multiplied by `10^row[i]`.
    row: Vec<u32>,
    /// The objective is multiplied by `10^obj`.
    obj: u32,
    /// The constant of the objective, taken out of the integral model.
    offset: BigRational,
}

fn scale(prob: &Problem, relaxed: bool) -> Result<Scaled, Error> {
    let (m, n) = (prob.rows.len(), prob.cols.len());
    let mut out = prob.clone();
    out.obj_offset = 0.0;
    // columns: units in which both bounds are integers. An integer column keeps its unit,
    // and its bounds are rounded inwards, which leaves the same integers (unless
    // integrality is relaxed, when it is a column like any other).
    let mut col = vec![0u32; n];
    for (j, c) in prob.cols.iter().enumerate() {
        let (lb, ub) = if c.integer && !relaxed { (c.lb.ceil(), c.ub.floor()) } else { (c.lb, c.ub) };
        let (l, u) = (bound(lb), bound(ub));
        col[j] = l.iter().chain(u.iter()).map(|d| d.places).max().unwrap_or(0);
        out.cols[j].lb = l.map_or(Ok(lb), |d| exact_f64(&d.times_pow10(col[j])))?;
        out.cols[j].ub = u.map_or(Ok(ub), |d| exact_f64(&d.times_pow10(col[j])))?;
    }
    // rows: the power of ten that clears every coefficient (in the new column units) and
    // both bounds
    let coefs: Vec<Vec<(usize, Dec)>> =
        prob.cols.iter().map(|c| c.coefs.iter().map(|&(i, a)| (i, Dec::of(a))).collect()).collect();
    let row_bounds: Vec<(Option<Dec>, Option<Dec>)> = prob.rows.iter().map(|r| (bound(r.lb), bound(r.ub))).collect();
    let mut row = vec![0u32; m];
    for (i, (l, u)) in row_bounds.iter().enumerate() {
        row[i] = l.iter().chain(u.iter()).map(|d| d.places).max().unwrap_or(0);
    }
    for (j, column) in coefs.iter().enumerate() {
        for (i, a) in column {
            row[*i] = row[*i].max(a.places + col[j]);
        }
    }
    for (j, column) in coefs.iter().enumerate() {
        for (t, (i, a)) in column.iter().enumerate() {
            // a x = a y / 10^col, times 10^row
            out.cols[j].coefs[t].1 = exact_f64(&a.times_pow10(row[*i] - col[j]))?;
        }
    }
    for (i, (l, u)) in row_bounds.iter().enumerate() {
        if let Some(d) = l {
            out.rows[i].lb = exact_f64(&d.times_pow10(row[i]))?;
        }
        if let Some(d) = u {
            out.rows[i].ub = exact_f64(&d.times_pow10(row[i]))?;
        }
    }
    // objective
    let costs: Vec<Dec> = prob.cols.iter().map(|c| Dec::of(c.obj)).collect();
    let obj = costs.iter().zip(&col).map(|(c, &p)| if c.digits.is_zero() { 0 } else { c.places + p }).max().unwrap_or(0);
    for (j, c) in costs.iter().enumerate() {
        out.cols[j].obj = if c.digits.is_zero() { 0.0 } else { exact_f64(&c.times_pow10(obj - col[j]))? };
    }
    Ok(Scaled { prob: out, col, row, obj, offset: Dec::of(prob.obj_offset).to_ratio() })
}

/// Solve `prob` exactly with its numbers read as decimals.
pub(super) fn solve(prob: &Problem, opts: &Options) -> Result<ExactOutcome, Error> {
    let s = scale(prob, opts.relax_integrality)?;
    let m = prob.rows.len();
    Ok(match solve_exact_scaled(&s.prob, opts)? {
        ExactOutcome::Optimal(mut sol) => {
            // primal values (row activities, then columns): the scaled value over its
            // power of ten, written over one common denominator
            let unit = |k: usize| if k < m { s.row[k] } else { s.col[k - m] };
            let top = (0..sol.x.len()).map(unit).max().unwrap_or(0);
            for k in 0..sol.x.len() {
                sol.x[k] = sol.x[k].mul_int(&pow10(top - unit(k)));
            }
            sol.xden *= pow10(top);
            // duals and reduced costs: the scaled one times the power of ten of its row or
            // column, over that of the objective
            for k in 0..sol.d.len() {
                sol.d[k] = sol.d[k].mul_int(&pow10(unit(k)));
            }
            sol.dden *= pow10(s.obj);
            sol.objective = &sol.objective / BigRational::from_integer(pow10(s.obj)) + &s.offset;
            ExactOutcome::Optimal(sol)
        }
        ExactOutcome::Infeasible(mut cert) => {
            // a multiplier of a scaled row is that many times its power of ten of the row
            for (i, y) in cert.farkas.iter_mut().enumerate() {
                *y = &*y * BigRational::from_integer(pow10(s.row[i]));
            }
            ExactOutcome::Infeasible(cert)
        }
        ExactOutcome::Unbounded(mut cert) => {
            for (j, &p) in s.col.iter().enumerate() {
                let unit = BigRational::from_integer(pow10(p));
                cert.point[j] = &cert.point[j] / &unit;
                cert.ray[j] = &cert.ray[j] / &unit;
            }
            ExactOutcome::Unbounded(cert)
        }
        stopped @ ExactOutcome::Stopped(_) => stopped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortest_decimals() {
        let dec = |v: f64| {
            let d = Dec::of(v);
            (d.digits.to_i64().unwrap(), d.places)
        };
        assert_eq!(dec(0.1), (1, 1));
        assert_eq!(dec(-0.3), (-3, 1));
        assert_eq!(dec(0.000223), (223, 6));
        assert_eq!(dec(45.5608), (455608, 4));
        assert_eq!(dec(999999.0), (999999, 0));
        assert_eq!(dec(1e6), (1000000, 0));
        assert_eq!(dec(2.5e-7), (25, 8));
        assert_eq!(dec(0.0), (0, 0));
        assert_eq!(dec(-0.0), (0, 0));
        // a binary fraction is a decimal too, a longer one
        assert_eq!(dec(0.125), (125, 3));
        // 0.1 + 0.2 is not 0.3 in binary, and its shortest decimal says so
        assert_eq!(dec(0.1 + 0.2), (30000000000000004, 17));
    }

    #[test]
    fn integers_beyond_two_to_the_53_are_refused() {
        assert_eq!(exact_f64(&BigInt::from(1u64 << 53)).unwrap(), 9007199254740992.0);
        assert!(exact_f64(&(BigInt::from(1u64 << 53) + 1)).is_err());
    }
}
