//! Decimal literals shared by file input, certificates and the decimal solver.
use crate::Error;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;

/// A decimal number `digits / 10^places`.
#[derive(Clone, Debug)]
pub(crate) struct Dec {
    pub digits: BigInt,
    pub places: u32,
}

impl Dec {
    /// The shortest decimal that rounds to `v` (finite).
    pub fn of(v: f64) -> Dec {
        // `{:e}` prints the shortest digits that round-trip: `-1.2345e-3`
        let text = format!("{v:e}");
        Self::parse(&text).expect("finite decimal")
    }

    fn parse(text: &str) -> Option<Dec> {
        let (mantissa, exp) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
        let exp: i64 = exp.parse().ok()?;
        let frac_len = mantissa.split_once('.').map_or(0, |(_, f)| f.len()) as i64;
        // Bound work even for underflowing literals such as 1e-999999999.
        if exp.unsigned_abs() > 4096 || mantissa.len() > 4096 {
            return None;
        }
        let digits: BigInt = mantissa.replace('.', "").parse().ok()?;
        // value = digits * 10^(exp - frac_len)
        let shift = exp - frac_len;
        Some(if shift >= 0 || digits.is_zero() {
            Dec { digits: digits * pow10(shift.max(0) as u32), places: 0 }
        } else {
            Dec { digits, places: (-shift) as u32 }
        })
    }

    /// `self * 10^k` as an integer; `k` must be at least `self.places`.
    #[cfg(feature = "exact")]
    pub fn times_pow10(&self, k: u32) -> BigInt {
        &self.digits * pow10(k - self.places)
    }

    pub fn to_ratio(&self) -> BigRational {
        BigRational::new(self.digits.clone(), pow10(self.places))
    }
}

pub(crate) fn literal(text: &str) -> Result<BigRational, Error> {
    Dec::parse(text).map(|d| d.to_ratio()).ok_or_else(|| Error::Unsupported("exact decimal literal exceeds input limits".into()))
}

pub(crate) fn rational(v: f64) -> BigRational {
    if v.fract() == 0.0 && v.abs() < 9e15 {
        return BigRational::from_integer((v as i64).into());
    }
    Dec::of(v).to_ratio()
}

pub(crate) fn pow10(k: u32) -> BigInt {
    num_traits::pow(BigInt::from(10), k as usize)
}
