//! Dyadic numbers `m * 2^e`: every finite `f64` is one, and sums and
//! products of them stay dyadic, so the model data and the arithmetic on it
//! are exact without any gcd computations.

use std::cmp::Ordering;

use num_bigint::{BigInt, Sign};
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

/// The exact value `m * 2^e`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Dy {
    pub m: BigInt,
    pub e: i64,
}

impl Dy {
    pub fn zero() -> Dy {
        Dy { m: BigInt::zero(), e: 0 }
    }

    pub fn int(m: BigInt) -> Dy {
        Dy { m, e: 0 }
    }

    /// Exact value of a finite `f64`.
    pub fn from_f64(v: f64) -> Dy {
        assert!(v.is_finite(), "exact value of a non-finite number");
        if v == 0.0 {
            return Dy::zero();
        }
        let bits = v.to_bits();
        let neg = bits >> 63 == 1;
        let exp = ((bits >> 52) & 0x7ff) as i64;
        let frac = bits & ((1u64 << 52) - 1);
        let (mut mant, mut e) = if exp == 0 { (frac, -1074) } else { (frac | (1u64 << 52), exp - 1075) };
        let tz = mant.trailing_zeros();
        mant >>= tz;
        e += tz as i64;
        let m = BigInt::from(mant);
        Dy { m: if neg { -m } else { m }, e }
    }

    pub fn is_zero(&self) -> bool {
        self.m.is_zero()
    }

    pub fn signum(&self) -> i32 {
        match self.m.sign() {
            Sign::Minus => -1,
            Sign::NoSign => 0,
            Sign::Plus => 1,
        }
    }

    /// Strip trailing zero bits of the mantissa.
    pub fn normalized(mut self) -> Dy {
        match self.m.trailing_zeros() {
            None => Dy::zero(),
            Some(0) => self,
            Some(t) => {
                self.m >>= t as usize;
                self.e += t as i64;
                self
            }
        }
    }

    /// `self + k * o`-style accumulation helper: `self += o`.
    pub fn add_assign(&mut self, o: &Dy) {
        if o.m.is_zero() {
            return;
        }
        if self.m.is_zero() {
            *self = o.clone();
            return;
        }
        match self.e.cmp(&o.e) {
            Ordering::Equal => self.m += &o.m,
            Ordering::Less => self.m += &o.m << ((o.e - self.e) as usize),
            Ordering::Greater => {
                self.m <<= (self.e - o.e) as usize;
                self.m += &o.m;
                self.e = o.e;
            }
        }
    }

    pub fn sub_assign(&mut self, o: &Dy) {
        if o.m.is_zero() {
            return;
        }
        if self.m.is_zero() {
            self.m = -&o.m;
            self.e = o.e;
            return;
        }
        match self.e.cmp(&o.e) {
            Ordering::Equal => self.m -= &o.m,
            Ordering::Less => self.m -= &o.m << ((o.e - self.e) as usize),
            Ordering::Greater => {
                self.m <<= (self.e - o.e) as usize;
                self.m -= &o.m;
                self.e = o.e;
            }
        }
    }

    pub fn sub(&self, o: &Dy) -> Dy {
        let mut r = self.clone();
        r.sub_assign(o);
        r
    }

    pub fn neg(&self) -> Dy {
        Dy { m: -&self.m, e: self.e }
    }

    pub fn mul(&self, o: &Dy) -> Dy {
        if self.m.is_zero() || o.m.is_zero() {
            return Dy::zero();
        }
        Dy { m: &self.m * &o.m, e: self.e + o.e }
    }

    pub fn mul_int(&self, k: &BigInt) -> Dy {
        if self.m.is_zero() || k.is_zero() {
            return Dy::zero();
        }
        Dy { m: &self.m * k, e: self.e }
    }

    /// Multiply by `2^s`.
    pub fn shl(&self, s: i64) -> Dy {
        if self.m.is_zero() { Dy::zero() } else { Dy { m: self.m.clone(), e: self.e + s } }
    }

    pub fn cmp(&self, o: &Dy) -> Ordering {
        let s1 = self.signum();
        let s2 = o.signum();
        if s1 != s2 {
            return s1.cmp(&s2);
        }
        if s1 == 0 {
            return Ordering::Equal;
        }
        let hi1 = self.m.bits() as i128 + self.e as i128;
        let hi2 = o.m.bits() as i128 + o.e as i128;
        if hi1 != hi2 {
            return if s1 > 0 { hi1.cmp(&hi2) } else { hi2.cmp(&hi1) };
        }
        match self.e.cmp(&o.e) {
            Ordering::Equal => self.m.cmp(&o.m),
            Ordering::Less => self.m.cmp(&(&o.m << ((o.e - self.e) as usize))),
            Ordering::Greater => (&self.m << ((self.e - o.e) as usize)).cmp(&o.m),
        }
    }

    /// The integer `self * 2^-s`, which must be integral.
    pub fn to_int_scaled(&self, s: i64) -> BigInt {
        let sh = self.e - s;
        if self.m.is_zero() {
            BigInt::zero()
        } else if sh >= 0 {
            &self.m << (sh as usize)
        } else {
            assert!(self.m.trailing_zeros().unwrap() >= (-sh) as u64, "scaled dyadic is not integral");
            &self.m >> ((-sh) as usize)
        }
    }

    /// Exponent of the lowest set bit (`None` for zero).
    pub fn low_exp(&self) -> Option<i64> {
        self.m.trailing_zeros().map(|t| self.e + t as i64)
    }

    pub fn to_ratio(&self) -> BigRational {
        ratio(self, &BigInt::one())
    }

    /// Approximate value of `self / den` (`den > 0`).
    pub fn to_f64_div(&self, den: &BigInt) -> f64 {
        if self.m.is_zero() {
            return 0.0;
        }
        // bring the quotient to ~64 significant bits
        let shift = 64 + den.bits() as i64 - self.m.bits() as i64;
        let num = if shift >= 0 { &self.m << (shift as usize) } else { &self.m >> ((-shift) as usize) };
        let q = (num / den).to_f64().unwrap_or(f64::NAN);
        scale2(q, self.e - shift)
    }
}

/// `x * 2^k` without intermediate overflow for moderate `k`.
pub(crate) fn scale2(mut x: f64, mut k: i64) -> f64 {
    while k > 1000 {
        x *= 2f64.powi(1000);
        k -= 1000;
        if x.is_infinite() {
            return x;
        }
    }
    while k < -1000 {
        x *= 2f64.powi(-1000);
        k += 1000;
        if x == 0.0 {
            return x;
        }
    }
    x * 2f64.powi(k as i32)
}

/// The rational `num / den` (`den > 0`).
pub(crate) fn ratio(num: &Dy, den: &BigInt) -> BigRational {
    if num.m.is_zero() {
        return BigRational::zero();
    }
    let (n, d) = if num.e >= 0 { (&num.m << (num.e as usize), den.clone()) } else { (num.m.clone(), den << ((-num.e) as usize)) };
    let g = n.gcd(&d);
    BigRational::new_raw(n / &g, d / g)
}
