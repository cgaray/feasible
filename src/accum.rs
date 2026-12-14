//! Exact sums of binary64 model data. Keep two floats while they suffice,
//! then use the exact solver's integer times a power of two.
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use std::cmp::Ordering;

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

    pub fn mul(&self, o: &Dy) -> Dy {
        if self.m.is_zero() || o.m.is_zero() {
            return Dy::zero();
        }
        Dy { m: &self.m * &o.m, e: self.e + o.e }
    }

    // num-rational divides with guard and sticky bits, including at the
    // subnormal boundary. No intermediate float conversion or GCD needed.
    pub(crate) fn round_div(&self, den: &BigInt) -> f64 {
        let r = if self.e >= 0 {
            BigRational::new_raw(&self.m << self.e as usize, den.clone())
        } else {
            BigRational::new_raw(self.m.clone(), den << (-self.e) as usize)
        };
        r.to_f64().expect("positive denominator")
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Sum {
    Pair(f64, f64),
    Wide(Box<Dy>),
}
impl Default for Sum {
    fn default() -> Self {
        Self::Pair(0., 0.)
    }
}
impl From<f64> for Sum {
    fn from(x: f64) -> Self {
        Self::Pair(x, 0.)
    }
}

const MIN_PRODUCT: f64 = f64::from_bits(54u64 << 52);

// A rounded product matching a coefficient is insufficient to prove
// proportionality. Below the safe FMA range decline the reduction.
pub(crate) fn exact_product(a: f64, b: f64, c: f64) -> bool {
    c.is_finite()
        && a * b == c
        && (a == 0. || b == 0. || a.abs() == 1. || b.abs() == 1. || (c.abs() >= MIN_PRODUCT && a.mul_add(b, -c) == 0.))
}

/// Decline the reduction if either operation needs rounding.
pub(crate) fn exact_sub_product(x: f64, f: f64, a: f64) -> Option<f64> {
    let p = f * a;
    let (y, err) = two_sum(x, -p);
    (exact_product(f, a, p) && y.is_finite() && err == 0.).then_some(y)
}

// Knuth TwoSum: when the sum is finite, s + e equals a + b exactly.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let z = s - a;
    (s, (a - (s - z)) + (b - z))
}

impl Sum {
    #[inline]
    pub fn add(&mut self, x: f64) {
        if x == 0. {
            return;
        }
        if !x.is_finite() {
            *self = Self::from(f64::NAN);
            return;
        }
        if let Self::Pair(a, b) = *self {
            if !a.is_finite() {
                return;
            }
            let (hi, e) = two_sum(a, x);
            let (lo, lost) = two_sum(b, e);
            if lost == 0. && hi.is_finite() && lo.is_finite() {
                *self = Self::Pair(hi, lo);
                return;
            }
        }
        self.extend_exact(Dy::from_f64(x));
    }

    #[cold]
    fn extend_exact(&mut self, x: Dy) {
        if let Self::Pair(a, b) = *self {
            if !a.is_finite() {
                return;
            }
            let mut v = Dy::from_f64(a);
            v.add_assign(&Dy::from_f64(b));
            *self = Self::Wide(Box::new(v));
        }
        if let Self::Wide(v) = self {
            v.add_assign(&x);
        }
    }

    pub fn merge(&mut self, other: Self) {
        match other {
            Self::Pair(a, b) => {
                self.add(a);
                self.add(b);
            }
            Self::Wide(x) => self.extend_exact(*x),
        }
    }

    pub fn scale(&mut self, k: f64) {
        if !k.is_finite() {
            *self = Self::from(f64::NAN);
            return;
        }
        match self {
            Self::Pair(a, b) if k == -1. => {
                *a = -*a;
                *b = -*b;
            }
            Self::Pair(a, b) => {
                let mut t = Self::default();
                t.product(*a, k);
                t.product(*b, k);
                *self = t;
            }
            Self::Wide(v) => **v = v.mul(&Dy::from_f64(k)),
        }
    }

    #[inline]
    pub fn product(&mut self, a: f64, b: f64) {
        let p = a * b;
        if !a.is_finite() || !b.is_finite() {
            self.add(f64::NAN);
        } else if a == 0. || b == 0. {
        } else if a.abs() == 1. || b.abs() == 1. {
            self.add(p);
        }
        // A binary64 product has at most 106 significant bits. Below
        // 2^-969 its rounding residual could be smaller than 2^-1074.
        else if p.is_finite() && p.abs() >= MIN_PRODUCT {
            self.add(p);
            self.add(a.mul_add(b, -p));
        } else {
            self.extend_exact(Dy::from_f64(a).mul(&Dy::from_f64(b)));
        }
    }

    #[inline]
    pub fn value(&self) -> f64 {
        match self {
            Self::Pair(a, b) => a + b,
            // A normal power of two scales a rounded integer exactly
            // until overflow. Subnormal scales need a single rounding.
            Self::Wide(v) => {
                if (-1022..=1023).contains(&v.e)
                    && let Some(n) = v.m.to_i64()
                {
                    return n as f64 * f64::from_bits(((v.e + 1023) as u64) << 52);
                }
                v.round_div(&BigInt::one())
            }
        }
    }

    pub fn difference(&self, bound: f64) -> f64 {
        if bound == 0. {
            return -self.value();
        }
        let mut s = self.clone();
        s.add(-bound);
        -s.value()
    }
    pub fn shift(&self, bound: f64) -> f64 {
        if bound.is_infinite() {
            return bound;
        }
        let out = self.difference(bound);
        if out.is_finite() { out } else { f64::NAN }
    }
}

/// Sum contributions to a single model coefficient, with one final binary64
/// rounding (nearest, ties to even). Reject non-finite input or result.
pub fn sum_coefficients(terms: impl IntoIterator<Item = f64>) -> Result<f64, crate::Error> {
    let mut sum = Sum::default();
    for a in terms {
        sum.add(a);
    }
    let v = sum.value();
    if v.is_finite() { Ok(v) } else { Err(crate::Error::InvalidModel("non-finite coefficient sum".into())) }
}

impl Sum {
    pub fn quadratic(&mut self, i: usize, j: usize, q: f64, x: &[f64]) {
        let mut term = Self::default();
        term.product(q, x[i]);
        term.scale(x[j]);
        if i == j {
            term.scale(0.5);
        }
        self.merge(term);
    }
}

#[test]
fn reduction_proofs_agree_with_rationals() {
    let q = |v| BigRational::from_float(v).unwrap();
    let tiny = f64::from_bits(1);
    let values = [0., tiny, f64::MIN_POSITIVE, MIN_PRODUCT, 0.1, 0.5, -1., 1. + f64::EPSILON, 3., 1e16, f64::MAX];
    for a in values {
        for b in values {
            let p = a * b;
            if exact_product(a, b, p) {
                assert_eq!(q(a) * q(b), q(p));
            }
            for x in values {
                if let Some(y) = exact_sub_product(x, a, b) {
                    assert_eq!(q(x) - q(a) * q(b), q(y));
                }
            }
        }
    }
    assert_eq!(exact_sub_product(6., 2., 3.), Some(0.));
    assert_eq!(exact_sub_product(1e16, 1., 1.), None);
    assert!(!exact_product(tiny, 0.5, 0.));
    assert!(!exact_product(0.1, 10., 1.));
}

#[test]
fn wide_rounding_matches_rational_at_scale_and_integer_boundaries() {
    for m in [i64::MIN, -(1 << 53) - 3, -1, 0, 1, (1 << 53) + 1, (1 << 53) + 3, i64::MAX] {
        for e in [-1100, -1075, -1023, -1022, -100, 0, 900, 961, 1023, 1024] {
            let v = Dy { m: BigInt::from(m), e };
            let expected = v.round_div(&BigInt::one());
            let s = Sum::Wide(Box::new(v));
            assert_eq!(s.value().to_bits(), expected.to_bits(), "{m} * 2^{e}");
            assert_eq!(s.difference(0.), -expected);
        }
    }
}
