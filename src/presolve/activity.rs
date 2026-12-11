//! Activity ranges of rows, summed once and kept up to date as terms leave.

/// Whether bounds `l <= x <= u` are implied by `best_l <= x <= best_u`.
pub(super) fn bounds_implied(l: f64, u: f64, best_l: f64, best_u: f64) -> bool {
    let tol = 1e-9;
    (!l.is_finite() || best_l.is_finite() && best_l >= l - tol * (1.0 + l.abs()))
        && (!u.is_finite() || best_u.is_finite() && best_u <= u + tol * (1.0 + u.abs()))
}

/// A sum kept with its rounding error (Knuth's two-sum), so adding and later
/// removing a term leaves no trace beyond `eps^2` times the terms' size.
#[derive(Clone, Copy, Default)]
pub(super) struct Sum {
    s: f64,
    err: f64,
}

impl Sum {
    fn add(&mut self, x: f64) {
        let t = self.s + x;
        let z = t - self.s;
        self.err += (self.s - (t - z)) + (x - z);
        self.s = t;
    }

    fn value(&self) -> f64 {
        self.s + self.err
    }
}

/// Activity range of a row: the sums of the finite term bounds, how many
/// terms are unbounded below (`lo_inf`) and above (`hi_inf`), and the total
/// size `mag` of the finite parts. `odd` marks a term bounded the wrong way
/// (an empty domain), for which the sums are not used.
#[derive(Clone, Copy, Default)]
pub(super) struct RowSum {
    lo: Sum,
    hi: Sum,
    mag: Sum,
    lo_inf: usize,
    hi_inf: usize,
    odd: bool,
}

impl RowSum {
    pub(super) fn add(&mut self, (t_lo, t_hi): (f64, f64)) {
        self.update((t_lo, t_hi), 1.0);
        self.odd |= t_lo == f64::INFINITY || t_hi == f64::NEG_INFINITY || t_lo.is_nan() || t_hi.is_nan();
    }

    /// Take out a term added before.
    pub(super) fn remove(&mut self, term: (f64, f64)) {
        self.update(term, -1.0);
    }

    fn update(&mut self, (t_lo, t_hi): (f64, f64), sign: f64) {
        let count = |n: &mut usize| if sign > 0.0 { *n += 1 } else { *n -= 1 };
        if t_lo.is_finite() {
            self.lo.add(sign * t_lo);
            self.mag.add(sign * t_lo.abs());
        } else if t_lo == f64::NEG_INFINITY {
            count(&mut self.lo_inf);
        }
        if t_hi.is_finite() {
            self.hi.add(sign * t_hi);
            self.mag.add(sign * t_hi.abs());
        } else if t_hi == f64::INFINITY {
            count(&mut self.hi_inf);
        }
    }

    /// The range `(lo, hi, mag)` of the row without one of its terms, or
    /// `None` when the sums cannot be used.
    pub(super) fn without(&self, term: (f64, f64)) -> Option<(f64, f64, f64)> {
        if self.odd {
            return None;
        }
        let mut s = *self;
        s.remove(term);
        let lo = if s.lo_inf > 0 { f64::NEG_INFINITY } else { s.lo.value() };
        let hi = if s.hi_inf > 0 { f64::INFINITY } else { s.hi.value() };
        Some((lo, hi, s.mag.value().max(0.0)))
    }
}
