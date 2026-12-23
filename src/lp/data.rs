//! Contiguous snapshot of a model in the solver's internal form.

use crate::problem::{Problem, Sense};

/// Column-compressed constraint matrix with bounds and costs for the
/// `m` row (auxiliary) variables followed by the `n` column variables.
#[derive(Debug, Clone)]
pub(crate) struct LpData {
    pub m: usize,
    pub n: usize,
    pub col_start: Vec<usize>,
    pub row_idx: Vec<usize>,
    pub vals: Vec<f64>,
    /// Bounds of all `m + n` variables.
    pub lb: Vec<f64>,
    pub ub: Vec<f64>,
    /// Costs of all `m + n` variables in minimization sense.
    pub c: Vec<f64>,
    /// `+1` for minimization, `-1` for maximization.
    pub sign: f64,
    /// Row scale factors `r_i`: scaled row activity is `r_i * activity`.
    pub row_scale: Vec<f64>,
    /// Column scale factors `s_j`: scaled variable is `x_j / s_j`.
    pub col_scale: Vec<f64>,
    /// Row-wise copy of the (scaled) matrix.
    pub row_start: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub row_vals: Vec<f64>,
}

impl LpData {
    /// How much scaling magnified each variable, rows then columns, and at least 1 (a
    /// variable that scaling shrank counts as 1). The unscaled activity of row `i` is its
    /// scaled value over `row_scale[i]`, and the unscaled value of column `j` its scaled
    /// value times `col_scale[j]`. A bound tolerance multiplied by this is the caller's
    /// tolerance in the unscaled model, and never tighter than it.
    pub(crate) fn magnification(&self) -> Vec<f64> {
        let rows = self.row_scale.iter().map(|&r| r.max(1.0));
        let cols = self.col_scale.iter().map(|&s| (1.0 / s).max(1.0));
        rows.chain(cols).collect()
    }

    pub fn from_model(model: &Problem) -> LpData {
        let mut d = LpData::from_model_raw(model);
        d.build_rows();
        d
    }

    fn from_model_raw(model: &Problem) -> LpData {
        let m = model.rows.len();
        let n = model.cols.len();
        let sign = match model.sense {
            Sense::Minimize => 1.0,
            Sense::Maximize => -1.0,
        };
        let nnz = model.num_nonzeros();
        let mut col_start = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::with_capacity(nnz);
        let mut vals = Vec::with_capacity(nnz);
        let mut lb = Vec::with_capacity(m + n);
        let mut ub = Vec::with_capacity(m + n);
        let mut c = vec![0.0; m + n];
        for r in &model.rows {
            lb.push(r.lb);
            ub.push(r.ub);
        }
        col_start.push(0);
        for (j, col) in model.cols.iter().enumerate() {
            for &(i, a) in &col.coefs {
                row_idx.push(i);
                vals.push(a);
            }
            col_start.push(row_idx.len());
            lb.push(col.lb);
            ub.push(col.ub);
            c[m + j] = sign * col.obj;
        }
        LpData {
            m,
            n,
            col_start,
            row_idx,
            vals,
            lb,
            ub,
            c,
            sign,
            row_scale: vec![1.0; m],
            col_scale: vec![1.0; n],
            row_start: Vec::new(),
            col_idx: Vec::new(),
            row_vals: Vec::new(),
        }
    }

    /// Rebuild the row-wise copy from the column-wise matrix.
    pub(crate) fn build_rows(&mut self) {
        let (m, n) = (self.m, self.n);
        let mut count = vec![0usize; m + 1];
        for &i in &self.row_idx {
            count[i + 1] += 1;
        }
        for i in 0..m {
            count[i + 1] += count[i];
        }
        let mut next = count.clone();
        let nnz = self.row_idx.len();
        let mut col_idx = vec![0; nnz];
        let mut row_vals = vec![0.0; nnz];
        for j in 0..n {
            for p in self.col_start[j]..self.col_start[j + 1] {
                let i = self.row_idx[p];
                col_idx[next[i]] = j;
                row_vals[next[i]] = self.vals[p];
                next[i] += 1;
            }
        }
        self.row_start = count;
        self.col_idx = col_idx;
        self.row_vals = row_vals;
    }

    /// Like [`LpData::from_model`], then scale the matrix. Integer columns are
    /// never scaled so that integrality is preserved.
    pub fn from_model_scaled(model: &Problem) -> LpData {
        let mut d = LpData::from_model_raw(model);
        let fixed: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
        d.reduce_huge_rows();
        d.scale(&fixed);
        d.build_rows();
        d
    }

    /// Divide rows that have only huge entries by a power of two, so that their
    /// largest entry is about one. A row dual within the absolute dual tolerance
    /// can be worth whole units of the objective on such a row, and the spread
    /// that `scale` goes by does not show it.
    fn reduce_huge_rows(&mut self) {
        const HUGE: f64 = 1e6;
        let mut range = vec![(f64::INFINITY, 0.0f64); self.m];
        for (&i, a) in self.row_idx.iter().zip(&self.vals) {
            let (lo, hi) = &mut range[i];
            (*lo, *hi) = (lo.min(a.abs()), hi.max(a.abs()));
        }
        let mut factor: Vec<f64> =
            range.iter().map(|&(lo, hi)| if lo > HUGE && hi.is_finite() { (-hi.log2().round()).exp2() } else { 1.0 }).collect();
        // the scale must be reversible, as in `scale`
        for i in 0..self.m {
            if [self.lb[i], self.ub[i]].iter().any(|&b| b.is_finite() && b * factor[i] / factor[i] != b) {
                factor[i] = 1.0;
            }
        }
        for (&i, a) in self.row_idx.iter().zip(&mut self.vals) {
            *a *= factor[i];
        }
        for i in 0..self.m {
            self.lb[i] *= factor[i];
            self.ub[i] *= factor[i];
            self.row_scale[i] *= factor[i];
        }
    }

    /// Geometric-mean scaling followed by equilibration, with power-of-two
    /// factors (exact in floating point).
    fn scale(&mut self, keep_col: &[bool]) {
        let (m, n) = (self.m, self.n);
        if self.vals.is_empty() {
            return;
        }
        let mut r = vec![1.0f64; m];
        let mut s = vec![1.0f64; n];
        let pow2 = |x: f64| if x.is_finite() && x > 0.0 { x.log2().round().exp2() } else { 1.0 };
        let spread = |r: &[f64], s: &[f64], d: &LpData| {
            let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
            for j in 0..n {
                for p in d.col_start[j]..d.col_start[j + 1] {
                    let a = (d.vals[p] * r[d.row_idx[p]] * s[j]).abs();
                    lo = lo.min(a);
                    hi = hi.max(a);
                }
            }
            hi / lo
        };
        let initial = spread(&r, &s, self);
        // Uniformly huge entries can still make the row duals too small
        // to survive a triangular solve even when the spread is one.
        let huge = self.vals.iter().any(|a| a.abs() > 1. / super::basis::PIVOT_TOL);
        if initial < 10.0 && !huge {
            return; // already well scaled
        }
        // Keep every coefficient, but avoid letting entries below the basis
        // pivot threshold drive geometric means. For an all-tiny row or
        // column, use its maximum magnitude alone.
        let mut rmin = vec![f64::INFINITY; m];
        let mut rmax = vec![0.0f64; m];
        for _pass in 0..6 {
            // rows
            rmin.fill(f64::INFINITY);
            rmax.fill(0.0);
            for j in 0..n {
                for p in self.col_start[j]..self.col_start[j + 1] {
                    let i = self.row_idx[p];
                    let a = (self.vals[p] * s[j]).abs();
                    if self.vals[p].abs() > super::basis::PIVOT_TOL {
                        rmin[i] = rmin[i].min(a);
                    }
                    rmax[i] = rmax[i].max(a);
                }
            }
            for i in 0..m {
                if rmax[i] > 0.0 {
                    r[i] = 1.0 / (rmin[i].min(rmax[i]).sqrt() * rmax[i].sqrt());
                }
            }
            // columns
            for j in 0..n {
                if keep_col[j] {
                    continue;
                }
                let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
                for p in self.col_start[j]..self.col_start[j + 1] {
                    let a = (self.vals[p] * r[self.row_idx[p]]).abs();
                    if self.vals[p].abs() > super::basis::PIVOT_TOL {
                        lo = lo.min(a);
                    }
                    hi = hi.max(a);
                }
                if hi > 0.0 {
                    s[j] = 1.0 / (lo.min(hi).sqrt() * hi.sqrt());
                }
            }
        }
        // equilibrate columns so the largest entry is ~1, then rows
        for j in 0..n {
            if keep_col[j] {
                continue;
            }
            let hi = (self.col_start[j]..self.col_start[j + 1])
                .map(|p| (self.vals[p] * r[self.row_idx[p]] * s[j]).abs())
                .fold(0.0, f64::max);
            if hi > 0.0 {
                s[j] /= hi;
            }
        }
        rmax.fill(0.0);
        for j in 0..n {
            for p in self.col_start[j]..self.col_start[j + 1] {
                let i = self.row_idx[p];
                rmax[i] = rmax[i].max((self.vals[p] * r[i] * s[j]).abs());
            }
        }
        for i in 0..m {
            if rmax[i] > 0.0 {
                r[i] /= rmax[i];
            }
        }
        for v in r.iter_mut() {
            *v = pow2(*v);
        }
        for (j, v) in s.iter_mut().enumerate() {
            *v = if keep_col[j] { 1.0 } else { pow2(*v) };
        }
        let scaled = spread(&r, &s, self);
        if scaled > initial || (scaled == initial && !huge) || scaled.is_nan() {
            return;
        }
        // A power-of-two scale must be reversible even for subnormals.
        // Check exactly the factor used below, including the combined scale.
        let reversible = |x: f64, f: f64| f.is_finite() && f > 0. && (!x.is_finite() || (x * f).is_finite() && (x * f) / f == x);
        for j in 0..n {
            if !reversible(self.lb[m + j], 1. / s[j])
                || !reversible(self.ub[m + j], 1. / s[j])
                || !reversible(self.c[m + j], s[j])
            {
                return;
            }
            for p in self.col_start[j]..self.col_start[j + 1] {
                if !reversible(self.vals[p], r[self.row_idx[p]] * s[j]) {
                    return;
                }
            }
        }
        for i in 0..m {
            if !reversible(self.lb[i], r[i]) || !reversible(self.ub[i], r[i]) {
                return;
            }
        }
        // apply
        for j in 0..n {
            for p in self.col_start[j]..self.col_start[j + 1] {
                self.vals[p] *= r[self.row_idx[p]] * s[j];
            }
        }
        for i in 0..m {
            self.lb[i] *= r[i];
            self.ub[i] *= r[i];
        }
        for j in 0..n {
            self.lb[m + j] /= s[j];
            self.ub[m + j] /= s[j];
            self.c[m + j] *= s[j];
        }
        self.row_scale.iter_mut().zip(r).for_each(|(a, b)| *a *= b);
        self.col_scale = s;
    }

    /// Copy of `base` with rows `lo <= sum val x[idx] <= hi` (internal,
    /// scaled column space) appended after its `m` rows; the new rows get
    /// unit scale factors. Row variables of the new rows sit at indices
    /// `base.m..base.m + rows.len()`, columns follow.
    pub fn with_rows<'r>(
        base: &LpData,
        rows: impl ExactSizeIterator<Item = (&'r [usize], &'r [f64], f64, f64)> + Clone,
    ) -> LpData {
        let (m0, n) = (base.m, base.n);
        let k = rows.len();
        let m = m0 + k;
        let mut extra = vec![0usize; n];
        let mut extra_nnz = 0;
        for (idx, _, _, _) in rows.clone() {
            for &j in idx {
                extra[j] += 1;
            }
            extra_nnz += idx.len();
        }
        let nnz = base.vals.len() + extra_nnz;
        let mut col_start = Vec::with_capacity(n + 1);
        col_start.push(0);
        for j in 0..n {
            let c = base.col_start[j + 1] - base.col_start[j] + extra[j];
            col_start.push(col_start[j] + c);
        }
        let mut row_idx = vec![0usize; nnz];
        let mut vals = vec![0.0f64; nnz];
        let mut next: Vec<usize> = col_start[..n].to_vec();
        for j in 0..n {
            for p in base.col_start[j]..base.col_start[j + 1] {
                row_idx[next[j]] = base.row_idx[p];
                vals[next[j]] = base.vals[p];
                next[j] += 1;
            }
        }
        let mut row_start = base.row_start.clone();
        row_start.reserve(k);
        let mut col_idx = Vec::with_capacity(nnz);
        col_idx.extend_from_slice(&base.col_idx);
        let mut row_vals = Vec::with_capacity(nnz);
        row_vals.extend_from_slice(&base.row_vals);
        let mut lb = Vec::with_capacity(m + n);
        let mut ub = Vec::with_capacity(m + n);
        lb.extend_from_slice(&base.lb[..m0]);
        ub.extend_from_slice(&base.ub[..m0]);
        for (r, (idx, val, lo, hi)) in rows.enumerate() {
            for (&j, &a) in idx.iter().zip(val) {
                row_idx[next[j]] = m0 + r;
                vals[next[j]] = a;
                next[j] += 1;
                col_idx.push(j);
                row_vals.push(a);
            }
            row_start.push(col_idx.len());
            lb.push(lo);
            ub.push(hi);
        }
        lb.extend_from_slice(&base.lb[m0..]);
        ub.extend_from_slice(&base.ub[m0..]);
        let mut c = vec![0.0; m];
        c.extend_from_slice(&base.c[m0..]);
        let mut row_scale = base.row_scale.clone();
        row_scale.resize(m, 1.0);
        LpData {
            m,
            n,
            col_start,
            row_idx,
            vals,
            lb,
            ub,
            c,
            sign: base.sign,
            row_scale,
            col_scale: base.col_scale.clone(),
            row_start,
            col_idx,
            row_vals,
        }
    }

    /// Unscale an internal primal vector (rows then columns) into
    /// `(activities, column values)`.
    pub fn unscale_primal(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let m = self.m;
        let act = (0..m).map(|i| x[i] / self.row_scale[i]).collect();
        let col = (0..self.n).map(|j| x[m + j] * self.col_scale[j]).collect();
        (act, col)
    }

    /// Unscale internal reduced costs (rows then columns) into
    /// `(row duals, column reduced costs)`, in the model's objective sense.
    pub fn unscale_dual(&self, d: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let m = self.m;
        let duals = (0..m).map(|i| self.sign * d[i] * self.row_scale[i]).collect();
        let rc = (0..self.n).map(|j| self.sign * d[m + j] / self.col_scale[j]).collect();
        (duals, rc)
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// For any `2x2` CSC matrix with 2 non-zeros in arbitrary `(row, col)`
    /// positions (covering empty rows, empty columns, and shared rows/columns),
    /// `build_rows` produces a valid CSR transpose: `row_start` is monotone,
    /// `row_start[m] == nnz`, and every `(i, j, v)` entry matches between CSC
    /// and CSR.
    #[kani::proof]
    #[kani::unwind(4)]
    fn build_rows_matches_csc_transpose() {
        const M: usize = 2;
        const N: usize = 2;
        const NNZ: usize = 2;

        let col1_start: usize = kani::any();
        let r0: usize = kani::any();
        let r1: usize = kani::any();
        kani::assume(col1_start <= NNZ && r0 < M && r1 < M);
        // Distinct rows within the same column (valid CSC invariant).
        kani::assume((col1_start == 1) || (r0 != r1));

        let mut data = LpData {
            m: M,
            n: N,
            col_start: vec![0, col1_start, NNZ],
            row_idx: vec![r0, r1],
            vals: vec![1.0, 2.0],
            lb: Vec::new(),
            ub: Vec::new(),
            c: Vec::new(),
            sign: 1.0,
            row_scale: Vec::new(),
            col_scale: Vec::new(),
            row_start: Vec::new(),
            col_idx: Vec::new(),
            row_vals: Vec::new(),
        };

        data.build_rows();

        assert_eq!(data.row_start.len(), M + 1);
        assert_eq!(data.row_start[0], 0);
        assert_eq!(data.row_start[M], NNZ);
        assert_eq!(data.col_idx.len(), NNZ);
        assert_eq!(data.row_vals.len(), NNZ);

        let j0 = if col1_start == 0 { 1 } else { 0 };
        let j1 = if col1_start <= 1 { 1 } else { 0 };

        let check = |i: usize, j: usize, v: f64| {
            let s = data.row_start[i];
            let e = data.row_start[i + 1];
            assert!(s <= e && e <= NNZ);
            let mut found = false;
            for q in s..e {
                if data.col_idx[q] == j {
                    assert_eq!(data.row_vals[q].to_bits(), v.to_bits());
                    found = true;
                }
            }
            assert!(found);
        };
        check(r0, j0, 1.0);
        check(r1, j1, 2.0);
    }
}

#[test]
fn scaling_preserves_subnormal_sides() {
    let mut p = Problem::new(Sense::Minimize);
    let x = p.add_var(.., 1.);
    let y = p.add_var(.., 1.);
    let tiny = f64::from_bits(1);
    p.add_constr(1024. * x, ..=tiny);
    p.add_constr(y, ..=1.);
    let d = LpData::from_model_scaled(&p);
    assert_eq!(d.ub[0] / d.row_scale[0], tiny);
}

#[test]
fn scaling_keeps_tiny_entries_without_magnifying_an_entire_column() {
    let mut p = Problem::new(Sense::Minimize);
    let x = p.add_var(.., 1.);
    let y = p.add_var(.., 1.);
    let tiny = f64::EPSILON;
    p.add_constr(x + tiny * y, ..=1.);
    p.add_constr(1024. * x + y, ..=1.);
    let d = LpData::from_model_scaled(&p);
    assert_eq!(d.vals.len(), 4);
    assert_eq!(d.vals[d.col_start[1]] / (d.row_scale[0] * d.col_scale[1]), tiny);
    assert!(d.col_scale[1] <= 1024.);
}
