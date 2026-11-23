//! Factorization kernel: singleton passes, Markowitz search with threshold
//! partial pivoting on the nucleus, and a dense LU for a dense remainder.
//!
//! The active submatrix is held column-wise with values (`ac`) and row-wise
//! as a pattern only (`ar`). Pivots are accepted when they satisfy the
//! column-wise threshold test `|a_rc| >= u * max_i |a_ic|`, which bounds the
//! L multipliers by `1/u`. The Markowitz search follows Suhl & Suhl: lines
//! are scanned in order of increasing count (columns of count k, then rows of
//! count k), and the search stops after `search_limit` lines once a candidate
//! is known, or as soon as no unscanned line can beat the best cost.
//!
//! Output: the pivot sequence (`piv_row`, `piv_col`, `piv_val`), the rows of
//! U in basis-position column space (`ut_*`, one row per pivot, diagonal
//! excluded), column etas of L appended to an [`LStore`], and the dependent
//! columns / unpivoted rows (`bad`, `free`).

use super::pool::Pool;
use super::{LStore, LuParams, NONE};

#[derive(Debug, Default, Clone)]
pub(super) struct FactorWork {
    ac: Pool,
    ar: Pool,
    // static row-wise copy of the input (CSR) and live counts, used by the
    // singleton passes, which delete rows/columns lazily
    rs_start: Vec<usize>,
    rs_col: Vec<u32>,
    rs_val: Vec<f64>,
    ccnt: Vec<usize>,
    rcnt: Vec<usize>,
    col_alive: Vec<bool>,
    row_alive: Vec<bool>,
    pub(super) is_bad: Vec<bool>,
    colmax: Vec<f64>,
    ctol: Vec<f64>,
    // count lists (doubly linked, keyed by active count)
    ch: Vec<usize>,
    cn: Vec<usize>,
    cp: Vec<usize>,
    clink: Vec<usize>,
    rh: Vec<usize>,
    rn: Vec<usize>,
    rp: Vec<usize>,
    rlink: Vec<usize>,
    // work arrays
    wl: Vec<f64>,
    lmark: Vec<bool>,
    vis: Vec<u32>,
    stamp: u32,
    wpos: Vec<usize>,
    lrows: Vec<usize>,
    rcols: Vec<usize>,
    queue: Vec<usize>,
    dense: Vec<f64>,
    ncols_alive: usize,
    nrows_alive: usize,
    active_nnz: usize,
    // outputs
    pub(super) piv_row: Vec<usize>,
    pub(super) piv_col: Vec<usize>,
    pub(super) piv_val: Vec<f64>,
    pub(super) ut_start: Vec<usize>,
    pub(super) ut_col: Vec<u32>,
    pub(super) ut_val: Vec<f64>,
    pub(super) bad: Vec<usize>,
    pub(super) free: Vec<usize>,
    /// Work of the last factorization beyond reading the basis: entries
    /// touched by sparse eliminations, and dense-phase operations (much
    /// cheaper each).
    pub(super) ops: usize,
    pub(super) dense_ops: usize,
}

fn reset<T: Clone>(v: &mut Vec<T>, n: usize, x: T) {
    v.clear();
    v.resize(n, x);
}

impl FactorWork {
    pub(super) fn run(&mut self, prm: &LuParams, m: usize, cs: &[usize], ri: &[usize], vs: &[f64], l: &mut LStore) {
        self.init(prm, m, cs, ri, vs);
        self.column_singletons();
        self.row_singletons(prm, l);
        self.setup_nucleus();
        self.markowitz(prm, l);
        self.ut_start.push(self.ut_col.len());
        for &c in &self.bad {
            self.is_bad[c] = true;
        }
        debug_assert_eq!(self.bad.len(), self.free.len());
    }

    fn init(&mut self, prm: &LuParams, m: usize, cs: &[usize], ri: &[usize], vs: &[f64]) {
        reset(&mut self.col_alive, m, true);
        reset(&mut self.row_alive, m, true);
        reset(&mut self.is_bad, m, false);
        reset(&mut self.colmax, m, 0.0);
        reset(&mut self.ctol, m, 0.0);
        reset(&mut self.clink, m, NONE);
        reset(&mut self.rlink, m, NONE);
        reset(&mut self.cn, m, NONE);
        reset(&mut self.cp, m, NONE);
        reset(&mut self.rn, m, NONE);
        reset(&mut self.rp, m, NONE);
        reset(&mut self.ch, m + 2, NONE);
        reset(&mut self.rh, m + 2, NONE);
        reset(&mut self.wl, m, 0.0);
        reset(&mut self.lmark, m, false);
        reset(&mut self.vis, m, 0);
        self.stamp = 0;
        reset(&mut self.wpos, m, NONE);
        self.piv_row.clear();
        self.piv_col.clear();
        self.piv_val.clear();
        self.ut_start.clear();
        self.ut_col.clear();
        self.ut_val.clear();
        self.bad.clear();
        self.free.clear();
        self.ncols_alive = m;
        self.nrows_alive = m;
        self.ops = 0;
        self.dense_ops = 0;

        // active columns, merging duplicate entries and dropping zeros
        self.ac.reset(m, true);
        let mut nnz = 0;
        for c in 0..m {
            let (s, e) = (cs[c], cs[c + 1]);
            self.ac.alloc(c, e - s);
            let mut dup = false;
            for k in s..e {
                let v = vs[k];
                if v == 0.0 {
                    continue;
                }
                let i = ri[k];
                assert!(i < m, "row index {i} out of range (m = {m})");
                let w = self.wpos[i];
                if w != NONE {
                    self.ac.val[w] += v;
                    dup = true;
                } else {
                    self.wpos[i] = self.ac.start[c] + self.ac.len[c];
                    self.ac.push(c, i, v);
                }
            }
            for p in self.ac.range(c) {
                self.wpos[self.ac.idx[p] as usize] = NONE;
            }
            if dup {
                let mut p = self.ac.start[c];
                while p < self.ac.start[c] + self.ac.len[c] {
                    if self.ac.val[p] == 0.0 {
                        self.ac.remove_at(c, p);
                    } else {
                        p += 1;
                    }
                }
            }
            let cmax = self.ac.val[self.ac.range(c)].iter().fold(0.0f64, |a, v| a.max(v.abs()));
            self.colmax[c] = cmax;
            self.ctol[c] = prm.pivot_tol * cmax.max(1.0);
            nnz += self.ac.len[c];
        }
        self.active_nnz = nnz;

        // static row-wise copy with values, and counts
        reset(&mut self.rs_start, m + 1, 0);
        for c in 0..m {
            for p in self.ac.range(c) {
                self.rs_start[self.ac.idx[p] as usize + 1] += 1;
            }
        }
        for r in 0..m {
            self.rs_start[r + 1] += self.rs_start[r];
        }
        reset(&mut self.rs_col, nnz, 0);
        reset(&mut self.rs_val, nnz, 0.0);
        reset(&mut self.rcnt, m, 0);
        for c in 0..m {
            for p in self.ac.range(c) {
                let r = self.ac.idx[p] as usize;
                let q = self.rs_start[r] + self.rcnt[r];
                self.rs_col[q] = c as u32;
                self.rs_val[q] = self.ac.val[p];
                self.rcnt[r] += 1;
            }
        }
        self.ccnt.clear();
        self.ccnt.extend_from_slice(&self.ac.len);
    }

    #[inline]
    fn record_pivot(&mut self, r: usize, c: usize, v: f64) {
        self.piv_row.push(r);
        self.piv_col.push(c);
        self.piv_val.push(v);
        self.ut_start.push(self.ut_col.len());
        self.row_alive[r] = false;
        self.col_alive[c] = false;
        self.nrows_alive -= 1;
        self.ncols_alive -= 1;
    }

    fn col_max(&mut self, c: usize) -> f64 {
        if self.colmax[c] < 0.0 {
            let r = self.ac.range(c);
            self.colmax[c] = self.ac.val[r].iter().fold(0.0f64, |a, v| a.max(v.abs()));
        }
        self.colmax[c]
    }

    /// Column singletons: a column with one live entry pivots without any
    /// elimination (no L column); the live part of its row becomes a row of U.
    /// Rows and columns are deleted lazily (counts only).
    fn column_singletons(&mut self) {
        let m = self.col_alive.len();
        let mut queue = std::mem::take(&mut self.queue);
        queue.clear();
        queue.extend((0..m).filter(|&c| self.ccnt[c] == 1));
        while let Some(c) = queue.pop() {
            if !self.col_alive[c] || self.ccnt[c] != 1 {
                continue;
            }
            let Some(p) = self.ac.range(c).find(|&p| self.row_alive[self.ac.idx[p] as usize]) else {
                continue;
            };
            let r = self.ac.idx[p] as usize;
            let a = self.ac.val[p];
            if a.abs() <= self.ctol[c] {
                continue;
            }
            self.record_pivot(r, c, a);
            for t in self.rs_start[r]..self.rs_start[r + 1] {
                let j = self.rs_col[t] as usize;
                if !self.col_alive[j] {
                    continue;
                }
                self.ut_col.push(j as u32);
                self.ut_val.push(self.rs_val[t]);
                self.ccnt[j] -= 1;
                if self.ccnt[j] == 1 {
                    queue.push(j);
                }
            }
        }
        self.queue = queue;
    }

    /// Row singletons: a row with one live entry pivots; the live rest of its
    /// column becomes an L column, and no fill occurs.
    fn row_singletons(&mut self, prm: &LuParams, l: &mut LStore) {
        let m = self.row_alive.len();
        let mut queue = std::mem::take(&mut self.queue);
        queue.clear();
        queue.extend((0..m).filter(|&r| self.row_alive[r] && self.rcnt[r] == 1));
        while let Some(r) = queue.pop() {
            if !self.row_alive[r] || self.rcnt[r] != 1 {
                continue;
            }
            let (rs, re) = (self.rs_start[r], self.rs_start[r + 1]);
            let Some(t) = (rs..re).find(|&t| self.col_alive[self.rs_col[t] as usize]) else {
                continue;
            };
            let c = self.rs_col[t] as usize;
            let a = self.rs_val[t];
            let mut cmax = 0.0f64;
            for p in self.ac.range(c) {
                if self.row_alive[self.ac.idx[p] as usize] {
                    cmax = cmax.max(self.ac.val[p].abs());
                }
            }
            if a.abs() <= self.ctol[c] || a.abs() < prm.threshold * cmax {
                continue;
            }
            self.record_pivot(r, c, a);
            let inv = 1.0 / a;
            for p in self.ac.range(c) {
                let i = self.ac.idx[p] as usize;
                if !self.row_alive[i] {
                    continue;
                }
                l.idx.push(i as u32);
                l.val.push(self.ac.val[p] * inv);
                self.rcnt[i] -= 1;
                if self.rcnt[i] == 1 {
                    queue.push(i);
                }
            }
            l.close(r);
        }
        self.queue = queue;
    }

    /// Drop deleted rows from the live columns and build the row patterns of
    /// the remaining active submatrix.
    fn setup_nucleus(&mut self) {
        let m = self.col_alive.len();
        self.ar.reset(m, false);
        let mut nnz = 0;
        for c in 0..m {
            if !self.col_alive[c] {
                self.ac.clear(c);
                continue;
            }
            let mut p = self.ac.start[c];
            while p < self.ac.start[c] + self.ac.len[c] {
                if self.row_alive[self.ac.idx[p] as usize] {
                    p += 1;
                } else {
                    self.ac.remove_at(c, p);
                }
            }
            self.colmax[c] = -1.0;
            nnz += self.ac.len[c];
        }
        self.active_nnz = nnz;
        self.rcnt.fill(0);
        for c in 0..m {
            for p in self.ac.range(c) {
                self.rcnt[self.ac.idx[p] as usize] += 1;
            }
        }
        for r in 0..m {
            if self.row_alive[r] {
                self.ar.alloc(r, self.rcnt[r]);
            }
        }
        for c in 0..m {
            for p in self.ac.range(c) {
                self.ar.push(self.ac.idx[p] as usize, c, 0.0);
            }
        }
    }

    // ---- count lists ----

    fn link_col(&mut self, c: usize) {
        let k = self.ac.len[c];
        self.clink[c] = k;
        self.cp[c] = NONE;
        let h = self.ch[k];
        self.cn[c] = h;
        if h != NONE {
            self.cp[h] = c;
        }
        self.ch[k] = c;
    }

    fn unlink_col(&mut self, c: usize) {
        let k = self.clink[c];
        if k == NONE {
            return;
        }
        let (p, n) = (self.cp[c], self.cn[c]);
        if p != NONE {
            self.cn[p] = n;
        } else {
            self.ch[k] = n;
        }
        if n != NONE {
            self.cp[n] = p;
        }
        self.clink[c] = NONE;
    }

    fn link_row(&mut self, r: usize) {
        let k = self.ar.len[r];
        self.rlink[r] = k;
        self.rp[r] = NONE;
        let h = self.rh[k];
        self.rn[r] = h;
        if h != NONE {
            self.rp[h] = r;
        }
        self.rh[k] = r;
    }

    fn unlink_row(&mut self, r: usize) {
        let k = self.rlink[r];
        if k == NONE {
            return;
        }
        let (p, n) = (self.rp[r], self.rn[r]);
        if p != NONE {
            self.rn[p] = n;
        } else {
            self.rh[k] = n;
        }
        if n != NONE {
            self.rp[n] = p;
        }
        self.rlink[r] = NONE;
    }

    /// Re-file column `c` under its current count; an empty column is dependent.
    fn refresh_col(&mut self, c: usize) {
        if !self.col_alive[c] {
            return;
        }
        self.unlink_col(c);
        if self.ac.len[c] == 0 {
            self.col_alive[c] = false;
            self.ncols_alive -= 1;
            self.bad.push(c);
        } else {
            self.link_col(c);
        }
    }

    /// Re-file row `r` under its current count; an empty row is left without a pivot.
    fn refresh_row(&mut self, r: usize) {
        if !self.row_alive[r] {
            return;
        }
        self.unlink_row(r);
        if self.ar.len[r] == 0 {
            self.row_alive[r] = false;
            self.nrows_alive -= 1;
            self.free.push(r);
        } else {
            self.link_row(r);
        }
    }

    /// Declare an (numerically) zero column dependent and remove it.
    fn drop_column(&mut self, c: usize) {
        self.unlink_col(c);
        self.col_alive[c] = false;
        self.ncols_alive -= 1;
        self.bad.push(c);
        self.active_nnz -= self.ac.len[c];
        for t in self.ac.range(c) {
            let i = self.ac.idx[t] as usize;
            self.ar.remove_idx(i, c);
            self.refresh_row(i);
        }
        self.ac.clear(c);
    }

    // ---- Markowitz phase ----

    fn markowitz(&mut self, prm: &LuParams, l: &mut LStore) {
        let m = self.col_alive.len();
        for c in 0..m {
            if self.col_alive[c] {
                self.refresh_col(c);
            }
        }
        for r in 0..m {
            if self.row_alive[r] {
                self.refresh_row(r);
            }
        }
        while self.ncols_alive > 0 {
            if self.nrows_alive == 0 {
                // cannot happen: every live column has a live row; be safe
                for c in 0..m {
                    if self.col_alive[c] {
                        self.drop_column(c);
                    }
                }
                break;
            }
            let area = self.ncols_alive * self.nrows_alive;
            if area <= prm.dense_max && self.active_nnz as f64 >= prm.dense_ratio * area as f64 {
                self.dense_phase(prm, l);
                break;
            }
            if let Some((r, c)) = self.search(prm) {
                self.eliminate(prm, r, c, l);
            }
        }
        // rows that never received a pivot
        for r in 0..m {
            if self.row_alive[r] {
                self.row_alive[r] = false;
                self.nrows_alive -= 1;
                self.free.push(r);
            }
        }
    }

    /// Find a pivot `(row, col)`; `None` when a zero column was removed instead.
    fn search(&mut self, prm: &LuParams) -> Option<(usize, usize)> {
        let u = prm.threshold;
        let mut best: Option<(usize, usize)> = None;
        let mut best_cost = usize::MAX;
        let mut best_ratio = 0.0;
        let mut examined = 0;
        let kmax = self.ncols_alive.max(self.nrows_alive);
        for k in 1..=kmax {
            // columns with count k
            let mut c = self.ch[k];
            while c != NONE {
                let next = self.cn[c];
                let cmax = self.col_max(c);
                if cmax <= self.ctol[c] {
                    self.drop_column(c);
                    return None;
                }
                for t in self.ac.range(c) {
                    let a = self.ac.val[t].abs();
                    if a < u * cmax {
                        continue;
                    }
                    let i = self.ac.idx[t] as usize;
                    let cost = (self.ar.len[i] - 1) * (k - 1);
                    let ratio = a / cmax;
                    if cost < best_cost || (cost == best_cost && ratio > best_ratio) {
                        best = Some((i, c));
                        best_cost = cost;
                        best_ratio = ratio;
                    }
                }
                examined += 1;
                if best.is_some() && (examined >= prm.search_limit || best_cost <= (k - 1) * (k - 1)) {
                    return best;
                }
                c = next;
            }
            // rows with count k
            let mut r = self.rh[k];
            while r != NONE {
                let next = self.rn[r];
                for t in self.ar.range(r) {
                    let j = self.ar.idx[t] as usize;
                    let cmax = self.col_max(j);
                    if cmax <= self.ctol[j] {
                        continue;
                    }
                    let q = self.ac.find(j, r).expect("row/column pattern mismatch");
                    let a = self.ac.val[q].abs();
                    if a < u * cmax {
                        continue;
                    }
                    let cost = (k - 1) * (self.ac.len[j] - 1);
                    let ratio = a / cmax;
                    if cost < best_cost || (cost == best_cost && ratio > best_ratio) {
                        best = Some((r, j));
                        best_cost = cost;
                        best_ratio = ratio;
                    }
                }
                examined += 1;
                if best.is_some() && (examined >= prm.search_limit || best_cost <= (k - 1) * k) {
                    return best;
                }
                r = next;
            }
        }
        if best.is_none() {
            // every live column is numerically zero (the loop above would
            // otherwise have found its largest entry)
            let c = (0..self.col_alive.len()).find(|&c| self.col_alive[c]).unwrap();
            self.drop_column(c);
        }
        best
    }

    fn eliminate(&mut self, prm: &LuParams, r: usize, c: usize, l: &mut LStore) {
        let drop = prm.drop_tol;
        let mut lrows = std::mem::take(&mut self.lrows);
        let mut rcols = std::mem::take(&mut self.rcols);
        lrows.clear();
        rcols.clear();

        // pivot column -> L
        let mut a_piv = 0.0;
        for t in self.ac.range(c) {
            let i = self.ac.idx[t] as usize;
            if i == r {
                a_piv = self.ac.val[t];
            } else {
                lrows.push(i);
                self.wl[i] = self.ac.val[t];
            }
        }
        self.unlink_col(c);
        self.unlink_row(r);
        self.record_pivot(r, c, a_piv);
        self.active_nnz -= self.ac.len[c];
        self.ac.clear(c);
        let inv = 1.0 / a_piv;
        for &i in &lrows {
            let v = self.wl[i] * inv;
            self.wl[i] = v;
            self.lmark[i] = true;
            l.idx.push(i as u32);
            l.val.push(v);
            self.ar.remove_idx(i, c);
        }
        l.close(r);

        // pivot row -> U, and rank-one update of the affected columns
        for t in self.ar.range(r) {
            let j = self.ar.idx[t] as usize;
            if j != c {
                rcols.push(j);
            }
        }
        self.ar.clear(r);
        for &j in &rcols {
            let q = self.ac.find(j, r).expect("row/column pattern mismatch");
            let urj = self.ac.val[q];
            self.ac.remove_at(j, q);
            self.active_nnz -= 1;
            self.ut_col.push(j as u32);
            self.ut_val.push(urj);
            if !lrows.is_empty() {
                self.ops += self.ac.len[j] + lrows.len();
                self.stamp = self.stamp.wrapping_add(1);
                if self.stamp == 0 {
                    self.vis.fill(0);
                    self.stamp = 1;
                }
                let stamp = self.stamp;
                let mut p = self.ac.start[j];
                let mut end = p + self.ac.len[j];
                let mut nvis = 0;
                while p < end {
                    let i = self.ac.idx[p] as usize;
                    if self.lmark[i] {
                        self.vis[i] = stamp;
                        nvis += 1;
                        let nv = self.ac.val[p] - self.wl[i] * urj;
                        if nv.abs() <= drop {
                            self.ac.remove_at(j, p);
                            end -= 1;
                            self.ar.remove_idx(i, j);
                            self.active_nnz -= 1;
                            continue;
                        }
                        self.ac.val[p] = nv;
                    }
                    p += 1;
                }
                let nfill = lrows.len() - nvis;
                if nfill > 0 {
                    self.ac.ensure(j, nfill);
                    for &i in &lrows {
                        if self.vis[i] == stamp {
                            continue;
                        }
                        let nv = -self.wl[i] * urj;
                        if nv.abs() <= drop {
                            continue;
                        }
                        self.ac.push(j, i, nv);
                        self.ar.ensure(i, 1);
                        self.ar.push(i, j, 0.0);
                        self.active_nnz += 1;
                    }
                }
            }
            self.colmax[j] = -1.0;
            self.refresh_col(j);
        }
        for &i in &lrows {
            self.lmark[i] = false;
            self.refresh_row(i);
        }
        self.lrows = lrows;
        self.rcols = rcols;
    }

    /// Dense LU with partial pivoting on the remaining active submatrix.
    /// Uses right-looking panel blocking (`NB = 64`) with `gemm::gemm` for
    /// trailing Schur-complement updates when the dense core is large enough.
    fn dense_phase(&mut self, prm: &LuParams, l: &mut LStore) {
        let drop = prm.drop_tol;
        let m = self.col_alive.len();
        let mut rows = std::mem::take(&mut self.lrows);
        let mut cols = std::mem::take(&mut self.rcols);
        rows.clear();
        cols.clear();
        rows.extend((0..m).filter(|&r| self.row_alive[r]));
        cols.extend((0..m).filter(|&c| self.col_alive[c]));
        let (nr, nc) = (rows.len(), cols.len());
        let mut d = std::mem::take(&mut self.dense);
        reset(&mut d, nr * nc, 0.0);
        for (ii, &r) in rows.iter().enumerate() {
            self.wpos[r] = ii;
        }
        for (jj, &c) in cols.iter().enumerate() {
            for t in self.ac.range(c) {
                d[jj * nr + self.wpos[self.ac.idx[t] as usize]] = self.ac.val[t];
            }
            self.ac.clear(c);
        }
        for &r in &rows {
            self.wpos[r] = NONE;
            self.ar.clear(r);
            self.unlink_row(r);
        }
        let mut np = 0;
        const NB: usize = 64;
        if nr.min(nc) < NB {
            for jj in 0..nc {
                let c = cols[jj];
                self.unlink_col(c);
                let (left, right) = d.split_at_mut((jj + 1) * nr);
                let col = &mut left[jj * nr..];
                let mut bi = NONE;
                let mut bv = 0.0;
                for (ii, &v) in col.iter().enumerate().skip(np) {
                    if v.abs() > bv {
                        bv = v.abs();
                        bi = ii;
                    }
                }
                if bi == NONE || bv <= self.ctol[c] {
                    self.col_alive[c] = false;
                    self.ncols_alive -= 1;
                    self.bad.push(c);
                    continue;
                }
                if bi != np {
                    col.swap(np, bi);
                    for ck in right.chunks_exact_mut(nr) {
                        ck.swap(np, bi);
                    }
                    rows.swap(np, bi);
                }
                let piv = col[np];
                let r = rows[np];
                self.record_pivot(r, c, piv);
                let inv = 1.0 / piv;
                for ii in np + 1..nr {
                    let v = col[ii] * inv;
                    if v.abs() > drop {
                        col[ii] = v;
                        l.idx.push(rows[ii] as u32);
                        l.val.push(v);
                    } else {
                        col[ii] = 0.0;
                    }
                }
                l.close(r);
                self.dense_ops += (nc - jj) * (nr - np);
                let lcol = &col[np + 1..];
                for (k, ck) in right.chunks_exact_mut(nr).enumerate() {
                    let f = ck[np];
                    if f.abs() <= drop {
                        continue;
                    }
                    self.ut_col.push(cols[jj + 1 + k] as u32);
                    self.ut_val.push(f);
                    for (x, &lv) in ck[np + 1..].iter_mut().zip(lcol) {
                        *x -= lv * f;
                    }
                }
                np += 1;
            }
        } else {
            // Right-looking panel-blocked LU with `gemm::gemm`.
            let mut panel_pivs: Vec<(usize, usize, f64, usize)> = Vec::with_capacity(NB);
            let mut l_pack: Vec<f64> = Vec::new();
            let mut jj_start = 0;
            while jj_start < nc {
                let jj_end = (jj_start + NB).min(nc);
                let np_start = np;
                panel_pivs.clear();
                for jj in jj_start..jj_end {
                    let c = cols[jj];
                    self.unlink_col(c);
                    let mut bi = NONE;
                    let mut bv = 0.0;
                    let col_off = jj * nr;
                    for ii in np..nr {
                        let a = d[col_off + ii].abs();
                        if a > bv {
                            bv = a;
                            bi = ii;
                        }
                    }
                    if bi == NONE || bv <= self.ctol[c] {
                        self.col_alive[c] = false;
                        self.ncols_alive -= 1;
                        self.bad.push(c);
                        continue;
                    }
                    if bi != np {
                        // Swap rows `np` and `bi` in already-factored panel L
                        // columns and in all remaining columns `jj..nc`.
                        for &(_, _, _, p_jj) in &panel_pivs {
                            d.swap(p_jj * nr + np, p_jj * nr + bi);
                        }
                        for kk in jj..nc {
                            d.swap(kk * nr + np, kk * nr + bi);
                        }
                        rows.swap(np, bi);
                    }
                    let piv = d[col_off + np];
                    let r = rows[np];
                    let inv = 1.0 / piv;
                    for ii in np + 1..nr {
                        let v = d[col_off + ii] * inv;
                        if v.abs() > drop {
                            d[col_off + ii] = v;
                            l.idx.push(rows[ii] as u32);
                            l.val.push(v);
                        } else {
                            d[col_off + ii] = 0.0;
                        }
                    }
                    l.close(r);
                    self.dense_ops += (nc - jj) * (nr - np);
                    // Update remaining columns within the panel.
                    if jj + 1 < jj_end {
                        let (left, right) = d.split_at_mut((jj + 1) * nr);
                        let lcol = &left[col_off + np + 1..col_off + nr];
                        let panel_rem = jj_end - (jj + 1);
                        for ck in right[..panel_rem * nr].chunks_exact_mut(nr) {
                            let f = ck[np];
                            if f.abs() <= drop {
                                continue;
                            }
                            for (x, &lv) in ck[np + 1..].iter_mut().zip(lcol) {
                                *x -= lv * f;
                            }
                        }
                    }
                    panel_pivs.push((r, c, piv, jj));
                    np += 1;
                }
                let kb = panel_pivs.len();
                let n_trail = nc - jj_end;
                if kb > 0 && n_trail > 0 {
                    // Triangular solve U_12 <- L_11^{-1} A_12 on rows `np_start..np`.
                    for kk in jj_end..nc {
                        let koff = kk * nr;
                        for (p_idx, &(_, _, _, p_jj)) in panel_pivs.iter().enumerate() {
                            let f = d[koff + np_start + p_idx];
                            if f.abs() <= drop {
                                d[koff + np_start + p_idx] = 0.0;
                                continue;
                            }
                            let loff = p_jj * nr + np_start;
                            for q in (p_idx + 1)..kb {
                                d[koff + np_start + q] -= d[loff + q] * f;
                            }
                        }
                    }
                    // Trailing Schur complement update: A_22 -= L_21 * U_12.
                    let m_rem = nr - np;
                    if m_rem > 0 {
                        let contiguous = kb == jj_end - jj_start;
                        if !contiguous {
                            l_pack.clear();
                            l_pack.reserve(m_rem * kb);
                            for &(_, _, _, p_jj) in &panel_pivs {
                                l_pack.extend_from_slice(&d[p_jj * nr + np..p_jj * nr + nr]);
                            }
                        }
                        // Derive all pointers into `d` from a single mutable root
                        // so disjoint sub-blocks do not violate Stacked Borrows.
                        let base = d.as_mut_ptr();
                        let (l_ptr, l_cs) = if contiguous {
                            (unsafe { base.add(jj_start * nr + np) as *const f64 }, nr as isize)
                        } else {
                            (l_pack.as_ptr(), m_rem as isize)
                        };
                        let u_ptr = unsafe { base.add(jj_end * nr + np_start) as *const f64 };
                        let a_ptr = unsafe { base.add(jj_end * nr + np) };
                        // SAFETY:
                        // - `a_ptr` covers rows `np..nr`, cols `jj_end..nc` (stride `nr`).
                        // - `u_ptr` covers rows `np_start..np`, cols `jj_end..nc` (disjoint rows).
                        // - `l_ptr` covers either cols `jj_start..jj_end` (disjoint cols) or `l_pack`.
                        unsafe {
                            gemm::gemm(
                                m_rem,
                                n_trail,
                                kb,
                                a_ptr,
                                nr as isize,
                                1,
                                true,
                                l_ptr,
                                l_cs,
                                1,
                                u_ptr,
                                nr as isize,
                                1,
                                1.0f64,
                                -1.0f64,
                                false,
                                false,
                                false,
                                gemm::Parallelism::None,
                            );
                        }
                    }
                }
                // Record pivots and U rows for the panel in pivot order.
                for (p_idx, &(r, c, piv, p_jj)) in panel_pivs.iter().enumerate() {
                    let rp = np_start + p_idx;
                    self.record_pivot(r, c, piv);
                    for kk in (p_jj + 1)..nc {
                        let f = d[kk * nr + rp];
                        if f.abs() > drop {
                            self.ut_col.push(cols[kk] as u32);
                            self.ut_val.push(f);
                        }
                    }
                }
                jj_start = jj_end;
            }
        }
        for &r in &rows[np..] {
            self.row_alive[r] = false;
            self.nrows_alive -= 1;
            self.free.push(r);
        }
        self.active_nnz = 0;
        self.dense = d;
        self.lrows = rows;
        self.rcols = cols;
    }
}
