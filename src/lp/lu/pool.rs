//! Growable "sparse vector area": many variable-length lines (rows or
//! columns) packed into one pair of index/value arrays.
//!
//! Each line owns a contiguous region `start..start + cap` of which the first
//! `len` slots are used. A line that outgrows its region is moved to the end
//! of the pool (or extended in place when it already is the last region);
//! the abandoned region becomes garbage that is reclaimed by an occasional
//! compaction. Entry order within a line is not significant.

use std::ops::Range;

#[derive(Debug, Default, Clone)]
pub(super) struct Pool {
    start: Vec<usize>,
    len: Vec<usize>,
    cap: Vec<usize>,
    idx: Vec<u32>,
    val: Vec<f64>,
    has_val: bool,
    garbage: usize,
    order: Vec<usize>,
}

impl Pool {
    /// Reset to `nlines` empty lines with no storage.
    pub(super) fn reset(&mut self, nlines: usize, has_val: bool) {
        self.start.clear();
        self.start.resize(nlines, 0);
        self.len.clear();
        self.len.resize(nlines, 0);
        self.cap.clear();
        self.cap.resize(nlines, 0);
        self.idx.clear();
        self.val.clear();
        self.has_val = has_val;
        self.garbage = 0;
    }

    /// Give line `l` (which must be empty) a fresh region of `cap` slots.
    pub(super) fn alloc(&mut self, l: usize, cap: usize) {
        debug_assert_eq!(self.len[l], 0);
        self.garbage += self.cap[l];
        let s = self.idx.len();
        self.start[l] = s;
        self.cap[l] = cap;
        self.idx.resize(s + cap, 0);
        if self.has_val {
            self.val.resize(s + cap, 0.0);
        }
    }

    #[inline]
    fn range(&self, l: usize) -> Range<usize> {
        let s = self.start[l];
        s..s + self.len[l]
    }

    #[inline]
    pub(super) fn line_len(&self, l: usize) -> usize {
        self.len[l]
    }

    pub(super) fn copy_lens_into(&self, dst: &mut Vec<usize>) {
        dst.clear();
        dst.extend_from_slice(&self.len);
    }

    /// Load a column into empty line `c`, merging duplicates, dropping zeros,
    /// clearing `wpos`, and returning `max_i |v_i|`.
    pub(super) fn load_column(&mut self, c: usize, rows: &[usize], vals: &[f64], wpos: &mut [usize], m: usize) -> f64 {
        self.alloc(c, rows.len());
        let mut dup = false;
        for (&i, &v) in rows.iter().zip(vals) {
            if v == 0.0 {
                continue;
            }
            assert!(i < m, "row index {i} out of range (m = {m})");
            let w = wpos[i];
            if w != usize::MAX {
                self.val[w] += v;
                dup = true;
            } else {
                wpos[i] = self.start[c] + self.len[c];
                self.push(c, i, v);
            }
        }
        for p in self.range(c) {
            wpos[self.idx[p] as usize] = usize::MAX;
        }
        if dup {
            self.retain(c, |_, v| v != 0.0);
        }
        self.max_abs(c)
    }

    #[inline(always)]
    pub(super) fn for_each_idx(&self, l: usize, mut f: impl FnMut(usize)) {
        for &i in &self.idx[self.range(l)] {
            f(i as usize);
        }
    }

    #[inline(always)]
    pub(super) fn for_each(&self, l: usize, mut f: impl FnMut(usize, f64)) {
        let r = self.range(l);
        for (&i, &a) in self.idx[r.clone()].iter().zip(&self.val[r]) {
            f(i as usize, a);
        }
    }

    #[inline]
    pub(super) fn max_abs(&self, l: usize) -> f64 {
        self.val[self.range(l)].iter().fold(0.0f64, |a, v| a.max(v.abs()))
    }

    #[inline]
    pub(super) fn find_entry(&self, l: usize, mut pred: impl FnMut(usize) -> bool) -> Option<(usize, f64)> {
        let r = self.range(l);
        for (&i, &v) in self.idx[r.clone()].iter().zip(&self.val[r]) {
            let i = i as usize;
            if pred(i) {
                return Some((i, v));
            }
        }
        None
    }

    #[inline]
    pub(super) fn find_val(&self, l: usize, i: usize) -> Option<f64> {
        self.find(l, i).map(|p| self.val[p])
    }

    /// Find index `i` in line `l`, remove it, and return its value.
    #[inline]
    pub(super) fn take_val(&mut self, l: usize, i: usize) -> Option<f64> {
        let p = self.find(l, i)?;
        let v = self.val[p];
        self.remove_at(l, p);
        Some(v)
    }

    /// Keep only entries of line `l` satisfying `pred(idx, val)`.
    #[inline]
    pub(super) fn retain(&mut self, l: usize, mut pred: impl FnMut(usize, f64) -> bool) {
        let mut p = self.start[l];
        while p < self.start[l] + self.len[l] {
            let i = self.idx[p] as usize;
            let v = if self.has_val { self.val[p] } else { 0.0 };
            if pred(i, v) {
                p += 1;
            } else {
                self.remove_at(l, p);
            }
        }
    }

    /// Visit entries of line `l`, replacing each value with `Some(nv)` or
    /// removing the entry on `None`.
    #[inline]
    pub(super) fn update_entries(&mut self, l: usize, mut f: impl FnMut(usize, f64) -> Option<f64>) {
        let mut p = self.start[l];
        let mut end = p + self.len[l];
        while p < end {
            let i = self.idx[p] as usize;
            match f(i, self.val[p]) {
                Some(nv) => {
                    self.val[p] = nv;
                    p += 1;
                }
                None => {
                    self.remove_at(l, p);
                    end -= 1;
                }
            }
        }
    }

    /// Depth-first reach from `roots` through this pool's adjacency lists,
    /// writing reached nodes in postorder into `out`.
    #[inline]
    pub(super) fn reach(&self, roots: &[usize], mark: &mut [bool], stack: &mut Vec<(usize, usize, usize)>, out: &mut Vec<usize>) {
        super::reach(roots, |i| (self.start[i], self.start[i] + self.len[i]), &self.idx, mark, stack, out);
    }

    /// Solve step of a triangular factor stored as lines of this pool with
    /// diagonal `d`.
    #[inline(always)]
    pub(super) fn tri_visit(&self, j: usize, val: &mut [f64], out: &mut Vec<usize>, d: f64, drop: f64) {
        let xj = val[j] / d;
        if xj.abs() <= drop {
            val[j] = 0.0;
            return;
        }
        val[j] = xj;
        out.push(j);
        let r = self.range(j);
        for (&i, &a) in self.idx[r.clone()].iter().zip(&self.val[r]) {
            val[i as usize] -= a * xj;
        }
    }

    /// Make room for `extra` more entries in line `l`. May move the line (and
    /// compact the pool), so positions obtained earlier become invalid.
    #[inline]
    pub(super) fn ensure(&mut self, l: usize, extra: usize) {
        if self.len[l] + extra > self.cap[l] {
            self.grow(l, extra);
        }
    }

    #[cold]
    fn grow(&mut self, l: usize, extra: usize) {
        let need = self.len[l] + extra;
        let new_cap = need + need / 2 + 4;
        let s = self.start[l];
        if self.cap[l] > 0 && s + self.cap[l] == self.idx.len() {
            // last region: extend in place
            self.idx.resize(s + new_cap, 0);
            if self.has_val {
                self.val.resize(s + new_cap, 0.0);
            }
            self.cap[l] = new_cap;
            return;
        }
        if self.garbage > 4096 && self.garbage > self.idx.len() / 2 {
            self.compact();
        }
        let s = self.start[l];
        let n = self.len[l];
        let ns = self.idx.len();
        if n > 0 {
            self.idx.extend_from_within(s..s + n);
        }
        self.idx.resize(ns + new_cap, 0);
        if self.has_val {
            if n > 0 {
                self.val.extend_from_within(s..s + n);
            }
            self.val.resize(ns + new_cap, 0.0);
        }
        self.garbage += self.cap[l];
        self.start[l] = ns;
        self.cap[l] = new_cap;
    }

    /// Squeeze out garbage, keeping each line's capacity.
    fn compact(&mut self) {
        let mut order = std::mem::take(&mut self.order);
        order.clear();
        for l in 0..self.start.len() {
            if self.cap[l] > 0 {
                order.push(l);
            } else {
                self.start[l] = 0;
            }
        }
        order.sort_unstable_by_key(|&l| self.start[l]);
        let mut dst = 0;
        for &l in &order {
            let s = self.start[l];
            let c = self.cap[l];
            if s != dst {
                self.idx.copy_within(s..s + c, dst);
                if self.has_val {
                    self.val.copy_within(s..s + c, dst);
                }
                self.start[l] = dst;
            }
            dst += c;
        }
        self.idx.truncate(dst);
        if self.has_val {
            self.val.truncate(dst);
        }
        self.garbage = 0;
        self.order = order;
    }

    /// Append an entry; the caller must have ensured room.
    #[inline]
    pub(super) fn push(&mut self, l: usize, i: usize, v: f64) {
        debug_assert!(self.len[l] < self.cap[l]);
        let p = self.start[l] + self.len[l];
        self.idx[p] = i as u32;
        if self.has_val {
            self.val[p] = v;
        }
        self.len[l] += 1;
    }

    /// Remove the entry at absolute position `p` of line `l` (swap-remove).
    #[inline]
    fn remove_at(&mut self, l: usize, p: usize) {
        let last = self.start[l] + self.len[l] - 1;
        self.idx[p] = self.idx[last];
        if self.has_val {
            self.val[p] = self.val[last];
        }
        self.len[l] -= 1;
    }

    /// Absolute position of index `i` in line `l`.
    #[inline]
    fn find(&self, l: usize, i: usize) -> Option<usize> {
        let r = self.range(l);
        let s = r.start;
        self.idx[r].iter().position(|&x| x as usize == i).map(|p| s + p)
    }

    /// Remove index `i` from line `l` if present.
    #[inline]
    pub(super) fn remove_idx(&mut self, l: usize, i: usize) {
        if let Some(p) = self.find(l, i) {
            self.remove_at(l, p);
        }
    }

    #[inline]
    pub(super) fn clear(&mut self, l: usize) {
        self.garbage += self.cap[l];
        self.len[l] = 0;
        self.cap[l] = 0;
        self.start[l] = 0;
    }
}
