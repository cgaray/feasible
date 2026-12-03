//! Supernodal sparse Cholesky factorization `P M P^T = L L^T`.
//!
//! * ordering: approximate minimum degree ([`super::amd`]), followed by a
//!   postorder of the elimination tree (Liu, "The role of elimination trees
//!   in sparse factorization", SIAM J. Matrix Anal. Appl. 11, 1990);
//! * symbolic analysis: column counts from row subtrees, fundamental
//!   supernodes with relaxed amalgamation (Ashcraft & Grimes, "The influence
//!   of relaxed supernode partitions on the multifrontal method", ACM TOMS
//!   15, 1989);
//! * numeric factorization: left-looking supernode-supernode updates (Ng &
//!   Peyton, "Block sparse Cholesky algorithms on advanced uniprocessor
//!   computers", SIAM J. Sci. Comput. 14, 1993) with dense register-blocked
//!   kernels and blocked diagonal factorization;
//! * tiny pivots are replaced by a huge value, which effectively removes
//!   the corresponding direction (S. Wright, "Modified Cholesky
//!   factorizations in interior-point algorithms for linear programming",
//!   SIAM J. Optim. 9, 1999).

use super::amd::amd_abortable;

const NONE: usize = usize::MAX;
/// Panel width of the blocked dense factorization of a supernode.
const PANEL: usize = 48;
/// Replacement for rejected pivots.
const HUGE_PIVOT: f64 = 1e128;

/// Symbolic factorization.
#[derive(Debug, Clone)]
pub(crate) struct Symbolic {
    pub n: usize,
    /// `perm[k]` = original index of the `k`-th pivot.
    pub perm: Vec<usize>,
    /// Inverse of `perm`.
    pub iperm: Vec<usize>,
    /// Column range of each supernode (`ns + 1` entries).
    pub sn_start: Vec<usize>,
    /// Row structure of each supernode (permuted indices, sorted; the first
    /// rows are the supernode's own columns).
    pub rows_ptr: Vec<usize>,
    pub rows: Vec<usize>,
    /// Offset of each supernode's dense block in the value array.
    pub val_ptr: Vec<usize>,
    pub col_sn: Vec<usize>,
    /// Floating-point operations of one numeric factorization.
    pub flops: f64,
}

impl Symbolic {
    pub fn nnz(&self) -> usize {
        let mut s = 0;
        for j in 0..self.sn_start.len() - 1 {
            let nc = self.sn_start[j + 1] - self.sn_start[j];
            let nr = self.rows_ptr[j + 1] - self.rows_ptr[j];
            s += nc * nr - nc * (nc - 1) / 2;
        }
        s
    }

    /// Analyze the symmetric pattern given column-wise in original indices
    /// (both triangles, diagonal optional).
    #[cfg(test)]
    pub fn analyze(n: usize, ptr: &[usize], idx: &[usize]) -> Symbolic {
        Self::analyze_abortable(n, ptr, idx, &|| false).expect("non-abortable analyze")
    }

    pub fn analyze_abortable(n: usize, ptr: &[usize], idx: &[usize], stop: &dyn Fn() -> bool) -> Option<Symbolic> {
        let perm0 = amd_abortable(n, ptr, idx, stop)?;
        if stop() {
            return None;
        }
        Some(Self::analyze_with_order(n, ptr, idx, perm0))
    }

    pub fn analyze_with_order(n: usize, ptr: &[usize], idx: &[usize], perm0: Vec<usize>) -> Symbolic {
        let mut iperm0 = vec![0; n];
        for (k, &i) in perm0.iter().enumerate() {
            iperm0[i] = k;
        }
        // upper pattern in new indices: column j holds rows i < j
        let upper = |iperm: &[usize]| -> (Vec<usize>, Vec<usize>) {
            let mut cnt = vec![0usize; n + 1];
            for j in 0..n {
                for &i in &idx[ptr[j]..ptr[j + 1]] {
                    let (a, b) = (iperm[i], iperm[j]);
                    if a < b {
                        cnt[b + 1] += 1;
                    }
                }
            }
            for j in 0..n {
                cnt[j + 1] += cnt[j];
            }
            let mut pos = cnt.clone();
            let mut ri = vec![0; cnt[n]];
            for j in 0..n {
                for &i in &idx[ptr[j]..ptr[j + 1]] {
                    let (a, b) = (iperm[i], iperm[j]);
                    if a < b {
                        ri[pos[b]] = a;
                        pos[b] += 1;
                    }
                }
            }
            (cnt, ri)
        };
        let (up, ui) = upper(&iperm0);
        let parent0 = etree(n, &up, &ui);
        // postorder
        let post = postorder(n, &parent0);
        let perm: Vec<usize> = post.iter().map(|&k| perm0[k]).collect();
        let mut iperm = vec![0; n];
        for (k, &i) in perm.iter().enumerate() {
            iperm[i] = k;
        }
        let (up, ui) = upper(&iperm);
        let parent = etree(n, &up, &ui);
        // column counts (including the diagonal)
        let mut count = vec![1usize; n];
        let mut flag = vec![NONE; n];
        for i in 0..n {
            flag[i] = i;
            for &k in &ui[up[i]..up[i + 1]] {
                let mut t = k;
                while flag[t] != i {
                    count[t] += 1;
                    flag[t] = i;
                    t = parent[t];
                }
            }
        }
        // number of children
        let mut nchild = vec![0usize; n];
        for j in 0..n {
            if parent[j] != NONE {
                nchild[parent[j]] += 1;
            }
        }
        // fundamental supernodes
        let mut fstart = Vec::new();
        for j in 0..n {
            let merge = j > 0 && parent[j - 1] == j && count[j - 1] == count[j] + 1 && nchild[j] == 1;
            if !merge {
                fstart.push(j);
            }
        }
        fstart.push(n);
        let nf = fstart.len() - 1;
        // relaxed amalgamation
        let mut fsn = vec![0usize; n];
        for s in 0..nf {
            for j in fstart[s]..fstart[s + 1] {
                fsn[j] = s;
            }
        }
        let mut nc: Vec<usize> = (0..nf).map(|s| fstart[s + 1] - fstart[s]).collect();
        let mut nr: Vec<usize> = (0..nf).map(|s| count[fstart[s]]).collect();
        let mut zeros = vec![0usize; nf];
        let mut first: Vec<usize> = fstart[..nf].to_vec();
        let mut boundary = vec![false; n + 1];
        for &f in &fstart {
            boundary[f] = true;
        }
        // current group of each fundamental supernode: merges only happen
        // into the immediately following group, so track by group head index
        let mut group_of: Vec<usize> = (0..nf).collect();
        for s in 0..nf {
            let g = group_of[s];
            let last = first[g] + nc[g] - 1;
            let pcol = parent[last];
            if pcol == NONE {
                continue;
            }
            let ps = fsn[pcol];
            let pg = group_of[ps];
            if first[pg] != last + 1 {
                continue;
            }
            let ncm = nc[g] + nc[pg];
            let nrm = nc[g] + nr[pg];
            let extra = nc[g] * (nrm - nr[g]);
            let z = zeros[g] + zeros[pg] + extra;
            let total = ncm * nrm - ncm * (ncm - 1) / 2;
            let frac = z as f64 / total as f64;
            let ok = ncm <= 4 || (ncm <= 16 && frac < 0.8) || (ncm <= 48 && frac < 0.1) || frac < 0.05;
            if !ok {
                continue;
            }
            boundary[first[pg]] = false;
            first[pg] = first[g];
            nc[pg] = ncm;
            nr[pg] = nrm;
            zeros[pg] = z;
            group_of[s] = pg;
            // any earlier fundamental supernode pointing at g must move too
            // (lazily resolved below via the boundary array)
        }
        let mut sn_start = Vec::new();
        for j in 0..n {
            if boundary[j] {
                sn_start.push(j);
            }
        }
        sn_start.push(n);
        let ns = sn_start.len() - 1;
        let mut col_sn = vec![0usize; n];
        for s in 0..ns {
            for j in sn_start[s]..sn_start[s + 1] {
                col_sn[j] = s;
            }
        }
        // lower pattern by columns (transpose of upper)
        let mut lp_ = vec![0usize; n + 1];
        for &i in &ui {
            lp_[i + 1] += 1;
        }
        for j in 0..n {
            lp_[j + 1] += lp_[j];
        }
        let mut li = vec![0usize; ui.len()];
        {
            let mut pos = lp_.clone();
            for j in 0..n {
                for &i in &ui[up[j]..up[j + 1]] {
                    li[pos[i]] = j;
                    pos[i] += 1;
                }
            }
        }
        // children supernodes
        let mut child_head = vec![NONE; ns];
        let mut child_next = vec![NONE; ns];
        for s in 0..ns {
            let last = sn_start[s + 1] - 1;
            let p = parent[last];
            if p != NONE {
                let ps = col_sn[p];
                child_next[s] = child_head[ps];
                child_head[ps] = s;
            }
        }
        let mut rows_ptr = vec![0usize];
        let mut rows: Vec<usize> = Vec::new();
        let mut mark = vec![NONE; n];
        let mut buf = Vec::new();
        for s in 0..ns {
            let (f, l) = (sn_start[s], sn_start[s + 1]);
            buf.clear();
            for j in f..l {
                mark[j] = s;
                buf.push(j);
            }
            let nown = buf.len();
            for j in f..l {
                for &i in &li[lp_[j]..lp_[j + 1]] {
                    if i >= l && mark[i] != s {
                        mark[i] = s;
                        buf.push(i);
                    }
                }
            }
            let mut c = child_head[s];
            while c != NONE {
                for &i in &rows[rows_ptr[c]..rows_ptr[c + 1]] {
                    if i >= l && mark[i] != s {
                        mark[i] = s;
                        buf.push(i);
                    }
                }
                c = child_next[c];
            }
            buf[nown..].sort_unstable();
            rows.extend_from_slice(&buf);
            rows_ptr.push(rows.len());
        }
        let mut val_ptr = vec![0usize];
        let mut flops = 0.0;
        for s in 0..ns {
            let ncs = sn_start[s + 1] - sn_start[s];
            let nrs = rows_ptr[s + 1] - rows_ptr[s];
            val_ptr.push(val_ptr[s] + ncs * nrs);
            for c in 0..ncs {
                let below = (nrs - c - 1) as f64;
                flops += below * below + below;
            }
        }
        Symbolic { n, perm, iperm, sn_start, rows_ptr, rows, val_ptr, col_sn, flops }
    }
}

/// Elimination tree from the strictly upper pattern (column `j` lists rows `i < j`).
fn etree(n: usize, up: &[usize], ui: &[usize]) -> Vec<usize> {
    let mut parent = vec![NONE; n];
    let mut anc = vec![NONE; n];
    for j in 0..n {
        for &i in &ui[up[j]..up[j + 1]] {
            let mut r = i;
            while anc[r] != NONE && anc[r] != j {
                let t = anc[r];
                anc[r] = j;
                r = t;
            }
            if anc[r] == NONE {
                anc[r] = j;
                parent[r] = j;
            }
        }
    }
    parent
}

/// Postorder of a forest; returns `post[k]` = node visited `k`-th.
fn postorder(n: usize, parent: &[usize]) -> Vec<usize> {
    let mut head = vec![NONE; n];
    let mut next = vec![NONE; n];
    for j in (0..n).rev() {
        if parent[j] != NONE {
            next[j] = head[parent[j]];
            head[parent[j]] = j;
        }
    }
    let mut post = Vec::with_capacity(n);
    let mut stack = Vec::new();
    for r in 0..n {
        if parent[r] != NONE {
            continue;
        }
        stack.push(r);
        while let Some(&t) = stack.last() {
            let c = head[t];
            if c == NONE {
                stack.pop();
                post.push(t);
            } else {
                head[t] = next[c];
                stack.push(c);
            }
        }
    }
    post
}

/// Summary statistics of the symbolic Cholesky factor.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FactorStats {
    pub nnz: usize,
    pub supernodes: usize,
    pub flops: f64,
}

/// Numeric factor.
pub(crate) struct Factor {
    sym: Symbolic,
    pub val: Vec<f64>,
    /// Number of pivots replaced by [`HUGE_PIVOT`] in the last factorization.
    pub huge: usize,
    work: Vec<f64>,
    link_head: Vec<usize>,
    link_next: Vec<usize>,
    next_pos: Vec<usize>,
    relpos: Vec<usize>,
    tmp: Vec<f64>,
    diag0: Vec<f64>,
    threads: usize,
}

impl Factor {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn new(sym: Symbolic) -> Factor {
        Factor::with_threads(sym, resolve_threads(0))
    }

    pub fn with_threads(sym: Symbolic, threads: usize) -> Factor {
        let nv = *sym.val_ptr.last().unwrap();
        let n = sym.n;
        let ns = sym.sn_start.len().saturating_sub(1);
        Factor {
            sym,
            val: vec![0.0; nv],
            huge: 0,
            work: vec![0.0; n],
            link_head: vec![NONE; ns],
            link_next: vec![NONE; ns],
            next_pos: vec![0; ns],
            relpos: vec![0; n],
            tmp: Vec::new(),
            diag0: Vec::new(),
            threads: threads.max(1),
        }
    }

    pub fn stats(&self) -> FactorStats {
        FactorStats { nnz: self.sym.nnz(), supernodes: self.sym.sn_start.len() - 1, flops: self.sym.flops }
    }

    /// Factorize. `assemble(k, work)` must add column `k` (permuted index)
    /// of the matrix into `work` (permuted indices), touching only rows
    /// `>= k`. `pivot_tol` is the relative tolerance below which a pivot is
    /// replaced.
    #[cfg(test)]
    pub fn factorize(&mut self, assemble: &mut dyn FnMut(usize, &mut [f64]), pivot_tol: f64) {
        self.factorize_abortable(assemble, pivot_tol, &|| false);
    }

    /// As [`Self::factorize`], returning `false` promptly when `stop()` becomes true.
    pub fn factorize_abortable(
        &mut self,
        assemble: &mut dyn FnMut(usize, &mut [f64]),
        pivot_tol: f64,
        stop: &dyn Fn() -> bool,
    ) -> bool {
        let sym = &self.sym;
        let ns = sym.sn_start.len() - 1;
        self.link_head.fill(NONE);
        let link_head = &mut self.link_head;
        let link_next = &mut self.link_next;
        let next_pos = &mut self.next_pos;
        let relpos = &mut self.relpos;
        let tmp = &mut self.tmp;
        let diag0 = &mut self.diag0;
        let work = &mut self.work;
        let mut huge = 0;
        for s in 0..ns {
            if s.is_multiple_of(16) && stop() {
                return false;
            }
            let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
            let nc = l - f;
            let rows = &sym.rows[sym.rows_ptr[s]..sym.rows_ptr[s + 1]];
            let nr = rows.len();
            let (done, rest) = self.val.split_at_mut(sym.val_ptr[s]);
            let block = &mut rest[..nr * nc];
            // assemble
            diag0.clear();
            for c in 0..nc {
                assemble(f + c, work);
                let col = &mut block[c * nr..(c + 1) * nr];
                for r in 0..c {
                    col[r] = 0.0;
                }
                for r in c..nr {
                    let i = rows[r];
                    col[r] = work[i];
                    work[i] = 0.0;
                }
                diag0.push(col[c]);
            }
            for (r, &i) in rows.iter().enumerate() {
                relpos[i] = r;
            }
            // updates from descendant supernodes
            let mut k = link_head[s];
            link_head[s] = NONE;
            let mut upd = 0usize;
            while k != NONE {
                if upd.is_multiple_of(8) && stop() {
                    return false;
                }
                upd += 1;
                let knext = link_next[k];
                let rk = &sym.rows[sym.rows_ptr[k]..sym.rows_ptr[k + 1]];
                let nrk = rk.len();
                let nck = sym.sn_start[k + 1] - sym.sn_start[k];
                let p = next_pos[k];
                let mut q = 0;
                while p + q < nrk && rk[p + q] < l {
                    q += 1;
                }
                let mr = nrk - p;
                let lk = &done[sym.val_ptr[k]..sym.val_ptr[k] + nrk * nck];
                // Contiguous target: when descendant rows map to consecutive rows
                // of `s` and columns to consecutive columns, accumulate the GEMM
                // directly into `block` (no `tmp` zeroing or scatter pass).
                let r0 = relpos[rk[p]];
                let tc0 = rk[p] - f;
                if mr > 0 && q > 0 && relpos[rk[p + mr - 1]] - r0 == mr - 1 && rk[p + q - 1] - rk[p] == q - 1 {
                    gemm_nt_sub::<true>(
                        lk,
                        nrk,
                        p,
                        mr,
                        p,
                        q,
                        nck,
                        &mut block[tc0 * nr..(tc0 + q) * nr],
                        nr,
                        r0,
                        faer::Accum::Add,
                        self.threads,
                    );
                } else if mr > 0 && q > 0 {
                    if tmp.len() < mr * q {
                        tmp.resize(mr * q, 0.0);
                    }
                    gemm_nt_sub::<true>(lk, nrk, p, mr, p, q, nck, &mut tmp[..mr * q], mr, 0, faer::Accum::Replace, self.threads);
                    for c in 0..q {
                        let tc = rk[p + c] - f;
                        let dst = &mut block[tc * nr..(tc + 1) * nr];
                        let src = &tmp[c * mr..(c + 1) * mr];
                        for r in c..mr {
                            dst[relpos[rk[p + r]]] += src[r];
                        }
                    }
                }
                next_pos[k] = p + q;
                if p + q < nrk {
                    let t = sym.col_sn[rk[p + q]];
                    link_next[k] = link_head[t];
                    link_head[t] = k;
                }
                k = knext;
            }
            // dense factorization of the supernode
            huge += factor_block(block, nr, nc, diag0, pivot_tol, self.threads);
            if nr > nc {
                next_pos[s] = nc;
                let t = sym.col_sn[rows[nc]];
                link_next[s] = link_head[t];
                link_head[t] = s;
            }
        }
        self.huge = huge;
        true
    }

    /// Solve `M x = b` in place (original indexing); `tmp` has length `n`.
    #[allow(dead_code)]
    pub fn solve(&self, x: &mut [f64], tmp: &mut [f64]) {
        let sym = &self.sym;
        for k in 0..sym.n {
            tmp[k] = x[sym.perm[k]];
        }
        self.forward(tmp);
        self.backward(tmp);
        for k in 0..sym.n {
            x[sym.perm[k]] = tmp[k];
        }
    }

    /// `y <- L^{-1} y` (permuted indexing).
    pub fn forward(&self, y: &mut [f64]) {
        let sym = &self.sym;
        let ns = sym.sn_start.len() - 1;
        let mut t: Vec<f64> = Vec::new();
        for s in 0..ns {
            let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
            let nc = l - f;
            let rows = &sym.rows[sym.rows_ptr[s]..sym.rows_ptr[s + 1]];
            let nr = rows.len();
            let block = &self.val[sym.val_ptr[s]..sym.val_ptr[s] + nr * nc];
            if nc >= 32 && nr > nc {
                // Solve dense `nc x nc` lower-triangular diagonal block in L1.
                for c in 0..nc {
                    let col = &block[c * nr..(c + 1) * nr];
                    let v = y[f + c] / col[c];
                    y[f + c] = v;
                    if v != 0.0 {
                        crate::simd::axpy_sub(&mut y[f + c + 1..f + nc], v, &col[c + 1..nc]);
                    }
                }
                // Contiguous GEMV `t = L_bot * y[f..f+nc]`, then one scatter pass.
                let mb = nr - nc;
                if t.len() < mb {
                    t.resize(mb, 0.0);
                }
                let l_bot = faer::MatRef::from_column_major_slice(block, nr, nc).subrows(nc, mb);
                let x_vec = faer::MatRef::from_column_major_slice(&y[f..f + nc], nc, 1);
                let t_vec = faer::MatMut::from_column_major_slice_mut(&mut t[..mb], mb, 1);
                faer::linalg::matmul::matmul(t_vec, faer::Accum::Replace, l_bot, x_vec, 1.0f64, faer::Par::Seq);
                for (r, &row) in rows[nc..nr].iter().enumerate() {
                    y[row] -= t[r];
                }
            } else {
                for c in 0..nc {
                    let col = &block[c * nr..(c + 1) * nr];
                    let v = y[f + c] / col[c];
                    y[f + c] = v;
                    if v != 0.0 {
                        crate::simd::axpy_sub(&mut y[f + c + 1..f + nc], v, &col[c + 1..nc]);
                        for r in nc..nr {
                            y[rows[r]] -= col[r] * v;
                        }
                    }
                }
            }
        }
    }

    /// `y <- L^{-T} y` (permuted indexing).
    pub fn backward(&self, y: &mut [f64]) {
        let sym = &self.sym;
        let ns = sym.sn_start.len() - 1;
        let mut t: Vec<f64> = Vec::new();
        for s in (0..ns).rev() {
            let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
            let nc = l - f;
            let rows = &sym.rows[sym.rows_ptr[s]..sym.rows_ptr[s + 1]];
            let nr = rows.len();
            let block = &self.val[sym.val_ptr[s]..sym.val_ptr[s] + nr * nc];
            if nc >= 32 && nr > nc {
                // One gather pass + contiguous GEMV `y[f..f+nc] -= L_bot^T * t`.
                let mb = nr - nc;
                if t.len() < mb {
                    t.resize(mb, 0.0);
                }
                for (r, &row) in rows[nc..nr].iter().enumerate() {
                    t[r] = y[row];
                }
                let l_bot_t = faer::MatRef::from_column_major_slice(block, nr, nc).subrows(nc, mb).transpose();
                let t_vec = faer::MatRef::from_column_major_slice(&t[..mb], mb, 1);
                let y_vec = faer::MatMut::from_column_major_slice_mut(&mut y[f..f + nc], nc, 1);
                faer::linalg::matmul::matmul(y_vec, faer::Accum::Add, l_bot_t, t_vec, -1.0f64, faer::Par::Seq);
                for c in (0..nc).rev() {
                    let col = &block[c * nr..(c + 1) * nr];
                    let v = y[f + c] - crate::simd::dot(&col[c + 1..nc], &y[f + c + 1..f + nc]);
                    y[f + c] = v / col[c];
                }
            } else {
                for c in (0..nc).rev() {
                    let col = &block[c * nr..(c + 1) * nr];
                    let mut v = y[f + c] - crate::simd::dot(&col[c + 1..nc], &y[f + c + 1..f + nc]);
                    v -= crate::simd::sparse_dot_usize(&col[nc..nr], &rows[nc..nr], y);
                    y[f + c] = v / col[c];
                }
            }
        }
    }
}

/// Factor a supernode block (`nr x nc`, column-major) whose updates from
/// other supernodes have been applied. Returns the number of replaced pivots.
fn factor_block(block: &mut [f64], nr: usize, nc: usize, diag0: &[f64], tol: f64, nt: usize) -> usize {
    let mut huge = 0;
    let mut c0 = 0;
    while c0 < nc {
        let c1 = (c0 + PANEL).min(nc);
        let w = c1 - c0;
        if c0 > 0 {
            let (left, right) = block.split_at_mut(c0 * nr);
            gemm_nt_sub::<true>(left, nr, c0, nr - c0, c0, w, c0, &mut right[..nr * w], nr, c0, faer::Accum::Add, nt);
        }
        // Factor diagonal `w x w` block in L1, then apply BLAS-3 TRSM to `L_bot`.
        for j in c0..c1 {
            let (prev, cur) = block.split_at_mut(j * nr);
            let colj = &mut cur[..nr];
            for k in c0..j {
                let colk = &prev[k * nr..(k + 1) * nr];
                let ljk = colk[j];
                if ljk != 0.0 {
                    crate::simd::axpy_sub(&mut colj[j..c1], ljk, &colk[j..c1]);
                }
            }
            let mut d = colj[j];
            if !(d > tol * diag0[j].abs()) || !d.is_finite() {
                d = HUGE_PIVOT;
                huge += 1;
            }
            let d = d.sqrt();
            colj[j] = d;
            let inv = 1.0 / d;
            crate::simd::scale(&mut colj[j + 1..c1], inv);
        }
        let mb = nr - c1;
        if mb > 0 {
            let panel = faer::MatMut::from_column_major_slice_mut(&mut block[c0 * nr..c1 * nr], nr, w);
            let (top, bot) = panel.split_at_row_mut(c1);
            let l_top = top.as_ref().subrows(c0, w);
            let flops = (mb as u64).saturating_mul(w as u64).saturating_mul(w as u64);
            let par = if nt > 1 && flops >= 1_000_000 { faer::Par::rayon(nt) } else { faer::Par::Seq };
            faer::linalg::triangular_solve::solve_lower_triangular_in_place(l_top, bot.transpose_mut(), par);
        }
        c0 = c1;
    }
    huge
}

/// `C[i + j*ldc] -= sum_k A[ar + i + k*lda] * A[br + j + k*lda]` for
/// `i < mr`, `j < q`, `k < kd`.
#[allow(clippy::too_many_arguments)]
fn gemm_nt_sub<const LOWER: bool>(
    a: &[f64],
    lda: usize,
    ar: usize,
    mr: usize,
    br: usize,
    q: usize,
    kd: usize,
    c: &mut [f64],
    ldc: usize,
    cr: usize,
    accum: faer::Accum,
    nt: usize,
) {
    if mr == 0 || q == 0 || kd == 0 {
        return;
    }
    let flops = (mr as u64).saturating_mul(q as u64).saturating_mul(kd as u64);
    let par = if nt > 1 && flops >= 1_000_000 { faer::Par::rayon(nt) } else { faer::Par::Seq };
    let a_mat = faer::MatRef::from_column_major_slice(&a[..lda * kd], lda, kd);
    let lhs = a_mat.subrows(ar, mr);
    let rhs = a_mat.subrows(br, q).transpose();
    let dst = faer::MatMut::from_column_major_slice_mut(&mut c[..ldc * q], ldc, q).subrows_mut(cr, mr);
    if LOWER && mr >= q && q >= 8 {
        use faer::linalg::matmul::triangular::{self, BlockStructure};
        let (dst_top, dst_bot) = dst.split_at_row_mut(q);
        let (lhs_top, lhs_bot) = lhs.split_at_row(q);
        triangular::matmul(
            dst_top,
            BlockStructure::TriangularLower,
            accum,
            lhs_top,
            BlockStructure::Rectangular,
            rhs,
            BlockStructure::Rectangular,
            -1.0f64,
            par,
        );
        if mr > q {
            faer::linalg::matmul::matmul(dst_bot, accum, lhs_bot, rhs, -1.0f64, par);
        }
    } else {
        faer::linalg::matmul::matmul(dst, accum, lhs, rhs, -1.0f64, par);
    }
}

/// Worker threads for large dense updates (`requested == 0` uses auto up to 4;
/// `FEASIBLE_IPM_THREADS` overrides when set).
pub(crate) fn resolve_threads(requested: usize) -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    if let Some(n) = *ENV.get_or_init(|| std::env::var("FEASIBLE_IPM_THREADS").ok().and_then(|s| s.parse().ok())) {
        return n.max(1);
    }
    if requested == 0 { std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 4) } else { requested.clamp(1, 4) }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn factor_random_spd() {
        let mut rng = Rng(12345);
        let trials = if cfg!(miri) { 5 } else { 30 };
        for trial in 0..trials {
            let n = 5 + trial * 7;
            // random sparse B (n x 2n); M = B B^T + I
            let ncol = 2 * n;
            let mut cols: Vec<Vec<(usize, f64)>> = Vec::new();
            for _ in 0..ncol {
                let mut c = Vec::new();
                for i in 0..n {
                    if rng.next() < 3.0 / n as f64 {
                        c.push((i, rng.next() - 0.5));
                    }
                }
                cols.push(c);
            }
            let mut dense = vec![0.0; n * n];
            for c in &cols {
                for &(i, a) in c {
                    for &(k, b) in c {
                        dense[i * n + k] += a * b;
                    }
                }
            }
            for i in 0..n {
                dense[i * n + i] += 1.0;
            }
            let mut ptr = vec![0];
            let mut idx = Vec::new();
            for j in 0..n {
                for i in 0..n {
                    if i != j && dense[i * n + j] != 0.0 {
                        idx.push(i);
                    }
                }
                ptr.push(idx.len());
            }
            let sym = Symbolic::analyze(n, &ptr, &idx);
            let mut f = Factor::new(sym);
            let perm = f.sym.perm.clone();
            let iperm = f.sym.iperm.clone();
            let d2 = dense.clone();
            f.factorize(
                &mut |k, w| {
                    let j = perm[k];
                    for i in 0..n {
                        let v = d2[i * n + j];
                        if v != 0.0 && iperm[i] >= k {
                            w[iperm[i]] += v;
                        }
                    }
                },
                1e-14,
            );
            assert_eq!(f.huge, 0);
            let b: Vec<f64> = (0..n).map(|_| rng.next()).collect();
            let mut x = b.clone();
            let mut tmp = vec![0.0; n];
            f.solve(&mut x, &mut tmp);
            for i in 0..n {
                let s: f64 = (0..n).map(|k| dense[i * n + k] * x[k]).sum();
                assert!((s - b[i]).abs() < 1e-9, "trial {trial} row {i}: {s} vs {}", b[i]);
            }
        }
    }
}

#[cfg(test)]
mod bench {
    #[test]
    #[ignore]
    fn gemm_speed() {
        for &(mr, q, kd) in &[(400usize, 48usize, 48usize), (1000, 48, 200), (200, 16, 16), (2000, 100, 300)] {
            let lda = mr + 10;
            let a: Vec<f64> = (0..lda * kd).map(|i| (i % 7) as f64 * 0.1).collect();
            let mut c = vec![0.0; mr * q];
            let reps = (2e8 / (2.0 * (mr * q * kd) as f64)) as usize + 1;
            let mut s = f64::INFINITY;
            for _ in 0..15 {
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    super::gemm_nt_sub::<false>(
                        &a,
                        lda,
                        0,
                        mr,
                        5,
                        q,
                        kd,
                        &mut c,
                        mr,
                        0,
                        faer::Accum::Add,
                        super::resolve_threads(0),
                    );
                }
                s = s.min(t.elapsed().as_secs_f64());
            }
            eprintln!("mr={mr} q={q} kd={kd}: {:.2} GFlop/s", 2.0 * (mr * q * kd * reps) as f64 / s / 1e9);
        }
    }
}
