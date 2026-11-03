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

use super::amd::amd;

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
    pub fn analyze(n: usize, ptr: &[usize], idx: &[usize]) -> Symbolic {
        let perm0 = amd(n, ptr, idx);
        Self::analyze_with_order(n, ptr, idx, perm0)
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

/// Numeric factor.
pub(crate) struct Factor {
    pub sym: Symbolic,
    pub val: Vec<f64>,
    /// Number of pivots replaced by [`HUGE_PIVOT`] in the last factorization.
    pub huge: usize,
    work: Vec<f64>,
}

impl Factor {
    pub fn new(sym: Symbolic) -> Factor {
        let nv = *sym.val_ptr.last().unwrap();
        let n = sym.n;
        Factor { sym, val: vec![0.0; nv], huge: 0, work: vec![0.0; n] }
    }

    /// Factorize. `assemble(k, work)` must add column `k` (permuted index)
    /// of the matrix into `work` (permuted indices), touching only rows
    /// `>= k`. `pivot_tol` is the relative tolerance below which a pivot is
    /// replaced.
    pub fn factorize(&mut self, assemble: &mut dyn FnMut(usize, &mut [f64]), pivot_tol: f64) {
        let sym = &self.sym;
        let ns = sym.sn_start.len() - 1;
        let n = sym.n;
        let mut link_head = vec![NONE; ns];
        let mut link_next = vec![NONE; ns];
        let mut next_pos = vec![0usize; ns];
        let mut relpos = vec![0usize; n];
        let mut tmp: Vec<f64> = Vec::new();
        let mut diag0: Vec<f64> = Vec::new();
        let work = &mut self.work;
        let mut huge = 0;
        for s in 0..ns {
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
            while k != NONE {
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
                // contiguous target? (rows of k map to consecutive rows of s
                // and columns to consecutive columns)
                tmp.clear();
                tmp.resize(mr * q, 0.0);
                gemm_nt_sub(lk, nrk, p, mr, p, q, nck, &mut tmp, mr);
                for c in 0..q {
                    let tc = rk[p + c] - f;
                    let dst = &mut block[tc * nr..(tc + 1) * nr];
                    let src = &tmp[c * mr..(c + 1) * mr];
                    for r in c..mr {
                        dst[relpos[rk[p + r]]] += src[r];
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
            huge += factor_block(block, nr, nc, &diag0, pivot_tol);
            if nr > nc {
                next_pos[s] = nc;
                let t = sym.col_sn[rows[nc]];
                link_next[s] = link_head[t];
                link_head[t] = s;
            }
        }
        self.huge = huge;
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
        for s in 0..ns {
            let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
            let nc = l - f;
            let rows = &sym.rows[sym.rows_ptr[s]..sym.rows_ptr[s + 1]];
            let nr = rows.len();
            let block = &self.val[sym.val_ptr[s]..sym.val_ptr[s] + nr * nc];
            for c in 0..nc {
                let col = &block[c * nr..(c + 1) * nr];
                let v = y[f + c] / col[c];
                y[f + c] = v;
                if v != 0.0 {
                    for r in c + 1..nc {
                        y[f + r] -= col[r] * v;
                    }
                    for r in nc..nr {
                        y[rows[r]] -= col[r] * v;
                    }
                }
            }
        }
    }

    /// `y <- L^{-T} y` (permuted indexing).
    pub fn backward(&self, y: &mut [f64]) {
        let sym = &self.sym;
        let ns = sym.sn_start.len() - 1;
        for s in (0..ns).rev() {
            let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
            let nc = l - f;
            let rows = &sym.rows[sym.rows_ptr[s]..sym.rows_ptr[s + 1]];
            let nr = rows.len();
            let block = &self.val[sym.val_ptr[s]..sym.val_ptr[s] + nr * nc];
            for c in (0..nc).rev() {
                let col = &block[c * nr..(c + 1) * nr];
                let mut v = y[f + c];
                for r in c + 1..nc {
                    v -= col[r] * y[f + r];
                }
                for r in nc..nr {
                    v -= col[r] * y[rows[r]];
                }
                y[f + c] = v / col[c];
            }
        }
    }
}

/// Factor a supernode block (`nr x nc`, column-major) whose updates from
/// other supernodes have been applied. Returns the number of replaced pivots.
fn factor_block(block: &mut [f64], nr: usize, nc: usize, diag0: &[f64], tol: f64) -> usize {
    let mut huge = 0;
    let mut c0 = 0;
    while c0 < nc {
        let c1 = (c0 + PANEL).min(nc);
        let w = c1 - c0;
        if c0 > 0 {
            let (left, right) = block.split_at_mut(c0 * nr);
            gemm_nt_sub(left, nr, c0, nr - c0, c0, w, c0, &mut right[c0..], nr);
        }
        for j in c0..c1 {
            // update column j by panel columns c0..j
            let (prev, cur) = block.split_at_mut(j * nr);
            let colj = &mut cur[..nr];
            for k in c0..j {
                let colk = &prev[k * nr..(k + 1) * nr];
                let ljk = colk[j];
                if ljk != 0.0 {
                    for i in j..nr {
                        colj[i] -= ljk * colk[i];
                    }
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
            for i in j + 1..nr {
                colj[i] *= inv;
            }
        }
        c0 = c1;
    }
    huge
}

/// `C[i + j*ldc] -= sum_k A[ar + i + k*lda] * A[br + j + k*lda]` for
/// `i < mr`, `j < q`, `k < kd`.
#[allow(clippy::too_many_arguments)]
fn gemm_nt_sub(a: &[f64], lda: usize, ar: usize, mr: usize, br: usize, q: usize, kd: usize, c: &mut [f64], ldc: usize) {
    if mr == 0 || q == 0 || kd == 0 {
        return;
    }
    if STATS_ON.with(|c| c.get()) {
        let f = 2.0 * (mr * q * kd) as f64;
        let b = if q < 4 { 0 } else if mr < 8 { 1 } else if kd < 8 { 2 } else if q * kd < 1024 { 3 } else { 4 };
        STATS.with(|c| {
            let mut v = c.borrow_mut();
            v[b].0 += 1;
            v[b].1 += f;
        });
    }
    assert!(ar + mr <= lda && br + q <= lda && a.len() >= lda * kd);
    assert!(c.len() >= ldc * (q - 1) + mr);
    const MR: usize = 8;
    const NR: usize = 4;
    let qb = q / NR * NR;
    let mb = mr / MR * MR;
    if qb > 0 && mb > 0 {
        PACK.with(|cell| {
            let (bp, ap) = &mut *cell.borrow_mut();
            // pack B: for each block of 4 columns, kd x 4 contiguous
            bp.clear();
            bp.resize(qb * kd, 0.0);
            for jb in 0..qb / NR {
                let dst = &mut bp[jb * kd * NR..(jb + 1) * kd * NR];
                for k in 0..kd {
                    let src = &a[br + jb * NR + k * lda..br + jb * NR + k * lda + NR];
                    dst[k * NR..k * NR + NR].copy_from_slice(src);
                }
            }
            let nblk = mb / MR;
            let flops = 2.0 * (mb * qb * kd) as f64;
            let nt = if flops > 4e6 { threads().min(nblk / 4).max(1) } else { 1 };
            let cp = SendPtr(c.as_mut_ptr());
            let run = |b0: usize, b1: usize, ap: &mut Vec<f64>| {
                ap.clear();
                ap.resize(MR * kd, 0.0);
                for blk in b0..b1 {
                    let i = blk * MR;
                    for k in 0..kd {
                        let src = &a[ar + i + k * lda..ar + i + k * lda + MR];
                        ap[k * MR..k * MR + MR].copy_from_slice(src);
                    }
                    for jb in 0..qb / NR {
                        // SAFETY: packed buffers have kd*MR / kd*NR entries,
                        // the C block lies within the asserted bounds, and
                        // concurrent calls write disjoint row blocks.
                        unsafe {
                            let cp = cp;
                            kernel_8x4(ap.as_ptr(), bp.as_ptr().add(jb * kd * NR), kd, cp.0.add(i + jb * NR * ldc), ldc)
                        };
                    }
                }
            };
            if nt <= 1 {
                run(0, nblk, ap);
            } else {
                let chunk = nblk.div_ceil(nt);
                std::thread::scope(|sc| {
                    for t in 1..nt {
                        let (b0, b1) = (t * chunk, ((t + 1) * chunk).min(nblk));
                        if b0 < b1 {
                            let run = &run;
                            sc.spawn(move || {
                                let mut ap = Vec::new();
                                run(b0, b1, &mut ap)
                            });
                        }
                    }
                    run(0, chunk.min(nblk), ap);
                });
            }
        });
    }
    // remaining rows of the 4-column blocks
    if mb < mr {
        for jj in 0..qb {
            for ii in mb..mr {
                let mut s = 0.0;
                for k in 0..kd {
                    s += a[ar + ii + k * lda] * a[br + jj + k * lda];
                }
                c[ii + jj * ldc] -= s;
            }
        }
    }
    for jj in qb..q {
        // single column: axpy form
        let col = &mut c[jj * ldc..jj * ldc + mr];
        for k in 0..kd {
            let b = a[br + jj + k * lda];
            if b != 0.0 {
                let ak = &a[ar + k * lda..ar + k * lda + mr];
                for (ci, &x) in col.iter_mut().zip(ak) {
                    *ci -= x * b;
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f64);
// SAFETY: used only to write disjoint blocks from scoped threads.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// Worker threads for large dense updates.
fn threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        if let Some(n) = std::env::var("GLPK_RS_IPM_THREADS").ok().and_then(|s| s.parse().ok()) {
            return n;
        }
        std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 4)
    })
}

thread_local! {
    pub(crate) static STATS_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static STATS: std::cell::RefCell<[(u64, f64); 5]> = const { std::cell::RefCell::new([(0, 0.0); 5]) };
    static PACK: std::cell::RefCell<(Vec<f64>, Vec<f64>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(target_arch = "aarch64")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a * b + c
    }
}

#[inline(always)]
unsafe fn kernel_8x4(a: *const f64, b: *const f64, kd: usize, c: *mut f64, ldc: usize) {
    let mut acc = [[0.0f64; 8]; 4];
    let mut ap = a;
    let mut bp = b;
    for _ in 0..kd {
        let av: [f64; 8] = unsafe { std::ptr::read_unaligned(ap as *const [f64; 8]) };
        let bv: [f64; 4] = unsafe { std::ptr::read_unaligned(bp as *const [f64; 4]) };
        for jj in 0..4 {
            for ii in 0..8 {
                acc[jj][ii] = fma(av[ii], bv[jj], acc[jj][ii]);
            }
        }
        ap = unsafe { ap.add(8) };
        bp = unsafe { bp.add(4) };
    }
    for jj in 0..4 {
        for ii in 0..8 {
            unsafe {
                *c.add(ii + jj * ldc) -= acc[jj][ii];
            }
        }
    }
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
        for trial in 0..30 {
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
                    super::gemm_nt_sub(&a, lda, 0, mr, 5, q, kd, &mut c, mr);
                }
                s = s.min(t.elapsed().as_secs_f64());
            }
            eprintln!("mr={mr} q={q} kd={kd}: {:.2} GFlop/s", 2.0 * (mr * q * kd * reps) as f64 / s / 1e9);
        }
    }
}
