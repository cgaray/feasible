//! Supernodal sparse quasi-definite `L D L^T` factorization with AMD
//! fill-reducing ordering, elimination-tree postorder, relaxed supernode
//! amalgamation ([`crate::lp::Symbolic`]), `gemm`-accelerated BLAS-3 updates,
//! and Altman–Gondzio (1999) sign-preserving dynamic regularization.

use crate::lp::{Symbolic, resolve_threads};

const NONE: usize = usize::MAX;
/// Panel width for blocked dense `L D L^T` inside each supernode.
const PANEL: usize = 48;

/// Supernodal sparse `L D L^T` factorizer for a fixed symmetric sparsity pattern.
pub(crate) struct Ldl {
    sym: Symbolic,
    /// Expected pivot sign (`-1.0` primal, `+1.0` dual) in permuted order.
    sign: Vec<f64>,
    /// Permuted lower-triangular CSC of `P M P^T` (rows `r >= c` in column `c`).
    ap: Vec<usize>,
    ai: Vec<usize>,
    ax: Vec<f64>,
    /// Diagonal positions in `ax` (one per permuted index `k`).
    diag_pos: Vec<usize>,
    /// Supernodal unit lower-triangular factor `L` (column-major blocks).
    val: Vec<f64>,
    /// Diagonal `D` of `L D L^T` (in permuted order).
    d: Vec<f64>,
    /// Reusable workspaces across IPM iterations.
    link_head: Vec<usize>,
    link_next: Vec<usize>,
    next_pos: Vec<usize>,
    relpos: Vec<usize>,
    tmp: Vec<f64>,
    scaled: Vec<f64>,
    w: Vec<f64>,
    threads: usize,
}

impl Ldl {
    /// Analyze the symmetric sparsity pattern given by upper-triangular pairs
    /// `(i, j)` (`i <= j`, original indices) and expected pivot signs (`-1.0`
    /// for primal, `+1.0` for dual, in original order).
    ///
    /// Returns `(Ldl, map)` where `map[idx]` is the index into `ax` where
    /// triplet `idx` accumulates during numeric assembly.
    pub(crate) fn analyze(
        dim: usize,
        pairs: &[(usize, usize)],
        orig_sign: &[f64],
        stop: &dyn Fn() -> bool,
    ) -> Option<(Ldl, Vec<usize>)> {
        if dim == 0 {
            let sym = Symbolic::analyze_with_order(0, &[0], &[], Vec::new());
            return Some((
                Ldl {
                    sym,
                    sign: Vec::new(),
                    ap: vec![0],
                    ai: Vec::new(),
                    ax: Vec::new(),
                    diag_pos: Vec::new(),
                    val: Vec::new(),
                    d: Vec::new(),
                    link_head: Vec::new(),
                    link_next: Vec::new(),
                    next_pos: Vec::new(),
                    relpos: Vec::new(),
                    tmp: Vec::new(),
                    scaled: Vec::new(),
                    w: Vec::new(),
                    threads: 1,
                },
                Vec::new(),
            ));
        }

        // Build full symmetric adjacency list for AMD + supernodal symbolic analysis.
        let mut deg = vec![0usize; dim + 1];
        for &(i, j) in pairs {
            if i != j {
                deg[i + 1] += 1;
                deg[j + 1] += 1;
            }
        }
        for k in 0..dim {
            deg[k + 1] += deg[k];
        }
        let mut pos = deg.clone();
        let mut adj = vec![0usize; deg[dim]];
        for &(i, j) in pairs {
            if i != j {
                adj[pos[i]] = j;
                pos[i] += 1;
                adj[pos[j]] = i;
                pos[j] += 1;
            }
        }
        let sym = Symbolic::analyze_abortable(dim, &deg, &adj, stop)?;
        let sign: Vec<f64> = sym.perm.iter().map(|&orig| orig_sign[orig]).collect();

        // Build permuted lower-triangular CSC (column `c` stores rows `r >= c`,
        // including every diagonal entry `(c, c)`).
        let mut col_rows: Vec<Vec<usize>> = (0..dim).map(|k| vec![k]).collect();
        for &(i, j) in pairs {
            let (pi, pj) = (sym.iperm[i], sym.iperm[j]);
            let (c, r) = if pi <= pj { (pi, pj) } else { (pj, pi) };
            col_rows[c].push(r);
        }
        let mut ap = Vec::with_capacity(dim + 1);
        let mut ai = Vec::new();
        let mut diag_pos = vec![0usize; dim];
        ap.push(0);
        for (c, rows) in col_rows.iter_mut().enumerate() {
            rows.sort_unstable();
            rows.dedup();
            diag_pos[c] = ai.len();
            ai.extend_from_slice(rows);
            ap.push(ai.len());
        }
        let ax = vec![0.0; ai.len()];

        // Map each original triplet `(i, j)` to its slot in `ax`.
        let mut map = Vec::with_capacity(pairs.len());
        for &(i, j) in pairs {
            let (pi, pj) = (sym.iperm[i], sym.iperm[j]);
            let (c, r) = if pi <= pj { (pi, pj) } else { (pj, pi) };
            let col_slice = &ai[ap[c]..ap[c + 1]];
            let off = col_slice.binary_search(&r).expect("triplet present in CSC");
            map.push(ap[c] + off);
        }

        let ns = sym.sn_start.len() - 1;
        let nv = *sym.val_ptr.last().unwrap_or(&0);
        Some((
            Ldl {
                sym,
                sign,
                ap,
                ai,
                ax,
                diag_pos,
                val: vec![0.0; nv],
                d: vec![0.0; dim],
                link_head: vec![NONE; ns],
                link_next: vec![NONE; ns],
                next_pos: vec![0; ns],
                relpos: vec![0; dim],
                tmp: Vec::new(),
                scaled: Vec::new(),
                w: vec![0.0; dim],
                threads: resolve_threads(0),
            },
            map,
        ))
    }

    pub(crate) fn set_threads(&mut self, threads: usize) {
        self.threads = resolve_threads(threads);
    }

    /// Zero out the numeric matrix buffer before assembling a new KKT matrix.
    pub(crate) fn clear_values(&mut self) {
        self.ax.fill(0.0);
    }

    /// Accumulate `val` into the matrix slot returned by [`Ldl::analyze`].
    #[inline]
    pub(crate) fn add_at(&mut self, slot: usize, val: f64) {
        self.ax[slot] += val;
    }

    /// Add `val` to the diagonal entry of original index `orig`.
    #[inline]
    pub(crate) fn add_diag(&mut self, orig: usize, val: f64) {
        let k = self.sym.iperm[orig];
        self.ax[self.diag_pos[k]] += val;
    }

    /// Numeric `L D L^T` factorization with dynamic sign-preserving
    /// regularization (`reg_tol` pivot threshold, `reg_piv` replacement).
    /// Returns the number of dynamically regularized pivots.
    pub(crate) fn factorize(&mut self, reg_tol: f64, reg_piv: f64) -> usize {
        self.factorize_inner(reg_tol, reg_piv, false).unwrap_or(self.sym.n)
    }

    /// Strict numeric `L D L^T` factorization (no dynamic clamping): returns
    /// `Err(())` if any pivot violates its expected sign beyond `tol`.
    pub(crate) fn factorize_strict(&mut self, tol: f64) -> Result<(), ()> {
        self.factorize_inner(tol, tol, true).map(|_| ())
    }

    fn factorize_inner(&mut self, reg_tol: f64, reg_piv: f64, strict: bool) -> Result<usize, ()> {
        let sym = &self.sym;
        let ns = sym.sn_start.len().saturating_sub(1);
        if ns == 0 {
            return Ok(0);
        }
        self.link_head.fill(NONE);
        let mut reg_count = 0usize;

        for s in 0..ns {
            let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
            let nc = l - f;
            let rows = &sym.rows[sym.rows_ptr[s]..sym.rows_ptr[s + 1]];
            let nr = rows.len();
            for (r, &i) in rows.iter().enumerate() {
                self.relpos[i] = r;
            }

            let (done, rest) = self.val.split_at_mut(sym.val_ptr[s]);
            let block = &mut rest[..nr * nc];
            block.fill(0.0);

            // Assemble lower-triangular entries of columns `f..l` into `block`.
            for c in 0..nc {
                let col_idx = f + c;
                let dst = &mut block[c * nr..(c + 1) * nr];
                for p in self.ap[col_idx]..self.ap[col_idx + 1] {
                    dst[self.relpos[self.ai[p]]] = self.ax[p];
                }
            }

            // Left-looking updates from descendant supernodes `k`.
            let mut k = self.link_head[s];
            self.link_head[s] = NONE;
            while k != NONE {
                let knext = self.link_next[k];
                let fk = sym.sn_start[k];
                let nck = sym.sn_start[k + 1] - fk;
                let rk = &sym.rows[sym.rows_ptr[k]..sym.rows_ptr[k + 1]];
                let nrk = rk.len();
                let p = self.next_pos[k];
                let mut q = 0usize;
                while p + q < nrk && rk[p + q] < l {
                    q += 1;
                }
                let mr = nrk - p;
                let lk = &done[sym.val_ptr[k]..sym.val_ptr[k] + nrk * nck];
                let dk = &self.d[fk..fk + nck];

                if mr > 0 && q > 0 {
                    // Build `scaled[r + c * q] = L_k[p + r, c] * D_k[c]` (`q x nck`, col-major).
                    if self.scaled.len() < q * nck {
                        self.scaled.resize(q * nck, 0.0);
                    }
                    for j in 0..nck {
                        let dj = dk[j];
                        let src = &lk[j * nrk + p..j * nrk + p + q];
                        let dst = &mut self.scaled[j * q..(j + 1) * q];
                        for r in 0..q {
                            dst[r] = src[r] * dj;
                        }
                    }

                    let r0 = self.relpos[rk[p]];
                    let tc0 = rk[p] - f;
                    if self.relpos[rk[p + mr - 1]] - r0 == mr - 1 && rk[p + q - 1] - rk[p] == q - 1 {
                        // Contiguous target: subtract `L_k * scaled^T` directly into `block`.
                        gemm_nt_sub(
                            lk,
                            nrk,
                            p,
                            &self.scaled,
                            q,
                            mr,
                            q,
                            nck,
                            &mut block[tc0 * nr..(tc0 + q) * nr],
                            nr,
                            r0,
                            faer::Accum::Add,
                            self.threads,
                        );
                    } else {
                        if self.tmp.len() < mr * q {
                            self.tmp.resize(mr * q, 0.0);
                        }
                        gemm_nt_sub(
                            lk,
                            nrk,
                            p,
                            &self.scaled,
                            q,
                            mr,
                            q,
                            nck,
                            &mut self.tmp[..mr * q],
                            mr,
                            0,
                            faer::Accum::Replace,
                            self.threads,
                        );
                        for c in 0..q {
                            let tc = rk[p + c] - f;
                            let dst = &mut block[tc * nr..(tc + 1) * nr];
                            let src = &self.tmp[c * mr..(c + 1) * mr];
                            for r in c..mr {
                                dst[self.relpos[rk[p + r]]] += src[r];
                            }
                        }
                    }
                }

                self.next_pos[k] = p + q;
                if p + q < nrk {
                    let t = sym.col_sn[rk[p + q]];
                    self.link_next[k] = self.link_head[t];
                    self.link_head[t] = k;
                }
                k = knext;
            }

            // Dense blocked `L D L^T` factorization of supernode `s`.
            reg_count += factor_block_ldl(
                block,
                nr,
                nc,
                &self.sign[f..l],
                &mut self.d[f..l],
                &mut self.scaled,
                reg_tol,
                reg_piv,
                strict,
                self.threads,
            )?;

            if nr > nc {
                self.next_pos[s] = nc;
                let t = sym.col_sn[rows[nc]];
                self.link_next[s] = self.link_head[t];
                self.link_head[t] = s;
            }
        }
        Ok(reg_count)
    }

    /// Solve `M x = rhs` using the computed `L D L^T` factorization.
    pub(crate) fn solve(&mut self, rhs: &[f64], x: &mut [f64]) {
        let sym = &self.sym;
        let dim = sym.n;
        let ns = sym.sn_start.len().saturating_sub(1);
        for k in 0..dim {
            self.w[k] = rhs[sym.perm[k]];
        }
        // Forward solve: unit lower-triangular `L w = w`.
        for s in 0..ns {
            let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
            let nc = l - f;
            let rows = &sym.rows[sym.rows_ptr[s]..sym.rows_ptr[s + 1]];
            let nr = rows.len();
            let block = &self.val[sym.val_ptr[s]..sym.val_ptr[s] + nr * nc];
            if nc >= 32 && nr > nc {
                for c in 0..nc {
                    let v = self.w[f + c];
                    if v != 0.0 {
                        let col = &block[c * nr..(c + 1) * nr];
                        crate::simd::axpy_sub(&mut self.w[f + c + 1..f + nc], v, &col[c + 1..nc]);
                    }
                }
                let mb = nr - nc;
                if self.tmp.len() < mb {
                    self.tmp.resize(mb, 0.0);
                }
                let l_bot = faer::MatRef::from_column_major_slice(block, nr, nc).subrows(nc, mb);
                let x_vec = faer::MatRef::from_column_major_slice(&self.w[f..f + nc], nc, 1);
                let t_vec = faer::MatMut::from_column_major_slice_mut(&mut self.tmp[..mb], mb, 1);
                faer::linalg::matmul::matmul(t_vec, faer::Accum::Replace, l_bot, x_vec, 1.0f64, faer::Par::Seq);
                for (r, &row) in rows[nc..nr].iter().enumerate() {
                    self.w[row] -= self.tmp[r];
                }
            } else {
                for c in 0..nc {
                    let v = self.w[f + c];
                    if v != 0.0 {
                        let col = &block[c * nr..(c + 1) * nr];
                        crate::simd::axpy_sub(&mut self.w[f + c + 1..f + nc], v, &col[c + 1..nc]);
                        for r in nc..nr {
                            self.w[rows[r]] -= col[r] * v;
                        }
                    }
                }
            }
        }
        // Diagonal solve: `D w = w`.
        for j in 0..dim {
            self.w[j] /= self.d[j];
        }
        // Backward solve: unit upper-triangular `L^T w = w`.
        for s in (0..ns).rev() {
            let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
            let nc = l - f;
            let rows = &sym.rows[sym.rows_ptr[s]..sym.rows_ptr[s + 1]];
            let nr = rows.len();
            let block = &self.val[sym.val_ptr[s]..sym.val_ptr[s] + nr * nc];
            if nc >= 32 && nr > nc {
                let mb = nr - nc;
                if self.tmp.len() < mb {
                    self.tmp.resize(mb, 0.0);
                }
                for (r, &row) in rows[nc..nr].iter().enumerate() {
                    self.tmp[r] = self.w[row];
                }
                let l_bot_t = faer::MatRef::from_column_major_slice(block, nr, nc).subrows(nc, mb).transpose();
                let t_vec = faer::MatRef::from_column_major_slice(&self.tmp[..mb], mb, 1);
                let w_vec = faer::MatMut::from_column_major_slice_mut(&mut self.w[f..f + nc], nc, 1);
                faer::linalg::matmul::matmul(w_vec, faer::Accum::Add, l_bot_t, t_vec, -1.0f64, faer::Par::Seq);
                for c in (0..nc).rev() {
                    let col = &block[c * nr..(c + 1) * nr];
                    self.w[f + c] -= crate::simd::dot(&col[c + 1..nc], &self.w[f + c + 1..f + nc]);
                }
            } else {
                for c in (0..nc).rev() {
                    let col = &block[c * nr..(c + 1) * nr];
                    let mut v = self.w[f + c] - crate::simd::dot(&col[c + 1..nc], &self.w[f + c + 1..f + nc]);
                    v -= crate::simd::sparse_dot_usize(&col[nc..nr], &rows[nc..nr], &self.w);
                    self.w[f + c] = v;
                }
            }
        }
        for k in 0..dim {
            x[sym.perm[k]] = self.w[k];
        }
    }
}

/// Subtract `A[ar..ar+m, 0..k] * B[0..n, 0..k]^T` from `C[0..m, 0..n]`
/// (all column-major, leading dimensions `lda`, `ldb`, `ldc`).
#[allow(clippy::too_many_arguments)]
fn gemm_nt_sub(
    a: &[f64],
    lda: usize,
    ar: usize,
    b: &[f64],
    ldb: usize,
    m: usize,
    n: usize,
    k: usize,
    c: &mut [f64],
    ldc: usize,
    cr: usize,
    accum: faer::Accum,
    nt: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let work = (m as u64).saturating_mul(n as u64).saturating_mul(k as u64);
    if work < 128 && matches!(accum, faer::Accum::Add) {
        for j in 0..n {
            let dst = &mut c[j * ldc + cr..j * ldc + cr + m];
            for p in 0..k {
                let s = b[p * ldb + j];
                if s != 0.0 {
                    let src = &a[p * lda + ar..p * lda + ar + m];
                    crate::simd::axpy_sub(dst, s, src);
                }
            }
        }
        return;
    }
    let par = crate::time::faer_par(nt, work, 1_000_000);
    let lhs = faer::MatRef::from_column_major_slice(&a[..lda * k], lda, k).subrows(ar, m);
    let rhs = faer::MatRef::from_column_major_slice(&b[..ldb * k], ldb, k).subrows(0, n).transpose();
    let dst = faer::MatMut::from_column_major_slice_mut(&mut c[..ldc * n], ldc, n).subrows_mut(cr, m);
    if m >= n && n >= 8 {
        use faer::linalg::matmul::triangular::{self, BlockStructure};
        let (dst_top, dst_bot) = dst.split_at_row_mut(n);
        let (lhs_top, lhs_bot) = lhs.split_at_row(n);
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
        if m > n {
            faer::linalg::matmul::matmul(dst_bot, accum, lhs_bot, rhs, -1.0f64, par);
        }
    } else {
        faer::linalg::matmul::matmul(dst, accum, lhs, rhs, -1.0f64, par);
    }
}

/// Blocked dense `L D L^T` factorization of a supernode (`nr x nc`, col-major).
#[allow(clippy::too_many_arguments)]
fn factor_block_ldl(
    block: &mut [f64],
    nr: usize,
    nc: usize,
    sign: &[f64],
    d: &mut [f64],
    scaled: &mut Vec<f64>,
    reg_tol: f64,
    reg_piv: f64,
    strict: bool,
    nt: usize,
) -> Result<usize, ()> {
    let mut reg_count = 0usize;
    let mut c0 = 0usize;
    while c0 < nc {
        let c1 = (c0 + PANEL).min(nc);
        let w = c1 - c0;
        if c0 > 0 {
            // Update panel `c0..c1` from previously factored columns `0..c0`:
            // `block[c0..nr, c0..c1] -= L[c0..nr, 0..c0] * (L[c0..c1, 0..c0] * diag(D[0..c0]))^T`.
            if scaled.len() < w * c0 {
                scaled.resize(w * c0, 0.0);
            }
            for j in 0..c0 {
                let dj = d[j];
                let src = &block[j * nr + c0..j * nr + c1];
                let dst = &mut scaled[j * w..(j + 1) * w];
                for r in 0..w {
                    dst[r] = src[r] * dj;
                }
            }
            let (left, right) = block.split_at_mut(c0 * nr);
            gemm_nt_sub(left, nr, c0, &scaled[..w * c0], w, nr - c0, w, c0, &mut right[..nr * w], nr, c0, faer::Accum::Add, nt);
        }

        // Factor diagonal `w x w` block in-place in L1.
        for c in c0..c1 {
            for j in c0..c {
                let l_cj = block[j * nr + c];
                if l_cj != 0.0 {
                    let s = l_cj * d[j];
                    let (left, right) = block.split_at_mut(c * nr);
                    crate::simd::axpy_sub(&mut right[c..c1], s, &left[j * nr + c..j * nr + c1]);
                }
            }
            let col = &mut block[c * nr..(c + 1) * nr];
            let mut dk = col[c];
            let s = sign[c];
            if !dk.is_finite() {
                if strict {
                    return Err(());
                }
                dk = s * reg_piv;
                reg_count += 1;
            } else if strict {
                if s * dk < -reg_tol {
                    return Err(());
                }
                if s * dk < reg_tol {
                    dk = s * reg_tol;
                }
            } else if s * dk <= reg_tol {
                dk = s * reg_piv;
                reg_count += 1;
            }
            d[c] = dk;
            col[c] = 1.0;
            let inv_d = 1.0 / dk;
            crate::simd::scale(&mut col[c + 1..c1], inv_d);
        }

        // Apply BLAS-3 unit-lower TRSM to `L_bot`, then divide each column by `D[c]`.
        let mb = nr - c1;
        if mb > 0 {
            let panel = faer::MatMut::from_column_major_slice_mut(&mut block[c0 * nr..c1 * nr], nr, w);
            let (top, bot) = panel.split_at_row_mut(c1);
            let l_top = top.as_ref().subrows(c0, w);
            let flops = (mb as u64).saturating_mul(w as u64).saturating_mul(w as u64);
            let par = crate::time::faer_par(nt, flops, 1_000_000);
            faer::linalg::triangular_solve::solve_unit_lower_triangular_in_place(l_top, bot.transpose_mut(), par);
            for c in c0..c1 {
                let inv_d = 1.0 / d[c];
                crate::simd::scale(&mut block[c * nr + c1..(c + 1) * nr], inv_d);
            }
        }
        c0 = c1;
    }
    Ok(reg_count)
}

/// Check whether a sparse symmetric matrix `Q` (given as upper-triangular
/// triplets `(i, j, val)` with `i <= j`) is positive semidefinite within
/// numerical tolerance.
pub(crate) fn is_psd(n: usize, quad: &[(usize, usize, f64)], sign: f64) -> bool {
    if quad.is_empty() {
        return true;
    }
    let mut qmax = 0.0f64;
    for &(_, _, q) in quad {
        qmax = qmax.max((sign * q).abs());
    }
    if qmax == 0.0 {
        return true;
    }
    let mut diag = vec![0.0f64; n];
    let mut diag_abs = vec![0.0f64; n];
    let mut off_sum = vec![0.0f64; n];
    for &(i, j, q) in quad {
        let v = sign * q;
        let av = v.abs();
        if i == j {
            diag[i] += v;
            diag_abs[i] += av;
        } else {
            off_sum[i] += av;
            off_sum[j] += av;
        }
    }
    for i in 0..n {
        if diag[i] < -1e-14 * diag_abs[i] {
            return false;
        }
        if diag[i] < 0.0 {
            diag[i] = 0.0;
        }
        // Any PSD matrix with zero (or negligible) i-th diagonal must have zero i-th row/column.
        if off_sum[i] > 0.0 && diag[i] <= 1e-15 * off_sum[i] {
            return false;
        }
    }
    // Jacobi diagonal congruence `D^{-1/2} Q D^{-1/2}` preserves Sylvester inertia
    // and normalizes all active diagonals to 1.0 so multi-scale curvatures cannot
    // hide O(1) negative eigenvalues inside a global `qmax` tolerance.
    let mut inv_sqrt = vec![0.0f64; n];
    for i in 0..n {
        if diag[i] > 0.0 {
            inv_sqrt[i] = 1.0 / diag[i].sqrt();
        }
    }
    let mut scaled_off = vec![0.0f64; n];
    for &(i, j, q) in quad {
        if i != j {
            let av = (sign * q).abs() * inv_sqrt[i] * inv_sqrt[j];
            scaled_off[i] += av;
            scaled_off[j] += av;
        }
    }
    if (0..n).all(|i| diag[i] == 0.0 || scaled_off[i] <= 1.0 + 1e-11) {
        return true;
    }
    let mut col_id = vec![NONE; n];
    let mut nq = 0usize;
    let mut pairs = Vec::with_capacity(quad.len());
    let mut vals = Vec::with_capacity(quad.len());
    for &(i, j, q) in quad {
        let v = (sign * q) * inv_sqrt[i] * inv_sqrt[j];
        if v == 0.0 {
            continue;
        }
        let ci = if col_id[i] == NONE {
            let id = nq;
            col_id[i] = id;
            nq += 1;
            id
        } else {
            col_id[i]
        };
        let cj = if col_id[j] == NONE {
            let id = nq;
            col_id[j] = id;
            nq += 1;
            id
        } else {
            col_id[j]
        };
        let (a, b) = if ci <= cj { (ci, cj) } else { (cj, ci) };
        pairs.push((a, b));
        vals.push(v);
    }
    let orig_sign = vec![1.0; nq];
    let Some((mut ldl, map)) = Ldl::analyze(nq, &pairs, &orig_sign, &|| false) else {
        return false;
    };
    ldl.set_threads(1);
    ldl.clear_values();
    let shift = 1e-11;
    for (idx, &v) in vals.iter().enumerate() {
        ldl.add_at(map[idx], v);
    }
    for k in 0..nq {
        ldl.add_diag(k, shift);
    }
    ldl.factorize_strict(1e-9).is_ok()
}

#[cfg(test)]
mod tests {
    use super::Ldl;

    #[test]
    fn ldl_gemm_supernode_solve() {
        // Dense 12x12 quasi-definite matrix (6 negative pivots, 6 positive pivots):
        // forms a single supernode large enough to exercise `gemm_nt_sub`'s GEMM path.
        let n = 12usize;
        let mut pairs = Vec::new();
        let mut vals = Vec::new();
        let mut dense = vec![vec![0.0; n]; n];
        for i in 0..n {
            let d = if i < 6 { -10.0 - i as f64 } else { 10.0 + i as f64 };
            dense[i][i] = d;
            pairs.push((i, i));
            vals.push(d);
            for j in (i + 1)..n {
                let v = 0.25 / ((i + j + 1) as f64);
                dense[i][j] = v;
                dense[j][i] = v;
                pairs.push((i, j));
                vals.push(v);
            }
        }
        let signs: Vec<f64> = (0..n).map(|i| if i < 6 { -1.0 } else { 1.0 }).collect();
        let (mut ldl, map) = Ldl::analyze(n, &pairs, &signs, &|| false).unwrap();
        ldl.clear_values();
        for (idx, &v) in vals.iter().enumerate() {
            ldl.add_at(map[idx], v);
        }
        let reg = ldl.factorize(1e-12, 1e-12);
        assert_eq!(reg, 0);
        let x_true: Vec<f64> = (0..n).map(|i| (i as f64) - 5.5).collect();
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            rhs[i] = (0..n).map(|j| dense[i][j] * x_true[j]).sum();
        }
        let mut x = vec![0.0; n];
        ldl.solve(&rhs, &mut x);
        let err = x.iter().zip(&x_true).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(err < 1e-11, "LDL solve error {err:.3e}");
    }
}
