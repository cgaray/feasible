//! Sparse quasi-definite `L D L^T` factorization (Davis 2005, Algorithm 849)
//! with AMD fill-reducing ordering and Altman–Gondzio (1999) sign-preserving
//! dynamic regularization.

use crate::lp::amd_abortable;

const NONE: usize = usize::MAX;

/// Sparse `L D L^T` factorizer for a fixed symmetric sparsity pattern.
pub(crate) struct Ldl {
    dim: usize,
    /// `perm[k]` = original index of permuted node `k`.
    perm: Vec<usize>,
    /// Inverse permutation: `iperm[orig] = k`.
    iperm: Vec<usize>,
    /// Elimination tree parent (`NONE` for roots).
    parent: Vec<usize>,
    /// Expected pivot sign (`-1.0` primal, `+1.0` dual) in permuted order.
    sign: Vec<f64>,
    /// Permuted upper-triangular CSC structure of `P M P^T`.
    ap: Vec<usize>,
    ai: Vec<usize>,
    ax: Vec<f64>,
    /// Mapping from original symmetric triplet index to position in `ax`.
    /// Entries are stored as `(orig_row, orig_col)` -> `ax_pos`.
    /// Column pointers and row indices of unit lower-triangular `L`.
    lp: Vec<usize>,
    li: Vec<usize>,
    lx: Vec<f64>,
    /// Diagonal `D` of `L D L^T`.
    d: Vec<f64>,
    // Numeric factorization workspace (reused across IPM iterations).
    lnz: Vec<usize>,
    flag: Vec<usize>,
    pattern: Vec<usize>,
    y: Vec<f64>,
    w: Vec<f64>,
    /// Diagonal positions in `ax` (one per permuted index `k`).
    diag_pos: Vec<usize>,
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
            return Some((
                Ldl {
                    dim: 0,
                    perm: Vec::new(),
                    iperm: Vec::new(),
                    parent: Vec::new(),
                    sign: Vec::new(),
                    ap: vec![0],
                    ai: Vec::new(),
                    ax: Vec::new(),
                    lp: vec![0],
                    li: Vec::new(),
                    lx: Vec::new(),
                    d: Vec::new(),
                    lnz: Vec::new(),
                    flag: Vec::new(),
                    pattern: Vec::new(),
                    y: Vec::new(),
                    w: Vec::new(),
                    diag_pos: Vec::new(),
                },
                Vec::new(),
            ));
        }

        // Build full symmetric adjacency list for AMD (off-diagonals only).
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
        let perm = amd_abortable(dim, &deg, &adj, stop)?;
        let mut iperm = vec![0usize; dim];
        for (k, &orig) in perm.iter().enumerate() {
            iperm[orig] = k;
        }
        let sign: Vec<f64> = perm.iter().map(|&orig| orig_sign[orig]).collect();

        // Build permuted upper-triangular CSC (including every diagonal entry).
        let mut col_rows: Vec<Vec<usize>> = (0..dim).map(|k| vec![k]).collect();
        for &(i, j) in pairs {
            let (pi, pj) = (iperm[i], iperm[j]);
            let (r, c) = if pi <= pj { (pi, pj) } else { (pj, pi) };
            col_rows[c].push(r);
        }
        let mut ap = Vec::with_capacity(dim + 1);
        let mut ai = Vec::new();
        let mut diag_pos = vec![0usize; dim];
        ap.push(0);
        for (c, rows) in col_rows.iter_mut().enumerate() {
            rows.sort_unstable();
            rows.dedup();
            for &r in rows.iter() {
                if r == c {
                    diag_pos[c] = ai.len();
                }
                ai.push(r);
            }
            ap.push(ai.len());
        }

        // Map each input pair to its slot in `ax`.
        let mut map = Vec::with_capacity(pairs.len());
        for &(i, j) in pairs {
            let (pi, pj) = (iperm[i], iperm[j]);
            let (r, c) = if pi <= pj { (pi, pj) } else { (pj, pi) };
            let slice = &ai[ap[c]..ap[c + 1]];
            let off = slice.binary_search(&r).expect("missing pattern entry");
            map.push(ap[c] + off);
        }

        // Davis's `ldl_symbolic`: elimination tree and column counts of L.
        let mut parent = vec![NONE; dim];
        let mut lnz = vec![0usize; dim];
        let mut flag = vec![NONE; dim];
        for k in 0..dim {
            flag[k] = k;
            for &row in &ai[ap[k]..ap[k + 1]] {
                if row >= k {
                    continue;
                }
                let mut i = row;
                while flag[i] != k {
                    if parent[i] == NONE {
                        parent[i] = k;
                    }
                    lnz[i] += 1;
                    flag[i] = k;
                    i = parent[i];
                }
            }
        }
        let mut lp = Vec::with_capacity(dim + 1);
        lp.push(0);
        for &c in &lnz {
            lp.push(lp.last().unwrap() + c);
        }
        let total_l = *lp.last().unwrap();
        let ax = vec![0.0; ai.len()];
        Some((
            Ldl {
                dim,
                perm,
                iperm,
                parent,
                sign,
                ap,
                ai,
                ax,
                lp,
                li: vec![0; total_l],
                lx: vec![0.0; total_l],
                d: vec![0.0; dim],
                lnz,
                flag,
                pattern: vec![0; dim],
                y: vec![0.0; dim],
                w: vec![0.0; dim],
                diag_pos,
            },
            map,
        ))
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
        let k = self.iperm[orig];
        self.ax[self.diag_pos[k]] += val;
    }

    /// Numeric `L D L^T` factorization with dynamic sign-preserving
    /// regularization (`reg_tol` pivot threshold, `reg_piv` replacement).
    /// Returns the number of dynamically regularized pivots.
    pub(crate) fn factorize(&mut self, reg_tol: f64, reg_piv: f64) -> usize {
        self.factorize_inner(reg_tol, reg_piv, false).unwrap_or(self.dim)
    }

    /// Strict numeric `L D L^T` factorization (no dynamic clamping): returns
    /// `Err(())` if any pivot violates its expected sign beyond `tol`.
    pub(crate) fn factorize_strict(&mut self, tol: f64) -> Result<(), ()> {
        self.factorize_inner(tol, tol, true).map(|_| ())
    }

    fn factorize_inner(&mut self, reg_tol: f64, reg_piv: f64, strict: bool) -> Result<usize, ()> {
        let dim = self.dim;
        let mut reg_count = 0usize;
        self.flag.fill(NONE);
        for k in 0..dim {
            self.y[k] = 0.0;
            let mut top = dim;
            self.flag[k] = k;
            self.lnz[k] = 0;

            for p in self.ap[k]..self.ap[k + 1] {
                let i = self.ai[p];
                if i <= k {
                    self.y[i] += self.ax[p];
                    let mut len = 0usize;
                    let mut cur = i;
                    while self.flag[cur] != k {
                        self.pattern[len] = cur;
                        len += 1;
                        self.flag[cur] = k;
                        cur = self.parent[cur];
                    }
                    while len > 0 {
                        len -= 1;
                        top -= 1;
                        self.pattern[top] = self.pattern[len];
                    }
                }
            }

            let mut dk = self.y[k];
            self.y[k] = 0.0;
            for idx in top..dim {
                let i = self.pattern[idx];
                let yi = self.y[i];
                self.y[i] = 0.0;
                let p2 = self.lp[i] + self.lnz[i];
                for p in self.lp[i]..p2 {
                    self.y[self.li[p]] -= self.lx[p] * yi;
                }
                let l_ki = yi / self.d[i];
                dk -= l_ki * yi;
                self.li[p2] = k;
                self.lx[p2] = l_ki;
                self.lnz[i] += 1;
            }

            let s = self.sign[k];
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
            self.d[k] = dk;
        }
        Ok(reg_count)
    }

    /// Solve `M x = rhs` using the computed `L D L^T` factorization.
    pub(crate) fn solve(&mut self, rhs: &[f64], x: &mut [f64]) {
        let dim = self.dim;
        for k in 0..dim {
            self.w[k] = rhs[self.perm[k]];
        }
        // Forward solve: L w = w
        for j in 0..dim {
            let wj = self.w[j];
            if wj != 0.0 {
                for p in self.lp[j]..self.lp[j + 1] {
                    self.w[self.li[p]] -= self.lx[p] * wj;
                }
            }
        }
        // Diagonal solve: D w = w
        for j in 0..dim {
            self.w[j] /= self.d[j];
        }
        // Backward solve: L^T w = w
        for j in (0..dim).rev() {
            let mut wj = self.w[j];
            for p in self.lp[j]..self.lp[j + 1] {
                wj -= self.lx[p] * self.w[self.li[p]];
            }
            self.w[j] = wj;
        }
        for k in 0..dim {
            x[self.perm[k]] = self.w[k];
        }
    }
}

/// Check whether a sparse symmetric matrix `Q` (given as upper-triangular
/// triplets `(i, j, val)` with `i <= j`) is positive semidefinite within
/// numerical tolerance.
pub(crate) fn is_psd(n: usize, quad: &[(usize, usize, f64)], sign: f64) -> bool {
    if quad.is_empty() {
        return true;
    }
    // Quick check: any significantly negative diagonal entry immediately fails PSD.
    let mut qmax = 0.0f64;
    for &(i, j, q) in quad {
        let v = sign * q;
        qmax = qmax.max(v.abs());
        if i == j && v < -1e-9 * (1.0 + qmax) {
            return false;
        }
    }
    if qmax == 0.0 {
        return true;
    }
    // Compact to only the columns appearing in `Q`.
    let mut col_id = vec![NONE; n];
    let mut nq = 0usize;
    let mut pairs = Vec::with_capacity(quad.len());
    let mut vals = Vec::with_capacity(quad.len());
    for &(i, j, q) in quad {
        let v = sign * q;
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
    ldl.clear_values();
    let shift = 1e-10 * qmax.max(1.0);
    for (idx, &v) in vals.iter().enumerate() {
        ldl.add_at(map[idx], v);
    }
    for k in 0..nq {
        ldl.add_diag(k, shift);
    }
    ldl.factorize_strict(1e-8 * qmax.max(1.0)).is_ok()
}
