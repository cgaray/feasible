//! Approximate minimum degree ordering.
//!
//! Implements the quotient-graph minimum degree algorithm with approximate
//! external degrees of Amestoy, Davis & Duff, "An approximate minimum degree
//! ordering algorithm", SIAM J. Matrix Anal. Appl. 17(4), 1996: element
//! absorption, aggressive absorption, supervariable detection by hashing,
//! mass elimination, and removal of dense rows (ordered last).

const NONE: usize = usize::MAX;

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    /// Uneliminated (principal) variable.
    Var,
    /// Eliminated variable acting as an element.
    Elem,
    /// Absorbed element, non-principal or eliminated variable.
    Dead,
    /// Dense row, ordered last.
    Dense,
}

/// Fill-reducing ordering of a symmetric pattern given column-wise
/// (`ptr`, `idx`; both triangles, the diagonal and duplicates are ignored).
/// Returns `perm` with `perm[k]` = node eliminated `k`-th.
#[cfg(test)]
pub(crate) fn amd(n: usize, ptr: &[usize], idx: &[usize]) -> Vec<usize> {
    amd_abortable(n, ptr, idx, &|| false).expect("non-abortable AMD")
}

/// As [`amd`], returning `None` promptly when `stop()` becomes true.
pub(crate) fn amd_abortable(n: usize, ptr: &[usize], idx: &[usize], stop: &dyn Fn() -> bool) -> Option<Vec<usize>> {
    if n == 0 {
        return Some(Vec::new());
    }
    let mut state = vec![State::Var; n];
    // adjacency: variables (for variables) / members L_e (for elements)
    let mut vadj: Vec<Vec<usize>> = Vec::with_capacity(n);
    // adjacent elements (for variables)
    let mut eadj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut mark = vec![0u32; n];
    let mut stamp = 0u32;
    for j in 0..n {
        stamp += 1;
        mark[j] = stamp;
        let mut v = Vec::with_capacity(ptr[j + 1] - ptr[j]);
        for &i in &idx[ptr[j]..ptr[j + 1]] {
            if mark[i] != stamp {
                mark[i] = stamp;
                v.push(i);
            }
        }
        vadj.push(v);
    }
    // dense rows
    let dense_thr = (10.0 * (n as f64).sqrt()).max(16.0) as usize;
    let mut ndense = 0;
    for j in 0..n {
        if vadj[j].len() > dense_thr && n > 100 {
            state[j] = State::Dense;
            ndense += 1;
        }
    }
    let mut deg = vec![0usize; n];
    if ndense > 0 {
        for j in 0..n {
            if state[j] != State::Dense {
                let st = &state;
                vadj[j].retain(|&i| st[i] != State::Dense);
            }
        }
    }
    for j in 0..n {
        deg[j] = vadj[j].len();
    }
    let mut nv = vec![1usize; n];
    let mut esize = vec![0usize; n];
    // degree buckets
    let mut head = vec![NONE; n + 1];
    let mut next = vec![NONE; n];
    let mut prev = vec![NONE; n];
    let insert = |head: &mut [usize], next: &mut [usize], prev: &mut [usize], i: usize, d: usize| {
        let h = head[d];
        next[i] = h;
        prev[i] = NONE;
        if h != NONE {
            prev[h] = i;
        }
        head[d] = i;
    };
    let remove = |head: &mut [usize], next: &mut [usize], prev: &mut [usize], i: usize, d: usize| {
        let (p, q) = (prev[i], next[i]);
        if p != NONE {
            next[p] = q;
        } else {
            head[d] = q;
        }
        if q != NONE {
            prev[q] = p;
        }
    };
    for j in 0..n {
        if state[j] == State::Var {
            insert(&mut head, &mut next, &mut prev, j, deg[j]);
        }
    }
    // supervariable member chains
    let mut mem_next = vec![NONE; n];
    let mut mem_tail: Vec<usize> = (0..n).collect();
    let mut order = Vec::with_capacity(n);
    let emit = |order: &mut Vec<usize>, mem_next: &[usize], i: usize| {
        let mut k = i;
        while k != NONE {
            order.push(k);
            k = mem_next[k];
        }
    };
    let mut w = vec![0isize; n];
    let mut wstamp = vec![0u32; n];
    let mut wst = 0u32;
    let mut hash = vec![0u64; n];

    let total = n - ndense;
    let mut nel = 0usize;
    let mut mindeg = 0usize;
    let mut lp: Vec<usize> = Vec::new();
    let mut cand: Vec<(u64, usize)> = Vec::new();
    let mut steps = 0usize;
    while nel < total {
        if steps.is_multiple_of(64) && stop() {
            return None;
        }
        steps += 1;
        // select pivot
        while mindeg <= n && head[mindeg] == NONE {
            mindeg += 1;
        }
        debug_assert!(mindeg <= n);
        let p = head[mindeg];
        remove(&mut head, &mut next, &mut prev, p, mindeg);
        nel += nv[p];

        // construct L_p
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            mark.fill(0);
            stamp = 1;
        }
        mark[p] = stamp;
        lp.clear();
        let mut dlp = 0usize;
        for &v in &vadj[p] {
            if state[v] == State::Var && nv[v] > 0 && mark[v] != stamp {
                mark[v] = stamp;
                lp.push(v);
                dlp += nv[v];
            }
        }
        let ep = std::mem::take(&mut eadj[p]);
        for &e in &ep {
            if state[e] == State::Elem {
                for &v in &vadj[e] {
                    if state[v] == State::Var && nv[v] > 0 && mark[v] != stamp {
                        mark[v] = stamp;
                        lp.push(v);
                        dlp += nv[v];
                    }
                }
                state[e] = State::Dead;
                vadj[e] = Vec::new();
            }
        }
        state[p] = State::Elem;
        emit(&mut order, &mem_next, p);
        for &i in &lp {
            remove(&mut head, &mut next, &mut prev, i, deg[i]);
        }

        // |L_e \ L_p| for elements adjacent to L_p
        wst = wst.wrapping_add(1);
        if wst == 0 {
            wstamp.fill(0);
            wst = 1;
        }
        for &i in &lp {
            for &e in &eadj[i] {
                if state[e] == State::Elem {
                    if wstamp[e] != wst {
                        wstamp[e] = wst;
                        w[e] = esize[e] as isize;
                    }
                    w[e] -= nv[i] as isize;
                }
            }
        }

        // degree update
        let remaining = total - nel;
        cand.clear();
        for &i in &lp {
            let mut dext = 0usize;
            let mut h: u64 = 0;
            {
                let ei = &mut eadj[i];
                let mut k = 0;
                for t in 0..ei.len() {
                    let e = ei[t];
                    if state[e] != State::Elem {
                        continue;
                    }
                    let we = w[e];
                    if we <= 0 {
                        // aggressive absorption: L_e is a subset of L_p
                        state[e] = State::Dead;
                        vadj[e] = Vec::new();
                        continue;
                    }
                    dext += we as usize;
                    h = h.wrapping_add(e as u64);
                    ei[k] = e;
                    k += 1;
                }
                ei.truncate(k);
                ei.push(p);
            }
            let mut da = 0usize;
            {
                let vi = &mut vadj[i];
                let mut k = 0;
                for t in 0..vi.len() {
                    let v = vi[t];
                    if state[v] == State::Var && nv[v] > 0 && mark[v] != stamp {
                        da += nv[v];
                        h = h.wrapping_add(v as u64);
                        vi[k] = v;
                        k += 1;
                    }
                }
                vi.truncate(k);
            }
            if eadj[i].len() == 1 && vadj[i].is_empty() {
                // mass elimination
                nel += nv[i];
                emit(&mut order, &mem_next, i);
                state[i] = State::Dead;
                eadj[i] = Vec::new();
                continue;
            }
            let ext = dlp - nv[i];
            let d = (deg[i] + ext).min(da + ext + dext).min(remaining.saturating_sub(nv[i]));
            deg[i] = d;
            hash[i] = h.wrapping_mul(0x9E3779B97F4A7C15) ^ ((eadj[i].len() as u64) << 32) ^ vadj[i].len() as u64;
            cand.push((hash[i], i));
        }

        // supervariable detection
        if cand.len() > 1 {
            cand.sort_unstable();
            let mut a = 0;
            while a < cand.len() {
                let mut b = a + 1;
                while b < cand.len() && cand[b].0 == cand[a].0 {
                    b += 1;
                }
                if b - a > 1 {
                    for s in a..b {
                        let i = cand[s].1;
                        if nv[i] == 0 {
                            continue;
                        }
                        // mark i's adjacency
                        stamp = stamp.wrapping_add(1);
                        if stamp == 0 {
                            mark.fill(0);
                            stamp = 1;
                        }
                        for &e in &eadj[i] {
                            mark[e] = stamp;
                        }
                        for &v in &vadj[i] {
                            mark[v] = stamp;
                        }
                        for t in s + 1..b {
                            let j = cand[t].1;
                            if nv[j] == 0
                                || eadj[j].len() != eadj[i].len()
                                || vadj[j].len() != vadj[i].len()
                                || !eadj[j].iter().all(|&e| mark[e] == stamp)
                                || !vadj[j].iter().all(|&v| mark[v] == stamp)
                            {
                                continue;
                            }
                            // merge j into i
                            let nvj = nv[j];
                            nv[i] += nvj;
                            nv[j] = 0;
                            deg[i] = deg[i].saturating_sub(nvj);
                            state[j] = State::Dead;
                            eadj[j] = Vec::new();
                            vadj[j] = Vec::new();
                            mem_next[mem_tail[i]] = j;
                            mem_tail[i] = mem_tail[j];
                        }
                    }
                }
                a = b;
            }
        }

        // finalize element p and reinsert variables
        let mut size = 0;
        lp.retain(|&i| state[i] == State::Var && nv[i] > 0);
        for &i in &lp {
            size += nv[i];
            let d = deg[i].min(n);
            deg[i] = d;
            insert(&mut head, &mut next, &mut prev, i, d);
            mindeg = mindeg.min(d);
        }
        esize[p] = size;
        vadj[p] = lp.clone();
    }
    for j in 0..n {
        if state[j] == State::Dense {
            order.push(j);
        }
    }
    debug_assert_eq!(order.len(), n);
    Some(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amd_is_permutation_on_grid() {
        // 2-D grid graph
        let k = 15;
        let n = k * k;
        let mut ptr = vec![0];
        let mut idx = Vec::new();
        for r in 0..k {
            for c in 0..k {
                if r > 0 {
                    idx.push((r - 1) * k + c);
                }
                if r + 1 < k {
                    idx.push((r + 1) * k + c);
                }
                if c > 0 {
                    idx.push(r * k + c - 1);
                }
                if c + 1 < k {
                    idx.push(r * k + c + 1);
                }
                ptr.push(idx.len());
            }
        }
        let p = amd(n, &ptr, &idx);
        let mut seen = vec![false; n];
        for &i in &p {
            assert!(!seen[i]);
            seen[i] = true;
        }
        assert_eq!(p.len(), n);
    }
}
