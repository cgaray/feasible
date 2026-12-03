//! Colored bipartite graph construction, partition refinement, and
//! backtracking automorphism group search.

use crate::time::Instant;
use std::collections::VecDeque;

use crate::problem::Problem;

fn mix(h: u64, x: u64) -> u64 {
    // splitmix64 finalizer of the combined value
    let mut z = h ^ x.wrapping_add(0x9E3779B97F4A7C15).wrapping_add(h << 6).wrapping_add(h >> 2);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// Multiset hash contribution of one edge color.
fn ehash(e: u32) -> u64 {
    mix(0x5851F42D4C957F2D, e as u64) | 1
}

/// Canonical bits of a number (`-0.0` and `0.0` agree).
fn bits(x: f64) -> u64 {
    if x == 0.0 { 0 } else { x.to_bits() }
}

/// The colored graph of a model: vertices `0..n` are columns, `n..n+m` rows.
pub(super) struct Graph {
    n: usize,
    pub(super) nv: usize,
    start: Vec<usize>,
    /// `(neighbor, edge color)`, sorted by neighbor per vertex.
    adj: Vec<(u32, u32)>,
    color0: Vec<u32>,
}

impl Graph {
    pub(super) fn new(model: &Problem) -> Graph {
        let n = model.cols.len();
        let m = model.rows.len();
        let nv = n + m;
        // a row with only a lower side is negated: `a x >= l` == `-a x <= -l`
        let flip: Vec<bool> = model.rows.iter().map(|r| r.ub == f64::INFINITY && r.lb > f64::NEG_INFINITY).collect();
        let val = |i: usize, a: f64| bits(if flip[i] { -a } else { a });
        let mut vals: Vec<u64> = Vec::new();
        let mut deg = vec![0usize; nv];
        for (j, c) in model.cols.iter().enumerate() {
            for &(i, a) in &c.coefs {
                if a != 0.0 {
                    vals.push(val(i, a));
                    deg[j] += 1;
                    deg[n + i] += 1;
                }
            }
        }
        vals.sort_unstable();
        vals.dedup();
        let mut start = vec![0usize; nv + 1];
        for v in 0..nv {
            start[v + 1] = start[v] + deg[v];
        }
        let mut fill = start.clone();
        let mut adj = vec![(0u32, 0u32); start[nv]];
        for (j, c) in model.cols.iter().enumerate() {
            let mut list: Vec<(u32, u32)> = c
                .coefs
                .iter()
                .filter(|&&(_, a)| a != 0.0)
                .map(|&(i, a)| ((n + i) as u32, vals.binary_search(&val(i, a)).unwrap() as u32))
                .collect();
            list.sort_unstable();
            for &(r, e) in &list {
                adj[fill[j]] = (r, e);
                fill[j] += 1;
                let r = r as usize;
                adj[fill[r]] = (j as u32, e);
                fill[r] += 1;
            }
        }
        // initial colors: canonical order of the vertex attributes
        let mut keys: Vec<(u8, u64, u64, u64, u64)> = Vec::with_capacity(nv);
        for c in &model.cols {
            keys.push((0, c.integer as u64, bits(c.lb), bits(c.ub), bits(c.obj)));
        }
        for (i, r) in model.rows.iter().enumerate() {
            let (l, u) = if flip[i] { (-r.ub, -r.lb) } else { (r.lb, r.ub) };
            keys.push((1, bits(l), bits(u), 0, 0));
        }
        let mut uniq = keys.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let color0 = keys.iter().map(|k| uniq.binary_search(k).unwrap() as u32).collect();
        Graph { n, nv, start, adj, color0 }
    }

    fn nbrs(&self, v: usize) -> &[(u32, u32)] {
        &self.adj[self.start[v]..self.start[v + 1]]
    }

    /// Whether `gamma` (a bijection of the vertices) preserves colors and
    /// colored edges.
    fn is_automorphism(&self, gamma: &[u32]) -> bool {
        if (0..self.nv).any(|v| self.color0[v] != self.color0[gamma[v] as usize]) {
            return false;
        }
        for c in 0..self.n {
            let gc = gamma[c] as usize;
            let nb = self.nbrs(c);
            if gc == c && nb.iter().all(|&(r, _)| gamma[r as usize] == r) {
                continue;
            }
            let gnb = self.nbrs(gc);
            if gnb.len() != nb.len() {
                return false;
            }
            for &(r, e) in nb {
                let gr = gamma[r as usize];
                match gnb.binary_search_by_key(&gr, |&(x, _)| x) {
                    Ok(p) if gnb[p].1 == e => {}
                    _ => return false,
                }
            }
        }
        true
    }

    fn check_work(&self) -> u64 {
        self.adj.len() as u64 / 2 + self.nv as u64
    }

    /// Build the initial ordered partition from `self.color0`.
    fn initial_partition(&self) -> (Part, Vec<u32>) {
        let nv = self.nv;
        let mut lab: Vec<u32> = (0..nv as u32).collect();
        lab.sort_unstable_by_key(|&v| (self.color0[v as usize], v));
        let mut p = Part { lab, pos: vec![0; nv], color: vec![0; nv], len: vec![0; nv], ncells: 0 };
        let mut cells = Vec::new();
        let mut i = 0;
        while i < nv {
            let c = self.color0[p.lab[i] as usize];
            let mut j = i;
            while j < nv && self.color0[p.lab[j] as usize] == c {
                j += 1;
            }
            for q in i..j {
                p.color[p.lab[q] as usize] = i as u32;
            }
            p.len[i] = (j - i) as u32;
            p.ncells += 1;
            cells.push(i as u32);
            i = j;
        }
        for (q, &v) in p.lab.iter().enumerate() {
            p.pos[v as usize] = q as u32;
        }
        (p, cells)
    }
}

/// An ordered partition: cells are ranges of `lab`, named by their start.
#[derive(Clone)]
struct Part {
    lab: Vec<u32>,
    pos: Vec<u32>,
    /// Cell (start) of every vertex.
    color: Vec<u32>,
    /// `len[s]`: size of the cell starting at `s`.
    len: Vec<u32>,
    ncells: usize,
}

struct Refiner {
    acc: Vec<u64>,
    mark: Vec<u32>,
    stamp: u32,
    touched: Vec<u32>,
    inq: Vec<bool>,
    queue: VecDeque<u32>,
    pub(super) work: u64,
}

impl Refiner {
    fn new(nv: usize) -> Refiner {
        Refiner {
            acc: vec![0; nv],
            mark: vec![0; nv],
            stamp: 0,
            touched: Vec::new(),
            inq: vec![false; nv],
            queue: VecDeque::new(),
            work: 0,
        }
    }

    /// Refine `p` to an equitable partition, starting from the given
    /// splitter cells. Returns the trace.
    fn refine(&mut self, g: &Graph, p: &mut Part, init: &[u32]) -> u64 {
        let mut trace = 0u64;
        for &s in init {
            if !self.inq[s as usize] {
                self.inq[s as usize] = true;
                self.queue.push_back(s);
            }
        }
        let mut parts: Vec<(usize, usize)> = Vec::new();
        let mut group: Vec<u32> = Vec::new();
        while let Some(s) = self.queue.pop_front() {
            let s = s as usize;
            self.inq[s] = false;
            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp == 0 {
                self.mark.fill(0);
                self.stamp = 1;
            }
            self.touched.clear();
            for k in s..s + p.len[s] as usize {
                let v = p.lab[k] as usize;
                let nb = g.nbrs(v);
                self.work += nb.len() as u64 + 1;
                for &(u, e) in nb {
                    let u = u as usize;
                    if self.mark[u] != self.stamp {
                        self.mark[u] = self.stamp;
                        self.acc[u] = 0;
                        self.touched.push(u as u32);
                    }
                    self.acc[u] = self.acc[u].wrapping_add(ehash(e));
                }
            }
            {
                let (color, acc) = (&p.color, &self.acc);
                self.touched.sort_unstable_by_key(|&u| (color[u as usize], acc[u as usize]));
            }
            self.work += self.touched.len() as u64;
            trace = mix(trace, s as u64);
            let mut i = 0;
            while i < self.touched.len() {
                let c = p.color[self.touched[i] as usize] as usize;
                let mut j = i;
                while j < self.touched.len() && p.color[self.touched[j] as usize] as usize == c {
                    j += 1;
                }
                let size = p.len[c] as usize;
                let t = j - i;
                group.clear();
                group.extend_from_slice(&self.touched[i..j]);
                i = j;
                let (k0, k1) = (self.acc[group[0] as usize], self.acc[group[t - 1] as usize]);
                trace = mix(trace, ((c as u64) << 32) ^ t as u64);
                if size == 1 || (t == size && k0 == k1) {
                    trace = mix(trace, k0);
                    continue;
                }
                // touched vertices to the end of the cell, in key order
                let base = c + size - t;
                for (k, &u) in group.iter().enumerate() {
                    let target = base + k;
                    let from = p.pos[u as usize] as usize;
                    let y = p.lab[target];
                    p.lab.swap(from, target);
                    p.pos[y as usize] = from as u32;
                    p.pos[u as usize] = target as u32;
                }
                parts.clear();
                if t < size {
                    parts.push((c, size - t));
                }
                let mut k = 0;
                while k < t {
                    let key = self.acc[group[k] as usize];
                    let mut l = k;
                    while l < t && self.acc[group[l] as usize] == key {
                        l += 1;
                    }
                    parts.push((base + k, l - k));
                    trace = mix(trace, key ^ ((l - k) as u64).rotate_left(40));
                    k = l;
                }
                for &(ps, pl) in &parts[1..] {
                    for q in ps..ps + pl {
                        p.color[p.lab[q] as usize] = ps as u32;
                    }
                    p.len[ps] = pl as u32;
                }
                p.len[c] = parts[0].1 as u32;
                p.ncells += parts.len() - 1;
                self.work += size as u64;
                // Hopcroft: a queued cell is split into queued parts; else
                // all parts but the (first) largest are queued
                let skip = if self.inq[c] {
                    0
                } else {
                    let mut li = 0;
                    for (q, &(_, pl)) in parts.iter().enumerate() {
                        if pl > parts[li].1 {
                            li = q;
                        }
                    }
                    li
                };
                for (q, &(ps, _)) in parts.iter().enumerate() {
                    if (q != skip || q == 0 && self.inq[c]) && !self.inq[ps] {
                        self.inq[ps] = true;
                        self.queue.push_back(ps as u32);
                    }
                }
            }
        }
        trace
    }

    /// Individualize `v` (it becomes the singleton at the start of its cell)
    /// and refine. Returns the trace.
    fn individualize(&mut self, g: &Graph, p: &mut Part, v: u32) -> u64 {
        let s = p.color[v as usize] as usize;
        let size = p.len[s] as usize;
        if size == 1 {
            return 0;
        }
        let from = p.pos[v as usize] as usize;
        let y = p.lab[s];
        p.lab.swap(from, s);
        p.pos[y as usize] = from as u32;
        p.pos[v as usize] = s as u32;
        p.len[s] = 1;
        p.len[s + 1] = (size - 1) as u32;
        for q in s + 1..s + size {
            p.color[p.lab[q] as usize] = (s + 1) as u32;
        }
        p.ncells += 1;
        self.work += size as u64;
        self.refine(g, p, &[s as u32])
    }

    fn verify_automorphism(&mut self, g: &Graph, gamma: &[u32]) -> bool {
        self.work += g.check_work();
        g.is_automorphism(gamma)
    }
}

/// Union-find over vertices (orbits of the generators found so far).
pub(super) struct Uf(Vec<u32>);

impl Uf {
    pub(super) fn new(n: usize) -> Uf {
        Uf((0..n as u32).collect())
    }
    pub(super) fn find(&mut self, mut x: usize) -> usize {
        while self.0[x] as usize != x {
            let p = self.0[x] as usize;
            self.0[x] = self.0[p];
            x = p;
        }
        x
    }
    pub(super) fn union(&mut self, a: usize, b: usize) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            self.0[hi] = lo as u32;
        }
    }
}

/// Work and time limits of the search.
pub(super) struct Budget {
    pub(super) deadline: Instant,
    pub(super) work: u64,
}

/// Search state: the left path and the generators found.
struct Search<'g> {
    g: &'g Graph,
    rf: Refiner,
    /// `path[k]`: left partition before individualizing at level `k`.
    path: Vec<Part>,
    targets: Vec<usize>,
    lefts: Vec<u32>,
    /// `traces[k]`: trace of the refinement from `path[k]` to `path[k+1]`.
    traces: Vec<u64>,
    budget: Budget,
    aborted: bool,
}

impl<'g> Search<'g> {
    fn out_of_budget(&mut self) -> bool {
        if self.rf.work > self.budget.work || Instant::now() >= self.budget.deadline {
            self.aborted = true;
        }
        self.aborted
    }

    /// The automorphism candidate mapping the singletons of `path[k]` to
    /// those of `r` and fixing the (equal) non-singleton cells.
    fn shortcut(&self, k: usize, r: &Part) -> Option<Vec<u32>> {
        let l = &self.path[k];
        let mut gamma = vec![0u32; self.g.nv];
        let mut i = 0;
        while i < self.g.nv {
            let sz = l.len[i] as usize;
            if r.len[i] as usize != sz {
                return None;
            }
            if sz == 1 {
                gamma[l.lab[i] as usize] = r.lab[i];
            } else {
                for q in i..i + sz {
                    let x = l.lab[q];
                    if r.color[x as usize] as usize != i {
                        return None;
                    }
                    gamma[x as usize] = x;
                }
            }
            i += sz;
        }
        Some(gamma)
    }

    /// Depth-first search for an automorphism mapping `path[k]` to `r`.
    fn search_right(&mut self, k: usize, r: Part) -> Option<Vec<u32>> {
        struct Frame {
            k: usize,
            part: Part,
            cands: Vec<u32>,
            next: usize,
        }
        let d = self.targets.len();
        let mut stack: Vec<Frame> = Vec::new();
        let enter = |s: &mut Self, k: usize, r: Part, stack: &mut Vec<Frame>| -> Option<Vec<u32>> {
            if let Some(gamma) = s.shortcut(k, &r)
                && s.rf.verify_automorphism(s.g, &gamma)
            {
                return Some(gamma);
            }
            if k < d {
                let t = s.targets[k];
                let size = r.len[t] as usize;
                let mut cands: Vec<u32> = r.lab[t..t + size].to_vec();
                // the left vertex first (identity-like extensions are likely)
                if let Some(p) = cands.iter().position(|&u| u == s.lefts[k]) {
                    cands.swap(0, p);
                }
                stack.push(Frame { k, part: r, cands, next: 0 });
            }
            None
        };
        if let Some(gm) = enter(self, k, r, &mut stack) {
            return Some(gm);
        }
        while let Some(top) = stack.last_mut() {
            if top.next == top.cands.len() {
                stack.pop();
                continue;
            }
            let u = top.cands[top.next];
            top.next += 1;
            let k = top.k;
            let mut r2 = top.part.clone();
            if self.out_of_budget() {
                return None;
            }
            let tr = self.rf.individualize(self.g, &mut r2, u);
            if tr != self.traces[k] || r2.ncells != self.path[k + 1].ncells {
                continue;
            }
            if let Some(gm) = enter(self, k + 1, r2, &mut stack) {
                return Some(gm);
            }
        }
        None
    }
}

/// Generators (vertex permutations) of the automorphism group of `g`.
pub(super) fn automorphisms(g: &Graph, budget: Budget) -> (Vec<Vec<u32>>, bool) {
    let nv = g.nv;
    let mut rf = Refiner::new(nv);
    let (mut p, cells) = g.initial_partition();
    rf.refine(g, &mut p, &cells);
    // no non-singleton cell with a column: nothing to find for us
    let has_col_cell = (0..g.n).any(|j| p.len[p.color[j] as usize] > 1);
    if !has_col_cell {
        return (Vec::new(), false);
    }
    let mut s =
        Search { g, rf, path: vec![p], targets: Vec::new(), lefts: Vec::new(), traces: Vec::new(), budget, aborted: false };
    // left path (the stored partitions are bounded in memory)
    const MAX_STORED: usize = 12_000_000;
    loop {
        if s.out_of_budget() {
            break;
        }
        let last = s.path.last().unwrap();
        if last.ncells == nv || (s.path.len() + 1) * nv > MAX_STORED {
            break;
        }
        let mut t = 0;
        while last.len[t] == 1 {
            t += last.len[t] as usize;
        }
        let v = last.lab[t];
        let mut q = last.clone();
        let tr = s.rf.individualize(g, &mut q, v);
        s.targets.push(t);
        s.lefts.push(v);
        s.traces.push(tr);
        s.path.push(q);
    }
    let mut uf = Uf::new(nv);
    let mut gens: Vec<Vec<u32>> = Vec::new();
    'levels: for l in (0..s.targets.len()).rev() {
        let (t, v) = (s.targets[l], s.lefts[l]);
        let cell: Vec<u32> = {
            let pl = &s.path[l];
            pl.lab[t..t + pl.len[t] as usize].to_vec()
        };
        let mut failed_roots: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for &w in &cell {
            if w == v || uf.find(w as usize) == uf.find(v as usize) {
                continue;
            }
            let rw = uf.find(w as usize);
            if failed_roots.contains(&rw) {
                continue;
            }
            if s.out_of_budget() {
                break 'levels;
            }
            let mut r = s.path[l].clone();
            let tr = s.rf.individualize(g, &mut r, w);
            let found = if tr == s.traces[l] && r.ncells == s.path[l + 1].ncells { s.search_right(l + 1, r) } else { None };
            match found {
                Some(gamma) => {
                    for x in 0..nv {
                        if gamma[x] as usize != x {
                            uf.union(x, gamma[x] as usize);
                        }
                    }
                    if !failed_roots.is_empty() {
                        failed_roots = failed_roots.into_iter().map(|f| uf.find(f)).collect();
                    }
                    gens.push(gamma);
                }
                None => {
                    failed_roots.insert(rw);
                }
            }
        }
    }
    (gens, s.aborted)
}
