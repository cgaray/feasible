//! Conflict-graph clique and odd-hole cuts.

use super::cover::{Knapsack, knapsack_relaxation};
use super::{Cut, row_lists};

/// Clique table of a conflict graph on binary literals: literal `2j` is
/// `x_j = 1` and `2j + 1` is `x_j = 0`; any two literals of a clique cannot
/// both be true (Atamtürk, Nemhauser & Savelsbergh 2000).
#[derive(Debug, Clone, Default)]
pub(crate) struct CliqueTable {
    pub cliques: Vec<Vec<usize>>,
    /// Cliques containing each literal.
    pub lit_cliques: Vec<Vec<usize>>,
    /// Total clique entries (memory budget).
    size: usize,
}

/// Budget of clique table entries.
const CLIQUE_ENTRY_LIMIT: usize = 4_000_000;

impl CliqueTable {
    pub fn new(n: usize) -> CliqueTable {
        CliqueTable { cliques: Vec::new(), lit_cliques: vec![Vec::new(); 2 * n], size: 0 }
    }

    pub fn add(&mut self, lits: Vec<usize>) {
        if lits.len() < 2 || self.size + lits.len() > CLIQUE_ENTRY_LIMIT {
            return;
        }
        let id = self.cliques.len();
        for &l in &lits {
            self.lit_cliques[l].push(id);
        }
        self.size += lits.len();
        self.cliques.push(lits);
    }

    /// Conflicts implied by single rows (relaxed to binary knapsacks): two
    /// literals conflict if their weights exceed the capacity together.
    #[cfg(test)]
    pub fn from_model(model: &crate::problem::Problem, lb: &[f64], ub: &[f64]) -> CliqueTable {
        let deadline = crate::time::Instant::now() + std::time::Duration::from_secs(5);
        Self::with_conflicts(model, lb, ub, crate::presolve::mip::probing_info(model, deadline).0)
    }

    /// As [`from_model`](Self::from_model), with the probing conflicts given.
    pub fn with_conflicts(
        model: &crate::problem::Problem,
        lb: &[f64],
        ub: &[f64],
        conflicts: Vec<(usize, usize)>,
    ) -> CliqueTable {
        let n = model.cols.len();
        let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
        let rows = row_lists(model, model.rows.len());
        let mut ct = CliqueTable::new(n);
        for (i, row) in rows.iter().enumerate() {
            for (sign, rhs) in [(1.0, model.rows[i].ub), (-1.0, -model.rows[i].lb)] {
                if !rhs.is_finite() {
                    continue;
                }
                let Some(mut kn) = knapsack_relaxation(row, sign, rhs, lb, ub, &is_int) else { continue };
                ct.add_knapsack(&mut kn);
            }
        }
        // implications from probing that are not already edges
        let mut stamp = vec![usize::MAX; 2 * n];
        let mut last = usize::MAX;
        for (p, q) in conflicts {
            if p != last {
                last = p;
                for &c in &ct.lit_cliques[p] {
                    for &l in &ct.cliques[c] {
                        stamp[l] = p;
                    }
                }
            }
            if stamp[q] != p && p / 2 != q / 2 {
                ct.add(vec![p, q]);
            }
        }
        ct
    }

    fn add_knapsack(&mut self, kn: &mut Knapsack) {
        let b = kn.b;
        let eps = 1e-7 * (1.0 + b.abs());
        let items = &mut kn.items;
        if items.len() < 2 {
            return;
        }
        items.sort_by(|p, q| q.1.total_cmp(&p.1));
        let lit = |&(j, _, comp): &(usize, f64, bool)| 2 * j + comp as usize;
        // items with weight > b must be zero (no conflict needed here)
        let first = items.iter().position(|it| it.1 <= b + eps).unwrap_or(items.len());
        let items = &items[first..];
        if items.len() < 2 || items[0].1 + items[1].1 <= b + eps {
            return;
        }
        // largest t with w[t-1] + w[t] > b: items[0..=t] is a clique
        let mut t = 1;
        while t + 1 < items.len() && items[t].1 + items[t + 1].1 > b + eps {
            t += 1;
        }
        self.add(items[..=t].iter().map(lit).collect());
        // each later item conflicts with a prefix of that clique
        for i in t + 1..items.len() {
            let k = items[..=t].partition_point(|it| it.1 + items[i].1 > b + eps);
            if k == 0 {
                break;
            }
            let mut c: Vec<usize> = items[..k].iter().map(lit).collect();
            c.push(lit(&items[i]));
            self.add(c);
        }
    }

    /// Violated clique inequalities `sum_{l in K} l <= 1` found greedily from
    /// fractional seeds, extended to maximal cliques with zero-valued literals.
    pub(crate) fn clique_cuts(&self, x: &[f64], max_cuts: usize, deadline: Option<crate::time::Instant>) -> Vec<Cut> {
        let nl = self.lit_cliques.len();
        let val = |l: usize| if l.is_multiple_of(2) { x[l / 2] } else { 1.0 - x[l / 2] };
        let mut seeds: Vec<usize> =
            (0..nl).filter(|&l| !self.lit_cliques[l].is_empty() && (1e-6..=1.0 - 1e-6).contains(&val(l))).collect();
        seeds.sort_by(|&p, &q| val(q).total_cmp(&val(p)));
        let mut stamp = vec![0u32; nl];
        let mut cur = 0u32;
        let mut in_nbr = vec![false; nl];
        let mut cnt = vec![0u32; nl];
        let mut var_used = vec![false; nl / 2];
        let mut seen = std::collections::HashSet::new();
        let mut cuts = Vec::new();
        let mut nbr: Vec<usize> = Vec::new();
        let mut nb2: Vec<usize> = Vec::new();
        let neighbors = |l: usize, out: &mut Vec<usize>, stamp: &mut [u32], cur: &mut u32| {
            *cur += 1;
            out.clear();
            stamp[l] = *cur;
            for &c in &self.lit_cliques[l] {
                for &k in &self.cliques[c] {
                    if stamp[k] != *cur {
                        stamp[k] = *cur;
                        out.push(k);
                    }
                }
            }
        };
        'seeds: for &seed in seeds.iter().take(2000) {
            if deadline.is_some_and(|d| crate::time::Instant::now() >= d) {
                break;
            }
            neighbors(seed, &mut nbr, &mut stamp, &mut cur);
            for &k in &nbr {
                in_nbr[k] = true;
                cnt[k] = 1;
            }
            let mut clique = vec![seed];
            var_used[seed / 2] = true;
            let mut cand: Vec<usize> = nbr.iter().copied().filter(|&k| val(k) > 1e-9).collect();
            cand.sort_by(|&p, &q| val(q).total_cmp(&val(p)));
            let zeros: Vec<usize> = nbr.iter().copied().filter(|&k| val(k) <= 1e-9).collect();
            for &c in cand.iter().chain(&zeros) {
                if cnt[c] as usize != clique.len() || var_used[c / 2] {
                    continue;
                }
                // A single dense seed can take longer than the whole round.
                if clique.len().is_multiple_of(64) && deadline.is_some_and(|d| crate::time::Instant::now() >= d) {
                    break 'seeds;
                }
                clique.push(c);
                var_used[c / 2] = true;
                neighbors(c, &mut nb2, &mut stamp, &mut cur);
                for &k in &nb2 {
                    if in_nbr[k] {
                        cnt[k] += 1;
                    }
                }
            }
            for &k in &nbr {
                in_nbr[k] = false;
                cnt[k] = 0;
            }
            for &l in &clique {
                var_used[l / 2] = false;
            }
            let total: f64 = clique.iter().map(|&l| val(l)).sum();
            if total <= 1.0 + 1e-6 {
                continue;
            }
            clique.sort_unstable();
            if !seen.insert(clique.clone()) {
                continue;
            }
            // sum_{pos} x - sum_{neg} x <= 1 - #neg, stored as ">="
            let neg = clique.iter().filter(|&&l| l % 2 == 1).count() as f64;
            let coefs: Vec<(usize, f64)> = clique.iter().map(|&l| (l / 2, if l % 2 == 0 { -1.0 } else { 1.0 })).collect();
            let efficacy = (total - 1.0) / (clique.len() as f64).sqrt();
            cuts.push(Cut { coefs, rhs: neg - 1.0, efficacy, split: None });
        }
        cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
        cuts.truncate(max_cuts);
        cuts
    }

    /// Shortest odd-hole inequalities `sum_{l in C} l <= (|C| - 1) / 2` over the
    /// binary conflict graph (`CliqueTable`), separated via Dijkstra on the
    /// bipartite double cover (Padberg 1973; Hoffman & Padberg 1993).
    pub(crate) fn odd_hole_cuts(&self, x: &[f64], max_cuts: usize) -> Vec<Cut> {
        if self.cliques.is_empty() || max_cuts == 0 {
            return Vec::new();
        }
        let nl = self.lit_cliques.len();
        let val = |l: usize| if l.is_multiple_of(2) { x[l / 2] } else { 1.0 - x[l / 2] };
        // Active fractional literals in the conflict graph (capped for speed).
        let mut active: Vec<usize> =
            (0..nl).filter(|&l| !self.lit_cliques[l].is_empty() && (0.01..=0.99).contains(&val(l))).collect();
        if active.len() < 5 {
            return Vec::new();
        }
        active.sort_by(|&a, &b| val(b).total_cmp(&val(a)));
        active.truncate(300);
        let nv = active.len();
        let mut lit_to_v = vec![usize::MAX; nl];
        for (v, &l) in active.iter().enumerate() {
            lit_to_v[l] = v;
        }
        // Build adjacency lists on the active subgraph.
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
        let mut stamp = vec![0u32; nv];
        let mut cur = 0u32;
        for (u, &lu) in active.iter().enumerate() {
            cur += 1;
            stamp[u] = cur;
            for &cid in &self.lit_cliques[lu] {
                for &lk in &self.cliques[cid] {
                    let w = lit_to_v[lk];
                    if w != usize::MAX && stamp[w] != cur && (lu / 2) != (lk / 2) {
                        stamp[w] = cur;
                        adj[u].push(w);
                    }
                }
            }
        }
        if adj.iter().filter(|a| a.len() >= 2).count() < 5 {
            return Vec::new();
        }
        let has_edge = |u: usize, v: usize| -> bool { adj[u].contains(&v) };

        let mut cuts = Vec::new();
        let mut seen: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();
        let mut dist = vec![f64::INFINITY; 2 * nv];
        let mut prev = vec![usize::MAX; 2 * nv];
        let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, usize)>> = std::collections::BinaryHeap::new();

        for s in 0..nv {
            if adj[s].len() < 2 {
                continue;
            }
            dist.fill(f64::INFINITY);
            prev.fill(usize::MAX);
            heap.clear();
            let src = 2 * s;
            let dst = 2 * s + 1;
            dist[src] = 0.0;
            heap.push(std::cmp::Reverse((0.0f64.to_bits(), src)));
            let mut found = false;
            while let Some(std::cmp::Reverse((db, state))) = heap.pop() {
                let d = f64::from_bits(db);
                if d > dist[state] || d >= 1.0 - 1e-4 {
                    continue;
                }
                if state == dst {
                    found = true;
                    break;
                }
                let u = state / 2;
                let par = state & 1;
                let vu = val(active[u]);
                for &w in &adj[u] {
                    let nstate = 2 * w + (par ^ 1);
                    let edge_w = (1.0 - vu - val(active[w])).max(0.0) + 1e-6;
                    let nd = d + edge_w;
                    if nd < dist[nstate] && nd < 1.0 - 1e-4 {
                        dist[nstate] = nd;
                        prev[nstate] = state;
                        heap.push(std::cmp::Reverse((nd.to_bits(), nstate)));
                    }
                }
            }
            if !found {
                continue;
            }
            let mut cyc = Vec::new();
            let mut cur_s = dst;
            while cur_s != src && cur_s != usize::MAX {
                cur_s = prev[cur_s];
                if cur_s != usize::MAX {
                    cyc.push(cur_s / 2);
                }
            }
            if cyc.len() < 5 || cyc.len().is_multiple_of(2) {
                continue;
            }
            let mut improved = true;
            while improved && cyc.len() >= 5 {
                improved = false;
                let len = cyc.len();
                'chord: for i in 0..len {
                    for j in i + 2..len {
                        if i == 0 && j == len - 1 {
                            continue;
                        }
                        if has_edge(cyc[i], cyc[j]) {
                            let c1: Vec<usize> = cyc[i..=j].to_vec();
                            let mut c2: Vec<usize> = cyc[j..].to_vec();
                            c2.extend_from_slice(&cyc[..=i]);
                            cyc = if c1.len() % 2 == 1 { c1 } else { c2 };
                            improved = true;
                            break 'chord;
                        }
                    }
                }
            }
            if cyc.len() < 5 || cyc.len().is_multiple_of(2) {
                continue;
            }
            let mut lits: Vec<usize> = cyc.iter().map(|&v| active[v]).collect();
            let mut vars: Vec<usize> = lits.iter().map(|&l| l / 2).collect();
            vars.sort_unstable();
            vars.dedup();
            if vars.len() != lits.len() {
                continue;
            }
            let k = (lits.len() - 1) / 2;
            let total: f64 = lits.iter().map(|&l| val(l)).sum();
            if total <= k as f64 + 1e-5 {
                continue;
            }
            lits.sort_unstable();
            if !seen.insert(lits.clone()) {
                continue;
            }
            let neg = lits.iter().filter(|&&l| l % 2 == 1).count() as f64;
            let coefs: Vec<(usize, f64)> = lits.iter().map(|&l| (l / 2, if l % 2 == 0 { -1.0 } else { 1.0 })).collect();
            let efficacy = (total - k as f64) / (lits.len() as f64).sqrt();
            if efficacy > 1e-4 {
                cuts.push(Cut { coefs, rhs: neg - k as f64, efficacy, split: None });
            }
        }
        cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
        cuts.truncate(max_cuts);
        cuts
    }
}
