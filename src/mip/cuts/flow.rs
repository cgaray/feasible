//! Network flow dicut and multi-commodity cutset MIR cuts.

use super::mir::{MirScratch, mir_from};
use super::{Cut, row_lists};

/// Arc of a detected single-commodity flow network: continuous flow column
/// `x` from node `tail` to node `head` (`OUTSIDE` for flow entering or
/// leaving the network), with `x <= cap * y` for a binary `y`, or `x <= cap`
/// (`y = None`).
#[derive(Debug, Clone, Copy)]
struct FlowArc {
    tail: usize,
    head: usize,
    y: Option<usize>,
    cap: f64,
}

const OUTSIDE: usize = usize::MAX;

/// Single-commodity flow structure of a model: node rows
/// `l_r <= sum_{a in in(r)} x_a - sum_{a in out(r)} x_a <= u_r` whose columns
/// are non-negative continuous flows appearing with `+1` in at most one node
/// row (head) and `-1` in at most one (tail).
#[derive(Debug, Clone, Default)]
pub(crate) struct FlowNetwork {
    lo: Vec<f64>,
    hi: Vec<f64>,
    arcs: Vec<FlowArc>,
}

impl FlowNetwork {
    pub fn from_model(model: &crate::problem::Problem, lb: &[f64], ub: &[f64]) -> Option<FlowNetwork> {
        let m = model.rows.len();
        let n = model.cols.len();
        let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
        let rows = row_lists(model, m);
        let flow_col = |j: usize| !is_int[j] && lb[j] == 0.0;
        let mut node_row: Vec<bool> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| {
                r.len() >= 2
                    && (model.rows[i].lb.is_finite() || model.rows[i].ub.is_finite())
                    && r.iter().all(|&(j, a)| flow_col(j) && a.abs() == 1.0)
            })
            .collect();
        // a column with two +1 (or two -1) entries in node rows is no arc
        let mut head = vec![OUTSIDE; n];
        let mut tail = vec![OUTSIDE; n];
        let mut bad = vec![false; n];
        for (i, r) in rows.iter().enumerate() {
            if !node_row[i] {
                continue;
            }
            for &(j, a) in r {
                let slot = if a > 0.0 { &mut head[j] } else { &mut tail[j] };
                if *slot != OUTSIDE {
                    bad[j] = true;
                }
                *slot = i;
            }
        }
        for (i, r) in rows.iter().enumerate() {
            if node_row[i] && r.iter().any(|&(j, _)| bad[j]) {
                node_row[i] = false;
            }
        }
        // variable upper bounds x <= u y (y binary) from two-term rows
        let mut vub: Vec<Option<(usize, f64)>> = vec![None; n];
        for (i, r) in rows.iter().enumerate() {
            if r.len() != 2 {
                continue;
            }
            let ((j0, a0), (j1, a1)) = (r[0], r[1]);
            let (xj, a, y, c) = match (is_int[j0], is_int[j1]) {
                (false, true) => (j0, a0, j1, a1),
                (true, false) => (j1, a1, j0, a0),
                _ => continue,
            };
            if !(lb[y] == 0.0 && ub[y] == 1.0) || a == 0.0 {
                continue;
            }
            // a x + c y <= rhs with rhs = 0 and a > 0, or >= 0 with a < 0
            let le = model.rows[i].ub == 0.0 && a > 0.0;
            let ge = model.rows[i].lb == 0.0 && a < 0.0;
            if (le || ge) && -c / a > 0.0 {
                let u = -c / a;
                if vub[xj].is_none_or(|(_, v)| u < v) {
                    vub[xj] = Some((y, u));
                }
            }
        }
        let mut node_of = vec![usize::MAX; m];
        let mut lo = Vec::new();
        let mut hi = Vec::new();
        for i in 0..m {
            if node_row[i] {
                node_of[i] = lo.len();
                lo.push(model.rows[i].lb);
                hi.push(model.rows[i].ub);
            }
        }
        let mut arcs = Vec::new();
        for j in 0..n {
            let h = if head[j] != OUTSIDE && node_row[head[j]] { node_of[head[j]] } else { OUTSIDE };
            let t = if tail[j] != OUTSIDE && node_row[tail[j]] { node_of[tail[j]] } else { OUTSIDE };
            if h == OUTSIDE && t == OUTSIDE {
                continue;
            }
            let (y, cap) = match vub[j] {
                Some((y, u)) => (Some(y), u.min(ub[j])),
                None => (None, ub[j]),
            };
            arcs.push(FlowArc { tail: t, head: h, y, cap });
        }
        (lo.len() >= 2 && arcs.iter().any(|a| a.y.is_some())).then_some(FlowNetwork { lo, hi, arcs })
    }
}

/// Max-flow (Dinic) on a small graph with real capacities.
struct MaxFlow {
    adj: Vec<Vec<usize>>,
    to: Vec<usize>,
    cap: Vec<f64>,
    level: Vec<i32>,
    it: Vec<usize>,
}

impl MaxFlow {
    fn new(nv: usize) -> MaxFlow {
        MaxFlow { adj: vec![Vec::new(); nv], to: Vec::new(), cap: Vec::new(), level: vec![0; nv], it: vec![0; nv] }
    }
    fn edge(&mut self, u: usize, v: usize, c: f64) {
        self.adj[u].push(self.to.len());
        self.to.push(v);
        self.cap.push(c);
        self.adj[v].push(self.to.len());
        self.to.push(u);
        self.cap.push(0.0);
    }
    fn bfs(&mut self, s: usize) {
        self.level.fill(-1);
        self.level[s] = 0;
        let mut q = std::collections::VecDeque::from([s]);
        while let Some(u) = q.pop_front() {
            for &e in &self.adj[u] {
                let v = self.to[e];
                if self.cap[e] > 1e-12 && self.level[v] < 0 {
                    self.level[v] = self.level[u] + 1;
                    q.push_back(v);
                }
            }
        }
    }
    fn dfs(&mut self, u: usize, t: usize, f: f64) -> f64 {
        if u == t {
            return f;
        }
        while self.it[u] < self.adj[u].len() {
            let e = self.adj[u][self.it[u]];
            let v = self.to[e];
            if self.cap[e] > 1e-12 && self.level[v] == self.level[u] + 1 {
                let d = self.dfs(v, t, f.min(self.cap[e]));
                if d > 0.0 {
                    self.cap[e] -= d;
                    self.cap[e ^ 1] += d;
                    return d;
                }
            }
            self.it[u] += 1;
        }
        0.0
    }
    /// Flow from `s` to `t`, stopping once `limit` is reached; afterwards
    /// `source_reachable(v)` marks the source side of a minimum cut.
    fn run(&mut self, s: usize, t: usize, limit: f64) -> f64 {
        let mut flow = 0.0;
        loop {
            self.bfs(s);
            if self.level[t] < 0 || flow >= limit {
                return flow;
            }
            self.it.fill(0);
            loop {
                let f = self.dfs(s, t, f64::INFINITY);
                if f <= 0.0 {
                    break;
                }
                flow += f;
                if flow >= limit {
                    break;
                }
            }
        }
    }
    /// Whether vertex `v` is on the source side of the last residual min-cut.
    fn source_reachable(&self, v: usize) -> bool {
        self.level[v] >= 0
    }
    /// Vertices in `0..n` not reachable from the source in the residual graph.
    fn non_source_nodes(&self, n: usize) -> Vec<usize> {
        (0..n).filter(|&v| self.level[v] < 0).collect()
    }
    /// Boolean mask of vertices in `0..n` reachable from the source.
    fn source_mask(&self, n: usize) -> Vec<bool> {
        (0..n).map(|v| self.level[v] >= 0).collect()
    }
    /// Vertices in `0..n` that can reach sink `t` in the residual graph.
    fn sink_cut(&self, t: usize, n: usize, can_reach: &mut [bool]) -> Vec<usize> {
        can_reach.fill(false);
        can_reach[t] = true;
        let mut stack = vec![t];
        while let Some(v) = stack.pop() {
            for &e in &self.adj[v] {
                let w = self.to[e];
                if !can_reach[w] && self.cap[e ^ 1] > 1e-12 {
                    can_reach[w] = true;
                    stack.push(w);
                }
            }
        }
        (0..n).filter(|&r| can_reach[r]).collect()
    }
}

/// Cut-set (dicut) inequalities for fixed-charge network flows (cf. Ortega
/// & Wolsey 2003 for the uncapacitated case, Magnanti & Wong; the capacitated
/// form `sum min(u_a, D) y_a >= D` is the flow-cover relaxation of a node
/// set). For a node set `S` with net demand `D = sum_{r in S} l_r > 0`,
/// summing the node rows gives `x(in(S)) >= D + x(out(S)) >= D`, hence
///   `sum_{a in in(S)} min(cap_a, D) y_a >= D - sum_{fixed a in in(S)} min(cap_a, D)`.
/// Sets are found by max-flow from the supplies to a demand node with arc
/// capacities `min(cap_a, D) y*_a`. The same on the reversed network
/// (node rows' upper sides) gives cuts on the outflow of supply sets.
pub(crate) fn dicut_cuts(net: &FlowNetwork, x: &[f64], round: usize, max_cuts: usize) -> Vec<Cut> {
    let mut cuts = Vec::new();
    for reversed in [false, true] {
        dicuts_dir(net, x, round, reversed, max_cuts, &mut cuts);
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}

fn dicuts_dir(net: &FlowNetwork, x: &[f64], round: usize, reversed: bool, max_cuts: usize, cuts: &mut Vec<Cut>) {
    let nn = net.lo.len();
    // demands of the (possibly reversed) network
    let lo: Vec<f64> = if reversed { net.hi.iter().map(|&h| -h).collect() } else { net.lo.clone() };
    let ends = |a: &FlowArc| if reversed { (a.head, a.tail) } else { (a.tail, a.head) };
    let mut targets: Vec<usize> = (0..nn).filter(|&r| lo[r] > 1e-9 && lo[r].is_finite()).collect();
    if targets.is_empty() {
        return;
    }
    // rotate through the targets across rounds
    let per_round = 128.min(targets.len());
    let off = (round * per_round) % targets.len();
    targets.rotate_left(off);
    targets.truncate(per_round);
    let (out, src) = (nn, nn + 1);
    let mut seen: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();
    let mut in_s = vec![false; nn];
    let mut can_reach = vec![false; nn + 2];
    for &t in &targets {
        let dt = lo[t];
        let mut capv: Vec<f64> = net
            .arcs
            .iter()
            .map(|a| match a.y {
                Some(y) => a.cap.min(dt) * x[y].clamp(0.0, 1.0),
                None => a.cap.min(dt),
            })
            .collect();
        // nested cuts: after a cut, its arcs get their full capacity
        for _nest in 0..3 {
            let mut g = MaxFlow::new(nn + 2);
            g.edge(src, out, f64::INFINITY);
            for r in 0..nn {
                // supplies (and unbounded nodes) start on the source side
                if lo[r] < 0.0 {
                    g.edge(src, r, f64::INFINITY);
                }
            }
            for (k, a) in net.arcs.iter().enumerate() {
                let (tl, hd) = ends(a);
                if hd == OUTSIDE {
                    continue;
                }
                g.edge(if tl == OUTSIDE { out } else { tl }, hd, capv[k]);
            }
            let f = g.run(src, t, dt);
            if f >= dt * (1.0 - 1e-6) {
                break;
            }
            // forward cut: S = nodes not reachable from the source;
            // back cut: S = nodes that reach t in the residual graph
            let fwd = g.non_source_nodes(nn);
            let back = g.sink_cut(t, nn, &mut can_reach);
            let mut cut_arcs: Vec<usize> = Vec::new();
            for set in [fwd, back] {
                if set.is_empty() || !seen.insert(set.clone()) {
                    continue;
                }
                for &r in &set {
                    in_s[r] = true;
                }
                if let Some(cut) = dicut_for_set(net, &lo, &set, &in_s, reversed, x, &mut cut_arcs) {
                    cuts.push(cut);
                }
                for &r in &set {
                    in_s[r] = false;
                }
            }
            if cut_arcs.is_empty() {
                break;
            }
            for &k in &cut_arcs {
                capv[k] = net.arcs[k].cap.min(dt);
            }
            if cuts.len() >= 4 * max_cuts {
                return;
            }
        }
    }
}

/// The cut-set inequality of node set `set` (marked in `in_s`), if violated;
/// the arcs with binaries entering the set are appended to `arcs_in`.
fn dicut_for_set(
    net: &FlowNetwork,
    lo: &[f64],
    set: &[usize],
    in_s: &[bool],
    reversed: bool,
    x: &[f64],
    arcs_in: &mut Vec<usize>,
) -> Option<Cut> {
    let d: f64 = set.iter().map(|&r| lo[r]).sum();
    if !(d > 1e-9 && d.is_finite()) {
        return None;
    }
    let mut rhs = d;
    let mut ycoef: Vec<(usize, f64)> = Vec::new();
    for (k, a) in net.arcs.iter().enumerate() {
        let (tl, hd) = if reversed { (a.head, a.tail) } else { (a.tail, a.head) };
        let into = hd != OUTSIDE && in_s[hd] && (tl == OUTSIDE || !in_s[tl]);
        if !into {
            continue;
        }
        match a.y {
            Some(y) => {
                ycoef.push((y, a.cap.min(d)));
                arcs_in.push(k);
            }
            None if a.cap.is_finite() => rhs -= a.cap.min(d),
            None => return None,
        }
    }
    if rhs <= 1e-9 || ycoef.is_empty() {
        return None;
    }
    ycoef.sort_unstable_by_key(|&(j, _)| j);
    let mut coefs: Vec<(usize, f64)> = Vec::with_capacity(ycoef.len());
    for &(j, c) in &ycoef {
        match coefs.last_mut() {
            Some(l) if l.0 == j => l.1 += c,
            _ => coefs.push((j, c)),
        }
    }
    // scale so that the right-hand side is one
    for c in &mut coefs {
        c.1 /= rhs;
    }
    let lhs: f64 = coefs.iter().map(|&(j, c)| c * x[j]).sum();
    let norm = coefs.iter().map(|&(_, c)| c * c).sum::<f64>().sqrt();
    let efficacy = (1.0 - lhs) / norm;
    (efficacy > 1e-4).then_some(Cut { coefs, rhs: 1.0, efficacy, split: None })
}

/// Multi-commodity network with shared (modular) arc capacities:
/// commodity node rows (as in [`FlowNetwork`]), capacity rows
/// `sum_{x in F_a} x + (non-negative terms) - sum_t c_t y_t <= b_a` with
/// general-integer `y >= 0`, and physical nodes (classes of commodity rows
/// that are tails, or heads, of the same capacitated arc).
#[derive(Debug, Clone, Default)]
pub(crate) struct MultiNetwork {
    /// Commodity node rows: model row, commodity, physical node, bounds.
    rows: Vec<(usize, usize, usize, f64, f64)>,
    ncom: usize,
    nphys: usize,
    /// Flow columns: (column, tail, head) as indices into `rows`
    /// (`OUTSIDE` if none), and their capacity row index into `caps`.
    flows: Vec<(usize, usize, usize, Option<usize>)>,
    /// Capacity rows: right-hand side and integer terms `(y, c)` with c > 0.
    caps: Vec<(f64, Vec<(usize, f64)>)>,
}

fn uf_find(p: &mut [usize], mut a: usize) -> usize {
    while p[a] != a {
        p[a] = p[p[a]];
        a = p[a];
    }
    a
}

/// Each flow column can have at most one head and one tail. Drop the
/// largest conflicting row first, breaking ties by column, sign and row.
/// Removing a row can only resolve conflicts, so one ordered pass suffices.
fn prune_conflicts(rows: &[Vec<(usize, f64)>], keep: &mut [bool], n: usize) {
    let slot = |j: usize, a: f64| 2 * j + usize::from(a < 0.0);
    let mut count = vec![0usize; 2 * n];
    for (i, row) in rows.iter().enumerate() {
        if keep[i] {
            for &(j, a) in row {
                count[slot(j, a)] += 1;
            }
        }
    }
    let mut conflicts = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        if keep[i] {
            for &(j, a) in row {
                let k = slot(j, a);
                if count[k] > 1 {
                    conflicts.push((k, i));
                }
            }
        }
    }
    conflicts.sort_unstable_by_key(|&(k, i)| (std::cmp::Reverse(rows[i].len()), k, i));
    for (k, i) in conflicts {
        if keep[i] && count[k] > 1 {
            keep[i] = false;
            for &(j, a) in &rows[i] {
                count[slot(j, a)] -= 1;
            }
        }
    }
}

#[test]
fn removing_one_flow_row_can_resolve_several_conflicts() {
    // Removing the longer row 1 resolves conflicts in columns 0 and 2.
    // The negative entry is a tail and does not compete with the heads.
    let rows =
        vec![vec![(0, 1.0), (1, 1.0)], vec![(0, 1.0), (2, 1.0), (3, 1.0)], vec![(0, -1.0), (2, 1.0)], vec![(1, 1.0), (3, -1.0)]];
    let mut keep = [true; 4];
    prune_conflicts(&rows, &mut keep, 4);
    // Rows 0 and 3 still share a head. Ties drop the first row.
    assert_eq!(keep, [false, false, true, true]);
}

impl MultiNetwork {
    pub fn from_model(model: &crate::problem::Problem, lb: &[f64]) -> Option<MultiNetwork> {
        let m = model.rows.len();
        let n = model.cols.len();
        let is_int: Vec<bool> = model.cols.iter().map(|c| c.integer).collect();
        let rows = row_lists(model, m);
        let flow_col = |j: usize| !is_int[j] && lb[j] == 0.0;
        let mut cand: Vec<bool> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| {
                r.len() >= 2
                    && (model.rows[i].lb.is_finite() || model.rows[i].ub.is_finite())
                    && r.iter().all(|&(j, a)| flow_col(j) && a.abs() == 1.0)
            })
            .collect();
        prune_conflicts(&rows, &mut cand, n);
        let crow: Vec<_> = (0..m).filter(|&i| cand[i]).collect();
        let nr = crow.len();
        if nr < 2 {
            return None;
        }
        let mut col_ends = vec![None; n];
        for (node, &i) in crow.iter().enumerate() {
            for &(j, a) in &rows[i] {
                let (tail, head) = col_ends[j].get_or_insert((OUTSIDE, OUTSIDE));
                if a > 0.0 {
                    *head = node;
                } else {
                    *tail = node;
                }
            }
        }
        // capacity rows ("<=" form only)
        let mut caps: Vec<(f64, Vec<(usize, f64)>)> = Vec::new();
        let mut cap_of = vec![None; n];
        let mut phys: Vec<usize> = (0..nr).collect();
        for (i, r) in rows.iter().enumerate() {
            if cand[i] {
                continue;
            }
            for (sign, rhs) in [(1.0, model.rows[i].ub), (-1.0, -model.rows[i].lb)] {
                if !rhs.is_finite() {
                    continue;
                }
                let mut fl = Vec::new();
                let mut ys = Vec::new();
                let mut ok = true;
                for &(j, a0) in r {
                    let a = sign * a0;
                    if is_int[j] {
                        if a < 0.0 && lb[j] >= 0.0 {
                            ys.push((j, -a));
                        } else {
                            ok = false;
                        }
                    } else if a == 1.0 && col_ends[j].is_some() {
                        fl.push(j);
                    } else if !(a >= 0.0 && lb[j] >= 0.0) {
                        ok = false;
                    }
                }
                if !ok || fl.is_empty() || ys.is_empty() || fl.iter().any(|&j| cap_of[j].is_some()) {
                    continue;
                }
                // all flows of the arc share the physical tail and head
                let (t0, h0) = col_ends[fl[0]].unwrap();
                for &j in &fl[1..] {
                    let (t, h) = col_ends[j].unwrap();
                    for (p, q) in [(t0, t), (h0, h)] {
                        if p != OUTSIDE && q != OUTSIDE {
                            let (a, b) = (uf_find(&mut phys, p), uf_find(&mut phys, q));
                            phys[a] = b;
                        }
                    }
                }
                for &j in &fl {
                    cap_of[j] = Some(caps.len());
                }
                caps.push((rhs, ys));
            }
        }
        if caps.is_empty() {
            return None;
        }
        // commodities: components of commodity rows linked by flow columns
        let mut com: Vec<usize> = (0..nr).collect();
        for e in col_ends.iter().flatten() {
            if e.0 != OUTSIDE && e.1 != OUTSIDE {
                let (a, b) = (uf_find(&mut com, e.0), uf_find(&mut com, e.1));
                com[a] = b;
            }
        }
        let mut com_id = vec![usize::MAX; nr];
        let mut phys_id = vec![usize::MAX; nr];
        let (mut ncom, mut nphys) = (0, 0);
        let mut out_rows = Vec::with_capacity(nr);
        for r in 0..nr {
            let c = uf_find(&mut com, r);
            if com_id[c] == usize::MAX {
                com_id[c] = ncom;
                ncom += 1;
            }
            let p = uf_find(&mut phys, r);
            if phys_id[p] == usize::MAX {
                phys_id[p] = nphys;
                nphys += 1;
            }
            let i = crow[r];
            out_rows.push((i, com_id[c], phys_id[p], model.rows[i].lb, model.rows[i].ub));
        }
        let flows: Vec<(usize, usize, usize, Option<usize>)> =
            (0..n).filter_map(|j| col_ends[j].map(|(t, h)| (j, t, h, cap_of[j]))).collect();
        (nphys >= 2).then_some(MultiNetwork { rows: out_rows, ncom, nphys, flows, caps })
    }
}

/// Cut-set MIR inequalities for capacitated multi-commodity network design
/// (Magnanti, Mirchandani & Vachani 1995; Bienstock & Günlük 1996; Raack,
/// Koster, Orlowski & Wessäly 2011). For a set S of physical nodes, summing
/// each commodity's node rows over S gives `x_k(in(S)) >= D_k(S)`; adding
/// the commodities with `D_k(S) > 0` and using the capacity rows of the
/// arcs entering S gives the base inequality
///   `sum_{a in in(S)} sum_t c_ta y_ta >= sum_k D_k(S)^+ - sum_a b_a - fixed inflow`,
/// which is strengthened by c-MIR. Sets: all subsets when there are few
/// physical nodes, otherwise connected sets of up to three nodes and their
/// complements.
pub(crate) fn cutset_mir_cuts(
    net: &MultiNetwork,
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    is_int: &[bool],
    max_cuts: usize,
) -> Vec<Cut> {
    let n = x.len();
    let np = net.nphys;
    let mut sets: Vec<Vec<bool>> = Vec::new();
    if np <= 10 {
        for mask in 1u32..(1u32 << np) - 1 {
            sets.push((0..np).map(|p| mask & (1 << p) != 0).collect());
        }
    } else {
        // Gusfield (1990) Gomory-Hu cut tree over the physical LP-capacity graph:
        // discovers minimum-capacity cuts of arbitrary subset size in (np - 1)
        // small max-flow solves.
        if np <= 120 {
            let mut edge_w: std::collections::HashMap<(usize, usize), f64> = std::collections::HashMap::new();
            let mut arc_seen = vec![false; net.caps.len()];
            for &(_, t, h, c) in &net.flows {
                let Some(aid) = c else { continue };
                if t == OUTSIDE || h == OUTSIDE || arc_seen[aid] {
                    continue;
                }
                let (u, v) = (net.rows[t].2, net.rows[h].2);
                if u == v {
                    continue;
                }
                arc_seen[aid] = true;
                let (b, ref ys) = net.caps[aid];
                let cap_lp = (b + ys.iter().map(|&(y, cy)| cy * x[y]).sum::<f64>()).max(0.0) + 1e-6;
                let key = (u.min(v), u.max(v));
                *edge_w.entry(key).or_insert(0.0) += cap_lp;
            }
            if !edge_w.is_empty() {
                let edges: Vec<(usize, usize, f64)> = edge_w.into_iter().map(|((u, v), w)| (u, v, w)).collect();
                let mut parent = vec![0usize; np];
                let mut gh_seen: std::collections::HashSet<Vec<bool>> = std::collections::HashSet::new();
                for s in 1..np {
                    let t = parent[s];
                    let mut mf = MaxFlow::new(np);
                    for &(u, v, w) in &edges {
                        mf.edge(u, v, w);
                        mf.edge(v, u, w);
                    }
                    mf.run(s, t, f64::INFINITY);
                    let mask = mf.source_mask(np);
                    let cnt = mask.iter().filter(|&&b| b).count();
                    if cnt > 0 && cnt < np && gh_seen.insert(mask.clone()) {
                        let comp: Vec<bool> = mask.iter().map(|&b| !b).collect();
                        gh_seen.insert(comp.clone());
                        sets.push(mask);
                        sets.push(comp);
                    }
                    for v in (s + 1)..np {
                        if parent[v] == t && mf.source_reachable(v) {
                            parent[v] = s;
                        }
                    }
                }
            }
        }
        // connected sets of up to SET_SIZE physical nodes and their complements
        const SET_SIZE: usize = 3;
        const MAX_SETS: usize = 600;
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); np];
        for &(_, t, h, c) in &net.flows {
            if c.is_some() && t != OUTSIDE && h != OUTSIDE {
                let (a, b) = (net.rows[t].2, net.rows[h].2);
                if a != b && !adj[a].contains(&b) {
                    adj[a].push(b);
                    adj[b].push(a);
                }
            }
        }
        let mut found: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();
        let mut frontier: Vec<Vec<usize>> = (0..np).map(|p| vec![p]).collect();
        for size in 1..=SET_SIZE {
            let mut next = Vec::new();
            for set in frontier {
                if found.len() >= MAX_SETS {
                    break;
                }
                if !found.insert(set.clone()) {
                    continue;
                }
                if size < SET_SIZE {
                    for &p in &set {
                        for &q in &adj[p] {
                            if !set.contains(&q) {
                                let mut s2 = set.clone();
                                s2.push(q);
                                s2.sort_unstable();
                                next.push(s2);
                            }
                        }
                    }
                }
            }
            frontier = next;
        }
        let mut found: Vec<Vec<usize>> = found.into_iter().collect();
        found.sort_unstable_by_key(|s| (s.len(), s.clone()));
        for set in found {
            let mask: Vec<bool> = (0..np).map(|q| set.contains(&q)).collect();
            sets.push(mask.iter().map(|&b| !b).collect());
            sets.push(mask);
        }
    }
    let (vlb, vub) = (vec![None; n], vec![None; n]);
    let mut scratch = MirScratch { extra: Vec::new(), coef: vec![0.0; n], mark: vec![false; n], list: Vec::new() };
    let mut agg = vec![0.0; n];
    let mut in_agg = vec![false; n];
    let mut touched: Vec<usize> = Vec::new();
    let mut dk = vec![0.0f64; net.ncom];
    let mut arc_in = vec![false; net.caps.len()];
    let mut cuts = Vec::new();
    // Lazy disaggregated strong-linking cuts: when an arc capacity row has
    // `b == 0` and a single binary `y`, `x_j <= min(c_y, ub[j]) * y` is valid
    // for every feasible solution; separate whenever `ub[j] < c_y` and violated.
    for &(j, _, _, c) in &net.flows {
        let Some(aid) = c else { continue };
        let (b, ref ys) = net.caps[aid];
        if b.abs() > 1e-9 || ys.len() != 1 || !ub[j].is_finite() || ub[j] <= 1e-9 {
            continue;
        }
        let (y, cy) = ys[0];
        if !is_int[y] || lb[y] != 0.0 || ub[y] != 1.0 || ub[j] >= cy - 1e-6 {
            continue;
        }
        // ub[j] * y - x_j >= 0
        let viol = x[j] - ub[j] * x[y];
        let norm = (1.0 + ub[j] * ub[j]).sqrt();
        if viol > 1e-6 && viol / norm > 1e-4 {
            let coefs = if j < y { vec![(j, -1.0), (y, ub[j])] } else { vec![(y, ub[j]), (j, -1.0)] };
            cuts.push(Cut { coefs, rhs: 0.0, efficacy: viol / norm, split: None });
        }
    }
    for set in &sets {
        for reversed in [false, true] {
            dk.fill(0.0);
            for &(_, k, p, l, u) in &net.rows {
                if set[p] {
                    dk[k] += if reversed { -u } else { l };
                }
            }
            let mut d: f64 = dk.iter().filter(|&&v| v > 1e-9).sum();
            if !(d > 1e-9 && d.is_finite()) {
                continue;
            }
            arc_in.fill(false);
            let mut ok = true;
            for &(j, t, h, c) in &net.flows {
                let (t, h) = if reversed { (h, t) } else { (t, h) };
                if h == OUTSIDE || !set[net.rows[h].2] || (t != OUTSIDE && set[net.rows[t].2]) {
                    continue;
                }
                if dk[net.rows[h].1] <= 1e-9 {
                    continue; // commodity not counted
                }
                match c {
                    Some(a) => arc_in[a] = true,
                    None if ub[j].is_finite() => d -= ub[j],
                    None => ok = false,
                }
            }
            if !ok {
                continue;
            }
            for (a, &(b, ref ys)) in net.caps.iter().enumerate() {
                if !arc_in[a] {
                    continue;
                }
                d -= b;
                for &(y, c) in ys {
                    if !in_agg[y] {
                        in_agg[y] = true;
                        touched.push(y);
                    }
                    agg[y] -= c;
                }
            }
            // the rounding can only cut off points where the base inequality
            // has slack below the largest module (heuristic filter)
            let slack: f64 = touched.iter().map(|&y| -agg[y] * x[y]).sum::<f64>() - d;
            let cmax = touched.iter().fold(0.0f64, |a, &y| a.max(-agg[y]));
            if d > 1e-9 && !touched.is_empty() && slack < cmax {
                // "<=" form: -sum c y <= -d
                if let Some(cut) = mir_from(&agg, &touched, -d, x, lb, ub, is_int, &vlb, &vub, &mut scratch) {
                    cuts.push(cut);
                }
                cuts.append(&mut scratch.extra);
            }
            for &y in &touched {
                agg[y] = 0.0;
                in_agg[y] = false;
            }
            touched.clear();
        }
    }
    cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    cuts.truncate(max_cuts);
    cuts
}
