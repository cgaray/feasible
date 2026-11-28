//! Domain propagation index, implication trail, conflict clauses, and 1-UIP resolution.

use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering as AO};

use super::symmetry;
use crate::lp::LpData;

pub(super) const MAX_CLAUSES: usize = 10_000;

/// Maximum number of stored conflict constraints.
pub(super) const MAX_CONFLICTS: usize = 5000;

/// A globally valid constraint `lo <= sum coefs x <= hi` (internal space)
/// derived from an infeasibility proof.
pub(super) struct Conflict {
    pub(super) idx: Vec<usize>,
    pub(super) val: Vec<f64>,
    pub(super) lo: f64,
    pub(super) hi: f64,
}

/// A learned bound disjunction (conflict clause): at least one literal
/// holds in every improving solution. Literal `(j, true, v)` is `x_j >= v`,
/// `(j, false, v)` is `x_j <= v` (integer columns only).
pub(super) struct Clause {
    pub(super) lits: Vec<(u32, bool, f64)>,
}

/// Shared append-only log of learned constraints: workers index the
/// entries they have not seen yet; the oldest half is dropped when full.
pub(super) struct Log<T> {
    /// Sequence number of `items[0]`.
    base: u64,
    items: Vec<std::sync::Arc<T>>,
}

impl<T> Log<T> {
    pub(super) fn new(items: Vec<std::sync::Arc<T>>) -> Log<T> {
        Log { base: 0, items }
    }
    pub(super) fn push(&mut self, x: std::sync::Arc<T>, cap: usize) {
        self.items.push(x);
        if self.items.len() > cap {
            let k = self.items.len() - cap / 2;
            self.items.drain(..k);
            self.base += k as u64;
        }
    }
    pub(super) fn end(&self) -> u64 {
        self.base + self.items.len() as u64
    }
    pub(super) fn len(&self) -> usize {
        self.items.len()
    }
}

/// A worker's propagation index of the learned constraints: column
/// occurrences of the dual proofs and two watched literals per clause.
#[derive(Default)]
pub(super) struct PropIndex {
    lin: Vec<std::sync::Arc<Conflict>>,
    lin_occ: Vec<Vec<u32>>,
    lin_seen: u64,
    cls: Vec<std::sync::Arc<Clause>>,
    /// Positions of the two watched literals.
    cls_w: Vec<[u32; 2]>,
    /// Propagations and conflicts caused (kept when the index is trimmed).
    cls_act: Vec<u32>,
    /// Clauses watching a literal falsified by the bound `2 * col + upper`.
    watch: Vec<Vec<u32>>,
    cls_seen: u64,
    /// Row queue (model rows, then dual proofs) and membership flags.
    row_q: Vec<u32>,
    in_q: Vec<bool>,
    /// Reusable scratch buffers for symmetry propagation (avoids per-node allocations).
    sym_lb: Vec<f64>,
    sym_ub: Vec<f64>,
}

impl PropIndex {
    pub(super) fn add_lin(&mut self, c: std::sync::Arc<Conflict>) {
        let id = self.lin.len() as u32;
        for &j in &c.idx {
            self.lin_occ[j].push(id);
        }
        self.lin.push(c);
    }
    pub(super) fn add_clause(&mut self, c: std::sync::Arc<Clause>, act: u32) {
        if c.lits.len() < 2 {
            return;
        }
        let id = self.cls.len() as u32;
        for &(j, ge, _) in &c.lits[..2] {
            self.watch[2 * j as usize + ge as usize].push(id);
        }
        self.cls_w.push([0, 1]);
        self.cls_act.push(act);
        self.cls.push(c);
    }
    /// Index the entries of the shared logs not seen yet; trim to the
    /// limits (dual proofs: the newest half; clauses: the most active half).
    pub(super) fn sync(
        &mut self,
        n: usize,
        lin: &RwLock<Log<Conflict>>,
        lin_end: &AtomicU64,
        cls: &RwLock<Log<Clause>>,
        cls_end: &AtomicU64,
    ) {
        if self.lin_occ.len() != n {
            self.lin_occ = vec![Vec::new(); n];
            self.watch = vec![Vec::new(); 2 * n];
        }
        if lin_end.load(AO::Acquire) > self.lin_seen {
            let log = lin.read().unwrap();
            if log.end() > self.lin_seen {
                let start = self.lin_seen.max(log.base);
                for k in start..log.end() {
                    self.add_lin(log.items[(k - log.base) as usize].clone());
                }
                self.lin_seen = log.end();
            }
        }
        if cls_end.load(AO::Acquire) > self.cls_seen {
            let log = cls.read().unwrap();
            if log.end() > self.cls_seen {
                let start = self.cls_seen.max(log.base);
                for k in start..log.end() {
                    self.add_clause(log.items[(k - log.base) as usize].clone(), 0);
                }
                self.cls_seen = log.end();
            }
        }
        if self.lin.len() > MAX_CONFLICTS {
            let keep: Vec<_> = self.lin.split_off(self.lin.len() - MAX_CONFLICTS / 2);
            self.lin.clear();
            self.lin_occ.iter_mut().for_each(|v| v.clear());
            for c in keep {
                self.add_lin(c);
            }
        }
        if self.cls.len() > MAX_CLAUSES {
            let mut order: Vec<usize> = (0..self.cls.len()).collect();
            // most active first, then newest
            order.sort_by(|&a, &b| self.cls_act[b].cmp(&self.cls_act[a]).then(b.cmp(&a)));
            order.truncate(MAX_CLAUSES / 2);
            order.sort_unstable();
            let old_cls = std::mem::take(&mut self.cls);
            let old_act = std::mem::take(&mut self.cls_act);
            self.cls_w.clear();
            self.watch.iter_mut().for_each(|v| v.clear());
            for k in order {
                self.add_clause(old_cls[k].clone(), old_act[k] / 2);
            }
        }
    }

    /// Event-driven propagation of model rows, learned dual proofs, watched
    /// clauses, and symmetry breaking to a fixpoint starting from trail index
    /// `start_next`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn propagate_from(
        &mut self,
        data: &LpData,
        t: &mut Trail,
        start_next: usize,
        branch_path: &[(usize, u8)],
        lb: &mut [f64],
        ub: &mut [f64],
        all_rows: bool,
        sym: Option<&symmetry::Symmetry>,
        mut prop_model_row: impl FnMut(usize, &mut Trail, &mut [f64], &mut [f64]) -> Result<(), Option<Vec<u32>>>,
        mut prop_conflict: impl FnMut(&std::sync::Arc<Conflict>, &mut Trail, &mut [f64], &mut [f64]) -> Result<(), Option<Vec<u32>>>,
    ) -> Result<(), Option<Vec<u32>>> {
        let m = data.m;
        let n = data.n;
        let nl = self.lin.len();
        self.in_q.clear();
        self.in_q.resize(m + nl, all_rows);
        self.row_q.clear();
        if all_rows {
            self.row_q.extend((0..(m + nl) as u32).rev());
        }
        let budget = 20 * (m + nl) + 10_000;
        let mut work = 0;
        let mut next = start_next;
        loop {
            while next < t.ent.len() {
                let (j, upper) = (t.ent[next].0 as usize, t.ent[next].1);
                next += 1;
                for p in data.col_start[j]..data.col_start[j + 1] {
                    let i = data.row_idx[p];
                    if !self.in_q[i] {
                        self.in_q[i] = true;
                        self.row_q.push(i as u32);
                    }
                }
                for &c in &self.lin_occ[j] {
                    let k = m + c as usize;
                    if !self.in_q[k] {
                        self.in_q[k] = true;
                        self.row_q.push(k as u32);
                    }
                }
                self.clause_event(t, lb, ub, j, upper)?;
            }
            if let Some(i) = self.row_q.pop() {
                let i = i as usize;
                self.in_q[i] = false;
                work += 1;
                if work > budget {
                    break;
                }
                if i < m {
                    prop_model_row(i, t, lb, ub)?;
                } else {
                    prop_conflict(&self.lin[i - m], t, lb, ub)?;
                }
                continue;
            }
            let Some(s) = sym else { break };
            if self.sym_lb.len() != n {
                self.sym_lb.resize(n, 0.0);
                self.sym_ub.resize(n, 0.0);
            }
            self.sym_lb.copy_from_slice(lb);
            self.sym_ub.copy_from_slice(ub);
            if s.propagate_with_path(branch_path, lb, ub).is_none() {
                return Err(None);
            }
            let before = t.ent.len();
            for j in 0..n {
                if lb[j] > self.sym_lb[j] {
                    t.push(j, false, lb[j], Reason::Decision);
                }
                if ub[j] < self.sym_ub[j] {
                    t.push(j, true, ub[j], Reason::Decision);
                }
            }
            if t.ent.len() == before {
                break;
            }
        }
        Ok(())
    }

    /// Visit the clauses watching a literal that the new bound `(j, upper)`
    /// may have falsified: move the watch to another literal that is not
    /// false, or propagate the other watched literal, or fail.
    pub(super) fn clause_event(
        &mut self,
        t: &mut Trail,
        lb: &mut [f64],
        ub: &mut [f64],
        j: usize,
        upper: bool,
    ) -> Result<(), Option<Vec<u32>>> {
        let key = 2 * j + upper as usize;
        if self.watch[key].is_empty() {
            return Ok(());
        }
        let is_false = |l: (u32, bool, f64), lb: &[f64], ub: &[f64]| {
            let k = l.0 as usize;
            if l.1 { ub[k] < l.2 - 1e-9 } else { lb[k] > l.2 + 1e-9 }
        };
        let is_true = |l: (u32, bool, f64), lb: &[f64], ub: &[f64]| {
            let k = l.0 as usize;
            if l.1 { lb[k] >= l.2 - 1e-9 } else { ub[k] <= l.2 + 1e-9 }
        };
        let mut list = std::mem::take(&mut self.watch[key]);
        let mut res = Ok(());
        let mut k = 0;
        while k < list.len() {
            let c = list[k] as usize;
            let cl = self.cls[c].clone();
            let w = self.cls_w[c];
            let lit = |p: u32| cl.lits[p as usize];
            let key_of = |l: (u32, bool, f64)| 2 * l.0 as usize + l.1 as usize;
            let me = if key_of(lit(w[0])) == key { 0 } else { 1 };
            let other = lit(w[1 - me]);
            if !is_false(lit(w[me]), lb, ub) || is_true(other, lb, ub) {
                k += 1;
                continue;
            }
            if let Some(r) = (0..cl.lits.len() as u32).find(|&r| r != w[0] && r != w[1] && !is_false(lit(r), lb, ub)) {
                self.cls_w[c][me] = r;
                self.watch[key_of(lit(r))].push(c as u32);
                list.swap_remove(k);
                continue;
            }
            self.cls_act[c] += 1;
            if is_false(other, lb, ub) {
                let before = t.ent.len() as u32;
                res = Err(Some(cl.lits.iter().map(|&(v, ge, _)| t.at(v as usize, ge, before)).filter(|&e| e != NONE).collect()));
                break;
            }
            let (v, ge, b) = other;
            if ge {
                lb[v as usize] = b;
            } else {
                ub[v as usize] = b;
            }
            t.push(v as usize, !ge, b, Reason::Clause(cl.clone()));
            k += 1;
        }
        self.watch[key] = list;
        res
    }
}

/// Why a local bound was set (see `Trail`).
#[derive(Clone)]
pub(super) enum Reason {
    /// A branching decision, a bound passed on from an ancestor, or a bound
    /// from a propagator without explanations: a literal of conflicts.
    Decision,
    /// Model row (internal index), from its upper (`true`) or lower side.
    Row(u32, bool),
    /// Stored dual proof, from its upper or lower side.
    Lin(std::sync::Arc<Conflict>, bool),
    /// Conflict clause.
    Clause(std::sync::Arc<Clause>),
}

/// The local bound changes of a node in the order they were made, each with
/// its reason (an implication graph for conflict analysis).
#[derive(Default)]
pub(super) struct Trail {
    /// `(column, upper, new bound, reason, previous entry of the same
    /// column and side or NONE)`.
    pub(super) ent: Vec<(u32, bool, f64, Reason, u32)>,
    /// Latest entry per `2 * column + upper` (NONE: the global bound).
    pub(super) last: Vec<u32>,
    /// Start index of the current decision level (for 1-UIP conflict analysis).
    pub(super) cur_level: usize,
}

pub(super) const NONE: u32 = u32::MAX;

impl Trail {
    pub(super) fn reset(&mut self, n: usize) {
        self.ent.clear();
        self.last.clear();
        self.last.resize(2 * n, NONE);
        self.cur_level = 0;
    }
    pub(super) fn push(&mut self, j: usize, upper: bool, v: f64, r: Reason) {
        let k = 2 * j + upper as usize;
        self.ent.push((j as u32, upper, v, r, self.last[k]));
        self.last[k] = (self.ent.len() - 1) as u32;
    }
    pub(super) fn pop(&mut self) {
        if let Some((j, upper, _, _, prev)) = self.ent.pop() {
            self.last[2 * j as usize + upper as usize] = prev;
        }
    }
    /// Latest entry of `(j, upper)` before position `before`.
    pub(super) fn at(&self, j: usize, upper: bool, before: u32) -> u32 {
        let mut t = self.last[2 * j + upper as usize];
        while t != NONE && t >= before {
            t = self.ent[t as usize].4;
        }
        t
    }
}

/// Why propagation found a row infeasible.
pub(super) enum Fail {
    /// The activity range misses the upper (`true`) or lower side.
    Side(bool),
    /// The bounds of a column crossed.
    Col(usize),
}

/// The trail entries (latest before `before`) of the bounds that give
/// the activity bound of row `idx, val` on side `upper` (the minimum
/// activity for the upper side), except column `skip`: the bounds that are
/// tighter than the global ones.
#[allow(clippy::too_many_arguments)]
pub(super) fn row_reason(
    _is_int: &[bool],
    t: &Trail,
    idx: &[usize],
    val: &[f64],
    upper: bool,
    skip: usize,
    before: u32,
    out: &mut Vec<u32>,
) {
    for (&k, &a) in idx.iter().zip(val) {
        if k == skip {
            continue;
        }
        // minimum activity uses lb for a > 0; maximum activity flips it
        let use_ub = (a < 0.0) == upper;
        let e = t.at(k, use_ub, before);
        if e != NONE {
            out.push(e);
        }
    }
}

/// Resolve an initial conflict back to decisions on the trail: every
/// implied bound is replaced by the bounds of its reason (reasons only use
/// earlier entries, so one backward sweep suffices). The result is the
/// clause of the negated decisions ("all-decision" conflict; Achterberg
/// 2007), or `None` if it is longer than `max_len`. `row(i)` gives model
/// row `i`.
pub(super) fn resolve<'r>(
    t: &Trail,
    init: &[u32],
    max_len: usize,
    is_int: &[bool],
    row: &dyn Fn(usize) -> (&'r [usize], &'r [f64]),
) -> Option<Clause> {
    let mut mark = vec![false; t.ent.len()];
    let lvl = t.cur_level.min(t.ent.len());
    let mut cur_cnt = 0usize;
    for &e in init {
        let eu = e as usize;
        if !mark[eu] {
            mark[eu] = true;
            if eu >= lvl {
                cur_cnt += 1;
            }
        }
    }
    let mut emitted: Vec<usize> = Vec::new();
    let mut lits: Vec<(u32, bool, f64)> = Vec::new();
    let mut reason = Vec::new();
    for e in (0..t.ent.len()).rev() {
        if !mark[e] {
            continue;
        }
        let (j, upper, _, ref r, _) = t.ent[e];
        // First UIP: when only one marked entry remains in the current decision
        // level and it is an integer variable, emit its negation directly instead
        // of expanding all the way back to the decisions (yields shorter, stronger
        // clauses). Continuous trail entries are always expanded through their
        // reasons back to integer bounds.
        let is_uip = e >= lvl && cur_cnt == 1 && is_int[j as usize];
        if e >= lvl {
            cur_cnt -= 1;
        }
        reason.clear();
        if is_uip || matches!(r, Reason::Decision) {
            if !is_int[j as usize] {
                return None;
            }
            emitted.push(e);
            if emitted.len() > max_len * 2 {
                return None;
            }
            continue;
        }
        match r {
            Reason::Decision => unreachable!(),
            Reason::Row(i, side) => {
                let (idx, val) = row(*i as usize);
                row_reason(is_int, t, idx, val, *side, j as usize, e as u32, &mut reason);
            }
            Reason::Lin(c, side) => row_reason(is_int, t, &c.idx, &c.val, *side, j as usize, e as u32, &mut reason),
            Reason::Clause(c) => {
                for &(k, ge, _) in &c.lits {
                    // every literal but the propagated one (which set the
                    // bound `upper` of j, so it is `(j, !upper)`) is false;
                    // another literal on j itself is falsified by the other
                    // bound of j
                    if !(k == j && ge != upper) {
                        // literal x_k >= w is false by the upper bound of k
                        let f = t.at(k as usize, ge, e as u32);
                        if f != NONE {
                            reason.push(f);
                        }
                    }
                }
            }
        }
        for &f in &reason {
            let fu = f as usize;
            if !mark[fu] {
                mark[fu] = true;
                if fu >= lvl {
                    cur_cnt += 1;
                }
            }
        }
    }
    // Clause minimization (Sorensson & Biere): drop any emitted literal whose
    // reason entries are all already implied by other emitted literals.
    let mut in_clause = vec![false; t.ent.len()];
    for &e in &emitted {
        in_clause[e] = true;
    }
    let mut keep_lits = Vec::with_capacity(emitted.len());
    for &e in &emitted {
        let (j, upper, v, ref r, _) = t.ent[e];
        let redundant = if matches!(r, Reason::Decision) {
            false
        } else {
            reason.clear();
            match r {
                Reason::Decision => unreachable!(),
                Reason::Row(i, side) => {
                    let (idx, val) = row(*i as usize);
                    row_reason(is_int, t, idx, val, *side, j as usize, e as u32, &mut reason);
                }
                Reason::Lin(c, side) => row_reason(is_int, t, &c.idx, &c.val, *side, j as usize, e as u32, &mut reason),
                Reason::Clause(c) => {
                    for &(k, ge, _) in &c.lits {
                        if !(k == j && ge != upper) {
                            let f = t.at(k as usize, ge, e as u32);
                            if f != NONE {
                                reason.push(f);
                            }
                        }
                    }
                }
            }
            !reason.is_empty() && reason.iter().all(|&f| in_clause[f as usize])
        };
        if !redundant {
            keep_lits.push(if upper { (j, true, v + 1.0) } else { (j, false, v - 1.0) });
        }
    }
    lits.extend(keep_lits);
    // one literal per column and direction: the weakest (the others imply it)
    lits.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(if a.1 { a.2.total_cmp(&b.2) } else { b.2.total_cmp(&a.2) }));
    lits.dedup_by(|b, a| a.0 == b.0 && a.1 == b.1);
    if lits.is_empty() || lits.len() > max_len {
        return None;
    }
    Some(Clause { lits })
}
