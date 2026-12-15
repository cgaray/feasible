//! During a row sweep, redundant rows may share a dense column. Keep
//! row-only queries available while that column still contains dead entries.

use super::{Op, Work};

pub(super) struct RowBatch<'a> {
    work: &'a mut Work,
    touched: Vec<usize>,
}

pub(super) struct Row<'a> {
    pub entries: &'a [(usize, f64)],
    pub bounds: (f64, f64),
}

impl<'a> RowBatch<'a> {
    pub(super) fn new(work: &'a mut Work) -> Self {
        Self { work, touched: Vec::new() }
    }

    pub(super) fn row(&self, i: usize) -> Option<Row<'_>> {
        let w = &self.work;
        w.row_alive[i].then(|| Row { entries: &w.rows[i], bounds: (w.rl[i], w.ru[i]) })
    }

    pub(super) fn bounds(&self, j: usize) -> (f64, f64) {
        (self.work.cl[j], self.work.cu[j])
    }

    pub(super) fn is_integer(&self, j: usize) -> bool {
        self.work.integer[j]
    }

    pub(super) fn round_int(&self, j: usize, l: f64, u: f64) -> (f64, f64) {
        self.work.round_int(j, l, u)
    }

    pub(super) fn activity_bounds(&self, i: usize) -> (f64, f64, f64) {
        self.work.activity_bounds(i)
    }

    pub(super) fn drop_row(&mut self, i: usize) {
        let w = &mut self.work;
        w.ops.push(Op::DropRow { i });
        self.touched.extend(w.rows[i].drain(..).map(|(j, _)| j));
        w.row_alive[i] = false;
        w.row_dirty[i] = true;
    }

    /// Full access (including postsolve snapshots) requires both matrix views.
    pub(super) fn work_mut(&mut self) -> &mut Work {
        self.flush();
        self.work
    }

    fn flush(&mut self) {
        let w = &mut self.work;
        self.touched.sort_unstable();
        self.touched.dedup();
        for j in self.touched.drain(..) {
            w.cols[j].retain(|&(i, _)| w.row_alive[i]);
        }
    }
}

impl Drop for RowBatch<'_> {
    fn drop(&mut self) {
        self.flush();
    }
}
