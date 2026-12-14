use crate::exact::vipr::OriginalBounds;
use crate::{CertificateStats, Error, Model, Options, Outcome};
use std::io::Write;

impl crate::io::DecimalModel {
    /// Certify the input with each integer rounding justified in the proof.
    pub fn write_certificate(&self, opts: &Options, out: impl Write) -> Result<(Outcome, CertificateStats), Error> {
        self.check_options(opts)?;
        self.model().certify_input(opts, out, &self.original)
    }
}

impl Model {
    /// Solve the model and write a VIPR certificate of the result to `out`:
    /// a proof that an independent checker (such as `tools/vipr_check.py`)
    /// can verify in exact arithmetic. For an optimal MIP it proves that no
    /// solution is better than the reported one by more than `opts.mip_gap`
    /// (relative; exactly optimal when the objective is integral); for an
    /// infeasible one that no solution exists.
    ///
    /// The proof is a separate branch-and-bound (with certified root cuts),
    /// so it can take much longer than the solve itself on hard models.
    /// `opts.time_limit` bounds the solve and the proof together,
    /// `opts.node_limit` the proof's nodes, and `opts.interrupt` stops it;
    /// a proof that stops early returns an error and writes nothing.
    pub fn write_certificate(&self, opts: &Options, out: impl Write) -> Result<(Outcome, CertificateStats), Error> {
        self.certify_input(opts, out, &OriginalBounds::new())
    }

    fn certify_input(
        &self,
        opts: &Options,
        out: impl Write,
        original: &OriginalBounds,
    ) -> Result<(Outcome, CertificateStats), Error> {
        if self.prob.has_quadratic() || self.prob.has_extensions() {
            return Err(Error::Unsupported("certificates do not support quadratic, indicator, or SOS constraints".into()));
        }
        let started = crate::time::Instant::now();
        let outcome = self.solve(opts)?;
        self.certify_outcome(opts, out, original, started, outcome)
    }
}
