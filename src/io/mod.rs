//! Reading and writing problems in MPS and CPLEX LP formats.

pub mod lp;
pub mod mps;

use std::io::Read;
use std::path::Path;

use flate2::read::MultiGzDecoder;

use crate::Model;
pub use mps::MpsFormat;

/// Errors of the readers and writers are the crate's [`Error`].
pub use crate::Error;

pub(crate) fn parse_err<T>(line: usize, msg: impl Into<String>) -> Result<T, Error> {
    Err(Error::Parse { line, msg: msg.into() })
}

/// Format a number compactly and so that it reads back exactly.
pub(crate) fn fmt_num(v: f64) -> String {
    let a = v.abs();
    if v == 0.0 {
        "0".to_string()
    } else if (1e-4..1e15).contains(&a) {
        format!("{v}")
    } else {
        format!("{v:e}")
    }
}

/// Bound classification used by the writers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Bnd {
    Free,
    Lower(f64),
    Upper(f64),
    Double(f64, f64),
    Fixed(f64),
}

pub(crate) fn classify(l: f64, u: f64) -> Bnd {
    match (l.is_finite(), u.is_finite()) {
        (false, false) => Bnd::Free,
        (true, false) => Bnd::Lower(l),
        (false, true) => Bnd::Upper(u),
        (true, true) if l == u => Bnd::Fixed(l),
        (true, true) => Bnd::Double(l, u),
    }
}

/// Upper bound on decompressed gzip output size to guard against zip bombs.
const MAX_DECOMPRESSED_BYTES: usize = 512 * 1024 * 1024;

/// Read a text file, decompressing it if it is gzip-compressed (detected by
/// its content, not its name).
pub fn read_to_string(path: impl AsRef<Path>) -> Result<String, Error> {
    let path = path.as_ref();
    let bytes = std::fs::read(path)?;
    let bytes = if bytes.starts_with(&[0x1f, 0x8b]) { decompress_gzip(&bytes)? } else { bytes };
    String::from_utf8(bytes).map_err(|e| Error::Parse { line: 0, msg: format!("not UTF-8 text: {e}") })
}

#[doc(hidden)]
pub fn decompress_gzip(data: &[u8]) -> Result<Vec<u8>, Error> {
    if !data.starts_with(&[0x1f, 0x8b]) {
        return Err(Error::Parse { line: 0, msg: "gzip: not a gzip stream".into() });
    }
    let mut decoder = MultiGzDecoder::new(data).take((MAX_DECOMPRESSED_BYTES + 1) as u64);
    let mut out = Vec::with_capacity(data.len().saturating_mul(4).min(16 * 1024 * 1024));
    decoder.read_to_end(&mut out).map_err(|e| Error::Parse { line: 0, msg: format!("gzip: {e}") })?;
    if out.len() > MAX_DECOMPRESSED_BYTES {
        return Err(Error::Parse { line: 0, msg: "gzip: decompressed output exceeds size limit".into() });
    }
    Ok(out)
}

/// Whether `path` names a CPLEX LP file (`.lp` or `.lp.gz`, any case).
pub fn is_lp_path(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    let name = name.strip_suffix(".gz").unwrap_or(&name);
    name.ends_with(".lp")
}

impl Model {
    /// Read a model from a file, choosing the format by extension
    /// (`.lp` for CPLEX LP, anything else is parsed as free MPS). Files may be
    /// gzip-compressed (`.mps.gz`, `.lp.gz`).
    pub fn read(path: impl AsRef<Path>) -> Result<Model, Error> {
        let path = path.as_ref();
        if is_lp_path(path) { Model::read_lp(path) } else { Model::read_mps(path, MpsFormat::Free) }
    }

    /// Read a problem from an MPS file (optionally gzip-compressed).
    pub fn read_mps(path: impl AsRef<Path>, format: MpsFormat) -> Result<Model, Error> {
        let (prob, names) = mps::parse_problem(&read_to_string(path)?, format)?;
        Ok(Model::from_parts(prob, names))
    }

    pub(crate) fn to_mps_string(&self, format: MpsFormat) -> String {
        mps::write_problem(&self.prob, &self.names, format)
    }

    /// Write the problem to an MPS file.
    pub fn write_mps(&self, path: impl AsRef<Path>, format: MpsFormat) -> Result<(), Error> {
        std::fs::write(path, self.to_mps_string(format))?;
        Ok(())
    }

    /// Read a problem from a CPLEX LP file (optionally gzip-compressed).
    pub fn read_lp(path: impl AsRef<Path>) -> Result<Model, Error> {
        let (prob, names) = lp::parse_problem(&read_to_string(path)?)?;
        Ok(Model::from_parts(prob, names))
    }

    pub(crate) fn to_lp_string(&self) -> String {
        lp::write_problem(&self.prob, &self.names)
    }

    /// Write the problem to a CPLEX LP file.
    pub fn write_lp(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        std::fs::write(path, self.to_lp_string())?;
        Ok(())
    }
}
