//! Reading and writing problems in MPS and CPLEX LP formats.

pub mod lp;
pub mod mps;

use std::fmt;
use std::path::Path;

use crate::Model;
pub use mps::MpsFormat;

/// Error while reading or writing a problem file.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    /// Syntax or semantic error at the given (1-based) line.
    Parse {
        line: usize,
        msg: String,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Parse { line, msg } => write!(f, "line {line}: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::Parse { .. } => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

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

impl Model {
    /// Read a model from a file, choosing the format by extension
    /// (`.lp` for CPLEX LP, anything else is parsed as free MPS).
    pub fn read(path: impl AsRef<Path>) -> Result<Model, Error> {
        let path = path.as_ref();
        if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("lp")) {
            Model::read_lp(path)
        } else {
            Model::read_mps(path, MpsFormat::Free)
        }
    }

    /// Read a problem from an MPS file.
    pub fn read_mps(path: impl AsRef<Path>, format: MpsFormat) -> Result<Model, Error> {
        mps::parse(&std::fs::read_to_string(path)?, format)
    }

    /// Write the problem to an MPS file.
    pub fn write_mps(&self, path: impl AsRef<Path>, format: MpsFormat) -> Result<(), Error> {
        std::fs::write(path, mps::to_string(self, format))?;
        Ok(())
    }

    /// Read a problem from a CPLEX LP file.
    pub fn read_lp(path: impl AsRef<Path>) -> Result<Model, Error> {
        lp::parse(&std::fs::read_to_string(path)?)
    }

    /// Write the problem to a CPLEX LP file.
    pub fn write_lp(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        std::fs::write(path, lp::to_string(self))?;
        Ok(())
    }
}
