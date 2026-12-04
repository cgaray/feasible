//! The error type of the crate.

use std::fmt;

/// Why a model could not be read, written or solved.
///
/// Solving only fails on [`Error::Numerical`] or [`Error::Unsupported`];
/// infeasible or unbounded models and hit limits are normal results, see
/// [`Outcome`](crate::Outcome).
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// Reading or writing a file failed.
    Io(std::io::Error),
    /// A model file is malformed at the given (1-based) line.
    Parse {
        /// 1-based line number where parsing failed (`0` if not line-specific).
        line: usize,
        /// Human-readable description of the syntax or format error.
        msg: String,
    },
    /// Numerical difficulties the solver could not recover from.
    Numerical(String),
    /// The requested operation is not supported for this model (e.g. exact
    /// solving of a MIP).
    Unsupported(String),
    /// Invalid model data (e.g. NaN/infinite coefficients, inverted bounds, or
    /// out-of-range variable/constraint handles).
    InvalidModel(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Parse { line, msg } => write!(f, "line {line}: {msg}"),
            Error::Numerical(s) => write!(f, "numerical failure: {s}"),
            Error::Unsupported(s) => write!(f, "unsupported: {s}"),
            Error::InvalidModel(s) => write!(f, "invalid model: {s}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl Clone for Error {
    fn clone(&self) -> Self {
        match self {
            Error::Io(e) => Error::Io(std::io::Error::new(e.kind(), e.to_string())),
            Error::Parse { line, msg } => Error::Parse { line: *line, msg: msg.clone() },
            Error::Numerical(s) => Error::Numerical(s.clone()),
            Error::Unsupported(s) => Error::Unsupported(s.clone()),
            Error::InvalidModel(s) => Error::InvalidModel(s.clone()),
        }
    }
}

impl PartialEq for Error {
    /// Errors compare by kind and message (I/O errors by kind and text).
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Error::Io(a), Error::Io(b)) => a.kind() == b.kind() && a.to_string() == b.to_string(),
            (Error::Parse { line: a, msg: m }, Error::Parse { line: b, msg: n }) => a == b && m == n,
            (Error::Numerical(a), Error::Numerical(b))
            | (Error::Unsupported(a), Error::Unsupported(b))
            | (Error::InvalidModel(a), Error::InvalidModel(b)) => a == b,
            _ => false,
        }
    }
}
