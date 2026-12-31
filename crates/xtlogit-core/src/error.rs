//! Error types for `xtlogit-core`.

use std::fmt;
use std::io;

/// Result alias for `xtlogit-core` operations.
pub type Result<T> = std::result::Result<T, XtlogitError>;

/// Errors returned by panel validation, numerical linear algebra, and estimators.
#[derive(Debug, Clone, PartialEq)]
pub enum XtlogitError {
    /// Invalid input dimension, shape mismatch, or invalid hyperparameter.
    InvalidInput(String),
    /// Non-finite (`NaN` or `Inf`) value detected in input data or solver state.
    NonFiniteData(String),
    /// Singular, rank-deficient, or non-positive-definite matrix encountered.
    SingularMatrix(String),
    /// Iterative optimizer failed to converge within `max_iter`.
    ConvergenceFailed {
        /// Iterations executed before stopping.
        iterations: usize,
        /// Final gradient sup-norm or parameter step norm.
        metric: f64,
        /// Diagnostic context.
        context: String,
    },
    /// All observations or all panel groups were dropped (e.g., no within-panel variation).
    EmptyEffectiveSample(String),
    /// Binary fixture parsing or I/O failure.
    Io(String),
}

impl fmt::Display for XtlogitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::NonFiniteData(msg) => write!(f, "non-finite data: {msg}"),
            Self::SingularMatrix(msg) => write!(f, "singular matrix: {msg}"),
            Self::ConvergenceFailed {
                iterations,
                metric,
                context,
            } => write!(
                f,
                "convergence failed after {iterations} iterations (metric={metric:.3e}): {context}"
            ),
            Self::EmptyEffectiveSample(msg) => write!(f, "empty effective sample: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for XtlogitError {}

impl From<io::Error> for XtlogitError {
    fn from(err: io::Error) -> Self {
        Self::Io(err.to_string())
    }
}
