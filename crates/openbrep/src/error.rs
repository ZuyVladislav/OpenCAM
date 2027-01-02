//! Error types for the `openbrep` STEP / B-Rep / NURBS / AFR kernel.

use std::fmt;

/// Unified error type returned by `openbrep` parsing, geometry, tessellation, and AFR operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenBrepError {
    /// I/O error while reading a STEP file from disk.
    Io(String),
    /// Input violates anti-DoS safety limits (file size, entity count, nesting depth, or string length).
    LimitExceeded(String),
    /// Input is not a valid ISO 10303-21 STEP file or has malformed syntax.
    InvalidStep(String),
    /// Referenced STEP entity is missing or has an incompatible type.
    InvalidEntity(String),
    /// Geometry or tessellation could not produce valid output.
    GeometryError(String),
}

impl fmt::Display for OpenBrepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
            Self::LimitExceeded(msg) => write!(f, "limit exceeded: {msg}"),
            Self::InvalidStep(msg) => write!(f, "invalid STEP: {msg}"),
            Self::InvalidEntity(msg) => write!(f, "invalid entity: {msg}"),
            Self::GeometryError(msg) => write!(f, "geometry error: {msg}"),
        }
    }
}

impl std::error::Error for OpenBrepError {}

impl From<std::io::Error> for OpenBrepError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

/// Convenience result alias for `openbrep`.
pub type Result<T> = std::result::Result<T, OpenBrepError>;
