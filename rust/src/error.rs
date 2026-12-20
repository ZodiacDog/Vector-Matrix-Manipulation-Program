//! Error types for VecMatrix (Rust edition).

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum VecMatrixError {
    ModeError(String),
    DimensionError(String),
    SingularMatrixError(String),
    ValueError(String),
    NotImplemented(String),
    ParseError(String),
}

impl fmt::Display for VecMatrixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ModeError(m) => write!(f, "ModeError: {}", m),
            Self::DimensionError(m) => write!(f, "DimensionError: {}", m),
            Self::SingularMatrixError(m) => write!(f, "SingularMatrixError: {}", m),
            Self::ValueError(m) => write!(f, "ValueError: {}", m),
            Self::NotImplemented(m) => write!(f, "NotImplementedError: {}", m),
            Self::ParseError(m) => write!(f, "ParseError: {}", m),
        }
    }
}

impl std::error::Error for VecMatrixError {}

pub type VmResult<T> = Result<T, VecMatrixError>;
