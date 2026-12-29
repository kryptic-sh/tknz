//! Error types returned by tokenizer loading, encoding, and decoding.

use std::fmt;
use std::io;

/// Convenience result alias using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Errors returned by [`crate`] operations.
#[derive(Debug)]
pub enum Error {
    /// Reading a tokenizer file failed.
    Io {
        /// Human-readable operation context.
        context: String,
        /// Underlying I/O error.
        source: io::Error,
    },
    /// The tokenizer vocabulary, metadata, or configuration is malformed.
    InvalidFormat(String),
    /// A token ID is outside the tokenizer's vocabulary.
    UnknownTokenId(u32),
    /// The requested tokenizer model or decoder pipeline is not supported.
    Unsupported(String),
}

impl Error {
    /// Wraps an [`io::Error`] with a short description of what failed.
    #[must_use]
    pub fn io(context: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { context, source } => write!(f, "{context}: {source}"),
            Self::InvalidFormat(msg) => write!(f, "invalid tokenizer format: {msg}"),
            Self::UnknownTokenId(id) => write!(f, "unknown token id {id}"),
            Self::Unsupported(msg) => write!(f, "unsupported tokenizer feature: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::InvalidFormat(_) | Self::UnknownTokenId(_) | Self::Unsupported(_) => None,
        }
    }
}
