//! Pure-Rust tokenizer for large language models (GGUF and HuggingFace `tokenizer.json`).
//!
//! `toks` provides zero-C-dependency tokenization, detokenization, and linear-time
//! streaming UTF-8 decoding for LLM runtimes.
//!
//! # Quick start
//!
//! ```
//! use toks::{BpeConfig, BpeModel, Decoder, PreTokenizer, StreamConfig, TokenKind, Tokenizer, Vocab};
//!
//! let mut vb = Vocab::builder();
//! for b in 0u8..=255 {
//!     vb.add_token(toks::byte_to_char(b).to_string(), TokenKind::Normal, None).unwrap();
//! }
//! vb.add_token("hi", TokenKind::Normal, None).unwrap();
//! let vocab = vb.build().unwrap();
//!
//! let model = BpeModel::new(vocab, &[("h", "i")], BpeConfig::default()).unwrap();
//! let tok = Tokenizer::builder(model)
//!     .pre_tokenizer(Some(PreTokenizer::byte_level(false, true)))
//!     .decoder(Decoder::ByteLevel)
//!     .build()
//!     .unwrap();
//!
//! let ids = tok.encode("hi", false).unwrap();
//! assert_eq!(tok.decode(&ids, true).unwrap(), "hi");
//!
//! let mut stream = tok.stream_decoder(StreamConfig::new()).unwrap();
//! let mut text = stream.push_slice(&ids).unwrap();
//! text.push_str(&stream.flush());
//! assert_eq!(text, "hi");
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod bpe;
mod byte_level;
mod decoder;
mod error;
mod gguf;
mod hf;
mod model;
mod normalizer;
mod pre_patterns;
mod pre_tokenizer;
mod special;
mod stream;
mod tokenizer;
mod unicode;
mod unigram;
mod vocab;
mod wordpiece;

use std::fmt;

pub use bpe::BpeConfig;
pub use bpe::BpeModel;
pub use byte_level::byte_to_char;
pub use byte_level::char_to_byte;
pub use byte_level::decode_bytes;
pub use byte_level::encode_bytes;
pub use decoder::Decoder;
pub use decoder::DecoderRoute;
pub use error::Error;
pub use error::Result;
pub use gguf::GgufTokenizerMeta;
pub use gguf::SidecarMismatch;
pub use gguf::check_sidecar_vocab;
pub use model::Model;
pub use normalizer::Normalizer;
pub use normalizer::ReplacePattern;
pub use pre_tokenizer::DEFAULT_METASPACE_REPLACEMENT;
pub use pre_tokenizer::PreTokenizer;
pub use pre_tokenizer::PrependScheme;
pub use pre_tokenizer::SplitBehavior;
pub use special::Segment;
pub use special::SpecialMatcher;
pub use special::SpecialStrip;
pub use special::should_skip_on_decode;
pub use stream::StreamConfig;
pub use stream::StreamDecoder;
pub use tokenizer::Tokenizer;
pub use tokenizer::TokenizerBuilder;
pub use unigram::UnigramConfig;
pub use unigram::UnigramModel;
pub use vocab::Vocab;
pub use vocab::VocabBuilder;
pub use wordpiece::DEFAULT_CONTINUING_SUBWORD_PREFIX;
pub use wordpiece::DEFAULT_MAX_INPUT_CHARS_PER_WORD;
pub use wordpiece::WordPieceConfig;
pub use wordpiece::WordPieceModel;

/// A vocabulary token identifier.
///
/// Wraps a `u32` matching GGUF and HuggingFace `tokenizer.json` ID spaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct TokenId(u32);

impl TokenId {
    /// Creates a [`TokenId`] from a raw `u32`.
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the raw `u32` identifier.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    /// Converts the identifier into a `usize` index for vocabulary lookups.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownTokenId`] if `u32` does not fit in `usize` on the target platform.
    pub fn try_as_usize(self) -> Result<usize> {
        usize::try_from(self.0).map_err(|_| Error::UnknownTokenId(self.0))
    }
}

impl From<u32> for TokenId {
    fn from(raw: u32) -> Self {
        Self(raw)
    }
}

impl From<TokenId> for u32 {
    fn from(id: TokenId) -> Self {
        id.0
    }
}

impl fmt::Display for TokenId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Classification of a vocabulary entry, matching GGUF `tokenizer.ggml.token_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenKind {
    /// Regular vocabulary piece.
    Normal,
    /// Unknown (`<unk>`) fallback token.
    Unknown,
    /// Control or special token (skipped when decoding without specials).
    Control,
    /// User-defined atomic token (matched before normalization, kept when decoding).
    UserDefined,
    /// Unused / reserved vocabulary slot.
    Unused,
    /// Single-byte fallback token (`<0xXX>`).
    Byte,
}

impl TokenKind {
    /// Parses a GGUF `tokenizer.ggml.token_type` discriminant.
    ///
    /// Returns `None` for values outside the GGUF specification (`1..=6`).
    #[must_use]
    pub const fn from_gguf_type(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::Normal),
            2 => Some(Self::Unknown),
            3 => Some(Self::Control),
            4 => Some(Self::UserDefined),
            5 => Some(Self::Unused),
            6 => Some(Self::Byte),
            _ => None,
        }
    }

    /// Returns `true` for tokens skipped when decoding with special tokens omitted.
    #[must_use]
    pub const fn is_special(self) -> bool {
        matches!(self, Self::Unknown | Self::Control)
    }
}

/// An added or special token matched atomically during encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecialToken {
    /// Token identifier in the vocabulary.
    pub id: TokenId,
    /// Exact literal text matched in the input stream.
    pub content: String,
    /// Whether this token is skipped when decoding with special tokens omitted.
    pub special: bool,
    /// Strip whitespace immediately before the match.
    pub lstrip: bool,
    /// Strip whitespace immediately after the match.
    pub rstrip: bool,
    /// Require the match to sit on word boundaries (not adjacent to word characters).
    pub single_word: bool,
    /// Match against normalized text rather than raw input.
    pub normalized: bool,
}

impl SpecialToken {
    /// Creates a special token with default flags (`lstrip = false`, `rstrip = false`,
    /// `single_word = false`, `normalized = false`).
    #[must_use]
    pub fn new(id: TokenId, content: impl Into<String>, special: bool) -> Self {
        Self {
            id,
            content: content.into(),
            special,
            lstrip: false,
            rstrip: false,
            single_word: false,
            normalized: false,
        }
    }

    /// Sets [`Self::lstrip`].
    #[must_use]
    pub const fn with_lstrip(mut self, lstrip: bool) -> Self {
        self.lstrip = lstrip;
        self
    }

    /// Sets [`Self::rstrip`].
    #[must_use]
    pub const fn with_rstrip(mut self, rstrip: bool) -> Self {
        self.rstrip = rstrip;
        self
    }

    /// Sets [`Self::single_word`].
    #[must_use]
    pub const fn with_single_word(mut self, single_word: bool) -> Self {
        self.single_word = single_word;
        self
    }

    /// Sets [`Self::normalized`].
    #[must_use]
    pub const fn with_normalized(mut self, normalized: bool) -> Self {
        self.normalized = normalized;
        self
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;
    use std::io;

    use super::*;

    #[test]
    fn token_id_roundtrips_through_u32_and_display() {
        let id = TokenId::from(42);
        assert_eq!(id.as_u32(), 42);
        assert_eq!(u32::from(id), 42);
        assert_eq!(id.to_string(), "42");
        assert_eq!(id.try_as_usize().unwrap(), 42usize);
    }

    #[test]
    fn gguf_token_kind_maps_spec_discriminants_and_rejects_out_of_range() {
        assert_eq!(TokenKind::from_gguf_type(0), None);
        assert_eq!(TokenKind::from_gguf_type(1), Some(TokenKind::Normal));
        assert_eq!(TokenKind::from_gguf_type(2), Some(TokenKind::Unknown));
        assert_eq!(TokenKind::from_gguf_type(3), Some(TokenKind::Control));
        assert_eq!(TokenKind::from_gguf_type(4), Some(TokenKind::UserDefined));
        assert_eq!(TokenKind::from_gguf_type(5), Some(TokenKind::Unused));
        assert_eq!(TokenKind::from_gguf_type(6), Some(TokenKind::Byte));
        assert_eq!(TokenKind::from_gguf_type(7), None);

        assert!(TokenKind::Unknown.is_special());
        assert!(TokenKind::Control.is_special());
        assert!(!TokenKind::Normal.is_special());
        assert!(!TokenKind::UserDefined.is_special());
        assert!(!TokenKind::Byte.is_special());
    }

    #[test]
    fn io_error_preserves_source_and_formats_context() {
        let inner = io::Error::new(io::ErrorKind::NotFound, "missing tokenizer.json");
        let err = Error::io("reading tokenizer", inner);
        assert!(err.source().is_some());
        assert!(err.to_string().contains("reading tokenizer"));
        assert!(err.to_string().contains("missing tokenizer.json"));
    }

    #[test]
    fn special_token_defaults_disable_stripping_and_normalization() {
        let tok = SpecialToken::new(TokenId::new(151_645), "<|im_end|>", true);
        assert_eq!(tok.id, TokenId::new(151_645));
        assert_eq!(tok.content, "<|im_end|>");
        assert!(tok.special);
        assert!(!tok.lstrip);
        assert!(!tok.rstrip);
        assert!(!tok.single_word);
        assert!(!tok.normalized);
    }
}
