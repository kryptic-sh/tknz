//! WordPiece greedy longest-match-first subword encoder.
//!
//! Supports both HuggingFace `WordPiece` vocabularies (no prefix on the first subword and `"##"`
//! on continuing subwords, with a configurable `max_input_chars_per_word` limit) and `llama.cpp`
//! GGUF `bert` (`WPM`) vocabularies (`"▁"` prepended to word-initial tokens and no prefix on
//! continuing subwords).

use crate::Error;
use crate::Result;
use crate::TokenId;
use crate::Vocab;

/// Default continuing-subword prefix used by HuggingFace `WordPiece` models.
pub const DEFAULT_CONTINUING_SUBWORD_PREFIX: &str = "##";

/// Default maximum word length in Unicode scalar values before falling back to `unk_token`.
pub const DEFAULT_MAX_INPUT_CHARS_PER_WORD: usize = 100;

/// Configuration options controlling [`WordPieceModel`] encoding behavior.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordPieceConfig {
    /// Fallback token emitted when a word exceeds [`Self::max_input_chars_per_word`] or cannot be
    /// segmented from vocabulary pieces.
    pub unk_token: Option<TokenId>,
    /// Prefix attached to non-initial subwords (typically `"##"` in HuggingFace `WordPiece`, or
    /// `""` in `llama.cpp` GGUF `bert` vocabularies).
    pub continuing_subword_prefix: String,
    /// Prefix prepended to the whole pre-tokenized word before segmentation (empty for
    /// HuggingFace `WordPiece`, `"▁"` for `llama.cpp` GGUF `bert` vocabularies).
    pub initial_prefix: String,
    /// Maximum Unicode scalar value count allowed in a single input word before emitting
    /// [`Self::unk_token`].
    pub max_input_chars_per_word: usize,
}

impl Default for WordPieceConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl WordPieceConfig {
    /// Creates a [`WordPieceConfig`] with HuggingFace defaults (`continuing_subword_prefix =
    /// "##"`, `initial_prefix = ""`, `max_input_chars_per_word = 100`, `unk_token = None`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            unk_token: None,
            continuing_subword_prefix: DEFAULT_CONTINUING_SUBWORD_PREFIX.to_owned(),
            initial_prefix: String::new(),
            max_input_chars_per_word: DEFAULT_MAX_INPUT_CHARS_PER_WORD,
        }
    }

    /// Sets [`Self::unk_token`].
    #[must_use]
    pub const fn with_unk_token(mut self, unk_token: Option<TokenId>) -> Self {
        self.unk_token = unk_token;
        self
    }

    /// Sets [`Self::continuing_subword_prefix`].
    #[must_use]
    pub fn with_continuing_subword_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.continuing_subword_prefix = prefix.into();
        self
    }

    /// Sets [`Self::initial_prefix`].
    #[must_use]
    pub fn with_initial_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.initial_prefix = prefix.into();
        self
    }

    /// Sets [`Self::max_input_chars_per_word`].
    #[must_use]
    pub const fn with_max_input_chars_per_word(mut self, max_chars: usize) -> Self {
        self.max_input_chars_per_word = max_chars;
        self
    }
}

/// WordPiece greedy longest-match-first subword encoder.
#[derive(Debug, Clone)]
pub struct WordPieceModel {
    vocab: Vocab,
    max_token_bytes: usize,
    config: WordPieceConfig,
}

impl WordPieceModel {
    /// Creates a [`WordPieceModel`] from a [`Vocab`] and [`WordPieceConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownTokenId`] if `config.unk_token` is outside `vocab`.
    pub fn new(vocab: Vocab, config: WordPieceConfig) -> Result<Self> {
        if let Some(unk_id) = config.unk_token {
            if vocab.piece(unk_id).is_none() {
                return Err(Error::UnknownTokenId(unk_id.as_u32()));
            }
        }

        let mut max_token_bytes = 0usize;
        for raw_id in 0..vocab.len() {
            let id =
                TokenId::new(u32::try_from(raw_id).expect("vocab length is bounded by u32::MAX"));
            if let Some(piece) = vocab.piece(id) {
                max_token_bytes = max_token_bytes.max(piece.len());
            }
        }

        Ok(Self {
            vocab,
            max_token_bytes,
            config,
        })
    }

    /// Returns a reference to the model's [`Vocab`].
    #[must_use]
    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    pub(crate) fn vocab_mut(&mut self) -> &mut Vocab {
        &mut self.vocab
    }

    /// Returns the model's [`WordPieceConfig`].
    #[must_use]
    pub const fn config(&self) -> &WordPieceConfig {
        &self.config
    }

    /// Encodes a single pre-tokenized word `piece` using greedy longest-match-first WordPiece
    /// segmentation, appending resulting token IDs to `out`.
    ///
    /// # Errors
    ///
    /// Currently infallible on valid [`WordPieceModel`] instances; returns `Result<()>` for
    /// uniform [`crate::Model`] dispatch.
    pub fn encode_piece(&self, piece: &str, out: &mut Vec<TokenId>) -> Result<()> {
        if piece.is_empty() {
            return Ok(());
        }

        if piece.chars().count() > self.config.max_input_chars_per_word {
            if let Some(unk_id) = self.config.unk_token {
                out.push(unk_id);
            }
            return Ok(());
        }

        let prefixed_owned;
        let target = if self.config.initial_prefix.is_empty() {
            piece
        } else {
            prefixed_owned = format!("{}{}", self.config.initial_prefix, piece);
            prefixed_owned.as_str()
        };

        let cont_prefix = self.config.continuing_subword_prefix.as_str();
        let mut scratch = String::new();
        let mut sub_tokens = Vec::new();
        let mut start = 0usize;

        while start < target.len() {
            let need_cont = start > 0 && !cont_prefix.is_empty();
            let max_slice = if need_cont {
                self.max_token_bytes.saturating_sub(cont_prefix.len())
            } else {
                self.max_token_bytes
            };
            let limit = target.len().min(start.saturating_add(max_slice));
            let mut end = floor_char_boundary(target, limit);
            let mut matched = None;

            while end > start {
                let slice = &target[start..end];
                let found = if need_cont {
                    scratch.clear();
                    scratch.push_str(cont_prefix);
                    scratch.push_str(slice);
                    self.vocab.id(&scratch)
                } else {
                    self.vocab.id(slice)
                };
                if let Some(id) = found {
                    matched = Some(id);
                    break;
                }
                end = prev_char_boundary(target, end);
            }

            if let Some(id) = matched {
                sub_tokens.push(id);
                start = end;
            } else {
                if let Some(unk_id) = self.config.unk_token {
                    out.push(unk_id);
                }
                return Ok(());
            }
        }

        out.extend_from_slice(&sub_tokens);
        Ok(())
    }
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn prev_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.saturating_sub(1);
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TokenKind;

    fn build_hf_wordpiece_vocab() -> (Vocab, TokenId) {
        let mut vb = Vocab::builder();
        let unk = vb.add_token("[UNK]", TokenKind::Unknown, None).unwrap();
        for piece in [
            "un", "##aff", "##able", "##a", "##b", "##le", "play", "##ing", "caf", "##é",
        ] {
            vb.add_token(piece, TokenKind::Normal, None).unwrap();
        }
        (vb.build().unwrap(), unk)
    }

    #[test]
    fn wordpiece_prefers_longest_prefix_and_uses_continuing_prefix() {
        let (vocab, unk) = build_hf_wordpiece_vocab();
        let model = WordPieceModel::new(
            vocab.clone(),
            WordPieceConfig::new().with_unk_token(Some(unk)),
        )
        .unwrap();

        let mut out = Vec::new();
        model.encode_piece("unaffable", &mut out).unwrap();
        assert_eq!(
            out,
            vec![
                vocab.id("un").unwrap(),
                vocab.id("##aff").unwrap(),
                vocab.id("##able").unwrap(),
            ]
        );

        out.clear();
        model.encode_piece("playing", &mut out).unwrap();
        assert_eq!(
            out,
            vec![vocab.id("play").unwrap(), vocab.id("##ing").unwrap()]
        );

        // Multi-byte UTF-8 continuation subword respects char boundaries.
        out.clear();
        model.encode_piece("café", &mut out).unwrap();
        assert_eq!(
            out,
            vec![vocab.id("caf").unwrap(), vocab.id("##é").unwrap()]
        );
    }

    #[test]
    fn wordpiece_falls_back_to_unk_on_missing_subword_or_overlong_word() {
        let (vocab, unk) = build_hf_wordpiece_vocab();
        let model = WordPieceModel::new(
            vocab,
            WordPieceConfig::new()
                .with_unk_token(Some(unk))
                .with_max_input_chars_per_word(8),
        )
        .unwrap();

        // "unaffz" matches "un" + "##aff" then fails on "z" -> whole word becomes [UNK].
        let mut out = Vec::new();
        model.encode_piece("unaffz", &mut out).unwrap();
        assert_eq!(out, vec![unk]);

        // Exactly 8 chars succeeds; 9 chars triggers max_input_chars_per_word -> [UNK].
        out.clear();
        model.encode_piece("unabable", &mut out).unwrap();
        assert_eq!(out.len(), 4);

        out.clear();
        model.encode_piece("unaffable", &mut out).unwrap();
        assert_eq!(out, vec![unk]);
    }

    #[test]
    fn wordpiece_supports_gguf_metaspace_initial_prefix_mode() {
        let mut vb = Vocab::builder();
        let unk = vb.add_token("[UNK]", TokenKind::Unknown, None).unwrap();
        let ie = vb.add_token("▁ie", TokenKind::Normal, None).unwrap();
        let d = vb.add_token("d", TokenKind::Normal, None).unwrap();
        let vocab = vb.build().unwrap();

        let model = WordPieceModel::new(
            vocab,
            WordPieceConfig::new()
                .with_unk_token(Some(unk))
                .with_initial_prefix("▁")
                .with_continuing_subword_prefix("")
                .with_max_input_chars_per_word(usize::MAX),
        )
        .unwrap();

        let mut out = Vec::new();
        model.encode_piece("ied", &mut out).unwrap();
        assert_eq!(out, vec![ie, d]);

        out.clear();
        model.encode_piece("iez", &mut out).unwrap();
        assert_eq!(out, vec![unk]);
    }

    #[test]
    fn wordpiece_rejects_out_of_range_unk_token() {
        let mut vb = Vocab::builder();
        vb.add_token("a", TokenKind::Normal, None).unwrap();
        let vocab = vb.build().unwrap();

        let err = WordPieceModel::new(
            vocab,
            WordPieceConfig::new().with_unk_token(Some(TokenId::new(42))),
        )
        .unwrap_err();
        assert!(matches!(err, Error::UnknownTokenId(42)));
    }
}
