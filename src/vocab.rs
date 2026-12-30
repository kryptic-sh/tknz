//! Vocabulary storage and lookup tables for token pieces, kinds, scores, and special tokens.

use std::collections::HashMap;

use crate::Error;
use crate::Result;
use crate::SpecialToken;
use crate::TokenId;
use crate::TokenKind;

#[derive(Debug, Clone)]
struct VocabEntry {
    piece: String,
    kind: TokenKind,
    score: Option<f32>,
    special_index: Option<usize>,
}

/// Immutable tokenizer vocabulary mapping between [`TokenId`] and piece strings.
///
/// Stores per-token [`TokenKind`] classifications (matching GGUF `tokenizer.ggml.token_type`),
/// optional `f32` scores, and [`SpecialToken`] metadata for atomic pre-normalization and
/// post-normalization matching.
#[derive(Debug, Clone)]
pub struct Vocab {
    entries: Vec<VocabEntry>,
    piece_to_id: HashMap<String, TokenId>,
    specials: Vec<SpecialToken>,
}

impl Vocab {
    /// Creates a [`VocabBuilder`] for incremental vocabulary construction.
    #[must_use]
    pub fn builder() -> VocabBuilder {
        VocabBuilder::new()
    }

    /// Creates a [`Vocab`] from parallel vectors of token pieces, kinds, and optional scores.
    ///
    /// Duplicate piece strings are accepted (matching shipped GGUF vocabularies with reserved
    /// or dummy slots); [`Self::id`] deterministically maps duplicate pieces to the lowest
    /// [`TokenId`], while [`Self::piece`] returns each ID's piece. Empty pieces are accepted
    /// for any [`TokenKind`] and are omitted from [`Self::id`] lookups.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if:
    /// - `pieces` is empty,
    /// - `kinds` or `scores` length does not match `pieces`,
    /// - the vocabulary exceeds `u32::MAX` entries, or
    /// - any score is `NaN`.
    pub fn new(
        pieces: Vec<String>,
        kinds: Vec<TokenKind>,
        scores: Option<Vec<f32>>,
    ) -> Result<Self> {
        if pieces.len() != kinds.len() {
            return Err(Error::InvalidFormat(format!(
                "vocab pieces length ({}) does not match kinds length ({})",
                pieces.len(),
                kinds.len(),
            )));
        }
        if let Some(ref scores) = scores {
            if scores.len() != pieces.len() {
                return Err(Error::InvalidFormat(format!(
                    "vocab pieces length ({}) does not match scores length ({})",
                    pieces.len(),
                    scores.len(),
                )));
            }
        }

        let mut builder = VocabBuilder::with_capacity(pieces.len());
        match scores {
            Some(scores) => {
                for ((piece, kind), score) in pieces.into_iter().zip(kinds).zip(scores) {
                    builder.add_token(piece, kind, Some(score))?;
                }
            }
            None => {
                for (piece, kind) in pieces.into_iter().zip(kinds) {
                    builder.add_token(piece, kind, None)?;
                }
            }
        }
        builder.build()
    }

    /// Returns the number of tokens in the vocabulary.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the vocabulary contains no tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterates over every `(TokenId, &str)` entry in ascending [`TokenId`] order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (TokenId, &str)> + '_ {
        self.entries.iter().enumerate().map(|(idx, entry)| {
            let raw_id = u32::try_from(idx)
                .expect("vocab length is validated against u32::MAX on construction");
            (TokenId::new(raw_id), entry.piece.as_str())
        })
    }

    /// Returns the piece string for `id`, or `None` if `id` is out of range.
    #[must_use]
    pub fn piece(&self, id: TokenId) -> Option<&str> {
        self.entry(id).map(|entry| entry.piece.as_str())
    }

    /// Returns the lowest [`TokenId`] for `piece`, or `None` if `piece` is empty or not in the
    /// vocabulary.
    #[must_use]
    pub fn id(&self, piece: &str) -> Option<TokenId> {
        self.piece_to_id.get(piece).copied()
    }

    /// Returns the [`TokenKind`] for `id`, or `None` if `id` is out of range.
    #[must_use]
    pub fn kind(&self, id: TokenId) -> Option<TokenKind> {
        self.entry(id).map(|entry| entry.kind)
    }

    /// Returns the optional score for `id`, or `None` if `id` is out of range or has no score.
    #[must_use]
    pub fn score(&self, id: TokenId) -> Option<f32> {
        self.entry(id).and_then(|entry| entry.score)
    }

    /// Returns `true` if `id` is a special token (skipped when decoding with special tokens
    /// omitted).
    ///
    /// A token is special if its [`TokenKind`] is [`TokenKind::Control`] or
    /// [`TokenKind::Unknown`], or if it was registered with [`SpecialToken::special`] set to
    /// `true`.
    #[must_use]
    pub fn is_special(&self, id: TokenId) -> bool {
        let Some(entry) = self.entry(id) else {
            return false;
        };
        entry.kind.is_special()
            || entry
                .special_index
                .and_then(|idx| self.specials.get(idx))
                .is_some_and(|tok| tok.special)
    }

    /// Returns `true` if `id` has [`TokenKind::Control`].
    #[must_use]
    pub fn is_control(&self, id: TokenId) -> bool {
        self.kind(id) == Some(TokenKind::Control)
    }

    /// Returns `true` if `id` has [`TokenKind::UserDefined`].
    #[must_use]
    pub fn is_user_defined(&self, id: TokenId) -> bool {
        self.kind(id) == Some(TokenKind::UserDefined)
    }

    /// Returns `true` if `id` has [`TokenKind::Unused`].
    #[must_use]
    pub fn is_unused(&self, id: TokenId) -> bool {
        self.kind(id) == Some(TokenKind::Unused)
    }

    /// Returns `true` if `id` has [`TokenKind::Byte`].
    #[must_use]
    pub fn is_byte(&self, id: TokenId) -> bool {
        self.kind(id) == Some(TokenKind::Byte)
    }

    /// Returns the [`SpecialToken`] metadata for `id`, if registered or synthesized from
    /// [`TokenKind::Control`], [`TokenKind::Unknown`], or [`TokenKind::UserDefined`].
    #[must_use]
    pub fn special_token(&self, id: TokenId) -> Option<&SpecialToken> {
        let idx = self.entry(id)?.special_index?;
        self.specials.get(idx)
    }

    /// Returns all special and user-defined tokens in ascending [`TokenId`] order.
    #[must_use]
    pub fn special_tokens(&self) -> &[SpecialToken] {
        &self.specials
    }

    /// Returns `true` if `id` should be omitted when decoding with `skip_special_tokens`.
    ///
    /// When `skip_special_tokens` is `false`, returns `false` for all tokens.
    /// When `skip_special_tokens` is `true`, [`TokenKind::Control`], [`TokenKind::Unknown`],
    /// and any token registered with [`SpecialToken::special`] set to `true` are skipped,
    /// while [`TokenKind::UserDefined`] tokens (GGUF `token_type == 4`) are kept unless
    /// explicitly marked `special = true`.
    #[must_use]
    pub fn should_skip_on_decode(&self, id: TokenId, skip_special_tokens: bool) -> bool {
        skip_special_tokens && self.is_special(id)
    }

    fn entry(&self, id: TokenId) -> Option<&VocabEntry> {
        let idx = id.try_as_usize().ok()?;
        self.entries.get(idx)
    }

    /// Registers or overrides [`SpecialToken`] metadata for an existing vocabulary entry.
    pub(crate) fn register_special_token(&mut self, token: SpecialToken) -> Result<()> {
        let idx = token.id.try_as_usize()?;
        let Some(entry) = self.entries.get(idx) else {
            return Err(Error::UnknownTokenId(token.id.as_u32()));
        };
        if token.content != entry.piece {
            return Err(Error::InvalidFormat(format!(
                "special token {} content {:?} does not match vocab piece {:?}",
                token.id, token.content, entry.piece,
            )));
        }
        if let Some(special_idx) = entry.special_index {
            self.specials[special_idx] = token;
            return Ok(());
        }
        let insert_pos = self
            .specials
            .binary_search_by_key(&token.id, |spec| spec.id)
            .unwrap_or_else(|pos| pos);
        self.specials.insert(insert_pos, token);
        for spec_entry in &mut self.entries {
            if let Some(existing_idx) = spec_entry.special_index.filter(|&i| i >= insert_pos) {
                spec_entry.special_index = Some(existing_idx + 1);
            }
        }
        self.entries[idx].special_index = Some(insert_pos);
        Ok(())
    }
}

/// Incremental builder for [`Vocab`].
///
/// Validates vocabulary size bounds, `NaN` scores, and special-token consistency before
/// constructing an immutable [`Vocab`]. Duplicate piece strings are preserved per [`TokenId`]
/// with [`Vocab::id`] deterministically resolving to the lowest [`TokenId`], and empty pieces
/// are accepted for any [`TokenKind`].
#[derive(Debug, Default)]
pub struct VocabBuilder {
    entries: Vec<VocabEntry>,
    piece_to_id: HashMap<String, TokenId>,
    explicit_specials: HashMap<TokenId, SpecialToken>,
}

impl VocabBuilder {
    /// Creates an empty [`VocabBuilder`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty [`VocabBuilder`] with pre-allocated storage for `capacity` tokens.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            piece_to_id: HashMap::with_capacity(capacity),
            explicit_specials: HashMap::new(),
        }
    }

    /// Appends a token to the vocabulary and returns its assigned [`TokenId`].
    ///
    /// Duplicate piece strings are accepted: [`Vocab::piece`] preserves each ID's piece while
    /// [`Vocab::id`] deterministically resolves to the lowest [`TokenId`]. Empty pieces are
    /// accepted for any [`TokenKind`] and are omitted from [`Vocab::id`] lookups.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if:
    /// - adding the token would exceed `u32::MAX` entries, or
    /// - `score` is `NaN`.
    pub fn add_token(
        &mut self,
        piece: impl Into<String>,
        kind: TokenKind,
        score: Option<f32>,
    ) -> Result<TokenId> {
        let raw_id = u32::try_from(self.entries.len())
            .map_err(|_| Error::InvalidFormat("vocabulary size exceeds u32::MAX".to_owned()))?;
        if score.is_some_and(f32::is_nan) {
            return Err(Error::InvalidFormat(format!(
                "token score at id {raw_id} must not be NaN",
            )));
        }

        let piece = piece.into();
        let id = TokenId::new(raw_id);
        if !piece.is_empty() {
            self.piece_to_id.entry(piece.clone()).or_insert(id);
        }

        self.entries.push(VocabEntry {
            piece,
            kind,
            score,
            special_index: None,
        });
        Ok(id)
    }

    /// Registers explicit [`SpecialToken`] metadata for a token in the vocabulary.
    ///
    /// Explicit metadata overrides the default flags synthesized for [`TokenKind::Control`],
    /// [`TokenKind::Unknown`], and [`TokenKind::UserDefined`] tokens, and may also attach
    /// special-token matching to a [`TokenKind::Normal`] token.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if special-token metadata was already registered for
    /// `token.id`.
    pub fn add_special_token(&mut self, token: SpecialToken) -> Result<&mut Self> {
        if self.explicit_specials.contains_key(&token.id) {
            return Err(Error::InvalidFormat(format!(
                "duplicate special token metadata for id {}",
                token.id,
            )));
        }
        self.explicit_specials.insert(token.id, token);
        Ok(self)
    }

    /// Finalizes and validates the vocabulary.
    ///
    /// Tokens with [`TokenKind::Control`], [`TokenKind::Unknown`], or [`TokenKind::UserDefined`]
    /// that do not have explicit [`SpecialToken`] metadata automatically receive default
    /// [`SpecialToken`] entries (`special = kind.is_special()`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if the vocabulary is empty or if an explicit
    /// [`SpecialToken::content`] does not match the piece stored at its [`TokenId`].
    /// Returns [`Error::UnknownTokenId`] if an explicit [`SpecialToken::id`] is out of range.
    pub fn build(mut self) -> Result<Vocab> {
        if self.entries.is_empty() {
            return Err(Error::InvalidFormat(
                "vocabulary must not be empty".to_owned(),
            ));
        }

        for (&id, spec) in &self.explicit_specials {
            let idx = id.try_as_usize()?;
            let Some(entry) = self.entries.get(idx) else {
                return Err(Error::UnknownTokenId(id.as_u32()));
            };
            if spec.content != entry.piece {
                return Err(Error::InvalidFormat(format!(
                    "special token {id} content {:?} does not match vocab piece {:?}",
                    spec.content, entry.piece,
                )));
            }
        }

        let mut specials = Vec::with_capacity(self.explicit_specials.len());
        for (idx, entry) in self.entries.iter_mut().enumerate() {
            let raw_id = u32::try_from(idx)
                .expect("vocab length is validated against u32::MAX on insertion");
            let id = TokenId::new(raw_id);
            if let Some(spec) = self.explicit_specials.remove(&id) {
                entry.special_index = Some(specials.len());
                specials.push(spec);
            } else if matches!(
                entry.kind,
                TokenKind::Control | TokenKind::Unknown | TokenKind::UserDefined
            ) {
                entry.special_index = Some(specials.len());
                specials.push(SpecialToken::new(
                    id,
                    entry.piece.clone(),
                    entry.kind.is_special(),
                ));
            }
        }

        Ok(Vocab {
            entries: self.entries,
            piece_to_id: self.piece_to_id,
            specials,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_lookup_roundtrips_pieces_kinds_scores_and_flags() {
        let mut builder = Vocab::builder();
        let unk = builder
            .add_token("<unk>", TokenKind::Unknown, Some(0.0))
            .unwrap();
        let bos = builder
            .add_token("<s>", TokenKind::Control, Some(-0.5))
            .unwrap();
        let hello = builder
            .add_token("hello", TokenKind::Normal, Some(-3.25))
            .unwrap();
        let user = builder
            .add_token("<tool>", TokenKind::UserDefined, None)
            .unwrap();
        let unused = builder.add_token("", TokenKind::Unused, None).unwrap();
        let byte_tok = builder
            .add_token("<0x0A>", TokenKind::Byte, Some(-10.0))
            .unwrap();

        builder
            .add_special_token(
                SpecialToken::new(bos, "<s>", true)
                    .with_rstrip(true)
                    .with_single_word(false),
            )
            .unwrap();

        let vocab = builder.build().unwrap();
        assert_eq!(vocab.len(), 6);
        assert!(!vocab.is_empty());

        assert_eq!(vocab.piece(unk), Some("<unk>"));
        assert_eq!(vocab.id("<unk>"), Some(unk));
        assert_eq!(vocab.kind(unk), Some(TokenKind::Unknown));
        assert_eq!(vocab.score(unk), Some(0.0));
        assert!(vocab.is_special(unk));
        assert!(!vocab.is_control(unk));
        assert!(!vocab.is_user_defined(unk));

        assert_eq!(vocab.piece(bos), Some("<s>"));
        assert_eq!(vocab.id("<s>"), Some(bos));
        assert!(vocab.is_special(bos));
        assert!(vocab.is_control(bos));
        assert!(!vocab.is_user_defined(bos));
        assert!(vocab.special_token(bos).unwrap().rstrip);

        assert_eq!(vocab.piece(hello), Some("hello"));
        assert_eq!(vocab.id("hello"), Some(hello));
        assert_eq!(vocab.score(hello), Some(-3.25));
        assert!(!vocab.is_special(hello));
        assert!(vocab.special_token(hello).is_none());

        assert_eq!(vocab.piece(user), Some("<tool>"));
        assert!(vocab.is_user_defined(user));
        assert!(!vocab.is_special(user));
        assert!(!vocab.is_control(user));
        assert!(!vocab.is_unused(user));
        assert!(!vocab.is_byte(user));
        assert!(vocab.special_token(user).is_some());

        assert_eq!(vocab.piece(unused), Some(""));
        assert_eq!(vocab.id(""), None);
        assert_eq!(vocab.kind(unused), Some(TokenKind::Unused));
        assert!(vocab.is_unused(unused));

        assert_eq!(vocab.piece(byte_tok), Some("<0x0A>"));
        assert_eq!(vocab.kind(byte_tok), Some(TokenKind::Byte));
        assert!(vocab.is_byte(byte_tok));
        assert!(!vocab.is_special(byte_tok));

        let iterated: Vec<(TokenId, &str)> = vocab.iter().collect();
        assert_eq!(
            iterated,
            vec![
                (unk, "<unk>"),
                (bos, "<s>"),
                (hello, "hello"),
                (user, "<tool>"),
                (unused, ""),
                (byte_tok, "<0x0A>"),
            ]
        );

        let missing = TokenId::new(999);
        assert_eq!(vocab.piece(missing), None);
        assert_eq!(vocab.kind(missing), None);
        assert_eq!(vocab.score(missing), None);
        assert!(!vocab.is_special(missing));
        assert!(!vocab.is_control(missing));
        assert!(!vocab.is_user_defined(missing));

        let special_ids: Vec<TokenId> = vocab.special_tokens().iter().map(|t| t.id).collect();
        assert_eq!(special_ids, vec![unk, bos, user]);
    }

    #[test]
    fn vocab_new_constructs_from_parallel_vectors() {
        let vocab = Vocab::new(
            vec!["<unk>".to_owned(), "a".to_owned()],
            vec![TokenKind::Unknown, TokenKind::Normal],
            Some(vec![0.0, -1.0]),
        )
        .unwrap();
        assert_eq!(vocab.len(), 2);
        assert_eq!(vocab.id("a"), Some(TokenId::new(1)));
        assert_eq!(vocab.score(TokenId::new(1)), Some(-1.0));
    }

    #[test]
    fn empty_vocabulary_is_rejected() {
        let err = Vocab::builder().build().unwrap_err();
        assert!(matches!(err, Error::InvalidFormat(_)));

        let err = Vocab::new(Vec::new(), Vec::new(), None).unwrap_err();
        assert!(matches!(err, Error::InvalidFormat(_)));
    }

    #[test]
    fn duplicate_pieces_map_to_lowest_token_id_and_empty_pieces_are_allowed_for_any_kind() {
        let mut builder = Vocab::builder();
        let first_dup = builder.add_token("dup", TokenKind::Normal, None).unwrap();
        let second_dup = builder.add_token("dup", TokenKind::Unused, None).unwrap();
        let empty_normal = builder.add_token("", TokenKind::Normal, None).unwrap();
        let empty_control = builder.add_token("", TokenKind::Control, None).unwrap();
        let empty_unused = builder.add_token("", TokenKind::Unused, None).unwrap();

        let vocab = builder.build().unwrap();
        assert_eq!(vocab.len(), 5);
        assert_eq!(vocab.id("dup"), Some(first_dup));
        assert_eq!(vocab.piece(first_dup), Some("dup"));
        assert_eq!(vocab.piece(second_dup), Some("dup"));

        assert_eq!(vocab.piece(empty_normal), Some(""));
        assert_eq!(vocab.piece(empty_control), Some(""));
        assert_eq!(vocab.piece(empty_unused), Some(""));
        assert_eq!(vocab.id(""), None);
    }

    #[test]
    fn nan_score_and_mismatched_lengths_are_rejected() {
        let mut builder = Vocab::builder();
        let err = builder
            .add_token("x", TokenKind::Normal, Some(f32::NAN))
            .unwrap_err();
        assert!(matches!(err, Error::InvalidFormat(_)));

        let err = Vocab::new(vec!["a".to_owned()], Vec::new(), None).unwrap_err();
        assert!(matches!(err, Error::InvalidFormat(_)));

        let err = Vocab::new(
            vec!["a".to_owned()],
            vec![TokenKind::Normal],
            Some(vec![0.0, 1.0]),
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidFormat(_)));
    }

    #[test]
    fn invalid_special_token_registrations_are_rejected() {
        let mut builder = Vocab::builder();
        let id = builder.add_token("<s>", TokenKind::Control, None).unwrap();
        builder
            .add_special_token(SpecialToken::new(id, "<s>", true))
            .unwrap();
        let dup_err = builder
            .add_special_token(SpecialToken::new(id, "<s>", true))
            .unwrap_err();
        assert!(matches!(dup_err, Error::InvalidFormat(_)));

        let mut builder = Vocab::builder();
        let id = builder.add_token("<s>", TokenKind::Control, None).unwrap();
        builder
            .add_special_token(SpecialToken::new(id, "</s>", true))
            .unwrap();
        let mismatch_err = builder.build().unwrap_err();
        assert!(matches!(mismatch_err, Error::InvalidFormat(_)));

        let mut builder = Vocab::builder();
        builder.add_token("<s>", TokenKind::Control, None).unwrap();
        builder
            .add_special_token(SpecialToken::new(TokenId::new(5), "<eos>", true))
            .unwrap();
        let oob_err = builder.build().unwrap_err();
        assert!(matches!(oob_err, Error::UnknownTokenId(5)));
    }

    #[test]
    fn normal_token_registered_with_special_true_is_marked_special() {
        let mut builder = Vocab::builder();
        let id = builder
            .add_token("<|extra|>", TokenKind::Normal, None)
            .unwrap();
        builder
            .add_special_token(SpecialToken::new(id, "<|extra|>", true))
            .unwrap();
        let vocab = builder.build().unwrap();
        assert!(vocab.is_special(id));
        assert!(vocab.should_skip_on_decode(id, true));
        assert!(!vocab.should_skip_on_decode(id, false));
    }
}
