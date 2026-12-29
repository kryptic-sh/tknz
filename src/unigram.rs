//! Unigram Viterbi encoder.
//!
//! Finds the maximum log-probability segmentation of a pre-tokenized piece using exact Viterbi
//! dynamic programming over a compact byte-prefix trie (`O(N * max_piece_len)`), with `<0xXX>`
//! byte fallback and `<unk>` fallback for uncovered characters.

use crate::Error;
use crate::Result;
use crate::TokenId;
use crate::TokenKind;
use crate::Vocab;
use crate::model::build_byte_fallback_table;

/// Log-probability penalty subtracted from the minimum vocabulary score for unknown characters,
/// matching SentencePiece and HuggingFace Unigram.
const UNK_SCORE_PENALTY: f64 = 10.0;

/// Configuration options controlling [`UnigramModel`] encoding behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UnigramConfig {
    /// Fall back to `<0xXX>` byte tokens for characters not covered by any vocabulary piece.
    pub byte_fallback: bool,
    /// Fallback token emitted when a character (or byte) has no vocabulary representation.
    pub unk_token: Option<TokenId>,
    /// Collapse consecutive unknown fallback tokens into a single [`Self::unk_token`].
    pub fuse_unk: bool,
}

impl UnigramConfig {
    /// Creates a [`UnigramConfig`] with all optional behaviors disabled.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            byte_fallback: false,
            unk_token: None,
            fuse_unk: false,
        }
    }

    /// Sets [`Self::byte_fallback`].
    #[must_use]
    pub const fn with_byte_fallback(mut self, byte_fallback: bool) -> Self {
        self.byte_fallback = byte_fallback;
        self
    }

    /// Sets [`Self::unk_token`].
    #[must_use]
    pub const fn with_unk_token(mut self, unk_token: Option<TokenId>) -> Self {
        self.unk_token = unk_token;
        self
    }

    /// Sets [`Self::fuse_unk`].
    #[must_use]
    pub const fn with_fuse_unk(mut self, fuse_unk: bool) -> Self {
        self.fuse_unk = fuse_unk;
        self
    }
}

/// Unigram language model tokenizer using exact Viterbi dynamic programming.
#[derive(Debug, Clone)]
pub struct UnigramModel {
    vocab: Vocab,
    trie: Vec<TrieNode>,
    unk_score: f64,
    byte_tokens: [Option<TokenId>; 256],
    config: UnigramConfig,
}

#[derive(Debug, Clone, Default)]
struct TrieNode {
    children: Vec<(u8, usize)>,
    token: Option<(TokenId, f64)>,
}

impl TrieNode {
    fn child(&self, byte: u8) -> Option<usize> {
        self.children
            .binary_search_by_key(&byte, |&(b, _)| b)
            .ok()
            .map(|idx| self.children[idx].1)
    }
}

impl UnigramModel {
    /// Creates a [`UnigramModel`] from a scored [`Vocab`] and [`UnigramConfig`].
    ///
    /// Inserts all non-empty [`TokenKind::Normal`] pieces into an internal prefix trie. Every
    /// [`TokenKind::Normal`] piece must carry a finite log-probability score.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownTokenId`] if `config.unk_token` is not present in `vocab`.
    /// Returns [`Error::InvalidFormat`] if any [`TokenKind::Normal`] piece is missing a score or
    /// has a non-finite score.
    pub fn new(vocab: Vocab, config: UnigramConfig) -> Result<Self> {
        if let Some(unk_id) = config.unk_token {
            if vocab.piece(unk_id).is_none() {
                return Err(Error::UnknownTokenId(unk_id.as_u32()));
            }
        }

        let mut trie = vec![TrieNode::default()];
        let mut min_score = f64::INFINITY;

        for raw_id in 0..vocab.len() {
            let id =
                TokenId::new(u32::try_from(raw_id).expect("vocab length is bounded by u32::MAX"));
            if vocab.kind(id) != Some(TokenKind::Normal) {
                continue;
            }
            let Some(piece) = vocab.piece(id) else {
                continue;
            };
            if piece.is_empty() || vocab.id(piece) != Some(id) {
                continue;
            }
            let Some(raw_score) = vocab.score(id) else {
                return Err(Error::InvalidFormat(format!(
                    "unigram token {id} ({piece:?}) is missing a log-probability score",
                )));
            };
            let score = f64::from(raw_score);
            if !score.is_finite() {
                return Err(Error::InvalidFormat(format!(
                    "unigram token {id} ({piece:?}) score must be finite",
                )));
            }
            if score < min_score {
                min_score = score;
            }
            insert_trie(&mut trie, piece.as_bytes(), id, score);
        }

        let unk_score = if min_score.is_finite() {
            min_score - UNK_SCORE_PENALTY
        } else {
            -UNK_SCORE_PENALTY
        };

        let byte_tokens = build_byte_fallback_table(&vocab);
        Ok(Self {
            vocab,
            trie,
            unk_score,
            byte_tokens,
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

    /// Returns the model's [`UnigramConfig`].
    #[must_use]
    pub const fn config(&self) -> UnigramConfig {
        self.config
    }

    /// Encodes a single pre-tokenized text `piece` using exact Viterbi segmentation, appending
    /// resulting token IDs to `out`.
    ///
    /// # Errors
    ///
    /// Currently infallible on valid [`UnigramModel`] instances; returns `Result<()>` for uniform
    /// [`crate::Model`] dispatch.
    pub fn encode_piece(&self, piece: &str, out: &mut Vec<TokenId>) -> Result<()> {
        if piece.is_empty() {
            return Ok(());
        }

        let bytes = piece.as_bytes();
        let len = bytes.len();
        let mut best = vec![
            BestNode {
                score: f64::NEG_INFINITY,
                prev: 0,
                token: None,
            };
            len + 1
        ];
        best[0].score = 0.0;

        for (pos, ch) in piece.char_indices() {
            let base_score = best[pos].score;
            if !base_score.is_finite() {
                continue;
            }

            let mut node_idx = 0usize;
            for (offset, &byte) in bytes[pos..].iter().enumerate() {
                let Some(next_idx) = self.trie[node_idx].child(byte) else {
                    break;
                };
                node_idx = next_idx;
                if let Some((tok_id, tok_score)) = self.trie[node_idx].token {
                    let end = pos + offset + 1;
                    let cand_score = base_score + tok_score;
                    if cand_score > best[end].score {
                        best[end] = BestNode {
                            score: cand_score,
                            prev: pos,
                            token: Some(tok_id),
                        };
                    }
                }
            }

            let ch_end = pos + ch.len_utf8();
            let unk_cand = base_score + self.unk_score;
            if unk_cand > best[ch_end].score {
                best[ch_end] = BestNode {
                    score: unk_cand,
                    prev: pos,
                    token: None,
                };
            }
        }

        let mut path = Vec::new();
        let mut cursor = len;
        while cursor > 0 {
            let node = best[cursor];
            path.push((node.prev, cursor, node.token));
            cursor = node.prev;
        }
        path.reverse();

        let mut prev_was_unk = false;
        for (start, end, token) in path {
            if let Some(id) = token {
                out.push(id);
                prev_was_unk = false;
                continue;
            }

            if self.config.byte_fallback {
                for &byte in &bytes[start..end] {
                    if let Some(byte_id) = self.byte_tokens[usize::from(byte)] {
                        out.push(byte_id);
                        prev_was_unk = false;
                    } else if let Some(unk_id) = self.config.unk_token {
                        if !self.config.fuse_unk || !prev_was_unk {
                            out.push(unk_id);
                        }
                        prev_was_unk = true;
                    }
                }
            } else if let Some(unk_id) = self.config.unk_token {
                if !self.config.fuse_unk || !prev_was_unk {
                    out.push(unk_id);
                }
                prev_was_unk = true;
            }
        }

        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct BestNode {
    score: f64,
    prev: usize,
    token: Option<TokenId>,
}

fn insert_trie(trie: &mut Vec<TrieNode>, bytes: &[u8], id: TokenId, score: f64) {
    let mut node_idx = 0usize;
    for &byte in bytes {
        match trie[node_idx]
            .children
            .binary_search_by_key(&byte, |&(b, _)| b)
        {
            Ok(pos) => {
                node_idx = trie[node_idx].children[pos].1;
            }
            Err(insert_pos) => {
                let next_idx = trie.len();
                trie.push(TrieNode::default());
                trie[node_idx].children.insert(insert_pos, (byte, next_idx));
                node_idx = next_idx;
            }
        }
    }
    trie[node_idx].token.get_or_insert((id, score));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add_all_byte_tokens(builder: &mut crate::VocabBuilder) {
        for byte in 0u8..=255u8 {
            builder
                .add_token(format!("<0x{byte:02X}>"), TokenKind::Byte, Some(-100.0))
                .unwrap();
        }
    }

    #[test]
    fn viterbi_finds_globally_optimal_segmentation_over_greedy_longest_prefix() {
        let mut builder = Vocab::builder();
        let unk = builder
            .add_token("<unk>", TokenKind::Unknown, Some(0.0))
            .unwrap();
        let a = builder
            .add_token("a", TokenKind::Normal, Some(-2.0))
            .unwrap();
        let _ab = builder
            .add_token("ab", TokenKind::Normal, Some(-1.0))
            .unwrap();
        let bc = builder
            .add_token("bc", TokenKind::Normal, Some(-1.0))
            .unwrap();
        let _c = builder
            .add_token("c", TokenKind::Normal, Some(-5.0))
            .unwrap();
        let vocab = builder.build().unwrap();

        let model =
            UnigramModel::new(vocab, UnigramConfig::new().with_unk_token(Some(unk))).unwrap();

        // Greedy would pick ["ab", "c"] (-6.0), whereas optimal Viterbi picks ["a", "bc"] (-3.0).
        let mut out = Vec::new();
        model.encode_piece("abc", &mut out).unwrap();
        assert_eq!(out, vec![a, bc]);
    }

    #[test]
    fn unigram_falls_back_to_unk_or_hex_bytes_for_unknown_characters() {
        let mut builder = Vocab::builder();
        let unk = builder
            .add_token("<unk>", TokenKind::Unknown, Some(0.0))
            .unwrap();
        let hi = builder
            .add_token("hi", TokenKind::Normal, Some(-1.5))
            .unwrap();
        add_all_byte_tokens(&mut builder);
        let vocab = builder.build().unwrap();

        // Unknown characters without byte fallback emit <unk> (and fuse when enabled).
        let unk_only = UnigramModel::new(
            vocab.clone(),
            UnigramConfig::new()
                .with_unk_token(Some(unk))
                .with_fuse_unk(false),
        )
        .unwrap();
        let mut out = Vec::new();
        unk_only.encode_piece("hi??", &mut out).unwrap();
        assert_eq!(out, vec![hi, unk, unk]);

        let fused = UnigramModel::new(
            vocab.clone(),
            UnigramConfig::new()
                .with_unk_token(Some(unk))
                .with_fuse_unk(true),
        )
        .unwrap();
        out.clear();
        fused.encode_piece("hi??", &mut out).unwrap();
        assert_eq!(out, vec![hi, unk]);

        // With byte fallback, multi-byte UTF-8 "🦀" expands to <0xF0><0x9F><0xA6><0x80>.
        let with_bytes = UnigramModel::new(
            vocab.clone(),
            UnigramConfig::new()
                .with_byte_fallback(true)
                .with_unk_token(Some(unk)),
        )
        .unwrap();
        out.clear();
        with_bytes.encode_piece("hi🦀", &mut out).unwrap();
        assert_eq!(
            out,
            vec![
                hi,
                vocab.id("<0xF0>").unwrap(),
                vocab.id("<0x9F>").unwrap(),
                vocab.id("<0xA6>").unwrap(),
                vocab.id("<0x80>").unwrap(),
            ]
        );
    }

    #[test]
    fn unigram_handles_empty_piece_and_rejects_missing_or_infinite_scores() {
        let mut builder = Vocab::builder();
        builder.add_token("a", TokenKind::Normal, None).unwrap();
        let unscored = builder.build().unwrap();
        let err = UnigramModel::new(unscored, UnigramConfig::default()).unwrap_err();
        assert!(matches!(err, Error::InvalidFormat(_)));

        let mut builder = Vocab::builder();
        builder
            .add_token("a", TokenKind::Normal, Some(f32::NEG_INFINITY))
            .unwrap();
        let inf_vocab = builder.build().unwrap();
        let err = UnigramModel::new(inf_vocab, UnigramConfig::default()).unwrap_err();
        assert!(matches!(err, Error::InvalidFormat(_)));

        let mut builder = Vocab::builder();
        builder
            .add_token("a", TokenKind::Normal, Some(-1.0))
            .unwrap();
        let vocab = builder.build().unwrap();
        let err = UnigramModel::new(
            vocab.clone(),
            UnigramConfig::new().with_unk_token(Some(TokenId::new(7))),
        )
        .unwrap_err();
        assert!(matches!(err, Error::UnknownTokenId(7)));

        let model = UnigramModel::new(vocab, UnigramConfig::default()).unwrap();
        let mut out = Vec::new();
        model.encode_piece("", &mut out).unwrap();
        assert!(out.is_empty());
    }
}
