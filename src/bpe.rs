//! Byte-Pair Encoding (BPE) and SentencePiece BPE encoder.
//!
//! Uses a doubly-linked symbol list paired with a min-heap priority queue so merging runs in
//! `O(N log N)` time without quadratic scanning. Supports explicit merge tables (GPT-2, Llama-3,
//! Qwen, Gemma-4), SentencePiece score-reconstructed merges (`llama`, `gemma3`), `ignore_merges`
//! whole-piece fast paths, empty-merge vocabularies (such as `kimi-k2`), `<0xXX>` byte fallback,
//! and optional `<unk>` fusion.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::collections::HashMap;

use crate::Error;
use crate::Result;
use crate::TokenId;
use crate::TokenKind;
use crate::Vocab;
use crate::model::build_byte_fallback_table;

/// Configuration options controlling [`BpeModel`] encoding behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BpeConfig {
    /// Emit a whole pre-token directly when it exists in the vocabulary, bypassing merges.
    pub ignore_merges: bool,
    /// Fall back to `<0xXX>` byte tokens for characters absent from the vocabulary.
    pub byte_fallback: bool,
    /// Fallback token emitted when a character (or byte) has no representation in the vocabulary.
    pub unk_token: Option<TokenId>,
    /// Collapse consecutive unknown fallback tokens into a single [`Self::unk_token`].
    pub fuse_unk: bool,
}

impl BpeConfig {
    /// Creates a [`BpeConfig`] with all optional behaviors disabled.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ignore_merges: false,
            byte_fallback: false,
            unk_token: None,
            fuse_unk: false,
        }
    }

    /// Sets [`Self::ignore_merges`].
    #[must_use]
    pub const fn with_ignore_merges(mut self, ignore_merges: bool) -> Self {
        self.ignore_merges = ignore_merges;
        self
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

/// Byte-Pair Encoding model supporting explicit merges and SentencePiece score-reconstructed
/// merges.
#[derive(Debug, Clone)]
pub struct BpeModel {
    vocab: Vocab,
    merges: HashMap<(TokenId, TokenId), (u32, TokenId)>,
    byte_tokens: [Option<TokenId>; 256],
    config: BpeConfig,
}

impl BpeModel {
    /// Creates a [`BpeModel`] from a [`Vocab`] and an ordered list of explicit `(left, right)`
    /// merge pairs.
    ///
    /// Earlier pairs in `merges` have higher merge priority (lower rank). Pairs whose `left`,
    /// `right`, or concatenated `left + right` piece is absent from `vocab` are ignored; duplicate
    /// pairs retain their earliest rank.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownTokenId`] if `config.unk_token` is not present in `vocab`.
    /// Returns [`Error::InvalidFormat`] if `merges` contains more than `u32::MAX` entries.
    pub fn new<S: AsRef<str>>(vocab: Vocab, merges: &[(S, S)], config: BpeConfig) -> Result<Self> {
        validate_unk_token(&vocab, config.unk_token)?;
        if u32::try_from(merges.len()).is_err() {
            return Err(Error::InvalidFormat(format!(
                "BPE merge list length ({}) exceeds u32::MAX",
                merges.len(),
            )));
        }

        let mut merge_map = HashMap::with_capacity(merges.len());
        let mut combined = String::new();
        for (idx, (left, right)) in merges.iter().enumerate() {
            let left_str = left.as_ref();
            let right_str = right.as_ref();
            let (Some(left_id), Some(right_id)) = (vocab.id(left_str), vocab.id(right_str)) else {
                continue;
            };
            combined.clear();
            combined.push_str(left_str);
            combined.push_str(right_str);
            let Some(merged_id) = vocab.id(&combined) else {
                continue;
            };
            let rank = u32::try_from(idx).expect("merge list length is validated against u32::MAX");
            merge_map
                .entry((left_id, right_id))
                .or_insert((rank, merged_id));
        }

        let byte_tokens = build_byte_fallback_table(&vocab);
        Ok(Self {
            vocab,
            merges: merge_map,
            byte_tokens,
            config,
        })
    }

    /// Creates a [`BpeModel`] with an empty merge table (used by vocabularies such as `kimi-k2`
    /// that omit `tokenizer.ggml.merges` and encode via direct vocabulary, character, or byte
    /// fallback lookups).
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownTokenId`] if `config.unk_token` is not present in `vocab`.
    pub fn without_merges(vocab: Vocab, config: BpeConfig) -> Result<Self> {
        validate_unk_token(&vocab, config.unk_token)?;
        let byte_tokens = build_byte_fallback_table(&vocab);
        Ok(Self {
            vocab,
            merges: HashMap::new(),
            byte_tokens,
            config,
        })
    }

    /// Creates a SentencePiece BPE [`BpeModel`] by reconstructing merge priorities from token
    /// scores in `vocab`.
    ///
    /// For every [`TokenKind::Normal`] vocabulary piece with at least two UTF-8 bytes, every split
    /// into two existing [`TokenKind::Normal`] pieces `(left, right)` becomes a merge candidate
    /// ordered by the merged piece's score descending (highest score merges earliest), breaking
    /// ties deterministically by `(left_id, right_id)` ascending — matching `llama.cpp` and
    /// HuggingFace `SpmConverter`. Non-normal tokens (`Control`, `Unknown`, `UserDefined`,
    /// `Unused`, `Byte`) are excluded so zero-scored special or byte-fallback entries never
    /// synthesize merges.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownTokenId`] if `config.unk_token` is not present in `vocab`.
    /// Returns [`Error::InvalidFormat`] if no [`TokenKind::Normal`] token in `vocab` has a score
    /// or if the number of reconstructed merges exceeds `u32::MAX`.
    pub fn from_spm_scores(vocab: Vocab, config: BpeConfig) -> Result<Self> {
        validate_unk_token(&vocab, config.unk_token)?;

        let mut has_any_score = false;
        let mut candidates: Vec<(f32, TokenId, TokenId, TokenId)> = Vec::new();
        for raw_id in 0..vocab.len() {
            let id =
                TokenId::new(u32::try_from(raw_id).expect("vocab length is bounded by u32::MAX"));
            if vocab.kind(id) != Some(TokenKind::Normal) {
                continue;
            }
            let score = match vocab.score(id) {
                Some(s) => {
                    has_any_score = true;
                    s
                }
                None => 0.0,
            };
            let Some(piece) = vocab.piece(id) else {
                continue;
            };
            // Skip empty, single-byte, or shadowed duplicate pieces.
            if piece.len() < 2 || vocab.id(piece) != Some(id) {
                continue;
            }
            for (split_byte, _) in piece.char_indices().skip(1) {
                let (left, right) = piece.split_at(split_byte);
                if let (Some(left_id), Some(right_id)) = (vocab.id(left), vocab.id(right)) {
                    if vocab.kind(left_id) == Some(TokenKind::Normal)
                        && vocab.kind(right_id) == Some(TokenKind::Normal)
                    {
                        candidates.push((score, left_id, right_id, id));
                    }
                }
            }
        }

        if !has_any_score {
            return Err(Error::InvalidFormat(
                "vocabulary has no token scores for SentencePiece merge reconstruction".to_owned(),
            ));
        }

        candidates.sort_by(|a, b| spm_merge_order((a.0, a.1, a.2), (b.0, b.1, b.2)));

        if u32::try_from(candidates.len()).is_err() {
            return Err(Error::InvalidFormat(format!(
                "reconstructed SPM merge count ({}) exceeds u32::MAX",
                candidates.len(),
            )));
        }

        let mut merge_map = HashMap::with_capacity(candidates.len());
        for (idx, (_, left_id, right_id, merged_id)) in candidates.into_iter().enumerate() {
            let rank = u32::try_from(idx).expect("candidate count is validated against u32::MAX");
            merge_map
                .entry((left_id, right_id))
                .or_insert((rank, merged_id));
        }

        let byte_tokens = build_byte_fallback_table(&vocab);
        Ok(Self {
            vocab,
            merges: merge_map,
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

    /// Returns the model's [`BpeConfig`].
    #[must_use]
    pub const fn config(&self) -> BpeConfig {
        self.config
    }

    /// Returns the number of active merge rules in the model.
    #[must_use]
    pub fn merge_count(&self) -> usize {
        self.merges.len()
    }

    /// Encodes a single pre-tokenized text `piece`, appending resulting token IDs to `out`.
    ///
    /// # Errors
    ///
    /// Currently infallible on valid [`BpeModel`] instances; returns `Result<()>` for uniform
    /// [`crate::Model`] dispatch.
    pub fn encode_piece(&self, piece: &str, out: &mut Vec<TokenId>) -> Result<()> {
        if piece.is_empty() {
            return Ok(());
        }

        if self.config.ignore_merges {
            if let Some(id) = self.vocab.id(piece) {
                out.push(id);
                return Ok(());
            }
        }

        let mut initial_ids = Vec::with_capacity(piece.len());
        self.symbolize(piece, &mut initial_ids);

        if initial_ids.is_empty() {
            return Ok(());
        }

        if initial_ids.len() == 1 || self.merges.is_empty() {
            out.extend_from_slice(&initial_ids);
            return Ok(());
        }

        self.merge_symbols(&initial_ids, out);
        Ok(())
    }

    fn symbolize(&self, piece: &str, ids: &mut Vec<TokenId>) {
        let mut char_buf = [0u8; 4];
        let mut prev_was_unk = false;

        for ch in piece.chars() {
            let ch_str = ch.encode_utf8(&mut char_buf);
            if let Some(id) = self.vocab.id(ch_str) {
                ids.push(id);
                prev_was_unk = false;
                continue;
            }

            if self.config.byte_fallback {
                for &byte in ch_str.as_bytes() {
                    if let Some(byte_id) = self.byte_tokens[usize::from(byte)] {
                        ids.push(byte_id);
                        prev_was_unk = false;
                    } else if let Some(unk_id) = self.config.unk_token {
                        if !self.config.fuse_unk || !prev_was_unk {
                            ids.push(unk_id);
                        }
                        prev_was_unk = true;
                    }
                }
            } else if let Some(unk_id) = self.config.unk_token {
                if !self.config.fuse_unk || !prev_was_unk {
                    ids.push(unk_id);
                }
                prev_was_unk = true;
            }
        }
    }

    fn merge_symbols(&self, initial_ids: &[TokenId], out: &mut Vec<TokenId>) {
        let len = initial_ids.len();
        let mut symbols: Vec<Symbol> = initial_ids
            .iter()
            .enumerate()
            .map(|(idx, &id)| Symbol {
                id,
                prev: idx.checked_sub(1),
                next: (idx + 1 < len).then_some(idx + 1),
                alive: true,
            })
            .collect();

        let mut heap = BinaryHeap::new();
        for pos in 0..(len - 1) {
            let left_id = symbols[pos].id;
            let right_id = symbols[pos + 1].id;
            if let Some(&(rank, merged_id)) = self.merges.get(&(left_id, right_id)) {
                heap.push(MergeCandidate {
                    rank,
                    left_pos: pos,
                    left_id,
                    right_id,
                    merged_id,
                });
            }
        }

        while let Some(cand) = heap.pop() {
            let left = symbols[cand.left_pos];
            if !left.alive || left.id != cand.left_id {
                continue;
            }
            let Some(right_pos) = left.next else {
                continue;
            };
            let right = symbols[right_pos];
            if !right.alive || right.id != cand.right_id {
                continue;
            }

            let next_pos = right.next;
            symbols[cand.left_pos].id = cand.merged_id;
            symbols[cand.left_pos].next = next_pos;
            symbols[right_pos].alive = false;
            if let Some(next_idx) = next_pos {
                symbols[next_idx].prev = Some(cand.left_pos);
            }

            if let Some(prev_idx) = symbols[cand.left_pos].prev {
                let prev_id = symbols[prev_idx].id;
                if let Some(&(rank, merged_id)) = self.merges.get(&(prev_id, cand.merged_id)) {
                    heap.push(MergeCandidate {
                        rank,
                        left_pos: prev_idx,
                        left_id: prev_id,
                        right_id: cand.merged_id,
                        merged_id,
                    });
                }
            }

            if let Some(next_idx) = next_pos {
                let next_id = symbols[next_idx].id;
                if let Some(&(rank, merged_id)) = self.merges.get(&(cand.merged_id, next_id)) {
                    heap.push(MergeCandidate {
                        rank,
                        left_pos: cand.left_pos,
                        left_id: cand.merged_id,
                        right_id: next_id,
                        merged_id,
                    });
                }
            }
        }

        let mut cursor = Some(0usize);
        while let Some(pos) = cursor {
            let sym = symbols[pos];
            out.push(sym.id);
            cursor = sym.next;
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Symbol {
    id: TokenId,
    prev: Option<usize>,
    next: Option<usize>,
    alive: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MergeCandidate {
    rank: u32,
    left_pos: usize,
    left_id: TokenId,
    right_id: TokenId,
    merged_id: TokenId,
}

impl Ord for MergeCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max-heap; invert so smallest rank (then leftmost position) pops first.
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left_pos.cmp(&self.left_pos))
            .then_with(|| {
                (other.left_id, other.right_id, other.merged_id).cmp(&(
                    self.left_id,
                    self.right_id,
                    self.merged_id,
                ))
            })
    }
}

impl PartialOrd for MergeCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Global SentencePiece merge ordering: score descending (higher score merges earlier),
/// breaking ties by `(left_id, right_id)` ascending using `f32::total_cmp`.
fn spm_merge_order(a: (f32, TokenId, TokenId), b: (f32, TokenId, TokenId)) -> Ordering {
    b.0.total_cmp(&a.0)
        .then_with(|| (a.1, a.2).cmp(&(b.1, b.2)))
}

fn validate_unk_token(vocab: &Vocab, unk_token: Option<TokenId>) -> Result<()> {
    if let Some(unk_id) = unk_token {
        if vocab.piece(unk_id).is_none() {
            return Err(Error::UnknownTokenId(unk_id.as_u32()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SpecialToken;

    fn add_all_byte_tokens(builder: &mut crate::VocabBuilder) {
        for byte in 0u8..=255u8 {
            builder
                .add_token(format!("<0x{byte:02X}>"), TokenKind::Byte, Some(-100.0))
                .unwrap();
        }
    }

    #[test]
    fn explicit_bpe_merges_respect_rank_order_and_left_to_right_ties() {
        let mut builder = Vocab::builder();
        let a = builder.add_token("a", TokenKind::Normal, None).unwrap();
        let b = builder.add_token("b", TokenKind::Normal, None).unwrap();
        let c = builder.add_token("c", TokenKind::Normal, None).unwrap();
        let aa = builder.add_token("aa", TokenKind::Normal, None).unwrap();
        let bc = builder.add_token("bc", TokenKind::Normal, None).unwrap();
        let aabc = builder.add_token("aabc", TokenKind::Normal, None).unwrap();
        let vocab = builder.build().unwrap();

        let merges = [("b", "c"), ("a", "a"), ("aa", "bc")];
        let model = BpeModel::new(vocab, &merges, BpeConfig::default()).unwrap();
        assert_eq!(model.merge_count(), 3);

        // Repeated pair "aaa" merges left-to-right into ["aa", "a"].
        let mut out = Vec::new();
        model.encode_piece("aaa", &mut out).unwrap();
        assert_eq!(out, vec![aa, a]);

        // Full chain "aabc" merges "bc" first, then "aa", then "aabc".
        out.clear();
        model.encode_piece("aabc", &mut out).unwrap();
        assert_eq!(out, vec![aabc]);

        // "ab" has no merge rule and stays split.
        out.clear();
        model.encode_piece("ab", &mut out).unwrap();
        assert_eq!(out, vec![a, b]);

        // "abc" merges only "bc".
        out.clear();
        model.encode_piece("abc", &mut out).unwrap();
        assert_eq!(out, vec![a, bc]);
        assert_ne!(c, bc);
    }

    #[test]
    fn repeated_pairs_handle_stale_heap_entries_cleanly() {
        let mut builder = Vocab::builder();
        builder.add_token("a", TokenKind::Normal, None).unwrap();
        let aa = builder.add_token("aa", TokenKind::Normal, None).unwrap();
        let aaaa = builder.add_token("aaaa", TokenKind::Normal, None).unwrap();
        let vocab = builder.build().unwrap();

        let model =
            BpeModel::new(vocab, &[("a", "a"), ("aa", "aa")], BpeConfig::default()).unwrap();
        let mut out = Vec::new();
        model.encode_piece("aaaaaa", &mut out).unwrap();
        assert_eq!(out, vec![aaaa, aa]);
    }

    #[test]
    fn ignore_merges_emits_whole_vocab_piece_without_running_merges() {
        let mut builder = Vocab::builder();
        let h = builder.add_token("h", TokenKind::Normal, None).unwrap();
        let i = builder.add_token("i", TokenKind::Normal, None).unwrap();
        let hi = builder.add_token("hi", TokenKind::Normal, None).unwrap();
        let vocab = builder.build().unwrap();

        let no_ignore = BpeModel::without_merges(vocab.clone(), BpeConfig::default()).unwrap();
        let mut out = Vec::new();
        no_ignore.encode_piece("hi", &mut out).unwrap();
        assert_eq!(out, vec![h, i]);

        let with_ignore =
            BpeModel::without_merges(vocab, BpeConfig::new().with_ignore_merges(true)).unwrap();
        out.clear();
        with_ignore.encode_piece("hi", &mut out).unwrap();
        assert_eq!(out, vec![hi]);
    }

    #[test]
    fn empty_merges_mode_encodes_by_character_and_byte_fallback() {
        let mut builder = Vocab::builder();
        let unk = builder
            .add_token("<unk>", TokenKind::Unknown, None)
            .unwrap();
        let a = builder.add_token("a", TokenKind::Normal, None).unwrap();
        add_all_byte_tokens(&mut builder);
        let vocab = builder.build().unwrap();

        let model = BpeModel::without_merges(
            vocab.clone(),
            BpeConfig::new()
                .with_byte_fallback(true)
                .with_unk_token(Some(unk)),
        )
        .unwrap();
        assert_eq!(model.merge_count(), 0);

        let mut out = Vec::new();
        model.encode_piece("a!", &mut out).unwrap();
        let bang = vocab.id("<0x21>").unwrap();
        assert_eq!(out, vec![a, bang]);
    }

    #[test]
    fn spm_score_reconstructed_merges_rank_by_score_desc_then_pair_ids() {
        let mut builder = Vocab::builder();
        let a = builder
            .add_token("a", TokenKind::Normal, Some(-10.0))
            .unwrap();
        let b = builder
            .add_token("b", TokenKind::Normal, Some(-10.0))
            .unwrap();
        let c = builder
            .add_token("c", TokenKind::Normal, Some(-10.0))
            .unwrap();
        // Give "bc" a higher score than "ab", so "abc" must merge "bc" first -> ["a", "bc"].
        let _ab = builder
            .add_token("ab", TokenKind::Normal, Some(-5.0))
            .unwrap();
        let bc = builder
            .add_token("bc", TokenKind::Normal, Some(-1.0))
            .unwrap();
        let vocab = builder.build().unwrap();

        let model = BpeModel::from_spm_scores(vocab, BpeConfig::default()).unwrap();
        let mut out = Vec::new();
        model.encode_piece("abc", &mut out).unwrap();
        assert_eq!(out, vec![a, bc]);
        assert_ne!(b, c);
    }

    #[test]
    fn spm_score_tie_breaks_by_left_then_right_token_id_ascending() {
        let mut builder = Vocab::builder();
        // Assign lower id to "a" than "b", and equal score to "ab" and "bc".
        // Candidate ("a", "b") has (id_a=0, id_b=1) < ("b", "c") with (id_b=1, id_c=2),
        // so "ab" merges earlier than "bc".
        let _a = builder
            .add_token("a", TokenKind::Normal, Some(-10.0))
            .unwrap();
        let _b = builder
            .add_token("b", TokenKind::Normal, Some(-10.0))
            .unwrap();
        let c = builder
            .add_token("c", TokenKind::Normal, Some(-10.0))
            .unwrap();
        let ab = builder
            .add_token("ab", TokenKind::Normal, Some(-2.0))
            .unwrap();
        let _bc = builder
            .add_token("bc", TokenKind::Normal, Some(-2.0))
            .unwrap();
        let vocab = builder.build().unwrap();

        let model = BpeModel::from_spm_scores(vocab, BpeConfig::default()).unwrap();
        let mut out = Vec::new();
        model.encode_piece("abc", &mut out).unwrap();
        assert_eq!(out, vec![ab, c]);
    }

    #[test]
    fn spm_byte_fallback_encodes_multibyte_emoji_into_hex_byte_tokens() {
        let mut builder = Vocab::builder();
        let unk = builder
            .add_token("<unk>", TokenKind::Unknown, Some(0.0))
            .unwrap();
        let hi = builder
            .add_token("▁hi", TokenKind::Normal, Some(-1.0))
            .unwrap();
        let sp = builder
            .add_token("▁", TokenKind::Normal, Some(-5.0))
            .unwrap();
        let h = builder
            .add_token("h", TokenKind::Normal, Some(-5.0))
            .unwrap();
        let i = builder
            .add_token("i", TokenKind::Normal, Some(-5.0))
            .unwrap();
        let _hi_part = builder
            .add_token("▁h", TokenKind::Normal, Some(-2.0))
            .unwrap();
        add_all_byte_tokens(&mut builder);
        let vocab = builder.build().unwrap();

        let model = BpeModel::from_spm_scores(
            vocab.clone(),
            BpeConfig::new()
                .with_byte_fallback(true)
                .with_unk_token(Some(unk))
                .with_fuse_unk(true),
        )
        .unwrap();

        // "🦀" is UTF-8 [0xF0, 0x9F, 0xA6, 0x80].
        let mut out = Vec::new();
        model.encode_piece("▁hi🦀", &mut out).unwrap();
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
        assert_ne!(sp, h);
        assert_ne!(h, i);
    }

    #[test]
    fn unk_token_and_fuse_unk_control_unknown_character_emission() {
        let mut builder = Vocab::builder();
        let unk = builder
            .add_token("<unk>", TokenKind::Unknown, None)
            .unwrap();
        let a = builder.add_token("a", TokenKind::Normal, None).unwrap();
        let vocab = builder.build().unwrap();

        let unfused =
            BpeModel::without_merges(vocab.clone(), BpeConfig::new().with_unk_token(Some(unk)))
                .unwrap();
        let mut out = Vec::new();
        unfused.encode_piece("a??a", &mut out).unwrap();
        assert_eq!(out, vec![a, unk, unk, a]);

        let fused = BpeModel::without_merges(
            vocab.clone(),
            BpeConfig::new()
                .with_unk_token(Some(unk))
                .with_fuse_unk(true),
        )
        .unwrap();
        out.clear();
        fused.encode_piece("a??a", &mut out).unwrap();
        assert_eq!(out, vec![a, unk, a]);

        let dropped = BpeModel::without_merges(vocab, BpeConfig::new()).unwrap();
        out.clear();
        dropped.encode_piece("a??a", &mut out).unwrap();
        assert_eq!(out, vec![a, a]);
    }

    #[test]
    fn empty_piece_and_invalid_configs_behave_safely() {
        let mut builder = Vocab::builder();
        builder.add_token("a", TokenKind::Normal, None).unwrap();
        let vocab = builder.build().unwrap();

        let err = BpeModel::from_spm_scores(vocab.clone(), BpeConfig::default()).unwrap_err();
        assert!(matches!(err, Error::InvalidFormat(_)));

        let err = BpeModel::without_merges(
            vocab.clone(),
            BpeConfig::new().with_unk_token(Some(TokenId::new(99))),
        )
        .unwrap_err();
        assert!(matches!(err, Error::UnknownTokenId(99)));

        let model = BpeModel::without_merges(vocab, BpeConfig::default()).unwrap();
        let mut out = Vec::new();
        model.encode_piece("", &mut out).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn spm_score_reconstructed_merges_exclude_non_normal_tokens() {
        let mut builder = Vocab::builder();
        let unk = builder
            .add_token("<unk>", TokenKind::Unknown, Some(0.0))
            .unwrap();
        let _bos = builder
            .add_token("<s>", TokenKind::Control, Some(0.0))
            .unwrap();
        let _unused = builder
            .add_token("xy", TokenKind::Unused, Some(0.0))
            .unwrap();
        let _byte_tok = builder
            .add_token("<0x41>", TokenKind::Byte, Some(0.0))
            .unwrap();
        // Normal single-character tokens whose concatenation spells "<s>", "<unk>", "xy", and "<0x41>".
        let lt = builder
            .add_token("<", TokenKind::Normal, Some(-10.0))
            .unwrap();
        let gt = builder
            .add_token(">", TokenKind::Normal, Some(-10.0))
            .unwrap();
        let s = builder
            .add_token("s", TokenKind::Normal, Some(-10.0))
            .unwrap();
        let x = builder
            .add_token("x", TokenKind::Normal, Some(-10.0))
            .unwrap();
        let y = builder
            .add_token("y", TokenKind::Normal, Some(-10.0))
            .unwrap();
        let s_gt = builder
            .add_token("s>", TokenKind::Normal, Some(-5.0))
            .unwrap();
        let hex_prefix = builder
            .add_token("<0x", TokenKind::Normal, Some(-10.0))
            .unwrap();
        let hex_suffix = builder
            .add_token("41>", TokenKind::Normal, Some(-10.0))
            .unwrap();
        let _u_nk = builder
            .add_token("unk>", TokenKind::Normal, Some(-10.0))
            .unwrap();
        // Also ensure a Normal piece cannot be built by merging a non-Normal half ("<s>" + "x").
        let _bos_x = builder
            .add_token("<s>x", TokenKind::Normal, Some(-1.0))
            .unwrap();
        let vocab = builder.build().unwrap();

        let model =
            BpeModel::from_spm_scores(vocab, BpeConfig::new().with_unk_token(Some(unk))).unwrap();

        // Only the Normal->Normal merge ("s", ">") -> "s>" should be synthesized;
        // "xy" (Unused), "<s>" (Control), "<unk>" (Unknown), "<0x41>" (Byte), and
        // ("<s>", "x") must not become merge rules.
        assert_eq!(model.merge_count(), 1);

        let mut out = Vec::new();
        model.encode_piece("xy", &mut out).unwrap();
        assert_eq!(out, vec![x, y]);

        out.clear();
        model.encode_piece("<s>", &mut out).unwrap();
        assert_eq!(out, vec![lt, s_gt]);

        assert_ne!(s, gt);
        assert_ne!(hex_prefix, hex_suffix);
    }

    #[test]
    fn explicit_spm_merges_work_with_gemma4_eos_control_override() {
        let mut builder = Vocab::builder();
        let eos = builder.add_token("<eos>", TokenKind::Normal, None).unwrap();
        builder
            .add_special_token(SpecialToken::new(eos, "<eos>", true))
            .unwrap();
        builder.add_token("▁", TokenKind::Normal, None).unwrap();
        builder.add_token("o", TokenKind::Normal, None).unwrap();
        builder.add_token("k", TokenKind::Normal, None).unwrap();
        builder.add_token("▁o", TokenKind::Normal, None).unwrap();
        let ok = builder.add_token("▁ok", TokenKind::Normal, None).unwrap();
        let vocab = builder.build().unwrap();

        assert!(vocab.is_special(eos));
        let model = BpeModel::new(
            vocab,
            &[("▁", "o"), ("▁o", "k")],
            BpeConfig::new().with_byte_fallback(true),
        )
        .unwrap();
        let mut out = Vec::new();
        model.encode_piece("▁ok", &mut out).unwrap();
        assert_eq!(out, vec![ok]);
    }
}
