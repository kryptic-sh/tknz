//! Linear-time, O(1)-memory incremental UTF-8 streaming decoder.
//!
//! [`StreamDecoder`] decodes one [`TokenId`] at a time in O(1) work per token, holding only the
//! trailing incomplete UTF-8 sequence (at most 3 bytes) and the previous non-skipped token ID for
//! leading-space context. Explicit marker token IDs are emitted verbatim even when
//! `skip_special_tokens` is enabled, flushing any pending bytes first so markers never corrupt
//! split multi-byte characters.

use std::collections::HashSet;

use crate::Decoder;
use crate::DecoderRoute;
use crate::Error;
use crate::Result;
use crate::TokenId;
use crate::Vocab;
use crate::byte_level;
use crate::decoder::parse_hex_byte_token;

/// Configuration options for [`StreamDecoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamConfig {
    /// When `true`, skip tokens for which [`Vocab::should_skip_on_decode`] returns `true`
    /// (`Control`, `Unknown`, and tokens marked `special = true`) unless listed in
    /// [`Self::marker_ids`]. Defaults to `true`.
    pub skip_special_tokens: bool,
    /// Token IDs emitted verbatim even when [`Self::skip_special_tokens`] is `true`.
    ///
    /// Any pending incomplete UTF-8 bytes are flushed as U+FFFD before emitting a marker, and
    /// markers do not become left context for subsequent text tokens.
    pub marker_ids: HashSet<TokenId>,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamConfig {
    /// Creates a [`StreamConfig`] with `skip_special_tokens = true` and no marker IDs.
    #[must_use]
    pub fn new() -> Self {
        Self {
            skip_special_tokens: true,
            marker_ids: HashSet::new(),
        }
    }

    /// Sets [`Self::skip_special_tokens`].
    #[must_use]
    pub const fn with_skip_special_tokens(mut self, skip_special_tokens: bool) -> Self {
        self.skip_special_tokens = skip_special_tokens;
        self
    }

    /// Replaces [`Self::marker_ids`] with the given collection of marker token IDs.
    #[must_use]
    pub fn with_marker_ids(mut self, marker_ids: impl IntoIterator<Item = TokenId>) -> Self {
        self.marker_ids = marker_ids.into_iter().collect();
        self
    }

    /// Adds a single marker token ID to [`Self::marker_ids`].
    #[must_use]
    pub fn with_marker(mut self, marker_id: TokenId) -> Self {
        self.marker_ids.insert(marker_id);
        self
    }
}

/// Incremental UTF-8 detokenizer holding bounded O(1) state.
///
/// Validated at construction via [`Decoder::stream_route`] so unstreamable decoder pipelines fail
/// immediately rather than silently diverging from batch [`Decoder::decode`].
#[derive(Debug, Clone)]
pub struct StreamDecoder<'a> {
    vocab: &'a Vocab,
    decoder: &'a Decoder,
    route: DecoderRoute,
    config: StreamConfig,
    /// Most recent non-skipped, non-marker token ID used as left context for text tokens.
    last_token: Option<TokenId>,
    /// Trailing incomplete UTF-8 bytes waiting for completion (always `< 4` bytes between pushes).
    pending: Vec<u8>,
    /// Whether invalid UTF-8 bytes emit one U+FFFD per byte (`ByteFallback`) rather than one
    /// U+FFFD per maximal ill-formed subsequence (`ByteLevel`).
    per_byte_replacement: bool,
}

impl<'a> StreamDecoder<'a> {
    /// Creates a new [`StreamDecoder`] after validating that `decoder` is streamable.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if `decoder.stream_route()` rejects the pipeline.
    pub fn new(vocab: &'a Vocab, decoder: &'a Decoder, config: StreamConfig) -> Result<Self> {
        let route = decoder.stream_route()?;
        Ok(Self {
            vocab,
            decoder,
            route,
            config,
            last_token: None,
            pending: Vec::with_capacity(4),
            per_byte_replacement: matches!(route, DecoderRoute::ByteFallback),
        })
    }

    /// Returns the validated [`DecoderRoute`] used by this stream decoder.
    #[must_use]
    pub const fn route(&self) -> DecoderRoute {
        self.route
    }

    /// Returns the [`StreamConfig`] used by this stream decoder.
    #[must_use]
    pub const fn config(&self) -> &StreamConfig {
        &self.config
    }

    /// Returns the number of incomplete UTF-8 bytes currently buffered (always `<= 3`).
    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Pushes a single token ID and returns any newly completed UTF-8 text.
    ///
    /// Incomplete multi-byte UTF-8 sequences are held until subsequent tokens complete them or
    /// [`Self::flush`] is called. Bytes that can never form valid UTF-8 are emitted immediately as
    /// U+FFFD according to the active decoder route.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownTokenId`] if `id` is outside the vocabulary.
    /// Returns [`Error::InvalidFormat`] if a regex-based [`Decoder::Replace`] fails during
    /// matching.
    pub fn push(&mut self, id: TokenId) -> Result<String> {
        let mut out = String::new();
        self.push_into(id, &mut out)?;
        Ok(out)
    }

    /// Pushes a slice of token IDs in order and returns the concatenated newly completed text.
    ///
    /// Produces the exact same output as calling [`Self::push`] for each token individually.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownTokenId`] if any ID in `ids` is outside the vocabulary.
    /// Returns [`Error::InvalidFormat`] if a regex-based [`Decoder::Replace`] fails during
    /// matching.
    pub fn push_slice(&mut self, ids: &[TokenId]) -> Result<String> {
        let mut out = String::new();
        for &id in ids {
            self.push_into(id, &mut out)?;
        }
        Ok(out)
    }

    /// Flushes any trailing incomplete UTF-8 bytes as U+FFFD replacement characters and clears the
    /// pending byte buffer.
    ///
    /// Returns an empty string when no incomplete bytes are buffered.
    #[must_use]
    pub fn flush(&mut self) -> String {
        let mut out = String::new();
        self.flush_pending_into(&mut out);
        out
    }

    /// Resets the stream decoder to its initial state, discarding any pending bytes and left
    /// context.
    pub fn reset(&mut self) {
        self.last_token = None;
        self.pending.clear();
        self.per_byte_replacement = matches!(self.route, DecoderRoute::ByteFallback);
    }

    fn push_into(&mut self, id: TokenId, out: &mut String) -> Result<()> {
        let Some(piece) = self.vocab.piece(id) else {
            return Err(Error::UnknownTokenId(id.as_u32()));
        };

        // Marker check runs before skip_special_tokens: markers are typically Control/special
        // tokens that downstream output parsers still need verbatim.
        if self.config.marker_ids.contains(&id) {
            self.flush_pending_into(out);
            out.push_str(piece);
            return Ok(());
        }

        if self
            .vocab
            .should_skip_on_decode(id, self.config.skip_special_tokens)
        {
            return Ok(());
        }

        match self.route {
            DecoderRoute::ByteLevel => {
                self.per_byte_replacement = false;
                self.push_byte_level_piece(piece, out);
            }
            DecoderRoute::ByteFallback => {
                if let Some(byte) = parse_hex_byte_token(piece) {
                    self.per_byte_replacement = true;
                    // A SentencePiece sidecar decoder (`Replace`, `ByteFallback`, `Fuse`,
                    // `Strip(' ', 1, 0)`) strips a leading space on the very first token.
                    let stripped = self.last_token.is_none()
                        && self
                            .decoder
                            .decode_pieces(vec![piece.to_owned()])?
                            .iter()
                            .all(String::is_empty);
                    if !stripped {
                        self.push_bytes(&[byte], out);
                    }
                } else {
                    self.flush_pending_into(out);
                    self.push_text_piece(piece, out)?;
                }
            }
            DecoderRoute::Text => {
                self.flush_pending_into(out);
                self.push_text_piece(piece, out)?;
            }
        }

        self.last_token = Some(id);
        Ok(())
    }

    fn push_byte_level_piece(&mut self, piece: &str, out: &mut String) {
        let mut chunk_bytes = Vec::with_capacity(piece.len());
        for ch in piece.chars() {
            if let Some(byte) = byte_level::char_to_byte(ch) {
                chunk_bytes.push(byte);
            } else {
                if !chunk_bytes.is_empty() {
                    self.push_bytes(&chunk_bytes, out);
                    chunk_bytes.clear();
                }
                self.flush_pending_into(out);
                out.push(ch);
            }
        }
        if !chunk_bytes.is_empty() {
            self.push_bytes(&chunk_bytes, out);
        }
    }

    fn push_bytes(&mut self, bytes: &[u8], out: &mut String) {
        self.pending.extend_from_slice(bytes);
        let mut consumed = 0usize;
        let mut kept = 0usize;
        for chunk in self.pending.utf8_chunks() {
            out.push_str(chunk.valid());
            let bad = chunk.invalid();
            consumed += chunk.valid().len() + bad.len();
            if bad.is_empty() {
                continue;
            }
            let incomplete = std::str::from_utf8(bad).is_err_and(|e| e.error_len().is_none());
            if incomplete && consumed == self.pending.len() {
                kept = bad.len();
            } else {
                emit_replacement(self.per_byte_replacement, bad.len(), out);
            }
        }
        let drain_end = self.pending.len() - kept;
        self.pending.drain(..drain_end);
    }

    fn flush_pending_into(&mut self, out: &mut String) {
        if !self.pending.is_empty() {
            emit_replacement(self.per_byte_replacement, self.pending.len(), out);
            self.pending.clear();
        }
    }

    fn push_text_piece(&self, piece: &str, out: &mut String) -> Result<()> {
        if let Some(last_piece) = self.last_token.and_then(|id| self.vocab.piece(id)) {
            let context = self
                .decoder
                .decode_pieces(vec![last_piece.to_owned()])?
                .concat();
            let both = self
                .decoder
                .decode_pieces(vec![last_piece.to_owned(), piece.to_owned()])?
                .concat();
            if let Some(suffix) = both.strip_prefix(&context) {
                out.push_str(suffix);
                return Ok(());
            }
        }
        let single = self.decoder.decode_pieces(vec![piece.to_owned()])?.concat();
        out.push_str(&single);
        Ok(())
    }
}

fn emit_replacement(per_byte: bool, byte_count: usize, out: &mut String) {
    let count = if per_byte { byte_count } else { 1 };
    out.extend(std::iter::repeat_n(char::REPLACEMENT_CHARACTER, count));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PrependScheme;
    use crate::SpecialToken;
    use crate::TokenKind;

    fn byte_level_vocab() -> Vocab {
        let mut builder = Vocab::builder();
        for b in 0u8..=u8::MAX {
            builder
                .add_token(
                    byte_level::byte_to_char(b).to_string(),
                    TokenKind::Normal,
                    None,
                )
                .unwrap();
        }
        let eos = builder
            .add_token("<|endoftext|>", TokenKind::Control, None)
            .unwrap();
        builder
            .add_special_token(SpecialToken::new(eos, "<|endoftext|>", true))
            .unwrap();
        let think = builder
            .add_token("<|think|>", TokenKind::Control, None)
            .unwrap();
        builder
            .add_special_token(SpecialToken::new(think, "<|think|>", true))
            .unwrap();
        builder
            .add_token("<user_tok>", TokenKind::UserDefined, None)
            .unwrap();
        builder.build().unwrap()
    }

    fn spm_vocab() -> Vocab {
        let mut builder = Vocab::builder();
        builder
            .add_token("<unk>", TokenKind::Unknown, Some(0.0))
            .unwrap();
        builder
            .add_token("<s>", TokenKind::Control, Some(0.0))
            .unwrap();
        builder
            .add_token("[TOOL_CALLS]", TokenKind::Control, Some(0.0))
            .unwrap();
        builder
            .add_token("<user>", TokenKind::UserDefined, Some(0.0))
            .unwrap();
        builder
            .add_token("▁", TokenKind::Normal, Some(0.0))
            .unwrap();
        builder
            .add_token("▁Hello", TokenKind::Normal, Some(0.0))
            .unwrap();
        builder
            .add_token("▁world", TokenKind::Normal, Some(0.0))
            .unwrap();
        builder
            .add_token("!", TokenKind::Normal, Some(0.0))
            .unwrap();
        builder
            .add_token("a", TokenKind::Normal, Some(0.0))
            .unwrap();
        for b in 0u8..=u8::MAX {
            builder
                .add_token(format!("<0x{b:02X}>"), TokenKind::Byte, Some(0.0))
                .unwrap();
        }
        builder.build().unwrap()
    }

    fn spm_byte_id(b: u8) -> TokenId {
        TokenId::new(9 + u32::from(b))
    }

    fn spm_sidecar_decoder() -> Decoder {
        Decoder::sequence(vec![
            Decoder::replace_literal("▁", " "),
            Decoder::ByteFallback,
            Decoder::Fuse,
            Decoder::strip(' ', 1, 0),
        ])
    }

    fn stream_all(
        vocab: &Vocab,
        decoder: &Decoder,
        ids: &[TokenId],
        config: StreamConfig,
        flush: bool,
    ) -> Vec<String> {
        let mut stream = StreamDecoder::new(vocab, decoder, config).unwrap();
        let mut chunks = Vec::new();
        for &id in ids {
            let chunk = stream.push(id).unwrap();
            assert!(
                stream.pending_len() < 4,
                "pending buffer must stay strictly below 4 bytes"
            );
            if !chunk.is_empty() {
                chunks.push(chunk);
            }
        }
        if flush {
            let tail = stream.flush();
            if !tail.is_empty() {
                chunks.push(tail);
            }
        }
        chunks
    }

    #[test]
    fn byte_level_streaming_matches_batch_decode_across_split_emoji_and_multibyte() {
        let vocab = byte_level_vocab();
        let decoder = Decoder::ByteLevel;
        let text = "héllo 🚀 世界, café — ok";
        let ids: Vec<TokenId> = text.bytes().map(|b| TokenId::new(u32::from(b))).collect();

        let chunks = stream_all(&vocab, &decoder, &ids, StreamConfig::default(), true);
        assert_eq!(chunks.concat(), text);
        assert_eq!(chunks.concat(), decoder.decode(&vocab, &ids, true).unwrap());
    }

    #[test]
    fn byte_fallback_streaming_matches_batch_decode_across_split_emoji_and_leading_strip() {
        let vocab = spm_vocab();
        let decoder = spm_sidecar_decoder();

        let mut ids = vec![
            vocab.id("<s>").unwrap(),
            vocab.id("▁Hello").unwrap(),
            vocab.id("▁world").unwrap(),
        ];
        // Append 4-byte emoji "🚀" split across four <0xXX> tokens.
        ids.extend("🚀".bytes().map(spm_byte_id));
        ids.push(vocab.id("!").unwrap());

        let chunks = stream_all(&vocab, &decoder, &ids, StreamConfig::default(), true);
        assert_eq!(chunks.concat(), "Hello world🚀!");
        assert_eq!(chunks.concat(), decoder.decode(&vocab, &ids, true).unwrap());
    }

    #[test]
    fn leading_space_byte_fallback_token_is_stripped_only_at_start_of_stream() {
        let vocab = spm_vocab();
        let decoder = spm_sidecar_decoder();
        let ids = [
            spm_byte_id(b' '),
            vocab.id("<s>").unwrap(),
            spm_byte_id(b' '),
            vocab.id("a").unwrap(),
        ];
        let got = stream_all(&vocab, &decoder, &ids, StreamConfig::default(), true).concat();
        assert_eq!(got, " a");
        assert_eq!(got, decoder.decode(&vocab, &ids, true).unwrap());
    }

    #[test]
    fn metaspace_text_route_streaming_strips_only_first_token_leading_metaspace() {
        let vocab = spm_vocab();
        for scheme in [
            PrependScheme::Always,
            PrependScheme::First,
            PrependScheme::Never,
        ] {
            let decoder = Decoder::default_metaspace(scheme);
            let ids = [
                vocab.id("<s>").unwrap(),
                vocab.id("▁Hello").unwrap(),
                vocab.id("▁world").unwrap(),
                vocab.id("!").unwrap(),
            ];
            let got = stream_all(&vocab, &decoder, &ids, StreamConfig::default(), true).concat();
            let want = decoder.decode(&vocab, &ids, true).unwrap();
            assert_eq!(got, want, "scheme {scheme:?}");
        }
    }

    #[test]
    fn invalid_utf8_flushes_per_sequence_for_byte_level_and_per_byte_for_byte_fallback() {
        let bl_vocab = byte_level_vocab();
        let bl_dec = Decoder::ByteLevel;
        // "a" followed by first 2 bytes of "世" (E4, B8).
        let bl_ids = [
            TokenId::new(u32::from(b'a')),
            TokenId::new(0xE4),
            TokenId::new(0xB8),
        ];
        assert_eq!(
            stream_all(&bl_vocab, &bl_dec, &bl_ids, StreamConfig::default(), false),
            vec!["a"]
        );
        assert_eq!(
            stream_all(&bl_vocab, &bl_dec, &bl_ids, StreamConfig::default(), true),
            vec!["a", "\u{FFFD}"]
        );
        assert_eq!(
            stream_all(&bl_vocab, &bl_dec, &bl_ids, StreamConfig::default(), true).concat(),
            bl_dec.decode(&bl_vocab, &bl_ids, true).unwrap()
        );

        let spm_vocab = spm_vocab();
        let spm_dec = Decoder::ByteFallback;
        let spm_ids = [
            spm_vocab.id("a").unwrap(),
            spm_byte_id(0xE4),
            spm_byte_id(0xB8),
        ];
        assert_eq!(
            stream_all(
                &spm_vocab,
                &spm_dec,
                &spm_ids,
                StreamConfig::default(),
                false
            ),
            vec!["a"]
        );
        assert_eq!(
            stream_all(
                &spm_vocab,
                &spm_dec,
                &spm_ids,
                StreamConfig::default(),
                true
            ),
            vec!["a", "\u{FFFD}\u{FFFD}"]
        );
        assert_eq!(
            stream_all(
                &spm_vocab,
                &spm_dec,
                &spm_ids,
                StreamConfig::default(),
                true
            )
            .concat(),
            spm_dec.decode(&spm_vocab, &spm_ids, true).unwrap()
        );
    }

    #[test]
    fn bytes_that_cannot_complete_emit_replacement_immediately_during_stream() {
        let spm_vocab = spm_vocab();
        let spm_dec = Decoder::ByteFallback;
        let lead = [spm_byte_id(0xE4); 3];
        assert_eq!(
            stream_all(&spm_vocab, &spm_dec, &lead, StreamConfig::default(), false),
            vec!["\u{FFFD}", "\u{FFFD}"]
        );
        assert_eq!(
            stream_all(&spm_vocab, &spm_dec, &lead, StreamConfig::default(), true).concat(),
            spm_dec.decode(&spm_vocab, &lead, true).unwrap()
        );

        let bl_vocab = byte_level_vocab();
        let bl_dec = Decoder::ByteLevel;
        let bl_lead = [TokenId::new(0xE4); 3];
        assert_eq!(
            stream_all(&bl_vocab, &bl_dec, &bl_lead, StreamConfig::default(), false),
            vec!["\u{FFFD}", "\u{FFFD}"]
        );
        assert_eq!(
            stream_all(&bl_vocab, &bl_dec, &bl_lead, StreamConfig::default(), true).concat(),
            bl_dec.decode(&bl_vocab, &bl_lead, true).unwrap()
        );
    }

    #[test]
    fn special_tokens_between_multibyte_parts_are_skipped_without_breaking_character() {
        let bl_vocab = byte_level_vocab();
        let bl_eos = bl_vocab.id("<|endoftext|>").unwrap();
        let bl_ids: Vec<TokenId> = "世"
            .bytes()
            .flat_map(|b| [TokenId::new(u32::from(b)), bl_eos])
            .collect();
        assert_eq!(
            stream_all(
                &bl_vocab,
                &Decoder::ByteLevel,
                &bl_ids,
                StreamConfig::default(),
                true
            )
            .concat(),
            "世"
        );

        let spm_vocab = spm_vocab();
        let bos = spm_vocab.id("<s>").unwrap();
        let spm_ids: Vec<TokenId> = "世".bytes().flat_map(|b| [spm_byte_id(b), bos]).collect();
        assert_eq!(
            stream_all(
                &spm_vocab,
                &Decoder::ByteFallback,
                &spm_ids,
                StreamConfig::default(),
                true
            )
            .concat(),
            "世"
        );
    }

    #[test]
    fn skip_special_tokens_omits_control_and_keeps_user_defined_tokens() {
        let vocab = spm_vocab();
        let decoder = spm_sidecar_decoder();
        let ids = [
            vocab.id("<s>").unwrap(),
            vocab.id("▁Hello").unwrap(),
            vocab.id("<user>").unwrap(),
            vocab.id("<unk>").unwrap(),
            vocab.id("▁world").unwrap(),
        ];

        let skipped = stream_all(&vocab, &decoder, &ids, StreamConfig::default(), true).concat();
        assert_eq!(skipped, "Hello<user> world");
        assert_eq!(skipped, decoder.decode(&vocab, &ids, true).unwrap());

        let kept = stream_all(
            &vocab,
            &decoder,
            &ids,
            StreamConfig::new().with_skip_special_tokens(false),
            true,
        )
        .concat();
        assert_eq!(kept, "<s> Hello<user><unk> world");
        assert_eq!(kept, decoder.decode(&vocab, &ids, false).unwrap());
    }

    #[test]
    fn marker_passthrough_emits_verbatim_flushes_pending_bytes_and_preserves_left_context() {
        let vocab = spm_vocab();
        let decoder = spm_sidecar_decoder();
        let marker = vocab.id("[TOOL_CALLS]").unwrap();
        let config = StreamConfig::new().with_marker(marker);

        // Marker between two text tokens: does not become left context, so "▁world" still keeps
        // its leading space after "▁Hello".
        let text_ids = [
            vocab.id("▁Hello").unwrap(),
            marker,
            vocab.id("▁world").unwrap(),
        ];
        assert_eq!(
            stream_all(&vocab, &decoder, &text_ids, config.clone(), true).concat(),
            "Hello[TOOL_CALLS] world"
        );

        // Marker arriving mid-UTF-8-sequence flushes pending bytes as U+FFFD first so the marker
        // never corrupts or merges with the split character.
        let split_ids = [
            spm_byte_id(0xE4),
            spm_byte_id(0xB8),
            marker,
            spm_byte_id(0x96),
        ];
        assert_eq!(
            stream_all(&vocab, &decoder, &split_ids, config, true),
            vec!["\u{FFFD}\u{FFFD}[TOOL_CALLS]", "\u{FFFD}"]
        );

        // Same mid-character flush for ByteLevel (single U+FFFD for the 2-byte prefix).
        let bl_vocab = byte_level_vocab();
        let bl_marker = bl_vocab.id("<|think|>").unwrap();
        let bl_config = StreamConfig::new().with_marker(bl_marker);
        let bl_ids = [
            TokenId::new(0xE4),
            TokenId::new(0xB8),
            bl_marker,
            TokenId::new(0x96),
        ];
        assert_eq!(
            stream_all(&bl_vocab, &Decoder::ByteLevel, &bl_ids, bl_config, true),
            vec!["\u{FFFD}<|think|>", "\u{FFFD}"]
        );
    }

    #[test]
    fn stream_decoder_rejects_unstreamable_decoder_and_unknown_token_ids() {
        let vocab = spm_vocab();
        let bad = Decoder::sequence(vec![Decoder::ByteLevel, Decoder::strip(' ', 1, 0)]);
        assert!(matches!(
            StreamDecoder::new(&vocab, &bad, StreamConfig::default()),
            Err(Error::Unsupported(_))
        ));

        let mut stream =
            StreamDecoder::new(&vocab, &Decoder::ByteFallback, StreamConfig::default()).unwrap();
        let err = stream.push(TokenId::new(999_999)).unwrap_err();
        assert!(matches!(err, Error::UnknownTokenId(999_999)));
    }

    #[test]
    fn stream_decoder_reset_clears_pending_bytes_and_left_context() {
        let vocab = spm_vocab();
        let decoder = spm_sidecar_decoder();
        let mut stream = StreamDecoder::new(&vocab, &decoder, StreamConfig::default()).unwrap();

        assert_eq!(stream.push(vocab.id("▁Hello").unwrap()).unwrap(), "Hello");
        assert_eq!(stream.push(spm_byte_id(0xE4)).unwrap(), "");
        assert_eq!(stream.pending_len(), 1);

        stream.reset();
        assert_eq!(stream.pending_len(), 0);
        assert_eq!(stream.flush(), "");
        // After reset, "▁world" is treated as the first token again and strips its leading space.
        assert_eq!(stream.push(vocab.id("▁world").unwrap()).unwrap(), "world");
    }

    #[test]
    fn push_slice_matches_single_token_streaming_and_batch_decode() {
        let vocab = byte_level_vocab();
        let decoder = Decoder::sequence(vec![Decoder::ByteLevel, Decoder::Fuse]);
        let text = "日本語。🚀 café";
        let ids: Vec<TokenId> = text.bytes().map(|b| TokenId::new(u32::from(b))).collect();

        let mut stream = StreamDecoder::new(&vocab, &decoder, StreamConfig::default()).unwrap();
        let mut got = String::new();
        for chunk in ids.chunks(3) {
            got.push_str(&stream.push_slice(chunk).unwrap());
        }
        got.push_str(&stream.flush());
        assert_eq!(got, text);
        assert_eq!(got, decoder.decode(&vocab, &ids, true).unwrap());
    }

    #[test]
    fn random_invalid_byte_streams_match_batch_decode_exactly() {
        let bl_vocab = byte_level_vocab();
        let spm_vocab = spm_vocab();
        let spm_dec = spm_sidecar_decoder();

        // Deterministic xorshift64 sequence covering valid UTF-8, invalid bytes, and special IDs.
        let mut state = 0x5EED_CAFE_BABE_1234u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let bl_ids: Vec<TokenId> = (0..500)
            .map(|_| TokenId::new((next() % bl_vocab.len() as u64) as u32))
            .collect();
        let bl_streamed = stream_all(
            &bl_vocab,
            &Decoder::ByteLevel,
            &bl_ids,
            StreamConfig::default(),
            true,
        )
        .concat();
        assert_eq!(
            bl_streamed,
            Decoder::ByteLevel.decode(&bl_vocab, &bl_ids, true).unwrap()
        );

        let spm_ids: Vec<TokenId> = (0..500)
            .map(|_| TokenId::new((next() % spm_vocab.len() as u64) as u32))
            .collect();
        let spm_streamed = stream_all(
            &spm_vocab,
            &spm_dec,
            &spm_ids,
            StreamConfig::default(),
            true,
        )
        .concat();
        assert_eq!(
            spm_streamed,
            spm_dec.decode(&spm_vocab, &spm_ids, true).unwrap()
        );
    }

    #[test]
    fn wordpiece_text_route_streaming_strips_prefix_and_rejects_cleanup() {
        let mut vb = Vocab::builder();
        let cls = vb.add_token("[CLS]", TokenKind::Control, None).unwrap();
        let un = vb.add_token("un", TokenKind::Normal, None).unwrap();
        let aff = vb.add_token("##aff", TokenKind::Normal, None).unwrap();
        let able = vb.add_token("##able", TokenKind::Normal, None).unwrap();
        let word = vb.add_token("word", TokenKind::Normal, None).unwrap();
        let vocab = vb.build().unwrap();

        let decoder = Decoder::word_piece("##", false);
        let ids = [cls, un, aff, able, word];
        let got = stream_all(&vocab, &decoder, &ids, StreamConfig::default(), true).concat();
        let want = decoder.decode(&vocab, &ids, true).unwrap();
        assert_eq!(got, "unaffable word");
        assert_eq!(got, want);

        assert!(matches!(
            StreamDecoder::new(
                &vocab,
                &Decoder::word_piece("##", true),
                StreamConfig::default()
            ),
            Err(Error::Unsupported(_))
        ));
    }
}
