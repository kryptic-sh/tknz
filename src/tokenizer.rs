//! High-level [`Tokenizer`] combining special-token partitioning, normalization,
//! pre-tokenization, subword encoding, decoding, and streaming UTF-8 detokenization.

use crate::Decoder;
use crate::DecoderRoute;
use crate::Error;
use crate::Model;
use crate::Normalizer;
use crate::PreTokenizer;
use crate::Result;
use crate::Segment;
use crate::SpecialMatcher;
use crate::SpecialStrip;
use crate::SpecialToken;
use crate::StreamConfig;
use crate::StreamDecoder;
use crate::TokenId;
use crate::Vocab;

/// Complete LLM tokenizer pipeline tying together vocabulary, special-token matching,
/// normalization, pre-tokenization, subword model, decoder, and boundary-token configuration.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    model: Model,
    specials: SpecialMatcher,
    special_strip: SpecialStrip,
    normalizer: Normalizer,
    pre_tokenizer: Option<PreTokenizer>,
    decoder: Decoder,
    bos_id: Option<TokenId>,
    eos_id: Option<TokenId>,
    unk_id: Option<TokenId>,
    pad_id: Option<TokenId>,
    eot_id: Option<TokenId>,
    eog_ids: Vec<TokenId>,
    add_bos: bool,
    add_eos: bool,
}

impl Tokenizer {
    /// Creates a [`TokenizerBuilder`] for constructing a [`Tokenizer`] around `model`.
    #[must_use]
    pub fn builder(model: impl Into<Model>) -> TokenizerBuilder {
        TokenizerBuilder::new(model.into())
    }

    /// Encodes `text` into a sequence of [`TokenId`]s.
    ///
    /// Special and user-defined tokens registered in the vocabulary are matched atomically before
    /// normalization (`normalized == false`) or after normalization (`normalized == true`). When
    /// `add_special_tokens` is `true`, configured BOS/EOS boundary tokens are prepended/appended
    /// if not already present at the start/end of the encoded sequence.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if a regex normalizer or pre-tokenizer fails during
    /// matching, or propagates any encoding error from the underlying [`Model`].
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<TokenId>> {
        let mut out = Vec::new();
        let mut is_first_segment = true;

        for segment in self.specials.partition(text) {
            match segment {
                Segment::Token(id) => {
                    out.push(id);
                    is_first_segment = false;
                }
                Segment::Text(raw) => {
                    let normalized = self.normalizer.normalize(raw)?;
                    if self.specials.has_normalized_tokens() {
                        for sub in self.specials.partition_normalized(&normalized) {
                            match sub {
                                Segment::Token(id) => {
                                    out.push(id);
                                    is_first_segment = false;
                                }
                                Segment::Text(part) => {
                                    self.encode_normalized_text(part, is_first_segment, &mut out)?;
                                    is_first_segment = false;
                                }
                            }
                        }
                    } else {
                        self.encode_normalized_text(&normalized, is_first_segment, &mut out)?;
                        is_first_segment = false;
                    }
                }
            }
        }

        if add_special_tokens {
            if self.add_bos {
                if let Some(bos) = self.bos_id.filter(|b| out.first() != Some(b)) {
                    out.insert(0, bos);
                }
            }
            if self.add_eos {
                if let Some(eos) = self.eos_id.filter(|e| out.last() != Some(e)) {
                    out.push(eos);
                }
            }
        }

        Ok(out)
    }

    /// Shorthand for [`Self::encode(text, true)`](Self::encode), matching inline special and
    /// user-defined tokens and adding configured BOS/EOS boundary tokens.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if a regex normalizer or pre-tokenizer fails during
    /// matching, or propagates any encoding error from the underlying [`Model`].
    pub fn encode_with_specials(&self, text: &str) -> Result<Vec<TokenId>> {
        self.encode(text, true)
    }

    /// Encodes `text` literally, bypassing special-token matching and without adding BOS/EOS.
    ///
    /// Text still passes through normalization, pre-tokenization, and the subword model so
    /// literal occurrences of special-token strings (for example in user prompts or tool payloads)
    /// are tokenized as ordinary text.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if a regex normalizer or pre-tokenizer fails during
    /// matching, or propagates any encoding error from the underlying [`Model`].
    pub fn encode_literal(&self, text: &str) -> Result<Vec<TokenId>> {
        let mut out = Vec::new();
        if text.is_empty() {
            return Ok(out);
        }
        let normalized = self.normalizer.normalize(text)?;
        self.encode_normalized_text(&normalized, true, &mut out)?;
        Ok(out)
    }

    /// Decodes a sequence of token IDs into a UTF-8 string.
    ///
    /// When `skip_special_tokens` is `true`, tokens for which [`Vocab::should_skip_on_decode`]
    /// returns `true` (`Control`, `Unknown`, and `special = true`) are omitted while
    /// `UserDefined` tokens remain visible.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownTokenId`] if any ID in `ids` is outside the vocabulary, or
    /// [`Error::InvalidFormat`] if a regex-based decoder fails during matching.
    pub fn decode(&self, ids: &[TokenId], skip_special_tokens: bool) -> Result<String> {
        self.decoder.decode(self.vocab(), ids, skip_special_tokens)
    }

    /// Decodes a single token ID into a UTF-8 string.
    ///
    /// Behaves identically to [`Self::decode(&[id], skip_special_tokens)`](Self::decode).
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownTokenId`] if `id` is outside the vocabulary, or
    /// [`Error::InvalidFormat`] if a regex-based decoder fails during matching.
    pub fn decode_single(&self, id: TokenId, skip_special_tokens: bool) -> Result<String> {
        self.decode(&[id], skip_special_tokens)
    }

    /// Returns the raw decoded byte representation of a single vocabulary token ID.
    ///
    /// Special tokens (`Control`, `Unknown`, and tokens with `special = true`) return their literal
    /// UTF-8 piece bytes verbatim; all other tokens are converted through [`Decoder::token_bytes`],
    /// preserving raw byte sequences (including incomplete UTF-8 lead bytes and leading word-space
    /// prefixes such as `"▁"` -> `" "`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownTokenId`] if `id` is outside the vocabulary, or
    /// [`Error::InvalidFormat`] if a regex-based decoder fails during matching.
    pub fn token_bytes(&self, id: TokenId) -> Result<Vec<u8>> {
        let Some(piece) = self.vocab().piece(id) else {
            return Err(Error::UnknownTokenId(id.as_u32()));
        };
        if self.vocab().is_special(id) {
            return Ok(piece.as_bytes().to_vec());
        }
        self.decoder.token_bytes(piece)
    }

    /// Returns the raw decoded byte representation for every token ID in `0..self.vocab_size()`.
    ///
    /// Useful for constructing byte-trie constrained-decoding environments (such as `toktrie` /
    /// `llguidance`) without serializing or round-tripping through JSON.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if a regex-based decoder fails during matching.
    pub fn vocab_token_bytes(&self) -> Result<Vec<Vec<u8>>> {
        let mut out = Vec::with_capacity(self.vocab_size());
        for (id, _) in self.iter_vocab() {
            out.push(self.token_bytes(id)?);
        }
        Ok(out)
    }

    /// Iterates over every `(TokenId, &str)` entry in the vocabulary in ascending ID order.
    pub fn iter_vocab(&self) -> impl ExactSizeIterator<Item = (TokenId, &str)> + '_ {
        self.vocab().iter()
    }

    /// Creates a linear-time, O(1)-memory [`StreamDecoder`] bound to this tokenizer's vocabulary
    /// and decoder pipeline.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if this tokenizer's decoder pipeline cannot be streamed.
    pub fn stream_decoder(&self, config: StreamConfig) -> Result<StreamDecoder<'_>> {
        StreamDecoder::new(self.vocab(), &self.decoder, config)
    }

    /// Returns a reference to the tokenizer's [`Vocab`].
    #[must_use]
    pub fn vocab(&self) -> &Vocab {
        self.model.vocab()
    }

    /// Returns a reference to the underlying [`Model`].
    #[must_use]
    pub const fn model(&self) -> &Model {
        &self.model
    }

    /// Returns a reference to the [`Normalizer`].
    #[must_use]
    pub const fn normalizer(&self) -> &Normalizer {
        &self.normalizer
    }

    /// Returns a reference to the optional [`PreTokenizer`].
    #[must_use]
    pub const fn pre_tokenizer(&self) -> Option<&PreTokenizer> {
        self.pre_tokenizer.as_ref()
    }

    /// Returns a reference to the [`Decoder`].
    #[must_use]
    pub const fn decoder(&self) -> &Decoder {
        &self.decoder
    }

    /// Classifies this tokenizer's decoder pipeline for incremental streaming.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if the decoder pipeline is not streamable.
    pub fn decoder_route(&self) -> Result<DecoderRoute> {
        self.decoder.stream_route()
    }

    /// Returns the configured beginning-of-sequence (`BOS`) token ID, if any.
    #[must_use]
    pub const fn bos_id(&self) -> Option<TokenId> {
        self.bos_id
    }

    /// Returns the configured end-of-sequence (`EOS`) token ID, if any.
    #[must_use]
    pub const fn eos_id(&self) -> Option<TokenId> {
        self.eos_id
    }

    /// Returns the configured unknown (`UNK`) token ID, if any.
    #[must_use]
    pub const fn unk_id(&self) -> Option<TokenId> {
        self.unk_id
    }

    /// Returns the configured padding (`PAD`) token ID, if any.
    #[must_use]
    pub const fn pad_id(&self) -> Option<TokenId> {
        self.pad_id
    }

    /// Returns the configured end-of-turn (`EOT`) token ID, if any.
    #[must_use]
    pub const fn eot_id(&self) -> Option<TokenId> {
        self.eot_id
    }

    /// Returns all configured end-of-generation (`EOG`) token IDs in ascending order.
    #[must_use]
    pub fn eog_ids(&self) -> &[TokenId] {
        &self.eog_ids
    }

    /// Returns `true` if [`Self::encode`] prepends [`Self::bos_id`] when
    /// `add_special_tokens` is `true`.
    #[must_use]
    pub const fn add_bos(&self) -> bool {
        self.add_bos
    }

    /// Returns `true` if [`Self::encode`] appends [`Self::eos_id`] when
    /// `add_special_tokens` is `true`.
    #[must_use]
    pub const fn add_eos(&self) -> bool {
        self.add_eos
    }

    /// Returns `true` if `id` is an end-of-generation token (`eos_id`, `eot_id`, or listed in
    /// `eog_ids`).
    #[must_use]
    pub fn is_eog(&self, id: TokenId) -> bool {
        self.eos_id == Some(id)
            || self.eot_id == Some(id)
            || self.eog_ids.binary_search(&id).is_ok()
    }

    /// Looks up the [`TokenId`] for a piece string, or `None` if absent from the vocabulary.
    #[must_use]
    pub fn token_to_id(&self, token: &str) -> Option<TokenId> {
        self.vocab().id(token)
    }

    /// Looks up the piece string for `id`, or `None` if `id` is out of range.
    #[must_use]
    pub fn id_to_token(&self, id: TokenId) -> Option<&str> {
        self.vocab().piece(id)
    }

    /// Returns the number of tokens in the vocabulary.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab().len()
    }

    /// Registers or overrides a [`SpecialToken`] on an existing vocabulary entry and rebuilds the
    /// special-token matcher.
    ///
    /// Useful for runtime control-token overrides (such as Gemma-4 `<eos>`) or tool-call markers
    /// that must match atomically during [`Self::encode`] and obey `token.special` during
    /// [`Self::decode`] and [`Self::stream_decoder`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownTokenId`] if `token.id` is outside the vocabulary, or
    /// [`Error::InvalidFormat`] if `token.content` does not match the vocabulary piece at
    /// `token.id`.
    pub fn add_special_token(&mut self, token: SpecialToken) -> Result<&mut Self> {
        self.model.vocab_mut().register_special_token(token)?;
        self.specials = SpecialMatcher::from_vocab(self.model.vocab(), self.special_strip);
        Ok(self)
    }

    /// Builder-style variant of [`Self::add_special_token`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownTokenId`] if `token.id` is outside the vocabulary, or
    /// [`Error::InvalidFormat`] if `token.content` does not match the vocabulary piece at
    /// `token.id`.
    pub fn with_added_special_token(mut self, token: SpecialToken) -> Result<Self> {
        self.add_special_token(token)?;
        Ok(self)
    }

    fn encode_normalized_text(
        &self,
        text: &str,
        is_first: bool,
        out: &mut Vec<TokenId>,
    ) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        match &self.pre_tokenizer {
            Some(pre) => {
                let pieces = pre.pre_tokenize_with_first(text, is_first)?;
                for piece in &pieces {
                    self.model.encode_piece(piece, out)?;
                }
            }
            None => {
                self.model.encode_piece(text, out)?;
            }
        }
        Ok(())
    }
}

/// Builder for constructing a [`Tokenizer`] with explicit pipeline stages and special-token IDs.
#[derive(Debug, Clone)]
pub struct TokenizerBuilder {
    model: Model,
    normalizer: Normalizer,
    pre_tokenizer: Option<PreTokenizer>,
    decoder: Decoder,
    special_strip: SpecialStrip,
    bos_id: Option<TokenId>,
    eos_id: Option<TokenId>,
    unk_id: Option<TokenId>,
    pad_id: Option<TokenId>,
    eot_id: Option<TokenId>,
    eog_ids: Vec<TokenId>,
    add_bos: bool,
    add_eos: bool,
}

impl TokenizerBuilder {
    /// Creates a [`TokenizerBuilder`] around `model` with identity normalization, no
    /// pre-tokenizer, a no-op decoder, and no boundary tokens.
    #[must_use]
    pub fn new(model: Model) -> Self {
        Self {
            model,
            normalizer: Normalizer::Identity,
            pre_tokenizer: None,
            decoder: Decoder::Sequence(Vec::new()),
            special_strip: SpecialStrip::PerToken,
            bos_id: None,
            eos_id: None,
            unk_id: None,
            pad_id: None,
            eot_id: None,
            eog_ids: Vec::new(),
            add_bos: false,
            add_eos: false,
        }
    }

    /// Sets the [`Normalizer`] stage.
    #[must_use]
    pub fn normalizer(mut self, normalizer: Normalizer) -> Self {
        self.normalizer = normalizer;
        self
    }

    /// Sets the optional [`PreTokenizer`] stage.
    #[must_use]
    pub fn pre_tokenizer(mut self, pre_tokenizer: Option<PreTokenizer>) -> Self {
        self.pre_tokenizer = pre_tokenizer;
        self
    }

    /// Sets the [`Decoder`] stage.
    #[must_use]
    pub fn decoder(mut self, decoder: Decoder) -> Self {
        self.decoder = decoder;
        self
    }

    /// Sets the [`SpecialStrip`] policy applied around matched special tokens.
    #[must_use]
    pub const fn special_strip(mut self, special_strip: SpecialStrip) -> Self {
        self.special_strip = special_strip;
        self
    }

    /// Sets the beginning-of-sequence (`BOS`) token ID.
    #[must_use]
    pub const fn bos_id(mut self, bos_id: Option<TokenId>) -> Self {
        self.bos_id = bos_id;
        self
    }

    /// Sets the end-of-sequence (`EOS`) token ID.
    #[must_use]
    pub const fn eos_id(mut self, eos_id: Option<TokenId>) -> Self {
        self.eos_id = eos_id;
        self
    }

    /// Sets the unknown (`UNK`) token ID.
    #[must_use]
    pub const fn unk_id(mut self, unk_id: Option<TokenId>) -> Self {
        self.unk_id = unk_id;
        self
    }

    /// Sets the padding (`PAD`) token ID.
    #[must_use]
    pub const fn pad_id(mut self, pad_id: Option<TokenId>) -> Self {
        self.pad_id = pad_id;
        self
    }

    /// Sets the end-of-turn (`EOT`) token ID.
    #[must_use]
    pub const fn eot_id(mut self, eot_id: Option<TokenId>) -> Self {
        self.eot_id = eot_id;
        self
    }

    /// Sets additional end-of-generation (`EOG`) token IDs.
    #[must_use]
    pub fn eog_ids(mut self, eog_ids: impl IntoIterator<Item = TokenId>) -> Self {
        self.eog_ids = eog_ids.into_iter().collect();
        self
    }

    /// Configures whether [`Tokenizer::encode`] prepends `bos_id` when `add_special_tokens` is
    /// `true`.
    #[must_use]
    pub const fn add_bos(mut self, add_bos: bool) -> Self {
        self.add_bos = add_bos;
        self
    }

    /// Configures whether [`Tokenizer::encode`] appends `eos_id` when `add_special_tokens` is
    /// `true`.
    #[must_use]
    pub const fn add_eos(mut self, add_eos: bool) -> Self {
        self.add_eos = add_eos;
        self
    }

    /// Validates all configured special token IDs against the vocabulary and builds the
    /// [`Tokenizer`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownTokenId`] if any configured `bos_id`, `eos_id`, `unk_id`,
    /// `pad_id`, `eot_id`, or `eog_ids` entry is outside the vocabulary.
    pub fn build(self) -> Result<Tokenizer> {
        let vocab = self.model.vocab();
        for id in [
            self.bos_id,
            self.eos_id,
            self.unk_id,
            self.pad_id,
            self.eot_id,
        ]
        .into_iter()
        .flatten()
        {
            validate_vocab_id(vocab, id)?;
        }

        let mut eog_ids = self.eog_ids;
        if let Some(eos) = self.eos_id {
            eog_ids.push(eos);
        }
        if let Some(eot) = self.eot_id {
            eog_ids.push(eot);
        }
        for &id in &eog_ids {
            validate_vocab_id(vocab, id)?;
        }
        eog_ids.sort_unstable();
        eog_ids.dedup();

        let specials = SpecialMatcher::from_vocab(vocab, self.special_strip);
        Ok(Tokenizer {
            model: self.model,
            specials,
            special_strip: self.special_strip,
            normalizer: self.normalizer,
            pre_tokenizer: self.pre_tokenizer,
            decoder: self.decoder,
            bos_id: self.bos_id,
            eos_id: self.eos_id,
            unk_id: self.unk_id,
            pad_id: self.pad_id,
            eot_id: self.eot_id,
            eog_ids,
            add_bos: self.add_bos,
            add_eos: self.add_eos,
        })
    }
}

fn validate_vocab_id(vocab: &Vocab, id: TokenId) -> Result<()> {
    if vocab.piece(id).is_none() {
        return Err(Error::UnknownTokenId(id.as_u32()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BpeConfig;
    use crate::BpeModel;
    use crate::PrependScheme;
    use crate::TokenKind;
    use crate::UnigramConfig;
    use crate::UnigramModel;
    use crate::byte_to_char;

    fn build_gpt2_tokenizer() -> (Tokenizer, TokenId, TokenId, TokenId) {
        let mut vb = Vocab::builder();
        for b in 0u8..=255 {
            vb.add_token(byte_to_char(b).to_string(), TokenKind::Normal, None)
                .unwrap();
        }
        for piece in [
            "he", "ll", "llo", "hello", "Ġw", "or", "ld", "Ġwor", "Ġworld",
        ] {
            vb.add_token(piece, TokenKind::Normal, None).unwrap();
        }
        let bos = vb.add_token("<|bos|>", TokenKind::Control, None).unwrap();
        let eos = vb.add_token("<|eos|>", TokenKind::Control, None).unwrap();
        let think = vb
            .add_token("<think>", TokenKind::UserDefined, None)
            .unwrap();
        let vocab = vb.build().unwrap();

        let merges = [
            ("h", "e"),
            ("l", "l"),
            ("ll", "o"),
            ("he", "llo"),
            ("Ġ", "w"),
            ("o", "r"),
            ("l", "d"),
            ("Ġw", "or"),
            ("Ġwor", "ld"),
        ];

        let model = BpeModel::new(vocab, &merges, BpeConfig::default()).unwrap();
        let tok = Tokenizer::builder(model)
            .pre_tokenizer(Some(PreTokenizer::byte_level(false, true)))
            .decoder(Decoder::ByteLevel)
            .bos_id(Some(bos))
            .eos_id(Some(eos))
            .add_bos(true)
            .add_eos(true)
            .build()
            .unwrap();
        (tok, bos, eos, think)
    }

    #[test]
    fn gpt2_tokenizer_roundtrips_encode_decode_and_streaming() {
        let (tok, bos, eos, think) = build_gpt2_tokenizer();
        assert_eq!(tok.bos_id(), Some(bos));
        assert_eq!(tok.eos_id(), Some(eos));
        assert!(tok.is_eog(eos));
        assert!(!tok.is_eog(bos));
        assert_eq!(tok.decoder_route().unwrap(), DecoderRoute::ByteLevel);

        let ids = tok.encode("<think>hello world", true).unwrap();
        assert_eq!(tok.encode_with_specials("<think>hello world").unwrap(), ids);
        assert_eq!(ids.first(), Some(&bos));
        assert_eq!(ids.last(), Some(&eos));
        assert_eq!(ids[1], think);

        // User-defined <think> is preserved when skipping specials; BOS/EOS are skipped.
        assert_eq!(tok.decode(&ids, true).unwrap(), "<think>hello world");
        assert_eq!(
            tok.decode(&ids, false).unwrap(),
            "<|bos|><think>hello world<|eos|>"
        );
        assert_eq!(tok.decode_single(bos, true).unwrap(), "");
        assert_eq!(tok.decode_single(bos, false).unwrap(), "<|bos|>");
        assert_eq!(tok.decode_single(think, true).unwrap(), "<think>");

        let word_id = tok.token_to_id("Ġworld").unwrap();
        assert_eq!(tok.token_bytes(word_id).unwrap(), b" world");
        assert_eq!(tok.token_bytes(bos).unwrap(), b"<|bos|>");
        assert!(matches!(
            tok.token_bytes(TokenId::new(999_999)),
            Err(Error::UnknownTokenId(999_999))
        ));
        let all_bytes = tok.vocab_token_bytes().unwrap();
        assert_eq!(all_bytes.len(), tok.vocab_size());
        assert_eq!(all_bytes[word_id.try_as_usize().unwrap()], b" world");
        assert_eq!(tok.iter_vocab().len(), tok.vocab_size());

        // Streaming decoder matches batch decode.
        let mut stream = tok.stream_decoder(StreamConfig::new()).unwrap();
        let mut streamed = String::new();
        for &id in &ids {
            streamed.push_str(&stream.push(id).unwrap());
        }
        streamed.push_str(&stream.flush());
        assert_eq!(streamed, "<think>hello world");
    }

    #[test]
    fn encode_does_not_duplicate_existing_bos_or_eos() {
        let (tok, bos, eos, _) = build_gpt2_tokenizer();
        let ids = tok.encode("<|bos|>hello<|eos|>", true).unwrap();
        assert_eq!(ids.iter().filter(|&&id| id == bos).count(), 1);
        assert_eq!(ids.iter().filter(|&&id| id == eos).count(), 1);
        assert_eq!(ids.first(), Some(&bos));
        assert_eq!(ids.last(), Some(&eos));
    }

    #[test]
    fn encode_literal_bypasses_special_tokens_and_boundary_ids() {
        let (tok, bos, eos, think) = build_gpt2_tokenizer();
        let literal = tok.encode_literal("<|bos|><think>hello").unwrap();
        assert!(!literal.contains(&bos));
        assert!(!literal.contains(&eos));
        assert!(!literal.contains(&think));
        assert_eq!(tok.decode(&literal, true).unwrap(), "<|bos|><think>hello");
    }

    #[test]
    fn with_added_special_token_overrides_normal_token_for_encode_and_decode() {
        let (tok, _, _, _) = build_gpt2_tokenizer();
        let hello_id = tok.token_to_id("hello").unwrap();
        assert!(!tok.vocab().is_special(hello_id));

        let tok = tok
            .with_added_special_token(SpecialToken::new(hello_id, "hello", true))
            .unwrap();
        assert!(tok.vocab().is_special(hello_id));

        let ids = tok.encode("hello world", false).unwrap();
        assert_eq!(ids[0], hello_id);
        assert_eq!(tok.decode(&ids, true).unwrap(), " world");
        assert_eq!(tok.decode(&ids, false).unwrap(), "hello world");
    }

    #[test]
    fn unigram_tokenizer_roundtrips_with_metaspace_and_byte_fallback() {
        let mut vb = Vocab::builder();
        let unk = vb
            .add_token("<unk>", TokenKind::Unknown, Some(0.0))
            .unwrap();
        let eos = vb.add_token("</s>", TokenKind::Control, Some(0.0)).unwrap();
        for b in 0u8..=255 {
            vb.add_token(format!("<0x{b:02X}>"), TokenKind::Byte, Some(0.0))
                .unwrap();
        }
        vb.add_token("▁", TokenKind::Normal, Some(-4.0)).unwrap();
        vb.add_token("▁hi", TokenKind::Normal, Some(-1.0)).unwrap();
        vb.add_token("▁there", TokenKind::Normal, Some(-1.2))
            .unwrap();
        let vocab = vb.build().unwrap();

        let model = UnigramModel::new(
            vocab,
            UnigramConfig::new()
                .with_byte_fallback(true)
                .with_unk_token(Some(unk))
                .with_fuse_unk(true),
        )
        .unwrap();
        let tok = Tokenizer::builder(model)
            .normalizer(Normalizer::prepend("▁"))
            .pre_tokenizer(Some(PreTokenizer::default_metaspace(
                PrependScheme::Never,
                false,
            )))
            .decoder(Decoder::sequence(vec![
                Decoder::replace_literal("▁", " "),
                Decoder::ByteFallback,
                Decoder::Fuse,
                Decoder::strip(' ', 1, 0),
            ]))
            .eos_id(Some(eos))
            .unk_id(Some(unk))
            .add_eos(true)
            .build()
            .unwrap();

        assert_eq!(tok.decoder_route().unwrap(), DecoderRoute::ByteFallback);
        let ids = tok.encode("hi there!", true).unwrap();
        assert_eq!(ids.last(), Some(&eos));
        assert_eq!(tok.decode(&ids, true).unwrap(), "hi there!");
    }

    #[test]
    fn builder_rejects_out_of_range_special_ids() {
        let mut vb = Vocab::builder();
        vb.add_token("a", TokenKind::Normal, None).unwrap();
        let vocab = vb.build().unwrap();
        let model = BpeModel::without_merges(vocab, BpeConfig::default()).unwrap();

        let err = Tokenizer::builder(model)
            .bos_id(Some(TokenId::new(99)))
            .build()
            .unwrap_err();
        assert!(matches!(err, Error::UnknownTokenId(99)));
    }
}
