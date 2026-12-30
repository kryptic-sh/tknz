//! Composable token-piece decoders and streamability classification.

use std::borrow::Cow;

use crate::DEFAULT_METASPACE_REPLACEMENT;
use crate::Error;
use crate::PrependScheme;
use crate::ReplacePattern;
use crate::Result;
use crate::TokenId;
use crate::Vocab;
use crate::byte_level;

/// Streaming strategy selected for a [`Decoder`] pipeline by [`Decoder::stream_route`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecoderRoute {
    /// Every token passes through the decoder with single-token left context.
    Text,
    /// Tokens represent GPT-2 byte-level alphabet sequences decoded incrementally into UTF-8.
    ByteLevel,
    /// `<0xXX>` tokens represent raw bytes decoded incrementally into UTF-8, while all other
    /// tokens pass through the decoder with single-token left context.
    ByteFallback,
}

/// Composable decoder transforming token pieces back into UTF-8 text.
#[derive(Debug, Clone)]
pub enum Decoder {
    /// Reverses the GPT-2 256-byte bijection into raw bytes and decodes UTF-8 with per-sequence
    /// U+FFFD replacement on ill-formed subsequences.
    ByteLevel,
    /// Converts contiguous `<0xXX>` tokens into raw bytes and decodes UTF-8 with per-byte U+FFFD
    /// replacement on ill-formed subsequences.
    ByteFallback,
    /// Replaces occurrences of `pattern` with literal `content` in each piece.
    Replace {
        /// Literal substring or compiled regex pattern to match.
        pattern: ReplacePattern,
        /// Literal replacement text inserted for each match.
        content: String,
    },
    /// Concatenates all pieces into a single piece before subsequent decoder stages.
    Fuse,
    /// Strips up to `left` leading and `right` trailing occurrences of `content` from each piece.
    Strip {
        /// Character to strip from piece boundaries.
        content: char,
        /// Maximum number of leading occurrences of `content` to remove.
        left: usize,
        /// Maximum number of trailing occurrences of `content` to remove.
        right: usize,
    },
    /// Replaces `replacement` (typically `'▁'`) with `' '` and optionally strips a leading
    /// `replacement` from the first piece according to `prepend_scheme`.
    Metaspace {
        /// Metaspace marker character representing ASCII spaces.
        replacement: char,
        /// Leading-metaspace stripping policy matching the corresponding pre-tokenizer.
        prepend_scheme: PrependScheme,
    },
    /// WordPiece decoder stripping `prefix` (typically `"##"`) from continuing subwords and
    /// inserting spaces between new words, with optional BERT punctuation/contraction cleanup.
    WordPiece {
        /// Continuing subword prefix stripped from non-initial pieces.
        prefix: String,
        /// Clean up spaces before punctuation and English contractions (`" ."`, `" 's"`, etc.).
        cleanup: bool,
    },
    /// Applies a sequence of decoders in order.
    Sequence(Vec<Self>),
}

impl Decoder {
    /// Creates a [`Self::Replace`] decoder matching an exact literal substring.
    #[must_use]
    pub fn replace_literal(pattern: impl Into<String>, content: impl Into<String>) -> Self {
        Self::Replace {
            pattern: ReplacePattern::Literal(pattern.into()),
            content: content.into(),
        }
    }

    /// Creates a [`Self::Replace`] decoder matching a compiled regular expression.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if `pattern` is not a valid regular expression.
    pub fn replace_regex(pattern: &str, content: impl Into<String>) -> Result<Self> {
        Ok(Self::Replace {
            pattern: ReplacePattern::regex(pattern)?,
            content: content.into(),
        })
    }

    /// Creates a [`Self::Strip`] decoder.
    #[must_use]
    pub const fn strip(content: char, left: usize, right: usize) -> Self {
        Self::Strip {
            content,
            left,
            right,
        }
    }

    /// Creates a [`Self::Metaspace`] decoder with the given replacement character and prepend
    /// scheme.
    #[must_use]
    pub const fn metaspace(replacement: char, prepend_scheme: PrependScheme) -> Self {
        Self::Metaspace {
            replacement,
            prepend_scheme,
        }
    }

    /// Creates a [`Self::Metaspace`] decoder using [`DEFAULT_METASPACE_REPLACEMENT`] (`'▁'`).
    #[must_use]
    pub const fn default_metaspace(prepend_scheme: PrependScheme) -> Self {
        Self::metaspace(DEFAULT_METASPACE_REPLACEMENT, prepend_scheme)
    }

    /// Creates a [`Self::WordPiece`] decoder.
    #[must_use]
    pub fn word_piece(prefix: impl Into<String>, cleanup: bool) -> Self {
        Self::WordPiece {
            prefix: prefix.into(),
            cleanup,
        }
    }

    /// Creates a [`Self::Sequence`] decoder.
    #[must_use]
    pub fn sequence(steps: Vec<Self>) -> Self {
        Self::Sequence(steps)
    }

    /// Classifies this decoder pipeline for incremental streaming via [`crate::StreamDecoder`].
    ///
    /// Accepted shapes:
    /// - Pipelines without `ByteLevel`, `ByteFallback`, or `WordPiece { cleanup: true, .. }` ->
    ///   [`DecoderRoute::Text`].
    /// - `ByteLevel` followed only by zero or more `Fuse` stages -> [`DecoderRoute::ByteLevel`].
    /// - `ByteFallback` preceded only by `Replace("▁" -> " ")` stages and followed only by zero or
    ///   more `Fuse` stages, optionally ending with `Strip { content: ' ', left: 0..=1, right: 0 }`
    ///   after at least one `Fuse` -> [`DecoderRoute::ByteFallback`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if the pipeline contains `WordPiece { cleanup: true, .. }`
    /// (which requires multi-token lookahead across contractions/punctuation) or a `ByteLevel` /
    /// `ByteFallback` stage combined with steps that incremental byte streaming would bypass.
    pub fn stream_route(&self) -> Result<DecoderRoute> {
        let mut steps = Vec::new();
        flatten_steps(self, &mut steps);

        let Some(at) = steps
            .iter()
            .position(|step| matches!(step, Self::ByteLevel | Self::ByteFallback))
        else {
            if steps
                .iter()
                .any(|step| matches!(step, Self::WordPiece { cleanup: true, .. }))
            {
                return Err(Error::Unsupported(
                    "unstreamable decoder pipeline: WordPiece cleanup=true requires multi-token \
                     punctuation/contraction lookahead"
                        .to_owned(),
                ));
            }
            return Ok(DecoderRoute::Text);
        };

        let (before, after) = (&steps[..at], &steps[at + 1..]);
        let fuses = after
            .iter()
            .take_while(|step| matches!(step, Self::Fuse))
            .count();

        match steps[at] {
            Self::ByteLevel if before.is_empty() && fuses == after.len() => {
                Ok(DecoderRoute::ByteLevel)
            }
            Self::ByteFallback if before.iter().all(|step| replaces_word_boundary(step)) => {
                let tail_supported = match &after[fuses..] {
                    [] => true,
                    [
                        Self::Strip {
                            content: ' ',
                            left,
                            right: 0,
                        },
                    ] => fuses > 0 && *left <= 1,
                    _ => false,
                };
                if tail_supported {
                    Ok(DecoderRoute::ByteFallback)
                } else {
                    Err(unsupported_route_error())
                }
            }
            _ => Err(unsupported_route_error()),
        }
    }

    /// Runs this decoder stage (or sequence of stages) over a slice of token pieces.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if a regex-based [`Self::Replace`] fails during matching.
    pub fn decode_pieces(&self, pieces: Vec<String>) -> Result<Vec<String>> {
        match self {
            Self::ByteLevel => Ok(decode_byte_level(pieces)),
            Self::ByteFallback => Ok(decode_byte_fallback(pieces)),
            Self::Replace { pattern, content } => {
                let mut out = Vec::with_capacity(pieces.len());
                for piece in pieces {
                    let replaced = pattern.replace(&piece, content)?;
                    out.push(replaced.into_owned());
                }
                Ok(out)
            }
            Self::Fuse => {
                if pieces.is_empty() {
                    Ok(Vec::new())
                } else {
                    Ok(vec![pieces.concat()])
                }
            }
            Self::Strip {
                content,
                left,
                right,
            } => Ok(pieces
                .into_iter()
                .map(|piece| strip_piece(&piece, *content, *left, *right))
                .collect()),
            Self::Metaspace {
                replacement,
                prepend_scheme,
            } => Ok(decode_metaspace(pieces, *replacement, *prepend_scheme)),
            Self::WordPiece { prefix, cleanup } => Ok(decode_word_piece(pieces, prefix, *cleanup)),
            Self::Sequence(steps) => {
                let mut current = pieces;
                for step in steps {
                    current = step.decode_pieces(current)?;
                }
                Ok(current)
            }
        }
    }

    /// Decodes a sequence of token IDs into a UTF-8 string using `vocab`.
    ///
    /// Every token ID in `ids` is validated against `vocab` before filtering. When
    /// `skip_special_tokens` is `true`, tokens for which [`Vocab::should_skip_on_decode`] returns
    /// `true` (`Control`, `Unknown`, and tokens explicitly marked `special = true`) are omitted
    /// while `UserDefined` tokens are kept.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownTokenId`] if any ID in `ids` is outside `vocab`.
    /// Returns [`Error::InvalidFormat`] if a regex-based [`Self::Replace`] fails during matching.
    pub fn decode(
        &self,
        vocab: &Vocab,
        ids: &[TokenId],
        skip_special_tokens: bool,
    ) -> Result<String> {
        let mut pieces = Vec::with_capacity(ids.len());
        for &id in ids {
            let Some(piece) = vocab.piece(id) else {
                return Err(Error::UnknownTokenId(id.as_u32()));
            };
            if !vocab.should_skip_on_decode(id, skip_special_tokens) {
                pieces.push(piece.to_owned());
            }
        }
        if pieces.is_empty() {
            return Ok(String::new());
        }
        let decoded = self.decode_pieces(pieces)?;
        Ok(decoded.concat())
    }

    /// Converts a single non-special vocabulary `piece` into its raw decoded byte sequence.
    ///
    /// Unlike [`Self::decode`], this preserves incomplete UTF-8 byte sequences without substituting
    /// `U+FFFD`, and omits leading-space [`Self::Strip`] / [`Self::Metaspace`] boundary trimming
    /// so individual vocabulary pieces (for example `"▁hello"` -> `b" hello"`, lone byte-level
    /// `"\u{00C3}"` -> `[0xC3]`, or `"<0xE4>"` -> `[0xE4]`) keep their exact byte values for
    /// token-trie construction and logprob inspection.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if a regex-based [`Self::Replace`] fails during matching.
    pub fn token_bytes(&self, piece: &str) -> Result<Vec<u8>> {
        if piece.is_empty() {
            return Ok(Vec::new());
        }

        let mut steps = Vec::new();
        flatten_steps(self, &mut steps);

        let has_byte_level = steps.iter().any(|step| matches!(step, Self::ByteLevel));
        let has_byte_fallback = steps.iter().any(|step| matches!(step, Self::ByteFallback));

        if has_byte_fallback {
            if let Some(byte) = parse_hex_byte_token(piece) {
                return Ok(vec![byte]);
            }
        }

        if has_byte_level {
            let mut bytes = Vec::with_capacity(piece.len());
            let mut utf8_buf = [0u8; 4];
            for ch in piece.chars() {
                if let Some(byte) = byte_level::char_to_byte(ch) {
                    bytes.push(byte);
                } else {
                    bytes.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
                }
            }
            return Ok(bytes);
        }

        let mut current = Cow::Borrowed(piece);
        for step in steps {
            match step {
                Self::Replace { pattern, content } => {
                    let next = pattern.replace(&current, content)?;
                    if let Cow::Owned(owned) = next {
                        current = Cow::Owned(owned);
                    }
                }
                Self::Metaspace { replacement, .. } => {
                    if current.contains(*replacement) {
                        current = Cow::Owned(current.replace(*replacement, " "));
                    }
                }
                Self::WordPiece { prefix, .. } => {
                    if !prefix.is_empty() {
                        if let Some(stripped) = current.strip_prefix(prefix.as_str()) {
                            current = Cow::Owned(stripped.to_owned());
                        }
                    }
                }
                Self::ByteLevel
                | Self::ByteFallback
                | Self::Fuse
                | Self::Strip { .. }
                | Self::Sequence(_) => {}
            }
        }
        Ok(current.into_owned().into_bytes())
    }
}

/// Parses a SentencePiece / GGUF `<0xXX>` byte-fallback token into its raw byte value.
pub fn parse_hex_byte_token(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 || !hex.as_bytes().iter().all(u8::is_ascii_hexdigit) {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// Decodes raw UTF-8 `bytes` into `out`, replacing ill-formed subsequences with U+FFFD either
/// per-byte (`per_byte = true`, matching `ByteFallback`) or per maximal ill-formed subsequence
/// (`per_byte = false`, matching `ByteLevel` / `String::from_utf8_lossy`), then clears `bytes`.
fn flush_utf8_bytes(bytes: &mut Vec<u8>, per_byte: bool, out: &mut String) {
    if bytes.is_empty() {
        return;
    }
    for chunk in bytes.utf8_chunks() {
        out.push_str(chunk.valid());
        let bad = chunk.invalid();
        if !bad.is_empty() {
            let count = if per_byte { bad.len() } else { 1 };
            out.extend(std::iter::repeat_n(char::REPLACEMENT_CHARACTER, count));
        }
    }
    bytes.clear();
}

fn flatten_steps<'a>(decoder: &'a Decoder, steps: &mut Vec<&'a Decoder>) {
    match decoder {
        Decoder::Sequence(inner) => {
            for step in inner {
                flatten_steps(step, steps);
            }
        }
        step => steps.push(step),
    }
}

fn replaces_word_boundary(decoder: &Decoder) -> bool {
    matches!(
        decoder,
        Decoder::Replace {
            pattern: ReplacePattern::Literal(lit),
            content,
        } if lit == "▁" && content == " "
    )
}

fn unsupported_route_error() -> Error {
    Error::Unsupported(
        "unstreamable decoder pipeline: a ByteLevel decoder may only be followed by Fuse; \
         ByteFallback may only follow a Replace of \"▁\" by \" \", and may only be followed by \
         Fuse and then a Strip of at most one leading space"
            .to_owned(),
    )
}

fn decode_byte_level(pieces: Vec<String>) -> Vec<String> {
    if pieces.is_empty() {
        return Vec::new();
    }
    let mut out = String::new();
    let mut bytes = Vec::new();
    for piece in pieces {
        for ch in piece.chars() {
            if let Some(byte) = byte_level::char_to_byte(ch) {
                bytes.push(byte);
            } else {
                flush_utf8_bytes(&mut bytes, false, &mut out);
                out.push(ch);
            }
        }
    }
    flush_utf8_bytes(&mut bytes, false, &mut out);
    vec![out]
}

fn decode_byte_fallback(pieces: Vec<String>) -> Vec<String> {
    let mut out = Vec::with_capacity(pieces.len());
    let mut bytes = Vec::new();
    for piece in pieces {
        if let Some(byte) = parse_hex_byte_token(&piece) {
            bytes.push(byte);
        } else {
            if !bytes.is_empty() {
                let mut decoded = String::new();
                flush_utf8_bytes(&mut bytes, true, &mut decoded);
                out.push(decoded);
            }
            out.push(piece);
        }
    }
    if !bytes.is_empty() {
        let mut decoded = String::new();
        flush_utf8_bytes(&mut bytes, true, &mut decoded);
        out.push(decoded);
    }
    out
}

fn strip_piece(piece: &str, content: char, left: usize, right: usize) -> String {
    let mut slice = piece;
    for _ in 0..left {
        let Some(rest) = slice.strip_prefix(content) else {
            break;
        };
        slice = rest;
    }
    for _ in 0..right {
        let Some(rest) = slice.strip_suffix(content) else {
            break;
        };
        slice = rest;
    }
    slice.to_owned()
}

fn decode_metaspace(
    pieces: Vec<String>,
    replacement: char,
    prepend_scheme: PrependScheme,
) -> Vec<String> {
    let mut out = Vec::with_capacity(pieces.len());
    for (idx, piece) in pieces.into_iter().enumerate() {
        let mut chars = piece.chars();
        let mut decoded = String::with_capacity(piece.len());
        if let Some(first) = chars.next() {
            if first == replacement {
                if idx != 0 || prepend_scheme == PrependScheme::Never {
                    decoded.push(' ');
                }
            } else {
                decoded.push(first);
            }
        }
        for ch in chars {
            if ch == replacement {
                decoded.push(' ');
            } else {
                decoded.push(ch);
            }
        }
        out.push(decoded);
    }
    out
}

fn decode_word_piece(pieces: Vec<String>, prefix: &str, cleanup: bool) -> Vec<String> {
    if pieces.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(pieces.len());
    for (idx, piece) in pieces.into_iter().enumerate() {
        if idx == 0 {
            out.push(piece);
        } else if !prefix.is_empty() {
            if let Some(stripped) = piece.strip_prefix(prefix) {
                out.push(stripped.to_owned());
            } else {
                out.push(format!(" {piece}"));
            }
        } else {
            out.push(format!(" {piece}"));
        }
    }

    if cleanup {
        let joined = clean_up_word_piece_spaces(&out.concat());
        vec![joined]
    } else {
        out
    }
}

fn clean_up_word_piece_spaces(text: &str) -> String {
    text.replace(" .", ".")
        .replace(" ?", "?")
        .replace(" !", "!")
        .replace(" ,", ",")
        .replace(" ' ", "'")
        .replace(" n't", "n't")
        .replace(" 'm", "'m")
        .replace(" 's", "'s")
        .replace(" 've", "'ve")
        .replace(" 're", "'re")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SpecialToken;
    use crate::TokenKind;

    fn make_byte_level_vocab() -> Vocab {
        let mut builder = Vocab::builder();
        for b in 0u8..=u8::MAX {
            let piece = byte_level::byte_to_char(b).to_string();
            builder.add_token(piece, TokenKind::Normal, None).unwrap();
        }
        let bos = builder
            .add_token("<|bos|>", TokenKind::Control, None)
            .unwrap();
        builder
            .add_special_token(SpecialToken::new(bos, "<|bos|>", true))
            .unwrap();
        builder
            .add_token("<user_tag>", TokenKind::UserDefined, None)
            .unwrap();
        builder.build().unwrap()
    }

    fn make_spm_vocab() -> Vocab {
        let mut builder = Vocab::builder();
        builder
            .add_token("<unk>", TokenKind::Unknown, Some(0.0))
            .unwrap();
        builder
            .add_token("<s>", TokenKind::Control, Some(0.0))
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
        for b in 0u8..=u8::MAX {
            builder
                .add_token(format!("<0x{b:02X}>"), TokenKind::Byte, Some(0.0))
                .unwrap();
        }
        builder.build().unwrap()
    }

    #[test]
    fn byte_level_decoder_reassembles_split_utf8_and_replaces_invalid_per_sequence() {
        let vocab = make_byte_level_vocab();
        let decoder = Decoder::ByteLevel;

        // "🚀" is 4 UTF-8 bytes: F0 9F 9A 80.
        let ids: Vec<TokenId> = "Hello 🚀"
            .bytes()
            .map(|b| TokenId::new(u32::from(b)))
            .collect();
        assert_eq!(decoder.decode(&vocab, &ids, true).unwrap(), "Hello 🚀");

        // Incomplete 3-byte sequence [E4, B8] -> single U+FFFD (per-sequence).
        let invalid = [TokenId::new(0xE4), TokenId::new(0xB8)];
        assert_eq!(decoder.decode(&vocab, &invalid, true).unwrap(), "\u{FFFD}");

        // Two separate invalid bytes [FF, FE] -> two U+FFFD characters.
        let two_bad = [TokenId::new(0xFF), TokenId::new(0xFE)];
        assert_eq!(
            decoder.decode(&vocab, &two_bad, true).unwrap(),
            "\u{FFFD}\u{FFFD}"
        );
    }

    #[test]
    fn byte_fallback_decoder_reassembles_hex_bytes_and_replaces_invalid_per_byte() {
        let vocab = make_spm_vocab();
        let byte_id = |b: u8| TokenId::new(7 + u32::from(b));
        let decoder = Decoder::ByteFallback;

        let mut ids: Vec<TokenId> = "🚀".bytes().map(byte_id).collect();
        ids.push(vocab.id("!").unwrap());
        assert_eq!(decoder.decode(&vocab, &ids, true).unwrap(), "🚀!");

        // Incomplete 2-byte prefix of "世" [E4, B8] followed by "!" -> two U+FFFD then "!".
        let broken = [byte_id(0xE4), byte_id(0xB8), vocab.id("!").unwrap()];
        assert_eq!(
            decoder.decode(&vocab, &broken, true).unwrap(),
            "\u{FFFD}\u{FFFD}!"
        );
    }

    #[test]
    fn parse_hex_byte_token_accepts_two_hex_digits_and_rejects_malformed_strings() {
        assert_eq!(parse_hex_byte_token("<0x00>"), Some(0x00));
        assert_eq!(parse_hex_byte_token("<0xFF>"), Some(0xFF));
        assert_eq!(parse_hex_byte_token("<0xab>"), Some(0xAB));
        assert_eq!(parse_hex_byte_token("<0x+1>"), None);
        assert_eq!(parse_hex_byte_token("<0x1>"), None);
        assert_eq!(parse_hex_byte_token("<0x123>"), None);
        assert_eq!(parse_hex_byte_token("0xFF"), None);
    }

    #[test]
    fn replace_fuse_and_strip_compose_like_sentencepiece_sidecar() {
        let vocab = make_spm_vocab();
        let decoder = Decoder::sequence(vec![
            Decoder::replace_literal("▁", " "),
            Decoder::ByteFallback,
            Decoder::Fuse,
            Decoder::strip(' ', 1, 0),
        ]);
        let ids = [
            vocab.id("▁Hello").unwrap(),
            vocab.id("▁world").unwrap(),
            vocab.id("!").unwrap(),
        ];
        assert_eq!(decoder.decode(&vocab, &ids, true).unwrap(), "Hello world!");

        // Strip handles both left and right bounds without underflow.
        let strip_both = Decoder::strip(' ', 2, 2);
        assert_eq!(
            strip_both
                .decode_pieces(vec!["   hi ".to_owned(), " ".to_owned()])
                .unwrap(),
            vec![" hi".to_owned(), String::new()]
        );

        // Regex replace also works inside a decoder.
        let regex_dec = Decoder::replace_regex(r"\s+", " ").unwrap();
        assert_eq!(
            regex_dec
                .decode_pieces(vec!["a\t\n  b".to_owned()])
                .unwrap(),
            vec!["a b".to_owned()]
        );
    }

    #[test]
    fn metaspace_decoder_honors_prepend_schemes() {
        let pieces = vec!["▁Hello".to_owned(), "▁world".to_owned()];
        assert_eq!(
            Decoder::default_metaspace(PrependScheme::Always)
                .decode_pieces(pieces.clone())
                .unwrap()
                .concat(),
            "Hello world"
        );
        assert_eq!(
            Decoder::default_metaspace(PrependScheme::First)
                .decode_pieces(pieces.clone())
                .unwrap()
                .concat(),
            "Hello world"
        );
        assert_eq!(
            Decoder::default_metaspace(PrependScheme::Never)
                .decode_pieces(pieces)
                .unwrap()
                .concat(),
            " Hello world"
        );

        // Double leading metaspace strips only the first under Always/First.
        assert_eq!(
            Decoder::default_metaspace(PrependScheme::Always)
                .decode_pieces(vec!["▁▁Hello".to_owned()])
                .unwrap()
                .concat(),
            " Hello"
        );
    }

    #[test]
    fn decode_validates_token_ids_and_respects_skip_special_tokens() {
        let vocab = make_spm_vocab();
        let decoder = Decoder::sequence(vec![
            Decoder::replace_literal("▁", " "),
            Decoder::ByteFallback,
            Decoder::Fuse,
            Decoder::strip(' ', 1, 0),
        ]);

        let unk = vocab.id("<unk>").unwrap();
        let bos = vocab.id("<s>").unwrap();
        let user = vocab.id("<user>").unwrap();
        let hello = vocab.id("▁Hello").unwrap();

        // Control and Unknown are skipped when skip_special_tokens == true, while UserDefined is
        // preserved.
        assert_eq!(
            decoder
                .decode(&vocab, &[bos, hello, unk, user], true)
                .unwrap(),
            "Hello<user>"
        );
        assert_eq!(
            decoder
                .decode(&vocab, &[bos, hello, unk, user], false)
                .unwrap(),
            "<s> Hello<unk><user>"
        );

        // Unknown token ID is rejected regardless of skip_special_tokens.
        let oob = TokenId::new(999_999);
        let err = decoder.decode(&vocab, &[hello, oob], true).unwrap_err();
        assert!(matches!(err, Error::UnknownTokenId(999_999)));
    }

    #[test]
    fn stream_route_accepts_every_supported_pipeline_shape() {
        let word = || Decoder::replace_literal("▁", " ");
        let nested = Decoder::sequence(vec![Decoder::ByteFallback, Decoder::Fuse]);

        let cases = [
            (Decoder::sequence(vec![]), DecoderRoute::Text),
            (
                Decoder::sequence(vec![Decoder::Fuse, Decoder::replace_literal("a", "b")]),
                DecoderRoute::Text,
            ),
            (
                Decoder::default_metaspace(PrependScheme::Always),
                DecoderRoute::Text,
            ),
            (Decoder::ByteLevel, DecoderRoute::ByteLevel),
            (
                Decoder::sequence(vec![Decoder::ByteLevel, Decoder::Fuse]),
                DecoderRoute::ByteLevel,
            ),
            (Decoder::ByteFallback, DecoderRoute::ByteFallback),
            (
                Decoder::sequence(vec![word(), Decoder::ByteFallback]),
                DecoderRoute::ByteFallback,
            ),
            (
                Decoder::sequence(vec![word(), Decoder::ByteFallback, Decoder::Fuse]),
                DecoderRoute::ByteFallback,
            ),
            (
                Decoder::sequence(vec![
                    word(),
                    Decoder::ByteFallback,
                    Decoder::Fuse,
                    Decoder::strip(' ', 1, 0),
                ]),
                DecoderRoute::ByteFallback,
            ),
            (
                Decoder::sequence(vec![word(), nested]),
                DecoderRoute::ByteFallback,
            ),
        ];

        for (idx, (decoder, expected)) in cases.iter().enumerate() {
            assert_eq!(
                decoder.stream_route().unwrap(),
                *expected,
                "case {idx} failed"
            );
        }
    }

    #[test]
    fn stream_route_rejects_unstreamable_pipelines_with_unsupported_error() {
        let word = || Decoder::replace_literal("▁", " ");
        let nested_bad = Decoder::sequence(vec![Decoder::ByteLevel, word()]);

        let bad_cases = [
            Decoder::sequence(vec![Decoder::ByteLevel, Decoder::strip(' ', 1, 0)]),
            Decoder::sequence(vec![Decoder::ByteLevel, word()]),
            Decoder::sequence(vec![word(), Decoder::ByteLevel]),
            Decoder::sequence(vec![Decoder::Fuse, Decoder::ByteLevel]),
            Decoder::sequence(vec![Decoder::ByteLevel, Decoder::ByteFallback]),
            Decoder::sequence(vec![nested_bad, Decoder::Fuse]),
            Decoder::sequence(vec![Decoder::ByteFallback, word()]),
            Decoder::sequence(vec![word(), Decoder::ByteFallback, Decoder::Fuse, word()]),
            Decoder::sequence(vec![
                Decoder::replace_literal("0x", "1x"),
                Decoder::ByteFallback,
            ]),
            Decoder::sequence(vec![
                Decoder::replace_literal("▁", "_"),
                Decoder::ByteFallback,
            ]),
            Decoder::sequence(vec![Decoder::Fuse, Decoder::ByteFallback]),
            Decoder::sequence(vec![Decoder::ByteFallback, Decoder::strip(' ', 1, 0)]),
            Decoder::sequence(vec![
                Decoder::ByteFallback,
                Decoder::Fuse,
                Decoder::strip(' ', 2, 0),
            ]),
            Decoder::sequence(vec![
                Decoder::ByteFallback,
                Decoder::Fuse,
                Decoder::strip(' ', 1, 1),
            ]),
            Decoder::sequence(vec![
                Decoder::ByteFallback,
                Decoder::Fuse,
                Decoder::strip('a', 1, 0),
            ]),
            Decoder::sequence(vec![
                Decoder::ByteFallback,
                Decoder::Fuse,
                Decoder::strip(' ', 1, 0),
                Decoder::Fuse,
            ]),
            Decoder::sequence(vec![Decoder::ByteFallback, Decoder::ByteFallback]),
        ];

        for (idx, decoder) in bad_cases.iter().enumerate() {
            let err = decoder.stream_route().unwrap_err();
            assert!(
                matches!(err, Error::Unsupported(_)),
                "case {idx} should return Error::Unsupported, got {err:?}"
            );
        }
    }

    #[test]
    fn wordpiece_decoder_strips_prefix_inserts_spaces_and_applies_optional_cleanup() {
        let pieces = vec![
            "un".to_owned(),
            "##aff".to_owned(),
            "##able".to_owned(),
            "don".to_owned(),
            "'".to_owned(),
            "t".to_owned(),
            "!".to_owned(),
        ];

        let raw = Decoder::word_piece("##", false)
            .decode_pieces(pieces.clone())
            .unwrap()
            .concat();
        assert_eq!(raw, "unaffable don ' t !");
        assert_eq!(
            Decoder::word_piece("##", false).stream_route().unwrap(),
            DecoderRoute::Text
        );

        let cleaned = Decoder::word_piece("##", true)
            .decode_pieces(pieces)
            .unwrap()
            .concat();
        assert_eq!(cleaned, "unaffable don't!");
        assert!(matches!(
            Decoder::word_piece("##", true).stream_route(),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn token_bytes_decodes_byte_level_byte_fallback_and_metaspace_without_stripping() {
        let bl = Decoder::ByteLevel;
        assert_eq!(bl.token_bytes("Ġhello").unwrap(), b" hello");
        assert_eq!(bl.token_bytes("\u{00C3}").unwrap(), vec![0xC3]);
        assert_eq!(bl.token_bytes("🚀").unwrap(), "🚀".as_bytes());
        assert_eq!(bl.token_bytes("<0x41>").unwrap(), b"<0x41>");

        let bf = Decoder::sequence(vec![
            Decoder::replace_literal("▁", " "),
            Decoder::ByteFallback,
            Decoder::Fuse,
            Decoder::strip(' ', 1, 0),
        ]);
        assert_eq!(bf.token_bytes("<0x41>").unwrap(), vec![0x41]);
        assert_eq!(bf.token_bytes("▁hello").unwrap(), b" hello");
        assert_eq!(bf.token_bytes("\u{00F3}n").unwrap(), "\u{00F3}n".as_bytes());

        let ms = Decoder::default_metaspace(PrependScheme::Always);
        assert_eq!(ms.token_bytes("▁hello").unwrap(), b" hello");
        assert_eq!(ms.token_bytes("<0x41>").unwrap(), b"<0x41>");
        assert_eq!(Decoder::Fuse.token_bytes("").unwrap(), Vec::<u8>::new());

        let wp = Decoder::word_piece("##", true);
        assert_eq!(wp.token_bytes("##ing").unwrap(), b"ing");
        assert_eq!(wp.token_bytes("play").unwrap(), b"play");
        assert_eq!(
            Decoder::word_piece("", false).token_bytes("##ing").unwrap(),
            b"##ing"
        );
    }
}
