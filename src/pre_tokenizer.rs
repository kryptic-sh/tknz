//! Pre-tokenizers splitting normalized text into atomic pieces before subword encoding.

use std::sync::LazyLock;

use fancy_regex::Regex;

use crate::Error;
use crate::Result;
use crate::byte_level;
use crate::pre_patterns::GGUF_PRE_SPECS;
use crate::pre_patterns::GPT2_PRE_RE;
use crate::pre_patterns::GgufPreSplit;
use crate::unicode::is_bert_punctuation;

/// Default SentencePiece metaspace replacement character (`▁`, U+2581).
pub const DEFAULT_METASPACE_REPLACEMENT: char = '▁';

/// Lazily compiled standard GPT-2 byte-level regex.
static GPT2_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(GPT2_PRE_RE).expect("built-in GPT-2 regex is valid"));

/// Controls how delimiter matches are handled by [`PreTokenizer::Split`].
///
/// Semantics match HuggingFace `tokenizers`' `SplitDelimiterBehavior`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SplitBehavior {
    /// Emit each matched delimiter as its own separate piece.
    Isolated,
    /// Drop matched delimiters and keep only unmatched spans.
    Removed,
    /// Attach each non-consecutive matched delimiter to the end of the preceding piece.
    MergedWithPrevious,
    /// Attach each non-consecutive matched delimiter to the start of the following piece.
    MergedWithNext,
    /// Merge adjacent matched delimiters into a single piece, separate from unmatched spans.
    Contiguous,
}

/// Controls when [`PreTokenizer::Metaspace`] prepends its replacement character (`▁`).
///
/// Semantics match HuggingFace `tokenizers` and `llama.cpp`
/// (`tokenizer.ggml.metaspace.prepend_scheme`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PrependScheme {
    /// Prepend the replacement character to every piece that does not already start with it.
    #[default]
    Always,
    /// Prepend the replacement character only to the first piece if it does not already start with
    /// it.
    First,
    /// Never prepend the replacement character.
    Never,
}

/// Pre-tokenizer transforming text into a sequence of pieces ready for BPE or Unigram encoding.
#[derive(Debug, Clone)]
pub enum PreTokenizer {
    /// Splits text on matches of a compiled regular expression.
    Split {
        /// Compiled regular expression pattern.
        pattern: Regex,
        /// How matched spans are emitted or merged with neighbors.
        behavior: SplitBehavior,
        /// When `true`, swaps matched and unmatched spans before applying `behavior`.
        invert: bool,
    },
    /// GPT-2 byte-level pre-tokenizer mapping raw UTF-8 bytes into the 256-char alphabet.
    ByteLevel {
        /// Prepend a leading `' '` to non-empty pieces not already starting with `' '`.
        add_prefix_space: bool,
        /// Apply the standard GPT-2 splitting regex before byte-level encoding.
        use_regex: bool,
    },
    /// SentencePiece metaspace pre-tokenizer replacing `' '` with `replacement` (default `'▁'`).
    Metaspace {
        /// Replacement character substituted for ASCII spaces (typically `'▁'`).
        replacement: char,
        /// When to prepend `replacement` to pieces.
        prepend_scheme: PrependScheme,
        /// When `true`, split on `replacement` using [`SplitBehavior::MergedWithNext`].
        split: bool,
    },
    /// Splits numeric runs from non-numeric text.
    Digits {
        /// When `true`, each numeric character becomes its own piece; when `false`, contiguous
        /// numeric runs stay grouped together.
        individual_digits: bool,
    },
    /// BERT pre-tokenizer splitting on whitespace and isolating punctuation characters.
    Bert,
    /// Runs a sequence of pre-tokenizers in order, feeding each stage's pieces into the next.
    Sequence(Vec<Self>),
}

impl PreTokenizer {
    /// Creates a [`Self::Split`] pre-tokenizer by compiling `pattern` with `fancy-regex`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if `pattern` is not a valid regular expression.
    pub fn split(pattern: &str, behavior: SplitBehavior, invert: bool) -> Result<Self> {
        let compiled = Regex::new(pattern).map_err(|e| {
            Error::InvalidFormat(format!("invalid pre-tokenizer regex {pattern:?}: {e}"))
        })?;
        Ok(Self::Split {
            pattern: compiled,
            behavior,
            invert,
        })
    }

    /// Creates a [`Self::ByteLevel`] pre-tokenizer.
    #[must_use]
    pub const fn byte_level(add_prefix_space: bool, use_regex: bool) -> Self {
        Self::ByteLevel {
            add_prefix_space,
            use_regex,
        }
    }

    /// Creates a [`Self::Metaspace`] pre-tokenizer with the given replacement character,
    /// prepend scheme, and split flag.
    #[must_use]
    pub const fn metaspace(replacement: char, prepend_scheme: PrependScheme, split: bool) -> Self {
        Self::Metaspace {
            replacement,
            prepend_scheme,
            split,
        }
    }

    /// Creates a [`Self::Metaspace`] pre-tokenizer using [`DEFAULT_METASPACE_REPLACEMENT`] (`'▁'`).
    #[must_use]
    pub const fn default_metaspace(prepend_scheme: PrependScheme, split: bool) -> Self {
        Self::metaspace(DEFAULT_METASPACE_REPLACEMENT, prepend_scheme, split)
    }

    /// Creates a [`Self::Digits`] pre-tokenizer.
    #[must_use]
    pub const fn digits(individual_digits: bool) -> Self {
        Self::Digits { individual_digits }
    }

    /// Creates a [`Self::Bert`] pre-tokenizer.
    #[must_use]
    pub const fn bert() -> Self {
        Self::Bert
    }

    /// Creates a [`Self::Sequence`] pre-tokenizer.
    #[must_use]
    pub fn sequence(steps: Vec<Self>) -> Self {
        Self::Sequence(steps)
    }

    /// Builds the pre-tokenizer corresponding to a GGUF `tokenizer.ggml.pre` identifier.
    ///
    /// Covers GPT-2, Llama-3/GLM-4/DBRX, Llama-4/GPT-4o/MiniMax, Qwen2/Qwen3.5/Qwen4,
    /// DeepSeek-LLM/Coder/V3/JoyAI, Tekken/Pixtral, Kimi-K2, Command-R/Tiny-Aya, Falcon,
    /// StarCoder, Refact, BailingMoE, MiniCPM5, AFMoE, Mellum, Zonos3, and their GGUF aliases.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if `name` is not a recognized `tokenizer.ggml.pre` value.
    pub fn from_gguf_pre(name: &str) -> Result<Self> {
        let Some(&(_, spec)) = GGUF_PRE_SPECS.iter().find(|&&(key, _)| key == name) else {
            return Err(Error::Unsupported(format!(
                "unknown tokenizer.ggml.pre value {name:?}"
            )));
        };

        match spec {
            GgufPreSplit::Gpt2 => Ok(Self::byte_level(false, true)),
            GgufPreSplit::One(pattern) => Ok(Self::sequence(vec![
                Self::split(pattern, SplitBehavior::Isolated, false)?,
                Self::byte_level(false, false),
            ])),
            GgufPreSplit::Seq(patterns) => {
                let mut steps = Vec::with_capacity(patterns.len() + 1);
                for &pattern in patterns {
                    steps.push(Self::split(pattern, SplitBehavior::Isolated, false)?);
                }
                steps.push(Self::byte_level(false, false));
                Ok(Self::sequence(steps))
            }
        }
    }

    /// Returns all `tokenizer.ggml.pre` names supported by [`Self::from_gguf_pre`].
    pub fn known_gguf_pre_names() -> impl Iterator<Item = &'static str> {
        GGUF_PRE_SPECS.iter().map(|&(name, _)| name)
    }

    /// Pre-tokenizes a single input string into pieces.
    ///
    /// Returns an empty `Vec` for an empty input string.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if a regex match fails at runtime.
    pub fn pre_tokenize(&self, text: &str) -> Result<Vec<String>> {
        self.pre_tokenize_with_first(text, true)
    }

    pub(crate) fn pre_tokenize_with_first(
        &self,
        text: &str,
        is_first: bool,
    ) -> Result<Vec<String>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        self.pre_tokenize_pieces_with_first(vec![text.to_string()], is_first)
    }

    /// Pre-tokenizes an existing sequence of pieces, preserving multi-piece boundaries for
    /// position-sensitive rules such as [`PrependScheme::First`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if a regex match fails at runtime.
    pub fn pre_tokenize_pieces(&self, pieces: Vec<String>) -> Result<Vec<String>> {
        self.pre_tokenize_pieces_with_first(pieces, true)
    }

    fn pre_tokenize_pieces_with_first(
        &self,
        pieces: Vec<String>,
        starts_input: bool,
    ) -> Result<Vec<String>> {
        match self {
            Self::Split {
                pattern,
                behavior,
                invert,
            } => {
                let mut out = Vec::with_capacity(pieces.len());
                for piece in &pieces {
                    if piece.is_empty() {
                        continue;
                    }
                    split_regex_into(piece, pattern, *behavior, *invert, &mut out)?;
                }
                Ok(out)
            }
            Self::ByteLevel {
                add_prefix_space,
                use_regex,
            } => {
                let mut out = Vec::with_capacity(pieces.len());
                for piece in &pieces {
                    if piece.is_empty() {
                        continue;
                    }
                    let owned_prefixed;
                    let target = if *add_prefix_space && !piece.starts_with(' ') {
                        owned_prefixed = format!(" {piece}");
                        owned_prefixed.as_str()
                    } else {
                        piece.as_str()
                    };

                    if *use_regex {
                        let mut split_pieces = Vec::new();
                        split_regex_into(
                            target,
                            &GPT2_REGEX,
                            SplitBehavior::Isolated,
                            false,
                            &mut split_pieces,
                        )?;
                        for sub in split_pieces {
                            out.push(byte_level::encode_bytes(sub.as_bytes()));
                        }
                    } else {
                        out.push(byte_level::encode_bytes(target.as_bytes()));
                    }
                }
                Ok(out)
            }
            Self::Metaspace {
                replacement,
                prepend_scheme,
                split,
            } => {
                let mut repl_buf = [0u8; 4];
                let repl_str = replacement.encode_utf8(&mut repl_buf);
                let mut out = Vec::with_capacity(pieces.len());
                let mut is_first = starts_input;

                for piece in &pieces {
                    if piece.is_empty() {
                        continue;
                    }
                    let mut transformed = piece.replace(' ', repl_str);
                    let should_prepend = match prepend_scheme {
                        PrependScheme::Always => true,
                        PrependScheme::First => is_first,
                        PrependScheme::Never => false,
                    };
                    is_first = false;

                    if should_prepend && !transformed.starts_with(*replacement) {
                        let mut prefixed =
                            String::with_capacity(repl_str.len() + transformed.len());
                        prefixed.push(*replacement);
                        prefixed.push_str(&transformed);
                        transformed = prefixed;
                    }

                    if *split {
                        split_char_merged_with_next(&transformed, *replacement, &mut out);
                    } else {
                        out.push(transformed);
                    }
                }
                Ok(out)
            }
            Self::Digits { individual_digits } => {
                let mut out = Vec::with_capacity(pieces.len());
                for piece in &pieces {
                    if piece.is_empty() {
                        continue;
                    }
                    split_digits_into(piece, *individual_digits, &mut out);
                }
                Ok(out)
            }
            Self::Bert => {
                let mut out = Vec::with_capacity(pieces.len());
                for piece in &pieces {
                    if piece.is_empty() {
                        continue;
                    }
                    split_bert_into(piece, &mut out);
                }
                Ok(out)
            }
            Self::Sequence(steps) => {
                let mut current = pieces;
                for step in steps {
                    current = step.pre_tokenize_pieces_with_first(current, starts_input)?;
                }
                Ok(current)
            }
        }
    }
}

fn split_regex_into(
    text: &str,
    pattern: &Regex,
    behavior: SplitBehavior,
    invert: bool,
    out: &mut Vec<String>,
) -> Result<()> {
    let mut spans: Vec<(&str, bool)> = Vec::new();
    let mut cursor = 0usize;

    for matched in pattern.find_iter(text) {
        let matched = matched
            .map_err(|e| Error::InvalidFormat(format!("pre-tokenizer regex match failed: {e}")))?;
        let start = matched.start();
        let end = matched.end();
        if start > cursor {
            spans.push((&text[cursor..start], false));
        }
        if end > start {
            spans.push((&text[start..end], true));
        }
        cursor = end.max(cursor);
    }
    if cursor < text.len() {
        spans.push((&text[cursor..], false));
    }

    if invert {
        for (_, is_match) in &mut spans {
            *is_match = !*is_match;
        }
    }

    apply_split_behavior(spans, behavior, out);
    Ok(())
}

fn apply_split_behavior(spans: Vec<(&str, bool)>, behavior: SplitBehavior, out: &mut Vec<String>) {
    match behavior {
        SplitBehavior::Isolated => {
            for (slice, _) in spans {
                out.push(slice.to_string());
            }
        }
        SplitBehavior::Removed => {
            for (slice, is_match) in spans {
                if !is_match {
                    out.push(slice.to_string());
                }
            }
        }
        SplitBehavior::MergedWithPrevious => {
            let mut prev_was_match = false;
            for (slice, is_match) in spans {
                if is_match && !prev_was_match {
                    if let Some(last) = out.last_mut() {
                        last.push_str(slice);
                    } else {
                        out.push(slice.to_string());
                    }
                } else {
                    out.push(slice.to_string());
                }
                prev_was_match = is_match;
            }
        }
        SplitBehavior::MergedWithNext => {
            let mut rev: Vec<String> = Vec::with_capacity(spans.len());
            let mut prev_was_match = false;
            for (slice, is_match) in spans.into_iter().rev() {
                if is_match && !prev_was_match {
                    if let Some(next_piece) = rev.last_mut() {
                        let mut combined = String::with_capacity(slice.len() + next_piece.len());
                        combined.push_str(slice);
                        combined.push_str(next_piece);
                        *next_piece = combined;
                    } else {
                        rev.push(slice.to_string());
                    }
                } else {
                    rev.push(slice.to_string());
                }
                prev_was_match = is_match;
            }
            out.extend(rev.into_iter().rev());
        }
        SplitBehavior::Contiguous => {
            let mut prev_was_match = false;
            for (slice, is_match) in spans {
                if is_match && prev_was_match {
                    if let Some(last) = out.last_mut() {
                        last.push_str(slice);
                    } else {
                        out.push(slice.to_string());
                    }
                } else {
                    out.push(slice.to_string());
                }
                prev_was_match = is_match;
            }
        }
    }
}

fn split_char_merged_with_next(text: &str, delimiter: char, out: &mut Vec<String>) {
    let mut spans: Vec<(&str, bool)> = Vec::new();
    let mut cursor = 0usize;
    let delim_len = delimiter.len_utf8();

    for (idx, _) in text.match_indices(delimiter) {
        if idx > cursor {
            spans.push((&text[cursor..idx], false));
        }
        let end = idx + delim_len;
        spans.push((&text[idx..end], true));
        cursor = end;
    }
    if cursor < text.len() {
        spans.push((&text[cursor..], false));
    }

    apply_split_behavior(spans, SplitBehavior::MergedWithNext, out);
}

fn split_digits_into(text: &str, individual_digits: bool, out: &mut Vec<String>) {
    let mut cursor = 0usize;
    let mut in_digits: Option<bool> = None;

    for (idx, ch) in text.char_indices() {
        let is_digit = ch.is_numeric();
        match in_digits {
            None => {
                in_digits = Some(is_digit);
                cursor = idx;
            }
            Some(prev_digit) => {
                if is_digit != prev_digit || (is_digit && individual_digits) {
                    out.push(text[cursor..idx].to_string());
                    cursor = idx;
                    in_digits = Some(is_digit);
                }
            }
        }
    }

    if cursor < text.len() {
        out.push(text[cursor..].to_string());
    }
}

fn split_bert_into(text: &str, out: &mut Vec<String>) {
    for chunk in text.split_whitespace() {
        let mut start = 0usize;
        for (idx, ch) in chunk.char_indices() {
            if is_bert_punctuation(ch) {
                if idx > start {
                    out.push(chunk[start..idx].to_owned());
                }
                let end = idx + ch.len_utf8();
                out.push(chunk[idx..end].to_owned());
                start = end;
            }
        }
        if start < chunk.len() {
            out.push(chunk[start..].to_owned());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_behaviors_match_hf_tokenizers_on_canonical_delimiter_cases() {
        let input = "the-final--countdown";

        let isolated = PreTokenizer::split("-", SplitBehavior::Isolated, false)
            .unwrap()
            .pre_tokenize(input)
            .unwrap();
        assert_eq!(isolated, vec!["the", "-", "final", "-", "-", "countdown"]);

        let removed = PreTokenizer::split("-", SplitBehavior::Removed, false)
            .unwrap()
            .pre_tokenize(input)
            .unwrap();
        assert_eq!(removed, vec!["the", "final", "countdown"]);

        let merged_prev = PreTokenizer::split("-", SplitBehavior::MergedWithPrevious, false)
            .unwrap()
            .pre_tokenize(input)
            .unwrap();
        assert_eq!(merged_prev, vec!["the-", "final-", "-", "countdown"]);

        let merged_next = PreTokenizer::split("-", SplitBehavior::MergedWithNext, false)
            .unwrap()
            .pre_tokenize(input)
            .unwrap();
        assert_eq!(merged_next, vec!["the", "-final", "-", "-countdown"]);

        let contiguous = PreTokenizer::split("-", SplitBehavior::Contiguous, false)
            .unwrap()
            .pre_tokenize(input)
            .unwrap();
        assert_eq!(contiguous, vec!["the", "-", "final", "--", "countdown"]);
    }

    #[test]
    fn split_invert_swaps_matched_and_unmatched_spans() {
        let input = "the-final--countdown";

        let removed_inv = PreTokenizer::split("-", SplitBehavior::Removed, true)
            .unwrap()
            .pre_tokenize(input)
            .unwrap();
        assert_eq!(removed_inv, vec!["-", "-", "-"]);

        let isolated_inv = PreTokenizer::split("-", SplitBehavior::Isolated, true)
            .unwrap()
            .pre_tokenize(input)
            .unwrap();
        assert_eq!(
            isolated_inv,
            vec!["the", "-", "final", "-", "-", "countdown"]
        );

        let merged_prev_inv = PreTokenizer::split("-", SplitBehavior::MergedWithPrevious, true)
            .unwrap()
            .pre_tokenize(input)
            .unwrap();
        assert_eq!(merged_prev_inv, vec!["the", "-final", "-", "-countdown"]);

        let merged_next_inv = PreTokenizer::split("-", SplitBehavior::MergedWithNext, true)
            .unwrap()
            .pre_tokenize(input)
            .unwrap();
        assert_eq!(merged_next_inv, vec!["the-", "final-", "-", "countdown"]);

        let contiguous_inv = PreTokenizer::split("-", SplitBehavior::Contiguous, true)
            .unwrap()
            .pre_tokenize(input)
            .unwrap();
        assert_eq!(
            contiguous_inv,
            vec!["the", "-", "final", "-", "-", "countdown"]
        );
    }

    #[test]
    fn split_handles_unicode_zero_width_matches_and_invalid_regex() {
        // Zero-width lookahead before uppercase letters splits camelCase cleanly.
        let camel = PreTokenizer::split(r"(?=\p{Lu})", SplitBehavior::Isolated, false)
            .unwrap()
            .pre_tokenize("fooBarBaz")
            .unwrap();
        assert_eq!(camel, vec!["foo", "Bar", "Baz"]);

        // Unicode punctuation and multibyte characters stay on valid UTF-8 boundaries.
        let cjk = PreTokenizer::split("、", SplitBehavior::Isolated, false)
            .unwrap()
            .pre_tokenize("東京、大阪")
            .unwrap();
        assert_eq!(cjk, vec!["東京", "、", "大阪"]);

        let err = PreTokenizer::split("(unclosed", SplitBehavior::Isolated, false).unwrap_err();
        assert!(matches!(err, Error::InvalidFormat(_)));
    }

    #[test]
    fn metaspace_prepend_schemes_behave_accurately_on_single_and_multi_piece_inputs() {
        // Single-piece inputs.
        let always = PreTokenizer::default_metaspace(PrependScheme::Always, true);
        assert_eq!(
            always.pre_tokenize("Hello world").unwrap(),
            vec!["▁Hello", "▁world"]
        );
        // Leading space turns into ▁ and is not doubled.
        assert_eq!(
            always.pre_tokenize(" Hello world").unwrap(),
            vec!["▁Hello", "▁world"]
        );

        let first = PreTokenizer::default_metaspace(PrependScheme::First, true);
        assert_eq!(
            first.pre_tokenize("Hello world").unwrap(),
            vec!["▁Hello", "▁world"]
        );

        let never = PreTokenizer::default_metaspace(PrependScheme::Never, true);
        assert_eq!(
            never.pre_tokenize("Hello world").unwrap(),
            vec!["Hello", "▁world"]
        );

        // Multi-piece inputs distinguish Always vs First vs Never.
        let multi = vec!["foo".to_string(), "bar".to_string(), "baz".to_string()];
        assert_eq!(
            always.pre_tokenize_pieces(multi.clone()).unwrap(),
            vec!["▁foo", "▁bar", "▁baz"]
        );
        assert_eq!(
            first.pre_tokenize_pieces(multi.clone()).unwrap(),
            vec!["▁foo", "bar", "baz"]
        );
        assert_eq!(
            never.pre_tokenize_pieces(multi).unwrap(),
            vec!["foo", "bar", "baz"]
        );

        // split = false preserves consecutive spaces as a single piece.
        let no_split = PreTokenizer::default_metaspace(PrependScheme::First, false);
        assert_eq!(
            no_split.pre_tokenize("Hello  world").unwrap(),
            vec!["▁Hello▁▁world"]
        );
    }

    #[test]
    fn byte_level_pre_tokenizer_encodes_with_and_without_prefix_space_and_regex() {
        let plain = PreTokenizer::byte_level(false, true);
        assert_eq!(
            plain.pre_tokenize("Hello world!").unwrap(),
            vec!["Hello", "Ġworld", "!"]
        );

        let prefixed = PreTokenizer::byte_level(true, true);
        assert_eq!(
            prefixed.pre_tokenize("Hello world!").unwrap(),
            vec!["ĠHello", "Ġworld", "!"]
        );
        // Existing leading space is not doubled.
        assert_eq!(prefixed.pre_tokenize(" Hello").unwrap(), vec!["ĠHello"]);

        let no_regex = PreTokenizer::byte_level(false, false);
        assert_eq!(
            no_regex.pre_tokenize("Hello world").unwrap(),
            vec!["HelloĠworld"]
        );
    }

    #[test]
    fn digits_pre_tokenizer_splits_individual_or_grouped_numeric_runs() {
        let individual = PreTokenizer::digits(true);
        assert_eq!(
            individual.pre_tokenize("abc123def45").unwrap(),
            vec!["abc", "1", "2", "3", "def", "4", "5"]
        );

        let grouped = PreTokenizer::digits(false);
        assert_eq!(
            grouped.pre_tokenize("abc123def45").unwrap(),
            vec!["abc", "123", "def", "45"]
        );
    }

    #[test]
    fn sequence_pre_tokenizer_chains_stages_in_order() {
        let seq = PreTokenizer::sequence(vec![
            PreTokenizer::digits(true),
            PreTokenizer::default_metaspace(PrependScheme::First, true),
        ]);
        assert_eq!(
            seq.pre_tokenize("item 42 ok").unwrap(),
            vec!["▁item", "▁", "4", "2", "▁ok"]
        );
    }

    #[test]
    fn every_builtin_gguf_pre_compiles_and_preserves_all_utf8_bytes() {
        let sample = "Hello, world! It's 2026: 1234567 — 東京/서울 🚀\n\t  end";
        let mut count = 0usize;

        for name in PreTokenizer::known_gguf_pre_names() {
            let pre = PreTokenizer::from_gguf_pre(name)
                .unwrap_or_else(|e| panic!("built-in gguf pre {name:?} failed to build: {e}"));
            let pieces = pre
                .pre_tokenize(sample)
                .unwrap_or_else(|e| panic!("built-in gguf pre {name:?} failed to split: {e}"));
            assert!(
                !pieces.is_empty(),
                "built-in gguf pre {name:?} returned no pieces"
            );

            // Reassembling the byte-level encoded pieces must recover the exact original UTF-8.
            let mut recovered = Vec::new();
            for piece in &pieces {
                let bytes = byte_level::decode_bytes(piece).unwrap_or_else(|e| {
                    panic!("built-in gguf pre {name:?} emitted non-byte-level piece {piece:?}: {e}")
                });
                recovered.extend_from_slice(&bytes);
            }
            assert_eq!(
                recovered,
                sample.as_bytes(),
                "built-in gguf pre {name:?} lost or altered input bytes"
            );
            count += 1;
        }

        assert!(
            count >= 50,
            "expected full GGUF pre-tokenizer table, got {count}"
        );
    }

    #[test]
    fn builtin_gguf_pre_families_split_distinctive_boundaries_accurately() {
        let decode_pieces = |name: &str, text: &str| -> Vec<String> {
            PreTokenizer::from_gguf_pre(name)
                .unwrap()
                .pre_tokenize(text)
                .unwrap()
                .into_iter()
                .map(|p| String::from_utf8(byte_level::decode_bytes(&p).unwrap()).unwrap())
                .collect()
        };

        // Qwen2 splits digits individually; Llama-3 groups up to 3 digits.
        assert_eq!(
            decode_pieces("qwen2", "12345"),
            vec!["1", "2", "3", "4", "5"]
        );
        assert_eq!(decode_pieces("llama3", "12345"), vec!["123", "45"]);

        // Llama-4 / GPT-4o splits CamelCase words by case, unlike Llama-3.
        assert_eq!(decode_pieces("llama4", "CamelCase"), vec!["Camel", "Case"]);
        assert_eq!(decode_pieces("llama3", "CamelCase"), vec!["CamelCase"]);

        // Tekken-num3 groups digits from the right in threes; Tekken splits individually.
        assert_eq!(
            decode_pieces("tekken", "1234567"),
            vec!["1", "2", "3", "4", "5", "6", "7"]
        );
        assert_eq!(
            decode_pieces("tekken-num3", "1234567"),
            vec!["1", "234", "567"]
        );

        // Kimi-K2 isolates Han ideograph runs from Latin words.
        assert_eq!(
            decode_pieces("kimi-k2", "hello世界world"),
            vec!["hello", "世界", "world"]
        );

        // DeepSeek-V3 / JoyAI splits digits in 3s and isolates CJK runs.
        assert_eq!(
            decode_pieces("deepseek-v3", "abc1234中文"),
            vec!["abc", "123", "4", "中文"]
        );

        // Command-R, StarCoder, Refact, SmolLM, CodeShell, EXAONE, and Minerva split individual
        // digits before GPT-2.
        for pre in [
            "command-r",
            "starcoder",
            "refact",
            "smollm",
            "codeshell",
            "exaone",
            "minerva-7b",
        ] {
            assert_eq!(decode_pieces(pre, "v123"), vec!["v", "1", "2", "3"]);
        }

        // Falcon isolates punctuation runs and splits 3-digit groups.
        assert_eq!(
            decode_pieces("falcon", "a+b 1234"),
            vec!["a", "+", "b", " ", "123", "4"]
        );

        // Chameleon isolates image tokens, two/four-space runs, individual digits, and punctuation.
        assert_eq!(
            decode_pieces("chameleon", "IMGIMGAZ  42!"),
            vec!["IMGIMGAZ", "  ", "4", "2", "!"]
        );

        // SuperBPE splits digits in right-aligned groups of three without splitting on spaces.
        assert_eq!(
            decode_pieces("superbpe", "hello world 1234567"),
            vec!["hello world ", "1", "234", "567"]
        );

        // Seed-Coder splits digits individually and separates newlines from punctuation runs.
        assert_eq!(
            decode_pieces("seed-coder", "a12!\nb"),
            vec!["a", "1", "2", "!", "\n", "b"]
        );

        // UfakZeka keeps Turkish apostrophe suffixes attached instead of splitting English 's.
        assert_eq!(decode_pieces("ufakzeka", "Ali'sin"), vec!["Ali", "'sin"]);
        assert_eq!(decode_pieces("qwen2", "Ali'sin"), vec!["Ali", "'s", "in"]);

        // Poro / BLOOM / GPT3-Finnish and Viking split around sentence punctuation; Viking splits
        // digits individually.
        assert_eq!(
            decode_pieces("poro-chat", "hello, 12!"),
            vec!["hello", ",", " 12", "!"]
        );
        assert_eq!(
            decode_pieces("viking", "hello, 12!"),
            vec!["hello", ",", " ", "1", "2", "!"]
        );

        // Flint, Spark 2.5, Youtu, Laguna, EXAONE-MoE, K2-Horizon, JAIS-2, Raon, and Grok-2.
        assert_eq!(
            decode_pieces("flint", "CamelCase1234中文"),
            vec!["Camel", "Case", "123", "4", "中文"]
        );
        assert_eq!(
            decode_pieces("spark2_5", "abc1234中文"),
            vec!["abc", "1", "2", "3", "4", "中文"]
        );
        assert_eq!(
            decode_pieces("youtu", "CamelCase한국어12"),
            vec!["Camel", "Case", "한국어", "1", "2"]
        );
        assert_eq!(decode_pieces("laguna", "a\nb"), vec!["a", "\n", "b"]);
        assert_eq!(
            decode_pieces("exaone-moe", "a\u{0301} b"),
            vec!["a\u{0301} b"]
        );
        assert_eq!(
            decode_pieces("k2-horizon", "a\u{200D}b1234"),
            vec!["a\u{200D}b", "123", "4"]
        );
        assert_eq!(decode_pieces("jais-2", "12345"), vec!["123", "45"]);
        assert_eq!(
            decode_pieces("raon", "12345東京"),
            vec!["12", "345", "東京"]
        );
        assert_eq!(
            decode_pieces("grok-2", "It's 12"),
            vec!["It", "'s", " ", "1", "2"]
        );
        assert_eq!(
            decode_pieces("nemotron-3.5-embed", "12345"),
            vec!["1", "2", "3", "4", "5"]
        );
        assert_eq!(
            decode_pieces("granite-embed-multi-97m", "CamelCase"),
            vec!["Camel", "Case"]
        );

        assert!(crate::pre_patterns::gguf_pre_ignore_merges("youtu"));
        assert!(crate::pre_patterns::gguf_pre_ignore_merges(
            "nemotron-3.5-embed"
        ));
        assert!(crate::pre_patterns::gguf_pre_ignore_merges(
            "granite-embed-multi-97m"
        ));
        assert!(!crate::pre_patterns::gguf_pre_ignore_merges("smollm"));
        assert!(!crate::pre_patterns::gguf_pre_ignore_merges("seed-coder"));

        // Tiny-Aya groups digits from the right in threes.
        assert_eq!(decode_pieces("tiny_aya", "12345"), vec!["12", "345"]);

        // Zonos3 does not split on ordinary spaces between words.
        assert_eq!(decode_pieces("zonos3", "hello world"), vec!["hello world"]);

        // Unknown pre-tokenizer returns Unsupported.
        let err = PreTokenizer::from_gguf_pre("nonexistent-pre-type").unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)));
    }

    #[test]
    fn bert_pre_tokenizer_splits_whitespace_and_isolates_punctuation() {
        let pre = PreTokenizer::bert();
        assert_eq!(pre.pre_tokenize("   \t\n  ").unwrap(), Vec::<String>::new());
        assert_eq!(
            pre.pre_tokenize("Hello, y'all! 3..3 — ok?").unwrap(),
            vec![
                "Hello", ",", "y", "'", "all", "!", "3", ".", ".", "3", "—", "ok", "?"
            ]
        );
    }
}
