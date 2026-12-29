//! Composable text normalizers applied before pre-tokenization.

use std::borrow::Cow;

use fancy_regex::Regex;
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;
use unicode_normalization::is_nfc;
use unicode_normalization::is_nfkc;

use crate::Error;
use crate::Result;
use crate::unicode::is_bert_control;
use crate::unicode::is_chinese_char;

/// Pattern matched by [`Normalizer::Replace`].
#[derive(Debug, Clone)]
pub enum ReplacePattern {
    /// Exact literal substring match.
    Literal(String),
    /// Compiled regular expression pattern.
    Regex(Regex),
}

impl ReplacePattern {
    /// Creates a literal substring replacement pattern.
    #[must_use]
    pub fn literal(pattern: impl Into<String>) -> Self {
        Self::Literal(pattern.into())
    }

    /// Compiles a regular expression replacement pattern.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if `pattern` is not a valid regular expression.
    pub fn regex(pattern: &str) -> Result<Self> {
        let compiled = Regex::new(pattern).map_err(|e| {
            Error::InvalidFormat(format!("invalid normalizer regex {pattern:?}: {e}"))
        })?;
        Ok(Self::Regex(compiled))
    }

    pub(crate) fn replace<'a>(&self, text: &'a str, content: &str) -> Result<Cow<'a, str>> {
        match self {
            Self::Literal(lit) => {
                if lit.is_empty() || !text.contains(lit.as_str()) {
                    Ok(Cow::Borrowed(text))
                } else {
                    Ok(Cow::Owned(text.replace(lit.as_str(), content)))
                }
            }
            Self::Regex(regex) => replace_regex(regex, text, content),
        }
    }
}

/// Text normalizer applied to raw text segments prior to pre-tokenization.
#[derive(Debug, Clone, Default)]
pub enum Normalizer {
    /// Leaves input text unchanged.
    #[default]
    Identity,
    /// Replaces all occurrences of `pattern` with literal `content`.
    Replace {
        /// Substring or regex pattern to match.
        pattern: ReplacePattern,
        /// Literal replacement text inserted for each match.
        content: String,
    },
    /// Prepends `prefix` to any non-empty input string.
    ///
    /// Empty strings are left empty, matching HuggingFace `tokenizers` and SentencePiece.
    Prepend {
        /// Prefix inserted before non-empty inputs.
        prefix: String,
    },
    /// Strips leading and/or trailing Unicode whitespace (`char::is_whitespace`).
    Strip {
        /// Strip leading whitespace when `true`.
        left: bool,
        /// Strip trailing whitespace when `true`.
        right: bool,
    },
    /// Applies Unicode Normalization Form C (canonical composition).
    Nfc,
    /// Applies Unicode Normalization Form KC (compatibility composition).
    Nfkc,
    /// Applies BERT text normalization: optional control removal/whitespace folding, CJK spacing,
    /// NFD accent stripping, and lowercasing.
    Bert {
        /// Remove control characters (except `\t`, `\n`, `\r`) and map whitespace to `' '`.
        clean_text: bool,
        /// Surround CJK ideographs with ASCII spaces.
        handle_chinese_chars: bool,
        /// Strip accent/combining marks after NFD decomposition (`None` follows `lowercase`).
        strip_accents: Option<bool>,
        /// Convert characters to lowercase.
        lowercase: bool,
    },
    /// Applies a sequence of normalizers in order.
    Sequence(Vec<Self>),
}

impl Normalizer {
    /// Creates a [`Self::Replace`] normalizer matching an exact literal substring.
    #[must_use]
    pub fn replace_literal(pattern: impl Into<String>, content: impl Into<String>) -> Self {
        Self::Replace {
            pattern: ReplacePattern::Literal(pattern.into()),
            content: content.into(),
        }
    }

    /// Creates a [`Self::Replace`] normalizer matching a compiled regular expression.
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

    /// Creates a [`Self::Prepend`] normalizer.
    #[must_use]
    pub fn prepend(prefix: impl Into<String>) -> Self {
        Self::Prepend {
            prefix: prefix.into(),
        }
    }

    /// Creates a [`Self::Strip`] normalizer.
    #[must_use]
    pub const fn strip(left: bool, right: bool) -> Self {
        Self::Strip { left, right }
    }

    /// Creates a [`Self::Sequence`] normalizer.
    #[must_use]
    pub fn sequence(steps: Vec<Self>) -> Self {
        Self::Sequence(steps)
    }

    /// Creates a [`Self::Bert`] normalizer.
    #[must_use]
    pub const fn bert(
        clean_text: bool,
        handle_chinese_chars: bool,
        strip_accents: Option<bool>,
        lowercase: bool,
    ) -> Self {
        Self::Bert {
            clean_text,
            handle_chinese_chars,
            strip_accents,
            lowercase,
        }
    }

    /// Normalizes `text`, borrowing the input when no transformation modifies it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if a regex-based [`Self::Replace`] fails during matching
    /// (for example, exceeding the regex engine's backtracking limit).
    pub fn normalize<'a>(&self, text: &'a str) -> Result<Cow<'a, str>> {
        match self {
            Self::Identity => Ok(Cow::Borrowed(text)),
            Self::Replace { pattern, content } => pattern.replace(text, content),
            Self::Prepend { prefix } => {
                if text.is_empty() || prefix.is_empty() {
                    Ok(Cow::Borrowed(text))
                } else {
                    let mut out = String::with_capacity(prefix.len() + text.len());
                    out.push_str(prefix);
                    out.push_str(text);
                    Ok(Cow::Owned(out))
                }
            }
            Self::Strip { left, right } => {
                let stripped = match (*left, *right) {
                    (true, true) => text.trim(),
                    (true, false) => text.trim_start(),
                    (false, true) => text.trim_end(),
                    (false, false) => text,
                };
                Ok(Cow::Borrowed(stripped))
            }
            Self::Nfc => {
                if is_nfc(text) {
                    Ok(Cow::Borrowed(text))
                } else {
                    Ok(Cow::Owned(text.nfc().collect()))
                }
            }
            Self::Nfkc => {
                if is_nfkc(text) {
                    Ok(Cow::Borrowed(text))
                } else {
                    Ok(Cow::Owned(text.nfkc().collect()))
                }
            }
            Self::Bert {
                clean_text,
                handle_chinese_chars,
                strip_accents,
                lowercase,
            } => Ok(normalize_bert(
                text,
                *clean_text,
                *handle_chinese_chars,
                *strip_accents,
                *lowercase,
            )),
            Self::Sequence(steps) => {
                let mut current = Cow::Borrowed(text);
                for step in steps {
                    let next = step.normalize(&current)?;
                    match next {
                        Cow::Owned(owned) => current = Cow::Owned(owned),
                        Cow::Borrowed(borrowed) => {
                            if borrowed.len() != current.len() {
                                // A borrowing normalizer (such as Strip) shrank the slice.
                                current = Cow::Owned(borrowed.to_string());
                            }
                        }
                    }
                }
                Ok(current)
            }
        }
    }
}

fn replace_regex<'a>(regex: &Regex, text: &'a str, content: &str) -> Result<Cow<'a, str>> {
    let mut out: Option<String> = None;
    let mut cursor = 0usize;
    for matched in regex.find_iter(text) {
        let matched = matched
            .map_err(|e| Error::InvalidFormat(format!("normalizer regex match failed: {e}")))?;
        let start = matched.start();
        let end = matched.end();
        let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
        buf.push_str(&text[cursor..start]);
        buf.push_str(content);
        cursor = end;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&text[cursor..]);
            Ok(Cow::Owned(buf))
        }
        None => Ok(Cow::Borrowed(text)),
    }
}

fn normalize_bert(
    text: &str,
    clean_text: bool,
    handle_chinese_chars: bool,
    strip_accents: Option<bool>,
    lowercase: bool,
) -> Cow<'_, str> {
    let do_strip_accents = strip_accents.unwrap_or(lowercase);
    if !clean_text && !handle_chinese_chars && !do_strip_accents && !lowercase {
        return Cow::Borrowed(text);
    }

    let stage1: Cow<'_, str> = if clean_text || handle_chinese_chars {
        let mut buf = String::with_capacity(text.len());
        for ch in text.chars() {
            let emitted = if clean_text {
                if ch == '\0' || ch == '\u{FFFD}' || is_bert_control(ch) {
                    continue;
                }
                if ch.is_whitespace() { ' ' } else { ch }
            } else {
                ch
            };

            if handle_chinese_chars && is_chinese_char(emitted) {
                buf.push(' ');
                buf.push(emitted);
                buf.push(' ');
            } else {
                buf.push(emitted);
            }
        }
        if !do_strip_accents && !lowercase {
            return Cow::Owned(buf);
        }
        Cow::Owned(buf)
    } else {
        Cow::Borrowed(text)
    };

    let mut out = String::with_capacity(stage1.len());
    if do_strip_accents {
        for ch in stage1.nfd() {
            if is_combining_mark(ch) {
                continue;
            }
            if lowercase {
                for lower in ch.to_lowercase() {
                    out.push(lower);
                }
            } else {
                out.push(ch);
            }
        }
    } else {
        for ch in stage1.chars() {
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
        }
    }

    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_borrows_input_unchanged() {
        let norm = Normalizer::Identity;
        let out = norm.normalize("  Hello, 世界!  ").unwrap();
        assert!(matches!(out, Cow::Borrowed(_)));
        assert_eq!(out, "  Hello, 世界!  ");
    }

    #[test]
    fn replace_literal_replaces_all_occurrences_and_borrows_when_absent() {
        let norm = Normalizer::replace_literal(" ", "▁");
        assert_eq!(norm.normalize("a b  c").unwrap(), "a▁b▁▁c");

        let untouched = norm.normalize("abc").unwrap();
        assert!(matches!(untouched, Cow::Borrowed(_)));
        assert_eq!(untouched, "abc");

        // Empty literal pattern is a no-op rather than inserting between every char.
        let empty = Normalizer::replace_literal("", "x");
        assert_eq!(empty.normalize("abc").unwrap(), "abc");
    }

    #[test]
    fn replace_regex_collapses_matches_and_rejects_invalid_pattern() {
        let norm = Normalizer::replace_regex(r"\s+", " ").unwrap();
        assert_eq!(norm.normalize("foo\t\n  bar").unwrap(), "foo bar");

        let untouched = norm.normalize("foobar").unwrap();
        assert!(matches!(untouched, Cow::Borrowed(_)));
        assert_eq!(untouched, "foobar");

        let err = Normalizer::replace_regex("[unclosed", " ").unwrap_err();
        assert!(matches!(err, Error::InvalidFormat(_)));
    }

    #[test]
    fn prepend_adds_prefix_to_non_empty_and_keeps_empty_unchanged() {
        let norm = Normalizer::prepend("▁");
        assert_eq!(norm.normalize("Hello").unwrap(), "▁Hello");
        assert_eq!(norm.normalize("▁Hello").unwrap(), "▁▁Hello");
        assert_eq!(norm.normalize("").unwrap(), "");
    }

    #[test]
    fn strip_trims_requested_sides_for_unicode_whitespace() {
        let input = "\u{00A0}  hello \t\n";
        assert_eq!(
            Normalizer::strip(true, true).normalize(input).unwrap(),
            "hello"
        );
        assert_eq!(
            Normalizer::strip(true, false).normalize(input).unwrap(),
            "hello \t\n"
        );
        assert_eq!(
            Normalizer::strip(false, true).normalize(input).unwrap(),
            "\u{00A0}  hello"
        );
        assert_eq!(
            Normalizer::strip(false, false).normalize(input).unwrap(),
            input
        );
    }

    #[test]
    fn nfc_composes_decomposed_accent_and_preserves_compatibility_forms() {
        // "e\u{0301}" (NFD) -> "\u{00E9}" (NFC), while superscript "²" stays "²".
        let decomposed = "Cafe\u{0301} \u{00B2}";
        let out = Normalizer::Nfc.normalize(decomposed).unwrap();
        assert_eq!(out, "Caf\u{00E9} \u{00B2}");

        let already_nfc = Normalizer::Nfc.normalize("Caf\u{00E9}").unwrap();
        assert!(matches!(already_nfc, Cow::Borrowed(_)));
    }

    #[test]
    fn nfkc_normalizes_compatibility_characters_and_composes_accents() {
        // Full-width "Ａ", ligature "ﬁ", superscript "²", and decomposed "e\u{0301}".
        let input = "\u{FF21} \u{FB01} \u{00B2} e\u{0301}";
        let out = Normalizer::Nfkc.normalize(input).unwrap();
        assert_eq!(out, "A fi 2 \u{00E9}");

        let already_nfkc = Normalizer::Nfkc.normalize("A fi 2").unwrap();
        assert!(matches!(already_nfkc, Cow::Borrowed(_)));
    }

    #[test]
    fn sequence_applies_normalizers_in_order() {
        let norm = Normalizer::sequence(vec![
            Normalizer::Nfkc,
            Normalizer::strip(true, true),
            Normalizer::replace_regex(r"\s+", " ").unwrap(),
            Normalizer::prepend("▁"),
            Normalizer::replace_literal(" ", "▁"),
        ]);
        let out = norm.normalize("  \u{FB01}le\t\nname  ").unwrap();
        assert_eq!(out, "▁file▁name");
        assert_eq!(norm.normalize("   ").unwrap(), "");
    }

    #[test]
    fn bert_normalizer_cleans_spaces_cjk_strips_accents_and_lowercases() {
        let norm = Normalizer::bert(true, true, None, true);
        // Strips U+FFFD and control chars, normalizes whitespace, pads CJK, strips accents,
        // and lowercases.
        let out = norm
            .normalize("Äpfel\u{200B}\tCửa Việt\u{FFFD} 我想")
            .unwrap();
        assert_eq!(out, "apfel cua viet  我  想 ");

        // When strip_accents is None and lowercase is false, accents are preserved.
        let cased = Normalizer::bert(true, true, None, false);
        assert_eq!(cased.normalize("Äpfel").unwrap(), "Äpfel");

        // Explicit strip_accents = Some(true) strips accents even when lowercase = false.
        let cased_stripped = Normalizer::bert(true, true, Some(true), false);
        assert_eq!(cased_stripped.normalize("Äpfel").unwrap(), "Apfel");

        // All-disabled BertNormalizer borrows input unchanged.
        let noop = Normalizer::bert(false, false, Some(false), false);
        let unchanged = noop.normalize("Äpfel").unwrap();
        assert!(matches!(unchanged, Cow::Borrowed(_)));
    }
}
