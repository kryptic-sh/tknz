//! Special and user-defined token partitioning before and after normalization.

use crate::SpecialToken;
use crate::TokenId;
use crate::Vocab;

/// A slice of input text produced by [`SpecialMatcher`] partitioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Segment<'a> {
    /// Ordinary text to pass through normalization and pre-tokenization.
    Text(&'a str),
    /// An atomically matched special or user-defined token.
    Token(TokenId),
}

/// Whitespace-stripping policy applied around matched special tokens.
///
/// Several model families (Phi-3, ModernBERT, Jina, Nomic) require stripping adjacent
/// whitespace around special tokens even when the vocabulary metadata does not set
/// per-token `lstrip`/`rstrip` flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpecialStrip {
    /// Respect each token's own `lstrip` and `rstrip` flags only.
    #[default]
    PerToken,
    /// Never strip surrounding whitespace, ignoring per-token `lstrip` and `rstrip` flags.
    None,
    /// Strip whitespace before every matched special token (while keeping per-token `rstrip`).
    Lstrip,
    /// Strip whitespace after every matched special token (while keeping per-token `lstrip`).
    Rstrip,
    /// Strip whitespace both before and after every matched special token.
    Both,
}

impl SpecialStrip {
    const fn resolve(self, lstrip: bool, rstrip: bool) -> (bool, bool) {
        match self {
            Self::PerToken => (lstrip, rstrip),
            Self::None => (false, false),
            Self::Lstrip => (true, rstrip),
            Self::Rstrip => (lstrip, true),
            Self::Both => (true, true),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct MatchSpec {
    id: TokenId,
    lstrip: bool,
    rstrip: bool,
    single_word: bool,
}

#[derive(Debug, Clone, Default)]
struct TrieNode {
    children: Vec<(u8, u32)>,
    terminal: Option<MatchSpec>,
}

#[derive(Debug, Clone)]
struct ByteTrie {
    nodes: Vec<TrieNode>,
    first_bytes: [bool; 256],
    has_entries: bool,
}

impl ByteTrie {
    fn new() -> Self {
        Self {
            nodes: vec![TrieNode::default()],
            first_bytes: [false; 256],
            has_entries: false,
        }
    }

    fn insert(&mut self, content: &str, spec: MatchSpec) {
        let bytes = content.as_bytes();
        let Some(&first) = bytes.first() else {
            return;
        };

        self.first_bytes[usize::from(first)] = true;
        self.has_entries = true;

        let mut node_idx = 0usize;
        for &byte in bytes {
            let next = match self.nodes[node_idx]
                .children
                .binary_search_by_key(&byte, |&(b, _)| b)
            {
                Ok(pos) => self.nodes[node_idx].children[pos].1 as usize,
                Err(insert_pos) => {
                    let new_idx = self.nodes.len();
                    let new_idx_u32 =
                        u32::try_from(new_idx).expect("special token trie node count fits in u32");
                    self.nodes.push(TrieNode::default());
                    self.nodes[node_idx]
                        .children
                        .insert(insert_pos, (byte, new_idx_u32));
                    new_idx
                }
            };
            node_idx = next;
        }

        // Deterministic tie-break: lowest TokenId wins for identical content.
        match self.nodes[node_idx].terminal {
            Some(existing) if existing.id <= spec.id => {}
            _ => self.nodes[node_idx].terminal = Some(spec),
        }
    }

    fn longest_match(&self, input: &str, start: usize) -> Option<(usize, MatchSpec)> {
        if !self.has_entries {
            return None;
        }
        let bytes = input.as_bytes();
        let &first = bytes.get(start)?;
        if !self.first_bytes[usize::from(first)] {
            return None;
        }

        let mut node_idx = 0usize;
        let mut best: Option<(usize, MatchSpec)> = None;
        let mut offset = start;

        while offset < bytes.len() {
            let byte = bytes[offset];
            let Ok(child_pos) = self.nodes[node_idx]
                .children
                .binary_search_by_key(&byte, |&(b, _)| b)
            else {
                break;
            };
            node_idx = self.nodes[node_idx].children[child_pos].1 as usize;
            offset += 1;

            if let Some(spec) = self.nodes[node_idx]
                .terminal
                .filter(|spec| !spec.single_word || is_single_word_boundary(input, start, offset))
            {
                best = Some((offset, spec));
            }
        }

        best
    }
}

/// Deterministic longest-match partitioner for special and user-defined tokens.
///
/// Separates tokens with `normalized == false` (matched on raw input before normalization via
/// [`Self::partition`]) from tokens with `normalized == true` (matched on normalized text via
/// [`Self::partition_normalized`]).
///
/// On shared prefixes, the longest matching token wins. Identical token strings tie-break
/// deterministically by lowest [`TokenId`]. Empty special tokens are ignored safely.
#[derive(Debug, Clone)]
pub struct SpecialMatcher {
    raw: ByteTrie,
    normalized: ByteTrie,
}

impl SpecialMatcher {
    /// Builds a [`SpecialMatcher`] from an explicit slice of [`SpecialToken`] entries and a
    /// [`SpecialStrip`] policy.
    #[must_use]
    pub fn new(tokens: &[SpecialToken], strip: SpecialStrip) -> Self {
        let mut raw = ByteTrie::new();
        let mut normalized = ByteTrie::new();

        for token in tokens {
            if token.content.is_empty() {
                continue;
            }
            let (lstrip, rstrip) = strip.resolve(token.lstrip, token.rstrip);
            let spec = MatchSpec {
                id: token.id,
                lstrip,
                rstrip,
                single_word: token.single_word,
            };
            if token.normalized {
                normalized.insert(&token.content, spec);
            } else {
                raw.insert(&token.content, spec);
            }
        }

        Self { raw, normalized }
    }

    /// Builds a [`SpecialMatcher`] from all special and user-defined tokens in `vocab`.
    #[must_use]
    pub fn from_vocab(vocab: &Vocab, strip: SpecialStrip) -> Self {
        Self::new(vocab.special_tokens(), strip)
    }

    /// Returns `true` if any tokens are configured for pre-normalization matching
    /// (`normalized == false`).
    #[must_use]
    pub const fn has_raw_tokens(&self) -> bool {
        self.raw.has_entries
    }

    /// Returns `true` if any tokens are configured for post-normalization matching
    /// (`normalized == true`).
    #[must_use]
    pub const fn has_normalized_tokens(&self) -> bool {
        self.normalized.has_entries
    }

    /// Partitions raw `input` before normalization using tokens with `normalized == false`.
    #[must_use]
    pub fn partition<'a>(&self, input: &'a str) -> Vec<Segment<'a>> {
        partition_with_trie(&self.raw, input)
    }

    /// Partitions already-normalized `input` using tokens with `normalized == true`.
    #[must_use]
    pub fn partition_normalized<'a>(&self, input: &'a str) -> Vec<Segment<'a>> {
        partition_with_trie(&self.normalized, input)
    }
}

/// Returns `true` if `id` in `vocab` should be omitted when decoding with `skip_special_tokens`.
///
/// When `skip_special_tokens` is `false`, returns `false` for all tokens.
/// When `skip_special_tokens` is `true`, [`crate::TokenKind::Control`],
/// [`crate::TokenKind::Unknown`], and any token registered with [`SpecialToken::special`] set
/// to `true` are skipped; [`crate::TokenKind::UserDefined`] tokens (GGUF `token_type == 4`)
/// are kept during decode unless explicitly marked `special = true`.
#[must_use]
pub fn should_skip_on_decode(vocab: &Vocab, id: TokenId, skip_special_tokens: bool) -> bool {
    vocab.should_skip_on_decode(id, skip_special_tokens)
}

fn partition_with_trie<'a>(trie: &ByteTrie, input: &'a str) -> Vec<Segment<'a>> {
    if input.is_empty() {
        return Vec::new();
    }
    if !trie.has_entries {
        return vec![Segment::Text(input)];
    }

    let mut segments = Vec::new();
    let mut text_start = 0usize;
    let mut pos = 0usize;

    while pos < input.len() {
        if let Some((match_end, spec)) = trie.longest_match(input, pos) {
            let pending = &input[text_start..pos];
            let pending = if spec.lstrip {
                pending.trim_end_matches(char::is_whitespace)
            } else {
                pending
            };
            if !pending.is_empty() {
                segments.push(Segment::Text(pending));
            }

            segments.push(Segment::Token(spec.id));

            pos = match_end;
            if spec.rstrip {
                let tail = &input[pos..];
                let trimmed = tail.trim_start_matches(char::is_whitespace);
                pos += tail.len() - trimmed.len();
            }
            text_start = pos;
        } else {
            let Some(ch) = input[pos..].chars().next() else {
                break;
            };
            pos += ch.len_utf8();
        }
    }

    if text_start < input.len() {
        segments.push(Segment::Text(&input[text_start..]));
    }

    segments
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn is_single_word_boundary(input: &str, start: usize, end: usize) -> bool {
    let left_ok = input[..start]
        .chars()
        .next_back()
        .is_none_or(|ch| !is_word_char(ch));
    let right_ok = input[end..]
        .chars()
        .next()
        .is_none_or(|ch| !is_word_char(ch));
    left_ok && right_ok
}

#[cfg(test)]
mod tests {
    use crate::TokenKind;

    use super::*;

    #[test]
    fn longest_match_wins_on_shared_prefixes() {
        let short = TokenId::new(10);
        let long = TokenId::new(20);
        let matcher = SpecialMatcher::new(
            &[
                SpecialToken::new(short, "<|im_start|>", true),
                SpecialToken::new(long, "<|im_start|>system", true),
            ],
            SpecialStrip::PerToken,
        );

        let parts = matcher.partition("<|im_start|>system\nhi<|im_start|>user");
        assert_eq!(
            parts,
            vec![
                Segment::Token(long),
                Segment::Text("\nhi"),
                Segment::Token(short),
                Segment::Text("user"),
            ]
        );
    }

    #[test]
    fn identical_special_tokens_tie_break_by_lowest_token_id() {
        let high = TokenId::new(99);
        let low = TokenId::new(7);
        let matcher = SpecialMatcher::new(
            &[
                SpecialToken::new(high, "<sep>", true),
                SpecialToken::new(low, "<sep>", true),
            ],
            SpecialStrip::PerToken,
        );

        assert_eq!(matcher.partition("<sep>"), vec![Segment::Token(low)]);
    }

    #[test]
    fn lstrip_and_rstrip_trim_surrounding_whitespace() {
        let id = TokenId::new(1);
        let tok = SpecialToken::new(id, "<|sep|>", true)
            .with_lstrip(true)
            .with_rstrip(true);
        let matcher = SpecialMatcher::new(&[tok], SpecialStrip::PerToken);

        assert_eq!(
            matcher.partition("hello  \t <|sep|>\n  world"),
            vec![
                Segment::Text("hello"),
                Segment::Token(id),
                Segment::Text("world"),
            ]
        );
        assert_eq!(matcher.partition("   <|sep|>   "), vec![Segment::Token(id)]);
    }

    #[test]
    fn special_strip_policies_override_whitespace_handling() {
        let id = TokenId::new(1);
        let tok = SpecialToken::new(id, "<|s|>", true);
        let input = "a  <|s|>  b";

        let none_tok = SpecialToken::new(id, "<|s|>", true)
            .with_lstrip(true)
            .with_rstrip(true);
        let none_matcher = SpecialMatcher::new(&[none_tok], SpecialStrip::None);
        assert_eq!(
            none_matcher.partition(input),
            vec![
                Segment::Text("a  "),
                Segment::Token(id),
                Segment::Text("  b"),
            ]
        );

        let tokens = [tok];
        let lstrip_matcher = SpecialMatcher::new(&tokens, SpecialStrip::Lstrip);
        assert_eq!(
            lstrip_matcher.partition(input),
            vec![Segment::Text("a"), Segment::Token(id), Segment::Text("  b")]
        );

        let rstrip_matcher = SpecialMatcher::new(&tokens, SpecialStrip::Rstrip);
        assert_eq!(
            rstrip_matcher.partition(input),
            vec![Segment::Text("a  "), Segment::Token(id), Segment::Text("b")]
        );

        let both_matcher = SpecialMatcher::new(&tokens, SpecialStrip::Both);
        assert_eq!(
            both_matcher.partition(input),
            vec![Segment::Text("a"), Segment::Token(id), Segment::Text("b")]
        );
    }

    #[test]
    fn single_word_enforces_word_boundaries_and_falls_back_to_shorter_prefix() {
        let cat = TokenId::new(1);
        let cats = TokenId::new(2);
        let matcher = SpecialMatcher::new(
            &[
                SpecialToken::new(cat, "cat", false),
                SpecialToken::new(cats, "cats", false).with_single_word(true),
            ],
            SpecialStrip::PerToken,
        );

        assert_eq!(
            matcher.partition("a cats!"),
            vec![
                Segment::Text("a "),
                Segment::Token(cats),
                Segment::Text("!"),
            ]
        );
        // "cats" is rejected because 'u' is a word character; shorter prefix "cat" matches.
        assert_eq!(
            matcher.partition("catsup"),
            vec![Segment::Token(cat), Segment::Text("sup")]
        );

        let solo = SpecialMatcher::new(
            &[SpecialToken::new(cats, "cats", false).with_single_word(true)],
            SpecialStrip::PerToken,
        );
        assert_eq!(solo.partition("mycats"), vec![Segment::Text("mycats")]);
        assert_eq!(solo.partition("cats_2"), vec![Segment::Text("cats_2")]);
        assert_eq!(solo.partition("cats"), vec![Segment::Token(cats)]);
    }

    #[test]
    fn normalized_flag_separates_raw_and_post_normalization_passes() {
        let raw_id = TokenId::new(1);
        let norm_id = TokenId::new(2);
        let matcher = SpecialMatcher::new(
            &[
                SpecialToken::new(raw_id, "<raw>", true),
                SpecialToken::new(norm_id, "cafe", false).with_normalized(true),
            ],
            SpecialStrip::PerToken,
        );

        assert!(matcher.has_raw_tokens());
        assert!(matcher.has_normalized_tokens());

        assert_eq!(
            matcher.partition("<raw> cafe"),
            vec![Segment::Token(raw_id), Segment::Text(" cafe")]
        );
        assert_eq!(
            matcher.partition_normalized("<raw> cafe"),
            vec![Segment::Text("<raw> "), Segment::Token(norm_id)]
        );
    }

    #[test]
    fn user_defined_is_matched_on_raw_text_and_kept_during_decode() {
        let mut builder = Vocab::builder();
        let unk = builder
            .add_token("<unk>", TokenKind::Unknown, None)
            .unwrap();
        let ctrl = builder
            .add_token("<|eot|>", TokenKind::Control, None)
            .unwrap();
        let user = builder
            .add_token("<tool_call>", TokenKind::UserDefined, None)
            .unwrap();
        let normal = builder.add_token("hi", TokenKind::Normal, None).unwrap();
        let vocab = builder.build().unwrap();

        let matcher = SpecialMatcher::from_vocab(&vocab, SpecialStrip::PerToken);
        assert_eq!(
            matcher.partition("<tool_call>hi<|eot|><unk>"),
            vec![
                Segment::Token(user),
                Segment::Text("hi"),
                Segment::Token(ctrl),
                Segment::Token(unk),
            ]
        );

        assert!(should_skip_on_decode(&vocab, unk, true));
        assert!(should_skip_on_decode(&vocab, ctrl, true));
        assert!(!should_skip_on_decode(&vocab, user, true));
        assert!(!should_skip_on_decode(&vocab, normal, true));

        assert!(!should_skip_on_decode(&vocab, unk, false));
        assert!(!should_skip_on_decode(&vocab, ctrl, false));
        assert!(!should_skip_on_decode(&vocab, user, false));
    }

    #[test]
    fn empty_input_adjacent_tokens_utf8_and_empty_specials_are_handled_safely() {
        let a = TokenId::new(1);
        let b = TokenId::new(2);
        let empty = TokenId::new(3);
        let matcher = SpecialMatcher::new(
            &[
                SpecialToken::new(empty, "", true),
                SpecialToken::new(a, "<a>", true),
                SpecialToken::new(b, "<b>", true),
            ],
            SpecialStrip::PerToken,
        );

        assert_eq!(matcher.partition(""), Vec::new());
        assert_eq!(
            matcher.partition("<a><b><a>"),
            vec![Segment::Token(a), Segment::Token(b), Segment::Token(a)]
        );
        assert_eq!(
            matcher.partition("héllo🌍<a>日本語<b>🦀"),
            vec![
                Segment::Text("héllo🌍"),
                Segment::Token(a),
                Segment::Text("日本語"),
                Segment::Token(b),
                Segment::Text("🦀"),
            ]
        );

        let only_empty = SpecialMatcher::new(
            &[SpecialToken::new(empty, "", true)],
            SpecialStrip::PerToken,
        );
        assert!(!only_empty.has_raw_tokens());
        assert_eq!(
            only_empty.partition("unchanged"),
            vec![Segment::Text("unchanged")]
        );
    }
}
