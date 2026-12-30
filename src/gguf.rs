//! Format-agnostic GGUF metadata loader for [`Tokenizer`] and sidecar consistency checking.

use crate::BpeConfig;
use crate::BpeModel;
use crate::Decoder;
use crate::Error;
use crate::Normalizer;
use crate::PreTokenizer;
use crate::PrependScheme;
use crate::Result;
use crate::SpecialToken;
use crate::TokenId;
use crate::TokenKind;
use crate::Tokenizer;
use crate::UnigramConfig;
use crate::UnigramModel;
use crate::Vocab;
use crate::WordPieceConfig;
use crate::WordPieceModel;
use crate::pre_patterns::gguf_pre_ignore_merges;

/// Number of vocabulary IDs sampled by [`check_sidecar_vocab`].
const SIDECAR_CHECK_SAMPLES: usize = 64;

/// Parsed `tokenizer.ggml.*` metadata fields passed to [`Tokenizer::from_gguf`].
///
/// Decouples `tknz` from any specific GGUF binary parser crate: callers extract these fields from
/// their GGUF reader and hand them over directly.
#[derive(Debug, Clone, Default)]
pub struct GgufTokenizerMeta {
    /// `tokenizer.ggml.model` (`"gpt2"`, `"llama"`, `"gemma4"`, `"t5"`, `"bert"`, `"rwkv"`).
    pub model: String,
    /// `tokenizer.ggml.pre` (for example `"qwen2"`, `"llama3"`, `"tekken"`, `"deepseek-v3"`).
    pub pre: Option<String>,
    /// `tokenizer.ggml.tokens`.
    pub tokens: Vec<String>,
    /// `tokenizer.ggml.scores`.
    pub scores: Option<Vec<f32>>,
    /// `tokenizer.ggml.token_type` (`1` = Normal, `2` = Unknown, `3` = Control,
    /// `4` = UserDefined, `5` = Unused, `6` = Byte).
    pub token_types: Option<Vec<i32>>,
    /// `tokenizer.ggml.merges` (each entry formatted as `"left right"`).
    pub merges: Option<Vec<String>>,
    /// `tokenizer.ggml.bos_token_id`.
    pub bos_token_id: Option<u32>,
    /// `tokenizer.ggml.eos_token_id`.
    pub eos_token_id: Option<u32>,
    /// `tokenizer.ggml.unknown_token_id`.
    pub unk_token_id: Option<u32>,
    /// `tokenizer.ggml.padding_token_id`.
    pub pad_token_id: Option<u32>,
    /// `tokenizer.ggml.eot_token_id`.
    pub eot_token_id: Option<u32>,
    /// `tokenizer.ggml.eom_token_id` (added to `eog_ids` alongside `eot_token_id`).
    pub eom_token_id: Option<u32>,
    /// `tokenizer.ggml.seperator_token_id` (BERT `[SEP]` token ID).
    pub sep_token_id: Option<u32>,
    /// `tokenizer.ggml.cls_token_id` (BERT `[CLS]` token ID).
    pub cls_token_id: Option<u32>,
    /// `tokenizer.ggml.add_bos_token`.
    pub add_bos_token: Option<bool>,
    /// `tokenizer.ggml.add_eos_token`.
    pub add_eos_token: Option<bool>,
    /// `tokenizer.ggml.add_sep_token`.
    pub add_sep_token: Option<bool>,
    /// `tokenizer.ggml.add_space_prefix`.
    pub add_space_prefix: Option<bool>,
    /// `tokenizer.ggml.remove_extra_whitespaces`.
    pub remove_extra_whitespaces: Option<bool>,
    /// `tokenizer.ggml.ignore_merges` (overrides the per-`pre` default when set).
    pub ignore_merges: Option<bool>,
    /// `tokenizer.ggml.normalizer.nfc` (apply Unicode NFC normalization when `true`).
    pub normalizer_nfc: Option<bool>,
    /// `tokenizer.ggml.normalizer.lowercase` (overrides the per-model default when set).
    pub normalizer_lowercase: Option<bool>,
    /// `tokenizer.ggml.normalizer.strip_accents` (overrides the per-model default when set).
    pub normalizer_strip_accents: Option<bool>,
    /// `tokenizer.ggml.precompiled_charsmap`.
    pub precompiled_charsmap: Option<Vec<u8>>,
    /// `tokenizer.ggml.metaspace.prepend_scheme` (`"always"`, `"first"`, or `"never"`).
    pub metaspace_prepend_scheme: Option<String>,
    /// Optional `general.architecture` used for per-model special-token stripping policies.
    pub architecture: Option<String>,
    /// Optional `general.name` used for per-model special-token stripping policies.
    pub model_name: Option<String>,
}

/// A vocabulary disagreement found by [`check_sidecar_vocab`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarMismatch {
    /// Vocabulary token ID where the two tokenizers disagree.
    pub id: TokenId,
    /// Token piece string stored in the GGUF metadata.
    pub gguf: String,
    /// Token piece string stored in the sidecar `tokenizer.json`.
    pub sidecar: String,
}

/// Compares a deterministic sample of GGUF token IDs against a candidate sidecar [`Tokenizer`].
///
/// Returns `(checked_count, mismatches)`. Callers can use this to detect stray `tokenizer.json`
/// files in multi-model directories and fall back to [`Tokenizer::from_gguf`].
#[must_use]
pub fn check_sidecar_vocab(
    gguf_tokens: &[String],
    sidecar: &Tokenizer,
) -> (usize, Vec<SidecarMismatch>) {
    let n = gguf_tokens.len().min(sidecar.vocab_size());
    if n == 0 {
        return (0, Vec::new());
    }

    let step = n.div_ceil(SIDECAR_CHECK_SAMPLES);
    let mut ids: Vec<usize> = (0..n).step_by(step).collect();
    if ids.last() != Some(&(n - 1)) {
        ids.push(n - 1);
    }

    let mut mismatches = Vec::new();
    for &idx in &ids {
        let Ok(raw_id) = u32::try_from(idx) else {
            break;
        };
        let id = TokenId::new(raw_id);
        let gguf = &gguf_tokens[idx];
        let side = sidecar.id_to_token(id).unwrap_or("");
        if gguf != side {
            mismatches.push(SidecarMismatch {
                id,
                gguf: gguf.clone(),
                sidecar: side.to_owned(),
            });
        }
    }

    (ids.len(), mismatches)
}

impl Tokenizer {
    /// Constructs a [`Tokenizer`] from parsed GGUF metadata.
    ///
    /// Supports:
    /// - `"gpt2"`: GPT-2 / Llama-3 / Qwen / DeepSeek / Tekken / Kimi-K2 byte-level BPE.
    /// - `"llama"` and `"gemma4"`: SentencePiece BPE with explicit merges or score-reconstructed
    ///   merges, `<0xXX>` byte fallback, metaspace pre-tokenization, and Gemma-4 `<eos>` control
    ///   override.
    /// - `"t5"`: SentencePiece Unigram with NFKC normalization, metaspace, and `<0xXX>` byte
    ///   fallback.
    /// - `"bert"`: WordPiece (`WPM`) with BERT normalization and pre-tokenization (`[CLS]`/`[SEP]`
    ///   boundaries, `▁` metaspace or `##` continuing-subword vocabs).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] for unsupported model types (such as `"rwkv"`) or unknown
    /// `tokenizer.ggml.pre` names.
    /// Returns [`Error::InvalidFormat`] if `tokens` is empty, parallel arrays have mismatched
    /// lengths, token types are outside `1..=6`, scores contain `NaN`, or required merges/scores
    /// are missing.
    /// Returns [`Error::UnknownTokenId`] if any configured special token ID is out of range.
    pub fn from_gguf(meta: &GgufTokenizerMeta) -> Result<Self> {
        match meta.model.as_str() {
            "gpt2" => build_gguf_gpt2(meta),
            "llama" | "gemma4" => build_gguf_spm_bpe(meta),
            "t5" => build_gguf_t5(meta),
            "bert" => build_gguf_bert(meta),
            other => Err(Error::Unsupported(format!(
                "unsupported GGUF tokenizer model {other:?}"
            ))),
        }
    }
}

enum GgufStripPolicy {
    LeftOf(&'static str),
    RightExcept(&'static [&'static str]),
    None,
}

impl GgufStripPolicy {
    fn from_meta(meta: &GgufTokenizerMeta) -> Self {
        let pre = meta.pre.as_deref().unwrap_or("");
        let arch = meta.architecture.as_deref().unwrap_or("");
        let name = meta
            .model_name
            .as_deref()
            .map(str::to_lowercase)
            .unwrap_or_default();

        let contains_any = |haystack: &str, needles: &[&str]| {
            needles.iter().any(|needle| haystack.contains(needle))
        };

        if contains_any(pre, &["jina-v2-de", "jina-v2-es", "jina-v2-code"])
            || contains_any(arch, &["nomic-bert-moe", "jina-bert-v3"])
        {
            Self::LeftOf("<mask>")
        } else if contains_any(&name, &["phi-3", "phi3"]) {
            Self::RightExcept(&["<unk>", "<s>", "<|endoftext|>"])
        } else if contains_any(&name, &["modern-bert"]) {
            Self::LeftOf("[MASK]")
        } else {
            Self::None
        }
    }

    fn around(&self, text: &str) -> (bool, bool) {
        match self {
            Self::LeftOf(target) => (text == *target, false),
            Self::RightExcept(keep) => (false, !keep.contains(&text)),
            Self::None => (false, false),
        }
    }
}

fn build_gguf_vocab(meta: &GgufTokenizerMeta) -> Result<Vocab> {
    if meta.tokens.is_empty() {
        return Err(Error::InvalidFormat(
            "GGUF tokenizer.ggml.tokens must not be empty".to_owned(),
        ));
    }

    if let Some(types) = meta.token_types.as_deref() {
        if types.len() != meta.tokens.len() {
            return Err(Error::InvalidFormat(format!(
                "GGUF token_types length ({}) does not match tokens length ({})",
                types.len(),
                meta.tokens.len(),
            )));
        }
    }
    if let Some(scores) = meta.scores.as_deref() {
        if scores.len() != meta.tokens.len() {
            return Err(Error::InvalidFormat(format!(
                "GGUF scores length ({}) does not match tokens length ({})",
                scores.len(),
                meta.tokens.len(),
            )));
        }
    }

    let is_gemma4 = meta.model == "gemma4";
    let strip_policy = GgufStripPolicy::from_meta(meta);
    let mut builder = Vocab::builder();

    for (idx, piece) in meta.tokens.iter().enumerate() {
        let mut kind = match meta.token_types.as_ref().map(|t| t[idx]) {
            Some(raw) => u32::try_from(raw)
                .ok()
                .and_then(TokenKind::from_gguf_type)
                .ok_or_else(|| {
                    Error::InvalidFormat(format!(
                        "GGUF token_type {raw} at index {idx} is outside 1..=6"
                    ))
                })?,
            None => TokenKind::Normal,
        };

        // Gemma 4 GGUFs classify `<eos>` as NORMAL (1) instead of CONTROL (3); override it to
        // CONTROL so it encodes atomically and is skipped when decoding without specials.
        if is_gemma4 && kind == TokenKind::Normal && piece == "<eos>" {
            kind = TokenKind::Control;
        }

        let score = meta.scores.as_ref().map(|scores| scores[idx]);
        let id = builder.add_token(piece.as_str(), kind, score)?;

        if matches!(
            kind,
            TokenKind::Control | TokenKind::Unknown | TokenKind::UserDefined
        ) {
            let (lstrip, rstrip) = strip_policy.around(piece);
            if lstrip || rstrip {
                builder.add_special_token(
                    SpecialToken::new(id, piece.as_str(), kind.is_special())
                        .with_lstrip(lstrip)
                        .with_rstrip(rstrip),
                )?;
            }
        }
    }

    builder.build()
}

fn parse_gguf_merges(merges: &[String]) -> Vec<(&str, &str)> {
    let mut pairs = Vec::with_capacity(merges.len());
    for line in merges {
        if let Some((left, right)) = line.split_once(' ') {
            pairs.push((left, right));
        }
    }
    pairs
}

fn collect_extra_eog_ids(meta: &GgufTokenizerMeta) -> Vec<TokenId> {
    meta.eom_token_id.into_iter().map(TokenId::new).collect()
}

fn build_gguf_gpt2(meta: &GgufTokenizerMeta) -> Result<Tokenizer> {
    let vocab = build_gguf_vocab(meta)?;
    let pre_name = match meta.pre.as_deref() {
        None | Some("default") => "gpt-2",
        Some(name) => name,
    };

    let mut pre_tokenizer = PreTokenizer::from_gguf_pre(pre_name)?;
    let add_space_prefix = meta.add_space_prefix.unwrap_or(false);
    if add_space_prefix {
        if let PreTokenizer::ByteLevel {
            add_prefix_space, ..
        } = &mut pre_tokenizer
        {
            *add_prefix_space = true;
        }
    }

    let ignore_merges = meta
        .ignore_merges
        .unwrap_or_else(|| gguf_pre_ignore_merges(pre_name));
    let unk_id = meta.unk_token_id.map(TokenId::new);
    let bpe_cfg = BpeConfig::new()
        .with_ignore_merges(ignore_merges)
        .with_unk_token(unk_id);

    let bpe = match meta.merges.as_deref() {
        Some(merges) => {
            let pairs = parse_gguf_merges(merges);
            BpeModel::new(vocab, &pairs, bpe_cfg)?
        }
        None if pre_name == "kimi-k2" => BpeModel::without_merges(vocab, bpe_cfg)?,
        None => {
            return Err(Error::InvalidFormat(
                "GGUF gpt2 tokenizer is missing tokenizer.ggml.merges".to_owned(),
            ));
        }
    };

    let mut norm_steps = Vec::new();
    if meta.normalizer_nfc.unwrap_or(false) {
        norm_steps.push(Normalizer::Nfc);
    }
    if meta.remove_extra_whitespaces.unwrap_or(false) {
        norm_steps.push(Normalizer::strip(true, true));
        norm_steps.push(Normalizer::replace_regex(r"\s+", " ")?);
    }
    let normalizer = collapse_normalizer_steps(norm_steps);

    Tokenizer::builder(bpe)
        .normalizer(normalizer)
        .pre_tokenizer(Some(pre_tokenizer))
        .decoder(Decoder::ByteLevel)
        .bos_id(meta.bos_token_id.map(TokenId::new))
        .eos_id(meta.eos_token_id.map(TokenId::new))
        .unk_id(unk_id)
        .pad_id(meta.pad_token_id.map(TokenId::new))
        .eot_id(meta.eot_token_id.map(TokenId::new))
        .eog_ids(collect_extra_eog_ids(meta))
        .add_bos(meta.add_bos_token.unwrap_or(false))
        .add_eos(meta.add_eos_token.unwrap_or(false))
        .build()
}

fn build_gguf_spm_bpe(meta: &GgufTokenizerMeta) -> Result<Tokenizer> {
    let vocab = build_gguf_vocab(meta)?;
    let unk_id = meta
        .unk_token_id
        .map(TokenId::new)
        .or_else(|| vocab.id("<unk>"));
    let bpe_cfg = BpeConfig::new()
        .with_byte_fallback(true)
        .with_unk_token(unk_id)
        .with_fuse_unk(true)
        .with_ignore_merges(meta.ignore_merges.unwrap_or(false));

    let bpe = if let Some(merges) = meta.merges.as_deref() {
        let pairs = parse_gguf_merges(merges);
        BpeModel::new(vocab, &pairs, bpe_cfg)?
    } else if meta.scores.is_some() {
        BpeModel::from_spm_scores(vocab, bpe_cfg)?
    } else {
        return Err(Error::InvalidFormat(format!(
            "GGUF {:?} tokenizer requires tokenizer.ggml.merges or tokenizer.ggml.scores",
            meta.model,
        )));
    };

    let is_llama = meta.model == "llama";
    let add_space_prefix = meta.add_space_prefix.unwrap_or(is_llama);
    let remove_extra_ws = meta.remove_extra_whitespaces.unwrap_or(false);
    let use_nfc = meta.normalizer_nfc.unwrap_or(false);

    let (normalizer, pre_tokenizer) = match meta.metaspace_prepend_scheme.as_deref() {
        Some("first") => {
            let scheme = if add_space_prefix || !is_llama {
                PrependScheme::First
            } else {
                PrependScheme::Never
            };
            let norm = build_spm_normalizer(use_nfc, false, remove_extra_ws, false)?;
            (norm, PreTokenizer::default_metaspace(scheme, false))
        }
        Some("never") | Some("always") | None => {
            let norm = build_spm_normalizer(use_nfc, false, remove_extra_ws, add_space_prefix)?;
            (
                norm,
                PreTokenizer::default_metaspace(PrependScheme::Never, false),
            )
        }
        Some(other) => {
            return Err(Error::InvalidFormat(format!(
                "invalid tokenizer.ggml.metaspace.prepend_scheme {other:?}"
            )));
        }
    };

    let decoder = build_spm_decoder(add_space_prefix);

    Tokenizer::builder(bpe)
        .normalizer(normalizer)
        .pre_tokenizer(Some(pre_tokenizer))
        .decoder(decoder)
        .bos_id(meta.bos_token_id.map(TokenId::new))
        .eos_id(meta.eos_token_id.map(TokenId::new))
        .unk_id(unk_id)
        .pad_id(meta.pad_token_id.map(TokenId::new))
        .eot_id(meta.eot_token_id.map(TokenId::new))
        .eog_ids(collect_extra_eog_ids(meta))
        .add_bos(meta.add_bos_token.unwrap_or(is_llama))
        .add_eos(meta.add_eos_token.unwrap_or(false))
        .build()
}

fn build_gguf_t5(meta: &GgufTokenizerMeta) -> Result<Tokenizer> {
    let vocab = build_gguf_vocab(meta)?;
    let unk_id = meta
        .unk_token_id
        .map(TokenId::new)
        .or_else(|| vocab.id("<unk>"));
    let cfg = UnigramConfig::new()
        .with_byte_fallback(true)
        .with_unk_token(unk_id)
        .with_fuse_unk(true);
    let model = UnigramModel::new(vocab, cfg)?;

    let add_space_prefix = meta.add_space_prefix.unwrap_or(true);
    let remove_extra_ws = meta.remove_extra_whitespaces.unwrap_or(true);
    let use_nfc = meta.normalizer_nfc.unwrap_or(false);
    let normalizer = build_spm_normalizer(use_nfc, true, remove_extra_ws, add_space_prefix)?;
    let pre_tokenizer = PreTokenizer::default_metaspace(PrependScheme::Never, false);
    let decoder = build_spm_decoder(add_space_prefix);

    Tokenizer::builder(model)
        .normalizer(normalizer)
        .pre_tokenizer(Some(pre_tokenizer))
        .decoder(decoder)
        .bos_id(meta.bos_token_id.map(TokenId::new))
        .eos_id(meta.eos_token_id.map(TokenId::new))
        .unk_id(unk_id)
        .pad_id(meta.pad_token_id.map(TokenId::new))
        .eot_id(meta.eot_token_id.map(TokenId::new))
        .eog_ids(collect_extra_eog_ids(meta))
        .add_bos(meta.add_bos_token.unwrap_or(false))
        .add_eos(meta.add_eos_token.unwrap_or(true))
        .build()
}

fn vocab_has_normal_prefix(vocab: &Vocab, prefix: &str) -> bool {
    for raw_id in 0..vocab.len() {
        let id = TokenId::new(u32::try_from(raw_id).expect("vocab length is bounded by u32::MAX"));
        if vocab.kind(id) != Some(TokenKind::Normal) {
            continue;
        }
        if let Some(piece) = vocab.piece(id) {
            if piece.starts_with(prefix) {
                return true;
            }
        }
    }
    false
}

fn build_gguf_bert(meta: &GgufTokenizerMeta) -> Result<Tokenizer> {
    let vocab = build_gguf_vocab(meta)?;
    let unk_id = meta
        .unk_token_id
        .map(TokenId::new)
        .or_else(|| vocab.id("[UNK]"));
    let bos_id = meta
        .bos_token_id
        .or(meta.cls_token_id)
        .map(TokenId::new)
        .or_else(|| vocab.id("[CLS]"));
    let eos_id = meta
        .eos_token_id
        .or(meta.sep_token_id)
        .map(TokenId::new)
        .or_else(|| vocab.id("[SEP]"));
    let pad_id = meta
        .pad_token_id
        .map(TokenId::new)
        .or_else(|| vocab.id("[PAD]"));

    let uses_hash_prefix =
        !vocab_has_normal_prefix(&vocab, "▁") && vocab_has_normal_prefix(&vocab, "##");
    let (initial_prefix, continuing_prefix, decoder) = if uses_hash_prefix {
        ("", "##", Decoder::word_piece("##", false))
    } else {
        ("▁", "", Decoder::default_metaspace(PrependScheme::Always))
    };

    let cfg = WordPieceConfig::new()
        .with_unk_token(unk_id)
        .with_initial_prefix(initial_prefix)
        .with_continuing_subword_prefix(continuing_prefix)
        .with_max_input_chars_per_word(usize::MAX);
    let model = WordPieceModel::new(vocab, cfg)?;

    let lowercase = meta.normalizer_lowercase.unwrap_or(true);
    let strip_accents = meta.normalizer_strip_accents.or(Some(lowercase));
    let normalizer = Normalizer::bert(true, true, strip_accents, lowercase);

    let add_bos = meta.add_bos_token.unwrap_or_else(|| bos_id.is_some());
    let add_eos = meta
        .add_sep_token
        .or(meta.add_eos_token)
        .unwrap_or_else(|| eos_id.is_some());

    Tokenizer::builder(model)
        .normalizer(normalizer)
        .pre_tokenizer(Some(PreTokenizer::bert()))
        .decoder(decoder)
        .bos_id(bos_id)
        .eos_id(eos_id)
        .unk_id(unk_id)
        .pad_id(pad_id)
        .eot_id(meta.eot_token_id.map(TokenId::new))
        .eog_ids(collect_extra_eog_ids(meta))
        .add_bos(add_bos)
        .add_eos(add_eos)
        .build()
}

fn collapse_normalizer_steps(mut steps: Vec<Normalizer>) -> Normalizer {
    match steps.len() {
        0 => Normalizer::Identity,
        1 => steps.pop().expect("steps has length 1"),
        _ => Normalizer::sequence(steps),
    }
}

fn build_spm_normalizer(
    use_nfc: bool,
    use_nfkc: bool,
    remove_extra_ws: bool,
    add_space_prefix: bool,
) -> Result<Normalizer> {
    let mut steps = Vec::new();
    if use_nfc {
        steps.push(Normalizer::Nfc);
    }
    if use_nfkc {
        steps.push(Normalizer::Nfkc);
    }
    if remove_extra_ws {
        steps.push(Normalizer::strip(true, true));
        steps.push(Normalizer::replace_regex(r"\s+", " ")?);
    }
    if add_space_prefix {
        steps.push(Normalizer::prepend("▁"));
    }
    Ok(collapse_normalizer_steps(steps))
}

fn build_spm_decoder(strip_leading_space: bool) -> Decoder {
    let mut steps = vec![
        Decoder::replace_literal("▁", " "),
        Decoder::ByteFallback,
        Decoder::Fuse,
    ];
    if strip_leading_space {
        steps.push(Decoder::strip(' ', 1, 0));
    }
    Decoder::sequence(steps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DecoderRoute;
    use crate::byte_to_char;

    fn byte_level_base_tokens() -> (Vec<String>, Vec<i32>) {
        let mut tokens = Vec::with_capacity(270);
        let mut types = Vec::with_capacity(270);
        for b in 0u8..=255 {
            tokens.push(byte_to_char(b).to_string());
            types.push(1);
        }
        (tokens, types)
    }

    #[test]
    fn gguf_gpt2_loader_supports_qwen2_llama3_and_tekken_pre_tokenizers() {
        for pre in ["qwen2", "llama3", "tekken"] {
            let (mut tokens, mut types) = byte_level_base_tokens();
            for piece in [
                "he", "ll", "llo", "hello", "Ġw", "or", "ld", "Ġwor", "Ġworld",
            ] {
                tokens.push(piece.to_owned());
                types.push(1);
            }
            let eos_id = u32::try_from(tokens.len()).unwrap();
            tokens.push("<|im_end|>".to_owned());
            types.push(3);

            let meta = GgufTokenizerMeta {
                model: "gpt2".to_owned(),
                pre: Some(pre.to_owned()),
                tokens,
                token_types: Some(types),
                merges: Some(
                    [
                        "h e", "l l", "ll o", "he llo", "Ġ w", "o r", "l d", "Ġw or", "Ġwor ld",
                    ]
                    .into_iter()
                    .map(str::to_owned)
                    .collect(),
                ),
                eos_token_id: Some(eos_id),
                ..Default::default()
            };

            let tok = Tokenizer::from_gguf(&meta).unwrap();
            assert_eq!(tok.decoder_route().unwrap(), DecoderRoute::ByteLevel);
            assert!(tok.is_eog(TokenId::new(eos_id)));

            let ids = tok.encode("hello world<|im_end|>", false).unwrap();
            assert_eq!(ids.last(), Some(&TokenId::new(eos_id)));
            assert_eq!(tok.decode(&ids, true).unwrap(), "hello world");
        }
    }

    #[test]
    fn gguf_kimi_k2_loads_without_merges() {
        let (tokens, types) = byte_level_base_tokens();
        let meta = GgufTokenizerMeta {
            model: "gpt2".to_owned(),
            pre: Some("kimi-k2".to_owned()),
            tokens,
            token_types: Some(types),
            merges: None,
            ..Default::default()
        };

        let tok = Tokenizer::from_gguf(&meta).unwrap();
        let ids = tok.encode("abc", false).unwrap();
        assert_eq!(ids.len(), 3);
        assert_eq!(tok.decode(&ids, true).unwrap(), "abc");
    }

    #[test]
    fn gguf_llama_spm_reconstructs_merges_and_roundtrips_with_byte_fallback() {
        let mut tokens = vec!["<unk>".to_owned(), "<s>".to_owned(), "</s>".to_owned()];
        let mut types = vec![2, 3, 3];
        let mut scores = vec![0.0, 0.0, 0.0];
        for b in 0u8..=255 {
            tokens.push(format!("<0x{b:02X}>"));
            types.push(6);
            scores.push(0.0);
        }
        for (piece, score) in [
            ("▁", -10.0),
            ("h", -10.0),
            ("i", -10.0),
            ("▁h", -2.0),
            ("▁hi", -1.0),
        ] {
            tokens.push(piece.to_owned());
            types.push(1);
            scores.push(score);
        }

        let meta = GgufTokenizerMeta {
            model: "llama".to_owned(),
            tokens,
            scores: Some(scores),
            token_types: Some(types),
            bos_token_id: Some(1),
            eos_token_id: Some(2),
            unk_token_id: Some(0),
            ..Default::default()
        };

        let tok = Tokenizer::from_gguf(&meta).unwrap();
        assert_eq!(tok.decoder_route().unwrap(), DecoderRoute::ByteFallback);
        assert!(tok.add_bos());

        let ids = tok.encode("hi!", true).unwrap();
        assert_eq!(ids[0], TokenId::new(1));
        assert_eq!(ids[1], tok.token_to_id("▁hi").unwrap());
        assert_eq!(tok.decode(&ids, true).unwrap(), "hi!");
    }

    #[test]
    fn gguf_gemma4_overrides_normal_eos_to_control() {
        let tokens = vec!["<pad>".to_owned(), "<eos>".to_owned(), "a".to_owned()];
        let types = vec![3, 1, 1]; // `<eos>` typed as NORMAL (1) in Gemma 4 GGUFs.
        let meta = GgufTokenizerMeta {
            model: "gemma4".to_owned(),
            tokens,
            token_types: Some(types),
            merges: Some(Vec::new()),
            eos_token_id: Some(1),
            add_space_prefix: Some(false),
            ..Default::default()
        };

        let tok = Tokenizer::from_gguf(&meta).unwrap();
        let eos = TokenId::new(1);
        assert!(tok.vocab().is_control(eos));
        assert!(tok.vocab().is_special(eos));
        let ids = tok.encode("a<eos>", false).unwrap();
        assert_eq!(ids, vec![TokenId::new(2), eos]);
        assert_eq!(tok.decode(&ids, true).unwrap(), "a");
    }

    #[test]
    fn gguf_t5_unigram_loader_encodes_and_decodes_with_nfkc_and_eos() {
        let mut tokens = vec!["<pad>".to_owned(), "</s>".to_owned(), "<unk>".to_owned()];
        let mut types = vec![3, 3, 2];
        let mut scores = vec![0.0, 0.0, 0.0];
        for b in 0u8..=255 {
            tokens.push(format!("<0x{b:02X}>"));
            types.push(6);
            scores.push(0.0);
        }
        for (piece, score) in [
            ("▁", -5.0),
            ("▁hello", -1.0),
            ("▁world", -1.2),
            ("A", -3.0),
            ("▁A", -1.5),
        ] {
            tokens.push(piece.to_owned());
            types.push(1);
            scores.push(score);
        }

        let meta = GgufTokenizerMeta {
            model: "t5".to_owned(),
            tokens,
            scores: Some(scores),
            token_types: Some(types),
            pad_token_id: Some(0),
            eos_token_id: Some(1),
            unk_token_id: Some(2),
            ..Default::default()
        };

        let tok = Tokenizer::from_gguf(&meta).unwrap();
        assert!(tok.add_eos());
        // Full-width "Ａ" normalizes via NFKC to "A", and extra spaces collapse.
        let ids = tok.encode("  hello   \u{FF21}  ", true).unwrap();
        assert_eq!(ids.last(), Some(&TokenId::new(1)));
        assert_eq!(tok.decode(&ids, true).unwrap(), "hello A");
    }

    #[test]
    fn gguf_loader_rejects_malformed_and_unsupported_metadata() {
        // Unsupported model
        let rwkv = GgufTokenizerMeta {
            model: "rwkv".to_owned(),
            tokens: vec!["a".to_owned()],
            ..Default::default()
        };
        assert!(matches!(
            Tokenizer::from_gguf(&rwkv),
            Err(Error::Unsupported(_))
        ));

        // Empty tokens
        let empty = GgufTokenizerMeta {
            model: "gpt2".to_owned(),
            ..Default::default()
        };
        assert!(matches!(
            Tokenizer::from_gguf(&empty),
            Err(Error::InvalidFormat(_))
        ));

        // Out-of-range token type
        let bad_type = GgufTokenizerMeta {
            model: "gpt2".to_owned(),
            tokens: vec!["a".to_owned()],
            token_types: Some(vec![99]),
            merges: Some(Vec::new()),
            ..Default::default()
        };
        assert!(matches!(
            Tokenizer::from_gguf(&bad_type),
            Err(Error::InvalidFormat(_))
        ));

        // Missing merges for gpt2
        let missing_merges = GgufTokenizerMeta {
            model: "gpt2".to_owned(),
            tokens: vec!["a".to_owned()],
            ..Default::default()
        };
        assert!(matches!(
            Tokenizer::from_gguf(&missing_merges),
            Err(Error::InvalidFormat(_))
        ));

        // Missing merges and scores for llama
        let missing_spm = GgufTokenizerMeta {
            model: "llama".to_owned(),
            tokens: vec!["a".to_owned()],
            ..Default::default()
        };
        assert!(matches!(
            Tokenizer::from_gguf(&missing_spm),
            Err(Error::InvalidFormat(_))
        ));
    }

    #[test]
    fn sidecar_vocab_checker_detects_mismatched_tokens() {
        let (tokens, types) = byte_level_base_tokens();
        let meta = GgufTokenizerMeta {
            model: "gpt2".to_owned(),
            pre: Some("kimi-k2".to_owned()),
            tokens: tokens.clone(),
            token_types: Some(types),
            ..Default::default()
        };
        let tok = Tokenizer::from_gguf(&meta).unwrap();

        let (checked, bad) = check_sidecar_vocab(&tokens, &tok);
        assert!(checked > 0);
        assert!(bad.is_empty());

        let mut wrong = tokens;
        wrong[0] = "DIFFERENT".to_owned();
        let (checked2, bad2) = check_sidecar_vocab(&wrong, &tok);
        assert!(checked2 > 0);
        assert_eq!(bad2.len(), 1);
        assert_eq!(bad2[0].id, TokenId::new(0));
    }

    #[test]
    fn gguf_bert_wpm_loader_encodes_with_cls_sep_accents_cjk_and_unk() {
        let tokens = vec![
            "[PAD]".to_owned(),
            "[UNK]".to_owned(),
            "[CLS]".to_owned(),
            "[SEP]".to_owned(),
            "▁ap".to_owned(),
            "fe".to_owned(),
            "l".to_owned(),
            "▁!".to_owned(),
            "▁我".to_owned(),
        ];
        let types = vec![3, 2, 3, 3, 1, 1, 1, 1, 1];
        let meta = GgufTokenizerMeta {
            model: "bert".to_owned(),
            tokens,
            token_types: Some(types),
            pad_token_id: Some(0),
            unk_token_id: Some(1),
            cls_token_id: Some(2),
            sep_token_id: Some(3),
            ..Default::default()
        };

        let tok = Tokenizer::from_gguf(&meta).unwrap();
        assert!(tok.add_bos());
        assert!(tok.add_eos());
        assert_eq!(tok.bos_id(), Some(TokenId::new(2)));
        assert_eq!(tok.eos_id(), Some(TokenId::new(3)));

        let ids = tok.encode("Äpfel! 我 zzz", true).unwrap();
        assert_eq!(
            ids,
            vec![
                TokenId::new(2), // [CLS]
                TokenId::new(4), // ▁ap
                TokenId::new(5), // fe
                TokenId::new(6), // l
                TokenId::new(7), // ▁!
                TokenId::new(8), // ▁我
                TokenId::new(1), // [UNK]
                TokenId::new(3), // [SEP]
            ]
        );
        assert_eq!(tok.decode(&ids, true).unwrap(), "apfel ! 我");
    }

    #[test]
    fn gguf_bert_supports_hash_prefix_vocabs_and_cased_override() {
        let tokens = vec![
            "[UNK]".to_owned(),
            "[CLS]".to_owned(),
            "[SEP]".to_owned(),
            "Ap".to_owned(),
            "##fel".to_owned(),
        ];
        let types = vec![2, 3, 3, 1, 1];
        let meta = GgufTokenizerMeta {
            model: "bert".to_owned(),
            tokens,
            token_types: Some(types),
            unk_token_id: Some(0),
            cls_token_id: Some(1),
            sep_token_id: Some(2),
            normalizer_lowercase: Some(false),
            normalizer_strip_accents: Some(true),
            ..Default::default()
        };

        let tok = Tokenizer::from_gguf(&meta).unwrap();
        let ids = tok.encode("Äpfel", false).unwrap();
        assert_eq!(ids, vec![TokenId::new(3), TokenId::new(4)]);
        assert_eq!(tok.decode(&ids, true).unwrap(), "Apfel");
    }

    #[test]
    fn gguf_gpt2_applies_normalizer_nfc_and_eom_token_id() {
        let (mut tokens, mut types) = byte_level_base_tokens();
        let eom_id = u32::try_from(tokens.len()).unwrap();
        tokens.push("<|eom_id|>".to_owned());
        types.push(3);
        let meta = GgufTokenizerMeta {
            model: "gpt2".to_owned(),
            pre: Some("llama3".to_owned()),
            tokens,
            token_types: Some(types),
            merges: Some(Vec::new()),
            eom_token_id: Some(eom_id),
            normalizer_nfc: Some(true),
            ..Default::default()
        };

        let tok = Tokenizer::from_gguf(&meta).unwrap();
        assert!(tok.is_eog(TokenId::new(eom_id)));
        // Decomposed "e\u{0301}" normalizes via NFC to precomposed "é" (U+00E9).
        let decomposed = tok.encode("e\u{0301}", false).unwrap();
        let composed = tok.encode("\u{00E9}", false).unwrap();
        assert_eq!(decomposed, composed);
    }
}
