//! HuggingFace `tokenizer.json` loader for [`Tokenizer`].

use std::collections::HashMap;
use std::collections::HashSet;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

use crate::BpeConfig;
use crate::BpeModel;
use crate::DEFAULT_METASPACE_REPLACEMENT;
use crate::Decoder;
use crate::Error;
use crate::Model;
use crate::Normalizer;
use crate::PreTokenizer;
use crate::PrependScheme;
use crate::Result;
use crate::SpecialToken;
use crate::SplitBehavior;
use crate::TokenId;
use crate::TokenKind;
use crate::Tokenizer;
use crate::UnigramConfig;
use crate::UnigramModel;
use crate::Vocab;
use crate::WordPieceConfig;
use crate::WordPieceModel;
use crate::decoder::parse_hex_byte_token;

/// Upper bound on sparse vocabulary size constructed from JSON token IDs to prevent accidental OOM
/// on malformed inputs.
const MAX_JSON_VOCAB_SIZE: usize = 16_777_216;

impl Tokenizer {
    /// Loads a HuggingFace `tokenizer.json` payload from JSON bytes.
    ///
    /// Supports `BPE`, `Unigram`, and `WordPiece` models, `added_tokens` (`lstrip`, `rstrip`,
    /// `single_word`, `normalized`, `special`), `normalizer` (`NFC`, `NFKC`, `Replace`, `Prepend`,
    /// `Strip`, `BertNormalizer`, `Sequence`), `pre_tokenizer` (`ByteLevel`, `Split`,
    /// `Metaspace`, `Digits`, `BertPreTokenizer`, `Sequence`), `decoder` (`ByteLevel`,
    /// `ByteFallback`, `Replace`, `Fuse`, `Strip`, `Metaspace`, `WordPiece`, `Sequence`), and
    /// `post_processor` (`TemplateProcessing`, `BertProcessing`, `RobertaProcessing`, `ByteLevel`,
    /// `Sequence`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if the JSON is malformed or missing required fields.
    /// Returns [`Error::Unsupported`] if the file uses an unsupported model, normalizer,
    /// pre-tokenizer, decoder, or post-processor type.
    /// Returns [`Error::UnknownTokenId`] if a referenced special token ID is outside the
    /// vocabulary.
    pub fn from_hf_json(bytes: &[u8]) -> Result<Self> {
        Self::from_hf_json_with_config(bytes, None)
    }

    /// Parses a HuggingFace `tokenizer.json` payload from a UTF-8 JSON string.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`Self::from_hf_json`].
    pub fn from_hf_str(json: &str) -> Result<Self> {
        Self::from_hf_json(json.as_bytes())
    }

    /// Parses a HuggingFace `tokenizer.json` payload together with an optional
    /// `tokenizer_config.json` payload.
    ///
    /// When `tokenizer_config_json` is provided:
    /// - `added_tokens_decoder` entries missing from `tokenizer.json`'s `added_tokens` are
    ///   registered with their special/stripping flags.
    /// - `bos_token` (falling back to `cls_token`), `eos_token` (falling back to `sep_token`),
    ///   `unk_token`, and `pad_token` populate any boundary token IDs left unset by
    ///   `tokenizer.json` (looked up in the vocabulary).
    /// - `add_bos_token` and `add_eos_token` fill boundary-addition flags left unset by
    ///   `post_processor`.
    /// - `additional_special_tokens` matching existing vocabulary pieces are marked special if not
    ///   already registered.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFormat`] if either JSON payload is malformed or missing required
    /// fields.
    /// Returns [`Error::Unsupported`] if `tokenizer.json` uses an unsupported model, normalizer,
    /// pre-tokenizer, decoder, or post-processor type.
    /// Returns [`Error::UnknownTokenId`] if a referenced special token ID is outside the
    /// vocabulary.
    pub fn from_hf_json_with_config(
        tokenizer_json: &[u8],
        tokenizer_config_json: Option<&[u8]>,
    ) -> Result<Self> {
        let mut root: HfTokenizerJson = serde_json::from_slice(tokenizer_json)
            .map_err(|e| Error::InvalidFormat(format!("failed to parse tokenizer.json: {e}")))?;
        let config = match tokenizer_config_json {
            Some(cfg_bytes) => Some(parse_tokenizer_config(cfg_bytes)?),
            None => None,
        };

        if let Some(ref cfg) = config {
            merge_config_added_tokens(&mut root.added_tokens, &cfg.added_tokens_decoder);
        }

        let normalizer = match root.normalizer {
            Some(val) => parse_normalizer(&val)?,
            None => Normalizer::Identity,
        };
        let pre_tokenizer = match root.pre_tokenizer {
            Some(val) => Some(parse_pre_tokenizer(&val)?),
            None => None,
        };
        let decoder = match root.decoder {
            Some(val) => parse_decoder(&val)?,
            None => Decoder::Sequence(Vec::new()),
        };

        let (model, mut unk_id) = parse_model(&root.model, &root.added_tokens)?;
        let post = match root.post_processor {
            Some(val) => parse_post_processor(&val)?,
            None => PostProcessorInfo::default(),
        };

        let mut bos_id = post.bos_id;
        let mut eos_id = post.eos_id;
        let mut pad_id = None;
        let mut add_bos = post.add_bos;
        let mut add_eos = post.add_eos;

        if let Some(ref cfg) = config {
            let vocab = model.vocab();
            if bos_id.is_none() {
                bos_id = cfg
                    .bos_token
                    .as_deref()
                    .or(cfg.cls_token.as_deref())
                    .and_then(|piece| vocab.id(piece));
            }
            if eos_id.is_none() {
                eos_id = cfg
                    .eos_token
                    .as_deref()
                    .or(cfg.sep_token.as_deref())
                    .and_then(|piece| vocab.id(piece));
            }
            if unk_id.is_none() {
                unk_id = cfg.unk_token.as_deref().and_then(|piece| vocab.id(piece));
            }
            pad_id = cfg.pad_token.as_deref().and_then(|piece| vocab.id(piece));
            if add_bos.is_none() {
                add_bos = cfg.add_bos_token;
            }
            if add_eos.is_none() {
                add_eos = cfg.add_eos_token;
            }
        }

        let mut builder = Self::builder(model)
            .normalizer(normalizer)
            .pre_tokenizer(pre_tokenizer)
            .decoder(decoder)
            .unk_id(unk_id)
            .bos_id(bos_id)
            .eos_id(eos_id)
            .pad_id(pad_id)
            .add_bos(add_bos.unwrap_or(false))
            .add_eos(add_eos.unwrap_or(false));

        if !post.eog_ids.is_empty() {
            builder = builder.eog_ids(post.eog_ids);
        }

        let mut tok = builder.build()?;
        if let Some(ref cfg) = config {
            for content in &cfg.additional_special_tokens {
                if let Some(id) = tok.token_to_id(content) {
                    if !tok.vocab().is_special(id) {
                        let updated = match tok.vocab().special_token(id).cloned() {
                            Some(mut existing) => {
                                existing.special = true;
                                existing
                            }
                            None => SpecialToken::new(id, content.as_str(), true),
                        };
                        tok.add_special_token(updated)?;
                    }
                }
            }
        }
        Ok(tok)
    }

    /// Loads a HuggingFace `tokenizer.json` file from disk.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if reading `path` fails, or propagates any parsing error from
    /// [`Self::from_hf_json`].
    pub fn from_hf_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)
            .map_err(|e| Error::io(format!("reading tokenizer file {}", path.display()), e))?;
        Self::from_hf_json(&bytes)
    }

    /// Loads a HuggingFace tokenizer directory containing `tokenizer.json` and an optional
    /// `tokenizer_config.json`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if reading `tokenizer.json` (or an existing `tokenizer_config.json`)
    /// fails, or propagates any parsing error from [`Self::from_hf_json_with_config`].
    pub fn from_hf_dir(dir: &Path) -> Result<Self> {
        let tok_path = dir.join("tokenizer.json");
        let tok_bytes = fs::read(&tok_path)
            .map_err(|e| Error::io(format!("reading tokenizer file {}", tok_path.display()), e))?;
        let cfg_path = dir.join("tokenizer_config.json");
        let cfg_bytes = match fs::read(&cfg_path) {
            Ok(bytes) => Some(bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => {
                return Err(Error::io(
                    format!("reading tokenizer config {}", cfg_path.display()),
                    e,
                ));
            }
        };
        Self::from_hf_json_with_config(&tok_bytes, cfg_bytes.as_deref())
    }
}

#[derive(Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    #[serde(default)]
    normalizer: Option<Value>,
    #[serde(default)]
    pre_tokenizer: Option<Value>,
    #[serde(default)]
    post_processor: Option<Value>,
    #[serde(default)]
    decoder: Option<Value>,
    model: Value,
}

#[derive(Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    normalized: bool,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum HfMerge {
    Line(String),
    Pair([String; 2]),
}

#[derive(Deserialize)]
struct HfBpeModel {
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<HfMerge>,
    #[serde(default)]
    unk_token: Option<String>,
    #[serde(default)]
    byte_fallback: Option<bool>,
    #[serde(default)]
    fuse_unk: Option<bool>,
    #[serde(default)]
    ignore_merges: Option<bool>,
}

#[derive(Deserialize)]
struct HfUnigramModel {
    vocab: Vec<(String, f64)>,
    #[serde(default)]
    unk_id: Option<u32>,
    #[serde(default)]
    byte_fallback: Option<bool>,
}

#[derive(Deserialize)]
struct HfWordPieceModel {
    vocab: HashMap<String, u32>,
    #[serde(default)]
    unk_token: Option<String>,
    #[serde(default)]
    continuing_subword_prefix: Option<String>,
    #[serde(default)]
    max_input_chars_per_word: Option<usize>,
}

#[derive(Default)]
struct PostProcessorInfo {
    bos_id: Option<TokenId>,
    eos_id: Option<TokenId>,
    eog_ids: Vec<TokenId>,
    add_bos: Option<bool>,
    add_eos: Option<bool>,
}

struct ParsedTokenizerConfig {
    bos_token: Option<String>,
    cls_token: Option<String>,
    eos_token: Option<String>,
    sep_token: Option<String>,
    unk_token: Option<String>,
    pad_token: Option<String>,
    add_bos_token: Option<bool>,
    add_eos_token: Option<bool>,
    added_tokens_decoder: Vec<HfAddedToken>,
    additional_special_tokens: Vec<String>,
}

fn parse_config_token_text(val: Option<&Value>, label: &str) -> Result<Option<String>> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok((!s.is_empty()).then(|| s.clone())),
        Some(Value::Object(map)) => match map.get("content") {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok((!s.is_empty()).then(|| s.clone())),
            Some(_) => Err(Error::InvalidFormat(format!(
                "tokenizer_config.json {label}.content must be a string"
            ))),
        },
        Some(_) => Err(Error::InvalidFormat(format!(
            "tokenizer_config.json {label} must be a string, object, or null"
        ))),
    }
}

fn parse_tokenizer_config(bytes: &[u8]) -> Result<ParsedTokenizerConfig> {
    let val: Value = serde_json::from_slice(bytes)
        .map_err(|e| Error::InvalidFormat(format!("failed to parse tokenizer_config.json: {e}")))?;
    let obj = val.as_object().ok_or_else(|| {
        Error::InvalidFormat("tokenizer_config.json root must be a JSON object".to_owned())
    })?;

    let mut added_tokens_decoder = Vec::new();
    if let Some(decoder_val) = obj.get("added_tokens_decoder").filter(|v| !v.is_null()) {
        let map = decoder_val.as_object().ok_or_else(|| {
            Error::InvalidFormat(
                "tokenizer_config.json added_tokens_decoder must be an object".to_owned(),
            )
        })?;
        for (raw_id, entry_val) in map {
            let id = raw_id.parse::<u32>().map_err(|_| {
                Error::InvalidFormat(format!(
                    "tokenizer_config.json added_tokens_decoder key {raw_id:?} is not a u32"
                ))
            })?;
            let content = required_str(
                entry_val,
                "content",
                "tokenizer_config.json added_tokens_decoder entry",
            )?;
            let single_word = parse_bool_or_default(
                entry_val.get("single_word"),
                false,
                "added_tokens_decoder single_word",
            )?;
            let lstrip = parse_bool_or_default(
                entry_val.get("lstrip"),
                false,
                "added_tokens_decoder lstrip",
            )?;
            let rstrip = parse_bool_or_default(
                entry_val.get("rstrip"),
                false,
                "added_tokens_decoder rstrip",
            )?;
            let normalized = parse_bool_or_default(
                entry_val.get("normalized"),
                false,
                "added_tokens_decoder normalized",
            )?;
            let special = parse_bool_or_default(
                entry_val.get("special"),
                false,
                "added_tokens_decoder special",
            )?;
            added_tokens_decoder.push(HfAddedToken {
                id,
                content: content.to_owned(),
                single_word,
                lstrip,
                rstrip,
                normalized,
                special,
            });
        }
        added_tokens_decoder.sort_by_key(|tok| tok.id);
    }

    let mut additional_special_tokens = Vec::new();
    if let Some(extra_val) = obj
        .get("additional_special_tokens")
        .filter(|v| !v.is_null())
    {
        let arr = extra_val.as_array().ok_or_else(|| {
            Error::InvalidFormat(
                "tokenizer_config.json additional_special_tokens must be an array".to_owned(),
            )
        })?;
        for item in arr {
            if let Some(text) = parse_config_token_text(Some(item), "additional_special_tokens")? {
                additional_special_tokens.push(text);
            }
        }
    }

    Ok(ParsedTokenizerConfig {
        bos_token: parse_config_token_text(obj.get("bos_token"), "bos_token")?,
        cls_token: parse_config_token_text(obj.get("cls_token"), "cls_token")?,
        eos_token: parse_config_token_text(obj.get("eos_token"), "eos_token")?,
        sep_token: parse_config_token_text(obj.get("sep_token"), "sep_token")?,
        unk_token: parse_config_token_text(obj.get("unk_token"), "unk_token")?,
        pad_token: parse_config_token_text(obj.get("pad_token"), "pad_token")?,
        add_bos_token: parse_opt_bool(obj.get("add_bos_token"), "add_bos_token")?,
        add_eos_token: parse_opt_bool(obj.get("add_eos_token"), "add_eos_token")?,
        added_tokens_decoder,
        additional_special_tokens,
    })
}

fn merge_config_added_tokens(added_tokens: &mut Vec<HfAddedToken>, from_config: &[HfAddedToken]) {
    if from_config.is_empty() {
        return;
    }
    let existing_ids: HashSet<u32> = added_tokens.iter().map(|tok| tok.id).collect();
    for tok in from_config {
        if !existing_ids.contains(&tok.id) {
            added_tokens.push(HfAddedToken {
                id: tok.id,
                content: tok.content.clone(),
                single_word: tok.single_word,
                lstrip: tok.lstrip,
                rstrip: tok.rstrip,
                normalized: tok.normalized,
                special: tok.special,
            });
        }
    }
}

fn parse_model(val: &Value, added_tokens: &[HfAddedToken]) -> Result<(Model, Option<TokenId>)> {
    let model_type = match val.get("type").and_then(Value::as_str) {
        Some(ty) => ty,
        None if val.get("vocab").is_some_and(Value::is_object) && val.get("merges").is_some() => {
            "BPE"
        }
        None if val.get("vocab").is_some_and(Value::is_object)
            && (val.get("continuing_subword_prefix").is_some()
                || val.get("max_input_chars_per_word").is_some()) =>
        {
            "WordPiece"
        }
        None if val.get("vocab").is_some_and(Value::is_array) => "Unigram",
        None => {
            return Err(Error::InvalidFormat(
                "HF tokenizer model is missing a recognizable \"type\" field".to_owned(),
            ));
        }
    };

    match model_type {
        "BPE" => parse_bpe_model(val, added_tokens),
        "Unigram" => parse_unigram_model(val, added_tokens),
        "WordPiece" => parse_wordpiece_model(val, added_tokens),
        other => Err(Error::Unsupported(format!(
            "unsupported HF tokenizer model type {other:?}"
        ))),
    }
}

fn build_vocab_from_map(
    raw_vocab: &HashMap<String, u32>,
    added_tokens: &[HfAddedToken],
    unk_token: Option<&str>,
    model_label: &str,
) -> Result<(Vocab, Option<TokenId>)> {
    let max_id = raw_vocab
        .values()
        .copied()
        .chain(added_tokens.iter().map(|t| t.id))
        .max();
    let Some(max_id) = max_id else {
        return Err(Error::InvalidFormat(format!(
            "HF {model_label} model vocabulary must not be empty"
        )));
    };

    let vocab_len = usize::try_from(max_id)
        .ok()
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| {
            Error::InvalidFormat(format!("HF {model_label} vocabulary size overflow"))
        })?;
    if vocab_len > MAX_JSON_VOCAB_SIZE {
        return Err(Error::InvalidFormat(format!(
            "HF {model_label} vocabulary size ({vocab_len}) exceeds limit ({MAX_JSON_VOCAB_SIZE})"
        )));
    }

    let mut pieces = vec![String::new(); vocab_len];
    let mut kinds = vec![TokenKind::Unused; vocab_len];

    for (piece, id) in raw_vocab {
        let idx = usize::try_from(*id)
            .map_err(|_| Error::InvalidFormat(format!("token id {id} does not fit in usize")))?;
        pieces[idx].clone_from(piece);
        kinds[idx] = if parse_hex_byte_token(piece).is_some() {
            TokenKind::Byte
        } else {
            TokenKind::Normal
        };
    }

    let mut added_by_id: HashMap<u32, &HfAddedToken> = HashMap::with_capacity(added_tokens.len());
    for tok in added_tokens {
        let idx = usize::try_from(tok.id).map_err(|_| {
            Error::InvalidFormat(format!("added token id {} does not fit in usize", tok.id))
        })?;
        pieces[idx].clone_from(&tok.content);
        kinds[idx] = if tok.special {
            TokenKind::Control
        } else {
            TokenKind::UserDefined
        };
        added_by_id.insert(tok.id, tok);
    }

    if let Some(&id) = unk_token.and_then(|u| raw_vocab.get(u)) {
        let idx = usize::try_from(id).map_err(|_| {
            Error::InvalidFormat(format!("unk token id {id} does not fit in usize"))
        })?;
        kinds[idx] = TokenKind::Unknown;
    }

    let mut vb = Vocab::builder();
    for (piece, kind) in pieces.into_iter().zip(kinds) {
        let id = vb.add_token(piece, kind, None)?;
        if let Some(tok) = added_by_id.get(&id.as_u32()) {
            vb.add_special_token(
                SpecialToken::new(id, tok.content.as_str(), tok.special)
                    .with_lstrip(tok.lstrip)
                    .with_rstrip(tok.rstrip)
                    .with_single_word(tok.single_word)
                    .with_normalized(tok.normalized),
            )?;
        }
    }
    let vocab = vb.build()?;
    let unk_id = unk_token.and_then(|piece| vocab.id(piece));
    Ok((vocab, unk_id))
}

fn parse_bpe_model(val: &Value, added_tokens: &[HfAddedToken]) -> Result<(Model, Option<TokenId>)> {
    let raw: HfBpeModel = serde_json::from_value(val.clone())
        .map_err(|e| Error::InvalidFormat(format!("invalid HF BPE model: {e}")))?;

    let (vocab, unk_id) =
        build_vocab_from_map(&raw.vocab, added_tokens, raw.unk_token.as_deref(), "BPE")?;

    let mut merge_pairs: Vec<(String, String)> = Vec::with_capacity(raw.merges.len());
    for merge in raw.merges {
        match merge {
            HfMerge::Line(line) => {
                if let Some((l, r)) = line.split_once(' ') {
                    merge_pairs.push((l.to_owned(), r.to_owned()));
                }
            }
            HfMerge::Pair([l, r]) => merge_pairs.push((l, r)),
        }
    }

    let cfg = BpeConfig::new()
        .with_ignore_merges(raw.ignore_merges.unwrap_or(false))
        .with_byte_fallback(raw.byte_fallback.unwrap_or(false))
        .with_unk_token(unk_id)
        .with_fuse_unk(raw.fuse_unk.unwrap_or(false));

    let model = BpeModel::new(vocab, &merge_pairs, cfg)?;
    Ok((Model::Bpe(model), unk_id))
}

fn parse_wordpiece_model(
    val: &Value,
    added_tokens: &[HfAddedToken],
) -> Result<(Model, Option<TokenId>)> {
    let raw: HfWordPieceModel = serde_json::from_value(val.clone())
        .map_err(|e| Error::InvalidFormat(format!("invalid HF WordPiece model: {e}")))?;

    let unk_str = raw.unk_token.as_deref().or(Some("[UNK]"));
    let (vocab, unk_id) = build_vocab_from_map(&raw.vocab, added_tokens, unk_str, "WordPiece")?;

    let mut cfg = WordPieceConfig::new().with_unk_token(unk_id);
    if let Some(prefix) = raw.continuing_subword_prefix {
        cfg = cfg.with_continuing_subword_prefix(prefix);
    }
    if let Some(max_chars) = raw.max_input_chars_per_word {
        cfg = cfg.with_max_input_chars_per_word(max_chars);
    }

    let model = WordPieceModel::new(vocab, cfg)?;
    Ok((Model::WordPiece(model), unk_id))
}

fn parse_unigram_model(
    val: &Value,
    added_tokens: &[HfAddedToken],
) -> Result<(Model, Option<TokenId>)> {
    let raw: HfUnigramModel = serde_json::from_value(val.clone())
        .map_err(|e| Error::InvalidFormat(format!("invalid HF Unigram model: {e}")))?;

    if raw.vocab.is_empty() && added_tokens.is_empty() {
        return Err(Error::InvalidFormat(
            "HF Unigram model vocabulary must not be empty".to_owned(),
        ));
    }

    let max_added = added_tokens
        .iter()
        .map(|t| usize::try_from(t.id).unwrap_or(usize::MAX))
        .max()
        .map_or(0, |m| m.saturating_add(1));
    let vocab_len = raw.vocab.len().max(max_added);
    if vocab_len > MAX_JSON_VOCAB_SIZE {
        return Err(Error::InvalidFormat(format!(
            "HF Unigram vocabulary size ({vocab_len}) exceeds limit ({MAX_JSON_VOCAB_SIZE})"
        )));
    }

    let mut pieces = vec![String::new(); vocab_len];
    let mut scores: Vec<Option<f32>> = vec![None; vocab_len];
    let mut kinds = vec![TokenKind::Unused; vocab_len];

    for (idx, (piece, score)) in raw.vocab.into_iter().enumerate() {
        let score_f32 = score as f32;
        if !score_f32.is_finite() {
            return Err(Error::InvalidFormat(format!(
                "HF Unigram token {idx} score must be finite"
            )));
        }
        kinds[idx] = if parse_hex_byte_token(&piece).is_some() {
            TokenKind::Byte
        } else {
            TokenKind::Normal
        };
        pieces[idx] = piece;
        scores[idx] = Some(score_f32);
    }

    let mut added_by_id: HashMap<u32, &HfAddedToken> = HashMap::with_capacity(added_tokens.len());
    for tok in added_tokens {
        let idx = usize::try_from(tok.id).map_err(|_| {
            Error::InvalidFormat(format!("added token id {} does not fit in usize", tok.id))
        })?;
        pieces[idx].clone_from(&tok.content);
        kinds[idx] = if tok.special {
            TokenKind::Control
        } else {
            TokenKind::UserDefined
        };
        added_by_id.insert(tok.id, tok);
    }

    let unk_id = raw.unk_id.map(TokenId::new);
    if let Some(id) = unk_id {
        let idx = id.try_as_usize()?;
        if idx >= vocab_len {
            return Err(Error::UnknownTokenId(id.as_u32()));
        }
        kinds[idx] = TokenKind::Unknown;
    }

    let mut vb = Vocab::builder();
    for ((piece, kind), score) in pieces.into_iter().zip(kinds).zip(scores) {
        let id = vb.add_token(piece, kind, score)?;
        if let Some(tok) = added_by_id.get(&id.as_u32()) {
            vb.add_special_token(
                SpecialToken::new(id, tok.content.as_str(), tok.special)
                    .with_lstrip(tok.lstrip)
                    .with_rstrip(tok.rstrip)
                    .with_single_word(tok.single_word)
                    .with_normalized(tok.normalized),
            )?;
        }
    }
    let vocab = vb.build()?;

    let cfg = UnigramConfig::new()
        .with_byte_fallback(raw.byte_fallback.unwrap_or(false))
        .with_unk_token(unk_id)
        .with_fuse_unk(true);

    let model = UnigramModel::new(vocab, cfg)?;
    Ok((Model::Unigram(model), unk_id))
}

fn parse_normalizer(val: &Value) -> Result<Normalizer> {
    if val.is_null() {
        return Ok(Normalizer::Identity);
    }
    let ty = required_str(val, "type", "normalizer")?;
    match ty {
        "NFC" => Ok(Normalizer::Nfc),
        "NFKC" => Ok(Normalizer::Nfkc),
        "Replace" => {
            let content = required_str(val, "content", "Replace normalizer")?;
            let pattern = val.get("pattern").ok_or_else(|| {
                Error::InvalidFormat("Replace normalizer missing \"pattern\"".to_owned())
            })?;
            if let Some(lit) = pattern.get("String").and_then(Value::as_str) {
                Ok(Normalizer::replace_literal(lit, content))
            } else if let Some(re) = pattern.get("Regex").and_then(Value::as_str) {
                Normalizer::replace_regex(re, content)
            } else {
                Err(Error::InvalidFormat(
                    "Replace normalizer pattern must be {\"String\": ...} or {\"Regex\": ...}"
                        .to_owned(),
                ))
            }
        }
        "Prepend" => {
            let prepend = required_str(val, "prepend", "Prepend normalizer")?;
            Ok(Normalizer::prepend(prepend))
        }
        "Strip" => {
            let left =
                parse_bool_or_default(val.get("strip_left"), true, "Strip normalizer strip_left")?;
            let right = parse_bool_or_default(
                val.get("strip_right"),
                true,
                "Strip normalizer strip_right",
            )?;
            Ok(Normalizer::strip(left, right))
        }
        "BertNormalizer" => {
            let clean_text =
                parse_bool_or_default(val.get("clean_text"), true, "BertNormalizer clean_text")?;
            let handle_chinese_chars = parse_bool_or_default(
                val.get("handle_chinese_chars"),
                true,
                "BertNormalizer handle_chinese_chars",
            )?;
            let strip_accents =
                parse_opt_bool(val.get("strip_accents"), "BertNormalizer strip_accents")?;
            let lowercase =
                parse_bool_or_default(val.get("lowercase"), true, "BertNormalizer lowercase")?;
            Ok(Normalizer::bert(
                clean_text,
                handle_chinese_chars,
                strip_accents,
                lowercase,
            ))
        }
        "Sequence" => {
            let items = required_array(val, "normalizers", "Sequence normalizer")?;
            let mut steps = Vec::with_capacity(items.len());
            for item in items {
                steps.push(parse_normalizer(item)?);
            }
            Ok(Normalizer::sequence(steps))
        }
        other => Err(Error::Unsupported(format!(
            "unsupported HF normalizer type {other:?}"
        ))),
    }
}

fn parse_pre_tokenizer(val: &Value) -> Result<PreTokenizer> {
    let ty = required_str(val, "type", "pre_tokenizer")?;
    match ty {
        "ByteLevel" => {
            let add_prefix_space = val
                .get("add_prefix_space")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let use_regex = val
                .get("use_regex")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            Ok(PreTokenizer::byte_level(add_prefix_space, use_regex))
        }
        "Split" => {
            let pattern = val.get("pattern").ok_or_else(|| {
                Error::InvalidFormat("Split pre_tokenizer missing \"pattern\"".to_owned())
            })?;
            let regex_str = if let Some(re) = pattern.get("Regex").and_then(Value::as_str) {
                re.to_owned()
            } else if let Some(lit) = pattern.get("String").and_then(Value::as_str) {
                escape_regex_literal(lit)
            } else {
                return Err(Error::InvalidFormat(
                    "Split pre_tokenizer pattern must be {\"String\": ...} or {\"Regex\": ...}"
                        .to_owned(),
                ));
            };
            let behavior_str = required_str(val, "behavior", "Split pre_tokenizer")?;
            let behavior = parse_split_behavior(behavior_str)?;
            let invert = val.get("invert").and_then(Value::as_bool).unwrap_or(false);
            PreTokenizer::split(&regex_str, behavior, invert)
        }
        "Metaspace" => {
            let replacement = parse_single_char_or_default(
                val.get("replacement"),
                DEFAULT_METASPACE_REPLACEMENT,
                "Metaspace pre_tokenizer replacement",
            )?;
            let prepend_scheme = parse_prepend_scheme(val)?;
            let split = val.get("split").and_then(Value::as_bool).unwrap_or(true);
            Ok(PreTokenizer::metaspace(replacement, prepend_scheme, split))
        }
        "Digits" => {
            let individual_digits = val
                .get("individual_digits")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            Ok(PreTokenizer::digits(individual_digits))
        }
        "BertPreTokenizer" => Ok(PreTokenizer::Bert),
        "Sequence" => {
            let items = required_array(val, "pretokenizers", "Sequence pre_tokenizer")?;
            let mut steps = Vec::with_capacity(items.len());
            for item in items {
                steps.push(parse_pre_tokenizer(item)?);
            }
            Ok(PreTokenizer::sequence(steps))
        }
        other => Err(Error::Unsupported(format!(
            "unsupported HF pre_tokenizer type {other:?}"
        ))),
    }
}

fn parse_decoder(val: &Value) -> Result<Decoder> {
    if val.is_null() {
        return Ok(Decoder::Sequence(Vec::new()));
    }
    let ty = required_str(val, "type", "decoder")?;
    match ty {
        "ByteLevel" => Ok(Decoder::ByteLevel),
        "ByteFallback" => Ok(Decoder::ByteFallback),
        "Fuse" => Ok(Decoder::Fuse),
        "Replace" => {
            let content = required_str(val, "content", "Replace decoder")?;
            let pattern = val.get("pattern").ok_or_else(|| {
                Error::InvalidFormat("Replace decoder missing \"pattern\"".to_owned())
            })?;
            if let Some(lit) = pattern.get("String").and_then(Value::as_str) {
                Ok(Decoder::replace_literal(lit, content))
            } else if let Some(re) = pattern.get("Regex").and_then(Value::as_str) {
                Decoder::replace_regex(re, content)
            } else {
                Err(Error::InvalidFormat(
                    "Replace decoder pattern must be {\"String\": ...} or {\"Regex\": ...}"
                        .to_owned(),
                ))
            }
        }
        "Strip" => {
            let content =
                parse_single_char_or_default(val.get("content"), ' ', "Strip decoder content")?;
            let start = parse_usize_or_zero(val.get("start"), "Strip decoder start")?;
            let stop = parse_usize_or_zero(val.get("stop"), "Strip decoder stop")?;
            Ok(Decoder::strip(content, start, stop))
        }
        "Metaspace" => {
            let replacement = parse_single_char_or_default(
                val.get("replacement"),
                DEFAULT_METASPACE_REPLACEMENT,
                "Metaspace decoder replacement",
            )?;
            let prepend_scheme = parse_prepend_scheme(val)?;
            Ok(Decoder::metaspace(replacement, prepend_scheme))
        }
        "WordPiece" => {
            let prefix = match val.get("prefix") {
                None | Some(Value::Null) => "##",
                Some(Value::String(s)) => s.as_str(),
                Some(_) => {
                    return Err(Error::InvalidFormat(
                        "WordPiece decoder \"prefix\" must be a string".to_owned(),
                    ));
                }
            };
            let cleanup =
                parse_bool_or_default(val.get("cleanup"), true, "WordPiece decoder cleanup")?;
            Ok(Decoder::word_piece(prefix, cleanup))
        }
        "Sequence" => {
            let items = required_array(val, "decoders", "Sequence decoder")?;
            let mut steps = Vec::with_capacity(items.len());
            for item in items {
                steps.push(parse_decoder(item)?);
            }
            Ok(Decoder::sequence(steps))
        }
        other => Err(Error::Unsupported(format!(
            "unsupported HF decoder type {other:?}"
        ))),
    }
}

fn parse_post_processor(val: &Value) -> Result<PostProcessorInfo> {
    if val.is_null() {
        return Ok(PostProcessorInfo::default());
    }
    let ty = required_str(val, "type", "post_processor")?;
    match ty {
        "ByteLevel" => Ok(PostProcessorInfo::default()),
        "TemplateProcessing" => parse_template_processing(val),
        "BertProcessing" | "RobertaProcessing" => parse_bert_processing(val, ty),
        "Sequence" => {
            let items = required_array(val, "processors", "Sequence post_processor")?;
            let mut merged = PostProcessorInfo::default();
            for item in items {
                let info = parse_post_processor(item)?;
                if info.bos_id.is_some() {
                    merged.bos_id = info.bos_id;
                }
                if info.add_bos.is_some() {
                    merged.add_bos = info.add_bos;
                }
                if info.eos_id.is_some() {
                    merged.eos_id = info.eos_id;
                }
                if info.add_eos.is_some() {
                    merged.add_eos = info.add_eos;
                }
                merged.eog_ids.extend(info.eog_ids);
            }
            Ok(merged)
        }
        other => Err(Error::Unsupported(format!(
            "unsupported HF post_processor type {other:?}"
        ))),
    }
}

fn parse_template_processing(val: &Value) -> Result<PostProcessorInfo> {
    let single = required_array(val, "single", "TemplateProcessing post_processor")?;
    let special_map = val
        .get("special_tokens")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            Error::InvalidFormat(
                "TemplateProcessing post_processor missing \"special_tokens\" object".to_owned(),
            )
        })?;

    let lookup_special = |name: &str| -> Result<TokenId> {
        let entry = special_map.get(name).ok_or_else(|| {
            Error::InvalidFormat(format!(
                "TemplateProcessing references unknown special token {name:?}"
            ))
        })?;
        let ids = required_array(entry, "ids", "TemplateProcessing special_tokens entry")?;
        let raw = ids.first().and_then(Value::as_u64).ok_or_else(|| {
            Error::InvalidFormat(format!(
                "TemplateProcessing special token {name:?} has no numeric id"
            ))
        })?;
        let id_u32 = u32::try_from(raw).map_err(|_| {
            Error::InvalidFormat(format!(
                "TemplateProcessing special token {name:?} id {raw} exceeds u32::MAX"
            ))
        })?;
        Ok(TokenId::new(id_u32))
    };

    let mut info = PostProcessorInfo::default();
    let mut seen_sequence = false;

    for piece in single {
        if piece.get("Sequence").is_some() {
            seen_sequence = true;
        } else if let Some(sp) = piece.get("SpecialToken") {
            let name = required_str(sp, "id", "TemplateProcessing SpecialToken")?;
            let id = lookup_special(name)?;
            if !seen_sequence && info.bos_id.is_none() {
                info.bos_id = Some(id);
                info.add_bos = Some(true);
            } else if seen_sequence {
                info.eos_id = Some(id);
                info.add_eos = Some(true);
                info.eog_ids.push(id);
            }
        }
    }

    Ok(info)
}

fn parse_bert_processing(val: &Value, proc_type: &str) -> Result<PostProcessorInfo> {
    let parse_pair = |field: &str| -> Result<TokenId> {
        let arr = required_array(val, field, &format!("{proc_type} post_processor"))?;
        let raw = arr.get(1).and_then(Value::as_u64).ok_or_else(|| {
            Error::InvalidFormat(format!("{proc_type} {field:?} must be [token, id]"))
        })?;
        let id_u32 = u32::try_from(raw).map_err(|_| {
            Error::InvalidFormat(format!("{proc_type} {field:?} id {raw} exceeds u32::MAX"))
        })?;
        Ok(TokenId::new(id_u32))
    };

    let cls_id = parse_pair("cls")?;
    let sep_id = parse_pair("sep")?;
    Ok(PostProcessorInfo {
        bos_id: Some(cls_id),
        eos_id: Some(sep_id),
        eog_ids: vec![sep_id],
        add_bos: Some(true),
        add_eos: Some(true),
    })
}

fn parse_split_behavior(s: &str) -> Result<SplitBehavior> {
    match s {
        "Isolated" => Ok(SplitBehavior::Isolated),
        "Removed" => Ok(SplitBehavior::Removed),
        "MergedWithPrevious" => Ok(SplitBehavior::MergedWithPrevious),
        "MergedWithNext" => Ok(SplitBehavior::MergedWithNext),
        "Contiguous" => Ok(SplitBehavior::Contiguous),
        other => Err(Error::InvalidFormat(format!(
            "invalid Split behavior {other:?}"
        ))),
    }
}

fn parse_prepend_scheme(val: &Value) -> Result<PrependScheme> {
    if let Some(scheme) = val.get("prepend_scheme").and_then(Value::as_str) {
        return match scheme {
            "always" => Ok(PrependScheme::Always),
            "first" => Ok(PrependScheme::First),
            "never" => Ok(PrependScheme::Never),
            other => Err(Error::InvalidFormat(format!(
                "invalid Metaspace prepend_scheme {other:?}"
            ))),
        };
    }
    // Legacy HuggingFace tokenizer.json files use boolean `add_prefix_space`.
    match val.get("add_prefix_space").and_then(Value::as_bool) {
        Some(true) | None => Ok(PrependScheme::Always),
        Some(false) => Ok(PrependScheme::Never),
    }
}

fn parse_single_char_or_default(val: Option<&Value>, default: char, label: &str) -> Result<char> {
    let Some(v) = val else {
        return Ok(default);
    };
    if v.is_null() {
        return Ok(default);
    }
    let s = v.as_str().ok_or_else(|| {
        Error::InvalidFormat(format!("{label} must be a single-character string"))
    })?;
    let mut chars = s.chars();
    let Some(ch) = chars.next() else {
        return Err(Error::InvalidFormat(format!("{label} must not be empty")));
    };
    if chars.next().is_some() {
        return Err(Error::InvalidFormat(format!(
            "{label} must be a single character, got {s:?}"
        )));
    }
    Ok(ch)
}

fn parse_usize_or_zero(val: Option<&Value>, label: &str) -> Result<usize> {
    let Some(v) = val else {
        return Ok(0);
    };
    if v.is_null() {
        return Ok(0);
    }
    let raw = v
        .as_u64()
        .ok_or_else(|| Error::InvalidFormat(format!("{label} must be a non-negative integer")))?;
    usize::try_from(raw)
        .map_err(|_| Error::InvalidFormat(format!("{label} value {raw} exceeds usize")))
}

fn parse_bool_or_default(val: Option<&Value>, default: bool, label: &str) -> Result<bool> {
    match val {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(_) => Err(Error::InvalidFormat(format!("{label} must be a boolean"))),
    }
}

fn parse_opt_bool(val: Option<&Value>, label: &str) -> Result<Option<bool>> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(flag)) => Ok(Some(*flag)),
        Some(_) => Err(Error::InvalidFormat(format!(
            "{label} must be a boolean or null"
        ))),
    }
}

fn required_str<'a>(val: &'a Value, field: &str, context: &str) -> Result<&'a str> {
    val.get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} missing string field {field:?}")))
}

fn required_array<'a>(val: &'a Value, field: &str, context: &str) -> Result<&'a [Value]> {
    val.get(field)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} missing array field {field:?}")))
}

fn escape_regex_literal(literal: &str) -> String {
    let mut escaped = String::with_capacity(literal.len());
    for ch in literal.chars() {
        if matches!(
            ch,
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '|' | '[' | ']' | '{' | '}' | '^' | '$'
        ) {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    escaped
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DecoderRoute;
    use crate::byte_to_char;
    use serde_json::json;

    fn byte_level_vocab_json() -> serde_json::Map<String, Value> {
        let mut map = serde_json::Map::new();
        for b in 0u8..=255 {
            map.insert(byte_to_char(b).to_string(), json!(b));
        }
        map
    }

    #[test]
    fn hf_json_bpe_byte_level_with_template_processing_and_added_tokens() {
        let mut vocab = byte_level_vocab_json();
        vocab.insert("he".to_owned(), json!(256));
        vocab.insert("ll".to_owned(), json!(257));
        vocab.insert("llo".to_owned(), json!(258));
        vocab.insert("hello".to_owned(), json!(259));

        let payload = json!({
            "version": "1.0",
            "added_tokens": [
                {
                    "id": 260,
                    "content": "<|bos|>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                },
                {
                    "id": 261,
                    "content": "<|eos|>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                },
                {
                    "id": 262,
                    "content": "<tag>",
                    "single_word": true,
                    "lstrip": true,
                    "rstrip": true,
                    "normalized": false,
                    "special": false
                }
            ],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "use_regex": true
            },
            "post_processor": {
                "type": "Sequence",
                "processors": [
                    {
                        "type": "TemplateProcessing",
                        "single": [
                            {"SpecialToken": {"id": "<|bos|>", "type_id": 0}},
                            {"Sequence": {"id": "A", "type_id": 0}},
                            {"SpecialToken": {"id": "<|eos|>", "type_id": 0}}
                        ],
                        "special_tokens": {
                            "<|bos|>": {"id": "<|bos|>", "ids": [260], "tokens": ["<|bos|>"]},
                            "<|eos|>": {"id": "<|eos|>", "ids": [261], "tokens": ["<|eos|>"]}
                        }
                    },
                    {
                        "type": "ByteLevel",
                        "trim_offsets": false
                    }
                ]
            },
            "decoder": {
                "type": "ByteLevel"
            },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": [
                    "h e",
                    ["l", "l"],
                    ["ll", "o"],
                    "he llo"
                ]
            }
        });

        let bytes = serde_json::to_vec(&payload).unwrap();
        let tok = Tokenizer::from_hf_json(&bytes).unwrap();
        assert_eq!(tok.bos_id(), Some(TokenId::new(260)));
        assert_eq!(tok.eos_id(), Some(TokenId::new(261)));
        assert!(tok.add_bos());
        assert!(tok.add_eos());
        assert!(tok.is_eog(TokenId::new(261)));
        assert_eq!(tok.decoder_route().unwrap(), DecoderRoute::ByteLevel);

        let ids = tok.encode("  <tag>  hello", true).unwrap();
        assert_eq!(
            ids,
            vec![
                TokenId::new(260),
                TokenId::new(262),
                TokenId::new(259),
                TokenId::new(261),
            ]
        );
        assert_eq!(tok.decode(&ids, true).unwrap(), "<tag>hello");
    }

    #[test]
    fn hf_json_spm_bpe_with_metaspace_and_byte_fallback() {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<unk>".to_owned(), json!(0));
        for b in 0u8..=255 {
            vocab.insert(format!("<0x{b:02X}>"), json!(u32::from(b) + 1));
        }
        vocab.insert("▁".to_owned(), json!(257));
        vocab.insert("h".to_owned(), json!(258));
        vocab.insert("i".to_owned(), json!(259));
        vocab.insert("▁h".to_owned(), json!(260));
        vocab.insert("▁hi".to_owned(), json!(261));

        let payload = json!({
            "added_tokens": [],
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    {"type": "Prepend", "prepend": "▁"},
                    {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
                ]
            },
            "pre_tokenizer": null,
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0}
                ]
            },
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "byte_fallback": true,
                "fuse_unk": true,
                "vocab": vocab,
                "merges": ["▁ h", "▁h i"]
            }
        });

        let bytes = serde_json::to_vec(&payload).unwrap();
        let tok = Tokenizer::from_hf_json(&bytes).unwrap();
        assert_eq!(tok.decoder_route().unwrap(), DecoderRoute::ByteFallback);

        let ids = tok.encode("hi!", false).unwrap();
        assert_eq!(ids[0], TokenId::new(261));
        assert_eq!(tok.decode(&ids, true).unwrap(), "hi!");
    }

    #[test]
    fn hf_json_unigram_with_normalized_added_token() {
        let payload = json!({
            "added_tokens": [
                {
                    "id": 4,
                    "content": "cafe\u{00e9}",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": true,
                    "special": false
                }
            ],
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {
                "type": "Metaspace",
                "replacement": "▁",
                "prepend_scheme": "never",
                "split": false
            },
            "decoder": {
                "type": "Metaspace",
                "replacement": "▁",
                "prepend_scheme": "never"
            },
            "model": {
                "type": "Unigram",
                "unk_id": 0,
                "byte_fallback": false,
                "vocab": [
                    ["<unk>", 0.0],
                    ["▁", -4.0],
                    ["a", -2.0],
                    ["b", -2.0]
                ]
            }
        });

        let bytes = serde_json::to_vec(&payload).unwrap();
        let tok = Tokenizer::from_hf_json(&bytes).unwrap();
        // Decomposed "cafe\u{0065}\u{0301}" normalizes via NFC to "cafe\u{00e9}" and matches
        // normalized added token 4.
        let ids = tok.encode("cafe\u{0065}\u{0301}a", false).unwrap();
        assert_eq!(ids, vec![TokenId::new(4), TokenId::new(2)]);
        assert_eq!(tok.decode(&ids, true).unwrap(), "cafe\u{00e9}a");
    }

    #[test]
    fn hf_json_wordpiece_with_bert_pipeline_and_bert_processing() {
        let payload = json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "[PAD]", "special": true},
                {"id": 100, "content": "[UNK]", "special": true},
                {"id": 101, "content": "[CLS]", "special": true},
                {"id": 102, "content": "[SEP]", "special": true}
            ],
            "normalizer": {
                "type": "BertNormalizer",
                "clean_text": true,
                "handle_chinese_chars": true,
                "strip_accents": null,
                "lowercase": true
            },
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "post_processor": {
                "type": "BertProcessing",
                "sep": ["[SEP]", 102],
                "cls": ["[CLS]", 101]
            },
            "decoder": {
                "type": "WordPiece",
                "prefix": "##",
                "cleanup": true
            },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 12,
                "vocab": {
                    "[PAD]": 0,
                    "[UNK]": 100,
                    "[CLS]": 101,
                    "[SEP]": 102,
                    "un": 200,
                    "##aff": 201,
                    "##able": 202,
                    "ap": 203,
                    "##fel": 204,
                    "我": 205,
                    "!": 206
                }
            }
        });

        let tok = Tokenizer::from_hf_json(&serde_json::to_vec(&payload).unwrap()).unwrap();
        assert_eq!(tok.bos_id(), Some(TokenId::new(101)));
        assert_eq!(tok.eos_id(), Some(TokenId::new(102)));
        assert_eq!(tok.unk_id(), Some(TokenId::new(100)));
        assert!(tok.add_bos());
        assert!(tok.add_eos());

        let ids = tok.encode("Äpfel unaffable 我!", true).unwrap();
        assert_eq!(
            ids,
            vec![
                TokenId::new(101),
                TokenId::new(203),
                TokenId::new(204),
                TokenId::new(200),
                TokenId::new(201),
                TokenId::new(202),
                TokenId::new(205),
                TokenId::new(206),
                TokenId::new(102),
            ]
        );
        assert_eq!(tok.decode(&ids, true).unwrap(), "apfel unaffable 我!");
    }

    #[test]
    fn hf_json_rejects_malformed_and_unsupported_inputs() {
        assert!(matches!(
            Tokenizer::from_hf_json(b"{not json"),
            Err(Error::InvalidFormat(_))
        ));

        let unknown_model = json!({
            "model": {
                "type": "CustomModel",
                "vocab": {"[UNK]": 0}
            }
        });
        assert!(matches!(
            Tokenizer::from_hf_json(&serde_json::to_vec(&unknown_model).unwrap()),
            Err(Error::Unsupported(_))
        ));

        let bad_norm = json!({
            "normalizer": {"type": "CustomNormalizer"},
            "model": {
                "type": "BPE",
                "vocab": {"a": 0},
                "merges": []
            }
        });
        assert!(matches!(
            Tokenizer::from_hf_json(&serde_json::to_vec(&bad_norm).unwrap()),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn hf_file_loader_returns_io_error_on_missing_path() {
        let err =
            Tokenizer::from_hf_file(Path::new("/nonexistent/tknz/tokenizer.json")).unwrap_err();
        assert!(matches!(err, Error::Io { .. }));
    }

    #[test]
    fn hf_str_and_tokenizer_config_json_populate_special_ids_and_flags() {
        let mut vocab = byte_level_vocab_json();
        vocab.insert("h".to_owned(), json!(b'h'));
        vocab.insert("i".to_owned(), json!(b'i'));
        vocab.insert("hi".to_owned(), json!(256));
        vocab.insert("<|bos|>".to_owned(), json!(257));
        vocab.insert("<|im_end|>".to_owned(), json!(258));
        vocab.insert("<|pad|>".to_owned(), json!(259));
        vocab.insert("<|unk|>".to_owned(), json!(260));
        vocab.insert("<|extra|>".to_owned(), json!(261));

        let tok_json = json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 257, "content": "<|bos|>", "special": true},
                {"id": 261, "content": "<|extra|>", "special": false, "lstrip": true, "single_word": true}
            ],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
            "post_processor": {"type": "ByteLevel", "add_prefix_space": false},
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": ["h i"]
            }
        });
        let tok_str = serde_json::to_string(&tok_json).unwrap();
        let plain = Tokenizer::from_hf_str(&tok_str).unwrap();
        assert_eq!(plain.bos_id(), None);
        assert!(!plain.add_bos());

        let cfg_json = json!({
            "bos_token": "<|bos|>",
            "eos_token": {"content": "<|im_end|>"},
            "pad_token": "<|pad|>",
            "unk_token": "<|unk|>",
            "add_bos_token": true,
            "add_eos_token": true,
            "added_tokens_decoder": {
                "258": {"content": "<|im_end|>", "special": true},
                "262": {"content": "<|late_added|>", "special": false}
            },
            "additional_special_tokens": ["<|extra|>"]
        });
        let cfg_bytes = serde_json::to_vec(&cfg_json).unwrap();
        let tok =
            Tokenizer::from_hf_json_with_config(tok_str.as_bytes(), Some(&cfg_bytes)).unwrap();

        assert_eq!(tok.bos_id(), Some(TokenId::new(257)));
        assert_eq!(tok.eos_id(), Some(TokenId::new(258)));
        assert_eq!(tok.pad_id(), Some(TokenId::new(259)));
        assert_eq!(tok.unk_id(), Some(TokenId::new(260)));
        assert!(tok.add_bos());
        assert!(tok.add_eos());
        let extra_id = TokenId::new(261);
        assert!(tok.vocab().is_special(extra_id));
        let extra_meta = tok.vocab().special_token(extra_id).unwrap();
        assert!(extra_meta.lstrip);
        assert!(extra_meta.single_word);
        assert_eq!(tok.id_to_token(TokenId::new(262)), Some("<|late_added|>"));
        assert!(tok.vocab().is_user_defined(TokenId::new(262)));

        let ids = tok.encode_with_specials("<|late_added|>hi").unwrap();
        assert_eq!(
            ids,
            vec![
                TokenId::new(257),
                TokenId::new(262),
                TokenId::new(256),
                TokenId::new(258),
            ]
        );
        assert_eq!(tok.decode(&ids, true).unwrap(), "<|late_added|>hi");

        // Directory loader reads tokenizer.json + optional tokenizer_config.json, and handles
        // absent tokenizer_config.json cleanly.
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("tknz-hf-dir-test-{}-{unique}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("tokenizer.json"), tok_str.as_bytes()).unwrap();
        let from_dir_no_cfg = Tokenizer::from_hf_dir(&dir).unwrap();
        assert_eq!(from_dir_no_cfg.eos_id(), None);
        fs::write(dir.join("tokenizer_config.json"), &cfg_bytes).unwrap();
        let from_dir = Tokenizer::from_hf_dir(&dir).unwrap();
        assert_eq!(from_dir.eos_id(), Some(TokenId::new(258)));
        let _ = fs::remove_file(dir.join("tokenizer.json"));
        let _ = fs::remove_file(dir.join("tokenizer_config.json"));
        let _ = fs::remove_dir(&dir);

        // RobertaProcessing maps cls/sep boundary tokens and names itself on malformed config.
        let roberta_json = json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "<s>", "special": true},
                {"id": 2, "content": "</s>", "special": true}
            ],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
            "post_processor": {
                "type": "RobertaProcessing",
                "sep": ["</s>", 2],
                "cls": ["<s>", 0]
            },
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": {"<s>": 0, "a": 1, "</s>": 2},
                "merges": []
            }
        });
        let roberta = Tokenizer::from_hf_json(&serde_json::to_vec(&roberta_json).unwrap()).unwrap();
        assert_eq!(roberta.bos_id(), Some(TokenId::new(0)));
        assert_eq!(roberta.eos_id(), Some(TokenId::new(2)));
        assert_eq!(
            roberta.encode("a", true).unwrap(),
            vec![TokenId::new(0), TokenId::new(1), TokenId::new(2)]
        );

        let bad_roberta = json!({
            "post_processor": {
                "type": "RobertaProcessing",
                "cls": ["<s>"],
                "sep": ["</s>", 2]
            },
            "model": {"type": "BPE", "vocab": {"<s>": 0, "</s>": 2}, "merges": []}
        });
        let err = Tokenizer::from_hf_json(&serde_json::to_vec(&bad_roberta).unwrap()).unwrap_err();
        assert!(err.to_string().contains("RobertaProcessing"));
    }
}
