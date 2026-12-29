//! In-tree integration tests covering tricky GGUF and HuggingFace `tokenizer.json`
//! edge cases: BOS/EOS flags, special tokens embedded in text, streaming multibyte UTF-8,
//! byte fallback, empty/whitespace inputs, and BPE/SPM/Unigram round-trips.

use toks::BpeConfig;
use toks::BpeModel;
use toks::DecoderRoute;
use toks::GgufTokenizerMeta;
use toks::StreamConfig;
use toks::TokenId;
use toks::TokenKind;
use toks::Tokenizer;
use toks::Vocab;
use toks::byte_to_char;
use toks::check_sidecar_vocab;

fn build_gguf_gpt2_meta(add_bos: Option<bool>, add_eos: Option<bool>) -> GgufTokenizerMeta {
    let mut tokens = Vec::new();
    let mut types = Vec::new();
    for b in 0u8..=255 {
        tokens.push(byte_to_char(b).to_string());
        types.push(1);
    }
    for piece in [
        "he", "ll", "llo", "hello", "Ġw", "or", "ld", "Ġwor", "Ġworld", "Ġ",
    ] {
        tokens.push(piece.to_owned());
        types.push(1);
    }
    let bos = u32::try_from(tokens.len()).unwrap();
    tokens.push("<|bos|>".to_owned());
    types.push(3);
    let eos = u32::try_from(tokens.len()).unwrap();
    tokens.push("<|eos|>".to_owned());
    types.push(3);
    tokens.push("<think>".to_owned());
    types.push(4);
    tokens.push("<|im_start|>".to_owned());
    types.push(3);
    tokens.push("<|im_start|>system".to_owned());
    types.push(3);

    GgufTokenizerMeta {
        model: "gpt2".to_owned(),
        pre: Some("gpt-2".to_owned()),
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
        bos_token_id: Some(bos),
        eos_token_id: Some(eos),
        add_bos_token: add_bos,
        add_eos_token: add_eos,
        ..Default::default()
    }
}

fn build_gguf_spm_meta(
    add_space_prefix: Option<bool>,
    add_bos: Option<bool>,
    add_eos: Option<bool>,
) -> GgufTokenizerMeta {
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
        ("▁▁", -5.0),
        ("h", -10.0),
        ("i", -10.0),
        ("▁h", -2.0),
        ("▁hi", -1.0),
        ("w", -10.0),
        ("o", -10.0),
        ("r", -10.0),
        ("l", -10.0),
        ("d", -10.0),
        ("▁w", -3.0),
        ("▁wo", -2.5),
        ("▁wor", -2.0),
        ("▁worl", -1.5),
        ("▁world", -0.5),
        ("<tool>", 0.0),
    ] {
        let kind = if piece == "<tool>" { 4 } else { 1 };
        tokens.push(piece.to_owned());
        types.push(kind);
        scores.push(score);
    }

    GgufTokenizerMeta {
        model: "llama".to_owned(),
        tokens,
        scores: Some(scores),
        token_types: Some(types),
        bos_token_id: Some(1),
        eos_token_id: Some(2),
        unk_token_id: Some(0),
        add_bos_token: add_bos,
        add_eos_token: add_eos,
        add_space_prefix,
        ..Default::default()
    }
}

fn build_gguf_t5_meta(remove_extra_ws: Option<bool>) -> GgufTokenizerMeta {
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
        ("▁world", -1.1),
        ("a", -3.0),
        ("▁a", -1.5),
    ] {
        tokens.push(piece.to_owned());
        types.push(1);
        scores.push(score);
    }

    GgufTokenizerMeta {
        model: "t5".to_owned(),
        tokens,
        scores: Some(scores),
        token_types: Some(types),
        pad_token_id: Some(0),
        eos_token_id: Some(1),
        unk_token_id: Some(2),
        remove_extra_whitespaces: remove_extra_ws,
        ..Default::default()
    }
}

fn stream_per_token(tok: &Tokenizer, ids: &[TokenId], cfg: StreamConfig) -> String {
    let mut stream = tok.stream_decoder(cfg).unwrap();
    let mut out = String::new();
    for &id in ids {
        out.push_str(&stream.push(id).unwrap());
    }
    out.push_str(&stream.flush());
    out
}

#[test]
fn bos_eos_and_add_flags_behave_consistently_across_gguf_and_hf() {
    // GGUF llama defaults to add_bos=true, add_eos=false.
    let llama_default = Tokenizer::from_gguf(&build_gguf_spm_meta(None, None, None)).unwrap();
    assert!(llama_default.add_bos());
    assert!(!llama_default.add_eos());
    assert_eq!(llama_default.encode("", false).unwrap(), vec![]);
    assert_eq!(
        llama_default.encode("", true).unwrap(),
        vec![llama_default.bos_id().unwrap()]
    );

    // Explicit add_bos=true, add_eos=true adds both without duplicating existing boundary IDs.
    let both = Tokenizer::from_gguf(&build_gguf_gpt2_meta(Some(true), Some(true))).unwrap();
    let bos = both.bos_id().unwrap();
    let eos = both.eos_id().unwrap();
    assert_eq!(both.encode("", true).unwrap(), vec![bos, eos]);
    assert_eq!(both.encode("<|bos|>hello<|eos|>", true).unwrap().len(), 3);
    assert_eq!(both.encode("hello", false).unwrap().len(), 1);
    assert_eq!(both.encode_literal("").unwrap(), vec![]);

    // When bos_id == eos_id on an empty input, the boundary token is not duplicated.
    let mut shared_boundary = build_gguf_gpt2_meta(Some(true), Some(true));
    shared_boundary.eos_token_id = shared_boundary.bos_token_id;
    let shared_tok = Tokenizer::from_gguf(&shared_boundary).unwrap();
    assert_eq!(shared_tok.encode("", true).unwrap(), vec![bos]);

    // HuggingFace TemplateProcessing respects add_special_tokens=true vs false.
    let hf_json = br#"{
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<bos>", "special": true},
            {"id": 1, "content": "<eos>", "special": true}
        ],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
        "decoder": {"type": "ByteLevel"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<eos>", "type_id": 0}}
            ],
            "special_tokens": {
                "<bos>": {"id": "<bos>", "ids": [0], "tokens": ["<bos>"]},
                "<eos>": {"id": "<eos>", "ids": [1], "tokens": ["<eos>"]}
            }
        },
        "model": {
            "type": "BPE",
            "vocab": {"<bos>": 0, "<eos>": 1, "h": 2, "i": 3, "hi": 4},
            "merges": ["h i"]
        }
    }"#;
    let hf = Tokenizer::from_hf_json(hf_json).unwrap();
    assert_eq!(
        hf.encode("hi", true).unwrap(),
        vec![TokenId::new(0), TokenId::new(4), TokenId::new(1)]
    );
    assert_eq!(hf.encode("hi", false).unwrap(), vec![TokenId::new(4)]);
}

#[test]
fn embedded_special_tokens_user_defined_and_literal_encoding_behave_accurately() {
    let tok = Tokenizer::from_gguf(&build_gguf_gpt2_meta(Some(true), Some(true))).unwrap();
    let bos = tok.bos_id().unwrap();
    let eos = tok.eos_id().unwrap();
    let think = tok.token_to_id("<think>").unwrap();
    let im_start = tok.token_to_id("<|im_start|>").unwrap();
    let im_sys = tok.token_to_id("<|im_start|>system").unwrap();

    // Longest-match picks <|im_start|>system over <|im_start|>; adjacent specials stay separate.
    let ids = tok
        .encode("<|im_start|>system<think>hello<|im_start|>", true)
        .unwrap();
    assert_eq!(ids[0], bos);
    assert_eq!(ids[1], im_sys);
    assert_eq!(ids[2], think);
    assert_eq!(ids[4], im_start);
    assert_eq!(ids[5], eos);

    // Control tokens skip when skip_special_tokens=true; UserDefined <think> remains visible.
    assert_eq!(tok.decode(&ids, true).unwrap(), "<think>hello");
    assert_eq!(
        tok.decode(&ids, false).unwrap(),
        "<|bos|><|im_start|>system<think>hello<|im_start|><|eos|>"
    );

    // encode_literal tokenizes special strings as plain subwords without BOS/EOS.
    let literal = tok.encode_literal("<think><|eos|>hello").unwrap();
    assert!(!literal.contains(&think));
    assert!(!literal.contains(&eos));
    assert!(!literal.contains(&bos));
    assert_eq!(tok.decode(&literal, true).unwrap(), "<think><|eos|>hello");
}

#[test]
fn hf_special_token_flags_lstrip_rstrip_single_word_and_normalized_work() {
    let hf_json = r#"{
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": true},
            {"id": 1, "content": "<mask>", "special": true, "lstrip": true, "rstrip": true},
            {"id": 2, "content": "cat", "special": false, "single_word": true},
            {"id": 3, "content": "cafe", "special": false, "normalized": true}
        ],
        "normalizer": {"type": "NFKC"},
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "vocab": {
                "<unk>": 0, "<mask>": 1, "cat": 2, "cafe": 3,
                "c": 4, "a": 5, "t": 6, "s": 7, "Ġ": 8, "h": 9, "i": 10
            },
            "merges": []
        }
    }"#
    .as_bytes();
    let tok = Tokenizer::from_hf_json(hf_json).unwrap();

    // lstrip + rstrip consumes adjacent spaces around <mask>.
    let masked = tok.encode("hi   <mask>   hi", false).unwrap();
    assert_eq!(
        masked,
        vec![
            TokenId::new(9),
            TokenId::new(10),
            TokenId::new(1),
            TokenId::new(9),
            TokenId::new(10)
        ]
    );

    // single_word=true matches standalone "cat" atomically, but splits "cats".
    assert_eq!(tok.encode("cat", false).unwrap(), vec![TokenId::new(2)]);
    assert_eq!(
        tok.encode("cats", false).unwrap(),
        vec![
            TokenId::new(4),
            TokenId::new(5),
            TokenId::new(6),
            TokenId::new(7)
        ]
    );

    // normalized=true matches compatibility-normalized "ｃａｆｅ" -> "cafe".
    assert_eq!(
        tok.encode("\u{FF43}\u{FF41}\u{FF46}\u{FF45}", false)
            .unwrap(),
        vec![TokenId::new(3)]
    );
}

#[test]
fn utf8_multibyte_streaming_decode_matches_batch_and_handles_invalid_bytes() {
    // 1) ByteLevel route (GPT-2): split 4-byte emoji + ZWJ sequence + Cyrillic + Vietnamese.
    let gpt2 = Tokenizer::from_gguf(&build_gguf_gpt2_meta(None, None)).unwrap();
    assert_eq!(gpt2.decoder_route().unwrap(), DecoderRoute::ByteLevel);
    let sample = "🚀 😶‍🌫️ Cửa Việt Български";
    let ids = gpt2.encode(sample, false).unwrap();
    assert_eq!(gpt2.decode(&ids, true).unwrap(), sample);
    assert_eq!(stream_per_token(&gpt2, &ids, StreamConfig::new()), sample);

    // Invalid UTF-8 across two byte-level tokens emits one U+FFFD per invalid sequence.
    let f0 = gpt2.token_to_id(&byte_to_char(0xF0).to_string()).unwrap();
    let x9f = gpt2.token_to_id(&byte_to_char(0x9F).to_string()).unwrap();
    let a = gpt2.token_to_id(&byte_to_char(b'a').to_string()).unwrap();
    let bad_gpt2 = [f0, x9f, a];
    assert_eq!(
        stream_per_token(&gpt2, &bad_gpt2, StreamConfig::new()),
        gpt2.decode(&bad_gpt2, true).unwrap()
    );

    // 2) ByteFallback route (Llama SPM): byte-by-byte <0xXX> emoji assembly + pending_len check.
    let spm = Tokenizer::from_gguf(&build_gguf_spm_meta(Some(true), None, None)).unwrap();
    assert_eq!(spm.decoder_route().unwrap(), DecoderRoute::ByteFallback);
    let spm_sample = "hi 🚀 world";
    let spm_ids = spm.encode(spm_sample, false).unwrap();
    assert_eq!(spm.decode(&spm_ids, true).unwrap(), spm_sample);
    assert_eq!(
        stream_per_token(&spm, &spm_ids, StreamConfig::new()),
        spm_sample
    );

    // Feed <0xF0><0x9F><0x9A><0x80> ('🚀') byte-by-byte and verify pending_len increments 1..3->0.
    let mut stream = spm.stream_decoder(StreamConfig::new()).unwrap();
    let b0 = spm.token_to_id("<0xF0>").unwrap();
    let b1 = spm.token_to_id("<0x9F>").unwrap();
    let b2 = spm.token_to_id("<0x9A>").unwrap();
    let b3 = spm.token_to_id("<0x80>").unwrap();
    assert_eq!(stream.push(b0).unwrap(), "");
    assert_eq!(stream.pending_len(), 1);
    assert_eq!(stream.push(b1).unwrap(), "");
    assert_eq!(stream.pending_len(), 2);
    assert_eq!(stream.push(b2).unwrap(), "");
    assert_eq!(stream.pending_len(), 3);
    assert_eq!(stream.push(b3).unwrap(), "🚀");
    assert_eq!(stream.pending_len(), 0);

    // Invalid UTF-8 in ByteFallback emits per-byte U+FFFD matching batch decode, and reset clears state.
    let invalid_spm = [b0, b1, spm.token_to_id("▁hi").unwrap()];
    assert_eq!(
        stream_per_token(&spm, &invalid_spm, StreamConfig::new()),
        spm.decode(&invalid_spm, true).unwrap()
    );
    stream.push(b0).unwrap();
    assert_eq!(stream.pending_len(), 1);
    stream.reset();
    assert_eq!(stream.pending_len(), 0);

    // Marker passthrough emits verbatim marker text while skipping other special tokens.
    let tool = spm.token_to_id("<tool>").unwrap();
    let eos = spm.eos_id().unwrap();
    let marked = stream_per_token(&spm, &[b0, tool, eos], StreamConfig::new().with_marker(eos));
    assert_eq!(marked, "\u{FFFD}<tool></s>");
}

#[test]
fn byte_fallback_and_unk_fusion_behave_accurately_for_bpe_and_unigram() {
    // Byte fallback enabled in SPM BPE & Unigram recovers arbitrary UTF-8 cleanly.
    let spm = Tokenizer::from_gguf(&build_gguf_spm_meta(Some(false), None, None)).unwrap();
    let ids = spm.encode("🦀", false).unwrap();
    assert_eq!(ids.len(), 4);
    assert_eq!(spm.decode(&ids, true).unwrap(), "🦀");

    let t5 = Tokenizer::from_gguf(&build_gguf_t5_meta(Some(false))).unwrap();
    let t5_ids = t5.encode("hello 🦀 world", false).unwrap();
    assert_eq!(t5.decode(&t5_ids, true).unwrap(), "hello 🦀 world");
    assert_eq!(
        stream_per_token(&t5, &t5_ids, StreamConfig::new()),
        "hello 🦀 world"
    );

    // When byte_fallback is disabled and fuse_unk is enabled, consecutive unknown chars fuse to one <unk>.
    let mut vb = Vocab::builder();
    let unk = vb.add_token("<unk>", TokenKind::Unknown, None).unwrap();
    vb.add_token("a", TokenKind::Normal, None).unwrap();
    let vocab = vb.build().unwrap();
    let model = BpeModel::without_merges(
        vocab,
        BpeConfig::new()
            .with_byte_fallback(false)
            .with_unk_token(Some(unk))
            .with_fuse_unk(true),
    )
    .unwrap();
    let tok = Tokenizer::builder(model).unk_id(Some(unk)).build().unwrap();
    assert_eq!(tok.encode("xyz", false).unwrap(), vec![unk]);
    assert_eq!(
        tok.encode("xya", false).unwrap(),
        vec![unk, TokenId::new(1)]
    );
}

#[test]
fn empty_and_whitespace_inputs_roundtrip_across_bpe_spm_and_unigram() {
    let gpt2 = Tokenizer::from_gguf(&build_gguf_gpt2_meta(None, None)).unwrap();
    let spm_prefix = Tokenizer::from_gguf(&build_gguf_spm_meta(Some(true), None, None)).unwrap();
    let spm_noprefix = Tokenizer::from_gguf(&build_gguf_spm_meta(Some(false), None, None)).unwrap();
    let t5_raw = Tokenizer::from_gguf(&build_gguf_t5_meta(Some(false))).unwrap();

    for ws in ["", " ", "  ", "   ", "\t", "\n", "\n\n", "\r\n", "  \t\n "] {
        for (name, tok) in [
            ("gpt2", &gpt2),
            ("spm_prefix", &spm_prefix),
            ("spm_noprefix", &spm_noprefix),
            ("t5_raw", &t5_raw),
        ] {
            let ids = tok.encode(ws, false).unwrap();
            let decoded = tok.decode(&ids, true).unwrap();
            assert_eq!(decoded, ws, "{name} failed whitespace roundtrip for {ws:?}");
            assert_eq!(
                stream_per_token(tok, &ids, StreamConfig::new()),
                decoded,
                "{name} stream mismatch for {ws:?}"
            );
        }
    }

    // T5 with remove_extra_whitespaces=true collapses whitespace and normalizes full-width NFKC.
    let t5_clean = Tokenizer::from_gguf(&build_gguf_t5_meta(Some(true))).unwrap();
    let ids = t5_clean.encode("   hello   \u{FF21}  ", false).unwrap();
    assert_eq!(t5_clean.decode(&ids, true).unwrap(), "hello A");

    // HuggingFace tokenizer.json Unigram round-trips with NFKC, Metaspace, and ByteFallback.
    let hf_unigram = r#"{
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": true},
            {"id": 1, "content": "</s>", "special": true}
        ],
        "normalizer": {"type": "NFKC"},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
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
            "type": "Unigram",
            "unk_id": 0,
            "byte_fallback": true,
            "vocab": [
                ["<unk>", 0.0],
                ["</s>", 0.0],
                ["▁", -5.0],
                ["▁hello", -1.0],
                ["▁world", -1.1]
            ]
        }
    }"#
    .as_bytes();
    let hf_uni = Tokenizer::from_hf_json(hf_unigram).unwrap();
    let uni_ids = hf_uni.encode("hello \u{FF57}orld", false).unwrap();
    assert_eq!(hf_uni.decode(&uni_ids, true).unwrap(), "hello world");
    assert_eq!(
        stream_per_token(&hf_uni, &uni_ids, StreamConfig::new()),
        "hello world"
    );
}

#[test]
fn gguf_sidecar_checker_and_strip_policies_behave_as_expected() {
    let meta = build_gguf_gpt2_meta(None, None);
    let tok = Tokenizer::from_gguf(&meta).unwrap();
    let (checked, mismatches) = check_sidecar_vocab(&meta.tokens, &tok);
    assert!(checked > 0);
    assert!(mismatches.is_empty());

    // Phi-3 right-strips special tokens except <unk>, <s>, <|endoftext|>.
    let mut phi_meta = build_gguf_spm_meta(Some(true), None, None);
    phi_meta.model_name = Some("Phi-3-mini".to_owned());
    let assistant_id = u32::try_from(phi_meta.tokens.len()).unwrap();
    phi_meta.tokens.push("<|assistant|>".to_owned());
    phi_meta.token_types.as_mut().unwrap().push(3);
    phi_meta.scores.as_mut().unwrap().push(0.0);
    let phi = Tokenizer::from_gguf(&phi_meta).unwrap();
    let ids = phi.encode("<|assistant|> hi", false).unwrap();
    assert_eq!(ids[0], TokenId::new(assistant_id));
    assert_eq!(ids[1], phi.token_to_id("▁hi").unwrap());
}

#[test]
fn wordpiece_bert_edge_cases_cover_gguf_wpm_and_hf_wordpiece_pipelines() {
    // 1) GGUF `bert` (`WPM` with `▁` word-initial prefix, [CLS]/[SEP], accent/CJK/control/UNK).
    let gguf_meta = GgufTokenizerMeta {
        model: "bert".to_owned(),
        tokens: vec![
            "[PAD]".to_owned(),
            "[UNK]".to_owned(),
            "[CLS]".to_owned(),
            "[SEP]".to_owned(),
            "▁hello".to_owned(),
            "▁world".to_owned(),
            "▁!".to_owned(),
            "▁cu".to_owned(),
            "a".to_owned(),
            "▁viet".to_owned(),
            "▁天".to_owned(),
        ],
        token_types: Some(vec![3, 2, 3, 3, 1, 1, 1, 1, 1, 1, 1]),
        pad_token_id: Some(0),
        unk_token_id: Some(1),
        cls_token_id: Some(2),
        sep_token_id: Some(3),
        ..Default::default()
    };
    let gguf_tok = Tokenizer::from_gguf(&gguf_meta).unwrap();
    assert_eq!(gguf_tok.decoder_route().unwrap(), DecoderRoute::Text);

    let gguf_ids = gguf_tok
        .encode("  HELLO\u{200B}   Cửa Việt天! unknownword ", true)
        .unwrap();
    assert_eq!(
        gguf_ids,
        vec![
            TokenId::new(2),  // [CLS]
            TokenId::new(4),  // ▁hello
            TokenId::new(7),  // ▁cu
            TokenId::new(8),  // a
            TokenId::new(9),  // ▁viet
            TokenId::new(10), // ▁天
            TokenId::new(6),  // ▁!
            TokenId::new(1),  // [UNK]
            TokenId::new(3),  // [SEP]
        ]
    );
    let gguf_decoded = gguf_tok.decode(&gguf_ids, true).unwrap();
    assert_eq!(gguf_decoded, "hello cua viet 天 !");
    assert_eq!(
        stream_per_token(&gguf_tok, &gguf_ids, StreamConfig::new()),
        gguf_decoded
    );

    // 2) HuggingFace WordPiece (`##` prefix, cleanup=true vs cleanup=false, max_input_chars_per_word).
    let hf_payload = r###"{
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "[UNK]", "special": true},
            {"id": 1, "content": "[CLS]", "special": true},
            {"id": 2, "content": "[SEP]", "special": true}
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
            "sep": ["[SEP]", 2],
            "cls": ["[CLS]", 1]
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
            "max_input_chars_per_word": 6,
            "vocab": {
                "[UNK]": 0,
                "[CLS]": 1,
                "[SEP]": 2,
                "don": 3,
                "'": 4,
                "t": 5,
                "play": 6,
                "##ing": 7,
                "!": 8
            }
        }
    }"###
        .as_bytes();
    let hf_tok = Tokenizer::from_hf_json(hf_payload).unwrap();
    // "playing" has 7 chars (> 6), so it falls back to [UNK]; "don't!" stays segmented.
    let hf_ids = hf_tok.encode("Don't! playing", true).unwrap();
    assert_eq!(
        hf_ids,
        vec![
            TokenId::new(1), // [CLS]
            TokenId::new(3), // don
            TokenId::new(4), // '
            TokenId::new(5), // t
            TokenId::new(8), // !
            TokenId::new(0), // [UNK]
            TokenId::new(2), // [SEP]
        ]
    );
    assert_eq!(hf_tok.decode(&hf_ids, true).unwrap(), "don't!");

    // With cleanup=false, streaming decode matches batch decode exactly.
    let hf_stream_json = std::str::from_utf8(hf_payload)
        .unwrap()
        .replace("\"cleanup\": true", "\"cleanup\": false");
    let hf_stream_tok = Tokenizer::from_hf_json(hf_stream_json.as_bytes()).unwrap();
    assert_eq!(hf_stream_tok.decoder_route().unwrap(), DecoderRoute::Text);
    let stream_ids = hf_stream_tok.encode("Don't!", false).unwrap();
    assert_eq!(
        stream_per_token(&hf_stream_tok, &stream_ids, StreamConfig::new()),
        hf_stream_tok.decode(&stream_ids, true).unwrap()
    );
}
