//! Integration tests verifying `tknz` against `llama.cpp`'s `ggml-vocab-*.gguf` fixtures
//! and optional HuggingFace `tokenizer.json` sidecars.

use std::env;
use std::fs;
use std::io::BufReader;
use std::io::Read;
use std::io::Seek;
use std::io::SeekFrom;
use std::path::Path;
use std::path::PathBuf;

use tknz::GgufTokenizerMeta;
use tknz::StreamConfig;
use tknz::TokenId;
use tknz::Tokenizer;
use tknz::check_sidecar_vocab;

const ENV_MODELS_DIR: &str = "TKNZ_LLAMA_CPP_MODELS";
const TEST_SEP: &str = "\n__ggml_vocab_test__\n";

const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

fn locate_models_dir() -> Option<PathBuf> {
    if let Some(dir) = env::var_os(ENV_MODELS_DIR) {
        let path = PathBuf::from(dir);
        assert!(
            path.is_dir(),
            "{ENV_MODELS_DIR} points to missing directory: {}",
            path.display()
        );
        return Some(path);
    }

    let sibling = Path::new(env!("CARGO_MANIFEST_DIR")).join("../infr/ref/llama.cpp/models");
    sibling.is_dir().then_some(sibling)
}

fn read_u8(r: &mut impl Read) -> u8 {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf).expect("read u8");
    buf[0]
}

fn read_u32(r: &mut impl Read) -> u32 {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).expect("read u32");
    u32::from_le_bytes(buf)
}

fn read_i32(r: &mut impl Read) -> i32 {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).expect("read i32");
    i32::from_le_bytes(buf)
}

fn read_f32(r: &mut impl Read) -> f32 {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).expect("read f32");
    f32::from_le_bytes(buf)
}

fn read_u64(r: &mut impl Read) -> u64 {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf).expect("read u64");
    u64::from_le_bytes(buf)
}

fn read_string(r: &mut impl Read) -> String {
    let len = usize::try_from(read_u64(r)).expect("string length fits usize");
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).expect("read string bytes");
    String::from_utf8_lossy(&buf).into_owned()
}

fn scalar_size(ty: u32) -> Option<u64> {
    match ty {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Some(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Some(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Some(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

fn skip_value<R: Read + Seek>(r: &mut R, ty: u32) {
    if let Some(sz) = scalar_size(ty) {
        r.seek(SeekFrom::Current(i64::try_from(sz).expect("scalar size")))
            .expect("seek scalar");
        return;
    }
    match ty {
        GGUF_TYPE_STRING => {
            let len = i64::try_from(read_u64(r)).expect("string len");
            r.seek(SeekFrom::Current(len)).expect("seek string");
        }
        GGUF_TYPE_ARRAY => {
            let elem_ty = read_u32(r);
            let count = read_u64(r);
            if let Some(sz) = scalar_size(elem_ty) {
                let bytes = i64::try_from(count * sz).expect("array byte size");
                r.seek(SeekFrom::Current(bytes)).expect("seek scalar array");
            } else {
                for _ in 0..count {
                    skip_value(r, elem_ty);
                }
            }
        }
        other => panic!("unsupported GGUF value type {other}"),
    }
}

fn read_gguf_meta(path: &Path) -> GgufTokenizerMeta {
    let file = fs::File::open(path).expect("open gguf");
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).expect("read magic");
    assert_eq!(&magic, b"GGUF", "invalid GGUF magic in {}", path.display());

    let version = read_u32(&mut r);
    assert!(
        (2..=3).contains(&version),
        "unsupported GGUF version {version} in {}",
        path.display()
    );
    let _tensor_count = read_u64(&mut r);
    let kv_count = read_u64(&mut r);

    let mut meta = GgufTokenizerMeta::default();
    for _ in 0..kv_count {
        let key = read_string(&mut r);
        let ty = read_u32(&mut r);
        match key.as_str() {
            "tokenizer.ggml.model" => {
                assert_eq!(ty, GGUF_TYPE_STRING);
                meta.model = read_string(&mut r);
            }
            "tokenizer.ggml.pre" => {
                assert_eq!(ty, GGUF_TYPE_STRING);
                meta.pre = Some(read_string(&mut r));
            }
            "tokenizer.ggml.tokens" => {
                assert_eq!(ty, GGUF_TYPE_ARRAY);
                assert_eq!(read_u32(&mut r), GGUF_TYPE_STRING);
                let count = usize::try_from(read_u64(&mut r)).expect("tokens count");
                let mut tokens = Vec::with_capacity(count);
                for _ in 0..count {
                    tokens.push(read_string(&mut r));
                }
                meta.tokens = tokens;
            }
            "tokenizer.ggml.scores" => {
                assert_eq!(ty, GGUF_TYPE_ARRAY);
                assert_eq!(read_u32(&mut r), GGUF_TYPE_FLOAT32);
                let count = usize::try_from(read_u64(&mut r)).expect("scores count");
                let mut scores = Vec::with_capacity(count);
                for _ in 0..count {
                    scores.push(read_f32(&mut r));
                }
                meta.scores = Some(scores);
            }
            "tokenizer.ggml.token_type" => {
                assert_eq!(ty, GGUF_TYPE_ARRAY);
                let elem_ty = read_u32(&mut r);
                let count = usize::try_from(read_u64(&mut r)).expect("token_type count");
                let mut types = Vec::with_capacity(count);
                match elem_ty {
                    GGUF_TYPE_INT32 => {
                        for _ in 0..count {
                            types.push(read_i32(&mut r));
                        }
                    }
                    GGUF_TYPE_UINT32 => {
                        for _ in 0..count {
                            types.push(
                                i32::try_from(read_u32(&mut r)).expect("token_type fits i32"),
                            );
                        }
                    }
                    other => panic!("unexpected token_type elem_ty {other}"),
                }
                meta.token_types = Some(types);
            }
            "tokenizer.ggml.merges" => {
                assert_eq!(ty, GGUF_TYPE_ARRAY);
                assert_eq!(read_u32(&mut r), GGUF_TYPE_STRING);
                let count = usize::try_from(read_u64(&mut r)).expect("merges count");
                let mut merges = Vec::with_capacity(count);
                for _ in 0..count {
                    merges.push(read_string(&mut r));
                }
                meta.merges = Some(merges);
            }
            "tokenizer.ggml.bos_token_id" => {
                assert_eq!(ty, GGUF_TYPE_UINT32);
                meta.bos_token_id = Some(read_u32(&mut r));
            }
            "tokenizer.ggml.eos_token_id" => {
                assert_eq!(ty, GGUF_TYPE_UINT32);
                meta.eos_token_id = Some(read_u32(&mut r));
            }
            "tokenizer.ggml.unknown_token_id" => {
                assert_eq!(ty, GGUF_TYPE_UINT32);
                meta.unk_token_id = Some(read_u32(&mut r));
            }
            "tokenizer.ggml.padding_token_id" => {
                assert_eq!(ty, GGUF_TYPE_UINT32);
                meta.pad_token_id = Some(read_u32(&mut r));
            }
            "tokenizer.ggml.eot_token_id" => {
                assert_eq!(ty, GGUF_TYPE_UINT32);
                meta.eot_token_id = Some(read_u32(&mut r));
            }
            "tokenizer.ggml.seperator_token_id" => {
                assert_eq!(ty, GGUF_TYPE_UINT32);
                meta.sep_token_id = Some(read_u32(&mut r));
            }
            "tokenizer.ggml.cls_token_id" => {
                assert_eq!(ty, GGUF_TYPE_UINT32);
                meta.cls_token_id = Some(read_u32(&mut r));
            }
            "tokenizer.ggml.add_bos_token" => {
                assert_eq!(ty, GGUF_TYPE_BOOL);
                meta.add_bos_token = Some(read_u8(&mut r) != 0);
            }
            "tokenizer.ggml.add_eos_token" => {
                assert_eq!(ty, GGUF_TYPE_BOOL);
                meta.add_eos_token = Some(read_u8(&mut r) != 0);
            }
            "tokenizer.ggml.add_sep_token" => {
                assert_eq!(ty, GGUF_TYPE_BOOL);
                meta.add_sep_token = Some(read_u8(&mut r) != 0);
            }
            "tokenizer.ggml.normalizer.lowercase" => {
                assert_eq!(ty, GGUF_TYPE_BOOL);
                meta.normalizer_lowercase = Some(read_u8(&mut r) != 0);
            }
            "tokenizer.ggml.normalizer.strip_accents" => {
                assert_eq!(ty, GGUF_TYPE_BOOL);
                meta.normalizer_strip_accents = Some(read_u8(&mut r) != 0);
            }
            "tokenizer.ggml.add_space_prefix" => {
                assert_eq!(ty, GGUF_TYPE_BOOL);
                meta.add_space_prefix = Some(read_u8(&mut r) != 0);
            }
            "tokenizer.ggml.remove_extra_whitespaces" => {
                assert_eq!(ty, GGUF_TYPE_BOOL);
                meta.remove_extra_whitespaces = Some(read_u8(&mut r) != 0);
            }
            "tokenizer.ggml.ignore_merges" => {
                assert_eq!(ty, GGUF_TYPE_BOOL);
                meta.ignore_merges = Some(read_u8(&mut r) != 0);
            }
            "tokenizer.ggml.precompiled_charsmap" => {
                assert_eq!(ty, GGUF_TYPE_ARRAY);
                assert_eq!(read_u32(&mut r), GGUF_TYPE_UINT8);
                let count = usize::try_from(read_u64(&mut r)).expect("charsmap count");
                let mut bytes = vec![0u8; count];
                r.read_exact(&mut bytes).expect("read charsmap");
                meta.precompiled_charsmap = Some(bytes);
            }
            "tokenizer.ggml.metaspace.prepend_scheme" => {
                assert_eq!(ty, GGUF_TYPE_STRING);
                meta.metaspace_prepend_scheme = Some(read_string(&mut r));
            }
            "general.architecture" => {
                assert_eq!(ty, GGUF_TYPE_STRING);
                meta.architecture = Some(read_string(&mut r));
            }
            "general.name" => {
                assert_eq!(ty, GGUF_TYPE_STRING);
                meta.model_name = Some(read_string(&mut r));
            }
            _ => skip_value(&mut r, ty),
        }
    }
    meta
}

fn read_io_cases(inp_path: &Path, out_path: &Path) -> Vec<(String, Vec<TokenId>)> {
    let raw_inp = fs::read_to_string(inp_path).expect("read .inp");
    let raw_out = fs::read_to_string(out_path).expect("read .out");

    let mut inputs = Vec::new();
    let mut pos = 0;
    while pos < raw_inp.len() {
        match raw_inp[pos..].find(TEST_SEP) {
            Some(rel) => {
                inputs.push(raw_inp[pos..pos + rel].to_owned());
                pos += rel + TEST_SEP.len();
            }
            None => {
                inputs.push(raw_inp[pos..].to_owned());
                break;
            }
        }
    }

    let outputs: Vec<Vec<TokenId>> = raw_out
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(|tok| TokenId::new(tok.parse::<u32>().expect("parse token id")))
                .collect()
        })
        .collect();

    assert_eq!(
        inputs.len(),
        outputs.len(),
        "input count ({}) != output count ({}) for {}",
        inputs.len(),
        outputs.len(),
        inp_path.display()
    );

    inputs.into_iter().zip(outputs).collect()
}

fn stream_roundtrip_per_token(tok: &Tokenizer, ids: &[TokenId]) -> String {
    let mut stream = tok.stream_decoder(StreamConfig::new()).expect("stream");
    let mut out = String::new();
    for &id in ids {
        out.push_str(&stream.push(id).expect("stream push"));
    }
    out.push_str(&stream.flush());
    out
}

fn stream_roundtrip_slice(tok: &Tokenizer, ids: &[TokenId]) -> String {
    let mut stream = tok.stream_decoder(StreamConfig::new()).expect("stream");
    let mut out = stream.push_slice(ids).expect("stream push_slice");
    out.push_str(&stream.flush());
    out
}

fn find_optional_hf_sidecar(models_dir: &Path, gguf_path: &Path) -> Option<PathBuf> {
    let stem = gguf_path.file_stem()?.to_str()?;
    let short = stem.strip_prefix("ggml-vocab-").unwrap_or(stem);
    let candidates = [
        gguf_path.with_extension("tokenizer.json"),
        models_dir
            .join("tokenizers")
            .join(short)
            .join("tokenizer.json"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

#[test]
fn llama_cpp_gguf_vocab_fixtures_match_tknz_encode_and_decode() {
    let Some(models_dir) = locate_models_dir() else {
        eprintln!("skipping gguf_parity: {ENV_MODELS_DIR} not set and no sibling fixture dir");
        return;
    };

    let mut gguf_files: Vec<PathBuf> = fs::read_dir(&models_dir)
        .expect("read models dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("ggml-vocab-") && n.ends_with(".gguf"))
        })
        .collect();
    gguf_files.sort();
    assert!(
        !gguf_files.is_empty(),
        "no ggml-vocab-*.gguf files found in {}",
        models_dir.display()
    );

    let mut failures = Vec::new();
    for gguf_path in &gguf_files {
        let name = gguf_path.file_name().unwrap().to_string_lossy();
        let meta = read_gguf_meta(gguf_path);

        let tok = match Tokenizer::from_gguf(&meta) {
            Ok(t) => t,
            Err(e) => {
                failures.push(format!("{name}: from_gguf failed: {e}"));
                continue;
            }
        };

        assert_eq!(tok.vocab_size(), meta.tokens.len());
        let (checked, mismatches) = check_sidecar_vocab(&meta.tokens, &tok);
        assert!(checked > 0);
        assert!(
            mismatches.is_empty(),
            "{name}: self vocab check mismatched: {mismatches:?}"
        );

        let hf_sidecar = find_optional_hf_sidecar(&models_dir, gguf_path)
            .map(|p| Tokenizer::from_hf_file(&p).expect("load optional HF tokenizer.json"));

        let inp_path = PathBuf::from(format!("{}.inp", gguf_path.display()));
        let out_path = PathBuf::from(format!("{}.out", gguf_path.display()));
        if !inp_path.is_file() || !out_path.is_file() {
            for sample in ["Hello, world!", "   12345  ", "🚀 🦙 Cửa Việt"] {
                let ids = tok.encode(sample, false).expect("encode sample");
                let decoded = tok.decode(&ids, true).expect("decode sample");
                assert_eq!(stream_roundtrip_per_token(&tok, &ids), decoded);
                assert_eq!(stream_roundtrip_slice(&tok, &ids), decoded);
            }
            eprintln!(
                "{name}: loaded {} tokens (no .inp/.out, sanity roundtrip ok)",
                tok.vocab_size()
            );
            continue;
        }

        let cases = read_io_cases(&inp_path, &out_path);
        let mut case_failures = 0usize;
        for (idx, (input, expected)) in cases.iter().enumerate() {
            let mut case_failed = false;
            let actual = tok.encode(input, false).expect("encode");
            if actual != *expected {
                case_failed = true;
                if case_failures < 5 {
                    failures.push(format!(
                        "{name} case #{idx} {input:?}:\n  expected: {expected:?}\n  actual:   {actual:?}"
                    ));
                }
            } else {
                let batch = tok.decode(&actual, true).expect("batch decode");
                // WordPiece (`bert`) lowercases, strips accents, normalizes whitespace, and maps
                // OOV words to `[UNK]`, so raw input roundtrip equality does not apply.
                if meta.model != "bert" && batch != *input {
                    case_failed = true;
                    if case_failures < 5 {
                        failures.push(format!(
                            "{name} case #{idx} decode roundtrip mismatch:\n  input:   {input:?}\n  decoded: {batch:?}"
                        ));
                    }
                }

                let streamed_per_tok = stream_roundtrip_per_token(&tok, &actual);
                if batch != streamed_per_tok {
                    case_failed = true;
                    if case_failures < 5 {
                        failures.push(format!(
                            "{name} case #{idx} per-token stream mismatch: batch={batch:?} streamed={streamed_per_tok:?}"
                        ));
                    }
                }

                let streamed_slice = stream_roundtrip_slice(&tok, &actual);
                if batch != streamed_slice {
                    case_failed = true;
                    if case_failures < 5 {
                        failures.push(format!(
                            "{name} case #{idx} slice stream mismatch: batch={batch:?} streamed={streamed_slice:?}"
                        ));
                    }
                }

                if let Some(ref hf) = hf_sidecar {
                    let hf_ids = hf.encode(input, false).expect("hf encode");
                    if hf_ids != actual {
                        case_failed = true;
                        if case_failures < 5 {
                            failures.push(format!(
                                "{name} case #{idx} HF sidecar mismatch: gguf={actual:?} hf={hf_ids:?}"
                            ));
                        }
                    }
                }
            }

            if case_failed {
                case_failures += 1;
            }
        }

        // Verify BOS/EOS boundary addition and literal encoding on each loaded tokenizer.
        let with_boundaries = tok.encode("Hello", true).expect("encode with boundaries");
        if tok.add_bos() {
            if let Some(bos) = tok.bos_id() {
                assert_eq!(with_boundaries.first(), Some(&bos), "{name}: missing BOS");
            }
        }
        if tok.add_eos() {
            if let Some(eos) = tok.eos_id() {
                assert_eq!(with_boundaries.last(), Some(&eos), "{name}: missing EOS");
            }
        }
        if let Some(eos) = tok.eos_id() {
            if let Some(eos_str) = tok.id_to_token(eos).filter(|s| !s.is_empty()) {
                let literal = tok.encode_literal(eos_str).expect("encode_literal");
                assert_ne!(
                    literal,
                    vec![eos],
                    "{name}: encode_literal should not emit control EOS {eos:?} for {eos_str:?}"
                );
            }
        }

        eprintln!(
            "{name}: {}/{} cases matched",
            cases.len() - case_failures,
            cases.len()
        );
    }

    assert!(
        failures.is_empty(),
        "GGUF parity failures:\n{}",
        failures.join("\n")
    );
}
