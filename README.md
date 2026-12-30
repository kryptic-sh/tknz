# toks

[![CI](https://github.com/kryptic-sh/toks/actions/workflows/ci.yml/badge.svg)](https://github.com/kryptic-sh/toks/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A pure-Rust tokenizer for large language models, supporting GGUF-embedded
vocabularies and HuggingFace `tokenizer.json` files. `#![forbid(unsafe_code)]`,
zero C/C++ build dependencies, and linear-time streaming UTF-8 detokenization.

## Highlights

- **`#![forbid(unsafe_code)]` & zero C dependencies**: pure Rust end-to-end (no
  Oniguruma, `esaxx-rs`, or native C/C++ toolchains), making cross-compilation
  and static builds trivial.
- **GGUF and HuggingFace parity**: load vocabularies directly from parsed GGUF
  `tokenizer.ggml.*` metadata (`Tokenizer::from_gguf`) or HuggingFace
  `tokenizer.json` + optional `tokenizer_config.json`
  (`Tokenizer::from_hf_json`, `Tokenizer::from_hf_str`,
  `Tokenizer::from_hf_json_with_config`, `Tokenizer::from_hf_file`,
  `Tokenizer::from_hf_dir`) with sampled sidecar verification
  (`check_sidecar_vocab`).
- **Linear-time, O(1)-memory streaming decode**: `StreamDecoder` increments
  UTF-8 assembly across byte-level, `<0xXX>` byte-fallback, and metaspace (`▁`)
  pipelines with bounded buffering and explicit marker passthrough.
- **Vocabulary inspection for constrained decoding**: exposes `Vocab`
  (`Vocab::iter`), `TokenId`, `TokenKind`, `Tokenizer::token_bytes`,
  `Tokenizer::vocab_token_bytes`, `Tokenizer::decode_single`,
  `Tokenizer::encode_with_specials`, BOS/EOS/UNK/PAD/EOT/EOG metadata, and
  byte-level mappings without round-tripping text.

## Quick start

### Loading from HuggingFace `tokenizer.json`

```rust
use toks::{StreamConfig, Tokenizer};

let json = br#"{
  "version": "1.0",
  "added_tokens": [{"id": 0, "content": "<|endoftext|>", "special": true}],
  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
  "decoder": {"type": "ByteLevel"},
  "model": {
    "type": "BPE",
    "vocab": {"<|endoftext|>": 0, "h": 1, "e": 2, "l": 3, "o": 4, "he": 5, "ll": 6, "llo": 7, "hello": 8},
    "merges": ["h e", "l l", "ll o", "he llo"]
  }
}"#;

let tok = Tokenizer::from_hf_json(json)?;
let ids = tok.encode("hello<|endoftext|>", false)?;
assert_eq!(tok.decode(&ids, true)?, "hello");

let mut stream = tok.stream_decoder(StreamConfig::new())?;
let mut out = stream.push_slice(&ids)?;
out.push_str(&stream.flush());
assert_eq!(out, "hello");
# Ok::<(), toks::Error>(())
```

### Loading from GGUF metadata

`toks` accepts parsed `tokenizer.ggml.*` fields via `GgufTokenizerMeta` so
callers stay decoupled from any specific GGUF binary reader:

```rust
use toks::{GgufTokenizerMeta, Tokenizer, byte_to_char};

let mut tokens: Vec<String> = (0u8..=255).map(|b| byte_to_char(b).to_string()).collect();
tokens.extend(["h", "i", "hi"].into_iter().map(str::to_owned));

let meta = GgufTokenizerMeta {
    model: "gpt2".to_owned(),
    pre: Some("gpt-2".to_owned()),
    tokens,
    merges: Some(vec!["h i".to_owned()]),
    ..Default::default()
};

let tok = Tokenizer::from_gguf(&meta)?;
let ids = tok.encode("hi", false)?;
assert_eq!(tok.decode(&ids, true)?, "hi");
# Ok::<(), toks::Error>(())
```

## Supported formats and pipelines

| Component           | Supported variants                                                                                                                                                                                                                                                                    |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **GGUF models**     | `gpt2` (all major `tokenizer.ggml.pre` families including GPT-2, Llama-3/4, Qwen2/3.5/4, DeepSeek-LLM/Coder/V3, Tekken, Kimi-K2, Command-R, Falcon, StarCoder, Refact, SmolLM, Chameleon, SuperBPE, Seed-Coder, BailingMoE, MiniCPM5, AFMoE, Zonos3), `llama`, `gemma4`, `t5`, `bert` |
| **HF JSON models**  | `BPE` (explicit merges, `ignore_merges`, `byte_fallback`, `unk_token`, `fuse_unk`), `Unigram` (Viterbi over byte-prefix trie), `WordPiece` (`continuing_subword_prefix`, `max_input_chars_per_word`)                                                                                  |
| **Normalizers**     | `Identity`, `Replace` (literal & regex), `Prepend`, `Strip`, `Nfc`, `Nfkc`, `BertNormalizer`, `Sequence`                                                                                                                                                                              |
| **Pre-tokenizers**  | `Split` (`Isolated`, `Removed`, `MergedWithPrevious`, `MergedWithNext`, `Contiguous`, `invert`), `ByteLevel`, `Metaspace` (`Always`, `First`, `Never`), `Digits`, `BertPreTokenizer`, `Sequence`                                                                                      |
| **Decoders**        | `ByteLevel`, `ByteFallback` (`<0xXX>`), `Replace`, `Fuse`, `Strip`, `Metaspace`, `WordPiece`, `Sequence`                                                                                                                                                                              |
| **Post-processors** | `TemplateProcessing`, `BertProcessing`, `RobertaProcessing`, `ByteLevel`, `Sequence`                                                                                                                                                                                                  |
| **Streaming**       | `DecoderRoute::ByteLevel`, `DecoderRoute::ByteFallback`, `DecoderRoute::Text`                                                                                                                                                                                                         |

## Development and parity testing

Run the standard test suite:

```bash
cargo test
```

To run the `llama.cpp` `ggml-vocab-*.gguf` parity suite, point
`TOKS_LLAMA_CPP_MODELS` at a directory containing `ggml-vocab-*.gguf` and their
`.inp`/`.out` fixtures:

```bash
TOKS_LLAMA_CPP_MODELS=/path/to/llama.cpp/models cargo test --test gguf_parity -- --nocapture
```

See [docs/plan/core-tokenizer.md](docs/plan/core-tokenizer.md) for the
implementation roadmap.

## Minimum Rust version

1.85, the first release with edition 2024. CI builds and tests it.

## License

MIT, see [LICENSE](LICENSE).
