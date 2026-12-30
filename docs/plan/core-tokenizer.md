# Core tokenizer plan

Pure-Rust LLM tokenizer crate replacing `tokenizers` (and its C/C++
dependencies) in `infr` and standalone consumers.

## Goals

- Exact token-ID parity with `llama.cpp` and HuggingFace `tokenizers` across
  GPT-2 byte-level BPE, Llama/Gemma SentencePiece (BPE and Unigram), and
  HuggingFace `tokenizer.json` models.
- Zero C/C++ build dependencies and `#![forbid(unsafe_code)]`.
- O(1)-memory, linear-time streaming UTF-8 detokenization with explicit marker
  passthrough.
- First-class token-byte inspection for `toktrie` and grammar-constrained
  decoding.

## Slices

### 1. Core vocabulary and special-token matcher (implemented)

- Vocabulary storage (`Vocab`, `VocabBuilder` in `src/vocab.rs`: `id -> piece`,
  `piece -> id`, `TokenKind`, optional `f32` scores, and `SpecialToken`
  metadata).
- Special and user-defined token partitioning (`SpecialMatcher`, `Segment`,
  `SpecialStrip` in `src/special.rs`) using a deterministic longest-match byte
  trie, supporting `lstrip`, `rstrip`, `single_word`, and `normalized` flags,
  plus per-model `SpecialStrip` policies (Phi-3, ModernBERT, Jina/Nomic).
- Explicit ordering and decode filtering (`should_skip_on_decode`): user-defined
  (`token_type == 4`) matched on raw text and kept during decode;
  control/unknown (`token_type == 2 | 3`) and `special == true` tokens skipped
  when `skip_special_tokens = true`.

### 2. Pre-tokenizers and normalizers (implemented)

- Pure-Rust `fancy-regex` pre-tokenizers (`PreTokenizer`, `SplitBehavior`,
  `PrependScheme` in `src/pre_tokenizer.rs` and `src/pre_patterns.rs`) covering
  every `tokenizer.ggml.pre` family used by modern LLMs: GPT-2,
  Llama-3/GLM-4/DBRX, Llama-4/GPT-4o/MiniMax, Qwen2/Qwen3.5/Qwen4,
  DeepSeek-LLM/Coder/V3/JoyAI, Tekken/Pixtral, Kimi-K2, Command-R/Tiny-Aya,
  BailingMoE, MiniCPM5, AFMoE, Mellum, Zonos3.
- Byte-level alphabet mapping (`byte_to_char`, `char_to_byte`, `encode_bytes`,
  `decode_bytes` in `src/byte_level.rs`) with O(1) constant lookup tables and
  SentencePiece metaspace (`▁`, `PrependScheme`: `Always`, `First`, `Never`)
  pre-tokenizer.
- Sequence combinators for multi-step pre-tokenizers and normalizers
  (`Normalizer`, `ReplacePattern` in `src/normalizer.rs`: `Identity`, `Replace`,
  `Prepend`, `Strip`, `Nfc`, `Nfkc`, `Sequence`).

### 3. BPE, SentencePiece, and Unigram encoders (implemented)

- Priority-queue / doubly-linked-list BPE encoder (`BpeModel`, `BpeConfig` in
  `src/bpe.rs`) supporting `ignore_merges` (whole pre-token vocab fast path),
  empty-merges mode (`BpeModel::without_merges` for `kimi-k2`), `<0xXX>` byte
  fallback, and `<unk>` fusion.
- SentencePiece BPE with score-reconstructed merges (`BpeModel::from_spm_scores`
  for `llama`, `gemma3`) and explicit merges (`BpeModel::new` for `gemma4`),
  including `<0xXX>` byte fallback and Gemma-4 `<eos>` control override support.
- Unigram Viterbi encoder (`UnigramModel`, `UnigramConfig` in `src/unigram.rs`)
  over a byte-prefix trie for T5, XLNet, and Unigram-based LLMs, unified with
  BPE via `Model` (`src/model.rs`).

### 4. Decoders and linear-time streaming UTF-8 decode (implemented)

- Composable decoder pipeline (`Decoder` in `src/decoder.rs`): `ByteLevel`,
  `ByteFallback` (`<0xXX>`), `Replace` (`▁` -> `' '`), `Fuse`, `Strip`,
  `Metaspace`, and `Sequence`, with batch `Decoder::decode`.
- Streamability validator (`DecoderRoute`, `Decoder::stream_route`) classifying
  pipelines into `ByteLevel`, `ByteFallback`, or `Text` routes and rejecting
  unstreamable chains up front with `Error::Unsupported`.
- `StreamDecoder` and `StreamConfig` (`src/stream.rs`) holding bounded O(1)
  state (pending incomplete UTF-8 bytes `< 4` bytes + left-context token) with
  per-byte vs. per-sequence U+FFFD replacement matching `ByteFallback` and
  `ByteLevel`, plus explicit marker token passthrough.

### 5. Loaders: GGUF metadata and HuggingFace `tokenizer.json` (implemented)

- High-level `Tokenizer` and `TokenizerBuilder` (`src/tokenizer.rs`) uniting
  special-token matching, normalization, pre-tokenization, subword encoding,
  decoding, streaming UTF-8 detokenization, `encode_literal`, BOS/EOS/EOG IDs,
  and runtime special-token registration.
- Format-agnostic GGUF metadata builder (`GgufTokenizerMeta`,
  `Tokenizer::from_gguf` in `src/gguf.rs`) accepting parsed GGUF metadata fields
  without coupling `tknz` to any GGUF binary reader, covering `gpt2`, `llama`,
  `gemma4`, and `t5`.
- HuggingFace `tokenizer.json` parser (`Tokenizer::from_hf_json`,
  `Tokenizer::from_hf_file` in `src/hf.rs`) backed by pure-Rust `serde` and
  `serde_json`, covering normalizer, pre-tokenizer, model (BPE/Unigram), added
  tokens, post-processor, and decoder.
- Sidecar-vs-GGUF sampled consistency checker (`check_sidecar_vocab`,
  `SidecarMismatch` in `src/gguf.rs`) for detecting stray `tokenizer.json` files
  in multi-model directories with safe fallback to embedded GGUF vocab.

### 6. `infr` and `toktrie` integration

- Expose raw token byte slices, vocab size, special-token predicates, and
  BOS/EOS/EOT IDs so `toktrie` / structured-output grammars can build their
  vocabulary trie directly without round-tripping strings.
- Cross-check test suite against `llama.cpp` and HuggingFace `tokenizers` golden
  outputs (encode, decode, streaming decode, edge-case Unicode/emoji, and
  special tokens).
