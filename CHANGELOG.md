# Changelog

All notable changes to this crate will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-30

### Added

- Pure-Rust, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`,
  zero-C-dependency LLM tokenizer crate (Rust 2024 edition, MSRV 1.85) with
  typed `Error` / `Result` (`src/error.rs`) and core `TokenId`, `TokenKind`, and
  `SpecialToken` types (`src/lib.rs`).
- `Vocab` and `VocabBuilder` (`src/vocab.rs`) storing token pieces, kinds,
  optional scores, and special-token metadata, paired with `SpecialMatcher`,
  `SpecialStrip`, `Segment`, and `should_skip_on_decode` (`src/special.rs`) for
  deterministic longest-match partitioning with `lstrip`, `rstrip`,
  `single_word`, `normalized`, and per-model stripping policies (`Phi-3`,
  `ModernBERT`, `Jina`/`Nomic`).
- GPT-2 256-byte bijection (`byte_to_char`, `char_to_byte`, `encode_bytes`,
  `decode_bytes` in `src/byte_level.rs`) backed by O(1) constant lookup tables.
- Composable text normalizers (`Normalizer`, `ReplacePattern` in
  `src/normalizer.rs`) supporting `Identity`, literal and regex `Replace`,
  `Prepend`, `Strip`, `Nfc`, `Nfkc`, `Bert` (control cleaning, CJK spacing, NFD
  accent stripping, and lowercasing), and `Sequence`.
- Pre-tokenizers (`PreTokenizer`, `SplitBehavior`, `PrependScheme` in
  `src/pre_tokenizer.rs` and `src/pre_patterns.rs`) supporting `Split`
  (`Isolated`, `Removed`, `MergedWithPrevious`, `MergedWithNext`, `Contiguous`,
  `invert`), `ByteLevel`, `Metaspace` (`Always`, `First`, `Never`), `Digits`,
  `Bert`, and `Sequence`, plus built-in `PreTokenizer::from_gguf_pre` /
  `known_gguf_pre_names` parity across the `llama.cpp` `tokenizer.ggml.pre`
  family via pure-Rust `fancy-regex`.
- Subword encoders unified under `Model` (`src/model.rs`):
  - `BpeModel` and `BpeConfig` (`src/bpe.rs`) using an O(N log N) doubly-linked
    symbol list and min-heap priority queue, supporting explicit merges,
    SentencePiece score-reconstructed merges (`BpeModel::from_spm_scores`),
    `ignore_merges`, empty-merge vocabularies (`BpeModel::without_merges`),
    `<0xXX>` byte fallback, and `<unk>` fusion.
  - `UnigramModel` and `UnigramConfig` (`src/unigram.rs`) with a compact
    byte-prefix trie, `f64`-accumulated Viterbi dynamic programming, `<0xXX>`
    byte fallback, and `<unk>` fusion.
  - `WordPieceModel` and `WordPieceConfig` (`src/wordpiece.rs`,
    `src/unicode.rs`) supporting HuggingFace `##` continuing-subword and
    `llama.cpp` GGUF `bert` WPM initial-prefix modes.
- Composable decoder pipeline (`Decoder`, `DecoderRoute` in `src/decoder.rs`)
  supporting `ByteLevel`, `ByteFallback`, `Replace`, `Fuse`, `Strip`,
  `Metaspace`, `WordPiece`, and `Sequence`, with batch `Decoder::decode`,
  `Decoder::token_bytes`, and `Decoder::stream_route` validation.
- Linear-time, O(1)-memory streaming UTF-8 detokenizer (`StreamDecoder`,
  `StreamConfig` in `src/stream.rs`) with bounded incomplete-UTF-8 buffering,
  per-byte vs. per-sequence U+FFFD replacement, leading-space context handling,
  and explicit marker token passthrough.
- High-level `Tokenizer` and `TokenizerBuilder` (`src/tokenizer.rs`) wiring
  `encode`, `encode_with_specials`, `encode_literal`, `decode`, `decode_single`,
  `token_bytes`, `vocab_token_bytes`, `iter_vocab`, `stream_decoder`,
  BOS/EOS/UNK/PAD/EOT/EOG metadata, and runtime `add_special_token` /
  `with_added_special_token` registration.
- Format-agnostic GGUF metadata loader (`GgufTokenizerMeta`,
  `Tokenizer::from_gguf`, `check_sidecar_vocab`, `SidecarMismatch` in
  `src/gguf.rs`) supporting `gpt2` (all `tokenizer.ggml.pre` families and
  `normalizer.nfc`), `llama` / `gemma4` SentencePiece BPE (including Gemma-4
  `<eos>` control override), `t5` Unigram, and `bert` WordPiece.
- Pure-Rust HuggingFace `tokenizer.json` / `tokenizer_config.json` loaders
  (`Tokenizer::from_hf_json`, `Tokenizer::from_hf_str`,
  `Tokenizer::from_hf_json_with_config`, `Tokenizer::from_hf_file`,
  `Tokenizer::from_hf_dir` in `src/hf.rs`) covering `BPE`, `Unigram`, and
  `WordPiece` models, `added_tokens`, `normalizer`, `pre_tokenizer`, `decoder`,
  and `post_processor` (`TemplateProcessing`, `BertProcessing`,
  `RobertaProcessing`, `ByteLevel`, `Sequence`).
- Edge-case and `llama.cpp` GGUF parity test suites (`tests/edge_cases.rs`,
  `tests/gguf_parity.rs`, verified on 19/19 `ggml-vocab-*.gguf` fixtures and
  694/694 golden cases), plus CI, weekly cron (`cargo-deny`, `cargo-audit`,
  Miri), and crates.io publish workflows built on `kryptic-sh/actions`.

[Unreleased]: https://github.com/kryptic-sh/tknz/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/kryptic-sh/tknz/releases/tag/v0.1.0
