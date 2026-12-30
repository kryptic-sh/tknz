# Changelog

All notable changes to this crate will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Initial `tknz` crate scaffold with `#![forbid(unsafe_code)]`, typed `Error`
  and `Result`, and core `TokenId`, `TokenKind`, and `SpecialToken` types.
- `Vocab` and `VocabBuilder` (`src/vocab.rs`) storing token pieces, kinds,
  optional scores, and special-token metadata with lookup and decode-skip
  helpers.
- `SpecialMatcher`, `SpecialStrip`, `Segment`, and `should_skip_on_decode`
  (`src/special.rs`) for deterministic longest-match special and user-defined
  token partitioning with `lstrip`, `rstrip`, `single_word`, and `normalized`
  support.
- GPT-2 256-byte bijection (`byte_to_char`, `char_to_byte`, `encode_bytes`,
  `decode_bytes` in `src/byte_level.rs`) backed by O(1) constant lookup tables.
- Composable text normalizers (`Normalizer`, `ReplacePattern` in
  `src/normalizer.rs`) supporting `Identity`, literal and regex `Replace`,
  `Prepend`, `Strip`, `Nfc`, `Nfkc`, and `Sequence`.
- Pre-tokenizers (`PreTokenizer`, `SplitBehavior`, `PrependScheme` in
  `src/pre_tokenizer.rs`) supporting `Split`, `ByteLevel`, `Metaspace`,
  `Digits`, `Sequence`, and built-in `PreTokenizer::from_gguf_pre` regex tables
  for all modern GGUF BPE model families via pure-Rust `fancy-regex`.
- BPE and SentencePiece BPE encoder (`BpeModel`, `BpeConfig` in `src/bpe.rs`)
  using an O(N log N) doubly-linked symbol list and min-heap priority queue,
  supporting explicit merges, SentencePiece score-reconstructed merges
  (`BpeModel::from_spm_scores`), `ignore_merges`, empty-merge vocabularies
  (`BpeModel::without_merges`), `<0xXX>` byte fallback, and `<unk>` fusion.
- Unigram Viterbi encoder (`UnigramModel`, `UnigramConfig` in `src/unigram.rs`)
  with a compact byte-prefix trie, `f64`-accumulated log-probability Viterbi
  dynamic programming, `<0xXX>` byte fallback, and `<unk>` fusion.
- Unified `Model` enum (`src/model.rs`) dispatching `Model::Bpe` and
  `Model::Unigram` encoding through `Model::encode_piece`.
- Composable decoder pipeline (`Decoder`, `DecoderRoute` in `src/decoder.rs`)
  supporting `ByteLevel`, `ByteFallback`, `Replace`, `Fuse`, `Strip`,
  `Metaspace`, and `Sequence`, batch `Decoder::decode` with token-ID validation
  and special/user-defined filtering, and `Decoder::stream_route` validation.
- Linear-time, O(1)-memory streaming UTF-8 detokenizer (`StreamDecoder`,
  `StreamConfig` in `src/stream.rs`) with bounded incomplete-UTF-8 buffering,
  per-byte vs. per-sequence U+FFFD replacement, leading-space context handling,
  and explicit marker token passthrough.
- High-level `Tokenizer` and `TokenizerBuilder` (`src/tokenizer.rs`) wiring
  `Vocab`, `SpecialMatcher`, `Normalizer`, `PreTokenizer`, `Model`, `Decoder`,
  boundary/EOG token IDs, `encode`, `encode_literal`, `decode`,
  `stream_decoder`, and runtime `with_added_special_token` registration.
- Format-agnostic GGUF metadata loader (`GgufTokenizerMeta`,
  `Tokenizer::from_gguf`, `check_sidecar_vocab`, `SidecarMismatch` in
  `src/gguf.rs`) supporting `gpt2` (with all `tokenizer.ggml.pre` families and
  `kimi-k2` merge-less vocabularies), `llama` / `gemma4` SentencePiece BPE
  (including Gemma-4 `<eos>` control override), and `t5` Unigram.
- Pure-Rust HuggingFace `tokenizer.json` loader (`Tokenizer::from_hf_json`,
  `Tokenizer::from_hf_file` in `src/hf.rs`) covering `BPE` and `Unigram` models,
  `added_tokens`, `normalizer`, `pre_tokenizer`, `decoder`, and `post_processor`
  (`TemplateProcessing`, `ByteLevel`, `Sequence`).
- Implementation plan in `docs/plan/core-tokenizer.md`.
- CI, weekly cron (`cargo-deny`, `cargo-audit`, Miri), and crates.io publish
  workflows built on `kryptic-sh/actions`.

[Unreleased]: https://github.com/kryptic-sh/tknz/commits/main
