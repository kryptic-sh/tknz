# toks

[![CI](https://github.com/kryptic-sh/toks/actions/workflows/ci.yml/badge.svg)](https://github.com/kryptic-sh/toks/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A pure-Rust tokenizer for large language models, supporting GGUF-embedded
vocabularies and HuggingFace `tokenizer.json` files. `#![forbid(unsafe_code)]`,
zero C dependencies, and linear-time streaming UTF-8 detokenization.

## Goals

- **Zero C/C++ build dependencies**: pure Rust end-to-end so downstream runtimes
  such as [infr](https://github.com/kryptic-sh/infr) avoid Oniguruma, esaxx-rs,
  and C++ toolchains.
- **GGUF and HuggingFace parity**: load vocabularies from GGUF
  `tokenizer.ggml.*` metadata (GPT-2 byte-level BPE, Llama/Gemma SentencePiece)
  and HuggingFace `tokenizer.json` sidecars with sidecar-vs-GGUF consistency
  checks.
- **Linear-time streaming decode**: incremental UTF-8 assembly for byte-level,
  byte-fallback (`<0xXX>`), and metaspace (`▁`) decoders without re-decoding the
  full reply.
- **Constrained decoding ready**: expose raw token byte pieces and special-token
  metadata for `toktrie` / grammar-constrained generation.

See [docs/plan/core-tokenizer.md](docs/plan/core-tokenizer.md) for the
implementation roadmap.

## Minimum Rust version

1.85, the first release with edition 2024. CI builds and tests it.

## License

MIT, see [LICENSE](LICENSE).
