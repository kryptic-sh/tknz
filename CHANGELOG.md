# Changelog

All notable changes to this crate will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Initial `toks` crate scaffold with `#![forbid(unsafe_code)]`, typed `Error`
  and `Result`, and core `TokenId`, `TokenKind`, and `SpecialToken` types.
- `Vocab` and `VocabBuilder` (`src/vocab.rs`) storing token pieces, kinds,
  optional scores, and special-token metadata with lookup and decode-skip
  helpers.
- `SpecialMatcher`, `SpecialStrip`, `Segment`, and `should_skip_on_decode`
  (`src/special.rs`) for deterministic longest-match special and user-defined
  token partitioning with `lstrip`, `rstrip`, `single_word`, and `normalized`
  support.
- Implementation plan in `docs/plan/core-tokenizer.md`.
- CI, weekly cron (`cargo-deny`, `cargo-audit`, Miri), and crates.io publish
  workflows built on `kryptic-sh/actions`.

[Unreleased]: https://github.com/kryptic-sh/toks/commits/main
