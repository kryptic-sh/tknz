# Changelog

All notable changes to this crate will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Initial `toks` crate scaffold with `#![forbid(unsafe_code)]`, typed `Error`
  and `Result`, and core `TokenId`, `TokenKind`, and `SpecialToken` types.
- Implementation plan in `docs/plan/core-tokenizer.md`.
- CI, weekly cron (`cargo-deny`, `cargo-audit`, Miri), and crates.io publish
  workflows built on `kryptic-sh/actions`.

[Unreleased]: https://github.com/kryptic-sh/toks/commits/main
