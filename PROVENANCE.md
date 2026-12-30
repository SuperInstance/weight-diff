# PROVENANCE

Clean-room Rust implementation (2026-12-30, Jetson Thor) of tensor-by-tensor GGUF comparison.

- **Format knowledge**: the published GGUF specification (`ggml-org/ggml` `docs/gguf.md`) and
  the sibling `gguf-mmap` crate (this workspace's reader, itself clean-room).
- **Concept-level inspiration**: `Aero-by-AI/gguf-diff` (MIT) — "compare two GGUF files tensor
  by tensor" — known from its one-line public description during a repo inventory. Its source
  was NOT cloned, read, or translated before or during this implementation. Attribution is
  given because the idea of a tensor-wise GGUF comparator is theirs in the ecosystem; the
  design here (streaming incremental SHA-256 via `gguf_mmap::Sha256`, chunk-aligned block
  counting, f64 numeric accumulators with cosine/RMS/sign-flip stats, the `weight-diff/v1`
  JSON schema, diff-style exit codes) follows from gguf-mmap's API and fleet conventions.
- **Validation**: synthetic golden files + real multi-GB fixtures owned locally (nothing
  redistributed).

MIT OR Apache-2.0. If a future version translates Aero-by-AI code directly, that version will
be AGPL-or-MIT-per-source and this file will say so.
