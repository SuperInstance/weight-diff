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
- **0.3.0 census dequantization** (`src/census.rs`): the q4_0/q5_0/q8_0/q4_K/q5_K/q6_K block
  layouts and decode semantics implement the formats as published in the GGUF/GGML quantization
  documentation, using the same compiled block-size table `gguf-mmap`'s `DType` carries
  (`ggml-common.h` `sizeof(block_*)` values). No upstream C source was cloned, read into a
  transcriber, or translated; correctness is pinned by hand-computed per-format unit KATs, an
  independent numpy-style q4_0 oracle test, and the exact per-tensor reproduction of fleet
  experiment #14's independent numpy census over the sft1↔sft2 pair (238 tensors,
  49,672,313 differing bytes, byte-exact name+count match).
- **0.3.0 byte-identity pin**: `tests/golden/report-0.2.0.json` was produced by the tagged
  v0.2.0 build (`git worktree` at tag v0.2.0) running its own CLI over the committed fixture
  pair; the 0.3 test suite asserts byte equality with flags absent.

MIT OR Apache-2.0. If a future version translates Aero-by-AI code directly, that version will
be AGPL-or-MIT-per-source and this file will say so.
