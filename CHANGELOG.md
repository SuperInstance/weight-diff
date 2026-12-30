# Changelog

## 0.1.0 — 2026-12-30

First release.

- Streaming tensor-by-tensor GGUF diff on `gguf-mmap` 0.1.2: incremental SHA-256, exact byte
  compare, chunk-aligned quantized-block counting, f64 numeric stats (differing/sign-flips/
  max_abs/RMS/cosine) for f32/f16/bf16.
- Metadata diff (added/removed/changed keys, rendered values); structural statuses
  (ShapeDiffer/DTypeDiffer/OnlyA/OnlyB).
- Hand-rolled `weight-diff/v1` JSON schema (no serde); CLI with diff-style exit codes
  (0/1/2), `--json`, `--meta-only`, `--chunk-mib`, `--only-changed`/`--all`.
- Validated on real models: 350 MB Q4_K_M self-diff all-equal; 0.6B BF16 self-diff cosine
  exactly 1.0; 8 MiB vs 4 KiB chunking digest-invariant.
