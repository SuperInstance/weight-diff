# Changelog

## 0.2.0 — 2026-12-30

Additive minor from the grid-PoC P3 run (fleet-handoff
`data/grid-poc-2026-12-30/POC-REPORT.md`, friction F2). Every existing
`weight-diff/v1` field serializes byte-identically; CLI text output and exit
codes (0/1/2) are unchanged.

- **Whole-file content digests** — the report gains `a_sha256` / `b_sha256`:
  streaming SHA-256 over each file (1 MiB chunks, never materialized in RAM),
  reusing the KAT-verified `gguf_mmap::Sha256` the per-tensor digests already
  use. In the JSON they are appended as tail keys after `summary`. Diff cells
  can now be content-anchored (`gguf.diff.<sha12-A>.<sha12-B>`, crate-family
  design §1.3 rule 1) instead of falling back to basename slugs. `null` under
  `--meta-only`, which keeps its fast-catalog-check promise (no data pass).
- **Per-block/per-tensor digests** — per-tensor digests already existed
  (`sha256_a`/`sha256_b`). Per-*block* digests are not trivially cheap in the
  existing scan loop (one hasher instance per quantization block would
  multiply the SHA work per chunk); deferred as a 0.3 candidate.
- Tests: synthetic differing files → digests differ and cross-check against
  `sha256sum(1)` (hasher KAT fallback when the tool is absent); small real-file
  self-diff → identical digests, verdict IDENTICAL; `meta_only` → nulls; JSON
  shape smoke.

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
