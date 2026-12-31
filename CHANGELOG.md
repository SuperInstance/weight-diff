# Changelog

## 0.3.0 — 2026-12-31

Additive minor answering experiment #14's tool request — *"quantized numeric
census in weight-diff"* (`data/exp14-task-vector-2026-12-30/RESULTS-section.md`,
0.3 asks) — and closing the 0.2 deferral note ("per-block digests … deferred
to 0.3 (not cheap in the scan loop)") by making it opt-in and streamed.
Every existing `weight-diff/v1` field serializes **byte-identically** with the
flags absent — pinned by `tests/byte_identity.rs` against the tagged v0.2.0
binary's output on a committed fixture pair (`tests/golden/`). CLI text and
exit codes (0/1/2) unchanged; the new `RESULT` lines appear only when a 0.3
flag ran.

- **Quantized numeric census** — `--numeric` / `Options::quant_census`:
  for each *differing* tensor, exact differing-block and raw differing-byte
  counts, plus dequantized delta stats (`mean_abs`/`max_abs`/`rmse`, f64
  accumulators) per tensor and a `by_dtype` grouping. Block layouts mirror
  `gguf-mmap` 0.3.0's compiled `ggml-common.h` table; decode supported for
  q4_0/q5_0/q8_0/q4_K/q5_K/q6_K/f16/f32/bf16. Unsupported dtype in a differing
  tensor → honest `"numeric: skipped <dtype>"` entry (counts kept, stats
  omitted), never a silent zero. Streaming by construction: one tensor, one
  chunk pair in RAM, two fixed 256-elem block buffers; only differing blocks
  are decoded. JSON gains a `numeric` tail section
  (`changed_tensors`/`changed_bytes_total`/`tensors`/`by_dtype`/`skipped`,
  key names mirroring #14's `exp14-census/v1`); text gains a `## numeric
  census` summary + `RESULT numeric_tensors=N …` line. Worked example — the
  sft1↔sft2 gemma3 pair of #14 (238 q4_0 tensors, 49,672,313 of 1,804,861,440
  bytes, all-f32-norms-identical LoRA signature) reproduced **exactly**,
  including per-tensor byte counts, in one pass (wall time below).
- **Per-block digests** — `--block-digests` [+ `--block-digests-max N`,
  default 1000]: SHA-256 (the family's KAT-verified hasher, sha256 keeps
  family discipline over a cheaper 64-bit hash) of every *differing* block of
  every *differing* tensor — equal blocks implied, so SHA work scales with
  changed data, not file size; past the cap the exact differing count and a
  `truncated` flag stay honest. Opt-in precisely because of the 0.2 deferral
  (per-block hashing multiplies SHA work in the scan loop). JSON gains a
  `block_digests` tail section (`alg`/`max_per_tensor`/`tensors[…blocks[…]]`).
- Chunk alignment: census chunks are aligned to the dtype's block size
  (`DType::type_size`), so a differing block never spans two chunks and
  census/digest indices are chunk-size invariant (test sweeps 18 B … 8 MiB
  chunks over a block-straddling-difference fixture).
- `meta_only` + census/digest flags: sections carry
  `"note": "not computed (meta_only)"` instead of misleading empties.
- Deps: `gguf-mmap` 0.3.0 (fixture writer `write_gguf` for tests; same
  DType block table, `f16_to_f32`/`bf16_to_f32` helpers, `Sha256`).
- CLI fix (bug-class, no output-format change): option values
  (`--chunk-mib N`, `--block-digests-max N`) are no longer counted as
  positional GGUF paths — `weight-diff a.gguf b.gguf --chunk-mib 4` used to
  error with "need exactly two GGUF paths".
- Tests: +6 lib (hand-computed per-format dequantization KATs), +5 census
  integration (exact per-dtype counts/stats by construction, numpy-style
  independent q4_0 oracle cross-check, chunk-boundary invariance,
  cap/truncation + sha256-of-raw-block digest verification, honest skip),
  +2 byte-identity (0.2 golden pin, additive-tail + RESULT CLI checks).
  Real-pair reproduction + timings (this machine, load ~6, one thread, warm
  page cache): sft1↔sft2 (2×2.37 GB, 444 tensors) baseline 45.7 s, `--numeric`
  census 49.3 s (+8%), census+`--block-digests` (cap 1000) 51.0 s (+12%);
  census reproduced #14's numpy census EXACTLY — 238 tensors,
  changed_bytes_total 49,672,313, per-tensor byte counts identical
  (`census-own.json` cross-check, names + bytes 238/238 match). Synthetic cost
  sweep (2×210 MB q4_0, 232,800/11.64M blocks differing): baseline 4.0 s,
  +census 4.1 s (+2.5%), +capped digests 4.0 s, +uncapped digests (all
  differing blocks hashed, 232,800 entries) 4.9 s (+22.5%) — the multiplier
  scales with changed data, not file size, exactly the property that makes the
  0.2 deferral safe to ship as opt-in.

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
