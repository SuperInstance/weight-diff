# weight-diff

**Tensor-by-tensor diff of two GGUF model files** — what a fine-tune, merge, quantization
pass, or live edit actually changed. Built on [`gguf-mmap`](https://crates.io/crates/gguf-mmap);
zero other dependencies; streams tensors in chunks, so multi-GB files never materialize in RAM.

Per tensor you get:

- **byte identity** — incremental SHA-256 both sides plus exact compare;
- **numeric stats** (f32/f16/bf16) — differing elements, sign flips, max |Δ|, RMS Δ, cosine
  similarity (f64 accumulators);
- **block stats** (quantized types) — how many q4_K/q6_K/… blocks differ;
- **structure** — shape/dtype mismatches, tensors present on only one side;
- **metadata diff** — keys added, removed, changed (rendered values);
- **whole-file content digests** (0.2.0) — `a_sha256` / `b_sha256` in the report and JSON
  (streaming, 1 MiB chunks) anchor a diff by content, not path; `null` with `--meta-only`,
  which stays a fast catalog check.

## CLI

```console
$ weight-diff base.gguf finetune.gguf
# weight-diff v1
# A: base.gguf (arch qwen3)
# B: finetune.gguf (arch qwen3)
## metadata: 0 only_a, 0 only_b, 1 changed
META general.name : "Base" -> "Finetune"
## tensors: total 267 equal 260 bytes_differ 7 shape 0 dtype 0 only_a 0 only_b 0
TENSOR blk.15.attn_output.weight BytesDiffer dims [2048] -> [2048] q4_K -> q4_K elems ... blocks 12/16
## verdict: DIFFERENCES
$ echo $?
1
```

Exit codes: `0` identical · `1` differences · `2` error — diff(1)-style, script-friendly.
`--json` emits the stable `weight-diff/v1` schema (quilt-cell-ready); `--meta-only` skips tensor
data (fast catalog check); `--chunk-mib N` tunes streaming; `--all` lists equal tensors too.

## Library

```rust
use weight_diff::{diff, Options};
let report = diff("a.gguf", "b.gguf", &Options::default())?;
for t in report.tensors.iter().filter(|t| t.status != weight_diff::TensorStatus::Equal) {
    println!("{} {:?}", t.name, t.status);
}
# Ok::<(), gguf_mmap::Error>(())
```

## Validation

- Synthetic suite: every `TensorStatus`, exact numeric expectations (RMS/max/sign-flips),
  quantized block counting, chunk-size invariance, JSON schema smoke, whole-file digest
  agreement with `sha256sum(1)` (KAT fallback), `meta_only` digest nulls.
- Real-model fixtures (skipped gracefully when absent): a 350 MB Q4_K_M self-diff (all tensors
  byte-identical, digests stable), a small real-file self-diff (identical `a_sha256` == `b_sha256`,
  verdict IDENTICAL, `sha256sum(1)`-verified; override via `WDIFF_SMALL_FIXTURE`), and a 0.6B BF16
  self-diff (cosine exactly 1.0, max_abs 0.0), plus 8 MiB-vs-4 KiB chunking digest invariance on
  the real file.

## Why

Weight-space editing is only trustworthy if you can *prove* what changed — and prove an undo
restored byte-exactly (pair with `gguf-mmap`'s witnessed journal: patch → diff → undo → diff →
IDENTICAL). Fine-tune provenance, merge audits, and quantization comparisons all reduce to the
same question: which tensors moved, by how much, in how many blocks?

## Provenance & license

Clean-room implementation on the published GGUF specification; concept-level inspiration from
the MIT-licensed `Aero-by-AI/gguf-diff` (no code read or translated — see PROVENANCE.md).
`MIT OR Apache-2.0`.
