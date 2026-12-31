//! # weight-diff
//!
//! Compare two [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
//! model files tensor by tensor and metadata key by key. Built on
//! [`gguf_mmap`]; zero other dependencies; streams tensors in chunks so
//! multi-GB files never materialize in RAM.
//!
//! What a comparison tells you per tensor:
//!
//! * **byte identity** — incremental SHA-256 of each side plus exact byte compare;
//! * **numeric stats** (f32/f16/bf16 tensors) — differing element count, sign
//!   flips, max |Δ|, RMS Δ, and cosine similarity, all accumulated in f64;
//! * **block stats** (quantized tensors) — how many quantization blocks differ
//!   (a q4_K edit touches whole 256-element blocks; this counts them);
//! * **structural mismatch** — shape or dtype differences, tensors present on
//!   only one side;
//! * **metadata diff** — keys only in A, only in B, or changed (rendered values);
//! * **whole-file content digests** — `a_sha256`/`b_sha256` (streaming SHA-256
//!   of each file, 0.2.0) so diff cells can be content-anchored by digest
//!   instead of path; `None`/`null` under `meta_only`, which stays a fast
//!   catalog check;
//! * **quantized numeric census** (0.3.0, opt-in `quant_census`) — for every
//!   differing tensor: exact differing-block/byte counts plus dequantized
//!   delta stats (mean_abs/max_abs/rmse, f64) per tensor and grouped per
//!   dtype, over q4_0/q5_0/q8_0/q4_K/q5_K/q6_K/f16/f32/bf16; unsupported
//!   dtypes are listed as skipped, never as zeros;
//! * **per-block digests** (0.3.0, opt-in `block_digests`) — SHA-256 pairs of
//!   differing blocks (differing tensors only), capped per tensor with an
//!   honest truncation flag. Both sections are additive JSON tail keys; with
//!   the flags absent every byte of the 0.2 report is reproduced.
//!
//! Use cases: verify a fine-tune changed what it claims (and nothing else),
//! audit a merge, prove an edit was undone byte-exactly (pair with
//! `gguf-mmap`'s undo journal), compare a quantization against its source.
//!
//! ```no_run
//! use weight_diff::{diff, Options};
//!
//! let report = diff("model-a.gguf", "model-b.gguf", &Options::default()).unwrap();
//! println!("{}", report.to_json(false)); // stable JSON schema (quilt-cell friendly)
//! assert!(report.summary.tensors_total > 0);
//! ```
//!
//! Exit-code convention for the CLI: `0` identical, `1` differences, `2` error.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gguf_mmap::{bf16_to_f32, f16_to_f32, DType, Error, GgufFile, Sha256, Value};

mod census;
pub use census::{census_supported, dequant_block, BlockDigest, BlockDigests, Census, MAX_BLOCK_ELEMS};

/// Crate result alias (errors come from the GGUF layer).
pub type Result<T> = std::result::Result<T, Error>;

/// How one tensor comparison ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorStatus {
    /// Byte-identical data.
    Equal,
    /// Same shape+dtype, bytes differ.
    BytesDiffer,
    /// Dimensions differ.
    ShapeDiffer,
    /// Same dimensions, different ggml type.
    DTypeDiffer,
    /// Only in file A.
    OnlyA,
    /// Only in file B.
    OnlyB,
}

impl TensorStatus {
    fn as_str(self) -> &'static str {
        match self {
            TensorStatus::Equal => "equal",
            TensorStatus::BytesDiffer => "bytes_differ",
            TensorStatus::ShapeDiffer => "shape_differ",
            TensorStatus::DTypeDiffer => "dtype_differ",
            TensorStatus::OnlyA => "only_a",
            TensorStatus::OnlyB => "only_b",
        }
    }
}

/// Exact numeric comparison of two float-ish tensors (f64 accumulators).
#[derive(Clone, Debug, Default)]
pub struct NumericStats {
    /// Elements compared.
    pub n_elems: u64,
    /// Elements whose raw codes differ.
    pub differing: u64,
    /// Elements whose signs differ (both nonzero).
    pub sign_flips: u64,
    /// Largest absolute difference.
    pub max_abs: f64,
    sum_sq: f64,
    dot: f64,
    norm_a: f64,
    norm_b: f64,
}

impl NumericStats {
    /// Root-mean-square difference.
    pub fn rms(&self) -> f64 {
        if self.n_elems == 0 { 0.0 } else { (self.sum_sq / self.n_elems as f64).sqrt() }
    }
    /// Cosine similarity between the two tensors (0 when either norm is 0).
    pub fn cosine(&self) -> f64 {
        let d = (self.norm_a * self.norm_b).sqrt();
        if d == 0.0 { 0.0 } else { self.dot / d }
    }
}

/// The comparison result for one tensor name.
#[derive(Clone, Debug)]
pub struct TensorDiff {
    /// Tensor name.
    pub name: String,
    /// Outcome.
    pub status: TensorStatus,
    /// Dims in A (empty for OnlyB).
    pub dims_a: Vec<u64>,
    /// Dims in B (empty for OnlyA).
    pub dims_b: Vec<u64>,
    /// Dtype in A.
    pub dtype_a: DType,
    /// Dtype in B.
    pub dtype_b: DType,
    /// Streaming SHA-256 of A's tensor bytes (None for OnlyB / unknown dtype).
    pub sha256_a: Option<String>,
    /// Streaming SHA-256 of B's tensor bytes.
    pub sha256_b: Option<String>,
    /// Byte length (when shapes+dtypes match).
    pub byte_len: Option<u64>,
    /// Numeric stats when both sides widen to f32 (same f32/f16/bf16 dtype).
    pub numeric: Option<NumericStats>,
    /// (differing_blocks, total_blocks) for quantized dtypes with known block size.
    pub blocks: Option<(u64, u64)>,
    /// Quantized numeric census (0.3.0, `Options::quant_census`): per-block
    /// differing/byte counts plus dequantized delta stats. Present for
    /// same-shape+dtype compared tensors when the census ran; unsupported
    /// dtypes are carried with `supported = false` (counts only, never a
    /// silent zero). `None` when the flag was not requested.
    pub census: Option<Census>,
    /// Per-block digests of differing blocks (0.3.0, `Options::block_digests`).
    /// `None` when the flag was not requested.
    pub digests: Option<BlockDigests>,
}

/// One changed metadata key.
#[derive(Clone, Debug)]
pub struct MetaChange {
    /// Metadata key.
    pub key: String,
    /// Rendered value in A.
    pub a: String,
    /// Rendered value in B.
    pub b: String,
}

/// Metadata comparison.
#[derive(Clone, Debug, Default)]
pub struct MetaDiff {
    /// Keys only in A.
    pub only_a: Vec<String>,
    /// Keys only in B.
    pub only_b: Vec<String>,
    /// Keys in both with different values.
    pub changed: Vec<MetaChange>,
}

/// Aggregate counts.
#[derive(Clone, Debug, Default)]
pub struct Summary {
    /// Union of tensor names.
    pub tensors_total: usize,
    /// Byte-identical tensors.
    pub equal: usize,
    /// Same shape+dtype, bytes differ.
    pub bytes_differ: usize,
    /// Shape mismatches.
    pub shape_differ: usize,
    /// Dtype mismatches.
    pub dtype_differ: usize,
    /// Only in A.
    pub only_a: usize,
    /// Only in B.
    pub only_b: usize,
    /// Metadata keys changed/added/removed (total).
    pub meta_changed: usize,
}

/// A full comparison report.
#[derive(Clone, Debug)]
pub struct DiffReport {
    /// Path of file A.
    pub path_a: PathBuf,
    /// Path of file B.
    pub path_b: PathBuf,
    /// Architecture strings (general.architecture).
    pub arch_a: Option<String>,
    /// Architecture of B.
    pub arch_b: Option<String>,
    /// Metadata comparison.
    pub meta: MetaDiff,
    /// Per-tensor comparisons, in A's directory order then B-only names.
    pub tensors: Vec<TensorDiff>,
    /// Aggregate counts.
    pub summary: Summary,
    /// Whole-file streaming SHA-256 of A (`None` under `meta_only`, which skips
    /// data passes by design, or if the file becomes unreadable). The content
    /// anchor for diff cells — grid PoC friction F2: paths alone forced
    /// basename-slug addresses.
    pub a_sha256: Option<String>,
    /// Whole-file streaming SHA-256 of B.
    pub b_sha256: Option<String>,
    /// `true` when the quantized numeric census ran (`Options::quant_census`);
    /// controls whether the JSON gains the additive `numeric` tail section.
    pub numeric_enabled: bool,
    /// `true` when per-block digests ran (`Options::block_digests`); controls
    /// the additive `block_digests` tail section.
    pub digests_enabled: bool,
    /// Per-tensor block-digest cap applied (report field for honesty).
    pub block_digests_max: usize,
    /// `false` when the data pass was skipped (`meta_only`), in which case the
    /// opt-in sections carry a note instead of (misleadingly empty) results.
    pub data_compared: bool,
}

impl DiffReport {
    /// `true` when anything at all differs (metadata or tensors).
    pub fn any_differences(&self) -> bool {
        self.summary.equal + 0 != self.summary.tensors_total
            || self.summary.meta_changed != 0
    }

    /// Serialize to the stable JSON schema (hand-rolled, no serde).
    pub fn to_json(&self, _pretty: bool) -> String {
        let mut o = String::from("{\"schema\":\"weight-diff/v1\",\"a\":");
        o.push_str(&jstr(&self.path_a.to_string_lossy()));
        o.push_str(",\"b\":");
        o.push_str(&jstr(&self.path_b.to_string_lossy()));
        o.push_str(",\"arch_a\":");
        o.push_str(&jopt(self.arch_a.as_deref()));
        o.push_str(",\"arch_b\":");
        o.push_str(&jopt(self.arch_b.as_deref()));
        o.push_str(",\"meta\":{\"only_a\":");
        o.push_str(&jarrs(&self.meta.only_a));
        o.push_str(",\"only_b\":");
        o.push_str(&jarrs(&self.meta.only_b));
        o.push_str(",\"changed\":[");
        for (i, c) in self.meta.changed.iter().enumerate() {
            if i > 0 { o.push(','); }
            o.push_str(&format!("{{\"key\":{},\"a\":{},\"b\":{}}}", jstr(&c.key), jstr(&c.a), jstr(&c.b)));
        }
        o.push_str("]},\"tensors\":[");
        for (i, t) in self.tensors.iter().enumerate() {
            if i > 0 { o.push(','); }
            o.push_str(&format!(
                "{{\"name\":{},\"status\":\"{}\",\"dims_a\":{},\"dims_b\":{},\"dtype_a\":\"{}\",\"dtype_b\":\"{}\",\"sha256_a\":{},\"sha256_b\":{},\"byte_len\":{}",
                jstr(&t.name), t.status.as_str(), ju64s(&t.dims_a), ju64s(&t.dims_b),
                t.dtype_a, t.dtype_b,
                match &t.sha256_a { Some(s) => jstr(s), None => "null".into() },
                match &t.sha256_b { Some(s) => jstr(s), None => "null".into() },
                match t.byte_len { Some(n) => n.to_string(), None => "null".into() },
            ));
            match &t.numeric {
                Some(n) => o.push_str(&format!(
                    ",\"numeric\":{{\"n_elems\":{},\"differing\":{},\"sign_flips\":{},\"max_abs\":{:e},\"rms\":{:e},\"cosine\":{:.17}}}",
                    n.n_elems, n.differing, n.sign_flips, n.max_abs, n.rms(), n.cosine()
                )),
                None => o.push_str(",\"numeric\":null"),
            }
            match t.blocks {
                Some((d, tot)) => o.push_str(&format!(",\"blocks\":{{\"differing\":{d},\"total\":{tot}}}")),
                None => o.push_str(",\"blocks\":null"),
            }
            o.push('}');
        }
        o.push_str(&format!(
            "],\"summary\":{{\"tensors_total\":{},\"equal\":{},\"bytes_differ\":{},\"shape_differ\":{},\"dtype_differ\":{},\"only_a\":{},\"only_b\":{},\"meta_changed\":{}}}",
            self.summary.tensors_total, self.summary.equal, self.summary.bytes_differ,
            self.summary.shape_differ, self.summary.dtype_differ, self.summary.only_a,
            self.summary.only_b, self.summary.meta_changed
        ));
        // 0.2.0 (grid PoC F2): whole-file content digests, additive tail keys —
        // every field above serializes byte-identically to 0.1.0.
        o.push_str(",\"a_sha256\":");
        o.push_str(&jopt(self.a_sha256.as_deref()));
        o.push_str(",\"b_sha256\":");
        o.push_str(&jopt(self.b_sha256.as_deref()));
        // 0.3.0: additive tail sections, present ONLY when the opt-in flags
        // ran. Flags absent => the JSON is byte-identical to 0.2.0 (pinned by
        // tests/golden + tests/byte_identity.rs).
        if self.numeric_enabled {
            self.push_numeric_json(&mut o);
        }
        if self.digests_enabled {
            self.push_digests_json(&mut o);
        }
        o.push('}');
        o
    }

    /// Census view of the differing tensors: (supported entries, skipped).
    fn census_split(&self) -> (Vec<&TensorDiff>, Vec<&TensorDiff>) {
        let mut ok = Vec::new();
        let mut sk = Vec::new();
        for t in &self.tensors {
            if t.status == TensorStatus::BytesDiffer {
                match &t.census {
                    Some(c) if c.supported => ok.push(t),
                    Some(_) => sk.push(t),
                    None => {}
                }
            }
        }
        (ok, sk)
    }

    /// Differing tensors the census produced dequantized stats for.
    pub fn numeric_tensors(&self) -> usize {
        self.census_split().0.len()
    }
    /// Differing tensors the census could not dequantize (unknown dtype —
    /// reported honestly as skipped, never silently zero).
    pub fn numeric_skipped(&self) -> usize {
        self.census_split().1.len()
    }
    /// Raw differing bytes over all census-covered tensors (supported +
    /// skipped; counts need no dequant). `None` when the census flag was off.
    pub fn numeric_bytes_differing(&self) -> Option<u64> {
        if !self.numeric_enabled || !self.data_compared { return None; }
        let (ok, sk) = self.census_split();
        Some(ok.iter().chain(sk.iter()).map(|t| t.census.as_ref().unwrap().bytes_differing).sum())
    }
    /// Differing tensors that received block digests. `None` when the flag was off.
    pub fn digest_tensor_count(&self) -> Option<usize> {
        if !self.digests_enabled || !self.data_compared { return None; }
        Some(self.tensors.iter().filter(|t| t.status == TensorStatus::BytesDiffer
            && t.digests.as_ref().map_or(false, |d| d.blocks_differing > 0)).count())
    }
    /// Block-digest entries emitted in total (capped per tensor).
    pub fn digest_entry_count(&self) -> Option<usize> {
        if !self.digests_enabled || !self.data_compared { return None; }
        Some(self.tensors.iter().filter_map(|t| t.digests.as_ref()).map(|d| d.entries.len()).sum())
    }
    /// Tensors whose digest lists hit `block_digests_max` (truncation honesty).
    pub fn digest_truncated_count(&self) -> Option<usize> {
        if !self.digests_enabled || !self.data_compared { return None; }
        Some(self.tensors.iter().filter(|t| t.digests.as_ref().map_or(false, |d| d.truncated)).count())
    }

    fn push_numeric_json(&self, o: &mut String) {
        o.push_str(",\"numeric\":{");
        if !self.data_compared {
            o.push_str("\"note\":\"not computed (meta_only)\",\"changed_tensors\":0,\"changed_bytes_total\":0,\"tensors\":[],\"by_dtype\":{},\"skipped\":[]}");
            return;
        }
        let (ok, sk) = self.census_split();
        let cbytes: u64 = ok.iter().chain(sk.iter())
            .map(|t| t.census.as_ref().unwrap().bytes_differing).sum();
        o.push_str(&format!("\"changed_tensors\":{},\"changed_bytes_total\":{},\"tensors\":[",
            ok.len() + sk.len(), cbytes));
        for (i, t) in ok.iter().enumerate() {
            if i > 0 { o.push(','); }
            let c = t.census.as_ref().unwrap();
            o.push_str(&format!(
                "{{\"name\":{},\"dtype\":\"{}\",\"blocks_differing\":{},\"blocks_total\":{},\"bytes_differing\":{},\"n_elems\":{},\"mean_abs\":{:e},\"max_abs\":{:e},\"rmse\":{:e}}}",
                jstr(&t.name), t.dtype_a, c.blocks_differing, c.blocks_total, c.bytes_differing, c.n_elems,
                c.mean_abs(), c.max_abs, c.rmse()));
        }
        o.push_str("],\"by_dtype\":{");
        struct Agg { tensors: usize, blocks: u64, bytes: u64, elems: u64, sum_abs: f64, sum_sq: f64, max_abs: f64 }
        let mut agg: std::collections::BTreeMap<String, Agg> = Default::default();
        for t in &ok {
            let c = t.census.as_ref().unwrap();
            let a = agg.entry(t.dtype_a.to_string()).or_insert(Agg {
                tensors: 0, blocks: 0, bytes: 0, elems: 0, sum_abs: 0.0, sum_sq: 0.0, max_abs: 0.0,
            });
            a.tensors += 1;
            a.blocks += c.blocks_differing;
            a.bytes += c.bytes_differing;
            a.elems += c.n_elems;
            a.sum_abs += c.sum_abs;
            a.sum_sq += c.sum_sq;
            if c.max_abs > a.max_abs { a.max_abs = c.max_abs; }
        }
        for (i, (k, a)) in agg.iter().enumerate() {
            if i > 0 { o.push(','); }
            let mean = if a.elems == 0 { 0.0 } else { a.sum_abs / a.elems as f64 };
            let rmse = if a.elems == 0 { 0.0 } else { (a.sum_sq / a.elems as f64).sqrt() };
            o.push_str(&format!(
                "{}:{{\"tensors\":{},\"blocks_differing\":{},\"bytes_differing\":{},\"n_elems\":{},\"mean_abs\":{:e},\"max_abs\":{:e},\"rmse\":{:e}}}",
                jstr(&k), a.tensors, a.blocks, a.bytes, a.elems, mean, a.max_abs, rmse));
        }
        o.push_str("},\"skipped\":[");
        for (i, t) in sk.iter().enumerate() {
            if i > 0 { o.push(','); }
            let c = t.census.as_ref().unwrap();
            o.push_str(&format!(
                "{{\"name\":{},\"dtype\":\"{}\",\"note\":\"numeric: skipped {}\",\"blocks_differing\":{},\"blocks_total\":{},\"bytes_differing\":{}}}",
                jstr(&t.name), t.dtype_a, t.dtype_a, c.blocks_differing, c.blocks_total, c.bytes_differing));
        }
        o.push_str("]}");
    }

    fn push_digests_json(&self, o: &mut String) {
        o.push_str(&format!(",\"block_digests\":{{\"alg\":\"sha256\",\"max_per_tensor\":{}", self.block_digests_max));
        if !self.data_compared {
            o.push_str(",\"note\":\"not computed (meta_only)\",\"tensors\":[]}");
            return;
        }
        // Entries cover DIFFERING blocks of differing tensors only (equal
        // blocks are implied equal); SHA work scales with changed data, and
        // the list caps at max_per_tensor with an honest `truncated` flag.
        o.push_str(",\"tensors\":[");
        let mut first = true;
        for t in &self.tensors {
            if t.status != TensorStatus::BytesDiffer { continue; }
            let d = match &t.digests { Some(d) if d.blocks_differing > 0 => d, _ => continue };
            if !first { o.push(','); }
            first = false;
            o.push_str(&format!(
                "{{\"name\":{},\"block_bytes\":{},\"blocks_total\":{},\"blocks_differing\":{},\"truncated\":{}",
                jstr(&t.name), d.block_bytes, d.blocks_total, d.blocks_differing, d.truncated));
            o.push_str(",\"blocks\":[");
            for (i, e) in d.entries.iter().enumerate() {
                if i > 0 { o.push(','); }
                o.push_str(&format!("{{\"i\":{},\"offset\":{},\"a\":{},\"b\":{}}}",
                    e.i, e.offset, jstr(&e.a), jstr(&e.b)));
            }
            o.push_str("]}");
        }
        o.push_str("]}");
    }
}

/// Diff options.
#[derive(Clone, Debug)]
pub struct Options {
    /// Compute numeric stats for f32/f16/bf16 tensors (default true).
    pub numeric: bool,
    /// Streaming chunk size in bytes (default 8 MiB; adjusted per dtype).
    pub chunk_bytes: usize,
    /// Compare metadata only; skip tensor data (default false).
    pub meta_only: bool,
    /// Quantized numeric census (0.3.0, opt-in; CLI `--numeric`): for every
    /// differing tensor, count differing blocks/bytes exactly and accumulate
    /// dequantized delta stats (mean_abs/max_abs/rmse) per tensor and per
    /// dtype. Streams block-by-block inside the existing chunk loop — one
    /// tensor, one chunk pair in memory at a time. Default false: the census
    /// adds a byte walk + decodes on differing data, so the 0.2 fast path
    /// stays untouched unless asked.
    pub quant_census: bool,
    /// Per-block SHA-256 digests of differing blocks (0.3.0, opt-in; CLI
    /// `--block-digests`). This is the 0.2 deferral ("per-block hashing would
    /// multiply SHA work per chunk"): kept opt-in, hashed only for blocks
    /// whose raw bytes differ, capped at `block_digests_max` per tensor.
    pub block_digests: bool,
    /// Cap on emitted block-digest entries per tensor (default 1000). The
    /// differing-block *count* is always exact; `truncated` marks a capped
    /// tensor. 0 means "count only, no entries".
    pub block_digests_max: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            numeric: true,
            chunk_bytes: 8 << 20,
            meta_only: false,
            quant_census: false,
            block_digests: false,
            block_digests_max: 1000,
        }
    }
}

/// Whole-file streaming SHA-256 (1 MiB chunks; the file never materializes in
/// RAM — the same promise as the tensor scan). Reuses [`gguf_mmap::Sha256`],
/// the KAT-verified hasher the per-tensor digests already use.
fn file_sha256(path: &Path) -> std::io::Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut buf = vec![0u8; 1 << 20];
    let mut sha = Sha256::new();
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 { break; }
        sha = sha.update(&buf[..n]);
    }
    Ok(sha.finish_hex())
}

/// Compare two GGUF files.
pub fn diff<A: AsRef<Path>, B: AsRef<Path>>(a: A, b: B, opts: &Options) -> Result<DiffReport> {
    let ga = GgufFile::open(a.as_ref())?;
    let gb = GgufFile::open(b.as_ref())?;

    // --- metadata ---
    let ma: BTreeMap<&str, &Value> = ga.metadata().iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mb: BTreeMap<&str, &Value> = gb.metadata().iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut meta = MetaDiff::default();
    for k in ma.keys() {
        match mb.get(*k) {
            None => meta.only_a.push(k.to_string()),
            Some(vb) => {
                let (ra, rb) = (ma[*k].to_string(), vb.to_string());
                if ra != rb {
                    meta.changed.push(MetaChange { key: k.to_string(), a: ra, b: rb });
                }
            }
        }
    }
    for k in mb.keys() {
        if !ma.contains_key(*k) {
            meta.only_b.push(k.to_string());
        }
    }

    // whole-file content digests (grid PoC F2): streaming, 1 MiB chunks.
    // Skipped under meta_only to keep its fast-catalog-check promise — the
    // JSON then carries null. Read errors degrade to None, never fail the diff.
    let (a_sha256, b_sha256) = if opts.meta_only {
        (None, None)
    } else {
        (file_sha256(a.as_ref()).ok(), file_sha256(b.as_ref()).ok())
    };

    let mut report = DiffReport {
        path_a: a.as_ref().to_path_buf(),
        path_b: b.as_ref().to_path_buf(),
        arch_a: ga.architecture().map(str::to_string),
        arch_b: gb.architecture().map(str::to_string),
        meta,
        tensors: Vec::new(),
        summary: Summary { meta_changed: 0, ..Default::default() },
        a_sha256,
        b_sha256,
        numeric_enabled: opts.quant_census,
        digests_enabled: opts.block_digests,
        block_digests_max: opts.block_digests_max,
        data_compared: !opts.meta_only,
    };
    report.summary.meta_changed =
        report.meta.only_a.len() + report.meta.only_b.len() + report.meta.changed.len();

    // --- tensor directory union (A order first, then B-only) ---
    let bmap: BTreeMap<&str, usize> = gb.tensors().iter().enumerate().map(|(i, t)| (t.name.as_str(), i)).collect();
    let mut seen: BTreeMap<&str, ()> = BTreeMap::new();
    let mut order: Vec<(&str, Option<&gguf_mmap::TensorInfo>, Option<&gguf_mmap::TensorInfo>)> = Vec::new();
    for ta in ga.tensors() {
        let tb = bmap.get(ta.name.as_str()).map(|i| &gb.tensors()[*i]);
        seen.insert(ta.name.as_str(), ());
        order.push((ta.name.as_str(), Some(ta), tb));
    }
    for tb in gb.tensors() {
        if !seen.contains_key(tb.name.as_str()) {
            order.push((tb.name.as_str(), None, Some(tb)));
        }
    }

    for (_name, ta, tb) in order {
        let td = match (ta, tb) {
            (Some(ta), None) => TensorDiff {
                name: ta.name.clone(), status: TensorStatus::OnlyA,
                dims_a: ta.dims.clone(), dims_b: vec![], dtype_a: ta.dtype, dtype_b: DType::new(u32::MAX),
                sha256_a: None, sha256_b: None, byte_len: ta.byte_len(), numeric: None, blocks: None,
                census: None, digests: None,
            },
            (None, Some(tb)) => TensorDiff {
                name: tb.name.clone(), status: TensorStatus::OnlyB,
                dims_a: vec![], dims_b: tb.dims.clone(), dtype_a: DType::new(u32::MAX), dtype_b: tb.dtype,
                sha256_a: None, sha256_b: None, byte_len: tb.byte_len(), numeric: None, blocks: None,
                census: None, digests: None,
            },
            (Some(ta), Some(tb)) => {
                if ta.dims != tb.dims {
                    TensorDiff {
                        name: ta.name.clone(), status: TensorStatus::ShapeDiffer,
                        dims_a: ta.dims.clone(), dims_b: tb.dims.clone(), dtype_a: ta.dtype, dtype_b: tb.dtype,
                        sha256_a: None, sha256_b: None, byte_len: None, numeric: None, blocks: None,
                        census: None, digests: None,
                    }
                } else if ta.dtype != tb.dtype {
                    TensorDiff {
                        name: ta.name.clone(), status: TensorStatus::DTypeDiffer,
                        dims_a: ta.dims.clone(), dims_b: tb.dims.clone(), dtype_a: ta.dtype, dtype_b: tb.dtype,
                        sha256_a: None, sha256_b: None, byte_len: None, numeric: None, blocks: None,
                        census: None, digests: None,
                    }
                } else if opts.meta_only {
                    TensorDiff {
                        name: ta.name.clone(), status: TensorStatus::Equal, // not compared; caller used meta_only
                        dims_a: ta.dims.clone(), dims_b: tb.dims.clone(), dtype_a: ta.dtype, dtype_b: tb.dtype,
                        sha256_a: None, sha256_b: None, byte_len: ta.byte_len(), numeric: None, blocks: None,
                        census: None, digests: None,
                    }
                } else {
                    compare_tensor(&ga, &gb, ta, tb, opts)?
                }
            }
            (None, None) => unreachable!(),
        };
        match td.status {
            TensorStatus::Equal => report.summary.equal += 1,
            TensorStatus::BytesDiffer => report.summary.bytes_differ += 1,
            TensorStatus::ShapeDiffer => report.summary.shape_differ += 1,
            TensorStatus::DTypeDiffer => report.summary.dtype_differ += 1,
            TensorStatus::OnlyA => report.summary.only_a += 1,
            TensorStatus::OnlyB => report.summary.only_b += 1,
        }
        report.summary.tensors_total += 1;
        report.tensors.push(td);
    }
    Ok(report)
}

fn compare_tensor(
    ga: &GgufFile, gb: &GgufFile,
    ta: &gguf_mmap::TensorInfo, tb: &gguf_mmap::TensorInfo,
    opts: &Options,
) -> Result<TensorDiff> {
    let byte_len = ta.byte_len().ok_or(Error::DTypeUnknown(ta.dtype.code))?;
    // chunk aligned to the dtype's block size so block counting is exact
    let tsize = ta.dtype.type_size().unwrap_or(1).max(1) as usize;
    let mut chunk = opts.chunk_bytes.max(tsize);
    chunk = (chunk / tsize) * tsize;
    let mut sha_a = Sha256::new();
    let mut sha_b = Sha256::new();
    let mut equal = true;
    let mut num = NumericStats::default();
    let mut diff_blocks = 0u64;
    let mut total_blocks = 0u64;
    let float_kind = matches!(ta.dtype, DType { code: 0 } | DType { code: 1 } | DType { code: 30 });
    let want_num = opts.numeric && float_kind;
    // 0.3.0 opt-in census/digest state. Streaming by construction: one chunk
    // pair per tensor in RAM, two fixed block buffers decoded at a time.
    let want_census = opts.quant_census;
    let do_census_walk = want_census || opts.block_digests;
    let blck = ta.dtype.blck_size().unwrap_or(1) as usize;
    let n_elems = ta.dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).unwrap_or(u64::MAX);
    let blocks_total = byte_len / tsize as u64;
    let mut cen = Census::new(ta.dtype.code, census_supported(ta.dtype), blocks_total, n_elems);
    let mut dig = opts.block_digests
        .then(|| BlockDigests::new(tsize as u64, blocks_total, opts.block_digests_max));
    let mut da = [0f32; MAX_BLOCK_ELEMS];
    let mut db = [0f32; MAX_BLOCK_ELEMS];
    let mut off = 0u64;
    while off < byte_len {
        let n = ((byte_len - off) as usize).min(chunk);
        let ca = ga.read_tensor_chunk(ta, off, n)?;
        let cb = gb.read_tensor_chunk(tb, off, n)?;
        sha_a = sha_a.update(&ca);
        sha_b = sha_b.update(&cb);
        if ca != cb {
            equal = false;
            if want_num {
                accum_numeric(&ca, &cb, ta.dtype, &mut num);
            }
            if tsize > 1 || !float_kind {
                // count differing blocks (for plain byte types a block is 1 byte)
                for (ba, bb) in ca.chunks_exact(tsize).zip(cb.chunks_exact(tsize)) {
                    total_blocks += 1;
                    if ba != bb { diff_blocks += 1; }
                }
            }
            // 0.3.0: opt-in per-block census/digest walk (blocks never span a
            // chunk because `chunk` is aligned to tsize above — counts are
            // chunk-size invariant by construction).
            if do_census_walk {
                let base_block = off / tsize as u64;
                for (bi, (ba, bb)) in ca.chunks_exact(tsize).zip(cb.chunks_exact(tsize)).enumerate() {
                    if ba == bb { continue; }
                    let gidx = base_block + bi as u64;
                    if want_census {
                        let elems = n_elems.saturating_sub(gidx * blck as u64).min(blck as u64) as usize;
                        cen.feed_block(ba, bb, &mut da[..blck], &mut db[..blck], elems);
                    }
                    if let Some(dg) = dig.as_mut() {
                        dg.push(gidx, off + (bi * tsize) as u64, ba, bb);
                    }
                }
            }
        } else if tsize >= 1 {
            total_blocks += (n / tsize) as u64;
        }
        if want_num && ca == cb {
            // still accumulate identity contributions for cosine/norms
            accum_numeric(&ca, &cb, ta.dtype, &mut num);
        }
        off += n as u64;
    }
    let (sa, sb) = (sha_a.finish_hex(), sha_b.finish_hex());
    let status = if equal { TensorStatus::Equal } else { TensorStatus::BytesDiffer };
    Ok(TensorDiff {
        name: ta.name.clone(), status,
        dims_a: ta.dims.clone(), dims_b: tb.dims.clone(),
        dtype_a: ta.dtype, dtype_b: tb.dtype,
        sha256_a: Some(sa), sha256_b: Some(sb),
        byte_len: Some(byte_len),
        numeric: if want_num && num.n_elems > 0 { Some(num) } else { None },
        blocks: if byte_len > 0 { Some((diff_blocks, total_blocks)) } else { None },
        census: want_census.then_some(cen),
        digests: dig,
    })
}

fn accum_numeric(ca: &[u8], cb: &[u8], dt: DType, num: &mut NumericStats) {
    match dt.code {
        0 => {
            for (x, y) in ca.chunks_exact(4).zip(cb.chunks_exact(4)) {
                let (a, b) = (f32::from_le_bytes([x[0], x[1], x[2], x[3]]), f32::from_le_bytes([y[0], y[1], y[2], y[3]]));
                num.n_elems += 1;
                if x != y { num.differing += 1; }
                step(num, a as f64, b as f64);
            }
        }
        1 => {
            for (x, y) in ca.chunks_exact(2).zip(cb.chunks_exact(2)) {
                let (a, b) = (f16_to_f32(u16::from_le_bytes([x[0], x[1]])), f16_to_f32(u16::from_le_bytes([y[0], y[1]])));
                num.n_elems += 1;
                if x != y { num.differing += 1; }
                step(num, a as f64, b as f64);
            }
        }
        30 => {
            for (x, y) in ca.chunks_exact(2).zip(cb.chunks_exact(2)) {
                let (a, b) = (bf16_to_f32(u16::from_le_bytes([x[0], x[1]])), bf16_to_f32(u16::from_le_bytes([y[0], y[1]])));
                num.n_elems += 1;
                if x != y { num.differing += 1; }
                step(num, a as f64, b as f64);
            }
        }
        _ => {}
    }
}

fn step(num: &mut NumericStats, a: f64, b: f64) {
    let d = a - b;
    num.sum_sq += d * d;
    if d.abs() > num.max_abs { num.max_abs = d.abs(); }
    if (a > 0.0 && b < 0.0) || (a < 0.0 && b > 0.0) { num.sign_flips += 1; }
    num.dot += a * b;
    num.norm_a += a * a;
    num.norm_b += b * b;
}

fn jstr(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}
fn jopt(s: Option<&str>) -> String {
    match s { Some(v) => jstr(v), None => "null".into() }
}
fn jarrs(v: &[String]) -> String {
    let mut o = String::from("[");
    for (i, s) in v.iter().enumerate() {
        if i > 0 { o.push(','); }
        o.push_str(&jstr(s));
    }
    o.push(']');
    o
}
fn ju64s(v: &[u64]) -> String {
    let mut o = String::from("[");
    for (i, n) in v.iter().enumerate() {
        if i > 0 { o.push(','); }
        o.push_str(&n.to_string());
    }
    o.push(']');
    o
}
