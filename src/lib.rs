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
//!   catalog check.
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
        o.push('}');
        o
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
}

impl Default for Options {
    fn default() -> Self {
        Options { numeric: true, chunk_bytes: 8 << 20, meta_only: false }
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
            },
            (None, Some(tb)) => TensorDiff {
                name: tb.name.clone(), status: TensorStatus::OnlyB,
                dims_a: vec![], dims_b: tb.dims.clone(), dtype_a: DType::new(u32::MAX), dtype_b: tb.dtype,
                sha256_a: None, sha256_b: None, byte_len: tb.byte_len(), numeric: None, blocks: None,
            },
            (Some(ta), Some(tb)) => {
                if ta.dims != tb.dims {
                    TensorDiff {
                        name: ta.name.clone(), status: TensorStatus::ShapeDiffer,
                        dims_a: ta.dims.clone(), dims_b: tb.dims.clone(), dtype_a: ta.dtype, dtype_b: tb.dtype,
                        sha256_a: None, sha256_b: None, byte_len: None, numeric: None, blocks: None,
                    }
                } else if ta.dtype != tb.dtype {
                    TensorDiff {
                        name: ta.name.clone(), status: TensorStatus::DTypeDiffer,
                        dims_a: ta.dims.clone(), dims_b: tb.dims.clone(), dtype_a: ta.dtype, dtype_b: tb.dtype,
                        sha256_a: None, sha256_b: None, byte_len: None, numeric: None, blocks: None,
                    }
                } else if opts.meta_only {
                    TensorDiff {
                        name: ta.name.clone(), status: TensorStatus::Equal, // not compared; caller used meta_only
                        dims_a: ta.dims.clone(), dims_b: tb.dims.clone(), dtype_a: ta.dtype, dtype_b: tb.dtype,
                        sha256_a: None, sha256_b: None, byte_len: ta.byte_len(), numeric: None, blocks: None,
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
