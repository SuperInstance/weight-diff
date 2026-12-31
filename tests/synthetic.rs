//! Synthetic GGUF diffs: every TensorStatus + numeric + block paths.

use gguf_mmap::f32_to_f16;
use std::io::Write;
use weight_diff::*;

fn u64b(v: u64) -> Vec<u8> { v.to_le_bytes().to_vec() }
fn u32b(v: u32) -> Vec<u8> { v.to_le_bytes().to_vec() }
fn s(x: &str) -> Vec<u8> { let mut v = u64b(x.len() as u64); v.extend_from_slice(x.as_bytes()); v }

struct Builder {
    f32_vals: Vec<f32>,
    f16_vals: Vec<f32>,
    q4_bytes: Vec<u8>,
    q4_dims: u64,
    q4_dtype: u32,
    extra_tensor: bool,
    meta_v: u32,
}
impl Default for Builder {
    fn default() -> Self {
        Builder {
            f32_vals: vec![1.0, 2.0, 3.0, 4.0],
            f16_vals: vec![0.5, -1.0, 2.0, -0.25],
            q4_bytes: vec![0xAA; 36], // 2 blocks of q4_0 (18 bytes each), dims [64]
            q4_dims: 64,
            q4_dtype: 2, // q4_0: blck 32, size 18
            extra_tensor: false,
            meta_v: 7,
        }
    }
}
impl Builder {
    fn build(&self) -> Vec<u8> {
        let tcount = if self.extra_tensor { 4u64 } else { 3 };
        let mut f = Vec::new();
        f.extend_from_slice(b"GGUF"); f.extend(u32b(3)); f.extend(u64b(tcount)); f.extend(u64b(2));
        f.extend(s("general.architecture")); f.extend(u32b(8)); f.extend(s("test"));
        f.extend(s("test.meta")); f.extend(u32b(4)); f.extend(u32b(self.meta_v));
        // f32 tensor [4] @0 (16 bytes)
        f.extend(s("t.f32")); f.extend(u32b(1)); f.extend(u64b(4)); f.extend(u32b(0)); f.extend(u64b(0));
        // f16 tensor [4] @32 (8 bytes)
        f.extend(s("t.f16")); f.extend(u32b(1)); f.extend(u64b(4)); f.extend(u32b(1)); f.extend(u64b(32));
        // q4_0 tensor [64] @64 (36 bytes)
        f.extend(s("t.q4")); f.extend(u32b(1)); f.extend(u64b(self.q4_dims)); f.extend(u32b(self.q4_dtype)); f.extend(u64b(64));
        if self.extra_tensor {
            f.extend(s("t.only")); f.extend(u32b(1)); f.extend(u64b(2)); f.extend(u32b(0)); f.extend(u64b(128));
        }
        while f.len() % 32 != 0 { f.push(0); }
        let ds = f.len();
        for v in &self.f32_vals { f.extend(v.to_le_bytes().to_vec()); }
        while f.len() - ds < 32 { f.push(0); }
        for v in &self.f16_vals { f.extend(f32_to_f16(*v).to_le_bytes().to_vec()); }
        while f.len() - ds < 64 { f.push(0); }
        f.extend_from_slice(&self.q4_bytes);
        if self.extra_tensor {
            while f.len() - ds < 128 { f.push(0); }
            f.extend(9.0f32.to_le_bytes().to_vec()); f.extend(10.0f32.to_le_bytes().to_vec());
        }
        f
    }
    fn write(&self, name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("wdiff_{}_{}.gguf", std::process::id(), name));
        std::fs::File::create(&p).unwrap().write_all(&self.build()).unwrap();
        p
    }
}

fn cleanup(ps: &[std::path::PathBuf]) { for p in ps { std::fs::remove_file(p).ok(); } }

#[test]
fn identical_files() {
    let a = Builder::default().write("ida");
    let b = Builder::default().write("idb");
    let r = diff(&a, &b, &Options::default()).unwrap();
    assert!(!r.any_differences(), "{}", r.to_json(false));
    assert_eq!(r.summary.equal, 3);
    assert_eq!(r.summary.meta_changed, 0);
    let f32t = r.tensors.iter().find(|t| t.name == "t.f32").unwrap();
    assert_eq!(f32t.sha256_a, f32t.sha256_b);
    let n = f32t.numeric.as_ref().unwrap();
    assert_eq!(n.differing, 0);
    assert!((n.cosine() - 1.0).abs() < 1e-12);
    cleanup(&[a, b]);
}

#[test]
fn value_change_numeric() {
    let mut ba = Builder::default();
    let mut bb = Builder::default();
    bb.f32_vals = vec![1.0, 2.5, 3.0, 4.0]; // one element +0.5
    bb.f16_vals = vec![-0.5, -1.0, 2.0, -0.25]; // one sign flip
    let (a, b) = (ba.write("va"), bb.write("vb"));
    let _ = &mut ba;
    let r = diff(&a, &b, &Options::default()).unwrap();
    assert!(r.any_differences());
    assert_eq!(r.summary.bytes_differ, 2);
    let f32t = r.tensors.iter().find(|t| t.name == "t.f32").unwrap();
    let n = f32t.numeric.as_ref().unwrap();
    assert_eq!(n.differing, 1);
    assert!((n.max_abs - 0.5).abs() < 1e-9);
    assert!((n.rms() - 0.25).abs() < 1e-9); // sqrt(0.5^2 / 4 elems) = 0.25
    let f16t = r.tensors.iter().find(|t| t.name == "t.f16").unwrap();
    assert_eq!(f16t.numeric.as_ref().unwrap().sign_flips, 1);
    cleanup(&[a, b]);
}

#[test]
fn structural_and_meta() {
    let a = Builder::default().write("sa");
    let mut bb = Builder::default();
    bb.extra_tensor = true;
    bb.meta_v = 8;
    let b = bb.write("sb");
    let r = diff(&a, &b, &Options::default()).unwrap();
    assert_eq!(r.summary.only_b, 1);
    assert_eq!(r.summary.meta_changed, 1);
    assert_eq!(r.meta.changed[0].key, "test.meta");
    // shape differ: same name, different dims
    let mut bc = Builder::default();
    bc.q4_dims = 32;
    bc.q4_bytes = vec![0xAA; 18];
    let c = bc.write("sc");
    let r2 = diff(&a, &c, &Options::default()).unwrap();
    assert_eq!(r2.summary.shape_differ, 1);
    // dtype differ: same dims, different type code (2 -> 6 = q5_0 same 32 elems? no: dims stay 64; type q5_0 blck32 size22 -> different byte_len, that's fine: status dtype)
    let mut bd = Builder::default();
    bd.q4_dtype = 8; // q8_0
    let d = bd.write("sd");
    let r3 = diff(&a, &d, &Options::default()).unwrap();
    assert_eq!(r3.summary.dtype_differ, 1);
    cleanup(&[a, b, c, d]);
}

#[test]
fn quantized_block_counting() {
    let a = Builder::default().write("qa");
    let mut bb = Builder::default();
    bb.q4_bytes = vec![0xAA; 36];
    bb.q4_bytes[20] = 0xBB; // second block only
    let b = bb.write("qb");
    let r = diff(&a, &b, &Options::default()).unwrap();
    let q = r.tensors.iter().find(|t| t.name == "t.q4").unwrap();
    assert_eq!(q.status, TensorStatus::BytesDiffer);
    assert_eq!(q.blocks, Some((1, 2)));
    assert!(q.numeric.is_none()); // quantized: no float stats
    // tiny chunk sizes still agree with default chunking
    let r2 = diff(&a, &b, &Options { chunk_bytes: 18, ..Default::default() }).unwrap();
    let q2 = r2.tensors.iter().find(|t| t.name == "t.q4").unwrap();
    assert_eq!(q2.blocks, Some((1, 2)));
    assert_eq!(q2.sha256_b, q.sha256_b);
    cleanup(&[a, b]);
}

#[test]
fn json_schema_smoke() {
    let a = Builder::default().write("ja");
    let b = Builder::default().write("jb");
    let r = diff(&a, &b, &Options::default()).unwrap();
    let j = r.to_json(false);
    assert!(j.starts_with("{\"schema\":\"weight-diff/v1\""));
    assert!(j.contains("\"tensors\""));
    assert!(j.contains("\"summary\""));
    assert!(j.ends_with('}'));
    cleanup(&[a, b]);
}

#[test]
fn whole_file_digests() {
    // 0.2.0 (grid PoC F2): weight-diff/v1 gains a_sha256/b_sha256 content anchors.
    let a = Builder::default().write("da");
    let mut bb = Builder::default();
    bb.meta_v = 9; // one metadata value differs => whole-file digests must differ
    let b = bb.write("db");

    // self-diff of identical content: a == b digests, verdict IDENTICAL
    let rs = diff(&a, &a, &Options::default()).unwrap();
    assert!(!rs.any_differences());
    assert!(rs.a_sha256.is_some() && rs.a_sha256 == rs.b_sha256);

    // differing files: digests differ
    let r = diff(&a, &b, &Options::default()).unwrap();
    assert!(r.any_differences());
    assert_ne!(r.a_sha256, r.b_sha256);

    // cross-check against sha256sum(1) when available; else KAT the hasher
    let sum = |p: &std::path::Path| -> Option<String> {
        let out = std::process::Command::new("sha256sum").arg(p).output().ok()?;
        if !out.status.success() { return None; }
        Some(String::from_utf8_lossy(&out.stdout).split_whitespace().next()?.to_string())
    };
    match (sum(&a), sum(&b)) {
        (Some(sa), Some(sb)) => {
            assert_eq!(r.a_sha256.as_deref(), Some(sa.as_str()));
            assert_eq!(r.b_sha256.as_deref(), Some(sb.as_str()));
        }
        _ => {
            // sha256sum unavailable: known-answer test of the hasher itself
            assert_eq!(
                gguf_mmap::Sha256::new().update(b"abc").finish_hex(),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            );
        }
    }

    // JSON: additive tail keys, schema still first, object still closes
    let j = r.to_json(false);
    assert!(j.starts_with("{\"schema\":\"weight-diff/v1\""));
    assert!(j.contains(&format!("\"a_sha256\":\"{}\"", r.a_sha256.clone().unwrap())));
    assert!(j.contains(&format!("\"b_sha256\":\"{}\"", r.b_sha256.clone().unwrap())));
    assert!(j.ends_with('}'));

    // meta_only keeps its fast-catalog promise: digests are null
    let rm = diff(&a, &b, &Options { meta_only: true, ..Default::default() }).unwrap();
    assert!(rm.a_sha256.is_none() && rm.b_sha256.is_none());
    assert!(rm.to_json(false).contains("\"a_sha256\":null,\"b_sha256\":null"));
    cleanup(&[a, b]);
}
