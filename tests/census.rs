//! 0.3.0 quantized numeric census + per-block digests: exact expectations by
//! construction on multi-dtype synthetic GGUFs written through gguf-mmap's
//! fixture writer (writer::write_gguf).

use gguf_mmap::writer::{write_gguf, GgufSpec, SpecTensor};
use gguf_mmap::{f32_to_f16, DType, Sha256, Value};
use std::path::PathBuf;
use weight_diff::*;

fn f32s(v: &[f32]) -> Vec<u8> {
    let mut o = Vec::new();
    for x in v { o.extend(x.to_le_bytes()); }
    o
}
fn f16s(v: &[f32]) -> Vec<u8> {
    let mut o = Vec::new();
    for x in v { o.extend(f32_to_f16(*x).to_le_bytes()); }
    o
}
fn q4_block(d: u16, qs: u8) -> Vec<u8> {
    let mut b = d.to_le_bytes().to_vec();
    b.extend(std::iter::repeat(qs).take(16));
    b
}
fn q8_block(d: u16, qs: i8) -> Vec<u8> {
    let mut b = d.to_le_bytes().to_vec();
    b.extend(std::iter::repeat(qs as u8).take(32));
    b
}
fn path(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("wdiff_census_{}_{}_{:?}.gguf", std::process::id(), name, std::thread::current().id()));
    p
}
fn cleanup(ps: &[PathBuf]) {
    for p in ps { std::fs::remove_file(p).ok(); }
}

const D1: u16 = 0x3C00; // f16 1.0
const D0: u16 = 0x0000; // f16 0.0

/// Multi-dtype fixture pair with single-block controlled edits:
/// t.q4a   q4_0 [64]  : B block1 qs 0x88 -> 0x99 (d=1) => +1 on 32 elems, 16 B
/// t.q4eq  q4_0 [64]  : identical both sides (excluded from the census section)
/// t.q8    q8_0 [32]  : B qs[5] 3 -> 5 => +2 on one elem, 1 B
/// t.f32   f32  [4]   : B [1.5, 1.5, 1, 1] => 0.5 x2, one byte each
/// t.f16   f16  [4]   : B [1.0, .5, .5, .5] => 0.5 x1, one byte
/// t.q50   q5_0 [64]  : B block1 qh bit0 => elem32 -16 -> 0 (delta 16), 1 B
/// t.q4k   q4_K [512] : B block0 qs[0] nibble 0 -> 1, sub0 sc=6 => delta 6, 1 B
/// t.q5k   q5_K [512] : B block0 qs[0] nibble 5 -> 6, sub0 sc=1 => delta 1, 1 B
/// t.q6k   q6_K [256] : B ql[0] low nibble 1 -> 2, d=sc=1 => delta 1, 1 B
/// t.q2    q2_K [256] : one byte differs -> unsupported -> honest skipped
fn build_pair() -> (PathBuf, PathBuf) {
    let (a, b) = (path("multi_a"), path("multi_b"));

    // q5_0 block: [d u16][qh u32][qs 16B]
    let mut q5b0 = Vec::new();
    q5b0.extend(D1.to_le_bytes());
    q5b0.extend([0u8; 4]);
    q5b0.extend([0u8; 16]);
    let mut q5b1 = q5b0.clone();
    q5b1[2] |= 0x01; // qh bit 0 -> block-local element 0 gains its 5th bit

    // q4_K block: [d][dmin][scales12][qs128]; sub0 sc=6 (scales[0]), m=0
    let mut k_a = Vec::new();
    k_a.extend(D1.to_le_bytes());
    k_a.extend(D0.to_le_bytes());
    let mut sc4 = [0u8; 12];
    sc4[0] = 6;
    k_a.extend(sc4);
    k_a.extend(vec![0x00u8; 128]);
    let mut k_b = k_a.clone();
    k_b[16] = 0x01; // qs[0] low nibble -> element 0 = 6

    // q5_K block: [d][dmin][scales12][qh32][qs128]; sub0 sc=1, m=0
    let mut k5_a = Vec::new();
    k5_a.extend(D1.to_le_bytes());
    k5_a.extend(D0.to_le_bytes());
    let mut sc5 = [0u8; 12];
    sc5[0] = 1;
    k5_a.extend(sc5);
    k5_a.extend([0u8; 32]);
    k5_a.extend(vec![0x05u8; 128]);
    let mut k5_b = k5_a.clone();
    k5_b[4 + 12 + 32] = 0x06; // qs[0] nibble 5 -> 6

    // q6_K block: [ql128][qh64][sc16][d]
    let mut k6_a = Vec::new();
    k6_a.extend(vec![0x11u8; 128]);
    k6_a.extend([0u8; 64]);
    k6_a.extend([1i8 as u8; 16]);
    k6_a.extend(D1.to_le_bytes());
    let mut k6_b = k6_a.clone();
    k6_b[0] = 0x21; // ql[0] low nibble 1 -> 2 (element 0)

    let mut q8_flip = q8_block(D1, 3);
    q8_flip[2 + 5] = 5; // exactly one byte differs: elem 5 gains +2 (d=1)
    let q2_a = vec![0x11u8; 84];
    let mut q2_b = vec![0x11u8; 84];
    q2_b[77] = 0x12;

    let mk = |name: &str, dt: DType, dims: &[u64], data: Vec<u8>| {
        SpecTensor { name: name.into(), dims: dims.to_vec(), dtype: dt, data }
    };
    let t = |v: u32| Value::U32(v);
    let sa = GgufSpec {
        version: 3,
        alignment: Some(32),
        metadata: vec![("general.architecture".into(), Value::Str("test".into())), ("test.v".into(), t(1))],
        tensors: vec![
            mk("t.q4a", DType::new(2), &[64], [&q4_block(D1, 0x88)[..], &q4_block(D1, 0x88)[..]].concat()),
            mk("t.q4eq", DType::new(2), &[64], [&q4_block(D1, 0x77)[..], &q4_block(D1, 0x77)[..]].concat()),
            mk("t.q8", DType::Q8_0, &[32], q8_block(D1, 3)),
            mk("t.f32", DType::F32, &[4], f32s(&[1.0, 1.0, 1.0, 1.0])),
            mk("t.f16", DType::F16, &[4], f16s(&[0.5, 0.5, 0.5, 0.5])),
            mk("t.q50", DType::new(6), &[64], [&q5b0[..], &q5b0[..]].concat()),
            mk("t.q4k", DType::Q4_K, &[512], [&k_a[..], &k_a[..]].concat()),
            mk("t.q5k", DType::new(13), &[512], [&k5_a[..], &k5_a[..]].concat()),
            mk("t.q6k", DType::Q6_K, &[256], k6_a),
            mk("t.q2", DType::new(10), &[256], q2_a),
        ],
    };
    let sb = GgufSpec {
        tensors: vec![
            mk("t.q4a", DType::new(2), &[64], [&q4_block(D1, 0x88)[..], &q4_block(D1, 0x99)[..]].concat()),
            mk("t.q4eq", DType::new(2), &[64], [&q4_block(D1, 0x77)[..], &q4_block(D1, 0x77)[..]].concat()),
            mk("t.q8", DType::Q8_0, &[32], q8_flip),
            mk("t.f32", DType::F32, &[4], f32s(&[1.5, 1.5, 1.0, 1.0])),
            mk("t.f16", DType::F16, &[4], f16s(&[1.0, 0.5, 0.5, 0.5])),
            mk("t.q50", DType::new(6), &[64], [&q5b0[..], &q5b1[..]].concat()),
            mk("t.q4k", DType::Q4_K, &[512], [&k_b[..], &k_a[..]].concat()),
            mk("t.q5k", DType::new(13), &[512], [&k5_b[..], &k5_a[..]].concat()),
            mk("t.q6k", DType::Q6_K, &[256], k6_b),
            mk("t.q2", DType::new(10), &[256], q2_b),
        ],
        ..sa.clone()
    };
    write_gguf(&a, &sa).unwrap();
    write_gguf(&b, &sb).unwrap();
    (a, b)
}

fn census_of<'r>(r: &'r DiffReport, name: &str) -> &'r Census {
    r.tensors.iter().find(|t| t.name == name).unwrap().census.as_ref().unwrap()
}

#[test]
fn census_exact_per_dtype() {
    let (a, b) = build_pair();
    let r = diff(&a, &b, &Options { quant_census: true, ..Default::default() }).unwrap();

    // q4_0: block1 flips all 16 qs bytes, 32 elems +1 (d=1)
    let c = census_of(&r, "t.q4a");
    assert_eq!((c.blocks_differing, c.blocks_total, c.bytes_differing, c.n_elems), (1, 2, 16, 64));
    assert!((c.mean_abs() - 0.5).abs() < 1e-12);
    assert!((c.max_abs - 1.0).abs() < 1e-12);
    assert!((c.rmse() - (0.5f64).sqrt()).abs() < 1e-12);

    // equal tensor: zero census, excluded from the report section
    let c = census_of(&r, "t.q4eq");
    assert_eq!((c.blocks_differing, c.bytes_differing), (0, 0));

    // q8_0: one byte, one elem +2 of 32
    let c = census_of(&r, "t.q8");
    assert_eq!((c.blocks_differing, c.blocks_total, c.bytes_differing, c.n_elems), (1, 1, 1, 32));
    assert!((c.mean_abs() - 0.0625).abs() < 1e-12);
    assert!((c.max_abs - 2.0).abs() < 1e-12);

    // f32: two elems +0.5, one differing byte each
    let c = census_of(&r, "t.f32");
    assert_eq!((c.blocks_differing, c.blocks_total, c.bytes_differing, c.n_elems), (2, 4, 2, 4));
    assert!((c.mean_abs() - 0.25).abs() < 1e-12);
    assert!((c.rmse() - 0.3535533905932738).abs() < 1e-12);

    // f16: one elem +0.5 (0x3800 -> 0x3C00 is one byte)
    let c = census_of(&r, "t.f16");
    assert_eq!((c.blocks_differing, c.blocks_total, c.bytes_differing, c.n_elems), (1, 4, 1, 4));
    assert!((c.mean_abs() - 0.125).abs() < 1e-12);
    assert!((c.max_abs - 0.5).abs() < 1e-12);

    // q5_0: block1 qh bit0 -> elem32 -16 -> 0 (delta 16 of 64)
    let c = census_of(&r, "t.q50");
    assert_eq!((c.blocks_differing, c.blocks_total, c.bytes_differing, c.n_elems), (1, 2, 1, 64));
    assert!((c.mean_abs() - 0.25).abs() < 1e-12);
    assert!((c.max_abs - 16.0).abs() < 1e-12);
    assert!((c.rmse() - 2.0).abs() < 1e-12);

    // q4_K: sub0 sc=6, elem0 nibble +1 -> delta 6 over 512 elems
    let c = census_of(&r, "t.q4k");
    assert_eq!((c.blocks_differing, c.blocks_total, c.bytes_differing, c.n_elems), (1, 2, 1, 512));
    assert!((c.mean_abs() - 6.0 / 512.0).abs() < 1e-12);
    assert!((c.max_abs - 6.0).abs() < 1e-12);

    // q5_K: sub0 sc=1, elem0 nibble +1 -> delta 1
    let c = census_of(&r, "t.q5k");
    assert_eq!((c.blocks_differing, c.blocks_total, c.bytes_differing, c.n_elems), (1, 2, 1, 512));
    assert!((c.max_abs - 1.0).abs() < 1e-12);

    // q6_K: d=1, sc=1, elem0 +1 -> delta 1
    let c = census_of(&r, "t.q6k");
    assert_eq!((c.blocks_differing, c.blocks_total, c.bytes_differing, c.n_elems), (1, 1, 1, 256));
    assert!((c.mean_abs() - 1.0 / 256.0).abs() < 1e-12);
    assert!((c.max_abs - 1.0).abs() < 1e-12);

    // q2_K: unsupported -> honest skip: exact counts, zero stats, not supported
    let c = census_of(&r, "t.q2");
    assert!(!c.supported);
    assert_eq!((c.blocks_differing, c.blocks_total, c.bytes_differing), (1, 1, 1));
    assert_eq!(c.max_abs, 0.0);
    assert_eq!(c.rmse(), 0.0);

    // report accessors + JSON section (9 changed: 8 supported + 1 skipped)
    assert_eq!(r.numeric_tensors(), 8);
    assert_eq!(r.numeric_skipped(), 1);
    assert_eq!(r.numeric_bytes_differing(), Some(25));
    let j = r.to_json(false);
    assert!(j.contains("\"changed_tensors\":9,\"changed_bytes_total\":25"), "{j}");
    assert!(j.contains("numeric: skipped q2_K"));
    assert!(j.contains("\"q4_0\":{\"tensors\":1,\"blocks_differing\":1,\"bytes_differing\":16"));
    assert!(j.contains("\"f32\":{\"tensors\":1,\"blocks_differing\":2,\"bytes_differing\":2"));
    // by_dtype covers supported only; skipped lives in its own array
    let bd = j.find("\"by_dtype\"").unwrap();
    let skip = j.find("\"skipped\":[{\"name\":").unwrap();
    assert!(bd < skip);
    cleanup(&[a, b]);
}

fn multi_block_pair() -> (PathBuf, PathBuf) {
    // 10 q4_0 blocks, d=1.0; B differs from A in blocks 3, 5, 7, 9 (one byte).
    let (a, b) = (path("mb_a"), path("mb_b"));
    let mut da = Vec::new();
    let mut db = Vec::new();
    for blk in 0..10usize {
        let mut ba = q4_block(D1, 0x88);
        let mut bb = q4_block(D1, 0x88);
        if matches!(blk, 3 | 5 | 7 | 9) {
            bb[2] ^= 0x01; // qs[0] low nibble: block-local element 0 delta 1
        }
        da.append(&mut ba);
        db.append(&mut bb);
    }
    let mk = |name: &str, data: Vec<u8>| {
        SpecTensor { name: name.into(), dims: vec![320], dtype: DType::new(2), data }
    };
    let sa = GgufSpec {
        version: 3, alignment: Some(32),
        metadata: vec![("general.architecture".into(), Value::Str("test".into()))],
        tensors: vec![mk("t.q4x", da)],
    };
    let sb = GgufSpec { tensors: vec![mk("t.q4x", db)], ..sa.clone() };
    write_gguf(&a, &sa).unwrap();
    write_gguf(&b, &sb).unwrap();
    (a, b)
}

#[test]
fn census_chunk_invariance_across_block_boundaries() {
    // The classic off-by-one: with the chunk boundary landing exactly ON the
    // differing block start (and mid-block sizes rounding to block-aligned),
    // counts/indices must not change. Chunks are aligned to the dtype block by
    // construction, so a differing block never spans two chunks — this test
    // pins that it also never lands in two or zero.
    let (a, b) = multi_block_pair();
    let opts = |ch: usize| Options {
        quant_census: true, block_digests: true, block_digests_max: 64, chunk_bytes: ch, ..Default::default()
    };
    let base = diff(&a, &b, &opts(8 << 20)).unwrap();
    let bc = census_of(&base, "t.q4x");
    assert_eq!((bc.blocks_differing, bc.blocks_total, bc.bytes_differing), (4, 10, 4));
    for ch in [18usize, 18 * 5, 18 * 3, 18 * 7 + 9 /* rounds down to 126 */] {
        let r = diff(&a, &b, &opts(ch)).unwrap();
        let c = census_of(&r, "t.q4x");
        assert_eq!((c.blocks_differing, c.blocks_total, c.bytes_differing), (4, 10, 4), "chunk {ch}");
        assert!((c.mean_abs() - bc.mean_abs()).abs() < 1e-12, "chunk {ch}");
        assert!((c.max_abs - bc.max_abs).abs() < 1e-12, "chunk {ch}");
        let d = r.tensors.iter().find(|t| t.name == "t.q4x").unwrap().digests.as_ref().unwrap();
        let idx: Vec<u64> = d.entries.iter().map(|e| e.i).collect();
        assert_eq!(idx, vec![3, 5, 7, 9], "chunk {ch} block indices");
        let off: Vec<u64> = d.entries.iter().map(|e| e.offset).collect();
        assert_eq!(off, vec![54, 90, 126, 162], "chunk {ch} block offsets");
    }
    cleanup(&[a, b]);
}

#[test]
fn block_digests_cap_truncation_and_hashes() {
    let (a, b) = multi_block_pair();
    // cap 2 of 4 differing blocks: count stays exact, list truncates
    let r = diff(&a, &b, &Options { block_digests: true, block_digests_max: 2, ..Default::default() }).unwrap();
    let d = r.tensors.iter().find(|t| t.name == "t.q4x").unwrap().digests.as_ref().unwrap();
    assert_eq!(d.blocks_differing, 4);
    assert_eq!(d.entries.len(), 2);
    assert!(d.truncated);
    assert_eq!((d.entries[0].i, d.entries[1].i), (3, 5));
    // digests must be sha256 of exactly the raw block bytes (same crate hasher)
    let block_a = q4_block(D1, 0x88);
    assert_eq!(d.entries[0].a, Sha256::new().update(&block_a).finish_hex());
    let mut block_b = block_a.clone();
    block_b[2] ^= 0x01;
    assert_eq!(d.entries[0].b, Sha256::new().update(&block_b).finish_hex());
    assert_ne!(d.entries[0].a, d.entries[0].b);

    // cap 0: count-only mode
    let r0 = diff(&a, &b, &Options { block_digests: true, block_digests_max: 0, ..Default::default() }).unwrap();
    let d0 = r0.tensors.iter().find(|t| t.name == "t.q4x").unwrap().digests.as_ref().unwrap();
    assert_eq!((d0.blocks_differing, d0.entries.len(), d0.truncated), (4, 0, true));

    // JSON: equal tensors carry no digest entry (check inside the section only)
    let j = r.to_json(false);
    let bd = &j[j.find("\"block_digests\"").unwrap()..];
    assert!(bd.contains("\"name\":\"t.q4x\""));
    assert!(!bd.contains("t.q4eq"));
    assert!(bd.contains("\"alg\":\"sha256\",\"max_per_tensor\":2"));
    assert_eq!(r.digest_tensor_count(), Some(1));
    assert_eq!(r.digest_entry_count(), Some(2));
    assert_eq!(r.digest_truncated_count(), Some(1));
    cleanup(&[a, b]);
}

#[test]
fn meta_only_with_flags_is_honest() {
    let (a, b) = build_pair();
    let r = diff(&a, &b, &Options { meta_only: true, quant_census: true, block_digests: true, ..Default::default() }).unwrap();
    let j = r.to_json(false);
    assert!(j.contains("\"numeric\":{\"note\":\"not computed (meta_only)\""), "{j}");
    assert!(j.contains("\"block_digests\":{\"alg\":\"sha256\",\"max_per_tensor\":1000,\"note\":\"not computed (meta_only)\",\"tensors\":[]}"));
    assert_eq!(r.numeric_bytes_differing(), None);
    assert_eq!(r.digest_tensor_count(), None);
    cleanup(&[a, b]);
}

#[test]
fn census_cross_check_q4_0_against_numpy_style_reference() {
    // Independent oracle for the q4_0 decode: recompute deltas for t.q4a
    // directly from the written file bytes with the raw format definition
    // (d=f16, elem = (nibble-8)*d), no shared code with src/census.rs.
    let (a, b) = build_pair();
    let ga = gguf_mmap::GgufFile::open(&a).unwrap();
    let gb = gguf_mmap::GgufFile::open(&b).unwrap();
    let ta = ga.tensors().iter().find(|t| t.name == "t.q4a").unwrap().clone();
    let tb = gb.tensors().iter().find(|t| t.name == "t.q4a").unwrap().clone();
    let ba = ga.read_tensor_bytes(&ta).unwrap();
    let bb = gb.read_tensor_bytes(&tb).unwrap();
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut max = 0.0f64;
    for blk in 0..2usize {
        let (oa, ob) = (&ba[blk * 18..blk * 18 + 18], &bb[blk * 18..blk * 18 + 18]);
        let (da_, db_) = (f16_bits(oa[0] as u32 | (oa[1] as u32) << 8), f16_bits(ob[0] as u32 | (ob[1] as u32) << 8));
        for j in 0..16usize {
            let va = (oa[2 + j] & 0xF) as f64;
            let vb = (ob[2 + j] & 0xF) as f64;
            let wa = (oa[2 + j] >> 4) as f64;
            let wb = (ob[2 + j] >> 4) as f64;
            for d in [(va - 8.0) * da_ - (vb - 8.0) * db_, (wa - 8.0) * da_ - (wb - 8.0) * db_] {
                let d = d.abs();
                sum_abs += d;
                sum_sq += d * d;
                if d > max { max = d; }
            }
        }
    }
    let rc = diff(&a, &b, &Options { quant_census: true, ..Default::default() }).unwrap();
    let c = census_of(&rc, "t.q4a");
    assert!((c.sum_abs - sum_abs).abs() < 1e-9, "census {} ref {}", c.sum_abs, sum_abs);
    assert!((c.sum_sq - sum_sq).abs() < 1e-9);
    assert!((c.max_abs - max).abs() < 1e-9);
    cleanup(&[a, b]);
}

fn f16_bits(bits: u32) -> f64 {
    // minimal independent f16 -> f64 (finite normal/subnormal via exponent math)
    let s = ((bits >> 15) & 1) as f64;
    let e = ((bits >> 10) & 0x1F) as i32;
    let m = (bits & 0x3FF) as f64;
    let v = if e == 0 { m * 2f64.powi(-24) } else { (m + 1024.0) * 2f64.powi(e - 25) };
    if s == 1.0 { -v } else { v }
}
