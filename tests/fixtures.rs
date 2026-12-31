//! Real-model fixture diffs (skipped gracefully when absent).

use std::path::PathBuf;
use weight_diff::*;

fn fixture_dir() -> PathBuf {
    PathBuf::from(std::env::var("GGUF_FIXTURE_DIR").unwrap_or_else(|_| "/home/caseydigennaro/models".into()))
}

#[test]
fn self_diff_lfm2_all_equal() {
    let p = fixture_dir().join("LFM2-350M/LFM2-350M-Q4_K_M.gguf");
    if !p.exists() { eprintln!("skip fixture: {}", p.display()); return; }
    let r = diff(&p, &p, &Options::default()).unwrap();
    assert!(!r.any_differences(), "self-diff must be identical: {}", r.to_json(false).chars().take(400).collect::<String>());
    assert_eq!(r.summary.equal, r.summary.tensors_total);
    // every tensor byte-identical to itself => sha_a == sha_b everywhere
    assert!(r.tensors.iter().all(|t| t.sha256_a == t.sha256_b));
    eprintln!("lfm2 self-diff: {} tensors, all equal", r.summary.tensors_total);
}

#[test]
fn self_diff_small_real_file_digests() {
    // 0.2.0 (grid PoC F2): a real small-file self-diff must yield identical
    // whole-file digests (a == b), verdict IDENTICAL, and agree with sha256sum(1).
    // Override the picked file with WDIFF_SMALL_FIXTURE=/path/to/small.gguf.
    let p = std::env::var("WDIFF_SMALL_FIXTURE").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from("/home/caseydigennaro/llama.cpp-upstream/models/ggml-vocab-gpt-2.gguf")
    });
    if !p.exists() { eprintln!("skip fixture: {}", p.display()); return; }
    let r = diff(&p, &p, &Options::default()).unwrap();
    assert!(!r.any_differences(), "self-diff must be IDENTICAL");
    assert!(r.a_sha256.is_some(), "whole-file digest must be present");
    assert_eq!(r.a_sha256, r.b_sha256);
    if let Ok(out) = std::process::Command::new("sha256sum").arg(&p).output() {
        if out.status.success() {
            let got = String::from_utf8_lossy(&out.stdout);
            let want = got.split_whitespace().next().unwrap_or("");
            assert_eq!(r.a_sha256.as_deref(), Some(want), "digest must match sha256sum(1)");
        }
    }
    eprintln!("small real self-diff: {} tensors, a_sha256={}", r.summary.tensors_total, r.a_sha256.unwrap());
}

#[test]
fn self_diff_qwen3_numeric_cosine_one() {
    let p = fixture_dir().join("Qwen3-0.6B-GGUF/qwen3-0.6b-bf16.gguf");
    if !p.exists() { eprintln!("skip fixture: {}", p.display()); return; }
    let r = diff(&p, &p, &Options::default()).unwrap();
    assert!(!r.any_differences());
    let emb = r.tensors.iter().find(|t| t.name.ends_with("token_embd.weight")).expect("embd tensor");
    let n = emb.numeric.as_ref().expect("bf16 numeric stats");
    assert_eq!(n.differing, 0);
    assert_eq!(n.max_abs, 0.0);
    assert!((n.cosine() - 1.0).abs() < 1e-12);
    eprintln!("qwen3-0.6b self-diff: embd elems {} cos=1.0", n.n_elems);
}

#[test]
fn chunk_size_invariance_on_real_file() {
    let p = fixture_dir().join("LFM2-350M/LFM2-350M-Q4_K_M.gguf");
    if !p.exists() { eprintln!("skip fixture: {}", p.display()); return; }
    let big = diff(&p, &p, &Options { chunk_bytes: 8 << 20, ..Default::default() }).unwrap();
    let small = diff(&p, &p, &Options { chunk_bytes: 4096, ..Default::default() }).unwrap();
    let pick = |r: &DiffReport, n: &str| r.tensors.iter().find(|t| t.name == n).and_then(|t| t.sha256_a.clone());
    let name = &big.tensors[big.tensors.len() / 2].name;
    assert_eq!(pick(&big, name), pick(&small, name), "chunking must not change digests ({name})");
}
