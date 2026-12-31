//! 0.3.0 acceptance pin: with the opt-in flags ABSENT, the report — JSON and
//! all — is byte-identical to what weight-diff 0.2.0 emitted for the same
//! files. The golden JSON was produced by the v0.2.0 tagged binary (git
//! worktree at tag v0.2.0, commit fc8ffc0) over the committed fixtures
//! tests/golden/{a,b}.gguf; the CLI was invoked with exactly the fixed
//! /tmp/wd030_golden paths the test reproduces here.

use std::path::{Path, PathBuf};
use weight_diff::*;

const GA: &str = "/tmp/wd030_golden/a.gguf";
const GB: &str = "/tmp/wd030_golden/b.gguf";

// The golden report embeds these exact paths, so both tests must share the
// fixture files; a process-level mutex keeps the two test threads from
// rewriting them under each other's diff() (parallel test threads).
static FIXTURE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn guard() -> std::sync::MutexGuard<'static, ()> {
    match FIXTURE_LOCK.lock() { Ok(g) => g, Err(p) => p.into_inner() }
}

fn install_fixtures() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    std::fs::create_dir_all("/tmp/wd030_golden").unwrap();
    for (src, dst) in [("a.gguf", GA), ("b.gguf", GB)] {
        let bytes = std::fs::read(dir.join(src)).unwrap();
        std::fs::write(dst, bytes).unwrap();
    }
}

fn golden() -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/report-0.2.0.json");
    std::fs::read_to_string(p).unwrap().trim_end().to_string()
}

#[test]
fn flags_absent_json_is_byte_identical_to_0_2_0() {
    let _lk = guard();
    install_fixtures();
    let r = diff(GA, GB, &Options::default()).unwrap();
    let j = r.to_json(false);
    let g = golden();
    assert_eq!(j, g, "0.3.0 default report must be byte-identical to 0.2.0");
    // belt and braces: neither opt-in section appears
    assert!(!r.numeric_enabled && !r.digests_enabled);
    assert!(!j.contains("\"block_digests\""));
    assert!(!j.contains("\"by_dtype\""));
    assert!(!j.contains("\"changed_bytes_total\""));
}

#[test]
fn flags_on_are_additive_tail_sections() {
    let _lk = guard();
    install_fixtures();
    let g = golden();
    let head = g.strip_suffix('}').unwrap();

    let r = diff(GA, GB, &Options { quant_census: true, ..Default::default() }).unwrap();
    let j = r.to_json(false);
    assert!(j.starts_with(head), "0.2 region must stay byte-identical with census on");
    assert!(j.ends_with('}'));
    assert!(j.contains(",\"numeric\":{"));
    assert!(!j.contains("\"block_digests\""));

    let r2 = diff(GA, GB, &Options { quant_census: true, block_digests: true, ..Default::default() }).unwrap();
    let j2 = r2.to_json(false);
    assert!(j2.starts_with(head), "0.2 region must stay byte-identical with both flags on");
    assert!(j2.contains(",\"numeric\":{"));
    assert!(j2.contains(",\"block_digests\":{"));
    // the golden fixture carries a q2_K differing tensor: honest skip, never a
    // silent zero — and the whole-file digests (a_sha256/b_sha256) stayed put
    assert!(j2.contains("numeric: skipped q2_K"));
    assert!(j2.contains("\"a_sha256\""));

    // CLI: RESULT lines appear only with the flags, exit code semantics kept
    let exe = env!("CARGO_BIN_EXE_weight-diff");
    let plain = std::process::Command::new(exe).args([GA, GB]).output().unwrap();
    assert_eq!(plain.status.code(), Some(1));
    let plain_s = String::from_utf8(plain.stdout).unwrap();
    assert!(!plain_s.contains("RESULT "), "flagless CLI text must have no RESULT lines");
    let num = std::process::Command::new(exe).args([GA, GB, "--numeric"]).output().unwrap();
    assert_eq!(num.status.code(), Some(1));
    let num_s = String::from_utf8(num.stdout).unwrap();
    assert!(num_s.contains("RESULT numeric_tensors="), "{num_s}");
    let dig = std::process::Command::new(exe).args([GA, GB, "--block-digests", "--block-digests-max", "2"]).output().unwrap();
    assert_eq!(dig.status.code(), Some(1));
    let dig_s = String::from_utf8(dig.stdout).unwrap();
    assert!(dig_s.contains("RESULT block_digest_tensors="), "{dig_s}");
}
