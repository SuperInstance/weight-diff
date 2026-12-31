//! `weight-diff` CLI: compare two GGUF files. Exit 0 identical, 1 differences, 2 error.

use std::process::ExitCode;
use weight_diff::{diff, Options};

const HELP: &str = "weight-diff A.gguf B.gguf [options]

  --json            stable JSON report (schema weight-diff/v1) to stdout
  --only-changed    text mode: list only differing tensors (default)
  --all             text mode: list every tensor
  --no-numeric      skip f32/f16/bf16 numeric stats (byte+block compare only)
  --numeric         quantized numeric census (0.3): dequantized per-block delta
                    stats for every DIFFERING tensor (adds 'numeric' JSON
                    section + RESULT line; unsupported dtypes reported skipped)
  --block-digests   per-block sha256 of differing blocks of differing tensors
                    (adds 'block_digests' JSON section + RESULT line)
  --block-digests-max N
                    cap on digest entries per tensor (default 1000)
  --meta-only       compare metadata only; skip tensor data
  --chunk-mib N     streaming chunk size (default 8)

Exit codes: 0 = identical, 1 = differences found, 2 = error.
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        eprint!("{HELP}");
        return ExitCode::from(2);
    }
    // positional paths: everything not a flag, and not the value slot of a
    // valued flag (--chunk-mib / --block-digests-max). Pre-existing 0.2 quirk
    // kept honest: `weight-diff a b --chunk-mib 4` used to see three positionals.
    const VALUED: [&str; 2] = ["--chunk-mib", "--block-digests-max"];
    let mut skip_value = false;
    let mut positional: Vec<&String> = Vec::new();
    for a in &args {
        if skip_value { skip_value = false; continue; }
        if VALUED.contains(&a.as_str()) { skip_value = true; continue; }
        if !a.starts_with("--") { positional.push(a); }
    }
    if positional.len() != 2 {
        eprintln!("error: need exactly two GGUF paths");
        eprint!("{HELP}");
        return ExitCode::from(2);
    }
    let mut opts = Options::default();
    if args.iter().any(|a| a == "--no-numeric") { opts.numeric = false; }
    if args.iter().any(|a| a == "--meta-only") { opts.meta_only = true; }
    if let Some(i) = args.iter().position(|a| a == "--chunk-mib") {
        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
            opts.chunk_bytes = v.max(1) << 20;
        }
    }
    if args.iter().any(|a| a == "--numeric") { opts.quant_census = true; }
    if args.iter().any(|a| a == "--block-digests") { opts.block_digests = true; }
    if let Some(i) = args.iter().position(|a| a == "--block-digests-max") {
        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
            opts.block_digests_max = v;
        }
    }
    let json = args.iter().any(|a| a == "--json");
    let all = args.iter().any(|a| a == "--all");

    let report = match diff(&positional[0], &positional[1], &opts) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    if json {
        println!("{}", report.to_json(false));
    } else {
        println!("# weight-diff v1");
        println!("# A: {} (arch {})", report.path_a.display(), report.arch_a.as_deref().unwrap_or("?"));
        println!("# B: {} (arch {})", report.path_b.display(), report.arch_b.as_deref().unwrap_or("?"));
        if report.summary.meta_changed > 0 {
            println!("## metadata: {} only_a, {} only_b, {} changed", report.meta.only_a.len(), report.meta.only_b.len(), report.meta.changed.len());
            for c in report.meta.changed.iter().take(40) {
                println!("META {} : {} -> {}", c.key, trunc(&c.a, 60), trunc(&c.b, 60));
            }
            for k in report.meta.only_a.iter().take(20) { println!("META only_a {k}"); }
            for k in report.meta.only_b.iter().take(20) { println!("META only_b {k}"); }
        } else {
            println!("## metadata: identical");
        }
        println!("## tensors: total {} equal {} bytes_differ {} shape {} dtype {} only_a {} only_b {}",
            report.summary.tensors_total, report.summary.equal, report.summary.bytes_differ,
            report.summary.shape_differ, report.summary.dtype_differ, report.summary.only_a, report.summary.only_b);
        for t in &report.tensors {
            let changed = t.status != weight_diff::TensorStatus::Equal;
            if !all && !changed { continue; }
            print!("TENSOR {} {:?}", t.name, t.status);
            if changed { print!(" dims {:?}->{:?} {}->{}", t.dims_a, t.dims_b, t.dtype_a, t.dtype_b); }
            if let Some(n) = &t.numeric {
                print!(" elems {} diff {} signflips {} max_abs {:.3e} rms {:.3e} cos {:.9}",
                    n.n_elems, n.differing, n.sign_flips, n.max_abs, n.rms(), n.cosine());
            }
            if let Some((d, tot)) = t.blocks {
                if d > 0 || all { print!(" blocks {d}/{tot}"); }
            }
            println!();
        }
        if opts.quant_census {
            if report.data_compared {
                println!("## numeric census: tensors={} bytes_differing={} skipped={}",
                    report.numeric_tensors(), report.numeric_bytes_differing().unwrap_or(0), report.numeric_skipped());
                for t in &report.tensors {
                    if t.status == weight_diff::TensorStatus::BytesDiffer {
                        if let Some(c) = &t.census {
                            if !c.supported {
                                println!("NUMERIC skipped {} dtype {} (numeric: skipped {})",
                                    t.name, c.dtype_code, t.dtype_a);
                            }
                        }
                    }
                }
            } else {
                println!("## numeric census: not computed (meta_only)");
            }
        }
        if opts.block_digests && !report.data_compared {
            println!("## block digests: not computed (meta_only)");
        }
        println!("## verdict: {}", if report.any_differences() { "DIFFERENCES" } else { "IDENTICAL" });
        // 0.3.0 RESULT lines (family convention, text mode only, and only
        // when the opt-in flags ran — flagless output stays 0.2-identical).
        if opts.quant_census {
            println!("RESULT numeric_tensors={} numeric_skipped={} numeric_bytes_differing={}",
                report.numeric_tensors(), report.numeric_skipped(),
                report.numeric_bytes_differing().unwrap_or(0));
        }
        if opts.block_digests {
            println!("RESULT block_digest_tensors={} block_digest_entries={} block_digest_truncated={} block_digests_max={}",
                report.digest_tensor_count().unwrap_or(0), report.digest_entry_count().unwrap_or(0),
                report.digest_truncated_count().unwrap_or(0), opts.block_digests_max);
        }
    }
    if report.any_differences() { ExitCode::from(1) } else { ExitCode::SUCCESS }
}

fn trunc(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_string() } else { format!("{}…", s.chars().take(n - 1).collect::<String>()) }
}
