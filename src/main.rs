//! `weight-diff` CLI: compare two GGUF files. Exit 0 identical, 1 differences, 2 error.

use std::process::ExitCode;
use weight_diff::{diff, Options};

const HELP: &str = "weight-diff A.gguf B.gguf [options]

  --json            stable JSON report (schema weight-diff/v1) to stdout
  --only-changed    text mode: list only differing tensors (default)
  --all             text mode: list every tensor
  --no-numeric      skip f32/f16/bf16 numeric stats (byte+block compare only)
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
    let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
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
        println!("## verdict: {}", if report.any_differences() { "DIFFERENCES" } else { "IDENTICAL" });
    }
    if report.any_differences() { ExitCode::from(1) } else { ExitCode::SUCCESS }
}

fn trunc(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_string() } else { format!("{}…", s.chars().take(n - 1).collect::<String>()) }
}
