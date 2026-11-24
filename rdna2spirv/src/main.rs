//! `rdna2spirv`: the translator's command line. Subcommands while the port is in progress:
//!   ir-digest <dir> [--jobs N]   parse every .s listing in <dir>; print "<name>\t<sha256 of the IR as Python's
//!                                json.dumps(sort_keys=True)>" per file, sorted by name, progress on stderr

use std::io::Write;
use std::process::ExitCode;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use sha2::{Digest, Sha256};

fn ir_digest(dir: &str, jobs: usize) -> ExitCode {
    let mut files: Vec<String> = match std::fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "s"))
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
        Err(e) => {
            eprintln!("ERROR: cannot list {dir}: {e}");
            return ExitCode::from(2);
        }
    };
    files.sort();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let results: Mutex<Vec<(String, String)>> = Mutex::new(Vec::with_capacity(files.len()));
    let start = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(path) = files.get(i) else { break };
                    let line = match rdna2spirv::ir::parse_file(path) {
                        Ok(info) => {
                            let digest = Sha256::digest(info.to_json().dumps().as_bytes());
                            (
                                info.name.clone(),
                                digest
                                    .iter()
                                    .map(|b| format!("{b:02x}"))
                                    .collect::<String>(),
                            )
                        }
                        Err(e) => (
                            rdna2spirv::pystr::stem(path).to_string(),
                            format!("ERROR {e}"),
                        ),
                    };
                    results.lock().unwrap().push(line);
                    let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if n % 2000 == 0 || n == files.len() {
                        eprintln!(
                            "ir-digest: {n}/{} files, {:.1} s",
                            files.len(),
                            start.elapsed().as_secs_f64()
                        );
                    }
                }
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for (name, digest) in results {
        writeln!(out, "{name}\t{digest}").unwrap();
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("ir-digest") if args.len() >= 2 => {
            let jobs = args
                .iter()
                .position(|a| a == "--jobs")
                .and_then(|i| args.get(i + 1))
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
            ir_digest(&args[1], jobs)
        }
        _ => {
            eprintln!("usage: rdna2spirv ir-digest <dir> [--jobs N]");
            ExitCode::from(2)
        }
    }
}
