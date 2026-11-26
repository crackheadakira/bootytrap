use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use rdna2spirv::front;
use victory_shader::structure::{Atom, LaneExit};
use victory_shader::{ir, range};

#[derive(Default)]
struct Tally {
    listings: usize,
    from_blob: usize,
    structured: usize,
    blocks: usize,
    vector: usize,
    guarded: usize,
    opaque: usize,
    lane_branches: usize,
    uniform_branches: usize,
    refused: BTreeMap<String, (usize, String)>,

    /// Every refusal in full, with --why
    why: Option<Vec<(String, String)>>,
}

impl Tally {
    fn refuse(&mut self, full: String, name: &str) {
        if let Some(w) = self.why.as_mut() {
            w.push((name.to_owned(), full.clone()));
        }
        self.refused
            .entry(group(&full))
            .or_insert((0, name.to_owned()))
            .0 += 1;
    }
}

// The reason without the offset and specifics after it
fn group(e: &str) -> String {
    let e: String = e.chars().take(100).collect();
    e.split(" at ").next().unwrap_or(&e).to_owned()
}

fn one(path: &str, t: &Mutex<Tally>) {
    let name = std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(path)
        .to_owned();
    t.lock().unwrap().listings += 1;
    let src = match front::load(path) {
        Ok(s) => s,
        Err(e) => return t.lock().unwrap().refuse(format!("input: {}", e.0), &name),
    };
    let built = std::panic::catch_unwind(|| range::build(&src.code, src.wave64, src.vgprs));
    let (program, structured) = match built {
        Ok(Ok(x)) => x,
        Ok(Err(e)) => return t.lock().unwrap().refuse(format!("ir: {e}"), &name),
        Err(_) => return t.lock().unwrap().refuse("ir: panic".into(), &name),
    };
    let mut t = t.lock().unwrap();
    t.from_blob += usize::from(src.from_blob);
    let s = match structured {
        Ok(s) => s,
        Err(e) => return t.refuse(format!("structure: {e}"), &name),
    };
    t.structured += 1;
    t.blocks += program.blocks.len();
    for (block, guards) in program.blocks.iter().zip(&s.guards) {
        t.vector += block
            .insts
            .iter()
            .filter(|i| i.read(ir::Reg::S(ir::EXEC)).is_some())
            .count();
        for g in guards.iter().flatten() {
            t.guarded += 1;
            t.opaque += usize::from(
                s.bools
                    .support(*g)
                    .iter()
                    .any(|a| matches!(a, Atom::Opaque(_))),
            );
        }
    }
    for exit in &s.exits {
        if let LaneExit::Branch { when, .. } = *exit {
            if s.bools
                .support(when)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(_)))
            {
                t.uniform_branches += 1;
            } else {
                t.lane_branches += 1;
            }
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(dir) = args.next() else {
        eprintln!("usage: rdna2spirv2 <folder of .s listings> [--why]");
        std::process::exit(2);
    };
    let why = args.any(|a| a == "--why");
    let listings = front::listings(&PathBuf::from(&dir));
    let t = Mutex::new(Tally {
        why: why.then(Vec::new),
        ..Tally::default()
    });
    let next = AtomicUsize::new(0);
    let started = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            s.spawn(|| {
                while let Some(p) = listings.get(next.fetch_add(1, Ordering::Relaxed)) {
                    one(p, &t);
                }
            });
        }
    });
    let t = t.into_inner().unwrap();
    println!(
        "listings {}: structured {} ({} code from the blob), {:.1} s",
        t.listings,
        t.structured,
        t.from_blob,
        started.elapsed().as_secs_f64()
    );
    println!(
        "blocks {}, vector instructions {}, guarded {} ({:.1}%, {} on opaque masks); branches {} per lane, {} uniform",
        t.blocks,
        t.vector,
        t.guarded,
        100.0 * t.guarded as f64 / t.vector.max(1) as f64,
        t.opaque,
        t.lane_branches,
        t.uniform_branches
    );
    let mut refused: Vec<_> = t.refused.into_iter().collect();
    refused.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    for (why, (n, example)) in refused {
        println!("  {n:>6}  {why}  (e.g. {example})");
    }
    for (name, full) in t.why.unwrap_or_default() {
        println!("{name}: {full}");
    }
}
