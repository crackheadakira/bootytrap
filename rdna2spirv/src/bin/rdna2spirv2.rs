use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use rdna2spirv::{cfg_structure, emit, front, structurize};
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
    cf_written: usize,
    loops: usize,
    forwarders: usize,
    dead_merges: usize,
    bad_programs: usize,
    bad_edges: usize,
    bad_targets: usize,
    bad_target_insts: usize,
    tail_targets: usize,
    tail_insts: usize,
    natural: usize,
    numbered: usize,
    refused: BTreeMap<String, (usize, String)>,
    emitted: usize,
    emit_failed: usize,

    /// Instruction name -> (programs using it unsupported, programs it alone blocks)
    missing: BTreeMap<String, (usize, usize)>,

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

fn one(path: &str, cf: Option<&PathBuf>, out: Option<&PathBuf>, t: &Mutex<Tally>) {
    let name = std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(path)
        .to_owned();
    let tally = t;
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
    if let Some(dir) = out {
        drop(t);
        let r = emit_one(&src, &program, &s);
        let mut t = tally.lock().unwrap();
        match r {
            Ok(words) => {
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                if dir.as_os_str() == "-"
                    || std::fs::write(dir.join(format!("{name}.spv")), bytes).is_ok()
                {
                    t.emitted += 1;
                }
            }
            Err(e) => {
                t.emit_failed += 1;
                match e.strip_prefix("unsupported: ") {
                    Some(names) => {
                        let names: Vec<&str> = names.split(' ').collect();
                        let alone = names.len() == 1;
                        for n in names {
                            let e = t.missing.entry(n.to_owned()).or_default();
                            e.0 += 1;
                            e.1 += usize::from(alone);
                        }
                    }
                    None => t.refuse(format!("emit: {e}"), &name),
                }
            }
        }
        return;
    }
    if let Some(dir) = cf {
        match structurize::structurize(program.blocks.len(), &s) {
            Ok(g) => {
                let bad = structurize::violations(&g);
                let words = if bad.is_empty() {
                    t.natural += 1;
                    emit::control_flow_module(&g, [64, 1, 1])
                } else {
                    // The block-number form takes what the natural constructs cannot express
                    let terms = match structurize::lane_terms(program.blocks.len(), &s) {
                        Ok(terms) => terms,
                        Err(e) => return t.refuse(format!("structurize: {e}"), &name),
                    };
                    let succ: Vec<Vec<usize>> = terms.iter().map(|x| x.succ()).collect();
                    let Some(items) = cfg_structure::structure(&succ) else {
                        return t.refuse("structurize: irreducible".into(), &name);
                    };
                    t.numbered += 1;
                    emit::block_number_module(&terms, &items, [64, 1, 1])
                };
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                if std::fs::write(dir.join(format!("{name}.spv")), bytes).is_ok() {
                    t.cf_written += 1;
                }
                t.loops += g.loops;
                t.forwarders += g.forwarders;
                t.dead_merges += g.dead_merges;
                if std::env::var("RDNA2SPIRV2_DUMP").is_ok_and(|n| n == name) {
                    for (i, n) in g.nodes.iter().enumerate() {
                        println!("node {i}: {:?} {:?} {:?}", n.origin, n.term, n.merge);
                    }
                    for (b, e) in s.exits.iter().enumerate() {
                        println!(
                            "lane exit {b}: {e:?} insts {}",
                            program.blocks[b].insts.len()
                        );
                    }
                    println!("violations {bad:?}");
                }
                if !bad.is_empty() {
                    t.bad_programs += 1;
                    t.bad_edges += bad.len();
                    let targets: std::collections::BTreeSet<usize> =
                        bad.iter().map(|x| x.2).collect();
                    t.bad_targets += targets.len();
                    for target in targets {
                        if let structurize::Origin::Block(b) = g.nodes[target].origin {
                            t.bad_target_insts += program.blocks[b].insts.len();
                        }
                        // A tail: a chain of single-successor blocks ending the program
                        let (mut v, mut insts, mut steps) = (target, 0usize, 0);
                        let tail = loop {
                            if let structurize::Origin::Block(b) = g.nodes[v].origin {
                                insts += program.blocks[b].insts.len();
                            }
                            match g.nodes[v].term {
                                structurize::Term::Return => break true,
                                structurize::Term::Jump(n) if steps < 64 => {
                                    v = n;
                                    steps += 1;
                                }
                                _ => break false,
                            }
                        };
                        if tail {
                            t.tail_targets += 1;
                            t.tail_insts += insts;
                        }
                    }
                }
            }
            Err(e) => t.refuse(format!("structurize: {e}"), &name),
        }
    }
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

fn emit_one(
    src: &front::Source,
    program: &ir::Program,
    s: &victory_shader::structure::Structured,
) -> Result<Vec<u32>, String> {
    let g = structurize::structurize(program.blocks.len(), s)?;
    if structurize::violations(&g).is_empty() {
        return emit::compute::compute_module(src, program, s, Some(&g), None);
    }
    let terms = structurize::lane_terms(program.blocks.len(), s)?;
    let succ: Vec<Vec<usize>> = terms.iter().map(|x| x.succ()).collect();
    let items = cfg_structure::structure(&succ).ok_or("irreducible")?;
    emit::compute::compute_module(src, program, s, None, Some((&terms, &items)))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(dir) = args.next() else {
        eprintln!(
            "usage: rdna2spirv2 <folder of .s listings> [--why] [--cf <out dir>] [--emit <out dir>]"
        );
        std::process::exit(2);
    };
    let rest: Vec<String> = args.collect();
    let why = rest.iter().any(|a| a == "--why");
    let cf = rest
        .iter()
        .position(|a| a == "--cf")
        .and_then(|i| rest.get(i + 1))
        .map(PathBuf::from);
    let out = rest
        .iter()
        .position(|a| a == "--emit")
        .and_then(|i| rest.get(i + 1))
        .map(PathBuf::from);
    for d in cf.iter().chain(&out).filter(|d| d.as_os_str() != "-") {
        let _ = std::fs::create_dir_all(d);
    }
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
                    one(p, cf.as_ref(), out.as_ref(), &t);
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
    if cf.is_some() {
        println!(
            "control-flow modules {}: {} natural, {} block-number; loops {}, forwarding blocks {}, dead merges {}",
            t.cf_written, t.natural, t.numbered, t.loops, t.forwarders, t.dead_merges
        );
        println!(
            "unstructured exits: {} programs, {} edges into {} blocks ({} instructions in those blocks)",
            t.bad_programs, t.bad_edges, t.bad_targets, t.bad_target_insts
        );
        println!(
            "  of those, tails to the end: {} blocks, {} instructions along them",
            t.tail_targets, t.tail_insts
        );
    }
    if out.is_some() {
        println!("modules {}, refused {}", t.emitted, t.emit_failed);
        let mut missing: Vec<_> = t.missing.iter().collect();
        missing.sort_by(|a, b| b.1.0.cmp(&a.1.0));
        for (n, (uses, alone)) in missing.iter().take(80) {
            println!("  {uses:>6} {alone:>5}  {n}");
        }
        println!("  ({} names)", missing.len());
    }
    let mut refused: Vec<_> = t.refused.into_iter().collect();
    refused.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    for (why, (n, example)) in refused {
        println!("  {n:>6}  {why}  (e.g. {example})");
    }
    for (name, full) in t.why.unwrap_or_default() {
        println!("{name}: {full}");
    }
}
