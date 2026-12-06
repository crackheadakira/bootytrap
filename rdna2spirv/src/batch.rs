use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::{cfg_structure, emit, front, structurize};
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

    /// Programs translated with something they read not provided (front::Source::notes)
    notes: Vec<(String, String)>,
}

impl Tally {
    fn refuse(&mut self, full: String, name: &str) {
        self.refused
            .entry(group(&full))
            .or_insert((0, name.to_owned()))
            .0 += 1;
        if let Some(w) = self.why.as_mut() {
            w.push((name.to_owned(), full));
        }
    }
}

// The reason without the offset and specifics after it
fn group(e: &str) -> String {
    let e: String = e.chars().take(100).collect();
    e.split(" at ").next().unwrap_or(&e).to_owned()
}

fn one(
    path: &str,
    stage: Option<&str>,
    cf: Option<&PathBuf>,
    out: Option<&PathBuf>,
    t: &Mutex<Tally>,
) {
    let name = std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(path)
        .to_owned();
    let tally = t;
    let src = front::load(path);
    if let (Some(want), Ok(src)) = (stage, &src) {
        if src.stage != want {
            return;
        }
    }
    t.lock().unwrap().listings += 1;
    let src = match src {
        Ok(s) => s,
        Err(e) => return t.lock().unwrap().refuse(format!("input: {}", e.0), &name),
    };
    for n in &src.notes {
        t.lock().unwrap().notes.push((name.clone(), n.clone()));
    }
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
        let r = emit::translate_built(&src, &program, &s);
        let mut t = tally.lock().unwrap();
        match r {
            Ok(emitted) => {
                let bytes: Vec<u8> = emitted.words.iter().flat_map(|w| w.to_le_bytes()).collect();
                if dir.as_os_str() == "-"
                    || std::fs::write(dir.join(format!("{name}.spv")), bytes).is_ok()
                {
                    t.emitted += 1;
                }
            }
            Err(e) => {
                t.emit_failed += 1;
                if let Some(w) = t.why.as_mut() {
                    w.push((name.clone(), e.clone()));
                }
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

// The production run (tools/rdna2spirv.py's driver): each listing translated and validated into <out>/<name>.spv,
// a refused one's earlier module removed, and index.json (the entries the runtime creates pipelines from) merged
// with the one there and renamed into place last, so its presence means the run finished
fn produce(
    dir: &str,
    out: &std::path::Path,
    validate: bool,
    limit: Option<usize>,
    modules: bool,
    jobs: usize,
) -> i32 {
    if let Err(e) = std::fs::create_dir_all(out) {
        eprintln!("cannot create {}: {e}", out.display());
        return 2;
    }
    let mut listings = front::listings(&PathBuf::from(dir));
    if let Some(n) = limit {
        listings.truncate(n);
    }
    let index_path = out.join("index.json");
    let mut index: serde_json::Map<String, serde_json::Value> = std::fs::read(&index_path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    let _ = std::fs::remove_file(&index_path);
    let results = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let started = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| {
                while let Some(p) = listings.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let r = produce_one(p, out, validate, modules);
                    results.lock().unwrap().push(r);
                    done.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
        // Progress for long runs (make_game's shaders stage shows these lines), every 5 s
        let total = listings.len();
        if total >= 200 {
            let (done, started) = (&done, &started);
            s.spawn(move || {
                let tick = std::time::Duration::from_millis(250);
                let mut last = std::time::Instant::now();
                loop {
                    std::thread::sleep(tick);
                    let n = done.load(Ordering::Relaxed);
                    if n >= total {
                        return;
                    }
                    if last.elapsed().as_secs() < 5 {
                        continue;
                    }
                    last = std::time::Instant::now();
                    let secs = started.elapsed().as_secs_f64();
                    let left = if n > 0 { secs / n as f64 * (total - n) as f64 } else { 0.0 };
                    println!(
                        "  translating: {n} of {total} shaders ({:.0}%), {secs:.0} s, about {left:.0} s left",
                        100.0 * n as f64 / total as f64
                    );
                    use std::io::Write;
                    let _ = std::io::stdout().flush();
                }
            });
        }
    });
    let mut why: BTreeMap<String, usize> = BTreeMap::new();
    let (mut ok, mut total) = (0, 0);
    let mut notes = Vec::new();
    for (name, r, n) in results.into_inner().unwrap() {
        total += 1;
        notes.extend(n.into_iter().map(|n| (name.clone(), n)));
        match r {
            Ok(entry) => {
                ok += 1;
                index.insert(name, entry);
            }
            Err(e) => {
                index.remove(&name);
                *why.entry(group(&e)).or_default() += 1;
            }
        }
    }
    let tmp = out.join("index.json.tmp");
    let text = serde_json::to_string_pretty(&serde_json::Value::Object(index)).unwrap_or_default();
    if std::fs::write(&tmp, text + "\n").is_err() || std::fs::rename(&tmp, &index_path).is_err() {
        eprintln!("cannot write {}", index_path.display());
        return 2;
    }
    println!(
        "{total} shaders: {ok} translated{}, {:.1} s",
        if validate { " and pass spirv-val" } else { "" },
        started.elapsed().as_secs_f64()
    );
    let mut why: Vec<_> = why.into_iter().collect();
    why.sort_by(|a, b| b.1.cmp(&a.1));
    for (w, n) in why.iter().take(25) {
        println!("  {n:6}  {w}");
    }
    if !notes.is_empty() {
        notes.sort();
        println!(
            "notes: {} (translated, but reading what the translation does not provide)",
            notes.len()
        );
        for (name, note) in &notes {
            println!("  {name}: {note}");
        }
    }
    0
}

fn produce_one(
    path: &str,
    out: &std::path::Path,
    validate: bool,
    modules: bool,
) -> (String, Result<serde_json::Value, String>, Vec<String>) {
    let name = std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(path)
        .to_owned();
    let spv = out.join(format!("{name}.spv"));
    let notes = std::cell::RefCell::new(Vec::new());
    let r = (|| {
        let src = front::load(path).map_err(|e| format!("input: {}", e.0))?;
        notes.borrow_mut().clone_from(&src.notes);
        let (program, s) = emit::build(&src)?;
        let emitted = std::panic::catch_unwind(|| emit::translate_built(&src, &program, &s))
            .map_err(|_| "panic".to_string())??;
        let meta = crate::meta::collect(path, &src, &program);
        if !modules {
            return Ok(crate::index::entry(path, &src, &emitted, meta));
        }
        let tmp = out.join(format!("{name}.spv.tmp"));
        let check = |words: &[u32]| -> Result<(), String> {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&tmp, bytes).map_err(|e| format!("write: {e}"))?;
            if !validate {
                return Ok(());
            }
            // spirv-val refuses an unknown instruction set: it checks a twin with each Bootytrap.AMD call as an
            // OpUndef of its result type, and the module as written is what stays on disk
            let twin = validation_twin(words);
            let checked = if twin.len() != words.len() || twin != words {
                let t = out.join(format!("{name}.twin.spv.tmp"));
                let bytes: Vec<u8> = twin.iter().flat_map(|w| w.to_le_bytes()).collect();
                std::fs::write(&t, bytes).map_err(|e| format!("write: {e}"))?;
                Some(t)
            } else {
                None
            };
            let exe = std::env::var("SPIRV_VAL").unwrap_or_else(|_| "spirv-val".into());
            let v = std::process::Command::new(&exe)
                .args([
                    "--target-env",
                    "vulkan1.3",
                    "--allow-offset-texture-operand",
                ])
                .arg(checked.as_ref().unwrap_or(&tmp))
                .output()
                .map_err(|e| format!("{exe}: {e}"))?;
            if let Some(t) = &checked {
                let _ = std::fs::remove_file(t);
            }
            if v.status.success() {
                return Ok(());
            }
            let _ = std::fs::remove_file(&tmp);
            let msg = String::from_utf8_lossy(&v.stderr)
                .lines()
                .next()
                .unwrap_or("")
                .to_owned();
            Err(format!("INVALID: {msg}"))
        };
        let mut emitted = emitted;
        if let Err(e) = check(&emitted.words) {
            // Natural constructs the validator refuses: the block-number form instead
            if emitted.info.control_flow != "structured" {
                return Err(e);
            }
            emit::set_force_numbered(true);
            let again = std::panic::catch_unwind(|| emit::translate_built(&src, &program, &s));
            emit::set_force_numbered(false);
            emitted = again.map_err(|_| "panic".to_string())??;
            check(&emitted.words).map_err(|n| format!("{e}; block-number form: {n}"))?;
        }
        std::fs::rename(&tmp, &spv).map_err(|e| format!("rename: {e}"))?;
        Ok(crate::index::entry(path, &src, &emitted, meta))
    })();
    if r.is_err() && modules {
        let _ = std::fs::remove_file(&spv);
    }
    (name, r, notes.into_inner())
}

/// Run the shared translator driver. The first argument is the program name.
pub fn run(argv: Vec<String>) -> i32 {
    static RUN: Mutex<()> = Mutex::new(());
    let _guard = RUN.lock().unwrap_or_else(|error| error.into_inner());
    // Emit options are global today, so serialize batch jobs and reset the
    // profile before each job. The launcher can run this on a worker thread.
    emit::set_default_rdna_profile(false);
    emit::set_emulate_wave64(false);
    emit::set_native_buffers(false);
    emit::set_raw_descriptors(false);
    emit::set_select_guards(false);
    emit::set_arith_lane_bits(false);
    emit::set_ms_workgroup_index(false);
    emit::set_bvh_native(false);
    emit::set_fma(emit::Fma::Glsl);
    emit::clear_native_ops();
    for (i, arg) in argv.iter().enumerate() {
        if arg == "--shader-profile" {
            match argv.get(i + 1).map(String::as_str) {
                Some("rdna") => emit::set_default_rdna_profile(true),
                Some("portable") => emit::set_default_rdna_profile(false),
                _ => {
                    eprintln!("--shader-profile expects portable or rdna");
                    return 2;
                }
            }
        }
    }
    if argv.iter().any(|a| a == "--wave64-emulate") {
        crate::emit::set_emulate_wave64(true);
    }
    if argv.iter().any(|a| a == "--native-buffers") {
        crate::emit::set_native_buffers(true);
    }
    if argv.iter().any(|a| a == "--raw-descriptors") {
        crate::emit::set_raw_descriptors(true);
    }
    {
        use crate::emit::{Native, set_native};
        if argv.iter().any(|a| a == "--native-f16") {
            set_native(Native::F16Fma, true);
            set_native(Native::F16Convert, true);
        }
        if argv.iter().any(|a| a == "--native-float") {
            set_native(Native::FloatRound, true);
            set_native(Native::FloatToInt, true);
            set_native(Native::FloatMinmax, true);
            set_native(Native::FloatClamp, true);
        }
        if argv.iter().any(|a| a == "--native-subgroup") {
            set_native(Native::LaneCount, true);
        }
        if let Some(i) = argv.iter().position(|a| a == "--native-ops") {
            let list = argv.get(i + 1).map(String::as_str).unwrap_or("");
            if let Err(e) = crate::emit::set_native_ops(list) {
                eprintln!("rdna2spirv2: {e}");
                return 2;
            }
        }
    }
    if argv.iter().any(|a| a == "--select-guards") {
        crate::emit::set_select_guards(true);
    }
    if argv.iter().any(|a| a == "--arith-lane-bits") {
        crate::emit::set_arith_lane_bits(true);
    }
    if argv.iter().any(|a| a == "--ms-workgroup-index") {
        crate::emit::set_ms_workgroup_index(true);
    }
    if argv.iter().any(|a| a == "--bvh-native") {
        crate::emit::set_bvh_native(true);
    }
    match argv
        .iter()
        .position(|a| a == "--fma")
        .and_then(|i| argv.get(i + 1))
        .map(String::as_str)
    {
        None | Some("glsl") => {}
        Some("khr") => crate::emit::set_fma(crate::emit::Fma::Khr),
        Some("exact") => crate::emit::set_fma(crate::emit::Fma::Exact),
        Some(m) => {
            eprintln!("--fma {m}: glsl, khr or exact");
            return 2;
        }
    }
    if let Some(i) = argv.iter().position(|a| a == "--out") {
        let (Some(dir), Some(out)) = (argv.get(1), argv.get(i + 1)) else {
            eprintln!(
                "usage: rdna2spirv2 <folder of .s listings> --out <dir> [--no-validate] [--index-only] [--limit N] [--fma glsl|khr|exact] [--wave64-emulate] [--bvh-native] [--ms-workgroup-index] [--raw-descriptors] [--native-buffers] [--arith-lane-bits] [--select-guards] [--native-f16] [--native-float] [--native-subgroup] [--native-ops a,b,..] [--shader-profile portable|rdna]"
            );
            return 2;
        };
        let limit = argv
            .iter()
            .position(|a| a == "--limit")
            .and_then(|i| argv.get(i + 1))
            .and_then(|n| n.parse().ok());
        let validate = !argv.iter().any(|a| a == "--no-validate");
        // --index-only: the entries without the modules, to compare an index without the disk for a full set
        let modules = !argv.iter().any(|a| a == "--index-only");
        let jobs = argv
            .iter()
            .position(|a| a == "--jobs")
            .and_then(|i| argv.get(i + 1))
            .and_then(|n| n.parse::<std::num::NonZeroUsize>().ok())
            .map_or_else(
                || std::thread::available_parallelism().map_or(4, |n| n.get()),
                |n| n.get(),
            );
        return produce(
            dir,
            std::path::Path::new(out),
            validate,
            limit,
            modules,
            jobs,
        );
    }
    let mut args = argv.into_iter().skip(1);
    let Some(dir) = args.next() else {
        eprintln!(
            "usage: rdna2spirv2 <folder of .s listings> [--why] [--stage cs|ps|vs|ms|gs] [--cf <out dir>] [--emit <out dir>]"
        );
        return 2;
    };
    let rest: Vec<String> = args.collect();
    let why = rest.iter().any(|a| a == "--why");
    let stage = rest
        .iter()
        .position(|a| a == "--stage")
        .and_then(|i| rest.get(i + 1))
        .cloned();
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
                    one(p, stage.as_deref(), cf.as_ref(), out.as_ref(), &t);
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
    if !t.notes.is_empty() {
        println!(
            "notes: {} (translated, but reading what the translation does not provide)",
            t.notes.len()
        );
        for (name, note) in &t.notes {
            println!("  {name}: {note}");
        }
    }
    for (name, full) in t.why.unwrap_or_default() {
        println!("{name}: {full}");
    }
    0
}

/// The module with every call of the Bootytrap.AMD set (emit/bvh.rs) replaced by OpUndef of its result type and the
/// import dropped, for spirv-val; the same words when the module has none
fn validation_twin(words: &[u32]) -> Vec<u32> {
    const EXT_INST_IMPORT: u32 = 11;
    const EXT_INST: u32 = 12;
    const UNDEF: u32 = 1;
    let name: Vec<u8> = crate::emit::bvh::BOOTYTRAP_SET.bytes().collect();
    let mut set = None;
    let mut at = 5;
    while at < words.len() {
        let (len, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if len == 0 {
            return words.to_vec();
        }
        if op == EXT_INST_IMPORT && at + len <= words.len() {
            let bytes: Vec<u8> = words[at + 2..at + len]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            if bytes.split(|&b| b == 0).next() == Some(&name[..]) {
                set = Some(words[at + 1]);
                break;
            }
        }
        at += len;
    }
    let Some(set) = set else {
        return words.to_vec();
    };
    // A call with no result (BufferStore) is dropped: there is no void OpUndef
    const TYPE_VOID: u32 = 19;
    let mut void = None;
    let mut at = 5;
    while at < words.len() {
        let (len, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if len == 0 {
            break;
        }
        if op == TYPE_VOID && len >= 2 {
            void = Some(words[at + 1]);
            break;
        }
        at += len;
    }
    let mut out = words[..5].to_vec();
    let mut at = 5;
    while at < words.len() {
        let (len, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        let inst = &words[at..(at + len).min(words.len())];
        if op == EXT_INST_IMPORT && inst.get(1) == Some(&set) {
        } else if op == EXT_INST && inst.get(3) == Some(&set) {
            if Some(inst[1]) != void {
                out.extend_from_slice(&[(3 << 16) | UNDEF, inst[1], inst[2]]);
            }
        } else {
            out.extend_from_slice(inst);
        }
        at += len.max(1);
    }
    out
}
