//! `rdna2spirv`: the translator's command line. Subcommands while the port is in progress:
//!   ir-digest | prelude-digest <dir> [--jobs N]   parse every .s listing in <dir>; print "<name>\t<sha256 of the IR as Python's
//!                                json.dumps(sort_keys=True)>" per file, sorted by name, progress on stderr

use std::io::Write;
use std::process::ExitCode;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use rdna2spirv::pystr::Json;
use sha2::{Digest, Sha256};

/// The lane-mask analysis of a program's whole instruction list as one block, sorted for comparison.
fn masks_json(p: &rdna2spirv::prelude::Prelude) -> Json {
    use rdna2spirv::lane_masks::{self, Key};
    let key = |k: &Key| match k {
        Key::Sgpr(r) => format!("s{r}"),
        Key::Vcc => "vcc".into(),
        Key::Lane(v, l) => format!("lane:{v}:{l}"),
        Key::V(v) => format!("v:{v}"),
    };
    let blocks = vec![p.insns.clone()];
    let a = lane_masks::analyse(&blocks, &[vec![]], p.wave64);
    let mut per = Vec::new();
    for i in 0..p.insns.len() {
        let mut m: Vec<(String, String)> = a.masks[&(0, i)]
            .iter()
            .map(|(k, v)| (key(k), v.name().to_string()))
            .collect();
        m.sort();
        let mut e: Vec<String> = a.either[&(0, i)].iter().map(key).collect();
        e.sort();
        per.push(Json::List(vec![
            Json::List(
                m.into_iter()
                    .map(|(k, v)| Json::List(vec![Json::Str(k), Json::Str(v)]))
                    .collect(),
            ),
            Json::List(e.into_iter().map(Json::Str).collect()),
            Json::Bool(a.writes.contains(&(0, i))),
        ]));
    }
    let parked = lane_masks::parked(&blocks, &a);
    Json::Map(vec![
        ("name".into(), Json::Str(p.name.clone())),
        ("per".into(), Json::List(per)),
        (
            "parked".into(),
            Json::List(
                parked
                    .iter()
                    .map(|(v, l)| {
                        Json::List(vec![Json::Int(i128::from(*v)), Json::Int(i128::from(*l))])
                    })
                    .collect(),
            ),
        ),
    ])
}

fn tree_json(items: &[rdna2spirv::cfg_structure::Item]) -> Json {
    use rdna2spirv::cfg_structure::Item;
    Json::List(
        items
            .iter()
            .map(|it| match it {
                Item::Block(b) => {
                    Json::List(vec![Json::Str("block".into()), Json::Int(*b as i128)])
                }
                Item::Guard(b, sub) => Json::List(vec![
                    Json::Str("guard".into()),
                    Json::Int(*b as i128),
                    tree_json(sub),
                ]),
                Item::Loop(b, sub) => Json::List(vec![
                    Json::Str("loop".into()),
                    Json::Int(*b as i128),
                    tree_json(sub),
                ]),
            })
            .collect(),
    )
}

fn edges_json(e: &[Vec<usize>]) -> Json {
    Json::List(
        e.iter()
            .map(|v| Json::List(v.iter().map(|x| Json::Int(*x as i128)).collect()))
            .collect(),
    )
}

/// The CFG of a branching program: raw edges, node splitting, structure and depth.
fn cfg_json(p: &rdna2spirv::prelude::Prelude) -> Result<Json, rdna2spirv::prelude::Unsupported> {
    use rdna2spirv::cfg_structure;
    use rdna2spirv::prelude::{BRANCHES, Unsupported, base_op, basic_blocks, fold_far_branches};
    let insns = fold_far_branches(p.insns.clone());
    let mut m = vec![("name".into(), Json::Str(p.name.clone()))];
    if !insns.iter().any(|i| BRANCHES.contains(&base_op(&i.op))) {
        m.push(("straight".into(), Json::Bool(true)));
        return Ok(Json::Map(m));
    }
    if insns
        .iter()
        .any(|i| BRANCHES.contains(&base_op(&i.op)) && i.enc.as_ref().is_none_or(|e| e.is_empty()))
    {
        return Err(Unsupported("branch without encoding".into()));
    }
    let b = basic_blocks(&insns)?;
    m.push(("raw_edges".into(), edges_json(&b.raw_edges)));
    let mut edges = b.raw_edges.clone();
    let mut orig: Vec<usize> = (0..edges.len()).collect();
    match cfg_structure::split_irreducible(&b.raw_edges) {
        None => m.push(("split".into(), Json::Null)),
        Some((g, o)) => {
            if g.len() > b.blocks.len() {
                edges = g;
                orig = o;
            }
            m.push(("split".into(), Json::Bool(true)));
        }
    }
    m.push((
        "orig".into(),
        Json::List(orig.iter().map(|x| Json::Int(*x as i128)).collect()),
    ));
    let succ: Vec<Vec<usize>> = edges
        .iter()
        .map(|e| {
            let mut seen = Vec::new();
            for x in e {
                if !seen.contains(x) {
                    seen.push(*x);
                }
            }
            seen
        })
        .collect();
    m.push(("succ".into(), edges_json(&succ)));
    match cfg_structure::structure(&succ) {
        None => m.push(("tree".into(), Json::Null)),
        Some(t) => {
            m.push(("depth".into(), Json::Int(cfg_structure::depth(&t) as i128)));
            m.push(("tree".into(), tree_json(&t)));
        }
    }
    Ok(Json::Map(m))
}

fn digest(dir: &str, jobs: usize, what: &str) -> ExitCode {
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
                    let name = rdna2spirv::pystr::stem(path).to_string();
                    if what == "module" || what == "ctx" {
                        let res = if what == "ctx" {
                            rdna2spirv::codegen::translate::context(path)
                        } else {
                            rdna2spirv::codegen::translate::translate(path).map(|r| r.0)
                        };
                        let line = match res {
                            Ok(text) => Sha256::digest(text.as_bytes())
                                .iter()
                                .map(|b| format!("{b:02x}"))
                                .collect(),
                            Err(e) => format!("ERR {}", e.0),
                        };
                        results.lock().unwrap().push((name, line));
                        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if n % 2000 == 0 || n == files.len() {
                            eprintln!(
                                "module-digest: {n}/{} files, {:.1} s",
                                files.len(),
                                start.elapsed().as_secs_f64()
                            );
                        }
                        continue;
                    }
                    let json = if what == "meta" {
                        match rdna2spirv::codegen::translate::meta(path) {
                            Ok(j) => j,
                            Err(e) => Json::Map(vec![("error".into(), Json::Str(e.0))]),
                        }
                    } else if what == "ir" {
                        match rdna2spirv::ir::parse_file(path) {
                            Ok(info) => info.to_json(),
                            Err(e) => Json::Str(format!("ERROR {e}")),
                        }
                    } else if what == "cfg" {
                        match rdna2spirv::prelude::prelude(path).and_then(|p| cfg_json(&p)) {
                            Ok(j) => j,
                            Err(e) => Json::Map(vec![
                                ("name".into(), Json::Str(name.clone())),
                                ("error".into(), Json::Str(e.0)),
                            ]),
                        }
                    } else if what == "masks" {
                        match rdna2spirv::prelude::prelude(path) {
                            Ok(p) => masks_json(&p),
                            Err(e) => Json::Map(vec![
                                ("name".into(), Json::Str(name.clone())),
                                ("error".into(), Json::Str(e.0)),
                            ]),
                        }
                    } else {
                        match rdna2spirv::prelude::prelude(path) {
                            Ok(p) => p.to_json(),
                            Err(e) => Json::Map(vec![
                                ("name".into(), Json::Str(name.clone())),
                                ("error".into(), Json::Str(e.0)),
                            ]),
                        }
                    };
                    let text = json.dumps();
                    let digest: String = Sha256::digest(text.as_bytes())
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect();
                    let keep_text = std::env::var_os("RDNA2SPIRV_DIGEST_TEXT").is_some();
                    let line = (name, if keep_text { text } else { digest });
                    results.lock().unwrap().push(line);
                    let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if n % 2000 == 0 || n == files.len() {
                        eprintln!(
                            "{what}-digest: {n}/{} files, {:.1} s",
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
        Some("synth") if args.len() >= 3 => {
            let n = args
                .iter()
                .position(|a| a == "--per-form")
                .and_then(|i| args.get(i + 1))
                .and_then(|v| v.parse().ok())
                .unwrap_or(3);
            match rdna2spirv::synth::run(&args[1], &args[2], n) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("ERROR: {e}");
                    ExitCode::from(2)
                }
            }
        }
        Some("translate") if args.len() == 2 => {
            match rdna2spirv::codegen::translate::translate(&args[1]) {
                Ok((text, _)) => {
                    print!("{text}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("{}", e.0);
                    ExitCode::from(1)
                }
            }
        }
        Some(
            cmd @ ("ir-digest" | "prelude-digest" | "masks-digest" | "cfg-digest" | "module-digest"
            | "ctx-digest" | "meta-digest"),
        ) if args.len() >= 2 => {
            let jobs = args
                .iter()
                .position(|a| a == "--jobs")
                .and_then(|i| args.get(i + 1))
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
            digest(&args[1], jobs, cmd.trim_end_matches("-digest"))
        }
        _ => {
            eprintln!(
                "usage: rdna2spirv ir-digest|prelude-digest|masks-digest|cfg-digest|module-digest|ctx-digest <dir> [--jobs N] | translate <file.s>"
            );
            ExitCode::from(2)
        }
    }
}
