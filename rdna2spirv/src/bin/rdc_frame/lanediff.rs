// rdc_frame lanediff: two translations of one shader (per-lane and RDNA2SPIRV_CONSOLE=1, or any two builds) in the
// interpreter on the same synthesized environment (synth.rs), every result compared: a mesh shader's counts and
// outputs, every memory word either side wrote. No GPU.
//
//   rdc_frame lanediff <dir A> <dir B> <name> [--seeds N] [--seed S] [--groups G] [--trace id,id..]
//
// Each dir holds <name>.spv and an index.json with its entry (the environment comes from A's).

use crate::synth::{environment, unsupported, PAGE};
use rdna2spirv::interp::{Config, Interface, Module, Run, SharedMemory, Val};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

const BI_PRIMITIVE_TRIANGLE_INDICES: u32 = 5296;
const BI_FRAG_COORD: u32 = 15;
const BI_FRONT_FACING: u32 = 17;
const BI_HELPER: u32 = 23;
const BI_BARY: u32 = 5286;
const BI_BARY_LINEAR: u32 = 5287;

// A pixel shader's lane inputs for one seed and wave, the same for both translations: 16 quads of an 8x8 tile
// (lane = quad * 4 + y * 2 + x, as rdc_frame draw), varyings from synth's data mix, normalised barycentrics
fn pixel_inputs(io: &[Interface], seed: u64, g: u32) -> std::collections::HashMap<(u32, u32), Vec<u32>> {
    let mut x = (seed ^ ((g as u64) << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut out = std::collections::HashMap::new();
    let mut by_loc: BTreeMap<(u32, u32), Vec<u32>> = BTreeMap::new();
    for lane in 0..64u32 {
        let q = lane / 4;
        let (px, py) = (((q % 4) * 2 + (lane & 1)) as f32, ((q / 4) * 2 + ((lane >> 1) & 1)) as f32);
        let unit = |r: u64| (r >> 40) as f32 / (1u64 << 24) as f32;
        let (a, b) = (unit(next()), unit(next()));
        let (a, b) = if a + b > 1.0 { (1.0 - a, 1.0 - b) } else { (a, b) };
        let bary = [a, b, 1.0 - a - b].map(f32::to_bits).to_vec();
        let z = unit(next());
        for i in io.iter().filter(|i| !i.output) {
            let v: Vec<u32> = match (i.builtin, i.location) {
                (Some(BI_FRAG_COORD), _) => [px + 0.5, py + 0.5, z, 1.0].map(f32::to_bits).to_vec(),
                (Some(BI_FRONT_FACING), _) => vec![1],
                (Some(BI_HELPER), _) => vec![0],
                (Some(41), _) => vec![lane],
                (Some(BI_BARY), _) | (Some(BI_BARY_LINEAR), _) => bary.clone(),
                (None, Some(_)) => (0..i.components.max(1))
                    .map(|_| match next() % 100 {
                        0..=44 => (next() % 16) as u32,
                        45..=79 => unit(next()).to_bits(),
                        _ => ((unit(next()) - 0.5) * 16.0).to_bits(),
                    })
                    .collect(),
                _ => continue,
            };
            by_loc.insert((lane, i.var), v);
        }
    }
    for (k, v) in by_loc {
        out.insert(k, v);
    }
    out
}

fn words(v: &Val) -> Vec<u32> {
    match v {
        Val::S(x) => vec![*x as u32],
        Val::C(p) => p.iter().flat_map(words).collect(),
        _ => vec![0xdead_beef],
    }
}

fn elem(v: &Val, k: usize) -> Val {
    match v {
        Val::C(p) => p.get(k).cloned().unwrap_or(Val::Undef),
        _ => Val::Undef,
    }
}

// One translation's results for one workgroup
struct Outcome {
    counts: Option<(u32, u32)>,
    // (interface label, element) -> words, elements up to the mesh counts
    outputs: BTreeMap<(String, usize), Vec<u32>>,
    writes: BTreeMap<u64, u32>,
    // image stores: (binding, array index, coordinate) -> texel
    texels: BTreeMap<(u32, u64, Vec<i64>), [u32; 4]>,
    steps: u64,
}

fn load(dir: &Path, name: &str) -> Result<(Vec<u32>, serde_json::Value), String> {
    let spv = std::fs::read(dir.join(format!("{name}.spv")))
        .map_err(|e| format!("{}/{name}.spv: {e}", dir.display()))?;
    let index: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.join("index.json")).map_err(|e| format!("{}/index.json: {e}", dir.display()))?,
    )
    .map_err(|e| e.to_string())?;
    let meta = index
        .get(name)
        .cloned()
        .ok_or(format!("{name} not in {}/index.json", dir.display()))?;
    Ok((
        spv.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        meta,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_one(
    module: &Module,
    io: &[Interface],
    size: [u32; 3],
    wave: u32,
    g: u32,
    groups: u32,
    push: &[u32],
    pages: &Arc<BTreeMap<u64, Vec<u8>>>,
    images: &crate::synth::SynthImages,
    trace: &[u32],
    lane_inputs: Option<&std::collections::HashMap<(u32, u32), Vec<u32>>>,
) -> Result<Outcome, String> {
    let mem = Arc::new(SharedMemory::default());
    let mut cfg = Config::new(size[0] * size[1] * size[2], wave);
    cfg.group = size;
    cfg.workgroup_id = [g, 0, 0];
    cfg.num_workgroups = [groups, 1, 1];
    cfg.unmapped_zero = true;
    cfg.zero_variables = true;
    cfg.push[..push.len()].copy_from_slice(push);
    cfg.shared_memory = Some(mem.clone());
    cfg.max_steps = 2_000_000;
    cfg.trace = trace.to_vec();
    let p = pages.clone();
    cfg.pager = Some(Box::new(move |a: u64| {
        p.get(&(a & !(PAGE - 1))).map(|b| {
            let o = (a & (PAGE - 1)) as usize;
            u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
        })
    }));
    let stores: crate::synth::ImageStores = Default::default();
    let mut own = images.clone();
    own.stores = Some(stores.clone());
    cfg.images = Some(Box::new(own));
    if let Some(li) = lane_inputs {
        for (&(lane, var), w) in li {
            let v = if w.len() == 1 {
                Val::S(w[0] as u64)
            } else {
                Val::C(w.iter().map(|&x| Val::S(x as u64)).collect())
            };
            cfg.lane_inputs.insert((lane, var), v);
        }
    }
    let mut run = Run::new(module, cfg);
    run.run()?;
    for (id, v) in run.traced.borrow().iter() {
        println!("    trace %{id} = {v}");
    }
    let counts = run.mesh_counts;
    let (nv, np) = counts.unwrap_or((0, 0));
    let mut outputs = BTreeMap::new();
    for i in io.iter().filter(|i| i.output) {
        let all = run.shared_var(i.var);
        let prim = i.per_primitive || i.builtin == Some(BI_PRIMITIVE_TRIANGLE_INDICES);
        let label = match (i.builtin, i.location) {
            (Some(b), _) => format!("builtin {b}{}", if prim { " (per primitive)" } else { "" }),
            (None, Some(l)) => format!("location {l}{}", if prim { " (per primitive)" } else { "" }),
            // the built-in block (Position.. per vertex, CullPrimitiveEXT per primitive): one of each
            _ => format!("builtin block{}", if prim { " (per primitive)" } else { "" }),
        };
        for k in 0..(if prim { np } else { nv }) as usize {
            outputs.insert((label.clone(), k), words(&elem(&all, k)));
        }
    }
    if lane_inputs.is_some() {
        // per lane: demoted (helper) or not, and every output of a lane that is not
        for lane in 0..64usize {
            let helper = run.lane_helper(lane);
            outputs.insert(("demoted".into(), lane), vec![helper as u32]);
            if helper {
                continue;
            }
            for i in io.iter().filter(|i| i.output) {
                let label = match (i.builtin, i.location) {
                    (Some(b), _) => format!("builtin {b}"),
                    (None, Some(l)) => format!("location {l}"),
                    _ => "block".into(),
                };
                outputs.insert((label, lane), words(&run.lane_var(lane, i.var)));
            }
        }
    }
    let writes = run
        .writes
        .borrow()
        .iter()
        .map(|&a| (a, mem.get(a).unwrap_or(0xdead_beef)))
        .collect();
    let texels = stores.lock().unwrap().clone();
    Ok(Outcome {
        counts,
        outputs,
        writes,
        texels,
        steps: run.steps,
    })
}

pub fn lanediff(args: &[String]) -> Result<(), String> {
    let (a_dir, b_dir) = (
        Path::new(args.get(1).ok_or("no dir A")?),
        Path::new(args.get(2).ok_or("no dir B")?),
    );
    let name = args.get(3).ok_or("no shader name")?;
    let opt = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let seeds: u64 = opt("--seeds").and_then(|v| v.parse().ok()).unwrap_or(4);
    let first_seed: u64 = opt("--seed").and_then(|v| v.parse().ok()).unwrap_or(1);
    let groups: u32 = opt("--groups").and_then(|v| v.parse().ok()).unwrap_or(2);
    let trace: Vec<u32> = opt("--trace")
        .map(|t| t.split(',').filter_map(|x| x.trim_start_matches('%').parse().ok()).collect())
        .unwrap_or_default();
    let (a_words, meta) = load(a_dir, name)?;
    let (b_words, _) = load(b_dir, name)?;
    if let Some(why) = unsupported(&meta) {
        println!("{name}: skipped: {why} (not synthesized yet)");
        return Ok(());
    }
    let a = Module::parse(&a_words)?;
    let b = Module::parse(&b_words)?;
    let (a_io, b_io) = (a.interface(), b.interface());
    if std::env::var("RDC_LANEDIFF_IO").is_ok() {
        for i in &a_io {
            println!("A interface {i:?}");
        }
    }
    let size = crate::run::local_size(&a_words).unwrap_or([64, 1, 1]);
    let wave = meta["subgroup_size"].as_u64().unwrap_or(64) as u32;
    let pixel = meta["stage"].as_str() == Some("ps");
    let (size, groups) = if pixel { ([64, 1, 1], groups) } else { (size, groups) };
    let mut same = 0;
    for seed in first_seed..first_seed + seeds {
        let (env, sgprs) = environment(&meta, 32, seed)?;
        let mut push = vec![0u32; 40];
        push[..32].copy_from_slice(&sgprs[..32]);
        let pages = Arc::new(env.pages.clone());
        let mut differ = 0usize;
        for g in 0..groups {
            // the same inputs by interface position: the two modules number their variables differently
            let (la, lb) = if pixel {
                let ia = pixel_inputs(&a_io, seed, g);
                let key = |i: &Interface| (i.builtin, i.location);
                let map: std::collections::HashMap<u32, u32> = a_io
                    .iter()
                    .filter(|i| !i.output)
                    .filter_map(|x| {
                        b_io.iter()
                            .find(|y| !y.output && key(y) == key(x))
                            .map(|y| (x.var, y.var))
                    })
                    .collect();
                let ib = ia
                    .iter()
                    .filter_map(|(&(l, v), w)| map.get(&v).map(|&v2| ((l, v2), w.clone())))
                    .collect();
                (Some(ia), Some(ib))
            } else {
                (None, None)
            };
            let ra = run_one(&a, &a_io, size, wave, g, groups, &push, &pages, &env.images, &trace, la.as_ref());
            let rb = run_one(&b, &b_io, size, wave, g, groups, &push, &pages, &env.images, &trace, lb.as_ref());
            let (ra, rb) = match (ra, rb) {
                (Ok(x), Ok(y)) => (x, y),
                (ra, rb) => {
                    println!(
                        "seed {seed} group {g}: A {}, B {}",
                        ra.err().unwrap_or("ok".into()),
                        rb.err().unwrap_or("ok".into())
                    );
                    differ += 1;
                    continue;
                }
            };
            let mut lines = Vec::new();
            if ra.counts != rb.counts {
                lines.push(format!("mesh counts A {:?} B {:?}", ra.counts, rb.counts));
            }
            let keys: std::collections::BTreeSet<_> =
                ra.outputs.keys().chain(rb.outputs.keys()).cloned().collect();
            let mut out_diff: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            for k in &keys {
                let (x, y) = (ra.outputs.get(k), rb.outputs.get(k));
                if x != y {
                    let v = out_diff.entry(k.0.clone()).or_default();
                    if v.is_empty() {
                        lines.push(format!(
                            "{} [{}]: A {:08x?} B {:08x?}",
                            k.0,
                            k.1,
                            x.cloned().unwrap_or_default(),
                            y.cloned().unwrap_or_default()
                        ));
                    }
                    v.push(k.1);
                }
            }
            for (l, ks) in &out_diff {
                lines.push(format!("{l}: {} elements differ", ks.len()));
                if pixel {
                    for &lane in ks.iter().take(4) {
                        let q = lane / 4 * 4;
                        let flags = |r: &Outcome| -> String {
                            (q..q + 4)
                                .map(|k| match r.outputs.get(&("demoted".to_string(), k)) {
                                    Some(v) if v[0] != 0 => 'd',
                                    _ => 'L',
                                })
                                .collect()
                        };
                        lines.push(format!(
                            "  lane {lane}: quad lanes {q}..{} (d demoted/terminated, L live) A {} B {}",
                            q + 3,
                            flags(&ra),
                            flags(&rb)
                        ));
                    }
                }
            }
            let addrs: std::collections::BTreeSet<u64> =
                ra.writes.keys().chain(rb.writes.keys()).copied().collect();
            let mut mem_diff = 0;
            for a in &addrs {
                let (x, y) = (ra.writes.get(a), rb.writes.get(a));
                if x != y {
                    if mem_diff == 0 {
                        lines.push(format!(
                            "memory {a:#x} ({}): A {x:08x?} B {y:08x?}",
                            env.region(*a)
                        ));
                    }
                    mem_diff += 1;
                }
            }
            if mem_diff > 0 {
                lines.push(format!("memory: {mem_diff} of {} written words differ", addrs.len()));
            }
            let keys: std::collections::BTreeSet<_> = ra.texels.keys().chain(rb.texels.keys()).cloned().collect();
            let mut tex_diff = 0;
            for k in &keys {
                let (x, y) = (ra.texels.get(k), rb.texels.get(k));
                if x != y {
                    if tex_diff == 0 {
                        lines.push(format!("image {:?}: A {x:08x?} B {y:08x?}", k));
                    }
                    tex_diff += 1;
                }
            }
            if tex_diff > 0 {
                lines.push(format!("images: {tex_diff} of {} stored texels differ", keys.len()));
            }
            if lines.is_empty() {
                println!(
                    "seed {seed} group {g}: same (counts {:?}, {} outputs, {} writes, {} texels; steps A {} B {})",
                    ra.counts,
                    ra.outputs.len(),
                    ra.writes.len(),
                    ra.texels.len(),
                    ra.steps,
                    rb.steps
                );
            } else {
                differ += 1;
                println!("seed {seed} group {g}: DIFFERENT");
                for l in lines {
                    println!("    {l}");
                }
            }
        }
        if differ == 0 {
            same += 1;
        }
    }
    println!("{name}: {same} of {seeds} seeds the same");
    Ok(())
}
