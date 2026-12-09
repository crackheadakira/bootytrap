// A recorded draw in the interpreter: the vertex shader for its vertices (or the mesh shader per workgroup for its
// vertices and triangles), the triangles rasterized over the render area (pixel centers, top-left rule ignored,
// perspective-correct varyings unless Flat/NoPerspective, triangles with a vertex behind the eye dropped, a depth test
// within the draw only: RDC_DEPTH_LESS=1 for forward Z, reverse Z by default), the pixel shader in 8x8 tiles of 2x2
// quads (lane = quad * 4 + y * 2 + x, so derivatives see their neighbours) over the tiles with covered pixels, outputs
// written to the color attachments. No blending or stencil test. RDC_PS=0 stops after the geometry report,
// RDC_DUMP_VERTS=N prints the first N vertices.

use victory_shader::hash::HashMap;
use std::sync::Arc;

use rdna2spirv::interp::{Interface, Module, Run, SharedMemory, Val};

use crate::images::Images;
use crate::model::{Draw, Frame, MeshTasks};
use crate::run::{
    Options, bind_set0, group_config, local_size, module_words, parallel, push_words,
};
use crate::store::Store;

const BI_POSITION: u32 = 0;
const BI_FRAG_COORD: u32 = 15;
const BI_FRONT_FACING: u32 = 17;
const BI_HELPER: u32 = 23;
const BI_VERTEX_INDEX: u32 = 42;
const BI_INSTANCE_INDEX: u32 = 43;
const BI_PRIMITIVE_TRIANGLE_INDICES: u32 = 5296;
const BI_BARY: u32 = 5286;
const BI_BARY_LINEAR: u32 = 5287;

fn env_num(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn elem(v: &Val, k: usize) -> Val {
    match v {
        Val::C(p) => p.get(k).cloned().unwrap_or(Val::Undef),
        _ => Val::Undef,
    }
}

fn bits(v: &Val) -> Vec<u32> {
    match v {
        Val::S(x) => vec![*x as u32],
        Val::C(p) => p.iter().flat_map(bits).collect(),
        _ => vec![0],
    }
}

fn val(words: &[u32]) -> Val {
    if words.len() == 1 {
        Val::S(words[0] as u64)
    } else {
        Val::C(words.iter().map(|&w| Val::S(w as u64)).collect())
    }
}

struct Vertex {
    clip: [f32; 4],
    out: HashMap<u32, Vec<u32>>, // location -> words
}

struct Geometry {
    verts: Vec<Vertex>,
    tris: Vec<[usize; 3]>,
    // per-primitive outputs: location -> words, one map per triangle (mesh shaders only)
    prim_out: Vec<HashMap<u32, Vec<u32>>>,
}

struct Pixel {
    frag: [f32; 4],
    // barycentrics: perspective-correct (BaryCoordKHR) and linear in screen space (BaryCoordNoPerspKHR)
    bary: [f32; 3],
    bary_linear: [f32; 3],
    inputs: HashMap<u32, Vec<u32>>,
}

pub fn run_draw(
    frame: &'static Frame,
    store: &Arc<Store>,
    images: &Arc<Images>,
    gpu: &Arc<SharedMemory>,
    d: &Draw,
    o: &Options,
) -> Result<(), String> {
    store.time.set(d.at);
    let words = push_words(store, &d.push);
    let set0 = d.sets.first().copied().unwrap_or(0);
    let buffers = bind_set0(frame, store, images, set0);
    let stages = frame.gfx_modules(d.pipeline);
    // VK_SHADER_STAGE_MESH_BIT_EXT
    let mesh_id = stages
        .iter()
        .find(|s| s.0 == 0x80)
        .map(|s| s.1)
        .unwrap_or(0);
    let vs_id = stages.iter().find(|s| s.0 == 1).map(|s| s.1).unwrap_or(0);
    if vs_id == 0 && mesh_id == 0 {
        return Err("no vertex or mesh shader".into());
    }
    let fs_id = stages.iter().find(|s| s.0 == 16).map(|s| s.1).unwrap_or(0);
    println!(
        "== chunk {}: {}, pipeline {} (vs module {vs_id}, mesh module {mesh_id}, fs module {fs_id}), target views {:?}, depth view {}, viewport {:?}, area {:?}{}",
        d.at,
        match d.mesh {
            Some(m) => format!("mesh tasks {m:?}"),
            None => format!("draw {} vertices", d.vertex_count),
        },
        d.pipeline,
        d.color_views,
        d.depth_view,
        d.viewport,
        d.area,
        if frame.gfx_blend_on(d.pipeline) {
            " - BLEND ON, not modelled"
        } else {
            ""
        }
    );

    let geo = if let Some(mesh) = d.mesh {
        mesh_stage(
            frame, store, images, gpu, o, mesh, mesh_id, &words, &buffers,
        )?
    } else {
        vertex_stage(frame, store, images, gpu, d, o, vs_id, &words, &buffers)?
    };
    geometry_report(&geo, d);
    if let Ok(dir) = std::env::var("RDC_GEO_PPM") {
        geometry_picture(&geo, d, &dir);
    }
    if env_num("RDC_PS", 1) == 0 {
        return Ok(());
    }

    // rasterize
    if fs_id == 0 {
        println!("  no fragment shader");
        return Ok(());
    }
    let verts = &geo.verts;
    let fs_words = module_words(store, frame, fs_id)?;
    let fs = Module::parse(&fs_words)?;
    let fs_io: Vec<Interface> = fs.interface();
    let [vx, vy, vw, vh] = d.viewport;
    let mut pixels: HashMap<(i64, i64), Pixel> = HashMap::default();
    let less = env_num("RDC_DEPTH_LESS", 0) != 0;
    for (ti, tri) in geo.tris.iter().enumerate() {
        let t: Vec<&Vertex> = tri.iter().map(|&k| &verts[k]).collect();
        if t.iter()
            .any(|v| !(v.clip[3] > 0.0) || v.clip.iter().any(|c| !c.is_finite()))
        {
            continue;
        }
        let win: Vec<[f32; 4]> = t
            .iter()
            .map(|v| {
                let w = v.clip[3];
                let (x, y, z) = (v.clip[0] / w, v.clip[1] / w, v.clip[2] / w);
                [
                    vx + (x * 0.5 + 0.5) * vw,
                    vy + (y * 0.5 + 0.5) * vh,
                    z,
                    1.0 / w,
                ]
            })
            .collect();
        let edge = |a: &[f32; 4], b: &[f32; 4], x: f32, y: f32| {
            (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
        };
        let area = edge(&win[0], &win[1], win[2][0], win[2][1]);
        if area == 0.0 || !area.is_finite() {
            continue;
        }
        let lo_x = win
            .iter()
            .map(|w| w[0])
            .fold(f32::INFINITY, f32::min)
            .floor()
            .max(d.area[0] as f32) as i64;
        let hi_x = win
            .iter()
            .map(|w| w[0])
            .fold(f32::NEG_INFINITY, f32::max)
            .ceil()
            .min((d.area[0] + d.area[2]) as f32) as i64;
        let lo_y = win
            .iter()
            .map(|w| w[1])
            .fold(f32::INFINITY, f32::min)
            .floor()
            .max(d.area[1] as f32) as i64;
        let hi_y = win
            .iter()
            .map(|w| w[1])
            .fold(f32::NEG_INFINITY, f32::max)
            .ceil()
            .min((d.area[1] + d.area[3]) as f32) as i64;
        for py in lo_y..hi_y {
            for px in lo_x..hi_x {
                let (x, y) = (px as f32 + 0.5, py as f32 + 0.5);
                let b = [
                    edge(&win[1], &win[2], x, y) / area,
                    edge(&win[2], &win[0], x, y) / area,
                    edge(&win[0], &win[1], x, y) / area,
                ];
                if b.iter().any(|&k| k < 0.0) {
                    continue;
                }
                let inv_w: f32 = (0..3).map(|k| b[k] * win[k][3]).sum();
                let z: f32 = (0..3).map(|k| b[k] * win[k][2]).sum();
                if let Some(p) = pixels.get(&(px, py))
                    && (if less { z >= p.frag[2] } else { z <= p.frag[2] })
                {
                    continue;
                }
                let mut inputs = HashMap::default();
                for i in fs_io.iter().filter(|i| !i.output && i.location.is_some()) {
                    let loc = i.location.unwrap();
                    if let Some(w) = geo.prim_out.get(ti).and_then(|p| p.get(&loc)) {
                        inputs.insert(loc, w.clone());
                        continue;
                    }
                    let src: Vec<&Vec<u32>> = t
                        .iter()
                        .map(|v| v.out.get(&loc))
                        .collect::<Option<_>>()
                        .unwrap_or_default();
                    if src.len() != 3 {
                        inputs.insert(loc, vec![0; i.components as usize]);
                        continue;
                    }
                    let words: Vec<u32> = (0..i.components as usize)
                        .map(|c| {
                            if i.flat {
                                return src[0].get(c).copied().unwrap_or(0);
                            }
                            let f = |k: usize| f32::from_bits(src[k].get(c).copied().unwrap_or(0));
                            let v = if i.no_perspective {
                                (0..3).map(|k| b[k] * f(k)).sum::<f32>()
                            } else {
                                (0..3).map(|k| b[k] * win[k][3] * f(k)).sum::<f32>() / inv_w
                            };
                            v.to_bits()
                        })
                        .collect();
                    inputs.insert(loc, words);
                }
                let persp = [0, 1, 2].map(|k| b[k] * win[k][3] / inv_w);
                pixels.insert(
                    (px, py),
                    Pixel {
                        frag: [x, y, z, inv_w],
                        bary: persp,
                        bary_linear: b,
                        inputs,
                    },
                );
            }
        }
    }
    println!("  {} pixels covered", pixels.len());

    // pixel shader: 8x8 tiles
    let (ax, ay, aw, ah) = (
        d.area[0] as i64,
        d.area[1] as i64,
        d.area[2] as i64,
        d.area[3] as i64,
    );
    let _ = ah;
    let tiles_x = (aw + 7) / 8;
    let mut covered: Vec<i64> = pixels
        .keys()
        .map(|&(px, py)| (py - ay) / 8 * tiles_x + (px - ax) / 8)
        .collect();
    covered.sort_unstable();
    covered.dedup();
    let tiles = covered.len() as i64;
    let (lo, hi) = o
        .groups
        .map(|(a, b)| (a as i64, (b as i64).min(tiles)))
        .unwrap_or((0, tiles));
    let outputs: Vec<&Interface> = fs_io
        .iter()
        .filter(|i| i.output && i.location.is_some())
        .collect();
    let t0 = std::time::Instant::now();
    let results = parallel(lo as u32, hi as u32, |k| {
        let k = k as i64;
        let tile = covered[k as usize];
        let (tx0, ty0) = (ax + (tile % tiles_x) * 8, ay + (tile / tiles_x) * 8);
        let mut cfg = group_config(64, [64, 1, 1], o, &words, &buffers, gpu, store, images);
        cfg.subgroup = frame.module_wave.get(&fs_id).copied().unwrap_or(o.wave);
        let mut lane_px = Vec::new();
        for lane in 0..64u32 {
            let q = lane / 4;
            let (qx, qy) = (q % 4, q / 4);
            let (px, py) = (
                tx0 + (qx * 2 + (lane & 1)) as i64,
                ty0 + (qy * 2 + ((lane >> 1) & 1)) as i64,
            );
            lane_px.push((px, py));
            let p = pixels.get(&(px, py));
            for i in fs_io.iter().filter(|i| !i.output) {
                let v = match (i.builtin, i.location) {
                    (Some(BI_FRAG_COORD), _) => {
                        let f = p.map(|p| p.frag).unwrap_or([
                            px as f32 + 0.5,
                            py as f32 + 0.5,
                            0.0,
                            1.0,
                        ]);
                        val(&f.map(f32::to_bits))
                    }
                    (Some(BI_FRONT_FACING), _) => Val::S(1),
                    (Some(BI_BARY), _) => val(&p
                        .map(|p| p.bary)
                        .unwrap_or([1.0, 0.0, 0.0])
                        .map(f32::to_bits)),
                    (Some(BI_BARY_LINEAR), _) => val(&p
                        .map(|p| p.bary_linear)
                        .unwrap_or([1.0, 0.0, 0.0])
                        .map(f32::to_bits)),
                    (Some(BI_HELPER), _) => Val::S(p.is_none() as u64),
                    (None, Some(loc)) => val(&p
                        .and_then(|p| p.inputs.get(&loc).cloned())
                        .unwrap_or(vec![0; i.components as usize])),
                    _ => continue,
                };
                cfg.lane_inputs.insert((lane, i.var), v);
            }
        }
        if k == lo {
            cfg.trace = o.trace.clone();
        }
        let mut run = Run::new(&fs, cfg);
        let err = run.run().err().map(|e| (tile, e));
        let mut helpers = 0u64;
        let mut writes = Vec::new();
        for (lane, &(px, py)) in lane_px.iter().enumerate() {
            if run.lane_helper(lane) || !pixels.contains_key(&(px, py)) {
                helpers += 1;
                continue;
            }
            for out in &outputs {
                let loc = out.location.unwrap() as usize;
                let Some(&view) = d.color_views.get(loc) else {
                    continue;
                };
                let w = bits(&run.lane_var(lane, out.var));
                writes.push((
                    view,
                    px,
                    py,
                    [0, 1, 2, 3].map(|k| w.get(k).copied().unwrap_or(0)),
                ));
            }
        }
        (run.steps, err, helpers, writes, run.traced.borrow().clone())
    });
    let (mut steps, mut errors, mut helpers) = (0u64, Vec::new(), 0u64);
    // per target view: pixels exported, and those with a non-finite channel (the shader's f32 outputs)
    let mut exported: std::collections::BTreeMap<u64, (u64, u64)> = Default::default();
    for (k, (st, err, h, writes, traced)) in results {
        steps += st;
        helpers += h;
        errors.extend(err);
        if k as i64 == lo {
            for (id, v) in traced {
                println!("  trace %{id} = {v}");
            }
        }
        for (view, px, py, t) in writes {
            let e = exported.entry(view).or_default();
            e.0 += 1;
            if t.iter().any(|&w| !f32::from_bits(w).is_finite()) {
                e.1 += 1;
            }
            images.write_attachment(view, px, py, t);
        }
    }
    for (view, (n, bad)) in &exported {
        println!("  exported to view {view}: {n} pixels, {bad} with a non-finite channel (as f32)");
    }
    println!(
        "  covered tiles {lo}..{hi} of {tiles}: {steps} steps in {:.1} s, {helpers} helper or uncovered lanes, {} tile errors",
        t0.elapsed().as_secs_f64(),
        errors.len()
    );
    for (t, e) in errors.iter().take(3) {
        println!("  tile {t}: {e}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn vertex_stage(
    frame: &'static Frame,
    store: &Arc<Store>,
    images: &Arc<Images>,
    gpu: &Arc<SharedMemory>,
    d: &Draw,
    o: &Options,
    vs_id: u64,
    words: &[u32],
    buffers: &HashMap<(u32, u32), u64>,
) -> Result<Geometry, String> {
    // the draws: (vertex count, instance count, first vertex, first instance), from the indirect buffer if any
    // (vertex or index count, instances, first vertex or index, first instance) and an indexed draw's vertex offset
    let mut offsets: Vec<i32> = Vec::new();
    let draws: Vec<[u32; 4]> = match d.indirect {
        // VkDrawIndexedIndirectCommand: index count, instances, first index, vertex offset, first instance
        Some((b, off, count, stride)) if d.indexed.is_some() => (0..count as u64)
            .map(|k| {
                let a = crate::run::args(frame, store, gpu, b, off + k * stride.max(20) as u64, 5);
                offsets.push(a[3] as i32);
                [a[0], a[1], a[2], a[4]]
            })
            .collect(),
        Some((b, off, count, stride)) => (0..count as u64)
            .map(|k| {
                let a = crate::run::args(frame, store, gpu, b, off + k * stride.max(16) as u64, 4);
                [a[0], a[1], a[2], a[3]]
            })
            .collect(),
        None => vec![[
            d.vertex_count,
            d.instance_count,
            d.first_vertex,
            d.first_instance,
        ]],
    };
    let vs_words = module_words(store, frame, vs_id)?;
    let vs = Module::parse(&vs_words)?;
    let vs_io: Vec<Interface> = vs.interface();
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    for (di, &[vc, ic, fv, fi]) in draws.iter().enumerate() {
        println!("  draw {di}: {vc} vertices x {ic} instances from vertex {fv}, instance {fi}");
        // an indexed draw: each position's vertex from the index buffer (fv = the first index)
        let index_of: Vec<u32> = match d.indexed {
            Some((b, off, wide, vo)) => {
                let vo = offsets.get(di).copied().unwrap_or(vo);
                let bytes = if wide { 4 } else { 2 };
                let first = off + fv as u64 * bytes;
                let dw = crate::run::args(
                    frame,
                    store,
                    gpu,
                    b,
                    first & !3,
                    ((vc as u64 * bytes + 7) / 4) as usize,
                );
                (0..vc as u64)
                    .map(|k| {
                        let byte = (first & 3) + k * bytes;
                        let w = dw.get((byte / 4) as usize).copied().unwrap_or(0);
                        let i = if wide {
                            w
                        } else {
                            (w >> ((byte & 2) * 8)) & 0xffff
                        };
                        (i as i64 + vo as i64) as u32
                    })
                    .collect()
            }
            None => (0..vc).map(|v| fv + v).collect(),
        };
        // one lane per (instance, vertex), 64 lanes a run
        let pairs: Vec<(u32, u32)> = (0..ic).flat_map(|i| (0..vc).map(move |v| (i, v))).collect();
        let runs = pairs.len().div_ceil(64) as u32;
        let results = parallel(0, runs, |r| {
            let chunk = &pairs[r as usize * 64..((r as usize + 1) * 64).min(pairs.len())];
            let n = chunk.len() as u32;
            let mut cfg = group_config(n, [n, 1, 1], o, words, buffers, gpu, store, images);
            cfg.subgroup = frame.module_wave.get(&vs_id).copied().unwrap_or(o.wave);
            if r == 0 {
                cfg.trace = o.trace.clone();
            }
            for (lane, &(inst, vert)) in chunk.iter().enumerate() {
                let lane = lane as u32;
                for i in vs_io.iter().filter(|i| !i.output) {
                    let v = match i.builtin {
                        Some(BI_VERTEX_INDEX) => index_of[vert as usize],
                        Some(BI_INSTANCE_INDEX) => fi + inst,
                        // InstanceIndex relative (4425 BaseInstance), BaseVertex, DrawIndex
                        Some(4425) => fi,
                        Some(4424) => d.indexed.map_or(fv, |x| x.3 as u32),
                        Some(4426) => di as u32,
                        _ => continue,
                    };
                    cfg.lane_inputs.insert((lane, i.var), Val::S(v as u64));
                }
            }
            let mut run = Run::new(&vs, cfg);
            let res = run.run();
            for (id, v) in run.traced.borrow().iter() {
                println!("  vs trace %{id} = {v}");
            }
            let out: Vec<Vertex> = (0..n as usize)
                .map(|lane| {
                    let mut v = Vertex {
                        clip: [0.0; 4],
                        out: HashMap::default(),
                    };
                    for i in vs_io.iter().filter(|i| i.output) {
                        let w = bits(&run.lane_var(lane, i.var));
                        if i.builtin == Some(BI_POSITION) {
                            for k in 0..4 {
                                v.clip[k] = f32::from_bits(w.get(k).copied().unwrap_or(0));
                            }
                        } else if let Some(loc) = i.location {
                            v.out.insert(loc, w);
                        }
                    }
                    v
                })
                .collect();
            (res.err(), out)
        });
        let base = verts.len();
        for (_, (err, out)) in results {
            if let Some(e) = err {
                return Err(format!("vertex shader: {e}"));
            }
            verts.extend(out);
        }
        // per instance: a strip for 4 vertices (a quad), else a triangle list
        for i in 0..ic as usize {
            let b = base + i * vc as usize;
            if vc == 4 && d.indexed.is_none() {
                tris.push([b, b + 1, b + 2]);
                tris.push([b + 2, b + 1, b + 3]);
            } else {
                for t in 0..vc as usize / 3 {
                    tris.push([b + 3 * t, b + 3 * t + 1, b + 3 * t + 2]);
                }
            }
        }
    }
    Ok(Geometry {
        verts,
        tris,
        prim_out: Vec::new(),
    })
}

// the mesh shader once per workgroup: its vertices and triangles appended, culled primitives left out
#[allow(clippy::too_many_arguments)]
fn mesh_stage(
    frame: &'static Frame,
    store: &Arc<Store>,
    images: &Arc<Images>,
    gpu: &Arc<SharedMemory>,
    o: &Options,
    mesh: MeshTasks,
    mesh_id: u64,
    words: &[u32],
    buffers: &HashMap<(u32, u32), u64>,
) -> Result<Geometry, String> {
    let ms_words = module_words(store, frame, mesh_id)?;
    let ms = Module::parse(&ms_words)?;
    let size = local_size(&ms_words).ok_or("no LocalSize")?;
    let threads = size[0] * size[1] * size[2];
    let io: Vec<Interface> = ms.interface();
    let launches: Vec<[u32; 3]> = match mesh {
        MeshTasks::Groups(g) => vec![g],
        MeshTasks::Indirect(b, off, count, stride) => (0..count as u64)
            .map(|k| {
                let g = crate::run::args(frame, store, gpu, b, off + k * stride.max(12) as u64, 3);
                [g[0], g[1], g[2]]
            })
            .collect(),
    };
    let mut geo = Geometry {
        verts: Vec::new(),
        tris: Vec::new(),
        prim_out: Vec::new(),
    };
    let (mut culled, mut steps, mut errors) = (0usize, 0u64, Vec::new());
    let mut reads: std::collections::BTreeMap<u64, u8> = Default::default();
    let t0 = std::time::Instant::now();
    for (li, groups) in launches.iter().enumerate() {
        let total = groups[0] * groups[1] * groups[2];
        println!("  launch {li}: {groups:?} workgroups of {size:?}");
        let (lo, hi) = o
            .groups
            .map(|(a, b)| (a, b.min(total)))
            .unwrap_or((0, total));
        let results = parallel(lo, hi, |g| {
            let mut cfg = group_config(threads, size, o, words, buffers, gpu, store, images);
            cfg.subgroup = frame.module_wave.get(&mesh_id).copied().unwrap_or(o.wave);
            cfg.workgroup_id = [
                g % groups[0],
                g / groups[0] % groups[1],
                g / (groups[0] * groups[1]),
            ];
            cfg.num_workgroups = *groups;
            cfg.log_reads = true;
            if g == lo && li == 0 {
                cfg.trace = o.trace.clone();
            }
            let mut run = Run::new(&ms, cfg);
            let res = run.run();
            let reads: Vec<(u64, u8)> = run.reads.borrow().iter().map(|(&a, &f)| (a, f)).collect();
            let traced = run.traced.borrow().clone();
            let out = res.map(|_| mesh_outputs(&run, &io));
            (run.steps, reads, traced, out)
        });
        for (g, (st, rd, traced, out)) in results {
            steps += st;
            reads.extend(rd);
            if g == lo && li == 0 {
                for (id, v) in traced {
                    println!("  trace %{id} = {v}");
                }
            }
            let (verts, tris, mut prim_out, cull) = match out {
                Ok(x) => x,
                Err(e) => {
                    errors.push((g, e));
                    continue;
                }
            };
            let (base, nv) = (geo.verts.len(), verts.len());
            for k in 0..tris.len() {
                if cull[k] || tris[k].iter().any(|&v| v >= nv) {
                    culled += 1;
                    continue;
                }
                geo.tris.push(tris[k].map(|v| base + v));
                geo.prim_out.push(std::mem::take(&mut prim_out[k]));
            }
            geo.verts.extend(verts);
        }
    }
    println!(
        "  mesh shader: {} vertices, {} triangles kept, {culled} culled or out of range, {steps} steps in {:.1} s, {} workgroup errors",
        geo.verts.len(),
        geo.tris.len(),
        t0.elapsed().as_secs_f64(),
        errors.len()
    );
    for (g, e) in errors.iter().take(3) {
        println!("  workgroup {g}: {e}");
    }
    read_ranges(&reads);
    Ok(geo)
}

// where the geometry lands: clip-space ranges, vertices behind the eye or non-finite, triangle sizes in pixels
fn geometry_report(geo: &Geometry, d: &Draw) {
    let [vx, vy, vw, vh] = d.viewport;
    let (mut bad, mut behind) = (0, 0);
    let (mut lo, mut hi) = ([f32::INFINITY; 4], [f32::NEG_INFINITY; 4]);
    let (mut slo, mut shi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    let win = |v: &Vertex| {
        let w = v.clip[3];
        [
            vx + (v.clip[0] / w * 0.5 + 0.5) * vw,
            vy + (v.clip[1] / w * 0.5 + 0.5) * vh,
            v.clip[2] / w,
        ]
    };
    for v in &geo.verts {
        if v.clip.iter().any(|c| !c.is_finite()) {
            bad += 1;
            continue;
        }
        for k in 0..4 {
            lo[k] = lo[k].min(v.clip[k]);
            hi[k] = hi[k].max(v.clip[k]);
        }
        if v.clip[3] <= 0.0 {
            behind += 1;
            continue;
        }
        let s = win(v);
        for k in 0..3 {
            slo[k] = slo[k].min(s[k]);
            shi[k] = shi[k].max(s[k]);
        }
    }
    println!(
        "  {} vertices: {bad} non-finite, {behind} with w <= 0; clip min {lo:?} max {hi:?}; window min {slo:?} max {shi:?}",
        geo.verts.len()
    );
    let mut sizes: Vec<(f32, usize)> = Vec::new();
    for (ti, t) in geo.tris.iter().enumerate() {
        let v: Vec<&Vertex> = t.iter().map(|&k| &geo.verts[k]).collect();
        if v.iter()
            .any(|v| !(v.clip[3] > 0.0) || v.clip.iter().any(|c| !c.is_finite()))
        {
            continue;
        }
        let s: Vec<[f32; 3]> = v.iter().map(|v| win(v)).collect();
        let edge = (0..3)
            .map(|k| {
                let (a, b) = (s[k], s[(k + 1) % 3]);
                ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
            })
            .fold(0.0, f32::max);
        sizes.push((edge, ti));
    }
    sizes.sort_by(|a, b| b.0.total_cmp(&a.0));
    let n = sizes.len();
    if n > 0 {
        let q = |f: f64| sizes[((n - 1) as f64 * (1.0 - f)) as usize].0;
        println!(
            "  {n} drawable triangles, longest edge in pixels: median {:.1}, p90 {:.1}, p99 {:.1}, max {:.1}; over 200 px: {}",
            q(0.5),
            q(0.9),
            q(0.99),
            sizes[0].0,
            sizes.iter().filter(|s| s.0 > 200.0).count()
        );
        for &(e, ti) in sizes.iter().take(env_num("RDC_DUMP_TRIS", 0) as usize) {
            let t = geo.tris[ti];
            println!("  triangle {ti} ({e:.0} px): vertices {t:?}");
            for &k in &t {
                println!(
                    "    {k}: clip {:?} window {:?}",
                    geo.verts[k].clip,
                    win(&geo.verts[k])
                );
            }
        }
    }
    for (k, v) in geo
        .verts
        .iter()
        .enumerate()
        .take(env_num("RDC_DUMP_VERTS", 0) as usize)
    {
        println!("  vertex {k}: clip {:?} outputs {:?}", v.clip, {
            let mut o: Vec<_> = v
                .out
                .iter()
                .map(|(l, w)| (*l, w.iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>()))
                .collect();
            o.sort_by_key(|x| x.0);
            o
        });
    }
}

// memory a stage read, as contiguous ranges (gaps under 64 bytes joined) by where it came from
pub fn read_ranges(reads: &std::collections::BTreeMap<u64, u8>) {
    let names = ["replayed writes", "capture", "UNMAPPED (zero)"];
    let mut ranges: Vec<(u64, u64, u8, usize)> = Vec::new();
    for (&a, &f) in reads {
        match ranges.last_mut() {
            Some(r) if r.2 == f && a <= r.1 + 64 => {
                r.1 = a + 4;
                r.3 += 1;
            }
            _ => ranges.push((a, a + 4, f, 1)),
        }
    }
    println!("  read {} dwords in {} ranges:", reads.len(), ranges.len());
    for (lo, hi, f, n) in ranges.iter().take(env_num("RDC_READ_RANGES", 40) as usize) {
        println!(
            "    {lo:#x}..{hi:#x} ({n} dwords) from {}",
            names[*f as usize]
        );
    }
}

thread_local!(static PICTURE: std::cell::RefCell<(usize, Vec<f32>, Vec<[u8; 3]>)> = Default::default());

// RDC_GEO_PPM=<dir>: the draws so far as one picture (nearest depth wins, a hue per draw, darker further away),
// written after each draw to <dir>/geo_<chunk>.ppm
fn geometry_picture(geo: &Geometry, d: &Draw, dir: &str) {
    let [vx, vy, vw, vh] = d.viewport;
    let (w, h) = (d.area[2] as usize, d.area[3] as usize);
    // RDC_GEO_ZOOM: scale around the screen center (0.25 shows four screens each way)
    let zoom: f32 = std::env::var("RDC_GEO_ZOOM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);
    PICTURE.with(|p| {
        let mut p = p.borrow_mut();
        let (n, depth, color) = &mut *p;
        if depth.len() != w * h {
            *depth = vec![f32::NEG_INFINITY; w * h];
            *color = vec![[0, 0, 0]; w * h];
        }
        *n += 1;
        let hue = (*n as f32 * 0.618034).fract() * 6.0;
        let base = [
            (hue - 3.0).abs() - 1.0,
            2.0 - (hue - 2.0).abs(),
            2.0 - (hue - 4.0).abs(),
        ]
        .map(|c| c.clamp(0.0, 1.0));
        for t in &geo.tris {
            let v: Vec<&Vertex> = t.iter().map(|&k| &geo.verts[k]).collect();
            if v.iter()
                .any(|v| !(v.clip[3] > 0.0) || v.clip.iter().any(|c| !c.is_finite()))
            {
                continue;
            }
            let s: Vec<[f32; 3]> = v
                .iter()
                .map(|v| {
                    let q = v.clip[3];
                    [
                        vx + (v.clip[0] / q * zoom * 0.5 + 0.5) * vw,
                        vy + (v.clip[1] / q * zoom * 0.5 + 0.5) * vh,
                        v.clip[2] / q,
                    ]
                })
                .collect();
            let edge = |a: &[f32; 3], b: &[f32; 3], x: f32, y: f32| {
                (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
            };
            let area = edge(&s[0], &s[1], s[2][0], s[2][1]);
            if area == 0.0 || !area.is_finite() {
                continue;
            }
            let x0 = s
                .iter()
                .map(|p| p[0])
                .fold(f32::INFINITY, f32::min)
                .floor()
                .max(0.0) as usize;
            let x1 = s
                .iter()
                .map(|p| p[0])
                .fold(f32::NEG_INFINITY, f32::max)
                .ceil()
                .min(w as f32) as usize;
            let y0 = s
                .iter()
                .map(|p| p[1])
                .fold(f32::INFINITY, f32::min)
                .floor()
                .max(0.0) as usize;
            let y1 = s
                .iter()
                .map(|p| p[1])
                .fold(f32::NEG_INFINITY, f32::max)
                .ceil()
                .min(h as f32) as usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                    let b = [
                        edge(&s[1], &s[2], fx, fy) / area,
                        edge(&s[2], &s[0], fx, fy) / area,
                        edge(&s[0], &s[1], fx, fy) / area,
                    ];
                    if b.iter().any(|&k| k < 0.0) {
                        continue;
                    }
                    let z: f32 = (0..3).map(|k| b[k] * s[k][2]).sum();
                    let i = y * w + x;
                    if z <= depth[i] {
                        continue;
                    }
                    depth[i] = z;
                    let shade = (z * 3.0).clamp(0.15, 1.0);
                    color[i] = base.map(|c| (c * shade * 255.0) as u8);
                }
            }
        }
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        for c in color.iter() {
            out.extend_from_slice(c);
        }
        let path = format!("{dir}/geo_{}.ppm", d.at);
        if let Err(e) = std::fs::write(&path, out) {
            println!("  picture {path}: {e}");
        }
    });
}

type MeshOut = (
    Vec<Vertex>,
    Vec<[usize; 3]>,
    Vec<HashMap<u32, Vec<u32>>>,
    Vec<bool>,
);

// a mesh workgroup's outputs after its run: vertices, triangles (workgroup-local indices), per-primitive outputs, culls
fn mesh_outputs(run: &Run, io: &[Interface]) -> MeshOut {
    let (nv, np) = run.mesh_counts.unwrap_or((0, 0));
    let mut verts: Vec<Vertex> = (0..nv)
        .map(|_| Vertex {
            clip: [0.0; 4],
            out: HashMap::default(),
        })
        .collect();
    let mut tris = vec![[0usize; 3]; np as usize];
    let mut prim_out = vec![HashMap::default(); np as usize];
    let mut cull = vec![false; np as usize];
    for i in io.iter().filter(|i| i.output) {
        let all = run.shared_var(i.var);
        if i.builtin == Some(BI_POSITION) {
            for (k, v) in verts.iter_mut().enumerate() {
                let w = bits(&elem(&all, k));
                v.clip = [0, 1, 2, 3].map(|c| f32::from_bits(w.get(c).copied().unwrap_or(0)));
            }
        } else if i.builtin == Some(BI_PRIMITIVE_TRIANGLE_INDICES) {
            for (k, t) in tris.iter_mut().enumerate() {
                let w = bits(&elem(&all, k));
                *t = [0, 1, 2].map(|c| w.get(c).copied().unwrap_or(0) as usize);
            }
        } else if let Some(loc) = i.location {
            if i.per_primitive {
                for (k, p) in prim_out.iter_mut().enumerate() {
                    p.insert(loc, bits(&elem(&all, k)));
                }
            } else {
                for (k, v) in verts.iter_mut().enumerate() {
                    v.out.insert(loc, bits(&elem(&all, k)));
                }
            }
        } else if i.per_primitive {
            // the per-primitive builtin block: member 0 CullPrimitiveEXT
            for (k, c) in cull.iter_mut().enumerate() {
                *c = bits(&elem(&elem(&all, k), 0)).first().copied().unwrap_or(0) != 0;
            }
        }
    }
    (verts, tris, prim_out, cull)
}
