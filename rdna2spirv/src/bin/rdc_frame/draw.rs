// A recorded draw in the interpreter: the vertex shader for its vertices, the triangles rasterized over the render area
// (pixel centers, top-left rule ignored, perspective-correct varyings unless Flat/NoPerspective), the pixel shader in
// 8x8 tiles of 2x2 quads (lane = quad * 4 + y * 2 + x, so derivatives see their neighbours), outputs written to the
// color attachments. No blending, depth or stencil test: a draw that needs them is reported.

use std::collections::HashMap;
use std::rc::Rc;

use rdna2spirv::interp::{Config, Interface, Module, Run, Val};

use crate::images::{Images, Shared};
use crate::model::{Draw, Frame};
use crate::run::{bind_set0, module_words, push_words, Options};
use crate::store::Store;

const BI_POSITION: u32 = 0;
const BI_FRAG_COORD: u32 = 15;
const BI_FRONT_FACING: u32 = 17;
const BI_HELPER: u32 = 23;
const BI_VERTEX_INDEX: u32 = 42;
const BI_INSTANCE_INDEX: u32 = 43;

fn bits(v: &Val) -> Vec<u32> {
    match v {
        Val::S(x) => vec![*x as u32],
        Val::C(p) => p.iter().flat_map(bits).collect(),
        _ => vec![0],
    }
}

fn val(words: &[u32]) -> Val {
    if words.len() == 1 { Val::S(words[0] as u64) } else { Val::C(words.iter().map(|&w| Val::S(w as u64)).collect()) }
}

struct Vertex {
    clip: [f32; 4],
    out: HashMap<u32, Vec<u32>>, // location -> words
}

struct Pixel {
    frag: [f32; 4],
    inputs: HashMap<u32, Vec<u32>>,
}

#[allow(clippy::too_many_arguments)]
fn config(
    threads: u32,
    wave: u32,
    words: &[u32],
    buffers: &HashMap<(u32, u32), u64>,
    gpu: &mut HashMap<u64, u32>,
    store: &Rc<Store>,
    images: &Rc<Images>,
    max_steps: u64,
) -> Config {
    let mut cfg = Config::new(threads, wave);
    cfg.group = [threads, 1, 1];
    cfg.max_steps = max_steps;
    cfg.unmapped_zero = true;
    cfg.buffers = buffers.clone();
    for (k, &w) in words.iter().take(40).enumerate() {
        cfg.push[k] = w;
    }
    cfg.memory = std::mem::take(gpu);
    let s = store.clone();
    cfg.pager = Some(Box::new(move |a| s.word(a)));
    cfg.images = Some(Box::new(Shared(images.clone())));
    cfg
}

pub fn run_draw(
    frame: &'static Frame,
    store: &Rc<Store>,
    images: &Rc<Images>,
    gpu: &mut HashMap<u64, u32>,
    d: &Draw,
    o: &Options,
) -> Result<(), String> {
    store.time.set(d.at);
    let words = push_words(store, &d.push);
    let set0 = d.sets.first().copied().unwrap_or(0);
    let buffers = bind_set0(frame, store, images, set0);
    let stages = frame.gfx_modules(d.pipeline);
    let vs_id = stages.iter().find(|s| s.0 == 1).map(|s| s.1).ok_or("no vertex shader")?;
    let fs_id = stages.iter().find(|s| s.0 == 16).map(|s| s.1).ok_or("no fragment shader")?;
    println!(
        "== chunk {}: draw {} vertices, pipeline {} (vs module {vs_id}, fs module {fs_id}), target views {:?}, viewport {:?}, area {:?}{}",
        d.at,
        d.vertex_count,
        d.pipeline,
        d.color_views,
        d.viewport,
        d.area,
        if frame.gfx_blend_on(d.pipeline) { " - BLEND ON, not modelled" } else { "" }
    );

    // vertex shader: one lane per vertex
    let vs_words = module_words(store, frame, vs_id)?;
    let vs = Module::parse(&vs_words)?;
    let vs_io: Vec<Interface> = vs.interface();
    let n = d.vertex_count.min(64);
    let mut cfg = config(n, o.wave, &words, &buffers, gpu, store, images, o.max_steps);
    for lane in 0..n {
        for i in vs_io.iter().filter(|i| !i.output) {
            match i.builtin {
                Some(BI_VERTEX_INDEX) => {
                    cfg.lane_inputs.insert((lane, i.var), Val::S((d.first_vertex + lane) as u64));
                }
                Some(BI_INSTANCE_INDEX) | Some(4425) => {
                    cfg.lane_inputs.insert((lane, i.var), Val::S(d.first_instance as u64));
                }
                // BaseVertex, DrawIndex
                Some(4424) => {
                    cfg.lane_inputs.insert((lane, i.var), Val::S(d.first_vertex as u64));
                }
                Some(4426) => {
                    cfg.lane_inputs.insert((lane, i.var), Val::S(0));
                }
                _ => {}
            }
        }
    }
    let mut run = Run::new(&vs, cfg);
    run.run().map_err(|e| format!("vertex shader: {e}"))?;
    let mut verts = Vec::new();
    for lane in 0..n as usize {
        let mut v = Vertex { clip: [0.0; 4], out: HashMap::new() };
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
        println!("  vertex {lane}: clip {:?}", v.clip);
        verts.push(v);
    }
    *gpu = run.into_memory();

    // rasterize
    let fs_words = module_words(store, frame, fs_id)?;
    let fs = Module::parse(&fs_words)?;
    let fs_io: Vec<Interface> = fs.interface();
    let [vx, vy, vw, vh] = d.viewport;
    let mut pixels: HashMap<(i64, i64), Pixel> = HashMap::new();
    for t in verts.chunks_exact(3) {
        let win: Vec<[f32; 4]> = t
            .iter()
            .map(|v| {
                let w = v.clip[3];
                let (x, y, z) = (v.clip[0] / w, v.clip[1] / w, v.clip[2] / w);
                [vx + (x * 0.5 + 0.5) * vw, vy + (y * 0.5 + 0.5) * vh, z, 1.0 / w]
            })
            .collect();
        let edge = |a: &[f32; 4], b: &[f32; 4], x: f32, y: f32| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
        let area = edge(&win[0], &win[1], win[2][0], win[2][1]);
        if area == 0.0 {
            continue;
        }
        for py in d.area[1] as i64..(d.area[1] + d.area[3]) as i64 {
            for px in d.area[0] as i64..(d.area[0] + d.area[2]) as i64 {
                let (x, y) = (px as f32 + 0.5, py as f32 + 0.5);
                let b = [edge(&win[1], &win[2], x, y) / area, edge(&win[2], &win[0], x, y) / area, edge(&win[0], &win[1], x, y) / area];
                if b.iter().any(|&k| k < 0.0) {
                    continue;
                }
                let inv_w: f32 = (0..3).map(|k| b[k] * win[k][3]).sum();
                let z: f32 = (0..3).map(|k| b[k] * win[k][2]).sum();
                let mut inputs = HashMap::new();
                for i in fs_io.iter().filter(|i| !i.output && i.location.is_some()) {
                    let loc = i.location.unwrap();
                    let src: Vec<&Vec<u32>> = t.iter().map(|v| v.out.get(&loc)).collect::<Option<_>>().unwrap_or_default();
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
                pixels.insert((px, py), Pixel { frag: [x, y, z, inv_w], inputs });
            }
        }
    }
    println!("  {} pixels covered", pixels.len());

    // pixel shader: 8x8 tiles
    let (ax, ay, aw, ah) = (d.area[0] as i64, d.area[1] as i64, d.area[2] as i64, d.area[3] as i64);
    let tiles_x = (aw + 7) / 8;
    let tiles = tiles_x * ((ah + 7) / 8);
    let (lo, hi) = o.groups.map(|(a, b)| (a as i64, (b as i64).min(tiles))).unwrap_or((0, tiles));
    let outputs: Vec<&Interface> = fs_io.iter().filter(|i| i.output && i.location.is_some()).collect();
    let (mut steps, mut errors, mut helpers) = (0u64, Vec::new(), 0u64);
    let t0 = std::time::Instant::now();
    for tile in lo..hi {
        let (tx0, ty0) = (ax + (tile % tiles_x) * 8, ay + (tile / tiles_x) * 8);
        let mut cfg = config(64, o.wave, &words, &buffers, gpu, store, images, o.max_steps);
        let mut lane_px = Vec::new();
        for lane in 0..64u32 {
            let q = lane / 4;
            let (qx, qy) = (q % 4, q / 4);
            let (px, py) = (tx0 + (qx * 2 + (lane & 1)) as i64, ty0 + (qy * 2 + ((lane >> 1) & 1)) as i64);
            lane_px.push((px, py));
            let p = pixels.get(&(px, py));
            for i in fs_io.iter().filter(|i| !i.output) {
                let v = match (i.builtin, i.location) {
                    (Some(BI_FRAG_COORD), _) => {
                        let f = p.map(|p| p.frag).unwrap_or([px as f32 + 0.5, py as f32 + 0.5, 0.0, 1.0]);
                        val(&f.map(f32::to_bits))
                    }
                    (Some(BI_FRONT_FACING), _) => Val::S(1),
                    (Some(BI_HELPER), _) => Val::S(p.is_none() as u64),
                    (None, Some(loc)) => val(&p.and_then(|p| p.inputs.get(&loc).cloned()).unwrap_or(vec![0; i.components as usize])),
                    _ => continue,
                };
                cfg.lane_inputs.insert((lane, i.var), v);
            }
        }
        if tile == lo {
            cfg.trace = o.trace.clone();
        }
        let mut run = Run::new(&fs, cfg);
        if let Err(e) = run.run() {
            errors.push((tile, e));
        }
        if tile == lo {
            for (id, v) in run.traced.borrow().iter() {
                println!("  trace %{id} = {v}");
            }
        }
        steps += run.steps;
        for (lane, &(px, py)) in lane_px.iter().enumerate() {
            if run.lane_helper(lane) || !pixels.contains_key(&(px, py)) {
                helpers += 1;
                continue;
            }
            for out in &outputs {
                let loc = out.location.unwrap() as usize;
                let Some(&view) = d.color_views.get(loc) else { continue };
                let w = bits(&run.lane_var(lane, out.var));
                let t = [0, 1, 2, 3].map(|k| w.get(k).copied().unwrap_or(0));
                images.write_attachment(view, px, py, t);
            }
        }
        *gpu = run.into_memory();
    }
    println!(
        "  tiles {lo}..{hi} of {tiles}: {steps} steps in {:.1} s, {helpers} helper or uncovered lanes, {} tile errors",
        t0.elapsed().as_secs_f64(),
        errors.len()
    );
    for (t, e) in errors.iter().take(3) {
        println!("  tile {t}: {e}");
    }
    Ok(())
}
