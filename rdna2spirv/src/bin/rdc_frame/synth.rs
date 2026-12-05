// rdc_frame synth: one FSPX compute shader run on synthesized inputs, no capture: the console's own code on the GPU
// (tools/hw_oracle/hw_replay_drm) against its translation on the GPU (--features gpu), each seed with the same memory
// (docs/oracle_diff.md, "Capture-free mode").
//
//   rdc_frame synth <shaders dir> <name> [--index <spirv/fspx/index.json>] [--seeds N] [--seed S] [--groups G]
//
// The environment comes from the translator's metadata (meta.rs: user_sgpr_reads, table_extents, table_slots):
// tables for the user SGPRs that point at one, hardware descriptors in the slots the shader uses as V#, T# or S#,
// buffers and images behind them, random data everywhere else. Every address is below 4 GiB (32-bit table pointers
// need that) and the translated side runs with heap base 0, so a console VA, a descriptor's base and the GPU address
// of the translation's access are the same number on both sides, and each page is mapped once at its own address.
// Descriptors are RDNA2 ones built here (Mesa's gfx10-rsrc register layout): the console code and the raw-descriptor
// translation hand the same words to the same texture units, so a difference is the shader's translation.

use std::collections::BTreeMap;
use std::path::Path;

const PAGE: u64 = 65536;
const BASE: u64 = 0x4000_0000;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len() as u64) as usize]
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    // A data word: mostly small integers (indices, counts, flags) and modest floats, a few edge values
    fn data(&mut self) -> u32 {
        match self.below(100) {
            0..=44 => self.below(16) as u32,
            45..=79 => self.unit().to_bits(),
            80..=94 => ((self.unit() - 0.5) * 16.0).to_bits(),
            _ => self.pick(&[0u32, 1.0f32.to_bits(), (-1.0f32).to_bits(), 0x3f00_0000, 0xffff_ffff, 2]),
        }
    }
}

// gfx10 image/buffer formats (Mesa registers/gfx10-rsrc.json, GFX10_FORMAT): (value, bytes per element, kind)
#[derive(Clone, Copy, PartialEq)]
enum Fk {
    Unorm,
    Float,
    Uint,
    R11g11b10,
}
const FORMATS: &[(u32, u64, Fk)] = &[
    (56, 4, Fk::Unorm),  // 8_8_8_8_UNORM
    (71, 8, Fk::Float),  // 16_16_16_16_FLOAT
    (22, 4, Fk::Float),  // 32_FLOAT
    (77, 16, Fk::Float), // 32_32_32_32_FLOAT
    (36, 4, Fk::R11g11b10), // 10_11_11_FLOAT
    (29, 4, Fk::Float),  // 16_16_FLOAT
    (20, 4, Fk::Uint),   // 32_UINT
];

fn half(f: f32) -> u16 {
    // [0, 1) only: no overflow or denormal handling needed
    let b = f.to_bits();
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if exp <= 0 {
        return 0;
    }
    ((exp as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

struct Env {
    pages: BTreeMap<u64, Vec<u8>>,
    next: u64,
    regions: Vec<(u64, u64, String)>,
    rng: Rng,
}

impl Env {
    fn alloc(&mut self, bytes: u64, label: String) -> u64 {
        let va = self.next;
        let size = bytes.div_ceil(PAGE).max(1) * PAGE;
        self.next += size + PAGE; // a guard page between allocations, unmapped on both sides
        for p in (va..va + size).step_by(PAGE as usize) {
            self.pages.insert(p, vec![0u8; PAGE as usize]);
        }
        self.regions.push((va, size, label));
        va
    }
    fn put(&mut self, va: u64, v: u32) {
        let p = va & !(PAGE - 1);
        if let Some(page) = self.pages.get_mut(&p) {
            let o = (va - p) as usize;
            page[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    fn fill_data(&mut self, va: u64, bytes: u64) {
        for k in 0..bytes / 4 {
            let v = self.rng.data();
            self.put(va + 4 * k, v);
        }
    }
    fn region(&self, va: u64) -> String {
        self.regions
            .iter()
            .find(|(b, s, _)| va >= *b && va < b + s)
            .map(|(b, _, l)| format!("{l} +{:#x}", va - b))
            .unwrap_or_else(|| "unallocated".into())
    }

    // V#: 256 KiB of random data, stride 16, byte bounds (OOB_SELECT 3), the format for typed ops
    fn vsharp(&mut self, label: String) -> [u32; 4] {
        const BYTES: u64 = 256 << 10;
        let va = self.alloc(BYTES, label);
        self.fill_data(va, BYTES);
        let (format, _, _) = self.rng.pick(&[FORMATS[0], FORMATS[1], FORMATS[2], FORMATS[3], FORMATS[6]]);
        let stride = 16u32;
        [
            va as u32,
            ((va >> 32) as u32 & 0xffff) | (stride << 16),
            BYTES as u32,
            4 | (5 << 3) | (6 << 6) | (7 << 9) | (format << 12) | (1 << 24) | (3 << 28),
        ]
    }

    // T#: a small image of the instruction's dimension (MIMG dim: 0 1D, 1 2D, 2 3D, 3 cube, 4 1D array, 5 2D array)
    // in a 64 KiB swizzle mode, its memory sized generously and filled with valid texels of the format
    fn tsharp(&mut self, dim: u8, sampled: bool, label: String) -> [u32; 8] {
        let choices: Vec<(u32, u64, Fk)> =
            FORMATS.iter().copied().filter(|f| !sampled || f.2 != Fk::Uint).collect();
        let (format, bpe, kind) = self.rng.pick(&choices);
        let (w, h, d, ty): (u64, u64, u64, u32) = match dim {
            0 => (64, 1, 1, 8),
            2 => (16, 16, 16, 10),
            3 => (32, 32, 6, 11),
            4 => (64, 1, 4, 12),
            5 => (32, 32, 4, 13),
            _ => (64, 64, 1, 9),
        };
        let slice = (w * h * bpe).div_ceil(PAGE).max(1) * PAGE;
        let bytes = 2 * d * slice + PAGE;
        let va = self.alloc(bytes, label);
        for k in 0..bytes / 4 {
            let v = match kind {
                Fk::Unorm => self.rng.next() as u32,
                Fk::Uint => self.rng.below(256) as u32,
                Fk::R11g11b10 => (self.rng.next() as u32) & 0x7bde_f7bd, // no exponent all ones in any channel
                Fk::Float if bpe == 8 || format == 29 => {
                    u32::from(half(self.rng.unit())) | (u32::from(half(self.rng.unit())) << 16)
                }
                Fk::Float => self.rng.unit().to_bits(),
            };
            self.put(va + 4 * k, v);
        }
        let sw_mode = if dim == 0 || dim == 4 { 0 } else { 9 }; // linear 1D, else SW_64KB_S
        let depth = d - 1;
        [
            (va >> 8) as u32,
            ((va >> 40) as u32 & 0xff) | (format << 20) | (((w - 1) as u32 & 3) << 30),
            (((w - 1) >> 2) as u32 & 0xfff) | (((h - 1) as u32) << 14) | (1 << 31),
            4 | (5 << 3) | (6 << 6) | (7 << 9) | (sw_mode << 20) | (ty << 28),
            depth as u32 & 0x1fff,
            0,
            0,
            0,
        ]
    }

    // S#: wrap or clamp, point or linear, no mips; a depth compare when the shader samples with one
    fn ssharp(&mut self, compare: bool) -> [u32; 4] {
        let clamp = |r: &mut Rng| r.pick(&[0u32, 2]);
        let (cx, cy, cz) = (clamp(&mut self.rng), clamp(&mut self.rng), clamp(&mut self.rng));
        let filter = self.rng.pick(&[0u32, 1]);
        [
            cx | (cy << 3) | (cz << 6) | (if compare { 3 << 12 } else { 0 }),
            0xf00 << 12,
            (filter << 20) | (filter << 22),
            0,
        ]
    }
}

fn arr(v: &serde_json::Value) -> Vec<serde_json::Value> {
    v.as_array().cloned().unwrap_or_default()
}

pub fn synth(args: &[String]) -> Result<(), String> {
    let tree = Path::new(args.get(1).ok_or("no shaders dir")?);
    let name = args.get(2).ok_or("no shader name")?;
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let seeds: u64 = opt("--seeds").and_then(|v| v.parse().ok()).unwrap_or(4);
    let first_seed: u64 = opt("--seed").and_then(|v| v.parse().ok()).unwrap_or(1);
    let groups: u32 = opt("--groups").and_then(|v| v.parse().ok()).unwrap_or(2);
    let index_path = opt("--index").map(std::path::PathBuf::from).unwrap_or(tree.join("spirv/fspx/index.json"));
    let index: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&index_path).map_err(|e| format!("{}: {e}", index_path.display()))?,
    )
    .map_err(|e| e.to_string())?;
    let meta = index.get(name.as_str()).ok_or(format!("{name} not in {}", index_path.display()))?;
    if meta.get("table_slots").is_none() {
        return Err("no table_slots in the index: regenerate it with this translator (rdna2spirv2 --index-only)".into());
    }
    let job: serde_json::Value = serde_json::from_slice(
        &std::fs::read(tree.join(format!("fspx/fspx/{name}.json"))).map_err(|e| format!("{name}.json: {e}"))?,
    )
    .map_err(|e| e.to_string())?;
    let code = std::fs::read(tree.join(format!("fspx/fspx/{name}.code"))).map_err(|e| format!("{name}.code: {e}"))?;
    let spv = std::fs::read(tree.join(format!("spirv/fspx/{name}.spv"))).map_err(|e| format!("{name}.spv: {e}"))?;
    let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let wave = if job["wave32"].as_bool().unwrap_or(false) { 32 } else { 64 };
    let user_sgprs = job["user_sgprs"].as_u64().unwrap_or(16) as usize;
    let threads: Vec<u64> = arr(&job["threads"]).iter().map(|v| v.as_u64().unwrap_or(1)).collect();

    #[cfg(feature = "gpu")]
    let dev = crate::gpu::Gpu::new()?;
    let mut matched = 0;
    for seed in first_seed..first_seed + seeds {
        let mut env = Env { pages: BTreeMap::new(), next: BASE, regions: Vec::new(), rng: Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) };
        let mut sgprs = vec![0u32; user_sgprs];
        for s in sgprs.iter_mut() {
            *s = env.rng.below(8) as u32;
        }
        let extent = |r: i64| {
            arr(&meta["table_extents"])
                .iter()
                .find(|e| e["sgpr"].as_i64() == Some(r))
                .map(|e| e["bytes"].as_u64().unwrap_or(PAGE))
                .unwrap_or(PAGE)
                .max(64)
        };
        // tables
        let mut tables: BTreeMap<i64, u64> = BTreeMap::new();
        for r in arr(&meta["user_sgpr_reads"]) {
            let (Some(s), Some(kind)) = (r["sgpr"].as_i64(), r["kind"].as_str()) else { continue };
            if (s as usize) >= user_sgprs {
                continue;
            }
            match kind {
                "ptr32_lo" | "ptr64_lo" => {
                    let bytes = extent(s);
                    let va = env.alloc(bytes, format!("table s{s}"));
                    env.fill_data(va, bytes);
                    tables.insert(s, va);
                    sgprs[s as usize] = va as u32;
                    if kind == "ptr64_lo" && (s as usize + 1) < user_sgprs {
                        sgprs[s as usize + 1] = (va >> 32) as u32;
                    }
                }
                "ptr64_hi" => {}
                "vsharp" | "tsharp" | "ssharp" => {
                    return Err(format!("descriptor in user SGPR s{s} ({kind}): not built yet"));
                }
                _ => {}
            }
        }
        // dynamic arrays first, the static slots over them
        for slot in arr(&meta["table_slots"]) {
            if slot["kind"].as_str() != Some("dynamic") {
                continue;
            }
            let r = slot["sgpr"].as_i64().unwrap_or(-1);
            let Some(&t) = tables.get(&r) else { continue };
            let kinds: Vec<String> = arr(&slot["kinds"]).iter().filter_map(|k| k.as_str().map(String::from)).collect();
            let bytes = extent(r);
            let stride = if kinds.iter().any(|k| k == "tsharp") { 32 } else { 16 };
            // a pool of eight descriptors repeated over the array: one image or buffer per entry would not fit
            let pool: Vec<Vec<u32>> = (0..8)
                .map(|n| {
                    let label = format!("s{r}[*] #{n}");
                    if kinds.iter().any(|k| k == "tsharp") {
                        env.tsharp(1, true, label).to_vec()
                    } else if kinds.iter().any(|k| k == "vsharp") {
                        env.vsharp(label).to_vec()
                    } else {
                        env.ssharp(false).to_vec()
                    }
                })
                .collect();
            for (n, o) in (0..bytes.saturating_sub(stride - 1)).step_by(stride as usize).enumerate() {
                for (i, v) in pool[n % pool.len()].iter().enumerate() {
                    env.put(t + o + 4 * i as u64, *v);
                }
            }
        }
        for slot in arr(&meta["table_slots"]) {
            let r = slot["sgpr"].as_i64().unwrap_or(-1);
            let Some(&t) = tables.get(&r) else { continue };
            let Some(o) = slot["offset"].as_u64() else { continue };
            let ops: Vec<String> = arr(&slot["ops"]).iter().filter_map(|k| k.as_str().map(String::from)).collect();
            let label = format!("s{r}+{o:#x}");
            let w: Vec<u32> = match slot["kind"].as_str() {
                Some("vsharp") => env.vsharp(label).to_vec(),
                Some("tsharp") => {
                    let dim = arr(&slot["dims"]).first().and_then(|d| d.as_u64()).unwrap_or(1) as u8;
                    let sampled = ops.iter().any(|o| o.contains("sample") || o.contains("gather"));
                    env.tsharp(dim, sampled, label).to_vec()
                }
                Some("ssharp") => {
                    let compare = ops.iter().any(|o| o.contains("_c_") || o.ends_with("_c"));
                    env.ssharp(compare).to_vec()
                }
                Some("ptr32") | Some("ptr64") => {
                    let va = env.alloc(PAGE, label);
                    env.fill_data(va, PAGE);
                    vec![va as u32, (va >> 32) as u32]
                }
                _ => continue,
            };
            for (i, v) in w.iter().enumerate() {
                env.put(t + o + 4 * i as u64, *v);
            }
        }
        if env.next >= 0xFFFF_0000 {
            return Err("the synthesized memory does not fit below 4 GiB".into());
        }
        let before = env.pages.clone();

        // the console code
        let console = {
            let dir = std::env::temp_dir().join(format!("rdc_synth_{}_{seed}", std::process::id()));
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let mut j = format!(
                "rsrc1 {:x}\nrsrc2 {:x}\nthreads {} {} {}\ngroups {groups} 1 1\nwave {wave}\nsgprs",
                job["rsrc1"].as_u64().unwrap_or(0),
                job["rsrc2"].as_u64().unwrap_or(0),
                threads.first().copied().unwrap_or(1),
                threads.get(1).copied().unwrap_or(1),
                threads.get(2).copied().unwrap_or(1)
            );
            for s in &sgprs {
                j += &format!(" {s:x}");
            }
            j.push('\n');
            let mut blob = Vec::with_capacity(before.len() * PAGE as usize);
            for (p, bytes) in &before {
                j += &format!("page {p:x}\n");
                blob.extend_from_slice(bytes);
            }
            std::fs::write(dir.join("job.txt"), j).map_err(|e| e.to_string())?;
            std::fs::write(dir.join("pages.bin"), &blob).map_err(|e| e.to_string())?;
            std::fs::write(dir.join("code.bin"), &code).map_err(|e| e.to_string())?;
            let launcher = std::env::var("RDC_ORACLE_BIN").unwrap_or_else(|_| "hw_replay_drm".into());
            let node = std::env::var("RDC_DRM_NODE").unwrap_or_else(|_| "/dev/dri/renderD128".into());
            let out = std::process::Command::new(&launcher)
                .arg(&dir)
                .arg(&node)
                .env("RDC_ORACLE_TIMEOUT_MS", std::env::var("RDC_ORACLE_TIMEOUT_MS").unwrap_or("10000".into()))
                .output()
                .map_err(|e| format!("{launcher}: {e}"))?;
            if !out.status.success() {
                println!("seed {seed}: console code failed: {}", String::from_utf8_lossy(&out.stderr).trim());
                continue;
            }
            let bytes = std::fs::read(dir.join("pages_out.bin")).map_err(|e| e.to_string())?;
            let _ = std::fs::remove_dir_all(&dir);
            before.keys().enumerate().map(|(i, &p)| (p, bytes[i * PAGE as usize..(i + 1) * PAGE as usize].to_vec())).collect::<BTreeMap<u64, Vec<u8>>>()
        };

        // the translation on the GPU, heap base 0
        #[cfg(not(feature = "gpu"))]
        let translated: Option<BTreeMap<u64, Vec<u8>>> = None;
        #[cfg(feature = "gpu")]
        let translated: Option<BTreeMap<u64, Vec<u8>>> = {
            let mut push = vec![0u32; 64];
            push[..sgprs.len().min(32)].copy_from_slice(&sgprs[..sgprs.len().min(32)]);
            // raw addresses: pages placed in 4 MiB chunks at their own VAs (heap 0 would round the default chunks to 0)
            match dev.dispatch(&words, &push, wave, [groups, 1, 1], 0, true, &before, None) {
                Ok((out, _)) => Some(out),
                Err(e) => {
                    println!("seed {seed}: translated dispatch failed: {e}");
                    continue;
                }
            }
        };
        let Some(translated) = translated else {
            println!("seed {seed}: console ran; build with --features gpu to compare the translation");
            continue;
        };

        // the diff: every dword either side changed
        let (mut written, mut differ) = (0u64, 0u64);
        let mut first: Option<(u64, u32, u32, u32)> = None;
        for (p, inp) in &before {
            let (c, t) = (&console[p], &translated[p]);
            for k in 0..(PAGE / 4) as usize {
                let rd = |b: &Vec<u8>| u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
                let (i, cv, tv) = (rd(inp), rd(c), rd(t));
                if cv == i && tv == i {
                    continue;
                }
                written += 1;
                if cv != tv {
                    differ += 1;
                    first.get_or_insert((p + 4 * k as u64, i, cv, tv));
                }
            }
        }
        match first {
            None => {
                matched += 1;
                println!("seed {seed}: match ({written} dwords written)");
            }
            Some((va, i, cv, tv)) => println!(
                "seed {seed}: {differ} of {written} written dwords differ; first at {va:#x} ({}): input {i:08x}, console {cv:08x}, translated {tv:08x}",
                env.region(va)
            ),
        }
    }
    println!("{name}: {matched} of {seeds} seeds match");
    Ok(())
}
