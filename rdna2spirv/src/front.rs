use std::path::Path;

use crate::listing;
use crate::sidecar::{self, Unsupported};

pub struct Source {
    pub name: String,
    pub stage: String,
    pub wave64: bool,
    pub vgprs: u16,
    pub code: Vec<u8>,

    /// Where `code` starts in the bytes the runtime puts at code base (the listing's code range)
    pub code_start: u32,

    /// Read from the blob, not rebuilt from the listing's encodings
    pub from_blob: bool,
    pub cs: Option<Cs>,
    pub ps: Option<Ps>,
    pub vs: Option<Vs>,
    pub gs: Option<Gs>,
    pub ms: Option<Ms>,

    /// What the program reads that the translation does not provide, for the report (not a refusal)
    pub notes: Vec<String>,
}

/// The push-block slot a user SGPR is read from. The console starts a mesh shader's root data at s16 and every other
/// graphics stage's at s8, and all of them share one block filled in the s8 layout, so a mesh shader reads its s16+
/// from 8 slots lower (no mesh shader of the title reads s8..s15)
pub fn user_push_slot(mesh: bool, sgpr: u32) -> u32 {
    if mesh && sgpr >= 16 { sgpr - 8 } else { sgpr }
}

#[derive(Clone)]
pub struct Ms {
    /// PSV0: the HLSL group (lane n of the group is thread n), the output limits and group-shared bytes
    pub size: [u32; 3],
    pub threads: u32,
    pub maxv: u32,
    pub maxp: u32,
    pub shared: u32,

    /// pos1..pos3 as clip and cull distances (OSG1, as a vertex shader's)
    pub layout: Vs,
}

// Mesh programs run as one NGG wave64 stage; PSV0 gives the group and its limits, triangles only
// (tools/rdna2spirv.py)
fn ms(path: &str, name: &str) -> Result<Ms, Unsupported> {
    let psv = crate::dxbc::mesh_psv(path, name)?.ok_or_else(|| Unsupported("mesh PSV0".into()))?;
    if psv.topology != 2 {
        return Err(Unsupported(format!("mesh topology {}", psv.topology)));
    }
    if !(1..=1024).contains(&psv.threads)
        || !(1..=256).contains(&psv.maxv)
        || !(1..=512).contains(&psv.maxp)
    {
        return Err(Unsupported("mesh limits".into()));
    }
    let (x, y, z) = psv.size;
    Ok(Ms {
        size: [x as u32, y as u32, z as u32],
        threads: psv.threads as u32,
        maxv: psv.maxv as u32,
        maxp: psv.maxp as u32,
        shared: psv.shared as u32,
        layout: Vs {
            param_locations: param_locations(path, name),
            ..pos_export_layout(&crate::dxbc::output_signature_full(path, name)?)
        },
    })
}

#[derive(Clone)]
pub struct Gs {
    /// ISG1 registers and their system value (1 SV_Position), and OSG1's
    pub ins: Vec<(u32, u32)>,
    pub outs: Vec<(u32, u32)>,

    /// Output registers per emitted vertex, and the vertices: one per `GS_OP_EMIT` message
    pub nreg: u32,
    pub maxv: u32,
}

// tools/rdna2spirv.py: a register is one input (SV_Position or not throughout), the emits bound the strip
fn gs(path: &str, lst: &listing::Listing) -> Result<Gs, Unsupported> {
    let bad = || Unsupported("gs signature".into());
    let mut ins: Vec<(u32, u32)> = Vec::new();
    for (reg, _, sv, _) in crate::dxbc::input_signature(path, &lst.name)? {
        let (reg, sv) = (reg as u32, sv as u32);
        match ins.iter().find(|i| i.0 == reg) {
            Some(i) if (i.1 == 1) != (sv == 1) => return Err(bad()),
            Some(_) => {}
            None => ins.push((reg, sv)),
        }
    }
    ins.sort_unstable();
    let outs: Vec<(u32, u32)> = crate::dxbc::output_signature(path, &lst.name)?
        .into_iter()
        .map(|(r, sv)| (r as u32, sv as u32))
        .collect();
    if ins.is_empty() || outs.is_empty() {
        return Err(bad());
    }
    let maxv = lst
        .insns
        .iter()
        .filter(|i| i.op == "s_sendmsg" && i.operands.contains("GS_OP_EMIT"))
        .count() as u32;
    if !(1..=64).contains(&maxv) {
        return Err(Unsupported("gs emit count".into()));
    }
    let nreg = outs.iter().map(|o| o.0).max().unwrap_or(0) + 1;
    Ok(Gs {
        ins,
        outs,
        nreg,
        maxv,
    })
}

#[derive(Clone)]
pub struct Vs {
    /// The vertex inputs the fetch program loads: ISG1 register (the Location) and component type (1 uint, 2 sint,
    /// else float), channel c into v(4 + 4r + c)
    pub inputs: Vec<(u32, u32)>,

    /// pos1..pos3 export components: (clip, index) of ClipDistance or CullDistance, by export and component
    pub pos_map: std::collections::BTreeMap<u32, std::collections::BTreeMap<u32, (bool, u32)>>,

    /// System values of the misc vector at pos1 (4 layer, 5 viewport, 23 shading rate)
    pub misc: Vec<u32>,
    pub clip: u32,
    pub cull: u32,

    /// The program calls the driver's fetch program (s_swappc_b64), and the ISG1 vertex inputs then (register,
    /// mask, system value, component type)
    pub fetch: bool,
    pub signature: Vec<(i64, i64, i64, i64)>,

    /// Param N's Location: its output register from the FSSM output table, N without one
    pub param_locations: std::collections::BTreeMap<u32, u32>,
}

impl Vs {
    pub fn param_location(&self, n: u32) -> u32 {
        self.param_locations.get(&n).copied().unwrap_or(n)
    }
}

fn param_locations(path: &str, name: &str) -> std::collections::BTreeMap<u32, u32> {
    let (fssm_p, _, _) = sidecar::native_paths(path, name);
    let table = crate::fssm::param_registers(&std::fs::read(fssm_p).unwrap_or_default());
    let locations = link_locations(table.iter().map(|e| e.1));
    table.iter().map(|e| e.0).zip(locations).collect()
}

// A register split over two params (xy in one, zw in another) keeps it for the first; each later one takes the next
// location down from 31, in table order on both sides, above every register used (21 at most)
fn link_locations(regs: impl Iterator<Item = u32>) -> Vec<u32> {
    let mut seen = std::collections::BTreeSet::new();
    let mut spare = 31;
    regs.map(|r| {
        if seen.insert(r) {
            r
        } else {
            spare -= 1;
            spare + 1
        }
    })
    .collect()
}

/// tools/rdna2spirv.py pos_export_layout (Mesa ac_nir_export_position): pos1 holds the misc vector when any misc
/// output is declared, then the clip distances before the cull distances, packed into pos exports, 8 at most
pub fn pos_export_layout(osg1: &[(i64, i64, i64, i64, i64)]) -> Vs {
    let misc: Vec<u32> = osg1
        .iter()
        .map(|e| e.2 as u32)
        .filter(|sv| matches!(sv, 4 | 5 | 23))
        .collect();
    let elems = |sv: i64| {
        let mut v: Vec<(i64, i64, i64)> = osg1
            .iter()
            .filter(|e| e.2 == sv)
            .map(|e| (e.1, e.0, e.3))
            .collect();
        v.sort_unstable();
        v
    };
    let mut slots = Vec::new();
    let (mut clip, mut cull) = (0u32, 0u32);
    for (_, _, mask) in elems(2) {
        for c in 0..4 {
            if mask >> c & 1 != 0 {
                slots.push((true, clip));
                clip += 1;
            }
        }
    }
    for (_, _, mask) in elems(3) {
        for c in 0..4 {
            if mask >> c & 1 != 0 {
                slots.push((false, cull));
                cull += 1;
            }
        }
    }
    let base = if misc.is_empty() { 1 } else { 2 };
    let mut pos_map = std::collections::BTreeMap::new();
    for (k, t) in slots.into_iter().take(8).enumerate() {
        let k = k as u32;
        pos_map
            .entry(base + k / 4)
            .or_insert_with(std::collections::BTreeMap::new)
            .insert(k % 4, t);
    }
    let clip = clip.min(8);
    Vs {
        inputs: vec![],
        pos_map,
        misc,
        clip,
        cull: cull.min(8 - clip),
        fetch: false,
        signature: vec![],
        param_locations: Default::default(),
    }
}

// The vertex inputs, one per ISG1 register (a packed register declares two elements); a register whose elements
// disagree on the component type has no single Vulkan input
fn vs(path: &str, lst: &listing::Listing) -> Result<Vs, Unsupported> {
    let name = &lst.name;
    let mut v = pos_export_layout(&crate::dxbc::output_signature_full(path, name)?);
    v.fetch = lst.insns.iter().any(|i| i.op == "s_swappc_b64");
    v.param_locations = param_locations(path, name);
    for (reg, mask, sv, ctype) in crate::dxbc::input_signature(path, name)? {
        if sv != 0 {
            continue;
        }
        v.signature.push((reg, mask, sv, ctype));
        let (reg, ctype) = (reg as u32, ctype as u32);
        match v.inputs.iter().find(|i| i.0 == reg) {
            Some(i) if i.1 != ctype => {
                return Err(Unsupported(
                    "vertex input register with mixed component types".into(),
                ));
            }
            Some(_) => {}
            None => v.inputs.push((reg, ctype)),
        }
    }
    Ok(v)
}

#[derive(Clone)]
pub struct Ps {
    /// The SV_Position components the code reads (ISG1 read mask), which arrive in v2.. in order
    pub pos: u8,
    /// SV_IsFrontFace is an input: the VGPR after the position components
    pub front: bool,

    /// SV_Target semantic indices (OSG1), sorted: `exp mrtK` writes the K-th
    pub targets: Vec<u32>,

    /// The FSSM pixel-input table: its length (every position a declared input) and the 16-bit positions
    pub interpolants: usize,
    pub fp16: u128,

    /// The table positions read through v_interp_mov (read method bit 0)
    pub flat: Vec<usize>,

    /// Each table position's input register, the Location the vertex side exports it at
    pub locations: Vec<u32>,
}

impl Ps {
    pub fn location(&self, n: u32) -> u32 {
        self.locations.get(n as usize).copied().unwrap_or(n)
    }
}

// Pixel-shader system VGPRs: v0-v1 the barycentric pair, then the SV_Position components read, then front face
// (tools/rdna2spirv.py, docs/design.md "PS system inputs")
fn ps(path: &str, name: &str) -> Result<Ps, Unsupported> {
    let sig = crate::dxbc::input_signature_full(path, name)?;
    let pos = sig.iter().find(|e| e.0 == 1).map_or(0, |e| e.2 & 0xf);
    let front = sig.iter().any(|e| e.0 == 9);
    let mut targets: Vec<u32> = crate::dxbc::output_signature_full(path, name)?
        .into_iter()
        .filter(|e| e.2 == 64)
        .map(|e| e.1 as u32)
        .collect();
    targets.sort_unstable();
    targets.dedup();
    let (fssm_p, _, _) = sidecar::native_paths(path, name);
    let blob = std::fs::read(fssm_p).unwrap_or_default();
    let (interpolants, fp16) = crate::fssm::interpolants(&blob);
    let locations = link_locations(
        crate::fssm::pixel_inputs(&blob)
            .iter()
            .map(|e| u32::from(e.semantic)),
    );
    let flat = crate::fssm::read_methods(&blob)
        .iter()
        .enumerate()
        .filter(|m| *m.1 == crate::fssm::READ_MOV)
        .map(|m| m.0)
        .collect();
    Ok(Ps {
        pos,
        front,
        targets,
        interpolants,
        fp16,
        flat,
        locations,
    })
}

pub struct Cs {
    pub user_sgprs: u32,

    /// Workgroup id components whose SGPRs follow the user data, in order
    pub tgid: Vec<u32>,

    /// Thread id components in v0..v2, minus one
    pub tid: u32,
    pub size: [u32; 3],
    pub tg_size: bool,
    pub lds_bytes: u32,
}

fn cs(path: &str, name: &str) -> Result<Cs, Unsupported> {
    // COMPUTE_PGM_RSRC2: USER_SGPR [5:1], TGID_X/Y/Z_EN [9:7], TG_SIZE_EN [10], TIDIG_COMP_CNT [12:11], LDS_SIZE
    // [23:15] in 512-byte units
    let (rsrc2, x, y, z) = crate::sidecar::cs_dispatch_state(path, name)?;
    let size = [x, y, z].map(|v| u32::try_from(v).unwrap_or(0));
    if !(1..=1024).contains(&(size[0] * size[1] * size[2])) {
        return Err(Unsupported("CS group size".into()));
    }
    Ok(Cs {
        user_sgprs: (rsrc2 >> 1) & 31,
        tgid: (0..3).filter(|c| (rsrc2 >> (7 + c)) & 1 != 0).collect(),
        tid: (rsrc2 >> 11) & 3,
        size,
        tg_size: (rsrc2 >> 10) & 1 != 0,
        lds_bytes: ((rsrc2 >> 15) & 0x1ff) * 512,
    })
}

pub fn load(path: &str) -> Result<Source, Unsupported> {
    let text = std::fs::read_to_string(path).map_err(|e| Unsupported(format!("read: {e}")))?;
    let lst = listing::read(path, &text);
    let stage = sidecar::stage_of(&lst.name, path);
    if !["vs", "ps", "cs", "ms", "gs"].contains(&stage.as_str()) {
        return Err(Unsupported(format!("stage {stage}")));
    }
    if lst.insns.is_empty() {
        return Err(Unsupported(
            "no instructions (nothing tab-indented?)".into(),
        ));
    }
    let wave64 = wave64(path, &lst, &stage)?;
    // Listings drop the words llvm-mc cannot decode (data in the code), so the blob is the truth where there is one
    let (mut code, from_blob) = match blob_code(path, &lst) {
        Some(code) => (code, true),
        None => (listing_code(&lst)?, false),
    };
    no_halts(&mut code, &lst);
    let vgprs = fspx_vgprs(path, &lst.name).unwrap_or_else(|| granule(lst.named_vgprs()));
    let cs = if stage == "cs" {
        Some(cs(path, &lst.name)?)
    } else {
        None
    };
    let ps = if stage == "ps" {
        Some(ps(path, &lst.name)?)
    } else {
        None
    };
    let vs = if stage == "vs" {
        Some(vs(path, &lst)?)
    } else {
        None
    };
    let gs = if stage == "gs" {
        Some(gs(path, &lst)?)
    } else {
        None
    };
    let ms = if stage == "ms" {
        Some(ms(path, &lst.name)?)
    } else {
        None
    };
    let notes = match &cs {
        Some(c) if c.tg_size => tg_size_unfilled(&lst, c.user_sgprs + c.tgid.len() as u32)
            .into_iter()
            .collect(),
        _ => Vec::new(),
    };
    Ok(Source {
        notes,
        name: lst.name,
        stage,
        wave64,
        vgprs,
        code,
        code_start: u32::try_from(lst.code_start).unwrap_or(0),
        from_blob,
        cs,
        ps,
        vs,
        gs,
        ms,
    })
}

// The wave size the FSSM header or the FSPX dispatch state gives, refused when the code says otherwise; else what the
// code reads as (tools/rdna2spirv.py prelude)
fn wave64(path: &str, lst: &listing::Listing, stage: &str) -> Result<bool, Unsupported> {
    let (code64, code32, strict64) = lst.wave_marks();
    let (fssm_p, _, _) = sidecar::native_paths(path, &lst.name);
    let fssm_ws = std::fs::read(&fssm_p).ok().and_then(|b| {
        crate::fssm::wave_size(&b[..b.len().min(crate::fssm::WAVE_FLAGS_OFFSET + 4)])
    });
    let bad = |m: &str| Err(Unsupported(m.into()));
    if let Some(ws) = fssm_ws {
        if ws == 32 && code64 {
            return bad("FSSM wave32 header contradicts wave64 code");
        }
        if ws == 64 && code32 {
            return bad("FSSM wave64 header contradicts wave32 code");
        }
        return Ok(ws == 64);
    }
    if let Some(ws) = sidecar::fspx_wave_size(path, &lst.name) {
        if ws == 32 && strict64 {
            return bad("FSPX wave32 dispatch state contradicts wave64 code");
        }
        if ws == 64 && code32 {
            return bad("FSPX wave64 dispatch state contradicts wave32 code");
        }
        return Ok(ws == 64);
    }
    Ok(code64 || stage == "ms")
}

// Up to the allocation granule of 8, at most 256
fn granule(n: u16) -> u16 {
    (n.max(1).div_ceil(8) * 8).min(256)
}

// s_sethalt as s_nop: the FSPX program that has one halts on an error path just before s_endpgm, where the wave would
// wait for a debugger that never comes; ending there is what it means without one
fn no_halts(code: &mut [u8], parsed: &listing::Listing) {
    const S_NOP: [u8; 4] = [0x00, 0x00, 0x80, 0xbf];
    for ins in parsed.insns.iter().filter(|i| i.op == "s_sethalt") {
        let at = usize::try_from(ins.pc - parsed.code_start).unwrap_or(usize::MAX);
        if let Some(w) = code.get_mut(at..at + 4) {
            if w[2] == 0x8d && w[3] == 0xbf {
                w.copy_from_slice(&S_NOP);
            }
        }
    }
}

fn blob_code(path: &str, parsed: &listing::Listing) -> Option<Vec<u8>> {
    let end = usize::try_from(parsed.code_end?).ok()?;
    let start = usize::try_from(parsed.code_start).ok()?;
    let blob = sidecar::native_blob(path, &parsed.name).ok()?;
    (start < end && end <= blob.len()).then(|| blob[start..end].to_vec())
}

/// A compute program from listing text with `; encoding: [..]` comments and its dispatch state, no files
pub fn compute_of_text(
    name: &str,
    text: &str,
    wave64: bool,
    cs: Cs,
) -> Result<Source, Unsupported> {
    let lst = listing::read("listing.s", text);
    Ok(Source {
        name: name.into(),
        stage: "cs".into(),
        wave64,
        vgprs: granule(lst.named_vgprs()),
        code: {
            let mut code = listing_code(&lst)?;
            no_halts(&mut code, &lst);
            code
        },
        code_start: u32::try_from(lst.code_start).unwrap_or(0),
        from_blob: false,
        cs: Some(cs),
        ps: None,
        vs: None,
        gs: None,
        ms: None,
        notes: Vec::new(),
    })
}

fn listing_code(parsed: &listing::Listing) -> Result<Vec<u8>, Unsupported> {
    if parsed.invalid != 0 {
        return Err(Unsupported(format!(
            "{} undecoded words and no blob to read them from",
            parsed.invalid
        )));
    }
    let mut code = Vec::new();
    for ins in &parsed.insns {
        let at = usize::try_from(ins.pc - parsed.code_start).unwrap_or(usize::MAX);
        if at != code.len() {
            return Err(Unsupported(format!(
                "listing has a gap at {:#x} and no blob",
                ins.pc
            )));
        }
        let Some(enc) = &ins.enc else {
            return Err(Unsupported(format!("no encoding at {:#x}", ins.pc)));
        };
        code.extend_from_slice(enc);
    }
    Ok(code)
}

fn fspx_vgprs(path: &str, name: &str) -> Option<u16> {
    let (_, _, json) = sidecar::native_paths(path, name);
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(json).ok()?).ok()?;
    u16::try_from(v.get("vgprs")?.as_u64()?).ok()
}

pub fn listings(dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(dir)
        .map(|r| {
            r.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "s"))
                .filter_map(|p| p.to_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

/// The TG_SIZE bits the translation fills (emit::compute tg_size): wave count [5:0], wave index [11:6] and [24:20]
pub const TG_SIZE_FILLED: u32 = 0x01f0_0fff;

/// A bit-field read of the TG_SIZE SGPR (s_bfe, s_and or s_lshr with a literal) outside TG_SIZE_FILLED, up to the
/// first write of that SGPR. The wave32 FSPX 9dc4fd9f read its wave index from [24:20] when only [11:6] was filled:
/// both waves shared one LDS half (sp344).
fn tg_size_unfilled(lst: &listing::Listing, sgpr: u32) -> Option<String> {
    let covers = |tok: &str| -> bool {
        let tok = tok.trim();
        if let Some(r) = tok.strip_prefix("s[").and_then(|t| t.strip_suffix(']')) {
            let mut it = r.split(':').map(|x| x.parse::<u32>().ok());
            if let (Some(Some(a)), Some(Some(b))) = (it.next(), it.next()) {
                return (a..=b).contains(&sgpr);
            }
            return false;
        }
        tok.strip_prefix('s').and_then(|x| x.parse::<u32>().ok()) == Some(sgpr)
    };
    let literal = |tok: &str| -> Option<u32> {
        let tok = tok.trim();
        match tok.strip_prefix("0x") {
            Some(h) => u32::from_str_radix(h, 16).ok(),
            None => tok.parse::<i64>().ok().map(|v| v as u32),
        }
    };
    for line in &lst.insns {
        let ops: Vec<&str> = line.operands.split(',').map(str::trim).collect();
        let reads = ops.iter().skip(1).any(|t| covers(t));
        let bits = if !reads {
            None
        } else {
            match line.op.as_str() {
                "s_bfe_u32" | "s_bfe_i32" if covers(ops[1]) => {
                    ops.get(2).and_then(|t| literal(t)).map(|f| {
                        let (offset, width) = (f & 31, (f >> 16) & 0x7f);
                        let field = if width >= 32 {
                            u32::MAX
                        } else {
                            (1u32 << width) - 1
                        };
                        field.checked_shl(offset).unwrap_or(0)
                    })
                }
                "s_and_b32" => ops.iter().skip(1).find_map(|t| literal(t)),
                "s_lshr_b32" if covers(ops[1]) => ops
                    .get(2)
                    .and_then(|t| literal(t))
                    .map(|n| u32::MAX << (n & 31)),
                _ => None,
            }
        };
        if let Some(bits) = bits {
            if bits & !TG_SIZE_FILLED != 0 {
                return Some(format!(
                    "TG_SIZE bits 0x{:08x} read, 0x{:08x} not filled ({} {})",
                    bits,
                    bits & !TG_SIZE_FILLED,
                    line.op,
                    line.operands.trim()
                ));
            }
        }
        if ops.first().is_some_and(|t| covers(t))
            && !line.op.starts_with("s_cmp")
            && !line.op.starts_with("s_bitcmp")
        {
            return None;
        }
    }
    None
}
