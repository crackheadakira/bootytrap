mod buffer;
pub mod bvh;
pub mod compute;
mod emulate;
mod format;
mod format_tables;
mod geometry;
mod global;
mod image;
mod insn;
pub(crate) mod joins;
mod known;
mod lds;
mod mesh;
mod pixel;
mod rdna;
mod valu16;
mod valu_rare;
mod vertex;
mod wave;

use crate::cfg_structure::Item;
use crate::spirv::builder::{Id, Module};
use crate::spirv::enums::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, FunctionControl, LoopControl,
    MemoryModel, Op, SelectionControl, StorageClass,
};
use crate::structurize::{Graph, Merge, Term};

const PC_END: u32 = u32::MAX;

/// A module and what its emission used, for the index entry
pub struct Emitted {
    pub words: Vec<u32>,
    pub info: Info,
}

#[derive(Default, Clone, Debug)]
pub struct Info {
    /// "straight line", "structured" (natural constructs) or "dispatch loop" (the block-number form)
    pub control_flow: &'static str,
    pub uses_code_base: bool,
    /// LDS words the module declares (0 without LDS)
    pub lds_dwords: u32,
    /// Pixel: render targets written and attribute locations read; vertex: the params exported
    pub outputs: Vec<u32>,
    pub inputs: Vec<u32>,
    /// Pixel: the system values the entry seeds (FragCoord components, "front", "bary_i", "bary_j")
    pub ps_system_inputs: Vec<String>,
    pub writes_depth: bool,
    /// Vertex: the clip and cull distances written, when any are
    pub clip: Option<u32>,
    pub cull: Option<u32>,
    /// Mesh: the params exported
    pub params: Vec<u32>,
    /// --wave64-emulate made it exact on any subgroup size
    pub emulated: bool,
    pub rdna_profile: bool,
    /// Device features of the shader clocks it reads
    pub clocks: Vec<&'static str>,
    /// Lanes past the thread counts in push dwords 36..38 return at entry: a DispatchX with USE_THREAD_DIMENSIONS runs
    /// its last groups partial
    pub thread_limit: bool,
    /// Why the program is in the block-number form (control_flow "dispatch loop"): "violations" (edges the
    /// structurizer left, in dispatch_edges), "validator" (spirv-val refused the natural form), "several-exits" or
    /// "console-region"
    pub dispatch_reason: Option<&'static str>,
    /// With "violations": the edges left as (selection header, edge source, edge target) in the structurizer's
    /// graph numbering, the first 16
    pub dispatch_edges: Vec<(usize, usize, usize)>,
}

// How v_fma_* round once: GLSL Fma (a driver may round twice), OpFmaKHR (VK_KHR_shader_fma) or emulated from
// single-rounded f32 operations (tools/rdna2spirv.py --fma)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fma {
    Glsl,
    Khr,
    Exact,
}

thread_local! {
    static RDNA_PROFILE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
static DEFAULT_RDNA_PROFILE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub fn set_default_rdna_profile(on: bool) {
    DEFAULT_RDNA_PROFILE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn with_rdna_profile<T>(on: bool, f: impl FnOnce() -> T) -> T {
    RDNA_PROFILE.with(|profile| {
        struct Restore<'a>(&'a std::cell::Cell<Option<bool>>, Option<bool>);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        let _restore = Restore(profile, profile.replace(Some(on)));
        f()
    })
}

fn rdna_profile() -> bool {
    RDNA_PROFILE.with(|profile| {
        profile
            .get()
            .unwrap_or_else(|| DEFAULT_RDNA_PROFILE.load(std::sync::atomic::Ordering::Relaxed))
    })
}

static BVH_NATIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// --bvh-native: image_bvh(64)_intersect_ray as one call of the Bootytrap.AMD set, which a patched RADV runs as the
/// hardware instruction (bvh.rs), instead of the emulation over buffer reads
pub fn set_bvh_native(on: bool) {
    BVH_NATIVE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn bvh_native() -> bool {
    BVH_NATIVE.load(std::sync::atomic::Ordering::Relaxed)
}

static MS_WORKGROUP_INDEX: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// --ms-workgroup-index: the mesh stage's linear group index as Bootytrap.AMD opcode 9 (WorkgroupIndex, a patched
/// RADV's nir load_workgroup_index), instead of WorkgroupId, which RADV makes from that index with divisions by
/// NumWorkgroups for the shader to multiply back together (patches/mesa/bootytrap-mesh-index.patch)
pub fn set_ms_workgroup_index(on: bool) {
    MS_WORKGROUP_INDEX.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn ms_workgroup_index() -> bool {
    MS_WORKGROUP_INDEX.load(std::sync::atomic::Ordering::Relaxed)
}

static NATIVE_BUFFERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// --native-buffers: MUBUF/MTBUF loads and stores and s_buffer_load run as the hardware instructions on the console's
/// V# (its base moved by heap_base), through Bootytrap.AMD opcodes 4-8 of a patched RADV: bounds, stride, swizzle and
/// format conversion by the hardware instead of emulated (buffer.rs native_*)
pub fn set_native_buffers(on: bool) {
    NATIVE_BUFFERS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn native_buffers() -> bool {
    NATIVE_BUFFERS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Console ops the host's own instruction computes exactly on RDNA2 under the same MODE, emitted as the plain SPIR-V
/// op instead of the lowering that rebuilds the console's result on any GPU. Chosen per GPU and driver by
/// tools/native_calibrate.py (bit-for-bit against the exact lowering), or by --native-f16 / --native-float.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Native {
    /// v_fma_f16 / v_fmac_f16 as an f16 Fma
    F16Fma = 1,
    /// f16 <-> f32 (round to nearest even) as FConvert: every f16 and mixed op reads and writes its halves so
    F16Convert = 2,
    /// v_fract / v_floor / v_ceil_f32 as the GLSL op
    FloatRound = 4,
    /// v_cvt_u32 / i32_f32 as ConvertFToU / ConvertFToS (saturating, NaN 0 in the hardware)
    FloatToInt = 8,
    /// v_min / v_max / v_max3 / v_min3_f32 as NMin / NMax without the NaN selects
    FloatMinmax = 16,
    /// the clamp bit as NClamp(x, 0, 1): NIR fsat, which DX10_CLAMP (RADV's default) runs as the VOP3 clamp, NaN to +0
    FloatClamp = 32,
    /// v_mbcnt_lo / hi with a scalar mask as an exclusive ballot bit count (RADV's v_mbcnt), not a lane mask built
    /// from the lane index
    LaneCount = 64,
    /// a cross-lane read whose source lane is a fixed bitwise pattern of the lane (DPP, v_permlane(x)16 with constant
    /// selects) as ShuffleXor or SPV_AMD_shader_ballot's masked swizzle, which RADV runs as DPP or a swizzle instead
    /// of a shuffle by index (a readlane loop on a wave64)
    LanePattern = 128,
    /// v_cvt_pkrtz_f16_f32 as PackHalf2x16, which RADV lowers to the same round-toward-zero instruction
    /// (pack_half_2x16_rtz_split); two constant operands still fold in the translator, NIR's folding rounds to nearest
    F16Pack = 256,
}

pub const NATIVE_NAMES: [(&str, Native); 9] = [
    ("f16_fma", Native::F16Fma),
    ("f16_convert", Native::F16Convert),
    ("float_round", Native::FloatRound),
    ("float_to_int", Native::FloatToInt),
    ("float_minmax", Native::FloatMinmax),
    ("float_clamp", Native::FloatClamp),
    ("lane_count", Native::LaneCount),
    ("lane_pattern", Native::LanePattern),
    ("f16_pack", Native::F16Pack),
];

static NATIVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub(crate) fn clear_native_ops() {
    NATIVE.store(0, std::sync::atomic::Ordering::Relaxed);
}

pub fn set_native(f: Native, on: bool) {
    if on {
        NATIVE.fetch_or(f as u32, std::sync::atomic::Ordering::Relaxed);
    } else {
        NATIVE.fetch_and(!(f as u32), std::sync::atomic::Ordering::Relaxed);
    }
}

pub fn native(f: Native) -> bool {
    NATIVE.load(std::sync::atomic::Ordering::Relaxed) & f as u32 != 0
}

/// --native-ops a,b,..: exactly these features native (NATIVE_NAMES), the others exact; an unknown name is an error
pub fn set_native_ops(list: &str) -> Result<(), String> {
    NATIVE.store(0, std::sync::atomic::Ordering::Relaxed);
    for name in list.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        let f = NATIVE_NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .ok_or(format!("unknown native op {name}"))?;
        set_native(f.1, true);
    }
    Ok(())
}

/// Whether any f16 lowering is native (the module then declares Float16 and Int16)
pub fn native_f16() -> bool {
    native(Native::F16Fma) || native(Native::F16Convert)
}

static SELECT_GUARDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// --select-guards: every guarded vector write as a select on the lane's EXEC bit, as before; by default a run of
/// guarded plain vector instructions is one structured if on that bit (compute.rs guarded_run), so the host masks the
/// lanes as the console's EXEC did and only the registers the run leaves changed are merged
pub fn set_select_guards(on: bool) {
    SELECT_GUARDS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn select_guards() -> bool {
    SELECT_GUARDS.load(std::sync::atomic::Ordering::Relaxed)
}

static ARITH_LANE_BITS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// --arith-lane-bits: a lane's bit of an SGPR mask (EXEC, VCC, saved masks) by lane < 32 ? lo : hi, shift and
/// compare, as before; by default it is OpGroupNonUniformInverseBallot, which ACO turns into the mask register itself
pub fn set_arith_lane_bits(on: bool) {
    ARITH_LANE_BITS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn arith_lane_bits() -> bool {
    ARITH_LANE_BITS.load(std::sync::atomic::Ordering::Relaxed)
}

static RAW_DESCRIPTORS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// --raw-descriptors: image and sampler descriptors are the console's T#/S# words themselves, handed to a patched
/// RADV as the descriptor (Bootytrap.AMD ImageDescriptor/SamplerDescriptor); the runtime writes RADV's hardware
/// descriptors into the game's heap, so no lookup table, no view tags and one view class
pub fn set_raw_descriptors(on: bool) {
    RAW_DESCRIPTORS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn raw_descriptors() -> bool {
    RAW_DESCRIPTORS.load(std::sync::atomic::Ordering::Relaxed)
}

static EMULATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// --wave64-emulate: wave64 compute and mesh programs exact on any subgroup size (emulate.rs)
pub fn set_emulate_wave64(on: bool) {
    EMULATE.store(on, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    static FORCE_NUMBERED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The block-number form even where natural constructs would do: for a module whose natural form spirv-val refuses
/// (rdna2spirv2 emits it again so), as the structurizer's check passes some shapes the validator does not
pub fn set_force_numbered(on: bool) {
    FORCE_NUMBERED.with(|f| f.set(on));
}

pub fn emulate_wave64() -> bool {
    EMULATE.load(std::sync::atomic::Ordering::Relaxed)
}

static FMA: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub fn set_fma(mode: Fma) {
    FMA.store(mode as u8, std::sync::atomic::Ordering::Relaxed);
}

pub fn fma_mode() -> Fma {
    match FMA.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Fma::Khr,
        2 => Fma::Exact,
        _ => Fma::Glsl,
    }
}

/// A compute program's module: decoded and structured by victory-shader, emitted with natural constructs where they
/// express the per-lane graph and the block-number form otherwise
pub fn translate(src: &crate::front::Source) -> Result<Emitted, String> {
    let (program, s) = build(src)?;
    translate_built(src, &program, &s)
}

/// The program decoded into victory-shader's IR and structured
pub fn build(
    src: &crate::front::Source,
) -> Result<
    (
        victory_shader::ir::Program,
        victory_shader::structure::Structured,
    ),
    String,
> {
    let built =
        std::panic::catch_unwind(|| victory_shader::range::build(&src.code, src.wave64, src.vgprs));
    let (program, structured) = match built {
        Ok(Ok(x)) => x,
        Ok(Err(e)) => return Err(format!("ir: {e}")),
        Err(_) => return Err("ir: panic".into()),
    };
    let s = structured.map_err(|e| format!("structure: {e}"))?;
    Ok((program, s))
}

pub fn translate_built(
    src: &crate::front::Source,
    program: &victory_shader::ir::Program,
    s: &victory_shader::structure::Structured,
) -> Result<Emitted, String> {
    // RDNA2SPIRV_CONSOLE=1: console mode for every program; =region: around every section, whether every lane
    // reaches it or not; both to check the modes on the GPU tests
    match std::env::var("RDNA2SPIRV_CONSOLE").as_deref() {
        Ok("region") => {
            let targets = section_blocks(program, s, true);
            return console(src, program, s, &console_regions(program, s, &targets));
        }
        Ok(_) => return console(src, program, s, &vec![true; program.blocks.len()]),
        Err(_) => {}
    }
    // --wave64-emulate: the console form as a flat dispatch, no structure needed (emulate.rs)
    if emulate_wave64() && src.wave64 && (src.cs.is_some() || src.ms.is_some()) {
        use victory_shader::ir::Exit;
        let terms: Vec<Term> = program
            .blocks
            .iter()
            .map(|b| match b.exit {
                Exit::Jump(t) => Ok(Term::Jump(t)),
                Exit::Branch { taken, not_taken } if taken == not_taken => Ok(Term::Jump(taken)),
                Exit::Branch { taken, not_taken } => Ok(Term::Branch(taken, not_taken)),
                Exit::End => Ok(Term::Return),
                Exit::Indirect => Err("indirect branch (s_setpc)".to_string()),
            })
            .collect::<Result<_, _>>()?;
        let all = vec![true; program.blocks.len()];
        return compute::compute_module(src, program, s, None, Some((&terms, &[])), &all);
    }
    let lane = (|| {
        let sizes: Vec<usize> = program.blocks.iter().map(|b| b.insts.len()).collect();
        let g = crate::structurize::structurize_with_copies(
            program.blocks.len(),
            s,
            &sizes,
            &joins::path_joins(program, s),
        )?;
        let bad = crate::structurize::violations(&g);
        let forced = FORCE_NUMBERED.with(|f| f.get());
        let mut reason = if forced { "validator" } else { "violations" };
        if !forced && bad.is_empty() {
            // A mesh program or a POPS interlock needs its one exit, which the block-number form has
            match compute::compute_module(src, program, s, Some(&g), None, &[]) {
                Err(e) if e.contains("several exits") => reason = "several-exits",
                r => return r,
            }
        }
        let terms = crate::structurize::lane_terms(program.blocks.len(), s)?;
        let succ: Vec<Vec<usize>> = terms.iter().map(|x| x.succ()).collect();
        let items = crate::cfg_structure::structure(&succ).ok_or("irreducible")?;
        compute::compute_module(src, program, s, None, Some((&terms, &items)), &[]).map(|mut e| {
            e.info.dispatch_reason = Some(reason);
            if reason == "violations" {
                e.info.dispatch_edges = bad.iter().take(16).copied().collect();
            }
            e
        })
    })();
    match lane {
        // A whole-wave section the per-lane form can't express: the console wave's own control flow around it
        Err(e) if e.contains("wave-section:") => {
            let regions = console_regions(program, s, &section_blocks(program, s, false));
            if std::env::var_os("RDNA2SPIRV_DEBUG_REGION").is_some() {
                let k = regions.iter().filter(|&&r| r).count();
                eprintln!(
                    "{}: console region {k} of {} blocks",
                    src.name,
                    regions.len()
                );
            }
            console(src, program, s, &regions)
                .or_else(|r| {
                    if std::env::var_os("RDNA2SPIRV_DEBUG_REGION").is_some() {
                        eprintln!("{}: region failed: {r}", src.name);
                    }
                    console(src, program, s, &vec![true; program.blocks.len()])
                })
                .map(|mut m| {
                    m.info.dispatch_reason = Some("console-region");
                    m
                })
                .map_err(|c| format!("{e}; console: {c}"))
        }
        r => r,
    }
}

// The blocks to run as the console wave: for each block with a whole-wave section that not every lane reaches, the
// region from the nearest dominator every lane reaches to its immediate post-dominator, single entry and exit on the
// console's graph (widened up the dominator tree until it is; at worst the whole program)
// Blocks with a whole-wave section the per-lane form can't take (`every`: whether every lane reaches them or not)
fn section_blocks(
    program: &victory_shader::ir::Program,
    s: &victory_shader::structure::Structured,
    every: bool,
) -> Vec<bool> {
    let whole = compute::whole_wave(program, s);
    (0..program.blocks.len())
        .map(|b| {
            (!whole[b] || every) && !victory_shader::emit::wave::sections(program, b).is_empty()
        })
        .collect()
}

fn console_regions(
    program: &victory_shader::ir::Program,
    s: &victory_shader::structure::Structured,
    targets: &[bool],
) -> Vec<bool> {
    let n = program.blocks.len();
    let succ: Vec<Vec<usize>> = program.blocks.iter().map(|b| b.exit.successors()).collect();
    let mut preds = vec![Vec::new(); n + 1];
    for (b, ss) in succ.iter().enumerate() {
        if ss.is_empty() {
            preds[n].push(b);
        }
        for &t in ss {
            preds[t].push(b);
        }
    }
    // the reversed graph from a virtual exit n
    let rev: Vec<Vec<usize>> = preds.clone();
    let (idom, _) = crate::structurize::dominators(&succ, 0);
    let (ipdom, _) = crate::structurize::dominators(&rev, n);
    let whole = compute::whole_wave(program, s);
    let mut mask = vec![false; n];
    for b in 0..n {
        if !targets[b] {
            continue;
        }
        let mut d = b;
        loop {
            while !whole[d] {
                match idom[d] {
                    Some(up) if up != d => d = up,
                    _ => break,
                }
            }
            // the nearest post-dominator of d that also post-dominates b: b can come after d's own
            let mut after_b = vec![false; n + 1];
            let mut x = b;
            while let Some(up) = ipdom[x].filter(|&u| u != x) {
                after_b[up] = true;
                x = up;
                if up == n {
                    break;
                }
            }
            after_b[n] = true;
            let mut p = ipdom[d].unwrap_or(n);
            while !after_b[p] {
                p = ipdom[p].filter(|&u| u != p).unwrap_or(n);
            }
            // forward from d, stopping at p
            let mut region = vec![false; n];
            let mut work = vec![d];
            while let Some(x) = work.pop() {
                if x == p || region[x] {
                    continue;
                }
                region[x] = true;
                work.extend(succ[x].iter().copied());
            }
            let sese = (0..n).all(|x| !region[x] || x == d || preds[x].iter().all(|&q| region[q]));
            if sese || d == 0 {
                if sese {
                    for x in 0..n {
                        mask[x] |= region[x];
                    }
                } else {
                    mask.iter_mut().for_each(|m| *m = true);
                }
                break;
            }
            match idom[d] {
                Some(up) if up != d => d = up,
                _ => {
                    mask.iter_mut().for_each(|m| *m = true);
                    break;
                }
            }
        }
    }
    mask
}

// Console terms in the `region` blocks, the per-lane ones elsewhere, structured by block number
fn console(
    src: &crate::front::Source,
    program: &victory_shader::ir::Program,
    s: &victory_shader::structure::Structured,
    region: &[bool],
) -> Result<Emitted, String> {
    use victory_shader::ir::Exit;
    let lane = if region.iter().all(|&r| r) {
        Vec::new()
    } else {
        crate::structurize::lane_terms(program.blocks.len(), s)?
    };
    let terms: Vec<Term> = program
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| {
            if !region[i] {
                return Ok(lane[i].clone());
            }
            match b.exit {
                Exit::Jump(t) => Ok(Term::Jump(t)),
                Exit::Branch { taken, not_taken } if taken == not_taken => Ok(Term::Jump(taken)),
                Exit::Branch { taken, not_taken } => Ok(Term::Branch(taken, not_taken)),
                Exit::End => Ok(Term::Return),
                Exit::Indirect => Err("indirect branch (s_setpc)".to_string()),
            }
        })
        .collect::<Result<_, _>>()?;
    let succ: Vec<Vec<usize>> = terms.iter().map(|x| x.succ()).collect();
    let items = crate::cfg_structure::structure(&succ).ok_or("irreducible")?;
    compute::compute_module(src, program, s, None, Some((&terms, &items)), region)
}

// M1: the structured graph alone, every condition and selector undefined, for spirv-val to judge the structure
pub fn control_flow_module(g: &Graph, local_size: [u32; 3]) -> Vec<u32> {
    let mut m = Module::new();
    m.capability(Capability::Shader);
    m.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = m.void();
    let fty = m.function_type(void);
    let cond = {
        let b = m.bool();
        m.undef(b)
    };
    let selector = {
        let u = m.uint();
        m.undef(u)
    };
    let main = m.id();
    m.entry_point(ExecutionModel::GLCompute, main, "main", &[]);
    m.execution_mode(main, ExecutionMode::LocalSize, &local_size);
    let labels: Vec<Id> = g.nodes.iter().map(|_| m.id()).collect();
    m.emit(
        Op::Function,
        &[void, main, FunctionControl::None.word(), fty],
    );
    for &v in &g.order {
        let n = &g.nodes[v];
        m.emit(Op::Label, &[labels[v]]);
        match n.merge {
            Merge::None => {}
            Merge::Selection(merge) => m.emit(
                Op::SelectionMerge,
                &[labels[merge], SelectionControl::None.word()],
            ),
            Merge::Loop { merge, cont } => m.emit(
                Op::LoopMerge,
                &[labels[merge], labels[cont], LoopControl::None.word()],
            ),
        }
        match &n.term {
            Term::Jump(t) => m.emit(Op::Branch, &[labels[*t]]),
            Term::Branch(a, b) => m.emit(Op::BranchConditional, &[cond, labels[*a], labels[*b]]),
            Term::Switch(arms) => {
                let mut ops = vec![selector, labels[arms[0]]];
                for (i, &a) in arms.iter().enumerate().skip(1) {
                    ops.push(i as u32);
                    ops.push(labels[a]);
                }
                m.emit(Op::Switch, &ops);
            }
            Term::Route { default, cases } => {
                let mut ops = vec![selector, labels[*default]];
                for &(k, t) in cases {
                    ops.push(k);
                    ops.push(labels[t]);
                }
                m.emit(Op::Switch, &ops);
            }
            Term::Return => m.emit(Op::Return, &[]),
            Term::Unreachable => m.emit(Op::Unreachable, &[]),
        }
    }
    m.emit(Op::FunctionEnd, &[]);
    m.finish()
}

struct BlockNumbers<'a> {
    m: &'a mut Module,
    terms: &'a [Term],
    pc: Id,
    uint: Id,
    bool_ty: Id,
    cond: Id,
}

impl BlockNumbers<'_> {
    fn number(&mut self, b: u32) -> Id {
        self.m.constant(self.uint, b)
    }

    fn pc_is(&mut self, b: usize) -> Id {
        let v = self.m.id();
        self.m.emit(Op::Load, &[self.uint, v, self.pc]);
        let n = self.number(b as u32);
        let c = self.m.id();
        self.m.emit(Op::IEqual, &[self.bool_ty, c, v, n]);
        c
    }

    fn items(&mut self, items: &[Item]) {
        for item in items {
            match item {
                Item::Block(b) => {
                    let next = match &self.terms[*b] {
                        Term::Jump(t) => self.number(*t as u32),
                        Term::Branch(a, c) => {
                            let (a, c) = (self.number(*a as u32), self.number(*c as u32));
                            let v = self.m.id();
                            self.m.emit(Op::Select, &[self.uint, v, self.cond, a, c]);
                            v
                        }
                        Term::Switch(_) | Term::Route { .. } => {
                            unreachable!("lane graphs have no dispatch")
                        }
                        Term::Return | Term::Unreachable => self.number(PC_END),
                    };
                    self.m.emit(Op::Store, &[self.pc, next]);
                }
                Item::Guard(b, inner) => {
                    let c = self.pc_is(*b);
                    let (then, merge) = (self.m.id(), self.m.id());
                    self.m
                        .emit(Op::SelectionMerge, &[merge, SelectionControl::None.word()]);
                    self.m.emit(Op::BranchConditional, &[c, then, merge]);
                    self.m.emit(Op::Label, &[then]);
                    self.items(inner);
                    self.m.emit(Op::Branch, &[merge]);
                    self.m.emit(Op::Label, &[merge]);
                }
                Item::Loop(b, inner) => {
                    let (header, body, cont, merge) =
                        (self.m.id(), self.m.id(), self.m.id(), self.m.id());
                    self.m.emit(Op::Branch, &[header]);
                    self.m.emit(Op::Label, &[header]);
                    self.m
                        .emit(Op::LoopMerge, &[merge, cont, LoopControl::None.word()]);
                    self.m.emit(Op::Branch, &[body]);
                    self.m.emit(Op::Label, &[body]);
                    self.items(inner);
                    self.m.emit(Op::Branch, &[cont]);
                    self.m.emit(Op::Label, &[cont]);
                    let c = self.pc_is(*b);
                    self.m.emit(Op::BranchConditional, &[c, header, merge]);
                    self.m.emit(Op::Label, &[merge]);
                }
            }
        }
    }
}

// M1, block-number form (tools/cfg_structure.py): every block stores its successor's number in `pc`, guards and loops
// test it
pub fn block_number_module(terms: &[Term], items: &[Item], local_size: [u32; 3]) -> Vec<u32> {
    let mut m = Module::new();
    m.capability(Capability::Shader);
    m.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = m.void();
    let fty = m.function_type(void);
    let bool_ty = m.bool();
    let cond = m.undef(bool_ty);
    let uint = m.uint();
    let ptr = m.pointer(StorageClass::Function, uint);
    let main = m.id();
    m.entry_point(ExecutionModel::GLCompute, main, "main", &[]);
    m.execution_mode(main, ExecutionMode::LocalSize, &local_size);
    m.emit(
        Op::Function,
        &[void, main, FunctionControl::None.word(), fty],
    );
    let entry = m.id();
    m.emit(Op::Label, &[entry]);
    let pc = m.id();
    m.emit(Op::Variable, &[ptr, pc, StorageClass::Function.word()]);
    let mut e = BlockNumbers {
        m: &mut m,
        terms,
        pc,
        uint,
        bool_ty,
        cond,
    };
    e.items(items);
    m.emit(Op::Return, &[]);
    m.emit(Op::FunctionEnd, &[]);
    m.finish()
}
