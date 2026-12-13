use std::collections::BTreeSet;
use victory_shader::hash::{HashMap, HashSet};

use victory_shader::ir::{self, Reg, Value};
use victory_shader::structure::{Atom, Bool, LaneExit, Structured};

use crate::cfg_structure::Item;
use crate::front::{Cs, Source};
use crate::spirv::builder::{Id, Module};
use crate::spirv::enums::{
    AddressingModel, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel,
    FunctionControl, Glsl, LoopControl, MemoryModel, Op, Scope, SelectionControl, StorageClass,
};
use crate::structurize::{Graph, Merge, Origin, Term};

/// DEBUG address check (Lower::addr_guard): the GPU window's console VAs end near 76 GiB; the debug page is the top of
/// the runtime's arena range (runtime BOOTYTRAP_ADDR_CHECK reserves it)
pub(super) const ADDR_CHECK_LIMIT: u64 = 0x12_f000_0000;
pub(super) const ADDR_CHECK_PAGE: u64 = 0xffbf_0000;

pub(super) const PC_END: u32 = u32::MAX;

/// MODE.FP_ROUND[3:2] as the program last wrote it: 0 nearest even, 3 toward zero
pub const MODE_ROUND: Reg = Reg::S(220);

// Scratch registers of the emitter itself, past every real operand code
const SELECTOR: Reg = Reg::S(250);
// The route nodes' value: the node an edge leaving several selections goes to, + 1
const ROUTE: Reg = Reg::S(252);
// The block this lane ran last, for the console merge of scalar joins
const CAME_FROM: Reg = Reg::S(230);
pub(super) const PC: Reg = Reg::S(251);

pub struct Types {
    pub void: Id,
    pub bool: Id,
    pub uint: Id,
    pub float: Id,
    pub ulong: Id,
    pub v3uint: Id,
    pub v4uint: Id,
}

/// Boolean specialization constant: heap_base's low dword is 0 (the runtime placed its window at a 4 GiB boundary).
/// Every stage reads it; unset, heap_base is used as pushed
pub const HEAP_ALIGNED_SPEC_ID: u32 = 40;

pub struct Lower<'a> {
    pub m: Module,
    pub p: &'a ir::Program,
    pub st: &'a Structured,
    pub cs: Option<&'a Cs>,
    pub wave64: bool,
    pub t: Types,
    pub(super) push: Id,
    wg_id: Id,
    local_id: Id,
    /// A group whose last wave is partial runs padded to whole waves (LocalSize linear): its real thread count
    pad: Option<u32>,
    /// Lanes past a DispatchX's thread counts left at entry (thread_limit_exit): a partial group's wave lacks lanes
    /// the console has
    pub(super) limit_exit: bool,
    lane_id: Id,
    glsl: Option<Id>,
    bootytrap: Option<Id>,
    amd_ballot: Option<Id>,
    heap_base: Option<Id>,
    // heap_base's dwords, loaded beside it in the entry block
    heap_words: Option<(Id, Id)>,
    regs: HashMap<Reg, Id>,
    rdna: Option<super::rdna::ScalarProof>,
    atoms: HashSet<Atom>,
    atom_vars: HashMap<Atom, Id>,

    /// SGPR values spilled with v_writelane and read back by a constant-lane v_readlane, kept in variables
    kept: HashSet<Value>,
    kept_vars: HashMap<Value, Id>,
    cache: HashMap<Reg, Id>,
    atom_cache: HashMap<Atom, Id>,
    bool_cache: HashMap<Bool, Id>,
    /// A lane's bit of a mask's dword values, where the values were read
    bit_cache: HashMap<(Id, Option<Id>), Id>,
    lane: Option<Id>,
    /// A lane's bit by the mask words it was read from (lane_bit)
    pub(super) bit_src: HashMap<Id, (Id, Option<Id>)>,
    pub(super) flushed_f32: (Id, HashMap<Id, Id>),
    /// --wave64-emulate: the exchange state
    pub(super) emu: Option<super::emulate::Emu>,
    /// The clock features s_memtime (shaderSubgroupClock) and s_memrealtime (shaderDeviceClock) need
    pub(super) clocks: BTreeSet<&'static str>,
    /// Whole-subgroup reductions: every invocation holds the total, as every lane does on the console
    pub(super) reduced: HashSet<Id>,
    /// Values made by a wave section's lane sets, by id: how to fold any console lane's set, for a v_readlane of a
    /// lane that may not be running here
    pub(super) lane_set_values: HashMap<Id, super::wave::LaneSets>,
    /// v_cvt_pkrtz_f16_f32 results by id: the two 32-bit sources, which a pipeline exporting 32 bits writes instead
    pub(super) pk_sources: HashMap<Id, (Id, Id)>,

    /// Per-lane compare or carry bits the current instruction produced, by the value it writes
    pub lane_defs: Vec<(Value, Id)>,

    /// Globals beyond the fixed inputs, for the entry point's interface
    pub(super) interface: Vec<Id>,
    caps: HashSet<Capability>,
    pub(super) images: HashMap<super::image::Binding, Id>,
    pub(super) samplers: Option<Id>,
    pub(super) desc_map: Option<Id>,
    /// The read-only physical-buffer view s_load reads through: (pointer to the block, pointer to one word)
    pub(super) smem_view: Option<(Id, Id)>,
    /// Descriptors image instructions read, as the register values of each (8 for a T#, 4 for an S#): an s_load or
    /// s_buffer_load writing exactly one looks it up there, as the console loads it (image.rs desc_fill)
    pub(super) desc_wanted: HashSet<Vec<Value>>,
    /// Those looked up: the variable holding the index
    pub(super) desc_fills: HashMap<Vec<Value>, Id>,
    /// Per loop header block: the scalar loads in its loop to look up once on entry (image.rs desc_hoist_setup)
    pub(super) desc_hoists: HashMap<usize, Vec<(usize, usize)>>,
    /// While a hoisted load runs ahead of its place: the words it loads, by register, instead of writing them
    pub(super) smem_capture: Option<Vec<(u8, Id)>>,
    /// The instruction being lowered's register reads and writes (only kept while desc_slots is in use)
    pub(super) cur_reads: Vec<(Reg, Value)>,
    pub(super) cur_writes: Vec<(Reg, Value)>,
    pub(super) desc_fn: Option<Id>,
    pub(super) fmt_size: Option<Id>,
    pub(super) fmt_desc: Option<Id>,
    pub(super) fmt_load_fn: Option<Id>,
    pub(super) fmt_encode_fn: Option<Id>,

    /// Values written inside a whole-wave section and read outside it
    pub(super) section_out: HashSet<Value>,

    /// The value each register holds, as written in emission order
    reg_value: HashMap<Reg, Value>,
    /// SGPR values that are one constant on every path (known.rs), and the values the instruction being lowered reads
    known: HashMap<Value, u32>,
    reads: HashMap<Reg, Value>,
    pub(super) lds_var: Option<Id>,

    /// The program writes MODE.FP_ROUND: f16 results follow the mode it holds (tools/rdna2spirv.py round_mode)
    pub(super) round_mode: bool,

    /// A DPP instruction's source 0 as read from its lane, and where it writes at all
    /// Blocks every lane reaches together: entered only through uniform branches from the entry
    whole_wave: Vec<bool>,

    /// Per-lane joins of scalar registers merged as the console's wave sees them, and the blocks before them
    console_joins: HashMap<usize, Vec<Reg>>,
    /// EXEC rebuilt at per-lane joins from every lane's own bit (joins.rs exec_joins), by block
    mask_joins: HashMap<usize, Vec<(Value, Reg)>>,
    /// Blocks leaving on a per-lane branch (joins.rs wave_tests): the lanes not on the side the wave took leave its
    /// path (wave_path)
    wave_tests: HashSet<usize>,
    /// Where lanes from different paths meet again (joins.rs path_joins): the flag is settled there
    path_joins: HashSet<usize>,
    /// Per lane, whether it followed the console wave's path since the last join: its scalar copies are the wave's
    on_path: Option<Id>,
    divergent_loops: HashMap<usize, Vec<Reg>>,
    join_preds: HashSet<usize>,

    /// Per block, the console wave's own control flow: every invocation takes the block and branches as the wave
    /// does, vector instructions predicated on the EXEC data, so a whole-wave section there runs as written (where
    /// VIctory's per-lane form can't express one)
    pub(super) console: Vec<bool>,

    /// Blocks every lane reaches in the per-lane form: there a console block keeps VIctory's guards (a vector
    /// instruction with none runs with every lane's EXEC bit set)
    lane_whole: Vec<bool>,

    /// Storage views a coherent (glc) access made Coherent
    pub(super) coherent: HashSet<Id>,

    pub(super) dpp_src0: Option<Id>,
    /// The instruction being lowered is a glc memory load: it misses L0 and L1 (MISS_EVICT), as globallycoherent
    pub(super) coherent_load: bool,
    // waves of a group share buffer memory across s_barrier without LDS: the console runs them in CU mode (one L0),
    // RADV in WGP mode (two L0s), so every buffer load is coherent (Volatile: glc dlc) as one L0 would make it
    pub(super) waves_share_memory: bool,
    pub(super) dpp_write: Option<Id>,
    pub(super) lds_len: Option<u32>,
    // SHADER-309: the declared dwords when a constant offset reaches past them; accesses are bounds-checked
    pub(super) lds_checked: Option<u32>,
    pub(super) lds_ok: HashMap<Id, Id>,
    // a compute program's declared LDS dwords
    pub(super) lds_declared: Option<u32>,

    /// Descriptor lookups made in this block, by their key words
    pub(super) desc_cache: HashMap<[Id; 8], Id>,

    /// FORMAT class tests (uint, sint) by T# word 1
    pub(super) fmt_cache: HashMap<Id, (Id, Id)>,

    /// Selections opened inside one instruction: what was known before, and what the arms wrote
    scopes: Vec<Selection>,
    pub unsupported: BTreeSet<String>,

    /// A wave32 pixel shader: its wave is one 32-lane half of a subgroup that may be 64 wide
    pub(super) half_wave: bool,
    pub(super) frag: Option<super::pixel::Frag>,
    pub(super) vert: Option<super::vertex::Vert>,
    pub(super) geo: Option<super::geometry::Geo>,
    pub(super) mesh: Option<super::mesh::Mesh>,

    /// Function-scope variables beyond the registers, with their initial value
    pub(super) fn_vars: Vec<(Id, Id, Option<Id>)>,
    /// A spill slot per (VGPR, constant lane) that a v_writelane names: its value and whether the last write to the
    /// VGPR was that v_writelane (lane_slots_setup). The console's v_writelane / v_readlane act for the wave whatever
    /// EXEC holds; a cross-lane read from a lane not running here is undefined in SPIR-V
    pub(super) lane_slots: HashMap<(u8, u32), (Id, Id)>,
    pub(super) slot_regs: HashSet<u8>,
    pub(super) in_writelane: bool,
    /// The console byte offset of the instruction being lowered (DEBUG address check)
    pub(super) cur_pc: usize,
    pub(super) uses_code_base: bool,
    pub(super) code_start: u32,
}

pub fn compute_module(
    src: &Source,
    p: &ir::Program,
    st: &Structured,
    natural: Option<&Graph>,
    numbered: Option<(&[Term], &[Item])>,
    console: &[bool],
) -> Result<super::Emitted, String> {
    let cs = src.cs.as_ref();
    if cs.is_none() && src.ps.is_none() && src.vs.is_none() && src.gs.is_none() && src.ms.is_none()
    {
        return Err("not a compute, pixel, vertex or geometry program".into());
    }
    let pixel = src.ps.is_some();
    let graphics = cs.is_none();
    let emulate = super::emulate_wave64()
        && src.wave64
        && (cs.is_some() || src.ms.is_some())
        && numbered.is_some()
        && console.iter().all(|&c| c);
    // Lanes past a DispatchX's thread counts leave at entry; a barrier would wait for them, so programs with one
    // keep running whole groups
    let thread_limit = cs.is_some()
        && !emulate
        && !p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "s_barrier");

    let mut m = Module::new();
    for cap in [
        Capability::Shader,
        Capability::Int64,
        Capability::PhysicalStorageBufferAddresses,
        Capability::SignedZeroInfNanPreserve,
        Capability::DenormPreserve,
        Capability::DenormFlushToZero,
    ] {
        m.capability(cap);
    }
    if !emulate {
        m.capability(Capability::GroupNonUniform);
        m.capability(Capability::GroupNonUniformBallot);
    }
    m.memory_model(
        AddressingModel::PhysicalStorageBuffer64,
        MemoryModel::GLSL450,
    );
    let t = Types {
        void: m.void(),
        bool: m.bool(),
        uint: m.uint(),
        float: m.float(32),
        ulong: m.int(64, false),
        v3uint: 0,
        v4uint: 0,
    };
    let t = Types {
        v3uint: m.vector(t.uint, 3),
        v4uint: m.vector(t.uint, 4),
        ..t
    };
    let push = push_block(&mut m, &t, thread_limit);
    let input = |m: &mut Module, ty: Id, builtin: BuiltIn| {
        let ptr = m.pointer(StorageClass::Input, ty);
        let v = m.global_variable(ptr, StorageClass::Input);
        m.decorate(v, Decoration::BuiltIn, &[builtin.word()]);
        v
    };
    let (wg_id, local_id) = if graphics {
        (0, 0)
    } else {
        (
            input(&mut m, t.v3uint, BuiltIn::WorkgroupId),
            input(&mut m, t.v3uint, BuiltIn::LocalInvocationId),
        )
    };
    // An emulated wave64 program has its lane from LocalInvocationId instead
    let lane_id = if emulate {
        0
    } else {
        input(&mut m, t.uint, BuiltIn::SubgroupLocalInvocationId)
    };
    // The Python translator's names, which the semantic tests feed inputs by
    if lane_id != 0 {
        m.name(lane_id, "sg_lane");
    }
    if pixel {
        m.decorate(lane_id, Decoration::Flat, &[]);
    }
    m.name(push, if graphics { "user_data" } else { "pc" });
    if !graphics {
        m.name(wg_id, "wg_id");
        m.name(local_id, "local_id");
    }
    let mut atoms = HashSet::default();
    let mut note = |b: Bool| {
        for a in st.bools.support(b) {
            if !matches!(a, Atom::Quad(_) | Atom::Constant(_)) {
                atoms.insert(a);
            }
        }
    };
    // Guards, branch conditions and mask operands are read from the mask data at run time (guard_on,
    // branch_condition): a guard over atoms keeps every atom it mentions alive, a lane mask (an SGPR pair) each.
    // Only whole-wave sections lower their masks through the Bools
    use victory_shader::emit::wave::{Shape, Sym};
    for b in 0..p.blocks.len() {
        for sec in victory_shader::emit::wave::sections(p, b).values() {
            let mut masks: Vec<Value> = sec
                .shapes
                .values()
                .filter_map(|sh| match *sh {
                    Shape::Masked(_, m, _)
                    | Shape::Active(_, _, m, _)
                    | Shape::Prefix(_, _, m, _, _) => Some(m),
                    _ => None,
                })
                .collect();
            let syms = sec.lanes.values().flatten().chain(sec.uniform.values());
            masks.extend(syms.filter_map(|s| match *s {
                Sym::Red { mask, .. } => Some(mask),
                _ => None,
            }));
            for m in masks {
                if let Some(&b) = st.masks.get(&m) {
                    note(b);
                }
            }
        }
    }
    // An scc branch on a lane mask's SCC runs per lane on the mask's own bit (branch_condition)
    for (b, block) in p.blocks.iter().enumerate() {
        let scc = block
            .insts
            .last()
            .is_some_and(|i| i.name().starts_with("s_cbranch_scc"));
        if let (true, LaneExit::Branch { when, .. }) = (scc, st.exits[b]) {
            if !st
                .bools
                .support(when)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(_)))
            {
                note(when);
            }
        }
    }
    // a compute program's constant LDS offset past its non-zero allocation (lds::lds_dwords): checked accesses
    let lds_checked = match (&src.ms, cs) {
        (None, Some(c))
            if c.lds_bytes != 0
                && (super::lds::lds_dwords(p, c.lds_bytes).is_none()
                    // the power of two wasting 8 KiB or more of a group's LDS (occupancy), checked accesses instead
                    || super::lds::lds_dwords(p, c.lds_bytes).is_some_and(|n| n * 4 >= c.lds_bytes + 8192)) =>
        {
            Some(c.lds_bytes.div_ceil(4))
        }
        _ => None,
    };
    let mut l = Lower {
        m,
        p,
        st,
        cs,
        wave64: src.wave64,
        t,
        push,
        wg_id,
        local_id,
        // the console runs every wave with all its lanes, the ones past the group's threads with EXEC clear, and
        // whole-wave code (s_or_saveexec -1, v_readlane 63) reads them
        limit_exit: thread_limit,
        pad: cs.filter(|_| !emulate && src.ms.is_none()).and_then(|c| {
            let n: u32 = c.size.iter().product();
            let w = if src.wave64 { 64 } else { 32 };
            (n % w != 0).then_some(n)
        }),
        lane_id,
        glsl: None,
        bootytrap: None,
        amd_ballot: None,
        heap_base: None,
        heap_words: None,
        regs: HashMap::default(),
        rdna: (cs.is_some() && !emulate && super::rdna_profile()).then(Default::default),
        atoms,
        atom_vars: HashMap::default(),
        kept: st.restored.values().copied().collect(),
        kept_vars: HashMap::default(),
        cache: HashMap::default(),
        atom_cache: HashMap::default(),
        bool_cache: HashMap::default(),
        bit_cache: HashMap::default(),
        lane: None,
        lane_defs: Vec::new(),
        interface: Vec::new(),
        caps: HashSet::default(),
        images: HashMap::default(),
        samplers: None,
        desc_map: None,
        smem_view: None,
        desc_wanted: HashSet::default(),
        desc_fills: HashMap::default(),
        desc_hoists: HashMap::default(),
        smem_capture: None,
        cur_reads: Vec::new(),
        cur_writes: Vec::new(),
        desc_fn: None,
        fmt_size: None,
        fmt_desc: None,
        fmt_load_fn: None,
        fmt_encode_fn: None,
        section_out: super::wave::section_out(p, st),
        reg_value: p.inputs.iter().copied().collect(),
        known: super::known::constants(p, &st.restored),
        reads: HashMap::default(),
        lds_var: None,
        dpp_src0: None,
        coherent_load: false,
        waves_share_memory: cs.is_some_and(|c| {
            let wave = if src.wave64 { 64 } else { 32 };
            c.lds_bytes == 0
                && c.size.iter().product::<u32>() > wave
                && p.blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .any(|i| i.name() == "s_barrier")
        }),
        coherent: HashSet::default(),
        lane_whole: whole_wave(p, st),
        whole_wave: whole_wave(p, st)
            .into_iter()
            .enumerate()
            .map(|(b, w)| w || console.get(b) == Some(&true))
            .collect(),
        divergent_loops: super::joins::divergent_loops(p, st),
        console_joins: super::joins::console_joins(p, st)
            .into_iter()
            .filter(|(b, _)| console.get(*b) != Some(&true))
            .collect(),
        mask_joins: super::joins::exec_joins(p, st)
            .into_iter()
            .filter(|(b, _)| console.get(*b) != Some(&true))
            .collect(),
        wave_tests: super::joins::wave_tests(p, st)
            .into_iter()
            .filter(|b| console.get(*b) != Some(&true))
            .collect(),
        path_joins: super::joins::path_joins(p, st)
            .into_iter()
            .filter(|b| console.get(*b) != Some(&true))
            .collect(),
        on_path: None,
        console: (0..p.blocks.len())
            .map(|b| console.get(b) == Some(&true))
            .collect(),
        join_preds: HashSet::default(),
        dpp_write: None,
        round_mode: p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name().starts_with("s_setreg") || i.name() == "s_round_mode"),
        // A mesh program's group-shared size, grown to every constant offset (tools/rdna2spirv.py)
        lds_len: match &src.ms {
            Some(ms) => super::lds::lds_dwords(p, 0).map(|n| {
                let mut n = n;
                while n * 4 < ms.shared && n < 16384 {
                    n *= 2;
                }
                n
            }),
            None => super::lds::lds_dwords(p, cs.map_or(0, |c| c.lds_bytes))
                .or_else(|| lds_checked.map(|n| n + 1)),
        },
        lds_checked,
        lds_ok: HashMap::default(),
        lds_declared: cs
            .filter(|c| src.ms.is_none() && c.lds_bytes != 0)
            .map(|c| c.lds_bytes.div_ceil(4)),
        desc_cache: HashMap::default(),
        fmt_cache: HashMap::default(),
        scopes: Vec::new(),
        unsupported: BTreeSet::new(),
        half_wave: graphics && !src.wave64,
        frag: src.ps.clone().map(|ps| super::pixel::Frag::new(ps, p)),
        vert: src.vs.clone().map(super::vertex::Vert::new),
        geo: src.gs.clone().map(super::geometry::Geo::new),
        mesh: src.ms.clone().map(|ms| super::mesh::Mesh::new(ms, p)),
        fn_vars: Vec::new(),
        lane_slots: HashMap::default(),
        slot_regs: HashSet::default(),
        in_writelane: false,
        cur_pc: 0,
        uses_code_base: false,
        code_start: src.code_start,
        bit_src: HashMap::default(),
        flushed_f32: Default::default(),
        emu: None,
        clocks: BTreeSet::new(),
        reduced: HashSet::default(),
        lane_set_values: HashMap::default(),
        pk_sources: HashMap::default(),
    };
    let preds: Vec<usize> = l
        .console_joins
        .keys()
        .flat_map(|&b| p.blocks[b].preds.iter().copied().filter(move |&q| q < b))
        .collect();
    l.join_preds.extend(preds);
    if std::env::var_os("RDNA2SPIRV_NO_LANE_SLOTS").is_none() {
        l.lane_slots_setup(p);
    }
    if !emulate && !super::raw_descriptors() {
        l.desc_wanted_setup(p);
        l.desc_hoist_setup(p);
    }
    // padding lanes start with EXEC clear: no block runs every lane of the wave just by being reached uniformly
    if l.pad.is_some() {
        l.lane_whole.iter_mut().for_each(|w| *w = false);
        for (b, w) in l.whole_wave.iter_mut().enumerate() {
            *w = l.console.get(b) == Some(&true);
        }
    }
    let main = l.m.id();
    l.m.name(main, "main");
    // The body first, into its own buffer: the entry block declares every variable the body turned out to need
    let saved = std::mem::take(&mut l.m.code);
    let first = l.m.id();
    l.m.emit(Op::Label, &[first]);
    l.new_block();
    if l.mesh.is_some() {
        l.mesh_setup();
    }
    if emulate {
        let (threads, li) = match &src.ms {
            Some(ms) => (ms.size.iter().product(), l.mesh_local_index()),
            None => {
                let c = cs.expect("a compute program");
                let local = l.m.value(Op::Load, l.t.v3uint, &[l.local_id]);
                (c.size.iter().product(), l.linear_local(local))
            }
        };
        l.emu_setup(threads, li, p.blocks.len());
    }
    if thread_limit {
        l.thread_limit_exit();
    }
    l.entry_setup();
    if l.mesh.is_some()
        && natural.is_some_and(|g| g.nodes.iter().filter(|n| n.term == Term::Return).count() > 1)
    {
        return Err("a mesh program with several exits".into());
    }
    if l.frag.as_ref().is_some_and(|f| f.pops) {
        if natural.is_some_and(|g| g.nodes.iter().filter(|n| n.term == Term::Return).count() > 1) {
            return Err("a POPS interlock with several exits".into());
        }
        // The entry block runs once, in uniform control flow
        l.m.emit(Op::BeginInvocationInterlockEXT, &[]);
    }
    match (natural, numbered) {
        (Some(g), _) => l.natural(g)?,
        (None, Some((terms, _))) if l.emu.is_some() => l.emulated(terms),
        (None, Some((terms, items))) => l.numbered(terms, items),
        _ => return Err("no structure".into()),
    }
    if l.frag.is_some() {
        l.pixel_finish();
    }
    if let Some(proof) = &l.rdna {
        let literals: Vec<_> = l.m.literal_ids().collect();
        proof.simplify(&mut l.m.code, literals);
    }
    // Register storage is private to each invocation and only accessed by direct loads and stores.
    l.m.remove_overwritten_stores(l.regs.values().copied());
    let body = std::mem::replace(&mut l.m.code, saved);
    if !l.unsupported.is_empty() {
        return Err(format!(
            "unsupported: {}",
            l.unsupported.iter().cloned().collect::<Vec<_>>().join(" ")
        ));
    }
    let void = l.t.void;
    let fty = l.m.function_type(void);
    l.m.emit(
        Op::Function,
        &[void, main, FunctionControl::None.word(), fty],
    );
    let entry = l.m.id();
    l.m.name(entry, "entry");
    l.m.emit(Op::Label, &[entry]);
    let bool_ptr = l.m.pointer(StorageClass::Function, l.t.bool);
    let uint_ptr = l.m.pointer(StorageClass::Function, l.t.uint);
    let mut vars: Vec<(Id, Id)> = l
        .regs
        .iter()
        .map(|(&r, &v)| (v, if r == Reg::Scc { bool_ptr } else { uint_ptr }))
        .collect();
    vars.extend(l.atom_vars.values().map(|&v| (v, bool_ptr)));
    vars.extend(l.kept_vars.values().map(|&v| (v, uint_ptr)));
    vars.sort_unstable();
    for (v, ptr) in vars {
        l.m.emit(Op::Variable, &[ptr, v, StorageClass::Function.word()]);
    }
    for (v, ptr, init) in std::mem::take(&mut l.fn_vars) {
        let mut ops = vec![ptr, v, StorageClass::Function.word()];
        ops.extend(init);
        l.m.emit(Op::Variable, &ops);
    }
    l.m.emit(Op::Branch, &[first]);
    l.m.code.extend(body);
    l.m.emit(Op::FunctionEnd, &[]);
    if let Some(f) = l.desc_fn {
        l.desc_lookup_function(f);
    }
    if let Some(f) = l.fmt_load_fn {
        l.fmt_load_function(f);
    }
    if let Some(f) = l.fmt_encode_fn {
        l.fmt_encode_function(f);
    }
    let mut interface = vec![l.push];
    if l.lane_id != 0 {
        interface.push(l.lane_id);
    }
    if l.cs.is_some() {
        interface.extend([l.wg_id, l.local_id]);
    }
    interface.extend(l.interface.iter().copied());
    match l.cs {
        Some(cs) => {
            l.m.entry_point(ExecutionModel::GLCompute, main, "main", &interface);
            match l.pad {
                Some(n) => {
                    let w = if l.wave64 { 64 } else { 32 };
                    l.m.execution_mode(main, ExecutionMode::LocalSize, &[n.div_ceil(w) * w, 1, 1]);
                }
                None => l.m.execution_mode(main, ExecutionMode::LocalSize, &cs.size),
            }
        }
        None if l.vert.is_some() => {
            l.m.entry_point(ExecutionModel::Vertex, main, "main", &interface);
        }
        None if l.mesh.is_some() => {
            let ms = l.mesh.as_ref().expect("mesh").facts.clone();
            l.m.entry_point(ExecutionModel::MeshEXT, main, "main", &interface);
            l.m.execution_mode(main, ExecutionMode::LocalSize, &ms.size);
            l.m.execution_mode(main, ExecutionMode::OutputVertices, &[ms.maxv]);
            l.m.execution_mode(main, ExecutionMode::OutputPrimitivesEXT, &[ms.maxp]);
            l.m.execution_mode(main, ExecutionMode::OutputTrianglesEXT, &[]);
        }
        None if l.geo.is_some() => {
            l.need(Capability::Geometry);
            l.m.entry_point(ExecutionModel::Geometry, main, "main", &interface);
            let maxv = l.geo.as_ref().expect("geometry").facts.maxv;
            l.m.execution_mode(main, ExecutionMode::Triangles, &[]);
            l.m.execution_mode(main, ExecutionMode::Invocations, &[1]);
            l.m.execution_mode(main, ExecutionMode::OutputTriangleStrip, &[]);
            l.m.execution_mode(main, ExecutionMode::OutputVertices, &[maxv]);
        }
        None => {
            l.m.entry_point(ExecutionModel::Fragment, main, "main", &interface);
            l.m.execution_mode(main, ExecutionMode::OriginUpperLeft, &[]);
            if l.frag.as_ref().is_some_and(|f| f.pops) {
                l.need(Capability::FragmentShaderPixelInterlockEXT);
                l.m.extension("SPV_EXT_fragment_shader_interlock");
                l.m.execution_mode(main, ExecutionMode::PixelInterlockOrderedEXT, &[]);
            }
            if l.frag.as_ref().is_some_and(|f| f.depth.is_some()) {
                l.m.execution_mode(main, ExecutionMode::DepthReplacing, &[]);
            }
        }
    }
    l.m.execution_mode(main, ExecutionMode::SignedZeroInfNanPreserve, &[32]);
    // RDNA2SPIRV_RECONVERGENCE=1: lanes that leave a loop or branch come back together where the console's wave
    // would, and every lane still running takes part in a subgroup operation. Off by default: ACO then keeps far less
    // in scalar registers (12-09, bvh_skinning CrossCardTree: 28% more code, 34 v_readfirstlane instead of 6), and
    // the loop that needed it, the descriptor waterfall, is one pass now (ir::waterfalls)
    if std::env::var_os("RDNA2SPIRV_RECONVERGENCE").is_some() {
        l.m.extension("SPV_KHR_maximal_reconvergence");
        l.m.execution_mode(main, ExecutionMode::MaximallyReconvergesKHR, &[]);
    }
    // The same for doubles, which Vulkan otherwise lets the driver treat as never NaN, inf or -0 (SHADER-597)
    if l.caps.contains(&Capability::Float64) {
        l.m.execution_mode(main, ExecutionMode::SignedZeroInfNanPreserve, &[64]);
    }
    // f16 denormals kept, as RDNA2 keeps them: a driver may otherwise flush one on its way into f32 (SHADER-526)
    l.m.execution_mode(main, ExecutionMode::DenormPreserve, &[16]);
    // native f16 arithmetic keeps -0, inf and NaN as the console's (the host may otherwise assume none)
    if l.caps.contains(&Capability::Float16) {
        l.m.execution_mode(main, ExecutionMode::SignedZeroInfNanPreserve, &[16]);
    }
    // f32 denormals flushed by the hardware, as the game's MODE has it for every f32 op (denorm32 = 0, measured on
    // gfx1036, docs/design.md): flush_f32 then emits nothing
    if super::insn::ftz32() {
        l.m.execution_mode(main, ExecutionMode::DenormFlushToZero, &[32]);
    }
    let mut info = l.info(p, natural.is_some());
    info.thread_limit = thread_limit;
    Ok(super::Emitted {
        words: l.m.finish(),
        info,
    })
}

// s0..s31, then heap_base and code_base as dword pairs: runtime/vulkan/vulkan_replay.h ShaderUserData; with
// `thread_limit` the thread counts in dwords 36..38 and a pad dword (160 bytes)
fn push_block(m: &mut Module, t: &Types, thread_limit: bool) -> Id {
    // Its own type: the stride decoration must not reach another uint[32] (LDS, a Workgroup array, has none)
    let n32 = m.constant(t.uint, 32);
    let arr = m.array_unique(t.uint, n32);
    m.decorate(arr, Decoration::ArrayStride, &[4]);
    let words = if thread_limit { 8 } else { 4 };
    let mut members = vec![arr];
    members.extend(std::iter::repeat_n(t.uint, words));
    let st = m.struct_type(&members);
    m.decorate(st, Decoration::Block, &[]);
    for i in 0..=words as u32 {
        let off = if i == 0 { 0 } else { 128 + 4 * (i - 1) };
        m.member_decorate(st, i, Decoration::Offset, &[off]);
    }
    let ptr = m.pointer(StorageClass::PushConstant, st);
    m.global_variable(ptr, StorageClass::PushConstant)
}

#[derive(Clone)]
struct Known {
    cache: HashMap<Reg, Id>,
    atom_cache: HashMap<Atom, Id>,
    bool_cache: HashMap<Bool, Id>,
    /// A lane's bit of a mask's dword values, where the values were read
    bit_cache: HashMap<(Id, Option<Id>), Id>,
    lane: Option<Id>,
    desc_cache: HashMap<[Id; 8], Id>,
    fmt_cache: HashMap<Id, (Id, Id)>,
}

struct Selection {
    before: Known,
    regs: HashSet<Reg>,
    atoms: bool,
}

impl Lower<'_> {
    /// A word load's memory operands: Aligned 4, and Volatile for a glc load, which ACO emits glc dlc like the console's
    /// (another workgroup's store, written through to L2, is seen at once)
    /// The read-only block s_load reads through, NonWritable so the driver may read it with scalar loads
    pub(super) fn smem_view(&mut self) -> (Id, Id) {
        if let Some(v) = self.smem_view {
            return v;
        }
        let rt = self.m.runtime_array(self.t.uint, 4);
        let st = self.m.struct_type(&[rt]);
        self.m.decorate(st, Decoration::Block, &[]);
        self.m.member_decorate(st, 0, Decoration::Offset, &[0]);
        self.m.member_decorate(st, 0, Decoration::NonWritable, &[]);
        let block = self.m.pointer(StorageClass::PhysicalStorageBuffer, st);
        let word = self
            .m
            .pointer(StorageClass::PhysicalStorageBuffer, self.t.uint);
        self.smem_view = Some((block, word));
        (block, word)
    }

    pub(super) fn load_access(&self) -> u32 {
        let v = if self.coherent_load || self.waves_share_memory {
            crate::spirv::enums::MemoryAccess::Volatile.word()
        } else {
            0
        };
        crate::spirv::enums::MemoryAccess::Aligned.word() | v
    }

    pub fn new_block(&mut self) {
        self.cache.clear();
        self.atom_cache.clear();
        self.bool_cache.clear();
        self.bit_cache.clear();
        self.lane = None;
        self.desc_cache.clear();
        self.fmt_cache.clear();
    }

    fn known(&self) -> Known {
        Known {
            cache: self.cache.clone(),
            atom_cache: self.atom_cache.clone(),
            bool_cache: self.bool_cache.clone(),
            bit_cache: self.bit_cache.clone(),
            lane: self.lane,
            desc_cache: self.desc_cache.clone(),
            fmt_cache: self.fmt_cache.clone(),
        }
    }

    fn restore(&mut self, k: Known) {
        self.cache = k.cache;
        self.atom_cache = k.atom_cache;
        self.bool_cache = k.bool_cache;
        self.bit_cache = k.bit_cache;
        self.lane = k.lane;
        self.desc_cache = k.desc_cache;
        self.fmt_cache = k.fmt_cache;
    }

    /// A selection inside an instruction: everything known before it stays valid in its arms and after its merge
    /// (it dominates both), except the registers and atoms an arm writes
    pub fn scope_enter(&mut self) {
        let before = self.known();
        self.scopes.push(Selection {
            before,
            regs: HashSet::default(),
            atoms: false,
        });
    }

    /// The start of the next arm: what an earlier arm computed does not dominate it
    pub fn scope_arm(&mut self) {
        let before = self.scopes.last().expect("in a scope").before.clone();
        self.restore(before);
    }

    pub fn scope_exit(&mut self) {
        let sc = self.scopes.pop().expect("in a scope");
        self.restore(sc.before);
        for r in &sc.regs {
            self.cache.remove(r);
        }
        if sc.atoms {
            self.atom_cache.clear();
            self.bool_cache.clear();
        }
        if let Some(outer) = self.scopes.last_mut() {
            outer.regs.extend(sc.regs);
            outer.atoms |= sc.atoms;
        }
    }

    pub fn need(&mut self, cap: Capability) {
        if self.caps.insert(cap) {
            self.m.capability(cap);
            if cap == Capability::Int64ImageEXT {
                self.m.extension("SPV_EXT_shader_image_int64");
            }
            if cap == Capability::FMAKHR {
                self.m.extension("SPV_KHR_fma");
            }
            if cap == Capability::ShaderClockKHR {
                self.m.extension("SPV_KHR_shader_clock");
            }
        }
    }

    /// A double constant by its bits
    pub fn dk(&mut self, bits: u64) -> Id {
        let t = self.f64_type();
        self.m.constant64(t, bits)
    }

    /// The double type, with the Float64 capability it needs
    pub fn f64_type(&mut self) -> Id {
        self.need(Capability::Float64);
        self.m.float(64)
    }

    pub fn u(&mut self, k: u32) -> Id {
        self.m.constant(self.t.uint, k)
    }

    pub fn ul(&mut self, k: u64) -> Id {
        self.m.constant64(self.t.ulong, k)
    }

    pub fn fk(&mut self, k: f32) -> Id {
        self.m.constant(self.t.float, k.to_bits())
    }

    pub fn bk(&mut self, k: bool) -> Id {
        self.m.constant_bool(k)
    }

    pub fn op(&mut self, opcode: Op, ty: Id, args: &[Id]) -> Id {
        self.m.value(opcode, ty, args)
    }

    pub fn uop(&mut self, opcode: Op, args: &[Id]) -> Id {
        if let Some(x) = self.fold_u(opcode, args) {
            return x;
        }
        self.m.value(opcode, self.t.uint, args)
    }

    // A uint operation with constant operands, or with a constant that leaves the other operand as it is: its result
    // without an instruction (NIR folds them too, but each one costs it time)
    fn fold_u(&mut self, opcode: Op, args: &[Id]) -> Option<Id> {
        let [a, b] = *args else { return None };
        let k = |l: &Self, x: Id| l.m.typed_constant(x).filter(|c| c.0 == l.t.uint).map(|c| c.1);
        let (ka, kb) = (k(self, a), k(self, b));
        if let (Some(x), Some(y)) = (ka, kb) {
            let r = match opcode {
                Op::IAdd => x.wrapping_add(y),
                Op::ISub => x.wrapping_sub(y),
                Op::IMul => x.wrapping_mul(y),
                Op::BitwiseAnd => x & y,
                Op::BitwiseOr => x | y,
                Op::BitwiseXor => x ^ y,
                Op::ShiftLeftLogical if y < 32 => x << y,
                Op::ShiftRightLogical if y < 32 => x >> y,
                _ => return None,
            };
            return Some(self.u(r));
        }
        match (opcode, ka, kb) {
            (Op::IAdd | Op::BitwiseOr | Op::BitwiseXor, Some(0), _) => Some(b),
            (Op::IAdd | Op::ISub | Op::BitwiseOr | Op::BitwiseXor, _, Some(0)) => Some(a),
            (Op::ShiftLeftLogical | Op::ShiftRightLogical | Op::ShiftRightArithmetic, _, Some(0)) => Some(a),
            (Op::BitwiseAnd, Some(u32::MAX), _) | (Op::IMul, Some(1), _) => Some(b),
            (Op::BitwiseAnd, _, Some(u32::MAX)) | (Op::IMul, _, Some(1)) => Some(a),
            (Op::BitwiseAnd | Op::IMul, Some(0), _) | (Op::BitwiseAnd | Op::IMul, _, Some(0)) => Some(self.u(0)),
            _ => None,
        }
    }

    pub fn bop(&mut self, opcode: Op, args: &[Id]) -> Id {
        let k = |l: &Self, x: Id| l.m.bool_value(x);
        match (opcode, args) {
            (Op::LogicalAnd, &[a, b]) => match (k(self, a), k(self, b)) {
                (Some(true), _) => return b,
                (_, Some(true)) => return a,
                (Some(false), _) | (_, Some(false)) => return self.bk(false),
                _ => {}
            },
            (Op::LogicalOr, &[a, b]) => match (k(self, a), k(self, b)) {
                (Some(false), _) => return b,
                (_, Some(false)) => return a,
                (Some(true), _) | (_, Some(true)) => return self.bk(true),
                _ => {}
            },
            (Op::LogicalNot, &[a]) => {
                if let Some(v) = k(self, a) {
                    return self.bk(!v);
                }
            }
            _ => {}
        }
        self.m.value(opcode, self.t.bool, args)
    }

    pub fn fop(&mut self, opcode: Op, args: &[Id]) -> Id {
        self.m.value(opcode, self.t.float, args)
    }

    pub fn ext(&mut self, ty: Id, inst: Glsl, args: &[Id]) -> Id {
        let set = match self.glsl {
            Some(s) => s,
            None => {
                let s = self.m.ext_inst_import("GLSL.std.450");
                self.glsl = Some(s);
                s
            }
        };
        self.m.glsl_value(ty, set, inst, args)
    }

    /// The Bootytrap.AMD extended instruction set (bvh.rs), imported on first use
    pub fn bootytrap_set(&mut self) -> Id {
        match self.bootytrap {
            Some(s) => s,
            None => {
                let s = self.m.ext_inst_import(super::bvh::BOOTYTRAP_SET);
                self.bootytrap = Some(s);
                s
            }
        }
    }

    pub fn select_u(&mut self, c: Id, a: Id, b: Id) -> Id {
        match self.m.bool_value(c) {
            Some(true) => return a,
            Some(false) => return b,
            None if a == b => return a,
            None => {}
        }
        self.m.value(Op::Select, self.t.uint, &[c, a, b])
    }

    pub fn ne0(&mut self, x: Id) -> Id {
        let z = self.u(0);
        self.bop(Op::INotEqual, &[x, z])
    }

    pub fn b2u(&mut self, b: Id) -> Id {
        let (one, zero) = (self.u(1), self.u(0));
        self.select_u(b, one, zero)
    }

    pub fn tof(&mut self, x: Id) -> Id {
        self.m.bitcast(self.t.uint, self.t.float, x)
    }

    pub fn tou(&mut self, x: Id) -> Id {
        self.m.bitcast(self.t.float, self.t.uint, x)
    }

    fn reg_var(&mut self, r: Reg) -> Id {
        if let Some(&v) = self.regs.get(&r) {
            return v;
        }
        let v = self.m.id();
        self.regs.insert(r, v);
        v
    }

    pub fn get(&mut self, r: Reg) -> Id {
        if matches!(r, Reg::S(c) if super::insn::known_scalar(c))
            && let Some(k) = self.reads.get(&r).and_then(|v| self.known.get(v))
        {
            return self.u(*k);
        }
        if let Some(&x) = self.cache.get(&r) {
            return x;
        }
        let var = self.reg_var(r);
        let ty = if r == Reg::Scc {
            self.t.bool
        } else {
            self.t.uint
        };
        let mut x = self.m.value(Op::Load, ty, &[var]);
        // A scalar register the same in every lane that reads it (VIctory's join rules): the compiler is told so,
        // or a per-lane join makes it treat everything computed from it as vector work
        // (machine and parked scalars; not the emitter's own values from code 200 up: a CAS loop's per-lane value read
        // as lane 0's never let the other lanes through, hang1's CalculateMortonCodes)
        if self.emu.is_none() && (matches!(r, Reg::Scc) || matches!(r, Reg::S(c) if super::insn::program_scalar(c))) {
            let load = x;
            x = self.first_lane_value(ty, load);
            if let Some(proof) = &mut self.rdna {
                proof.reloads.insert(x, (var, load));
            }
        }
        self.cache.insert(r, x);
        x
    }

    /// Drop a register's cached value: the next read loads it again (a loop changes it behind the cache)
    pub fn forget(&mut self, r: Reg) {
        self.cache.remove(&r);
    }

    pub fn set(&mut self, r: Reg, x: Id) {
        // any other write to a spill VGPR: its slots no longer hold what the lane does
        if let Reg::V(v) = r
            && !self.in_writelane
            && self.slot_regs.contains(&v)
        {
            let no = self.m.constant_bool(false);
            let valid: Vec<Id> = self.lane_slots.iter().filter(|((rr, _), _)| *rr == v).map(|(_, &(_, ok))| ok).collect();
            for ok in valid {
                self.m.emit(Op::Store, &[ok, no]);
            }
        }
        let var = self.reg_var(r);
        self.m.emit(Op::Store, &[var, x]);
        self.cache.insert(r, x);
        if let Some(sc) = self.scopes.last_mut() {
            sc.regs.insert(r);
        }
    }

    // A value a Bool refers to, kept in a variable of its own: the register may be overwritten before the use
    fn def_atom(&mut self, a: Atom, x: Id) {
        let var = self.atom_var(a);
        self.m.emit(Op::Store, &[var, x]);
        self.atom_cache.insert(a, x);
        if let Some(sc) = self.scopes.last_mut() {
            sc.atoms = true;
        }
    }

    fn atom_var(&mut self, a: Atom) -> Id {
        if let Some(&v) = self.atom_vars.get(&a) {
            return v;
        }
        let v = self.m.id();
        self.atom_vars.insert(a, v);
        v
    }

    fn load_atom(&mut self, a: Atom) -> Option<Id> {
        if let Some(&x) = self.atom_cache.get(&a) {
            return Some(x);
        }
        let var = *self.atom_vars.get(&a)?;
        let x = self.m.value(Op::Load, self.t.bool, &[var]);
        self.atom_cache.insert(a, x);
        Some(x)
    }

    /// The lane in the program's wave: a wave32 pixel shader may run in either half of a 64-wide subgroup
    pub fn lane_index(&mut self) -> Id {
        if let Some(e) = &self.emu {
            return e.lane;
        }
        if let Some(l) = self.lane {
            return l;
        }
        let mut l = self.m.value(Op::Load, self.t.uint, &[self.lane_id]);
        if self.half_wave {
            let k31 = self.u(31);
            l = self.uop(Op::BitwiseAnd, &[l, k31]);
        }
        self.lane = Some(l);
        l
    }

    // Bit 5 of the subgroup lane: which 32-lane half this wave32 pixel wave is
    fn half_base(&mut self) -> Id {
        let sg = self.m.value(Op::Load, self.t.uint, &[self.lane_id]);
        let k32 = self.u(32);
        self.uop(Op::BitwiseAnd, &[sg, k32])
    }

    /// `x` from lane `lane` of the program's wave
    pub fn shuffle(&mut self, ty: Id, x: Id, lane: Id) -> Id {
        if self.emu.is_some() {
            return self.emu_shuffle_typed(ty, x, lane);
        }
        let lane = if self.half_wave {
            let base = self.half_base();
            let k31 = self.u(31);
            let l = self.uop(Op::BitwiseAnd, &[lane, k31]);
            self.uop(Op::BitwiseOr, &[base, l])
        } else {
            lane
        };
        self.need(Capability::GroupNonUniformShuffle);
        let scope = self.u(Scope::Subgroup.word());
        self.m
            .value(Op::GroupNonUniformShuffle, ty, &[scope, x, lane])
    }

    /// `x` from lane ((lane & and) | or) ^ xor of each 32-lane group (lane_pattern): ShuffleXor when only the xor is
    /// set, else SPV_AMD_shader_ballot's SwizzleInvocationsMaskedAMD
    pub fn lane_pattern(&mut self, x: Id, (and, or, xor): (u32, u32, u32)) -> Id {
        let scope = self.u(Scope::Subgroup.word());
        if and == 31 && or == 0 {
            if xor == 0 {
                return x;
            }
            self.need(Capability::GroupNonUniformShuffle);
            let k = self.u(xor);
            return self.m.value(Op::GroupNonUniformShuffleXor, self.t.uint, &[scope, x, k]);
        }
        let set = match self.amd_ballot {
            Some(s) => s,
            None => {
                self.m.extension("SPV_AMD_shader_ballot");
                let s = self.m.ext_inst_import("SPV_AMD_shader_ballot");
                self.amd_ballot = Some(s);
                s
            }
        };
        let (a, o, k) = (self.u(and), self.u(or), self.u(xor));
        let mask = self.m.constant_composite(self.t.v3uint, &[a, o, k]);
        // SwizzleInvocationsMaskedAMD
        self.op(Op::ExtInst, self.t.uint, &[set, 2, x, mask])
    }

    /// `x` from the lowest running lane of the program's wave
    pub fn first_lane_value(&mut self, ty: Id, x: Id) -> Id {
        if self.emu.is_some() {
            let z = self.u(0);
            return self.emu_shuffle_typed(ty, x, z);
        }
        let scope = self.u(Scope::Subgroup.word());
        if !self.half_wave {
            return self
                .m
                .value(Op::GroupNonUniformBroadcastFirst, ty, &[scope, x]);
        }
        let t = self.bk(true);
        let (lo, _) = self.ballot(t);
        let low = self.ext(self.t.uint, Glsl::FindILsb, &[lo]);
        let z = self.u(0);
        let none = self.bop(Op::IEqual, &[lo, z]);
        let first = self.select_u(none, z, low);
        self.shuffle(ty, x, first)
    }

    /// This lane's bit of the mask `lo`, `hi` (wave64; `lo` alone covers wave32)
    pub fn lane_bit(&mut self, lo: Id, hi: Option<Id>) -> Id {
        if let Some(&b) = self.bit_cache.get(&(lo, hi)) {
            return b;
        }
        let b = self.lane_bit_uncached(lo, hi);
        self.bit_cache.insert((lo, hi), b);
        self.bit_src.insert(b, (lo, hi));
        b
    }

    fn lane_bit_uncached(&mut self, lo: Id, hi: Option<Id>) -> Id {
        // The mask words are SGPRs, the same in every lane of the subgroup, unless two wave32 pixel waves share one
        // (half_wave) or the subgroup is emulated: there the bit is computed per lane
        if self.emu.is_none() && !self.half_wave && !super::arith_lane_bits() {
            let z = self.u(0);
            let words = self.m.value(
                Op::CompositeConstruct,
                self.t.v4uint,
                &[lo, hi.unwrap_or(z), z, z],
            );
            let scope = self.u(Scope::Subgroup.word());
            return self.m.value(
                Op::GroupNonUniformInverseBallot,
                self.t.bool,
                &[scope, words],
            );
        }
        let lane = self.lane_index();
        let word = match hi {
            Some(hi) => {
                let k32 = self.u(32);
                let low = self.bop(Op::ULessThan, &[lane, k32]);
                self.select_u(low, lo, hi)
            }
            None => lo,
        };
        let k31 = self.u(31);
        let sh = self.uop(Op::BitwiseAnd, &[lane, k31]);
        let one = self.u(1);
        let bit = self.uop(Op::BitFieldUExtract, &[word, sh, one]);
        self.ne0(bit)
    }

    /// The lanes where `b` holds, as the mask words a VALU compare writes
    pub fn ballot(&mut self, b: Id) -> (Id, Id) {
        if self.emu.is_some() {
            return self.x_ballot(b);
        }
        let scope = self.u(Scope::Subgroup.word());
        let v = self
            .m
            .value(Op::GroupNonUniformBallot, self.t.v4uint, &[scope, b]);
        let lo = self.m.value(Op::CompositeExtract, self.t.uint, &[v, 0]);
        if self.half_wave {
            let hi = self.m.value(Op::CompositeExtract, self.t.uint, &[v, 1]);
            let base = self.half_base();
            let upper = self.ne0(base);
            let word = self.select_u(upper, hi, lo);
            return (word, self.u(0));
        }
        let hi = if self.wave64 {
            self.m.value(Op::CompositeExtract, self.t.uint, &[v, 1])
        } else {
            self.u(0)
        };
        // A lane's bit of these words, read back in this block, is `b` itself: NIR then folds what it knows of `b`
        // (the entry EXEC is ballot(true)), where an inverse ballot of the words would stay opaque
        if !super::arith_lane_bits() {
            let key = (lo, self.wave64.then_some(hi));
            self.bit_cache.entry(key).or_insert(b);
            self.bit_src.entry(b).or_insert(key);
        }
        (lo, hi)
    }

    /// A spilled SGPR value restored by v_readlane
    pub fn kept(&mut self, v: Value) -> Result<Id, ()> {
        if !self.kept.contains(&v) {
            return Err(());
        }
        // made by whichever comes first in emission order, the definition or this read
        let var = *self.kept_vars.entry(v).or_insert_with(|| self.m.id());
        Ok(self.m.value(Op::Load, self.t.uint, &[var]))
    }

    pub fn broadcast(&mut self, x: Id, lane: Id) -> Id {
        if self.emu.is_some() {
            return self.x_shuffle(x, lane);
        }
        if self.half_wave {
            return self.shuffle(self.t.uint, x, lane);
        }
        let scope = self.u(Scope::Subgroup.word());
        self.m
            .value(Op::GroupNonUniformBroadcast, self.t.uint, &[scope, x, lane])
    }

    pub fn broadcast_first(&mut self, x: Id) -> Id {
        self.first_lane_value(self.t.uint, x)
    }

    fn info(&self, p: &ir::Program, natural: bool) -> super::Info {
        let mut i = super::Info {
            control_flow: if self.emu.is_some() {
                "emulated wave64 rounds"
            } else if p.blocks.len() <= 1 {
                "straight line"
            } else if natural {
                "structured"
            } else {
                "dispatch loop"
            },
            uses_code_base: self.uses_code_base,
            lds_dwords: if self.lds_var.is_some() {
                self.lds_len.unwrap_or(0)
            } else {
                0
            } + self.emu.as_ref().map_or(0, |e| e.dwords()),
            emulated: self.emu.is_some(),
            rdna_profile: self.rdna.is_some(),
            clocks: self.clocks.iter().copied().collect(),
            ..Default::default()
        };
        if let Some(f) = &self.frag {
            f.info(&mut i);
        }
        if let Some(v) = &self.vert {
            v.info(&mut i);
        }
        if let Some(m) = &self.mesh {
            m.info(&mut i);
        }
        i
    }

    /// The code base: where the runtime put this program's blob in the console VA window (push dwords 34-35)
    pub fn code_base(&mut self) -> (Id, Id) {
        self.uses_code_base = true;
        let pc_uint = self.m.pointer(StorageClass::PushConstant, self.t.uint);
        let mut w = [0; 2];
        for (k, slot) in w.iter_mut().enumerate() {
            let idx = self.u(3 + k as u32);
            let p = self.m.value(Op::AccessChain, pc_uint, &[self.push, idx]);
            *slot = self.m.value(Op::Load, self.t.uint, &[p]);
        }
        (w[0], w[1])
    }

    pub fn heap_base(&mut self) -> Id {
        self.heap_base.expect("set up in the entry block")
    }

    /// heap_base as its dwords (push words 1 and 2), for 32-bit address arithmetic with a carry
    pub fn heap_base_words(&mut self) -> (Id, Id) {
        if let Some(w) = self.heap_words {
            return w;
        }
        let pc_uint = self.m.pointer(StorageClass::PushConstant, self.t.uint);
        let mut w = [0; 2];
        for (k, slot) in w.iter_mut().enumerate() {
            let idx = self.u(1 + k as u32);
            let p = self.m.value(Op::AccessChain, pc_uint, &[self.push, idx]);
            *slot = self.m.value(Op::Load, self.t.uint, &[p]);
        }
        (w[0], w[1])
    }

    pub fn boolean(&mut self, b: Bool) -> Id {
        if b == Bool::TRUE || b == Bool::FALSE {
            return self.m.constant_bool(b == Bool::TRUE);
        }
        if let Some(&x) = self.bool_cache.get(&b) {
            return x;
        }
        let (atom, lo, hi) = self.st.bools.node(b).expect("not a constant");
        let a = self.atom(atom);
        let x = match (lo, hi) {
            (Bool::FALSE, Bool::TRUE) => a,
            (Bool::TRUE, Bool::FALSE) => self.bop(Op::LogicalNot, &[a]),
            (Bool::FALSE, h) => {
                let h = self.boolean(h);
                self.bop(Op::LogicalAnd, &[a, h])
            }
            (l, Bool::TRUE) => {
                let l = self.boolean(l);
                self.bop(Op::LogicalOr, &[a, l])
            }
            (l, h) => {
                let l = self.boolean(l);
                let h = self.boolean(h);
                self.m.value(Op::Select, self.t.bool, &[a, h, l])
            }
        };
        self.bool_cache.insert(b, x);
        x
    }

    fn atom(&mut self, a: Atom) -> Id {
        match a {
            // "Some lane of the quad is set" is taken as true, as VIctory's DXIL emitter does: the lanes it adds only
            // feed derivatives
            Atom::Quad(_) => self.m.constant_bool(true),
            Atom::Constant(k) => {
                let (lo, hi) = (self.u(k as u32), self.u((k >> 32) as u32));
                let hi = self.wave64.then_some(hi);
                self.lane_bit(lo, hi)
            }
            _ => match self.load_atom(a) {
                Some(x) => x,
                None => {
                    let kind = match a {
                        Atom::Lane(_) => "atom:lane",
                        Atom::Uniform(_) => "atom:uniform",
                        Atom::Phi(_) => "atom:phi",
                        _ => "atom:opaque",
                    };
                    self.unsupported.insert(kind.into());
                    self.m.constant_bool(true)
                }
            },
        }
    }

    // What an atom of value `v` written to `reg` is: SCC itself, or a data word tested
    fn define_atoms(
        &mut self,
        reg: Reg,
        v: Value,
        high: Option<Value>,
        high_word: impl FnOnce(&mut Self) -> Option<Id>,
    ) {
        if self.kept.contains(&v) && reg != Reg::Scc {
            let x = self.get(reg);
            let var = match self.kept_vars.get(&v) {
                Some(&var) => var,
                None => {
                    let var = self.m.id();
                    self.kept_vars.insert(v, var);
                    var
                }
            };
            self.m.emit(Op::Store, &[var, x]);
        }
        if self.atoms.contains(&Atom::Uniform(v)) {
            let x = self.get(reg);
            let x = if reg == Reg::Scc { x } else { self.ne0(x) };
            self.def_atom(Atom::Uniform(v), x);
        }
        if self.atoms.contains(&Atom::Opaque(v)) && reg != Reg::Scc {
            let lo = self.get(reg);
            let _ = high;
            let hi = if self.wave64 { high_word(self) } else { None };
            let bit = self.lane_bit(lo, hi);
            self.def_atom(Atom::Opaque(v), bit);
        }
    }

    // After each instruction: the atoms its results stand for
    pub fn after(&mut self, inst: &ir::Inst) {
        let lane_defs = std::mem::take(&mut self.lane_defs);
        for &(reg, v) in &inst.writes {
            if self.atoms.contains(&Atom::Lane(v)) {
                match lane_defs.iter().find(|d| d.0 == v) {
                    Some(&(_, bit)) => self.def_atom(Atom::Lane(v), bit),
                    None => {
                        self.unsupported.insert(format!("lanebits:{}", inst.name()));
                    }
                }
            }
            let next = pair_next(reg);
            let high = next.and_then(|n| inst.write(n));
            self.define_atoms(reg, v, high, |l| next.map(|n| l.get(n)));
        }
        for &(reg, v) in &inst.writes {
            self.reg_value.insert(reg, v);
        }
        // The high dword of a pair written on its own: an opaque mask the low dword holds takes the new one
        if self.wave64 {
            for &(reg, _) in &inst.writes {
                let Reg::S(c) = reg else { continue };
                if c % 2 == 0 || c > 127 {
                    continue;
                }
                let low = Reg::S(c - 1);
                if inst.write(low).is_some() {
                    continue;
                }
                if let Some(&lo_v) = self.reg_value.get(&low)
                    && self.atoms.contains(&Atom::Opaque(lo_v))
                {
                    let (lo, hi) = (self.get(low), self.get(reg));
                    let bit = self.lane_bit(lo, Some(hi));
                    self.def_atom(Atom::Opaque(lo_v), bit);
                }
            }
        }
    }

    fn block_entry_atoms(&mut self, b: usize) {
        let phis = self.p.blocks[b].phis.clone();
        for ph in &phis {
            let next = pair_next(ph.reg);
            let high = next.and_then(|n| phis.iter().find(|q| q.reg == n).map(|q| q.value));
            self.define_atoms(ph.reg, ph.value, high, |l| next.map(|n| l.get(n)));
        }
        for ph in &phis {
            self.reg_value.insert(ph.reg, ph.value);
        }
    }

    // Compute contract (tools/rdna2spirv.py set-up): user data from the push block, then the enabled workgroup ids,
    // TG_SIZE, and thread ids in v0..v2; EXEC is every launched lane
    fn entry_setup(&mut self) {
        let k = |l: &mut Self, i: u32| l.u(i);
        let pc_uint = self.m.pointer(StorageClass::PushConstant, self.t.uint);
        let words: Vec<Id> = (1..=2)
            .map(|i| {
                let idx = k(self, i);
                let p = self.m.value(Op::AccessChain, pc_uint, &[self.push, idx]);
                self.m.value(Op::Load, self.t.uint, &[p])
            })
            .collect();
        // The runtime's window at a 4 GiB boundary (HEAP_ALIGNED_SPEC_ID set): the low dword is 0, and the driver,
        // specializing, folds away every carry out of it
        let aligned = self.m.spec_constant_false(HEAP_ALIGNED_SPEC_ID);
        let zero = self.u(0);
        let low = self.m.value(Op::Select, self.t.uint, &[aligned, zero, words[0]]);
        let words = [low, words[1]];
        let v2 = self.m.vector(self.t.uint, 2);
        let pair = self
            .m
            .value(Op::CompositeConstruct, v2, &[words[0], words[1]]);
        let base = self.m.value(Op::Bitcast, self.t.ulong, &[pair]);
        self.heap_base = Some(base);
        self.heap_words = Some((words[0], words[1]));
        if !self.join_preds.is_empty() {
            let none = self.u(u32::MAX);
            self.set(CAME_FROM, none);
        }
        if self.round_mode {
            let zero = self.u(0);
            self.set(MODE_ROUND, zero);
        }
        // A graphics stage gets s0..s31 from the push block
        let user = self.cs.map_or(32, |c| c.user_sgprs);
        let tgid = self.cs.map(|c| c.tgid.clone()).unwrap_or_default();
        let (tg_size, tid) = self.cs.map_or((false, None), |c| (c.tg_size, Some(c.tid)));
        let inputs = self.p.inputs.clone();
        let (mut wg, mut local) = (None, None);
        let all = match self.pad_lane() {
            Some(pad) => self.m.value(Op::LogicalNot, self.t.bool, &[pad]),
            None => self.bk(true),
        };
        let (exec_lo, exec_hi) = self.ballot(all);
        for &(reg, value) in &inputs {
            let x = match reg {
                Reg::V(0 | 1) | Reg::S(3) if self.geo.is_some() => self.gs_input(reg),
                Reg::V(5) | Reg::S(3) if self.mesh.is_some() => self.ms_input(reg),
                Reg::S(c) if u32::from(c) < user => {
                    let slot = crate::front::user_push_slot(self.mesh.is_some(), u32::from(c));
                    let (zero, idx) = (self.u(0), self.u(slot));
                    let p = self
                        .m
                        .value(Op::AccessChain, pc_uint, &[self.push, zero, idx]);
                    let value = self.m.value(Op::Load, self.t.uint, &[p]);
                    if let Some(proof) = &mut self.rdna {
                        proof.entry_values.insert(value);
                    }
                    Some(value)
                }
                Reg::S(c) if u32::from(c) >= user && u32::from(c) - user < tgid.len() as u32 => {
                    let w = *wg.get_or_insert_with(|| {
                        self.m.value(Op::Load, self.t.v3uint, &[self.wg_id])
                    });
                    let comp = tgid[(u32::from(c) - user) as usize];
                    Some(self.m.value(Op::CompositeExtract, self.t.uint, &[w, comp]))
                }
                Reg::S(c) if tg_size && u32::from(c) == user + tgid.len() as u32 => {
                    let l = *local.get_or_insert_with(|| self.console_local());
                    Some(self.tg_size(l))
                }
                Reg::V(c) if self.frag.is_some() => self.ps_input(c, value),
                Reg::V(c) if self.vert.is_some() => match self.vs_input(c) {
                    Ok(x) => x,
                    Err(()) => {
                        self.unsupported.insert("fetch-mapping".into());
                        None
                    }
                },
                Reg::V(c) if tid.is_some_and(|t| u32::from(c) <= t) => {
                    let l = *local.get_or_insert_with(|| self.console_local());
                    Some(
                        self.m
                            .value(Op::CompositeExtract, self.t.uint, &[l, u32::from(c)]),
                    )
                }
                Reg::S(ir::EXEC) => Some(exec_lo),
                Reg::S(127) => Some(exec_hi),
                // Read before written: what the console leaves there is no contract, zero (SCC false) is as good
                // as any
                Reg::Scc => Some(self.bk(false)),
                _ => Some(self.u(0)),
            };
            if let Some(x) = x {
                self.set(reg, x);
            }
        }
        for &(reg, value) in &inputs {
            let next = pair_next(reg);
            let high = next.and_then(|n| inputs.iter().find(|i| i.0 == n).map(|i| i.1));
            self.define_atoms(reg, value, high, |l| next.map(|n| l.get(n)));
        }
    }

    // A lane whose global thread id reaches a non-zero count in push dwords 36..38 returns before EXEC is taken from
    // the lanes that run (entry_setup), as the console launches only the threads a DispatchX names
    fn thread_limit_exit(&mut self) {
        let size = self.cs.expect("a compute program").size;
        let pc_uint = self.m.pointer(StorageClass::PushConstant, self.t.uint);
        let wg = self.m.value(Op::Load, self.t.v3uint, &[self.wg_id]);
        let local = self.console_local();
        let mut active = self.bk(true);
        for c in 0..3u32 {
            let member = self.u(5 + c);
            let p = self.m.value(Op::AccessChain, pc_uint, &[self.push, member]);
            let limit = self.m.value(Op::Load, self.t.uint, &[p]);
            let w = self.m.value(Op::CompositeExtract, self.t.uint, &[wg, c]);
            let lo = self.m.value(Op::CompositeExtract, self.t.uint, &[local, c]);
            let k = self.u(size[c as usize]);
            let base = self.uop(Op::IMul, &[w, k]);
            let id = self.uop(Op::IAdd, &[base, lo]);
            let zero = self.u(0);
            let none = self.bop(Op::IEqual, &[limit, zero]);
            let under = self.bop(Op::ULessThan, &[id, limit]);
            let ok = self.bop(Op::LogicalOr, &[none, under]);
            active = self.bop(Op::LogicalAnd, &[active, ok]);
        }
        // padding lanes stay for the whole-wave code; their EXEC bit is clear anyway
        if let Some(pad) = self.pad_lane() {
            active = self.bop(Op::LogicalOr, &[active, pad]);
        }
        let (run, leave) = (self.m.id(), self.m.id());
        self.m.emit(Op::SelectionMerge, &[run, 0]);
        self.m.emit(Op::BranchConditional, &[active, run, leave]);
        self.m.emit(Op::Label, &[leave]);
        self.m.emit(Op::Return, &[]);
        self.m.emit(Op::Label, &[run]);
        self.new_block();
    }

    /// s_get_waveid_in_workgroup: thread i of the group is in wave i / the wave size (compute only)
    pub(super) fn wave_in_group(&mut self) -> Option<Id> {
        let [sx, sy, _] = self.cs?.size;
        let l = self.console_local();
        let x = self.m.value(Op::CompositeExtract, self.t.uint, &[l, 0]);
        let y = self.m.value(Op::CompositeExtract, self.t.uint, &[l, 1]);
        let z = self.m.value(Op::CompositeExtract, self.t.uint, &[l, 2]);
        let (ksx, ksxy) = (self.u(sx), self.u(sx * sy));
        let yx = self.uop(Op::IMul, &[y, ksx]);
        let zxy = self.uop(Op::IMul, &[z, ksxy]);
        let xy = self.uop(Op::IAdd, &[x, yx]);
        let lin = self.uop(Op::IAdd, &[xy, zxy]);
        let sh = self.u(if self.wave64 { 6 } else { 5 });
        Some(self.uop(Op::ShiftRightLogical, &[lin, sh]))
    }

    // TG_SIZE: waves of the group in [5:0], this wave's index in [11:6] and [24:20]
    fn tg_size(&mut self, local: Id) -> Id {
        let [sx, sy, sz] = self.cs.expect("a compute program").size;
        let width = if self.wave64 { 64 } else { 32 };
        let x = self.m.value(Op::CompositeExtract, self.t.uint, &[local, 0]);
        let y = self.m.value(Op::CompositeExtract, self.t.uint, &[local, 1]);
        let z = self.m.value(Op::CompositeExtract, self.t.uint, &[local, 2]);
        let (ksx, ksxy) = (self.u(sx), self.u(sx * sy));
        let yx = self.uop(Op::IMul, &[y, ksx]);
        let zxy = self.uop(Op::IMul, &[z, ksxy]);
        let xy = self.uop(Op::IAdd, &[x, yx]);
        let lin = self.uop(Op::IAdd, &[xy, zxy]);
        let shift = self.u(if width == 64 { 6 } else { 5 });
        let wave = self.uop(Op::ShiftRightLogical, &[lin, shift]);
        let six = self.u(6);
        let index = self.uop(Op::ShiftLeftLogical, &[wave, six]);
        let waves = self.u((sx * sy * sz).div_ceil(width));
        let tg = self.uop(Op::BitwiseOr, &[index, waves]);
        // The wave32 FSPX 9dc4fd9f reads its wave index from [24:20] (s_bfe_u32 0x50014); with [24:20] zero both
        // halves wrote the same LDS slots and read the other half's unwritten ones (sp344 replay, nondeterministic)
        let twenty = self.u(20);
        let hi = self.uop(Op::ShiftLeftLogical, &[wave, twenty]);
        self.uop(Op::BitwiseOr, &[tg, hi])
    }

    // An emulated program's block entry and exit (block_body's): every lane came through one predecessor, as the
    // console wave did, so there is no per-lane scalar join
    pub(super) fn block_start(&mut self, b: usize) {
        self.block_entry_atoms(b);
    }

    pub(super) fn block_end(&mut self, b: usize) {
        self.mask_phi_edges(b);
        if self.join_preds.contains(&b) {
            let k = self.u(b as u32);
            self.set(CAME_FROM, k);
        }
    }

    pub(super) fn branch_condition_pub(&mut self, b: usize) -> Id {
        self.branch_condition(b)
    }

    pub(super) fn scopes_depth(&self) -> usize {
        self.scopes.len()
    }

    // LocalInvocationId as the console numbers the group's threads: from the linear index when padded
    fn console_local(&mut self) -> Id {
        let l = self.m.value(Op::Load, self.t.v3uint, &[self.local_id]);
        if self.pad.is_none() {
            return l;
        }
        let [sx, sy, _] = self.cs.expect("a compute program").size;
        let i = self.m.value(Op::CompositeExtract, self.t.uint, &[l, 0]);
        let (ksx, ksy, ksxy) = (self.u(sx), self.u(sy), self.u(sx * sy));
        let x = self.uop(Op::UMod, &[i, ksx]);
        let row = self.uop(Op::UDiv, &[i, ksx]);
        let y = self.uop(Op::UMod, &[row, ksy]);
        let z = self.uop(Op::UDiv, &[i, ksxy]);
        self.m
            .value(Op::CompositeConstruct, self.t.v3uint, &[x, y, z])
    }

    // whether this invocation is a padding lane past the group's threads (None when the group is not padded)
    fn pad_lane(&mut self) -> Option<Id> {
        let n = self.pad?;
        let l = self.m.value(Op::Load, self.t.v3uint, &[self.local_id]);
        let i = self.m.value(Op::CompositeExtract, self.t.uint, &[l, 0]);
        let k = self.u(n);
        Some(self.bop(Op::UGreaterThanEqual, &[i, k]))
    }

    // This invocation's index in its group from LocalInvocationId
    pub(super) fn linear_local(&mut self, local: Id) -> Id {
        let [sx, sy, _] = self.cs.expect("a compute program").size;
        let x = self.m.value(Op::CompositeExtract, self.t.uint, &[local, 0]);
        let y = self.m.value(Op::CompositeExtract, self.t.uint, &[local, 1]);
        let z = self.m.value(Op::CompositeExtract, self.t.uint, &[local, 2]);
        let (ksx, ksxy) = (self.u(sx), self.u(sx * sy));
        let yx = self.uop(Op::IMul, &[y, ksx]);
        let zxy = self.uop(Op::IMul, &[z, ksxy]);
        let xy = self.uop(Op::IAdd, &[x, yx]);
        self.uop(Op::IAdd, &[xy, zxy])
    }

    // shuffle of a uint or bool through the exchange
    fn emu_shuffle_typed(&mut self, ty: Id, x: Id, lane: Id) -> Id {
        if ty == self.t.uint {
            return self.x_shuffle(x, lane);
        }
        if ty == self.t.bool {
            let (one, z) = (self.u(1), self.u(0));
            let w = self.select_u(x, one, z);
            let r = self.x_shuffle(w, lane);
            return self.ne0(r);
        }
        self.unsupported
            .insert("emulate: a shuffle of another type".into());
        x
    }

    /// The end of the run of instructions from `i` that may run under one `if` on the lane's EXEC bit instead of a
    /// select per write: guarded, writing VGPRs only (no mask, carry, SCC or EXEC result, which every lane must see),
    /// none of them reading other lanes (DPP, lane reads and writes, LDS, images with derivatives), no discard or
    /// whole-wave section among them; waits and nops pass. EXEC is not written in the run, so one test holds for all
    /// A console block's run from `i` (a vector instruction): the scalar instructions in it, which move ahead (every
    /// invocation runs them, the wave's SGPRs), and the vector ones, which then run under one EXEC test instead of a
    /// select per write. A scalar instruction moves only past vector ones that don't read what it writes; the run
    /// ends at an EXEC write, at any instruction that is neither kind (compares, lane reads, DPP, LDS, branches) and
    /// at a wave section. RDNA code interleaves SALU and VALU, so without the move the runs are one instruction long.
    fn console_run(
        &self,
        b: usize,
        i: usize,
        sections: &HashMap<usize, victory_shader::emit::wave::Section>,
    ) -> (Vec<usize>, Vec<usize>, usize) {
        use victory_shader::gfx10::Fields;
        let insts = &self.p.blocks[b].insts;
        let (mut scalars, mut vectors) = (Vec::new(), Vec::new());
        // SGPRs the vector instructions so far read: a scalar write to one must not move ahead of them
        let mut read: HashSet<Reg> = HashSet::default();
        let mut k = i;
        while k < insts.len() {
            let inst = &insts[k];
            if sections.contains_key(&k) || (self.frag.is_some() && self.st.discards.contains_key(&(b, k))) {
                break;
            }
            let name = inst.name();
            let exec = |r: &Reg| matches!(r, Reg::S(c) if *c == ir::EXEC || *c == ir::EXEC + 1);
            match &inst.fields {
                Fields::Sop { .. } | Fields::Smem { .. } => {
                    if inst.writes.iter().any(|(r, _)| exec(r) || read.contains(r)) {
                        break;
                    }
                    scalars.push(k);
                }
                Fields::Sopp { .. } if name.starts_with("s_waitcnt") || name == "s_nop" => scalars.push(k),
                Fields::Valu(v)
                    if v.dpp.is_none()
                        && !name.starts_with("v_readlane")
                        && !name.starts_with("v_writelane")
                        && !name.starts_with("v_readfirstlane")
                        && !name.starts_with("v_permlane")
                        && !name.starts_with("v_cmp")
                        && inst.writes.iter().all(|(r, _)| matches!(r, Reg::V(_))) =>
                {
                    read.extend(inst.reads.iter().map(|r| r.0).filter(|r| matches!(r, Reg::S(_) | Reg::Scc)));
                    vectors.push(k);
                }
                Fields::Buffer { .. } | Fields::Flat { .. }
                    if inst.writes.iter().all(|(r, _)| matches!(r, Reg::V(_))) =>
                {
                    read.extend(inst.reads.iter().map(|r| r.0).filter(|r| matches!(r, Reg::S(_) | Reg::Scc)));
                    vectors.push(k);
                }
                _ => break,
            }
            k += 1;
        }
        (scalars, vectors, k)
    }

    fn guarded_run(
        &self,
        b: usize,
        i: usize,
        sections: &HashMap<usize, victory_shader::emit::wave::Section>,
    ) -> usize {
        use victory_shader::gfx10::Fields;
        if super::select_guards()
            || self.emu.is_some()
            || self.pad.is_some()
            || (self.console[b] && !self.lane_whole[b])
        {
            return i;
        }
        let insts = &self.p.blocks[b].insts;
        let mut k = i;
        while k < insts.len() {
            let inst = &insts[k];
            if self.st.guards[b][k].is_none()
                || sections.contains_key(&k)
                || (self.frag.is_some() && self.st.discards.contains_key(&(b, k)))
            {
                break;
            }
            let name = inst.name();
            let ok = match &inst.fields {
                Fields::Sopp { .. } => name.starts_with("s_waitcnt") || name == "s_nop",
                Fields::Valu(v) => {
                    v.dpp.is_none()
                        && !name.starts_with("v_readlane")
                        && !name.starts_with("v_writelane")
                        && !name.starts_with("v_readfirstlane")
                        && !name.starts_with("v_permlane")
                        && !name.starts_with("v_cmp")
                }
                Fields::Buffer { .. } | Fields::Flat { .. } => true,
                _ => false,
            };
            if !ok || inst.writes.iter().any(|(r, _)| !matches!(r, Reg::V(_))) {
                break;
            }
            k += 1;
        }
        // a run of only waits is nothing to group
        if insts[i..k]
            .iter()
            .all(|x| matches!(x.fields, Fields::Sopp { .. }))
        {
            return i;
        }
        k
    }

    fn block_body(&mut self, b: usize) {
        self.console_merge(b);
        self.mask_merge(b);
        self.block_entry_atoms(b);
        let p = self.p;
        let insts = &p.blocks[b].insts;
        let sections = victory_shader::emit::wave::sections(p, b);
        let mut i = 0;
        while i < insts.len() {
            let inst = &insts[i];
            self.cur_pc = inst.machine.offset;
            if self.frag.is_some() && self.st.discards.contains_key(&(b, i)) {
                self.discard();
            }
            let scalar = matches!(
                inst.fields,
                victory_shader::gfx10::Fields::Sop { .. }
                    | victory_shader::gfx10::Fields::Smem { .. }
            );
            let guard = if self.console[b] && !self.lane_whole[b] {
                (!scalar).then_some(Bool::TRUE)
            } else {
                // unguarded means every lane, which a padded group's padding lanes are not until EXEC takes them
                self.st.guards[b][i].or((self.pad.is_some() && !scalar).then_some(Bool::TRUE))
            };
            // A console block: the scalar instructions of the run first, then its vector ones under one EXEC test
            if guard.is_some() && self.console[b] && !self.lane_whole[b] && !sections.contains_key(&i) {
                let (scalars, vectors, end) = self.console_run(b, i, &sections);
                if vectors.len() > 1 {
                    for k in scalars {
                        let inst = &insts[k];
                        self.reads = inst.reads.iter().copied().collect();
                        super::insn::lower(self, b, k, inst, None);
                        self.reads.clear();
                        self.after(inst);
                    }
                    let c = self.exec_on();
                    let merge = self.begin_if(c);
                    for k in vectors {
                        let inst = &insts[k];
                        self.reads = inst.reads.iter().copied().collect();
                        super::insn::lower(self, b, k, inst, None);
                        self.reads.clear();
                        self.after(inst);
                    }
                    self.end_if(merge);
                    i = end;
                    continue;
                }
            }
            if guard.is_some() && !sections.contains_key(&i) {
                let end = self.guarded_run(b, i, &sections);
                if end > i + 1 {
                    // One lane test for the run, its instructions unguarded inside
                    let c = self.exec_on();
                    let merge = self.begin_if(c);
                    for k in i..end {
                        let inst = &insts[k];
                        self.reads = inst.reads.iter().copied().collect();
                        super::insn::lower(self, b, k, inst, None);
                        self.reads.clear();
                        self.after(inst);
                    }
                    self.end_if(merge);
                    i = end;
                    continue;
                }
            }
            self.reads = inst.reads.iter().copied().collect();
            super::insn::lower(self, b, i, inst, guard);
            self.reads.clear();
            self.after(inst);
            if let Some(sec) = sections.get(&i) {
                let inner = &insts[i + 1..sec.end];
                // Where every console lane runs here, the section's own instructions are exact as they are
                if self.console[b]
                    || (!super::wave::all_shaped(self, inner, sec) && self.whole_wave[b])
                {
                    i += 1;
                    continue;
                }
                super::wave::section(self, inner, sec);
                i = sec.end;
                continue;
            }
            i += 1;
        }
        self.wave_path(b);
        self.mask_phi_edges(b);
        if self.join_preds.contains(&b) {
            let k = self.u(b as u32);
            self.set(CAME_FROM, k);
        }
    }

    // The per-lane flag "on the wave's path", true until a lane leaves it
    fn on_path_var(&mut self) -> Id {
        if let Some(v) = self.on_path {
            return v;
        }
        let v = self.m.id();
        let ptr = self.m.pointer(StorageClass::Function, self.t.bool);
        let yes = self.m.constant_bool(true);
        self.fn_vars.push((v, ptr, Some(yes)));
        self.on_path = Some(v);
        v
    }

    // At a per-lane branch: the console wave took the side where any lane on its path has its bit set (the target of
    // execnz, vccnz, scc1; past an execz, vccz, scc0), and a lane going the other way leaves the wave's path
    fn wave_path(&mut self, b: usize) {
        if !self.wave_tests.contains(&b) {
            return;
        }
        let name = self.p.blocks[b].insts.last().map_or("", |i| i.name());
        let taken = self.branch_condition(b);
        let bit = match name {
            "s_cbranch_execz" | "s_cbranch_vccz" | "s_cbranch_scc0" => self.bop(Op::LogicalNot, &[taken]),
            _ => taken,
        };
        let var = self.on_path_var();
        let on = self.m.value(Op::Load, self.t.bool, &[var]);
        let want = self.bop(Op::LogicalAnd, &[on, bit]);
        let (lo, hi) = self.ballot(want);
        let any = {
            let w = self.uop(Op::BitwiseOr, &[lo, hi]);
            self.ne0(w)
        };
        let same = self.bop(Op::LogicalEqual, &[bit, any]);
        let still = self.bop(Op::LogicalAnd, &[on, same]);
        self.m.emit(Op::Store, &[var, still]);
    }

    // A join of lanes from different paths. At a loop header every scalar register joined with different values
    // takes the value along the latest predecessor in code order any lane came through (lanes back from a later
    // iteration keep theirs). At any other reconvergence point (joins.rs path_joins) they take the value of a lane
    // that followed the console wave's path (wave_path), if one is here: the join of a region the wave did not run
    // keeps every lane's copy. Every lane then holds the wave's values and is back on its path
    fn console_merge(&mut self, b: usize) {
        let regs = self.console_joins.get(&b).cloned().unwrap_or_default();
        let header = self.p.blocks[b].preds.iter().any(|&q| q >= b);
        let (any, first) = if header {
            let mut preds: Vec<usize> = self.p.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&q| q < b)
                .collect();
            preds.sort_unstable();
            preds.dedup();
            if regs.is_empty() || preds.is_empty() {
                return;
            }
            let cf = self.get_raw(CAME_FROM);
            if self.rdna.is_some() && preds.len() < (1 << 26) {
                self.rdna_join_lane(cf, &preds)
            } else {
                self.portable_join_lane(cf, preds)
            }
        } else {
            // no per-lane branch: every lane is on the wave's path, nothing to settle
            if !self.path_joins.contains(&b) || self.wave_tests.is_empty() {
                return;
            }
            let var = self.on_path_var();
            let on = self.m.value(Op::Load, self.t.bool, &[var]);
            let (lo, hi) = self.ballot(on);
            let w = self.uop(Op::BitwiseOr, &[lo, hi]);
            let any = self.ne0(w);
            let first = self.lowest_lane(lo, hi);
            let back = self.bop(Op::LogicalOr, &[on, any]);
            self.m.emit(Op::Store, &[var, back]);
            (any, first)
        };
        for &r in &regs {
            let x = self.get_raw(r);
            let ty = if r == Reg::Scc {
                self.t.bool
            } else {
                self.t.uint
            };
            let shared = if self.half_wave {
                self.shuffle(ty, x, first)
            } else {
                let scope = self.u(Scope::Subgroup.word());
                self.m
                    .value(Op::GroupNonUniformBroadcast, ty, &[scope, x, first])
            };
            let merged = self.m.value(Op::Select, ty, &[any, shared, x]);
            self.set(r, merged);
        }
        // A lane mask joined here: each lane's bit from the merged value, the console's mask, not from the copy the
        // lane brought along its own path
        let phis = self.p.blocks[b].phis.clone();
        for ph in &phis {
            if !regs.contains(&ph.reg) || !self.atoms.contains(&Atom::Phi(ph.value)) {
                continue;
            }
            let lo = self.get(ph.reg);
            let hi = match pair_next(ph.reg) {
                Some(n) if self.wave64 => Some(self.get(n)),
                _ => None,
            };
            let bit = self.lane_bit(lo, hi);
            self.def_atom(Atom::Phi(ph.value), bit);
        }
    }

    /// DEBUG (RDNA2SPIRV_ADDR_CHECK=1 at translation, with the runtime's BOOTYTRAP_ADDR_CHECK=1): a console VA past the
    /// GPU window is not accessed; the instruction's offset, the VA and `kind` go to the debug page at console
    /// ADDR_CHECK_PAGE (dword 0 a count, then 16-byte records) and the access goes to VA 0 instead. Returns the VA
    /// to use and whether it was out of the window
    pub(super) fn addr_guard(&mut self, va: Id, kind: u32) -> (Id, Id) {
        let no = self.m.constant_bool(false);
        if std::env::var_os("RDNA2SPIRV_ADDR_CHECK").is_none() {
            return (va, no);
        }
        let wide = self.t.ulong;
        let limit = self.ul(ADDR_CHECK_LIMIT);
        let bad = self.bop(Op::UGreaterThanEqual, &[va, limit]);
        let merge = self.begin_if(bad);
        let hb = self.heap_base();
        let page = self.ul(ADDR_CHECK_PAGE);
        let base = self.op(Op::IAdd, wide, &[hb, page]);
        let pu = self.m.pointer(StorageClass::PhysicalStorageBuffer, self.t.uint);
        let counter = self.op(Op::ConvertUToPtr, pu, &[base]);
        let (dev, sem, one) = (self.u(1), self.u(0), self.u(1));
        let idx = self.m.value(Op::AtomicIAdd, self.t.uint, &[counter, dev, sem, one]);
        let cap = self.u(4000);
        let room = self.bop(Op::ULessThan, &[idx, cap]);
        let inner = self.begin_if(room);
        let k16 = self.u(16);
        let off = self.uop(Op::IMul, &[idx, k16]);
        let off = self.uop(Op::IAdd, &[off, k16]);
        let off64 = self.op(Op::UConvert, wide, &[off]);
        let at = self.op(Op::IAdd, wide, &[base, off64]);
        let lo = self.uop(Op::UConvert, &[va]);
        let k32 = self.ul(32);
        let hi = self.op(Op::ShiftRightLogical, wide, &[va, k32]);
        let hi = self.uop(Op::UConvert, &[hi]);
        let pc = self.u(self.cur_pc as u32);
        let kd = self.u(kind);
        for (k, w) in [pc, lo, hi, kd].into_iter().enumerate() {
            let a = if k == 0 {
                at
            } else {
                let kk = self.ul(4 * k as u64);
                self.op(Op::IAdd, wide, &[at, kk])
            };
            let p = self.op(Op::ConvertUToPtr, pu, &[a]);
            self.m.emit(Op::Store, &[p, w, crate::spirv::enums::MemoryAccess::Aligned.word(), 4]);
        }
        self.end_if(inner);
        self.end_if(merge);
        let zero = self.ul(0);
        let safe = self.op(Op::Select, wide, &[bad, zero, va]);
        (safe, bad)
    }

    /// The spill slots: every v_writelane with a constant lane
    pub(super) fn lane_slots_setup(&mut self, p: &ir::Program) {
        let mut want: Vec<(u8, u32)> = Vec::new();
        for inst in p.blocks.iter().flat_map(|b| &b.insts) {
            if inst.name() != "v_writelane_b32" {
                continue;
            }
            let victory_shader::gfx10::Fields::Valu(v) = &inst.fields else {
                continue;
            };
            let (Some(victory_shader::gfx10::Operand::Vector { reg, .. }), Some(lane)) = (v.dst, v.src.get(1).copied())
            else {
                continue;
            };
            let Ok(id) = self.word(&lane, 0) else {
                continue;
            };
            if let Some(k) = self.m.constant_value(id) {
                let k = k & if self.wave64 { 63 } else { 31 };
                if !want.contains(&(reg, k)) {
                    want.push((reg, k));
                }
            }
        }
        for (reg, k) in want {
            let (val, ok) = (self.m.id(), self.m.id());
            let pu = self.m.pointer(StorageClass::Function, self.t.uint);
            let pb = self.m.pointer(StorageClass::Function, self.t.bool);
            let z = self.u(0);
            let no = self.m.constant_bool(false);
            self.fn_vars.push((val, pu, Some(z)));
            self.fn_vars.push((ok, pb, Some(no)));
            self.lane_slots.insert((reg, k), (val, ok));
            self.slot_regs.insert(reg);
        }
    }

    // Each lane mask joined per lane: the wave's mask from every lane's own bit along the edge it came through
    fn mask_merge(&mut self, b: usize) {
        let Some(joined) = self.mask_joins.get(&b).cloned() else {
            return;
        };
        for (value, reg) in joined {
            let var = self.atom_var(Atom::Phi(value));
            let bit = self.m.value(Op::Load, self.t.bool, &[var]);
            let (lo, hi) = self.ballot(bit);
            self.set(reg, lo);
            if let Some(n) = pair_next(reg).filter(|_| self.wave64) {
                self.set(n, hi);
            }
        }
    }

    fn portable_join_lane(&mut self, cf: Id, preds: Vec<usize>) -> (Id, Id) {
        let elections: Vec<_> = preds
            .into_iter()
            .map(|q| {
                let kq = self.u(q as u32);
                let on = self.bop(Op::IEqual, &[cf, kq]);
                let (lo, hi) = self.ballot(on);
                let mask = if self.wave64 {
                    self.uop(Op::BitwiseOr, &[lo, hi])
                } else {
                    lo
                };
                let any = self.ne0(mask);
                let first = self.lowest_lane(lo, hi);
                (any, first)
            })
            .collect();
        let (&(mut any, mut first), later) = elections.split_first().unwrap();
        for &(present, lane) in later {
            first = self.select_u(present, lane, first);
            any = self.bop(Op::LogicalOr, &[present, any]);
        }
        (any, first)
    }

    fn rdna_join_lane(&mut self, cf: Id, preds: &[usize]) -> (Id, Id) {
        let zero = self.u(0);
        let mut priority = zero;
        for (rank, &pred) in preds.iter().enumerate() {
            let pred = self.u(pred as u32);
            let present = self.bop(Op::IEqual, &[cf, pred]);
            let rank = self.u(((rank as u32) + 1) << 6);
            priority = self.select_u(present, rank, priority);
        }
        // Nonzero ranks sort by predecessor first, then prefer the lowest lane.
        let lane = self.lane_index();
        let last = self.u(63);
        let reverse = self.uop(Op::ISub, &[last, lane]);
        // Ineligible lanes have rank zero. If no lane has a higher rank, their low bits
        // still elect a valid active lane for the broadcast that the caller discards.
        let candidate = self.uop(Op::BitwiseOr, &[priority, reverse]);
        let scope = self.u(Scope::Subgroup.word());
        self.need(Capability::GroupNonUniformArithmetic);
        let winner = self
            .m
            .value(Op::GroupNonUniformUMax, self.t.uint, &[scope, 0, candidate]);
        let any = self.bop(Op::UGreaterThan, &[winner, last]);
        let reverse = self.uop(Op::BitwiseAnd, &[winner, last]);
        let first = self.uop(Op::ISub, &[last, reverse]);
        (any, first)
    }

    // At a divergent loop's merge: every scalar register the loop writes from the lane that ran the most
    // iterations, the one the console wave ran last, and the counter back to 0 for the next entry
    fn settle_loop(&mut self, var: Id, regs: &[Reg]) {
        let c = self.m.value(Op::Load, self.t.uint, &[var]);
        self.need(Capability::GroupNonUniformArithmetic);
        let scope = self.u(Scope::Subgroup.word());
        let max = if self.half_wave {
            self.need(Capability::GroupNonUniformClustered);
            let k32 = self.u(32);
            self.m
                .value(Op::GroupNonUniformUMax, self.t.uint, &[scope, 3, c, k32])
        } else {
            self.m
                .value(Op::GroupNonUniformUMax, self.t.uint, &[scope, 0, c])
        };
        let on = self.bop(Op::IEqual, &[c, max]);
        let (lo, hi) = self.ballot(on);
        let last = self.lowest_lane(lo, hi);
        for &r in regs {
            let ty = if r == Reg::Scc {
                self.t.bool
            } else {
                self.t.uint
            };
            let x = self.get_raw(r);
            // `last` is the same in every lane (a ballot's): a broadcast, one readlane, not a shuffle by index
            let v = if self.half_wave || self.emu.is_some() {
                self.shuffle(ty, x, last)
            } else {
                let scope = self.u(Scope::Subgroup.word());
                self.m.value(Op::GroupNonUniformBroadcast, ty, &[scope, x, last])
            };
            self.set(r, v);
        }
        let z = self.u(0);
        self.m.emit(Op::Store, &[var, z]);
    }

    // A register's own value in this lane, not made uniform
    fn get_raw(&mut self, r: Reg) -> Id {
        let var = self.reg_var(r);
        let ty = if r == Reg::Scc {
            self.t.bool
        } else {
            self.t.uint
        };
        self.m.value(Op::Load, ty, &[var])
    }

    // A lane mask joined at a successor's entry: the lane's bit of the register pair at the end of each predecessor.
    // All bits first, then the stores: one may read another's old value
    fn mask_phi_edges(&mut self, b: usize) {
        let mut stores = Vec::new();
        for succ in self.p.blocks[b].exit.successors() {
            let block = &self.p.blocks[succ];
            if !block.preds.contains(&b) {
                continue;
            }
            let mut phis: Vec<(Value, Reg)> = block
                .phis
                .iter()
                .filter(|ph| self.atoms.contains(&Atom::Phi(ph.value)))
                .map(|ph| (ph.value, ph.reg))
                .collect();
            if let Some(joined) = self.mask_joins.get(&succ) {
                phis.extend(
                    joined
                        .iter()
                        .filter(|j| !phis.contains(j))
                        .copied()
                        .collect::<Vec<_>>(),
                );
            }
            for (value, reg) in phis {
                let lo = self.get(reg);
                let hi = match pair_next(reg) {
                    Some(n) if self.wave64 => Some(self.get(n)),
                    _ => None,
                };
                stores.push((value, self.lane_bit(lo, hi)));
            }
        }
        for (value, bit) in stores {
            let var = self.atom_var(Atom::Phi(value));
            self.m.emit(Op::Store, &[var, bit]);
        }
    }

    // The lane's branch, from the branch instruction's own test of the mask data, as VIctory's structure builds its
    // condition (structure.rs branch): execz on EXEC, vccz on VCC and EXEC, scc on SCC
    fn branch_condition(&mut self, b: usize) -> Id {
        let name = self.p.blocks[b].insts.last().map_or("", |i| i.name());
        // before the per-lane exit: a branch no lane takes alone is still the wave's
        if self.console[b] {
            return self.wave_branch(name);
        }
        let LaneExit::Branch { when, .. } = self.st.exits[b] else {
            return self.m.constant_bool(true);
        };
        if !name.starts_with("s_cbranch_") {
            return self.boolean(when);
        }
        let exec = self.exec_on();
        match name {
            "s_cbranch_execz" => self.bop(Op::LogicalNot, &[exec]),
            "s_cbranch_execnz" => exec,
            // The wave's decision, from the VCC and EXEC data: the console branches every lane when any lane has
            // both, and the lane's own bit is that only where VCC is the same in every lane, as compiled code has it
            // (VIctory structure.rs); cs_w64x_branch sets one lane's
            "s_cbranch_vccz" | "s_cbranch_vccnz" => self.wave_branch(name),
            // SCC from a lane mask (s_andn2_wrexec's new EXEC) is the lane's own bit per lane: a lane leaves the
            // waterfall after its turn
            "s_cbranch_scc1" | "s_cbranch_scc0"
                if !self
                    .st
                    .bools
                    .support(when)
                    .iter()
                    .all(|a| matches!(a, Atom::Uniform(_))) =>
            {
                self.boolean(when)
            }
            "s_cbranch_scc1" => self.get(Reg::Scc),
            "s_cbranch_scc0" => {
                let scc = self.get(Reg::Scc);
                self.bop(Op::LogicalNot, &[scc])
            }
            _ => self.boolean(when),
        }
    }

    // The console wave's branch, the same in every invocation: execz when no lane is in EXEC, vccz when no lane has
    // VCC and EXEC both, scc on SCC
    fn wave_branch(&mut self, name: &str) -> Id {
        let words = if self.wave64 { 2 } else { 1 };
        let any = |l: &mut Self, vcc: bool| {
            let mut acc = l.u(0);
            for d in 0..words {
                let mut w = l.get(Reg::S(ir::EXEC + d));
                if vcc {
                    let v = l.get(Reg::S(ir::VCC + d));
                    w = l.uop(Op::BitwiseAnd, &[w, v]);
                }
                acc = l.uop(Op::BitwiseOr, &[acc, w]);
            }
            l.ne0(acc)
        };
        match name {
            "s_cbranch_execz" => {
                let a = any(self, false);
                self.bop(Op::LogicalNot, &[a])
            }
            "s_cbranch_execnz" => any(self, false),
            "s_cbranch_vccnz" => any(self, true),
            "s_cbranch_vccz" => {
                let a = any(self, true);
                self.bop(Op::LogicalNot, &[a])
            }
            "s_cbranch_scc1" => self.get(Reg::Scc),
            "s_cbranch_scc0" => {
                let scc = self.get(Reg::Scc);
                self.bop(Op::LogicalNot, &[scc])
            }
            _ => self.m.constant_bool(true),
        }
    }

    /// Whether this lane is in EXEC, from the EXEC data
    pub fn exec_on(&mut self) -> Id {
        let lo = self.get(Reg::S(ir::EXEC));
        let hi = self.wave64.then(|| self.get(Reg::S(ir::EXEC + 1)));
        self.lane_bit(lo, hi)
    }

    /// A vector instruction's guard: the lane's EXEC bit, which the Bools' guard equals for a lane that reaches it,
    /// without keeping every atom the guard mentions alive
    pub fn guard_on(&mut self, _g: Bool) -> Id {
        self.exec_on()
    }

    fn natural(&mut self, g: &Graph) -> Result<(), String> {
        let labels: Vec<Id> = g.nodes.iter().map(|_| self.m.id()).collect();
        // Per divergent loop: its iteration counter, by header node, and the registers to settle, by merge node
        let mut counters: HashMap<usize, Id> = HashMap::default();
        let mut settle: HashMap<usize, Vec<(Id, Vec<Reg>)>> = HashMap::default();
        for (v, n) in g.nodes.iter().enumerate() {
            let (Merge::Loop { merge, .. }, Origin::Block(h) | Origin::Branch(h)) =
                (n.merge, n.origin)
            else {
                continue;
            };
            let Some(regs) = self.divergent_loops.get(&h).cloned() else {
                continue;
            };
            let var = self.m.id();
            let ptr = self.m.pointer(StorageClass::Function, self.t.uint);
            let z = self.u(0);
            self.fn_vars.push((var, ptr, Some(z)));
            counters.insert(v, var);
            settle.entry(merge).or_default().push((var, regs));
        }
        // Loops with descriptor lookups to run once per entry: a flag each, cleared again at the loop's merge
        let mut hoist_flags: HashMap<usize, (Id, usize)> = HashMap::default();
        let mut hoist_resets: HashMap<usize, Vec<Id>> = HashMap::default();
        for (v, n) in g.nodes.iter().enumerate() {
            if let (Merge::Loop { merge, .. }, Origin::Block(h)) = (n.merge, n.origin)
                && self.desc_hoists.contains_key(&h)
            {
                let var = self.m.id();
                let ptr = self.m.pointer(StorageClass::Function, self.t.bool);
                let no = self.bk(false);
                self.fn_vars.push((var, ptr, Some(no)));
                hoist_flags.insert(v, (var, h));
                hoist_resets.entry(merge).or_default().push(var);
            }
        }
        self.m.emit(Op::Branch, &[labels[g.order[0]]]);
        for &v in &g.order {
            self.m.emit(Op::Label, &[labels[v]]);
            self.new_block();
            if let Some(flags) = hoist_resets.get(&v) {
                let no = self.bk(false);
                for &f in flags {
                    self.m.emit(Op::Store, &[f, no]);
                }
            }
            if let Some(loops) = settle.get(&v) {
                for (var, regs) in loops.clone() {
                    self.settle_loop(var, &regs);
                }
            }
            if let Some(&var) = counters.get(&v) {
                let c = self.m.value(Op::Load, self.t.uint, &[var]);
                let one = self.u(1);
                let c = self.uop(Op::IAdd, &[c, one]);
                self.m.emit(Op::Store, &[var, c]);
            }
            let n = &g.nodes[v];
            // A loop header's merge goes in its first block, the back edge's target: the node's instructions can open
            // blocks of their own (guarded side effects), so they follow in a body block (a guarded store in a loop
            // header put OpLoopMerge in a later block and spirv-val refused the back edge)
            if let Merge::Loop { merge, cont } = n.merge {
                let body = self.m.id();
                self.m.emit(
                    Op::LoopMerge,
                    &[labels[merge], labels[cont], LoopControl::None.word()],
                );
                self.m.emit(Op::Branch, &[body]);
                self.m.emit(Op::Label, &[body]);
                self.new_block();
                if let Some(&(flag, h)) = hoist_flags.get(&v) {
                    self.desc_hoist_emit(flag, h);
                }
            }
            let branch_of = match n.origin {
                Origin::Block(b) => {
                    self.block_body(b);
                    Some(b)
                }
                Origin::Branch(b) => Some(b),
                _ => None,
            };
            self.exit_arms(g, v);
            self.route_value(g, v);
            let cond = match (&n.term, branch_of) {
                (Term::Branch(a, c), Some(b)) if a != c => Some(self.branch_condition(b)),
                (Term::Branch(a, c), None) if a != c => return Err("a branch with no block".into()),
                _ => None,
            };
            // A selection whose branch has one target (a Branch(a, a), or no condition left) selects nothing: no merge,
            // spirv-val takes OpSelectionMerge only before OpBranchConditional or OpSwitch
            // Switch values are loaded before the merge instruction, which has to come right before the branch
            let switch_on = match n.term {
                Term::Switch(_) => Some(self.get(SELECTOR)),
                Term::Route { .. } => Some(self.get(ROUTE)),
                _ => None,
            };
            let two_way = cond.is_some() || switch_on.is_some();
            match n.merge {
                Merge::Selection(m) if two_way => self.m.emit(
                    Op::SelectionMerge,
                    &[labels[m], SelectionControl::None.word()],
                ),
                _ => {}
            }
            match &n.term {
                Term::Jump(t) => self.m.emit(Op::Branch, &[labels[*t]]),
                Term::Branch(a, c) => match cond {
                    Some(cond) => self
                        .m
                        .emit(Op::BranchConditional, &[cond, labels[*a], labels[*c]]),
                    None => self.m.emit(Op::Branch, &[labels[*a]]),
                },
                Term::Switch(arms) => {
                    let mut ops = vec![switch_on.unwrap(), labels[arms[0]]];
                    for (i, &a) in arms.iter().enumerate().skip(1) {
                        ops.push(i as u32);
                        ops.push(labels[a]);
                    }
                    self.m.emit(Op::Switch, &ops);
                }
                Term::Route { default, cases } => {
                    let mut ops = vec![switch_on.unwrap(), labels[*default]];
                    for &(k, t) in cases {
                        ops.push(k);
                        ops.push(labels[t]);
                    }
                    self.m.emit(Op::Switch, &ops);
                }
                Term::Return => {
                    self.mesh_end();
                    self.pixel_end();
                    self.m.emit(Op::Return, &[]);
                }
                Term::Unreachable => self.m.emit(Op::Unreachable, &[]),
            }
        }
        Ok(())
    }

    // Edges into a loop's exit dispatch say which exit they take
    fn exit_arms(&mut self, g: &Graph, v: usize) {
        let arms: Vec<(usize, usize)> = (0..2)
            .filter_map(|slot| g.exit_arm.get(&(v, slot)).map(|&a| (slot, a)))
            .collect();
        let value = match (&g.nodes[v].term, arms.as_slice()) {
            (_, []) => return,
            (Term::Branch(a, c), [(0, x), (1, y)]) if a == c => {
                let (Origin::Block(b) | Origin::Branch(b)) = g.nodes[v].origin else {
                    self.unsupported.insert("exit dispatch".into());
                    return;
                };
                let cond = self.branch_condition(b);
                let (x, y) = (self.u(*x as u32), self.u(*y as u32));
                self.select_u(cond, x, y)
            }
            (_, [(_, a), ..]) => self.u(*a as u32),
        };
        self.set(SELECTOR, value);
    }

    // Edges into route nodes say where they go on. Only a route node reads the value and every edge into one from
    // elsewhere sets it, so an arm that sets none can take another arm's value
    fn route_value(&mut self, g: &Graph, v: usize) {
        let slots = g.nodes[v].term.succ().len();
        let sets: Vec<(usize, u32)> = (0..slots)
            .filter_map(|slot| g.route_set.get(&(v, slot)).map(|&r| (slot, r)))
            .collect();
        let Some(&(_, first)) = sets.first() else {
            return;
        };
        let value = if sets.iter().all(|&(_, r)| r == first) {
            self.u(first)
        } else {
            match &g.nodes[v].term {
                Term::Branch(..) => {
                    let (Origin::Block(b) | Origin::Branch(b)) = g.nodes[v].origin else {
                        self.unsupported.insert("route value".into());
                        return;
                    };
                    let of = |slot: usize| {
                        sets.iter()
                            .find(|&&(s, _)| s == slot)
                            .map_or(first, |&(_, r)| r)
                    };
                    let cond = self.branch_condition(b);
                    let (x, y) = (self.u(of(0)), self.u(of(1)));
                    self.select_u(cond, x, y)
                }
                Term::Switch(_) => {
                    let sel = self.get(SELECTOR);
                    let mut value = self.u(first);
                    for &(slot, r) in &sets {
                        if slot == 0 || r == first {
                            continue;
                        }
                        let k = self.u(slot as u32);
                        let is = self.bop(Op::IEqual, &[sel, k]);
                        let x = self.u(r);
                        value = self.select_u(is, x, value);
                    }
                    value
                }
                _ => {
                    self.unsupported.insert("route value".into());
                    return;
                }
            }
        };
        self.set(ROUTE, value);
    }

    fn numbered(&mut self, terms: &[Term], items: &[Item]) {
        let zero = self.u(0);
        self.set(PC, zero);
        let start = self.m.id();
        self.m.emit(Op::Branch, &[start]);
        self.m.emit(Op::Label, &[start]);
        self.new_block();
        self.items(terms, items);
        self.mesh_end();
        self.pixel_end();
        self.m.emit(Op::Return, &[]);
    }

    fn pc_is(&mut self, b: usize) -> Id {
        let v = self.get(PC);
        let n = self.u(b as u32);
        self.bop(Op::IEqual, &[v, n])
    }

    fn items(&mut self, terms: &[Term], items: &[Item]) {
        for item in items {
            match item {
                Item::Block(b) => {
                    self.block_body(*b);
                    let next = match &terms[*b] {
                        Term::Jump(t) => self.u(*t as u32),
                        Term::Branch(a, c) => {
                            let cond = self.branch_condition(*b);
                            let (a, c) = (self.u(*a as u32), self.u(*c as u32));
                            self.select_u(cond, a, c)
                        }
                        _ => self.u(PC_END),
                    };
                    self.set(PC, next);
                }
                Item::Guard(b, inner) => {
                    let c = self.pc_is(*b);
                    let (then, merge) = (self.m.id(), self.m.id());
                    self.m
                        .emit(Op::SelectionMerge, &[merge, SelectionControl::None.word()]);
                    self.m.emit(Op::BranchConditional, &[c, then, merge]);
                    self.m.emit(Op::Label, &[then]);
                    self.new_block();
                    self.items(terms, inner);
                    self.m.emit(Op::Branch, &[merge]);
                    self.m.emit(Op::Label, &[merge]);
                    self.new_block();
                }
                Item::Loop(b, inner) => {
                    let counter = match self.divergent_loops.get(b).cloned() {
                        Some(regs) if !self.console[*b] => {
                            let var = self.m.id();
                            let ptr = self.m.pointer(StorageClass::Function, self.t.uint);
                            let z = self.u(0);
                            self.fn_vars.push((var, ptr, Some(z)));
                            Some((var, regs))
                        }
                        _ => None,
                    };
                    let (header, body, cont, merge) =
                        (self.m.id(), self.m.id(), self.m.id(), self.m.id());
                    self.m.emit(Op::Branch, &[header]);
                    self.m.emit(Op::Label, &[header]);
                    self.m
                        .emit(Op::LoopMerge, &[merge, cont, LoopControl::None.word()]);
                    self.m.emit(Op::Branch, &[body]);
                    self.m.emit(Op::Label, &[body]);
                    self.new_block();
                    if let Some((var, _)) = &counter {
                        let c = self.m.value(Op::Load, self.t.uint, &[*var]);
                        let one = self.u(1);
                        let c = self.uop(Op::IAdd, &[c, one]);
                        self.m.emit(Op::Store, &[*var, c]);
                    }
                    self.items(terms, inner);
                    self.m.emit(Op::Branch, &[cont]);
                    self.m.emit(Op::Label, &[cont]);
                    self.new_block();
                    let c = self.pc_is(*b);
                    self.m.emit(Op::BranchConditional, &[c, header, merge]);
                    self.m.emit(Op::Label, &[merge]);
                    self.new_block();
                    if let Some((var, regs)) = counter {
                        self.settle_loop(var, &regs);
                    }
                }
            }
        }
    }

    /// Code inside `if (c)`: the caller's emission between `begin_if` and `end_if`
    pub fn begin_if(&mut self, c: Id) -> Id {
        let (then, merge) = (self.m.id(), self.m.id());
        self.m
            .emit(Op::SelectionMerge, &[merge, SelectionControl::None.word()]);
        self.m.emit(Op::BranchConditional, &[c, then, merge]);
        self.m.emit(Op::Label, &[then]);
        self.scope_enter();
        merge
    }

    pub fn end_if(&mut self, merge: Id) {
        self.m.emit(Op::Branch, &[merge]);
        self.m.emit(Op::Label, &[merge]);
        self.scope_exit();
    }
}

// The other dword of a wave64 lane mask held in an SGPR pair
fn pair_next(reg: Reg) -> Option<Reg> {
    match reg {
        Reg::S(c) if c % 2 == 0 && c < 127 => Some(Reg::S(c + 1)),
        _ => None,
    }
}

// The greatest fixpoint of: the entry, and blocks whose every predecessor is one and reaches them by a jump or a
// branch on SCC values only
pub(super) fn whole_wave(p: &ir::Program, st: &Structured) -> Vec<bool> {
    let n = p.blocks.len();
    let mut w = vec![true; n];
    let uniform_edge = |q: usize| match st.exits[q] {
        LaneExit::Jump(_) => true,
        LaneExit::Branch {
            when,
            taken,
            not_taken,
        } => {
            taken == not_taken
                || st
                    .bools
                    .support(when)
                    .iter()
                    .all(|a| matches!(a, Atom::Uniform(_)))
        }
        _ => true,
    };
    loop {
        let mut changed = false;
        for b in 1..n {
            let ok = !p.blocks[b].preds.is_empty()
                && p.blocks[b].preds.iter().all(|&q| w[q] && uniform_edge(q));
            if w[b] && !ok {
                w[b] = false;
                changed = true;
            }
        }
        if !changed {
            return w;
        }
    }
}
