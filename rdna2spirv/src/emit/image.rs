use victory_shader::hash::{HashMap, HashSet};

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg, Value};
use victory_shader::structure::Bool;

use super::compute::Lower;
use crate::spirv::builder::Id;
use crate::spirv::enums::{
    Capability, Decoration, Dim, FunctionControl, ImageFormat, ImageOperands, LoopControl, Op,
    SelectionControl, StorageClass,
};

type R<T = ()> = Result<T, ()>;

// UINT and SINT formats among the 512 of T# word 1 FORMAT [28:20] (tools/gfx10_formats.json)
const UINT_FORMATS: [u32; 16] = [
    0x08140820, 0x50410204, 0x00000920, 0, 0x02234000, 0, 0, 0, 0x15555400, 0x00000004, 0, 0, 0, 0,
    0, 0,
];
const SINT_FORMATS: [u32; 16] = [
    0x10281040, 0xA0820408, 0x00001240, 0, 0, 0, 0, 0, 0, 0x00000008, 0, 0, 0, 0, 0, 0,
];

// tools/rdna2spirv.py desc_probe: slots tried from the FNV-1a hash of the 8 key words
const PROBES: u32 = 8;

/// The view kinds the runtime binds in set 0 (docs/design.md, Images and samplers; Typed image stores and loads)
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Binding {
    /// The sampled array of a view dimension, read as float (class 0), uint (1) or sint (2)
    Sampled(View, u8),
    /// The typed storage arrays, bindings 8 + 3 * view + class
    Storage(View, u8),
    /// The r32ui storage views image atomics use: binding 4 (2D), 7 (3D)
    R32ui(View),
    /// The r64ui storage views of 64-bit image atomics: binding 26 (2D)
    R64ui(View),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum View {
    D2,
    D2Array,
    D3,
    D1,
}

impl View {
    fn index(self) -> u32 {
        match self {
            View::D2 => 0,
            View::D2Array => 1,
            View::D3 => 2,
            View::D1 => 3,
        }
    }

    fn sampled_binding(self) -> u32 {
        [0, 3, 6, 5][self.index() as usize]
    }

    fn coords(self) -> usize {
        match self {
            View::D1 => 1,
            View::D2 => 2,
            View::D2Array | View::D3 => 3,
        }
    }

    fn dim(self) -> Dim {
        match self {
            View::D1 => Dim::Dim1D,
            View::D2 | View::D2Array => Dim::Dim2D,
            View::D3 => Dim::Dim3D,
        }
    }
}

#[derive(Clone)]
struct Img {
    data: u8,
    addr: Vec<Reg>,
    rsrc: Operand,
    sampler: Option<Operand>,
    dmask: u8,
    view: View,
    cube: bool,
    a16: bool,
    d16: bool,
    glc: bool,
}

fn decode(inst: &Inst) -> Result<Img, &'static str> {
    let Fields::Image {
        data,
        addr,
        rsrc,
        sampler,
        dmask,
        dim,
        a16,
        d16,
        tfe,
        lwe,
        cache,
        ..
    } = inst.fields.clone()
    else {
        return Err("fields");
    };
    if tfe || lwe {
        return Err("tfe");
    }
    let Operand::Vector { reg: data, .. } = data else {
        return Err("data");
    };
    let mut regs = Vec::new();
    for a in &addr {
        match *a {
            Operand::Vector { reg, dwords } => regs.extend((0..dwords).map(|k| Reg::V(reg + k))),
            _ => return Err("address"),
        }
    }
    // MIMG DIM: 0 1D, 1 2D, 2 3D, 3 cube, 4 1D array, 5 2D array; cubes are bound as 6-layer 2D arrays
    let (view, cube) = match dim {
        0 => (View::D1, false),
        1 => (View::D2, false),
        2 => (View::D3, false),
        3 => (View::D2Array, true),
        5 => (View::D2Array, false),
        _ => return Err("dim"),
    };
    Ok(Img {
        data,
        addr: regs,
        rsrc,
        sampler,
        dmask,
        view,
        cube,
        a16,
        d16,
        glc: cache.glc,
    })
}

/// The register values of a scalar load's base: the 64-bit table pointer of s_load, the first two V# words of
/// s_buffer_load (its base address)
fn smem_base(inst: &Inst) -> Option<Vec<Value>> {
    let Fields::Smem {
        base: Operand::Scalar { code, .. },
        ..
    } = &inst.fields
    else {
        return None;
    };
    let name = inst.name();
    if !(name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword")) {
        return None;
    }
    range_values(&inst.reads, *code, 2)
}

/// The values s`base`..s`base + n` hold in `regs` (an instruction's reads or writes), when all are there
fn range_values(regs: &[(Reg, Value)], base: u8, n: u8) -> Option<Vec<Value>> {
    (base..base + n)
        .map(|c| regs.iter().find(|&&(r, _)| r == Reg::S(c)).map(|&(_, v)| v))
        .collect()
}

impl Lower<'_> {
    pub(super) fn sint(&mut self) -> Id {
        self.m.int(32, true)
    }

    fn component_type(&mut self, class: u8) -> Id {
        match class {
            0 => self.t.float,
            1 => self.t.uint,
            _ => self.sint(),
        }
    }

    fn image_type_of(&mut self, b: Binding) -> Id {
        match b {
            Binding::Sampled(v, class) => {
                let ty = self.component_type(class);
                self.m
                    .image_type(ty, v.dim(), v == View::D2Array, 1, ImageFormat::Unknown)
            }
            Binding::Storage(v, class) => {
                let ty = self.component_type(class);
                self.m
                    .image_type(ty, v.dim(), v == View::D2Array, 2, ImageFormat::Unknown)
            }
            Binding::R32ui(v) => {
                self.m
                    .image_type(self.t.uint, v.dim(), false, 2, ImageFormat::R32ui)
            }
            Binding::R64ui(v) => {
                let ulong = self.t.ulong;
                self.m
                    .image_type(ulong, v.dim(), false, 2, ImageFormat::R64ui)
            }
        }
    }

    // A descriptor array variable, declared on first use
    fn image_array(&mut self, b: Binding) -> Id {
        if let Some(&v) = self.images.get(&b) {
            return v;
        }
        let img = self.image_type_of(b);
        let arr = self.m.descriptor_array(img);
        let ptr = self.m.pointer(StorageClass::UniformConstant, arr);
        let var = self.m.global_variable(ptr, StorageClass::UniformConstant);
        let binding = match b {
            Binding::Sampled(v, _) => v.sampled_binding(),
            Binding::Storage(v, class) => 8 + 3 * v.index() + u32::from(class),
            Binding::R32ui(View::D3) => 7,
            Binding::R32ui(_) => 4,
            Binding::R64ui(_) => 26,
        };
        self.m.decorate(var, Decoration::DescriptorSet, &[0]);
        self.m.decorate(var, Decoration::Binding, &[binding]);
        self.need(Capability::RuntimeDescriptorArray);
        match b {
            Binding::Sampled(v, _) => {
                self.need(Capability::SampledImageArrayDynamicIndexing);
                if v == View::D1 {
                    self.need(Capability::Sampled1D);
                }
            }
            Binding::Storage(v, _) => {
                self.need(Capability::StorageImageArrayDynamicIndexing);
                self.need(Capability::StorageImageWriteWithoutFormat);
                if v == View::D1 {
                    self.need(Capability::Image1D);
                }
            }
            Binding::R32ui(_) => self.need(Capability::StorageImageArrayDynamicIndexing),
            Binding::R64ui(_) => {
                self.need(Capability::StorageImageArrayDynamicIndexing);
                self.need(Capability::Int64ImageEXT);
                self.need(Capability::Int64Atomics);
            }
        }
        self.interface.push(var);
        self.images.insert(b, var);
        var
    }

    fn load_image(&mut self, b: Binding, index: Id) -> Id {
        let arr = self.image_array(b);
        let img = self.image_type_of(b);
        let ptr = self.m.pointer(StorageClass::UniformConstant, img);
        let p = self.op(Op::AccessChain, ptr, &[arr, index]);
        self.op(Op::Load, img, &[p])
    }

    fn load_sampler(&mut self, index: Id) -> Id {
        let smp = self.m.sampler_type();
        let arr = match self.samplers {
            Some(v) => v,
            None => {
                let arr = self.m.descriptor_array(smp);
                let ptr = self.m.pointer(StorageClass::UniformConstant, arr);
                let var = self.m.global_variable(ptr, StorageClass::UniformConstant);
                self.m.decorate(var, Decoration::DescriptorSet, &[0]);
                self.m.decorate(var, Decoration::Binding, &[1]);
                self.need(Capability::RuntimeDescriptorArray);
                self.interface.push(var);
                self.samplers = Some(var);
                var
            }
        };
        let ptr = self.m.pointer(StorageClass::UniformConstant, smp);
        let p = self.op(Op::AccessChain, ptr, &[arr, index]);
        self.op(Op::Load, smp, &[p])
    }

    fn desc_map(&mut self) -> Id {
        if let Some(v) = self.desc_map {
            return v;
        }
        let rt = self.m.runtime_array(self.t.uint, 4);
        let st = self.m.struct_type(&[rt]);
        self.m.decorate(st, Decoration::Block, &[]);
        self.m.member_decorate(st, 0, Decoration::Offset, &[0]);
        let ptr = self.m.pointer(StorageClass::StorageBuffer, st);
        let var = self.m.global_variable(ptr, StorageClass::StorageBuffer);
        self.m.decorate(var, Decoration::DescriptorSet, &[0]);
        self.m.decorate(var, Decoration::Binding, &[2]);
        self.m.decorate(var, Decoration::NonWritable, &[]);
        self.interface.push(var);
        self.desc_map = Some(var);
        var
    }

    /// The register values of every descriptor an image instruction reads
    pub(super) fn desc_wanted_setup(&mut self, p: &victory_shader::ir::Program) {
        for inst in p.blocks.iter().flat_map(|b| &b.insts) {
            let Fields::Image { rsrc, sampler, .. } = &inst.fields else {
                continue;
            };
            let ranges = [(Some(*rsrc), 8), (*sampler, 4)];
            for (o, n) in ranges {
                if let Some(Operand::Scalar { code, .. }) = o
                    && code < 100
                    && let Some(values) = range_values(&inst.reads, code, n)
                {
                    self.desc_wanted.insert(values);
                }
            }
        }
    }

    /// After a scalar load into s`first`.. (`n` words): the lookup of each descriptor an image instruction reads
    /// exactly as loaded here, where the console loads it (mostly ahead of the loops using it), not at every use
    pub(super) fn desc_fill(&mut self, first: u8, n: u8) -> R {
        if self.desc_wanted.is_empty() || self.smem_capture.is_some() {
            return Ok(());
        }
        for k in [8u8, 4] {
            for base in first..=(first + n).saturating_sub(k) {
                let Some(values) = range_values(&self.cur_writes, base, k) else {
                    continue;
                };
                if !self.desc_wanted.contains(&values) || self.desc_fills.contains_key(&values) {
                    continue;
                }
                let o = Operand::Scalar {
                    code: base,
                    dwords: k,
                };
                let words = self.desc_words(&o, k)?;
                let r = self.desc_lookup(words);
                let var = self.m.id();
                let ptr = self.m.pointer(StorageClass::Function, self.t.uint);
                self.fn_vars.push((var, ptr, None));
                self.m.emit(Op::Store, &[var, r]);
                self.desc_fills.insert(values, var);
            }
        }
        Ok(())
    }

    /// The scalar loads to look up once per loop entry instead of every iteration (the D3D12 rule the console
    /// compiler relies on: descriptors an in-flight dispatch reads do not change). A load qualifies when it writes
    /// a descriptor an image instruction reads, every register it reads holds a value from outside the loop (so
    /// the same address each iteration) and its block runs on every iteration once the loop is entered (it
    /// dominates the loop's latches and exits): the early load reads nothing the console would not.
    pub(super) fn desc_hoist_setup(&mut self, p: &victory_shader::ir::Program) {
        use victory_shader::ir::Exit;
        if self.desc_wanted.is_empty() {
            return;
        }
        let nb = p.blocks.len();
        let mut succs = vec![Vec::new(); nb];
        for (b, blk) in p.blocks.iter().enumerate() {
            match blk.exit {
                Exit::Jump(t) => succs[b].push(t),
                Exit::Branch { taken, not_taken } => {
                    succs[b].push(taken);
                    if not_taken != taken {
                        succs[b].push(not_taken);
                    }
                }
                Exit::End | Exit::Indirect => {}
            }
        }
        // Dominators, iteratively in block order (block 0 the entry)
        let all: Vec<bool> = vec![true; nb];
        let mut dom: Vec<Vec<bool>> = (0..nb)
            .map(|b| {
                if b == 0 {
                    (0..nb).map(|x| x == 0).collect()
                } else {
                    all.clone()
                }
            })
            .collect();
        let mut changed = true;
        while changed {
            changed = false;
            for b in 1..nb {
                let mut d = all.clone();
                let mut any = false;
                for &q in &p.blocks[b].preds {
                    any = true;
                    for x in 0..nb {
                        d[x] &= dom[q][x];
                    }
                }
                if !any {
                    d = vec![false; nb];
                }
                d[b] = true;
                if d != dom[b] {
                    dom[b] = d;
                    changed = true;
                }
            }
        }
        // Where each value is defined: a phi or an instruction's write; program inputs are outside every loop
        let mut def: HashMap<Value, usize> = HashMap::default();
        for (b, blk) in p.blocks.iter().enumerate() {
            for ph in &blk.phis {
                def.insert(ph.value, b);
            }
            for inst in &blk.insts {
                for &(_, v) in &inst.writes {
                    def.insert(v, b);
                }
            }
        }
        for h in 0..nb {
            let latches: Vec<usize> = p.blocks[h]
                .preds
                .iter()
                .copied()
                .filter(|&q| dom[q][h])
                .collect();
            if latches.is_empty() {
                continue;
            }
            let mut body = vec![false; nb];
            body[h] = true;
            let mut work = latches.clone();
            while let Some(b) = work.pop() {
                if !body[b] {
                    body[b] = true;
                    work.extend(p.blocks[b].preds.iter().copied());
                }
            }
            let exiting: Vec<usize> = (0..nb)
                .filter(|&b| body[b] && (succs[b].is_empty() || succs[b].iter().any(|&t| !body[t])))
                .collect();
            let mut sites = Vec::new();
            // Blocks that run whenever the loop is entered: those dominating the header, and those in the loop
            // dominating its latches and exits. A table pointer one of them loads through is a valid pointer.
            let every = |b: usize| {
                dom[h][b] && !body[b]
                    || body[b] && latches.iter().chain(&exiting).all(|&x| dom[x][b])
            };
            let mut valid_bases: HashSet<Vec<Value>> = HashSet::default();
            for b in (0..nb).filter(|&b| every(b) || dom[h][b]) {
                if !every(b) {
                    continue;
                }
                for inst in &p.blocks[b].insts {
                    if let Some(v) = smem_base(inst) {
                        valid_bases.insert(v);
                    }
                }
            }
            for b in (0..nb).filter(|&b| body[b]) {
                let always = every(b);
                for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                    let name = inst.name();
                    if !(name.starts_with("s_load_dword")
                        || name.starts_with("s_buffer_load_dword"))
                    {
                        continue;
                    }
                    let outside = inst
                        .reads
                        .iter()
                        .all(|(_, v)| def.get(v).is_none_or(|&d| !body[d]));
                    let feeds = inst.writes.iter().any(|&(r, _)| {
                        let Reg::S(c) = r else { return false };
                        [8u8, 4].iter().any(|&k| {
                            range_values(&inst.writes, c, k)
                                .is_some_and(|vs| self.desc_wanted.contains(&vs))
                        })
                    });
                    let safe = always || smem_base(inst).is_some_and(|v| valid_bases.contains(&v));
                    if outside && feeds && safe {
                        sites.push((b, i));
                    }
                }
            }
            if !sites.is_empty() {
                self.desc_hoists.insert(h, sites);
            }
        }
    }

    /// At a loop header, once per entry: the hoisted scalar loads, run ahead without writing registers, and their
    /// lookups; the loads' own places then take the index (desc_fills)
    pub(super) fn desc_hoist_emit(&mut self, flag: Id, h: usize) {
        let Some(sites) = self.desc_hoists.get(&h).cloned() else {
            return;
        };
        let p = self.p;
        let done = self.m.value(Op::Load, self.t.bool, &[flag]);
        let done = self.first_lane_value(self.t.bool, done);
        let (run, end) = (self.m.id(), self.m.id());
        self.m
            .emit(Op::SelectionMerge, &[end, SelectionControl::None.word()]);
        self.m.emit(Op::BranchConditional, &[done, end, run]);
        self.m.emit(Op::Label, &[run]);
        self.scope_enter();
        for (b, i) in sites {
            let inst = &p.blocks[b].insts[i];
            let wanted: Vec<(u8, u8, Vec<Value>)> = inst
                .writes
                .iter()
                .filter_map(|&(r, _)| if let Reg::S(c) = r { Some(c) } else { None })
                .flat_map(|c| [(c, 8u8), (c, 4u8)])
                .filter_map(|(c, k)| range_values(&inst.writes, c, k).map(|vs| (c, k, vs)))
                .filter(|(_, _, vs)| {
                    self.desc_wanted.contains(vs) && !self.desc_fills.contains_key(vs)
                })
                .collect();
            if wanted.is_empty() {
                continue;
            }
            self.coherent_load = match &inst.fields {
                Fields::Smem { cache, .. } => cache.glc,
                _ => false,
            };
            self.smem_capture = Some(Vec::new());
            let ok = super::insn::smem(self, inst, inst.name());
            let words = self.smem_capture.take().unwrap_or_default();
            if ok.is_err() {
                continue;
            }
            for (base, k, vs) in wanted {
                let mut w = [0; 8];
                let mut whole = true;
                for (j, slot) in w.iter_mut().enumerate() {
                    *slot = if (j as u8) < k {
                        match words.iter().find(|&&(c, _)| c == base + j as u8) {
                            Some(&(_, x)) => x,
                            None => {
                                whole = false;
                                0
                            }
                        }
                    } else {
                        self.u(u32::MAX)
                    };
                }
                if !whole {
                    continue;
                }
                let r = self.desc_lookup(w);
                let var = self.m.id();
                let ptr = self.m.pointer(StorageClass::Function, self.t.uint);
                self.fn_vars.push((var, ptr, None));
                self.m.emit(Op::Store, &[var, r]);
                self.desc_fills.insert(vs, var);
            }
        }
        let yes = self.bk(true);
        self.m.emit(Op::Store, &[flag, yes]);
        self.m.emit(Op::Branch, &[end]);
        self.m.emit(Op::Label, &[end]);
        self.scope_exit();
    }

    fn desc_words(&mut self, o: &Operand, n: u8) -> R<[Id; 8]> {
        let mut words = [0; 8];
        for (k, w) in words.iter_mut().enumerate() {
            *w = if (k as u8) < n {
                self.word(o, k as u8)?
            } else {
                self.u(u32::MAX)
            };
        }
        Ok(words)
    }

    fn desc_lookup(&mut self, words: [Id; 8]) -> Id {
        if let Some(&x) = self.desc_cache.get(&words) {
            return x;
        }
        let f = match self.desc_fn {
            Some(f) => f,
            None => {
                let f = self.m.id();
                self.desc_fn = Some(f);
                f
            }
        };
        let mut ops = vec![f];
        ops.extend_from_slice(&words);
        let r = self.op(Op::FunctionCall, self.t.uint, &ops);
        let r = self.broadcast_first(r);
        self.desc_cache.insert(words, r);
        r
    }

    /// The bindless index of a T# (8 words) or S# (4 words, the rest all ones), the same in every lane: the one
    /// its scalar load looked up when the registers still hold exactly what it loaded (SSA values: nothing wrote
    /// them since, on any path), else looked up here
    fn desc_index(&mut self, o: &Operand, n: u8) -> R<Id> {
        let words = self.desc_words(o, n)?;
        if let Some(&x) = self.desc_cache.get(&words) {
            return Ok(x);
        }
        if super::raw_descriptors() {
            let v4 = self.t.v4uint;
            let lo = self.op(Op::CompositeConstruct, v4, &words[..4]);
            let set = self.bootytrap_set();
            let r = if n == 8 {
                let hi = self.op(Op::CompositeConstruct, v4, &words[4..]);
                self.op(
                    Op::ExtInst,
                    self.t.uint,
                    &[set, super::bvh::IMAGE_DESCRIPTOR, lo, hi],
                )
            } else {
                self.op(
                    Op::ExtInst,
                    self.t.uint,
                    &[set, super::bvh::SAMPLER_DESCRIPTOR, lo],
                )
            };
            self.desc_cache.insert(words, r);
            return Ok(r);
        }
        let filled = match *o {
            Operand::Scalar { code, .. } => range_values(&self.cur_reads, code, n)
                .and_then(|v| self.desc_fills.get(&v).copied()),
            _ => None,
        };
        let Some(var) = filled else {
            return Ok(self.desc_lookup(words));
        };
        let kept = self.m.value(Op::Load, self.t.uint, &[var]);
        let r = self.first_lane_value(self.t.uint, kept);
        self.desc_cache.insert(words, r);
        Ok(r)
    }

    /// `go` for a write through the T# at `index`: none when it names no image (index 0). The console drops writes
    /// through a null descriptor and reads it as zero; the fallback images every miss shares then stay zero instead
    /// of passing one shader's stores to another's reads (sp198, sp201: fspx/2ef0991b sampled its own stores)
    fn bound_only(&mut self, go: Id, index: Id) -> Id {
        // A real null descriptor drops the write in hardware
        if super::raw_descriptors() {
            return go;
        }
        let named = self.ne0(index);
        self.bop(Op::LogicalAnd, &[go, named])
    }

    /// The bindless index of an image's T# in the array its instruction's view reads. The runtime tags each entry's
    /// index with its T#'s view (bits 24.., view + 1; 0 untagged): another view's index gives the fallback 0, as it
    /// would read past the end of a shorter array (sp197, sp199: set 0 descriptor reads off the pool faulted)
    fn image_index(&mut self, img: &Img) -> R<Id> {
        let raw = self.desc_index(&img.rsrc, 8)?;
        if super::raw_descriptors() {
            return Ok(raw);
        }
        let (k24, low) = (self.u(24), self.u(0x00ff_ffff));
        let tag = self.uop(Op::ShiftRightLogical, &[raw, k24]);
        let index = self.uop(Op::BitwiseAnd, &[raw, low]);
        let zero = self.u(0);
        let want = self.u(img.view.index() + 1);
        let untagged = self.bop(Op::IEqual, &[tag, zero]);
        let same = self.bop(Op::IEqual, &[tag, want]);
        let ok = self.bop(Op::LogicalOr, &[untagged, same]);
        Ok(self.select_u(ok, index, zero))
    }

    /// The probe as one function every lookup calls (tools/rdna2spirv.py desc_probe): FNV-1a of the 8 words, then
    /// up to PROBES slots of 10 words (key[0..7], index, pad) after the mask word; a miss gives index 0
    pub fn desc_lookup_function(&mut self, f: Id) {
        let map = self.desc_map();
        let uint = self.t.uint;
        let fty = self.m.function_type_params(uint, &[uint; 8]);
        self.m
            .emit(Op::Function, &[uint, f, FunctionControl::None.word(), fty]);
        let params: Vec<Id> = (0..8)
            .map(|_| {
                let p = self.m.id();
                self.m.emit(Op::FunctionParameter, &[uint, p]);
                p
            })
            .collect();
        let entry = self.m.id();
        self.m.emit(Op::Label, &[entry]);
        let fptr = self.m.pointer(StorageClass::Function, uint);
        let (kv, iv) = (self.m.id(), self.m.id());
        self.m
            .emit(Op::Variable, &[fptr, kv, StorageClass::Function.word()]);
        self.m
            .emit(Op::Variable, &[fptr, iv, StorageClass::Function.word()]);
        self.new_block();
        let zero = self.u(0);
        self.m.emit(Op::Store, &[kv, zero]);
        self.m.emit(Op::Store, &[iv, zero]);
        let mut h = self.u(2_166_136_261);
        let prime = self.u(16_777_619);
        for &w in &params {
            let x = self.uop(Op::BitwiseXor, &[h, w]);
            h = self.uop(Op::IMul, &[x, prime]);
        }
        let sb_uint = self.m.pointer(StorageClass::StorageBuffer, uint);
        let word = |l: &mut Self, i: Id| {
            let z = l.u(0);
            let p = l.op(Op::AccessChain, sb_uint, &[map, z, i]);
            l.op(Op::Load, uint, &[p])
        };
        let mask = word(self, zero);
        let (head, body, hit, next, cont, end) = (
            self.m.id(),
            self.m.id(),
            self.m.id(),
            self.m.id(),
            self.m.id(),
            self.m.id(),
        );
        self.m.emit(Op::Branch, &[head]);
        self.m.emit(Op::Label, &[head]);
        self.m
            .emit(Op::LoopMerge, &[end, cont, LoopControl::None.word()]);
        self.m.emit(Op::Branch, &[body]);
        self.m.emit(Op::Label, &[body]);
        let k = self.op(Op::Load, uint, &[kv]);
        let s = self.uop(Op::IAdd, &[h, k]);
        let slot = self.uop(Op::BitwiseAnd, &[s, mask]);
        let k10 = self.u(10);
        let base = self.uop(Op::IMul, &[slot, k10]);
        let mut matched = self.bk(true);
        for (j, &w) in params.iter().enumerate() {
            let kj = self.u(1 + j as u32);
            let o = self.uop(Op::IAdd, &[base, kj]);
            let v = word(self, o);
            let e = self.bop(Op::IEqual, &[v, w]);
            matched = self.bop(Op::LogicalAnd, &[matched, e]);
        }
        self.m
            .emit(Op::SelectionMerge, &[next, SelectionControl::None.word()]);
        self.m.emit(Op::BranchConditional, &[matched, hit, next]);
        self.m.emit(Op::Label, &[hit]);
        let k9 = self.u(9);
        let o = self.uop(Op::IAdd, &[base, k9]);
        let v = word(self, o);
        self.m.emit(Op::Store, &[iv, v]);
        let kp = self.u(PROBES);
        self.m.emit(Op::Store, &[kv, kp]);
        self.m.emit(Op::Branch, &[next]);
        self.m.emit(Op::Label, &[next]);
        self.m.emit(Op::Branch, &[cont]);
        self.m.emit(Op::Label, &[cont]);
        let k2 = self.op(Op::Load, uint, &[kv]);
        let one = self.u(1);
        let k3 = self.uop(Op::IAdd, &[k2, one]);
        self.m.emit(Op::Store, &[kv, k3]);
        let more = self.bop(Op::ULessThan, &[k3, kp]);
        self.m.emit(Op::BranchConditional, &[more, head, end]);
        self.m.emit(Op::Label, &[end]);
        let r = self.op(Op::Load, uint, &[iv]);
        self.m.emit(Op::ReturnValue, &[r]);
        self.m.emit(Op::FunctionEnd, &[]);
    }

    // Whether T# word 1's FORMAT is a UINT or a SINT one
    fn format_class(&mut self, word1: Id) -> (Id, Id) {
        if let Some(&c) = self.fmt_cache.get(&word1) {
            return c;
        }
        let c = self.format_class_test(word1);
        self.fmt_cache.insert(word1, c);
        c
    }

    fn format_class_test(&mut self, word1: Id) -> (Id, Id) {
        (
            self.format_test(word1, &UINT_FORMATS),
            self.format_test(word1, &SINT_FORMATS),
        )
    }

    // Whether T# word 1's FORMAT is in a 512-bit table
    fn format_test(&mut self, word1: Id, table: &[u32; 16]) -> Id {
        let (k20, k9) = (self.u(20), self.u(9));
        let fmt = self.uop(Op::BitFieldUExtract, &[word1, k20, k9]);
        let k5 = self.u(5);
        let w = self.uop(Op::ShiftRightLogical, &[fmt, k5]);
        let k31 = self.u(31);
        let bit = self.uop(Op::BitwiseAnd, &[fmt, k31]);
        let mut m = self.u(0);
        for (i, &t) in table.iter().enumerate().filter(|e| *e.1 != 0) {
            let ki = self.u(i as u32);
            let is = self.bop(Op::IEqual, &[w, ki]);
            let kt = self.u(t);
            m = self.select_u(is, kt, m);
        }
        let s = self.uop(Op::ShiftRightLogical, &[m, bit]);
        let one = self.u(1);
        let b = self.uop(Op::BitwiseAnd, &[s, one]);
        self.ne0(b)
    }

    /// The dmask components as d16 halves (tools/rdna2spirv.py image_read_typed): float classes f16 by the format's
    /// rule (d16_norm_f16), integer ones saturated to 16 bits; two per register, low first, an odd last one keeping
    /// its register's high half
    fn write_components_d16(
        &mut self,
        img: &Img,
        v4u: Id,
        guard: Option<Bool>,
        class: u8,
        word1: Id,
    ) {
        let mut halves = Vec::new();
        for c in 0..4 {
            if img.dmask >> c & 1 == 0 {
                continue;
            }
            let x = self.m.value(Op::CompositeExtract, self.t.uint, &[v4u, c]);
            halves.push(match class {
                0 => {
                    let is_norm = self.format_test(word1, &super::format_tables::NORM_FORMATS);
                    let is_f32 = self.format_test(word1, &super::format_tables::F32_FORMATS);
                    self.d16_norm_f16(x, is_norm, is_f32)
                }
                1 => {
                    let k = self.u(0xFFFF);
                    self.ext(self.t.uint, crate::spirv::enums::Glsl::UMin, &[x, k])
                }
                _ => {
                    let (lo, hi) = (self.u(0xFFFF_8000), self.u(0x7FFF));
                    let c = self.ext(self.t.uint, crate::spirv::enums::Glsl::SClamp, &[x, lo, hi]);
                    let k = self.u(0xFFFF);
                    self.uop(Op::BitwiseAnd, &[c, k])
                }
            });
        }
        self.put_halves(img.data, &halves, guard, true);
    }

    // Pairs of 16-bit values into consecutive registers, low first; an odd last one keeps the high half or zeros it
    pub(super) fn put_halves(
        &mut self,
        first: u8,
        halves: &[Id],
        guard: Option<Bool>,
        keep_high: bool,
    ) {
        let k16 = self.u(16);
        for (i, pair) in halves.chunks(2).enumerate() {
            let reg = Reg::V(first + i as u8);
            let w = match pair {
                [lo, hi] => {
                    let hs = self.uop(Op::ShiftLeftLogical, &[*hi, k16]);
                    self.uop(Op::BitwiseOr, &[*lo, hs])
                }
                [lo] if keep_high => {
                    let old = self.get(reg);
                    let z = self.u(0);
                    self.uop(Op::BitFieldInsert, &[old, *lo, z, k16])
                }
                [lo] => *lo,
                _ => continue,
            };
            let w = match guard {
                Some(g) => {
                    let b = self.guard_on(g);
                    let old = self.get(reg);
                    self.select_u(b, w, old)
                }
                None => w,
            };
            self.set(reg, w);
        }
    }

    /// f16 of a decoded f32 for a d16 result: nearest even, except the two UNORM/SNORM quotients the hardware
    /// rounds once (1 ulp lower), and 32-bit float formats toward zero (measured on gfx1031 and gfx1036)
    pub(super) fn d16_norm_f16(&mut self, bits: Id, is_norm: Id, is_f32: Id) -> Id {
        let f = self.tof(bits);
        let rne = self.f16_bits(f, false);
        let rtz = self.mem_f16(f);
        let h = self.select_u(is_f32, rtz, rne);
        let k7f = self.u(0x7FFF_FFFF);
        let mag = self.uop(Op::BitwiseAnd, &[bits, k7f]);
        let [h0, h1] = super::format_tables::D16_NORM_HALFWAY;
        let (k0, k1) = (self.u(h0), self.u(h1));
        let a = self.bop(Op::IEqual, &[mag, k0]);
        let b = self.bop(Op::IEqual, &[mag, k1]);
        let hit = self.bop(Op::LogicalOr, &[a, b]);
        let both = self.bop(Op::LogicalAnd, &[hit, is_norm]);
        let one = self.u(1);
        let dn = self.uop(Op::ISub, &[h, one]);
        self.select_u(both, dn, h)
    }

    // The dmask components of a 4-vector into consecutive VGPRs where the guard holds
    fn write_components(&mut self, img: &Img, v4u: Id, guard: Option<Bool>) {
        let mut r = img.data;
        for c in 0..4 {
            if img.dmask >> c & 1 != 0 {
                let x = self.m.value(Op::CompositeExtract, self.t.uint, &[v4u, c]);
                let reg = Reg::V(r);
                let x = match guard {
                    Some(g) => {
                        let b = self.guard_on(g);
                        let old = self.get(reg);
                        self.select_u(b, x, old)
                    }
                    None => x,
                };
                self.set(reg, x);
                r += 1;
            }
        }
    }

    /// A read through the view class FORMAT picks (tools/rdna2spirv.py image_read_typed): sint, uint, else float,
    /// which also takes a lookup miss (index 0 holds an RGBA8_UNORM fallback)
    fn read_typed(
        &mut self,
        img: &Img,
        index: Id,
        guard: Option<Bool>,
        read: &dyn Fn(&mut Self, Id, u8) -> Id,
        view: &dyn Fn(&mut Self, u8) -> Id,
    ) -> R {
        let word1 = self.word(&img.rsrc, 1)?;
        // A hardware descriptor converts per its own format: one view class reads every format bit-exactly (d16
        // still packs per class here)
        if super::raw_descriptors() && !img.d16 {
            let im = view(self, 0);
            let r = read(self, im, 0);
            let u = self.op(Op::Bitcast, self.t.v4uint, &[r]);
            self.write_components(img, u, guard);
            return Ok(());
        }
        let (is_u, is_s) = self.format_class(word1);
        // a raw index is only a marker for the descriptor: the hardware reads a null T# as zero itself
        let hit = if super::raw_descriptors() {
            self.bk(true)
        } else {
            self.ne0(index)
        };
        let use_u = self.bop(Op::LogicalAnd, &[is_u, hit]);
        let use_s = self.bop(Op::LogicalAnd, &[is_s, hit]);
        let v4 = self.t.v4uint;
        let arm = |l: &mut Self, class: u8| {
            let im = view(l, class);
            let r = read(l, im, class);
            let u = l.op(Op::Bitcast, v4, &[r]);
            if img.d16 {
                l.write_components_d16(img, u, guard, class, word1);
            } else {
                l.write_components(img, u, guard);
            }
        };
        let (s_lbl, rest, e2, u_lbl, f_lbl, e3) = (
            self.m.id(),
            self.m.id(),
            self.m.id(),
            self.m.id(),
            self.m.id(),
            self.m.id(),
        );
        self.m
            .emit(Op::SelectionMerge, &[e2, SelectionControl::None.word()]);
        self.m.emit(Op::BranchConditional, &[use_s, s_lbl, rest]);
        self.m.emit(Op::Label, &[s_lbl]);
        self.scope_enter();
        arm(self, 2);
        self.m.emit(Op::Branch, &[e2]);
        self.m.emit(Op::Label, &[rest]);
        self.scope_arm();
        self.m
            .emit(Op::SelectionMerge, &[e3, SelectionControl::None.word()]);
        self.m.emit(Op::BranchConditional, &[use_u, u_lbl, f_lbl]);
        self.m.emit(Op::Label, &[u_lbl]);
        self.scope_enter();
        arm(self, 1);
        self.m.emit(Op::Branch, &[e3]);
        self.m.emit(Op::Label, &[f_lbl]);
        self.scope_arm();
        arm(self, 0);
        self.m.emit(Op::Branch, &[e3]);
        self.m.emit(Op::Label, &[e3]);
        self.scope_exit();
        self.m.emit(Op::Branch, &[e2]);
        self.m.emit(Op::Label, &[e2]);
        self.scope_exit();
        Ok(())
    }

    fn vec_of(&mut self, ty: Id, xs: &[Id]) -> Id {
        match xs.len() {
            1 => xs[0],
            n => {
                let vt = self.m.vector(ty, n as u32);
                self.op(Op::CompositeConstruct, vt, xs)
            }
        }
    }
}

pub fn lower(l: &mut Lower, inst: &Inst, name: &str, guard: Option<Bool>) -> Option<R> {
    if l.emu.is_none() && lane_ranges(inst).is_some_and(|r| !r.is_empty()) && is_image_op(name) {
        return Some(non_uniform(l, inst, name, guard));
    }
    lower_uniform(l, inst, name, guard)
}

/// The instructions lower_uniform handles
fn is_image_op(name: &str) -> bool {
    matches!(name, "image_load" | "image_load_mip" | "image_store" | "image_get_resinfo" | "image_get_lod")
        || name.starts_with("image_atomic_")
        || name.starts_with("image_gather4")
        || name.starts_with("image_sample")
}

/// The T# and S# ranges of an image instruction held in per-lane scalars (ir::waterfalls)
fn lane_ranges(inst: &Inst) -> Option<Vec<(u8, u8)>> {
    let Fields::Image { rsrc, sampler, .. } = &inst.fields else { return None };
    let mut out = Vec::new();
    for op in [Some(rsrc), sampler.as_ref()].into_iter().flatten() {
        if let Operand::Scalar { code, dwords } = *op
            && super::insn::lane_scalar(code)
        {
            out.push((code, dwords));
        }
    }
    Some(out)
}

/// An image instruction through a per-lane T# or S# (a waterfall loop made one pass, ir::waterfalls): the lanes in
/// EXEC loop, each round taking the first running lane's descriptor words (OpGroupNonUniformBroadcastFirst, which
/// picks among the invocations running together), and the lanes whose words are the same run the instruction with
/// them, uniform, and leave. The image operations take one descriptor per wave, as the console's waterfall did.
fn non_uniform(l: &mut Lower, inst: &Inst, name: &str, guard: Option<Bool>) -> R {
    let ranges = lane_ranges(inst).ok_or(())?;
    let outer = match guard {
        Some(g) => {
            let on = l.guard_on(g);
            let (enter, skip) = (l.m.id(), l.m.id());
            l.m.emit(Op::SelectionMerge, &[skip, SelectionControl::None.word()]);
            l.m.emit(Op::BranchConditional, &[on, enter, skip]);
            l.m.emit(Op::Label, &[enter]);
            l.scope_enter();
            Some(skip)
        }
        None => None,
    };
    let (head, body, run, next, cont, merge) = (l.m.id(), l.m.id(), l.m.id(), l.m.id(), l.m.id(), l.m.id());
    l.m.emit(Op::Branch, &[head]);
    l.m.emit(Op::Label, &[head]);
    l.m.emit(Op::LoopMerge, &[merge, cont, LoopControl::None.word()]);
    l.m.emit(Op::Branch, &[body]);
    l.m.emit(Op::Label, &[body]);
    l.scope_enter();
    let mut same = l.m.constant_bool(true);
    let mut firsts = Vec::new();
    for &(code, n) in &ranges {
        for k in 0..n {
            let reg = Reg::S(code + k);
            l.forget(reg);
            let w = l.get(reg);
            let f = l.broadcast_first(w);
            let eq = l.bop(Op::IEqual, &[w, f]);
            same = l.bop(Op::LogicalAnd, &[same, eq]);
            firsts.push((reg, f));
        }
    }
    l.m.emit(Op::SelectionMerge, &[next, SelectionControl::None.word()]);
    l.m.emit(Op::BranchConditional, &[same, run, next]);
    l.m.emit(Op::Label, &[run]);
    l.scope_enter();
    // the same words as this lane's, now known to be one value for the wave
    for (reg, f) in firsts {
        l.set(reg, f);
    }
    let r = lower_uniform(l, inst, name, None).ok_or(())?;
    l.scope_exit();
    r?;
    l.m.emit(Op::Branch, &[merge]);
    l.m.emit(Op::Label, &[next]);
    l.m.emit(Op::Branch, &[cont]);
    l.m.emit(Op::Label, &[cont]);
    l.m.emit(Op::Branch, &[head]);
    l.m.emit(Op::Label, &[merge]);
    l.scope_exit();
    if let Some(skip) = outer {
        l.m.emit(Op::Branch, &[skip]);
        l.m.emit(Op::Label, &[skip]);
        l.scope_exit();
    }
    l.new_block();
    Ok(())
}

fn lower_uniform(l: &mut Lower, inst: &Inst, name: &str, guard: Option<Bool>) -> Option<R> {
    let r = match name {
        "image_load" | "image_load_mip" => load(l, inst, name == "image_load_mip", guard),
        "image_store" => store(l, inst, guard),
        "image_get_resinfo" => resinfo(l, inst, guard),
        "image_get_lod" => get_lod(l, inst, guard),
        "image_bvh_intersect_ray" | "image_bvh64_intersect_ray" => {
            super::bvh::lower(l, inst, name, guard)
        }
        _ if name.starts_with("image_atomic_") => {
            atomic(l, inst, &name["image_atomic_".len()..], guard)
        }
        "image_gather4_lz" | "image_gather4_lz_o" | "image_gather4_l" | "image_gather4_l_o" => {
            sample(l, inst, name, guard)
        }
        _ if name.starts_with("image_sample") => sample(l, inst, name, guard),
        _ => return None,
    };
    Some(r)
}

// [width, height, depth, levels] of the mip in the address VGPR, as gfx1036 returns them: past the view's last level
// the sizes are 0 (and not queried, which SPIR-V leaves undefined), a 2D image's depth is 0, and a 2D array's is its
// layer count minified like a 3D depth by BASE_LEVEL (T# word 3 [15:12]) + level
fn resinfo(l: &mut Lower, inst: &Inst, guard: Option<Bool>) -> R {
    let img = decode(inst).map_err(|_| ())?;
    let array = match (img.view, img.cube) {
        (View::D2, _) => false,
        (View::D2Array, false) => true,
        _ => return Err(()),
    };
    if img.a16 || img.d16 {
        return Err(());
    }
    let level = l.get(*img.addr.first().ok_or(())?);
    let index = l.image_index(&img)?;
    l.need(Capability::ImageQuery);
    let im = l.load_image(Binding::Sampled(img.view, 0), index);
    let sint = l.sint();
    let levels = l.op(Op::ImageQueryLevels, sint, &[im]);
    let levels = l.op(Op::Bitcast, l.t.uint, &[levels]);
    let ok = l.bop(Op::ULessThan, &[level, levels]);
    let z = l.u(0);
    let safe = l.select_u(ok, level, z);
    let safe = l.op(Op::Bitcast, sint, &[safe]);
    let n = if array { 3 } else { 2 };
    let vt = l.m.vector(sint, n);
    let size = l.op(Op::ImageQuerySizeLod, vt, &[im, safe]);
    let mut vals = Vec::new();
    for axis in 0..n {
        let e = l.m.value(Op::CompositeExtract, sint, &[size, axis]);
        vals.push(l.op(Op::Bitcast, l.t.uint, &[e]));
    }
    if array {
        let w3 = l.word(&img.rsrc, 3)?;
        let (k12, k4) = (l.u(12), l.u(4));
        let base = l.uop(Op::BitFieldUExtract, &[w3, k12, k4]);
        let shift = l.uop(Op::IAdd, &[base, level]);
        let mini = l.uop(Op::ShiftRightLogical, &[vals[2], shift]);
        let one = l.u(1);
        vals[2] = l.ext(l.t.uint, crate::spirv::enums::Glsl::UMax, &[mini, one]);
    } else {
        vals.push(z);
    }
    for v in vals.iter_mut() {
        *v = l.select_u(ok, *v, z);
    }
    vals.push(levels);
    let mut reg = img.data;
    for (c, &v) in vals.iter().enumerate() {
        if img.dmask >> c & 1 != 0 {
            let r = Reg::V(reg);
            let v = match guard {
                Some(g) => {
                    let b = l.guard_on(g);
                    let old = l.get(r);
                    l.select_u(b, v, old)
                }
                None => v,
            };
            l.set(r, v);
            reg += 1;
        }
    }
    Ok(())
}

// The address words, or under a16 their 16-bit halves, low first: integer coordinates (and a mip level)
fn int_address(l: &mut Lower, img: &Img) -> Vec<Id> {
    let words: Vec<Id> = img.addr.iter().map(|&r| l.get(r)).collect();
    if !img.a16 {
        return words;
    }
    let (m, k16) = (l.u(0xFFFF), l.u(16));
    words
        .iter()
        .flat_map(|&w| {
            let lo = l.uop(Op::BitwiseAnd, &[w, m]);
            let hi = l.uop(Op::ShiftRightLogical, &[w, k16]);
            [lo, hi]
        })
        .collect()
}

fn load(l: &mut Lower, inst: &Inst, mip: bool, guard: Option<Bool>) -> R {
    let img = decode(inst).map_err(|why| {
        l.unsupported.insert(format!("{}:{why}", inst.name()));
    })?;
    // glc: a coherent read through the storage view the stores write (tools/rdna2spirv.py image_load_coherent): a
    // sampled read has no coherent form. One mip only, so a glc image_load_mip stays refused
    if img.glc && mip {
        l.unsupported.insert(format!("{}:glc", inst.name()));
        return Err(());
    }
    let n = img.view.coords();
    let address = int_address(l, &img);
    if address.len() < n + usize::from(mip) {
        return Err(());
    }
    let sint = l.sint();
    let coords: Vec<Id> = address[..n]
        .iter()
        .map(|&x| l.op(Op::Bitcast, sint, &[x]))
        .collect();
    let lod = if mip {
        l.op(Op::Bitcast, sint, &[address[n]])
    } else {
        let z = l.u(0);
        l.op(Op::Bitcast, sint, &[z])
    };
    let iv = l.vec_of(sint, &coords);
    let index = l.image_index(&img)?;
    let view = img.view;
    if img.glc {
        l.need(Capability::StorageImageReadWithoutFormat);
        return l.read_typed(
            &img,
            index,
            guard,
            &|l, im, class| {
                let ty = l.component_type(class);
                let v4 = l.m.vector(ty, 4);
                l.op(Op::ImageRead, v4, &[im, iv])
            },
            &|l, class| {
                let var = l.image_array(Binding::Storage(view, class));
                if l.coherent.insert(var) {
                    l.m.decorate(var, Decoration::Coherent, &[]);
                }
                l.load_image(Binding::Storage(view, class), index)
            },
        );
    }
    l.read_typed(
        &img,
        index,
        guard,
        &|l, im, class| {
            let ty = l.component_type(class);
            let v4 = l.m.vector(ty, 4);
            l.op(
                Op::ImageFetch,
                v4,
                &[im, iv, ImageOperands::Lod.word(), lod],
            )
        },
        &|l, class| l.load_image(Binding::Sampled(view, class), index),
    )
}

// tools/rdna2spirv.py image_store: the view class FORMAT picks, the dmask components from consecutive VGPRs and the
// rest 0, inside the guard
fn store(l: &mut Lower, inst: &Inst, guard: Option<Bool>) -> R {
    let img = decode(inst).map_err(|why| {
        l.unsupported.insert(format!("{}:{why}", inst.name()));
    })?;
    let n = img.view.coords();
    let address = int_address(l, &img);
    if address.len() < n {
        return Err(());
    }
    let sint = l.sint();
    let coords: Vec<Id> = address[..n]
        .iter()
        .map(|&x| l.op(Op::Bitcast, sint, &[x]))
        .collect();
    let iv = l.vec_of(sint, &coords);
    let v4f_t = l.m.vector(l.t.float, 4);
    let v4s_t = l.m.vector(sint, 4);
    let (v4u, v4f, v4s) = if img.d16 {
        // The enabled components in consecutive 16-bit halves, low first: f16 widened for the float view,
        // zero-extended for uint, sign-extended for sint
        let (mut fv, mut uv, mut sv) = (Vec::new(), Vec::new(), Vec::new());
        let mut pos = 0u8;
        for c in 0..4 {
            if img.dmask >> c & 1 != 0 {
                let r = l.get(Reg::V(img.data + pos / 2));
                let off = 16 * u32::from(pos % 2);
                let u = l.field(r, off, 16, false);
                let si = l.field(r, off, 16, true);
                let pair = l.unpack_half2(u);
                let f = l.m.value(Op::CompositeExtract, l.t.float, &[pair, 0]);
                fv.push(f);
                uv.push(u);
                sv.push(si);
                pos += 1;
            } else {
                fv.push(l.fk(0.0));
                let z = l.u(0);
                uv.push(z);
                sv.push(z);
            }
        }
        let v4u = l.vec_of(l.t.uint, &uv);
        let v4f = l.op(Op::CompositeConstruct, v4f_t, &fv);
        let s4 = l.vec_of(l.t.uint, &sv);
        let v4s = l.op(Op::Bitcast, v4s_t, &[s4]);
        (v4u, v4f, v4s)
    } else {
        let mut vals = Vec::new();
        let mut r = img.data;
        for c in 0..4 {
            vals.push(if img.dmask >> c & 1 != 0 {
                r += 1;
                l.get(Reg::V(r - 1))
            } else {
                l.u(0)
            });
        }
        let v4u = l.vec_of(l.t.uint, &vals);
        let v4f = l.op(Op::Bitcast, v4f_t, &[v4u]);
        let v4s = l.op(Op::Bitcast, v4s_t, &[v4u]);
        (v4u, v4f, v4s)
    };
    let index = l.image_index(&img)?;
    let word1 = l.word(&img.rsrc, 1)?;
    let (is_u, is_s) = l.format_class(word1);
    let go = match guard {
        Some(g) => l.guard_on(g),
        None => l.bk(true),
    };
    let go = l.bound_only(go, index);
    let merge = l.begin_if(go);
    let view = img.view;
    let glc = img.glc;
    let write = |l: &mut Lower, class: u8, texel: Id| {
        if glc {
            let var = l.image_array(Binding::Storage(view, class));
            if l.coherent.insert(var) {
                l.m.decorate(var, Decoration::Coherent, &[]);
            }
        }
        let im = l.load_image(Binding::Storage(view, class), index);
        l.m.emit(Op::ImageWrite, &[im, iv, texel]);
    };
    if super::raw_descriptors() {
        write(l, 0, v4f);
        l.end_if(merge);
        return Ok(());
    }
    let (s_lbl, rest, e2, u_lbl, f_lbl, e3) =
        (l.m.id(), l.m.id(), l.m.id(), l.m.id(), l.m.id(), l.m.id());
    l.m.emit(Op::SelectionMerge, &[e2, SelectionControl::None.word()]);
    l.m.emit(Op::BranchConditional, &[is_s, s_lbl, rest]);
    l.m.emit(Op::Label, &[s_lbl]);
    l.scope_enter();
    write(l, 2, v4s);
    l.m.emit(Op::Branch, &[e2]);
    l.m.emit(Op::Label, &[rest]);
    l.scope_arm();
    l.m.emit(Op::SelectionMerge, &[e3, SelectionControl::None.word()]);
    l.m.emit(Op::BranchConditional, &[is_u, u_lbl, f_lbl]);
    l.m.emit(Op::Label, &[u_lbl]);
    l.scope_enter();
    write(l, 1, v4u);
    l.m.emit(Op::Branch, &[e3]);
    l.m.emit(Op::Label, &[f_lbl]);
    l.scope_arm();
    write(l, 0, v4f);
    l.m.emit(Op::Branch, &[e3]);
    l.m.emit(Op::Label, &[e3]);
    l.scope_exit();
    l.m.emit(Op::Branch, &[e2]);
    l.m.emit(Op::Label, &[e2]);
    l.scope_exit();
    l.end_if(merge);
    Ok(())
}

// Address order (GFX10 MIMG): texel offset, bias, z-compare, gradients, coordinates, then LOD or clamp. In a pixel
// shader the implicit forms take their LOD from derivatives; compute programs have none, so those sample LOD 0, or
// the bias, raised to the clamp (tools/rdna2spirv.py image_op). 2D samples without a bias, clamp, gradients or
// offset, and 2D gathers, pick the view class from FORMAT; the rest read the float view
// A refusal that says which part of the instruction the lowering has no form for
fn refuse(l: &mut Lower, inst: &Inst, why: &str) -> R {
    l.unsupported.insert(format!("{}:{why}", inst.name()));
    Err(())
}

fn sample(l: &mut Lower, inst: &Inst, name: &str, guard: Option<Bool>) -> R {
    let img = decode(inst).map_err(|why| {
        l.unsupported.insert(format!("{}:{why}", inst.name()));
    })?;
    let gather = name.starts_with("image_gather4");
    let mut kind = name
        .trim_start_matches("image_sample")
        .trim_start_matches("image_gather4");
    let offset_form = kind.ends_with("_o");
    kind = kind.trim_end_matches("_o");
    let clamp = kind.ends_with("_cl");
    kind = kind.trim_end_matches("_cl");
    if img.glc {
        return refuse(l, inst, "glc");
    }
    if !matches!(
        kind,
        "" | "_lz" | "_l" | "_b" | "_c" | "_c_lz" | "_c_l" | "_c_b" | "_d"
    ) {
        return refuse(l, inst, "form");
    }
    let n = img.view.coords();
    let has_bias = matches!(kind, "_b" | "_c_b");
    let compare = kind.starts_with("_c");
    let grads = kind == "_d";
    let grad_width = match img.view {
        View::D1 => 1,
        View::D3 => 3,
        _ => 2,
    };
    let words: Vec<Id> = img.addr.iter().map(|&r| l.get(r)).collect();
    let mut f: Vec<Id> = if img.a16 {
        // tools/rdna2spirv.py: a texel offset, z-compare and gradients keep a whole dword, a bias is the low half
        // of its own, the coordinates and LOD or clamp come in f16 pairs, low half first
        let w_off = usize::from(offset_form);
        let w_bias = usize::from(has_bias);
        let whole = w_off + w_bias + usize::from(compare) + if grads { 2 * grad_width } else { 0 };
        let mut out = Vec::new();
        for (i, &w) in words.iter().enumerate() {
            let bias = (w_off..w_off + w_bias).contains(&i);
            if i < whole && !bias {
                out.push(l.tof(w));
                continue;
            }
            let pair = l.unpack_half2(w);
            for k in if i < whole { 0..1 } else { 0..2 } {
                out.push(l.m.value(Op::CompositeExtract, l.t.float, &[pair, k]));
            }
        }
        out
    } else {
        words.iter().map(|&w| l.tof(w)).collect()
    };
    // The texel offset: signed 6-bit fields, x in [5:0], y in [13:8], z in [21:16]
    let offset = if offset_form {
        if f.is_empty() {
            return refuse(l, inst, "offset");
        }
        let word = l.tou(f.remove(0));
        let k6 = l.u(6);
        let sint = l.sint();
        let comps = match img.view {
            View::D1 => 1,
            View::D3 => 3,
            _ => 2,
        };
        let parts: Vec<Id> = (0..comps)
            .map(|k| {
                let ko = l.u(8 * k);
                let v = l.uop(Op::BitFieldSExtract, &[word, ko, k6]);
                l.op(Op::Bitcast, sint, &[v])
            })
            .collect();
        l.need(Capability::ImageGatherExtended);
        Some(if comps == 1 {
            parts[0]
        } else {
            let vt = l.m.vector(sint, comps);
            l.op(Op::CompositeConstruct, vt, &parts)
        })
    } else {
        None
    };
    let bias = if has_bias { Some(f.remove(0)) } else { None };
    let dref = if compare { Some(f.remove(0)) } else { None };
    let gradients = if grads {
        if f.len() < 2 * grad_width {
            return refuse(l, inst, "gradients");
        }
        let g: Vec<Id> = f.drain(..2 * grad_width).collect();
        let dx = l.vec_of(l.t.float, &g[..grad_width]);
        let dy = l.vec_of(l.t.float, &g[grad_width..]);
        Some((dx, dy))
    } else {
        None
    };
    if f.len() < n {
        return refuse(l, inst, "coordinates");
    }
    let minlod = if clamp {
        if !matches!(kind, "" | "_b" | "_c" | "_c_b" | "_d") {
            return refuse(l, inst, "clamp form");
        }
        l.need(Capability::MinLod);
        match f.get(n) {
            Some(&m) => Some(m),
            None => return refuse(l, inst, "clamp operand"),
        }
    } else {
        None
    };
    if img.cube {
        let one = l.fk(1.0);
        let s = l.fop(Op::FSub, &[f[0], one]);
        let t = l.fop(Op::FSub, &[f[1], one]);
        let eighth = l.fk(0.125);
        let q = l.fop(Op::FMul, &[f[2], eighth]);
        let fl = l.ext(l.t.float, crate::spirv::enums::Glsl::Floor, &[q]);
        let two = l.fk(2.0);
        let d = l.fop(Op::FMul, &[fl, two]);
        let layer = l.fop(Op::FSub, &[f[2], d]);
        f[0] = s;
        f[1] = t;
        f[2] = layer;
    }
    let implicit = l.frag.is_some() && matches!(kind, "" | "_b" | "_c" | "_c_b") && !gather;
    let lod = match kind {
        "_l" | "_c_l" => *f.get(n).ok_or(())?,
        "_b" | "_c_b" => bias.ok_or(())?,
        _ => l.fk(0.0),
    };
    // Without derivatives the clamp raises the base LOD
    let lod = match minlod {
        Some(m) if !implicit && !grads => {
            l.ext(l.t.float, crate::spirv::enums::Glsl::FMax, &[lod, m])
        }
        _ => lod,
    };
    let uv = l.vec_of(l.t.float, &f[..n]);
    let typed = img.view == View::D2
        && (gather || (matches!(kind, "" | "_l" | "_lz") && !clamp && offset.is_none()));
    // Derivatives before the per-format branch, where they would be taken in divergent control flow. A raw T# reads
    // without that branch (read_typed) unless d16, so its sample keeps implicit LOD (RADV moves derivatives out of
    // divergent flow itself: fix_derivs_in_divergent_cf)
    let typed_grads = if typed && implicit && (!super::raw_descriptors() || img.d16) {
        let vt = l.m.vector(l.t.float, 2);
        Some((l.op(Op::DPdx, vt, &[uv]), l.op(Op::DPdy, vt, &[uv])))
    } else {
        None
    };
    // Image operands in mask order: Bias or Lod or Grad, Offset, MinLod
    let operands = move |l: &mut Lower| -> Vec<Id> {
        let mut mask = 0;
        let mut vals = Vec::new();
        if let Some((dx, dy)) = gradients.or(typed_grads) {
            mask |= ImageOperands::Grad.word();
            vals.extend([dx, dy]);
        } else if implicit {
            if let Some(b) = bias {
                mask |= ImageOperands::Bias.word();
                vals.push(b);
            }
        } else {
            mask |= ImageOperands::Lod.word();
            vals.push(lod);
        }
        if let Some(o) = offset {
            mask |= ImageOperands::Offset.word();
            vals.push(o);
        }
        if let Some(m) = minlod.filter(|_| implicit || grads) {
            mask |= ImageOperands::MinLod.word();
            vals.push(m);
        }
        let _ = l;
        if mask == 0 {
            return vec![];
        }
        let mut out = vec![mask];
        out.extend(vals);
        out
    };
    let explicit = !implicit || typed_grads.is_some() || grads;
    let index = l.image_index(&img)?;
    let smp_index = l.desc_index(img.sampler.as_ref().ok_or(())?, 4)?;
    let smp = l.load_sampler(smp_index);
    let view = img.view;
    let sampled = |l: &mut Lower, im: Id, class: u8| {
        let ity = l.image_type_of(Binding::Sampled(view, class));
        let sty = l.m.sampled_image_type(ity);
        l.op(Op::SampledImage, sty, &[im, smp])
    };
    if let Some(dref) = dref {
        if img.dmask != 1 {
            return refuse(l, inst, "compare dmask");
        }
        let im = l.load_image(Binding::Sampled(view, 0), index);
        let si = sampled(l, im, 0);
        let mut ops = vec![si, uv, dref];
        ops.extend(operands(l));
        let d = l.fop(
            if explicit {
                Op::ImageSampleDrefExplicitLod
            } else {
                Op::ImageSampleDrefImplicitLod
            },
            &ops,
        );
        // d16: the compare result as an f16 in the low half
        let u = if img.d16 {
            l.f16_bits(d, false)
        } else {
            l.tou(d)
        };
        let reg = Reg::V(img.data);
        let u = match guard {
            Some(g) => {
                let b = l.guard_on(g);
                let old = l.get(reg);
                l.select_u(b, u, old)
            }
            None => u,
        };
        l.set(reg, u);
        return Ok(());
    }
    if gather && img.dmask.count_ones() != 1 {
        return refuse(l, inst, "gather dmask");
    }
    if gather && kind == "_l" {
        if view != View::D2 || img.cube {
            return refuse(l, inst, "gather_l view");
        }
        return gather_l(l, &img, index, uv, lod, offset, guard);
    }
    let component = img.dmask.trailing_zeros();
    let read = |l: &mut Lower, im: Id, class: u8| {
        let ty = l.component_type(class);
        let v4 = l.m.vector(ty, 4);
        let si = sampled(l, im, class);
        if gather {
            let c = l.u(component);
            match offset {
                Some(o) => l.op(
                    Op::ImageGather,
                    v4,
                    &[si, uv, c, ImageOperands::Offset.word(), o],
                ),
                None => l.op(Op::ImageGather, v4, &[si, uv, c]),
            }
        } else {
            let mut ops = vec![si, uv];
            ops.extend(operands(l));
            l.op(
                if explicit {
                    Op::ImageSampleExplicitLod
                } else {
                    Op::ImageSampleImplicitLod
                },
                v4,
                &ops,
            )
        }
    };
    if typed {
        let gather_img = Img {
            dmask: if gather { 0xF } else { img.dmask },
            ..img
        };
        return l.read_typed(&gather_img, index, guard, &read, &|l, class| {
            l.load_image(Binding::Sampled(view, class), index)
        });
    }
    let im = l.load_image(Binding::Sampled(view, 0), index);
    let r = read(l, im, 0);
    let u = l.op(Op::Bitcast, l.t.v4uint, &[r]);
    let out = Img {
        dmask: if gather { 0xF } else { img.dmask },
        ..img
    };
    if out.d16 {
        // f16 nearest even, two per register, an odd last one over a zero high half (tools/rdna2spirv.py)
        let mut halves = Vec::new();
        for c in 0..4 {
            if out.dmask >> c & 1 != 0 {
                let x = l.m.value(Op::CompositeExtract, l.t.uint, &[u, c]);
                let f = l.tof(x);
                halves.push(l.f16_bits(f, false));
            }
        }
        l.put_halves(out.data, &halves, guard, false);
    } else {
        l.write_components(&out, u, guard);
    }
    Ok(())
}

// (clamped, unclamped) LOD of a 2D or 2D array sample as OpImageQueryLod gives it, the layer no part of it; a pixel
// shader's only (tools/rdna2spirv.py image_get_lod)
fn get_lod(l: &mut Lower, inst: &Inst, guard: Option<Bool>) -> R {
    let img = decode(inst).map_err(|_| ())?;
    if l.frag.is_none() || img.cube || !matches!(img.view, View::D2 | View::D2Array) {
        return Err(());
    }
    let v2 = l.m.vector(l.t.float, 2);
    let uv = if img.a16 {
        let w = l.get(*img.addr.first().ok_or(())?);
        l.unpack_half2(w)
    } else {
        if img.addr.len() < 2 {
            return Err(());
        }
        let f: Vec<Id> = img.addr[..2]
            .iter()
            .map(|&r| {
                let u = l.get(r);
                l.tof(u)
            })
            .collect();
        l.op(Op::CompositeConstruct, v2, &f)
    };
    let index = l.image_index(&img)?;
    let smp_index = l.desc_index(img.sampler.as_ref().ok_or(())?, 4)?;
    let smp = l.load_sampler(smp_index);
    let im = l.load_image(Binding::Sampled(img.view, 0), index);
    let ity = l.image_type_of(Binding::Sampled(img.view, 0));
    let sty = l.m.sampled_image_type(ity);
    let si = l.op(Op::SampledImage, sty, &[im, smp]);
    l.need(Capability::ImageQuery);
    let q = l.op(Op::ImageQueryLod, v2, &[si, uv]);
    let v2u = l.m.vector(l.t.uint, 2);
    let qu = l.op(Op::Bitcast, v2u, &[q]);
    let x = l.m.value(Op::CompositeExtract, l.t.uint, &[qu, 0]);
    let y = l.m.value(Op::CompositeExtract, l.t.uint, &[qu, 1]);
    let z = l.u(0);
    let v4 = l.m.value(Op::CompositeConstruct, l.t.v4uint, &[x, y, z, z]);
    let out = Img {
        dmask: img.dmask & 3,
        ..img
    };
    l.write_components(&out, v4, guard);
    Ok(())
}

// image_gather4_l (tools/rdna2spirv.py): Vulkan gathers take no LOD, so the 2x2 footprint is fetched at mip
// round(LOD) (ties up, after the S#'s MIN_LOD/MAX_LOD), clamped to the view's levels, in gather order (u0,v1) (u1,v1)
// (u1,v0) (u0,v0), each texel through the S#'s CLAMP_X/CLAMP_Y address mode, border taps the border colour's channel.
// The S# is read at run time: the half-border modes clamp to the edge and a border colour from the table is
// transparent black (the Python translator's run-time approximations)
fn gather_l(
    l: &mut Lower,
    img: &Img,
    index: Id,
    uv: Id,
    lod: Id,
    offset: Option<Id>,
    guard: Option<Bool>,
) -> R {
    use crate::spirv::enums::Glsl;
    let smp = img.sampler.ok_or(())?;
    let (w0, w1, w3) = (l.word(&smp, 0)?, l.word(&smp, 1)?, l.word(&smp, 3)?);
    let k3 = l.u(3);
    let mode = |l: &mut Lower, at: u32| {
        let ko = l.u(at);
        l.uop(Op::BitFieldUExtract, &[w0, ko, k3])
    };
    let (mx, my) = (mode(l, 0), mode(l, 3));
    let sint = l.sint();
    let v2i = l.m.vector(sint, 2);
    let v2f = l.m.vector(l.t.float, 2);
    let si = |l: &mut Lower, x: i32| l.u(x as u32);
    let to_i = |l: &mut Lower, x: Id| l.op(Op::Bitcast, sint, &[x]);
    l.need(Capability::ImageQuery);
    let im0 = l.load_image(Binding::Sampled(View::D2, 0), index);
    let levels = l.op(Op::ImageQueryLevels, sint, &[im0]);
    let one_u = si(l, 1);
    let one = to_i(l, one_u);
    let last = l.op(Op::ISub, sint, &[levels, one]);
    // FMax then FMin, not FClamp: an AMD driver miscompiled the run-time FClamp here (Python #1032)
    let (k12, scale) = (l.u(12), l.fk(1.0 / 256.0));
    let mut limits = [0; 2];
    for (i, at) in [0u32, 12].into_iter().enumerate() {
        let ko = l.u(at);
        let raw = l.uop(Op::BitFieldUExtract, &[w1, ko, k12]);
        let f = l.fop(Op::ConvertUToF, &[raw]);
        limits[i] = l.fop(Op::FMul, &[f, scale]);
    }
    let lo = l.ext(l.t.float, Glsl::FMax, &[lod, limits[0]]);
    let lod = l.ext(l.t.float, Glsl::FMin, &[lo, limits[1]]);
    // floor + (fraction >= 0.5): exact, where Floor(lod + 0.5) rounds the sum
    let rl = l.ext(l.t.float, Glsl::Floor, &[lod]);
    let fr = l.fop(Op::FSub, &[lod, rl]);
    let half = l.fk(0.5);
    let up = l.bop(Op::FOrdGreaterThanEqual, &[fr, half]);
    let fl = l.op(Op::ConvertFToS, sint, &[rl]);
    let zero_u = si(l, 0);
    let zero = to_i(l, zero_u);
    let inc = l.op(Op::Select, sint, &[up, one, zero]);
    let mi = l.op(Op::IAdd, sint, &[fl, inc]);
    let mz = l.ext(sint, Glsl::SMax, &[mi, zero]);
    let mip = l.ext(sint, Glsl::SMin, &[mz, last]);
    let size = l.op(Op::ImageQuerySizeLod, v2i, &[im0, mip]);
    let szf = l.op(Op::ConvertSToF, v2f, &[size]);
    let st = l.op(Op::FMul, v2f, &[uv, szf]);
    let halves = l.op(Op::CompositeConstruct, v2f, &[half, half]);
    let st = l.op(Op::FSub, v2f, &[st, halves]);
    let flo = l.ext(v2f, Glsl::Floor, &[st]);
    let mut i0 = l.op(Op::ConvertFToS, v2i, &[flo]);
    if let Some(o) = offset {
        i0 = l.op(Op::IAdd, v2i, &[i0, o]);
    }
    let ones = l.op(Op::CompositeConstruct, v2i, &[one, one]);
    let i1 = l.op(Op::IAdd, v2i, &[i0, ones]);
    let comp = |l: &mut Lower, v: Id, k: u32| l.m.value(Op::CompositeExtract, sint, &[v, k]);
    let (x0, y0, x1, y1) = (
        comp(l, i0, 0),
        comp(l, i0, 1),
        comp(l, i1, 0),
        comp(l, i1, 1),
    );
    let (sx, sy) = (comp(l, size, 0), comp(l, size, 1));
    let ax = [gather_addr(l, x0, sx, mx), gather_addr(l, x1, sx, mx)];
    let ay = [gather_addr(l, y0, sy, my), gather_addr(l, y1, sy, my)];
    let mut taps = Vec::new();
    for (x, y) in [
        (ax[0], ay[1]),
        (ax[1], ay[1]),
        (ax[1], ay[0]),
        (ax[0], ay[0]),
    ] {
        let c = l.op(Op::CompositeConstruct, v2i, &[x.0, y.0]);
        let out = l.bop(Op::LogicalOr, &[x.1, y.1]);
        taps.push((c, out));
    }
    // BORDER_COLOR_TYPE (S# word 3 [31:30]): 1 opaque black, 2 opaque white
    let ch = img.dmask.trailing_zeros();
    let k30 = l.u(30);
    let bkind = l.uop(Op::ShiftRightLogical, &[w3, k30]);
    let k2 = l.u(2);
    let mut border_one = l.bop(Op::IEqual, &[bkind, k2]);
    if ch == 3 {
        let black = l.bop(Op::IEqual, &[bkind, one_u]);
        border_one = l.bop(Op::LogicalOr, &[border_one, black]);
    }
    let read = move |l: &mut Lower, im: Id, class: u8| {
        let ty = l.component_type(class);
        let v4 = l.m.vector(ty, 4);
        let (z, o) = if class == 0 {
            (l.fk(0.0), l.fk(1.0))
        } else {
            (l.u(0), l.u(1))
        };
        let (z, o) = if class == 2 {
            (l.op(Op::Bitcast, ty, &[z]), l.op(Op::Bitcast, ty, &[o]))
        } else {
            (z, o)
        };
        let border = l.op(Op::Select, ty, &[border_one, o, z]);
        let mut parts = Vec::new();
        for &(c, out) in &taps {
            let t = l.op(Op::ImageFetch, v4, &[im, c, ImageOperands::Lod.word(), mip]);
            let x = l.m.value(Op::CompositeExtract, ty, &[t, ch]);
            parts.push(l.op(Op::Select, ty, &[out, border, x]));
        }
        l.op(Op::CompositeConstruct, v4, &parts)
    };
    let gather_img = Img {
        dmask: 0xF,
        ..img.clone()
    };
    l.read_typed(&gather_img, index, guard, &read, &|l, class| {
        l.load_image(Binding::Sampled(View::D2, class), index)
    })
}

// A texel coordinate through a run-time address mode on an axis of n texels: 0 wrap, 1 mirror, 2 clamp, 3 mirror
// once, 6 clamp border, 7 mirror once border (the half-border modes clamp); and whether a border mode puts it outside
fn gather_addr(l: &mut Lower, c: Id, n: Id, mode: Id) -> (Id, Id) {
    use crate::spirv::enums::Glsl;
    let sint = l.sint();
    let iu = |l: &mut Lower, x: u32| {
        let u = l.u(x);
        l.op(Op::Bitcast, sint, &[u])
    };
    let (zero, one) = (iu(l, 0), iu(l, 1));
    let nm1 = l.op(Op::ISub, sint, &[n, one]);
    // SRem plus the period when negative: an AMD driver gave OpSMod the dividend's sign (Python)
    let modulo = |l: &mut Lower, x: Id, m: Id| {
        let r = l.op(Op::SRem, sint, &[x, m]);
        let neg = l.bop(Op::SLessThan, &[r, zero]);
        let up = l.op(Op::IAdd, sint, &[r, m]);
        l.op(Op::Select, sint, &[neg, up, r])
    };
    let clamp = l.ext(sint, Glsl::SClamp, &[c, zero, nm1]);
    let wrap = modulo(l, c, n);
    let n2 = l.op(Op::IAdd, sint, &[n, n]);
    let p = modulo(l, c, n2);
    let hi = l.op(Op::ISub, sint, &[n2, one]);
    let rf = l.op(Op::ISub, sint, &[hi, p]);
    let lt = l.bop(Op::SLessThan, &[p, n]);
    let mirror = l.op(Op::Select, sint, &[lt, p, rf]);
    let neg = l.op(Op::ISub, sint, &[zero, c]);
    let refl = l.op(Op::ISub, sint, &[neg, one]);
    let ge = l.bop(Op::SGreaterThanEqual, &[c, zero]);
    let mo = l.op(Op::Select, sint, &[ge, c, refl]);
    let once = l.ext(sint, Glsl::SClamp, &[mo, zero, nm1]);
    let mut r = clamp;
    for (val, res) in [(3u32, once), (1, mirror), (0, wrap), (7, once)] {
        let k = l.u(val);
        let eq = l.bop(Op::IEqual, &[mode, k]);
        r = l.op(Op::Select, sint, &[eq, res, r]);
    }
    let outside = |l: &mut Lower, v: Id| {
        let a = l.bop(Op::SLessThan, &[v, zero]);
        let b = l.bop(Op::SGreaterThan, &[v, nm1]);
        l.bop(Op::LogicalOr, &[a, b])
    };
    let (o6, o7) = (outside(l, c), outside(l, mo));
    let (k6, k7) = (l.u(6), l.u(7));
    let is6 = l.bop(Op::IEqual, &[mode, k6]);
    let is7 = l.bop(Op::IEqual, &[mode, k7]);
    let b6 = l.bop(Op::LogicalAnd, &[is6, o6]);
    let b7 = l.bop(Op::LogicalAnd, &[is7, o7]);
    (r, l.bop(Op::LogicalOr, &[b6, b7]))
}

// A 64-bit image atomic (dmask 0x3): the 2D texel through the r64ui view, the value the data pair; with glc the
// pair gets the old value
fn atomic64(l: &mut Lower, inst: &Inst, img: &Img, kind: &str, guard: Option<Bool>) -> R {
    let Fields::Image { cache, .. } = inst.fields else {
        return Err(());
    };
    if img.d16 || img.view != View::D2 || img.cube {
        return Err(());
    }
    let address = int_address(l, img);
    if address.len() < 2 {
        return Err(());
    }
    let sint = l.sint();
    let coords: Vec<Id> = address[..2]
        .iter()
        .map(|&x| l.op(Op::Bitcast, sint, &[x]))
        .collect();
    let iv = l.vec_of(sint, &coords);
    let (lo, hi) = (l.get(Reg::V(img.data)), l.get(Reg::V(img.data + 1)));
    let val = super::insn::join64(l, lo, hi);
    let index = l.image_index(&img)?;
    let go = match guard {
        Some(g) => l.guard_on(g),
        None => l.bk(true),
    };
    let go = l.bound_only(go, index);
    let merge = l.begin_if(go);
    let b = Binding::R64ui(View::D2);
    let arr = l.image_array(b);
    let ity = l.image_type_of(b);
    let ptr_img = l.m.pointer(StorageClass::UniformConstant, ity);
    let pimg = l.op(Op::AccessChain, ptr_img, &[arr, index]);
    let ulong = l.t.ulong;
    let ptr_texel = l.m.pointer(StorageClass::Image, ulong);
    let zero = l.u(0);
    let texel = l.op(Op::ImageTexelPointer, ptr_texel, &[pimg, iv, zero]);
    let opcode = match kind {
        "add" => Op::AtomicIAdd,
        "sub" => Op::AtomicISub,
        "smin" => Op::AtomicSMin,
        "umin" => Op::AtomicUMin,
        "smax" => Op::AtomicSMax,
        "umax" => Op::AtomicUMax,
        "and" => Op::AtomicAnd,
        "or" => Op::AtomicOr,
        "xor" => Op::AtomicXor,
        _ => Op::AtomicExchange,
    };
    let (device, relaxed) = (l.u(1), l.u(0));
    let old = l.op(opcode, ulong, &[texel, device, relaxed, val]);
    if cache.glc {
        let (olo, ohi) = super::insn::split64(l, old);
        l.set(Reg::V(img.data), olo);
        l.set(Reg::V(img.data + 1), ohi);
    }
    l.end_if(merge);
    Ok(())
}

// tools/rdna2spirv.py image_atomic: the texel of the r32ui view (2D binding 4, 3D binding 7) at the T#'s index;
// lanes the guard turns off don't touch memory and keep vdata; with glc vdata gets the old value. cmpswap takes the
// new value, then the compare one
fn atomic(l: &mut Lower, inst: &Inst, kind: &str, guard: Option<Bool>) -> R {
    let img = decode(inst).map_err(|why| {
        l.unsupported.insert(format!("{}:{why}", inst.name()));
    })?;
    let kind = match kind {
        "add" | "sub" | "smin" | "umin" | "smax" | "umax" | "and" | "or" | "xor" | "swap"
        | "cmpswap" | "fcmpswap" | "inc" | "dec" | "fmin" | "fmax" => kind,
        _ => return Err(()),
    };
    // dmask 0x3 on the other ops is a 64-bit atomic on the texel pair, through the image's R64 view (binding 26)
    let wide = img.dmask == 0x3
        && matches!(
            kind,
            "add" | "sub" | "smin" | "umin" | "smax" | "umax" | "and" | "or" | "xor" | "swap"
        );
    if wide {
        return atomic64(l, inst, &img, kind, guard);
    }
    let one_dword =
        img.dmask.count_ones() == 1 || (kind.ends_with("cmpswap") && img.dmask.count_ones() == 2);
    if img.d16 || !matches!(img.view, View::D2 | View::D3) || !one_dword {
        return Err(());
    }
    let Fields::Image { cache, .. } = inst.fields else {
        return Err(());
    };
    let n = img.view.coords();
    let address = int_address(l, &img);
    if address.len() < n {
        return Err(());
    }
    let sint = l.sint();
    let coords: Vec<Id> = address[..n]
        .iter()
        .map(|&x| l.op(Op::Bitcast, sint, &[x]))
        .collect();
    let iv = l.vec_of(sint, &coords);
    let val = l.get(Reg::V(img.data));
    let cmp = if kind.ends_with("cmpswap") {
        Some(l.get(Reg::V(img.data + 1)))
    } else {
        None
    };
    let index = l.image_index(&img)?;
    let go = match guard {
        Some(g) => l.guard_on(g),
        None => l.bk(true),
    };
    let go = l.bound_only(go, index);
    let merge = l.begin_if(go);
    let b = Binding::R32ui(img.view);
    let arr = l.image_array(b);
    let ity = l.image_type_of(b);
    let ptr_img = l.m.pointer(StorageClass::UniformConstant, ity);
    let pimg = l.op(Op::AccessChain, ptr_img, &[arr, index]);
    let ptr_texel = l.m.pointer(StorageClass::Image, l.t.uint);
    let zero = l.u(0);
    let texel = l.op(Op::ImageTexelPointer, ptr_texel, &[pimg, iv, zero]);
    let old = l.atomic_word(texel, kind, val, cmp)?;
    if cache.glc {
        l.set(Reg::V(img.data), old);
    }
    l.end_if(merge);
    Ok(())
}
