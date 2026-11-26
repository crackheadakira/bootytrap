use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_shader::structure::Bool;

use super::compute::Lower;
use crate::spirv::builder::Id;
use crate::spirv::enums::{
    Capability, Decoration, Dim, FunctionControl, ImageFormat, ImageOperands, LoopControl, Op,
    Scope, SelectionControl, StorageClass,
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

impl Lower<'_> {
    fn sint(&mut self) -> Id {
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

    /// The bindless index of a T# (8 words) or S# (4 words, the rest all ones), the same in every lane
    fn desc_index(&mut self, o: &Operand, n: u8) -> R<Id> {
        let mut words = [0; 8];
        for (k, w) in words.iter_mut().enumerate() {
            *w = if (k as u8) < n {
                self.word(o, k as u8)?
            } else {
                self.u(u32::MAX)
            };
        }
        if let Some(&x) = self.desc_cache.get(&words) {
            return Ok(x);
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
        let scope = self.u(Scope::Subgroup.word());
        let r = self.op(Op::GroupNonUniformBroadcastFirst, self.t.uint, &[scope, r]);
        self.desc_cache.insert(words, r);
        Ok(r)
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
        let (k20, k9) = (self.u(20), self.u(9));
        let fmt = self.uop(Op::BitFieldUExtract, &[word1, k20, k9]);
        let k5 = self.u(5);
        let w = self.uop(Op::ShiftRightLogical, &[fmt, k5]);
        let k31 = self.u(31);
        let bit = self.uop(Op::BitwiseAnd, &[fmt, k31]);
        let mut test = |table: &[u32; 16]| {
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
        };
        (test(&UINT_FORMATS), test(&SINT_FORMATS))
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
                        let b = self.boolean(g);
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
        let (is_u, is_s) = self.format_class(word1);
        let hit = self.ne0(index);
        let use_u = self.bop(Op::LogicalAnd, &[is_u, hit]);
        let use_s = self.bop(Op::LogicalAnd, &[is_s, hit]);
        let v4 = self.t.v4uint;
        let arm = |l: &mut Self, class: u8| {
            let im = view(l, class);
            let r = read(l, im, class);
            let u = l.op(Op::Bitcast, v4, &[r]);
            l.write_components(img, u, guard);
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
    let r = match name {
        "image_load" | "image_load_mip" => load(l, inst, name == "image_load_mip", guard),
        "image_store" => store(l, inst, guard),
        "image_sample" | "image_sample_lz" | "image_sample_l" | "image_sample_b"
        | "image_sample_c_lz" | "image_sample_c_l" | "image_sample_c" | "image_gather4_lz" => {
            sample(l, inst, name, guard)
        }
        _ => return None,
    };
    Some(r)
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
    if img.d16 || img.glc {
        l.unsupported.insert(format!(
            "{}:{}",
            inst.name(),
            if img.glc { "glc" } else { "d16" }
        ));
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
    let index = l.desc_index(&img.rsrc, 8)?;
    let view = img.view;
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
                let (off, k16) = (l.u(16 * u32::from(pos % 2)), l.u(16));
                let u = l.uop(Op::BitFieldUExtract, &[r, off, k16]);
                let si = l.uop(Op::BitFieldSExtract, &[r, off, k16]);
                let v2 = l.m.vector(l.t.float, 2);
                let pair = l.ext(v2, crate::spirv::enums::Glsl::UnpackHalf2x16, &[u]);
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
    let index = l.desc_index(&img.rsrc, 8)?;
    let word1 = l.word(&img.rsrc, 1)?;
    let (is_u, is_s) = l.format_class(word1);
    let go = match guard {
        Some(g) => l.boolean(g),
        None => l.bk(true),
    };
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

// Compute programs have no derivatives: implicit forms sample LOD 0, or the bias (tools/rdna2spirv.py image_op).
// 2D explicit-LOD samples and 2D gathers pick the view class from FORMAT; the rest read the float view
fn sample(l: &mut Lower, inst: &Inst, name: &str, guard: Option<Bool>) -> R {
    let img = decode(inst).map_err(|why| {
        l.unsupported.insert(format!("{}:{why}", inst.name()));
    })?;
    let kind = name
        .trim_start_matches("image_sample")
        .trim_start_matches("image_gather4");
    let gather = name.starts_with("image_gather4");
    if img.d16 || img.glc {
        l.unsupported.insert(format!(
            "{}:{}",
            inst.name(),
            if img.glc { "glc" } else { "d16" }
        ));
        return Err(());
    }
    let n = img.view.coords();
    let words: Vec<Id> = img.addr.iter().map(|&r| l.get(r)).collect();
    let mut f: Vec<Id> = if img.a16 {
        // tools/rdna2spirv.py: a z-compare keeps its whole dword, a bias is the low half of its own, the
        // coordinates and LOD come in f16 pairs, low half first
        let whole = usize::from(kind == "_b") + usize::from(kind.starts_with("_c"));
        let v2 = l.m.vector(l.t.float, 2);
        let mut out = Vec::new();
        for (i, &w) in words.iter().enumerate() {
            let bias = kind == "_b" && i == 0;
            if i < whole && !bias {
                out.push(l.tof(w));
                continue;
            }
            let pair = l.ext(v2, crate::spirv::enums::Glsl::UnpackHalf2x16, &[w]);
            for k in if i < whole { 0..1 } else { 0..2 } {
                out.push(l.m.value(Op::CompositeExtract, l.t.float, &[pair, k]));
            }
        }
        out
    } else {
        words.iter().map(|&w| l.tof(w)).collect()
    };
    // Address order: bias, z-compare, coordinates, LOD
    let bias = if kind == "_b" {
        Some(f.remove(0))
    } else {
        None
    };
    let dref = if kind.starts_with("_c") {
        Some(f.remove(0))
    } else {
        None
    };
    if f.len() < n {
        return Err(());
    }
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
    let lod = match kind {
        "_l" | "_c_l" => *f.get(n).ok_or(())?,
        "_b" => bias.ok_or(())?,
        _ => l.fk(0.0),
    };
    let uv = l.vec_of(l.t.float, &f[..n]);
    let index = l.desc_index(&img.rsrc, 8)?;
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
            return Err(());
        }
        let im = l.load_image(Binding::Sampled(view, 0), index);
        let si = sampled(l, im, 0);
        let d = l.fop(
            Op::ImageSampleDrefExplicitLod,
            &[si, uv, dref, ImageOperands::Lod.word(), lod],
        );
        let u = l.tou(d);
        let reg = Reg::V(img.data);
        let u = match guard {
            Some(g) => {
                let b = l.boolean(g);
                let old = l.get(reg);
                l.select_u(b, u, old)
            }
            None => u,
        };
        l.set(reg, u);
        return Ok(());
    }
    if gather && img.dmask.count_ones() != 1 {
        return Err(());
    }
    let component = img.dmask.trailing_zeros();
    let typed = view == View::D2;
    let read = |l: &mut Lower, im: Id, class: u8| {
        let ty = l.component_type(class);
        let v4 = l.m.vector(ty, 4);
        let si = sampled(l, im, class);
        if gather {
            let c = l.u(component);
            l.op(Op::ImageGather, v4, &[si, uv, c])
        } else {
            l.op(
                Op::ImageSampleExplicitLod,
                v4,
                &[si, uv, ImageOperands::Lod.word(), lod],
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
    l.write_components(&out, u, guard);
    Ok(())
}
