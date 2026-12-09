use std::collections::{BTreeMap, BTreeSet};
use victory_shader::hash::HashMap;

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{self, Inst, Reg, Value};
use victory_shader::structure::Bool;

use super::compute::Lower;
use crate::front::Ps;
use crate::spirv::builder::Id;
use crate::spirv::enums::{BuiltIn, Capability, Decoration, Glsl, Op, StorageClass};

type R<T = ()> = Result<T, ()>;

pub(super) const POPS_EXITING_WAVE_ID: u8 = 239;
pub(super) const MSG_ORDERED_PS_DONE: u16 = 7;
const MRTZ: u8 = 8;
/// The specialization constant that turns the per-quad sample mask on (the runtime's kQuadMaskSpecId)
pub const QUAD_MASK_SPEC_ID: u32 = 30;
/// First of eight specialization constants, one per render target (the runtime's kExport32SpecId): the console
/// driver patches a v_cvt_pkrtz_f16_f32 + compressed export into a 32-bit export of the two sources when the
/// pipeline's target format needs more than 16 bits (an integer or 32-bit float format)
pub const EXPORT32_SPEC_ID: u32 = 32;
const NULL_TARGET: u8 = 9;

pub struct Frag {
    pub facts: Ps,
    inputs: BTreeMap<u32, Id>,
    interpolated: BTreeSet<u32>,
    outputs: BTreeMap<u32, Id>,
    pub(super) depth: Option<Id>,
    frag_coord: Option<Id>,
    front: Option<Id>,
    bary: Option<Id>,

    /// EXEC at the last `vm` export and whether one ran; per render target, EXEC at its last color export
    vm: Option<(Id, Id)>,
    col: BTreeMap<u32, (Id, Id)>,
    exports: bool,

    /// The input value each plain v_mov_b32 copy holds
    roots: HashMap<Value, Value>,
    ij: [Option<Value>; 2],

    /// Attributes read per vertex (PerVertexKHR): through an f16 interpolation, a p10/p20 vertex, both a flat and
    /// an interpolated read, or an interpolation of an i/j the program computed (tools/rdna2spirv.py per_vertex)
    per_vertex: BTreeSet<u32>,

    /// A primitive-ordered section (POPS): the whole shader runs inside a fragment-shader interlock instead
    /// (tools/rdna2spirv.py uses_pops)
    pub(super) pops: bool,
    system: BTreeSet<String>,
}

// A v_interp's attribute, the register it interpolates with (or the vertex a mov selects), its `high` half
fn interp_operands(inst: &Inst) -> Option<(u8, u8, bool, Operand)> {
    match &inst.fields {
        Fields::Vintrp {
            src,
            attr: Operand::Attr { index, chan, high },
            ..
        } => Some((*index, *chan, *high, *src)),
        Fields::Valu(v) => match (v.src.first(), v.src.get(1)) {
            (Some(Operand::Attr { index, chan, high }), Some(src)) => {
                Some((*index, *chan, *high, *src))
            }
            _ => None,
        },
        _ => None,
    }
}

impl Frag {
    pub fn new(facts: Ps, p: &ir::Program) -> Frag {
        let mut roots = HashMap::default();
        for b in &p.blocks {
            for inst in &b.insts {
                if inst.name() != "v_mov_b32" {
                    continue;
                }
                let Fields::Valu(v) = &inst.fields else {
                    continue;
                };
                if v.abs != 0 || v.neg != 0 || v.sdwa.is_some() || v.dpp.is_some() {
                    continue;
                }
                let (Some(Operand::Vector { reg: d, .. }), Some(Operand::Vector { reg: s, .. })) =
                    (v.dst, v.src.first().copied())
                else {
                    continue;
                };
                if let (Some(w), Some(r)) = (inst.write(Reg::V(d)), inst.read(Reg::V(s))) {
                    let root = roots.get(&r).copied().unwrap_or(r);
                    roots.insert(w, root);
                }
            }
        }
        let input = |r: u8| p.inputs.iter().find(|i| i.0 == Reg::V(r)).map(|i| i.1);
        let ij = [input(0), input(1)];
        let (mut flat, mut smooth, mut per_vertex) =
            (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for inst in p.blocks.iter().flat_map(|b| &b.insts) {
            let name = inst.name();
            let Some((index, _, _, src)) = interp_operands(inst) else {
                continue;
            };
            let n = u32::from(index);
            match (name, src) {
                ("v_interp_mov_f32", Operand::Const(2)) => {
                    flat.insert(n);
                }
                ("v_interp_mov_f32", _) => {
                    per_vertex.insert(n);
                }
                ("v_interp_p1_f32" | "v_interp_p2_f32", Operand::Vector { reg, .. }) => {
                    smooth.insert(n);
                    let which = usize::from(name == "v_interp_p2_f32");
                    let root = inst
                        .read(Reg::V(reg))
                        .map(|v| roots.get(&v).copied().unwrap_or(v));
                    if root.is_none() || root != ij[which] {
                        per_vertex.insert(n);
                    }
                }
                _ => {
                    per_vertex.insert(n);
                }
            }
        }
        per_vertex.extend(flat.intersection(&smooth));
        let pops = p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            let pops_src = matches!(&i.fields, Fields::Sop { src, .. }
                if src.iter().any(|o| matches!(o, Operand::Const(POPS_EXITING_WAVE_ID))));
            pops_src
                || matches!(i.fields, Fields::Sopp { imm } if i.name() == "s_sendmsg"
                    && imm & 15 == MSG_ORDERED_PS_DONE)
        });
        Frag {
            facts,
            inputs: BTreeMap::new(),
            interpolated: BTreeSet::new(),
            outputs: BTreeMap::new(),
            depth: None,
            frag_coord: None,
            front: None,
            bary: None,
            vm: None,
            col: BTreeMap::new(),
            exports: p
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i.fields, Fields::Exp { .. })),
            roots,
            ij,
            per_vertex,
            pops,
            system: BTreeSet::new(),
        }
    }
}

// Whether input value `v` is read other than as a v_interp barycentric: as a source operand, or as the old value an
// accumulating (mac) or SDWA-preserving write keeps; not as the old value the IR gives every write for the lanes off
// EXEC (tools/rdna2spirv.py read_before_write_vgprs)
fn raw_read(p: &ir::Program, v: Value) -> bool {
    // In a program that interpolates, with EXEC written or a branch, a masked write keeps the hardware I/J in
    // some lanes (tools/rdna2spirv.py, computed I/J pairs)
    let insts = || p.blocks.iter().flat_map(|b| &b.insts);
    let conditional = insts().any(|i| i.name().starts_with("v_interp_p"))
        && (p.blocks.len() > 1
            || insts().any(|i| i.writes.iter().any(|w| matches!(w.0, Reg::S(126 | 127)))));
    p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        !i.name().starts_with("v_interp")
            && i.reads
                .iter()
                .any(|r| r.1 == v && (conditional || source_read(i, r.0)))
    })
}

fn source_read(inst: &Inst, reg: Reg) -> bool {
    if !inst.writes.iter().any(|w| w.0 == reg) {
        return true;
    }
    let Reg::V(n) = reg else {
        return true;
    };
    match &inst.fields {
        Fields::Valu(v) => {
            let mentions = v.src.iter().any(|o| {
                matches!(*o, Operand::Vector { reg: r, dwords } if (r..r.saturating_add(dwords.max(1))).contains(&n))
            });
            mentions
                || inst.name().contains("mac")
                || inst.name().starts_with("v_swap")
                || v.sdwa.is_some_and(|sd| sd.dst_unused == 2)
        }
        _ => false,
    }
}

impl Frag {
    pub(super) fn info(&self, i: &mut super::Info) {
        i.outputs = self.outputs.keys().copied().collect();
        i.inputs = self
            .inputs
            .keys()
            .map(|&n| self.facts.location(n))
            .collect();
        i.writes_depth = self.depth.is_some();
        i.ps_system_inputs = self.system.iter().cloned().collect();
    }
}

impl Lower<'_> {
    fn frag(&mut self) -> &mut Frag {
        self.frag.as_mut().expect("a pixel shader")
    }

    fn builtin_input(&mut self, ty: Id, b: BuiltIn, name: &str) -> Id {
        let ptr = self.m.pointer(StorageClass::Input, ty);
        let v = self.m.global_variable(ptr, StorageClass::Input);
        self.m.decorate(v, Decoration::BuiltIn, &[b.word()]);
        self.m.name(v, name);
        self.interface.push(v);
        v
    }

    fn bary(&mut self) -> Id {
        if let Some(v) = self.frag().bary {
            return v;
        }
        self.need(Capability::FragmentBarycentricKHR);
        self.m.extension("SPV_KHR_fragment_shader_barycentric");
        let v3 = self.m.vector(self.t.float, 3);
        let v = self.builtin_input(v3, BuiltIn::BaryCoordKHR, "bary");
        self.frag().bary = Some(v);
        v
    }

    /// A pixel shader's system VGPR at entry (tools/rdna2spirv.py frag_inputs): v0/v1 the barycentric pair i, j
    /// (BaryCoordKHR .y, .z) where read other than by v_interp, then the SV_Position components read, then front
    /// face as ±1.0; None for the rest (read before written: zero)
    pub(super) fn ps_input(&mut self, reg: u8, value: Value) -> Option<Id> {
        let p = self.p;
        if reg < 2 {
            if !raw_read(p, value) {
                return None;
            }
            let comp = if reg == 0 { "bary_i" } else { "bary_j" };
            self.frag().system.insert(comp.into());
            let bary = self.bary();
            let v3 = self.m.vector(self.t.float, 3);
            let bc = self.m.value(Op::Load, v3, &[bary]);
            let f = self.m.value(
                Op::CompositeExtract,
                self.t.float,
                &[bc, u32::from(reg) + 1],
            );
            return Some(self.tou(f));
        }
        let pos = self.frag().facts.pos;
        let comps: Vec<u32> = (0..4).filter(|c| pos >> c & 1 != 0).collect();
        let k = usize::from(reg - 2);
        if let Some(&c) = comps.get(k) {
            self.frag().system.insert(c.to_string());
            let fc = match self.frag().frag_coord {
                Some(v) => v,
                None => {
                    let v4 = self.m.vector(self.t.float, 4);
                    let v = self.builtin_input(v4, BuiltIn::FragCoord, "frag_coord");
                    self.frag().frag_coord = Some(v);
                    v
                }
            };
            let v4 = self.m.vector(self.t.float, 4);
            let x = self.m.value(Op::Load, v4, &[fc]);
            let f = self.m.value(Op::CompositeExtract, self.t.float, &[x, c]);
            return Some(self.tou(f));
        }
        if k == comps.len() && self.frag().facts.front {
            self.frag().system.insert("front".into());
            let ff = match self.frag().front {
                Some(v) => v,
                None => {
                    let v = self.builtin_input(self.t.bool, BuiltIn::FrontFacing, "front_facing");
                    self.frag().front = Some(v);
                    v
                }
            };
            let b = self.m.value(Op::Load, self.t.bool, &[ff]);
            let (one, neg) = (self.u(1.0f32.to_bits()), self.u((-1.0f32).to_bits()));
            return Some(self.select_u(b, one, neg));
        }
        None
    }

    fn attr_var(&mut self, n: u32) -> Id {
        if let Some(&v) = self.frag().inputs.get(&n) {
            return v;
        }
        let per_vertex = self.frag().per_vertex.contains(&n);
        let v4 = self.m.vector(self.t.float, 4);
        let ty = if per_vertex {
            self.bary();
            let k3 = self.u(3);
            self.m.array(v4, k3)
        } else {
            v4
        };
        let ptr = self.m.pointer(StorageClass::Input, ty);
        let v = self.m.global_variable(ptr, StorageClass::Input);
        let location = self.frag().facts.location(n);
        self.m.decorate(v, Decoration::Location, &[location]);
        if per_vertex {
            self.m.decorate(v, Decoration::PerVertexKHR, &[]);
        }
        self.m.name(v, &format!("in_attr{n}"));
        self.interface.push(v);
        self.frag().inputs.insert(n, v);
        v
    }

    // Channel `chan` of vertex `k`'s raw attribute word, or its f16 half `high` decoded
    fn vertex_value(&mut self, n: u32, chan: u32, k: u32, half: Option<bool>) -> Id {
        let var = self.attr_var(n);
        let ptr = self.m.pointer(StorageClass::Input, self.t.float);
        let (kk, kc) = (self.u(k), self.u(chan));
        let p = self.m.value(Op::AccessChain, ptr, &[var, kk, kc]);
        let f = self.m.value(Op::Load, self.t.float, &[p]);
        match half {
            None => f,
            Some(high) => {
                let u = self.tou(f);
                let pair = self.unpack_half2(u);
                self.m
                    .value(Op::CompositeExtract, self.t.float, &[pair, u32::from(high)])
            }
        }
    }

    // BaryCoordKHR .y / .z: AMD's i and j, the weights of vertices 1 and 2
    fn bary_weight(&mut self, which: u32) -> Id {
        let bary = self.bary();
        let v3 = self.m.vector(self.t.float, 3);
        let bc = self.m.value(Op::Load, v3, &[bary]);
        self.m
            .value(Op::CompositeExtract, self.t.float, &[bc, which + 1])
    }

    /// Channel `chan` of attribute n interpolated at the pixel (flat: the provoking vertex's), the f16 `half` of
    /// its raw word for the f16 forms: P0 + i(P1 - P0) + j(P2 - P0) per vertex, as AMD weighs it
    fn attribute(&mut self, n: u32, chan: u32, flat: bool, half: Option<bool>) -> Id {
        if !self.frag().per_vertex.contains(&n) {
            let var = self.attr_var(n);
            let ptr = self.m.pointer(StorageClass::Input, self.t.float);
            let k = self.u(chan);
            let p = self.m.value(Op::AccessChain, ptr, &[var, k]);
            return self.m.value(Op::Load, self.t.float, &[p]);
        }
        let p0 = self.vertex_value(n, chan, 0, half);
        if flat {
            return p0;
        }
        let (i, j) = (self.bary_weight(0), self.bary_weight(1));
        let p1 = self.vertex_value(n, chan, 1, half);
        let p2 = self.vertex_value(n, chan, 2, half);
        let d1 = self.fop(Op::FSub, &[p1, p0]);
        let d2 = self.fop(Op::FSub, &[p2, p0]);
        let m1 = self.fop(Op::FMul, &[d1, i]);
        let s = self.fop(Op::FAdd, &[p0, m1]);
        let m2 = self.fop(Op::FMul, &[d2, j]);
        self.fop(Op::FAdd, &[s, m2])
    }

    // To the nearest f16 and back: a 16-bit interpolant only has f16 precision
    fn f16_roundtrip(&mut self, f: Id) -> Id {
        let v2 = self.m.vector(self.t.float, 2);
        let z = self.fk(0.0);
        let pair = self.m.value(Op::CompositeConstruct, v2, &[f, z]);
        let h = self.ext(self.t.uint, Glsl::PackHalf2x16, &[pair]);
        let back = self.unpack_half2(h);
        self.m.value(Op::CompositeExtract, self.t.float, &[back, 0])
    }

    // The i (p1) or j (p2) a v_interp weighs with: the hardware pair as BaryCoordKHR, else the register's value
    fn ij_weight(&mut self, inst: &Inst, reg: u8, which: usize) -> R<Id> {
        let v = inst.read(Reg::V(reg)).ok_or(())?;
        let f = self.frag();
        let root = f.roots.get(&v).copied().unwrap_or(v);
        if Some(root) == f.ij[which] {
            return Ok(self.bary_weight(which as u32));
        }
        let u = self.get(Reg::V(reg));
        Ok(self.tof(u))
    }

    /// The interpolations (VINTRP and VOP3 forms). A plain input: v_interp_p1/p2_f32 of the hardware pair both write
    /// the attribute interpolated, v_interp_mov_f32 p0 the provoking vertex's (the input Flat). A per-vertex input:
    /// p1 = P0 + I(P1 - P0) and p2 = D + J(P2 - P0) with the registers' I and J, as the hardware computes them; the
    /// f16 forms the half interpolated (p1ll/p1lv an f32, p2_f16 an f16 in the low half, the high half kept); a mov
    /// of p10 / p20 the delta P1 - P0 / P2 - P0. VOP3 clamp and omod apply to p2 and mov
    pub(super) fn interp(&mut self, inst: &Inst, name: &str, guard: Option<Bool>) -> R {
        let (index, chan, high, src) = interp_operands(inst).ok_or(())?;
        let d = match &inst.fields {
            Fields::Vintrp {
                dst: Operand::Vector { reg, .. },
                ..
            } => *reg,
            Fields::Valu(v) => match v.dst {
                Some(Operand::Vector { reg, .. }) => reg,
                _ => return Err(()),
            },
            _ => return Err(()),
        };
        let valu = match &inst.fields {
            Fields::Valu(v) => Some(v),
            _ => None,
        };
        if valu.is_some_and(|v| v.neg != 0 || v.abs != 0) {
            return Err(());
        }
        let (n, chan) = (u32::from(index), u32::from(chan));
        let per_vertex = self.frag().per_vertex.contains(&n);
        let fp16 = n < 128 && self.frag().facts.fp16 >> n & 1 != 0;
        let mut half16 = false;
        let x = match (name, src) {
            ("v_interp_p1_f32" | "v_interp_p2_f32", Operand::Vector { reg, .. }) => {
                let p2 = name == "v_interp_p2_f32";
                self.frag().interpolated.insert(n);
                if per_vertex {
                    let w = self.ij_weight(inst, reg, usize::from(p2))?;
                    let p0 = self.vertex_value(n, chan, 0, None);
                    let pk = self.vertex_value(n, chan, 1 + u32::from(p2), None);
                    let dk = self.fop(Op::FSub, &[pk, p0]);
                    let m = self.fop(Op::FMul, &[dk, w]);
                    let base = if p2 {
                        let old = self.get(Reg::V(d));
                        self.tof(old)
                    } else {
                        p0
                    };
                    self.fop(Op::FAdd, &[base, m])
                } else {
                    let v = inst.read(Reg::V(reg)).ok_or(())?;
                    let f = self.frag();
                    let root = f.roots.get(&v).copied().unwrap_or(v);
                    if Some(root) != f.ij[usize::from(p2)] {
                        return Err(());
                    }
                    let x = self.attribute(n, chan, false, None);
                    if fp16 { self.f16_roundtrip(x) } else { x }
                }
            }
            ("v_interp_mov_f32", Operand::Const(2)) => {
                let x = self.attribute(n, chan, true, None);
                if fp16 { self.f16_roundtrip(x) } else { x }
            }
            ("v_interp_mov_f32", Operand::Const(k @ 0..=1)) => {
                if fp16 {
                    return Err(());
                }
                let p0 = self.vertex_value(n, chan, 0, None);
                let pk = self.vertex_value(n, chan, 1 + u32::from(k), None);
                self.fop(Op::FSub, &[pk, p0])
            }
            (
                "v_interp_p1ll_f16" | "v_interp_p1lv_f16" | "v_interp_p2_f16",
                Operand::Vector { reg, .. },
            ) => {
                let p2 = name == "v_interp_p2_f16";
                let v = inst.read(Reg::V(reg)).ok_or(())?;
                let f = self.frag();
                let root = f.roots.get(&v).copied().unwrap_or(v);
                if Some(root) != f.ij[usize::from(p2)] {
                    return Err(());
                }
                f.interpolated.insert(n);
                half16 = p2;
                self.attribute(n, chan, false, Some(high))
            }
            _ => return Err(()),
        };
        let x = match valu {
            Some(v) if name == "v_interp_p2_f16" => {
                let x = if v.clamp { self.dx10_clamp(x) } else { x };
                self.f16_res(x)
            }
            Some(v) if name != "v_interp_p1_f32" && !name.starts_with("v_interp_p1l") => {
                self.out_f(v, x)
            }
            _ => self.tou(x),
        };
        let r = Reg::V(d);
        let x = if half16 {
            let old = self.get(r);
            let hi = self.u(0xFFFF_0000);
            let keep = self.uop(Op::BitwiseAnd, &[old, hi]);
            self.uop(Op::BitwiseOr, &[keep, x])
        } else {
            x
        };
        let x = match guard {
            Some(g) => {
                let c = self.guard_on(g);
                let old = self.get(r);
                self.select_u(c, x, old)
            }
            None => x,
        };
        self.set(r, x);
        Ok(())
    }

    fn fn_bool(&mut self, init: bool) -> Id {
        let ptr = self.m.pointer(StorageClass::Function, self.t.bool);
        let v = self.m.id();
        let k = self.bk(init);
        self.fn_vars.push((v, ptr, Some(k)));
        v
    }

    fn output(&mut self, rt: u32) -> Id {
        if let Some(&v) = self.frag().outputs.get(&rt) {
            return v;
        }
        let v4 = self.m.vector(self.t.float, 4);
        let ptr = self.m.pointer(StorageClass::Output, v4);
        let v = self.m.global_variable(ptr, StorageClass::Output);
        self.m.decorate(v, Decoration::Location, &[rt]);
        self.m.name(v, &format!("out_mrt{rt}"));
        self.interface.push(v);
        self.frag().outputs.insert(rt, v);
        v
    }

    /// A pixel export: `mrtK` to the K-th declared SV_Target, `mrtz` x as the depth, kept in the lanes off EXEC;
    /// EXEC at a `vm` or color export decides at the end whether the pixel is written
    pub(super) fn export(&mut self, inst: &Inst, guard: Option<Bool>) -> R {
        let Fields::Exp {
            target,
            src,
            compr,
            vm,
            ..
        } = inst.fields
        else {
            return Err(());
        };
        let on = match guard {
            Some(g) => self.guard_on(g),
            None => self.bk(true),
        };
        let t = self.bk(true);
        if vm {
            let (mask, set) = match self.frag().vm {
                Some(p) => p,
                None => {
                    let p = (self.fn_bool(true), self.fn_bool(false));
                    self.frag().vm = Some(p);
                    p
                }
            };
            self.m.emit(Op::Store, &[mask, on]);
            self.m.emit(Op::Store, &[set, t]);
        }
        if target == NULL_TARGET {
            return Ok(());
        }
        if target == MRTZ {
            let Some(x) = src[0].filter(|_| !compr) else {
                return Ok(());
            };
            let depth = match self.frag().depth {
                Some(v) => v,
                None => {
                    let ptr = self.m.pointer(StorageClass::Output, self.t.float);
                    let v = self.m.global_variable(ptr, StorageClass::Output);
                    self.m
                        .decorate(v, Decoration::BuiltIn, &[BuiltIn::FragDepth.word()]);
                    self.m.name(v, "out_depth");
                    self.interface.push(v);
                    self.frag().depth = Some(v);
                    v
                }
            };
            let f = self.word(&x, 0)?;
            let f = self.tof(f);
            let old = self.m.value(Op::Load, self.t.float, &[depth]);
            let r = self.op(Op::Select, self.t.float, &[on, f, old]);
            self.m.emit(Op::Store, &[depth, r]);
            return Ok(());
        }
        if target > 7 {
            return Err(());
        }
        let k = u32::from(target);
        let targets = &self.frag().facts.targets;
        let rt = if targets.is_empty() {
            k
        } else {
            *targets.get(k as usize).ok_or(())?
        };
        let (mask, set) = match self.frag().col.get(&rt) {
            Some(&p) => p,
            None => {
                let p = (self.fn_bool(true), self.fn_bool(false));
                self.frag().col.insert(rt, p);
                p
            }
        };
        self.m.emit(Op::Store, &[mask, on]);
        self.m.emit(Op::Store, &[set, t]);
        let var = self.output(rt);
        let v4 = self.m.vector(self.t.float, 4);
        let old = self.m.value(Op::Load, v4, &[var]);
        let mut comps = Vec::with_capacity(4);
        for (c, o) in src.iter().enumerate() {
            let x = match o {
                None => self
                    .m
                    .value(Op::CompositeExtract, self.t.float, &[old, c as u32]),
                Some(o) if compr => {
                    let u = self.word(o, 0)?;
                    let h = self.unpack_half2(u);
                    let x = self
                        .m
                        .value(Op::CompositeExtract, self.t.float, &[h, c as u32 & 1]);
                    match self.pk_sources.get(&u).copied() {
                        Some((a, b)) => {
                            let raw = self.tof(if c & 1 == 0 { a } else { b });
                            let wide = self.m.spec_constant_false(EXPORT32_SPEC_ID + rt);
                            self.op(Op::Select, self.t.float, &[wide, raw, x])
                        }
                        None => x,
                    }
                }
                Some(o) => {
                    let u = self.word(o, 0)?;
                    self.tof(u)
                }
            };
            comps.push(x);
        }
        let v = self.m.value(Op::CompositeConstruct, v4, &comps);
        let r = self.op(Op::Select, v4, &[on, v, old]);
        self.m.emit(Op::Store, &[var, r]);
        Ok(())
    }

    /// A pixel's discard (VIctory's Structured::discards): the lanes in EXEC there become helpers, which still
    /// run for their quad's derivatives
    pub(super) fn discard(&mut self) {
        let on = self.exec_on();
        let merge = self.begin_if(on);
        self.need(Capability::DemoteToHelperInvocation);
        self.m.emit(Op::DemoteToHelperInvocation, &[]);
        self.end_if(merge);
    }

    /// Before the program returns: the pixel is written when its lane was in EXEC at the last `vm` export it ran
    /// (if any) and at the last export to some color target; a lane that ran no export at all was killed (VIctory
    /// io.rs), measured on RDNA2 with one target (docs/design.md, EXEC)
    pub(super) fn pixel_end(&mut self) {
        let Some(f) = self.frag.as_ref() else {
            return;
        };
        if f.pops {
            self.m.emit(Op::EndInvocationInterlockEXT, &[]);
        }
        self.quad_sample_mask();
        let f = self.frag.as_ref().expect("a pixel shader");
        if !f.exports {
            return;
        }
        let vm = f.vm;
        let cols: Vec<(Id, Id)> = f.col.values().copied().collect();
        let (t, fa) = (self.bk(true), self.bk(false));
        let (vm_part, vm_set) = match vm {
            Some((mask, set)) => {
                let s = self.m.value(Op::Load, self.t.bool, &[set]);
                let m = self.m.value(Op::Load, self.t.bool, &[mask]);
                (self.op(Op::Select, self.t.bool, &[s, m, t]), s)
            }
            None => (t, fa),
        };
        let has_color_targets = !cols.is_empty();
        let mut any_on = fa;
        for (mask, set) in cols {
            let s = self.m.value(Op::Load, self.t.bool, &[set]);
            let m = self.m.value(Op::Load, self.t.bool, &[mask]);
            let on = self.bop(Op::LogicalAnd, &[s, m]);
            any_on = self.bop(Op::LogicalOr, &[any_on, on]);
        }
        // A null `done vm` export supplies no color data. In a shader with
        // color targets, a lane that skipped every color export must not be
        // kept alive by that null export: it would write undefined color and
        // depth. Use the VM mask as the output condition only for shaders that
        // have no color targets, such as depth-only pixel shaders.
        let col_part = if has_color_targets { any_on } else { vm_set };
        let keep = self.bop(Op::LogicalAnd, &[vm_part, col_part]);
        let (live, dead) = (self.m.id(), self.m.id());
        self.m.emit(
            Op::SelectionMerge,
            &[live, crate::spirv::enums::SelectionControl::None.word()],
        );
        self.m.emit(Op::BranchConditional, &[keep, live, dead]);
        self.m.emit(Op::Label, &[dead]);
        self.m.emit(Op::TerminateInvocation, &[]);
        self.m.emit(Op::Label, &[live]);
    }

    /// The console's per-quad sample mask (OMSetSampleMaskX): 16 bits for each pixel of a 2x2 quad, X0Y0 lowest, in
    /// push slots 30-31. This pixel's 16 bits become its output sample mask, which Vulkan ANDs with coverage; without
    /// it, interleaved passes drew every pixel (sp270). Only where the pipeline sets specialization constant
    /// QUAD_MASK_SPEC_ID: otherwise the driver drops it, and the shader writes no sample mask (early Z stays possible).
    fn quad_sample_mask(&mut self) {
        let on = self.m.spec_constant_false(QUAD_MASK_SPEC_ID);
        let merge = self.begin_if(on);
        self.quad_sample_mask_store();
        self.end_if(merge);
    }

    fn quad_sample_mask_store(&mut self) {
        let pc_uint = self.m.pointer(StorageClass::PushConstant, self.t.uint);
        let zero = self.u(0);
        let mut w = [0; 2];
        for (k, slot) in w.iter_mut().enumerate() {
            let idx = self.u(30 + k as u32);
            let p = self
                .m
                .value(Op::AccessChain, pc_uint, &[self.push, zero, idx]);
            *slot = self.m.value(Op::Load, self.t.uint, &[p]);
        }
        let fc = match self.frag().frag_coord {
            Some(v) => v,
            None => {
                let v4 = self.m.vector(self.t.float, 4);
                let v = self.builtin_input(v4, BuiltIn::FragCoord, "frag_coord");
                self.frag().frag_coord = Some(v);
                v
            }
        };
        let v4 = self.m.vector(self.t.float, 4);
        let xy = self.m.value(Op::Load, v4, &[fc]);
        let one = self.u(1);
        let mut bit = [0; 2];
        for (c, b) in bit.iter_mut().enumerate() {
            let f = self
                .m
                .value(Op::CompositeExtract, self.t.float, &[xy, c as u32]);
            let u = self.op(Op::ConvertFToU, self.t.uint, &[f]);
            *b = self.uop(Op::BitwiseAnd, &[u, one]);
        }
        // X0Y1 and X1Y1 are in the high word; X1 pixels in the upper 16 bits of their word
        let upper_row = self.bop(Op::INotEqual, &[bit[1], zero]);
        let word = self.op(Op::Select, self.t.uint, &[upper_row, w[1], w[0]]);
        let k16 = self.u(16);
        let shift = self.uop(Op::IMul, &[bit[0], k16]);
        let shifted = self.uop(Op::ShiftRightLogical, &[word, shift]);
        let kffff = self.u(0xFFFF);
        let mask = self.uop(Op::BitwiseAnd, &[shifted, kffff]);
        let int = self.m.int(32, true);
        let mask = self.op(Op::Bitcast, int, &[mask]);
        let arr = self.m.array(int, one);
        let ptr = self.m.pointer(StorageClass::Output, arr);
        let out = self.m.global_variable(ptr, StorageClass::Output);
        self.m
            .decorate(out, Decoration::BuiltIn, &[BuiltIn::SampleMask.word()]);
        self.m.name(out, "out_sample_mask");
        self.interface.push(out);
        let pi = self.m.pointer(StorageClass::Output, int);
        let p = self.m.value(Op::AccessChain, pi, &[out, zero]);
        self.m.emit(Op::Store, &[p, mask]);
    }

    /// Every FSSM table position is a declared input, Flat unless read through v_interp_p1/p2
    pub(super) fn pixel_finish(&mut self) {
        let count = self.frag().facts.interpolants as u32;
        for n in 0..count {
            self.attr_var(n);
        }
        let f = self.frag.as_ref().expect("a pixel shader");
        let flat: Vec<Id> = f
            .inputs
            .iter()
            .filter(|(n, _)| !f.interpolated.contains(n))
            .map(|(_, &v)| v)
            .collect();
        for v in flat {
            self.m.decorate(v, Decoration::Flat, &[]);
        }
    }
}
