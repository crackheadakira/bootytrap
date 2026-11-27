use std::collections::{BTreeMap, BTreeSet, HashMap};

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{self, Inst, Reg, Value};
use victory_shader::structure::Bool;

use super::compute::Lower;
use crate::front::Ps;
use crate::spirv::builder::Id;
use crate::spirv::enums::{BuiltIn, Capability, Decoration, Glsl, Op, StorageClass};

type R<T = ()> = Result<T, ()>;

const MRTZ: u8 = 8;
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
}

impl Frag {
    pub fn new(facts: Ps, p: &ir::Program) -> Frag {
        let mut roots = HashMap::new();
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
            ij: [input(0), input(1)],
        }
    }
}

// Whether input value `v` is read other than as a v_interp barycentric
fn raw_read(p: &ir::Program, v: Value) -> bool {
    p.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| !i.name().starts_with("v_interp") && i.reads.iter().any(|r| r.1 == v))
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
        let v4 = self.m.vector(self.t.float, 4);
        let ptr = self.m.pointer(StorageClass::Input, v4);
        let v = self.m.global_variable(ptr, StorageClass::Input);
        self.m.decorate(v, Decoration::Location, &[n]);
        self.m.name(v, &format!("in_attr{n}"));
        self.interface.push(v);
        self.frag().inputs.insert(n, v);
        v
    }

    fn attribute(&mut self, n: u32, chan: u32) -> Id {
        let var = self.attr_var(n);
        let ptr = self.m.pointer(StorageClass::Input, self.t.float);
        let k = self.u(chan);
        let p = self.m.value(Op::AccessChain, ptr, &[var, k]);
        self.m.value(Op::Load, self.t.float, &[p])
    }

    // To the nearest f16 and back: a 16-bit interpolant only has f16 precision
    fn f16_roundtrip(&mut self, f: Id) -> Id {
        let v2 = self.m.vector(self.t.float, 2);
        let z = self.fk(0.0);
        let pair = self.m.value(Op::CompositeConstruct, v2, &[f, z]);
        let h = self.ext(self.t.uint, Glsl::PackHalf2x16, &[pair]);
        let back = self.ext(v2, Glsl::UnpackHalf2x16, &[h]);
        self.m.value(Op::CompositeExtract, self.t.float, &[back, 0])
    }

    /// v_interp_p1/p2_f32 of the hardware barycentric pair as the attribute interpolated (both write the whole
    /// value), v_interp_mov_f32 p0 as the provoking vertex's, its input Flat
    pub(super) fn interp(&mut self, inst: &Inst, name: &str, guard: Option<Bool>) -> R {
        let Fields::Vintrp { dst, src, attr } = inst.fields else {
            return Err(());
        };
        let (Operand::Attr { index, chan, .. }, Operand::Vector { reg: d, .. }) = (attr, dst)
        else {
            return Err(());
        };
        let n = u32::from(index);
        match (name, src) {
            ("v_interp_p1_f32" | "v_interp_p2_f32", Operand::Vector { reg, .. }) => {
                let which = usize::from(name == "v_interp_p2_f32");
                let v = inst.read(Reg::V(reg)).ok_or(())?;
                let f = self.frag();
                let root = f.roots.get(&v).copied().unwrap_or(v);
                if Some(root) != f.ij[which] {
                    return Err(());
                }
                f.interpolated.insert(n);
            }
            ("v_interp_mov_f32", Operand::Const(2)) => {}
            _ => return Err(()),
        }
        let mut x = self.attribute(n, u32::from(chan));
        if n < 128 && self.frag().facts.fp16 >> n & 1 != 0 {
            x = self.f16_roundtrip(x);
        }
        let x = self.tou(x);
        let r = Reg::V(d);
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
        let v2 = self.m.vector(self.t.float, 2);
        let mut comps = Vec::with_capacity(4);
        for (c, o) in src.iter().enumerate() {
            let x = match o {
                None => self
                    .m
                    .value(Op::CompositeExtract, self.t.float, &[old, c as u32]),
                Some(o) if compr => {
                    let u = self.word(o, 0)?;
                    let h = self.ext(v2, Glsl::UnpackHalf2x16, &[u]);
                    self.m
                        .value(Op::CompositeExtract, self.t.float, &[h, c as u32 & 1])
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
        let (mut any_set, mut any_on) = (fa, fa);
        for (mask, set) in cols {
            let s = self.m.value(Op::Load, self.t.bool, &[set]);
            let m = self.m.value(Op::Load, self.t.bool, &[mask]);
            let on = self.bop(Op::LogicalAnd, &[s, m]);
            any_set = self.bop(Op::LogicalOr, &[any_set, s]);
            any_on = self.bop(Op::LogicalOr, &[any_on, on]);
        }
        let col_part = self.op(Op::Select, self.t.bool, &[any_set, any_on, vm_set]);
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
