use std::collections::BTreeMap;

use victory_shader::gfx10::Fields;
use victory_shader::structure::Bool;

use super::compute::Lower;
use crate::front::Vs;
use crate::spirv::builder::Id;
use crate::spirv::enums::{BuiltIn, Capability, Decoration, Op, StorageClass};

type R<T = ()> = Result<T, ()>;

const NULL_TARGET: u8 = 9;
const POS0: u8 = 12;
const PARAM0: u8 = 32;

pub struct Vert {
    pub facts: Vs,
    vins: BTreeMap<u32, Id>,
    pos: Option<Id>,
    params: BTreeMap<u32, Id>,
    clip: Option<Id>,
    cull: Option<Id>,
    layer: Option<Id>,
    viewport: Option<Id>,
}

impl Vert {
    pub fn new(facts: Vs) -> Vert {
        Vert {
            facts,
            vins: BTreeMap::new(),
            pos: None,
            params: BTreeMap::new(),
            clip: None,
            cull: None,
            layer: None,
            viewport: None,
        }
    }
}

impl Vert {
    pub(super) fn info(&self, i: &mut super::Info) {
        i.outputs = self
            .params
            .keys()
            .map(|&n| self.facts.param_location(n))
            .collect();
        i.clip = self.clip.map(|_| self.facts.clip);
        i.cull = self.cull.map(|_| self.facts.cull);
    }
}

impl Lower<'_> {
    fn vert(&mut self) -> &mut Vert {
        self.vert.as_mut().expect("a vertex shader")
    }

    fn vs_builtin(&mut self, b: BuiltIn, name: &str) -> Id {
        let sint = self.sint();
        let ptr = self.m.pointer(StorageClass::Input, sint);
        let v = self.m.global_variable(ptr, StorageClass::Input);
        self.m.decorate(v, Decoration::BuiltIn, &[b.word()]);
        self.m.name(v, name);
        self.interface.push(v);
        v
    }

    // index - base, as the hardware's zero-based ids (Mesa load_vertex_id_zero_base; GPU-checked by
    // runtime/test/shaders/vs_base_ids.asm)
    fn zero_based(&mut self, index: BuiltIn, base: BuiltIn, names: [&str; 2]) -> Id {
        self.need(Capability::DrawParameters);
        let (i, b) = (
            self.vs_builtin(index, names[0]),
            self.vs_builtin(base, names[1]),
        );
        let sint = self.sint();
        let iv = self.m.value(Op::Load, sint, &[i]);
        let bv = self.m.value(Op::Load, sint, &[b]);
        let d = self.op(Op::ISub, sint, &[iv, bv]);
        self.op(Op::Bitcast, self.t.uint, &[d])
    }

    /// A vertex shader's input VGPR at entry (tools/rdna2spirv.py): v0 the vertex id and v3 the instance id, both
    /// without the draw's base, and v(4 + 4r + c) channel c of the vertex input at Location r that the driver's
    /// fetch program loads
    pub(super) fn vs_input(&mut self, reg: u8) -> R<Option<Id>> {
        match reg {
            0 => {
                return Ok(Some(self.zero_based(
                    BuiltIn::VertexIndex,
                    BuiltIn::BaseVertex,
                    ["vertex_index", "base_vertex"],
                )));
            }
            3 => {
                return Ok(Some(self.zero_based(
                    BuiltIn::InstanceIndex,
                    BuiltIn::BaseInstance,
                    ["instance_index", "base_instance"],
                )));
            }
            1 | 2 => return Ok(None),
            _ => {}
        }
        let (r, c) = (u32::from(reg - 4) / 4, u32::from(reg - 4) % 4);
        // Above the inputs, a register read before written (or only kept for the lanes off EXEC) is zero
        let Some(&(_, ctype)) = self.vert().facts.inputs.iter().find(|i| i.0 == r) else {
            return Ok(None);
        };
        let comp = match ctype {
            1 => self.t.uint,
            2 => self.sint(),
            _ => self.t.float,
        };
        let v4 = self.m.vector(comp, 4);
        let var = match self.vert().vins.get(&r) {
            Some(&v) => v,
            None => {
                let ptr = self.m.pointer(StorageClass::Input, v4);
                let v = self.m.global_variable(ptr, StorageClass::Input);
                self.m.decorate(v, Decoration::Location, &[r]);
                self.m.name(v, &format!("vin{r}"));
                self.interface.push(v);
                self.vert().vins.insert(r, v);
                v
            }
        };
        let x = self.m.value(Op::Load, v4, &[var]);
        let e = self.m.value(Op::CompositeExtract, comp, &[x, c]);
        Ok(Some(if ctype == 1 {
            e
        } else {
            self.op(Op::Bitcast, self.t.uint, &[e])
        }))
    }

    fn vs_output(&mut self, ty: Id, decoration: (Decoration, u32), name: &str) -> Id {
        let ptr = self.m.pointer(StorageClass::Output, ty);
        let v = self.m.global_variable(ptr, StorageClass::Output);
        self.m.decorate(v, decoration.0, &[decoration.1]);
        self.m.name(v, name);
        self.interface.push(v);
        v
    }

    // An output element kept in the lanes off EXEC
    fn store_on(&mut self, ptr: Id, ty: Id, on: Id, x: Id) {
        let old = self.m.value(Op::Load, ty, &[ptr]);
        let r = self.op(Op::Select, ty, &[on, x, old]);
        self.m.emit(Op::Store, &[ptr, r]);
    }

    fn distance(&mut self, clip: bool, idx: u32, on: Id, f: Id) {
        let existing = if clip {
            self.vert().clip
        } else {
            self.vert().cull
        };
        let var = match existing {
            Some(v) => v,
            None => {
                let n = if clip {
                    self.vert().facts.clip
                } else {
                    self.vert().facts.cull
                };
                self.need(if clip {
                    Capability::ClipDistance
                } else {
                    Capability::CullDistance
                });
                let k = self.u(n);
                let arr = self.m.array(self.t.float, k);
                let (b, name) = if clip {
                    (BuiltIn::ClipDistance, "out_clip")
                } else {
                    (BuiltIn::CullDistance, "out_cull")
                };
                let v = self.vs_output(arr, (Decoration::BuiltIn, b.word()), name);
                if clip {
                    self.vert().clip = Some(v);
                } else {
                    self.vert().cull = Some(v);
                }
                v
            }
        };
        let ptr = self.m.pointer(StorageClass::Output, self.t.float);
        let k = self.u(idx);
        let p = self.m.value(Op::AccessChain, ptr, &[var, k]);
        self.store_on(p, self.t.float, on, f);
    }

    fn misc_int(&mut self, layer: bool, on: Id, x: Id) {
        let existing = if layer {
            self.vert().layer
        } else {
            self.vert().viewport
        };
        let sint = self.sint();
        let var = match existing {
            Some(v) => v,
            None => {
                self.need(if layer {
                    Capability::ShaderLayer
                } else {
                    Capability::ShaderViewportIndex
                });
                let (b, name) = if layer {
                    (BuiltIn::Layer, "out_layer")
                } else {
                    (BuiltIn::ViewportIndex, "out_viewport")
                };
                let v = self.vs_output(sint, (Decoration::BuiltIn, b.word()), name);
                if layer {
                    self.vert().layer = Some(v);
                } else {
                    self.vert().viewport = Some(v);
                }
                v
            }
        };
        let i = self.op(Op::Bitcast, sint, &[x]);
        self.store_on(var, sint, on, i);
    }

    /// A vertex export (tools/rdna2spirv.py export): pos0 the position, paramN the output at Location N, pos1+ the
    /// misc vector (z[10:0] layer, z[19:16] viewport) or the clip and cull distances of pos_export_layout; the
    /// lanes off EXEC keep what they exported before
    pub(super) fn vs_export(&mut self, inst: &victory_shader::ir::Inst, guard: Option<Bool>) -> R {
        let Fields::Exp {
            target, src, compr, ..
        } = inst.fields
        else {
            return Err(());
        };
        if target == NULL_TARGET {
            return Ok(());
        }
        let on = match guard {
            Some(g) => self.guard_on(g),
            None => self.bk(true),
        };
        let mut comps: [Option<Id>; 4] = [None; 4];
        for (c, o) in src.iter().enumerate() {
            let Some(o) = o else { continue };
            let u = self.word(o, 0)?;
            comps[c] = Some(if compr {
                let h = self.unpack_half2(u);
                self.m
                    .value(Op::CompositeExtract, self.t.float, &[h, c as u32 & 1])
            } else {
                self.tof(u)
            });
        }
        let pos = u32::from(target.wrapping_sub(POS0));
        if (POS0..POS0 + 4).contains(&target) && pos > 0 {
            if pos == 1 && !self.vert().facts.misc.is_empty() {
                let Some(o) = src[2].filter(|_| !compr) else {
                    return Ok(());
                };
                let z = self.word(&o, 0)?;
                let misc = self.vert().facts.misc.clone();
                if misc.contains(&4) {
                    let m = self.u(0x7FF);
                    let l = self.uop(Op::BitwiseAnd, &[z, m]);
                    self.misc_int(true, on, l);
                }
                if misc.contains(&5) {
                    let (k16, m) = (self.u(16), self.u(0xF));
                    let s = self.uop(Op::ShiftRightLogical, &[z, k16]);
                    let vp = self.uop(Op::BitwiseAnd, &[s, m]);
                    self.misc_int(false, on, vp);
                }
                return Ok(());
            }
            let Some(map) = self.vert().facts.pos_map.get(&pos).cloned() else {
                return Ok(());
            };
            for (c, (clip, idx)) in map {
                if let Some(f) = comps.get(c as usize).copied().flatten() {
                    self.distance(clip, idx, on, f);
                }
            }
            return Ok(());
        }
        let var = if target == POS0 {
            match self.vert().pos {
                Some(v) => v,
                None => {
                    let v4 = self.m.vector(self.t.float, 4);
                    let v = self.vs_output(
                        v4,
                        (Decoration::BuiltIn, BuiltIn::Position.word()),
                        "out_pos",
                    );
                    self.vert().pos = Some(v);
                    v
                }
            }
        } else if target >= PARAM0 {
            let n = u32::from(target - PARAM0);
            match self.vert().params.get(&n) {
                Some(&v) => v,
                None => {
                    let v4 = self.m.vector(self.t.float, 4);
                    let location = self.vert().facts.param_location(n);
                    let v = self.vs_output(
                        v4,
                        (Decoration::Location, location),
                        &format!("out_param{n}"),
                    );
                    self.vert().params.insert(n, v);
                    v
                }
            }
        } else {
            return Err(());
        };
        let z = self.fk(0.0);
        let parts: Vec<Id> = comps.iter().map(|c| c.unwrap_or(z)).collect();
        let v4 = self.m.vector(self.t.float, 4);
        let v = self.m.value(Op::CompositeConstruct, v4, &parts);
        self.store_on(var, v4, on, v);
        Ok(())
    }
}
