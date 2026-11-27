use std::collections::BTreeMap;

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_shader::structure::Bool;

use super::compute::Lower;
use crate::front::Gs;
use crate::spirv::builder::Id;
use crate::spirv::enums::{BuiltIn, Decoration, Op, StorageClass};

type R<T = ()> = Result<T, ()>;

// Input vertex i's ES outputs at LDS dword 64 * i: the entry's v0/v1 vertex offsets
const VTX_DW: u32 = 64;
const MSG_GS: u16 = 2;
const MSG_GS_DONE: u16 = 3;
const GS_OP_CUT: u16 = 1;
const GS_OP_EMIT: u16 = 2;
const GS_OP_EMIT_CUT: u16 = 3;

pub struct Geo {
    pub facts: Gs,
    ins: BTreeMap<u32, Id>,
    outs: BTreeMap<u32, Id>,
    stage: Option<Id>,
    emitted: Option<Id>,
}

impl Geo {
    pub fn new(facts: Gs) -> Geo {
        Geo {
            facts,
            ins: BTreeMap::new(),
            outs: BTreeMap::new(),
            stage: None,
            emitted: None,
        }
    }
}

impl Lower<'_> {
    fn geo(&mut self) -> &mut Geo {
        self.geo.as_mut().expect("a geometry shader")
    }

    /// The system values of the legacy (ES/GS on LDS rings) geometry wave as tools/rdna2spirv.py sets them: v0 =
    /// vertex 0 | vertex 1 << 16 and v1 = vertex 2 as dword offsets 64 * i, s3 = 64 lanes of work (the prologue's
    /// s_bfm/s_cselect then leave EXEC full)
    pub(super) fn gs_input(&mut self, reg: Reg) -> Option<Id> {
        match reg {
            Reg::V(0) => Some(self.u(VTX_DW << 16)),
            Reg::V(1) => Some(self.u(2 * VTX_DW)),
            Reg::S(3) => Some(self.u(0x4000)),
            _ => None,
        }
    }

    fn gs_var(&mut self, out: bool, reg: u32) -> Id {
        let map = if out {
            &self.geo().outs
        } else {
            &self.geo().ins
        };
        if let Some(&v) = map.get(&reg) {
            return v;
        }
        let list = if out {
            &self.geo().facts.outs
        } else {
            &self.geo().facts.ins
        };
        let pos = list.iter().any(|r| r.0 == reg && r.1 == 1);
        let v4 = self.m.vector(self.t.float, 4);
        let (ty, sc) = if out {
            (v4, StorageClass::Output)
        } else {
            let k3 = self.u(3);
            (self.m.array(v4, k3), StorageClass::Input)
        };
        let ptr = self.m.pointer(sc, ty);
        let v = self.m.global_variable(ptr, sc);
        if pos {
            self.m
                .decorate(v, Decoration::BuiltIn, &[BuiltIn::Position.word()]);
        } else {
            self.m.decorate(v, Decoration::Location, &[reg]);
        }
        let dir = if out { "out" } else { "in" };
        let name = if pos {
            format!("gs_{dir}_pos")
        } else {
            format!("gs_{dir}{reg}")
        };
        self.m.name(v, &name);
        self.interface.push(v);
        if out {
            self.geo().outs.insert(reg, v);
        } else {
            self.geo().ins.insert(reg, v);
        }
        v
    }

    // The emitted vertices' outputs, staged per slot (maxv * nreg vec4s), and how many were emitted
    fn gs_staging(&mut self) -> (Id, Id) {
        if let (Some(s), Some(e)) = (self.geo().stage, self.geo().emitted) {
            return (s, e);
        }
        let n = self.geo().facts.maxv * self.geo().facts.nreg;
        let v4 = self.m.vector(self.t.float, 4);
        let k = self.u(n);
        let arr = self.m.array(v4, k);
        let ptr = self.m.pointer(StorageClass::Function, arr);
        let s = self.m.id();
        let null = self.m.constant_null(arr);
        self.fn_vars.push((s, ptr, Some(null)));
        let uptr = self.m.pointer(StorageClass::Function, self.t.uint);
        let e = self.m.id();
        let z = self.u(0);
        self.fn_vars.push((e, uptr, Some(z)));
        self.geo().stage = Some(s);
        self.geo().emitted = Some(e);
        (s, e)
    }

    /// LDS in a geometry shader (tools/rdna2spirv.py gs_ds): a read at byte address A + offset is input vertex
    /// A >> 8, dword (offset / 4) mod 64 = 4 * register + channel of the ES output; a write goes to the lane's
    /// GSVS area, emitted vertex k at dwords [4 nreg k, 4 nreg (k + 1)), dword 4 * register + channel of the output
    pub(super) fn gs_ds(&mut self, inst: &Inst, name: &str, guard: Option<Bool>) -> R {
        let Fields::Ds {
            dst,
            addr,
            ref data,
            offset0,
            offset1,
            ..
        } = inst.fields
        else {
            return Err(());
        };
        let byte = u32::from(offset0) | u32::from(offset1) << 8;
        let on = match guard {
            Some(g) => self.guard_on(g),
            None => self.bk(true),
        };
        let reads: Option<Vec<u32>> = match name {
            "ds_read2_b32" => Some(vec![offset0.into(), offset1.into()]),
            "ds_read_b32" | "ds_read_b64" | "ds_read_b96" | "ds_read_b128" => {
                if byte % 4 != 0 {
                    return Err(());
                }
                let n = match name {
                    "ds_read_b32" => 1,
                    "ds_read_b64" => 2,
                    "ds_read_b96" => 3,
                    _ => 4,
                };
                Some((0..n).map(|k| byte / 4 + k).collect())
            }
            _ => None,
        };
        if let Some(dws) = reads {
            let Some(Operand::Vector { reg: d, .. }) = dst else {
                return Err(());
            };
            let a = self.word(addr.as_ref().ok_or(())?, 0)?;
            let k8 = self.u(8);
            let vtx = self.uop(Op::ShiftRightLogical, &[a, k8]);
            for (k, dw) in dws.into_iter().enumerate() {
                let dw = dw % VTX_DW;
                let (reg, comp) = (dw / 4, dw % 4);
                let known = self.geo().facts.ins.iter().any(|r| r.0 == reg);
                let x = if known {
                    let var = self.gs_var(false, reg);
                    let v4 = self.m.vector(self.t.float, 4);
                    let ptr = self.m.pointer(StorageClass::Input, v4);
                    let p = self.m.value(Op::AccessChain, ptr, &[var, vtx]);
                    let v = self.m.value(Op::Load, v4, &[p]);
                    let f = self.m.value(Op::CompositeExtract, self.t.float, &[v, comp]);
                    self.tou(f)
                } else {
                    self.u(0)
                };
                let r = Reg::V(d + k as u8);
                let old = self.get(r);
                let x = self.select_u(on, x, old);
                self.set(r, x);
            }
            return Ok(());
        }
        let items: Vec<(u32, Operand, u8)> = match (name, data.as_slice()) {
            ("ds_write2_b32", [a, b]) => vec![(offset0.into(), *a, 0), (offset1.into(), *b, 0)],
            ("ds_write_b32", [a]) => vec![(byte / 4, *a, 0)],
            ("ds_write_b64", [a]) => vec![(byte / 4, *a, 0), (byte / 4 + 1, *a, 1)],
            _ => return Err(()),
        };
        let nreg = self.geo().facts.nreg;
        let maxv = self.geo().facts.maxv;
        let (stage, _) = self.gs_staging();
        for (dw, o, d) in items {
            let (slot, rem) = (dw / (4 * nreg), dw % (4 * nreg));
            if slot >= maxv {
                return Err(());
            }
            let (reg, comp) = (rem / 4, rem % 4);
            let u = self.word(&o, d)?;
            let f = self.tof(u);
            let v4 = self.m.vector(self.t.float, 4);
            let ptr = self.m.pointer(StorageClass::Function, v4);
            let idx = self.u(slot * nreg + reg);
            let p = self.m.value(Op::AccessChain, ptr, &[stage, idx]);
            let old = self.m.value(Op::Load, v4, &[p]);
            let new = self.m.value(Op::CompositeInsert, v4, &[f, old, comp]);
            let r = self.op(Op::Select, v4, &[on, new, old]);
            self.m.emit(Op::Store, &[p, r]);
        }
        Ok(())
    }

    /// s_sendmsg in a geometry shader: GS_OP_EMIT copies staging slot <emitted> to the outputs and emits it (CUT
    /// then ends the strip), GS_OP_CUT ends it, in the lanes in EXEC; GS_DONE needs nothing
    pub(super) fn gs_sendmsg(&mut self, imm: u16) -> R {
        let (msg, op) = (imm & 15, imm >> 4 & 3);
        if msg == MSG_GS_DONE {
            return Ok(());
        }
        if msg != MSG_GS || imm >> 8 & 3 != 0 {
            return Err(());
        }
        let on = self.exec_on();
        match op {
            GS_OP_CUT => {
                let merge = self.begin_if(on);
                self.m.emit(Op::EndPrimitive, &[]);
                self.end_if(merge);
            }
            GS_OP_EMIT | GS_OP_EMIT_CUT => {
                let (stage, emitted) = self.gs_staging();
                let nreg = self.geo().facts.nreg;
                let outs = self.geo().facts.outs.clone();
                let merge = self.begin_if(on);
                let k = self.m.value(Op::Load, self.t.uint, &[emitted]);
                let kn = self.u(nreg);
                let base = self.uop(Op::IMul, &[k, kn]);
                let v4 = self.m.vector(self.t.float, 4);
                let ptr = self.m.pointer(StorageClass::Function, v4);
                for (reg, _) in outs {
                    let kr = self.u(reg);
                    let i = self.uop(Op::IAdd, &[base, kr]);
                    let p = self.m.value(Op::AccessChain, ptr, &[stage, i]);
                    let v = self.m.value(Op::Load, v4, &[p]);
                    let var = self.gs_var(true, reg);
                    self.m.emit(Op::Store, &[var, v]);
                }
                self.m.emit(Op::EmitVertex, &[]);
                if op == GS_OP_EMIT_CUT {
                    self.m.emit(Op::EndPrimitive, &[]);
                }
                let one = self.u(1);
                let k2 = self.uop(Op::IAdd, &[k, one]);
                self.m.emit(Op::Store, &[emitted, k2]);
                self.end_if(merge);
            }
            _ => return Err(()),
        }
        Ok(())
    }
}
