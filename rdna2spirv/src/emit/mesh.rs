use std::collections::BTreeSet;

use victory_shader::gfx10::Fields;
use victory_shader::ir::{self, Inst, Reg};
use victory_shader::structure::Bool;

use super::compute::Lower;
use crate::front::Ms;
use crate::spirv::builder::Id;
use crate::spirv::enums::{
    BuiltIn, Capability, Decoration, Op, Scope, SelectionControl, StorageClass,
};

type R<T = ()> = Result<T, ()>;

const POS0: u8 = 12;
const PRIM: u8 = 20;
const PARAM0: u8 = 32;
const MSG_GS_ALLOC_REQ: u16 = 9;
const M0: u8 = 124;

pub struct Mesh {
    pub facts: Ms,
    /// The params exported, and whether pos1+ carries clip or cull distances
    params: BTreeSet<u32>,
    clip: bool,
    cull: bool,

    pub(super) wg_id: Id,
    num_wg: Id,
    local_index: Id,
    counts: Id,
    vars: Option<Staging>,
    param_vars: std::collections::BTreeMap<u32, Id>,
}

// What each invocation exported (thread t exports vertex t and primitive t), written to the mesh outputs at the end
#[derive(Clone, Copy)]
struct Staging {
    pos: Id,
    prim: Id,
    has_vtx: Id,
    has_prim: Id,
    clip: Option<Id>,
    cull: Option<Id>,
}

impl Mesh {
    pub fn new(facts: Ms, p: &ir::Program) -> Mesh {
        let (mut params, mut clip, mut cull) = (BTreeSet::new(), false, false);
        for inst in p.blocks.iter().flat_map(|b| &b.insts) {
            if let Fields::Exp { target, src, .. } = inst.fields {
                if src.iter().all(Option::is_none) {
                    continue;
                }
                if target >= PARAM0 {
                    params.insert(u32::from(target - PARAM0));
                } else if (POS0 + 1..POS0 + 4).contains(&target) {
                    if let Some(map) = facts.layout.pos_map.get(&u32::from(target - POS0)) {
                        for (c, &(is_clip, _)) in map {
                            if src.get(*c as usize).is_some_and(Option::is_some) {
                                clip |= is_clip;
                                cull |= !is_clip;
                            }
                        }
                    }
                }
            }
        }
        Mesh {
            facts,
            params,
            clip,
            cull,
            wg_id: 0,
            num_wg: 0,
            local_index: 0,
            counts: 0,
            vars: None,
            param_vars: std::collections::BTreeMap::new(),
        }
    }
}

impl Mesh {
    pub(super) fn info(&self, i: &mut super::Info) {
        i.params = self
            .params
            .iter()
            .map(|&n| self.facts.layout.param_location(n))
            .collect();
    }
}

impl Lower<'_> {
    fn mesh(&mut self) -> &mut Mesh {
        self.mesh.as_mut().expect("a mesh shader")
    }

    /// The mesh stage's globals: its ids, the counts GS_ALLOC_REQ sends, LocalSize and the output limits
    pub(super) fn mesh_setup(&mut self) {
        self.need(Capability::MeshShadingEXT);
        self.m.extension("SPV_EXT_mesh_shader");
        let input = |l: &mut Self, ty: Id, b: BuiltIn, name: &str| {
            let ptr = l.m.pointer(StorageClass::Input, ty);
            let v = l.m.global_variable(ptr, StorageClass::Input);
            l.m.decorate(v, Decoration::BuiltIn, &[b.word()]);
            l.m.name(v, name);
            l.interface.push(v);
            v
        };
        let v3 = self.t.v3uint;
        let wg = input(self, v3, BuiltIn::WorkgroupId, "wg_id");
        let nwg = input(self, v3, BuiltIn::NumWorkgroups, "num_wg");
        let li = input(
            self,
            self.t.uint,
            BuiltIn::LocalInvocationIndex,
            "local_index",
        );
        let ptr = self.m.pointer(StorageClass::Workgroup, self.t.uint);
        let counts = self.m.global_variable(ptr, StorageClass::Workgroup);
        self.m.name(counts, "ms_counts");
        self.interface.push(counts);
        let m = self.mesh();
        m.wg_id = wg;
        m.num_wg = nwg;
        m.local_index = li;
        m.counts = counts;
    }

    /// v5 = the group's linear index * the group size + the local index (the first launch vertex of the lane),
    /// s3 = the merged-wave info, the wave in [27:24] (tools/rdna2spirv.py)
    pub(super) fn ms_input(&mut self, reg: Reg) -> Option<Id> {
        let (wg, nwg, li) = {
            let m = self.mesh();
            (m.wg_id, m.num_wg, m.local_index)
        };
        let lidx = self.m.value(Op::Load, self.t.uint, &[li]);
        match reg {
            Reg::V(5) if super::ms_workgroup_index() => {
                const WORKGROUP_INDEX: u32 = 9;
                let set = self.bootytrap_set();
                let lin = self
                    .m
                    .value(Op::ExtInst, self.t.uint, &[set, WORKGROUP_INDEX]);
                let threads = self.mesh().facts.threads;
                let kt = self.u(threads);
                let base = self.uop(Op::IMul, &[lin, kt]);
                Some(self.uop(Op::IAdd, &[base, lidx]))
            }
            Reg::V(5) => {
                let v3 = self.t.v3uint;
                let w = self.m.value(Op::Load, v3, &[wg]);
                let n = self.m.value(Op::Load, v3, &[nwg]);
                let c = |l: &mut Self, v: Id, k: u32| {
                    l.m.value(Op::CompositeExtract, l.t.uint, &[v, k])
                };
                let (wx, wy, wz) = (c(self, w, 0), c(self, w, 1), c(self, w, 2));
                let (nx, ny) = (c(self, n, 0), c(self, n, 1));
                let nxy = self.uop(Op::IMul, &[nx, ny]);
                let z = self.uop(Op::IMul, &[wz, nxy]);
                let y = self.uop(Op::IMul, &[wy, nx]);
                let yz = self.uop(Op::IAdd, &[y, z]);
                let lin = self.uop(Op::IAdd, &[wx, yz]);
                let threads = self.mesh().facts.threads;
                let kt = self.u(threads);
                let base = self.uop(Op::IMul, &[lin, kt]);
                Some(self.uop(Op::IAdd, &[base, lidx]))
            }
            Reg::S(3) => {
                let (k6, k24) = (self.u(6), self.u(24));
                let wave = self.uop(Op::ShiftRightLogical, &[lidx, k6]);
                Some(self.uop(Op::ShiftLeftLogical, &[wave, k24]))
            }
            _ => None,
        }
    }

    fn staging(&mut self) -> Staging {
        if let Some(s) = self.mesh().vars {
            return s;
        }
        let v4 = self.m.vector(self.t.float, 4);
        let var = |l: &mut Self, ty: Id| {
            let ptr = l.m.pointer(StorageClass::Function, ty);
            let v = l.m.id();
            let null = l.m.constant_null(ty);
            l.fn_vars.push((v, ptr, Some(null)));
            v
        };
        let (clip_n, cull_n) = (self.mesh().facts.layout.clip, self.mesh().facts.layout.cull);
        let (clip, cull) = (self.mesh().clip, self.mesh().cull);
        let arr = |l: &mut Self, n: u32| {
            let k = l.u(n.max(1));
            let a = l.m.array(l.t.float, k);
            var(l, a)
        };
        let s = Staging {
            pos: var(self, v4),
            prim: var(self, self.t.uint),
            has_vtx: var(self, self.t.bool),
            has_prim: var(self, self.t.bool),
            clip: clip.then(|| arr(self, clip_n)),
            cull: cull.then(|| arr(self, cull_n)),
        };
        self.mesh().vars = Some(s);
        s
    }

    fn param_staging(&mut self, n: u32) -> Id {
        if let Some(&v) = self.mesh().param_vars.get(&n) {
            return v;
        }
        let v4 = self.m.vector(self.t.float, 4);
        let ptr = self.m.pointer(StorageClass::Function, v4);
        let v = self.m.id();
        let null = self.m.constant_null(v4);
        self.fn_vars.push((v, ptr, Some(null)));
        self.mesh().param_vars.insert(n, v);
        v
    }

    fn or_into(&mut self, var: Id, on: Id) {
        let old = self.m.value(Op::Load, self.t.bool, &[var]);
        let r = self.bop(Op::LogicalOr, &[old, on]);
        self.m.emit(Op::Store, &[var, r]);
    }

    fn keep_on(&mut self, ptr: Id, ty: Id, on: Id, x: Id) {
        let old = self.m.value(Op::Load, ty, &[ptr]);
        let r = self.op(Op::Select, ty, &[on, x, old]);
        self.m.emit(Op::Store, &[ptr, r]);
    }

    /// An NGG export in a mesh shader (tools/rdna2spirv.py ms_export): thread t's vertex (pos, param) and primitive
    /// (prim: indices at [8:0], [18:10], [28:20], culled at bit 31), staged and written to the outputs at the end;
    /// an export with every channel off is a dummy and writes nothing
    pub(super) fn ms_export(&mut self, inst: &Inst, guard: Option<Bool>) -> R {
        let Fields::Exp {
            target, src, compr, ..
        } = inst.fields
        else {
            return Err(());
        };
        if src.iter().all(Option::is_none) {
            return Ok(());
        }
        if compr {
            return Err(());
        }
        let on = match guard {
            Some(g) => self.guard_on(g),
            None => self.bk(true),
        };
        let s = self.staging();
        if target == PRIM {
            let u = self.word(src[0].as_ref().ok_or(())?, 0)?;
            self.keep_on(s.prim, self.t.uint, on, u);
            self.or_into(s.has_prim, on);
            return Ok(());
        }
        let mut comps = [0; 4];
        for (c, o) in src.iter().enumerate() {
            comps[c] = match o {
                Some(o) => {
                    let u = self.word(o, 0)?;
                    self.tof(u)
                }
                None => self.fk(0.0),
            };
        }
        if (POS0 + 1..POS0 + 4).contains(&target) {
            let Some(map) = self
                .mesh()
                .facts
                .layout
                .pos_map
                .get(&u32::from(target - POS0))
                .cloned()
            else {
                return Ok(());
            };
            let mut wrote = false;
            for (c, (clip, idx)) in map {
                if src.get(c as usize).is_some_and(Option::is_some) {
                    let arr = if clip { s.clip } else { s.cull }.ok_or(())?;
                    let ptr = self.m.pointer(StorageClass::Function, self.t.float);
                    let k = self.u(idx);
                    let p = self.m.value(Op::AccessChain, ptr, &[arr, k]);
                    self.keep_on(p, self.t.float, on, comps[c as usize]);
                    wrote = true;
                }
            }
            if wrote {
                self.or_into(s.has_vtx, on);
            }
            return Ok(());
        }
        let var = if target == POS0 {
            s.pos
        } else if target >= PARAM0 {
            self.param_staging(u32::from(target - PARAM0))
        } else {
            return Err(());
        };
        let v4 = self.m.vector(self.t.float, 4);
        let v = self.m.value(Op::CompositeConstruct, v4, &comps);
        self.keep_on(var, v4, on, v);
        self.or_into(s.has_vtx, on);
        Ok(())
    }

    pub(super) fn mesh_local_index(&mut self) -> Id {
        let v = self.mesh().local_index;
        self.m.value(Op::Load, self.t.uint, &[v])
    }

    /// s_sendmsg GS_ALLOC_REQ: m0 = vertices | primitives << 12, the same in every lane; one invocation of the wave
    /// that sends it stores it. Not invocation 0: a program can send from its last wave only (ms_wave_info_s3), and
    /// the counts were then never stored (the Python's rule, SHADER-766, left them uninitialized there)
    pub(super) fn ms_sendmsg(&mut self, imm: u16) -> R {
        if imm & 15 != MSG_GS_ALLOC_REQ {
            return Err(());
        }
        let m0 = self.get(Reg::S(M0));
        let lead = if self.emulating() {
            self.x_elect()
        } else {
            let scope = self.u(Scope::Subgroup.word());
            self.m
                .value(Op::GroupNonUniformElect, self.t.bool, &[scope])
        };
        let counts = self.mesh().counts;
        let merge = self.begin_if(lead);
        self.m.emit(Op::Store, &[counts, m0]);
        self.end_if(merge);
        Ok(())
    }

    /// The end: wait for the counts, declare them once, then each thread writes the vertex and primitive it
    /// exported (index = LocalInvocationIndex), the culled flag on either side of a branch (SHADER-575)
    pub(super) fn mesh_end(&mut self) {
        if self.mesh.is_none() {
            return;
        }
        let s = self.staging();
        let (maxv, maxp) = (self.mesh().facts.maxv, self.mesh().facts.maxp);
        let (clip_n, cull_n) = (self.mesh().facts.layout.clip, self.mesh().facts.layout.cull);
        let wg = self.u(Scope::Workgroup.word());
        let sem = self.u(0x108);
        self.m.emit(Op::ControlBarrier, &[wg, wg, sem]);
        let counts = self.mesh().counts;
        let c = self.m.value(Op::Load, self.t.uint, &[counts]);
        let (kfff, k12) = (self.u(0xFFF), self.u(12));
        let v0 = self.uop(Op::BitwiseAnd, &[c, kfff]);
        let p1 = self.uop(Op::ShiftRightLogical, &[c, k12]);
        let p0 = self.uop(Op::BitwiseAnd, &[p1, kfff]);
        let (kv, kp) = (self.u(maxv), self.u(maxp));
        let nv = self.ext(self.t.uint, crate::spirv::enums::Glsl::UMin, &[v0, kv]);
        let np = self.ext(self.t.uint, crate::spirv::enums::Glsl::UMin, &[p0, kp]);
        self.m.emit(Op::SetMeshOutputsEXT, &[nv, np]);
        let li = self.mesh().local_index;
        let lidx = self.m.value(Op::Load, self.t.uint, &[li]);
        let v4 = self.m.vector(self.t.float, 4);
        // Vertex outputs: Position (with the distances, a block) and the params
        let (clip, cull) = (s.clip.is_some(), s.cull.is_some());
        let block = clip || cull;
        let kmv = self.u(maxv);
        let vtx = if block {
            let mut members = vec![v4];
            if clip {
                let k = self.u(clip_n);
                members.push(self.m.array(self.t.float, k));
            }
            if cull {
                let k = self.u(cull_n);
                members.push(self.m.array(self.t.float, k));
            }
            let st = self.m.struct_type(&members);
            self.m.decorate(st, Decoration::Block, &[]);
            self.m
                .member_decorate(st, 0, Decoration::BuiltIn, &[BuiltIn::Position.word()]);
            let mut mi = 1;
            if clip {
                self.m.member_decorate(
                    st,
                    mi,
                    Decoration::BuiltIn,
                    &[BuiltIn::ClipDistance.word()],
                );
                self.need(Capability::ClipDistance);
                mi += 1;
            }
            if cull {
                self.m.member_decorate(
                    st,
                    mi,
                    Decoration::BuiltIn,
                    &[BuiltIn::CullDistance.word()],
                );
                self.need(Capability::CullDistance);
            }
            self.m.array(st, kmv)
        } else {
            self.m.array(v4, kmv)
        };
        let out = |l: &mut Self, ty: Id, name: &str| {
            let ptr = l.m.pointer(StorageClass::Output, ty);
            let v = l.m.global_variable(ptr, StorageClass::Output);
            l.m.name(v, name);
            l.interface.push(v);
            v
        };
        let vtx_var = out(self, vtx, if block { "ms_out_vtx" } else { "ms_out_pos" });
        if !block {
            self.m
                .decorate(vtx_var, Decoration::BuiltIn, &[BuiltIn::Position.word()]);
        }
        let params: Vec<u32> = self.mesh().params.iter().copied().collect();
        let mut param_vars = Vec::new();
        for n in params {
            let ty = self.m.array(v4, kmv);
            let v = out(self, ty, &format!("ms_out_param{n}"));
            let location = self.mesh().facts.layout.param_location(n);
            self.m.decorate(v, Decoration::Location, &[location]);
            param_vars.push((n, v));
        }
        let kmp = self.u(maxp);
        let v3 = self.t.v3uint;
        let idx_ty = self.m.array(v3, kmp);
        let idx_var = out(self, idx_ty, "ms_prim_idx");
        self.m.decorate(
            idx_var,
            Decoration::BuiltIn,
            &[BuiltIn::PrimitiveTriangleIndicesEXT.word()],
        );
        let cull_st = self.m.struct_type(&[self.t.bool]);
        self.m.decorate(cull_st, Decoration::Block, &[]);
        self.m.member_decorate(
            cull_st,
            0,
            Decoration::BuiltIn,
            &[BuiltIn::CullPrimitiveEXT.word()],
        );
        self.m
            .member_decorate(cull_st, 0, Decoration::PerPrimitiveEXT, &[]);
        let cull_ty = self.m.array(cull_st, kmp);
        let cull_var = out(self, cull_ty, "ms_cull");

        let hv = self.m.value(Op::Load, self.t.bool, &[s.has_vtx]);
        let inv = self.bop(Op::ULessThan, &[lidx, nv]);
        let wv = self.bop(Op::LogicalAnd, &[hv, inv]);
        let merge = self.begin_if(wv);
        let pos = self.m.value(Op::Load, v4, &[s.pos]);
        let pv4 = self.m.pointer(StorageClass::Output, v4);
        let pf = self.m.pointer(StorageClass::Output, self.t.float);
        let ffn = self.m.pointer(StorageClass::Function, self.t.float);
        let pp = if block {
            let z = self.u(0);
            self.m.value(Op::AccessChain, pv4, &[vtx_var, lidx, z])
        } else {
            self.m.value(Op::AccessChain, pv4, &[vtx_var, lidx])
        };
        self.m.emit(Op::Store, &[pp, pos]);
        // One float at a time: SPIRV-Cross makes a whole-array store a C array assignment (SHADER-155)
        let mut member = 1;
        for (arr, n) in [(s.clip, clip_n), (s.cull, cull_n)] {
            let Some(arr) = arr else { continue };
            let km = self.u(member);
            for i in 0..n {
                let ki = self.u(i);
                let sp = self.m.value(Op::AccessChain, ffn, &[arr, ki]);
                let x = self.m.value(Op::Load, self.t.float, &[sp]);
                let dp = self.m.value(Op::AccessChain, pf, &[vtx_var, lidx, km, ki]);
                self.m.emit(Op::Store, &[dp, x]);
            }
            member += 1;
        }
        for (n, var) in param_vars {
            let st = self.param_staging(n);
            let x = self.m.value(Op::Load, v4, &[st]);
            let dp = self.m.value(Op::AccessChain, pv4, &[var, lidx]);
            self.m.emit(Op::Store, &[dp, x]);
        }
        self.end_if(merge);
        let hp = self.m.value(Op::Load, self.t.bool, &[s.has_prim]);
        let inp = self.bop(Op::ULessThan, &[lidx, np]);
        let wp = self.bop(Op::LogicalAnd, &[hp, inp]);
        let merge = self.begin_if(wp);
        let pr = self.m.value(Op::Load, self.t.uint, &[s.prim]);
        let k1ff = self.u(0x1FF);
        let mut ix = Vec::new();
        for sh in [0, 10, 20] {
            let k = self.u(sh);
            let x = self.uop(Op::ShiftRightLogical, &[pr, k]);
            ix.push(self.uop(Op::BitwiseAnd, &[x, k1ff]));
        }
        let mix = self.m.value(Op::CompositeConstruct, v3, &ix);
        let pv3 = self.m.pointer(StorageClass::Output, v3);
        let dp = self.m.value(Op::AccessChain, pv3, &[idx_var, lidx]);
        self.m.emit(Op::Store, &[dp, mix]);
        let k31 = self.u(31);
        let nb = self.uop(Op::ShiftRightLogical, &[pr, k31]);
        let culled = self.ne0(nb);
        let pb = self.m.pointer(StorageClass::Output, self.t.bool);
        let z = self.u(0);
        let cp = self.m.value(Op::AccessChain, pb, &[cull_var, lidx, z]);
        let (yes, no, end) = (self.m.id(), self.m.id(), self.m.id());
        self.m
            .emit(Op::SelectionMerge, &[end, SelectionControl::None.word()]);
        self.m.emit(Op::BranchConditional, &[culled, yes, no]);
        for (label, value) in [(yes, true), (no, false)] {
            self.m.emit(Op::Label, &[label]);
            let b = self.bk(value);
            self.m.emit(Op::Store, &[cp, b]);
            self.m.emit(Op::Branch, &[end]);
        }
        self.m.emit(Op::Label, &[end]);
        self.end_if(merge);
        if std::env::var("RDNA2SPIRV_MESH_CAPTURE").is_ok() {
            self.mesh_capture(c, nv, np, lidx);
        }
    }

    fn mesh_capture(&mut self, counts: Id, nv: Id, np: Id, lidx: Id) {
        let s = self.staging();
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
        let wide = self.t.ulong;
        let lo = self.m.value(Op::UConvert, wide, &[w[0]]);
        let hi = self.m.value(Op::UConvert, wide, &[w[1]]);
        let k32 = self.ul(32);
        let hi = self.op(Op::ShiftLeftLogical, wide, &[hi, k32]);
        let addr = self.op(Op::BitwiseOr, wide, &[hi, lo]);
        let z64 = self.ul(0);
        let has_addr = self.bop(Op::INotEqual, &[addr, z64]);
        let wg = self.mesh().wg_id;
        let v3 = self.t.v3uint;
        let g = self.m.value(Op::Load, v3, &[wg]);
        let gx = self.m.value(Op::CompositeExtract, self.t.uint, &[g, 0]);
        let gy = self.m.value(Op::CompositeExtract, self.t.uint, &[g, 1]);
        let gz = self.m.value(Op::CompositeExtract, self.t.uint, &[g, 2]);
        let gxy = self.uop(Op::BitwiseOr, &[gx, gy]);
        let gall = self.uop(Op::BitwiseOr, &[gxy, gz]);
        let first = self.bop(Op::IEqual, &[gall, zero]);
        let go = self.bop(Op::LogicalAnd, &[has_addr, first]);
        let merge = self.begin_if(go);
        let l64 = self.m.value(Op::UConvert, wide, &[lidx]);
        let k64 = self.ul(64);
        let off = self.op(Op::IMul, wide, &[l64, k64]);
        let base = self.op(Op::IAdd, wide, &[addr, off]);
        let rt = self.m.runtime_array(self.t.uint, 4);
        let ptr = self.m.pointer(StorageClass::PhysicalStorageBuffer, rt);
        let arr = self.op(Op::ConvertUToPtr, ptr, &[base]);
        let v4 = self.m.vector(self.t.float, 4);
        let hv = self.m.value(Op::Load, self.t.bool, &[s.has_vtx]);
        let hp = self.m.value(Op::Load, self.t.bool, &[s.has_prim]);
        let (one, nil) = (self.u(1), self.u(0));
        let hvu = self.op(Op::Select, self.t.uint, &[hv, one, nil]);
        let hpu = self.op(Op::Select, self.t.uint, &[hp, one, nil]);
        let pos = self.m.value(Op::Load, v4, &[s.pos]);
        let mut words = vec![lidx, counts, hvu, hpu];
        for c in 0..4 {
            let f = self.m.value(Op::CompositeExtract, self.t.float, &[pos, c]);
            words.push(self.m.value(Op::Bitcast, self.t.uint, &[f]));
        }
        let prim = self.m.value(Op::Load, self.t.uint, &[s.prim]);
        words.push(prim);
        words.push(nv);
        words.push(np);
        words.push(self.u(0xC0FFEE));
        let pw = self
            .m
            .pointer(StorageClass::PhysicalStorageBuffer, self.t.uint);
        for (k, &x) in words.iter().enumerate() {
            let ki = self.u(k as u32);
            let p = self.m.value(Op::AccessChain, pw, &[arr, ki]);
            self.m.emit(Op::Store, &[p, x, 2, 4]);
        }
        self.end_if(merge);
    }
}
