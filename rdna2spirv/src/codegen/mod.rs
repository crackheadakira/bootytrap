//! The SPIR-V generator (`class Gen` in `tools/rdna2spirv.py`). Emits SPIR-V assembly text lines; `assemble` turns
//! its state into a module. Production configuration only: wave64 emulation and the fallback flags are refused
//! (docs/rdna2spirv_rust.md, phase 7). Instruction identity is the position (block, index) where the Python used
//! `id(ins)`.

pub mod alu;
pub mod assemble;
pub mod cmp;
mod insn;
pub mod ops;
pub mod setup;
pub mod translate;

use std::collections::{BTreeSet, HashMap, HashSet};

use indexmap::IndexMap;

use crate::ir::Insn;
use crate::lane_masks::{self, At, Key, Kind};
use crate::prelude::{Unsupported, base_op};
use crate::pystr::Json;

pub type R<T> = Result<T, Unsupported>;

pub fn unsupported<T>(m: impl Into<String>) -> R<T> {
    Err(Unsupported(m.into()))
}

pub const USER_SGPRS: i64 = 32;
/// Size of the %sgpr array without the parking slots.
pub const SGPRS: i64 = 128;
pub const VCC_LO_SGPR: i64 = 106;
pub const VCC_HI_SGPR: i64 = 107;
pub const MIN_ACTIVE_RUN: usize = 2;
pub const MAX_SHARED_BYTES: i64 = 65536;

pub const NOOPS: &[&str] = &[
    "s_sleep",
    "v_nop",
    "v_pipeflush",
    "s_nop",
    "s_inst_prefetch",
    "s_endpgm",
    "s_setprio",
    "s_clause",
    "s_delay_alu",
    "s_waitcnt",
    "s_waitcnt_vscnt",
    "s_waitcnt_vmcnt",
    "s_waitcnt_expcnt",
    "s_waitcnt_lgkmcnt",
    "s_waitcnt_depctr",
    "s_icache_inv",
    "s_ttracedata",
    "s_ttracedata_imm",
    "s_code_end",
    "s_version",
    "ds_nop",
    "v_clrexcp",
    "s_atc_probe",
    "s_atc_probe_buffer",
    "s_incperflevel",
    "s_decperflevel",
    "s_wakeup",
];
pub const NOT_LANE_LOCAL: &[&str] = &[
    "v_cmp",
    "v_readlane",
    "v_readfirstlane",
    "v_writelane",
    "v_permlane",
    "v_mbcnt",
    "v_interp",
    "v_div_scale",
    "v_mad_u64_u32",
    "v_mad_i64_i32",
];
pub const DPP_MODS: &[&str] = &[
    "quad_perm",
    "row_",
    "wave_",
    "dpp8",
    "bank_mask",
    "bound_ctrl",
    "fi:",
];
/// What a lane-local instruction may not emit inside an active run.
pub const RUN_FORBIDDEN: &[&str] = &[
    "OpGroup",
    "OpControlBarrier",
    "OpMemoryBarrier",
    "OpImage",
    "OpDPd",
    "OpFwidth",
    "OpAtomic",
    "OpKill",
    "OpTerminateInvocation",
    "OpDemoteToHelperInvocation",
    "OpEmit",
    "OpEndPrimitive",
    "OpReturn",
    "OpFunctionCall",
    "OpLoopMerge",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegKind {
    Vgpr,
    Sgpr,
}

/// A PS system VGPR's source (`Gen.frag_inputs` values).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FragInput {
    Comp(i64),
    Front,
    BaryI,
    BaryJ,
}

#[derive(Clone, Debug)]
pub struct CsInfo {
    pub user: i64,
    pub tgid: Vec<i64>,
    pub tid: i64,
    pub size: (i64, i64, i64),
}

#[derive(Clone, Debug)]
pub struct MsInfo {
    pub maxv: i64,
    pub maxp: i64,
    pub topology: i64,
    pub threads: i64,
    pub size: (i64, i64, i64),
    pub shared: i64,
}

#[derive(Clone, Debug)]
pub struct GsInfo {
    pub ins: Vec<(i64, i64)>,
    pub outs: Vec<(i64, i64)>,
    pub nreg: i64,
    pub maxv: i64,
}

/// Generator state (`Gen.__init__`, production fields).
pub struct Gen {
    pub stage: String,
    pub hoist_reg_ptrs: bool,
    pub reg_ptrs: IndexMap<(RegKind, i64), String>,
    pub cache_active: bool,
    pub exec_static_true: bool,
    pub active_ssa: Option<String>,
    pub body: Vec<String>,
    pub consts: IndexMap<u32, String>,
    pub bitcast_from: HashMap<String, String>,
    pub n: u64,
    pub outputs: IndexMap<String, String>,
    pub partial_color_outputs: BTreeSet<String>,
    pub inputs: IndexMap<String, Option<i64>>,
    pub interpolated: HashSet<String>,
    pub per_vertex: BTreeSet<i64>,
    pub param_max: i64,
    pub ij_capture: HashMap<String, String>,
    pub uses_psb: bool,
    pub uses_active: bool,
    pub vm_latch: bool,
    pub col_latched: Vec<String>,
    pub uses_tex: bool,
    pub uses_dynamic_sampled_index: bool,
    pub uses_dynamic_storage_index: bool,
    pub uses_subgroup: bool,
    pub uses_tex_array: bool,
    pub uses_storage: bool,
    pub uses_query: bool,
    pub uses_tex_1d: bool,
    pub uses_tex_3d: bool,
    pub uses_v4uint: bool,
    pub uses_store_views: BTreeSet<i64>,
    pub uses_int_sampler: bool,
    pub uses_int_fetch: BTreeSet<i64>,
    pub uses_d16_image: bool,
    pub uses_fmt_size: bool,
    pub uses_fmt_desc: bool,
    pub reads_store_views: bool,
    pub coherent_images: bool,
    pub writes_depth: bool,
    pub uses_smul: bool,
    pub uses_minlod: bool,
    pub uses_img_offset: bool,
    pub uses_pops: bool,
    pub round_mode: bool,
    pub uses_fhalf: bool,
    pub uses_f64: bool,
    pub uses_fma_khr: bool,
    pub uses_clock: BTreeSet<String>,
    pub uses_bvh: bool,
    pub lconsts: IndexMap<u64, String>,
    pub uses_vote: bool,
    pub uses_ballot: bool,
    pub uses_bcast_first: bool,
    pub uses_wave_bits: bool,
    pub uses_quad: bool,
    pub lane_masks: HashMap<At, Vec<(Key, Kind)>>,
    pub ever_mask: HashSet<i64>,
    pub cur_masks: Vec<(Key, Kind)>,
    pub cur_ins: Option<At>,
    pub mask_writes: HashSet<At>,
    pub write_all_lanes: bool,
    pub dpp_guard: Option<String>,
    pub active_run: bool,
    pub exec_changes: bool,
    pub parked: IndexMap<(i64, i64), i64>,
    pub uses_lds: bool,
    pub lds_dwords: i64,
    pub lds_need: i64,
    pub lds_declared: i64,
    pub lds_bound: Option<i64>,
    pub cs: Option<CsInfo>,
    pub ms: Option<MsInfo>,
    pub ms_params: BTreeSet<i64>,
    pub ms_alloc: bool,
    pub pos_map: IndexMap<i64, IndexMap<i64, (String, i64)>>,
    pub mrt_targets: Vec<i64>,
    pub pos_misc: BTreeSet<i64>,
    pub clip_count: i64,
    pub cull_count: i64,
    pub uses_clip: bool,
    pub uses_cull: bool,
    pub uses_layer: bool,
    pub uses_viewport: bool,
    pub gs: Option<GsInfo>,
    pub wave64: bool,
    pub cur_uniform_readlane: bool,
    pub w64_uniform_readlane: HashSet<At>,
    pub w64_scalar_spills: BTreeSet<(i64, i64)>,
    pub has_w64g: bool,
    pub eager_vars: Vec<(String, String)>,
    pub lane_either: HashMap<At, Vec<Key>>,
    pub cur_either: Vec<Key>,
    pub bar_rounds: bool,
    pub uses_storage3d: bool,
    pub uses_heap: bool,
    pub uses_codebase: bool,
    pub uses_pc_tail: bool,
    pub uses_long: bool,
    pub vertex_inputs: Vec<(i64, i64)>,
    pub vertex_signature: Vec<Json>,
    pub dynamic_format: bool,
    pub fixed_format_codes: BTreeSet<i64>,
    pub frag_inputs: IndexMap<i64, FragInput>,
    pub pixel_interpolants: Option<(usize, u128)>,
    pub pixel_flat: Vec<i64>,
    pub blocks: Vec<Option<Vec<String>>>,
    pub succ: Vec<Vec<usize>>,
    pub desc_fn: Option<Vec<String>>,
    pub tbuffer_norm_fns: IndexMap<i64, Vec<String>>,
    pub fmt_fn: Option<Vec<String>>,
    pub fmt_load_fn: Option<Vec<String>>,
    pub fmt_enc_fn: Option<Vec<String>>,
    pub sgpr_imm: HashMap<i64, u32>,
    pub desc_cache: IndexMap<(i64, i64), String>,
    pub block_label: String,
    pub build_meta: Json,
    pub nesting: Option<usize>,
    pub cur_insn: Option<Insn>,
    pub scan: (u64, usize, Vec<String>),
    pub body_gen: u64,
    pub v_interp_copy: HashMap<i64, (i64, i64)>,
    pub control_flow: String,
}

impl Gen {
    /// `Gen(stage, hoist_reg_ptrs=True, cache_active=True)`, as `translate()` creates it.
    pub fn new(stage: &str) -> Gen {
        Gen {
            stage: stage.to_string(),
            hoist_reg_ptrs: true,
            reg_ptrs: IndexMap::new(),
            cache_active: true,
            exec_static_true: false,
            active_ssa: None,
            body: Vec::new(),
            consts: IndexMap::new(),
            bitcast_from: HashMap::new(),
            n: 0,
            outputs: IndexMap::new(),
            partial_color_outputs: BTreeSet::new(),
            inputs: IndexMap::new(),
            interpolated: HashSet::new(),
            per_vertex: BTreeSet::new(),
            param_max: -1,
            ij_capture: HashMap::new(),
            uses_psb: false,
            uses_active: false,
            vm_latch: false,
            col_latched: Vec::new(),
            uses_tex: false,
            uses_dynamic_sampled_index: false,
            uses_dynamic_storage_index: false,
            uses_subgroup: false,
            uses_tex_array: false,
            uses_storage: false,
            uses_query: false,
            uses_tex_1d: false,
            uses_tex_3d: false,
            uses_v4uint: false,
            uses_store_views: BTreeSet::new(),
            uses_int_sampler: false,
            uses_int_fetch: BTreeSet::new(),
            uses_d16_image: false,
            uses_fmt_size: false,
            uses_fmt_desc: false,
            reads_store_views: false,
            coherent_images: false,
            writes_depth: false,
            uses_smul: false,
            uses_minlod: false,
            uses_img_offset: false,
            uses_pops: false,
            round_mode: false,
            uses_fhalf: false,
            uses_f64: false,
            uses_fma_khr: false,
            uses_clock: BTreeSet::new(),
            uses_bvh: false,
            lconsts: IndexMap::new(),
            uses_vote: false,
            uses_ballot: false,
            uses_bcast_first: false,
            uses_wave_bits: false,
            uses_quad: false,
            lane_masks: HashMap::new(),
            ever_mask: HashSet::new(),
            cur_masks: Vec::new(),
            cur_ins: None,
            mask_writes: HashSet::new(),
            write_all_lanes: false,
            dpp_guard: None,
            active_run: false,
            exec_changes: false,
            parked: IndexMap::new(),
            uses_lds: false,
            lds_dwords: 16384,
            lds_need: 0,
            lds_declared: 0,
            lds_bound: None,
            cs: None,
            ms: None,
            ms_params: BTreeSet::new(),
            ms_alloc: false,
            pos_map: IndexMap::new(),
            mrt_targets: Vec::new(),
            pos_misc: BTreeSet::new(),
            clip_count: 0,
            cull_count: 0,
            uses_clip: false,
            uses_cull: false,
            uses_layer: false,
            uses_viewport: false,
            gs: None,
            wave64: false,
            cur_uniform_readlane: false,
            w64_uniform_readlane: HashSet::new(),
            w64_scalar_spills: BTreeSet::new(),
            has_w64g: false,
            eager_vars: Vec::new(),
            lane_either: HashMap::new(),
            cur_either: Vec::new(),
            bar_rounds: false,
            uses_storage3d: false,
            uses_heap: false,
            uses_codebase: false,
            uses_pc_tail: false,
            uses_long: false,
            vertex_inputs: Vec::new(),
            vertex_signature: Vec::new(),
            dynamic_format: false,
            fixed_format_codes: BTreeSet::new(),
            frag_inputs: IndexMap::new(),
            pixel_interpolants: None,
            pixel_flat: Vec::new(),
            blocks: Vec::new(),
            succ: Vec::new(),
            desc_fn: None,
            tbuffer_norm_fns: IndexMap::new(),
            fmt_fn: None,
            fmt_load_fn: None,
            fmt_enc_fn: None,
            sgpr_imm: HashMap::new(),
            desc_cache: IndexMap::new(),
            block_label: "%entry".into(),
            build_meta: Json::Map(vec![]),
            nesting: None,
            cur_insn: None,
            scan: (0, 0, Vec::new()),
            body_gen: 0,
            v_interp_copy: HashMap::new(),
            control_flow: String::new(),
        }
    }

    pub fn tmp(&mut self) -> String {
        self.n += 1;
        format!("%t{}", self.n)
    }

    /// The id of the %uint constant v (mod 2^32), declared on first use.
    pub fn cu(&mut self, v: i128) -> String {
        let v = (v & 0xFFFF_FFFF) as u32;
        self.consts
            .entry(v)
            .or_insert_with(|| format!("%c{v:x}"))
            .clone()
    }

    fn drop_desc_cache_of(&mut self, r: i64) {
        if !self.desc_cache.is_empty() {
            self.desc_cache.retain(|k, _| !(k.0 <= r && r < k.0 + k.1));
        }
    }

    pub fn emit(&mut self, s: impl Into<String>) -> R<()> {
        let s: String = s.into();
        if !self.wave64 && (s.starts_with("OpStore %vcc ") || s.starts_with("OpStore %vcc_hi ")) {
            let r = if s.starts_with("OpStore %vcc ") {
                VCC_LO_SGPR
            } else {
                VCC_HI_SGPR
            };
            self.sgpr_imm.remove(&r);
            self.drop_desc_cache_of(r);
        }
        if s.starts_with("OpStore %active ") {
            if self.exec_static_true {
                return unsupported(format!(
                    "EXC RuntimeError OpStore %active emitted with exec_static_true: {s}"
                ));
            }
            self.active_ssa = s.split_whitespace().nth(2).map(str::to_string);
        } else if s.ends_with("= OpLabel") {
            self.active_ssa = None;
        }
        self.body.push(format!("         {s}"));
        Ok(())
    }

    /// A pointer to element r of %vgpr or %sgpr, hoisted to %entry (`hoist_reg_ptrs`).
    pub fn reg_ptr(&mut self, kind: RegKind, r: i64) -> String {
        if kind == RegKind::Sgpr && !self.wave64 && (r == VCC_LO_SGPR || r == VCC_HI_SGPR) {
            return if r == VCC_LO_SGPR {
                "%vcc".into()
            } else {
                "%vcc_hi".into()
            };
        }
        if let Some(p) = self.reg_ptrs.get(&(kind, r)) {
            return p.clone();
        }
        self.cu(i128::from(r));
        let p = format!("%reg_{}{r}", if kind == RegKind::Vgpr { 'v' } else { 's' });
        self.reg_ptrs.insert((kind, r), p.clone());
        p
    }

    pub fn load_reg(&mut self, kind: RegKind, r: i64) -> R<String> {
        let p = self.reg_ptr(kind, r);
        let t = self.tmp();
        self.emit(format!("{t} = OpLoad %uint {p}"))?;
        Ok(t)
    }

    pub fn store_reg(&mut self, kind: RegKind, r: i64, val: &str) -> R<()> {
        if kind == RegKind::Sgpr {
            self.sgpr_imm.remove(&r);
            self.drop_desc_cache_of(r);
        }
        let p = self.reg_ptr(kind, r);
        self.emit(format!("OpStore {p} {val}"))
    }

    pub fn tof(&mut self, u: &str) -> R<String> {
        if let Some(f) = self.bitcast_from.get(u) {
            return Ok(f.clone());
        }
        let f = self.tmp();
        self.emit(format!("{f} = OpBitcast %float {u}"))?;
        self.bitcast_from.insert(f.clone(), u.to_string());
        Ok(f)
    }

    pub fn tou(&mut self, f: &str) -> R<String> {
        if let Some(u) = self.bitcast_from.get(f) {
            return Ok(u.clone());
        }
        let u = self.tmp();
        self.emit(format!("{u} = OpBitcast %uint {f}"))?;
        self.bitcast_from.insert(u.clone(), f.to_string());
        Ok(u)
    }

    pub fn int_bits(&mut self, i: &str) -> R<String> {
        let u = self.tmp();
        self.emit(format!("{u} = OpBitcast %uint {i}"))?;
        Ok(u)
    }

    /// This lane's EXEC bit.
    pub fn active_b(&mut self) -> R<String> {
        if self.exec_static_true {
            return Ok("%true".into());
        }
        if self.cache_active {
            if let Some(a) = &self.active_ssa {
                return Ok(a.clone());
            }
            let b = self.tmp();
            self.emit(format!("{b} = OpLoad %bool %active"))?;
            self.active_ssa = Some(b.clone());
            return Ok(b);
        }
        let b = self.tmp();
        self.emit(format!("{b} = OpLoad %bool %active"))?;
        Ok(b)
    }

    /// EXEC as a lane mask for this invocation: all-ones if active, else 0.
    pub fn exec_value(&mut self) -> R<String> {
        if self.exec_static_true {
            return Ok(self.cu(0xFFFF_FFFF));
        }
        let r = self.tmp();
        let a = self.active_b()?;
        let (ones, zero) = (self.cu(0xFFFF_FFFF), self.cu(0));
        self.emit(format!("{r} = OpSelect %uint {a} {ones} {zero}"))?;
        Ok(r)
    }

    /// `may_write_exec`.
    pub fn may_write_exec(ins: &Insn) -> bool {
        let op = base_op(&ins.op);
        op.contains("saveexec")
            || op.starts_with("v_cmpx")
            || ins
                .args
                .iter()
                .any(|x| x.k == "special" && x.t.as_deref().unwrap_or("").starts_with("exec"))
    }

    /// `lane_local`: ins reads and writes only this invocation's own registers.
    pub fn lane_local(&self, ins: &Insn, at: At) -> bool {
        let op = base_op(&ins.op);
        let a = &ins.args;
        op.starts_with("v_")
            && !NOOPS.contains(&op)
            && !NOT_LANE_LOCAL.iter().any(|p| op.starts_with(p))
            && !op.contains("_co_")
            && !ins.op.ends_with("_dpp")
            && !ins
                .mods
                .iter()
                .any(|m| DPP_MODS.iter().any(|p| m.starts_with(p)))
            && !a.is_empty()
            && a[0].k == "vgpr"
            && !self.mask_writes.contains(&at)
    }

    /// `check_lane_local`: what a lane-local instruction emitted must fit an active run.
    fn check_lane_local(&self, ins: &Insn, start: usize) -> R<()> {
        let mut vgpr_ptrs: HashSet<String> = self
            .reg_ptrs
            .iter()
            .filter(|((k, _), _)| *k == RegKind::Vgpr)
            .map(|(_, p)| p.clone())
            .collect();
        for line in &self.body[start..] {
            let s = line.trim();
            let words: Vec<&str> = s.split_whitespace().collect();
            if words.len() > 4 && words[2] == "OpAccessChain" && words[4] == "%vgpr" {
                vgpr_ptrs.insert(words[0].to_string());
            }
            let tail = s.rsplit(" = ").next().unwrap_or(s);
            let bad = RUN_FORBIDDEN.iter().any(|p| tail.starts_with(p))
                || (s.starts_with("OpStore ")
                    && !vgpr_ptrs.contains(words.get(1).copied().unwrap_or("")));
            if bad {
                return unsupported(format!(
                    "EXC AssertionError {} is not lane-local inside an active run: {s}",
                    ins.op
                ));
            }
        }
        Ok(())
    }

    /// `park_masks`: the lane-mask analysis, and a spare %sgpr slot for every VGPR lane a mask is fetched from.
    pub fn park_masks(&mut self, blocks: &[Vec<Insn>], succ: &[Vec<usize>]) {
        let a = lane_masks::analyse(blocks, succ, self.wave64);
        self.ever_mask = a
            .masks
            .values()
            .flat_map(|m| {
                m.iter().filter_map(|(k, _)| match k {
                    Key::Sgpr(r) => Some(*r),
                    _ => None,
                })
            })
            .collect();
        let slots = lane_masks::parked(blocks, &a);
        self.parked = slots
            .into_iter()
            .enumerate()
            .map(|(i, s)| (s, SGPRS + i as i64))
            .collect();
        self.lane_masks = a.masks;
        self.mask_writes = a.writes;
        self.lane_either = a.either;
    }

    /// `insns(seq)`: a straight run; runs of at least MIN_ACTIVE_RUN lane-local VALU instructions go inside one
    /// `if (active)`.
    pub fn insns(&mut self, seq: &[Insn], block: usize) -> R<()> {
        let local: Vec<bool> = seq
            .iter()
            .enumerate()
            .map(|(i, ins)| self.exec_changes && self.lane_local(ins, (block, i)))
            .collect();
        let mut i = 0;
        while i < seq.len() {
            let mut j = i;
            while j < seq.len() && local[j] {
                j += 1;
            }
            if j - i < MIN_ACTIVE_RUN {
                self.insn(&seq[i], (block, i))?;
                i += 1;
                continue;
            }
            let act = self.active_b()?;
            let (doo, end) = (format!("{}_run", self.tmp()), format!("{}_end", self.tmp()));
            self.emit(format!("OpSelectionMerge {end} None"))?;
            self.emit(format!("OpBranchConditional {act} {doo} {end}"))?;
            self.emit(format!("{doo} = OpLabel"))?;
            self.active_run = true;
            for (k, ins) in seq[i..j].iter().enumerate() {
                let start = self.body.len();
                self.insn(ins, (block, i + k))?;
                self.check_lane_local(ins, start)?;
            }
            self.active_run = false;
            self.emit(format!("OpBranch {end}"))?;
            self.emit(format!("{end} = OpLabel"))?;
            i = j;
        }
        Ok(())
    }

    /// `insn(ins)`: per-instruction state, then DPP, SDWA or the plain translation.
    pub fn insn(&mut self, ins: &Insn, at: At) -> R<()> {
        self.cur_ins = Some(at);
        self.cur_insn = Some(ins.clone());
        self.cur_masks = self.lane_masks.get(&at).cloned().unwrap_or_default();
        self.write_all_lanes = self.mask_writes.contains(&at);
        self.cur_uniform_readlane = self.has_w64g && self.w64_uniform_readlane.contains(&at);
        self.cur_either = self.lane_either.get(&at).cloned().unwrap_or_default();
        if ins.op.ends_with("_dpp") {
            return unsupported(format!("not ported: {} (dpp)", ins.op));
        }
        if ins.op.ends_with("_sdwa") {
            return unsupported(format!("not ported: {} (sdwa)", ins.op));
        }
        self.translate_insn(ins)
    }
}
