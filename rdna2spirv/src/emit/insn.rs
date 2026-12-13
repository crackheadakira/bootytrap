use victory_shader::gfx10::{Fields, Operand, Valu};
use victory_shader::ir::{EXEC, Inst, Reg, VCC};
use victory_shader::structure::Bool;

use super::compute::Lower;
use crate::spirv::builder::Id;
use crate::spirv::enums::{Glsl, Op};

/// A scalar parked in a VGPR lane (ir::unspill): its code is in the band past the machine's, below the emitter's own
/// values (code 200 up)
fn parked(code: u8) -> bool {
    (victory_shader::ir::PARKED..victory_shader::ir::PARKED_END).contains(&code)
}

/// A scalar a waterfall loop holds per lane (ir::waterfalls): each lane's own value, never made uniform
pub(super) fn lane_scalar(code: u8) -> bool {
    (victory_shader::ir::LANE_SCALARS..victory_shader::ir::LANE_SCALARS_END).contains(&code)
}

/// A descriptor operand in per-lane scalars: accessed by the emulation, which reads it lane by lane (the native
/// operations take one descriptor for the wave)
pub(super) fn lane_descriptor(op: &Operand) -> bool {
    matches!(*op, Operand::Scalar { code, .. } if lane_scalar(code))
}

/// A register of the program: a machine scalar or a parked one, not one of the emitter's own values
pub(super) fn program_scalar(code: u8) -> bool {
    code < 128 || parked(code)
}

/// Scalar codes whose constants known.rs follows: the SGPRs, the trap temporaries and the parked scalars (ir::unspill
/// parks scalars under the latter two). Not VCC, M0 or EXEC.
pub(super) fn known_scalar(code: u8) -> bool {
    code < 106 || (108..=123).contains(&code) || parked(code)
}

/// The register code of dword `d` of a scalar operand at `code`: a machine code (0-127), a parked scalar or a
/// per-lane one. A range never runs from one kind into another: past 127 a machine operand is not a register.
pub(super) fn scalar_dword(code: u8, d: u8) -> Option<u8> {
    let c = code.checked_add(d)?;
    if code < victory_shader::ir::PARKED {
        (c <= 127).then_some(c)
    } else if lane_scalar(code) {
        lane_scalar(c).then_some(c)
    } else {
        (parked(code) && parked(c)).then_some(c)
    }
}

type R<T = ()> = Result<T, ()>;

const NULL: u8 = 125;

// Control flow is the structure's, scheduling and cache hints have no meaning here
const SKIPPED: &[&str] = &[
    "s_branch",
    "s_cbranch_scc0",
    "s_cbranch_scc1",
    "s_cbranch_vccz",
    "s_cbranch_vccnz",
    "s_cbranch_execz",
    "s_cbranch_execnz",
    "s_endpgm",
    "s_nop",
    "s_atc_probe",
    "s_atc_probe_buffer",
    "s_sleep",
    "s_waitcnt",
    "s_waitcnt_vscnt",
    "s_waitcnt_vmcnt",
    "s_waitcnt_expcnt",
    "s_waitcnt_lgkmcnt",
    "s_waitcnt_depctr",
    "s_inst_prefetch",
    "s_clause",
    "s_setprio",
    "s_icache_inv",
    "s_code_end",
    "s_version",
    "s_ttracedata",
    "s_ttracedata_imm",
    "s_incperflevel",
    "s_decperflevel",
    "s_wakeup",
    "s_atc_probe",
    "s_atc_probe_buffer",
    "v_nop",
    "v_pipeflush",
    "v_clrexcp",
    "s_dcache_inv",
    "s_gl1_inv",
    "buffer_gl0_inv",
    "buffer_gl1_inv",
];

pub fn lower(l: &mut Lower, _b: usize, _i: usize, inst: &Inst, guard: Option<Bool>) {
    let name = inst.name();
    if SKIPPED.contains(&name) {
        return;
    }
    if !l.desc_wanted.is_empty() {
        l.cur_reads.clone_from(&inst.reads);
        l.cur_writes.clone_from(&inst.writes);
    }
    l.coherent_load = name.contains("load")
        && match &inst.fields {
            Fields::Smem { cache, .. }
            | Fields::Buffer { cache, .. }
            | Fields::Flat { cache, .. } => cache.glc,
            _ => false,
        };
    let done = match &inst.fields {
        // The call to the driver's fetch program: its vertex inputs are loaded at entry
        Fields::Sop { .. } if name == "s_swappc_b64" && l.vert.is_some() => Ok(()),
        Fields::Sop { dst, src, imm } => sop(l, inst, name, *dst, src, *imm),
        Fields::Smem { .. } => smem(l, inst, name),
        Fields::Valu(_) if l.frag.is_some() && name.starts_with("v_interp_") => {
            l.interp(inst, name, guard)
        }
        Fields::Valu(v) if v.dpp.is_some() => valu_dpp(l, inst, name, v, guard),
        Fields::Valu(v) => valu(l, inst, name, v, guard),
        Fields::Buffer { .. } => super::buffer::lower(l, inst, name, guard).unwrap_or(Err(())),
        Fields::Image { .. } => super::image::lower(l, inst, name, guard).unwrap_or(Err(())),
        Fields::Ds { .. } if l.geo.is_some() => l.gs_ds(inst, name, guard),
        Fields::Ds { .. } => super::lds::lower(l, inst, name, guard),
        Fields::Flat { .. } => super::global::lower(l, inst, name, guard),
        Fields::Vintrp { .. } if l.frag.is_some() => l.interp(inst, name, guard),
        Fields::Exp { .. } if l.frag.is_some() => l.export(inst, guard),
        Fields::Exp { .. } if l.vert.is_some() => l.vs_export(inst, guard),
        Fields::Exp { .. } if l.mesh.is_some() => l.ms_export(inst, guard),
        Fields::Sopp { imm } if name == "s_sendmsg" && l.mesh.is_some() => l.ms_sendmsg(*imm),
        Fields::Sopp { imm } if name == "s_sendmsg" && l.geo.is_some() => l.gs_sendmsg(*imm),
        // The end of a POPS section: the interlock ends at the shader's end, a longer section in the same order
        Fields::Sopp { imm }
            if name == "s_sendmsg"
                && l.frag.is_some()
                && imm & 15 == super::pixel::MSG_ORDERED_PS_DONE =>
        {
            Ok(())
        }
        // MODE.FP_ROUND: f32 at nearest even only, f16/f64 [3:2] nearest even or toward zero (as s_setreg)
        Fields::Sopp { imm } if name == "s_round_mode" => match (imm & 3, (imm >> 2) & 3) {
            (0, half @ (0 | 3)) => {
                let k = l.u(u32::from(half));
                l.set(super::compute::MODE_ROUND, k);
                Ok(())
            }
            _ => Err(()),
        },
        Fields::Sopp { .. } if name == "s_barrier" => {
            super::lds::barrier(l);
            Ok(())
        }
        _ => Err(()),
    };
    // the rest of an emulated instruction's pass after its exchange never runs (emulate.rs)
    if done.is_err() && !l.emu_sent() {
        let suffix = match &inst.fields {
            Fields::Valu(v) if v.dpp.is_some() => "+dpp",
            Fields::Valu(v) if v.sdwa.is_some() => "+sdwa",
            _ => "",
        };
        l.unsupported.insert(format!("{name}{suffix}"));
    }
}

pub(super) fn inline(c: u8) -> Option<u32> {
    let float = |f: f32| Some(f.to_bits());
    match c {
        128..=192 => Some(u32::from(c) - 128),
        193..=208 => Some((192 - i32::from(c)) as u32),
        240 => float(0.5),
        241 => float(-0.5),
        242 => float(1.0),
        243 => float(-1.0),
        244 => float(2.0),
        245 => float(-2.0),
        246 => float(4.0),
        247 => float(-4.0),
        248 => Some(0x3E22_F983),
        _ => None,
    }
}

impl Lower<'_> {
    fn mask_words(&mut self, code: u8) -> (Id, Option<Id>) {
        let lo = self.get(Reg::S(code));
        let hi = self.wave64.then(|| self.get(Reg::S(code + 1)));
        (lo, hi)
    }

    fn mask_is_zero(&mut self, code: u8) -> Id {
        let (lo, hi) = self.mask_words(code);
        let w = match hi {
            Some(hi) => self.uop(Op::BitwiseOr, &[lo, hi]),
            None => lo,
        };
        let z = self.u(0);
        self.bop(Op::IEqual, &[w, z])
    }

    /// Dword `d` of an operand; inline constants sign-extend into the high dword, literals zero-extend
    pub(super) fn word(&mut self, o: &Operand, d: u8) -> R<Id> {
        Ok(match *o {
            Operand::Scalar { code: NULL, .. } => self.u(0),
            Operand::Scalar { code, .. } if let Some(c) = scalar_dword(code, d) => {
                self.get(Reg::S(c))
            }
            Operand::Scalar { .. } => return Err(()),
            Operand::Vector { reg, .. } => self.get(Reg::V(reg.checked_add(d).ok_or(())?)),
            Operand::Const(251) if d == 0 => {
                let z = self.mask_is_zero(VCC);
                self.b2u(z)
            }
            Operand::Const(252) if d == 0 => {
                let z = self.mask_is_zero(EXEC);
                self.b2u(z)
            }
            Operand::Const(253) if d == 0 => {
                let s = self.get(Reg::Scc);
                self.b2u(s)
            }
            Operand::Const(251..=253) => self.u(0),
            // The interlock orders the pixels: the wave waits for nobody, and the runtime's collision word is 0
            Operand::Const(super::pixel::POPS_EXITING_WAVE_ID) if self.frag.is_some() => self.u(0),
            Operand::Const(c) => {
                let x = inline(c).ok_or(())?;
                match d {
                    0 => self.u(x),
                    _ if (128..=208).contains(&c) && (x as i32) < 0 => self.u(u32::MAX),
                    _ => self.u(0),
                }
            }
            Operand::Literal(k) if d == 0 => self.u(k),
            Operand::Literal(_) => self.u(0),
            Operand::Attr { .. } => return Err(()),
        })
    }

    fn write_s(&mut self, code: u8, x: Id) -> R {
        if let Some(words) = &mut self.smem_capture {
            words.push((code, x));
            return Ok(());
        }
        match code {
            NULL => Ok(()),
            _ if scalar_dword(code, 0).is_some() => {
                self.set(Reg::S(code), x);
                Ok(())
            }
            _ => Err(()),
        }
    }

    fn write_dst(&mut self, dst: Option<Operand>, d: u8, x: Id) -> R {
        match dst {
            // a null destination's later dwords are not s126 (EXEC) and on: nothing is written
            Some(Operand::Scalar { code: NULL, .. }) => Ok(()),
            Some(Operand::Scalar { code, .. }) => self.write_s(scalar_dword(code, d).ok_or(())?, x),
            _ => Err(()),
        }
    }

    fn set_scc(&mut self, b: Id) {
        self.set(Reg::Scc, b);
    }

    fn scc(&mut self) -> Id {
        self.get(Reg::Scc)
    }
}

// ---- SALU ----

fn sop(
    l: &mut Lower,
    inst: &Inst,
    name: &str,
    dst: Option<Operand>,
    src: &[Operand],
    imm: Option<u16>,
) -> R {
    let s = |l: &mut Lower, k: usize, d: u8| -> R<Id> { l.word(src.get(k).ok_or(())?, d) };
    let simm = imm.map(|k| k as i16 as i32 as u32);
    let ones = l.u(u32::MAX);
    let zero = l.u(0);
    let (base, wide) = match name
        .strip_suffix("_b64")
        .or_else(|| name.strip_suffix("_u64"))
        .or_else(|| name.strip_suffix("_i64"))
    {
        Some(b) => (b, true),
        None => (name, false),
    };
    let dwords = 1 + u8::from(wide);
    // Logic on one or two dwords; SCC = result != 0
    let logic = |l: &mut Lower, f: &dyn Fn(&mut Lower, Id, Id) -> Id| -> R {
        let mut any = None;
        for d in 0..dwords {
            let (a, b) = (s(l, 0, d)?, s(l, 1, d)?);
            let r = f(l, a, b);
            l.write_dst(dst, d, r)?;
            any = Some(match any {
                None => r,
                Some(p) => l.uop(Op::BitwiseOr, &[p, r]),
            });
        }
        let nz = l.ne0(any.unwrap());
        l.set_scc(nz);
        Ok(())
    };
    let not = |l: &mut Lower, x: Id| l.uop(Op::Not, &[x]);
    match base {
        "s_mov" | "s_movk_i32" | "s_mov_b32" => {
            if let Some(k) = simm.filter(|_| name == "s_movk_i32") {
                let k = l.u(k);
                return l.write_dst(dst, 0, k);
            }
            for d in 0..dwords {
                let x = s(l, 0, d)?;
                l.write_dst(dst, d, x)?;
            }
            Ok(())
        }
        "s_cmov" | "s_cmovk_i32" | "s_cmov_b32" => {
            let c = l.scc();
            for d in 0..dwords {
                let new = match simm.filter(|_| name == "s_cmovk_i32") {
                    Some(k) => l.u(k),
                    None => s(l, 0, d)?,
                };
                let Some(Operand::Scalar { code, .. }) = dst else {
                    return Err(());
                };
                let old = l.get(Reg::S(code + d));
                let x = l.select_u(c, new, old);
                l.write_dst(dst, d, x)?;
            }
            Ok(())
        }
        "s_cselect" | "s_cselect_b32" => {
            let c = l.scc();
            for d in 0..dwords {
                let (a, b) = (s(l, 0, d)?, s(l, 1, d)?);
                let x = l.select_u(c, a, b);
                l.write_dst(dst, d, x)?;
            }
            Ok(())
        }
        "s_and" | "s_and_b32" => logic(l, &|l, a, b| l.uop(Op::BitwiseAnd, &[a, b])),
        "s_or" | "s_or_b32" => logic(l, &|l, a, b| l.uop(Op::BitwiseOr, &[a, b])),
        "s_xor" | "s_xor_b32" => logic(l, &|l, a, b| l.uop(Op::BitwiseXor, &[a, b])),
        "s_andn2" | "s_andn2_b32" => logic(l, &|l, a, b| {
            let nb = l.uop(Op::Not, &[b]);
            l.uop(Op::BitwiseAnd, &[a, nb])
        }),
        "s_orn2" | "s_orn2_b32" => logic(l, &|l, a, b| {
            let nb = l.uop(Op::Not, &[b]);
            l.uop(Op::BitwiseOr, &[a, nb])
        }),
        "s_nand" | "s_nand_b32" => logic(l, &|l, a, b| {
            let r = l.uop(Op::BitwiseAnd, &[a, b]);
            l.uop(Op::Not, &[r])
        }),
        "s_nor" | "s_nor_b32" => logic(l, &|l, a, b| {
            let r = l.uop(Op::BitwiseOr, &[a, b]);
            l.uop(Op::Not, &[r])
        }),
        "s_xnor" | "s_xnor_b32" => logic(l, &|l, a, b| {
            let r = l.uop(Op::BitwiseXor, &[a, b]);
            l.uop(Op::Not, &[r])
        }),
        "s_not" | "s_not_b32" => {
            let mut any = None;
            for d in 0..dwords {
                let a = s(l, 0, d)?;
                let r = not(l, a);
                l.write_dst(dst, d, r)?;
                any = Some(match any {
                    None => r,
                    Some(p) => l.uop(Op::BitwiseOr, &[p, r]),
                });
            }
            let nz = l.ne0(any.unwrap());
            l.set_scc(nz);
            Ok(())
        }
        _ if name.contains("_saveexec_") || name.contains("_wrexec_") => {
            let b = name.trim_end_matches("_b32").trim_end_matches("_b64");
            saveexec(l, name, b, dst, src)
        }
        // A far jump VIctory's IR resolved into the block's exit (gfx10 far_jump); an indirect one is refused with
        // the exit
        "s_setpc" => Ok(()),
        "s_getpc" => {
            // The address of the next instruction: code base + its offset in the blob
            let next = l.code_start + (inst.machine.offset + 4 * inst.machine.words.len()) as u32;
            let (lo, hi) = l.code_base();
            let k = l.u(next);
            let st = l.m.struct_type_cached2(l.t.uint);
            let s = l.op(Op::IAddCarry, st, &[lo, k]);
            let rlo = l.m.value(Op::CompositeExtract, l.t.uint, &[s, 0]);
            let c = l.m.value(Op::CompositeExtract, l.t.uint, &[s, 1]);
            let rhi = l.uop(Op::IAdd, &[hi, c]);
            l.write_dst(dst, 0, rlo)?;
            l.write_dst(dst, 1, rhi)
        }
        // Every quad with a bit set gets all four; SCC = D != 0
        "s_wqm" | "s_wqm_b32" => {
            let mut any = None;
            for d in 0..dwords {
                let x = s(l, 0, d)?;
                let one = l.u(1);
                let t = l.uop(Op::ShiftRightLogical, &[x, one]);
                let t = l.uop(Op::BitwiseOr, &[x, t]);
                let two = l.u(2);
                let t2 = l.uop(Op::ShiftRightLogical, &[t, two]);
                let t = l.uop(Op::BitwiseOr, &[t, t2]);
                let k = l.u(0x1111_1111);
                let t = l.uop(Op::BitwiseAnd, &[t, k]);
                let kf = l.u(0xF);
                let r = l.uop(Op::IMul, &[t, kf]);
                l.write_dst(dst, d, r)?;
                any = Some(match any {
                    None => r,
                    Some(p) => l.uop(Op::BitwiseOr, &[p, r]),
                });
            }
            let nz = l.ne0(any.ok_or(())?);
            l.set_scc(nz);
            Ok(())
        }
        // Leading zeros of the 64-bit value, -1 for 0
        "s_flbit_i32" if !wide => {
            // the bits from 31 before the first that differs from the sign; -1 for 0 and -1
            let x = s(l, 0, 0)?;
            let m = l.ext(l.t.uint, Glsl::FindSMsb, &[x]);
            let k31 = l.u(31);
            let r = l.uop(Op::ISub, &[k31, m]);
            let m1 = l.u(u32::MAX);
            let none = l.bop(Op::IEqual, &[m, m1]);
            let r = l.select_u(none, m1, r);
            l.write_dst(dst, 0, r)
        }
        "s_flbit_i32" => {
            // b64: the zeros from bit 63 before the first 1; i64: the same of ~S0 when S0 < 0 (the bits before the
            // first that differs from the sign); -1 when there is none
            let (mut lo, mut hi) = (s(l, 0, 0)?, s(l, 0, 1)?);
            if name == "s_flbit_i32_i64" {
                let si = l.m.int(32, true);
                let hs = l.op(Op::Bitcast, si, &[hi]);
                let z = l.u(0);
                let zs = l.op(Op::Bitcast, si, &[z]);
                let neg = l.bop(Op::SLessThan, &[hs, zs]);
                let (nlo, nhi) = (l.uop(Op::Not, &[lo]), l.uop(Op::Not, &[hi]));
                lo = l.select_u(neg, nlo, lo);
                hi = l.select_u(neg, nhi, hi);
            }
            let mh = l.ext(l.t.uint, Glsl::FindUMsb, &[hi]);
            let ml = l.ext(l.t.uint, Glsl::FindUMsb, &[lo]);
            let k31 = l.u(31);
            let k63 = l.u(63);
            let rh = l.uop(Op::ISub, &[k31, mh]);
            let rl = l.uop(Op::ISub, &[k63, ml]);
            let has_hi = l.ne0(hi);
            let r = l.select_u(has_hi, rh, rl);
            let all = l.uop(Op::BitwiseOr, &[lo, hi]);
            let z = l.u(0);
            let none = l.bop(Op::IEqual, &[all, z]);
            let m1 = l.u(u32::MAX);
            let r = l.select_u(none, m1, r);
            l.write_dst(dst, 0, r)
        }
        "s_bitreplicate_b64_b32" => {
            // Each bit of S0 twice, bit i to bits 2i and 2i + 1
            let a = s(l, 0, 0)?;
            let wide = l.t.ulong;
            let mut x = l.op(Op::UConvert, wide, &[a]);
            for (sh, m) in [
                (16u64, 0x0000_FFFF_0000_FFFFu64),
                (8, 0x00FF_00FF_00FF_00FF),
                (4, 0x0F0F_0F0F_0F0F_0F0F),
                (2, 0x3333_3333_3333_3333),
                (1, 0x5555_5555_5555_5555),
            ] {
                let ks = l.ul(sh);
                let up = l.op(Op::ShiftLeftLogical, wide, &[x, ks]);
                let or = l.op(Op::BitwiseOr, wide, &[x, up]);
                let km = l.ul(m);
                x = l.op(Op::BitwiseAnd, wide, &[or, km]);
            }
            let k1 = l.ul(1);
            let up = l.op(Op::ShiftLeftLogical, wide, &[x, k1]);
            let r = l.op(Op::BitwiseOr, wide, &[x, up]);
            let (lo, hi) = split64(l, r);
            l.write_dst(dst, 0, lo)?;
            l.write_dst(dst, 1, hi)
        }
        "s_setreg_b32" => {
            // The POPS packer and other non-MODE registers mean nothing here (tools/rdna2spirv.py mode_write)
            let hw = imm.ok_or(())?;
            if hw & 63 == 1 {
                return Err(());
            }
            Ok(())
        }
        "s_setreg_imm32_b32" => {
            // tools/rdna2spirv.py mode_write: only MODE.FP_ROUND[3:2] as a whole, nearest even or toward zero; other
            // hardware registers are no MODE and ignored
            let hw = imm.ok_or(())?;
            let (id, off, size) = (hw & 63, (hw >> 6) & 31, ((hw >> 11) & 31) + 1);
            if id != 1 {
                return Ok(());
            }
            if (off, size) != (2, 2) {
                return Err(());
            }
            let Some(Operand::Literal(v)) = src.first() else {
                return Err(());
            };
            let mode = v & 3;
            if mode == 1 || mode == 2 {
                return Err(());
            }
            let k = l.u(mode);
            l.set(super::compute::MODE_ROUND, k);
            Ok(())
        }
        _ => sop32(l, inst, name, dst, src, simm, ones, zero),
    }
}

// s_<op>_saveexec_b32/b64: D = EXEC, EXEC = op(S0, EXEC), SCC = EXEC != 0; s_<op>_wrexec: EXEC = op(...), D = EXEC
fn saveexec(l: &mut Lower, name: &str, base: &str, dst: Option<Operand>, src: &[Operand]) -> R {
    let wide = name.ends_with("_b64");
    let words = 1 + u8::from(wide);
    let op = base
        .trim_end_matches("_saveexec")
        .trim_end_matches("_wrexec");
    let mut new = Vec::new();
    let mut old = Vec::new();
    for d in 0..words {
        let e = l.get(Reg::S(EXEC + d));
        let a = l.word(src.first().ok_or(())?, d)?;
        let (ne, na) = (l.uop(Op::Not, &[e]), l.uop(Op::Not, &[a]));
        let r = match op {
            "s_and" => l.uop(Op::BitwiseAnd, &[a, e]),
            "s_or" => l.uop(Op::BitwiseOr, &[a, e]),
            "s_xor" => l.uop(Op::BitwiseXor, &[a, e]),
            "s_andn1" => l.uop(Op::BitwiseAnd, &[na, e]),
            "s_andn2" => l.uop(Op::BitwiseAnd, &[a, ne]),
            "s_orn1" => l.uop(Op::BitwiseOr, &[na, e]),
            "s_orn2" => l.uop(Op::BitwiseOr, &[a, ne]),
            "s_nand" => {
                let r = l.uop(Op::BitwiseAnd, &[a, e]);
                l.uop(Op::Not, &[r])
            }
            "s_nor" => {
                let r = l.uop(Op::BitwiseOr, &[a, e]);
                l.uop(Op::Not, &[r])
            }
            "s_xnor" => {
                let r = l.uop(Op::BitwiseXor, &[a, e]);
                l.uop(Op::Not, &[r])
            }
            _ => return Err(()),
        };
        new.push(r);
        old.push(e);
    }
    let wrexec = base.ends_with("_wrexec");
    for d in 0..words {
        l.set(Reg::S(EXEC + d), new[d as usize]);
    }
    let any = if wide {
        l.uop(Op::BitwiseOr, &[new[0], new[1]])
    } else {
        new[0]
    };
    let nz = l.ne0(any);
    l.set_scc(nz);
    for d in 0..words {
        let x = if wrexec {
            new[d as usize]
        } else {
            old[d as usize]
        };
        l.write_dst(dst, d, x)?;
    }
    Ok(())
}

fn bool_sel(l: &mut Lower, c: Id) -> Id {
    l.b2u(c)
}

// Bit field extract of `width` bits at `off` (both already reduced), widths of 32 and more keep everything
fn bfe(l: &mut Lower, x: Id, off: Id, width: Id, signed: bool) -> Id {
    let sh_op: Op = if signed {
        Op::ShiftRightArithmetic
    } else {
        Op::ShiftRightLogical
    };
    let t = l.uop(sh_op, &[x, off]);
    let k32 = l.u(32);
    let full = l.bop(Op::UGreaterThanEqual, &[width, k32]);
    let zero_w = {
        let z = l.u(0);
        l.bop(Op::IEqual, &[width, z])
    };
    let r = if signed {
        let k31 = l.u(31);
        let w31 = l.uop(Op::BitwiseAnd, &[width, k31]);
        let back = l.uop(Op::ISub, &[k32, w31]);
        let back = l.uop(Op::BitwiseAnd, &[back, k31]);
        let up = l.uop(Op::ShiftLeftLogical, &[t, back]);
        l.uop(Op::ShiftRightArithmetic, &[up, back])
    } else {
        let one = l.u(1);
        let k31 = l.u(31);
        let w31 = l.uop(Op::BitwiseAnd, &[width, k31]);
        let bit = l.uop(Op::ShiftLeftLogical, &[one, w31]);
        let mask = l.uop(Op::ISub, &[bit, one]);
        l.uop(Op::BitwiseAnd, &[t, mask])
    };
    let r = l.select_u(full, t, r);
    let z = l.u(0);
    l.select_u(zero_w, z, r)
}

#[allow(clippy::too_many_arguments)]
fn sop32(
    l: &mut Lower,
    _inst: &Inst,
    name: &str,
    dst: Option<Operand>,
    src: &[Operand],
    simm: Option<u32>,
    ones: Id,
    zero: Id,
) -> R {
    let s = |l: &mut Lower, k: usize| -> R<Id> { l.word(src.get(k).ok_or(())?, 0) };
    let s64 = |l: &mut Lower, k: usize| -> R<Id> {
        let o = src.get(k).ok_or(())?;
        let (lo, hi) = (l.word(o, 0)?, l.word(o, 1)?);
        Ok(join64(l, lo, hi))
    };
    let out = |l: &mut Lower, x: Id| l.write_dst(dst, 0, x);
    let out64 = |l: &mut Lower, x: Id| -> R {
        let (lo, hi) = split64(l, x);
        l.write_dst(dst, 0, lo)?;
        l.write_dst(dst, 1, hi)
    };
    let _ = (ones, zero);
    // SOPK reads its destination as the first source
    let dst_word = |l: &mut Lower| -> R<Id> {
        match dst {
            Some(Operand::Scalar { code, .. }) if scalar_dword(code, 0).is_some() => {
                Ok(l.get(Reg::S(code)))
            }
            _ => Err(()),
        }
    };
    let cmp = |l: &mut Lower, opcode: Op, a: Id, b: Id| {
        let c = l.bop(opcode, &[a, b]);
        l.set_scc(c);
    };
    match name {
        "s_add_u32" | "s_sub_u32" | "s_addc_u32" | "s_subb_u32" => {
            let (a, b) = (s(l, 0)?, s(l, 1)?);
            let wide = l.t.ulong;
            let (a64, b64) = (
                l.op(Op::UConvert, wide, &[a]),
                l.op(Op::UConvert, wide, &[b]),
            );
            let add = name.starts_with("s_add");
            let mut r = l.op(if add { Op::IAdd } else { Op::ISub }, wide, &[a64, b64]);
            // the carry/borrow-in forms only (s_sub_u32 also ends in "b_u32")
            if matches!(name, "s_addc_u32" | "s_subb_u32") {
                let c = l.scc();
                let c = bool_sel(l, c);
                let c64 = l.op(Op::UConvert, wide, &[c]);
                r = l.op(if add { Op::IAdd } else { Op::ISub }, wide, &[r, c64]);
            }
            let lo = l.uop(Op::UConvert, &[r]);
            let k32 = l.ul(32);
            let hi = l.op(Op::ShiftRightLogical, wide, &[r, k32]);
            let hi = l.uop(Op::UConvert, &[hi]);
            let c = l.ne0(hi);
            out(l, lo)?;
            l.set_scc(c);
            Ok(())
        }
        "s_add_i32" | "s_sub_i32" | "s_addk_i32" => {
            let (a, b) = match name {
                "s_addk_i32" => (dst_word(l)?, l.u(simm.ok_or(())?)),
                _ => (s(l, 0)?, s(l, 1)?),
            };
            let add = name != "s_sub_i32";
            let r = l.uop(if add { Op::IAdd } else { Op::ISub }, &[a, b]);
            // Overflow: the operands' signs agree (add) or differ (sub) and the result's sign differs from a's
            let ab = l.uop(Op::BitwiseXor, &[a, b]);
            let ar = l.uop(Op::BitwiseXor, &[a, r]);
            let nab = l.uop(Op::Not, &[ab]);
            let x = l.uop(Op::BitwiseAnd, &[if add { nab } else { ab }, ar]);
            let k31 = l.u(31);
            let sign = l.uop(Op::ShiftRightLogical, &[x, k31]);
            let c = l.ne0(sign);
            out(l, r)?;
            l.set_scc(c);
            Ok(())
        }
        "s_mul_i32" | "s_mulk_i32" => {
            let (a, b) = match name {
                "s_mulk_i32" => (dst_word(l)?, l.u(simm.ok_or(())?)),
                _ => (s(l, 0)?, s(l, 1)?),
            };
            let r = l.uop(Op::IMul, &[a, b]);
            out(l, r)
        }
        "s_mul_hi_u32" | "s_mul_hi_i32" => {
            let (a, b) = (s(l, 0)?, s(l, 1)?);
            let r = mul_hi(l, a, b, name.ends_with("i32"));
            out(l, r)
        }
        "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" => {
            let (a, b) = (s(l, 0)?, s(l, 1)?);
            let k31 = l.u(31);
            let b = l.uop(Op::BitwiseAnd, &[b, k31]);
            let opc = match name {
                "s_lshl_b32" => Op::ShiftLeftLogical,
                "s_lshr_b32" => Op::ShiftRightLogical,
                _ => Op::ShiftRightArithmetic,
            };
            let r = l.uop(opc, &[a, b]);
            let c = l.ne0(r);
            out(l, r)?;
            l.set_scc(c);
            Ok(())
        }
        "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
            let a = s64(l, 0)?;
            let b = s(l, 1)?;
            let k63 = l.u(63);
            let b = l.uop(Op::BitwiseAnd, &[b, k63]);
            let opc = match name {
                "s_lshl_b64" => Op::ShiftLeftLogical,
                "s_lshr_b64" => Op::ShiftRightLogical,
                _ => Op::ShiftRightArithmetic,
            };
            let r = l.op(opc, l.t.ulong, &[a, b]);
            let z = l.ul(0);
            let c = l.bop(Op::INotEqual, &[r, z]);
            out64(l, r)?;
            l.set_scc(c);
            Ok(())
        }
        "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
            let n = u64::from(name.as_bytes()[6] - b'0');
            let (a, b) = (s(l, 0)?, s(l, 1)?);
            let wide = l.t.ulong;
            let a64 = l.op(Op::UConvert, wide, &[a]);
            let b64 = l.op(Op::UConvert, wide, &[b]);
            let kn = l.ul(n);
            let sh = l.op(Op::ShiftLeftLogical, wide, &[a64, kn]);
            let r = l.op(Op::IAdd, wide, &[sh, b64]);
            let lo = l.uop(Op::UConvert, &[r]);
            let k32 = l.ul(32);
            let hi = l.op(Op::ShiftRightLogical, wide, &[r, k32]);
            let hi = l.uop(Op::UConvert, &[hi]);
            let c = l.ne0(hi);
            out(l, lo)?;
            l.set_scc(c);
            Ok(())
        }
        "s_bfe_u32" | "s_bfe_i32" => {
            let (a, b) = (s(l, 0)?, s(l, 1)?);
            let k31 = l.u(31);
            let off = l.uop(Op::BitwiseAnd, &[b, k31]);
            let (k16, k7) = (l.u(16), l.u(7));
            let width = l.uop(Op::BitFieldUExtract, &[b, k16, k7]);
            let r = bfe(l, a, off, width, name.ends_with("i32"));
            let c = l.ne0(r);
            out(l, r)?;
            l.set_scc(c);
            Ok(())
        }
        "s_bfe_u64" | "s_bfe_i64" => {
            let a = s64(l, 0)?;
            let b = s(l, 1)?;
            let k63 = l.u(63);
            let off = l.uop(Op::BitwiseAnd, &[b, k63]);
            let (k16, k7) = (l.u(16), l.u(7));
            let width = l.uop(Op::BitFieldUExtract, &[b, k16, k7]);
            let wide = l.t.ulong;
            let signed = name.ends_with("i64");
            let t = l.op(
                if signed {
                    Op::ShiftRightArithmetic
                } else {
                    Op::ShiftRightLogical
                },
                wide,
                &[a, off],
            );
            let k64 = l.u(64);
            let full = l.bop(Op::UGreaterThanEqual, &[width, k64]);
            let w63 = l.uop(Op::BitwiseAnd, &[width, k63]);
            let back = l.uop(Op::ISub, &[k64, w63]);
            let back = l.uop(Op::BitwiseAnd, &[back, k63]);
            let r = if signed {
                let up = l.op(Op::ShiftLeftLogical, wide, &[t, back]);
                l.op(Op::ShiftRightArithmetic, wide, &[up, back])
            } else {
                let one = l.ul(1);
                let bit = l.op(Op::ShiftLeftLogical, wide, &[one, w63]);
                let mask = l.op(Op::ISub, wide, &[bit, one]);
                l.op(Op::BitwiseAnd, wide, &[t, mask])
            };
            let r = l.op(Op::Select, wide, &[full, t, r]);
            let z = l.u(0);
            let zw = l.bop(Op::IEqual, &[width, z]);
            let z64 = l.ul(0);
            let r = l.op(Op::Select, wide, &[zw, z64, r]);
            let c = l.bop(Op::INotEqual, &[r, z64]);
            out64(l, r)?;
            l.set_scc(c);
            Ok(())
        }
        "s_bfm_b32" => {
            let (a, b) = (s(l, 0)?, s(l, 1)?);
            let r = bfm(l, a, b);
            out(l, r)
        }
        "s_bfm_b64" => {
            let (a, b) = (s(l, 0)?, s(l, 1)?);
            let k63 = l.u(63);
            let (a, b) = (
                l.uop(Op::BitwiseAnd, &[a, k63]),
                l.uop(Op::BitwiseAnd, &[b, k63]),
            );
            let wide = l.t.ulong;
            let one = l.ul(1);
            let bit = l.op(Op::ShiftLeftLogical, wide, &[one, a]);
            let mask = l.op(Op::ISub, wide, &[bit, one]);
            let r = l.op(Op::ShiftLeftLogical, wide, &[mask, b]);
            out64(l, r)
        }
        "s_min_u32" | "s_min_i32" | "s_max_u32" | "s_max_i32" => {
            let (a, b) = (s(l, 0)?, s(l, 1)?);
            let opc = match name {
                "s_min_u32" => Op::ULessThan,
                "s_min_i32" => Op::SLessThan,
                "s_max_u32" => Op::UGreaterThan,
                _ => Op::SGreaterThan,
            };
            let c = l.bop(opc, &[a, b]);
            let r = l.select_u(c, a, b);
            out(l, r)?;
            l.set_scc(c);
            Ok(())
        }
        "s_absdiff_i32" => {
            let (a, b) = (s(l, 0)?, s(l, 1)?);
            let d = l.uop(Op::ISub, &[a, b]);
            let r = l.ext(l.t.uint, Glsl::SAbs, &[d]);
            let c = l.ne0(r);
            out(l, r)?;
            l.set_scc(c);
            Ok(())
        }
        "s_abs_i32" => {
            let a = s(l, 0)?;
            let r = l.ext(l.t.uint, Glsl::SAbs, &[a]);
            let c = l.ne0(r);
            out(l, r)?;
            l.set_scc(c);
            Ok(())
        }
        "s_sext_i32_i8" | "s_sext_i32_i16" => {
            let a = s(l, 0)?;
            let (z, w) = (l.u(0), l.u(if name.ends_with("i8") { 8 } else { 16 }));
            let r = l.uop(Op::BitFieldSExtract, &[a, z, w]);
            out(l, r)
        }
        "s_brev_b64" => {
            let (lo, hi) = (s(l, 0)?, l.word(src.first().ok_or(())?, 1)?);
            let (rlo, rhi) = (l.uop(Op::BitReverse, &[hi]), l.uop(Op::BitReverse, &[lo]));
            out(l, rlo)?;
            l.write_dst(dst, 1, rhi)
        }
        "s_brev_b32" => {
            let a = s(l, 0)?;
            let r = l.uop(Op::BitReverse, &[a]);
            out(l, r)
        }
        "s_bcnt1_i32_b32" | "s_bcnt1_i32_b64" | "s_bcnt0_i32_b32" | "s_bcnt0_i32_b64" => {
            let words = if name.ends_with("b64") { 2 } else { 1 };
            let mut r = l.u(0);
            for d in 0..words {
                let mut a = l.word(src.first().ok_or(())?, d)?;
                if name.starts_with("s_bcnt0") {
                    a = l.uop(Op::Not, &[a]);
                }
                let n = l.uop(Op::BitCount, &[a]);
                r = l.uop(Op::IAdd, &[r, n]);
            }
            let c = l.ne0(r);
            out(l, r)?;
            l.set_scc(c);
            Ok(())
        }
        // The lowest set (ff1) or clear (ff0) bit, -1 if none
        "s_ff1_i32_b32" | "s_ff1_i32_b64" | "s_ff0_i32_b32" | "s_ff0_i32_b64" => {
            let zero = name.starts_with("s_ff0");
            let not = |l: &mut Lower, x: Id| if zero { l.uop(Op::Not, &[x]) } else { x };
            let lo = s(l, 0)?;
            let lo = not(l, lo);
            let flo = l.ext(l.t.uint, Glsl::FindILsb, &[lo]);
            let r = if name.ends_with("b64") {
                let hi = l.word(src.first().ok_or(())?, 1)?;
                let hi = not(l, hi);
                let fhi = l.ext(l.t.uint, Glsl::FindILsb, &[hi]);
                let k32 = l.u(32);
                let fhi32 = l.uop(Op::IAdd, &[fhi, k32]);
                let m1 = l.u(u32::MAX);
                let found_hi = l.bop(Op::INotEqual, &[fhi, m1]);
                let hi_r = l.select_u(found_hi, fhi32, fhi);
                let found_lo = l.ne0(lo);
                l.select_u(found_lo, flo, hi_r)
            } else {
                flo
            };
            out(l, r)
        }
        "s_flbit_i32_b32" => {
            let a = s(l, 0)?;
            let msb = l.ext(l.t.uint, Glsl::FindUMsb, &[a]);
            let k31 = l.u(31);
            let r = l.uop(Op::ISub, &[k31, msb]);
            let none = {
                let z = l.u(0);
                l.bop(Op::IEqual, &[a, z])
            };
            let m1 = l.u(u32::MAX);
            let r = l.select_u(none, m1, r);
            out(l, r)
        }
        "s_pack_ll_b32_b16" | "s_pack_lh_b32_b16" | "s_pack_hl_b32_b16" | "s_pack_hh_b32_b16" => {
            let (a, b) = (s(l, 0)?, s(l, 1)?);
            let sel = name.as_bytes()[7];
            let half = |l: &mut Lower, x: Id, high: bool| {
                let k = l.u(if high { 16 } else { 0 });
                let w = l.u(16);
                l.uop(Op::BitFieldUExtract, &[x, k, w])
            };
            let lo = half(l, a, name.as_bytes()[7] == b'h');
            let _ = sel;
            let hi = half(l, b, name.as_bytes()[8] == b'h');
            let k16 = l.u(16);
            let hi = l.uop(Op::ShiftLeftLogical, &[hi, k16]);
            let r = l.uop(Op::BitwiseOr, &[lo, hi]);
            out(l, r)
        }
        // D = SGPR[S0 + M0] (the b64 form the pair there); s0..s107 as written, the index wrapping to 128 slots,
        // the rest read as 0; SCC unchanged
        "s_movrels_b32" | "s_movrels_b64" => {
            let Some(Operand::Scalar { code: base, .. }) = src.first().copied() else {
                return Err(());
            };
            let n = if name.ends_with("_b64") { 2 } else { 1 };
            let m0 = l.get(Reg::S(124));
            let regs: Vec<Id> = (0..108).map(|c| l.get(Reg::S(c))).collect();
            for k in 0..n {
                let kb = l.u(u32::from(base) + k);
                let i = l.uop(Op::IAdd, &[kb, m0]);
                let k127 = l.u(127);
                let i = l.uop(Op::BitwiseAnd, &[i, k127]);
                let mut r = l.u(0);
                for (c, &x) in regs.iter().enumerate() {
                    let kc = l.u(c as u32);
                    let hit = l.bop(Op::IEqual, &[i, kc]);
                    r = l.select_u(hit, x, r);
                }
                let Some(Operand::Scalar { code, .. }) = dst else {
                    return Err(());
                };
                if code != NULL {
                    l.write_s(code + k as u8, r)?;
                }
            }
            Ok(())
        }
        // bit S1 & 63 of the pair S0
        "s_bitcmp0_b64" | "s_bitcmp1_b64" => {
            let o = *src.first().ok_or(())?;
            let (lo, hi) = (l.word(&o, 0)?, l.word(&o, 1)?);
            let b = s(l, 1)?;
            let k63 = l.u(63);
            let b = l.uop(Op::BitwiseAnd, &[b, k63]);
            let k32 = l.u(32);
            let upper = l.bop(Op::UGreaterThanEqual, &[b, k32]);
            let word = l.select_u(upper, hi, lo);
            let k31 = l.u(31);
            let sh = l.uop(Op::BitwiseAnd, &[b, k31]);
            let t = l.uop(Op::ShiftRightLogical, &[word, sh]);
            let one = l.u(1);
            let bit = l.uop(Op::BitwiseAnd, &[t, one]);
            let c = if name == "s_bitcmp1_b64" {
                l.ne0(bit)
            } else {
                let z = l.u(0);
                l.bop(Op::IEqual, &[bit, z])
            };
            l.set_scc(c);
            Ok(())
        }
        "s_bitcmp0_b32" | "s_bitcmp1_b32" => {
            let (a, b) = (s(l, 0)?, s(l, 1)?);
            let k31 = l.u(31);
            let b = l.uop(Op::BitwiseAnd, &[b, k31]);
            let t = l.uop(Op::ShiftRightLogical, &[a, b]);
            let one = l.u(1);
            let bit = l.uop(Op::BitwiseAnd, &[t, one]);
            let c = if name == "s_bitcmp1_b32" {
                l.ne0(bit)
            } else {
                let z = l.u(0);
                l.bop(Op::IEqual, &[bit, z])
            };
            l.set_scc(c);
            Ok(())
        }
        "s_bitset0_b64" | "s_bitset1_b64" => {
            // D[S0 & 63] = 0 / 1 in the pair D; SCC unchanged
            let b = s(l, 0)?;
            let lo = dst_word(l)?;
            let hi = match dst {
                Some(Operand::Scalar { code, .. }) if code < 127 => l.get(Reg::S(code + 1)),
                _ => return Err(()),
            };
            let wide = l.t.ulong;
            let old = join64(l, lo, hi);
            let k63 = l.u(63);
            let b = l.uop(Op::BitwiseAnd, &[b, k63]);
            let one = l.ul(1);
            let bit = l.op(Op::ShiftLeftLogical, wide, &[one, b]);
            let r = if name == "s_bitset1_b64" {
                l.op(Op::BitwiseOr, wide, &[old, bit])
            } else {
                let nb = l.op(Op::Not, wide, &[bit]);
                l.op(Op::BitwiseAnd, wide, &[old, nb])
            };
            out64(l, r)
        }
        "s_quadmask_b32" | "s_quadmask_b64" => {
            // D[i] = OR of S0[4i + 3 : 4i]; SCC = D != 0
            let words = if name.ends_with("b64") { 2 } else { 1 };
            let mut r = l.u(0);
            for d in 0..words {
                let x = l.word(src.first().ok_or(())?, d)?;
                for q in 0..8u32 {
                    let (o, k4) = (l.u(4 * q), l.u(4));
                    let nib = l.uop(Op::BitFieldUExtract, &[x, o, k4]);
                    let any = l.ne0(nib);
                    let bit = l.b2u(any);
                    let sh = l.u(8 * d as u32 + q);
                    let bit = l.uop(Op::ShiftLeftLogical, &[bit, sh]);
                    r = l.uop(Op::BitwiseOr, &[r, bit]);
                }
            }
            let c = l.ne0(r);
            out(l, r)?;
            if words == 2 {
                let z = l.u(0);
                l.write_dst(dst, 1, z)?;
            }
            l.set_scc(c);
            Ok(())
        }
        "s_bitset0_b32" | "s_bitset1_b32" => {
            let b = s(l, 0)?;
            let old = dst_word(l)?;
            let k31 = l.u(31);
            let b = l.uop(Op::BitwiseAnd, &[b, k31]);
            let one = l.u(1);
            let bit = l.uop(Op::ShiftLeftLogical, &[one, b]);
            let r = if name == "s_bitset1_b32" {
                l.uop(Op::BitwiseOr, &[old, bit])
            } else {
                let nb = l.uop(Op::Not, &[bit]);
                l.uop(Op::BitwiseAnd, &[old, nb])
            };
            out(l, r)
        }
        _ if name.starts_with("s_cmp_") || name.starts_with("s_cmpk_") => {
            let k = name.starts_with("s_cmpk_");
            let rest = name
                .trim_start_matches("s_cmpk_")
                .trim_start_matches("s_cmp_");
            let (rel, ty) = rest.split_once('_').ok_or(())?;
            if ty == "u64" {
                let (a, b) = (s64(l, 0)?, s64(l, 1)?);
                let opc = match rel {
                    "eq" => Op::IEqual,
                    "lg" => Op::INotEqual,
                    _ => return Err(()),
                };
                cmp(l, opc, a, b);
                return Ok(());
            }
            let a = s(l, 0)?;
            let b = match (k, ty) {
                (true, "u32") => l.u(u32::from(simm.ok_or(())? as u16)),
                (true, _) => l.u(simm.ok_or(())?),
                _ => s(l, 1)?,
            };
            let signed = ty == "i32";
            let opc = match (rel, signed) {
                ("eq", _) => Op::IEqual,
                ("lg", _) => Op::INotEqual,
                ("gt", false) => Op::UGreaterThan,
                ("gt", true) => Op::SGreaterThan,
                ("ge", false) => Op::UGreaterThanEqual,
                ("ge", true) => Op::SGreaterThanEqual,
                ("lt", false) => Op::ULessThan,
                ("lt", true) => Op::SLessThan,
                ("le", false) => Op::ULessThanEqual,
                ("le", true) => Op::SLessThanEqual,
                _ => return Err(()),
            };
            cmp(l, opc, a, b);
            Ok(())
        }
        _ => Err(()),
    }
}

fn bfm(l: &mut Lower, a: Id, b: Id) -> Id {
    let k31 = l.u(31);
    let (a, b) = (
        l.uop(Op::BitwiseAnd, &[a, k31]),
        l.uop(Op::BitwiseAnd, &[b, k31]),
    );
    let one = l.u(1);
    let bit = l.uop(Op::ShiftLeftLogical, &[one, a]);
    let mask = l.uop(Op::ISub, &[bit, one]);
    l.uop(Op::ShiftLeftLogical, &[mask, b])
}

// A dword pair as a u64 and back through a uvec2 bitcast: NIR's pack/unpack_64_2x32, which ACO makes a register pair
// (shifting and or-ing the halves cost s_lshl_b64 + s_or_b64 per address)
pub(super) fn join64(l: &mut Lower, lo: Id, hi: Id) -> Id {
    let v2 = l.m.vector(l.t.uint, 2);
    let v = l.m.value(Op::CompositeConstruct, v2, &[lo, hi]);
    l.op(Op::Bitcast, l.t.ulong, &[v])
}

pub(super) fn split64(l: &mut Lower, x: Id) -> (Id, Id) {
    let v2 = l.m.vector(l.t.uint, 2);
    let v = l.op(Op::Bitcast, v2, &[x]);
    let lo = l.m.value(Op::CompositeExtract, l.t.uint, &[v, 0]);
    let hi = l.m.value(Op::CompositeExtract, l.t.uint, &[v, 1]);
    (lo, hi)
}

fn mul_hi(l: &mut Lower, a: Id, b: Id, signed: bool) -> Id {
    let wide = l.t.ulong;
    let conv = if signed { Op::SConvert } else { Op::UConvert };
    let (a, b) = (l.op(conv, wide, &[a]), l.op(conv, wide, &[b]));
    let p = l.op(Op::IMul, wide, &[a, b]);
    let k32 = l.ul(32);
    let hi = l.op(Op::ShiftRightLogical, wide, &[p, k32]);
    l.uop(Op::UConvert, &[hi])
}

// ---- SMEM ----

// tools/rdna2spirv.py scalar_load: dword i at (base & ~3) + (sOFF & ~3) + (IMM & ~3) + 4i, s_buffer_load bounded per
// dword by NUM_RECORDS (times the stride when it is not 0), out of range 0 and memory not read
pub(super) fn smem(l: &mut Lower, inst: &Inst, name: &str) -> R {
    let Fields::Smem {
        data,
        base,
        offset,
        soffset,
        ..
    } = inst.fields.clone()
    else {
        return Err(());
    };
    // The 64-bit clocks: s_memtime the shader clock, s_memrealtime the constant-rate one (VK_KHR_shader_clock)
    if name == "s_memtime" || name == "s_memrealtime" {
        let Some(Operand::Scalar { code, .. }) = data else {
            return Err(());
        };
        let device = name == "s_memrealtime";
        l.need(crate::spirv::enums::Capability::ShaderClockKHR);
        l.clocks.insert(if device {
            "shaderDeviceClock"
        } else {
            "shaderSubgroupClock"
        });
        let scope = l.u(if device { 1 } else { 3 });
        let v2 = l.m.vector(l.t.uint, 2);
        let c = l.op(Op::ReadClockKHR, v2, &[scope]);
        let lo = l.m.value(Op::CompositeExtract, l.t.uint, &[c, 0]);
        let hi = l.m.value(Op::CompositeExtract, l.t.uint, &[c, 1]);
        if code == NULL {
            return Ok(());
        }
        l.write_s(code, lo)?;
        return l.write_s(code + 1, hi);
    }
    // An SMEM encoding with only a destination: the wave's index in its workgroup
    if name == "s_get_waveid_in_workgroup" {
        let Some(Operand::Scalar { code, .. }) = data else {
            return Err(());
        };
        let r = l.wave_in_group().ok_or(())?;
        return l.write_s(code, r);
    }
    let n: u8 = match name.rsplit_once('x') {
        Some((_, k)) if name.contains("dwordx") => k.parse().map_err(|_| ())?,
        _ if name.ends_with("_dword") => 1,
        _ => return Err(()),
    };
    let sbuf = name.starts_with("s_buffer_load_");
    if !sbuf && !name.starts_with("s_load_") {
        return Err(());
    }
    let Some(Operand::Scalar { code: dcode, .. }) = data else {
        return Err(());
    };
    let word1 = l.word(&base, 1)?;
    if sbuf {
        s_buffer_load(l, &base, soffset, offset as u32, word1, dcode, n)?;
        return l.desc_fill(dcode, n);
    }
    let addr = smem_addr(l, &base, false)?;
    let wide = l.t.ulong;
    let imm = i64::from(offset) & !3;
    let off64 = match soffset {
        Operand::Scalar { code: NULL, .. } => l.ul(imm as u64),
        o => {
            let r = l.word(&o, 0)?;
            let m = l.u(0xFFFF_FFFC);
            let r4 = l.uop(Op::BitwiseAnd, &[r, m]);
            let r64 = l.op(Op::UConvert, wide, &[r4]);
            if imm != 0 {
                let k = l.ul(imm as u64);
                l.op(Op::IAdd, wide, &[r64, k])
            } else {
                r64
            }
        }
    };
    let full = l.op(Op::IAdd, wide, &[addr, off64]);
    let full = if lane_descriptor(&base) {
        let on = l.exec_on();
        let zero = l.ul(0);
        l.op(Op::Select, wide, &[on, full, zero])
    } else {
        full
    };
    let (full, _) = l.addr_guard(full, 2);
    let hb = l.heap_base();
    let host = l.op(Op::IAdd, wide, &[hb, full]);
    // Read-only and, unless glc, not volatile, like the console's scalar cache (not coherent with this dispatch's
    // stores): a uniform address then compiles to s_load instead of a vector load and v_readfirstlane
    let (ptr_block, ptr_uint) = l.smem_view();
    let ptr = l.op(Op::ConvertUToPtr, ptr_block, &[host]);
    let access = crate::spirv::enums::MemoryAccess::Aligned.word()
        | if l.coherent_load {
            crate::spirv::enums::MemoryAccess::Volatile.word()
        } else {
            0
        };
    let load = |l: &mut Lower, idx: Id| -> Id {
        let zero = l.u(0);
        let p = l.op(Op::AccessChain, ptr_uint, &[ptr, zero, idx]);
        let id = l.m.id();
        l.m.emit(Op::Load, &[l.t.uint, id, p, access, 4]);
        id
    };
    let vals: Vec<Id> = (0..n)
        .map(|i| {
            let idx = l.u(u32::from(i));
            load(l, idx)
        })
        .collect();
    for (i, v) in vals.into_iter().enumerate() {
        l.write_s(dcode + i as u8, v)?;
    }
    l.desc_fill(dcode, n)?;
    Ok(())
}

// The operands are aligned separately. In dwords the sum of two u32 byte offsets and up to 16
// dwords fits in u32, including accesses that cross the 4 GiB byte boundary.
// The 64-bit address an s_load (`sbuf` false: the base pair) or an emulated s_buffer_load (the V#'s base) reads at
fn smem_addr(l: &mut Lower, base: &Operand, sbuf: bool) -> R<Id> {
    let lo = l.word(base, 0)?;
    let word1 = l.word(base, 1)?;
    let hi = if sbuf {
        let m = l.u(0xFFFF);
        l.uop(Op::BitwiseAnd, &[word1, m])
    } else {
        word1
    };
    let m = l.u(0xFFFF_FFFC);
    let lo4 = l.uop(Op::BitwiseAnd, &[lo, m]);
    let addr = join64(l, lo4, hi);
    // A waterfall's per-lane address or descriptor (ir::waterfalls): the console wave loaded through it only for the
    // lanes the loop served, those in EXEC (its v_cmpx is gone, so EXEC here is the loop's). Another lane holds a
    // stale index, and the address or the V# it reads could be anywhere: it reads console VA 0, the sparse window, as
    // a null descriptor does (test28: a vehicle resolve faulted through a V# based at 0xff_f8bb6000)
    Ok(if lane_descriptor(base) {
        let on = l.exec_on();
        let zero = l.ul(0);
        l.op(Op::Select, l.t.ulong, &[on, addr, zero])
    } else {
        addr
    })
}

fn s_buffer_load(
    l: &mut Lower,
    base: &Operand,
    soffset: Operand,
    offset: u32,
    word1: Id,
    dcode: u8,
    n: u8,
) -> R {
    // --native-buffers: the hardware s_buffer_load (bounds by the hardware), 4 dwords per call at most. Not where the
    // waves share memory: the scalar cache would not see the other waves' stores, the emulation's volatile loads do
    if super::native_buffers() && l.emu.is_none() && !l.waves_share_memory && !lane_descriptor(base)
    {
        let desc = l.native_vsharp(base)?;
        // soffset and the immediate are each truncated to a dword before they are added, and a sum past 32 bits is
        // past every bound (cs_smem_bounds, cs_smem_stride_align, cs_smem_sconst_off: measured on gfx1030/gfx1036)
        let kimm = l.u(offset & !3);
        let (at, wrapped) = match soffset {
            Operand::Scalar { code: NULL, .. } => (kimm, None),
            reg => {
                let w = l.word(&reg, 0)?;
                let m4 = l.u(0xFFFF_FFFC);
                let w = l.uop(Op::BitwiseAnd, &[w, m4]);
                let sum = l.uop(Op::IAdd, &[w, kimm]);
                (sum, Some(l.bop(Op::ULessThan, &[sum, w])))
            }
        };
        let set = l.bootytrap_set();
        for c in (0..n).step_by(4) {
            let m = (n - c).min(4);
            let k = l.u(u32::from(c) * 4);
            let off = l.uop(Op::IAdd, &[at, k]);
            let ty = if m == 1 {
                l.t.uint
            } else {
                l.m.vector(l.t.uint, u32::from(m))
            };
            let r = l.op(
                Op::ExtInst,
                ty,
                &[set, super::bvh::S_BUFFER_LOAD, desc, off],
            );
            for i in 0..m {
                let mut x = if m == 1 {
                    r
                } else {
                    l.m.value(Op::CompositeExtract, l.t.uint, &[r, u32::from(i)])
                };
                if let Some(w) = wrapped {
                    let z = l.u(0);
                    x = l.select_u(w, z, x);
                }
                l.write_s(dcode + c + i, x)?;
            }
        }
        let _ = word1;
        return Ok(());
    }
    let k2 = l.u(2);
    let first = l.u(offset >> 2);
    let first = match soffset {
        Operand::Scalar { code: NULL, .. } => first,
        reg => {
            let bytes = l.word(&reg, 0)?;
            let dwords = l.uop(Op::ShiftRightLogical, &[bytes, k2]);
            l.uop(Op::IAdd, &[first, dwords])
        }
    };
    let nr = l.word(base, 2)?;
    let (k16, k14) = (l.u(16), l.u(14));
    let stride = l.uop(Op::BitFieldUExtract, &[word1, k16, k14]);
    let one = l.u(1);
    let stride = l.ext(l.t.uint, Glsl::UMax, &[stride, one]);
    let pair = l.m.struct_type_cached2(l.t.uint);
    let mul = l.op(Op::UMulExtended, pair, &[nr, stride]);
    let lo = l.m.value(Op::CompositeExtract, l.t.uint, &[mul, 0]);
    let hi = l.m.value(Op::CompositeExtract, l.t.uint, &[mul, 1]);
    let lo = l.uop(Op::ShiftRightLogical, &[lo, k2]);
    // Three 4 GiB chunks already exceed any offset expressible by this instruction.
    // Clamp the high word before shifting it into the 32-bit dword limit.
    let three = l.u(3);
    let hi = l.ext(l.t.uint, Glsl::UMin, &[hi, three]);
    let k30 = l.u(30);
    let hi = l.uop(Op::ShiftLeftLogical, &[hi, k30]);
    let limit = l.uop(Op::BitwiseOr, &[lo, hi]);

    // Keep one base pointer per descriptor so the driver can combine adjacent loads.
    // Null descriptors read the sparse window at VA 0. Mask each out-of-range result.
    let zero = l.u(0);
    let null = l.bop(Op::IEqual, &[nr, zero]);
    // a waterfall lane outside EXEC (smem): no descriptor at all, its words read as 0
    let null = if lane_descriptor(base) {
        let on = l.exec_on();
        let off = l.bop(Op::LogicalNot, &[on]);
        l.bop(Op::LogicalOr, &[null, off])
    } else {
        null
    };
    let addr = smem_addr(l, base, true)?;
    let zero_addr = l.ul(0);
    let va = l.op(Op::Select, l.t.ulong, &[null, zero_addr, addr]);
    let ptr = l.psb_words(va);
    for i in 0..n {
        let word = l.u(u32::from(i));
        let index = l.uop(Op::IAdd, &[first, word]);
        let valid = l.bop(Op::ULessThan, &[index, limit]);
        let p = l.psb_word(ptr, index);
        let value = l.load_word(p);
        let value = l.select_u(valid, value, zero);
        l.write_s(dcode + i, value)?;
    }
    Ok(())
}

// ---- VALU ----

pub(super) struct V<'v> {
    pub v: &'v Valu,
    pub guard: Option<Bool>,
}

impl Lower<'_> {
    // SDWA selects a byte or word of the first two sources, zero- or sign-extended
    pub(super) fn src_u(&mut self, v: &Valu, k: usize) -> R<Id> {
        if let (0, Some(x)) = (k, self.dpp_src0) {
            return Ok(x);
        }
        let x = self.word(v.src.get(k).ok_or(())?, 0)?;
        let Some(sd) = v.sdwa.filter(|_| k < 2) else {
            return Ok(x);
        };
        let (off, width) = match sd.src_sel[k] {
            s @ 0..=3 => (8 * u32::from(s), 8),
            s @ 4..=5 => (16 * u32::from(s - 4), 16),
            6 => return Ok(x),
            _ => return Err(()),
        };
        let ext = if sd.sext >> k & 1 != 0 {
            Op::BitFieldSExtract
        } else {
            Op::BitFieldUExtract
        };
        let (o, w) = (self.u(off), self.u(width));
        Ok(self.uop(ext, &[x, o, w]))
    }

    // Clear or flip the sign bit directly so moves preserve signaling NaN payloads.
    pub(super) fn src_bits(&mut self, v: &Valu, k: usize) -> R<Id> {
        let mut u = self.src_u(v, k)?;
        if v.abs >> k & 1 != 0 {
            let m = self.u(0x7FFF_FFFF);
            u = self.uop(Op::BitwiseAnd, &[u, m]);
        }
        if v.neg >> k & 1 != 0 {
            let m = self.u(0x8000_0000);
            u = self.uop(Op::BitwiseXor, &[u, m]);
        }
        Ok(u)
    }

    pub(super) fn src_f(&mut self, v: &Valu, k: usize) -> R<Id> {
        let bits = self.src_bits(v, k)?;
        Ok(self.tof(bits))
    }

    // NMin/NMax that keep `x` bit for bit when `y` is NaN: with both NaN the hardware returns source 0 (RDNA2 S0
    // priority, tools/rdna2spirv.py nminmax_f32)
    pub(super) fn nminmax(&mut self, g: Glsl, x: Id, y: Id) -> Id {
        let r = self.ext(self.t.float, g, &[x, y]);
        if super::native(super::Native::FloatMinmax) {
            return r;
        }
        let ny = self.bop(Op::IsNan, &[y]);
        self.op(Op::Select, self.t.float, &[ny, x, r])
    }

    // The median by NMin/NMax, which no NaN operand makes undefined; with any NaN operand the hardware gives the
    // NaN-ignoring min3 (measured on an RX 6800, docs/design.md), source 0 kept when every operand is NaN
    pub(super) fn med3(&mut self, a: Id, b: Id, c: Id) -> Id {
        let lo = self.ext(self.t.float, Glsl::NMin, &[a, b]);
        let hi = self.ext(self.t.float, Glsl::NMax, &[a, b]);
        let m1 = self.ext(self.t.float, Glsl::NMax, &[c, lo]);
        // (not native: with a NaN operand v_med3_f32 is the NaN-ignoring min3, which no SPIR-V min/max chain gives)
        let m = self.ext(self.t.float, Glsl::NMin, &[m1, hi]);
        let na = self.bop(Op::IsNan, &[a]);
        let nb = self.bop(Op::IsNan, &[b]);
        let nc = self.bop(Op::IsNan, &[c]);
        let mn1 = self.op(Op::Select, self.t.float, &[nb, a, lo]);
        let mn = self.ext(self.t.float, Glsl::NMin, &[mn1, c]);
        let mn = self.op(Op::Select, self.t.float, &[nc, mn1, mn]);
        let ab = self.bop(Op::LogicalOr, &[na, nb]);
        let any = self.bop(Op::LogicalOr, &[ab, nc]);
        self.op(Op::Select, self.t.float, &[any, mn, m])
    }

    // v_floor/v_ceil/v_fract_f32 as RDNA2 computes them in the game's MODE (IEEE 0, f32 denormals flushed), measured
    // on gfx1036 (tools/rdna2spirv.py round_f32_flushed): a denormal operand is a zero of its sign, a NaN passes
    // unchanged (signaling ones too), fract(+-inf) is 0xffc00000 and a fract that rounds up to 1.0 is 0x3f7fffff
    pub(super) fn round_f32_flushed(&mut self, g: Glsl, x: Id) -> Id {
        if super::native(super::Native::FloatRound) {
            return self.ext(self.t.float, g, &[x]);
        }
        let bits = self.tou(x);
        let (km, ke, ks) = (
            self.u(0x7FFF_FFFF),
            self.u(0x7F80_0000),
            self.u(0x8000_0000),
        );
        let mag = self.uop(Op::BitwiseAnd, &[bits, km]);
        let exp = self.uop(Op::BitwiseAnd, &[bits, ke]);
        let z = self.u(0);
        let den = self.bop(Op::IEqual, &[exp, z]);
        let sgn = self.uop(Op::BitwiseAnd, &[bits, ks]);
        let sz = self.select_u(den, sgn, bits);
        let xf = self.tof(sz);
        let mut r = self.ext(self.t.float, g, &[xf]);
        if g == Glsl::Fract {
            let one = self.fk(1.0);
            let is1 = self.bop(Op::FOrdEqual, &[r, one]);
            let below = self.u(0x3F7F_FFFF);
            let below = self.tof(below);
            r = self.op(Op::Select, self.t.float, &[is1, below, r]);
        }
        let rb = self.tou(r);
        let nan = self.bop(Op::UGreaterThan, &[mag, ke]);
        let mut keep = self.select_u(nan, bits, rb);
        if g == Glsl::Fract {
            let inf = self.bop(Op::IEqual, &[mag, ke]);
            let q = self.u(0xFFC0_0000);
            keep = self.select_u(inf, q, keep);
        }
        self.tof(keep)
    }

    // A subnormal reads as signed zero: v_mad/v_mac and the legacy multiplies flush whatever MODE says. Under the
    // module's DenormFlushToZero 32 (ftz32) the hardware does it for every f32 op, so nothing is emitted
    pub(super) fn flush_f32(&mut self, f: Id) -> Id {
        if ftz32() {
            return f;
        }
        let label = self.m.block_label();
        if self.flushed_f32.0 != label {
            self.flushed_f32.0 = label;
            self.flushed_f32.1.clear();
        }
        if let Some(&flushed) = self.flushed_f32.1.get(&f) {
            return flushed;
        }
        let a = self.ext(self.t.float, Glsl::FAbs, &[f]);
        let min = self.fk(f32::MIN_POSITIVE);
        let small = self.bop(Op::FOrdLessThan, &[a, min]);
        let u = self.tou(f);
        let sign = self.u(0x8000_0000);
        let s = self.uop(Op::BitwiseAnd, &[u, sign]);
        let z = self.tof(s);
        let flushed = self.op(Op::Select, self.t.float, &[small, z, f]);
        self.flushed_f32.1.insert(f, flushed);
        self.flushed_f32.1.insert(flushed, flushed);
        flushed
    }

    // 0 times anything (inf, NaN) is 0, after the operand flush; the product flushed
    /// v_mul_legacy_f32 of two operands as their bits (src_bits): a square and a constant operand exactly in fewer
    /// instructions. The general form (legacy_mul) needs both |a| and |b| for Mesa's fmulz pattern, and those lose it
    /// (the min or an abs folds away) and land on compare, min, multiply and select
    pub(super) fn legacy_mul_bits(&mut self, ab: Id, bb: Id) -> Id {
        // x * x is +0 for +-0 and keeps inf and NaN, as the legacy multiply does
        if ab == bb {
            let x = self.tof(ab);
            let x = self.flush_f32(x);
            let m = self.fop(Op::FMul, &[x, x]);
            return self.flush_f32(m);
        }
        // the patched driver's own legacy multiply (fmulz): one instruction for every other form
        if super::native_buffers() && self.emu.is_none() {
            let (a, b) = (self.tof(ab), self.tof(bb));
            let (a, b) = (self.flush_f32(a), self.flush_f32(b));
            let set = self.bootytrap_set();
            let m = self.op(Op::ExtInst, self.t.float, &[set, super::bvh::MUL_LEGACY, a, b]);
            return self.flush_f32(m);
        }
        let bits = |l: &Self, x: Id| {
            l.m.typed_constant(x).filter(|c| c.0 == l.t.uint || c.0 == l.t.float).map(|c| c.1)
        };
        let (k, xb) = match (bits(self, ab), bits(self, bb)) {
            (Some(k), _) => (Some(k), bb),
            (None, Some(k)) => (Some(k), ab),
            _ => (None, ab),
        };
        if let Some(k) = k {
            let exponent = (k >> 23) & 0xff;
            // +-0 times anything is +0
            if k & 0x7fff_ffff == 0 {
                return self.fk(0.0);
            }
            // a normal, finite constant: only a zero x needs the legacy rule (its product's sign would be wrong)
            if exponent != 0 && exponent != 0xff {
                let x = self.tof(xb);
                let x = self.flush_f32(x);
                let c = self.m.constant(self.t.float, k);
                let m = self.fop(Op::FMul, &[x, c]);
                let m = self.flush_f32(m);
                let z = self.fk(0.0);
                let zero = self.bop(Op::FOrdEqual, &[x, z]);
                return self.op(Op::Select, self.t.float, &[zero, z, m]);
            }
        }
        let (a, b) = (self.tof(ab), self.tof(bb));
        self.legacy_mul(a, b)
    }

    pub(super) fn legacy_mul(&mut self, a: Id, b: Id) -> Id {
        let (a, b) = (self.flush_f32(a), self.flush_f32(b));
        let m = self.fop(Op::FMul, &[a, b]);
        let m = self.flush_f32(m);
        let z = self.fk(0.0);
        if ftz32() {
            // min(|a|, |b|) == 0 ? 0 : a * b, the shape Mesa folds into fmulz (nir_opt_algebraic.py), which ACO
            // emits as v_mul_legacy_f32 itself
            let (fa, fb) = (
                self.ext(self.t.float, Glsl::FAbs, &[a]),
                self.ext(self.t.float, Glsl::FAbs, &[b]),
            );
            let lo = self.ext(self.t.float, Glsl::FMin, &[fa, fb]);
            let zero = self.bop(Op::FOrdEqual, &[lo, z]);
            return self.op(Op::Select, self.t.float, &[zero, z, m]);
        }
        let za = self.bop(Op::FOrdEqual, &[a, z]);
        let zb = self.bop(Op::FOrdEqual, &[b, z]);
        let either = self.bop(Op::LogicalOr, &[za, zb]);
        self.op(Op::Select, self.t.float, &[either, z, m])
    }

    // sin/cos of x turns: reduced in turns first (x - RoundEven(x) is exact, a zero keeps its sign), and +0 where
    // the hardware is exact, sin at an odd half turn and cos at an odd quarter turn
    pub(super) fn turns(&mut self, x: Id, sin: bool) -> Id {
        let rnd = self.ext(self.t.float, Glsl::RoundEven, &[x]);
        let d = self.fop(Op::FSub, &[x, rnd]);
        let z = self.fk(0.0);
        let zero = self.bop(Op::FOrdEqual, &[x, z]);
        let t = self.op(Op::Select, self.t.float, &[zero, x, d]);
        let k = self.fk(std::f32::consts::TAU);
        let arg = self.fop(Op::FMul, &[t, k]);
        let r = self.ext(
            self.t.float,
            if sin { Glsl::Sin } else { Glsl::Cos },
            &[arg],
        );
        let ad = self.ext(self.t.float, Glsl::FAbs, &[d]);
        let at = self.fk(if sin { 0.5 } else { 0.25 });
        let hit = self.bop(Op::FOrdEqual, &[ad, at]);
        self.op(Op::Select, self.t.float, &[hit, z, r])
    }

    /// An f64 source (tools/rdna2spirv.py f64_source_words): a register pair, an integer inline constant as its
    /// sign-extended 64 bits, a float one as the double, a literal as the high dword; then abs and neg
    pub(super) fn src_f64(&mut self, v: &Valu, k: usize) -> R<Id> {
        let o = *v.src.get(k).ok_or(())?;
        let (lo, hi) = match o {
            Operand::Vector { dwords: 2, .. } | Operand::Scalar { dwords: 2, .. } => {
                (self.word(&o, 0)?, self.word(&o, 1)?)
            }
            Operand::Literal(x) => (self.u(0), self.u(x)),
            Operand::Const(c @ 240..=248) => {
                let d: f64 = match c {
                    248 => 0.159_154_943_091_895_35,
                    _ => f64::from(f32::from_bits(inline(c).ok_or(())?)),
                };
                let b = d.to_bits();
                (self.u(b as u32), self.u((b >> 32) as u32))
            }
            Operand::Const(c @ 128..=208) => {
                let b = i64::from(inline(c).ok_or(())? as i32) as u64;
                (self.u(b as u32), self.u((b >> 32) as u32))
            }
            _ => return Err(()),
        };
        self.need(crate::spirv::enums::Capability::Float64);
        let f64t = self.f64_type();
        let v2 = self.m.vector(self.t.uint, 2);
        let pair = self.op(Op::CompositeConstruct, v2, &[lo, hi]);
        let mut d = self.op(Op::Bitcast, f64t, &[pair]);
        if v.abs >> k & 1 != 0 {
            d = self.ext(f64t, Glsl::FAbs, &[d]);
        }
        if v.neg >> k & 1 != 0 {
            d = self.op(Op::FNegate, f64t, &[d]);
        }
        Ok(d)
    }

    // A double into the destination pair; a binary64 destination takes only clamp (denorm_mode_16_64 = 3 ignores
    // omod, measured on gfx1036)
    // Output modifiers in VOP3 order: the multiply, then the clamp
    pub(super) fn write_f64(&mut self, w: &V, mut d: Id) -> R {
        let f64t = self.f64_type();
        if w.v.omod != 0 {
            let k = self.constant_f64([1.0, 2.0, 4.0, 0.5][usize::from(w.v.omod & 3)]);
            d = self.op(Op::FMul, f64t, &[d, k]);
        }
        // DX10_CLAMP: a NaN clamps to +0
        if w.v.clamp {
            let (z, o) = (self.constant_f64(0.0), self.constant_f64(1.0));
            let nan = self.bop(Op::IsNan, &[d]);
            let s = self.op(Op::Select, f64t, &[nan, z, d]);
            d = self.ext(f64t, Glsl::FClamp, &[s, z, o]);
        }
        let v2 = self.m.vector(self.t.uint, 2);
        let pair = self.op(Op::Bitcast, v2, &[d]);
        for k in 0..2u32 {
            let x = self.m.value(Op::CompositeExtract, self.t.uint, &[pair, k]);
            self.write_v(w, k as u8, x)?;
        }
        Ok(())
    }

    // x + y under MODE.FP_ROUND (tools/rdna2spirv.py f64_add_mode): the nearest sum `r` steps one ulp toward zero when
    // the mode is toward zero and r rounded away from zero (the FastTwoSum error, |a| >= |b| so it stays finite, has
    // r's opposite sign) or overflowed from finite operands (inf becomes DBL_MAX)
    pub(super) fn f64_add_mode(&mut self, x: Id, y: Id, r: Id) -> Id {
        let f64t = self.f64_type();
        let wide = self.t.ulong;
        let bits = |l: &mut Self, d: Id| l.op(Op::Bitcast, wide, &[d]);
        let (xb, yb) = (bits(self, x), bits(self, y));
        let km = self.ul(0x7FFF_FFFF_FFFF_FFFF);
        let ax = self.op(Op::BitwiseAnd, wide, &[xb, km]);
        let ay = self.op(Op::BitwiseAnd, wide, &[yb, km]);
        let swap = self.bop(Op::ULessThan, &[ax, ay]);
        let a = self.op(Op::Select, f64t, &[swap, y, x]);
        let b = self.op(Op::Select, f64t, &[swap, x, y]);
        let bb = self.op(Op::FSub, f64t, &[r, a]);
        let e = self.op(Op::FSub, f64t, &[b, bb]);
        let z = self.constant_f64(0.0);
        let rp = self.bop(Op::FOrdGreaterThan, &[r, z]);
        let rn = self.bop(Op::FOrdLessThan, &[r, z]);
        let ep = self.bop(Op::FOrdGreaterThan, &[e, z]);
        let en = self.bop(Op::FOrdLessThan, &[e, z]);
        let a1 = self.bop(Op::LogicalAnd, &[rp, en]);
        let a2 = self.bop(Op::LogicalAnd, &[rn, ep]);
        let away = self.bop(Op::LogicalOr, &[a1, a2]);
        let ri = self.bop(Op::IsInf, &[r]);
        let mut bad = self.bk(false);
        for d in [x, y] {
            let i = self.bop(Op::IsInf, &[d]);
            let n = self.bop(Op::IsNan, &[d]);
            let o = self.bop(Op::LogicalOr, &[i, n]);
            bad = self.bop(Op::LogicalOr, &[bad, o]);
        }
        let fin = self.bop(Op::LogicalNot, &[bad]);
        let of = self.bop(Op::LogicalAnd, &[ri, fin]);
        let any = self.bop(Op::LogicalOr, &[away, of]);
        let tz = self.toward_zero();
        let step = self.bop(Op::LogicalAnd, &[any, tz]);
        let rb = bits(self, r);
        let one = self.ul(1);
        let back = self.op(Op::ISub, wide, &[rb, one]);
        let out = self.op(Op::Select, wide, &[step, back, rb]);
        self.op(Op::Bitcast, f64t, &[out])
    }

    pub(super) fn constant_f64(&mut self, x: f64) -> Id {
        let f64t = self.f64_type();
        self.m.constant64(f64t, x.to_bits())
    }

    // The clamp bit (DX10_CLAMP): [0, 1], a NaN to +0. FClamp alone leaves a NaN undefined, and RADV kept it, so a
    // saturate() let NaNs through that the console scrubs (sp291: NaN speckle from the hair blur on)
    pub(super) fn dx10_clamp(&mut self, f: Id) -> Id {
        let (z, o) = (self.fk(0.0), self.fk(1.0));
        if super::native(super::Native::FloatClamp) {
            return self.ext(self.t.float, Glsl::NClamp, &[f, z, o]);
        }
        let nan = self.bop(Op::IsNan, &[f]);
        let s = self.op(Op::Select, self.t.float, &[nan, z, f]);
        self.ext(self.t.float, Glsl::FClamp, &[s, z, o])
    }

    // Output modifier, then clamp to [0, 1]
    pub(super) fn out_f(&mut self, v: &Valu, mut f: Id) -> Id {
        if v.omod != 0 {
            let k = self.fk([1.0, 2.0, 4.0, 0.5][usize::from(v.omod & 3)]);
            f = self.fop(Op::FMul, &[f, k]);
        }
        if v.clamp {
            f = self.dx10_clamp(f);
        }
        self.tou(f)
    }

    // A VGPR result: lanes outside the guard keep the old value. SDWA places a 32-bit result's byte or word, the
    // rest zero, sign-extended or kept
    pub(super) fn write_v(&mut self, w: &V, d: u8, x: Id) -> R {
        let Some(Operand::Vector { reg, .. }) = w.v.dst else {
            return Err(());
        };
        let r = Reg::V(reg.checked_add(d).ok_or(())?);
        let x = match w.v.sdwa {
            Some(sd) if sd.dst_sel != 6 => {
                let (off, width) = match sd.dst_sel {
                    s @ 0..=3 => (8 * u32::from(s), 8),
                    s @ 4..=5 => (16 * u32::from(s - 4), 16),
                    _ => return Err(()),
                };
                let (o, wd, z) = (self.u(off), self.u(width), self.u(0));
                match sd.dst_unused {
                    0 => {
                        let f = self.uop(Op::BitFieldUExtract, &[x, z, wd]);
                        self.uop(Op::ShiftLeftLogical, &[f, o])
                    }
                    1 => {
                        let f = self.uop(Op::BitFieldSExtract, &[x, z, wd]);
                        self.uop(Op::ShiftLeftLogical, &[f, o])
                    }
                    _ => {
                        let old = self.get(r);
                        self.uop(Op::BitFieldInsert, &[old, x, o, wd])
                    }
                }
            }
            _ => x,
        };
        let x = match w.guard {
            Some(g) => {
                let c = self.guard_on(g);
                let old = self.get(r);
                self.select_u(c, x, old)
            }
            None => x,
        };
        let x = match self.dpp_write {
            Some(c) => {
                let old = self.get(r);
                self.select_u(c, x, old)
            }
            None => x,
        };
        self.set(r, x);
        Ok(())
    }

    pub(super) fn guard_bool(&mut self, w: &V) -> Id {
        match w.guard {
            Some(g) => self.guard_on(g),
            None => self.bk(true),
        }
    }

    // A lane-mask result (compare, carry): the lanes where it holds among those running, as data, and the lane's
    // own bit for the Bools
    pub(super) fn write_mask(&mut self, inst: &Inst, w: &V, dst: Option<Operand>, bit: Id) -> R {
        self.write_mask_after(inst, w, dst, bit, |_| Ok(()))
    }

    // write_mask, with `first` writing the instruction's other results between the ballot and the mask
    pub(super) fn write_mask_after(
        &mut self,
        inst: &Inst,
        w: &V,
        dst: Option<Operand>,
        bit: Id,
        first: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let g = self.guard_bool(w);
        let on = self.bop(Op::LogicalAnd, &[g, bit]);
        let (lo, hi) = self.ballot(on);
        first(self)?;
        let code = match dst {
            Some(Operand::Scalar { code, .. }) => code,
            _ => return Err(()),
        };
        // a null destination keeps no mask; its pair's high dword would be s126, EXEC
        if code == NULL {
            return Ok(());
        }
        if let Some(v) = inst.write(Reg::S(code)) {
            self.lane_defs.push((v, bit));
        }
        self.write_s(code, lo)?;
        if self.wave64 {
            self.write_s(code + 1, hi)?;
        }
        Ok(())
    }

    // The lane's bit of a lane-mask source: the Bool the structure knows for it, else its data
    pub(super) fn mask_src(&mut self, _inst: &Inst, o: &Operand) -> R<Id> {
        let Operand::Scalar { code, .. } = *o else {
            let x = self.word(o, 0)?;
            return Ok(self.lane_bit(x, None));
        };
        if code == NULL {
            return Ok(self.bk(false));
        }
        let lo = self.word(o, 0)?;
        let hi = if self.wave64 {
            Some(self.word(o, 1)?)
        } else {
            None
        };
        Ok(self.lane_bit(lo, hi))
    }
}

fn base_name(name: &str) -> &str {
    for suf in ["_e32", "_e64", "_sdwa", "_dpp"] {
        if let Some(b) = name.strip_suffix(suf) {
            return b;
        }
    }
    name
}

// VGPR[base + M0] reads and writes over the registers VIctory's range bounds give the index (the instruction's reads
// and writes); movrelsd_2 and swaprel take the source offset from M0[9:0] and the destination's from M0[25:16]. An
// index past the file reads v0 and drops the write (tools/rdna2spirv.py relative_vgpr_ptr)
fn movrel(l: &mut Lower, inst: &Inst, name: &str, v: &Valu, guard: Option<Bool>) -> R {
    let (Some(Operand::Vector { reg: d, .. }), Some(&Operand::Vector { reg: s, .. })) =
        (v.dst, v.src.first())
    else {
        return Err(());
    };
    let m0 = l.get(Reg::S(victory_shader::ir::M0));
    let (src_off, dst_off) = if matches!(name, "v_movrelsd_2_b32" | "v_swaprel_b32") {
        let (k, k16) = (l.u(0x3ff), l.u(16));
        let lo = l.uop(Op::BitwiseAnd, &[m0, k]);
        let hi = l.uop(Op::ShiftRightLogical, &[m0, k16]);
        (lo, l.uop(Op::BitwiseAnd, &[hi, k]))
    } else {
        (m0, m0)
    };
    let regs = |list: &[(Reg, victory_shader::ir::Value)], base: u8| {
        let mut r: Vec<u8> = list
            .iter()
            .filter_map(|&(x, _)| match x {
                Reg::V(n) if n >= base => Some(n),
                _ => None,
            })
            .collect();
        r.sort_unstable();
        r.dedup();
        r
    };
    let read = |l: &mut Lower, base: u8, off: Id| {
        let kb = l.u(u32::from(base));
        let idx = l.uop(Op::IAdd, &[kb, off]);
        let mut x = l.get(Reg::V(0));
        for r in regs(&inst.reads, base) {
            let kr = l.u(u32::from(r));
            let hit = l.bop(Op::IEqual, &[idx, kr]);
            let val = l.get(Reg::V(r));
            x = l.select_u(hit, val, x);
        }
        x
    };
    let write = |l: &mut Lower, base: u8, off: Id, x: Id| {
        let kb = l.u(u32::from(base));
        let idx = l.uop(Op::IAdd, &[kb, off]);
        let on = l.guard_id(guard);
        for r in regs(&inst.writes, base) {
            let kr = l.u(u32::from(r));
            let hit = l.bop(Op::IEqual, &[idx, kr]);
            let go = l.bop(Op::LogicalAnd, &[hit, on]);
            let old = l.get(Reg::V(r));
            let nv = l.select_u(go, x, old);
            l.set(Reg::V(r), nv);
        }
    };
    match name {
        "v_movrels_b32" => {
            let x = read(l, s, src_off);
            let on = l.guard_id(guard);
            let old = l.get(Reg::V(d));
            let nv = l.select_u(on, x, old);
            l.set(Reg::V(d), nv);
        }
        "v_movreld_b32" => {
            let x = l.get(Reg::V(s));
            write(l, d, dst_off, x);
        }
        "v_swaprel_b32" => {
            // both read first; both slots valid or neither written
            let a = read(l, d, dst_off);
            let b = read(l, s, src_off);
            let (kd, ks, k256) = (l.u(u32::from(d)), l.u(u32::from(s)), l.u(256));
            let di = l.uop(Op::IAdd, &[kd, dst_off]);
            let si = l.uop(Op::IAdd, &[ks, src_off]);
            let dv = l.bop(Op::ULessThan, &[di, k256]);
            let sv = l.bop(Op::ULessThan, &[si, k256]);
            let both = l.bop(Op::LogicalAnd, &[dv, sv]);
            let big = l.u(0x400);
            let dst_off = l.select_u(both, dst_off, big);
            let src_off = l.select_u(both, src_off, big);
            write(l, d, dst_off, b);
            write(l, s, src_off, a);
        }
        _ => {
            let x = read(l, s, src_off);
            write(l, d, dst_off, x);
        }
    }
    Ok(())
}

fn valu(l: &mut Lower, inst: &Inst, name: &str, v: &Valu, guard: Option<Bool>) -> R {
    let name = base_name(name);
    let w = V { v, guard };
    if let Some(r) = super::valu_rare::lower(l, inst, name, &w) {
        return r;
    }
    if let Some(r) = super::valu16::lower(l, inst, name, &w) {
        return r;
    }
    // Half-register selects of 32-bit operations
    if v.opsel != 0
        && !name.ends_with("_f16")
        && !name.ends_with("_b16")
        && !name.ends_with("_u16")
        && !name.ends_with("_i16")
        && !name.starts_with("v_permlane")
    {
        return Err(());
    }
    if name.starts_with("v_cmp") && !name.contains("class") {
        return vcmp(l, inst, name, &w);
    }
    if matches!(
        name,
        "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32"
    ) {
        return movrel(l, inst, name, v, guard);
    }
    let f1 = |l: &mut Lower, glsl: Glsl| -> R {
        let x = l.src_f(v, 0)?;
        let r = l.ext(l.t.float, glsl, &[x]);
        let r = l.out_f(v, r);
        l.write_v(&w, 0, r)
    };
    let f2 = |l: &mut Lower, opc: Op, rev: bool| -> R {
        let (a, b) = (l.src_f(v, 0)?, l.src_f(v, 1)?);
        let (a, b) = if rev { (b, a) } else { (a, b) };
        let r = l.fop(opc, &[a, b]);
        let r = l.out_f(v, r);
        l.write_v(&w, 0, r)
    };
    let u2 = |l: &mut Lower, opc: Op, rev: bool| -> R {
        let (a, b) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
        let (a, b) = if rev { (b, a) } else { (a, b) };
        let r = l.uop(opc, &[a, b]);
        l.write_v(&w, 0, r)
    };
    let shift_rev = |l: &mut Lower, opc: Op| -> R {
        let (a, b) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
        let k31 = l.u(31);
        let a = l.uop(Op::BitwiseAnd, &[a, k31]);
        let r = l.uop(opc, &[b, a]);
        l.write_v(&w, 0, r)
    };
    let gl2u = |l: &mut Lower, glsl: Glsl| -> R {
        let (a, b) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
        let r = l.ext(l.t.uint, glsl, &[a, b]);
        l.write_v(&w, 0, r)
    };
    let gl3u = |l: &mut Lower, glsl: Glsl| -> R {
        let (a, b, c) = (l.src_u(v, 0)?, l.src_u(v, 1)?, l.src_u(v, 2)?);
        let r = l.ext(l.t.uint, glsl, &[a, b]);
        let r = l.ext(l.t.uint, glsl, &[r, c]);
        l.write_v(&w, 0, r)
    };
    match name {
        "v_mov_b32" | "v_mov_b32_e32" => {
            let x = l.src_u(v, 0)?;
            l.write_v(&w, 0, x)
        }
        "v_cndmask_b32" => {
            let (a, b) = (l.src_bits(v, 0)?, l.src_bits(v, 1)?);
            let c = l.mask_src(inst, v.src.get(2).ok_or(())?)?;
            let r = l.select_u(c, b, a);
            l.write_v(&w, 0, r)
        }
        "v_add_f32" => f2(l, Op::FAdd, false),
        "v_sub_f32" => f2(l, Op::FSub, false),
        "v_subrev_f32" => f2(l, Op::FSub, true),
        "v_mul_f32" => f2(l, Op::FMul, false),
        "v_mul_legacy_f32" => {
            let (a, b) = (l.src_bits(v, 0)?, l.src_bits(v, 1)?);
            let r = l.legacy_mul_bits(a, b);
            let o = l.out_f(v, r);
            let o = l.tof(o);
            let mut r = l.flush_f32(o);
            if v.omod != 0 {
                // omod with IEEE off makes -0 +0
                let z = l.fk(0.0);
                let is_z = l.bop(Op::FOrdEqual, &[r, z]);
                r = l.op(Op::Select, l.t.float, &[is_z, z, r]);
            }
            let r = l.tou(r);
            l.write_v(&w, 0, r)
        }
        "v_max_f32" | "v_min_f32" => {
            let (a, b) = (l.src_f(v, 0)?, l.src_f(v, 1)?);
            let g = if name == "v_max_f32" {
                Glsl::NMax
            } else {
                Glsl::NMin
            };
            let r = l.nminmax(g, a, b);
            let r = l.out_f(v, r);
            l.write_v(&w, 0, r)
        }
        "v_max3_f32" | "v_min3_f32" => {
            let (a, b, c) = (l.src_f(v, 0)?, l.src_f(v, 1)?, l.src_f(v, 2)?);
            let g = if name == "v_max3_f32" {
                Glsl::NMax
            } else {
                Glsl::NMin
            };
            let r = l.nminmax(g, a, b);
            let r = l.nminmax(g, r, c);
            let r = l.out_f(v, r);
            l.write_v(&w, 0, r)
        }
        // The 4-bit signed value / 16, exact
        "v_cvt_off_f32_i4" => {
            let x = l.src_u(v, 0)?;
            let (z, k4) = (l.u(0), l.u(4));
            let i4 = l.uop(Op::BitFieldSExtract, &[x, z, k4]);
            let sint = l.sint();
            let si = l.op(Op::Bitcast, sint, &[i4]);
            let f = l.fop(Op::ConvertSToF, &[si]);
            let k = l.fk(0.0625);
            let r = l.fop(Op::FMul, &[f, k]);
            let r = l.out_f(v, r);
            l.write_v(&w, 0, r)
        }
        "v_med3_f32" => {
            let (a, b, c) = (l.src_f(v, 0)?, l.src_f(v, 1)?, l.src_f(v, 2)?);
            let r = l.med3(a, b, c);
            let r = l.out_f(v, r);
            l.write_v(&w, 0, r)
        }
        "v_fma_f32" | "v_fmac_f32" | "v_fmaak_f32" | "v_fmamk_f32" => {
            let (a, b) = (l.src_f(v, 0)?, l.src_f(v, 1)?);
            let c = if name == "v_fmac_f32" {
                let Some(d) = v.dst else { return Err(()) };
                let u = l.word(&d, 0)?;
                l.tof(u)
            } else {
                l.src_f(v, 2)?
            };
            let r = l.fma(a, b, c);
            let r = l.out_f(v, r);
            l.write_v(&w, 0, r)
        }
        "v_mac_f32" | "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" | "v_mac_legacy_f32"
        | "v_mad_legacy_f32" => {
            let (ab, bb) = (l.src_bits(v, 0)?, l.src_bits(v, 1)?);
            let (a, b) = (l.tof(ab), l.tof(bb));
            let (a, b) = (l.flush_f32(a), l.flush_f32(b));
            let c = if name.starts_with("v_mac") {
                let Some(d) = v.dst else { return Err(()) };
                let u = l.word(&d, 0)?;
                l.tof(u)
            } else {
                l.src_f(v, 2)?
            };
            let c = l.flush_f32(c);
            let p = if name.contains("legacy") {
                l.legacy_mul_bits(ab, bb)
            } else {
                let p = l.fop(Op::FMul, &[a, b]);
                l.flush_f32(p)
            };
            let r = l.fop(Op::FAdd, &[p, c]);
            let mut r = l.flush_f32(r);
            if v.omod != 0 || v.clamp {
                let o = l.out_f(v, r);
                let o = l.tof(o);
                r = l.flush_f32(o);
            }
            let r = l.tou(r);
            l.write_v(&w, 0, r)
        }
        "v_cvt_f32_f64" => {
            let x = l.src_f64(v, 0)?;
            let r = l.fop(Op::FConvert, &[x]);
            let r = l.out_f(v, r);
            l.write_v(&w, 0, r)
        }
        "v_add_f64" | "v_rcp_f64" | "v_rsq_f64" | "v_sqrt_f64" => {
            let f64t = l.f64_type();
            let x = l.src_f64(v, 0)?;
            let r = match name {
                "v_add_f64" => {
                    let y = l.src_f64(v, 1)?;
                    let r = l.op(Op::FAdd, f64t, &[x, y]);
                    if l.round_mode {
                        l.f64_add_mode(x, y, r)
                    } else {
                        r
                    }
                }
                "v_rcp_f64" => {
                    let one = l.constant_f64(1.0);
                    l.op(Op::FDiv, f64t, &[one, x])
                }
                "v_rsq_f64" => l.ext(f64t, Glsl::InverseSqrt, &[x]),
                _ => l.ext(f64t, Glsl::Sqrt, &[x]),
            };
            l.write_f64(&w, r)
        }
        "v_rcp_f32" | "v_rcp_iflag_f32" => {
            let x = l.src_f(v, 0)?;
            let one = l.fk(1.0);
            let r = l.fop(Op::FDiv, &[one, x]);
            let r = l.out_f(v, r);
            l.write_v(&w, 0, r)
        }
        "v_rsq_f32" => f1(l, Glsl::InverseSqrt),
        "v_sqrt_f32" => f1(l, Glsl::Sqrt),
        "v_exp_f32" => f1(l, Glsl::Exp2),
        "v_log_f32" => f1(l, Glsl::Log2),
        "v_floor_f32" | "v_ceil_f32" | "v_fract_f32" => {
            let x = l.src_f(v, 0)?;
            let g = match name {
                "v_floor_f32" => Glsl::Floor,
                "v_ceil_f32" => Glsl::Ceil,
                _ => Glsl::Fract,
            };
            let r = l.round_f32_flushed(g, x);
            let r = l.out_f(v, r);
            l.write_v(&w, 0, r)
        }
        "v_trunc_f32" => f1(l, Glsl::Trunc),
        "v_rndne_f32" => f1(l, Glsl::RoundEven),
        "v_sin_f32" | "v_cos_f32" => {
            let x = l.src_f(v, 0)?;
            let r = l.turns(x, name == "v_sin_f32");
            let r = l.out_f(v, r);
            l.write_v(&w, 0, r)
        }
        "v_cvt_f32_u32" | "v_cvt_f32_i32" => {
            let x = l.src_u(v, 0)?;
            let r = l.fop(
                if name == "v_cvt_f32_u32" {
                    Op::ConvertUToF
                } else {
                    Op::ConvertSToF
                },
                &[x],
            );
            let r = l.out_f(v, r);
            l.write_v(&w, 0, r)
        }
        "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
            let x = l.src_u(v, 0)?;
            let byte = u32::from(name.as_bytes()[name.len() - 1] - b'0');
            let (off, k8) = (l.u(8 * byte), l.u(8));
            let b = l.uop(Op::BitFieldUExtract, &[x, off, k8]);
            let r = l.fop(Op::ConvertUToF, &[b]);
            let r = l.out_f(v, r);
            l.write_v(&w, 0, r)
        }
        // Measured on gfx1035/gfx1036 (tools/rdna2spirv.py): sat_i32(floor(S0)), rpi floor(S0 + 0.5) exactly as
        // floor + (frac >= 0.5); |x| >= 2^31, inf and NaN saturate by x's sign bit; a denormal operand is zero
        "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" => {
            let x = l.src_f(v, 0)?;
            let bits = l.tou(x);
            let (km, klim, ke) = (l.u(0x7FFF_FFFF), l.u(0x4F00_0000), l.u(0x7F80_0000));
            let mag = l.uop(Op::BitwiseAnd, &[bits, km]);
            let in_range = l.bop(Op::ULessThan, &[mag, klim]);
            let neg = l.bop(Op::INotEqual, &[bits, mag]);
            let (kmin, kmax) = (l.u(0x8000_0000), l.u(0x7FFF_FFFF));
            let bound = l.select_u(neg, kmin, kmax);
            let e = l.uop(Op::BitwiseAnd, &[bits, ke]);
            let z = l.u(0);
            let norm = l.bop(Op::INotEqual, &[e, z]);
            let keep = l.bop(Op::LogicalAnd, &[in_range, norm]);
            let safe = l.select_u(keep, bits, z);
            let sf = l.tof(safe);
            let mut fl = l.ext(l.t.float, Glsl::Floor, &[sf]);
            if name == "v_cvt_rpi_i32_f32" {
                let frac = l.fop(Op::FSub, &[sf, fl]);
                let h = l.fk(0.5);
                let ge = l.bop(Op::FOrdGreaterThanEqual, &[frac, h]);
                let one = l.fk(1.0);
                let up = l.fop(Op::FAdd, &[fl, one]);
                fl = l.op(Op::Select, l.t.float, &[ge, up, fl]);
            }
            let sint = l.sint();
            let i = l.op(Op::ConvertFToS, sint, &[fl]);
            let c = l.op(Op::Bitcast, l.t.uint, &[i]);
            let r = l.select_u(in_range, c, bound);
            l.write_v(&w, 0, r)
        }
        "v_cvt_u32_f32" | "v_cvt_i32_f32" => {
            // tools/rdna2spirv.py: the conversion only sees in-range operands; out of range saturates, NaN is 0
            let f = l.src_f(v, 0)?;
            if super::native(super::Native::FloatToInt) {
                // v_cvt_u32/i32_f32 itself saturates and gives 0 for NaN
                let r = if name == "v_cvt_u32_f32" {
                    l.uop(Op::ConvertFToU, &[f])
                } else {
                    let sint = l.sint();
                    let i = l.op(Op::ConvertFToS, sint, &[f]);
                    l.op(Op::Bitcast, l.t.uint, &[i])
                };
                return l.write_v(&w, 0, r);
            }
            let bits = l.tou(f);
            let zero = l.u(0);
            let past_inf = l.u(0x7F80_0001);
            let (in_range, saturated) = if name == "v_cvt_u32_f32" {
                let lim = l.u(0x4F80_0000);
                let in_range = l.bop(Op::ULessThan, &[bits, lim]);
                let positive = l.bop(Op::ULessThan, &[bits, past_inf]);
                let m = l.u(u32::MAX);
                (in_range, l.select_u(positive, m, zero))
            } else {
                let k = l.u(0x7FFF_FFFF);
                let mag = l.uop(Op::BitwiseAnd, &[bits, k]);
                let lim = l.u(0x4F00_0000);
                let in_range = l.bop(Op::ULessThan, &[mag, lim]);
                let negative = l.bop(Op::INotEqual, &[bits, mag]);
                let not_nan = l.bop(Op::ULessThan, &[mag, past_inf]);
                let (kmin, kmax) = (l.u(0x8000_0000), l.u(0x7FFF_FFFF));
                let bound = l.select_u(negative, kmin, kmax);
                (in_range, l.select_u(not_nan, bound, zero))
            };
            let safe = l.select_u(in_range, bits, zero);
            let x = l.tof(safe);
            let conv = l.uop(
                if name == "v_cvt_u32_f32" {
                    Op::ConvertFToU
                } else {
                    Op::ConvertFToS
                },
                &[x],
            );
            let r = l.select_u(in_range, conv, saturated);
            l.write_v(&w, 0, r)
        }
        "v_add_nc_u32" | "v_add_u32" => u2(l, Op::IAdd, false),
        "v_sub_nc_u32" | "v_sub_u32" => u2(l, Op::ISub, false),
        "v_subrev_nc_u32" | "v_subrev_u32" => u2(l, Op::ISub, true),
        "v_and_b32" => u2(l, Op::BitwiseAnd, false),
        "v_or_b32" => u2(l, Op::BitwiseOr, false),
        "v_xor_b32" => u2(l, Op::BitwiseXor, false),
        "v_xnor_b32" => {
            let (a, b) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
            let x = l.uop(Op::BitwiseXor, &[a, b]);
            let r = l.uop(Op::Not, &[x]);
            l.write_v(&w, 0, r)
        }
        "v_not_b32" => {
            let a = l.src_u(v, 0)?;
            let r = l.uop(Op::Not, &[a]);
            l.write_v(&w, 0, r)
        }
        "v_bfrev_b32" => {
            let a = l.src_u(v, 0)?;
            let r = l.uop(Op::BitReverse, &[a]);
            l.write_v(&w, 0, r)
        }
        "v_bcnt_u32_b32" => {
            let (a, b) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
            let n = l.uop(Op::BitCount, &[a]);
            let r = l.uop(Op::IAdd, &[n, b]);
            l.write_v(&w, 0, r)
        }
        "v_ffbl_b32" => {
            let a = l.src_u(v, 0)?;
            let r = l.ext(l.t.uint, Glsl::FindILsb, &[a]);
            l.write_v(&w, 0, r)
        }
        "v_ffbh_u32" | "v_ffbh_i32" => {
            let a = l.src_u(v, 0)?;
            let signed = name == "v_ffbh_i32";
            let msb = l.ext(
                l.t.uint,
                if signed {
                    Glsl::FindSMsb
                } else {
                    Glsl::FindUMsb
                },
                &[a],
            );
            let k31 = l.u(31);
            let r = l.uop(Op::ISub, &[k31, msb]);
            let m1 = l.u(u32::MAX);
            let none = l.bop(Op::IEqual, &[msb, m1]);
            let r = l.select_u(none, m1, r);
            l.write_v(&w, 0, r)
        }
        "v_lshlrev_b32" => shift_rev(l, Op::ShiftLeftLogical),
        "v_lshrrev_b32" => shift_rev(l, Op::ShiftRightLogical),
        "v_ashrrev_i32" => shift_rev(l, Op::ShiftRightArithmetic),
        "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => {
            let s = l.src_u(v, 0)?;
            let o = v.src.get(1).ok_or(())?;
            let (lo, hi) = (l.word(o, 0)?, l.word(o, 1)?);
            let x = join64(l, lo, hi);
            let k63 = l.u(63);
            let s = l.uop(Op::BitwiseAnd, &[s, k63]);
            let opc = match name {
                "v_lshlrev_b64" => Op::ShiftLeftLogical,
                "v_lshrrev_b64" => Op::ShiftRightLogical,
                _ => Op::ShiftRightArithmetic,
            };
            let r = l.op(opc, l.t.ulong, &[x, s]);
            let (rl, rh) = split64(l, r);
            l.write_v(&w, 0, rl)?;
            l.write_v(&w, 1, rh)
        }
        "v_lshl_add_u32" | "v_add_lshl_u32" | "v_lshl_or_b32" | "v_and_or_b32" | "v_or3_b32"
        | "v_xad_u32" | "v_add3_u32" | "v_xor3_b32" => {
            let (a, b, c) = (l.src_u(v, 0)?, l.src_u(v, 1)?, l.src_u(v, 2)?);
            let k31 = l.u(31);
            let r = match name {
                "v_lshl_add_u32" => {
                    let b = l.uop(Op::BitwiseAnd, &[b, k31]);
                    let t = l.uop(Op::ShiftLeftLogical, &[a, b]);
                    l.uop(Op::IAdd, &[t, c])
                }
                "v_add_lshl_u32" => {
                    let t = l.uop(Op::IAdd, &[a, b]);
                    let c = l.uop(Op::BitwiseAnd, &[c, k31]);
                    l.uop(Op::ShiftLeftLogical, &[t, c])
                }
                "v_lshl_or_b32" => {
                    let b = l.uop(Op::BitwiseAnd, &[b, k31]);
                    let t = l.uop(Op::ShiftLeftLogical, &[a, b]);
                    l.uop(Op::BitwiseOr, &[t, c])
                }
                "v_and_or_b32" => {
                    let t = l.uop(Op::BitwiseAnd, &[a, b]);
                    l.uop(Op::BitwiseOr, &[t, c])
                }
                "v_or3_b32" => {
                    let t = l.uop(Op::BitwiseOr, &[a, b]);
                    l.uop(Op::BitwiseOr, &[t, c])
                }
                "v_xor3_b32" => {
                    let t = l.uop(Op::BitwiseXor, &[a, b]);
                    l.uop(Op::BitwiseXor, &[t, c])
                }
                "v_xad_u32" => {
                    let t = l.uop(Op::BitwiseXor, &[a, b]);
                    l.uop(Op::IAdd, &[t, c])
                }
                _ => {
                    let t = l.uop(Op::IAdd, &[a, b]);
                    l.uop(Op::IAdd, &[t, c])
                }
            };
            l.write_v(&w, 0, r)
        }
        "v_bfe_u32" | "v_bfe_i32" => {
            let (a, b, c) = (l.src_u(v, 0)?, l.src_u(v, 1)?, l.src_u(v, 2)?);
            let k31 = l.u(31);
            let off = l.uop(Op::BitwiseAnd, &[b, k31]);
            let width = l.uop(Op::BitwiseAnd, &[c, k31]);
            let r = bfe(l, a, off, width, name == "v_bfe_i32");
            l.write_v(&w, 0, r)
        }
        "v_bfi_b32" => {
            let (a, b, c) = (l.src_u(v, 0)?, l.src_u(v, 1)?, l.src_u(v, 2)?);
            let t = l.uop(Op::BitwiseAnd, &[a, b]);
            let na = l.uop(Op::Not, &[a]);
            let e = l.uop(Op::BitwiseAnd, &[na, c]);
            let r = l.uop(Op::BitwiseOr, &[t, e]);
            l.write_v(&w, 0, r)
        }
        "v_perm_b32" => {
            // selector byte: 0-7 a byte of {src0, src1}, 8-11 a 16-bit half's sign, 12 zero, 13+ 0xff
            let (a, b, c) = (l.src_u(v, 0)?, l.src_u(v, 1)?, l.src_u(v, 2)?);
            let x = join64(l, b, a);
            let mut out = l.u(0);
            for i in 0..4u32 {
                let (o, k8) = (l.u(8 * i), l.u(8));
                let sb = l.uop(Op::BitFieldUExtract, &[c, o, k8]);
                let k7 = l.u(7);
                let lo3 = l.uop(Op::BitwiseAnd, &[sb, k7]);
                let k3s = l.u(3);
                let sh = l.uop(Op::ShiftLeftLogical, &[lo3, k3s]);
                let pick = l.op(Op::ShiftRightLogical, l.t.ulong, &[x, sh]);
                let pick = l.uop(Op::UConvert, &[pick]);
                let k3 = l.u(3);
                let half = l.uop(Op::BitwiseAnd, &[sb, k3]);
                let (k4, k15) = (l.u(4), l.u(15));
                let bit = l.uop(Op::ShiftLeftLogical, &[half, k4]);
                let bit = l.uop(Op::IAdd, &[bit, k15]);
                let sign = l.op(Op::ShiftRightLogical, l.t.ulong, &[x, bit]);
                let sign = l.uop(Op::UConvert, &[sign]);
                let (one, ff, z) = (l.u(1), l.u(0xff), l.u(0));
                let sign = l.uop(Op::BitwiseAnd, &[sign, one]);
                let sign = l.uop(Op::IMul, &[sign, ff]);
                let k13 = l.u(13);
                let big = l.bop(Op::UGreaterThanEqual, &[sb, k13]);
                let fixed = l.op(Op::Select, l.t.uint, &[big, ff, z]);
                let kfc = l.u(0xfc);
                let hi = l.uop(Op::BitwiseAnd, &[sb, kfc]);
                let is_sign = l.bop(Op::IEqual, &[hi, k8]);
                let fixed = l.op(Op::Select, l.t.uint, &[is_sign, sign, fixed]);
                let byte = l.bop(Op::ULessThan, &[sb, k8]);
                let val = l.op(Op::Select, l.t.uint, &[byte, pick, fixed]);
                let val = l.uop(Op::BitwiseAnd, &[val, ff]);
                let val = l.uop(Op::ShiftLeftLogical, &[val, o]);
                out = l.uop(Op::BitwiseOr, &[out, val]);
            }
            l.write_v(&w, 0, out)
        }
        "v_bfm_b32" => {
            let (a, b) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
            let r = bfm(l, a, b);
            l.write_v(&w, 0, r)
        }
        "v_alignbit_b32" | "v_alignbyte_b32" => {
            let (a, b, c) = (l.src_u(v, 0)?, l.src_u(v, 1)?, l.src_u(v, 2)?);
            let x = join64(l, b, a);
            let s = if name == "v_alignbit_b32" {
                let k31 = l.u(31);
                l.uop(Op::BitwiseAnd, &[c, k31])
            } else {
                let k3 = l.u(3);
                let t = l.uop(Op::BitwiseAnd, &[c, k3]);
                let k3s = l.u(3);
                l.uop(Op::ShiftLeftLogical, &[t, k3s])
            };
            let r = l.op(Op::ShiftRightLogical, l.t.ulong, &[x, s]);
            let r = l.uop(Op::UConvert, &[r]);
            l.write_v(&w, 0, r)
        }
        "v_mul_lo_u32" | "v_mul_lo_i32" => u2(l, Op::IMul, false),
        "v_mul_hi_u32" | "v_mul_hi_i32" => {
            let (a, b) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
            let r = mul_hi(l, a, b, name == "v_mul_hi_i32");
            l.write_v(&w, 0, r)
        }
        "v_mul_u32_u24" | "v_mul_i32_i24" | "v_mul_hi_u32_u24" | "v_mul_hi_i32_i24"
        | "v_mad_u32_u24" | "v_mad_i32_i24" => {
            let (a, b) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
            let signed = name.contains("i24");
            let (z, k24) = (l.u(0), l.u(24));
            let ext = if signed {
                Op::BitFieldSExtract
            } else {
                Op::BitFieldUExtract
            };
            let a = l.uop(ext, &[a, z, k24]);
            let b = l.uop(ext, &[b, z, k24]);
            let r = if name.contains("_hi_") {
                mul_hi(l, a, b, signed)
            } else {
                l.uop(Op::IMul, &[a, b])
            };
            let r = if name.starts_with("v_mad") {
                let c = l.src_u(v, 2)?;
                l.uop(Op::IAdd, &[r, c])
            } else {
                r
            };
            l.write_v(&w, 0, r)
        }
        "v_max_u32" => gl2u(l, Glsl::UMax),
        "v_max_i32" => gl2u(l, Glsl::SMax),
        "v_min_u32" => gl2u(l, Glsl::UMin),
        "v_min_i32" => gl2u(l, Glsl::SMin),
        "v_max3_u32" => gl3u(l, Glsl::UMax),
        "v_max3_i32" => gl3u(l, Glsl::SMax),
        "v_min3_u32" => gl3u(l, Glsl::UMin),
        "v_min3_i32" => gl3u(l, Glsl::SMin),
        "v_med3_u32" | "v_med3_i32" => {
            let (a, b, c) = (l.src_u(v, 0)?, l.src_u(v, 1)?, l.src_u(v, 2)?);
            let (mn, mx) = if name == "v_med3_u32" {
                (Glsl::UMin, Glsl::UMax)
            } else {
                (Glsl::SMin, Glsl::SMax)
            };
            let lo = l.ext(l.t.uint, mn, &[a, b]);
            let hi = l.ext(l.t.uint, mx, &[a, b]);
            let m = l.ext(l.t.uint, mn, &[hi, c]);
            let r = l.ext(l.t.uint, mx, &[lo, m]);
            l.write_v(&w, 0, r)
        }
        // S2 + the sum of |S0 - S1| over bytes, halves or the dword (sad_hi: the byte sum << 16), wrapping; msad
        // skips the bytes where S1's is 0
        "v_sad_u8" | "v_sad_hi_u8" | "v_sad_u16" | "v_sad_u32" | "v_msad_u8" => {
            if v.clamp {
                return Err(());
            }
            let (a, b, c) = (l.src_u(v, 0)?, l.src_u(v, 1)?, l.src_u(v, 2)?);
            let width = match name {
                "v_sad_u16" => 16,
                "v_sad_u32" => 32,
                _ => 8,
            };
            let mut total = l.u(0);
            for off in (0..32).step_by(width as usize) {
                let (x, y) = if width == 32 {
                    (a, b)
                } else {
                    let (o, kw) = (l.u(off), l.u(width));
                    (
                        l.uop(Op::BitFieldUExtract, &[a, o, kw]),
                        l.uop(Op::BitFieldUExtract, &[b, o, kw]),
                    )
                };
                let hi = l.ext(l.t.uint, Glsl::UMax, &[x, y]);
                let lo = l.ext(l.t.uint, Glsl::UMin, &[x, y]);
                let mut d = l.uop(Op::ISub, &[hi, lo]);
                if name == "v_msad_u8" {
                    let nz = l.ne0(y);
                    let z = l.u(0);
                    d = l.select_u(nz, d, z);
                }
                total = l.uop(Op::IAdd, &[total, d]);
            }
            if name == "v_sad_hi_u8" {
                let k16 = l.u(16);
                total = l.uop(Op::ShiftLeftLogical, &[total, k16]);
            }
            let r = l.uop(Op::IAdd, &[total, c]);
            l.write_v(&w, 0, r)
        }
        // per byte, x + y = 2 (x & y) + (x ^ y), the low bits cleared before the shift; an odd sum rounds up where
        // S2's bit is set
        "v_lerp_u8" => {
            if v.clamp {
                return Err(());
            }
            let (x, y, z) = (l.src_u(v, 0)?, l.src_u(v, 1)?, l.src_u(v, 2)?);
            let diff = l.uop(Op::BitwiseXor, &[x, y]);
            let shared = l.uop(Op::BitwiseAnd, &[x, y]);
            let kfe = l.u(0xFEFE_FEFE);
            let even = l.uop(Op::BitwiseAnd, &[diff, kfe]);
            let one = l.u(1);
            let half = l.uop(Op::ShiftRightLogical, &[even, one]);
            let rb = l.uop(Op::BitwiseAnd, &[diff, z]);
            let k01 = l.u(0x0101_0101);
            let round = l.uop(Op::BitwiseAnd, &[rb, k01]);
            let avg = l.uop(Op::IAdd, &[shared, half]);
            let r = l.uop(Op::IAdd, &[avg, round]);
            l.write_v(&w, 0, r)
        }
        "v_cvt_pk_u16_u32" | "v_cvt_pk_i16_i32" => {
            let signed = name == "v_cvt_pk_i16_i32";
            let mut halves = [0; 2];
            for (k, h) in halves.iter_mut().enumerate() {
                let x = l.src_u(v, k)?;
                let km = l.u(0xFFFF);
                *h = if signed {
                    let (lo, hi) = (l.u(0xFFFF_8000), l.u(0x7FFF));
                    let c = l.ext(l.t.uint, Glsl::SClamp, &[x, lo, hi]);
                    l.uop(Op::BitwiseAnd, &[c, km])
                } else {
                    l.ext(l.t.uint, Glsl::UMin, &[x, km])
                };
            }
            let k16 = l.u(16);
            let hi = l.uop(Op::ShiftLeftLogical, &[halves[1], k16]);
            let r = l.uop(Op::BitwiseOr, &[halves[0], hi]);
            l.write_v(&w, 0, r)
        }
        // norm16 of each f32: NaN 0, clamped to [-1, 1] or [0, 1], times 32767 or 65535, the exact product rounded
        // once (a tie of the f32 product goes by the sign of its Fma error); VOP3 clamp is a no-op (gfx1036)
        "v_cvt_pknorm_i16_f32" | "v_cvt_pknorm_u16_f32" => {
            let snorm = name == "v_cvt_pknorm_i16_f32";
            let mut halves = [0; 2];
            for (k, h) in halves.iter_mut().enumerate() {
                let f = l.src_f(v, k)?;
                let nan = l.bop(Op::IsNan, &[f]);
                let z = l.fk(0.0);
                let f = l.op(Op::Select, l.t.float, &[nan, z, f]);
                let (lo, one) = (l.fk(if snorm { -1.0 } else { 0.0 }), l.fk(1.0));
                let c = l.ext(l.t.float, Glsl::FClamp, &[f, lo, one]);
                let scale = l.fk(if snorm { 32767.0 } else { 65535.0 });
                let m = l.fop(Op::FMul, &[c, scale]);
                let re = l.ext(l.t.float, Glsl::RoundEven, &[m]);
                let nm = l.fop(Op::FNegate, &[m]);
                let e = l.fma(c, scale, nm);
                let fl = l.ext(l.t.float, Glsl::Floor, &[m]);
                let fr = l.fop(Op::FSub, &[m, fl]);
                let khalf = l.fk(0.5);
                let tie = l.bop(Op::FOrdEqual, &[fr, khalf]);
                let epos = l.bop(Op::FOrdGreaterThan, &[e, z]);
                let eneg = l.bop(Op::FOrdLessThan, &[e, z]);
                let up = l.fop(Op::FAdd, &[fl, one]);
                let pick = l.op(Op::Select, l.t.float, &[epos, up, re]);
                let adj = l.op(Op::Select, l.t.float, &[eneg, fl, pick]);
                let rr = l.op(Op::Select, l.t.float, &[tie, adj, re]);
                let i = if snorm {
                    let si = l.m.int(32, true);
                    let x = l.op(Op::ConvertFToS, si, &[rr]);
                    l.op(Op::Bitcast, l.t.uint, &[x])
                } else {
                    l.op(Op::ConvertFToU, l.t.uint, &[rr])
                };
                let km = l.u(0xFFFF);
                *h = l.uop(Op::BitwiseAnd, &[i, km]);
            }
            let k16 = l.u(16);
            let hi = l.uop(Op::ShiftLeftLogical, &[halves[1], k16]);
            let r = l.uop(Op::BitwiseOr, &[halves[0], hi]);
            l.write_v(&w, 0, r)
        }
        // {sdst, D pair} = S0 * S1 + S2 as 65 bits: sdst gets bit 64 (the carry for u64, the exact sum's sign for i64);
        // a 32-bit literal or inline constant S2 is sign-extended
        "v_mad_u64_u32" | "v_mad_i64_i32" => {
            if v.clamp {
                return Err(());
            }
            let signed = name == "v_mad_i64_i32";
            let (x, y) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
            let o2 = *v.src.get(2).ok_or(())?;
            let c_lo = l.word(&o2, 0)?;
            let c_hi = match o2 {
                Operand::Literal(k) => l.u(if (k as i32) < 0 { u32::MAX } else { 0 }),
                _ => l.word(&o2, 1)?,
            };
            let wide = l.t.ulong;
            let (x64, y64) = if signed {
                (
                    l.op(Op::SConvert, wide, &[x]),
                    l.op(Op::SConvert, wide, &[y]),
                )
            } else {
                (
                    l.op(Op::UConvert, wide, &[x]),
                    l.op(Op::UConvert, wide, &[y]),
                )
            };
            let p = l.op(Op::IMul, wide, &[x64, y64]);
            let c = join64(l, c_lo, c_hi);
            let r = l.op(Op::IAdd, wide, &[p, c]);
            let (r_lo, r_hi) = split64(l, r);
            let k31 = l.u(31);
            let bit64 = if signed {
                let (_, p_hi) = split64(l, p);
                let sp = l.uop(Op::ShiftRightLogical, &[p_hi, k31]);
                let sc = l.uop(Op::ShiftRightLogical, &[c_hi, k31]);
                let sr = l.uop(Op::ShiftRightLogical, &[r_hi, k31]);
                let same = l.bop(Op::IEqual, &[sp, sc]);
                let neg = l.select_u(same, sp, sr);
                l.ne0(neg)
            } else {
                // the unsigned sum wrapped: r < p
                l.bop(Op::ULessThan, &[r, p])
            };
            l.write_mask_after(inst, &w, v.carry, bit64, |l| {
                l.write_v(&w, 0, r_lo)?;
                l.write_v(&w, 1, r_hi)
            })
        }
        "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32"
        | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" | "v_addc_co_u32" | "v_subb_co_u32"
        | "v_subbrev_co_u32" => {
            let (a, b) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
            let rev = name.contains("rev");
            let (a, b) = if rev { (b, a) } else { (a, b) };
            let add = name.starts_with("v_add");
            let wide = l.t.ulong;
            let (a64, b64) = (
                l.op(Op::UConvert, wide, &[a]),
                l.op(Op::UConvert, wide, &[b]),
            );
            let mut r = l.op(if add { Op::IAdd } else { Op::ISub }, wide, &[a64, b64]);
            if name.contains("_ci_") || name.contains("addc") || name.contains("subb") {
                let c = l.mask_src(inst, v.src.get(2).ok_or(())?)?;
                let c = l.b2u(c);
                let c64 = l.op(Op::UConvert, wide, &[c]);
                r = l.op(if add { Op::IAdd } else { Op::ISub }, wide, &[r, c64]);
            }
            let (lo, hi) = split64(l, r);
            let carry = l.ne0(hi);
            // clamp saturates D on the carry or borrow, which still goes to sdst (gfx1035/gfx1036)
            let lo = if v.clamp {
                let sat = l.u(if add { u32::MAX } else { 0 });
                l.select_u(carry, sat, lo)
            } else {
                lo
            };
            // the carry mask's ballot before any write: an emulated exchange replays the instruction (emulate.rs)
            l.write_mask_after(inst, &w, v.carry, carry, |l| l.write_v(&w, 0, lo))
        }
        "v_cubema_f32" | "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" => {
            // tools/rdna2spirv.py: major axis Z if |z| >= |x|, |y|, else Y if |y| >= |x|, else X; faces +X0 -X1 +Y2
            // -Y3 +Z4 -Z5; cubema is twice the signed major coordinate, +0 for a zero one (measured on gfx1036)
            let (x, y, z) = (l.src_f(v, 0)?, l.src_f(v, 1)?, l.src_f(v, 2)?);
            let fl = l.t.float;
            let (ax, ay, az) = (
                l.ext(fl, Glsl::FAbs, &[x]),
                l.ext(fl, Glsl::FAbs, &[y]),
                l.ext(fl, Glsl::FAbs, &[z]),
            );
            let zx = l.bop(Op::FOrdGreaterThanEqual, &[az, ax]);
            let zy = l.bop(Op::FOrdGreaterThanEqual, &[az, ay]);
            let zmaj = l.bop(Op::LogicalAnd, &[zx, zy]);
            let yx = l.bop(Op::FOrdGreaterThanEqual, &[ay, ax]);
            let nz = l.bop(Op::LogicalNot, &[zmaj]);
            let ymaj = l.bop(Op::LogicalAnd, &[nz, yx]);
            let sel = |l: &mut Lower, c: Id, a: Id, b: Id| l.op(Op::Select, l.t.float, &[c, a, b]);
            let pick = |l: &mut Lower, zv: Id, yv: Id, xv: Id| {
                let t = sel(l, ymaj, yv, xv);
                sel(l, zmaj, zv, t)
            };
            let z0 = l.fk(0.0);
            let lt0 = |l: &mut Lower, a: Id| l.bop(Op::FOrdLessThan, &[a, z0]);
            let (xn, yn, zn) = (lt0(l, x), lt0(l, y), lt0(l, z));
            let neg = |l: &mut Lower, a: Id| l.fop(Op::FNegate, &[a]);
            let r = match name {
                "v_cubema_f32" => {
                    let m = pick(l, z, y, x);
                    let is_z = l.bop(Op::FOrdEqual, &[m, z0]);
                    let two = l.fk(2.0);
                    let m2 = l.fop(Op::FMul, &[m, two]);
                    sel(l, is_z, z0, m2)
                }
                "v_cubeid_f32" => {
                    let k: Vec<Id> = (0..6).map(|i| l.fk(i as f32)).collect();
                    let fz = sel(l, zn, k[5], k[4]);
                    let fy = sel(l, yn, k[3], k[2]);
                    let fx = sel(l, xn, k[1], k[0]);
                    pick(l, fz, fy, fx)
                }
                "v_cubesc_f32" => {
                    let (nx, nzz) = (neg(l, x), neg(l, z));
                    let sz = sel(l, zn, nx, x);
                    let sx = sel(l, xn, z, nzz);
                    pick(l, sz, x, sx)
                }
                _ => {
                    let (ny, nzz) = (neg(l, y), neg(l, z));
                    let ty = sel(l, yn, nzz, z);
                    pick(l, ny, ty, ny)
                }
            };
            let r = l.out_f(v, r);
            l.write_v(&w, 0, r)
        }
        "v_readfirstlane_b32" => {
            let x = l.src_u(v, 0)?;
            // A waterfall loop's read (ir::waterfalls): each lane takes its own value
            if matches!(v.dst, Some(Operand::Scalar { code, .. }) if lane_scalar(code)) {
                return l.write_dst(v.dst, 0, x);
            }
            // The first lane in EXEC: the first where the guard holds
            let r = match guard {
                None => l.broadcast_first(x),
                Some(g) => {
                    let on = l.guard_on(g);
                    let (lo, hi) = l.ballot(on);
                    let first = l.lowest_lane(lo, hi);
                    l.broadcast(x, first)
                }
            };
            l.write_dst(v.dst, 0, r)
        }
        "v_permlane16_b32" | "v_permlanex16_b32" => {
            // Lane l reads lane sel[l & 15] of its own 16-lane row (x16: the other row of its 32-lane half), the
            // selectors of lanes 0-7 in src1 and 8-15 in src2; op_sel is FI and BOUND_CTRL (measured on RDNA2)
            let (x, s1, s2) = (l.src_u(v, 0)?, l.src_u(v, 1)?, l.src_u(v, 2)?);
            let lane = l.lane_index();
            let k15 = l.u(15);
            let within = l.uop(Op::BitwiseAnd, &[lane, k15]);
            let k8 = l.u(8);
            let hi8 = l.bop(Op::UGreaterThanEqual, &[within, k8]);
            let k7 = l.u(7);
            let w7 = l.uop(Op::BitwiseAnd, &[within, k7]);
            let k4 = l.u(4);
            let sh = l.uop(Op::IMul, &[w7, k4]);
            let n1 = l.uop(Op::BitFieldUExtract, &[s1, sh, k4]);
            let n2 = l.uop(Op::BitFieldUExtract, &[s2, sh, k4]);
            let nib = l.select_u(hi8, n2, n1);
            let kf0 = l.u(0xFFFF_FFF0);
            let mut row = l.uop(Op::BitwiseAnd, &[lane, kf0]);
            if name == "v_permlanex16_b32" {
                let k16 = l.u(16);
                row = l.uop(Op::BitwiseXor, &[row, k16]);
            }
            let src = l.uop(Op::BitwiseOr, &[row, nib]);
            let (fi, bc) = (v.opsel & 1 != 0, v.opsel & 2 != 0);
            let lanes = match (l.m.constant_value(s1), l.m.constant_value(s2)) {
                (Some(a), Some(b)) => Some(std::array::from_fn(|i| {
                    let i = i as u32;
                    let sel = if i & 8 != 0 { b } else { a };
                    let row = if name == "v_permlanex16_b32" {
                        (i & 16) ^ 16
                    } else {
                        i & 16
                    };
                    row | ((sel >> ((i & 7) * 4)) & 15)
                })),
                _ => None,
            };
            let (val, ok) = l.cross_read_lanes(x, src, lanes, fi, &w);
            let z = l.u(0);
            let val = if bc { l.select_u(ok, val, z) } else { val };
            let wr = if bc { l.bk(true) } else { ok };
            l.dpp_write = Some(wr);
            let r = l.write_v(&w, 0, val);
            l.dpp_write = None;
            r
        }
        _ => Err(()),
    }
}

fn vcmp(l: &mut Lower, inst: &Inst, name: &str, w: &V) -> R {
    let v = w.v;
    let rest = name
        .trim_start_matches("v_cmpx_")
        .trim_start_matches("v_cmp_");
    let (rel, ty) = rest.rsplit_once('_').ok_or(())?;
    let bit = match ty {
        "f32" => {
            let (a, b) = (l.src_f(v, 0)?, l.src_f(v, 1)?);
            float_compare(l, rel, a, b)?
        }
        "u32" | "i32" => {
            let (a, b) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
            int_compare(l, rel, ty == "i32", a, b)?
        }
        "f64" => {
            let (a, b) = (l.src_f64(v, 0)?, l.src_f64(v, 1)?);
            float_compare(l, rel, a, b)?
        }
        "u64" | "i64" => {
            let mut x = [0; 2];
            for (k, slot) in x.iter_mut().enumerate() {
                let o = v.src.get(k).ok_or(())?;
                let (lo, hi) = (l.word(o, 0)?, l.word(o, 1)?);
                *slot = join64(l, lo, hi);
            }
            int_compare(l, rel, ty == "i64", x[0], x[1])?
        }
        _ => return Err(()),
    };
    let dst = if name.starts_with("v_cmpx_") {
        Some(Operand::Scalar {
            code: EXEC,
            dwords: 1,
        })
    } else {
        v.dst
    };
    l.write_mask(inst, w, dst, bit)
}

pub(super) fn float_compare(l: &mut Lower, rel: &str, a: Id, b: Id) -> R<Id> {
    let opc = match rel {
        "f" => return Ok(l.bk(false)),
        "tru" => return Ok(l.bk(true)),
        "o" | "u" => {
            let (na, nb) = (l.bop(Op::IsNan, &[a]), l.bop(Op::IsNan, &[b]));
            let u = l.bop(Op::LogicalOr, &[na, nb]);
            return Ok(if rel == "u" {
                u
            } else {
                l.bop(Op::LogicalNot, &[u])
            });
        }
        "lt" => Op::FOrdLessThan,
        "eq" => Op::FOrdEqual,
        "le" => Op::FOrdLessThanEqual,
        "gt" => Op::FOrdGreaterThan,
        "lg" => Op::FOrdNotEqual,
        "ge" => Op::FOrdGreaterThanEqual,
        "nge" => Op::FUnordLessThan,
        "nlg" => Op::FUnordEqual,
        "ngt" => Op::FUnordLessThanEqual,
        "nle" => Op::FUnordGreaterThan,
        "neq" => Op::FUnordNotEqual,
        "nlt" => Op::FUnordGreaterThanEqual,
        _ => return Err(()),
    };
    Ok(l.bop(opc, &[a, b]))
}

pub(super) fn int_compare(l: &mut Lower, rel: &str, signed: bool, a: Id, b: Id) -> R<Id> {
    let opc = match (rel, signed) {
        ("f", _) => return Ok(l.bk(false)),
        ("t", _) => return Ok(l.bk(true)),
        ("eq", _) => Op::IEqual,
        ("ne" | "lg", _) => Op::INotEqual,
        ("lt", false) => Op::ULessThan,
        ("lt", true) => Op::SLessThan,
        ("le", false) => Op::ULessThanEqual,
        ("le", true) => Op::SLessThanEqual,
        ("gt", false) => Op::UGreaterThan,
        ("gt", true) => Op::SGreaterThan,
        ("ge", false) => Op::UGreaterThanEqual,
        ("ge", true) => Op::SGreaterThanEqual,
        _ => return Err(()),
    };
    Ok(l.bop(opc, &[a, b]))
}

impl Lower<'_> {
    // The lowest lane set in a lane mask; lane 0 for none, as v_readfirstlane reads with EXEC = 0
    pub(super) fn lowest_lane(&mut self, lo: Id, hi: Id) -> Id {
        let l0 = self.ext(self.t.uint, Glsl::FindILsb, &[lo]);
        let zero = self.u(0);
        let has_lo = self.ne0(lo);
        if hi == zero {
            return self.select_u(has_lo, l0, zero);
        }
        let h0 = self.ext(self.t.uint, Glsl::FindILsb, &[hi]);
        let k32 = self.u(32);
        let h32 = self.uop(Op::IAdd, &[h0, k32]);
        let has_hi = self.ne0(hi);
        let from_hi = self.select_u(has_hi, h32, zero);
        self.select_u(has_lo, l0, from_hi)
    }

    pub(super) fn cross_read_guard(
        &mut self,
        x: Id,
        src: Id,
        fi: bool,
        guard: Option<Bool>,
    ) -> (Id, Id) {
        let on = match guard {
            _ if fi => self.bk(true),
            Some(g) => self.guard_on(g),
            None => self.bk(true),
        };
        let (lo, hi) = self.ballot(on);
        let ok = self.lane_bit_at(lo, hi, src);
        let me = self.lane_index();
        let safe = self.select_u(ok, src, me);
        let val = self.shuffle(self.t.uint, x, safe);
        (val, ok)
    }

    /// cross_read with the source lane a compile-time pattern too: `lanes` gives each lane of a 32-lane group its
    /// source (bit 5 kept), and a bitwise pattern reads through lane_pattern instead of a shuffle by index
    fn cross_read_lanes(
        &mut self,
        x: Id,
        src: Id,
        lanes: Option<[u32; 32]>,
        fi: bool,
        w: &V,
    ) -> (Id, Id) {
        self.cross_read_lanes_guard(x, src, lanes, fi, w.guard)
    }

    pub(super) fn cross_read_lanes_guard(
        &mut self,
        x: Id,
        src: Id,
        lanes: Option<[u32; 32]>,
        fi: bool,
        guard: Option<Bool>,
    ) -> (Id, Id) {
        let pattern = lanes
            .and_then(|t| bitwise_pattern(&t))
            .filter(|_| self.emu.is_none() && super::native(super::Native::LanePattern));
        let Some(p) = pattern else {
            return self.cross_read_guard(x, src, fi, guard);
        };
        let on = match guard {
            _ if fi => self.bk(true),
            Some(g) => self.guard_on(g),
            None => self.bk(true),
        };
        let (lo, hi) = self.ballot(on);
        let ok = self.lane_bit_at(lo, hi, src);
        let val = self.lane_pattern(x, p);
        (val, ok)
    }

    pub(super) fn lane_bit_at(&mut self, lo: Id, hi: Id, lane: Id) -> Id {
        let k32 = self.u(32);
        let low = self.bop(Op::ULessThan, &[lane, k32]);
        let word = self.select_u(low, lo, hi);
        let k31 = self.u(31);
        let sh = self.uop(Op::BitwiseAnd, &[lane, k31]);
        let t = self.uop(Op::ShiftRightLogical, &[word, sh]);
        let one = self.u(1);
        let b = self.uop(Op::BitwiseAnd, &[t, one]);
        self.ne0(b)
    }
}

// The source of each lane of a 32-lane group under a DPP control, when every lane's source is in its row (the row
// shifts, whose ends read nothing, are left to the shuffle)
fn dpp_lanes(d: victory_shader::gfx10::Dpp) -> Option<[u32; 32]> {
    use victory_shader::gfx10::Dpp;
    let f = |i: u32| -> Option<u32> {
        let (row, pos) = (i & !15, i & 15);
        Some(match d {
            Dpp::Lanes { sel, .. } => (i & !7) | ((sel >> ((i & 7) * 3)) & 7),
            Dpp::Row { ctrl, .. } => {
                let n = u32::from(ctrl & 15);
                match ctrl {
                    0..=0xFF => (i & !3) | ((u32::from(ctrl) >> ((i & 3) * 2)) & 3),
                    0x121..=0x12F => row | (pos.wrapping_sub(n) & 15),
                    0x140 => i ^ 15,
                    0x141 => i ^ 7,
                    0x150..=0x15F => row | n,
                    0x160..=0x16F => i ^ n,
                    _ => return None,
                }
            }
        })
    };
    let mut t = [0u32; 32];
    for (i, s) in t.iter_mut().enumerate() {
        *s = f(i as u32)?;
    }
    Some(t)
}

// (and, or, xor) with ((i & and) | or) ^ xor == lanes[i] for every lane i of a 32-lane group: each bit of the source
// a function of the same bit of the lane alone (kept, flipped or constant); None otherwise (a rotate)
fn bitwise_pattern(lanes: &[u32; 32]) -> Option<(u32, u32, u32)> {
    let (mut and, mut xor) = (0u32, 0u32);
    for b in 0..5 {
        let bit = |i: usize| (lanes[i] >> b) & 1;
        let (mut from0, mut from1) = (None, None);
        for i in 0..32 {
            let slot = if (i >> b) & 1 == 0 {
                &mut from0
            } else {
                &mut from1
            };
            match *slot {
                None => *slot = Some(bit(i)),
                Some(v) if v != bit(i) => return None,
                _ => {}
            }
        }
        match (from0?, from1?) {
            (0, 1) => and |= 1 << b,
            (1, 0) => {
                and |= 1 << b;
                xor |= 1 << b
            }
            (c, _) => xor |= c << b,
        }
    }
    Some((and, 0, xor))
}

// DPP outside whole-wave sections: source 0 comes from the lane the control picks (VIctory wave.rs dpp_lane); a lane
// whose source is outside its row or gives nothing reads 0 with BOUND_CTRL, else keeps its old value, and lanes
// row_mask and bank_mask turn off write nothing
fn valu_dpp(l: &mut Lower, inst: &Inst, name: &str, v: &Valu, guard: Option<Bool>) -> R {
    use victory_shader::gfx10::Dpp;
    // A compare writes its lane's mask bit, which the DPP write mask does not gate: taken where every lane writes,
    // full row and bank masks with bound_ctrl, or DPP8 (tools/rdna2spirv.py)
    let compare = name.starts_with("v_cmp");
    if compare {
        let every = match v.dpp.ok_or(())? {
            Dpp::Lanes { .. } => true,
            Dpp::Row {
                row_mask,
                bank_mask,
                bound_ctrl,
                ..
            } => row_mask == 0xF && bank_mask == 0xF && bound_ctrl,
        };
        if !every {
            return Err(());
        }
    }
    let w = V { v, guard };
    let x = l.word(v.src.first().ok_or(())?, 0)?;
    let lane = l.lane_index();
    let (src, inside, enabled, bound, fi) = match v.dpp.ok_or(())? {
        Dpp::Lanes { sel, fi } => {
            let k7 = l.u(7);
            let pos = l.uop(Op::BitwiseAnd, &[lane, k7]);
            let k3 = l.u(3);
            let sh = l.uop(Op::IMul, &[pos, k3]);
            let ks = l.u(sel);
            let pick = l.uop(Op::BitFieldUExtract, &[ks, sh, k3]);
            let kn = l.u(!7);
            let base = l.uop(Op::BitwiseAnd, &[lane, kn]);
            let src = l.uop(Op::BitwiseOr, &[base, pick]);
            // DPP8 has no bound_ctrl: a source lane off in EXEC reads 0 without FI, as bound_ctrl:1 does
            (src, l.bk(true), l.bk(true), true, fi)
        }
        Dpp::Row {
            ctrl,
            row_mask,
            bank_mask,
            bound_ctrl,
            fi,
        } => {
            let k15 = l.u(15);
            let pos = l.uop(Op::BitwiseAnd, &[lane, k15]);
            let kr = l.u(!15);
            let row = l.uop(Op::BitwiseAnd, &[lane, kr]);
            let kn = l.u(u32::from(ctrl & 15));
            let t = l.bk(true);
            let (src, inside) = match ctrl {
                0..=0xFF => {
                    let k3 = l.u(3);
                    let q = l.uop(Op::BitwiseAnd, &[lane, k3]);
                    let one = l.u(1);
                    let sh = l.uop(Op::ShiftLeftLogical, &[q, one]);
                    let kc = l.u(u32::from(ctrl));
                    let k2 = l.u(2);
                    let pick = l.uop(Op::BitFieldUExtract, &[kc, sh, k2]);
                    let kq = l.u(!3);
                    let base = l.uop(Op::BitwiseAnd, &[lane, kq]);
                    (l.uop(Op::BitwiseOr, &[base, pick]), t)
                }
                0x101..=0x10F => {
                    let src = l.uop(Op::IAdd, &[lane, kn]);
                    let end = l.uop(Op::IAdd, &[pos, kn]);
                    let k16 = l.u(16);
                    (src, l.bop(Op::ULessThan, &[end, k16]))
                }
                0x111..=0x11F => {
                    let src = l.uop(Op::ISub, &[lane, kn]);
                    (src, l.bop(Op::UGreaterThanEqual, &[pos, kn]))
                }
                0x121..=0x12F => {
                    let d = l.uop(Op::ISub, &[pos, kn]);
                    let d = l.uop(Op::BitwiseAnd, &[d, k15]);
                    (l.uop(Op::BitwiseOr, &[row, d]), t)
                }
                0x140 => (l.uop(Op::BitwiseXor, &[lane, k15]), t),
                0x141 => {
                    let k7 = l.u(7);
                    (l.uop(Op::BitwiseXor, &[lane, k7]), t)
                }
                0x150..=0x15F => (l.uop(Op::BitwiseOr, &[row, kn]), t),
                0x160..=0x16F => (l.uop(Op::BitwiseXor, &[lane, kn]), t),
                _ => return Err(()),
            };
            let (k2, k3, k4, one) = (l.u(2), l.u(3), l.u(4), l.u(1));
            let rsel = l.uop(Op::ShiftRightLogical, &[lane, k4]);
            let rsel = l.uop(Op::BitwiseAnd, &[rsel, k3]);
            let bsel = l.uop(Op::ShiftRightLogical, &[lane, k2]);
            let bsel = l.uop(Op::BitwiseAnd, &[bsel, k3]);
            let krm = l.u(u32::from(row_mask));
            let kbm = l.u(u32::from(bank_mask));
            let rb = l.uop(Op::ShiftRightLogical, &[krm, rsel]);
            let rb = l.uop(Op::BitwiseAnd, &[rb, one]);
            let bb = l.uop(Op::ShiftRightLogical, &[kbm, bsel]);
            let bb = l.uop(Op::BitwiseAnd, &[bb, one]);
            let (re, be) = (l.ne0(rb), l.ne0(bb));
            let enabled = l.bop(Op::LogicalAnd, &[re, be]);
            (src, inside, enabled, bound_ctrl, fi)
        }
    };
    let kmax = l.u(if l.wave64 { 63 } else { 31 });
    let src = l.uop(Op::BitwiseAnd, &[src, kmax]);
    let lanes = dpp_lanes(v.dpp.ok_or(())?);
    let (val, ok) = l.cross_read_lanes(x, src, lanes, fi, &w);
    let got = l.bop(Op::LogicalAnd, &[inside, ok]);
    let zero = l.u(0);
    let src0 = l.select_u(got, val, zero);
    let gives = if bound { l.bk(true) } else { got };
    let write = l.bop(Op::LogicalAnd, &[enabled, gives]);
    l.dpp_src0 = Some(src0);
    l.dpp_write = (!compare).then_some(write);
    let r = valu(l, inst, name, v, guard);
    l.dpp_src0 = None;
    l.dpp_write = None;
    r
}

/// f32 denormals flushed in hardware (DenormFlushToZero 32), the game's MODE; RDNA2SPIRV_DENORM32=preserve keeps
/// them and flushes by hand where the instruction flushes whatever MODE says, as before
pub(super) fn ftz32() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RDNA2SPIRV_DENORM32").map_or(true, |v| v != "preserve"))
}
