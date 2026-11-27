use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_shader::structure::Bool;

use super::compute::Lower;
use crate::spirv::builder::Id;
use crate::spirv::enums::{Glsl, MemoryAccess, Op, StorageClass};

type R<T = ()> = Result<T, ()>;

const NULL: u8 = 125;

/// A MUBUF/MTBUF access, tools/rdna2spirv.py buffer_address with every V# field read at run time:
/// idx = idxen ? vindex : lane * ADD_TID_ENABLE, off = (offen ? voffset : 0) + offset (32-bit wrap), swizzled when
/// SWIZZLE_ENABLE and (idxen or ADD_TID_ENABLE), out of range by OOB_SELECT as measured on gfx1036
pub struct Access {
    /// Console VA of the first byte
    pub addr: Id,

    /// Bytes from one dword to the next: 4, or 4 * index_stride in the scratch swizzle
    pub step: Id,
    pub words: [Id; 4],
    idx: Id,
    off64: Id,
    offs64: Id,
    stride64: Id,
    p1: Id,
    p2: Id,
    p3: Id,
    sw3: Id,
    modes: [Id; 3],

    /// The scratch swizzle (SWIZZLE_ENABLE and ADD_TID_ENABLE without idxen), where typed formats over 4 bytes are
    /// suppressed
    scratch: Id,
}

impl Lower<'_> {
    fn access(&mut self, inst: &Inst) -> R<Access> {
        let Fields::Buffer {
            addr,
            rsrc,
            soffset,
            offset,
            offen,
            idxen,
            lds,
            tfe,
            ..
        } = inst.fields.clone()
        else {
            return Err(());
        };
        if lds || tfe {
            return Err(());
        }
        let wide = self.t.ulong;
        let mut d = [0; 4];
        for (k, slot) in d.iter_mut().enumerate() {
            *slot = self.word(&rsrc, k as u8)?;
        }
        let m16 = self.u(0xFFFF);
        let hi = self.uop(Op::BitwiseAnd, &[d[1], m16]);
        let (k16, k14) = (self.u(16), self.u(14));
        let stride = self.uop(Op::BitFieldUExtract, &[d[1], k16, k14]);
        let one = self.u(1);
        let k31 = self.u(31);
        let swz = self.uop(Op::BitFieldUExtract, &[d[1], k31, one]);
        let k23 = self.u(23);
        let tid = self.uop(Op::BitFieldUExtract, &[d[3], k23, one]);
        let soff = match soffset {
            Operand::Scalar { code: NULL, .. } => self.u(0),
            o => self.word(&o, 0)?,
        };
        let vreg = |k: u8| -> R<Reg> {
            match addr {
                Operand::Vector { reg, .. } => Ok(Reg::V(reg + k)),
                _ => Err(()),
            }
        };
        let (idx, swz_u) = if idxen {
            (self.get(vreg(0)?), swz)
        } else {
            let lane = self.lane_index();
            let idx = self.uop(Op::IMul, &[lane, tid]);
            (idx, self.uop(Op::BitwiseAnd, &[swz, tid]))
        };
        let k_off = self.u(u32::from(offset));
        let off = if offen {
            let v = self.get(vreg(u8::from(idxen))?);
            self.uop(Op::IAdd, &[v, k_off])
        } else {
            k_off
        };
        // buffer_offset = (idx >> L * stride + (off & ~3)) << L + (idx & (2^L - 1)) * 4 + (off & 3), L = 0 linear
        let (k21, k2, k3) = (self.u(21), self.u(2), self.u(3));
        let is = self.uop(Op::BitFieldUExtract, &[d[3], k21, k2]);
        let l3 = self.uop(Op::IAdd, &[is, k3]);
        let l = self.uop(Op::IMul, &[l3, swz_u]);
        let m4 = self.u(0xFFFF_FFFC);
        let om4 = self.uop(Op::BitwiseAnd, &[off, m4]);
        let ol = self.uop(Op::BitwiseAnd, &[off, k3]);
        let msb = self.uop(Op::ShiftRightLogical, &[idx, l]);
        let ms = self.uop(Op::IMul, &[msb, stride]);
        let inner = self.uop(Op::IAdd, &[ms, om4]);
        let sh = self.uop(Op::ShiftLeftLogical, &[inner, l]);
        let back = self.uop(Op::ShiftLeftLogical, &[msb, l]);
        let lsb = self.uop(Op::ISub, &[idx, back]);
        let l4 = self.uop(Op::ShiftLeftLogical, &[lsb, k2]);
        let im = self.uop(Op::IAdd, &[sh, l4]);
        let b_off = self.uop(Op::IAdd, &[im, ol]);
        let total = self.uop(Op::IAdd, &[soff, b_off]);
        let k4 = self.u(4);
        let step = if idxen {
            k4
        } else {
            self.uop(Op::ShiftLeftLogical, &[k4, l])
        };
        let ls = self.uop(Op::IMul, &[l, stride]);
        let sw3 = self.ne0(ls);
        let base = {
            let lo = self.op(Op::UConvert, wide, &[d[0]]);
            let hi = self.op(Op::UConvert, wide, &[hi]);
            let k32 = self.ul(32);
            let hi = self.op(Op::ShiftLeftLogical, wide, &[hi, k32]);
            self.op(Op::BitwiseOr, wide, &[hi, lo])
        };
        let t64 = self.op(Op::UConvert, wide, &[total]);
        let addr = self.op(Op::IAdd, wide, &[base, t64]);
        let p1 = self.bop(Op::ULessThan, &[idx, d[2]]);
        let p2 = self.ne0(d[2]);
        let off64 = self.op(Op::UConvert, wide, &[off]);
        let soff64 = self.op(Op::UConvert, wide, &[soff]);
        let nr64 = self.op(Op::UConvert, wide, &[d[2]]);
        let idx64 = self.op(Op::UConvert, wide, &[idx]);
        let idx_s = self.op(Op::IAdd, wide, &[idx64, soff64]);
        let p3 = self.bop(Op::ULessThan, &[idx_s, nr64]);
        let offs64 = self.op(Op::IAdd, wide, &[off64, soff64]);
        let stride64 = self.op(Op::UConvert, wide, &[stride]);
        let k28 = self.u(28);
        let mode = self.uop(Op::BitFieldUExtract, &[d[3], k28, k2]);
        let mut modes = [0; 3];
        for (i, slot) in modes.iter_mut().enumerate() {
            let k = self.u(i as u32 + 1);
            *slot = self.bop(Op::IEqual, &[mode, k]);
        }
        let scratch = if idxen {
            self.bk(false)
        } else {
            self.ne0(swz_u)
        };
        Ok(Access {
            scratch,
            addr,
            step,
            words: d,
            idx,
            off64,
            offs64,
            stride64,
            p1,
            p2,
            p3,
            sw3,
            modes,
        })
    }

    /// Whether an access part ending `end` bytes after the first byte is in range
    fn in_range(&mut self, a: &Access, end: u64) -> Id {
        let k = self.ul(end);
        self.in_range_to(a, k)
    }

    fn in_range_to(&mut self, a: &Access, k: Id) -> Id {
        let wide = self.t.ulong;
        let e0 = self.op(Op::IAdd, wide, &[a.off64, k]);
        let off_ok = self.bop(Op::ULessThanEqual, &[e0, a.stride64]);
        let ok0 = self.bop(Op::LogicalAnd, &[a.p1, off_ok]);
        let e3 = self.op(Op::IAdd, wide, &[a.offs64, k]);
        let nr64 = self.op(Op::UConvert, wide, &[a.words[2]]);
        let raw = self.bop(Op::ULessThanEqual, &[e3, nr64]);
        let swz = self.bop(Op::LogicalAnd, &[a.p3, off_ok]);
        let ok3 = self.m.value(Op::Select, self.t.bool, &[a.sw3, swz, raw]);
        let s1 = self
            .m
            .value(Op::Select, self.t.bool, &[a.modes[0], a.p1, ok0]);
        let s2 = self
            .m
            .value(Op::Select, self.t.bool, &[a.modes[1], a.p2, s1]);
        let _ = a.idx;
        self.m
            .value(Op::Select, self.t.bool, &[a.modes[2], ok3, s2])
    }

    pub(super) fn psb_words(&mut self, va: Id) -> Id {
        let wide = self.t.ulong;
        let hb = self.heap_base();
        let host = self.op(Op::IAdd, wide, &[hb, va]);
        let rt = self.m.runtime_array(self.t.uint, 4);
        let ptr = self.m.pointer(StorageClass::PhysicalStorageBuffer, rt);
        self.op(Op::ConvertUToPtr, ptr, &[host])
    }

    pub(super) fn psb_word(&mut self, arr: Id, index: Id) -> Id {
        let ptr = self
            .m
            .pointer(StorageClass::PhysicalStorageBuffer, self.t.uint);
        self.op(Op::AccessChain, ptr, &[arr, index])
    }

    pub(super) fn load_word(&mut self, p: Id) -> Id {
        let id = self.m.id();
        self.m.emit(
            Op::Load,
            &[self.t.uint, id, p, MemoryAccess::Aligned.word(), 4],
        );
        id
    }

    fn store_word(&mut self, p: Id, x: Id) {
        self.m
            .emit(Op::Store, &[p, x, MemoryAccess::Aligned.word(), 4]);
    }

    // Dword i of an access is element i * step / 4 of its first dword's array
    fn dword_index(&mut self, a: &Access, i: Id) -> Id {
        let k2 = self.u(2);
        let q = self.uop(Op::ShiftRightLogical, &[a.step, k2]);
        self.uop(Op::IMul, &[i, q])
    }

    pub(super) fn guard_id(&mut self, guard: Option<Bool>) -> Id {
        match guard {
            Some(g) => self.guard_on(g),
            None => self.bk(true),
        }
    }

    // A VGPR result where the guard holds
    fn put_v(&mut self, reg: u8, guard: Option<Bool>, x: Id) {
        let r = Reg::V(reg);
        let x = match guard {
            Some(g) => {
                let c = self.guard_on(g);
                let old = self.get(r);
                self.select_u(c, x, old)
            }
            None => x,
        };
        self.set(r, x);
    }
}

pub fn lower(l: &mut Lower, inst: &Inst, name: &str, guard: Option<Bool>) -> Option<R> {
    let n = |s: &str| -> Option<u8> {
        match s.strip_prefix("x") {
            Some(k) => k.parse().ok(),
            None if s.is_empty() => Some(1),
            None => None,
        }
    };
    let r = if let Some(rest) = name.strip_prefix("buffer_load_dword") {
        load_dwords(l, inst, n(rest)?, guard)
    } else if let Some(rest) = name.strip_prefix("buffer_store_dword") {
        store_dwords(l, inst, n(rest)?, guard)
    } else {
        match name {
            "buffer_load_format_x"
            | "buffer_load_format_xy"
            | "buffer_load_format_xyz"
            | "buffer_load_format_xyzw"
            | "tbuffer_load_format_x"
            | "tbuffer_load_format_xy"
            | "tbuffer_load_format_xyz"
            | "tbuffer_load_format_xyzw"
            | "buffer_load_format_d16_x"
            | "buffer_load_format_d16_xy"
            | "buffer_load_format_d16_xyz"
            | "buffer_load_format_d16_xyzw"
            | "tbuffer_load_format_d16_x"
            | "tbuffer_load_format_d16_xy"
            | "tbuffer_load_format_d16_xyz"
            | "tbuffer_load_format_d16_xyzw" => load_format(l, inst, name, guard),
            _ if name.starts_with("buffer_store_format_")
                || name.starts_with("tbuffer_store_format_") =>
            {
                store_format(l, inst, name, guard)
            }
            _ if name.starts_with("buffer_atomic_") => {
                atomic(l, inst, &name["buffer_atomic_".len()..], guard)
            }
            "buffer_load_ubyte" => load_sub(l, inst, 1, false, None, guard),
            "buffer_load_sbyte" => load_sub(l, inst, 1, true, None, guard),
            "buffer_load_ushort" => load_sub(l, inst, 2, false, None, guard),
            "buffer_load_sshort" => load_sub(l, inst, 2, true, None, guard),
            // d16: one 16-bit half of vdata, the other kept
            "buffer_load_ubyte_d16" => load_sub(l, inst, 1, false, Some(0), guard),
            "buffer_load_ubyte_d16_hi" => load_sub(l, inst, 1, false, Some(1), guard),
            "buffer_load_sbyte_d16" => load_sub(l, inst, 1, true, Some(0), guard),
            "buffer_load_sbyte_d16_hi" => load_sub(l, inst, 1, true, Some(1), guard),
            "buffer_load_short_d16" => load_sub(l, inst, 2, false, Some(0), guard),
            "buffer_load_short_d16_hi" => load_sub(l, inst, 2, false, Some(1), guard),
            "buffer_store_byte" => store_sub(l, inst, 1, 0, guard),
            "buffer_store_byte_d16_hi" => store_sub(l, inst, 1, 1, guard),
            "buffer_store_short" => store_sub(l, inst, 2, 0, guard),
            "buffer_store_short_d16_hi" => store_sub(l, inst, 2, 1, guard),
            _ => return None,
        }
    };
    Some(r)
}

fn data_reg(inst: &Inst) -> R<u8> {
    match inst.fields {
        Fields::Buffer {
            data: Some(Operand::Vector { reg, .. }),
            ..
        } => Ok(reg),
        _ => Err(()),
    }
}

// Each dword loads when in range, else reads 0 without touching memory; the ends grow with the dword, so one
// selection on dword 0 covers them all and later ones read dword 0 again when out of range
fn load_dwords(l: &mut Lower, inst: &Inst, n: u8, guard: Option<Bool>) -> R {
    let reg = data_reg(inst)?;
    let a = l.access(inst)?;
    let oks: Vec<Id> = (0..u64::from(n))
        .map(|i| l.in_range(&a, 4 * i + 4))
        .collect();
    let z = l.u(0);
    for i in 0..n {
        l.put_v(reg + i, guard, z);
    }
    let g = l.guard_id(guard);
    let go = l.bop(Op::LogicalAnd, &[g, oks[0]]);
    let merge = l.begin_if(go);
    let arr = l.psb_words(a.addr);
    for i in 0..n {
        let idx = if i == 0 {
            l.u(0)
        } else {
            let (ki, z) = (l.u(u32::from(i)), l.u(0));
            let k = l.select_u(oks[usize::from(i)], ki, z);
            l.dword_index(&a, k)
        };
        let p = l.psb_word(arr, idx);
        let mut x = l.load_word(p);
        if i > 0 {
            let z = l.u(0);
            x = l.select_u(oks[usize::from(i)], x, z);
        }
        l.set(Reg::V(reg + i), x);
    }
    l.end_if(merge);
    Ok(())
}

// tools/rdna2spirv.py buffer_load_sub: the aligned dword holding the first byte, and the next one when a short
// crosses into it
fn load_sub(
    l: &mut Lower,
    inst: &Inst,
    bytes: u64,
    signed: bool,
    half: Option<u32>,
    guard: Option<Bool>,
) -> R {
    let reg = data_reg(inst)?;
    let a = l.access(inst)?;
    let ok = l.in_range(&a, bytes);
    let z = l.u(0);
    let old = l.get(Reg::V(reg));
    let place = |l: &mut Lower, x: Id| match half {
        Some(h) => {
            let (o, k16) = (l.u(16 * h), l.u(16));
            l.uop(Op::BitFieldInsert, &[old, x, o, k16])
        }
        None => x,
    };
    let zero = place(l, z);
    l.put_v(reg, guard, zero);
    let g = l.guard_id(guard);
    let go = l.bop(Op::LogicalAnd, &[g, ok]);
    let merge = l.begin_if(go);
    let wide = l.t.ulong;
    let alo = l.uop(Op::UConvert, &[a.addr]);
    let k3 = l.u(3);
    let b3 = l.uop(Op::BitwiseAnd, &[alo, k3]);
    let b64 = l.op(Op::UConvert, wide, &[b3]);
    let aligned = l.op(Op::ISub, wide, &[a.addr, b64]);
    let sh = l.uop(Op::ShiftLeftLogical, &[b3, k3]);
    let arr = l.psb_words(aligned);
    let z = l.u(0);
    let p0 = l.psb_word(arr, z);
    let w0 = l.load_word(p0);
    let ext = if signed {
        Op::BitFieldSExtract
    } else {
        Op::BitFieldUExtract
    };
    let val = if bytes == 1 {
        let k8 = l.u(8);
        l.uop(ext, &[w0, sh, k8])
    } else {
        let cross = l.bop(Op::IEqual, &[b3, k3]);
        let one = l.u(1);
        let i1 = l.select_u(cross, one, z);
        let i1 = l.dword_index(&a, i1);
        let p1 = l.psb_word(arr, i1);
        let w1 = l.load_word(p1);
        let lo = l.uop(Op::ShiftRightLogical, &[w0, sh]);
        let k8 = l.u(8);
        let hb = l.uop(Op::BitFieldUExtract, &[w1, z, k8]);
        let hs = l.uop(Op::ShiftLeftLogical, &[hb, k8]);
        let crossed = l.uop(Op::BitwiseOr, &[lo, hs]);
        let raw = l.select_u(cross, crossed, lo);
        let k16 = l.u(16);
        l.uop(ext, &[raw, z, k16])
    };
    let val = place(l, val);
    l.set(Reg::V(reg), val);
    l.end_if(merge);
    Ok(())
}

// buffer_store_byte / short: the low 8 / 16 bits of vdata (the _d16_hi forms the high half), in range or not at all,
// each byte merged into its dword with atomic and / or; a short at byte 3 reaches the access's next dword
fn store_sub(l: &mut Lower, inst: &Inst, bytes: u64, half: u32, guard: Option<Bool>) -> R {
    let reg = data_reg(inst)?;
    let a = l.access(inst)?;
    let ok = l.in_range(&a, bytes);
    let data = l.get(Reg::V(reg));
    let g = l.guard_id(guard);
    let go = l.bop(Op::LogicalAnd, &[g, ok]);
    let merge = l.begin_if(go);
    let wide = l.t.ulong;
    let alo = l.uop(Op::UConvert, &[a.addr]);
    let k3 = l.u(3);
    let b3 = l.uop(Op::BitwiseAnd, &[alo, k3]);
    let b64 = l.op(Op::UConvert, wide, &[b3]);
    let aligned = l.op(Op::ISub, wide, &[a.addr, b64]);
    let arr = l.psb_words(aligned);
    for k in 0..bytes as u32 {
        let (idx, sh) = if k == 0 {
            (l.u(0), l.uop(Op::ShiftLeftLogical, &[b3, k3]))
        } else {
            let cross = l.bop(Op::IEqual, &[b3, k3]);
            let (one, z) = (l.u(1), l.u(0));
            let i1 = l.select_u(cross, one, z);
            let i1 = l.dword_index(&a, i1);
            let next = l.uop(Op::IAdd, &[b3, one]);
            let next = l.uop(Op::ShiftLeftLogical, &[next, k3]);
            (i1, l.select_u(cross, z, next))
        };
        let p = l.psb_word(arr, idx);
        let (o, k8) = (l.u(16 * half + 8 * k), l.u(8));
        let byte = l.uop(Op::BitFieldUExtract, &[data, o, k8]);
        let kff = l.u(0xFF);
        let mask = l.uop(Op::ShiftLeftLogical, &[kff, sh]);
        let inv = l.uop(Op::Not, &[mask]);
        let vs = l.uop(Op::ShiftLeftLogical, &[byte, sh]);
        l.atomic_word(p, "and", inv, None)?;
        l.atomic_word(p, "or", vs, None)?;
    }
    l.end_if(merge);
    Ok(())
}

// Lanes in the guard store each dword that is in range, nested since each one in range implies the ones before
fn store_dwords(l: &mut Lower, inst: &Inst, n: u8, guard: Option<Bool>) -> R {
    let reg = data_reg(inst)?;
    let a = l.access(inst)?;
    let oks: Vec<Id> = (0..u64::from(n))
        .map(|i| l.in_range(&a, 4 * i + 4))
        .collect();
    let data: Vec<Id> = (0..n).map(|i| l.get(Reg::V(reg + i))).collect();
    let g = l.guard_id(guard);
    let go = l.bop(Op::LogicalAnd, &[g, oks[0]]);
    let mut merges = vec![l.begin_if(go)];
    let arr = l.psb_words(a.addr);
    for i in 0..n {
        if i > 0 {
            merges.push(l.begin_if(oks[usize::from(i)]));
        }
        let ki = l.u(u32::from(i));
        let idx = l.dword_index(&a, ki);
        let p = l.psb_word(arr, idx);
        l.store_word(p, data[usize::from(i)]);
    }
    while let Some(m) = merges.pop() {
        l.end_if(m);
    }
    Ok(())
}

// A typed load (tools/rdna2spirv.py buffer_load_format): the format from the V# (word 3 [18:12]) or the tbuffer
// instruction, the element all in range or not at all, up to 5 dwords for an element that starts mid-dword
fn load_format(l: &mut Lower, inst: &Inst, name: &str, guard: Option<Bool>) -> R {
    let Fields::Buffer { format, .. } = inst.fields else {
        return Err(());
    };
    let reg = data_reg(inst)?;
    let n = name.rsplit('_').next().map_or(0, |s| s.len()) as u32;
    let a = l.access(inst)?;
    let wide = l.t.ulong;
    let (k12, k7) = (l.u(12), l.u(7));
    let v_fmt = l.uop(Op::BitFieldUExtract, &[a.words[3], k12, k7]);
    let (fmt, size, mut ok) = match (name.starts_with("tbuffer"), format) {
        (true, Some(f)) => {
            let f = u32::from(f);
            let known = super::format_tables::FORMAT_SIZE
                .get(f as usize)
                .copied()
                .unwrap_or(0);
            let end = l.ul(u64::from(if known == 0 { 4 } else { known }));
            let ok = l.in_range_to(&a, end);
            // An INVALID V# format is an unbound resource, even with the instruction's own format
            let bound = l.ne0(v_fmt);
            let ok = l.bop(Op::LogicalAnd, &[ok, bound]);
            (l.u(f), l.u(known), ok)
        }
        (false, _) => {
            let size = l.fmt_size_of(v_fmt);
            let zero = l.u(0);
            let unknown = l.bop(Op::IEqual, &[size, zero]);
            let k4 = l.u(4);
            let elem = l.select_u(unknown, k4, size);
            let end = l.op(Op::UConvert, wide, &[elem]);
            (v_fmt, size, l.in_range_to(&a, end))
        }
        _ => return Err(()),
    };
    let k4 = l.u(4);
    let small = l.bop(Op::ULessThanEqual, &[size, k4]);
    let not_scratch = l.bop(Op::LogicalNot, &[a.scratch]);
    let allowed = l.bop(Op::LogicalOr, &[not_scratch, small]);
    ok = l.bop(Op::LogicalAnd, &[ok, allowed]);
    let alo = l.uop(Op::UConvert, &[a.addr]);
    let k3 = l.u(3);
    let b3 = l.uop(Op::BitwiseAnd, &[alo, k3]);
    let k8 = l.u(8);
    let bsh = l.uop(Op::IMul, &[b3, k8]);
    let b64 = l.op(Op::UConvert, wide, &[b3]);
    let aligned = l.op(Op::ISub, wide, &[a.addr, b64]);
    let zero = l.u(0);
    let known = l.ne0(size);
    let sum = l.uop(Op::IAdd, &[b3, size]);
    let sum3 = l.uop(Op::IAdd, &[sum, k3]);
    let k2 = l.u(2);
    let n2 = l.uop(Op::ShiftRightLogical, &[sum3, k2]);
    let one = l.u(1);
    let need = l.select_u(known, n2, one);
    for k in 0..5 {
        l.set(Reg::S(SCRATCH + k), zero);
    }
    let g = l.guard_id(guard);
    let go = l.bop(Op::LogicalAnd, &[g, ok]);
    let merge = l.begin_if(go);
    let arr = l.psb_words(aligned);
    for k in 0..5u32 {
        let kk = l.u(k);
        let take = l.bop(Op::ULessThan, &[kk, need]);
        let z = l.u(0);
        let idx = l.select_u(take, kk, z);
        let p = l.psb_word(arr, idx);
        let x = l.load_word(p);
        l.set(Reg::S(SCRATCH + k as u8), x);
    }
    l.end_if(merge);
    let mut words = [0; 5];
    for (k, w) in words.iter_mut().enumerate() {
        *w = l.get(Reg::S(SCRATCH + k as u8));
    }
    // MTBUF takes the identity selectors with its format (X000 .. XYZW); the V#'s DST_SEL is for MUBUF only
    let sel = match (name.starts_with("tbuffer"), format) {
        (true, Some(f)) => {
            let channels = super::format_tables::FORMATS
                .iter()
                .find(|e| e.0 == u32::from(f))
                .map_or(0, |e| e.3.len() as u32);
            let k = (0..channels).fold(0, |acc, c| acc | (4 + c) << (3 * c));
            l.u(k)
        }
        _ => a.words[3],
    };
    let r = l.fmt_load(fmt, sel, bsh, ok, n, &words);
    if !name.contains("_d16_") {
        for c in 0..n {
            let x = l.m.value(Op::CompositeExtract, l.t.uint, &[r, c]);
            l.put_v(reg + c as u8, guard, x);
        }
        return Ok(());
    }
    // Two per register: floats narrowed to f16 by the format's rule, integers saturated by signedness; an odd last
    // one keeps its register's high half
    use super::format_tables::Kind;
    let fixed = format
        .filter(|_| name.starts_with("tbuffer"))
        .map(u32::from);
    // Invalid and reserved codes come back as integers (gfx1036: a d16 OOB DST_SEL 1 reads 1, not f16 1.0)
    let float = l.fmt_kind(
        fmt,
        fixed,
        &[
            Kind::F32,
            Kind::F16,
            Kind::Unorm,
            Kind::Snorm,
            Kind::Uscaled,
            Kind::Sscaled,
            Kind::Ufloat,
        ],
    );
    let is_int = l.bop(Op::LogicalNot, &[float]);
    let signed = l.fmt_kind(fmt, fixed, &[Kind::I32, Kind::Sint]);
    let is_norm = l.fmt_kind(fmt, fixed, &[Kind::Unorm, Kind::Snorm]);
    let is_f32 = l.fmt_kind(fmt, fixed, &[Kind::F32]);
    let mut halves = Vec::new();
    for c in 0..n {
        let x = l.m.value(Op::CompositeExtract, l.t.uint, &[r, c]);
        let f = l.d16_norm_f16(x, is_norm, is_f32);
        let km = l.u(0xFFFF);
        let u = l.ext(l.t.uint, Glsl::UMin, &[x, km]);
        let (lo, hi) = (l.u(0xFFFF_8000), l.u(0x7FFF));
        let sc = l.ext(l.t.uint, Glsl::SClamp, &[x, lo, hi]);
        let sc = l.uop(Op::BitwiseAnd, &[sc, km]);
        let i = l.select_u(signed, sc, u);
        halves.push(l.select_u(is_int, i, f));
    }
    l.put_halves(reg, &halves, guard, true);
    Ok(())
}

impl Lower<'_> {
    // Whether the buffer format `fmt` is one of `kinds`: a constant for an instruction's own format
    fn fmt_kind(
        &mut self,
        fmt: Id,
        fixed: Option<u32>,
        kinds: &[super::format_tables::Kind],
    ) -> Id {
        let codes = super::format_tables::FORMATS
            .iter()
            .filter(|e| kinds.contains(&e.2))
            .map(|e| e.0);
        if let Some(f) = fixed {
            let hit = codes.clone().any(|c| c == f);
            return self.bk(hit);
        }
        let mut acc = self.bk(false);
        for c in codes {
            let k = self.u(c);
            let e = self.bop(Op::IEqual, &[fmt, k]);
            acc = self.bop(Op::LogicalOr, &[acc, e]);
        }
        acc
    }
}

// Emitter scratch registers past every operand code: the loaded window of a typed access
const SCRATCH: u8 = 200;

// A typed store (tools/rdna2spirv.py buffer_store): encoded per the V# or tbuffer format, the element all in range
// or not at all; whole dwords stored, a 1- or 2-byte element merged into its dword with atomics
fn store_format(l: &mut Lower, inst: &Inst, name: &str, guard: Option<Bool>) -> R {
    let Fields::Buffer { format, .. } = inst.fields else {
        return Err(());
    };
    let reg = data_reg(inst)?;
    let d16 = name.contains("_d16_");
    let n = name.rsplit('_').next().map_or(0, |s| s.len());
    let tbuffer = name.starts_with("tbuffer");
    let a = l.access(inst)?;
    let wide = l.t.ulong;
    let d3 = a.words[3];
    let zero = l.u(0);
    // The components as float bits, integers and sign-extended integers; d16 packs two per register, low first
    let (mut fc, mut ic, mut sic) = (Vec::new(), Vec::new(), Vec::new());
    for c in 0..n {
        if d16 {
            let r = l.get(Reg::V(reg + (c / 2) as u8));
            let (off, k16) = (l.u(16 * (c as u32 % 2)), l.u(16));
            let u = l.uop(Op::BitFieldUExtract, &[r, off, k16]);
            let s = l.uop(Op::BitFieldSExtract, &[r, off, k16]);
            let v2 = l.m.vector(l.t.float, 2);
            let pair = l.ext(v2, Glsl::UnpackHalf2x16, &[u]);
            let f = l.m.value(Op::CompositeExtract, l.t.float, &[pair, 0]);
            fc.push(l.tou(f));
            ic.push(u);
            sic.push(s);
        } else {
            let x = l.get(Reg::V(reg + c as u8));
            fc.push(x);
            ic.push(x);
            sic.push(x);
        }
    }
    // NORM and SCALED stores read either NaN as 0
    let normalized: Vec<Id> = fc
        .iter()
        .map(|&x| {
            let f = l.tof(x);
            let nan = l.bop(Op::IsNan, &[f]);
            l.select_u(nan, zero, x)
        })
        .collect();
    for v in [&mut fc, &mut ic, &mut sic] {
        v.resize(4, zero);
    }
    let mut norm4 = normalized.clone();
    norm4.resize(4, zero);
    // The runtime names B8G8R8A8 and A2R10G10B10 UNORM with selectors Z, Y, X, W
    let kfff = l.u(0xFFF);
    let selectors = l.uop(Op::BitwiseAnd, &[d3, kfff]);
    let kbgra = l.u(0xF2E);
    let bgra = l.bop(Op::IEqual, &[selectors, kbgra]);
    let red = l.select_u(bgra, norm4[2], norm4[0]);
    let blue = l.select_u(bgra, norm4[0], norm4[2]);
    let uview = [red, norm4[1], blue, norm4[3]];
    // 2-component MUBUF stores infer COMP_SWAP from DST_SEL X/Y/Z (measured on gfx1036): XY01 (x, y), YX01 (y, x),
    // XYZW (x, w), YXZW and ZYXW (w, x); MTBUF stores (x, y)
    let two: Vec<Id> = if tbuffer {
        [&norm4, &fc, &ic, &sic]
            .iter()
            .flat_map(|v| v[..2].to_vec())
            .collect()
    } else {
        let (k0, k3, k6) = (l.u(0), l.u(3), l.u(6));
        let sx = l.uop(Op::BitFieldUExtract, &[d3, k0, k3]);
        let sy = l.uop(Op::BitFieldUExtract, &[d3, k3, k3]);
        let sz = l.uop(Op::BitFieldUExtract, &[d3, k6, k3]);
        let k4 = l.u(4);
        let sy_reg = l.bop(Op::UGreaterThanEqual, &[sy, k4]);
        let sz_reg = l.bop(Op::UGreaterThanEqual, &[sz, k4]);
        let sz_const = l.bop(Op::LogicalNot, &[sz_reg]);
        let use_y = l.bop(Op::LogicalAnd, &[sy_reg, sz_const]);
        let sx_ne4 = l.bop(Op::INotEqual, &[sx, k4]);
        let yz = l.bop(Op::LogicalOr, &[sy_reg, sz_reg]);
        let rev = l.bop(Op::LogicalAnd, &[sx_ne4, yz]);
        let mut out = Vec::new();
        for v in [&norm4, &fc, &ic, &sic] {
            let sec = l.select_u(use_y, v[1], v[3]);
            out.push(l.select_u(rev, sec, v[0]));
            out.push(l.select_u(rev, v[0], sec));
        }
        out
    };
    let (k12, k7) = (l.u(12), l.u(7));
    let v_fmt = l.uop(Op::BitFieldUExtract, &[d3, k12, k7]);
    let (fmt, size, fixed_size, mut ok) = match (tbuffer, format) {
        (true, Some(f)) => {
            let f = u32::from(f);
            let known = super::format_tables::FORMAT_SIZE
                .get(f as usize)
                .copied()
                .unwrap_or(0);
            if known == 0 {
                return Err(());
            }
            let end = l.ul(u64::from(known));
            let ok = l.in_range_to(&a, end);
            // A V# FORMAT of 0 disables the store, though MTBUF brings its own (measured on gfx1035)
            let bound = l.ne0(v_fmt);
            let ok = l.bop(Op::LogicalAnd, &[ok, bound]);
            (l.u(f), l.u(known), Some(known), ok)
        }
        (false, _) => {
            let size = l.fmt_size_of(v_fmt);
            let unknown = l.bop(Op::IEqual, &[size, zero]);
            let k4 = l.u(4);
            let elem = l.select_u(unknown, k4, size);
            let end = l.op(Op::UConvert, wide, &[elem]);
            (v_fmt, size, None, l.in_range_to(&a, end))
        }
        _ => return Err(()),
    };
    let k4 = l.u(4);
    let small_fmt = l.bop(Op::ULessThanEqual, &[size, k4]);
    let not_scratch = l.bop(Op::LogicalNot, &[a.scratch]);
    let allowed = l.bop(Op::LogicalOr, &[not_scratch, small_fmt]);
    ok = l.bop(Op::LogicalAnd, &[ok, allowed]);
    let mut lists = [0; 28];
    let groups: [&[Id]; 5] = [&fc, &norm4, &uview, &ic, &sic];
    for (g, v) in groups.iter().enumerate() {
        lists[4 * g..4 * g + 4].copy_from_slice(&v[..4]);
    }
    lists[20..28].copy_from_slice(&two);
    let words = l.fmt_encode(fmt, &lists);
    let g = l.guard_id(guard);
    let go = l.bop(Op::LogicalAnd, &[g, ok]);
    let merge = l.begin_if(go);
    let arr = l.psb_words(a.addr);
    for k in 0..4u32 {
        let w = l.m.value(Op::CompositeExtract, l.t.uint, &[words, k]);
        let inner = match fixed_size {
            Some(s) if s >= 4 * (k + 1) => None,
            Some(_) => continue,
            None => {
                let kk = l.u(4 * (k + 1));
                let big = l.bop(Op::UGreaterThanEqual, &[size, kk]);
                Some(l.begin_if(big))
            }
        };
        let kk = l.u(k);
        let p = l.psb_word(arr, kk);
        l.store_word(p, w);
        if let Some(m) = inner {
            l.end_if(m);
        }
    }
    // A 1- or 2-byte element: merged into its dword so the neighbours are kept
    let small = match fixed_size {
        Some(s) if s < 4 => None,
        Some(_) => {
            return {
                l.end_if(merge);
                Ok(())
            };
        }
        None => {
            let one = l.u(1);
            let sm1 = l.uop(Op::ISub, &[size, one]);
            let k2 = l.u(2);
            let c = l.bop(Op::ULessThan, &[sm1, k2]);
            Some(l.begin_if(c))
        }
    };
    let w0 = l.m.value(Op::CompositeExtract, l.t.uint, &[words, 0]);
    let alo = l.uop(Op::UConvert, &[a.addr]);
    let k3 = l.u(3);
    let lo3 = l.uop(Op::BitwiseAnd, &[alo, k3]);
    let lo64 = l.op(Op::UConvert, wide, &[lo3]);
    let al = l.op(Op::ISub, wide, &[a.addr, lo64]);
    let sh8 = l.uop(Op::ShiftLeftLogical, &[alo, k3]);
    let k24 = l.u(24);
    let sh24 = l.uop(Op::BitwiseAnd, &[sh8, k24]);
    let darr = l.psb_words(al);
    let ap = l.psb_word(darr, zero);
    let one = l.u(1);
    let is1 = l.bop(Op::IEqual, &[size, one]);
    let (kff, kffff) = (l.u(0xFF), l.u(0xFFFF));
    let mk = l.select_u(is1, kff, kffff);
    let mks = l.uop(Op::ShiftLeftLogical, &[mk, sh24]);
    let inv = l.uop(Op::Not, &[mks]);
    let val = l.uop(Op::BitwiseAnd, &[w0, mk]);
    let vs = l.uop(Op::ShiftLeftLogical, &[val, sh24]);
    let (device, relaxed) = (l.u(1), l.u(0));
    l.op(Op::AtomicAnd, l.t.uint, &[ap, device, relaxed, inv]);
    l.op(Op::AtomicOr, l.t.uint, &[ap, device, relaxed, vs]);
    if let Some(m) = small {
        l.end_if(m);
    }
    l.end_if(merge);
    Ok(())
}

impl Lower<'_> {
    /// One 32-bit atomic on a PhysicalStorageBuffer word at device scope, relaxed: the old value
    pub fn atomic_word(&mut self, p: Id, kind: &str, val: Id, cmp: Option<Id>) -> R<Id> {
        self.atomic_scoped(p, kind, val, cmp, 1)
    }

    /// An atomic at `scope` (1 device, 2 workgroup)
    pub fn atomic_scoped(
        &mut self,
        p: Id,
        kind: &str,
        val: Id,
        cmp: Option<Id>,
        scope: u32,
    ) -> R<Id> {
        let (device, relaxed) = (self.u(scope), self.u(0));
        let uint = self.t.uint;
        let op = match kind {
            "add" => Op::AtomicIAdd,
            "sub" => Op::AtomicISub,
            "smin" => Op::AtomicSMin,
            "umin" => Op::AtomicUMin,
            "smax" => Op::AtomicSMax,
            "umax" => Op::AtomicUMax,
            "and" => Op::AtomicAnd,
            "or" => Op::AtomicOr,
            "xor" => Op::AtomicXor,
            "swap" => Op::AtomicExchange,
            "cmpswap" => {
                let cmp = cmp.ok_or(())?;
                return Ok(self.op(
                    Op::AtomicCompareExchange,
                    uint,
                    &[p, device, relaxed, relaxed, val, cmp],
                ));
            }
            "inc" | "dec" | "csub" | "fmin" | "fmax" | "fadd" | "rsub" | "fcmpswap" => {
                return Ok(self.atomic_cas(p, kind, val, cmp, scope));
            }
            _ => return Err(()),
        };
        Ok(self.op(op, uint, &[p, device, relaxed, val]))
    }

    // tools/rdna2spirv.py atomic_inc_dec_cas and the fmin/fmax loop: a compare-exchange loop on the word
    //   inc: M = M >= D ? 0 : M + 1;  dec: M = (M == 0 || M > D) ? D : M - 1;  csub: M = D > M ? 0 : M - D
    //   fmin/fmax: NMin/NMax of the floats; fcmpswap: D where M equals the compare value as binary32 (-0 == +0, a NaN
    //   never matches), which is not the bitwise compare OpAtomicCompareExchange makes
    fn atomic_cas(&mut self, p: Id, kind: &str, val: Id, cmp: Option<Id>, scope: u32) -> Id {
        let uint = self.t.uint;
        let (device, relaxed) = (self.u(scope), self.u(0));
        let first = self.op(Op::AtomicLoad, uint, &[p, device, relaxed]);
        self.set(Reg::S(CAS), first);
        let (head, body, cont, merge) = (self.m.id(), self.m.id(), self.m.id(), self.m.id());
        self.m.emit(Op::Branch, &[head]);
        self.m.emit(Op::Label, &[head]);
        self.m.emit(
            Op::LoopMerge,
            &[merge, cont, crate::spirv::enums::LoopControl::None.word()],
        );
        self.m.emit(Op::Branch, &[body]);
        self.m.emit(Op::Label, &[body]);
        self.scope_enter();
        self.forget(Reg::S(CAS));
        let cur = self.get(Reg::S(CAS));
        let one = self.u(1);
        let zero = self.u(0);
        let new = match kind {
            "inc" => {
                let wrap = self.bop(Op::UGreaterThanEqual, &[cur, val]);
                let step = self.uop(Op::IAdd, &[cur, one]);
                self.select_u(wrap, zero, step)
            }
            "dec" => {
                let is_z = self.bop(Op::IEqual, &[cur, zero]);
                let gt = self.bop(Op::UGreaterThan, &[cur, val]);
                let wrap = self.bop(Op::LogicalOr, &[is_z, gt]);
                let step = self.uop(Op::ISub, &[cur, one]);
                self.select_u(wrap, val, step)
            }
            "csub" => {
                let wrap = self.bop(Op::UGreaterThan, &[val, cur]);
                let step = self.uop(Op::ISub, &[cur, val]);
                self.select_u(wrap, zero, step)
            }
            "rsub" => self.uop(Op::ISub, &[val, cur]),
            "fcmpswap" => {
                let c = cmp.unwrap_or(zero);
                let (a, b) = (self.tof(cur), self.tof(c));
                let eq = self.bop(Op::FOrdEqual, &[a, b]);
                self.select_u(eq, val, cur)
            }
            "fadd" => {
                let (a, b) = (self.tof(cur), self.tof(val));
                let r = self.fop(Op::FAdd, &[a, b]);
                self.tou(r)
            }
            _ => {
                let (a, b) = (self.tof(cur), self.tof(val));
                let g = if kind == "fmin" {
                    Glsl::NMin
                } else {
                    Glsl::NMax
                };
                let r = self.ext(self.t.float, g, &[a, b]);
                self.tou(r)
            }
        };
        let got = self.op(
            Op::AtomicCompareExchange,
            uint,
            &[p, device, relaxed, relaxed, new, cur],
        );
        let done = self.bop(Op::IEqual, &[got, cur]);
        self.set(Reg::S(CAS), got);
        self.m.emit(Op::Branch, &[cont]);
        self.m.emit(Op::Label, &[cont]);
        self.m.emit(Op::BranchConditional, &[done, merge, head]);
        self.m.emit(Op::Label, &[merge]);
        self.scope_exit();
        // The old value: what the successful exchange found, the same as the compared one
        self.forget(Reg::S(CAS));
        self.get(Reg::S(CAS))
    }
}

// tools/rdna2spirv.py buffer_atomic: inactive lanes keep vdata; active ones out of range or misaligned (4 bytes, 8
// for _x2, measured on gfx1036) leave memory alone and return 0 with glc; _x2 bitwise ops are two dword atomics
fn atomic(l: &mut Lower, inst: &Inst, kind: &str, guard: Option<Bool>) -> R {
    let Fields::Buffer { cache, lds, .. } = inst.fields else {
        return Err(());
    };
    if lds {
        return Err(());
    }
    let reg = data_reg(inst)?;
    let (kind, wide) = match kind.strip_suffix("_x2") {
        Some(k @ ("and" | "or" | "xor" | "swap")) => (k, true),
        Some(_) => return Err(()),
        None => (kind, false),
    };
    let a = l.access(inst)?;
    let width: u64 = if wide { 8 } else { 4 };
    let ok = l.in_range(&a, width);
    let alo = l.uop(Op::UConvert, &[a.addr]);
    let km = l.u(width as u32 - 1);
    let low = l.uop(Op::BitwiseAnd, &[alo, km]);
    let zero = l.u(0);
    let aligned = l.bop(Op::IEqual, &[low, zero]);
    let ok = l.bop(Op::LogicalAnd, &[ok, aligned]);
    let n = if wide { 2 } else { 1 };
    let vals: Vec<Id> = (0..n).map(|w| l.get(Reg::V(reg + w))).collect();
    let cmp = if kind == "cmpswap" || kind == "fcmpswap" {
        Some(l.get(Reg::V(reg + 1)))
    } else {
        None
    };
    if cache.glc {
        for w in 0..n {
            l.put_v(reg + w, guard, zero);
        }
    }
    let g = l.guard_id(guard);
    let go = l.bop(Op::LogicalAnd, &[g, ok]);
    let merge = l.begin_if(go);
    let arr = l.psb_words(a.addr);
    for w in 0..n {
        let kw = l.u(u32::from(w));
        let p = l.psb_word(arr, kw);
        let old = l.atomic_word(p, kind, vals[usize::from(w)], cmp)?;
        if cache.glc {
            l.set(Reg::V(reg + w), old);
        }
    }
    l.end_if(merge);
    Ok(())
}

// The loop variable of a compare-exchange loop
const CAS: u8 = 210;
