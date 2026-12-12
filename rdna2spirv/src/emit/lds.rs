use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Program, Reg};
use victory_shader::structure::Bool;

use super::compute::Lower;
use crate::spirv::builder::Id;
use crate::spirv::enums::{Op, StorageClass};

type R<T = ()> = Result<T, ()>;

const WORKGROUP: u32 = 2;

// The leader's ds_append result, while the others wait for it
const APPEND: u8 = 211;

/// LDS dwords for a program (tools/rdna2spirv.py): the power of two covering the RSRC2 allocation and every
/// constant offset, at most 64 KiB; `None` when a constant offset reaches past the allocation, which the hardware
/// reads as 0 and drops writes to (SHADER-309: the array is the declared size, bounds-checked)
pub fn lds_dwords(p: &Program, declared_bytes: u32) -> Option<u32> {
    let mut need = 0u32;
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        if let Fields::Ds {
            offset0,
            offset1,
            gds: false,
            ..
        } = inst.fields
        {
            // the cross-lane ones carry a pattern or a lane offset there, not an LDS address
            let name = inst.name();
            if !matches!(
                name,
                "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32"
            ) {
                need = need.max(const_extent(name, offset0, offset1));
            }
        }
    }
    if need > declared_bytes.max(4) && declared_bytes != 0 {
        return None;
    }
    let mut n = 16;
    while n * 4 < declared_bytes.max(need) {
        n *= 2;
    }
    Some(n.min(16384))
}

fn data_bytes(name: &str) -> u32 {
    if name.contains("b128") {
        16
    } else if name.contains("b96") {
        12
    } else if name.contains("b64") || name.contains("2_b64") {
        8
    } else if name.contains("u8") || name.contains("i8") || name.contains("b8") {
        1
    } else if name.contains("u16") || name.contains("i16") || name.contains("b16") {
        2
    } else {
        4
    }
}

// The last byte a constant offset reaches, past the address
fn const_extent(name: &str, o0: u8, o1: u8) -> u32 {
    let size = data_bytes(name);
    if name.contains("2st64") {
        u32::from(o0.max(o1)) * size * 64 + size
    } else if name.contains("read2") || name.contains("write2") || name.contains("wrxchg2") {
        u32::from(o0.max(o1)) * size + size
    } else {
        (u32::from(o0) | u32::from(o1) << 8) + size
    }
}

impl Lower<'_> {
    fn lds(&mut self) -> R<Id> {
        if let Some(v) = self.lds_var {
            return Ok(v);
        }
        // Vulkan has no workgroup memory in pixel and vertex shaders
        if self.frag.is_some() || self.vert.is_some() {
            self.unsupported
                .insert("LDS in a pixel or vertex shader".into());
            return Err(());
        }
        let n = self.lds_len.ok_or(())?;
        let kn = self.u(n);
        let arr = self.m.array(self.t.uint, kn);
        let ptr = self.m.pointer(StorageClass::Workgroup, arr);
        let var = self.m.global_variable(ptr, StorageClass::Workgroup);
        self.m.name(var, "lds");
        self.interface.push(var);
        self.lds_var = Some(var);
        Ok(var)
    }

    // The dword at byte address `addr` + `off`, wrapped to the array; bounds-checked (SHADER-309) past the
    // declared size: out of range is the sink dword after it, which reads and atomics answer 0 for
    fn lds_word(&mut self, addr: Id, off: u32) -> R<Id> {
        let var = self.lds()?;
        let n = self.lds_len.ok_or(())?;
        let ko = self.u(off);
        let a = self.uop(Op::IAdd, &[addr, ko]);
        let k2 = self.u(2);
        let i = self.uop(Op::ShiftRightLogical, &[a, k2]);
        let ptr = self.m.pointer(StorageClass::Workgroup, self.t.uint);
        if let Some(size) = self.lds_checked {
            let ks = self.u(size);
            let ok = self.bop(Op::ULessThan, &[i, ks]);
            let i = self.select_u(ok, i, ks);
            let p = self.op(Op::AccessChain, ptr, &[var, i]);
            self.lds_ok.insert(p, ok);
            return Ok(p);
        }
        let km = self.u(n - 1);
        let i = self.uop(Op::BitwiseAnd, &[i, km]);
        Ok(self.op(Op::AccessChain, ptr, &[var, i]))
    }

    // Whether the dword after a short's first byte is inside the allocation: the checked array's own test, or the
    // declared size (a short ending past it is dropped, not wrapped: gfx1036, #3817)
    fn lds_next_ok(&mut self, p1: Id, addr: Id, off: u32) -> Option<Id> {
        if let Some(ok) = self.lds_ok.get(&p1).copied() {
            return Some(ok);
        }
        let d = self.lds_declared?;
        let ko = self.u(off);
        let a = self.uop(Op::IAdd, &[addr, ko]);
        let k2 = self.u(2);
        let i = self.uop(Op::ShiftRightLogical, &[a, k2]);
        let kd = self.u(d);
        Some(self.bop(Op::ULessThan, &[i, kd]))
    }

    fn lds_mask(&mut self, p: Id, x: Id) -> Id {
        match self.lds_ok.get(&p).copied() {
            Some(ok) => {
                let z = self.u(0);
                self.select_u(ok, x, z)
            }
            None => x,
        }
    }

    fn lds_load(&mut self, p: Id) -> Id {
        let x = self.op(Op::Load, self.t.uint, &[p]);
        self.lds_mask(p, x)
    }

    fn lds_atomic(&mut self, p: Id, kind: &str, val: Id, cmp: Option<Id>) -> R<Id> {
        let old = self.atomic_scoped(p, kind, val, cmp, WORKGROUP)?;
        Ok(self.lds_mask(p, old))
    }

    fn put_vgpr(&mut self, reg: u8, guard: Option<Bool>, x: Id) {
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

pub fn lower(l: &mut Lower, inst: &Inst, name: &str, guard: Option<Bool>) -> R {
    let Fields::Ds {
        dst,
        addr,
        ref data,
        offset0,
        offset1,
        gds,
    } = inst.fields
    else {
        return Err(());
    };
    if gds {
        return Err(());
    }
    if name == "ds_nop" {
        return Ok(());
    }
    let address = match addr {
        Some(Operand::Vector { reg, .. }) => l.get(Reg::V(reg)),
        None if matches!(
            name,
            "ds_append" | "ds_consume" | "ds_read_addtid_b32" | "ds_write_addtid_b32"
        ) =>
        {
            l.u(0)
        }
        _ => return Err(()),
    };
    let dst_reg = match dst {
        Some(Operand::Vector { reg, .. }) => Some(reg),
        _ => None,
    };
    let data_reg = |k: usize| match data.get(k) {
        Some(&Operand::Vector { reg, .. }) => Ok(reg),
        _ => Err(()),
    };
    let off16 = u32::from(offset0) | u32::from(offset1) << 8;
    let go = match guard {
        Some(g) => l.guard_on(g),
        None => l.bk(true),
    };
    match name {
        // One atomic for the wave on the dword at M0[15:0] + offset, by the number of lanes on; every lane gets the
        // value from before (tools/rdna2spirv.py ds_append): the first running lane does it, the others take its
        // result
        "ds_append" | "ds_consume" => {
            let d = dst_reg.ok_or(())?;
            let on = l.guard_bool_of(guard);
            let (lo, hi) = l.ballot(on);
            let cl = l.uop(Op::BitCount, &[lo]);
            let ch = l.uop(Op::BitCount, &[hi]);
            let count = l.uop(Op::IAdd, &[cl, ch]);
            let first = l.first_lane_on(lo, hi);
            let me = l.lane_index();
            let mine = l.bop(Op::IEqual, &[me, first]);
            let lead = l.bop(Op::LogicalAnd, &[on, mine]);
            let zero = l.u(0);
            // emulated: the atomic once, in the pass before the broadcast's exchange (emulate.rs)
            let replay = l.emu_replaying();
            let from = l.m.effects;
            if !replay {
                l.set(Reg::S(APPEND), zero);
                let merge = l.begin_if(lead);
                let m0 = l.get(Reg::S(124));
                let km = l.u(0xFFFF);
                let base = l.uop(Op::BitwiseAnd, &[m0, km]);
                let p = l.lds_word(base, off16)?;
                let kind = if name == "ds_append" { "add" } else { "sub" };
                let old = l.lds_atomic(p, kind, count, None)?;
                l.set(Reg::S(APPEND), old);
                l.end_if(merge);
            }
            l.emu_own(from);
            // Every lane on reads the leader's result; the leader is the subgroup's first running lane
            let got = if replay { zero } else { l.get(Reg::S(APPEND)) };
            let r = l.broadcast(got, first);
            l.put_vgpr(d, guard, r);
            Ok(())
        }
        "ds_write_b32" | "ds_write_b64" | "ds_write_b96" | "ds_write_b128" => {
            let n = data_bytes(name) / 4;
            let d = data_reg(0)?;
            let vals: Vec<Id> = (0..n).map(|k| l.get(Reg::V(d + k as u8))).collect();
            let merge = l.begin_if(go);
            for (k, &v) in vals.iter().enumerate() {
                let p = l.lds_word(address, off16 + 4 * k as u32)?;
                l.m.emit(Op::Store, &[p, v]);
            }
            l.end_if(merge);
            Ok(())
        }
        "ds_read_b32" | "ds_read_b64" | "ds_read_b96" | "ds_read_b128" => {
            let n = data_bytes(name) / 4;
            let d = dst_reg.ok_or(())?;
            for k in 0..n {
                let p = l.lds_word(address, off16 + 4 * k)?;
                let x = l.lds_load(p);
                l.put_vgpr(d + k as u8, guard, x);
            }
            Ok(())
        }
        _ if name.starts_with("ds_write2") || name.starts_with("ds_read2") => {
            let size = data_bytes(name);
            let scale = if name.contains("st64") {
                size * 64
            } else {
                size
            };
            let words = size / 4;
            let offs = [u32::from(offset0) * scale, u32::from(offset1) * scale];
            if name.starts_with("ds_write2") {
                let mut vals = Vec::new();
                for (k, _) in offs.iter().enumerate() {
                    let d = data_reg(k)?;
                    vals.push(
                        (0..words)
                            .map(|w| l.get(Reg::V(d + w as u8)))
                            .collect::<Vec<_>>(),
                    );
                }
                let merge = l.begin_if(go);
                for (k, &o) in offs.iter().enumerate() {
                    for w in 0..words {
                        let p = l.lds_word(address, o + 4 * w)?;
                        l.m.emit(Op::Store, &[p, vals[k][w as usize]]);
                    }
                }
                l.end_if(merge);
            } else {
                let d = dst_reg.ok_or(())?;
                let mut r = d;
                for &o in &offs {
                    for w in 0..words {
                        let p = l.lds_word(address, o + 4 * w)?;
                        let x = l.lds_load(p);
                        l.put_vgpr(r, guard, x);
                        r += 1;
                    }
                }
            }
            Ok(())
        }
        // vD = vData from lane ((vAddr + offset) / 4) mod 32 of its own half wave; a lane that is off gives 0
        "ds_swizzle_b32" => {
            // offset 0x0000-0x7fff: lane ((lane & and) | or) ^ xor within 32; 0x8000-0xbfff: quad permute
            let d = dst_reg.ok_or(())?;
            let lane = l.lane_index();
            let src = match off16 {
                0..=0x7fff => {
                    let and = l.u(off16 & 0x1f | 0xffff_ffe0);
                    let t = l.uop(Op::BitwiseAnd, &[lane, and]);
                    let or = l.u(off16 >> 5 & 0x1f);
                    let t = l.uop(Op::BitwiseOr, &[t, or]);
                    let xor = l.u(off16 >> 10 & 0x1f);
                    l.uop(Op::BitwiseXor, &[t, xor])
                }
                0x8000..=0xbfff => {
                    let k3 = l.u(3);
                    let sel = l.uop(Op::BitwiseAnd, &[lane, k3]);
                    let kq = l.u(!3);
                    let base = l.uop(Op::BitwiseAnd, &[lane, kq]);
                    let mut pick = l.u(off16 & 3);
                    for i in 1..4u32 {
                        let ki = l.u(i);
                        let e = l.bop(Op::IEqual, &[sel, ki]);
                        let p = l.u(off16 >> (2 * i) & 3);
                        pick = l.select_u(e, p, pick);
                    }
                    l.uop(Op::BitwiseOr, &[base, pick])
                }
                _ => return Err(()),
            };
            // the same lanes as a compile-time table, for lane_pattern
            let lanes: [u32; 32] = std::array::from_fn(|i| {
                let i = i as u32;
                if off16 <= 0x7fff {
                    ((i & (off16 & 0x1f)) | (off16 >> 5 & 0x1f)) ^ (off16 >> 10 & 0x1f)
                } else {
                    (i & !3) | (off16 >> (2 * (i & 3)) & 3)
                }
            });
            let (val, ok) = l.cross_read_lanes_guard(address, src, Some(lanes), false, guard);
            let z = l.u(0);
            let r = l.select_u(ok, val, z);
            l.put_vgpr(d, guard, r);
            Ok(())
        }
        // two exchanges at offset0 and offset1 (in elements, st64: 64 elements), the old values into vdst, vdst+n
        "ds_wrxchg2_rtn_b32"
        | "ds_wrxchg2st64_rtn_b32"
        | "ds_wrxchg2_rtn_b64"
        | "ds_wrxchg2st64_rtn_b64" => {
            let d = dst_reg.ok_or(())?;
            let words: u32 = if name.ends_with("b64") { 2 } else { 1 };
            let scale = 4 * words * if name.contains("st64") { 64 } else { 1 };
            let offs = [u32::from(offset0) * scale, u32::from(offset1) * scale];
            let mut vals = Vec::new();
            for k in 0..2 {
                let r = data_reg(k)?;
                vals.push(
                    (0..words)
                        .map(|w| l.get(Reg::V(r + w as u8)))
                        .collect::<Vec<_>>(),
                );
            }
            let merge = l.begin_if(go);
            for (k, &o) in offs.iter().enumerate() {
                for w in 0..words {
                    let p = l.lds_word(address, o + 4 * w)?;
                    let old = l.lds_atomic(p, "swap", vals[k][w as usize], None)?;
                    l.set(Reg::V(d + (k as u32 * words + w) as u8), old);
                }
            }
            l.end_if(merge);
            Ok(())
        }
        // forward permute: each lane on in EXEC sends DATA to lane ((ADDR + offset) / 4) mod 32 of its own half; a lane
        // nobody sends to gets 0, the highest sender wins; scanned per destination as Vulkan has no scatter
        "ds_permute_b32" => {
            let d = dst_reg.ok_or(())?;
            let data = l.get(Reg::V(data_reg(0)?));
            let ko = l.u(off16);
            let a = l.uop(Op::IAdd, &[address, ko]);
            let (k2, k31) = (l.u(2), l.u(31));
            let t = l.uop(Op::ShiftRightLogical, &[a, k2]);
            let t = l.uop(Op::BitwiseAnd, &[t, k31]);
            let one = l.u(1);
            let t1 = l.uop(Op::IAdd, &[t, one]);
            let on = l.guard_id(guard);
            let z = l.u(0);
            let t1 = l.select_u(on, t1, z);
            let (lo, hi) = l.ballot(on);
            let lane = l.lane_index();
            let me = l.uop(Op::BitwiseAnd, &[lane, k31]);
            let me1 = l.uop(Op::IAdd, &[me, one]);
            let half = if l.wave64 {
                let k32 = l.u(32);
                l.uop(Op::BitwiseAnd, &[lane, k32])
            } else {
                z
            };
            let mut r = z;
            for s in 0..32u32 {
                let ks = l.u(s);
                let src = l.uop(Op::BitwiseOr, &[half, ks]);
                let present = l.lane_bit_at(lo, hi, src);
                let safe = l.select_u(present, src, lane);
                let ts = l.shuffle(l.t.uint, t1, safe);
                let vs = l.shuffle(l.t.uint, data, safe);
                let to_me = l.bop(Op::IEqual, &[ts, me1]);
                let hit = l.bop(Op::LogicalAnd, &[present, to_me]);
                r = l.select_u(hit, vs, r);
            }
            l.put_vgpr(d, guard, r);
            Ok(())
        }
        "ds_bpermute_b32" => {
            let d = dst_reg.ok_or(())?;
            let data = l.get(Reg::V(data_reg(0)?));
            let ko = l.u(off16);
            let a = l.uop(Op::IAdd, &[address, ko]);
            let k2 = l.u(2);
            let ln = l.uop(Op::ShiftRightLogical, &[a, k2]);
            let k31 = l.u(31);
            let mut src = l.uop(Op::BitwiseAnd, &[ln, k31]);
            if l.wave64 {
                let lane = l.lane_index();
                let k32 = l.u(32);
                let half = l.uop(Op::BitwiseAnd, &[lane, k32]);
                src = l.uop(Op::BitwiseOr, &[half, src]);
            }
            let (val, ok) = l.cross_read_guard(data, src, false, guard);
            let z = l.u(0);
            let r = l.select_u(ok, val, z);
            l.put_vgpr(d, guard, r);
            Ok(())
        }
        "ds_read_u8" | "ds_read_i8" | "ds_read_u16" | "ds_read_i16" | "ds_read_u16_d16"
        | "ds_read_u16_d16_hi" | "ds_read_u8_d16" | "ds_read_u8_d16_hi" | "ds_read_i8_d16"
        | "ds_read_i8_d16_hi" => {
            let d = dst_reg.ok_or(())?;
            let kind = name.split('_').nth(2).ok_or(())?;
            let signed = kind.starts_with('i');
            let width = if kind.ends_with('8') { 8 } else { 16 };
            let ko = l.u(off16);
            let a = l.uop(Op::IAdd, &[address, ko]);
            let k3 = l.u(3);
            let byte = l.uop(Op::BitwiseAnd, &[a, k3]);
            let sh = l.uop(Op::ShiftLeftLogical, &[byte, k3]);
            let p = l.lds_word(address, off16)?;
            let w0 = l.lds_load(p);
            let word = if width == 16 {
                // A short at byte 3 also takes byte 0 of the next dword (unaligned mode, as gfx1036 reads it)
                let p1 = l.lds_word(address, off16 + 1)?;
                let w1 = l.lds_load(p1);
                let lo = l.uop(Op::ShiftRightLogical, &[w0, sh]);
                let k24 = l.u(24);
                let up = l.uop(Op::ShiftLeftLogical, &[w1, k24]);
                let k16 = l.u(16);
                let up = l.uop(Op::ShiftRightLogical, &[up, k16]);
                let cross = l.bop(Op::IEqual, &[byte, k3]);
                let both = l.uop(Op::BitwiseOr, &[lo, up]);
                let r = l.select_u(cross, both, lo);
                // a short ending past the allocation reads 0 as a whole
                match l.lds_next_ok(p1, address, off16 + 1) {
                    Some(ok1) => {
                        let out = l.bop(Op::LogicalNot, &[ok1]);
                        let drop = l.bop(Op::LogicalAnd, &[cross, out]);
                        let z = l.u(0);
                        l.select_u(drop, z, r)
                    }
                    None => r,
                }
            } else {
                l.uop(Op::ShiftRightLogical, &[w0, sh])
            };
            let (z, kw) = (l.u(0), l.u(width));
            let ext = if signed {
                Op::BitFieldSExtract
            } else {
                Op::BitFieldUExtract
            };
            let mut x = l.uop(ext, &[word, z, kw]);
            if name.contains("_d16") {
                // Into one half, the other kept (an i8 sign-extended to 16 bits)
                let old = l.get(Reg::V(d));
                let (o, k16) = (l.u(if name.ends_with("_hi") { 16 } else { 0 }), l.u(16));
                x = l.uop(Op::BitFieldInsert, &[old, x, o, k16]);
            }
            l.put_vgpr(d, guard, x);
            Ok(())
        }
        "ds_write_b8" | "ds_write_b16" | "ds_write_b8_d16_hi" | "ds_write_b16_d16_hi" => {
            // Into the dword with atomic and/or, so neighbouring bytes another lane writes are kept
            let d = data_reg(0)?;
            let mut v = l.get(Reg::V(d));
            if name.ends_with("d16_hi") {
                let k16 = l.u(16);
                v = l.uop(Op::ShiftRightLogical, &[v, k16]);
            }
            let width = if name.starts_with("ds_write_b8") {
                8
            } else {
                16
            };
            let ko = l.u(off16);
            let a = l.uop(Op::IAdd, &[address, ko]);
            let k3 = l.u(3);
            let byte = l.uop(Op::BitwiseAnd, &[a, k3]);
            let sh = l.uop(Op::ShiftLeftLogical, &[byte, k3]);
            let fm = l.u((1u32 << width) - 1);
            let field = l.uop(Op::BitwiseAnd, &[v, fm]);
            let merge = l.begin_if(go);
            let mask = l.uop(Op::ShiftLeftLogical, &[fm, sh]);
            let mut inv = l.uop(Op::Not, &[mask]);
            let mut vs = l.uop(Op::ShiftLeftLogical, &[field, sh]);
            let p = l.lds_word(address, off16)?;
            let cross = l.bop(Op::IEqual, &[byte, k3]);
            let p1 = l.lds_word(address, off16 + 1)?;
            // a short ending past the allocation is dropped as a whole
            let mut drop = None;
            if let (16, Some(ok1)) = (width, l.lds_next_ok(p1, address, off16 + 1)) {
                let out = l.bop(Op::LogicalNot, &[ok1]);
                let d = l.bop(Op::LogicalAnd, &[cross, out]);
                let (all, z) = (l.u(u32::MAX), l.u(0));
                inv = l.select_u(d, all, inv);
                vs = l.select_u(d, z, vs);
                drop = Some(d);
            }
            l.lds_atomic(p, "and", inv, None)?;
            l.lds_atomic(p, "or", vs, None)?;
            if width == 16 {
                let inner = l.begin_if(cross);
                let mut kff = l.u(0xFFFF_FF00);
                let k8 = l.u(8);
                let mut hi = l.uop(Op::ShiftRightLogical, &[field, k8]);
                if let Some(d) = drop {
                    let (all, z) = (l.u(u32::MAX), l.u(0));
                    kff = l.select_u(d, all, kff);
                    hi = l.select_u(d, z, hi);
                }
                l.lds_atomic(p1, "and", kff, None)?;
                l.lds_atomic(p1, "or", hi, None)?;
                l.end_if(inner);
            }
            l.end_if(merge);
            Ok(())
        }
        // LDS_BASE + offset + M0[15:0] + 4 * the lane in the wave (RDNA2 ISA)
        "ds_read_addtid_b32" | "ds_write_addtid_b32" => {
            let m0 = l.get(Reg::S(124));
            let km = l.u(0xFFFF);
            let base = l.uop(Op::BitwiseAnd, &[m0, km]);
            let lane = l.lane_index();
            let k2 = l.u(2);
            let lb = l.uop(Op::ShiftLeftLogical, &[lane, k2]);
            let a = l.uop(Op::IAdd, &[base, lb]);
            if name == "ds_read_addtid_b32" {
                let d = dst_reg.ok_or(())?;
                let p = l.lds_word(a, off16)?;
                let x = l.lds_load(p);
                l.put_vgpr(d, guard, x);
            } else {
                let d = data_reg(0)?;
                let x = l.get(Reg::V(d));
                let merge = l.begin_if(go);
                let p = l.lds_word(a, off16)?;
                l.m.emit(Op::Store, &[p, x]);
                l.end_if(merge);
            }
            Ok(())
        }
        // M = M op D on a 64-bit element, one 32-bit atomic per dword: a bitwise op leaves exactly the memory a 64-bit
        // one would; the _rtn_ form's old pair is two reads (tools/rdna2spirv.py)
        "ds_and_b64" | "ds_or_b64" | "ds_xor_b64" | "ds_and_rtn_b64" | "ds_or_rtn_b64"
        | "ds_xor_rtn_b64" | "ds_wrxchg_rtn_b64" => {
            let kind = match name.split('_').nth(1) {
                Some("and") => "and",
                Some("or") => "or",
                Some("xor") => "xor",
                _ => "swap",
            };
            let d0 = data_reg(0)?;
            let vals = [l.get(Reg::V(d0)), l.get(Reg::V(d0 + 1))];
            let merge = l.begin_if(go);
            let mut olds = Vec::new();
            for (k, &v) in vals.iter().enumerate() {
                let p = l.lds_word(address, off16 + 4 * k as u32)?;
                olds.push(l.lds_atomic(p, kind, v, None)?);
            }
            if name.contains("_rtn_") {
                let d = dst_reg.ok_or(())?;
                for (k, &o) in olds.iter().enumerate() {
                    l.set(Reg::V(d + k as u8), o);
                }
            }
            l.end_if(merge);
            Ok(())
        }
        // M = (M & ~DATA) | DATA2 as an AND then an OR: exact unless another lane's op on the dword lands between
        // them; the _rtn_ form returns the old M exactly (tools/rdna2spirv.py)
        "ds_mskor_b32" | "ds_mskor_rtn_b32" => {
            let (m, x) = (l.get(Reg::V(data_reg(0)?)), l.get(Reg::V(data_reg(1)?)));
            let inv = l.uop(Op::Not, &[m]);
            let merge = l.begin_if(go);
            let p = l.lds_word(address, off16)?;
            let old = l.lds_atomic(p, "and", inv, None)?;
            l.lds_atomic(p, "or", x, None)?;
            if name == "ds_mskor_rtn_b32" {
                let d = dst_reg.ok_or(())?;
                l.set(Reg::V(d), old);
            }
            l.end_if(merge);
            Ok(())
        }
        _ => {
            // Atomics: M = op(M, DATA); the _rtn_ forms return the old value
            let rtn = name.contains("_rtn_") || name == "ds_wrxchg_rtn_b32";
            let base = name.replace("_rtn_", "_");
            let kind = match base.as_str() {
                "ds_add_u32" => "add",
                "ds_sub_u32" => "sub",
                "ds_rsub_u32" => "rsub",
                "ds_inc_u32" => "inc",
                "ds_dec_u32" => "dec",
                "ds_min_i32" => "smin",
                "ds_max_i32" => "smax",
                "ds_min_u32" => "umin",
                "ds_max_u32" => "umax",
                "ds_and_b32" => "and",
                "ds_or_b32" => "or",
                "ds_xor_b32" => "xor",
                "ds_wrxchg_b32" | "ds_wrxchg_rtn_b32" => "swap",
                "ds_cmpst_b32" => "cmpswap",
                "ds_cmpst_f32" => "fcmpswap",
                "ds_add_f32" => "fadd",
                "ds_min_f32" => "fmin",
                "ds_max_f32" => "fmax",
                _ => return Err(()),
            };
            let d0 = data_reg(0)?;
            let v0 = l.get(Reg::V(d0));
            // ds_cmpst: DATA is the compare value, DATA2 the new one
            let (val, cmp) = if kind == "cmpswap" || kind == "fcmpswap" {
                let d1 = data_reg(1)?;
                (l.get(Reg::V(d1)), Some(v0))
            } else {
                (v0, None)
            };
            let merge = l.begin_if(go);
            let p = l.lds_word(address, off16)?;
            let old = l.lds_atomic(p, kind, val, cmp)?;
            if rtn {
                let d = dst_reg.ok_or(())?;
                l.set(Reg::V(d), old);
            }
            l.end_if(merge);
            Ok(())
        }
    }
}

// s_barrier: the workgroup meets, LDS ordered (the console orders it with s_waitcnt before)
pub fn barrier(l: &mut Lower) {
    let (wg, sem) = (l.u(WORKGROUP), l.u(0x108));
    l.m.emit(Op::ControlBarrier, &[wg, wg, sem]);
}

impl Lower<'_> {
    fn guard_bool_of(&mut self, guard: Option<Bool>) -> Id {
        match guard {
            Some(g) => self.guard_on(g),
            None => self.bk(true),
        }
    }

    // The lowest lane set in a lane mask
    fn first_lane_on(&mut self, lo: Id, hi: Id) -> Id {
        let l0 = self.ext(self.t.uint, crate::spirv::enums::Glsl::FindILsb, &[lo]);
        let h0 = self.ext(self.t.uint, crate::spirv::enums::Glsl::FindILsb, &[hi]);
        let k32 = self.u(32);
        let h32 = self.uop(Op::IAdd, &[h0, k32]);
        let has_lo = self.ne0(lo);
        self.select_u(has_lo, l0, h32)
    }
}
