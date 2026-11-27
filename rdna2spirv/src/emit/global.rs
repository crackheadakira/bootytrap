use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_shader::structure::Bool;

use super::compute::Lower;
use crate::spirv::builder::Id;
use crate::spirv::enums::{MemoryAccess, Op, StorageClass};

type R<T = ()> = Result<T, ()>;

const NULL: u8 = 125;

impl Lower<'_> {
    /// The VA a global_* instruction accesses (tools/rdna2spirv.py global_address): an SGPR pair plus the
    /// zero-extended 32-bit VGPR, or with saddr off a VGPR pair, plus the signed 12-bit offset; no bounds
    fn global_va(&mut self, inst: &Inst) -> R<Id> {
        let Fields::Flat {
            addr,
            saddr,
            offset,
            lds: false,
            ..
        } = inst.fields
        else {
            return Err(());
        };
        let Some(Operand::Vector { reg: vreg, .. }) = addr else {
            return Err(());
        };
        let wide = self.t.ulong;
        let k32 = self.ul(32);
        let join = |l: &mut Self, lo: Id, hi: Id| {
            let lo = l.op(Op::UConvert, wide, &[lo]);
            let hi = l.op(Op::UConvert, wide, &[hi]);
            let hi = l.op(Op::ShiftLeftLogical, wide, &[hi, k32]);
            l.op(Op::BitwiseOr, wide, &[hi, lo])
        };
        let va = match saddr {
            Some(Operand::Scalar { code, .. }) if code != NULL => {
                let (lo, hi) = (self.get(Reg::S(code)), self.get(Reg::S(code + 1)));
                let base = join(self, lo, hi);
                let v = self.get(Reg::V(vreg));
                let v64 = self.op(Op::UConvert, wide, &[v]);
                self.op(Op::IAdd, wide, &[base, v64])
            }
            _ => {
                let (lo, hi) = (self.get(Reg::V(vreg)), self.get(Reg::V(vreg + 1)));
                join(self, lo, hi)
            }
        };
        let k = self.ul(i64::from(offset) as u64);
        Ok(self.op(Op::IAdd, wide, &[va, k]))
    }

    fn va_words(&mut self, va: Id) -> Id {
        let wide = self.t.ulong;
        let hb = self.heap_base();
        let host = self.op(Op::IAdd, wide, &[hb, va]);
        let rt = self.m.runtime_array(self.t.uint, 4);
        let ptr = self.m.pointer(StorageClass::PhysicalStorageBuffer, rt);
        self.op(Op::ConvertUToPtr, ptr, &[host])
    }

    fn va_word(&mut self, arr: Id, k: u32) -> Id {
        let ptr = self
            .m
            .pointer(StorageClass::PhysicalStorageBuffer, self.t.uint);
        let kk = self.u(k);
        self.op(Op::AccessChain, ptr, &[arr, kk])
    }

    fn guarded(&mut self, guard: Option<Bool>) -> Id {
        match guard {
            Some(g) => self.guard_on(g),
            None => self.bk(true),
        }
    }

    fn put(&mut self, reg: u8, guard: Option<Bool>, x: Id) {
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

fn reg_of(o: Option<Operand>) -> R<u8> {
    match o {
        Some(Operand::Vector { reg, .. }) => Ok(reg),
        _ => Err(()),
    }
}

fn dwords(suffix: &str) -> Option<u32> {
    match suffix {
        "" => Some(1),
        _ => suffix.strip_prefix('x')?.parse().ok(),
    }
}

pub fn lower(l: &mut Lower, inst: &Inst, name: &str, guard: Option<Bool>) -> R {
    let Fields::Flat {
        dst, data, cache, ..
    } = inst.fields
    else {
        return Err(());
    };
    if !name.starts_with("global_") {
        return Err(());
    }
    let load = |l: &mut Lower, va: Id, words: u32, reg: u8| -> R {
        // Results first where the guard holds, then the loads where it does
        let go = l.guarded(guard);
        let merge = l.begin_if(go);
        let arr = l.va_words(va);
        for k in 0..words {
            let p = l.va_word(arr, k);
            let id = l.m.id();
            l.m.emit(
                Op::Load,
                &[l.t.uint, id, p, MemoryAccess::Aligned.word(), 4],
            );
            l.set(Reg::V(reg + k as u8), id);
        }
        l.end_if(merge);
        Ok(())
    };
    if let Some(n) = name.strip_prefix("global_load_dword").and_then(dwords) {
        let va = l.global_va(inst)?;
        return load(l, va, n, reg_of(dst)?);
    }
    if let Some(n) = name.strip_prefix("global_store_dword").and_then(dwords) {
        let va = l.global_va(inst)?;
        let d = reg_of(data)?;
        let vals: Vec<Id> = (0..n).map(|k| l.get(Reg::V(d + k as u8))).collect();
        let go = l.guarded(guard);
        let merge = l.begin_if(go);
        let arr = l.va_words(va);
        for (k, &v) in vals.iter().enumerate() {
            let p = l.va_word(arr, k as u32);
            l.m.emit(Op::Store, &[p, v, MemoryAccess::Aligned.word(), 4]);
        }
        l.end_if(merge);
        return Ok(());
    }
    if let Some(kind) = name.strip_prefix("global_atomic_") {
        // tools/rdna2spirv.py global_atomic: inactive lanes keep vdst; misaligned active ones (4 bytes, 8 for
        // _x2) leave memory alone and return 0
        let (kind, wide) = match kind.strip_suffix("_x2") {
            Some(k @ ("and" | "or" | "xor" | "swap")) => (k, true),
            Some(_) => return Err(()),
            None => (kind, false),
        };
        let va = l.global_va(inst)?;
        let d = reg_of(data)?;
        let n = if wide { 2 } else { 1 };
        let vals: Vec<Id> = (0..n).map(|k| l.get(Reg::V(d + k))).collect();
        let cmp = if kind == "cmpswap" || kind == "fcmpswap" {
            Some(l.get(Reg::V(d + 1)))
        } else {
            None
        };
        let lo = l.uop(Op::UConvert, &[va]);
        let km = l.u(if wide { 7 } else { 3 });
        let low = l.uop(Op::BitwiseAnd, &[lo, km]);
        let zero = l.u(0);
        let aligned = l.bop(Op::IEqual, &[low, zero]);
        let rtn = cache.glc;
        if rtn {
            let r = reg_of(dst)?;
            for k in 0..n {
                l.put(r + k, guard, zero);
            }
        }
        let g = l.guarded(guard);
        let go = l.bop(Op::LogicalAnd, &[g, aligned]);
        let merge = l.begin_if(go);
        let arr = l.va_words(va);
        for k in 0..n {
            let p = l.va_word(arr, u32::from(k));
            let old = l.atomic_word(p, kind, vals[usize::from(k)], cmp)?;
            if rtn {
                let r = reg_of(dst)?;
                l.set(Reg::V(r + k), old);
            }
        }
        l.end_if(merge);
        return Ok(());
    }
    match name {
        "global_load_ubyte"
        | "global_load_sbyte"
        | "global_load_ushort"
        | "global_load_sshort"
        | "global_load_ubyte_d16"
        | "global_load_ubyte_d16_hi"
        | "global_load_sbyte_d16"
        | "global_load_sbyte_d16_hi"
        | "global_load_short_d16"
        | "global_load_short_d16_hi" => {
            // d16: one 16-bit half of vdata, the other kept
            let half = name
                .contains("_d16")
                .then(|| u32::from(name.ends_with("_hi")));
            let name = match name {
                "global_load_short_d16" | "global_load_short_d16_hi" => "global_load_ushort",
                n => n.split("_d16").next().unwrap_or(n),
            };
            let va = l.global_va(inst)?;
            let reg = reg_of(dst)?;
            let old = l.get(Reg::V(reg));
            let wide = l.t.ulong;
            let alo = l.uop(Op::UConvert, &[va]);
            let k3 = l.u(3);
            let b3 = l.uop(Op::BitwiseAnd, &[alo, k3]);
            let sh = l.uop(Op::ShiftLeftLogical, &[b3, k3]);
            let b64 = l.op(Op::UConvert, wide, &[b3]);
            let aligned = l.op(Op::ISub, wide, &[va, b64]);
            let go = l.guarded(guard);
            let merge = l.begin_if(go);
            let arr = l.va_words(aligned);
            let p0 = l.va_word(arr, 0);
            let w0 = l.op(Op::Load, l.t.uint, &[p0, MemoryAccess::Aligned.word(), 4]);
            let short = name.ends_with("short");
            let raw = if short {
                // A short at byte 3 takes byte 0 of the next dword
                let cross = l.bop(Op::IEqual, &[b3, k3]);
                let one = l.u(1);
                let z = l.u(0);
                let i1 = l.select_u(cross, one, z);
                let ptr = l.m.pointer(StorageClass::PhysicalStorageBuffer, l.t.uint);
                let p1 = l.op(Op::AccessChain, ptr, &[arr, i1]);
                let w1 = l.op(Op::Load, l.t.uint, &[p1, MemoryAccess::Aligned.word(), 4]);
                let lo = l.uop(Op::ShiftRightLogical, &[w0, sh]);
                let k8 = l.u(8);
                let hb = l.uop(Op::BitFieldUExtract, &[w1, z, k8]);
                let hs = l.uop(Op::ShiftLeftLogical, &[hb, k8]);
                let both = l.uop(Op::BitwiseOr, &[lo, hs]);
                l.select_u(cross, both, lo)
            } else {
                l.uop(Op::ShiftRightLogical, &[w0, sh])
            };
            let (z, kw) = (l.u(0), l.u(if short { 16 } else { 8 }));
            let ext = if name.contains("_s") {
                Op::BitFieldSExtract
            } else {
                Op::BitFieldUExtract
            };
            let x = l.uop(ext, &[raw, z, kw]);
            let x = match half {
                Some(h) => {
                    let (o, k16) = (l.u(16 * h), l.u(16));
                    l.uop(Op::BitFieldInsert, &[old, x, o, k16])
                }
                None => x,
            };
            l.set(Reg::V(reg), x);
            l.end_if(merge);
            Ok(())
        }
        "global_store_byte"
        | "global_store_short"
        | "global_store_byte_d16_hi"
        | "global_store_short_d16_hi" => {
            // Merged into the dword with atomic and/or, the neighbours kept; a short at byte 3 reaches the next dword
            let va = l.global_va(inst)?;
            let d = reg_of(data)?;
            let mut v = l.get(Reg::V(d));
            if name.ends_with("d16_hi") {
                let k16 = l.u(16);
                v = l.uop(Op::ShiftRightLogical, &[v, k16]);
            }
            let short = name.contains("short");
            let wide = l.t.ulong;
            let alo = l.uop(Op::UConvert, &[va]);
            let k3 = l.u(3);
            let b3 = l.uop(Op::BitwiseAnd, &[alo, k3]);
            let sh = l.uop(Op::ShiftLeftLogical, &[b3, k3]);
            let b64 = l.op(Op::UConvert, wide, &[b3]);
            let aligned = l.op(Op::ISub, wide, &[va, b64]);
            let fm = l.u(if short { 0xFFFF } else { 0xFF });
            let field = l.uop(Op::BitwiseAnd, &[v, fm]);
            let go = l.guarded(guard);
            let merge = l.begin_if(go);
            let arr = l.va_words(aligned);
            let p = l.va_word(arr, 0);
            let mask = l.uop(Op::ShiftLeftLogical, &[fm, sh]);
            let inv = l.uop(Op::Not, &[mask]);
            let vs = l.uop(Op::ShiftLeftLogical, &[field, sh]);
            l.atomic_word(p, "and", inv, None)?;
            l.atomic_word(p, "or", vs, None)?;
            if short {
                let cross = l.bop(Op::IEqual, &[b3, k3]);
                let inner = l.begin_if(cross);
                let p1 = l.va_word(arr, 1);
                let kff = l.u(0xFFFF_FF00);
                let k8 = l.u(8);
                let hi = l.uop(Op::ShiftRightLogical, &[field, k8]);
                l.atomic_word(p1, "and", kff, None)?;
                l.atomic_word(p1, "or", hi, None)?;
                l.end_if(inner);
            }
            l.end_if(merge);
            Ok(())
        }
        _ => Err(()),
    }
}
