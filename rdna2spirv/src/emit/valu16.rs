use victory_shader::gfx10::Operand;
use victory_shader::ir::{Inst, Reg};

use super::compute::Lower;
use super::insn::V;
use crate::spirv::builder::Id;
use crate::spirv::enums::{Glsl, Op};

type R<T = ()> = Result<T, ()>;

// GFX10 inline float constants of a 16-bit operation are f16 values
const F16_INLINE: [u32; 9] = [
    0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
];

/// 16-bit operations, f16 conversions, the class test and lane reads and writes; `None` when `name` is none of them
pub fn lower(l: &mut Lower, inst: &Inst, name: &str, w: &V) -> Option<R> {
    let v = w.v;
    let r = match name {
        "v_cvt_f32_f16" => (|| {
            let f = l.half_f(w, 0)?;
            let r = l.out_f(v, f);
            l.write_v(w, 0, r)
        })(),
        "v_cvt_f16_f32" => (|| {
            let f = l.src_f(v, 0)?;
            let f = l.f16_omod_clamp(w, f);
            let h = l.f16_bits(f, false);
            l.write_half(w, h)
        })(),
        "v_cvt_pkrtz_f16_f32" => (|| {
            let (a, b) = (l.src_f(v, 0)?, l.src_f(v, 1)?);
            let (lo, hi) = (l.f16_bits(a, true), l.f16_bits(b, true));
            let k16 = l.u(16);
            let hi = l.uop(Op::ShiftLeftLogical, &[hi, k16]);
            let r = l.uop(Op::BitwiseOr, &[lo, hi]);
            l.write_v(w, 0, r)
        })(),
        "v_cvt_f16_u16" | "v_cvt_f16_i16" | "v_cvt_u16_f16" | "v_cvt_i16_f16" => return None,
        // f16 sums, differences and products are exact in f32 and round once (VIctory's valu16)
        "v_add_f16" | "v_sub_f16" | "v_subrev_f16" | "v_mul_f16" | "v_max_f16" | "v_min_f16" => {
            (|| {
                let (a, b) = (l.half_f(w, 0)?, l.half_f(w, 1)?);
                let r = match name {
                    "v_add_f16" => l.fop(Op::FAdd, &[a, b]),
                    "v_sub_f16" => l.fop(Op::FSub, &[a, b]),
                    "v_subrev_f16" => l.fop(Op::FSub, &[b, a]),
                    "v_mul_f16" => l.fop(Op::FMul, &[a, b]),
                    "v_max_f16" => l.ext(l.t.float, Glsl::NMax, &[a, b]),
                    _ => l.ext(l.t.float, Glsl::NMin, &[a, b]),
                };
                let r = l.f16_omod_clamp(w, r);
                let h = l.f16_bits(r, false);
                l.write_half(w, h)
            })()
        }
        "v_mad_u32_u16" | "v_mad_i32_i16" => (|| {
            let signed = name == "v_mad_i32_i16";
            let (a, b) = (l.half_int(w, 0, signed)?, l.half_int(w, 1, signed)?);
            let c = l.src_u(v, 2)?;
            let p = l.uop(Op::IMul, &[a, b]);
            let r = l.uop(Op::IAdd, &[p, c]);
            l.write_v(w, 0, r)
        })(),
        "v_fma_mix_f32" => (|| {
            let mut x = [0; 3];
            for (k, slot) in x.iter_mut().enumerate() {
                *slot = l.mix_src(w, k)?;
            }
            let r = l.ext(l.t.float, Glsl::Fma, &x);
            let r = l.out_f(v, r);
            l.write_v(w, 0, r)
        })(),
        "v_cmp_class_f32" | "v_cmpx_class_f32" | "v_cmp_class_f16" | "v_cmpx_class_f16" => (|| {
            let half = name.ends_with("f16");
            let bits = if half {
                l.half_src(w, 0, true)?
            } else {
                l.src_u(v, 0)?
            };
            let mask = l.src_u(v, 1)?;
            let class = l.float_class(bits, half);
            let t = l.uop(Op::ShiftRightLogical, &[mask, class]);
            let one = l.u(1);
            let t = l.uop(Op::BitwiseAnd, &[t, one]);
            let bit = l.ne0(t);
            l.compare_result(inst, w, name, bit)
        })(
        ),
        "v_readlane_b32" => (|| {
            if let Some(&kept) = inst.writes.first().and_then(|w| l.st.restored.get(&w.1)) {
                let x = l.kept(kept)?;
                return l.write_dst_scalar(v.dst, x);
            }
            let x = l.src_u(v, 0)?;
            let lane = l.src_u(v, 1)?;
            let k = l.u(if l.wave64 { 63 } else { 31 });
            let lane = l.uop(Op::BitwiseAnd, &[lane, k]);
            let r = l.broadcast(x, lane);
            l.write_dst_scalar(v.dst, r)
        })(),
        // The set bits of the mask in lanes below this one (lo: lanes 0-31, hi: 32-63), plus src1
        "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => (|| {
            let (mask, acc) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
            let lane = l.lane_index();
            let base = l.u(if name == "v_mbcnt_lo_u32_b32" { 0 } else { 32 });
            let rel = l.uop(Op::ISub, &[lane, base]);
            let k32 = l.u(32);
            let below = l.bop(Op::ULessThan, &[lane, base]);
            let inside = l.bop(Op::ULessThan, &[rel, k32]);
            let one = l.u(1);
            let k31 = l.u(31);
            let sh = l.uop(Op::BitwiseAnd, &[rel, k31]);
            let bit = l.uop(Op::ShiftLeftLogical, &[one, sh]);
            let part = l.uop(Op::ISub, &[bit, one]);
            let (zero, all) = (l.u(0), l.u(u32::MAX));
            let m = l.select_u(inside, part, all);
            let m = l.select_u(below, zero, m);
            let set = l.uop(Op::BitwiseAnd, &[mask, m]);
            let n = l.uop(Op::BitCount, &[set]);
            let r = l.uop(Op::IAdd, &[n, acc]);
            l.write_v(w, 0, r)
        })(),
        "v_swap_b32" => (|| {
            let Some(Operand::Vector { reg: d, .. }) = v.dst else {
                return Err(());
            };
            let Some(&Operand::Vector { reg: s0, .. }) = v.src.first() else {
                return Err(());
            };
            let (a, b) = (l.get(Reg::V(d)), l.get(Reg::V(s0)));
            let (a2, b2) = match w.guard {
                Some(g) => {
                    let c = l.boolean(g);
                    (l.select_u(c, b, a), l.select_u(c, a, b))
                }
                None => (b, a),
            };
            l.set(Reg::V(d), a2);
            l.set(Reg::V(s0), b2);
            Ok(())
        })(),
        "v_writelane_b32" => (|| {
            // The console writes the lane whatever EXEC holds: no guard
            let x = l.src_u(v, 0)?;
            let lane = l.src_u(v, 1)?;
            let k = l.u(if l.wave64 { 63 } else { 31 });
            let lane = l.uop(Op::BitwiseAnd, &[lane, k]);
            let me = l.lane_index();
            let here = l.bop(Op::IEqual, &[me, lane]);
            let Some(Operand::Vector { reg, .. }) = v.dst else {
                return Err(());
            };
            let old = l.get(Reg::V(reg));
            let r = l.select_u(here, x, old);
            l.set(Reg::V(reg), r);
            Ok(())
        })(),
        _ if name.starts_with("v_cmp")
            && ["_f16", "_i16", "_u16"].iter().any(|s| name.ends_with(s)) =>
        {
            (|| {
                let rest = name
                    .trim_start_matches("v_cmpx_")
                    .trim_start_matches("v_cmp_");
                let (rel, ty) = rest.rsplit_once('_').ok_or(())?;
                let bit = if ty == "f16" {
                    let (a, b) = (l.half_f(w, 0)?, l.half_f(w, 1)?);
                    super::insn::float_compare(l, rel, a, b)?
                } else {
                    let signed = ty == "i16";
                    let (a, b) = (l.half_int(w, 0, signed)?, l.half_int(w, 1, signed)?);
                    super::insn::int_compare(l, rel, signed, a, b)?
                };
                l.compare_result(inst, w, name, bit)
            })()
        }
        _ => return None,
    };
    Some(r)
}

impl Lower<'_> {
    /// Source `k` of a 16-bit operation in the low 16 bits, the rest 0: op_sel or an SDWA word select picks the high
    /// half; `float` reads inline float constants as f16
    pub(super) fn half_src(&mut self, w: &V, k: usize, float: bool) -> R<Id> {
        let v = w.v;
        let o = *v.src.get(k).ok_or(())?;
        let mut high = v.opsel >> k & 1 != 0;
        if let Some(sd) = v.sdwa.filter(|_| k < 2) {
            match sd.src_sel[k] {
                4 | 6 => {}
                5 => high = true,
                _ => return Err(()),
            }
        }
        let x = match o {
            Operand::Const(c @ 240..=248) if float => self.u(F16_INLINE[usize::from(c - 240)]),
            o => self.word(&o, 0)?,
        };
        let x = if high {
            let k16 = self.u(16);
            self.uop(Op::ShiftRightLogical, &[x, k16])
        } else {
            x
        };
        let m = self.u(0xFFFF);
        Ok(self.uop(Op::BitwiseAnd, &[x, m]))
    }

    fn half_int(&mut self, w: &V, k: usize, signed: bool) -> R<Id> {
        let h = self.half_src(w, k, false)?;
        if !signed {
            return Ok(h);
        }
        let (z, k16) = (self.u(0), self.u(16));
        Ok(self.uop(Op::BitFieldSExtract, &[h, z, k16]))
    }

    /// An f16 source as an f32 (exact) with its abs and neg modifiers
    pub(super) fn half_f(&mut self, w: &V, k: usize) -> R<Id> {
        let h = self.half_src(w, k, true)?;
        let mut f = self.f16_to_f32(h);
        if w.v.abs >> k & 1 != 0 {
            f = self.ext(self.t.float, Glsl::FAbs, &[f]);
        }
        if w.v.neg >> k & 1 != 0 {
            f = self.fop(Op::FNegate, &[f]);
        }
        Ok(f)
    }

    fn f16_to_f32(&mut self, h: Id) -> Id {
        let v2 = self.m.vector(self.t.float, 2);
        let pair = self.ext(v2, Glsl::UnpackHalf2x16, &[h]);
        self.m.value(Op::CompositeExtract, self.t.float, &[pair, 0])
    }

    // v_fma_mix: op_sel_hi says which sources are f16 (op_sel then picks their half), neg_hi is the absolute value
    fn mix_src(&mut self, w: &V, k: usize) -> R<Id> {
        let v = w.v;
        let mut f = if v.opsel_hi >> k & 1 != 0 {
            let h = self.half_src(w, k, true)?;
            self.f16_to_f32(h)
        } else {
            let u = self.word(v.src.get(k).ok_or(())?, 0)?;
            self.tof(u)
        };
        if v.neg_hi >> k & 1 != 0 {
            f = self.ext(self.t.float, Glsl::FAbs, &[f]);
        }
        if v.neg >> k & 1 != 0 {
            f = self.fop(Op::FNegate, &[f]);
        }
        Ok(f)
    }

    fn f16_omod_clamp(&mut self, w: &V, mut f: Id) -> Id {
        if w.v.clamp {
            let (z, o) = (self.fk(0.0), self.fk(1.0));
            f = self.ext(self.t.float, Glsl::FClamp, &[f, z, o]);
        }
        f
    }

    /// f32 -> f16 bits with integer operations only (tools/rdna2spirv.py f16_bits): nearest even with |x| >= 65520
    /// to inf, or toward zero with finite values past the range at 65504; f16 denormals made, f32 denormals 0, NaN
    /// quiet with its top payload bits
    pub(super) fn f16_bits(&mut self, f: Id, rtz: bool) -> Id {
        let x = self.tou(f);
        let k16 = self.u(16);
        let sgn = self.uop(Op::ShiftRightLogical, &[x, k16]);
        let k8000 = self.u(0x8000);
        let sg = self.uop(Op::BitwiseAnd, &[sgn, k8000]);
        let k7f = self.u(0x7FFF_FFFF);
        let a = self.uop(Op::BitwiseAnd, &[x, k7f]);
        let rebias = self.u(0x3800_0000);
        let m = self.uop(Op::ISub, &[a, rebias]);
        let k13 = self.u(13);
        let nh = if rtz {
            self.uop(Op::ShiftRightLogical, &[m, k13])
        } else {
            let one = self.u(1);
            let lsb = self.uop(Op::BitFieldUExtract, &[m, k13, one]);
            let kfff = self.u(0xFFF);
            let bias = self.uop(Op::IAdd, &[lsb, kfff]);
            let mb = self.uop(Op::IAdd, &[m, bias]);
            self.uop(Op::ShiftRightLogical, &[mb, k13])
        };
        let k23 = self.u(23);
        let e = self.uop(Op::ShiftRightLogical, &[a, k23]);
        let kman = self.u(0x7F_FFFF);
        let man = self.uop(Op::BitwiseAnd, &[a, kman]);
        let hidden = self.u(0x80_0000);
        let man = self.uop(Op::BitwiseOr, &[man, hidden]);
        let k126 = self.u(126);
        let sh = self.uop(Op::ISub, &[k126, e]);
        let k25 = self.u(25);
        let short = self.bop(Op::ULessThan, &[sh, k25]);
        let shc = self.select_u(short, sh, k25);
        let mut sub = self.uop(Op::ShiftRightLogical, &[man, shc]);
        if !rtz {
            let one = self.u(1);
            let bit = self.uop(Op::ShiftLeftLogical, &[one, shc]);
            let half = self.uop(Op::ShiftRightLogical, &[bit, one]);
            let below = self.uop(Op::ISub, &[half, one]);
            let odd = self.uop(Op::BitwiseAnd, &[sub, one]);
            let bias = self.uop(Op::IAdd, &[below, odd]);
            let mb = self.uop(Op::IAdd, &[man, bias]);
            sub = self.uop(Op::ShiftRightLogical, &[mb, shc]);
        }
        let kn = self.u(0x3880_0000);
        let isn = self.bop(Op::UGreaterThanEqual, &[a, kn]);
        let r = self.select_u(isn, nh, sub);
        let r = if rtz {
            let kbig = self.u(0x4780_0000);
            let big = self.bop(Op::UGreaterThanEqual, &[a, kbig]);
            let kmax = self.u(0x7BFF);
            let r = self.select_u(big, kmax, r);
            let kinf = self.u(0x7F80_0000);
            let isinf = self.bop(Op::IEqual, &[a, kinf]);
            let k7c = self.u(0x7C00);
            self.select_u(isinf, k7c, r)
        } else {
            let kbig = self.u(0x477F_F000);
            let big = self.bop(Op::UGreaterThanEqual, &[a, kbig]);
            let k7c = self.u(0x7C00);
            self.select_u(big, k7c, r)
        };
        let pay = self.uop(Op::ShiftRightLogical, &[a, k13]);
        let k3ff = self.u(0x3FF);
        let pay = self.uop(Op::BitwiseAnd, &[pay, k3ff]);
        let kq = self.u(0x7E00);
        let nanb = self.uop(Op::BitwiseOr, &[pay, kq]);
        let kinf = self.u(0x7F80_0000);
        let isnan = self.bop(Op::UGreaterThan, &[a, kinf]);
        let r = self.select_u(isnan, nanb, r);
        self.uop(Op::BitwiseOr, &[r, sg])
    }

    /// A 16-bit result into the destination's low half, or its high half with op_sel bit 3 or an SDWA WORD_1
    /// select; the other half is kept (GFX10), or zero with an SDWA pad
    pub(super) fn write_half(&mut self, w: &V, x: Id) -> R {
        let v = w.v;
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err(());
        };
        let mut high = v.opsel >> 3 & 1 != 0;
        let mut keep = true;
        if let Some(sd) = v.sdwa {
            match (sd.dst_sel, sd.dst_unused) {
                (4, 2) => {}
                (5, 2) => high = true,
                (4 | 6, _) => keep = false,
                (5, _) => (high, keep) = (true, false),
                _ => return Err(()),
            }
        }
        let old = if keep {
            self.get(Reg::V(reg))
        } else {
            self.u(0)
        };
        let (o, k16) = (self.u(if high { 16 } else { 0 }), self.u(16));
        let r = self.uop(Op::BitFieldInsert, &[old, x, o, k16]);
        let plain = V {
            v: &victory_shader::gfx10::Valu {
                dst: v.dst,
                ..Default::default()
            },
            guard: w.guard,
        };
        self.write_v(&plain, 0, r)
    }

    /// The class bit index of v_cmp_class: 0 sNaN, 1 qNaN, 2 -inf, 3 -normal, 4 -denormal, 5 -0, 6 +0, 7 +denormal,
    /// 8 +normal, 9 +inf
    fn float_class(&mut self, bits: Id, half: bool) -> Id {
        let (ebits, mbits) = if half { (5, 10) } else { (8, 23) };
        let (km, ke, kmw, kew) = (self.u(0), self.u(mbits), self.u(mbits), self.u(ebits));
        let man = self.uop(Op::BitFieldUExtract, &[bits, km, kmw]);
        let exp = self.uop(Op::BitFieldUExtract, &[bits, ke, kew]);
        let (ks, one) = (self.u(mbits + ebits), self.u(1));
        let sign = self.uop(Op::BitFieldUExtract, &[bits, ks, one]);
        let neg = self.ne0(sign);
        let pick = |l: &mut Self, n: u32, p: u32| {
            let (n, p) = (l.u(n), l.u(p));
            l.select_u(neg, n, p)
        };
        let normal = pick(self, 3, 8);
        let denorm = pick(self, 4, 7);
        let zero = pick(self, 5, 6);
        let inf = pick(self, 2, 9);
        let kq = self.u(mbits - 1);
        let quiet = self.uop(Op::BitFieldUExtract, &[bits, kq, one]);
        let emax = self.u((1 << ebits) - 1);
        let top = self.bop(Op::IEqual, &[exp, emax]);
        let z = self.u(0);
        let bottom = self.bop(Op::IEqual, &[exp, z]);
        let man0 = self.bop(Op::IEqual, &[man, z]);
        let special = self.select_u(man0, inf, quiet);
        let low = self.select_u(man0, zero, denorm);
        let r = self.select_u(bottom, low, normal);
        self.select_u(top, special, r)
    }

    fn compare_result(&mut self, inst: &Inst, w: &V, name: &str, bit: Id) -> R {
        let dst = if name.starts_with("v_cmpx") {
            Some(Operand::Scalar {
                code: victory_shader::ir::EXEC,
                dwords: 1,
            })
        } else {
            w.v.dst
        };
        self.write_mask(inst, w, dst, bit)
    }

    fn write_dst_scalar(&mut self, dst: Option<Operand>, x: Id) -> R {
        match dst {
            Some(Operand::Scalar { code, .. }) if code <= 127 => {
                self.set(Reg::S(code), x);
                Ok(())
            }
            Some(Operand::Scalar { code: 125, .. }) => Ok(()),
            _ => Err(()),
        }
    }
}
