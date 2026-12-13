use victory_shader::gfx10::{Encoding, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_shader::structure::Bool;

use super::compute::Lower;
use super::insn::V;
use crate::spirv::builder::Id;
use crate::spirv::enums::{Glsl, Op};

type R<T = ()> = Result<T, ()>;

// GFX10 inline float constants of a 16-bit operation are f16 values
pub(super) const F16_INLINE: [u32; 9] = [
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
        // Rounded, then the omod on the f16 (f16_omod), then the clamp, as an RX 6800 applies them
        "v_cvt_f16_f32" => (|| {
            let f = l.src_f(v, 0)?;
            let h = l.f16_res(f);
            let mut h = l.f16_omod(v.omod, h);
            if v.clamp {
                let f = l.f16_to_f32(h);
                let c = l.dx10_clamp(f);
                h = l.f16_bits(c, false);
            }
            l.write_half(w, h)
        })(),
        "v_cvt_pkrtz_f16_f32" => (|| {
            let (ua, ub) = (l.src_bits(v, 0)?, l.src_bits(v, 1)?);
            let (a, b) = (l.tof(ua), l.tof(ub));
            let constant = l.m.constant_value(ua).is_some() && l.m.constant_value(ub).is_some();
            let r = if super::native(super::Native::F16Pack) && !constant {
                let v2 = l.m.vector(l.t.float, 2);
                let pair = l.op(Op::CompositeConstruct, v2, &[a, b]);
                l.ext(l.t.uint, Glsl::PackHalf2x16, &[pair])
            } else {
                let (lo, hi) = (l.f16_bits(a, true), l.f16_bits(b, true));
                let k16 = l.u(16);
                let hi = l.uop(Op::ShiftLeftLogical, &[hi, k16]);
                l.uop(Op::BitwiseOr, &[lo, hi])
            };
            l.write_v(w, 0, r)?;
            if let (None | Some(Bool::TRUE), None, Some(Operand::Vector { reg, .. })) =
                (w.guard, v.sdwa, v.dst)
            {
                let id = l.get(Reg::V(reg));
                l.pk_sources.insert(id, (ua, ub));
            }
            Ok(())
        })(),
        // the low half (op_sel / SDWA pick halves), the other half of the destination kept; int -> f16 rounds as
        // every f16 result after omod and clamp; f16 -> int truncates, saturates to 16 bits (infinities too) and
        // gives 0 for NaN, output modifiers refused (tools/rdna2spirv.py)
        "v_cvt_f16_u16" | "v_cvt_f16_i16" => (|| {
            let signed = name == "v_cvt_f16_i16";
            let x = l.half_int(w, 0, signed)?;
            let f = if signed {
                l.fop(Op::ConvertSToF, &[x])
            } else {
                l.fop(Op::ConvertUToF, &[x])
            };
            let f = l.f16_omod_clamp(w, f);
            let h = l.f16_res(f);
            l.write_half(w, h)
        })(),
        "v_cvt_u16_f16" | "v_cvt_i16_f16" => (|| {
            if v.clamp || v.omod != 0 {
                return Err(());
            }
            let signed = name == "v_cvt_i16_f16";
            let x = l.half_f(w, 0)?;
            let nan = l.bop(Op::IsNan, &[x]);
            let z = l.fk(0.0);
            let x = l.op(Op::Select, l.t.float, &[nan, z, x]);
            let t = l.ext(l.t.float, Glsl::Trunc, &[x]);
            let (lo, hi) = if signed {
                (l.fk(-32768.0), l.fk(32767.0))
            } else {
                (l.fk(0.0), l.fk(65535.0))
            };
            let c = l.ext(l.t.float, Glsl::FClamp, &[t, lo, hi]);
            let u = if signed {
                let si = l.m.int(32, true);
                let i = l.op(Op::ConvertFToS, si, &[c]);
                l.op(Op::Bitcast, l.t.uint, &[i])
            } else {
                l.op(Op::ConvertFToU, l.t.uint, &[c])
            };
            let km = l.u(0xFFFF);
            let h = l.uop(Op::BitwiseAnd, &[u, km]);
            l.write_half(w, h)
        })(),
        // f16 sums, differences and products are exact in f32 and round once (VIctory's valu16)
        "v_add_f16" | "v_sub_f16" | "v_subrev_f16" | "v_mul_f16" | "v_max_f16" | "v_min_f16" => {
            (|| {
                let (a, b) = (l.half_f(w, 0)?, l.half_f(w, 1)?);
                let r = match name {
                    "v_add_f16" => l.add_f16(a, b),
                    "v_sub_f16" => {
                        let nb = l.fop(Op::FNegate, &[b]);
                        l.add_f16(a, nb)
                    }
                    "v_subrev_f16" => {
                        let na = l.fop(Op::FNegate, &[a]);
                        l.add_f16(b, na)
                    }
                    "v_mul_f16" => l.fop(Op::FMul, &[a, b]),
                    "v_max_f16" => l.ext(l.t.float, Glsl::NMax, &[a, b]),
                    _ => l.ext(l.t.float, Glsl::NMin, &[a, b]),
                };
                let r = l.f16_omod_clamp(w, r);
                let mut h = l.f16_res(r);
                if name.starts_with("v_max") || name.starts_with("v_min") {
                    h = l.f16_all_nan_src0(w, &[a, b], h)?;
                }
                l.write_half(w, h)
            })()
        }
        "v_lshrrev_b16" | "v_lshlrev_b16" | "v_ashrrev_i16" | "v_add_u16" | "v_sub_u16"
        | "v_subrev_u16" | "v_mul_lo_u16" | "v_max_u16" | "v_min_u16" | "v_max_i16"
        | "v_min_i16" | "v_add_nc_u16" | "v_sub_nc_u16" | "v_add_nc_i16" | "v_sub_nc_i16" => {
            (|| {
                let signed = name.ends_with("i16");
                let (x, y) = (l.half_int(w, 0, signed)?, l.half_int(w, 1, signed)?);
                let r = match name {
                    "v_lshrrev_b16" | "v_lshlrev_b16" | "v_ashrrev_i16" => {
                        let k15 = l.u(15);
                        let sh = l.uop(Op::BitwiseAnd, &[x, k15]);
                        let op = match name {
                            "v_lshrrev_b16" => Op::ShiftRightLogical,
                            "v_lshlrev_b16" => Op::ShiftLeftLogical,
                            _ => Op::ShiftRightArithmetic,
                        };
                        l.uop(op, &[y, sh])
                    }
                    "v_add_u16" | "v_add_nc_u16" | "v_add_nc_i16" => l.uop(Op::IAdd, &[x, y]),
                    "v_sub_u16" | "v_sub_nc_u16" | "v_sub_nc_i16" => l.uop(Op::ISub, &[x, y]),
                    "v_subrev_u16" => l.uop(Op::ISub, &[y, x]),
                    "v_mul_lo_u16" => l.uop(Op::IMul, &[x, y]),
                    "v_max_u16" => l.ext(l.t.uint, Glsl::UMax, &[x, y]),
                    "v_min_u16" => l.ext(l.t.uint, Glsl::UMin, &[x, y]),
                    "v_max_i16" => l.ext(l.t.uint, Glsl::SMax, &[x, y]),
                    _ => l.ext(l.t.uint, Glsl::SMin, &[x, y]),
                };
                let r = if v.clamp {
                    match name {
                        // the exact sum of the 16-bit values saturates
                        "v_add_u16" | "v_add_nc_u16" => {
                            let m = l.u(0xFFFF);
                            l.ext(l.t.uint, Glsl::UMin, &[r, m])
                        }
                        "v_sub_u16" | "v_sub_nc_u16" | "v_subrev_u16" => {
                            let (z, m) = (l.u(0), l.u(0xFFFF));
                            let under = l.bop(Op::UGreaterThan, &[r, m]);
                            l.select_u(under, z, r)
                        }
                        "v_add_nc_i16" | "v_sub_nc_i16" => {
                            let (lo, hi) = (l.u(0xFFFF_8000), l.u(0x7FFF));
                            let r = l.ext(l.t.uint, Glsl::SMax, &[r, lo]);
                            l.ext(l.t.uint, Glsl::SMin, &[r, hi])
                        }
                        _ => return Err(()),
                    }
                } else {
                    r
                };
                let m = l.u(0xFFFF);
                let r = l.uop(Op::BitwiseAnd, &[r, m]);
                l.write_lo16(inst, w, r)
            })()
        }
        // tools/rdna2spirv.py: each half from op_sel / op_sel_hi, computed alone and wrapped to 16 bits; clamp
        // saturates add, sub and mad (a no-op on mul_lo, max, min, measured on gfx1036); constants are dwords
        "v_pk_add_u16" | "v_pk_add_i16" | "v_pk_sub_u16" | "v_pk_sub_i16" | "v_pk_mul_lo_u16"
        | "v_pk_mad_u16" | "v_pk_mad_i16" | "v_pk_max_u16" | "v_pk_max_i16" | "v_pk_min_u16"
        | "v_pk_min_i16" => (|| {
            if v.neg != 0 || v.neg_hi != 0 {
                return Err(());
            }
            let ns = if name.contains("_mad_") { 3 } else { 2 };
            let kind = name["v_pk_".len()..].rsplit_once('_').map_or("", |x| x.0);
            let signed = name.ends_with("i16");
            let clamp = v.clamp && matches!(kind, "add" | "sub" | "mad");
            let srcs: Vec<Id> = (0..ns).map(|k| l.src_u(v, k)).collect::<R<_>>()?;
            let mut halves = [0; 2];
            for (h, sel) in [v.opsel, v.opsel_hi].into_iter().enumerate() {
                let mut x = Vec::new();
                for (k, &src) in srcs.iter().enumerate() {
                    let (z, k16) = (l.u(0), l.u(16));
                    x.push(match (sel >> k & 1 != 0, signed) {
                        (true, true) => l.uop(Op::ShiftRightArithmetic, &[src, k16]),
                        (true, false) => l.uop(Op::ShiftRightLogical, &[src, k16]),
                        (false, true) => l.uop(Op::BitFieldSExtract, &[src, z, k16]),
                        (false, false) => l.uop(Op::BitFieldUExtract, &[src, z, k16]),
                    });
                }
                let mut r = match kind {
                    "add" => l.uop(Op::IAdd, &[x[0], x[1]]),
                    "sub" => l.uop(Op::ISub, &[x[0], x[1]]),
                    "mul_lo" => {
                        // ((x << 16) * y) >> 16, not (x * y) & 0xffff: an AMD driver dropped that mask
                        let k16 = l.u(16);
                        let xs = l.uop(Op::ShiftLeftLogical, &[x[0], k16]);
                        let p = l.uop(Op::IMul, &[xs, x[1]]);
                        l.uop(Op::ShiftRightLogical, &[p, k16])
                    }
                    "mad" => {
                        let p = l.uop(Op::IMul, &[x[0], x[1]]);
                        l.uop(Op::IAdd, &[p, x[2]])
                    }
                    "max" if signed => l.ext(l.t.uint, Glsl::SMax, &[x[0], x[1]]),
                    "max" => l.ext(l.t.uint, Glsl::UMax, &[x[0], x[1]]),
                    _ if signed => l.ext(l.t.uint, Glsl::SMin, &[x[0], x[1]]),
                    _ => l.ext(l.t.uint, Glsl::UMin, &[x[0], x[1]]),
                };
                if clamp {
                    r = if signed {
                        let (lo, hi) = (l.u(0xFFFF_8000), l.u(0x7FFF));
                        l.ext(l.t.uint, Glsl::SClamp, &[r, lo, hi])
                    } else if kind == "sub" {
                        let lt = l.bop(Op::ULessThan, &[x[0], x[1]]);
                        let z = l.u(0);
                        l.select_u(lt, z, r)
                    } else {
                        let m = l.u(0xFFFF);
                        l.ext(l.t.uint, Glsl::UMin, &[r, m])
                    };
                }
                let m = l.u(0xFFFF);
                halves[h] = l.uop(Op::BitwiseAnd, &[r, m]);
            }
            let k16 = l.u(16);
            let hi = l.uop(Op::ShiftLeftLogical, &[halves[1], k16]);
            let r = l.uop(Op::BitwiseOr, &[halves[0], hi]);
            l.write_v(w, 0, r)
        })(),
        "v_pk_lshlrev_b16" | "v_pk_lshrrev_b16" | "v_pk_ashrrev_i16" => (|| {
            if v.clamp || v.neg != 0 || v.neg_hi != 0 {
                return Err(());
            }
            let signed = name.ends_with("i16");
            let (amt, val) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
            let mut halves = [0; 2];
            for (h, sel) in [v.opsel, v.opsel_hi].into_iter().enumerate() {
                let (k15, k16, z) = (l.u(15), l.u(16), l.u(0));
                let a = if sel & 1 != 0 {
                    l.uop(Op::ShiftRightLogical, &[amt, k16])
                } else {
                    amt
                };
                let a = l.uop(Op::BitwiseAnd, &[a, k15]);
                // high halves by a shift, not a field extract at 16 (a driver miscompiled that)
                let x = match (sel >> 1 & 1 != 0, signed) {
                    (true, true) => l.uop(Op::ShiftRightArithmetic, &[val, k16]),
                    (true, false) => l.uop(Op::ShiftRightLogical, &[val, k16]),
                    (false, true) => l.uop(Op::BitFieldSExtract, &[val, z, k16]),
                    (false, false) => l.uop(Op::BitFieldUExtract, &[val, z, k16]),
                };
                let op = match name {
                    "v_pk_lshlrev_b16" => Op::ShiftLeftLogical,
                    "v_pk_lshrrev_b16" => Op::ShiftRightLogical,
                    _ => Op::ShiftRightArithmetic,
                };
                let r = l.uop(op, &[x, a]);
                let m = l.u(0xFFFF);
                halves[h] = l.uop(Op::BitwiseAnd, &[r, m]);
            }
            let k16 = l.u(16);
            let hi = l.uop(Op::ShiftLeftLogical, &[halves[1], k16]);
            let r = l.uop(Op::BitwiseOr, &[halves[0], hi]);
            l.write_v(w, 0, r)
        })(),
        // Measured on gfx1036 (runtime/test/shaders/ps_valu16_mad_sel.asm): op_sel bit 2 adds S2's high half
        // zero-extended (the i16 op too), clamp saturates the 32-bit sum, op_sel bit 3 shifts the result into D's
        // high half
        "v_mad_u32_u16" | "v_mad_i32_i16" => (|| {
            let signed = name == "v_mad_i32_i16";
            let (a, b) = (l.half_int(w, 0, signed)?, l.half_int(w, 1, signed)?);
            let mut c = l.src_u(v, 2)?;
            if v.opsel >> 2 & 1 != 0 {
                let k16 = l.u(16);
                c = l.uop(Op::ShiftRightLogical, &[c, k16]);
            }
            let p = l.uop(Op::IMul, &[a, b]);
            let mut r = l.uop(Op::IAdd, &[p, c]);
            if v.clamp {
                let wide = l.t.ulong;
                let pw = if signed {
                    let slong = l.m.int(64, true);
                    let sint = l.sint();
                    let ps = l.op(Op::Bitcast, sint, &[p]);
                    let pl = l.op(Op::SConvert, slong, &[ps]);
                    let cw = if v.opsel >> 2 & 1 != 0 {
                        let cl = l.op(Op::UConvert, wide, &[c]);
                        l.op(Op::Bitcast, slong, &[cl])
                    } else {
                        let cs = l.op(Op::Bitcast, sint, &[c]);
                        l.op(Op::SConvert, slong, &[cs])
                    };
                    let sum = l.op(Op::IAdd, slong, &[pl, cw]);
                    let (lo, hi) = (
                        l.m.constant64(slong, (i32::MIN as i64) as u64),
                        l.m.constant64(slong, i32::MAX as u64),
                    );
                    let below = l.bop(Op::SLessThan, &[sum, lo]);
                    let above = l.bop(Op::SGreaterThan, &[sum, hi]);
                    let s1 = l.op(Op::Select, slong, &[below, lo, sum]);
                    l.op(Op::Select, slong, &[above, hi, s1])
                } else {
                    let pl = l.op(Op::UConvert, wide, &[p]);
                    let cl = l.op(Op::UConvert, wide, &[c]);
                    let sum = l.op(Op::IAdd, wide, &[pl, cl]);
                    let hi = l.ul(u64::from(u32::MAX));
                    let above = l.bop(Op::UGreaterThan, &[sum, hi]);
                    l.op(Op::Select, wide, &[above, hi, sum])
                };
                r = l.op(Op::UConvert, l.t.uint, &[pw]);
            }
            if v.opsel >> 3 & 1 != 0 {
                let k16 = l.u(16);
                r = l.uop(Op::ShiftLeftLogical, &[r, k16]);
            }
            l.write_v(w, 0, r)
        })(),
        "v_fma_mix_f32" => (|| {
            let mut x = [0; 3];
            for (k, slot) in x.iter_mut().enumerate() {
                *slot = l.mix_src(w, k)?;
            }
            let r = l.fma(x[0], x[1], x[2]);
            let r = l.out_f(v, r);
            l.write_v(w, 0, r)
        })(),
        // f16(src0) | f16(src1) << 16, op_sel picking each half; abs clears bit 15 and neg flips it, as bit moves
        // (measured on gfx1036)
        "v_pack_b32_f16" => (|| {
            let mut h = [0; 2];
            for (k, slot) in h.iter_mut().enumerate() {
                let mut x = l.half_src(w, k, true)?;
                if v.abs >> k & 1 != 0 {
                    let m = l.u(0x7FFF);
                    x = l.uop(Op::BitwiseAnd, &[x, m]);
                }
                if v.neg >> k & 1 != 0 {
                    let m = l.u(0x8000);
                    x = l.uop(Op::BitwiseXor, &[x, m]);
                }
                *slot = x;
            }
            let k16 = l.u(16);
            let hi = l.uop(Op::ShiftLeftLogical, &[h[1], k16]);
            let r = l.uop(Op::BitwiseOr, &[h[0], hi]);
            let plain = V {
                v: &victory_shader::gfx10::Valu {
                    dst: v.dst,
                    ..Default::default()
                },
                guard: w.guard,
            };
            l.write_v(&plain, 0, r)
        })(),
        // sin ignores MODE rounding on hardware; cos is assumed the same
        "v_sin_f16" | "v_cos_f16" => (|| {
            let x = l.half_f(w, 0)?;
            let r = l.turns(x, name == "v_sin_f16");
            let r = l.f16_omod_clamp(w, r);
            let h = l.f16_bits(r, false);
            l.write_half(w, h)
        })(),
        // tools/rdna2spirv.py f16 unary: SPIR-V's undefined edges replaced by the hardware's (rcp(+-0) = +-inf,
        // rsq(<= 0) and sqrt(< 0) a negative quiet NaN, rsq(+-0) = +-inf); rcp, rsq, sqrt, exp and log ignore MODE
        // rounding; fract of an infinity is the negative quiet NaN and never rounds up to 1
        "v_rcp_f16" | "v_sqrt_f16" | "v_rsq_f16" | "v_exp_f16" | "v_log_f16" | "v_floor_f16"
        | "v_ceil_f16" | "v_trunc_f16" | "v_rndne_f16" | "v_fract_f16" => (|| {
            let mut x = l.half_f(w, 0)?;
            let fract = name == "v_fract_f16";
            let inf = l.bop(Op::IsInf, &[x]);
            if fract && v.clamp {
                let z = l.fk(0.0);
                x = l.op(Op::Select, l.t.float, &[inf, z, x]);
            }
            let z = l.fk(0.0);
            let zero = l.bop(Op::FOrdEqual, &[x, z]);
            let below = l.bop(Op::FOrdLessThan, &[x, z]);
            let edge = matches!(name, "v_rcp_f16" | "v_rsq_f16" | "v_sqrt_f16");
            let arg = if edge {
                let bad = match name {
                    "v_rcp_f16" => zero,
                    "v_rsq_f16" => l.bop(Op::FOrdLessThanEqual, &[x, z]),
                    _ => below,
                };
                let one = l.fk(1.0);
                l.op(Op::Select, l.t.float, &[bad, one, x])
            } else {
                x
            };
            let mut r = match name {
                "v_rcp_f16" => {
                    let one = l.fk(1.0);
                    l.fop(Op::FDiv, &[one, arg])
                }
                "v_sqrt_f16" => l.ext(l.t.float, Glsl::Sqrt, &[arg]),
                "v_rsq_f16" => l.ext(l.t.float, Glsl::InverseSqrt, &[arg]),
                "v_exp_f16" => l.ext(l.t.float, Glsl::Exp2, &[arg]),
                "v_log_f16" => l.ext(l.t.float, Glsl::Log2, &[arg]),
                "v_floor_f16" => l.ext(l.t.float, Glsl::Floor, &[arg]),
                "v_ceil_f16" => l.ext(l.t.float, Glsl::Ceil, &[arg]),
                "v_trunc_f16" => l.ext(l.t.float, Glsl::Trunc, &[arg]),
                "v_rndne_f16" => l.ext(l.t.float, Glsl::RoundEven, &[arg]),
                _ => l.ext(l.t.float, Glsl::Fract, &[arg]),
            };
            let nan = {
                let k = l.u(0xFFC0_0000);
                l.tof(k)
            };
            if edge {
                let xb = l.tou(x);
                let ks = l.u(0x8000_0000);
                let sg = l.uop(Op::BitwiseAnd, &[xb, ks]);
                let ki = l.u(0x7F80_0000);
                let ib = l.uop(Op::BitwiseOr, &[sg, ki]);
                let infv = l.tof(ib);
                if name != "v_sqrt_f16" {
                    r = l.op(Op::Select, l.t.float, &[zero, infv, r]);
                }
                if name != "v_rcp_f16" {
                    r = l.op(Op::Select, l.t.float, &[below, nan, r]);
                }
            }
            if fract {
                // a Fract that rounded up to 1.0 is the largest float below it
                let one = l.fk(1.0);
                let is1 = l.bop(Op::FOrdEqual, &[r, one]);
                let k = l.u(0x3F7F_FFFF);
                let below1 = l.tof(k);
                r = l.op(Op::Select, l.t.float, &[is1, below1, r]);
            }
            let mut r = l.f16_omod_clamp(w, r);
            if fract && !v.clamp {
                r = l.op(Op::Select, l.t.float, &[inf, nan, r]);
            }
            let mode = !matches!(
                name,
                "v_rcp_f16" | "v_rsq_f16" | "v_sqrt_f16" | "v_exp_f16" | "v_log_f16"
            );
            let mut h = if mode {
                l.f16_res(r)
            } else {
                l.f16_bits(r, false)
            };
            if fract {
                let (k1, kb) = (l.u(0x3C00), l.u(0x3BFF));
                let one = l.bop(Op::IEqual, &[h, k1]);
                h = l.select_u(one, kb, h);
            }
            l.write_half(w, h)
        })(),
        "v_med3_f16" | "v_min3_f16" | "v_max3_f16" => (|| {
            let (a, b, c) = (l.half_f(w, 0)?, l.half_f(w, 1)?, l.half_f(w, 2)?);
            let r = match name {
                "v_med3_f16" => l.med3(a, b, c),
                _ => {
                    let g = if name == "v_max3_f16" {
                        Glsl::NMax
                    } else {
                        Glsl::NMin
                    };
                    let r = l.ext(l.t.float, g, &[a, b]);
                    l.ext(l.t.float, g, &[r, c])
                }
            };
            let r = l.f16_omod_clamp(w, r);
            let h = l.f16_res(r);
            let h = l.f16_all_nan_src0(w, &[a, b, c], h)?;
            l.write_half(w, h)
        })(),
        // Rounded once to f16 (tools/rdna2spirv.py fma_f16_odd); fmac accumulates into the destination's low half
        "v_fma_f16" | "v_fmac_f16"
            if super::native(super::Native::F16Fma) && !w.v.clamp && !l.round_mode =>
        {
            (|| {
                let (a, b) = (l.half_h(w, 0)?, l.half_h(w, 1)?);
                let c = if name == "v_fmac_f16" {
                    let Some(Operand::Vector { reg, .. }) = v.dst else {
                        return Err(());
                    };
                    let d = l.get(Reg::V(reg));
                    l.bits_to_half(d)
                } else {
                    l.half_h(w, 2)?
                };
                // OpFmaKHR: a single rounding the driver may not split (GLSL Fma is a weak ffma, which RADV turns into
                // f16 multiply + add where it cannot fuse them back, as with negated or absolute operands)
                let h = l.half_ty();
                l.need(crate::spirv::enums::Capability::FMAKHR);
                let r = l.op(Op::FmaKHR, h, &[a, b, c]);
                l.m.decorate(r, crate::spirv::enums::Decoration::NoContraction, &[]);
                let bits = l.half_to_bits(r);
                l.write_half(w, bits)
            })()
        }
        "v_fma_f16" | "v_fmac_f16" => (|| {
            let (a, b) = (l.half_f(w, 0)?, l.half_f(w, 1)?);
            let c = if name == "v_fmac_f16" {
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err(());
                };
                let d = l.get(Reg::V(reg));
                let m = l.u(0xFFFF);
                let lo = l.uop(Op::BitwiseAnd, &[d, m]);
                l.f16_to_f32(lo)
            } else {
                l.half_f(w, 2)?
            };
            let r = l.fma_f16_odd(a, b, c);
            let r = l.f16_omod_clamp(w, r);
            let h = l.f16_res(r);
            l.write_half(w, h)
        })(),
        // NMax/NMin per half; both NaN gives source 0's half (tools/rdna2spirv.py v_pk_min/max_f16)
        "v_pk_max_f16" | "v_pk_min_f16" => (|| {
            let mut out = [0; 2];
            let mut raw = [[0; 2]; 2];
            let mut vals = [[0; 2]; 2];
            for k in 0..2 {
                let o = *v.src.get(k).ok_or(())?;
                let word = match o {
                    Operand::Const(c @ 240..=248) => l.u(F16_INLINE[usize::from(c - 240)]),
                    o => l.word(&o, 0)?,
                };
                let pair = l.unpack_half2(word);
                for (half, (sel, neg)) in [(v.opsel, v.neg), (v.opsel_hi, v.neg_hi)]
                    .into_iter()
                    .enumerate()
                {
                    let s = u32::from(sel >> k & 1);
                    let mut f = l.m.value(Op::CompositeExtract, l.t.float, &[pair, s]);
                    let mut bits = l.field(word, 16 * s, 16, false);
                    if neg >> k & 1 != 0 {
                        f = l.fop(Op::FNegate, &[f]);
                        let m = l.u(0x8000);
                        bits = l.uop(Op::BitwiseXor, &[bits, m]);
                    }
                    vals[half][k] = f;
                    raw[half][k] = bits;
                }
            }
            for half in 0..2 {
                let g = if name == "v_pk_max_f16" {
                    Glsl::NMax
                } else {
                    Glsl::NMin
                };
                let r = l.ext(l.t.float, g, &[vals[half][0], vals[half][1]]);
                let r = l.f16_omod_clamp(w, r);
                let h = l.f16_res(r);
                let n0 = l.bop(Op::IsNan, &[vals[half][0]]);
                let n1 = l.bop(Op::IsNan, &[vals[half][1]]);
                let both = l.bop(Op::LogicalAnd, &[n0, n1]);
                out[half] = if v.clamp {
                    h
                } else {
                    l.select_u(both, raw[half][0], h)
                };
            }
            let k16 = l.u(16);
            let hi = l.uop(Op::ShiftLeftLogical, &[out[1], k16]);
            let r = l.uop(Op::BitwiseOr, &[out[0], hi]);
            let plain = V {
                v: &victory_shader::gfx10::Valu {
                    dst: v.dst,
                    ..Default::default()
                },
                guard: w.guard,
            };
            l.write_v(&plain, 0, r)
        })(),
        // Bit-exact on the binary32 word (tools/rdna2spirv.py): zero and denormals read as zero, inf and NaN pass
        // through; the exponent added after clamping S1 to [-512, 512], then saturating to +-inf or +-0
        "v_ldexp_f32" => (|| {
            let x = l.src_bits(v, 0)?;
            let n = l.src_u(v, 1)?;
            let (k23, k8) = (l.u(23), l.u(8));
            let e = l.uop(Op::BitFieldUExtract, &[x, k23, k8]);
            let one = l.u(1);
            let em1 = l.uop(Op::ISub, &[e, one]);
            let k254 = l.u(254);
            let isnorm = l.bop(Op::ULessThan, &[em1, k254]);
            let zero = l.u(0);
            let isden = l.bop(Op::IEqual, &[e, zero]);
            let ksg = l.u(0x8000_0000);
            let sgn = l.uop(Op::BitwiseAnd, &[x, ksg]);
            let other = l.select_u(isden, sgn, x);
            let k512 = l.u(512);
            let nb = l.uop(Op::IAdd, &[n, k512]);
            let k1025 = l.u(1025);
            let small = l.bop(Op::ULessThan, &[nb, k1025]);
            let k31 = l.u(31);
            let neg = l.uop(Op::BitFieldUExtract, &[n, k31, one]);
            let negb = l.ne0(neg);
            let kneg = l.u(0xFFFF_FE00);
            let lim = l.select_u(negb, kneg, k512);
            let nc = l.select_u(small, n, lim);
            let e2 = l.uop(Op::IAdd, &[e, nc]);
            let e2m1 = l.uop(Op::ISub, &[e2, one]);
            let valid = l.bop(Op::ULessThan, &[e2m1, k254]);
            let pos = l.uop(Op::BitFieldUExtract, &[e2, k31, one]);
            let posb = l.bop(Op::IEqual, &[pos, zero]);
            let nz = l.ne0(e2);
            let over = l.bop(Op::LogicalAnd, &[posb, nz]);
            let sh = l.uop(Op::ShiftLeftLogical, &[e2, k23]);
            let kkeep = l.u(0x807F_FFFF);
            let keep = l.uop(Op::BitwiseAnd, &[x, kkeep]);
            let norm = l.uop(Op::BitwiseOr, &[keep, sh]);
            let kinf = l.u(0x7F80_0000);
            let inf = l.uop(Op::BitwiseOr, &[sgn, kinf]);
            let ov = l.select_u(over, inf, sgn);
            let scaled = l.select_u(valid, norm, ov);
            let r = l.select_u(isnorm, scaled, other);
            let f = l.tof(r);
            let r = l.out_f(v, f);
            l.write_v(w, 0, r)
        })(),
        // The four products of the signed bytes summed, plus src2 (dot4) or the destination (dot4c); op_sel picks
        // the 16-bit half of a source for byte pairs 0-1, op_sel_hi for 2-3 (measured on RDNA2); clamp saturates
        "v_dot4_i32_i8" | "v_dot4c_i32_i8" => (|| {
            let vop3p = name == "v_dot4_i32_i8";
            if v.neg != 0 || v.neg_hi != 0 || (!vop3p && (v.opsel != 0 || v.clamp)) {
                return Err(());
            }
            let (sel, selhi) = if vop3p {
                (v.opsel, v.opsel_hi)
            } else {
                (0, 0b111)
            };
            if sel >> 2 & 1 != 0 || selhi >> 2 & 1 == 0 {
                return Err(());
            }
            let wide = l.t.ulong;
            let mut src = [0; 2];
            for (k, slot) in src.iter_mut().enumerate() {
                let x = l.word(v.src.get(k).ok_or(())?, 0)?;
                let k16 = l.u(16);
                let lo = if sel >> k & 1 != 0 {
                    l.uop(Op::ShiftRightLogical, &[x, k16])
                } else {
                    x
                };
                let hi = if selhi >> k & 1 != 0 {
                    l.uop(Op::ShiftRightLogical, &[x, k16])
                } else {
                    x
                };
                let m = l.u(0xFFFF);
                let lo = l.uop(Op::BitwiseAnd, &[lo, m]);
                let hi = l.uop(Op::ShiftLeftLogical, &[hi, k16]);
                *slot = l.uop(Op::BitwiseOr, &[lo, hi]);
            }
            let acc = if vop3p {
                l.src_u(v, 2)?
            } else {
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err(());
                };
                l.get(Reg::V(reg))
            };
            let mut sum = l.op(Op::SConvert, wide, &[acc]);
            let k8 = l.u(8);
            for b in 0..4 {
                let ob = l.u(8 * b);
                let x = l.uop(Op::BitFieldSExtract, &[src[0], ob, k8]);
                let y = l.uop(Op::BitFieldSExtract, &[src[1], ob, k8]);
                let p = l.uop(Op::IMul, &[x, y]);
                let p = l.op(Op::SConvert, wide, &[p]);
                sum = l.op(Op::IAdd, wide, &[sum, p]);
            }
            let r = if v.clamp {
                let lo = l.ul(0xFFFF_FFFF_8000_0000);
                let hi = l.ul(0x7FFF_FFFF);
                let c = l.ext(wide, Glsl::SClamp, &[sum, lo, hi]);
                l.uop(Op::UConvert, &[c])
            } else {
                l.uop(Op::UConvert, &[sum])
            };
            l.write_v(w, 0, r)
        })(),
        // Rounded once, straight to f16 (tools/rdna2spirv.py fma_mix_odd), into the low or high half
        "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => (|| {
            let mut x = [0; 3];
            for (k, slot) in x.iter_mut().enumerate() {
                *slot = l.mix_src(w, k)?;
            }
            let r = l.fma_mix_odd(x[0], x[1], x[2]);
            let r = l.f16_omod_clamp(w, r);
            let h = l.f16_res(r);
            l.write_half_at(w, h, Some(name == "v_fma_mixhi_f16"))
        })(),
        // Native (--native-f16): one f16x2 operation, which RADV runs as the packed instruction itself, rounded once
        // with f16 denormals kept as the hardware does. Each source's halves as op_sel / op_sel_hi pick them, neg and
        // neg_hi per half; inline constants are an f16 low half over a zero high half
        "v_pk_add_f16" | "v_pk_mul_f16" | "v_pk_fma_f16" | "v_pk_fmac_f16"
            if super::native(super::Native::F16Fma) && !w.v.clamp && !l.round_mode =>
        {
            (|| {
                let ns = if name == "v_pk_fma_f16" { 3 } else { 2 };
                let opsel_hi = if name == "v_pk_fmac_f16" { 0b111 } else { v.opsel_hi };
                let h = l.half_ty();
                let h2 = l.m.vector(h, 2);
                let as_pair = |l: &mut Lower, word: Id, k: usize| -> Id {
                    let pair = l.m.value(Op::Bitcast, h2, &[word]);
                    let (lo, hi) = (u32::from(v.opsel >> k & 1), u32::from(opsel_hi >> k & 1));
                    let mut x = if (lo, hi) == (0, 1) {
                        pair
                    } else {
                        l.m.value(Op::VectorShuffle, h2, &[pair, pair, lo, hi])
                    };
                    let (nl, nh) = (v.neg >> k & 1 != 0, v.neg_hi >> k & 1 != 0);
                    if nl || nh {
                        let negated = l.m.value(Op::FNegate, h2, &[x]);
                        x = match (nl, nh) {
                            (true, true) => negated,
                            (true, false) => l.m.value(Op::VectorShuffle, h2, &[negated, x, 0, 3]),
                            _ => l.m.value(Op::VectorShuffle, h2, &[x, negated, 0, 3]),
                        };
                    }
                    x
                };
                let mut x = [0; 3];
                for k in 0..ns {
                    let o = *v.src.get(k).ok_or(())?;
                    let word = match o {
                        Operand::Const(c @ 240..=248) => l.u(F16_INLINE[usize::from(c - 240)]),
                        o => l.word(&o, 0)?,
                    };
                    x[k] = as_pair(l, word, k);
                }
                if name == "v_pk_fmac_f16" {
                    // the accumulator is the destination, its low half for the low result and high for high
                    let Some(Operand::Vector { reg, .. }) = v.dst else {
                        return Err(());
                    };
                    let d = l.get(Reg::V(reg));
                    x[2] = l.m.value(Op::Bitcast, h2, &[d]);
                }
                let r = match name {
                    "v_pk_add_f16" => l.op(Op::FAdd, h2, &[x[0], x[1]]),
                    "v_pk_mul_f16" => l.op(Op::FMul, h2, &[x[0], x[1]]),
                    _ => {
                        l.need(crate::spirv::enums::Capability::FMAKHR);
                        let f = l.op(Op::FmaKHR, h2, &[x[0], x[1], x[2]]);
                        // FAdd and FMul get theirs from the builder
                        l.m.decorate(f, crate::spirv::enums::Decoration::NoContraction, &[]);
                        f
                    }
                };
                let bits = l.m.value(Op::Bitcast, l.t.uint, &[r]);
                let plain = V {
                    v: &victory_shader::gfx10::Valu {
                        dst: v.dst,
                        ..Default::default()
                    },
                    guard: w.guard,
                };
                l.write_v(&plain, 0, bits)
            })()
        }
        // Packed f16x2: the low result takes each source's half op_sel picks, the high one op_sel_hi's, negated by
        // neg and neg_hi; inline constants are an f16 low half over a zero high half
        "v_pk_add_f16" | "v_pk_mul_f16" | "v_pk_fma_f16" | "v_pk_fmac_f16" => (|| {
            let ns = if name == "v_pk_fma_f16" { 3 } else { 2 };
            let mut lanes = [[0; 3]; 2];
            // v_pk_fmac_f16 is VOP2 only: no op_sel_hi field, the high halves always pair up
            let opsel_hi = if name == "v_pk_fmac_f16" {
                0b111
            } else {
                v.opsel_hi
            };
            for k in 0..ns {
                let o = *v.src.get(k).ok_or(())?;
                let word = match o {
                    Operand::Const(c @ 240..=248) => l.u(F16_INLINE[usize::from(c - 240)]),
                    o => l.word(&o, 0)?,
                };
                let pair = l.unpack_half2(word);
                for (half, (sel, neg)) in [(v.opsel, v.neg), (opsel_hi, v.neg_hi)]
                    .into_iter()
                    .enumerate()
                {
                    let mut f = l.m.value(
                        Op::CompositeExtract,
                        l.t.float,
                        &[pair, u32::from(sel >> k & 1)],
                    );
                    if neg >> k & 1 != 0 {
                        f = l.fop(Op::FNegate, &[f]);
                    }
                    lanes[half][k] = f;
                }
            }
            if name == "v_pk_fmac_f16" {
                // The accumulator is the destination, its low half for the low result and high for high
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err(());
                };
                let d = l.get(Reg::V(reg));
                let pair = l.unpack_half2(d);
                for (half, slot) in lanes.iter_mut().enumerate() {
                    slot[2] =
                        l.m.value(Op::CompositeExtract, l.t.float, &[pair, half as u32]);
                }
            }
            let mut out = [0; 2];
            for (half, x) in lanes.iter().enumerate() {
                let r = match name {
                    "v_pk_add_f16" => l.add_f16(x[0], x[1]),
                    "v_pk_mul_f16" => l.fop(Op::FMul, &[x[0], x[1]]),
                    _ => l.fma_f16_odd(x[0], x[1], x[2]),
                };
                let r = l.f16_omod_clamp(w, r);
                out[half] = l.f16_res(r);
            }
            let k16 = l.u(16);
            let hi = l.uop(Op::ShiftLeftLogical, &[out[1], k16]);
            let r = l.uop(Op::BitwiseOr, &[out[0], hi]);
            let plain = V {
                v: &victory_shader::gfx10::Valu {
                    dst: v.dst,
                    ..Default::default()
                },
                guard: w.guard,
            };
            l.write_v(&plain, 0, r)
        })(),
        // u8 of S0 (nearest even, clamped, NaN 0) into byte S1 of S2 (measured on RDNA2, cs_cvt_pk_u8)
        "v_cvt_pk_u8_f32" => (|| {
            let x = l.src_f(v, 0)?;
            let (byte, base) = (l.src_u(v, 1)?, l.src_u(v, 2)?);
            let xb = l.tou(x);
            let k7f = l.u(0x7FFF_FFFF);
            let mag = l.uop(Op::BitwiseAnd, &[xb, k7f]);
            let kinf = l.u(0x7F80_0001);
            let not_nan = l.bop(Op::ULessThan, &[mag, kinf]);
            let z = l.fk(0.0);
            let safe = l.op(Op::Select, l.t.float, &[not_nan, x, z]);
            let k255 = l.fk(255.0);
            let c = l.ext(l.t.float, Glsl::FClamp, &[safe, z, k255]);
            let rn = l.ext(l.t.float, Glsl::RoundEven, &[c]);
            let u = l.uop(Op::ConvertFToU, &[rn]);
            let k3 = l.u(3);
            let b3 = l.uop(Op::BitwiseAnd, &[byte, k3]);
            let k8 = l.u(8);
            let sh = l.uop(Op::IMul, &[b3, k8]);
            let kff = l.u(0xFF);
            let mask = l.uop(Op::ShiftLeftLogical, &[kff, sh]);
            let nmask = l.uop(Op::Not, &[mask]);
            let keep = l.uop(Op::BitwiseAnd, &[base, nmask]);
            let ins = l.uop(Op::ShiftLeftLogical, &[u, sh]);
            let r = l.uop(Op::BitwiseOr, &[keep, ins]);
            l.write_v(w, 0, r)
        })(),
        "v_cmp_class_f32" | "v_cmpx_class_f32" | "v_cmp_class_f16" | "v_cmpx_class_f16" => (|| {
            let half = name.ends_with("f16");
            let bits = if half {
                let mut h = l.half_src(w, 0, true)?;
                if v.abs & 1 != 0 {
                    let m = l.u(0x7FFF);
                    h = l.uop(Op::BitwiseAnd, &[h, m]);
                }
                if v.neg & 1 != 0 {
                    let m = l.u(0x8000);
                    h = l.uop(Op::BitwiseXor, &[h, m]);
                }
                h
            } else {
                l.src_bits(v, 0)?
            };
            // an f16 compare's float constant mask is binary16, SDWA selects applied
            let mask = if half {
                l.half_src(w, 1, true)?
            } else {
                l.src_u(v, 1)?
            };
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
            // a whole-wave total is in every lane; the lane named may have left this path here (s_or_saveexec -1
            // inside a branch), so the first one running reads it
            if l.reduced.contains(&x) {
                let r = l.broadcast_first(x);
                return l.write_dst_scalar(v.dst, r);
            }
            let lane = l.src_u(v, 1)?;
            // a wave section's lane-sets value read at a fixed lane: folded here for that lane's set, so the lane
            // need not be running (it was on the console, inside s_or_saveexec -1)
            if let Some(info) = l.lane_set_values.get(&x).cloned()
                && let Some(k) = l.m.constant_value(lane)
            {
                let r = super::wave::lane_set_at(l, &info, k & if l.wave64 { 63 } else { 31 });
                return l.write_dst_scalar(v.dst, r);
            }
            let k = l.u(if l.wave64 { 63 } else { 31 });
            let mut lane_m = l.uop(Op::BitwiseAnd, &[lane, k]);
            // A fixed lane a partial group lacks (it left at the DispatchX thread counts) is undefined to read. Code
            // compiled for full waves reads lane 63 for a whole-wave total (s_mov exec, -1, a DPP scan, v_readlane
            // 63: test129 DepthProcessingHBO, 1,230 groups); the highest lane here holds that total over the lanes
            // there are. A full group reads the lane it names, as before.
            if l.limit_exit && l.m.constant_value(lane).is_some() {
                let on = l.bk(true);
                let (lo, hi) = l.ballot(on);
                let here = l.lane_bit_at(lo, hi, lane_m);
                let zero = l.u(0);
                let high_any = l.bop(Op::INotEqual, &[hi, zero]);
                let msb_hi = l.ext(l.t.uint, Glsl::FindUMsb, &[hi]);
                let k32 = l.u(32);
                let msb_hi = l.uop(Op::IAdd, &[msb_hi, k32]);
                let msb_lo = l.ext(l.t.uint, Glsl::FindUMsb, &[lo]);
                let last = l.select_u(high_any, msb_hi, msb_lo);
                lane_m = l.select_u(here, lane_m, last);
            }
            let r = l.broadcast(x, lane_m);
            // a spill slot a v_writelane filled and nothing wrote over since: the wave's value, no cross-lane read
            let slot = match (v.src.first(), l.m.constant_value(lane)) {
                (Some(Operand::Vector { reg, .. }), Some(c)) => {
                    l.lane_slots.get(&(*reg, c & if l.wave64 { 63 } else { 31 })).copied()
                }
                _ => None,
            };
            let r = match slot {
                Some((val, ok)) => {
                    let sv = l.m.value(Op::Load, l.t.uint, &[val]);
                    let so = l.m.value(Op::Load, l.t.bool, &[ok]);
                    l.select_u(so, sv, r)
                }
                // a uniform lane index into a VGPR used as a wave array (v_writelane at constant lanes): the slot of
                // that lane, where one holds the wave's value
                None => match v.src.first() {
                    Some(Operand::Vector { reg, .. }) if l.m.constant_value(lane).is_none() => {
                        let mut slots: Vec<(u32, (Id, Id))> =
                            l.lane_slots.iter().filter(|((rr, _), _)| rr == reg).map(|(&(_, k), &s)| (k, s)).collect();
                        slots.sort_by_key(|s| s.0);
                        let mut r = r;
                        for (k, (val, ok)) in slots {
                            let kk = l.u(k);
                            let at = l.bop(Op::IEqual, &[lane_m, kk]);
                            let so = l.m.value(Op::Load, l.t.bool, &[ok]);
                            let use_it = l.bop(Op::LogicalAnd, &[at, so]);
                            let sv = l.m.value(Op::Load, l.t.uint, &[val]);
                            r = l.select_u(use_it, sv, r);
                        }
                        r
                    }
                    _ => r,
                },
            };
            l.write_dst_scalar(v.dst, r)
        })(),
        // The set bits of the mask in lanes below this one (lo: lanes 0-31, hi: 32-63), plus src1
        "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => (|| {
            let (mask, acc) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
            // A uniform mask: the count of its bits below this lane is the exclusive ballot bit count of the mask
            // placed in its half of the 64 lanes (lo: lanes 0-31, hi: 32-63; a wave32 lane is below 32, so hi
            // counts none, as the hardware's)
            let uniform = matches!(
                v.src.first(),
                Some(Operand::Scalar { .. } | Operand::Literal(_))
            ) || matches!(v.src.first(), Some(Operand::Const(c)) if *c < 251);
            if super::native(super::Native::LaneCount) && uniform && l.emu.is_none() && !l.half_wave
            {
                let z = l.u(0);
                let parts = if name == "v_mbcnt_lo_u32_b32" {
                    [mask, z, z, z]
                } else {
                    [z, mask, z, z]
                };
                let value = l.m.value(Op::CompositeConstruct, l.t.v4uint, &parts);
                let scope = l.u(crate::spirv::enums::Scope::Subgroup.word());
                const EXCLUSIVE_SCAN: u32 = 2;
                let n = l.m.value(
                    Op::GroupNonUniformBallotBitCount,
                    l.t.uint,
                    &[scope, EXCLUSIVE_SCAN, value],
                );
                let r = l.uop(Op::IAdd, &[n, acc]);
                return l.write_v(w, 0, r);
            }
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
                    let c = l.guard_on(g);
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
            l.in_writelane = true;
            l.set(Reg::V(reg), r);
            l.in_writelane = false;
            // the wave's value of that lane, for a v_readlane of it (lane_slots)
            if let Some(k) = v.src.get(1).and_then(|o| l.word(o, 0).ok()).and_then(|id| l.m.constant_value(id)) {
                let k = k & if l.wave64 { 63 } else { 31 };
                if let Some(&(val, ok)) = l.lane_slots.get(&(reg, k)) {
                    let yes = l.m.constant_bool(true);
                    l.m.emit(Op::Store, &[val, x]);
                    l.m.emit(Op::Store, &[ok, yes]);
                }
            }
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
        let high = v.opsel >> k & 1 != 0;
        // DPP: source 0 is the permuted lane's register (valu_dpp)
        let x = match (k, self.dpp_src0, o) {
            (0, Some(d), _) => d,
            (_, _, Operand::Const(c @ 240..=248)) if float => {
                self.u(F16_INLINE[usize::from(c - 240)])
            }
            (_, _, o) => self.word(&o, 0)?,
        };
        // SDWA narrows the 32 bits (a float constant's f16 over a zero high half) to the selected byte or word
        if let Some(sd) = v.sdwa.filter(|_| k < 2) {
            let (off, width) = match sd.src_sel[k] {
                s @ 0..=3 => (8 * u32::from(s), 8),
                s @ 4..=5 => (16 * u32::from(s - 4), 16),
                6 => (0, 16),
                _ => return Err(()),
            };
            let x = self.field(x, off, width, sd.sext >> k & 1 != 0);
            if off + width == 32 && sd.sext >> k & 1 == 0 {
                return Ok(x);
            }
            let m = self.u(0xFFFF);
            return Ok(self.uop(Op::BitwiseAnd, &[x, m]));
        }
        Ok(self.field(x, if high { 16 } else { 0 }, 16, false))
    }

    pub(super) fn half_int(&mut self, w: &V, k: usize, signed: bool) -> R<Id> {
        let h = self.half_src(w, k, false)?;
        if !signed {
            return Ok(h);
        }
        Ok(self.field(h, 0, 16, true))
    }

    /// Bits [off, off + width) of `x`, zero- or sign-extended. A field ending at bit 31 is the right shift alone,
    /// another one shifts and masks: AMD's Windows compiler takes a field extract's offset 16 mod 16 (driver
    /// 25.10.36, gfx1036) and drops the shift of `(x >> 16) & 0xFFFF` feeding an add, multiply or shift (22.40,
    /// 24.10) (docs/design.md, "16-bit high-half reads")
    pub(super) fn field(&mut self, x: Id, off: u32, width: u32, signed: bool) -> Id {
        if off == 0 && width == 32 {
            return x;
        }
        if off + width == 32 {
            let k = self.u(off);
            return if signed {
                let sint = self.sint();
                let xs = self.op(Op::Bitcast, sint, &[x]);
                let r = self.op(Op::ShiftRightArithmetic, sint, &[xs, k]);
                self.op(Op::Bitcast, self.t.uint, &[r])
            } else {
                self.uop(Op::ShiftRightLogical, &[x, k])
            };
        }
        if signed {
            let (kl, kr) = (self.u(32 - off - width), self.u(32 - width));
            let up = self.uop(Op::ShiftLeftLogical, &[x, kl]);
            let sint = self.sint();
            let us = self.op(Op::Bitcast, sint, &[up]);
            let r = self.op(Op::ShiftRightArithmetic, sint, &[us, kr]);
            return self.op(Op::Bitcast, self.t.uint, &[r]);
        }
        let shifted = if off == 0 {
            x
        } else {
            let k = self.u(off);
            self.uop(Op::ShiftRightLogical, &[x, k])
        };
        let m = self.u(((1u64 << width) - 1) as u32);
        self.uop(Op::BitwiseAnd, &[shifted, m])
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

    pub(super) fn half_ty(&mut self) -> Id {
        self.need(crate::spirv::enums::Capability::Float16);
        self.need(crate::spirv::enums::Capability::Int16);
        self.m.float(16)
    }

    /// The low 16 bits of a word as an f16 (the console's half register, no conversion)
    pub(super) fn bits_to_half(&mut self, x: Id) -> Id {
        let h = self.half_ty();
        let s = self.m.int(16, false);
        let n = self.m.value(Op::UConvert, s, &[x]);
        self.m.value(Op::Bitcast, h, &[n])
    }

    /// An f16's bits in the low half of a word, the high half zero
    pub(super) fn half_to_bits(&mut self, f: Id) -> Id {
        let s = self.m.int(16, false);
        let n = self.m.value(Op::Bitcast, s, &[f]);
        self.m.value(Op::UConvert, self.t.uint, &[n])
    }

    /// Source `k` of a 16-bit op as an f16, with its abs and neg modifiers
    fn half_h(&mut self, w: &V, k: usize) -> R<Id> {
        let bits = self.half_src(w, k, true)?;
        let mut f = self.bits_to_half(bits);
        let h = self.half_ty();
        if w.v.abs >> k & 1 != 0 {
            f = self.ext(h, Glsl::FAbs, &[f]);
        }
        if w.v.neg >> k & 1 != 0 {
            f = self.op(Op::FNegate, h, &[f]);
        }
        Ok(f)
    }

    pub(super) fn f16_to_f32(&mut self, h: Id) -> Id {
        // the low half only (unpack_half2's first component, without converting the other)
        let km = self.u(0xFFFF);
        let lo = self.uop(Op::BitwiseAnd, &[h, km]);
        self.half_to_f32(lo)
    }

    // v_fma_mix: op_sel_hi says which sources are f16 (op_sel then picks their half), neg_hi is the absolute value
    fn mix_src(&mut self, w: &V, k: usize) -> R<Id> {
        let v = w.v;
        let mut f = if v.opsel_hi >> k & 1 != 0 {
            let h = self.half_src(w, k, true)?;
            self.f16_to_f32(h)
        } else {
            // f32 operands flush a denormal to a signed zero under the game's MODE (measured on gfx1036,
            // tools/rdna2spirv.py fma_mix_srcs)
            let u = self.word(v.src.get(k).ok_or(())?, 0)?;
            let f = self.tof(u);
            self.flush_f32(f)
        };
        if v.neg_hi >> k & 1 != 0 {
            f = self.ext(self.t.float, Glsl::FAbs, &[f]);
        }
        if v.neg >> k & 1 != 0 {
            f = self.fop(Op::FNegate, &[f]);
        }
        Ok(f)
    }

    /// f16 min/max/med3 with every operand NaN: source 0's half as it is, abs and neg on its bits (measured on
    /// gfx1036, tools/rdna2spirv.py _finish_f16_minmax_out); clamp still makes it 0
    pub(super) fn f16_all_nan_src0(&mut self, w: &V, vals: &[Id], h: Id) -> R<Id> {
        if w.v.clamp {
            return Ok(h);
        }
        let mut raw = self.half_src(w, 0, true)?;
        if w.v.abs & 1 != 0 {
            let m = self.u(0x7FFF);
            raw = self.uop(Op::BitwiseAnd, &[raw, m]);
        }
        if w.v.neg & 1 != 0 {
            let m = self.u(0x8000);
            raw = self.uop(Op::BitwiseXor, &[raw, m]);
        }
        let mut all = self.bk(true);
        for &x in vals {
            let n = self.bop(Op::IsNan, &[x]);
            all = self.bop(Op::LogicalAnd, &[all, n]);
        }
        Ok(self.select_u(all, raw, h))
    }

    // mul:2 / mul:4 / div:2 on rounded f16 bits, as measured on RDNA2 (tools/rdna2spirv.py f16_omod): the IEEE-off,
    // f16-denormals-flushed mode a compiler emits an omod for, so a zero or denormal gives +0, div:2 of a smallest
    // normal its signed zero, inf and NaN pass, and an overflow is ±inf (±65504 toward zero)
    fn f16_omod(&mut self, omod: u8, h: Id) -> Id {
        let d: i32 = match omod & 3 {
            0 => return h,
            1 => 1,
            2 => 2,
            _ => -1,
        };
        let k10 = self.u(10);
        let sh = self.uop(Op::ShiftRightLogical, &[h, k10]);
        let k31 = self.u(31);
        let e = self.uop(Op::BitwiseAnd, &[sh, k31]);
        let special = self.bop(Op::IEqual, &[e, k31]);
        let z = self.u(0);
        let tiny = self.bop(Op::IEqual, &[e, z]);
        let k8000 = self.u(0x8000);
        let sign = self.uop(Op::BitwiseAnd, &[h, k8000]);
        let scaled = if d < 0 {
            let k = self.u(1 << 10);
            let sub = self.uop(Op::ISub, &[h, k]);
            let one = self.u(1);
            let under = self.bop(Op::IEqual, &[e, one]);
            self.select_u(under, sign, sub)
        } else {
            let k = self.u((d as u32) << 10);
            let add = self.uop(Op::IAdd, &[h, k]);
            let lim = self.u(31 - d as u32);
            let over = self.bop(Op::UGreaterThanEqual, &[e, lim]);
            let k7c = self.u(0x7C00);
            let mut inf = self.uop(Op::BitwiseOr, &[sign, k7c]);
            if self.round_mode {
                let k7b = self.u(0x7BFF);
                let top = self.uop(Op::BitwiseOr, &[sign, k7b]);
                let tz = self.toward_zero();
                inf = self.select_u(tz, top, inf);
            }
            self.select_u(over, inf, add)
        };
        let r = self.select_u(tiny, z, scaled);
        self.select_u(special, h, r)
    }

    fn f16_omod_clamp(&mut self, w: &V, mut f: Id) -> Id {
        if w.v.clamp {
            f = self.dx10_clamp(f);
        }
        f
    }

    /// f32 -> f16 bits with integer operations only (tools/rdna2spirv.py f16_bits): nearest even with |x| >= 65520
    /// to inf, or toward zero with finite values past the range at 65504; f16 denormals made, f32 denormals 0, NaN
    /// quiet with its top payload bits
    pub(super) fn f16_bits(&mut self, f: Id, rtz: bool) -> Id {
        if super::native(super::Native::F16Convert) && !rtz {
            let h = self.half_ty();
            let x = self.op(Op::FConvert, h, &[f]);
            // its own rounding: ACO would otherwise fold an f32 FMA feeding it into one v_fma_mixlo_f16 (one rounding
            // where the console's v_fma_f32 + v_cvt_f16_f32 round twice; native_calibrate.py "cvt -> fma -> cvt")
            self.m
                .decorate(x, crate::spirv::enums::Decoration::NoContraction, &[]);
            return self.half_to_bits(x);
        }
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
    // A 16-bit integer result: VOP3 keeps the other half (op_sel picks the half), VOP2 zeroes the high half
    fn write_lo16(&mut self, inst: &Inst, w: &V, x: Id) -> R {
        if inst.machine.encoding == Encoding::Vop3 || w.v.sdwa.is_some() {
            self.write_half(w, x)
        } else {
            self.write_v(w, 0, x)
        }
    }

    pub(super) fn write_half(&mut self, w: &V, x: Id) -> R {
        self.write_half_at(w, x, None)
    }

    // `high` overrides op_sel's choice of half (v_fma_mixlo/hi name it)
    fn write_half_at(&mut self, w: &V, x: Id, high: Option<bool>) -> R {
        let v = w.v;
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err(());
        };
        let mut high = high.unwrap_or(v.opsel >> 3 & 1 != 0);
        let mut keep = true;
        if let Some(sd) = v.sdwa {
            match (sd.dst_sel, sd.dst_unused) {
                // WORD_0 with UNUSED_SEXT: the result sign-extended over the high half
                (4, 1) => {
                    let (z, k16) = (self.u(0), self.u(16));
                    let r = self.uop(Op::BitFieldSExtract, &[x, z, k16]);
                    let plain = V {
                        v: &victory_shader::gfx10::Valu {
                            dst: v.dst,
                            ..Default::default()
                        },
                        guard: w.guard,
                    };
                    return self.write_v(&plain, 0, r);
                }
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

    pub(super) fn compare_result(&mut self, inst: &Inst, w: &V, name: &str, bit: Id) -> R {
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
            Some(Operand::Scalar { code: 125, .. }) => Ok(()),
            Some(Operand::Scalar { code, .. }) if super::insn::scalar_dword(code, 0).is_some() => {
                self.set(Reg::S(code), x);
                Ok(())
            }
            _ => Err(()),
        }
    }

    /// An f16 ALU result from f32: nearest even, or toward zero when the program set MODE.FP_ROUND to 3
    pub(super) fn f16_res(&mut self, f: Id) -> Id {
        let rne = self.f16_bits(f, false);
        if !self.round_mode {
            return rne;
        }
        let rtz = self.f16_bits(f, true);
        let z = self.toward_zero();
        self.select_u(z, rtz, rne)
    }

    pub(super) fn toward_zero(&mut self) -> Id {
        let m = self.get(super::compute::MODE_ROUND);
        let k3 = self.u(3);
        self.bop(Op::IEqual, &[m, k3])
    }

    // An f16 sum in f32, ready for f16_res
    fn add_f16(&mut self, x: Id, y: Id) -> Id {
        let r = self.fop(Op::FAdd, &[x, y]);
        self.sum_toward_zero(x, y, r)
    }

    /// Under toward-zero, when the TwoSum error shows the f32 sum rounded away from zero, one f32 ulp back, so the
    /// f16 narrowing sees the exact side (tools/rdna2spirv.py sum_toward_zero)
    fn sum_toward_zero(&mut self, x: Id, y: Id, r: Id) -> Id {
        if !self.round_mode {
            return r;
        }
        let bb = self.fop(Op::FSub, &[r, x]);
        let t1 = self.fop(Op::FSub, &[r, bb]);
        let t2 = self.fop(Op::FSub, &[x, t1]);
        let t3 = self.fop(Op::FSub, &[y, bb]);
        let e = self.fop(Op::FAdd, &[t2, t3]);
        let z = self.fk(0.0);
        let rp = self.bop(Op::FOrdGreaterThan, &[r, z]);
        let rn = self.bop(Op::FOrdLessThan, &[r, z]);
        let ep = self.bop(Op::FOrdGreaterThan, &[e, z]);
        let en = self.bop(Op::FOrdLessThan, &[e, z]);
        let a1 = self.bop(Op::LogicalAnd, &[rp, en]);
        let a2 = self.bop(Op::LogicalAnd, &[rn, ep]);
        let away = self.bop(Op::LogicalOr, &[a1, a2]);
        let tz = self.toward_zero();
        let step = self.bop(Op::LogicalAnd, &[away, tz]);
        let u = self.tou(r);
        let one = self.u(1);
        let dec = self.uop(Op::ISub, &[u, one]);
        let su = self.select_u(step, dec, u);
        self.tof(su)
    }

    // One ulp toward the error's sign when `need` holds and r is even: the round-to-odd value
    fn round_to_odd(&mut self, r: Id, err_bits: Id, need: Id) -> Id {
        let rbits = self.tou(r);
        let one = self.u(1);
        let lsb = self.uop(Op::BitwiseAnd, &[rbits, one]);
        let zero = self.u(0);
        let even = self.bop(Op::IEqual, &[lsb, zero]);
        let need = self.bop(Op::LogicalAnd, &[even, need]);
        let xs = self.uop(Op::BitwiseXor, &[rbits, err_bits]);
        let ksign = self.u(0x8000_0000);
        let same = self.bop(Op::ULessThan, &[xs, ksign]);
        let up = self.uop(Op::IAdd, &[rbits, one]);
        let dn = self.uop(Op::ISub, &[rbits, one]);
        let adj = self.select_u(same, up, dn);
        self.select_u(need, adj, rbits)
    }

    /// fma of f16 values (widened) as the round-to-odd f32, which narrows to f16 exactly in any direction
    /// (tools/rdna2spirv.py fma_f16_odd): the product is exact in f32, TwoSum gives the sum's error
    pub(super) fn fma_f16_odd(&mut self, x: Id, y: Id, z: Id) -> Id {
        let pr = self.fop(Op::FMul, &[x, y]);
        let s = self.fop(Op::FAdd, &[pr, z]);
        let bb = self.fop(Op::FSub, &[s, pr]);
        let sb = self.fop(Op::FSub, &[s, bb]);
        let da = self.fop(Op::FSub, &[pr, sb]);
        let db = self.fop(Op::FSub, &[z, bb]);
        let err = self.fop(Op::FAdd, &[da, db]);
        let zf = self.fk(0.0);
        let nz = self.bop(Op::FUnordNotEqual, &[err, zf]);
        let fin = self.bop(Op::FOrdEqual, &[err, err]);
        let inexact = self.bop(Op::LogicalAnd, &[nz, fin]);
        let eb = self.tou(err);
        let r = self.round_to_odd(s, eb, inexact);
        self.tof(r)
    }

    /// fma of f32 operands as the round-to-odd f32 (tools/rdna2spirv.py fma_mix_odd): Fma corrected by the sign of
    /// the exact residual, a tiny product taking the product's sign, an overflow of finite operands +-FLT_MAX
    fn fma_mix_odd(&mut self, x: Id, y: Id, z: Id) -> Id {
        let r = self.fma(x, y, z);
        let p = self.fop(Op::FMul, &[x, y]);
        let np = self.fop(Op::FNegate, &[p]);
        let pe = self.fma(x, y, np);
        let s = self.fop(Op::FAdd, &[p, z]);
        let bb = self.fop(Op::FSub, &[s, p]);
        let sb = self.fop(Op::FSub, &[s, bb]);
        let da = self.fop(Op::FSub, &[p, sb]);
        let db = self.fop(Op::FSub, &[z, bb]);
        let se = self.fop(Op::FAdd, &[da, db]);
        let tt = self.fop(Op::FAdd, &[se, pe]);
        let d0 = self.fop(Op::FSub, &[s, r]);
        let res = self.fop(Op::FAdd, &[d0, tt]);
        let rbits = self.tou(r);
        let k7f = self.u(0x7FFF_FFFF);
        let mag = self.uop(Op::BitwiseAnd, &[rbits, k7f]);
        let zero = self.u(0);
        let nzr = self.bop(Op::ULessThan, &[zero, mag]);
        let kinf = self.u(0x7F80_0000);
        let ok = self.bop(Op::ULessThan, &[mag, kinf]);
        let zf = self.fk(0.0);
        let rnz = self.bop(Op::FUnordNotEqual, &[res, zf]);
        let rfin = self.bop(Op::FOrdEqual, &[res, res]);
        let inexact = self.bop(Op::LogicalAnd, &[rnz, rfin]);
        let pb = self.tou(p);
        let pmag = self.uop(Op::BitwiseAnd, &[pb, k7f]);
        let ktiny = self.u(0x1F80_0000);
        let ptiny = self.bop(Op::ULessThan, &[pmag, ktiny]);
        let xnz = self.bop(Op::FUnordNotEqual, &[x, zf]);
        let ynz = self.bop(Op::FUnordNotEqual, &[y, zf]);
        let both = self.bop(Op::LogicalAnd, &[xnz, ynz]);
        let tiny = self.bop(Op::LogicalAnd, &[ptiny, both]);
        let (xb, yb) = (self.tou(x), self.tou(y));
        let tsign = self.uop(Op::BitwiseXor, &[xb, yb]);
        let inexact2 = self.bop(Op::LogicalOr, &[inexact, tiny]);
        let fin = self.bop(Op::LogicalAnd, &[nzr, ok]);
        let need = self.bop(Op::LogicalAnd, &[inexact2, fin]);
        let eb0 = self.tou(res);
        let eb = self.select_u(tiny, tsign, eb0);
        let out = self.round_to_odd(r, eb, need);
        let ri = self.bop(Op::IsInf, &[r]);
        let xi = self.bop(Op::IsInf, &[x]);
        let yi = self.bop(Op::IsInf, &[y]);
        let zi = self.bop(Op::IsInf, &[z]);
        let xyi = self.bop(Op::LogicalOr, &[xi, yi]);
        let anyi = self.bop(Op::LogicalOr, &[xyi, zi]);
        let nai = self.bop(Op::LogicalNot, &[anyi]);
        let ovf = self.bop(Op::LogicalAnd, &[ri, nai]);
        let ksg = self.u(0x8000_0000);
        let sg = self.uop(Op::BitwiseAnd, &[rbits, ksg]);
        let kmax = self.u(0x7F7F_FFFF);
        let mx = self.uop(Op::BitwiseOr, &[sg, kmax]);
        let f = self.select_u(ovf, mx, out);
        self.tof(f)
    }
}

impl Lower<'_> {
    /// UnpackHalf2x16 decoded by hand: a driver may flush f16 denormals there (NVIDIA RTX 5060 Ti, 610.88: 0x0040
    /// gives 0), and the hardware keeps them. Normals and inf/NaN re-bias their bits; a denormal is its mantissa
    /// times 2^-24, a normal f32
    pub(super) fn unpack_half2(&mut self, word: Id) -> Id {
        let k16 = self.u(16);
        let hi = self.uop(Op::ShiftRightLogical, &[word, k16]);
        let km = self.u(0xFFFF);
        let lo = self.uop(Op::BitwiseAnd, &[word, km]);
        let (a, b) = (self.half_to_f32(lo), self.half_to_f32(hi));
        let v2 = self.m.vector(self.t.float, 2);
        self.op(Op::CompositeConstruct, v2, &[a, b])
    }

    fn half_to_f32(&mut self, h: Id) -> Id {
        if super::native(super::Native::F16Convert) {
            let f = self.bits_to_half(h);
            return self.op(Op::FConvert, self.t.float, &[f]);
        }
        let (k15, k16, k10, k13, k23) =
            (self.u(15), self.u(16), self.u(10), self.u(13), self.u(23));
        let one = self.u(1);
        let s = self.uop(Op::BitFieldUExtract, &[h, k15, one]);
        let sign = self.uop(Op::ShiftLeftLogical, &[s, k15]);
        let sign = self.uop(Op::ShiftLeftLogical, &[sign, k16]);
        let k5 = self.u(5);
        let e = self.uop(Op::BitFieldUExtract, &[h, k10, k5]);
        let z = self.u(0);
        let m = self.uop(Op::BitFieldUExtract, &[h, z, k10]);
        let mbits = self.uop(Op::ShiftLeftLogical, &[m, k13]);
        let k112 = self.u(112);
        let eb = self.uop(Op::IAdd, &[e, k112]);
        let eb = self.uop(Op::ShiftLeftLogical, &[eb, k23]);
        let normal = self.uop(Op::BitwiseOr, &[eb, mbits]);
        let kinf = self.u(0x7F80_0000);
        let special = self.uop(Op::BitwiseOr, &[kinf, mbits]);
        let mf = self.op(Op::ConvertUToF, self.t.float, &[m]);
        let scale = self.fk(2f32.powi(-24));
        let df = self.fop(Op::FMul, &[mf, scale]);
        let den = self.tou(df);
        let k31 = self.u(31);
        let is_den = self.bop(Op::IEqual, &[e, z]);
        let is_special = self.bop(Op::IEqual, &[e, k31]);
        let mag = self.select_u(is_special, special, normal);
        let mag = self.select_u(is_den, den, mag);
        let bits = self.uop(Op::BitwiseOr, &[sign, mag]);
        self.tof(bits)
    }
}
