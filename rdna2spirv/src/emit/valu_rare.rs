use victory_shader::ir::Inst;

use super::compute::Lower;
use super::insn::{V, join64, split64};
use crate::spirv::builder::Id;
use crate::spirv::enums::{Glsl, Op};

type R<T = ()> = Result<T, ()>;

// Instructions no game program here uses, ported from tools/rdna2spirv.py with its hardware measurements so the
// semantic suite keeps testing them
pub fn lower(l: &mut Lower, _inst: &Inst, name: &str, w: &V) -> Option<R> {
    let v = w.v;
    let r = match name {
        // Integer dot products into a 32-bit accumulator, summed in 64 bits so clamp saturates the exact total; only
        // the default op_sel/op_sel_hi and no source modifiers, as tools/rdna2spirv.py takes them
        // (v_dot4_i32_i8, which the game uses, is valu16's)
        "v_dot2_i32_i16" | "v_dot2_u32_u16" | "v_dot4_u32_u8" | "v_dot8_i32_i4"
        | "v_dot8_u32_u4" => (|| {
            if v.opsel != 0
                || v.opsel_hi != 0b111
                || v.neg | v.neg_hi | v.abs != 0
                || v.omod != 0
                || v.sdwa.is_some()
                || v.dpp.is_some()
            {
                return Err(());
            }
            let width: u32 = match &name[5..6] {
                "2" => 16,
                "4" => 8,
                _ => 4,
            };
            let signed = name.ends_with("i16") || name.ends_with("i8") || name.ends_with("i4");
            let (a, b, c) = (l.src_u(v, 0)?, l.src_u(v, 1)?, l.src_u(v, 2)?);
            let (long, sint) = if signed {
                (l.m.int(64, true), l.sint())
            } else {
                (l.t.ulong, l.t.uint)
            };
            let widen = |l: &mut Lower, x: Id| {
                if signed {
                    let x = l.op(Op::Bitcast, sint, &[x]);
                    l.op(Op::SConvert, long, &[x])
                } else {
                    l.op(Op::UConvert, long, &[x])
                }
            };
            let ext = if signed {
                Op::BitFieldSExtract
            } else {
                Op::BitFieldUExtract
            };
            let mut sum = widen(l, c);
            let k = l.u(width);
            for off in (0..32).step_by(width as usize) {
                let o = l.u(off);
                let x = l.uop(ext, &[a, o, k]);
                let y = l.uop(ext, &[b, o, k]);
                let (x, y) = (widen(l, x), widen(l, y));
                let p = l.op(Op::IMul, long, &[x, y]);
                sum = l.op(Op::IAdd, long, &[sum, p]);
            }
            if v.clamp {
                let (lo, hi) = if signed {
                    (
                        l.m.constant64(long, (i32::MIN as i64) as u64),
                        l.m.constant64(long, i32::MAX as u64),
                    )
                } else {
                    (l.ul(0), l.ul(u64::from(u32::MAX)))
                };
                let (lt, gt) = if signed {
                    (Op::SLessThan, Op::SGreaterThan)
                } else {
                    (Op::ULessThan, Op::UGreaterThan)
                };
                let below = l.bop(lt, &[sum, lo]);
                let above = l.bop(gt, &[sum, hi]);
                let s1 = l.op(Op::Select, long, &[below, lo, sum]);
                sum = l.op(Op::Select, long, &[above, hi, s1]);
            }
            let r = l.op(Op::UConvert, l.t.uint, &[sum]);
            l.write_v(w, 0, r)
        })(),
        // Four byte-SADs of the 32-bit windows S0[8k+31:8k] of the 64-bit S0 against S1 (RDNA ISA): qsad/mqsad_pk
        // into u16 halves on S2's, mqsad_u32 into four dwords; the m forms skip a byte where S1's is 0
        "v_qsad_pk_u16_u8" | "v_mqsad_pk_u16_u8" | "v_mqsad_u32_u8" => (|| {
            if v.clamp {
                return Err(());
            }
            let masked = name.starts_with("v_mqsad");
            let wide = name == "v_mqsad_u32_u8";
            let (x_lo, x_hi) = src64_words(l, w, 0)?;
            let y = l.src_u(v, 1)?;
            let o2 = *v.src.get(2).ok_or(())?;
            let accs: Vec<Id> = if wide {
                (0..4).map(|k| l.word(&o2, k)).collect::<R<_>>()?
            } else {
                let (c_lo, c_hi) = src64_words(l, w, 2)?;
                let mut out = Vec::new();
                for k in 0..4 {
                    let c = if k < 2 { c_lo } else { c_hi };
                    out.push(l.field(c, 16 * (k % 2), 16, false));
                }
                out
            };
            let k8 = l.u(8);
            let mut sums = Vec::new();
            for (k, &acc) in accs.iter().enumerate() {
                let win = if k == 0 {
                    x_lo
                } else {
                    let (a, b) = (l.u(8 * k as u32), l.u(32 - 8 * k as u32));
                    let t1 = l.uop(Op::ShiftRightLogical, &[x_lo, a]);
                    let t2 = l.uop(Op::ShiftLeftLogical, &[x_hi, b]);
                    l.uop(Op::BitwiseOr, &[t1, t2])
                };
                let mut total = acc;
                for off in [0u32, 8, 16, 24] {
                    let ko = l.u(off);
                    let xb = l.uop(Op::BitFieldUExtract, &[win, ko, k8]);
                    let yb = l.uop(Op::BitFieldUExtract, &[y, ko, k8]);
                    let hi = l.ext(l.t.uint, Glsl::UMax, &[xb, yb]);
                    let lo = l.ext(l.t.uint, Glsl::UMin, &[xb, yb]);
                    let mut d = l.uop(Op::ISub, &[hi, lo]);
                    if masked {
                        let nz = l.ne0(yb);
                        let z = l.u(0);
                        d = l.select_u(nz, d, z);
                    }
                    total = l.uop(Op::IAdd, &[total, d]);
                }
                sums.push(total);
            }
            if wide {
                for (k, &x) in sums.iter().enumerate() {
                    l.write_v(w, k as u8, x)?;
                }
                return Ok(());
            }
            let (km, k16) = (l.u(0xFFFF), l.u(16));
            for half in 0..2 {
                let lo = l.uop(Op::BitwiseAnd, &[sums[2 * half], km]);
                let hi = l.uop(Op::ShiftLeftLogical, &[sums[2 * half + 1], k16]);
                let x = l.uop(Op::BitwiseOr, &[lo, hi]);
                l.write_v(w, half as u8, x)?;
            }
            Ok(())
        })(),
        // D = S0.lo*S1.lo + S0.hi*S1.hi + acc, products and sums rounded singly in f32 (tools/rdna2spirv.py):
        // acc is S2 for VOP3P v_dot2_f32_f16, the old D for VOP2 v_dot2c_f32_f16, an f32 denormal there flushed;
        // op_sel/op_sel_hi pick the halves, neg_lo/neg_hi negate them
        "v_dot2_f32_f16" | "v_dot2c_f32_f16" => (|| {
            if v.sdwa.is_some() || v.dpp.is_some() || v.abs != 0 || v.omod != 0 {
                return Err(());
            }
            let vop3p = name == "v_dot2_f32_f16";
            let (sel, selhi) = if vop3p {
                (v.opsel, v.opsel_hi)
            } else {
                (0b000, 0b111)
            };
            if vop3p && (sel >> 2 & 1 != 0 || selhi >> 2 & 1 == 0 || v.neg_hi >> 2 & 1 != 0) {
                return Err(());
            }
            let mut halves = [[0; 2]; 2];
            for (k, pair) in halves.iter_mut().enumerate() {
                let o = *v.src.get(k).ok_or(())?;
                let word = match o {
                    victory_shader::gfx10::Operand::Const(c @ 240..=248) => {
                        l.u(super::valu16::F16_INLINE[usize::from(c - 240)])
                    }
                    o => l.word(&o, 0)?,
                };
                let both = l.unpack_half2(word);
                for (j, slot) in pair.iter_mut().enumerate() {
                    let s = if j == 0 { sel } else { selhi };
                    let mut f = l.m.value(
                        Op::CompositeExtract,
                        l.t.float,
                        &[both, u32::from(s >> k & 1)],
                    );
                    let neg = if j == 0 { v.neg } else { v.neg_hi };
                    if vop3p && neg >> k & 1 != 0 {
                        f = l.fop(Op::FNegate, &[f]);
                    }
                    *slot = f;
                }
            }
            let acc = if vop3p {
                let a = l.src_f(v, 2)?;
                let a = l.flush_f32(a);
                if v.neg >> 2 & 1 != 0 {
                    l.fop(Op::FNegate, &[a])
                } else {
                    a
                }
            } else {
                let Some(d) = v.dst else { return Err(()) };
                let u = l.word(&d, 0)?;
                let f = l.tof(u);
                l.flush_f32(f)
            };
            let p0 = l.fop(Op::FMul, &[halves[0][0], halves[1][0]]);
            let p1 = l.fop(Op::FMul, &[halves[0][1], halves[1][1]]);
            let s = l.fop(Op::FAdd, &[p0, p1]);
            let r = l.fop(Op::FAdd, &[s, acc]);
            let r = l.out_f(v, r);
            l.write_v(w, 0, r)
        })(),
        // The scaled FMA of IEEE division (tools/rdna2spirv.py, measured on gfx1036): VCC 0 is fma(S0, S1, S2), VCC 1
        // that times 2^64 (f32) / 2^128 (f64) when |S2| >= 2, else times 2^-64 / 2^-128 with pre-scaling where the
        // product could overflow, a sticky bit for a tiny S2, and (f64) the subnormal half-ULP tie corrected
        "v_div_fmas_f32" => (|| {
            let (v_x, v_y, v_z) = (l.src_f(v, 0)?, l.src_f(v, 1)?, l.src_f(v, 2)?);
            let v_vcc_b = vcc_bit(l);
            let v_ax = l.ext(l.t.float, Glsl::FAbs, &[v_x]);
            let v_ay = l.ext(l.t.float, Glsl::FAbs, &[v_y]);
            let v_az = l.ext(l.t.float, Glsl::FAbs, &[v_z]);
            let v_f_plain = l.fma(v_x, v_y, v_z);
            let k1 = l.fk(f32::from_bits(0x40000000));
            let v_scale_up = l.op(Op::FOrdGreaterThanEqual, l.t.bool, &[v_az, k1]);
            let k2 = l.fk(f32::from_bits(0x5f800000));
            let v_f_up = l.op(Op::FMul, l.t.float, &[v_f_plain, k2]);
            let k3 = l.fk(f32::from_bits(0x5f800000));
            let v_gx64 = l.op(Op::FOrdGreaterThanEqual, l.t.bool, &[v_ax, k3]);
            let k4 = l.fk(f32::from_bits(0x3f800000));
            let v_gy1 = l.op(Op::FOrdGreaterThanEqual, l.t.bool, &[v_ay, k4]);
            let v_bx = l.op(Op::LogicalAnd, l.t.bool, &[v_gx64, v_gy1]);
            let k5 = l.fk(f32::from_bits(0x5f800000));
            let v_gy64 = l.op(Op::FOrdGreaterThanEqual, l.t.bool, &[v_ay, k5]);
            let k6 = l.fk(f32::from_bits(0x3f800000));
            let v_gx1 = l.op(Op::FOrdGreaterThanEqual, l.t.bool, &[v_ax, k6]);
            let v_by = l.op(Op::LogicalAnd, l.t.bool, &[v_gy64, v_gx1]);
            let k7 = l.fk(f32::from_bits(0x4f800000));
            let v_gx32 = l.op(Op::FOrdGreaterThanEqual, l.t.bool, &[v_ax, k7]);
            let k8 = l.fk(f32::from_bits(0x4f800000));
            let v_gy32 = l.op(Op::FOrdGreaterThanEqual, l.t.bool, &[v_ay, k8]);
            let v_bxy = l.op(Op::LogicalAnd, l.t.bool, &[v_gx32, v_gy32]);
            let v_b1 = l.op(Op::LogicalOr, l.t.bool, &[v_bx, v_by]);
            let v_big = l.op(Op::LogicalOr, l.t.bool, &[v_b1, v_bxy]);
            let k9 = l.fk(f32::from_bits(0x1f800000));
            let v_xm64 = l.op(Op::FMul, l.t.float, &[v_x, k9]);
            let k10 = l.fk(f32::from_bits(0x1f800000));
            let v_ym64 = l.op(Op::FMul, l.t.float, &[v_y, k10]);
            let k11 = l.fk(f32::from_bits(0x2f800000));
            let v_xm32 = l.op(Op::FMul, l.t.float, &[v_x, k11]);
            let k12 = l.fk(f32::from_bits(0x2f800000));
            let v_ym32 = l.op(Op::FMul, l.t.float, &[v_y, k12]);
            let v_xs1 = l.op(Op::Select, l.t.float, &[v_by, v_x, v_xm32]);
            let v_xs = l.op(Op::Select, l.t.float, &[v_bx, v_xm64, v_xs1]);
            let v_ys1 = l.op(Op::Select, l.t.float, &[v_by, v_ym64, v_ym32]);
            let v_ys = l.op(Op::Select, l.t.float, &[v_bx, v_y, v_ys1]);
            let v_zu = l.op(Op::Bitcast, l.t.uint, &[v_z]);
            let k13 = l.u(0x7fffffff);
            let v_zmag = l.op(Op::BitwiseAnd, l.t.uint, &[v_zu, k13]);
            let k14 = l.u(0x0);
            let v_znz = l.op(Op::INotEqual, l.t.bool, &[v_zmag, k14]);
            let k15 = l.u(0x20800000);
            let v_zlt = l.op(Op::ULessThan, l.t.bool, &[v_zmag, k15]);
            let v_ztiny = l.op(Op::LogicalAnd, l.t.bool, &[v_znz, v_zlt]);
            let k16 = l.u(0x80000000);
            let v_zsgn = l.op(Op::BitwiseAnd, l.t.uint, &[v_zu, k16]);
            let k17 = l.u(0x800000);
            let v_zst_u = l.op(Op::BitwiseOr, l.t.uint, &[v_zsgn, k17]);
            let v_zst = l.op(Op::Bitcast, l.t.float, &[v_zst_u]);
            let k18 = l.fk(f32::from_bits(0x1f800000));
            let v_z_sc = l.op(Op::FMul, l.t.float, &[v_z, k18]);
            let v_zs = l.op(Op::Select, l.t.float, &[v_ztiny, v_zst, v_z_sc]);
            let v_f_pre = l.fma(v_xs, v_ys, v_zs);
            let k19 = l.fk(f32::from_bits(0x1f800000));
            let v_f_post = l.op(Op::FMul, l.t.float, &[v_f_plain, k19]);
            let v_f_dn = l.op(Op::Select, l.t.float, &[v_big, v_f_pre, v_f_post]);
            let v_sc = l.op(Op::Select, l.t.float, &[v_scale_up, v_f_up, v_f_dn]);
            let v_r = l.op(Op::Select, l.t.float, &[v_vcc_b, v_sc, v_f_plain]);
            let r = l.flush_f32(v_r);
            let r = if v.omod != 0 || v.clamp {
                let u = l.out_f(v, r);
                let f = l.tof(u);
                if v.omod != 0 { l.flush_f32(f) } else { f }
            } else {
                r
            };
            let r = l.tou(r);
            l.write_v(w, 0, r)
        })(),
        "v_div_fmas_f64" => (|| {
            let f64t = l.f64_type();
            let v2u = l.m.vector(l.t.uint, 2);
            let (v_x, v_y, v_z) = (l.src_f64(v, 0)?, l.src_f64(v, 1)?, l.src_f64(v, 2)?);
            let v_vcc_b = vcc_bit(l);
            let v_ax = l.ext(f64t, Glsl::FAbs, &[v_x]);
            let v_ay = l.ext(f64t, Glsl::FAbs, &[v_y]);
            let v_az = l.ext(f64t, Glsl::FAbs, &[v_z]);
            let v_f_plain = l.ext(f64t, Glsl::Fma, &[v_x, v_y, v_z]);
            let k1 = l.dk(0x4000000000000000);
            let v_scale_up = l.op(Op::FOrdGreaterThanEqual, l.t.bool, &[v_az, k1]);
            let k2 = l.dk(0x47f0000000000000);
            let v_f_up = l.op(Op::FMul, f64t, &[v_f_plain, k2]);
            let k3 = l.dk(0x47f0000000000000);
            let v_gx128 = l.op(Op::FOrdGreaterThanEqual, l.t.bool, &[v_ax, k3]);
            let k4 = l.dk(0x3ff0000000000000);
            let v_gy1 = l.op(Op::FOrdGreaterThanEqual, l.t.bool, &[v_ay, k4]);
            let v_bx = l.op(Op::LogicalAnd, l.t.bool, &[v_gx128, v_gy1]);
            let k5 = l.dk(0x47f0000000000000);
            let v_gy128 = l.op(Op::FOrdGreaterThanEqual, l.t.bool, &[v_ay, k5]);
            let k6 = l.dk(0x3ff0000000000000);
            let v_gx1 = l.op(Op::FOrdGreaterThanEqual, l.t.bool, &[v_ax, k6]);
            let v_by = l.op(Op::LogicalAnd, l.t.bool, &[v_gy128, v_gx1]);
            let k7 = l.dk(0x43f0000000000000);
            let v_gx64 = l.op(Op::FOrdGreaterThanEqual, l.t.bool, &[v_ax, k7]);
            let k8 = l.dk(0x43f0000000000000);
            let v_gy64 = l.op(Op::FOrdGreaterThanEqual, l.t.bool, &[v_ay, k8]);
            let v_bxy = l.op(Op::LogicalAnd, l.t.bool, &[v_gx64, v_gy64]);
            let v_b1 = l.op(Op::LogicalOr, l.t.bool, &[v_bx, v_by]);
            let v_big = l.op(Op::LogicalOr, l.t.bool, &[v_b1, v_bxy]);
            let k9 = l.dk(0x37f0000000000000);
            let v_xm128 = l.op(Op::FMul, f64t, &[v_x, k9]);
            let k10 = l.dk(0x37f0000000000000);
            let v_ym128 = l.op(Op::FMul, f64t, &[v_y, k10]);
            let k11 = l.dk(0x3bf0000000000000);
            let v_xm64 = l.op(Op::FMul, f64t, &[v_x, k11]);
            let k12 = l.dk(0x3bf0000000000000);
            let v_ym64 = l.op(Op::FMul, f64t, &[v_y, k12]);
            let v_xs1 = l.op(Op::Select, f64t, &[v_by, v_x, v_xm64]);
            let v_xs = l.op(Op::Select, f64t, &[v_bx, v_xm128, v_xs1]);
            let v_ys1 = l.op(Op::Select, f64t, &[v_by, v_ym128, v_ym64]);
            let v_ys = l.op(Op::Select, f64t, &[v_bx, v_y, v_ys1]);
            let v_zv2 = l.op(Op::Bitcast, v2u, &[v_z]);
            let v_zlo = l.m.value(Op::CompositeExtract, l.t.uint, &[v_zv2, 0]);
            let v_zhi = l.m.value(Op::CompositeExtract, l.t.uint, &[v_zv2, 1]);
            let k13 = l.u(0x7fffffff);
            let v_zmag_hi = l.op(Op::BitwiseAnd, l.t.uint, &[v_zhi, k13]);
            let v_zmag_or = l.op(Op::BitwiseOr, l.t.uint, &[v_zmag_hi, v_zlo]);
            let k14 = l.u(0x0);
            let v_znz = l.op(Op::INotEqual, l.t.bool, &[v_zmag_or, k14]);
            let k15 = l.u(0x7ff00000);
            let v_zexp = l.op(Op::BitwiseAnd, l.t.uint, &[v_zhi, k15]);
            let k16 = l.u(0x8100000);
            let v_zlt = l.op(Op::ULessThan, l.t.bool, &[v_zexp, k16]);
            let v_ztiny = l.op(Op::LogicalAnd, l.t.bool, &[v_znz, v_zlt]);
            let k17 = l.u(0x80000000);
            let v_zsgn = l.op(Op::BitwiseAnd, l.t.uint, &[v_zhi, k17]);
            let k18 = l.u(0x100000);
            let v_zst_hi = l.op(Op::BitwiseOr, l.t.uint, &[v_zsgn, k18]);
            let k19 = l.u(0x0);
            let v_zst_v2 = l.op(Op::CompositeConstruct, v2u, &[k19, v_zst_hi]);
            let v_zst = l.op(Op::Bitcast, f64t, &[v_zst_v2]);
            let k20 = l.dk(0x37f0000000000000);
            let v_z_sc = l.op(Op::FMul, f64t, &[v_z, k20]);
            let v_zs = l.op(Op::Select, f64t, &[v_ztiny, v_zst, v_z_sc]);
            let v_f_pre = l.ext(f64t, Glsl::Fma, &[v_xs, v_ys, v_zs]);
            let v_pv2 = l.op(Op::Bitcast, v2u, &[v_f_plain]);
            let v_plo = l.m.value(Op::CompositeExtract, l.t.uint, &[v_pv2, 0]);
            let v_phi = l.m.value(Op::CompositeExtract, l.t.uint, &[v_pv2, 1]);
            let k21 = l.u(0x14);
            let v_pe_shift = l.op(Op::ShiftRightLogical, l.t.uint, &[v_phi, k21]);
            let k22 = l.u(0x7ff);
            let v_pe_exp = l.op(Op::BitwiseAnd, l.t.uint, &[v_pe_shift, k22]);
            let k23 = l.u(0x4c);
            let v_e_ge = l.op(Op::UGreaterThanEqual, l.t.bool, &[v_pe_exp, k23]);
            let k24 = l.u(0x80);
            let v_e_le = l.op(Op::ULessThanEqual, l.t.bool, &[v_pe_exp, k24]);
            let v_in_rng = l.op(Op::LogicalAnd, l.t.bool, &[v_e_ge, v_e_le]);
            let k25 = l.u(0x81);
            let v_sh_raw = l.op(Op::ISub, l.t.uint, &[k25, v_pe_exp]);
            let k26 = l.u(0x1);
            let v_sh_c = l.op(Op::Select, l.t.uint, &[v_in_rng, v_sh_raw, k26]);
            let k27 = l.u(0x20);
            let v_sh_is_hi = l.op(Op::UGreaterThan, l.t.bool, &[v_sh_c, k27]);
            let k28 = l.u(0x1);
            let v_sh_lo = l.op(Op::Select, l.t.uint, &[v_sh_is_hi, k28, v_sh_c]);
            let k29 = l.u(0x20);
            let v_lo_shr = l.op(Op::ISub, l.t.uint, &[k29, v_sh_lo]);
            let k30 = l.u(0xffffffff);
            let v_lo_mask = l.op(Op::ShiftRightLogical, l.t.uint, &[k30, v_lo_shr]);
            let k31 = l.u(0x1);
            let v_lo_m1 = l.op(Op::ISub, l.t.uint, &[v_sh_lo, k31]);
            let k32 = l.u(0x1);
            let v_lo_half = l.op(Op::ShiftLeftLogical, l.t.uint, &[k32, v_lo_m1]);
            let v_lo_and = l.op(Op::BitwiseAnd, l.t.uint, &[v_plo, v_lo_mask]);
            let v_tie_lo = l.op(Op::IEqual, l.t.bool, &[v_lo_and, v_lo_half]);
            let k33 = l.u(0x20);
            let v_sh2_raw = l.op(Op::ISub, l.t.uint, &[v_sh_c, k33]);
            let k34 = l.u(0x1);
            let v_sh2 = l.op(Op::Select, l.t.uint, &[v_sh_is_hi, v_sh2_raw, k34]);
            let k35 = l.u(0xfffff);
            let v_hi_m = l.op(Op::BitwiseAnd, l.t.uint, &[v_phi, k35]);
            let k36 = l.u(0x100000);
            let v_hi_sig = l.op(Op::BitwiseOr, l.t.uint, &[v_hi_m, k36]);
            let k37 = l.u(0x20);
            let v_hi_shr = l.op(Op::ISub, l.t.uint, &[k37, v_sh2]);
            let k38 = l.u(0xffffffff);
            let v_hi_mask = l.op(Op::ShiftRightLogical, l.t.uint, &[k38, v_hi_shr]);
            let k39 = l.u(0x1);
            let v_hi_m1 = l.op(Op::ISub, l.t.uint, &[v_sh2, k39]);
            let k40 = l.u(0x1);
            let v_hi_half = l.op(Op::ShiftLeftLogical, l.t.uint, &[k40, v_hi_m1]);
            let v_hi_and = l.op(Op::BitwiseAnd, l.t.uint, &[v_hi_sig, v_hi_mask]);
            let v_hi_eq = l.op(Op::IEqual, l.t.bool, &[v_hi_and, v_hi_half]);
            let k41 = l.u(0x0);
            let v_lo_z = l.op(Op::IEqual, l.t.bool, &[v_plo, k41]);
            let v_tie_hi = l.op(Op::LogicalAnd, l.t.bool, &[v_lo_z, v_hi_eq]);
            let v_is_tie = l.op(Op::Select, l.t.bool, &[v_sh_is_hi, v_tie_hi, v_tie_lo]);
            let v_d0 = l.dk(0x0);
            let v_pmul = l.op(Op::FMul, f64t, &[v_x, v_y]);
            let v_np = l.op(Op::FNegate, f64t, &[v_pmul]);
            let v_pe_raw = l.ext(f64t, Glsl::Fma, &[v_x, v_y, v_np]);
            let v_p_z = l.op(Op::FOrdEqual, l.t.bool, &[v_pmul, v_d0]);
            let v_x_nz = l.op(Op::FOrdNotEqual, l.t.bool, &[v_x, v_d0]);
            let v_y_nz = l.op(Op::FOrdNotEqual, l.t.bool, &[v_y, v_d0]);
            let v_xy_nz = l.op(Op::LogicalAnd, l.t.bool, &[v_x_nz, v_y_nz]);
            let v_p_uf = l.op(Op::LogicalAnd, l.t.bool, &[v_p_z, v_xy_nz]);
            let v_xv2 = l.op(Op::Bitcast, v2u, &[v_x]);
            let v_xhi = l.m.value(Op::CompositeExtract, l.t.uint, &[v_xv2, 1]);
            let v_yv2 = l.op(Op::Bitcast, v2u, &[v_y]);
            let v_yhi = l.m.value(Op::CompositeExtract, l.t.uint, &[v_yv2, 1]);
            let v_xysgn = l.op(Op::BitwiseXor, l.t.uint, &[v_xhi, v_yhi]);
            let k42 = l.u(0x80000000);
            let v_psgn = l.op(Op::BitwiseAnd, l.t.uint, &[v_xysgn, k42]);
            let k43 = l.u(0x1);
            let v_pe_uf_v2 = l.op(Op::CompositeConstruct, v2u, &[k43, v_psgn]);
            let v_pe_uf = l.op(Op::Bitcast, f64t, &[v_pe_uf_v2]);
            let v_pe = l.op(Op::Select, f64t, &[v_p_uf, v_pe_uf, v_pe_raw]);
            let v_ssum = l.op(Op::FAdd, f64t, &[v_pmul, v_z]);
            let v_sv = l.op(Op::FSub, f64t, &[v_ssum, v_pmul]);
            let v_s_sv = l.op(Op::FSub, f64t, &[v_ssum, v_sv]);
            let v_p_err = l.op(Op::FSub, f64t, &[v_pmul, v_s_sv]);
            let v_z_err = l.op(Op::FSub, f64t, &[v_z, v_sv]);
            let v_se = l.op(Op::FAdd, f64t, &[v_p_err, v_z_err]);
            let v_s_df = l.op(Op::FSub, f64t, &[v_ssum, v_f_plain]);
            let v_s_df_se = l.op(Op::FAdd, f64t, &[v_s_df, v_se]);
            let v_rem = l.op(Op::FAdd, f64t, &[v_s_df_se, v_pe]);
            let v_rem_nz = l.op(Op::FOrdNotEqual, l.t.bool, &[v_rem, v_d0]);
            let v_rem_pos = l.op(Op::FOrdGreaterThan, l.t.bool, &[v_rem, v_d0]);
            let v_phi_pos = l.op(Op::FOrdGreaterThan, l.t.bool, &[v_f_plain, v_d0]);
            let v_same_sgn = l.op(Op::LogicalEqual, l.t.bool, &[v_rem_pos, v_phi_pos]);
            let v_adj1 = l.op(Op::LogicalAnd, l.t.bool, &[v_in_rng, v_is_tie]);
            let v_do_adj = l.op(Op::LogicalAnd, l.t.bool, &[v_adj1, v_rem_nz]);
            let k44 = l.u(0x1);
            let v_lo_inc = l.op(Op::IAdd, l.t.uint, &[v_plo, k44]);
            let k45 = l.u(0xffffffff);
            let v_lo_max = l.op(Op::IEqual, l.t.bool, &[v_plo, k45]);
            let k46 = l.u(0x1);
            let k47 = l.u(0x0);
            let v_c_inc = l.op(Op::Select, l.t.uint, &[v_lo_max, k46, k47]);
            let v_hi_inc = l.op(Op::IAdd, l.t.uint, &[v_phi, v_c_inc]);
            let k48 = l.u(0x1);
            let v_lo_dec = l.op(Op::ISub, l.t.uint, &[v_plo, k48]);
            let k49 = l.u(0x1);
            let k50 = l.u(0x0);
            let v_c_dec = l.op(Op::Select, l.t.uint, &[v_lo_z, k49, k50]);
            let v_hi_dec = l.op(Op::ISub, l.t.uint, &[v_phi, v_c_dec]);
            let v_n_lo = l.op(Op::Select, l.t.uint, &[v_same_sgn, v_lo_inc, v_lo_dec]);
            let v_n_hi = l.op(Op::Select, l.t.uint, &[v_same_sgn, v_hi_inc, v_hi_dec]);
            let v_adj_lo = l.op(Op::Select, l.t.uint, &[v_do_adj, v_n_lo, v_plo]);
            let v_adj_hi = l.op(Op::Select, l.t.uint, &[v_do_adj, v_n_hi, v_phi]);
            let v_adj_v2 = l.op(Op::CompositeConstruct, v2u, &[v_adj_lo, v_adj_hi]);
            let v_p_adj = l.op(Op::Bitcast, f64t, &[v_adj_v2]);
            let k51 = l.dk(0x37f0000000000000);
            let v_f_post = l.op(Op::FMul, f64t, &[v_p_adj, k51]);
            let v_f_dn = l.op(Op::Select, f64t, &[v_big, v_f_pre, v_f_post]);
            let v_sc = l.op(Op::Select, f64t, &[v_scale_up, v_f_up, v_f_dn]);
            let v_r = l.op(Op::Select, f64t, &[v_vcc_b, v_sc, v_f_plain]);
            l.write_f64(w, v_r)
        })(),
        // 32-bit add/sub without carry; clamp saturates the signed result, toward x's sign
        "v_add_nc_i32" | "v_sub_nc_i32" => (|| {
            let (x, y) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
            let sub = name == "v_sub_nc_i32";
            let wr = l.uop(if sub { Op::ISub } else { Op::IAdd }, &[x, y]);
            let r = if v.clamp {
                let t1 = if sub {
                    l.uop(Op::BitwiseXor, &[x, y])
                } else {
                    l.uop(Op::BitwiseXor, &[y, wr])
                };
                let t2 = l.uop(Op::BitwiseXor, &[x, wr]);
                let ovm = l.uop(Op::BitwiseAnd, &[t1, t2]);
                let k31 = l.u(31);
                let ovb = l.uop(Op::ShiftRightLogical, &[ovm, k31]);
                let ov = l.ne0(ovb);
                let xb = l.uop(Op::ShiftRightLogical, &[x, k31]);
                let neg = l.ne0(xb);
                let (lo, hi) = (l.u(0x8000_0000), l.u(0x7FFF_FFFF));
                let lim = l.select_u(neg, lo, hi);
                l.select_u(ov, lim, wr)
            } else {
                wr
            };
            l.write_v(w, 0, r)
        })(),
        // The unsigned forms' clamp saturates to [0, 0xFFFFFFFF] on the carry or borrow
        "v_add_nc_u32" | "v_sub_nc_u32" | "v_subrev_nc_u32" if v.clamp => (|| {
            let (mut x, mut y) = (l.src_u(v, 0)?, l.src_u(v, 1)?);
            if name == "v_subrev_nc_u32" {
                (x, y) = (y, x);
            }
            let sub = name != "v_add_nc_u32";
            let pair = l.m.struct_type_cached2(l.t.uint);
            let s = l.op(
                if sub { Op::ISubBorrow } else { Op::IAddCarry },
                pair,
                &[x, y],
            );
            let wr = l.m.value(Op::CompositeExtract, l.t.uint, &[s, 0]);
            let c = l.m.value(Op::CompositeExtract, l.t.uint, &[s, 1]);
            let cb = l.ne0(c);
            let sat = l.u(if sub { 0 } else { u32::MAX });
            let r = l.select_u(cb, sat, wr);
            l.write_v(w, 0, r)
        })(),
        // D.16 = S0 * S1 + S2 on the halves op_sel picks, in 32 bits, clamp saturating the whole result; the other
        // half of D kept
        "v_mad_u16" | "v_mad_i16" => (|| {
            let signed = name == "v_mad_i16";
            let (x, y, z) = (
                l.half_int(w, 0, signed)?,
                l.half_int(w, 1, signed)?,
                l.half_int(w, 2, signed)?,
            );
            let p = l.uop(Op::IMul, &[x, y]);
            let mut t = l.uop(Op::IAdd, &[p, z]);
            if v.clamp {
                t = if signed {
                    let sint = l.sint();
                    let ti = l.op(Op::Bitcast, sint, &[t]);
                    let (lo, hi) = (l.u(0xFFFF_8000), l.u(0x7FFF));
                    let (lo, hi) = (
                        l.op(Op::Bitcast, sint, &[lo]),
                        l.op(Op::Bitcast, sint, &[hi]),
                    );
                    let a = l.ext(sint, Glsl::SMax, &[ti, lo]);
                    let b = l.ext(sint, Glsl::SMin, &[a, hi]);
                    l.op(Op::Bitcast, l.t.uint, &[b])
                } else {
                    let m = l.u(0xFFFF);
                    l.ext(l.t.uint, Glsl::UMin, &[t, m])
                };
            }
            let m = l.u(0xFFFF);
            let lo = l.uop(Op::BitwiseAnd, &[t, m]);
            l.write_half(w, lo)
        })(),
        "v_min3_i16" | "v_min3_u16" | "v_max3_i16" | "v_max3_u16" | "v_med3_i16" | "v_med3_u16" => {
            (|| {
                let signed = name.ends_with("_i16");
                let vals = [
                    l.half_int(w, 0, signed)?,
                    l.half_int(w, 1, signed)?,
                    l.half_int(w, 2, signed)?,
                ];
                let ty = if signed { l.sint() } else { l.t.uint };
                let [x, y, z] = vals.map(|u| {
                    if signed {
                        l.op(Op::Bitcast, ty, &[u])
                    } else {
                        u
                    }
                });
                let (min, max) = if signed {
                    (Glsl::SMin, Glsl::SMax)
                } else {
                    (Glsl::UMin, Glsl::UMax)
                };
                let m = if name.contains("med3") {
                    let lo = l.ext(ty, min, &[x, y]);
                    let hi = l.ext(ty, max, &[x, y]);
                    let a = l.ext(ty, max, &[z, lo]);
                    l.ext(ty, min, &[a, hi])
                } else {
                    let f = if name.contains("min3") { min } else { max };
                    let a = l.ext(ty, f, &[x, y]);
                    l.ext(ty, f, &[a, z])
                };
                let u = if signed {
                    l.op(Op::Bitcast, l.t.uint, &[m])
                } else {
                    m
                };
                let k = l.u(0xFFFF);
                let lo = l.uop(Op::BitwiseAnd, &[u, k]);
                l.write_half(w, lo)
            })()
        }
        // In print order a * b + c (fmamk: S0 * K + S1, fmaak: S0 * S1 + K), rounded once to f16, the high half kept
        "v_fmamk_f16" | "v_fmaak_f16" => (|| {
            let (a, b, c) = (l.half_f(w, 0)?, l.half_f(w, 1)?, l.half_f(w, 2)?);
            let r = l.fma_f16_odd(a, b, c);
            let h = l.f16_res(r);
            l.write_half(w, h)
        })(),
        "v_frexp_mant_f16" | "v_frexp_exp_i16_f16" | "v_ldexp_f16" => frexp_ldexp_f16(l, name, w),
        "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16" => (|| {
            let snorm = name == "v_cvt_norm_i16_f16";
            let x = l.half_f(w, 0)?;
            let nan = l.bop(Op::IsNan, &[x]);
            let z = l.fk(0.0);
            let xs = l.op(Op::Select, l.t.float, &[nan, z, x]);
            let (lo_b, one) = (l.fk(if snorm { -1.0 } else { 0.0 }), l.fk(1.0));
            let cl = l.ext(l.t.float, Glsl::FClamp, &[xs, lo_b, one]);
            let r = norm16(l, cl, snorm);
            let k = l.u(0xFFFF);
            let lo = l.uop(Op::BitwiseAnd, &[r, k]);
            l.write_half(w, lo)
        })(),
        // op_sel[2] shifts the packed result left by 16 (D.lo zero); clamp is a no-op, omod refused (gfx1036, every
        // f16 input)
        "v_cvt_pknorm_i16_f16" | "v_cvt_pknorm_u16_f16" => (|| {
            if v.omod != 0 || v.sdwa.is_some() || v.dpp.is_some() {
                return Err(());
            }
            let snorm = name == "v_cvt_pknorm_i16_f16";
            let mut halves = [0; 2];
            for (k, h) in halves.iter_mut().enumerate() {
                let x = l.half_f(w, k)?;
                let nan = l.bop(Op::IsNan, &[x]);
                let z = l.fk(0.0);
                let xs = l.op(Op::Select, l.t.float, &[nan, z, x]);
                let (lo_b, one) = (l.fk(if snorm { -1.0 } else { 0.0 }), l.fk(1.0));
                let cl = l.ext(l.t.float, Glsl::FClamp, &[xs, lo_b, one]);
                let r = norm16(l, cl, snorm);
                let m = l.u(0xFFFF);
                *h = l.uop(Op::BitwiseAnd, &[r, m]);
            }
            let k16 = l.u(16);
            let hi = l.uop(Op::ShiftLeftLogical, &[halves[1], k16]);
            let mut r = l.uop(Op::BitwiseOr, &[halves[0], hi]);
            if v.opsel >> 3 & 1 != 0 {
                r = l.uop(Op::ShiftLeftLogical, &[r, k16]);
            }
            l.write_v(w, 0, r)
        })(),
        // Bit-exact on the word: biased exponent 126 kept with sign and fraction; zero and denormals +-0, inf and NaN
        // unchanged
        "v_frexp_mant_f32" => (|| {
            let x = l.src_bits(v, 0)?;
            let (k23, k8) = (l.u(23), l.u(8));
            let e = l.uop(Op::BitFieldUExtract, &[x, k23, k8]);
            let one = l.u(1);
            let em1 = l.uop(Op::ISub, &[e, one]);
            let k254 = l.u(254);
            let isnorm = l.bop(Op::ULessThan, &[em1, k254]);
            let z = l.u(0);
            let isden = l.bop(Op::IEqual, &[e, z]);
            let ks = l.u(0x8000_0000);
            let sgn = l.uop(Op::BitwiseAnd, &[x, ks]);
            let other = l.select_u(isden, sgn, x);
            let km = l.u(0x807F_FFFF);
            let keep = l.uop(Op::BitwiseAnd, &[x, km]);
            let ke = l.u(0x3F00_0000);
            let m = l.uop(Op::BitwiseOr, &[keep, ke]);
            let r = l.select_u(isnorm, m, other);
            let f = l.tof(r);
            let r = l.out_f(v, f);
            l.write_v(w, 0, r)
        })(),
        // The biased exponent - 126 of a normal input (x = mant * 2^exp, mant in [0.5, 1)); zero, denormals, inf and
        // NaN give 0
        "v_frexp_exp_i32_f32" => (|| {
            let x = l.src_bits(v, 0)?;
            let (k23, k8) = (l.u(23), l.u(8));
            let e = l.uop(Op::BitFieldUExtract, &[x, k23, k8]);
            let one = l.u(1);
            let em1 = l.uop(Op::ISub, &[e, one]);
            let k254 = l.u(254);
            let isnorm = l.bop(Op::ULessThan, &[em1, k254]);
            let k126 = l.u(126);
            let ex = l.uop(Op::ISub, &[e, k126]);
            let z = l.u(0);
            let r = l.select_u(isnorm, ex, z);
            l.write_v(w, 0, r)
        })(),
        "v_div_fixup_f32" => div_fixup_f32(l, w),
        "v_div_fixup_f16" | "v_div_fixup_f64" => div_fixup(l, w, name == "v_div_fixup_f64"),
        "v_cmp_class_f64" | "v_cmpx_class_f64" => (|| {
            let (lo, hi) = f64_bits(l, w, 0)?;
            let mask = l.src_u(v, 1)?;
            let class = class64(l, lo, hi);
            let t = l.uop(Op::ShiftRightLogical, &[mask, class]);
            let one = l.u(1);
            let t = l.uop(Op::BitwiseAnd, &[t, one]);
            let bit = l.ne0(t);
            l.compare_result(_inst, w, name, bit)
        })(),
        "v_rndne_f64" | "v_trunc_f64" | "v_floor_f64" | "v_ceil_f64" => (|| {
            let f64t = l.f64_type();
            let x = l.src_f64(v, 0)?;
            let g = match name {
                "v_rndne_f64" => Glsl::RoundEven,
                "v_trunc_f64" => Glsl::Trunc,
                "v_floor_f64" => Glsl::Floor,
                _ => Glsl::Ceil,
            };
            let r = l.ext(f64t, g, &[x]);
            l.write_f64(w, r)
        })(),
        "v_cvt_f64_u32" | "v_cvt_f64_i32" => (|| {
            let f64t = l.f64_type();
            let x = l.src_u(v, 0)?;
            let r = if name == "v_cvt_f64_i32" {
                let sint = l.sint();
                let i = l.op(Op::Bitcast, sint, &[x]);
                l.op(Op::ConvertSToF, f64t, &[i])
            } else {
                l.op(Op::ConvertUToF, f64t, &[x])
            };
            l.write_f64(w, r)
        })(),
        "v_frexp_mant_f64" | "v_frexp_exp_i32_f64" => frexp_f64(l, w, name == "v_frexp_mant_f64"),
        // S0 * 2^S1, S1 clamped to [-2100, 2100] (past any f64's reach) and split in three parts of the same sign,
        // each at most 700: every factor 2^part is a normal f64, the products before the last exact, and only the
        // last can round (to nearest even), as the hardware's one rounding does
        "v_ldexp_f64" => (|| {
            let f64t = l.f64_type();
            let (xlo, xhi) = f64_bits(l, w, 0)?;
            let xbits = join64(l, xlo, xhi);
            let x = l.op(Op::Bitcast, f64t, &[xbits]);
            let n = l.src_u(v, 1)?;
            let sint = l.sint();
            let ci = |l: &mut Lower, k: i32| {
                let u = l.u(k as u32);
                l.op(Op::Bitcast, sint, &[u])
            };
            let ni = l.op(Op::Bitcast, sint, &[n]);
            let (lo, hi) = (ci(l, -2100), ci(l, 2100));
            let nc = l.ext(sint, Glsl::SClamp, &[ni, lo, hi]);
            let (k3, k2) = (ci(l, 3), ci(l, 2));
            let a = l.op(Op::SDiv, sint, &[nc, k3]);
            let rest = l.op(Op::ISub, sint, &[nc, a]);
            let b = l.op(Op::SDiv, sint, &[rest, k2]);
            let c = l.op(Op::ISub, sint, &[rest, b]);
            let mut r = x;
            for e in [a, b, c] {
                // 2^e as the bits (e + 1023) << 52
                let k1023 = ci(l, 1023);
                let biased = l.op(Op::IAdd, sint, &[e, k1023]);
                let bu = l.op(Op::Bitcast, l.t.uint, &[biased]);
                let wide = l.op(Op::UConvert, l.t.ulong, &[bu]);
                let k52 = l.ul(52);
                let bits = l.op(Op::ShiftLeftLogical, l.t.ulong, &[wide, k52]);
                let p = l.op(Op::Bitcast, f64t, &[bits]);
                r = l.op(Op::FMul, f64t, &[r, p]);
            }
            // +-0, inf and NaN (quiet or signaling) pass unchanged; a multiply would quiet the NaN
            let kexp = l.ul(0x7FF0_0000_0000_0000);
            let e = l.op(Op::BitwiseAnd, l.t.ulong, &[xbits, kexp]);
            let top = l.bop(Op::IEqual, &[e, kexp]);
            let kmag = l.ul(0x7FFF_FFFF_FFFF_FFFF);
            let mag = l.op(Op::BitwiseAnd, l.t.ulong, &[xbits, kmag]);
            let z = l.ul(0);
            let zero = l.bop(Op::IEqual, &[mag, z]);
            let keep = l.bop(Op::LogicalOr, &[top, zero]);
            let r = l.op(Op::Select, f64t, &[keep, x, r]);
            write_f64_no_omod(l, w, r)
        })(),
        _ => return None,
    };
    Some(r)
}

// D = div_fixup(S0 quotient, S1 denominator, S2 numerator), measured on gfx1036 under the game's MODE (IEEE=0,
// denorm32=0, DX10_CLAMP=1), tools/rdna2spirv.py: abs and neg act on the bits; S1/S2 subnormals count as zero; the
// priority is NaN(S2), NaN(S1), 0/0 or inf/inf -> -qNaN, zero(S2) or inf(S1) -> +-0, zero(S1) or inf(S2) -> +-inf,
// an exponent gap of 151 or more -> +-0, NaN(S0) -> +-inf, else S0 with the result's sign; omod then clamp (NaN to 0)
fn div_fixup_f32(l: &mut Lower, w: &V) -> R {
    let v = w.v;
    let s: Vec<Id> = (0..3).map(|k| l.src_bits(v, k)).collect::<R<_>>()?;
    let (s1, s2) = (s[1], s[2]);
    let u = |l: &mut Lower, k: u32| l.u(k);
    let ks = u(l, 0x8000_0000);
    let sx = l.uop(Op::BitwiseXor, &[s1, s2]);
    let sign_out = l.uop(Op::BitwiseAnd, &[sx, ks]);
    let ka = u(l, 0x7FFF_FFFF);
    let abs: Vec<Id> = s.iter().map(|&x| l.uop(Op::BitwiseAnd, &[x, ka])).collect();
    let (inf, min) = (u(l, 0x7F80_0000), u(l, 0x0080_0000));
    let nan: Vec<Id> = abs
        .iter()
        .map(|&a| l.bop(Op::UGreaterThan, &[a, inf]))
        .collect();
    let inf1 = l.bop(Op::IEqual, &[abs[1], inf]);
    let inf2 = l.bop(Op::IEqual, &[abs[2], inf]);
    let zero1 = l.bop(Op::ULessThan, &[abs[1], min]);
    let zero2 = l.bop(Op::ULessThan, &[abs[2], min]);
    let k23 = u(l, 23);
    let e1 = l.uop(Op::ShiftRightLogical, &[abs[1], k23]);
    let e2 = l.uop(Op::ShiftRightLogical, &[abs[2], k23]);
    let ge = l.bop(Op::UGreaterThanEqual, &[e1, e2]);
    let d = l.uop(Op::ISub, &[e1, e2]);
    let k151 = u(l, 151);
    let far = l.bop(Op::UGreaterThanEqual, &[d, k151]);
    let uf = l.bop(Op::LogicalAnd, &[ge, far]);
    let signed_inf = l.uop(Op::BitwiseOr, &[sign_out, inf]);
    let signed_s0 = l.uop(Op::BitwiseOr, &[sign_out, abs[0]]);
    let bz = l.bop(Op::LogicalAnd, &[zero1, zero2]);
    let bi = l.bop(Op::LogicalAnd, &[inf1, inf2]);
    let indet = l.bop(Op::LogicalOr, &[bz, bi]);
    let to_zero = l.bop(Op::LogicalOr, &[zero2, inf1]);
    let to_inf = l.bop(Op::LogicalOr, &[zero1, inf2]);
    let mut r = l.select_u(nan[0], signed_inf, signed_s0);
    r = l.select_u(uf, sign_out, r);
    r = l.select_u(to_inf, signed_inf, r);
    r = l.select_u(to_zero, sign_out, r);
    let qn = u(l, 0xFFC0_0000);
    r = l.select_u(indet, qn, r);
    r = l.select_u(nan[1], s1, r);
    r = l.select_u(nan[2], s2, r);
    if v.omod != 0 || v.clamp {
        let mut f = l.tof(r);
        if v.omod != 0 {
            let k = l.fk([1.0, 2.0, 4.0, 0.5][usize::from(v.omod & 3)]);
            f = l.fop(Op::FMul, &[f, k]);
        }
        if v.clamp {
            let isn = l.bop(Op::IsNan, &[f]);
            let (z, o) = (l.fk(0.0), l.fk(1.0));
            let safe = l.op(Op::Select, l.t.float, &[isn, z, f]);
            f = l.ext(l.t.float, Glsl::FClamp, &[safe, z, o]);
        }
        r = l.tou(f);
    }
    l.write_v(w, 0, r)
}

// round_even(cl * scale) as the 16-bit integer bits; for |cl| >= 0.25 cl * (scale + 1) is an exact even integer, so
// that minus RoundEven(cl) avoids the f32 double rounding near ties (tools/rdna2spirv.py v_cvt_norm)
fn norm16(l: &mut Lower, cl: Id, snorm: bool) -> Id {
    let (sc, sc1) = if snorm {
        (32767.0, 32768.0)
    } else {
        (65535.0, 65536.0)
    };
    let ax = l.ext(l.t.float, Glsl::FAbs, &[cl]);
    let q = l.fk(0.25);
    let big = l.bop(Op::FOrdGreaterThanEqual, &[ax, q]);
    let k1 = l.fk(sc1);
    let hp = l.fop(Op::FMul, &[cl, k1]);
    let rc = l.ext(l.t.float, Glsl::RoundEven, &[cl]);
    let rbig = l.fop(Op::FSub, &[hp, rc]);
    let k = l.fk(sc);
    let ps = l.fop(Op::FMul, &[cl, k]);
    let rsm = l.ext(l.t.float, Glsl::RoundEven, &[ps]);
    let rn = l.op(Op::Select, l.t.float, &[big, rbig, rsm]);
    if snorm {
        let sint = l.sint();
        let i = l.op(Op::ConvertFToS, sint, &[rn]);
        l.op(Op::Bitcast, l.t.uint, &[i])
    } else {
        l.uop(Op::ConvertFToU, &[rn])
    }
}

// tools/rdna2spirv.py v_frexp_mant_f16 / v_frexp_exp_i16_f16 / v_ldexp_f16: bit-exact on the f16 word, measured on
// gfx1036 over every input; denormals kept and normalized, ldexp rounding a result below the normal range to nearest
// even; clamp clamps the float results to [0, 1], omod a no-op
fn frexp_ldexp_f16(l: &mut Lower, name: &str, w: &V) -> R {
    let v = w.v;
    let mut x = l.half_src(w, 0, true)?;
    if v.abs & 1 != 0 {
        let m = l.u(0x7FFF);
        x = l.uop(Op::BitwiseAnd, &[x, m]);
    }
    if v.neg & 1 != 0 {
        let m = l.u(0x8000);
        x = l.uop(Op::BitwiseXor, &[x, m]);
    }
    let u = |l: &mut Lower, k: u32| l.u(k);
    let (k10, k5) = (u(l, 10), u(l, 5));
    let e = l.uop(Op::BitFieldUExtract, &[x, k10, k5]);
    let one = u(l, 1);
    let em1 = l.uop(Op::ISub, &[e, one]);
    let k30 = u(l, 30);
    let isnorm = l.bop(Op::ULessThan, &[em1, k30]);
    let z = u(l, 0);
    let isden = l.bop(Op::IEqual, &[e, z]);
    let k8000 = u(l, 0x8000);
    let sgn = l.uop(Op::BitwiseAnd, &[x, k8000]);
    let other = l.select_u(isden, sgn, x);
    let k3ff = u(l, 0x3FF);
    let frac = l.uop(Op::BitwiseAnd, &[x, k3ff]);
    let nz = l.ne0(frac);
    let sub = l.bop(Op::LogicalAnd, &[isden, nz]);
    let fin = l.bop(Op::LogicalOr, &[isnorm, sub]);
    let k400 = u(l, 0x400);
    let wide = l.uop(Op::BitwiseOr, &[frac, k400]);
    let sig = l.select_u(isnorm, wide, frac);
    let msb = l.ext(l.t.uint, Glsl::FindUMsb, &[sig]);
    let lsh = l.uop(Op::ISub, &[k10, msb]);
    let lshc = l.ext(l.t.uint, Glsl::UMin, &[lsh, k10]);
    let sig11 = l.uop(Op::ShiftLeftLogical, &[sig, lshc]);
    let ef0 = l.select_u(isnorm, e, one);
    let ef = l.uop(Op::ISub, &[ef0, lshc]);
    let r = match name {
        "v_frexp_exp_i16_f16" => {
            let k14 = u(l, 14);
            let ex = l.uop(Op::ISub, &[ef, k14]);
            l.select_u(fin, ex, z)
        }
        "v_frexp_mant_f16" => {
            let lo10 = l.uop(Op::BitwiseAnd, &[sig11, k3ff]);
            let keep = l.uop(Op::BitwiseOr, &[sgn, lo10]);
            let k = u(l, 0x3800);
            let m = l.uop(Op::BitwiseOr, &[keep, k]);
            l.select_u(fin, m, other)
        }
        _ => {
            // S1 a signed 16-bit integer clamped to [-64, 64] added to the exponent field: past 30 inf, at 0 or
            // below a denormal, shifted right by 1 - field and rounded to nearest even
            let n16 = l.half_int(w, 1, true)?;
            let k64 = u(l, 64);
            let nb = l.uop(Op::IAdd, &[n16, k64]);
            let k129 = u(l, 129);
            let small = l.bop(Op::ULessThan, &[nb, k129]);
            let k31 = u(l, 31);
            let negb = l.uop(Op::ShiftRightLogical, &[n16, k31]);
            let neg = l.ne0(negb);
            let (kneg, kpos) = (u(l, 0xFFFF_FFC0), u(l, 64));
            let lim = l.select_u(neg, kneg, kpos);
            let nc = l.select_u(small, n16, lim);
            let e2 = l.uop(Op::IAdd, &[ef, nc]);
            let e2m1 = l.uop(Op::ISub, &[e2, one]);
            let valid = l.bop(Op::ULessThan, &[e2m1, k30]);
            let posb = l.uop(Op::ShiftRightLogical, &[e2, k31]);
            let pos = l.bop(Op::IEqual, &[posb, z]);
            let e2nz = l.ne0(e2);
            let over = l.bop(Op::LogicalAnd, &[pos, e2nz]);
            let sh = l.uop(Op::ShiftLeftLogical, &[e2, k10]);
            let lo10 = l.uop(Op::BitwiseAnd, &[sig11, k3ff]);
            let keep = l.uop(Op::BitwiseOr, &[sgn, lo10]);
            let norm = l.uop(Op::BitwiseOr, &[keep, sh]);
            let k7c = u(l, 0x7C00);
            let inf = l.uop(Op::BitwiseOr, &[sgn, k7c]);
            let sint = l.sint();
            let (one_i, twelve) = (l.op(Op::Bitcast, sint, &[one]), u(l, 12));
            let twelve_i = l.op(Op::Bitcast, sint, &[twelve]);
            let e2i = l.op(Op::Bitcast, sint, &[e2]);
            let rs = l.op(Op::ISub, sint, &[one_i, e2i]);
            let rsc = l.ext(sint, Glsl::SClamp, &[rs, one_i, twelve_i]);
            let rsu = l.op(Op::Bitcast, l.t.uint, &[rsc]);
            let q = l.uop(Op::ShiftRightLogical, &[sig11, rsu]);
            let hm = l.uop(Op::ShiftLeftLogical, &[one, rsu]);
            let half = l.uop(Op::ShiftRightLogical, &[hm, one]);
            let mask = l.uop(Op::ISub, &[hm, one]);
            let rem = l.uop(Op::BitwiseAnd, &[sig11, mask]);
            let gt = l.bop(Op::UGreaterThan, &[rem, half]);
            let eq = l.bop(Op::IEqual, &[rem, half]);
            let oddb = l.uop(Op::BitwiseAnd, &[q, one]);
            let odd = l.ne0(oddb);
            let tie = l.bop(Op::LogicalAnd, &[eq, odd]);
            let up = l.bop(Op::LogicalOr, &[gt, tie]);
            let inc = l.select_u(up, one, z);
            let qd = l.uop(Op::IAdd, &[q, inc]);
            let den = l.uop(Op::BitwiseOr, &[sgn, qd]);
            let ov = l.select_u(over, inf, den);
            let scaled = l.select_u(valid, norm, ov);
            l.select_u(fin, scaled, other)
        }
    };
    let kffff = u(l, 0xFFFF);
    let mut lo = l.uop(Op::BitwiseAnd, &[r, kffff]);
    if v.clamp && name != "v_frexp_exp_i16_f16" {
        // negative or NaN to +0, above 1.0 to 1.0
        let k15 = u(l, 15);
        let s15 = l.uop(Op::ShiftRightLogical, &[lo, k15]);
        let is_neg = l.ne0(s15);
        let e16 = l.uop(Op::BitFieldUExtract, &[lo, k10, k5]);
        let k31 = u(l, 31);
        let e31 = l.bop(Op::IEqual, &[e16, k31]);
        let f16 = l.uop(Op::BitwiseAnd, &[lo, k3ff]);
        let hf = l.ne0(f16);
        let nan = l.bop(Op::LogicalAnd, &[e31, hf]);
        let zero_out = l.bop(Op::LogicalOr, &[is_neg, nan]);
        let k3c = u(l, 0x3C00);
        let gt1 = l.bop(Op::UGreaterThan, &[lo, k3c]);
        let c1 = l.select_u(gt1, k3c, lo);
        lo = l.select_u(zero_out, z, c1);
    }
    l.write_half(w, lo)
}

// The (lo, hi) words of an f64 source, VOP3 abs and neg applied to the sign bit
fn f64_bits(l: &mut Lower, w: &V, k: usize) -> R<(Id, Id)> {
    let v = w.v;
    let o = *v.src.get(k).ok_or(())?;
    // a float inline constant is the double's bits
    if let victory_shader::gfx10::Operand::Const(c @ 240..=247) = o {
        let f = [0.5f64, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0][usize::from(c - 240)];
        let b = f.to_bits();
        let mut hi = (b >> 32) as u32;
        if v.abs >> k & 1 != 0 {
            hi &= 0x7FFF_FFFF;
        }
        if v.neg >> k & 1 != 0 {
            hi ^= 0x8000_0000;
        }
        return Ok((l.u(b as u32), l.u(hi)));
    }
    let (lo, mut hi) = (l.word(&o, 0)?, l.word(&o, 1)?);
    if let victory_shader::gfx10::Operand::Literal(x) = o {
        // a 64-bit operand's literal is its high dword
        hi = l.u(x);
        let z = l.u(0);
        return Ok((z, hi));
    }
    if v.abs >> k & 1 != 0 {
        let m = l.u(0x7FFF_FFFF);
        hi = l.uop(Op::BitwiseAnd, &[hi, m]);
    }
    if v.neg >> k & 1 != 0 {
        let m = l.u(0x8000_0000);
        hi = l.uop(Op::BitwiseXor, &[hi, m]);
    }
    Ok((lo, hi))
}

// The v_cmp_class bit index of an f64: 0 sNaN, 1 qNaN, 2 -inf, 3 -normal, 4 -denormal, 5 -0, 6 +0, 7 +denormal,
// 8 +normal, 9 +inf
fn class64(l: &mut Lower, lo: Id, hi: Id) -> Id {
    let (k20, k11) = (l.u(20), l.u(11));
    let exp = l.uop(Op::BitFieldUExtract, &[hi, k20, k11]);
    let km = l.u(0xF_FFFF);
    let mh = l.uop(Op::BitwiseAnd, &[hi, km]);
    let mor = l.uop(Op::BitwiseOr, &[mh, lo]);
    let z = l.u(0);
    let man0 = l.bop(Op::IEqual, &[mor, z]);
    let (k31, one, k19) = (l.u(31), l.u(1), l.u(19));
    let sign = l.uop(Op::ShiftRightLogical, &[hi, k31]);
    let neg = l.ne0(sign);
    let pick = |l: &mut Lower, n: u32, p: u32| {
        let (n, p) = (l.u(n), l.u(p));
        l.select_u(neg, n, p)
    };
    let normal = pick(l, 3, 8);
    let denorm = pick(l, 4, 7);
    let zero = pick(l, 5, 6);
    let inf = pick(l, 2, 9);
    let quiet = l.uop(Op::BitFieldUExtract, &[hi, k19, one]);
    let emax = l.u(0x7FF);
    let top = l.bop(Op::IEqual, &[exp, emax]);
    let bottom = l.bop(Op::IEqual, &[exp, z]);
    let special = l.select_u(man0, inf, quiet);
    let low = l.select_u(man0, zero, denorm);
    let r = l.select_u(bottom, low, normal);
    l.select_u(top, special, r)
}

// An f64 result whose VOP3 omod the hardware ignores under the game's MODE (denorm16_64 = 3, measured on gfx1036 by
// tools/rdna2spirv.py for v_div_fixup_f64, v_frexp_mant_f64 and v_ldexp_f64); clamp still applies
fn write_f64_no_omod(l: &mut Lower, w: &V, d: Id) -> R {
    let plain = victory_shader::gfx10::Valu {
        omod: 0,
        ..w.v.clone()
    };
    l.write_f64(
        &V {
            v: &plain,
            guard: w.guard,
        },
        d,
    )
}

// div_fixup at 16 and 64 bits (tools/rdna2spirv.py): NaN(S2) -> S2, NaN(S1) -> S1, 0/0 or inf/inf -> -qNaN,
// x/inf or 0/y -> +-0, x/0, inf/y or NaN(S0) -> +-inf, else S0 with the sign of S1 ^ S2; clamp applies, an omod is
// ignored on these results under the game's MODE (measured on gfx1036)
fn div_fixup(l: &mut Lower, w: &V, wide: bool) -> R {
    let v = w.v;
    let ty = if wide { l.t.ulong } else { l.t.uint };
    let k = |l: &mut Lower, x: u64| if wide { l.ul(x) } else { l.u(x as u32) };
    let mut s = Vec::new();
    for i in 0..3 {
        let x = if wide {
            let (lo, hi) = f64_bits(l, w, i)?;
            join64(l, lo, hi)
        } else {
            let mut h = l.half_src(w, i, true)?;
            if v.abs >> i & 1 != 0 {
                let m = l.u(0x7FFF);
                h = l.uop(Op::BitwiseAnd, &[h, m]);
            }
            if v.neg >> i & 1 != 0 {
                let m = l.u(0x8000);
                h = l.uop(Op::BitwiseXor, &[h, m]);
            }
            h
        };
        s.push(x);
    }
    let (signb, inf, indet) = if wide {
        (
            1u64 << 63,
            0x7FF0_0000_0000_0000u64,
            0xFFF8_0000_0000_0000u64,
        )
    } else {
        (0x8000, 0x7C00, 0xFE00)
    };
    let (kmag, kinf, z) = (k(l, signb - 1), k(l, inf), k(l, 0));
    let cls = |l: &mut Lower, x: Id| {
        let mag = l.op(Op::BitwiseAnd, ty, &[x, kmag]);
        let iz = l.bop(Op::IEqual, &[mag, z]);
        let ii = l.bop(Op::IEqual, &[mag, kinf]);
        let inan = l.bop(Op::UGreaterThan, &[mag, kinf]);
        (mag, iz, ii, inan)
    };
    let (m0, _, _, nan0) = cls(l, s[0]);
    let (_, z1, inf1, nan1) = cls(l, s[1]);
    let (_, z2, inf2, nan2) = cls(l, s[2]);
    let ks = k(l, signb);
    let sx = l.op(Op::BitwiseXor, ty, &[s[1], s[2]]);
    let sgn = l.op(Op::BitwiseAnd, ty, &[sx, ks]);
    let inf_out = l.op(Op::BitwiseOr, ty, &[sgn, kinf]);
    let norm_out = l.op(Op::BitwiseOr, ty, &[sgn, m0]);
    let zz = l.bop(Op::LogicalAnd, &[z1, z2]);
    let ii = l.bop(Op::LogicalAnd, &[inf1, inf2]);
    let ind = l.bop(Op::LogicalOr, &[zz, ii]);
    let mut zero = l.bop(Op::LogicalOr, &[inf1, z2]);
    if wide {
        // e(S2) - e(S1) <= -1076 underflows to +-0, no overflow check (measured on gfx1036)
        let (k52, k7ff) = (l.ul(52), l.ul(0x7FF));
        let e = |l: &mut Lower, x: Id| {
            let sh = l.op(Op::ShiftRightLogical, ty, &[x, k52]);
            l.op(Op::BitwiseAnd, ty, &[sh, k7ff])
        };
        let (e1, e2) = (e(l, s[1]), e(l, s[2]));
        let d = l.op(Op::ISub, ty, &[e2, e1]);
        let slong = l.m.int(64, true);
        let di = l.op(Op::Bitcast, slong, &[d]);
        let lim = l.m.constant64(slong, (-1075i64) as u64);
        let uf = l.bop(Op::SLessThan, &[di, lim]);
        zero = l.bop(Op::LogicalOr, &[zero, uf]);
    }
    let i1 = l.bop(Op::LogicalOr, &[z1, inf2]);
    let to_inf = l.bop(Op::LogicalOr, &[i1, nan0]);
    let sel = |l: &mut Lower, c: Id, a: Id, b: Id| l.op(Op::Select, ty, &[c, a, b]);
    let r1 = sel(l, to_inf, inf_out, norm_out);
    let r2 = sel(l, zero, sgn, r1);
    let kind = k(l, indet);
    let r3 = sel(l, ind, kind, r2);
    let r4 = sel(l, nan1, s[1], r3);
    let r = sel(l, nan2, s[2], r4);
    if wide {
        let f64t = l.f64_type();
        let d = l.op(Op::Bitcast, f64t, &[r]);
        return write_f64_no_omod(l, w, d);
    }
    let h = if v.clamp {
        let f = l.f16_to_f32(r);
        let (zf, o) = (l.fk(0.0), l.fk(1.0));
        let c = l.ext(l.t.float, Glsl::FClamp, &[f, zf, o]);
        l.f16_bits(c, false)
    } else {
        r
    };
    l.write_half(w, h)
}

// frexp of an f64 (tools/rdna2spirv.py, measured on gfx1036): a normal input's mantissa in [0.5, 1) with its sign and
// exponent e - 1022; a subnormal normalized, exponent msb - 1073; +-0 and inf/NaN unchanged with exponent 0
fn frexp_f64(l: &mut Lower, w: &V, mant: bool) -> R {
    let (lo, hi) = f64_bits(l, w, 0)?;
    let x = join64(l, lo, hi);
    let wide = l.t.ulong;
    let k = |l: &mut Lower, v: u64| l.ul(v);
    let (k52, k11) = (k(l, 52), k(l, 0x7FF));
    let es = l.op(Op::ShiftRightLogical, wide, &[x, k52]);
    let e = l.op(Op::BitwiseAnd, wide, &[es, k11]);
    let one = k(l, 1);
    let em1 = l.op(Op::ISub, wide, &[e, one]);
    let k2046 = k(l, 2046);
    let isnorm = l.bop(Op::ULessThan, &[em1, k2046]);
    let z = k(l, 0);
    let e0 = l.bop(Op::IEqual, &[e, z]);
    let kfrac = k(l, (1 << 52) - 1);
    let frac = l.op(Op::BitwiseAnd, wide, &[x, kfrac]);
    let fnz = l.bop(Op::INotEqual, &[frac, z]);
    let sub = l.bop(Op::LogicalAnd, &[e0, fnz]);
    let ks = k(l, 1 << 63);
    let sgn = l.op(Op::BitwiseAnd, wide, &[x, ks]);
    // the subnormal's top bit: FindUMsb over the two words
    let (flo, fhi) = split64(l, frac);
    let mh = l.ext(l.t.uint, Glsl::FindUMsb, &[fhi]);
    let ml = l.ext(l.t.uint, Glsl::FindUMsb, &[flo]);
    let k32 = l.u(32);
    let mh32 = l.uop(Op::IAdd, &[mh, k32]);
    let z32 = l.u(0);
    let has_hi = l.bop(Op::INotEqual, &[fhi, z32]);
    let msb = l.select_u(has_hi, mh32, ml);
    let r = if mant {
        let kexp = k(l, 1022 << 52);
        let nm = l.op(Op::BitwiseOr, wide, &[sgn, frac]);
        let normal = l.op(Op::BitwiseOr, wide, &[nm, kexp]);
        let k52u = l.u(52);
        let shift = l.uop(Op::ISub, &[k52u, msb]);
        let shl = l.op(Op::UConvert, wide, &[shift]);
        let sh = l.op(Op::ShiftLeftLogical, wide, &[frac, shl]);
        let sf = l.op(Op::BitwiseAnd, wide, &[sh, kfrac]);
        let sm = l.op(Op::BitwiseOr, wide, &[sgn, sf]);
        let subm = l.op(Op::BitwiseOr, wide, &[sm, kexp]);
        let r = l.op(Op::Select, wide, &[sub, subm, x]);
        l.op(Op::Select, wide, &[isnorm, normal, r])
    } else {
        let el = l.op(Op::UConvert, l.t.uint, &[e]);
        let k1022 = l.u(1022);
        let ne = l.uop(Op::ISub, &[el, k1022]);
        let k1073 = l.u(1073);
        let se = l.uop(Op::ISub, &[msb, k1073]);
        let r = l.select_u(sub, se, z32);
        let r = l.select_u(isnorm, ne, r);
        return l.write_v(w, 0, r);
    };
    // the bits as they are without clamp: no double, no Float64 (Intel Arc has no shaderFloat64)
    if !w.v.clamp {
        let (lo, hi) = split64(l, r);
        l.write_v(w, 0, lo)?;
        return l.write_v(w, 1, hi);
    }
    let f64t = l.f64_type();
    let d = l.op(Op::Bitcast, f64t, &[r]);
    write_f64_no_omod(l, w, d)
}

impl Lower<'_> {
    // x * y + z rounded once, as every v_fma_* f32 form is (tools/rdna2spirv.py emit_fma)
    pub(super) fn fma(&mut self, x: Id, y: Id, z: Id) -> Id {
        match super::fma_mode() {
            super::Fma::Glsl => self.ext(self.t.float, Glsl::Fma, &[x, y, z]),
            super::Fma::Khr => {
                self.need(crate::spirv::enums::Capability::FMAKHR);
                let r = self.m.value(Op::FmaKHR, self.t.float, &[x, y, z]);
                // a rounding of its own: ACO would fold an f16 conversion of it into one v_fma_mixlo_f16
                self.m
                    .decorate(r, crate::spirv::enums::Decoration::NoContraction, &[]);
                r
            }
            super::Fma::Exact => self.fma_exact(x, y, z),
        }
    }

    // Boldo and Melquiond's emulated FMA from single-rounded NoContraction operations (tools/rdna2spirv.py
    // fma_exact): power-of-two scaling into the normal range, Dekker's product, TwoSum, a round-to-odd sum of the
    // error terms and one final rounding; infinite or NaN operands and results take the plain Fma
    fn fma_exact(&mut self, x: Id, y: Id, z: Id) -> Id {
        let fl = self.t.float;
        let mag = |l: &mut Self, v: Id| {
            let b = l.tou(v);
            let m = l.u(0x7FFF_FFFF);
            l.uop(Op::BitwiseAnd, &[b, m])
        };
        let below = |l: &mut Self, m: Id, k: u32| {
            let k = l.u(k);
            l.bop(Op::ULessThan, &[m, k])
        };
        let above = |l: &mut Self, m: Id, k: u32| {
            let k = l.u(k);
            l.bop(Op::UGreaterThan, &[m, k])
        };
        let sel = |l: &mut Self, c: Id, a: Id, b: Id| l.op(Op::Select, fl, &[c, a, b]);
        let one = self.fk(1.0);
        let (up64, dn64, up96, dn96) = (
            self.fk(2f32.powi(64)),
            self.fk(2f32.powi(-64)),
            self.fk(2f32.powi(96)),
            self.fk(2f32.powi(-96)),
        );
        let (mx, my, mz) = (mag(self, x), mag(self, y), mag(self, z));
        let p0 = self.fop(Op::FMul, &[x, y]);
        let mp0 = mag(self, p0);
        let (b1, b2) = (above(self, mp0, 0x7E7F_FFFF), above(self, mz, 0x7E7F_FFFF));
        let big = self.bop(Op::LogicalOr, &[b1, b2]);
        let (t1, t2) = (below(self, mp0, 0x1980_0000), below(self, mz, 0x2880_0000));
        let tiny = self.bop(Op::LogicalAnd, &[t1, t2]);
        let xsm = self.bop(Op::ULessThan, &[mx, my]);
        let (a, b) = (sel(self, xsm, one, dn64), sel(self, xsm, up96, one));
        let b = sel(self, tiny, b, one);
        let fx = sel(self, big, a, b);
        let (a, b) = (sel(self, xsm, dn64, one), sel(self, xsm, one, up96));
        let b = sel(self, tiny, b, one);
        let fy = sel(self, big, a, b);
        let b = sel(self, tiny, up96, one);
        let fz = sel(self, big, dn64, b);
        let b = sel(self, tiny, dn96, one);
        let fr = sel(self, big, up64, b);
        let x1 = self.fop(Op::FMul, &[x, fx]);
        let y1 = self.fop(Op::FMul, &[y, fy]);
        let z1 = self.fop(Op::FMul, &[z, fz]);
        let (mx1, my1) = (mag(self, x1), mag(self, y1));
        let (c1, c2) = (below(self, mx1, 0x0D80_0000), above(self, my1, 0x3580_0000));
        let bx = self.bop(Op::LogicalAnd, &[c1, c2]);
        let (c1, c2) = (below(self, my1, 0x0D80_0000), above(self, mx1, 0x3580_0000));
        let by = self.bop(Op::LogicalAnd, &[c1, c2]);
        let s = sel(self, by, dn64, one);
        let s = sel(self, bx, up64, s);
        let xa = self.fop(Op::FMul, &[x1, s]);
        let s = sel(self, by, up64, one);
        let s = sel(self, bx, dn64, s);
        let ya = self.fop(Op::FMul, &[y1, s]);
        let p = self.fop(Op::FMul, &[xa, ya]);
        let split = |l: &mut Self, v: Id| {
            let b = l.tou(v);
            let m = l.u(0xFFFF_F000);
            let h = l.uop(Op::BitwiseAnd, &[b, m]);
            let hi = l.tof(h);
            let lo = l.fop(Op::FSub, &[v, hi]);
            (hi, lo)
        };
        let ((xh, xl), (yh, yl)) = (split(self, xa), split(self, ya));
        let hh = self.fop(Op::FMul, &[xh, yh]);
        let t1 = self.fop(Op::FSub, &[hh, p]);
        let hl = self.fop(Op::FMul, &[xh, yl]);
        let t2 = self.fop(Op::FAdd, &[t1, hl]);
        let lh = self.fop(Op::FMul, &[xl, yh]);
        let t3 = self.fop(Op::FAdd, &[t2, lh]);
        let ll = self.fop(Op::FMul, &[xl, yl]);
        let pe = self.fop(Op::FAdd, &[t3, ll]);
        let two_sum = |l: &mut Self, a: Id, b: Id| {
            let s = l.fop(Op::FAdd, &[a, b]);
            let bb = l.fop(Op::FSub, &[s, a]);
            let sb = l.fop(Op::FSub, &[s, bb]);
            let da = l.fop(Op::FSub, &[a, sb]);
            let db = l.fop(Op::FSub, &[b, bb]);
            (s, l.fop(Op::FAdd, &[da, db]))
        };
        let (th, tl) = two_sum(self, p, z1);
        let (s, e) = two_sum(self, tl, pe);
        let (sbits, ebits) = (self.tou(s), self.tou(e));
        let k1 = self.u(1);
        let lsb = self.uop(Op::BitwiseAnd, &[sbits, k1]);
        let k0 = self.u(0);
        let even = self.bop(Op::IEqual, &[lsb, k0]);
        let zf = self.fk(0.0);
        let nz = self.bop(Op::FUnordNotEqual, &[e, zf]);
        let fin = self.bop(Op::FOrdEqual, &[e, e]);
        let inexact = self.bop(Op::LogicalAnd, &[nz, fin]);
        let xe = self.uop(Op::BitwiseXor, &[sbits, ebits]);
        let same = below(self, xe, 0x8000_0000);
        let inc = self.uop(Op::IAdd, &[sbits, k1]);
        let dec = self.uop(Op::ISub, &[sbits, k1]);
        let adj = self.select_u(same, inc, dec);
        let odd = self.bop(Op::LogicalAnd, &[even, inexact]);
        let vb = self.select_u(odd, adj, sbits);
        let v = self.tof(vb);
        let vz = self.bop(Op::FOrdEqual, &[v, zf]);
        let sum = self.fop(Op::FAdd, &[th, v]);
        let rs = sel(self, vz, th, sum);
        let rr = self.fop(Op::FMul, &[rs, fr]);
        let (s1, s2, s3) = (
            above(self, mx, 0x7F7F_FFFF),
            above(self, my, 0x7F7F_FFFF),
            above(self, mz, 0x7F7F_FFFF),
        );
        let nan = self.bop(Op::IsNan, &[rr]);
        let o1 = self.bop(Op::LogicalOr, &[s1, s2]);
        let o2 = self.bop(Op::LogicalOr, &[s3, nan]);
        let special = self.bop(Op::LogicalOr, &[o1, o2]);
        let g = self.ext(fl, Glsl::Fma, &[x, y, z]);
        sel(self, special, g, rr)
    }
}

// A 64-bit integer source's two dwords: a literal is zero-extended
fn src64_words(l: &mut Lower, w: &V, k: usize) -> R<(Id, Id)> {
    let o = *w.v.src.get(k).ok_or(())?;
    if let victory_shader::gfx10::Operand::Literal(x) = o {
        return Ok((l.u(x), l.u(0)));
    }
    Ok((l.word(&o, 0)?, l.word(&o, 1)?))
}

// This lane's VCC bit
fn vcc_bit(l: &mut Lower) -> Id {
    let lo = l.get(victory_shader::ir::Reg::S(106));
    let hi = if l.wave64 {
        Some(l.get(victory_shader::ir::Reg::S(107)))
    } else {
        None
    };
    l.lane_bit(lo, hi)
}
