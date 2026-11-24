//! Operand reads and writes, EXEC and lane-mask helpers (`Gen` in `tools/rdna2spirv.py`).

use super::{Gen, R, RegKind, unsupported};
use crate::ir::{Operand, Val};
use crate::lane_masks::{self, Key, Kind};
use crate::spirv::pynum::pack;

pub const SDWA_SEL: &[(&str, (i128, i128))] = &[
    ("BYTE_0", (0, 8)),
    ("BYTE_1", (8, 8)),
    ("BYTE_2", (16, 8)),
    ("BYTE_3", (24, 8)),
    ("WORD_0", (0, 16)),
    ("WORD_1", (16, 16)),
    ("DWORD", (0, 32)),
];

fn sdwa_sel(s: &str) -> R<(i128, i128)> {
    SDWA_SEL
        .iter()
        .find(|(k, _)| *k == s)
        .map(|(_, v)| *v)
        .ok_or_else(|| super::Unsupported("EXC KeyError".into()))
}

pub fn int_v(a: &Operand) -> i128 {
    match a.v {
        Some(Val::Int(v)) => v,
        Some(Val::Float(f)) => f as i128,
        None => 0,
    }
}

/// `struct.unpack("<I", struct.pack("<f", v))`.
pub fn f32_bits(a: &Operand) -> R<i128> {
    let f = match a.v {
        Some(Val::Float(f)) => f,
        Some(Val::Int(i)) => i as f64,
        None => 0.0,
    };
    pack(f, 32)
        .map(i128::from)
        .ok_or_else(|| super::Unsupported("EXC OverflowError".into()))
}

fn kind_of(k: &str) -> RegKind {
    if k == "vgpr" {
        RegKind::Vgpr
    } else {
        RegKind::Sgpr
    }
}

impl Gen {
    pub fn has_mask(&self, k: Key) -> bool {
        self.cur_masks.iter().any(|(x, _)| *x == k)
    }

    fn mask_kind(&self, k: Key) -> Option<Kind> {
        self.cur_masks
            .iter()
            .find(|(x, _)| *x == k)
            .map(|(_, v)| *v)
    }

    pub fn imm_val(&self, a: &Operand) -> Option<u32> {
        if a.abs == Some(true) || a.neg == Some(true) {
            return None;
        }
        match a.k.as_str() {
            "imm" => Some((int_v(a) & 0xFFFF_FFFF) as u32),
            "sgpr" if a.nn() == 1 => self.sgpr_imm.get(&a.r1()).copied(),
            "special" if a.tt() == "null" => Some(0),
            _ => None,
        }
    }

    pub fn src_u(&mut self, a: &Operand) -> R<String> {
        let k = a.k.as_str();
        let t = a.tt();
        let v = if k == "vgpr" || k == "sgpr" {
            if a.nn() != 1 {
                return unsupported("64-bit operand");
            }
            self.load_reg(kind_of(k), a.r1())?
        } else if k == "special" && t == "null" {
            self.cu(0)
        } else if k == "special" && ["exec_lo", "exec", "exec_hi"].contains(&t) {
            self.exec_value()?
        } else if k == "special" && t == "m0" {
            let v = self.tmp();
            self.emit(format!("{v} = OpLoad %uint %m0"))?;
            v
        } else if k == "special" && t == "vcc_hi" {
            let v = self.tmp();
            let src = if self.wave64 && self.has_mask(Key::Vcc) {
                "%vcc"
            } else {
                "%vcc_hi"
            };
            self.emit(format!("{v} = OpLoad %uint {src}"))?;
            v
        } else if k == "special" && (t == "scc" || t == "src_scc") {
            let v = self.tmp();
            self.emit(format!("{v} = OpLoad %uint %scc"))?;
            v
        } else if k == "special" && t == "src_pops_exiting_wave_id" {
            self.uses_pops = true;
            self.cu(0)
        } else if k == "imm" {
            self.cu(int_v(a))
        } else if k == "fimm" {
            let b = f32_bits(a)?;
            self.cu(b)
        } else if k == "special" && (t == "vcc_lo" || t == "vcc") {
            let v = self.tmp();
            self.emit(format!("{v} = OpLoad %uint %vcc"))?;
            v
        } else if k == "ssa" {
            a.ssa.clone().unwrap_or_default()
        } else {
            return unsupported(format!("operand {}", a.t.as_deref().unwrap_or(k)));
        };
        let v = if a.sdwa_sel.is_some() {
            self.sdwa_src(v, a)?
        } else {
            v
        };
        self.modify(v, a)
    }

    pub fn src_f(&mut self, a: &Operand) -> R<String> {
        let u = self.src_u(a)?;
        self.tof(&u)
    }

    pub fn src_u_sign_mods(&mut self, a: &Operand) -> R<String> {
        let mut plain = a.clone();
        plain.abs = None;
        plain.neg = None;
        let mut u = self.src_u(&plain)?;
        if a.abs == Some(true) {
            let g = self.tmp();
            let c = self.cu(0x7FFF_FFFF);
            self.emit(format!("{g} = OpBitwiseAnd %uint {u} {c}"))?;
            u = g;
        }
        if a.neg == Some(true) {
            let g = self.tmp();
            let c = self.cu(0x8000_0000);
            self.emit(format!("{g} = OpBitwiseXor %uint {u} {c}"))?;
            u = g;
        }
        Ok(u)
    }

    pub fn modify(&mut self, v: String, a: &Operand) -> R<String> {
        if a.abs != Some(true) && a.neg != Some(true) {
            return Ok(v);
        }
        let mut f = self.tof(&v)?;
        if a.abs == Some(true) {
            let g = self.tmp();
            self.emit(format!("{g} = OpExtInst %float %glsl FAbs {f}"))?;
            f = g;
        }
        if a.neg == Some(true) {
            let g = self.tmp();
            self.emit(format!("{g} = OpFNegate %float {f}"))?;
            f = g;
        }
        self.tou(&f)
    }

    pub fn sdwa_src(&mut self, v: String, a: &Operand) -> R<String> {
        let (off, width) = sdwa_sel(a.sdwa_sel.as_deref().unwrap_or(""))?;
        if width == 32 {
            return Ok(v);
        }
        let r = self.tmp();
        let f = if a.sext == Some(true) {
            "OpBitFieldSExtract"
        } else {
            "OpBitFieldUExtract"
        };
        let (o, w) = (self.cu(off), self.cu(width));
        self.emit(format!("{r} = {f} %uint {v} {o} {w}"))?;
        Ok(r)
    }

    pub fn sdwa_dst(&mut self, d: &Operand, val: String) -> R<String> {
        let (sel, unused) = d.sdwa_dst.clone().unwrap();
        let (off, width) = sdwa_sel(&sel)?;
        if width == 32 {
            return Ok(val);
        }
        let r = self.tmp();
        if unused == "UNUSED_PRESERVE" {
            let old = self.load_reg(RegKind::Vgpr, d.r1())?;
            let (o, w) = (self.cu(off), self.cu(width));
            self.emit(format!("{r} = OpBitFieldInsert %uint {old} {val} {o} {w}"))?;
            return Ok(r);
        }
        let lo = self.tmp();
        let ext = if unused == "UNUSED_SEXT" {
            "OpBitFieldSExtract"
        } else {
            "OpBitFieldUExtract"
        };
        let (z, w) = (self.cu(0), self.cu(width));
        self.emit(format!("{lo} = {ext} %uint {val} {z} {w}"))?;
        let o = self.cu(off);
        self.emit(format!("{r} = OpShiftLeftLogical %uint {lo} {o}"))?;
        Ok(r)
    }

    /// `opsel_bits(mods, nsrc)`: (source selects, destination bit).
    pub fn opsel_bits(mods: &[String], nsrc: usize) -> (Vec<i64>, i64) {
        let Some(sel) = mods.iter().find(|m| m.starts_with("op_sel:")) else {
            return (vec![0; nsrc], 0);
        };
        let inner = sel
            .split_once('[')
            .map_or("", |x| x.1)
            .trim_end_matches(']');
        let mut bits: Vec<i64> = inner
            .split(',')
            .map(|x| x.trim().parse().unwrap_or(0))
            .collect();
        bits.extend(std::iter::repeat_n(0, nsrc + 1));
        (bits[..nsrc].to_vec(), bits[nsrc])
    }

    pub fn u16_half(&mut self, u: &str, hi: bool) -> R<String> {
        let h = self.tmp();
        if hi {
            let c = self.cu(16);
            self.emit(format!("{h} = OpShiftRightLogical %uint {u} {c}"))?;
        } else {
            let c = self.cu(0xFFFF);
            self.emit(format!("{h} = OpBitwiseAnd %uint {u} {c}"))?;
        }
        Ok(h)
    }

    pub fn tmp_bool_nz(&mut self, v: &str) -> R<String> {
        let b = self.tmp();
        let z = self.cu(0);
        self.emit(format!("{b} = OpINotEqual %bool {v} {z}"))?;
        Ok(b)
    }

    pub fn set_exec(&mut self, mask_u: &str) -> R<()> {
        let b = self.tmp_bool_nz(mask_u)?;
        self.emit(format!("OpStore %active {b}"))?;
        self.uses_active = true;
        Ok(())
    }

    pub fn fconst(&mut self, x: f64) -> R<String> {
        let bits = pack(x, 32).ok_or_else(|| super::Unsupported("EXC OverflowError".into()))?;
        let c = self.cu(i128::from(bits));
        self.tof(&c)
    }

    pub fn local_index(&mut self) -> R<String> {
        let li = self.tmp();
        if self.stage == "ms" {
            self.emit(format!("{li} = OpLoad %uint %local_index"))?;
            return Ok(li);
        }
        let [lid, x, y, z, lx, t1, t2] = std::array::from_fn(|_| self.tmp());
        let (sx, sy, _) = self.cs.as_ref().unwrap().size;
        self.emit(format!("{lid} = OpLoad %v3uint %local_id"))?;
        self.emit(format!("{x} = OpCompositeExtract %uint {lid} 0"))?;
        self.emit(format!("{y} = OpCompositeExtract %uint {lid} 1"))?;
        self.emit(format!("{z} = OpCompositeExtract %uint {lid} 2"))?;
        let c = self.cu(i128::from(sx));
        self.emit(format!("{t1} = OpIMul %uint {y} {c}"))?;
        let c = self.cu(i128::from(sx * sy));
        self.emit(format!("{t2} = OpIMul %uint {z} {c}"))?;
        self.emit(format!("{lx} = OpIAdd %uint {x} {t1}"))?;
        self.emit(format!("{li} = OpIAdd %uint {lx} {t2}"))?;
        Ok(li)
    }

    pub fn subgroup_lane(&mut self) -> R<String> {
        self.uses_subgroup = true;
        let r = self.tmp();
        self.emit(format!("{r} = OpLoad %uint %sg_lane"))?;
        Ok(r)
    }

    pub fn wave32_fragment(&self) -> bool {
        self.stage == "ps" && !self.wave64
    }

    pub fn wave_lane(&mut self) -> R<String> {
        let lane = self.tmp();
        if self.stage == "cs" || self.stage == "ms" {
            let li = self.local_index()?;
            let c = self.cu(if self.wave64 { 63 } else { 31 });
            self.emit(format!("{lane} = OpBitwiseAnd %uint {li} {c}"))?;
        } else {
            let sl = self.subgroup_lane()?;
            if self.wave32_fragment() {
                let c = self.cu(31);
                self.emit(format!("{lane} = OpBitwiseAnd %uint {sl} {c}"))?;
            } else {
                self.emit(format!("{lane} = OpCopyObject %uint {sl}"))?;
            }
        }
        Ok(lane)
    }

    /// `exec_half_write(half, val, const)`.
    pub fn exec_half_write(&mut self, half: u8, val: Option<&str>, konst: Option<i128>) -> R<()> {
        let lane = self.wave_lane()?;
        let [rel, inh, bit, on, cur, new] = std::array::from_fn(|_| self.tmp());
        let c32 = self.cu(32);
        if half == 0 {
            self.emit(format!("{inh} = OpULessThan %bool {lane} {c32}"))?;
            self.emit(format!("{rel} = OpCopyObject %uint {lane}"))?;
        } else {
            self.emit(format!("{inh} = OpUGreaterThanEqual %bool {lane} {c32}"))?;
            self.emit(format!("{rel} = OpISub %uint {lane} {c32}"))?;
        }
        if let Some(k) = konst {
            let r31 = self.tmp();
            let c31 = self.cu(31);
            self.emit(format!("{r31} = OpBitwiseAnd %uint {rel} {c31}"))?;
            let shr = self.tmp();
            let ck = self.cu(k & 0xFFFF_FFFF);
            self.emit(format!("{shr} = OpShiftRightLogical %uint {ck} {r31}"))?;
            let c1 = self.cu(1);
            self.emit(format!("{bit} = OpBitwiseAnd %uint {shr} {c1}"))?;
            let z = self.cu(0);
            self.emit(format!("{on} = OpINotEqual %bool {bit} {z}"))?;
        } else {
            let z = self.cu(0);
            self.emit(format!("{on} = OpINotEqual %bool {} {z}", val.unwrap()))?;
        }
        self.emit(format!("{cur} = OpLoad %bool %active"))?;
        self.emit(format!("{new} = OpSelect %bool {inh} {on} {cur}"))?;
        self.emit(format!("OpStore %active {new}"))?;
        self.uses_active = true;
        Ok(())
    }

    /// `vcc_half_keeps_mask`.
    fn vcc_half_keeps_mask(&self) -> bool {
        if !self.has_mask(Key::Vcc) {
            return false;
        }
        let Some(ins) = &self.cur_insn else {
            return true;
        };
        let mut st: lane_masks::State = self.cur_masks.iter().copied().collect();
        for x in ins.args.iter().skip(1) {
            if x.k == "sgpr" && x.nn() == 1 {
                let r = x.r1();
                if !st.contains_key(&Key::Sgpr(r))
                    && matches!(self.sgpr_imm.get(&r), Some(0) | Some(0xFFFF_FFFF))
                {
                    st.insert(Key::Sgpr(r), Kind::Either);
                }
            }
        }
        lane_masks::step(&mut st, ins, true);
        st.get(&Key::Vcc).is_some_and(|k| k.is_mask())
    }

    pub fn dst(&mut self, a: &Operand, val: String) -> R<()> {
        self.dst_e(a, val, false)
    }

    pub fn dst_e(&mut self, a: &Operand, mut val: String, eager: bool) -> R<()> {
        if a.sdwa_dst.is_some() && a.k == "vgpr" {
            val = self.sdwa_dst(a, val)?;
        }
        let (k, t) = (a.k.as_str(), a.tt());
        if k == "special" && t == "null" {
            return Ok(());
        }
        if self.wave64 && k == "special" && (t == "exec_lo" || t == "exec_hi") {
            return self.exec_half_write(u8::from(t == "exec_hi"), Some(&val), None);
        }
        if k == "special" && (t == "exec_lo" || t == "exec") {
            return self.set_exec(&val);
        }
        if k == "vgpr" && a.nn() == 1 {
            if self.write_all_lanes
                || ((self.active_run || self.exec_static_true) && self.dpp_guard.is_none())
            {
                return self.store_reg(RegKind::Vgpr, a.r1(), &val);
            }
            let p = self.reg_ptr(RegKind::Vgpr, a.r1());
            let (old, r) = (self.tmp(), self.tmp());
            self.emit(format!("{old} = OpLoad %uint {p}"))?;
            if eager {
                let mut mask = self.exec_value()?;
                if let Some(g) = self.dpp_guard.clone() {
                    let guarded = self.tmp();
                    let z = self.cu(0);
                    self.emit(format!("{guarded} = OpSelect %uint {g} {mask} {z}"))?;
                    mask = guarded;
                }
                let [keep, write, preserve] = std::array::from_fn(|_| self.tmp());
                self.emit(format!("{keep} = OpNot %uint {mask}"))?;
                self.emit(format!("{write} = OpBitwiseAnd %uint {val} {mask}"))?;
                self.emit(format!("{preserve} = OpBitwiseAnd %uint {old} {keep}"))?;
                self.emit(format!("{r} = OpBitwiseOr %uint {write} {preserve}"))?;
            } else {
                let mut active = self.active_b()?;
                if let Some(g) = self.dpp_guard.clone() {
                    let guarded = self.tmp();
                    self.emit(format!("{guarded} = OpLogicalAnd %bool {active} {g}"))?;
                    active = guarded;
                }
                self.emit(format!("{r} = OpSelect %uint {active} {val} {old}"))?;
            }
            return self.emit(format!("OpStore {p} {r}"));
        }
        if k == "sgpr" && a.nn() == 1 {
            return self.store_reg(RegKind::Sgpr, a.r1(), &val);
        }
        if self.wave64
            && k == "special"
            && (t == "vcc_lo" || t == "vcc_hi")
            && self.vcc_half_keeps_mask()
        {
            let half = if t == "vcc_hi" { "hi" } else { "lo" };
            self.put_mask(a, &val, Some(half))?;
            if t == "vcc_hi" {
                self.emit(format!("OpStore %vcc_hi {val}"))?;
            }
            return Ok(());
        }
        match (k, t) {
            ("special", "vcc_lo" | "vcc") => self.emit(format!("OpStore %vcc {val}")),
            ("special", "m0") => self.emit(format!("OpStore %m0 {val}")),
            ("special", "vcc_hi") => self.emit(format!("OpStore %vcc_hi {val}")),
            ("special", "scc") => self.emit(format!("OpStore %scc {val}")),
            _ => unsupported(format!("destination {}", a.t.as_deref().unwrap_or(k))),
        }
    }

    pub fn holds_lane_mask(&self, a: &Operand) -> bool {
        match a.k.as_str() {
            "special" => {
                let t = a.tt();
                t.starts_with("exec")
                    || ((t == "vcc" || t == "vcc_lo") && self.has_mask(Key::Vcc))
                    || (t == "vcc_hi" && self.wave64 && self.has_mask(Key::Vcc))
            }
            "sgpr" => {
                let (r, n) = (a.r1(), a.nn());
                if n == 2 {
                    (0..2).any(|i| self.has_mask(Key::Sgpr(r + i)))
                        && (0..2).all(|i| {
                            self.has_mask(Key::Sgpr(r + i))
                                || self.cur_either.contains(&Key::Sgpr(r + i))
                        })
                } else {
                    (0..n).all(|i| self.has_mask(Key::Sgpr(r + i)))
                }
            }
            _ => false,
        }
    }

    pub fn is_mask_op(&self, x: &Operand) -> bool {
        self.holds_lane_mask(x)
            || (x.k == "special" && (x.tt().starts_with("exec") || x.tt().starts_with("vcc")))
    }

    pub fn mask_half(&self, a: &Operand) -> Option<&'static str> {
        if a.k == "special" {
            return match a.tt() {
                "exec_lo" | "vcc_lo" => Some("lo"),
                "exec_hi" | "vcc_hi" => Some("hi"),
                _ => None,
            };
        }
        if a.k == "sgpr" && a.nn() == 1 {
            return match self.mask_kind(Key::Sgpr(a.r1())) {
                Some(Kind::MaskLo) => Some("lo"),
                Some(Kind::MaskHi) => Some("hi"),
                _ => None,
            };
        }
        None
    }

    /// This lane's bit of `word` (lane mod 32) as 0 / ~0.
    fn lane_bit_of(&mut self, lane: &str, word: &str) -> R<String> {
        let [sh, shr, bit, r] = std::array::from_fn(|_| self.tmp());
        let c31 = self.cu(31);
        self.emit(format!("{sh} = OpBitwiseAnd %uint {lane} {c31}"))?;
        self.emit(format!("{shr} = OpShiftRightLogical %uint {word} {sh}"))?;
        let c1 = self.cu(1);
        self.emit(format!("{bit} = OpBitwiseAnd %uint {shr} {c1}"))?;
        let nz = self.tmp_bool_nz(&bit)?;
        let (ones, z) = (self.cu(0xFFFF_FFFF), self.cu(0));
        self.emit(format!("{r} = OpSelect %uint {nz} {ones} {z}"))?;
        Ok(r)
    }

    pub fn mask_src(&mut self, a: &Operand, wide: bool) -> R<String> {
        if a.k == "sgpr" {
            let r = a.r1();
            if self.holds_lane_mask(a) {
                if self.wave64 && wide && a.n == Some(2) {
                    let (lo, hi) = (
                        self.load_reg(RegKind::Sgpr, r)?,
                        self.load_reg(RegKind::Sgpr, r + 1)?,
                    );
                    let (up, sel) = (self.tmp(), self.tmp());
                    let lane = self.wave_lane()?;
                    let c = self.cu(32);
                    self.emit(format!("{up} = OpUGreaterThanEqual %bool {lane} {c}"))?;
                    self.emit(format!("{sel} = OpSelect %uint {up} {hi} {lo}"))?;
                    return Ok(sel);
                }
                return self.load_reg(RegKind::Sgpr, r);
            }
            let lane = self.wave_lane()?;
            let mut word = self.load_reg(RegKind::Sgpr, r)?;
            if a.nn() == 2 && wide && self.wave64 {
                let hi = self.load_reg(RegKind::Sgpr, r + 1)?;
                let (up, sel) = (self.tmp(), self.tmp());
                let c = self.cu(32);
                self.emit(format!("{up} = OpUGreaterThanEqual %bool {lane} {c}"))?;
                self.emit(format!("{sel} = OpSelect %uint {up} {hi} {word}"))?;
                word = sel;
            }
            return self.lane_bit_of(&lane, &word);
        }
        let t = a.tt();
        if a.k == "special" && t == "null" {
            return Ok(self.cu(0));
        }
        if a.k == "special" && ["vcc", "vcc_lo", "vcc_hi"].contains(&t) {
            let v = self.tmp();
            self.emit(format!("{v} = OpLoad %uint %vcc"))?;
            return Ok(v);
        }
        if a.k == "special" && ["exec", "exec_lo", "exec_hi"].contains(&t) {
            return self.exec_value();
        }
        if a.k == "imm" {
            let w64 = wide && self.wave64;
            let v = int_v(a)
                & if w64 {
                    0xFFFF_FFFF_FFFF_FFFF
                } else {
                    0xFFFF_FFFF
                };
            let (lo, hi) = (v & 0xFFFF_FFFF, v >> 32);
            if (lo == 0 || lo == 0xFFFF_FFFF) && (hi == lo || !w64) {
                return Ok(self.cu(lo));
            }
            let lane = self.wave_lane()?;
            let [sh, word, shr, bit, r] = std::array::from_fn(|_| self.tmp());
            let c31 = self.cu(31);
            self.emit(format!("{sh} = OpBitwiseAnd %uint {lane} {c31}"))?;
            if w64 && hi != lo {
                let up = self.tmp();
                let c32 = self.cu(32);
                self.emit(format!("{up} = OpUGreaterThanEqual %bool {lane} {c32}"))?;
                let (ch, cl) = (self.cu(hi), self.cu(lo));
                self.emit(format!("{word} = OpSelect %uint {up} {ch} {cl}"))?;
            } else {
                let cl = self.cu(lo);
                self.emit(format!("{word} = OpCopyObject %uint {cl}"))?;
            }
            self.emit(format!("{shr} = OpShiftRightLogical %uint {word} {sh}"))?;
            let c1 = self.cu(1);
            self.emit(format!("{bit} = OpBitwiseAnd %uint {shr} {c1}"))?;
            let nz = self.tmp_bool_nz(&bit)?;
            let (ones, z) = (self.cu(0xFFFF_FFFF), self.cu(0));
            self.emit(format!("{r} = OpSelect %uint {nz} {ones} {z}"))?;
            return Ok(r);
        }
        unsupported("mask operand")
    }

    pub fn mask_dst(&mut self, d: &Operand, v: &str) -> R<()> {
        let t = d.tt();
        if d.k == "special" && (t == "exec" || t == "exec_lo") {
            self.set_exec(v)
        } else if d.k == "special" && t == "null" {
            Ok(())
        } else if d.k == "sgpr" {
            self.store_reg(RegKind::Sgpr, d.r1(), v)?;
            if d.n == Some(2) {
                self.store_reg(RegKind::Sgpr, d.r1() + 1, v)?;
            }
            Ok(())
        } else if d.k == "special" && (t == "vcc" || t == "vcc_lo") {
            self.emit(format!("OpStore %vcc {v}"))
        } else {
            unsupported("mask destination")
        }
    }

    pub fn put_mask(&mut self, d: &Operand, v: &str, half: Option<&str>) -> R<()> {
        let t = d.tt();
        if half.is_some()
            && d.k == "special"
            && ["exec_lo", "exec_hi", "vcc_lo", "vcc_hi"].contains(&t)
        {
            let h = u8::from(t.ends_with("hi"));
            if t.starts_with("exec") {
                return self.exec_half_write(h, Some(v), None);
            }
            let [lane, inh, cur, new] = std::array::from_fn(|_| self.tmp());
            let wl = self.wave_lane()?;
            self.emit(format!("{lane} = OpCopyObject %uint {wl}"))?;
            let c32 = self.cu(32);
            let cmp = if h == 1 {
                "OpUGreaterThanEqual"
            } else {
                "OpULessThan"
            };
            self.emit(format!("{inh} = {cmp} %bool {lane} {c32}"))?;
            self.emit(format!("{cur} = OpLoad %uint %vcc"))?;
            self.emit(format!("{new} = OpSelect %uint {inh} {v} {cur}"))?;
            return self.emit(format!("OpStore %vcc {new}"));
        }
        self.mask_dst(d, v)
    }

    pub fn src64_data(&mut self, s: &Operand, op: &str, allow_vgpr: bool) -> R<(String, String)> {
        if s.n == Some(2) && (s.k == "sgpr" || (allow_vgpr && s.k == "vgpr")) {
            let k = kind_of(&s.k);
            return Ok((self.load_reg(k, s.r1())?, self.load_reg(k, s.r1() + 1)?));
        }
        if s.k == "imm" {
            let v = int_v(s) & 0xFFFF_FFFF_FFFF_FFFF;
            return Ok((self.cu(v & 0xFFFF_FFFF), self.cu(v >> 32)));
        }
        if s.k == "special" && s.tt() == "null" {
            return Ok((self.cu(0), self.cu(0)));
        }
        unsupported(format!("{op} source"))
    }

    pub fn dst64_data(
        &mut self,
        d: &Operand,
        rlo: &str,
        rhi: &str,
        op: &str,
        allow_null: bool,
    ) -> R<()> {
        if allow_null && d.k == "special" && d.tt() == "null" {
            return Ok(());
        }
        if d.k != "sgpr" || d.n != Some(2) {
            return unsupported(format!("{op} destination"));
        }
        self.store_reg(RegKind::Sgpr, d.r1(), rlo)?;
        self.store_reg(RegKind::Sgpr, d.r1() + 1, rhi)
    }

    pub fn clamp_mods(&mut self, mut v: String, mods: &[String], allow_omod: bool) -> R<String> {
        if allow_omod {
            for m in mods {
                let k = match m.as_str() {
                    "mul:2" => 2.0,
                    "mul:4" => 4.0,
                    "div:2" => 0.5,
                    _ => continue,
                };
                let c = self.fconst(k)?;
                let g = self.tmp();
                self.emit(format!("{g} = OpFMul %float {v} {c}"))?;
                v = g;
            }
        }
        if mods.iter().any(|m| m == "clamp") {
            let g = self.tmp();
            self.emit(format!("{g} = OpExtInst %float %glsl FClamp {v} %f0 %f1"))?;
            return Ok(g);
        }
        Ok(v)
    }

    /// `desc_cache_ok`: the next instruction is at the top level of its block.
    pub fn desc_cache_ok(&mut self) -> bool {
        let (epoch, mut seen, mut open) = std::mem::take(&mut self.scan);
        if epoch != self.body_gen {
            seen = 0;
            open.clear();
        }
        for line in &self.body[seen.min(self.body.len())..] {
            let s = line.trim();
            if s.starts_with("OpSelectionMerge ") || s.starts_with("OpLoopMerge ") {
                open.push(s.split_whitespace().nth(1).unwrap_or("").to_string());
            } else if s.ends_with("= OpLabel") {
                let name = s.split_whitespace().next().unwrap_or("");
                if let Some(i) = open.iter().position(|x| x == name) {
                    open.truncate(i);
                }
            }
        }
        let ok = open.is_empty();
        self.scan = (self.body_gen, self.body.len(), open);
        ok
    }

    /// `mov64(d, s)`.
    pub fn mov64(&mut self, d: &Operand, s: &Operand) -> R<()> {
        if d.k == "special" && d.tt() == "exec" {
            let m = self.mask_src(s, true)?;
            return self.set_exec(&m);
        }
        if d.k == "special" && (d.tt() == "vcc" || d.tt() == "vcc_lo") {
            let m = self.mask_src(s, true)?;
            return self.emit(format!("OpStore %vcc {m}"));
        }
        if d.k != "sgpr" || d.n != Some(2) {
            return unsupported("s_mov_b64 destination");
        }
        let (mut lit_lo, mut lit_hi) = (None, None);
        let (lo, hi);
        if s.k == "special" && s.tt() == "exec" {
            lo = self.exec_value()?;
            hi = lo.clone();
        } else if s.k == "sgpr" && s.n == Some(2) {
            lit_lo = self.sgpr_imm.get(&s.r1()).copied();
            lit_hi = self.sgpr_imm.get(&(s.r1() + 1)).copied();
            lo = self.load_reg(RegKind::Sgpr, s.r1())?;
            hi = self.load_reg(RegKind::Sgpr, s.r1() + 1)?;
        } else if s.k == "imm" {
            let v = int_v(s) & 0xFFFF_FFFF_FFFF_FFFF;
            lit_lo = Some((v & 0xFFFF_FFFF) as u32);
            lit_hi = Some(((v >> 32) & 0xFFFF_FFFF) as u32);
            lo = self.cu(v & 0xFFFF_FFFF);
            hi = self.cu((v >> 32) & 0xFFFF_FFFF);
        } else if s.k == "special" && s.tt() == "vcc" {
            lo = self.tmp();
            hi = lo.clone();
            self.emit(format!("{lo} = OpLoad %uint %vcc"))?;
        } else {
            return unsupported("s_mov_b64 source");
        }
        self.store_reg(RegKind::Sgpr, d.r1(), &lo)?;
        self.store_reg(RegKind::Sgpr, d.r1() + 1, &hi)?;
        if self.desc_cache_ok() {
            if let Some(v) = lit_lo {
                self.sgpr_imm.insert(d.r1(), v);
            }
            if let Some(v) = lit_hi {
                self.sgpr_imm.insert(d.r1() + 1, v);
            }
        }
        Ok(())
    }
}
