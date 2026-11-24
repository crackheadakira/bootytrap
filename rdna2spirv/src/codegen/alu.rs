//! Float min/max/med3, flushed rounding, FMA, SCC and the 32-bit lane-mask SOP2 helpers (`Gen` in
//! `tools/rdna2spirv.py`).

use super::ops::{f32_bits, int_v};
use super::{Gen, R};
use crate::ir::Operand;
use crate::lane_masks::Key;

/// Whether an operand is NaN: known false, known true, test at run time (`None` in the Python), or a bool id.
#[derive(Clone, Debug)]
pub enum Nan {
    No,
    Yes,
    Ask,
    Id(String),
}

pub const MASK_SOP2_B32: &[&str] = &[
    "s_and_b32",
    "s_or_b32",
    "s_xor_b32",
    "s_andn2_b32",
    "s_orn2_b32",
    "s_nand_b32",
    "s_nor_b32",
    "s_xnor_b32",
    "s_cselect_b32",
];

fn maskable_b32(x: &Operand) -> bool {
    x.k == "sgpr"
        || x.k == "imm"
        || (x.k == "special"
            && (x.tt().starts_with("exec") || x.tt().starts_with("vcc") || x.tt() == "null"))
}

impl Gen {
    fn f32_const_nan(s: Option<&Operand>) -> Option<bool> {
        let s = s?;
        if s.sdwa_sel.is_some() {
            return None;
        }
        match s.k.as_str() {
            "fimm" => Some(match s.v {
                Some(crate::ir::Val::Float(f)) => f.is_nan(),
                _ => false,
            }),
            "imm" => {
                let u = int_v(s) & 0xFFFF_FFFF;
                Some((u & 0x7F80_0000) == 0x7F80_0000 && u & 0x7F_FFFF != 0)
            }
            _ => None,
        }
    }

    pub fn select_nan_first(
        &mut self,
        res: String,
        first: &str,
        nan_second: Nan,
        second: Option<&str>,
        second_src: Option<&Operand>,
    ) -> R<String> {
        let id = match nan_second {
            Nan::No => return Ok(res),
            Nan::Yes => return Ok(first.to_string()),
            Nan::Ask => match Self::f32_const_nan(second_src) {
                Some(false) => return Ok(res),
                Some(true) => return Ok(first.to_string()),
                None => {
                    let n = self.tmp();
                    self.emit(format!("{n} = OpIsNan %bool {}", second.unwrap_or("")))?;
                    n
                }
            },
            Nan::Id(i) => i,
        };
        let sel = self.tmp();
        self.emit(format!("{sel} = OpSelect %float {id} {first} {res}"))?;
        Ok(sel)
    }

    pub fn nminmax_f32(
        &mut self,
        f: &str,
        x: &str,
        y: &str,
        y_src: Option<&Operand>,
        nan_y: Nan,
    ) -> R<String> {
        let r = self.tmp();
        self.emit(format!("{r} = OpExtInst %float %glsl {f} {x} {y}"))?;
        self.select_nan_first(r, x, nan_y, Some(y), y_src)
    }

    /// `med3_f(vals, srcs, sel)`.
    pub fn med3_f(&mut self, vals: &[String], srcs: &[Operand], sel: Option<&[i64]>) -> R<String> {
        let (x, y, z) = (&vals[0], &vals[1], &vals[2]);
        let [lo, hi, m1, m] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{lo} = OpExtInst %float %glsl NMin {x} {y}"))?;
        self.emit(format!("{hi} = OpExtInst %float %glsl NMax {x} {y}"))?;
        self.emit(format!("{m1} = OpExtInst %float %glsl NMax {z} {lo}"))?;
        self.emit(format!("{m} = OpExtInst %float %glsl NMin {m1} {hi}"))?;
        let mut checks = Vec::new();
        let mut preds = Vec::new();
        for (i, (v, s)) in vals.iter().zip(srcs).enumerate() {
            let bits = match s.k.as_str() {
                "imm" => Some(int_v(s) & 0xFFFF_FFFF),
                "fimm" => Some(f32_bits(s)?),
                _ => None,
            };
            if let Some(bits) = bits {
                let is_nan = match sel {
                    None => (bits & 0x7F80_0000) == 0x7F80_0000 && bits & 0x7F_FFFF != 0,
                    Some(sel) => {
                        let h = (if sel[i] != 0 { bits >> 16 } else { bits }) & 0xFFFF;
                        (h & 0x7C00) == 0x7C00 && h & 0x3FF != 0
                    }
                };
                if !is_nan {
                    preds.push(Nan::No);
                    continue;
                }
            }
            let c = self.tmp();
            self.emit(format!("{c} = OpIsNan %bool {v}"))?;
            checks.push(c.clone());
            preds.push(Nan::Id(c));
        }
        if checks.is_empty() {
            return Ok(m);
        }
        let mut nan = checks[0].clone();
        for c in &checks[1..] {
            let o = self.tmp();
            self.emit(format!("{o} = OpLogicalOr %bool {nan} {c}"))?;
            nan = o;
        }
        let mn = if sel.is_none() {
            let mn1 = self.select_nan_first(lo.clone(), x, preds[1].clone(), None, None)?;
            self.nminmax_f32("NMin", &mn1, z, None, preds[2].clone())?
        } else {
            let mn = self.tmp();
            self.emit(format!("{mn} = OpExtInst %float %glsl NMin {lo} {z}"))?;
            mn
        };
        let r = self.tmp();
        self.emit(format!("{r} = OpSelect %float {nan} {mn} {m}"))?;
        Ok(r)
    }

    pub fn fract_below_one(&mut self, r: &str) -> R<String> {
        let (one, below) = (self.tmp(), self.tmp());
        self.emit(format!("{one} = OpFOrdEqual %bool {r} %f1"))?;
        let c = self.cu(0x3F7F_FFFF);
        let f = self.tof(&c)?;
        self.emit(format!("{below} = OpSelect %float {one} {f} {r}"))?;
        Ok(below)
    }

    pub fn round_f32_flushed(&mut self, f: &str, x: &str) -> R<String> {
        let [bits, mag, exp, den, sgn, sz, xf, r0] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{bits} = OpBitcast %uint {x}"))?;
        let c = self.cu(0x7FFF_FFFF);
        self.emit(format!("{mag} = OpBitwiseAnd %uint {bits} {c}"))?;
        let c = self.cu(0x7F80_0000);
        self.emit(format!("{exp} = OpBitwiseAnd %uint {bits} {c}"))?;
        let c = self.cu(0);
        self.emit(format!("{den} = OpIEqual %bool {exp} {c}"))?;
        let c = self.cu(0x8000_0000);
        self.emit(format!("{sgn} = OpBitwiseAnd %uint {bits} {c}"))?;
        self.emit(format!("{sz} = OpSelect %uint {den} {sgn} {bits}"))?;
        self.emit(format!("{xf} = OpBitcast %float {sz}"))?;
        self.emit(format!("{r0} = OpExtInst %float %glsl {f} {xf}"))?;
        let r = if f == "Fract" {
            self.fract_below_one(&r0)?
        } else {
            r0
        };
        let [nan, inf, rb, keep, out] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{rb} = OpBitcast %uint {r}"))?;
        let c = self.cu(0x7F80_0000);
        self.emit(format!("{nan} = OpUGreaterThan %bool {mag} {c}"))?;
        self.emit(format!("{keep} = OpSelect %uint {nan} {bits} {rb}"))?;
        let mut keep = keep;
        if f == "Fract" {
            let fixed = self.tmp();
            self.emit(format!("{inf} = OpIEqual %bool {mag} {c}"))?;
            let q = self.cu(0xFFC0_0000);
            self.emit(format!("{fixed} = OpSelect %uint {inf} {q} {keep}"))?;
            keep = fixed;
        }
        self.emit(format!("{out} = OpBitcast %float {keep}"))?;
        Ok(out)
    }

    /// `emit_fma`: GLSL Fma (the production `--fma glsl`).
    pub fn emit_fma(&mut self, r: &str, x: &str, y: &str, z: &str) -> R<()> {
        self.emit(format!("{r} = OpExtInst %float %glsl Fma {x} {y} {z}"))
    }

    pub fn set_scc(&mut self, b: &str) -> R<()> {
        let r = self.tmp();
        let (one, zero) = (self.cu(1), self.cu(0));
        self.emit(format!("{r} = OpSelect %uint {b} {one} {zero}"))?;
        self.emit(format!("OpStore %scc {r}"))
    }

    pub fn scc_nonzero(&mut self, v: &str) -> R<()> {
        let b = self.tmp_bool_nz(v)?;
        self.set_scc(&b)
    }

    pub fn wave32_ballot_word(&mut self, ballot: &str) -> R<String> {
        let (lo, hi) = (self.tmp(), self.tmp());
        let [half, upper, word] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{lo} = OpCompositeExtract %uint {ballot} 0"))?;
        self.emit(format!("{hi} = OpCompositeExtract %uint {ballot} 1"))?;
        let lane = self.subgroup_lane()?;
        let c = self.cu(32);
        self.emit(format!("{half} = OpBitwiseAnd %uint {lane} {c}"))?;
        let z = self.cu(0);
        self.emit(format!("{upper} = OpINotEqual %bool {half} {z}"))?;
        self.emit(format!("{word} = OpSelect %uint {upper} {hi} {lo}"))?;
        Ok(word)
    }

    pub fn g_vote(&mut self, r: &str, kind: &str, mut b: String) -> R<()> {
        if self.wave32_fragment() {
            if kind == "All" {
                let inv = self.tmp();
                self.emit(format!("{inv} = OpLogicalNot %bool {b}"))?;
                b = inv;
            }
            let (ballot, any) = (self.tmp(), self.tmp());
            let c3 = self.cu(3);
            self.emit(format!(
                "{ballot} = OpGroupNonUniformBallot %v4uint_bal {c3} {b}"
            ))?;
            let word = self.wave32_ballot_word(&ballot)?;
            let z = self.cu(0);
            self.emit(format!("{any} = OpINotEqual %bool {word} {z}"))?;
            if kind == "Any" {
                self.emit(format!("{r} = OpCopyObject %bool {any}"))?;
            } else {
                self.emit(format!("{r} = OpLogicalNot %bool {any}"))?;
            }
            self.uses_subgroup = true;
            self.uses_ballot = true;
            return Ok(());
        }
        let c3 = self.cu(3);
        self.emit(format!("{r} = OpGroupNonUniform{kind} %bool {c3} {b}"))
    }

    pub fn scc_from_mask(&mut self, v: &str) -> R<()> {
        let (any, z) = (self.tmp(), self.tmp());
        let b = self.tmp_bool_nz(v)?;
        self.g_vote(&any, "Any", b)?;
        self.uses_vote = true;
        let (one, zero) = (self.cu(1), self.cu(0));
        self.emit(format!("{z} = OpSelect %uint {any} {one} {zero}"))?;
        self.emit(format!("OpStore %scc {z}"))
    }

    pub fn scc_any_half(&mut self, v: &str, half: Option<&str>) -> R<()> {
        let mut mine = self.tmp_bool_nz(v)?;
        if let Some(h) = half {
            let [lane, inh, both] = std::array::from_fn(|_| self.tmp());
            let wl = self.wave_lane()?;
            self.emit(format!("{lane} = OpCopyObject %uint {wl}"))?;
            let c = self.cu(32);
            let cmp = if h == "hi" {
                "OpUGreaterThanEqual"
            } else {
                "OpULessThan"
            };
            self.emit(format!("{inh} = {cmp} %bool {lane} {c}"))?;
            self.emit(format!("{both} = OpLogicalAnd %bool {inh} {mine}"))?;
            mine = both;
        }
        let any = self.tmp();
        self.g_vote(&any, "Any", mine)?;
        self.uses_vote = true;
        let z = self.tmp();
        let (one, zero) = (self.cu(1), self.cu(0));
        self.emit(format!("{z} = OpSelect %uint {any} {one} {zero}"))?;
        self.emit(format!("OpStore %scc {z}"))
    }

    /// `wave_mask(a)`: the wave's lane mask as (lanes 0-31, lanes 32-63) words.
    pub fn wave_mask(&mut self, a: &Operand) -> R<(String, String)> {
        self.uses_subgroup = true;
        let special = a.k == "special" && a.tt().starts_with("exec");
        let v = if special {
            self.exec_value()?
        } else {
            self.mask_src(a, true)?
        };
        let mine = self.tmp_bool_nz(&v)?;
        if self.wave32_fragment() {
            let ballot = self.tmp();
            let c3 = self.cu(3);
            self.emit(format!(
                "{ballot} = OpGroupNonUniformBallot %v4uint_bal {c3} {mine}"
            ))?;
            let word = self.wave32_ballot_word(&ballot)?;
            self.uses_ballot = true;
            return Ok((word, self.cu(0)));
        }
        self.uses_wave_bits = true;
        let lane = self.wave_lane()?;
        let [low, sh, bit, b, lo_in, hi_in, lo, hi] = std::array::from_fn(|_| self.tmp());
        let (c32, c31, c1, z, c3) = (self.cu(32), self.cu(31), self.cu(1), self.cu(0), self.cu(3));
        self.emit(format!("{low} = OpULessThan %bool {lane} {c32}"))?;
        self.emit(format!("{sh} = OpBitwiseAnd %uint {lane} {c31}"))?;
        self.emit(format!("{bit} = OpShiftLeftLogical %uint {c1} {sh}"))?;
        self.emit(format!("{b} = OpSelect %uint {mine} {bit} {z}"))?;
        self.emit(format!("{lo_in} = OpSelect %uint {low} {b} {z}"))?;
        self.emit(format!("{hi_in} = OpSelect %uint {low} {z} {b}"))?;
        self.emit(format!(
            "{lo} = OpGroupNonUniformBitwiseOr %uint {c3} Reduce {lo_in}"
        ))?;
        self.emit(format!(
            "{hi} = OpGroupNonUniformBitwiseOr %uint {c3} Reduce {hi_in}"
        ))?;
        Ok((lo, hi))
    }

    /// `_mask_b32_dst_half`.
    pub fn mask_b32_dst_half(&self, d: &Operand, srcs: &[Operand]) -> (bool, Option<&'static str>) {
        if d.k != "special" {
            return (false, None);
        }
        let t = d.tt();
        if !self.wave64 {
            return (["exec_lo", "vcc_lo", "exec", "vcc"].contains(&t), None);
        }
        if t == "exec_lo" || t == "exec_hi" {
            return (true, Some(if t == "exec_hi" { "hi" } else { "lo" }));
        }
        if (t == "vcc_lo" || t == "vcc_hi")
            && (self.has_mask(Key::Vcc) || srcs.iter().any(|s| self.holds_lane_mask(s)))
        {
            return (true, Some(if t == "vcc_hi" { "hi" } else { "lo" }));
        }
        (false, None)
    }

    fn mask_b32_src(&mut self, s: &Operand, dst_half: Option<&str>) -> R<String> {
        if self.wave64 && dst_half.is_some() && self.holds_lane_mask(s) {
            if let Some(sh) = self.mask_half(s) {
                if Some(sh) != dst_half {
                    let (lo, hi) = self.wave_mask(s)?;
                    let word = if sh == "hi" { hi } else { lo };
                    let lane = self.wave_lane()?;
                    let [s5, shr, bit, r] = std::array::from_fn(|_| self.tmp());
                    let c = self.cu(31);
                    self.emit(format!("{s5} = OpBitwiseAnd %uint {lane} {c}"))?;
                    self.emit(format!("{shr} = OpShiftRightLogical %uint {word} {s5}"))?;
                    let c = self.cu(1);
                    self.emit(format!("{bit} = OpBitwiseAnd %uint {shr} {c}"))?;
                    let nz = self.tmp_bool_nz(&bit)?;
                    let (ones, z) = (self.cu(0xFFFF_FFFF), self.cu(0));
                    self.emit(format!("{r} = OpSelect %uint {nz} {ones} {z}"))?;
                    return Ok(r);
                }
            }
        }
        self.mask_src(s, false)
    }

    pub fn store_b32_mask_dst(
        &mut self,
        d: &Operand,
        val: &str,
        to_mask: bool,
        half: Option<&str>,
    ) -> R<()> {
        if to_mask && self.wave64 && d.k == "special" && (d.tt() == "vcc_lo" || d.tt() == "vcc_hi")
        {
            self.put_mask(d, val, half)?;
            if d.tt() == "vcc_hi" {
                self.emit(format!("OpStore %vcc_hi {val}"))?;
            }
            return Ok(());
        }
        self.dst(d, val.to_string())
    }

    pub fn sop2_b32_srcs(&mut self, op: &str, a: &[Operand]) -> R<(String, String)> {
        if MASK_SOP2_B32.contains(&op) && a.len() >= 3 {
            let (to_mask, half) = self.mask_b32_dst_half(&a[0], &a[1..3]);
            if to_mask && a[1..3].iter().all(maskable_b32) {
                let x = self.mask_b32_src(&a[1], half)?;
                let y = self.mask_b32_src(&a[2], half)?;
                return Ok((x, y));
            }
        }
        let x = self.src_u(&a[1])?;
        let y = self.src_u(&a[2])?;
        Ok((x, y))
    }

    pub fn scc_logic(&mut self, a: &[Operand], r: &str) -> R<()> {
        let srcs = &a[1..];
        let (to_mask, half) = self.mask_b32_dst_half(&a[0], srcs);
        let mask_srcs: Vec<&Operand> = srcs.iter().filter(|s| self.holds_lane_mask(s)).collect();
        if to_mask {
            return self.scc_any_half(r, half);
        }
        if mask_srcs.is_empty() {
            return self.scc_nonzero(r);
        }
        if !self.wave64 {
            return self.scc_from_mask(r);
        }
        let mut halves: Vec<&str> = mask_srcs.iter().filter_map(|s| self.mask_half(s)).collect();
        halves.sort();
        halves.dedup();
        match halves.len() {
            1 => self.scc_any_half(r, Some(halves[0])),
            0 => self.scc_from_mask(r),
            _ => self.scc_nonzero(r),
        }
    }
}
