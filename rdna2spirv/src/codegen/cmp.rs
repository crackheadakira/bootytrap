//! `compare`, `compare_x`, `write_compare_result`, `wave_equal` (`Gen` in `tools/rdna2spirv.py`).

use super::ops::int_v;
use super::{Gen, R, unsupported};
use crate::ir::{Operand, Val};

impl Gen {
    pub fn as_int(&mut self, u: &str) -> R<String> {
        let i = self.tmp();
        self.emit(format!("{i} = OpBitcast %int {u}"))?;
        Ok(i)
    }

    pub fn wave_equal(&mut self, mut mine: String, equal: bool, half: Option<&str>) -> R<String> {
        self.uses_vote = true;
        if let Some(h) = half {
            let lane = self.wave_lane()?;
            let in_h = self.tmp();
            let op = if h == "lo" {
                "OpULessThan"
            } else {
                "OpUGreaterThanEqual"
            };
            let c = self.cu(32);
            self.emit(format!("{in_h} = {op} %bool {lane} {c}"))?;
            let eff = self.tmp();
            if equal {
                self.emit(format!("{eff} = OpSelect %bool {in_h} {mine} %true"))?;
            } else {
                self.emit(format!("{eff} = OpLogicalAnd %bool {in_h} {mine}"))?;
            }
            mine = eff;
        }
        let r = self.tmp();
        self.g_vote(&r, if equal { "All" } else { "Any" }, mine)?;
        Ok(r)
    }

    pub fn write_compare_result(
        &mut self,
        b: &str,
        dst: Option<&Operand>,
        scalar: bool,
        exec_only: bool,
    ) -> R<()> {
        let r = self.tmp();
        let mut bm = b.to_string();
        if !scalar && !exec_only {
            bm = self.tmp();
            let act = self.active_b()?;
            self.emit(format!("{bm} = OpLogicalAnd %bool {b} {act}"))?;
        }
        let (one, z) = (self.cu(if scalar { 1 } else { 0xFFFF_FFFF }), self.cu(0));
        self.emit(format!("{r} = OpSelect %uint {bm} {one} {z}"))?;
        if scalar {
            return self.emit(format!("OpStore %scc {r}"));
        }
        let Some(d) = dst else {
            let a2 = self.tmp();
            self.emit(format!("{a2} = OpLoad %bool %active"))?;
            let a3 = self.tmp();
            self.emit(format!("{a3} = OpLogicalAnd %bool {a2} {b}"))?;
            self.emit(format!("OpStore %active {a3}"))?;
            self.uses_active = true;
            return Ok(());
        };
        if d.k == "special" && (d.tt() == "vcc" || d.tt() == "vcc_lo") {
            self.emit(format!("OpStore %vcc {r}"))
        } else if d.k == "sgpr" {
            self.mask_dst(d, &r)
        } else {
            unsupported("v_cmp destination")
        }
    }

    /// `compare(op, a, scalar, exec_only, mods)`: `srcs` are the two sources, `dst` the vector destination.
    pub fn compare(
        &mut self,
        op: &str,
        srcs: &[Operand],
        dst: Option<&Operand>,
        scalar: bool,
        exec_only: bool,
        mods: &[String],
    ) -> R<()> {
        let parts: Vec<&str> = op.split('_').collect();
        let (cond, ty) = (parts[2], parts[3]);
        if !scalar
            && ["f64", "i64", "u64"].contains(&ty)
            && (cond == "f" || cond == if ty == "f64" { "tru" } else { "t" })
        {
            return self.write_compare_result(
                if cond == "f" { "%false" } else { "%true" },
                dst,
                scalar,
                exec_only,
            );
        }
        let (x, y): (String, String);
        let ops: &[(&str, &str)];
        let (mut use_wave_equal, mut wave_equal_half) = (false, None);
        const FOPS: &[(&str, &str)] = &[
            ("lt", "OpFOrdLessThan"),
            ("le", "OpFOrdLessThanEqual"),
            ("gt", "OpFOrdGreaterThan"),
            ("ge", "OpFOrdGreaterThanEqual"),
            ("eq", "OpFOrdEqual"),
            ("neq", "OpFUnordNotEqual"),
            ("lg", "OpFOrdNotEqual"),
            ("nlg", "OpFUnordEqual"),
            ("nlt", "OpFUnordGreaterThanEqual"),
            ("ngt", "OpFUnordLessThanEqual"),
            ("nle", "OpFUnordGreaterThan"),
            ("nge", "OpFUnordLessThan"),
        ];
        const SOPS: &[(&str, &str)] = &[
            ("lt", "OpSLessThan"),
            ("le", "OpSLessThanEqual"),
            ("gt", "OpSGreaterThan"),
            ("ge", "OpSGreaterThanEqual"),
            ("eq", "OpIEqual"),
            ("ne", "OpINotEqual"),
            ("lg", "OpINotEqual"),
        ];
        const UOPS: &[(&str, &str)] = &[
            ("lt", "OpULessThan"),
            ("le", "OpULessThanEqual"),
            ("gt", "OpUGreaterThan"),
            ("ge", "OpUGreaterThanEqual"),
            ("eq", "OpIEqual"),
            ("ne", "OpINotEqual"),
            ("lg", "OpINotEqual"),
        ];
        if ty == "f32" {
            x = self.src_f(&srcs[0])?;
            y = self.src_f(&srcs[1])?;
            ops = FOPS;
        } else if ty == "f16" {
            return unsupported(format!("not ported: {op} (f16 compare)"));
        } else if ty == "u16" || ty == "i16" {
            let (sel, _) = Gen::opsel_bits(mods, 2);
            let (xu, yu) = (self.src_u(&srcs[0])?, self.src_u(&srcs[1])?);
            let (xs, ys) = (self.tmp(), self.tmp());
            let f = if ty == "i16" {
                "OpBitFieldSExtract"
            } else {
                "OpBitFieldUExtract"
            };
            let c16 = self.cu(16);
            let o0 = self.cu(if sel[0] != 0 { 16 } else { 0 });
            self.emit(format!("{xs} = {f} %uint {xu} {o0} {c16}"))?;
            let o1 = self.cu(if sel[1] != 0 { 16 } else { 0 });
            self.emit(format!("{ys} = {f} %uint {yu} {o1} {c16}"))?;
            if ty == "i16" {
                x = self.as_int(&xs)?;
                y = self.as_int(&ys)?;
                ops = SOPS;
            } else {
                x = xs;
                y = ys;
                ops = UOPS;
            }
        } else if ty == "u32" || ty == "i32" {
            let (m0, m1) = (
                self.holds_lane_mask(&srcs[0]),
                self.holds_lane_mask(&srcs[1]),
            );
            let (xu, yu);
            if scalar && (m0 || m1) {
                let h0 = if m0 { self.mask_half(&srcs[0]) } else { None };
                let h1 = if m1 { self.mask_half(&srcs[1]) } else { None };
                let zero_imm = |s: &Operand| s.k == "imm" && int_v(s) & 0xFFFF_FFFF == 0;
                let mut can_vote = false;
                if ["eq", "ne", "lg"].contains(&cond) {
                    if m0 && m1 {
                        if !self.wave64 {
                            can_vote = h0 != Some("hi") && h1 != Some("hi");
                        } else if h0.is_some() && h0 == h1 {
                            can_vote = true;
                            wave_equal_half = h0;
                        }
                    } else {
                        let other = if m0 { &srcs[1] } else { &srcs[0] };
                        let mh = if m0 { h0 } else { h1 };
                        if zero_imm(other) {
                            if !self.wave64 {
                                can_vote = mh != Some("hi");
                            } else if mh.is_some() {
                                can_vote = true;
                                wave_equal_half = mh;
                            }
                        }
                    }
                }
                if can_vote {
                    use_wave_equal = true;
                    xu = self.src_u(&srcs[0])?;
                    yu = self.src_u(&srcs[1])?;
                } else {
                    xu = self.mask_word(&srcs[0], m0)?;
                    yu = self.mask_word(&srcs[1], m1)?;
                }
            } else {
                xu = self.src_u(&srcs[0])?;
                yu = self.src_u(&srcs[1])?;
            }
            if ty == "i32" {
                x = self.as_int(&xu)?;
                y = self.as_int(&yu)?;
                ops = SOPS;
            } else {
                x = xu;
                y = yu;
                ops = UOPS;
            }
        } else if ty == "f64" && !scalar {
            return unsupported(format!("not ported: {op} (f64 compare)"));
        } else {
            return unsupported(op.to_string());
        }
        let is_float = ty == "f32" || ty == "f16";
        let mut b = self.tmp();
        let constant: &[&str] = if is_float {
            &["f", "tru", "o", "u"]
        } else {
            &["f", "t"]
        };
        if constant.contains(&cond) {
            if cond == "o" || cond == "u" {
                let [nx, ny, either] = std::array::from_fn(|_| self.tmp());
                self.emit(format!("{nx} = OpIsNan %bool {x}"))?;
                self.emit(format!("{ny} = OpIsNan %bool {y}"))?;
                self.emit(format!("{either} = OpLogicalOr %bool {nx} {ny}"))?;
                if cond == "u" {
                    b = either;
                } else {
                    self.emit(format!("{b} = OpLogicalNot %bool {either}"))?;
                }
            } else {
                let v = if cond == "f" { "%false" } else { "%true" };
                self.emit(format!("{b} = OpCopyObject %bool {v}"))?;
            }
        } else if let Some((_, o)) = ops.iter().find(|(c, _)| *c == cond) {
            if is_float && cond == "lg" {
                let (lt, gt) = (self.tmp(), self.tmp());
                self.emit(format!("{lt} = OpFOrdLessThan %bool {x} {y}"))?;
                self.emit(format!("{gt} = OpFOrdGreaterThan %bool {x} {y}"))?;
                self.emit(format!("{b} = OpLogicalOr %bool {lt} {gt}"))?;
            } else {
                self.emit(format!("{b} = {o} %bool {x} {y}"))?;
            }
        } else {
            return unsupported(op.to_string());
        }
        if scalar && (ty == "u32" || ty == "i32") && use_wave_equal {
            b = self.wave_equal(b, cond == "eq", wave_equal_half)?;
        }
        self.write_compare_result(&b, dst, scalar, exec_only)
    }

    fn mask_word(&mut self, s: &Operand, is_mask: bool) -> R<String> {
        if !is_mask {
            return self.src_u(s);
        }
        let (lo, hi) = self.wave_mask(s)?;
        Ok(if self.mask_half(s) == Some("hi") {
            hi
        } else {
            lo
        })
    }

    /// `compare_x`: v_cmpx (EXEC &= cond).
    pub fn compare_x(&mut self, op: &str, a: &[Operand], mods: &[String]) -> R<()> {
        let srcs = &a[a.len() - 2..];
        self.compare(
            &format!("v_cmp_{}", &op["v_cmpx_".len()..]),
            srcs,
            None,
            false,
            true,
            mods,
        )
    }

    /// `s_cmpk_<cond>_<ty> sX, imm16`.
    pub fn compare_k(&mut self, op: &str, a: &[Operand]) -> R<()> {
        let ty = op.rsplit('_').next().unwrap_or("");
        let mut v = int_v(&a[1]) & 0xFFFF;
        if ty == "i32" && v & 0x8000 != 0 {
            v -= 0x10000;
        }
        let imm = Operand {
            k: "imm".into(),
            v: Some(Val::Int(v)),
            ..Default::default()
        };
        let srcs = [a[0].clone(), imm];
        self.compare(
            &format!("s_cmp_{}", &op["s_cmpk_".len()..]),
            &srcs,
            None,
            true,
            false,
            &[],
        )
    }
}
