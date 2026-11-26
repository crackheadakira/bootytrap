use super::compute::Lower;
use super::format_tables::*;
use crate::spirv::builder::Id;
use crate::spirv::enums::{FunctionControl, Glsl, LoopControl, Op, SelectionControl, StorageClass};

impl Lower<'_> {
    // A constant table in a Private variable
    pub(super) fn private_table(&mut self, data: &[u32]) -> Id {
        let len = self.u(data.len() as u32);
        let arr = self.m.array_unique(self.t.uint, len);
        let parts: Vec<Id> = data.iter().map(|&w| self.u(w)).collect();
        let init = self.m.constant_composite(arr, &parts);
        let ptr = self.m.pointer(StorageClass::Private, arr);
        let var = self
            .m
            .global_variable_init(ptr, StorageClass::Private, init);
        self.interface.push(var);
        var
    }

    pub(super) fn table_word(&mut self, table: Id, index: Id) -> Id {
        let ptr = self.m.pointer(StorageClass::Private, self.t.uint);
        let p = self.op(Op::AccessChain, ptr, &[table, index]);
        self.op(Op::Load, self.t.uint, &[p])
    }

    /// Byte size of a 7-bit buffer FORMAT code, 0 for one the decoder doesn't know
    pub fn fmt_size_of(&mut self, fmt: Id) -> Id {
        let table = match self.fmt_size {
            Some(t) => t,
            None => {
                let t = self.private_table(&FORMAT_SIZE);
                self.fmt_size = Some(t);
                t
            }
        };
        self.table_word(table, fmt)
    }

    fn fmt_desc(&mut self) -> Id {
        if let Some(t) = self.fmt_desc {
            return t;
        }
        let t = self.private_table(&FORMAT_DESC);
        self.fmt_desc = Some(t);
        t
    }

    /// The first `n` results of a typed buffer load from its 5 loaded dwords (tools/rdna2spirv.py
    /// format_load_call): DST_SEL 0 gives 0, 1 gives 1.0 or integer 1, 4..7 that component decoded when in bounds
    pub fn fmt_load(
        &mut self,
        fmt: Id,
        d3: Id,
        bsh: Id,
        in_bounds: Id,
        n: u32,
        words: &[Id; 5],
    ) -> Id {
        let f = match self.fmt_load_fn {
            Some(f) => f,
            None => {
                let f = self.m.id();
                self.fmt_load_fn = Some(f);
                f
            }
        };
        let inb = {
            let (one, zero) = (self.u(1), self.u(0));
            self.select_u(in_bounds, one, zero)
        };
        let kn = self.u(n);
        let mut args = vec![f, fmt, d3, bsh, inb, kn];
        args.extend_from_slice(words);
        self.op(Op::FunctionCall, self.t.v4uint, &args)
    }

    /// The decoder as one function every typed load calls: one component per turn of a loop that isn't unrolled,
    /// so a load carries one component's decode
    pub fn fmt_load_function(&mut self, f: Id) {
        let desc = self.fmt_desc();
        let uint = self.t.uint;
        let v4 = self.t.v4uint;
        let fty = self.m.function_type_params(v4, &[uint; 10]);
        self.m
            .emit(Op::Function, &[v4, f, FunctionControl::None.word(), fty]);
        let p: Vec<Id> = (0..10)
            .map(|_| {
                let id = self.m.id();
                self.m.emit(Op::FunctionParameter, &[uint, id]);
                id
            })
            .collect();
        let (fmt, d3, bsh, inb_p, n) = (p[0], p[1], p[2], p[3], p[4]);
        let w = &p[5..10];
        let entry = self.m.id();
        self.m.emit(Op::Label, &[entry]);
        let k4 = self.u(4);
        let arr4 = self.m.array(uint, k4);
        let arr_ptr = self.m.pointer(StorageClass::Function, arr4);
        let uptr = self.m.pointer(StorageClass::Function, uint);
        let (out, iv) = (self.m.id(), self.m.id());
        self.m
            .emit(Op::Variable, &[arr_ptr, out, StorageClass::Function.word()]);
        self.m
            .emit(Op::Variable, &[uptr, iv, StorageClass::Function.word()]);
        self.new_block();
        let zero = self.u(0);
        for c in 0..4 {
            let kc = self.u(c);
            let pc = self.op(Op::AccessChain, uptr, &[out, kc]);
            self.m.emit(Op::Store, &[pc, zero]);
        }
        self.m.emit(Op::Store, &[iv, zero]);
        // The window from the element's first byte: (32 - bsh) & 31 keeps the shift below 32 when bsh is 0
        let k32 = self.u(32);
        let k31 = self.u(31);
        let nz = self.ne0(bsh);
        let packed: Vec<Id> = (0..4)
            .map(|i| {
                let lo = self.uop(Op::ShiftRightLogical, &[w[i], bsh]);
                let back = self.uop(Op::ISub, &[k32, bsh]);
                let back = self.uop(Op::BitwiseAnd, &[back, k31]);
                let hi = self.uop(Op::ShiftLeftLogical, &[w[i + 1], back]);
                let merged = self.uop(Op::BitwiseOr, &[lo, hi]);
                self.select_u(nz, merged, w[i])
            })
            .collect();
        let k5 = self.u(5);
        let grp = self.uop(Op::ShiftRightLogical, &[fmt, k5]);
        let bit = self.uop(Op::BitwiseAnd, &[fmt, k31]);
        let mut fmask = self.u(0);
        for (g, &mask) in FLOAT_FORMATS.iter().enumerate() {
            let kg = self.u(g as u32);
            let eq = self.bop(Op::IEqual, &[grp, kg]);
            let km = self.u(mask);
            fmask = self.select_u(eq, km, fmask);
        }
        let fsh = self.uop(Op::ShiftRightLogical, &[fmask, bit]);
        let one = self.u(1);
        let fbit = self.uop(Op::BitwiseAnd, &[fsh, one]);
        let is_int = self.bop(Op::IEqual, &[fbit, zero]);
        let kf1 = self.u(0x3F80_0000);
        let dst1 = self.select_u(is_int, one, kf1);
        let k2 = self.u(2);
        let base = self.uop(Op::ShiftLeftLogical, &[fmt, k2]);
        let inb = self.ne0(inb_p);
        let (head, body, cont, merge) = (self.m.id(), self.m.id(), self.m.id(), self.m.id());
        self.m.emit(Op::Branch, &[head]);
        self.m.emit(Op::Label, &[head]);
        let i = self.op(Op::Load, uint, &[iv]);
        let more = self.bop(Op::ULessThan, &[i, n]);
        self.m.emit(
            Op::LoopMerge,
            &[merge, cont, LoopControl::DontUnroll.word()],
        );
        self.m.emit(Op::BranchConditional, &[more, body, merge]);
        self.m.emit(Op::Label, &[body]);
        let k3 = self.u(3);
        let sh3 = self.uop(Op::IMul, &[i, k3]);
        let sel = self.uop(Op::BitFieldUExtract, &[d3, sh3, k3]);
        let hi = self.bop(Op::UGreaterThanEqual, &[sel, k4]);
        let ci0 = self.uop(Op::ISub, &[sel, k4]);
        let ci = self.select_u(hi, ci0, zero);
        let idx = self.uop(Op::IAdd, &[base, ci]);
        let mut label = body;
        let dec = self.fd_component(desc, idx, &packed, &mut label);
        let bounded = self.select_u(inb, dec, zero);
        let is_one = self.bop(Op::IEqual, &[sel, one]);
        let r0 = self.select_u(hi, bounded, zero);
        let r = self.select_u(is_one, dst1, r0);
        let pi = self.op(Op::AccessChain, uptr, &[out, i]);
        self.m.emit(Op::Store, &[pi, r]);
        self.m.emit(Op::Branch, &[cont]);
        self.m.emit(Op::Label, &[cont]);
        let i1 = self.uop(Op::IAdd, &[i, one]);
        self.m.emit(Op::Store, &[iv, i1]);
        self.m.emit(Op::Branch, &[head]);
        self.m.emit(Op::Label, &[merge]);
        let got: Vec<Id> = (0..4)
            .map(|c| {
                let kc = self.u(c);
                let pc = self.op(Op::AccessChain, uptr, &[out, kc]);
                self.op(Op::Load, uint, &[pc])
            })
            .collect();
        let res = self.op(Op::CompositeConstruct, v4, &got);
        self.m.emit(Op::ReturnValue, &[res]);
        self.m.emit(Op::FunctionEnd, &[]);
    }

    // if (cond) { body } as a selection that isn't flattened: the body's result where it ran, 0 where it didn't
    fn fd_branch(
        &mut self,
        cond: Id,
        label: &mut Id,
        body: &mut dyn FnMut(&mut Self, &mut Id) -> Id,
    ) -> Id {
        let (yes, end) = (self.m.id(), self.m.id());
        let pre = *label;
        self.m.emit(
            Op::SelectionMerge,
            &[end, SelectionControl::DontFlatten.word()],
        );
        self.m.emit(Op::BranchConditional, &[cond, yes, end]);
        self.m.emit(Op::Label, &[yes]);
        *label = yes;
        let got = body(self, label);
        self.m.emit(Op::Branch, &[end]);
        self.m.emit(Op::Label, &[end]);
        let zero = self.u(0);
        let r = self.op(Op::Phi, self.t.uint, &[got, *label, zero, pre]);
        *label = end;
        r
    }

    // One component: entry `i` of the descriptor table (FORMAT * 4 + component) decoded from the packed words
    fn fd_component(&mut self, desc: Id, i: Id, words: &[Id], label: &mut Id) -> Id {
        let d = self.table_word(desc, i);
        let (k127, k7, k63, k13, k5, k31) = (
            self.u(127),
            self.u(7),
            self.u(63),
            self.u(13),
            self.u(5),
            self.u(31),
        );
        let off = self.uop(Op::BitwiseAnd, &[d, k127]);
        let w0 = self.uop(Op::ShiftRightLogical, &[d, k7]);
        let w = self.uop(Op::BitwiseAnd, &[w0, k63]);
        let kind = self.uop(Op::ShiftRightLogical, &[d, k13]);
        let wi = self.uop(Op::ShiftRightLogical, &[off, k5]);
        let sh = self.uop(Op::BitwiseAnd, &[off, k31]);
        let mut word = words[3];
        for k in (0..3).rev() {
            let kk = self.u(k as u32);
            let eq = self.bop(Op::IEqual, &[wi, kk]);
            word = self.select_u(eq, words[k], word);
        }
        // The field zero- and sign-extended; an entry of no kind has width 0 and its shifts stay below 32
        let t = self.uop(Op::ShiftRightLogical, &[word, sh]);
        let one = self.u(1);
        let wc = self.ext(self.t.uint, Glsl::UMax, &[w, one]);
        let k32 = self.u(32);
        let msh = self.uop(Op::ISub, &[k32, wc]);
        let ones = self.u(u32::MAX);
        let mask = self.uop(Op::ShiftRightLogical, &[ones, msh]);
        let x = self.uop(Op::BitwiseAnd, &[t, mask]);
        let lsh = self.uop(Op::ShiftLeftLogical, &[x, msh]);
        let si = self.uop(Op::ShiftRightArithmetic, &[lsh, msh]);
        let is = |l: &mut Self, k: u32| {
            let kk = l.u(k);
            l.bop(Op::IEqual, &[kind, kk])
        };
        let (raw, sint, unorm, snorm) = (
            is(self, FD_RAW),
            is(self, FD_SINT),
            is(self, FD_UNORM),
            is(self, FD_SNORM),
        );
        let (usc, ssc, f16, ufl) = (
            is(self, FD_USCALED),
            is(self, FD_SSCALED),
            is(self, FD_F16),
            is(self, FD_UFLOAT),
        );
        let uf = self.fop(Op::ConvertUToF, &[x]);
        let sf = self.fop(Op::ConvertSToF, &[si]);
        let (ufu, sfu) = (self.tou(uf), self.tou(sf));
        // UNORM x / (2^w - 1); SNORM |s| / (2^(w-1) - 1) with the sign, the most negative code -1.0
        let is_norm = self.bop(Op::LogicalOr, &[unorm, snorm]);
        let nres = self.fd_branch(is_norm, label, &mut |l, _| {
            let zero = l.u(0);
            let neg = l.bop(Op::SLessThan, &[si, zero]);
            let au = l.ext(l.t.uint, Glsl::SAbs, &[si]);
            let one = l.u(1);
            let wm1 = l.uop(Op::ISub, &[w, one]);
            let mag = l.select_u(snorm, au, x);
            let nb = l.select_u(snorm, wm1, w);
            let q = l.norm_bits(mag, nb);
            let ks = l.u(0x8000_0000);
            let sg = l.uop(Op::BitwiseOr, &[q, ks]);
            let sel = l.select_u(neg, sg, q);
            let lim = l.uop(Op::ShiftLeftLogical, &[one, wm1]);
            let lo = l.bop(Op::ULessThan, &[au, lim]);
            let km1 = l.u(0xBF80_0000);
            let sres = l.select_u(lo, sel, km1);
            l.select_u(snorm, sres, q)
        });
        // F16: a sign, 5 exponent and 10 mantissa bits; UFLOAT: no sign, 5 exponent bits over w - 5
        let is_flt = self.bop(Op::LogicalOr, &[f16, ufl]);
        let fres = self.fd_branch(is_flt, label, &mut |l, _| {
            let k7fff = l.u(0x7FFF);
            let mag = l.uop(Op::BitwiseAnd, &[x, k7fff]);
            let k5 = l.u(5);
            let wm5 = l.uop(Op::ISub, &[w, k5]);
            let k10 = l.u(10);
            let mb = l.select_u(ufl, wm5, k10);
            let fbits = l.select_u(ufl, x, mag);
            let v = l.ufloat_bits(fbits, mb);
            let k8000 = l.u(0x8000);
            let sgn = l.uop(Op::BitwiseAnd, &[x, k8000]);
            let k16 = l.u(16);
            let sgs = l.uop(Op::ShiftLeftLogical, &[sgn, k16]);
            let zero = l.u(0);
            let sign = l.select_u(f16, sgs, zero);
            l.uop(Op::BitwiseOr, &[v, sign])
        });
        let mut r = self.u(0);
        for (c, v) in [(raw, x), (sint, si), (usc, ufu), (ssc, sfu)] {
            r = self.select_u(c, v, r);
        }
        let r = self.select_u(is_norm, nres, r);
        self.select_u(is_flt, fres, r)
    }

    /// m / (2^n - 1) as f32 bits, rounded once (tools/rdna2spirv.py norm_bits_dyn): the repeat factor from the table
    fn norm_bits(&mut self, m: Id, n: Id) -> Id {
        let desc = self.fmt_desc();
        let wide = self.t.ulong;
        let k16 = self.u(16);
        let ni = self.ext(self.t.uint, Glsl::UMin, &[n, k16]);
        let k2 = self.u(2);
        let i0 = self.uop(Op::IMul, &[ni, k2]);
        let krep = self.u(FD_REP);
        let i1 = self.uop(Op::IAdd, &[i0, krep]);
        let lo = self.table_word(desc, i1);
        let one = self.u(1);
        let i2 = self.uop(Op::IAdd, &[i1, one]);
        let hi = self.table_word(desc, i2);
        let lo64 = self.op(Op::UConvert, wide, &[lo]);
        let hi64 = self.op(Op::UConvert, wide, &[hi]);
        let k32l = self.ul(32);
        let hs = self.op(Op::ShiftLeftLogical, wide, &[hi64, k32l]);
        let rep = self.op(Op::BitwiseOr, wide, &[hs, lo64]);
        let m64 = self.op(Op::UConvert, wide, &[m]);
        let t = self.op(Op::IMul, wide, &[m64, rep]);
        let h64 = self.op(Op::ShiftRightLogical, wide, &[t, k32l]);
        let hih = self.uop(Op::UConvert, &[h64]);
        let p = self.ext(self.t.uint, Glsl::FindUMsb, &[hih]);
        let k9 = self.u(9);
        let s = self.uop(Op::IAdd, &[p, k9]);
        let s64 = self.op(Op::UConvert, wide, &[s]);
        let q64 = self.op(Op::ShiftRightLogical, wide, &[t, s64]);
        let q = self.uop(Op::UConvert, &[q64]);
        let s1 = self.uop(Op::ISub, &[s, one]);
        let s164 = self.op(Op::UConvert, wide, &[s1]);
        let r64 = self.op(Op::ShiftRightLogical, wide, &[t, s164]);
        let rb = self.uop(Op::UConvert, &[r64]);
        let k95 = self.u(95);
        let e = self.uop(Op::IAdd, &[p, k95]);
        let k23 = self.u(23);
        let eb = self.uop(Op::ShiftLeftLogical, &[e, k23]);
        let khid = self.u(0x80_0000);
        let b0 = self.uop(Op::ISub, &[q, khid]);
        let b1 = self.uop(Op::IAdd, &[eb, b0]);
        let b2 = self.uop(Op::BitwiseAnd, &[rb, one]);
        let b3 = self.uop(Op::IAdd, &[b1, b2]);
        let zero = self.u(0);
        let z = self.bop(Op::IEqual, &[m, zero]);
        let k32 = self.u(32);
        let shn = self.uop(Op::ISub, &[k32, ni]);
        let ones = self.u(u32::MAX);
        let top = self.uop(Op::ShiftRightLogical, &[ones, shn]);
        let is_top = self.bop(Op::IEqual, &[m, top]);
        let kf1 = self.u(0x3F80_0000);
        let b4 = self.select_u(is_top, kf1, b3);
        self.select_u(z, zero, b4)
    }

    /// An unsigned small float with `mb` mantissa bits under 5 exponent bits, as f32 bits
    fn ufloat_bits(&mut self, f: Id, mb: Id) -> Id {
        let k31 = self.u(31);
        let e0 = self.uop(Op::ShiftRightLogical, &[f, mb]);
        let e = self.uop(Op::BitwiseAnd, &[e0, k31]);
        let k32 = self.u(32);
        let mk_sh = self.uop(Op::ISub, &[k32, mb]);
        let ones = self.u(u32::MAX);
        let mk = self.uop(Op::ShiftRightLogical, &[ones, mk_sh]);
        let m = self.uop(Op::BitwiseAnd, &[f, mk]);
        let k112 = self.u(112);
        let eb = self.uop(Op::IAdd, &[e, k112]);
        let k23 = self.u(23);
        let es = self.uop(Op::ShiftLeftLogical, &[eb, k23]);
        let msh = self.uop(Op::ISub, &[k23, mb]);
        let ms = self.uop(Op::ShiftLeftLogical, &[m, msh]);
        let nrm = self.uop(Op::BitwiseOr, &[es, ms]);
        let p = self.ext(self.t.uint, Glsl::FindUMsb, &[m]);
        let k113 = self.u(113);
        let pb0 = self.uop(Op::IAdd, &[p, k113]);
        let pb = self.uop(Op::ISub, &[pb0, mb]);
        let db = self.uop(Op::ShiftLeftLogical, &[pb, k23]);
        let dsh = self.uop(Op::ISub, &[k23, p]);
        let dm = self.uop(Op::ShiftLeftLogical, &[m, dsh]);
        let kman = self.u(0x7F_FFFF);
        let dmk = self.uop(Op::BitwiseAnd, &[dm, kman]);
        let dn = self.uop(Op::BitwiseOr, &[db, dmk]);
        let zero = self.u(0);
        let mz = self.bop(Op::IEqual, &[m, zero]);
        let dres = self.select_u(mz, zero, dn);
        let isz = self.bop(Op::IEqual, &[e, zero]);
        let r0 = self.select_u(isz, dres, nrm);
        let inf = self.bop(Op::IEqual, &[e, k31]);
        let kinf = self.u(0x7F80_0000);
        let r1 = self.uop(Op::BitwiseOr, &[ms, kinf]);
        self.select_u(inf, r1, r0)
    }

    /// The 4 words a typed store writes for a run-time FORMAT (tools/rdna2spirv.py format_encode_call), zeros for one
    /// outside the table. `lists`: raw float bits, the same with NaN as 0 (NORM and SCALED), the B/R-swapped view for
    /// formats 50 and 56, integers, sign-extended d16 integers, then the channels a 2-component V# store takes
    pub fn fmt_encode(&mut self, fmt: Id, lists: &[Id; 28]) -> Id {
        let f = match self.fmt_encode_fn {
            Some(f) => f,
            None => {
                let f = self.m.id();
                self.fmt_encode_fn = Some(f);
                f
            }
        };
        let mut args = vec![f, fmt];
        args.extend_from_slice(lists);
        self.op(Op::FunctionCall, self.t.v4uint, &args)
    }

    pub fn fmt_encode_function(&mut self, f: Id) {
        let uint = self.t.uint;
        let v4 = self.t.v4uint;
        let fty = self.m.function_type_params(v4, &[uint; 29]);
        self.m
            .emit(Op::Function, &[v4, f, FunctionControl::None.word(), fty]);
        let p: Vec<Id> = (0..29)
            .map(|_| {
                let id = self.m.id();
                self.m.emit(Op::FunctionParameter, &[uint, id]);
                id
            })
            .collect();
        let entry = self.m.id();
        self.m.emit(Op::Label, &[entry]);
        self.new_block();
        let fmt = p[0];
        let list = |g: usize| &p[1 + 4 * g..5 + 4 * g];
        let two = &p[21..29];
        let zero = self.u(0);
        for &(code, size, kind, widths) in FORMATS.iter() {
            let kc = self.u(code);
            let e = self.bop(Op::IEqual, &[fmt, kc]);
            let (yes, next) = (self.m.id(), self.m.id());
            self.m
                .emit(Op::SelectionMerge, &[next, SelectionControl::None.word()]);
            self.m.emit(Op::BranchConditional, &[e, yes, next]);
            self.m.emit(Op::Label, &[yes]);
            let scaled = matches!(
                kind,
                Kind::Unorm | Kind::Snorm | Kind::Uscaled | Kind::Sscaled
            );
            let mut source: Vec<Id> = if code == 50 || code == 56 {
                list(2).to_vec()
            } else if scaled {
                list(1).to_vec()
            } else {
                list(0).to_vec()
            };
            let signed = matches!(kind, Kind::I32 | Kind::Sint);
            let mut ints: Vec<Id> = if signed {
                list(4).to_vec()
            } else {
                list(3).to_vec()
            };
            // Through a V# a 2-component format takes the channels DST_SEL picks, swizzled at the store site
            if widths.len() == 2 {
                source = if scaled {
                    two[0..2].to_vec()
                } else {
                    two[2..4].to_vec()
                };
                ints = if signed {
                    two[6..8].to_vec()
                } else {
                    two[4..6].to_vec()
                };
            }
            let mut words = self.encode_element(size, kind, widths, &source, &ints);
            words.resize(4, zero);
            let res = self.op(Op::CompositeConstruct, v4, &words);
            self.m.emit(Op::ReturnValue, &[res]);
            self.m.emit(Op::Label, &[next]);
        }
        let res = self.op(Op::CompositeConstruct, v4, &[zero; 4]);
        self.m.emit(Op::ReturnValue, &[res]);
        self.m.emit(Op::FunctionEnd, &[]);
    }

    // tools/rdna2spirv.py encode_format: whole dwords, an element under 4 bytes in the low bits of one
    fn encode_element(
        &mut self,
        size: u32,
        kind: Kind,
        widths: &[u32],
        fc: &[Id],
        ic: &[Id],
    ) -> Vec<Id> {
        let n = widths.len();
        match kind {
            Kind::F32 => return fc[..n].to_vec(),
            Kind::U32 | Kind::I32 => return ic[..n].to_vec(),
            _ => {}
        }
        let zero = self.u(0);
        let mut words = vec![zero; size.div_ceil(4).max(1) as usize];
        let mut bit = 0;
        for (c, &w) in widths.iter().enumerate() {
            let field = match kind {
                Kind::F16 => {
                    let f = self.tof(fc[c]);
                    self.mem_f16(f)
                }
                Kind::Unorm | Kind::Uscaled => self.encode_norm(fc[c], w, false),
                Kind::Snorm | Kind::Sscaled => self.encode_norm(fc[c], w, true),
                Kind::Sint => {
                    let lo = self.u((-(1i64 << (w - 1))) as u32);
                    let hi = self.u((1 << (w - 1)) - 1);
                    self.ext(self.t.uint, Glsl::SClamp, &[ic[c], lo, hi])
                }
                Kind::Ufloat => self.ufloat_encode(fc[c], w),
                _ => {
                    let max = self.u(((1u64 << w) - 1) as u32);
                    self.ext(self.t.uint, Glsl::UMin, &[ic[c], max])
                }
            };
            let wi = (bit / 32) as usize;
            let (off, wd) = (self.u(bit % 32), self.u(w));
            words[wi] = self.uop(Op::BitFieldInsert, &[words[wi], field, off, wd]);
            bit += w;
        }
        words
    }

    /// f32 to f16 as the buffer unit narrows: toward zero, finite values past the range +-65504, f32 denormals +-0,
    /// a NaN keeps its sign and top 10 payload bits unquieted, 1 if those are 0 (measured on gfx1036)
    pub fn mem_f16(&mut self, f: Id) -> Id {
        let h = self.f16_bits(f, true);
        let x = self.tou(f);
        let k7f = self.u(0x7FFF_FFFF);
        let mag = self.uop(Op::BitwiseAnd, &[x, k7f]);
        let kinf = self.u(0x7F80_0000);
        let nan = self.bop(Op::UGreaterThan, &[mag, kinf]);
        let (k13, k10) = (self.u(13), self.u(10));
        let top = self.uop(Op::BitFieldUExtract, &[x, k13, k10]);
        let zero = self.u(0);
        let is0 = self.bop(Op::IEqual, &[top, zero]);
        let one = self.u(1);
        let keep = self.select_u(is0, one, top);
        let k16 = self.u(16);
        let sg = self.uop(Op::ShiftRightLogical, &[x, k16]);
        let k8000 = self.u(0x8000);
        let sgm = self.uop(Op::BitwiseAnd, &[sg, k8000]);
        let k7c = self.u(0x7C00);
        let kn = self.uop(Op::BitwiseOr, &[keep, k7c]);
        let nb = self.uop(Op::BitwiseOr, &[sgm, kn]);
        self.select_u(nan, nb, h)
    }

    /// UNORM/SNORM channel bits from f32 bits (NaN already 0): the exact clamp(x) * scale rounded once, ties away
    /// from zero (tools/rdna2spirv.py encode_norm_bits, measured on gfx1036)
    fn encode_norm(&mut self, u: Id, w: u32, signed: bool) -> Id {
        let scale = if signed {
            (1u64 << (w - 1)) - 1
        } else {
            (1u64 << w) - 1
        };
        let wide = self.t.ulong;
        let k31 = self.u(31);
        let sign = self.uop(Op::ShiftRightLogical, &[u, k31]);
        let neg = self.ne0(sign);
        let k7f = self.u(0x7FFF_FFFF);
        let a = self.uop(Op::BitwiseAnd, &[u, k7f]);
        let ksmall = self.u(0x3700_0000);
        let small = self.bop(Op::ULessThan, &[a, ksmall]);
        let kone = self.u(0x3F80_0000);
        let ge1 = self.bop(Op::UGreaterThanEqual, &[a, kone]);
        let k23 = self.u(23);
        let exp = self.uop(Op::ShiftRightLogical, &[a, k23]);
        let (k110, k126, k150) = (self.u(110), self.u(126), self.u(150));
        let ec = self.ext(self.t.uint, Glsl::UMax, &[exp, k110]);
        let ec2 = self.ext(self.t.uint, Glsl::UMin, &[ec, k126]);
        let shift = self.uop(Op::ISub, &[k150, ec2]);
        let sh64 = self.op(Op::UConvert, wide, &[shift]);
        let one = self.u(1);
        let sh1 = self.uop(Op::ISub, &[shift, one]);
        let sh1_64 = self.op(Op::UConvert, wide, &[sh1]);
        let kman = self.u(0x7F_FFFF);
        let mant = self.uop(Op::BitwiseAnd, &[a, kman]);
        let khid = self.u(0x80_0000);
        let m = self.uop(Op::BitwiseOr, &[mant, khid]);
        let m64 = self.op(Op::UConvert, wide, &[m]);
        let ks = self.ul(scale);
        let p = self.op(Op::IMul, wide, &[m64, ks]);
        let one64 = self.ul(1);
        let half = self.op(Op::ShiftLeftLogical, wide, &[one64, sh1_64]);
        let ps = self.op(Op::IAdd, wide, &[p, half]);
        let q64 = self.op(Op::ShiftRightLogical, wide, &[ps, sh64]);
        let q = self.uop(Op::UConvert, &[q64]);
        let zero = self.u(0);
        let mag1 = self.select_u(small, zero, q);
        let kscale = self.u(scale as u32);
        let mag = self.select_u(ge1, kscale, mag1);
        if signed {
            let nmag = self.uop(Op::ISub, &[zero, mag]);
            self.select_u(neg, nmag, mag)
        } else {
            self.select_u(neg, zero, mag)
        }
    }

    /// The w-bit unsigned float of f32 bits (tools/rdna2spirv.py ufloat_encode_bits): toward zero, past the largest
    /// finite value that value, negatives and zeros 0, +inf infinity, a NaN keeps its top payload bits or 1
    fn ufloat_encode(&mut self, x: Id, w: u32) -> Id {
        let mb = w - 5;
        let k7f = self.u(0x7FFF_FFFF);
        let a = self.uop(Op::BitwiseAnd, &[x, k7f]);
        let k31 = self.u(31);
        let sg = self.uop(Op::ShiftRightLogical, &[x, k31]);
        let k23 = self.u(23);
        let ex = self.uop(Op::ShiftRightLogical, &[a, k23]);
        let kman = self.u(0x7F_FFFF);
        let hid = self.uop(Op::BitwiseAnd, &[a, kman]);
        let khid = self.u(0x80_0000);
        let sig = self.uop(Op::BitwiseOr, &[hid, khid]);
        let kd = self.u(136 - mb);
        let sh0 = self.uop(Op::ISub, &[kd, ex]);
        let shc = self.ext(self.t.uint, Glsl::UMin, &[sh0, k31]);
        let dn = self.uop(Op::ShiftRightLogical, &[sig, shc]);
        let kb = self.u(112 << 23);
        let nr0 = self.uop(Op::ISub, &[a, kb]);
        let kdrop = self.u(23 - mb);
        let nr = self.uop(Op::ShiftRightLogical, &[nr0, kdrop]);
        let nm = self.uop(Op::ShiftRightLogical, &[a, kdrop]);
        let kmm = self.u((1 << mb) - 1);
        let nm1 = self.uop(Op::BitwiseAnd, &[nm, kmm]);
        let zero = self.u(0);
        let nz = self.bop(Op::IEqual, &[nm1, zero]);
        let one = self.u(1);
        let nmant = self.select_u(nz, one, nm1);
        let kinfm = self.u(31 << mb);
        let nanb = self.uop(Op::BitwiseOr, &[nmant, kinfm]);
        let kinf = self.u(0x7F80_0000);
        let isnan = self.bop(Op::UGreaterThan, &[a, kinf]);
        let isinf = self.bop(Op::IEqual, &[a, kinf]);
        let kbig = self.u(0x4780_0000);
        let big = self.bop(Op::UGreaterThanEqual, &[a, kbig]);
        let knorm = self.u(0x3880_0000);
        let norm = self.bop(Op::UGreaterThanEqual, &[a, knorm]);
        let r0 = self.select_u(norm, nr, dn);
        let kmax = self.u((30 << mb) | ((1 << mb) - 1));
        let r1 = self.select_u(big, kmax, r0);
        let r2 = self.select_u(isinf, kinfm, r1);
        let r3 = self.select_u(isnan, nanb, r2);
        let neg = self.ne0(sg);
        let snan = self.bop(Op::LogicalNot, &[isnan]);
        let ng = self.bop(Op::LogicalAnd, &[neg, snan]);
        self.select_u(ng, zero, r3)
    }
}
