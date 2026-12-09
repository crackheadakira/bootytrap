use std::collections::{BTreeMap, BTreeSet};
use victory_shader::hash::{HashMap, HashSet};
use std::path::Path;

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Program, Reg};

use crate::front::Source;

const NULL: u8 = 125;
const USER_SGPRS: i64 = 32;

// f32 bits of the inline float constants 240-248, as LLVM prints them (0.5 ... 1/(2*pi))
const INLINE_F32: [u32; 9] = [
    0x3f00_0000,
    0xbf00_0000,
    0x3f80_0000,
    0xbf80_0000,
    0x4000_0000,
    0xc000_0000,
    0x4080_0000,
    0xc080_0000,
    0x3e22_f983,
];

const SAMPLER_IMAGE_OPS: &[&str] = &["image_sample", "image_gather4", "image_get_lod"];
const FOLD_OPS: &[&str] = &[
    "s_lshl_b32",
    "s_lshr_b32",
    "s_mul_i32",
    "s_and_b32",
    "s_or_b32",
    "s_xor_b32",
    "s_andn2_b32",
    "s_orn2_b32",
    "s_nand_b32",
    "s_nor_b32",
    "s_xnor_b32",
    "s_ashr_i32",
    "s_bfm_b32",
    "s_bfe_u32",
    "s_min_u32",
    "s_max_u32",
];

fn starts_any(s: &str, ps: &[&str]) -> bool {
    ps.iter().any(|p| s.starts_with(p))
}

// An operand as the listing prints it: SGPR (VCC included) and VGPR ranges (first, count), integer and float constants
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arg {
    S(i64, i64),
    V(i64, i64),
    Imm(i128),
    Fimm(u32),
    Null,
    Other,
}

impl Arg {
    fn of(o: &Operand) -> Arg {
        match *o {
            Operand::Scalar { code, dwords } if code < 108 => Arg::S(code.into(), dwords.into()),
            Operand::Scalar { code: NULL, .. } => Arg::Null,
            Operand::Vector { reg, dwords } => Arg::V(reg.into(), dwords.into()),
            Operand::Const(c @ 128..=192) => Arg::Imm(i128::from(c) - 128),
            Operand::Const(c @ 193..=208) => Arg::Imm(192 - i128::from(c)),
            Operand::Const(c @ 240..=248) => Arg::Fimm(INLINE_F32[usize::from(c - 240)]),
            Operand::Literal(v) => Arg::Imm(v.into()),
            _ => Arg::Other,
        }
    }

    fn sgpr1(self) -> Option<i64> {
        match self {
            Arg::S(r, 1) => Some(r),
            _ => None,
        }
    }

    fn imm_u32(self) -> Option<u64> {
        match self {
            Arg::Imm(v) => Some((v & 0xFFFF_FFFF) as u64),
            Arg::Fimm(b) => Some(b.into()),
            _ => None,
        }
    }

    fn signed16(self) -> i64 {
        let v = match self {
            Arg::Imm(i) => (i & 0xFFFF) as i64,
            _ => 0,
        };
        if v & 0x8000 != 0 { v - 0x10000 } else { v }
    }
}

// The operands in the listing's order, and an SMEM offset printed as `offset:` next to an SGPR soffset
#[derive(Default)]
struct Args {
    a: Vec<Arg>,
    smem_offset: i32,
}

impl Args {
    fn fill(&mut self, inst: &Inst) {
        let a = &mut self.a;
        a.clear();
        self.smem_offset = 0;
        let name = inst.name();
        let push = |a: &mut Vec<Arg>, o: &Operand| a.push(Arg::of(o));
        match &inst.fields {
            Fields::Sop { dst, src, imm } => {
                dst.iter().chain(src).for_each(|o| push(a, o));
                if let Some(k) = imm {
                    a.push(Arg::Imm((*k).into()));
                }
            }
            Fields::Sopp { .. } => {}
            Fields::Smem {
                data,
                base,
                offset,
                soffset,
                ..
            } => {
                if name == "s_memtime" || name == "s_memrealtime" {
                    data.iter().for_each(|o| push(a, o));
                } else if data.is_some() {
                    data.iter().for_each(|o| push(a, o));
                    push(a, base);
                    if matches!(soffset, Operand::Scalar { code: NULL, .. }) {
                        a.push(Arg::Imm((*offset).into()));
                    } else {
                        push(a, soffset);
                        self.smem_offset = *offset;
                    }
                }
            }
            Fields::Valu(v) => {
                v.dst
                    .iter()
                    .chain(&v.carry)
                    .chain(&v.src)
                    .for_each(|o| push(a, o));
            }
            Fields::Vintrp { dst, src, attr } => {
                [dst, src, attr].into_iter().for_each(|o| push(a, o));
            }
            Fields::Ds {
                dst, addr, data, ..
            } => {
                dst.iter().chain(addr).chain(data).for_each(|o| push(a, o));
            }
            Fields::Buffer {
                data,
                addr,
                rsrc,
                soffset,
                offen,
                idxen,
                ..
            } => {
                if let Some(d) = data {
                    push(a, d);
                    if *offen || *idxen {
                        push(a, addr);
                    } else {
                        a.push(Arg::Other);
                    }
                    push(a, rsrc);
                    push(a, soffset);
                }
            }
            Fields::Image {
                data,
                addr,
                rsrc,
                sampler,
                ..
            } => {
                push(a, data);
                match addr.as_slice() {
                    [one] => push(a, one),
                    _ => a.push(Arg::Other),
                }
                push(a, rsrc);
                sampler.iter().for_each(|o| push(a, o));
            }
            Fields::Flat {
                dst,
                addr,
                data,
                saddr,
                ..
            } => {
                dst.iter().for_each(|o| push(a, o));
                match addr {
                    Some(o) => push(a, o),
                    None => a.push(Arg::Other),
                }
                data.iter().chain(saddr).for_each(|o| push(a, o));
                if let Some(Arg::Null) = a.last() {
                    *a.last_mut().unwrap() = Arg::Other;
                }
            }
            Fields::Exp { src, .. } => {
                a.push(Arg::Other);
                src.iter().flatten().for_each(|o| push(a, o));
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Tag {
    User(i64),
    UserOff(i64),
    Const(u64),
    // A dword a scalar load read from the table a user SGPR points at, at a constant byte offset
    Desc(i64, u64),
    // ... at an offset known only at run time
    DescDyn(i64),
    // ... at one of a few constant offsets, where paths that loaded different slots join (an interned set, OffsetSets)
    DescSet(i64, u32),
    // A Desc dword the shader edited in place (s_and/s_or/s_mul ... into the same SGPR): a V# turned from structured
    // to raw (stride out of word 1, NUM_RECORDS times the stride, OOB_SELECT 3) is still that table slot's. Only
    // table_slots follows it; the fields the runtime reads see it as dynamic, as they saw the untagged word before
    DescMod(i64, u64),
    // Loaded from memory no bound table is: a buffer, or through a pointer read from one
    Mem,
}

// The offset sets DescSet tags name, interned so tags stay Copy: a join of two slots of one table keeps both offsets
// instead of becoming DescDyn, for table_slots (the fields the runtime reads still see such a tag as dynamic)
thread_local! {
    static OFFSET_SETS: std::cell::RefCell<(Vec<BTreeSet<u64>>, HashMap<Vec<u64>, u32>)> =
        std::cell::RefCell::new((Vec::new(), HashMap::default()));
}

// Past this many candidate slots a join is a run-time index, not a choice between known slots
const MAX_OFFSET_SET: usize = 64;

fn offset_set_id(set: &BTreeSet<u64>) -> u32 {
    OFFSET_SETS.with(|o| {
        let mut o = o.borrow_mut();
        let key: Vec<u64> = set.iter().copied().collect();
        if let Some(&id) = o.1.get(&key) {
            return id;
        }
        let id = o.0.len() as u32;
        o.0.push(set.clone());
        o.1.insert(key, id);
        id
    })
}

// The table and the constant offsets a tag may be at: Desc one, DescSet its set
fn desc_offsets(t: Option<Tag>) -> Option<(i64, BTreeSet<u64>)> {
    match t {
        Some(Tag::Desc(u, o) | Tag::DescMod(u, o)) => Some((u, BTreeSet::from([o]))),
        Some(Tag::DescSet(u, id)) => {
            Some((u, OFFSET_SETS.with(|o| o.borrow().0[id as usize].clone())))
        }
        _ => None,
    }
}

type Strides = BTreeSet<i64>;
type Sym = HashMap<i64, Tag>;
type Scale = HashMap<i64, Strides>;

fn user_of(t: Option<Tag>) -> Option<i64> {
    match t {
        Some(Tag::User(r) | Tag::UserOff(r)) => Some(r),
        _ => None,
    }
}

fn const_of(sym: &Sym, a: Arg) -> Option<u64> {
    if let Some(v) = a.imm_u32() {
        return Some(v);
    }
    match a {
        Arg::S(r, 1) => match sym.get(&r) {
            Some(Tag::Const(c)) => Some(*c),
            _ => None,
        },
        Arg::Null => Some(0),
        _ => None,
    }
}

// The SGPRs (VCC included) an instruction reads and writes, and the VGPRs it writes
fn effects(inst: &Inst, reads: &mut Vec<i64>, writes: &mut Vec<i64>, vwrites: &mut Vec<i64>) {
    let sgpr = |r: &Reg| match *r {
        Reg::S(c) if c < 108 => Some(i64::from(c)),
        _ => None,
    };
    reads.clear();
    reads.extend(inst.reads.iter().filter_map(|r| sgpr(&r.0)));
    writes.clear();
    writes.extend(inst.writes.iter().filter_map(|w| sgpr(&w.0)));
    vwrites.clear();
    vwrites.extend(inst.writes.iter().filter_map(|w| match w.0 {
        Reg::V(v) => Some(i64::from(v)),
        _ => None,
    }));
}

fn fold_scalar_alu(op: &str, x: u64, y: u64) -> Option<u64> {
    let m = 0xFFFF_FFFFu64;
    Some(match op {
        "s_add_u32" | "s_add_i32" => (x + y) & m,
        "s_sub_u32" | "s_sub_i32" => x.wrapping_sub(y) & m,
        "s_and_b32" => x & y,
        "s_or_b32" => x | y,
        "s_xor_b32" => x ^ y,
        "s_andn2_b32" => x & (!y & m),
        "s_orn2_b32" => (x | (!y & m)) & m,
        "s_nand_b32" => !(x & y) & m,
        "s_nor_b32" => !(x | y) & m,
        "s_xnor_b32" => !(x ^ y) & m,
        "s_lshl_b32" => (x << (y & 31)) & m,
        "s_lshr_b32" => (x & m) >> (y & 31),
        "s_mul_i32" => ((x as u128 * y as u128) & m as u128) as u64,
        "s_ashr_i32" => ((((x as u32) as i32) >> (y & 31)) as u32).into(),
        "s_bfm_b32" => (((1u64 << (x & 31)) - 1) << (y & 31)) & m,
        "s_bfe_u32" => {
            let off = y & 31;
            let width = ((y >> 16) & 0x7F).min(32 - off);
            ((x & m) >> off) & ((1u64 << width) - 1)
        }
        "s_min_u32" => (x & m).min(y & m),
        "s_max_u32" => (x & m).max(y & m),
        _ => return None,
    })
}

fn valid_stride(n: Option<i64>) -> bool {
    n.is_some_and(|n| (4..=4096).contains(&n) && n % 4 == 0)
}

#[derive(Default)]
struct Events {
    ptr64: BTreeSet<(i64, i64)>,
    ptr64_lo_only: BTreeSet<i64>,
    ptr32_lo: BTreeSet<i64>,
    vsharp: BTreeSet<i64>,
    tsharp: BTreeSet<i64>,
    ssharp: BTreeSet<i64>,
    strides: BTreeSet<i64>,
    literal_samplers: BTreeSet<[u64; 4]>,
    table_loads: bool,
    truncates_high: bool,
    // User SGPR -> bytes read of the table it points at, None when an offset is known only at run time
    table_extent: BTreeMap<i64, Option<u64>>,
    // User SGPR -> byte offsets in its table of the V#s buffer instructions use, None when one is at an offset known
    // only at run time
    table_buffers: BTreeMap<i64, Option<BTreeSet<u64>>>,
    // A buffer instruction's V# came from neither a user SGPR nor a table load (modified, or through memory)
    table_buffers_incomplete: bool,
    // (user SGPR, byte offset) of a table slot read at a constant offset -> what the shader uses it as
    table_slots: BTreeMap<(i64, u64), Slot>,
    // User SGPR -> what descriptors read from its table at run-time offsets are used as
    table_dynamic: BTreeMap<i64, BTreeSet<&'static str>>,
    // User SGPR -> the byte offset of every dword a scalar load reads from its table at a constant offset
    table_dwords: BTreeMap<i64, BTreeSet<u64>>,
}

// A table slot's use, for building inputs without a capture (docs/oracle_diff.md, "Capture-free mode"): a V#
// (vsharp), a T# (tsharp, 4 or 8 dwords), an S# (ssharp), or a pointer (ptr64, or ptr32 with a zero high dword)
#[derive(Default)]
struct Slot {
    kind: &'static str,
    dwords: u64,
    ops: BTreeSet<String>,
    dims: BTreeSet<u8>,
    d16: bool,
    a16: bool,
    conflict: bool,
}

// An image instruction's fields that shape the T# it needs
#[derive(Clone, Copy, Default)]
struct ImageUse {
    dim: u8,
    a16: bool,
    d16: bool,
}

// The table run `n` SGPRs from `base` hold: Ok((table, offsets)) when they are consecutive dwords of one table at
// constant offsets (one, or each of a joined set), Err(table) when any is a table's dword at a run-time offset, None
// otherwise
fn table_run(sym: &Sym, base: i64, n: i64) -> Option<Result<(i64, Vec<u64>), i64>> {
    let tags: Vec<Option<Tag>> = (base..base + n).map(|r| sym.get(&r).copied()).collect();
    if let Some((u, first)) = desc_offsets(tags[0]) {
        let rest: Vec<Option<(i64, BTreeSet<u64>)>> =
            tags.iter().map(|t| desc_offsets(*t)).collect();
        let bases: Vec<u64> = first
            .iter()
            .copied()
            .filter(|&b| {
                rest.iter().enumerate().all(|(i, r)| {
                    r.as_ref()
                        .is_some_and(|(v, set)| *v == u && set.contains(&(b + 4 * i as u64)))
                })
            })
            .collect();
        if !bases.is_empty() {
            return Some(Ok((u, bases)));
        }
    }
    tags.iter().find_map(|t| match t {
        Some(Tag::DescDyn(u))
        | Some(Tag::Desc(u, _))
        | Some(Tag::DescSet(u, _))
        | Some(Tag::DescMod(u, _)) => Some(Err(*u)),
        _ => None,
    })
}

impl Events {
    // The SGPRs from `base` used as a `kind` of `dwords` dwords by `op`: recorded on the table slot they came from
    fn slot(
        &mut self,
        sym: &Sym,
        base: i64,
        dwords: i64,
        kind: &'static str,
        op: &str,
        image: Option<ImageUse>,
    ) {
        match table_run(sym, base, dwords) {
            Some(Ok((u, offsets))) => {
                for o in offsets {
                    let s = self.table_slots.entry((u, o)).or_default();
                    if s.kind.is_empty() {
                        s.kind = kind;
                    } else if s.kind != kind {
                        s.conflict = true;
                    }
                    s.dwords = s.dwords.max(dwords as u64);
                    s.ops.insert(op.to_string());
                    if let Some(i) = image {
                        s.dims.insert(i.dim);
                        s.d16 |= i.d16;
                        s.a16 |= i.a16;
                    }
                }
            }
            Some(Err(u)) => {
                self.table_dynamic.entry(u).or_default().insert(kind);
            }
            None => {}
        }
    }

    // A pointer in the two SGPRs from `lo`, if they came from a table: a 64-bit one, or a 32-bit one with a zero high
    // dword
    fn pointer(&mut self, sym: &Sym, lo: i64, op: &str) {
        if let Some(Tag::Desc(u, o)) = sym.get(&lo).copied()
            && sym.get(&(lo + 1)).copied() == Some(Tag::Const(0))
        {
            let s = self.table_slots.entry((u, o)).or_default();
            if s.kind.is_empty() {
                s.kind = "ptr32";
            } else if s.kind != "ptr32" {
                s.conflict = true;
            }
            s.dwords = s.dwords.max(1);
            s.ops.insert(op.to_string());
            return;
        }
        self.slot(sym, lo, 2, "ptr64", op, None);
    }

    // A buffer instruction's V# in the 4 SGPRs from `base`: a user SGPR V# (vsharp), a table's at a known offset, a
    // table's at a dynamic one, or untraced
    fn buffer_vsharp(&mut self, sym: &Sym, base: i64, op: &str) {
        self.slot(sym, base, 4, "vsharp", op, None);
        if let Some(us) = users(sym, base, 4) {
            self.vsharp.extend(us);
            return;
        }
        // what the runtime's fields have always seen: an edited descriptor word as untagged
        let tags: Vec<Option<Tag>> = (base..base + 4)
            .map(|r| {
                sym.get(&r)
                    .copied()
                    .filter(|t| !matches!(t, Tag::DescMod(..)))
            })
            .collect();
        if let Some(Tag::Desc(u, o)) = tags[0]
            && tags
                .iter()
                .enumerate()
                .all(|(i, t)| *t == Some(Tag::Desc(u, o + 4 * i as u64)))
        {
            if let Some(Some(set)) = self.table_buffers.get_mut(&u) {
                set.insert(o);
            } else if !self.table_buffers.contains_key(&u) {
                self.table_buffers.insert(u, Some(BTreeSet::from([o])));
            }
            return;
        }
        let dyn_user = tags.iter().find_map(|t| match t {
            Some(Tag::DescDyn(u)) | Some(Tag::DescSet(u, _)) => Some(*u),
            Some(Tag::Desc(u, _)) => Some(*u),
            _ => None,
        });
        match dyn_user {
            Some(u) => {
                self.table_buffers.insert(u, None);
            }
            // Built from a root pointer (its base dword a user SGPR; the high dword often or'ed with the stride) and
            // constants: no table's descriptor. Otherwise a dword of unknown origin may be one, read some way not
            // followed here
            None if matches!(tags[0], Some(Tag::User(_))) || tags.iter().all(|t| t.is_some()) => {}
            // The table scan reads bound tables only: a V# read from other memory is out of its reach either way
            None => self.table_buffers_incomplete = true,
        }
    }

    // How far a scalar load reads into the table a user SGPR points at: the byte past its last dword when the
    // pointer is the user SGPR itself and the offset a constant, else dynamic
    fn table_extent(&mut self, sym: &Sym, base: i64, op: &str, args: &Args) {
        let tag = sym.get(&base).copied();
        let Some(u) = user_of(tag) else {
            return;
        };
        if matches!(tag, Some(Tag::UserOff(_))) || self.table_extent.get(&u) == Some(&None) {
            self.table_extent.insert(u, None);
            return;
        }
        let a = &args.a;
        let mut off = if a.len() >= 3 {
            const_of(sym, a[2])
        } else {
            Some(0)
        };
        // The listing prints a negative `offset:` as -0x.., which never parsed as a constant
        if args.smem_offset < 0 {
            off = None;
        } else if args.smem_offset > 0 {
            off = off.map(|o| o.wrapping_add(args.smem_offset as u64));
        }
        let width = match op {
            "s_load_dword" => Some(1),
            "s_load_dwordx2" => Some(2),
            "s_load_dwordx4" => Some(4),
            "s_load_dwordx8" => Some(8),
            "s_load_dwordx16" => Some(16),
            _ => None,
        };
        let (Some(off), Some(width)) = (off, width) else {
            self.table_extent.insert(u, None);
            return;
        };
        let end = (off & 0xFFFFF) + 4 * width;
        let e = self.table_extent.entry(u).or_insert(Some(0));
        *e = e.map(|x| x.max(end));
    }

    fn ptr_pair(&mut self, sym: &Sym, lo: i64, desc: bool) {
        let (lo_t, hi_t) = (sym.get(&lo).copied(), sym.get(&(lo + 1)).copied());
        let (u_lo, u_hi) = (user_of(lo_t), user_of(hi_t));
        if let (Some(lo), Some(hi)) = (u_lo, u_hi) {
            self.ptr64.insert((lo, hi));
        } else if let (Some(lo), Some(Tag::Const(0))) = (u_lo, hi_t) {
            self.ptr32_lo.insert(lo);
            self.truncates_high = true;
        } else if let Some(lo) = u_lo {
            self.ptr64_lo_only.insert(lo);
        } else {
            return;
        }
        if desc {
            self.table_loads = true;
        }
    }
}

// The user SGPRs `n` registers from `base` hold, all of them, or None
fn users(sym: &Sym, base: i64, n: i64) -> Option<Vec<i64>> {
    (base..base + n)
        .map(|r| match sym.get(&r) {
            Some(Tag::User(u)) => Some(*u),
            _ => None,
        })
        .collect()
}

// A register range of exactly (or at least) `n` SGPRs: its first
fn sgpr_base(a: Arg, n: i64, exact: bool) -> Option<i64> {
    match a {
        Arg::S(r, c) if (exact && c == n) || (!exact && c >= n) => Some(r),
        _ => None,
    }
}

#[derive(Clone, PartialEq, Default)]
struct State {
    written: BTreeSet<i64>,
    sym: Sym,
    scale: Scale,
    pstride: Scale,
    vscale: Scale,
    // SGPRs spilled to VGPR lanes (v_writelane_b32): (VGPR, lane) -> the tag, for v_readlane_b32 to restore
    spill: BTreeMap<(i64, u64), Tag>,
}

fn get_set(m: &Scale, r: i64) -> Strides {
    m.get(&r).cloned().unwrap_or_default()
}

// The table a scalar load reads through a user SGPR and its constant byte offset (None: known only at run time)
fn table_load(sym: &Sym, args: &Args) -> Option<(i64, Option<u64>)> {
    let a = &args.a;
    let base = sgpr_base(*a.get(1)?, 2, true)?;
    let tag = sym.get(&base).copied();
    let u = user_of(tag)?;
    if matches!(tag, Some(Tag::UserOff(_))) {
        return Some((u, None));
    }
    let mut off = if a.len() >= 3 {
        const_of(sym, a[2])
    } else {
        Some(0)
    };
    if args.smem_offset < 0 {
        off = None;
    } else if args.smem_offset > 0 {
        off = off.map(|o| o.wrapping_add(args.smem_offset as u64));
    }
    Some((u, off.map(|o| o & 0xFFFFF)))
}

fn record(ev: &mut Events, st: &State, op: &str, args: &Args, glc: bool, image: Option<ImageUse>) {
    let (sym, scale, ptr_stride) = (&st.sym, &st.scale, &st.pstride);
    let a = &args.a;

    if (op.starts_with("s_load_dword") || op.starts_with("s_store_dword")) && a.len() >= 2 {
        if let Some(base) = sgpr_base(a[1], 2, true) {
            let desc = ["s_load_dwordx4", "s_load_dwordx8", "s_load_dwordx16"].contains(&op);
            ev.ptr_pair(sym, base, desc);
            ev.pointer(sym, base, op);
            if op.starts_with("s_load_dword")
                && let Some((u, Some(o))) = table_load(sym, args)
                && let Some(&Arg::S(_, n)) = a.first()
            {
                let set = ev.table_dwords.entry(u).or_default();
                for i in 0..n as u64 {
                    set.insert(o + 4 * i);
                }
            }
            if op.starts_with("s_load_dword") {
                ev.table_extent(sym, base, op, args);
            }
            if desc {
                ev.strides.extend(get_set(ptr_stride, base));
                if let Some(r) = a.get(2).and_then(|x| x.sgpr1()) {
                    ev.strides.extend(get_set(scale, r));
                }
            }
        }
    } else if (op.starts_with("s_buffer_load_dword") || op.starts_with("s_buffer_store_dword"))
        && a.len() >= 2
    {
        if let Some(base) = sgpr_base(a[1], 4, true) {
            ev.buffer_vsharp(sym, base, op);
            let wide = [
                "s_buffer_load_dwordx4",
                "s_buffer_load_dwordx8",
                "s_buffer_load_dwordx16",
            ]
            .contains(&op);
            if wide && let Some(r) = a.get(2).and_then(|x| x.sgpr1()) {
                ev.strides.extend(get_set(scale, r));
            }
        }
    } else if (op.starts_with("global_load") || op.starts_with("global_store")) && a.len() >= 3 {
        if let Some(base) = sgpr_base(a[2], 2, true) {
            ev.ptr_pair(sym, base, false);
            ev.pointer(sym, base, op);
        }
    } else if op.starts_with("global_atomic_") {
        let idx = if glc { 3 } else { 2 };
        if let Some(base) = a.get(idx).and_then(|&x| sgpr_base(x, 2, true)) {
            ev.ptr_pair(sym, base, false);
            ev.pointer(sym, base, op);
        }
    } else if starts_any(
        op,
        &["buffer_load", "buffer_store", "buffer_atomic", "tbuffer_"],
    ) && a.len() >= 3
    {
        if let Some(base) = sgpr_base(a[2], 4, true) {
            ev.buffer_vsharp(sym, base, op);
        }
    } else if op.starts_with("image_") && a.len() >= 3 {
        if let Some(base) = sgpr_base(a[2], 8, false)
            && let Some(us) = users(sym, base, 8)
        {
            ev.tsharp.extend(us);
        }
        if let Arg::S(base, n) = a[2]
            && (n == 4 || n == 8)
        {
            ev.slot(sym, base, n, "tsharp", op, image);
        }
        if starts_any(op, SAMPLER_IMAGE_OPS)
            && let Some(base) = a.get(3).and_then(|&x| sgpr_base(x, 4, false))
        {
            ev.slot(sym, base, 4, "ssharp", op, None);
            let tags: Vec<Option<Tag>> = (base..base + 4).map(|r| sym.get(&r).copied()).collect();
            if let [
                Some(Tag::Const(a)),
                Some(Tag::Const(b)),
                Some(Tag::Const(c)),
                Some(Tag::Const(d)),
            ] = tags[..]
            {
                ev.literal_samplers.insert([a, b, c, d]);
            } else if let Some(us) = users(sym, base, 4) {
                ev.ssharp.extend(us);
            }
        }
    }
}

fn step(st: &mut State, op: &str, args: &Args, writes: &[i64], vwrites: &[i64]) {
    let a = &args.a;
    if op == "v_writelane_b32"
        && let (Some(&Arg::V(v, 1)), Some(src), Some(lane)) =
            (a.first(), a.get(1), a.get(2).and_then(|x| x.imm_u32()))
    {
        match src.sgpr1().and_then(|r| st.sym.get(&r).copied()) {
            Some(t) => st.spill.insert((v, lane), t),
            None => st.spill.remove(&(v, lane)),
        };
    } else {
        for v in vwrites {
            st.spill.retain(|&(w, _), _| w != *v);
        }
    }
    if !vwrites.is_empty() {
        let vscale = &mut st.vscale;
        let mut new_vs = Strides::new();
        if let Some(&Arg::V(_, 1)) = a.first() {
            if op == "v_lshlrev_b32" && a.len() >= 3 {
                if let Some(sh) = a[1].imm_u32()
                    && (2..=12).contains(&sh)
                {
                    new_vs.insert(1 << sh);
                }
            } else if ["v_mul_lo_u32", "v_mul_u32_u24", "v_mul_i32_i24"].contains(&op)
                && a.len() >= 3
            {
                let c = a[1].imm_u32().or(a[2].imm_u32()).map(|c| c as i64);
                if valid_stride(c) {
                    new_vs.insert(c.unwrap());
                }
            } else if op == "v_mov_b32"
                && let Some(&Arg::V(s, 1)) = a.get(1)
            {
                new_vs = get_set(vscale, s);
            } else if op == "v_add_nc_u32" && a.len() >= 3 {
                if let Arg::V(s, _) = a[1]
                    && a[2].imm_u32().is_some()
                {
                    new_vs = get_set(vscale, s);
                } else if let Arg::V(s, _) = a[2]
                    && a[1].imm_u32().is_some()
                {
                    new_vs = get_set(vscale, s);
                }
            }
        }
        for r in vwrites {
            vscale.remove(r);
        }
        if let (false, Some(&Arg::V(d, 1))) = (new_vs.is_empty(), a.first()) {
            vscale.insert(d, new_vs);
        }
    }
    if writes.is_empty() {
        return;
    }
    let (sym, scale, ptr_stride) = (&st.sym, &st.scale, &st.pstride);
    let mut new_sym: HashMap<i64, Tag> = HashMap::default();
    let mut new_scale: Scale = HashMap::default();
    let mut new_ps: Scale = HashMap::default();
    let m = 0xFFFF_FFFFu64;
    let dst1 = a[0].sgpr1();
    let src_tag = |x: Arg| x.sgpr1().and_then(|r| sym.get(&r).copied());
    let lshl_add = match op {
        "s_lshl1_add_u32" => Some(1),
        "s_lshl2_add_u32" => Some(2),
        "s_lshl3_add_u32" => Some(3),
        "s_lshl4_add_u32" => Some(4),
        _ => None,
    };
    if op.starts_with("s_load_dword")
        && let Some(&Arg::S(d, n)) = a.first()
        && let Some((u, off)) = table_load(sym, args)
    {
        for i in 0..n {
            let t = match off {
                Some(o) => Tag::Desc(u, o + 4 * i as u64),
                None => Tag::DescDyn(u),
            };
            new_sym.insert(d + i, t);
        }
    } else if op.starts_with("s_load_dword")
        && let Some(&Arg::S(d, n)) = a.first()
        && sgpr_base(a.get(1).copied().unwrap_or(Arg::Other), 2, true)
            .is_some_and(|b| !matches!(sym.get(&b), Some(Tag::User(_) | Tag::UserOff(_)) | None))
    {
        for i in 0..n {
            new_sym.insert(d + i, Tag::Mem);
        }
    } else if op.starts_with("s_buffer_load_dword")
        && let Some(&Arg::S(d, n)) = a.first()
    {
        for i in 0..n {
            new_sym.insert(d + i, Tag::Mem);
        }
    } else if op == "v_readlane_b32"
        && let (Some(d), Some(&Arg::V(v, 1)), Some(lane)) =
            (dst1, a.get(1), a.get(2).and_then(|x| x.imm_u32()))
    {
        if let Some(t) = st.spill.get(&(v, lane)) {
            new_sym.insert(d, *t);
        }
    } else if op == "s_mov_b32" && a.len() >= 2 && dst1.is_some() {
        let d = dst1.unwrap();
        if let Some(c) = const_of(sym, a[1]) {
            new_sym.insert(d, Tag::Const(c));
        } else if let Some(s) = a[1].sgpr1() {
            if let Some(t) = sym.get(&s) {
                new_sym.insert(d, *t);
            }
            if let Some(t) = scale.get(&s) {
                new_scale.insert(d, t.clone());
            }
            if let Some(t) = ptr_stride.get(&s) {
                new_ps.insert(d, t.clone());
            }
        }
    } else if op == "s_brev_b32" && a.len() >= 2 && dst1.is_some() {
        if let Some(c) = const_of(sym, a[1]) {
            new_sym.insert(
                dst1.unwrap(),
                Tag::Const(u64::from((c as u32).reverse_bits())),
            );
        }
    } else if op == "s_movk_i32" && a.len() >= 2 && dst1.is_some() && matches!(a[1], Arg::Imm(_)) {
        new_sym.insert(dst1.unwrap(), Tag::Const((a[1].signed16() as u64) & m));
    } else if let ("s_mov_b64", Some(&Arg::S(d, 2)), Some(&src)) = (op, a.first(), a.get(1)) {
        if let Arg::Imm(i) = src {
            let v = (i & 0xFFFF_FFFF_FFFF_FFFF) as u64;
            new_sym.insert(d, Tag::Const(v & m));
            new_sym.insert(d + 1, Tag::Const((v >> 32) & m));
        } else if let Arg::S(s, 2) = src {
            for i in 0..2 {
                if let Some(t) = sym.get(&(s + i)) {
                    new_sym.insert(d + i, *t);
                }
                if let Some(t) = ptr_stride.get(&(s + i)) {
                    new_ps.insert(d + i, t.clone());
                }
            }
        }
    } else if op == "s_not_b32" && a.len() >= 2 && dst1.is_some() {
        if let Some(c) = const_of(sym, a[1]) {
            new_sym.insert(dst1.unwrap(), Tag::Const(!c & m));
        }
    } else if op == "s_abs_i32" && a.len() >= 2 && dst1.is_some() {
        if let Some(c) = const_of(sym, a[1]) {
            let s = (c as u32) as i32;
            new_sym.insert(dst1.unwrap(), Tag::Const(u64::from(s.unsigned_abs())));
        }
    } else if op == "v_readfirstlane_b32" && a.len() >= 2 && dst1.is_some() {
        if let Arg::V(s, 1) = a[1]
            && let Some(t) = st.vscale.get(&s)
        {
            new_scale.insert(dst1.unwrap(), t.clone());
        }
    } else if let (Some(sh), true) = (lshl_add, a.len() >= 3 && dst1.is_some()) {
        let d = dst1.unwrap();
        let stride = 1i64 << sh;
        if let Some(u) = user_of(src_tag(a[2])) {
            new_sym.insert(d, Tag::UserOff(u));
            if valid_stride(Some(stride)) {
                let mut s = a[2]
                    .sgpr1()
                    .map_or_else(Strides::new, |r| get_set(ptr_stride, r));
                s.insert(stride);
                new_ps.insert(d, s);
            }
        } else if let (Some(cx), Some(cy)) = (const_of(sym, a[1]), const_of(sym, a[2])) {
            new_sym.insert(d, Tag::Const(((cx << sh) + cy) & m));
        }
    } else if ["s_add_u32", "s_add_i32", "s_sub_u32", "s_sub_i32"].contains(&op)
        && a.len() >= 3
        && let Arg::S(d, _) = a[0]
    {
        let (cx, cy) = (const_of(sym, a[1]), const_of(sym, a[2]));
        if let (Some(x), Some(y)) = (cx, cy) {
            new_sym.insert(d, Tag::Const(fold_scalar_alu(op, x, y).unwrap()));
        } else {
            let (ux, uy) = (user_of(src_tag(a[1])), user_of(src_tag(a[2])));
            let gs = |mm: &Scale, x: Arg| match x {
                Arg::S(r, _) => get_set(mm, r),
                _ => Strides::new(),
            };
            let (sx, sy) = (gs(scale, a[1]), gs(scale, a[2]));
            let (psx, psy) = (gs(ptr_stride, a[1]), gs(ptr_stride, a[2]));
            let add = op.starts_with("s_add");
            if let (Some(u), None) = (ux, uy) {
                new_sym.insert(d, Tag::UserOff(u));
                if !psx.is_empty() || !sy.is_empty() {
                    new_ps.insert(d, psx.union(&sy).copied().collect());
                }
            } else if let (true, Some(u), None) = (add, uy, ux) {
                new_sym.insert(d, Tag::UserOff(u));
                if !psy.is_empty() || !sx.is_empty() {
                    new_ps.insert(d, psy.union(&sx).copied().collect());
                }
            } else if !sx.is_empty() && cy.is_some() {
                new_scale.insert(d, sx);
            } else if add && !sy.is_empty() && cx.is_some() {
                new_scale.insert(d, sy);
            }
        }
    } else if (op == "s_addc_u32" || op == "s_subb_u32")
        && a.len() >= 3
        && let Arg::S(d, _) = a[0]
    {
        if let Some(u) = user_of(src_tag(a[1])) {
            new_sym.insert(d, Tag::UserOff(u));
        } else if let (true, Some(u)) = (op == "s_addc_u32", user_of(src_tag(a[2]))) {
            new_sym.insert(d, Tag::UserOff(u));
        } else if const_of(sym, a[1]) == Some(0) && const_of(sym, a[2]) == Some(0) {
            new_sym.insert(d, Tag::Const(0));
        }
    } else if FOLD_OPS.contains(&op)
        && a.len() >= 3
        && let Arg::S(d, 1) = a[0]
        && a[1].sgpr1() == Some(d)
        && let Some(Tag::Desc(u, o) | Tag::DescMod(u, o)) = sym.get(&d).copied()
    {
        new_sym.insert(d, Tag::DescMod(u, o));
    } else if FOLD_OPS.contains(&op)
        && a.len() >= 3
        && let Arg::S(d, _) = a[0]
    {
        let (cx, cy) = (const_of(sym, a[1]), const_of(sym, a[2]));
        if let (Some(x), Some(y)) = (cx, cy) {
            new_sym.insert(d, Tag::Const(fold_scalar_alu(op, x, y).unwrap()));
        } else if op == "s_lshl_b32" && cy.is_some_and(|c| (2..=12).contains(&c)) {
            new_scale.insert(d, Strides::from([1i64 << cy.unwrap()]));
        } else if op == "s_mul_i32" {
            let c = cy.or(cx).map(|c| c as i64);
            if valid_stride(c) {
                new_scale.insert(d, Strides::from([c.unwrap()]));
            }
        }
    } else if op == "s_addk_i32" && a.len() >= 2 && dst1.is_some() && matches!(a[1], Arg::Imm(_)) {
        let d = dst1.unwrap();
        let v = a[1].signed16();
        let old = sym.get(&d).copied();
        if let Some(Tag::Const(c)) = old {
            new_sym.insert(d, Tag::Const((c as i64 + v) as u64 & m));
        } else if let Some(u) = user_of(old) {
            new_sym.insert(d, Tag::UserOff(u));
            if let Some(t) = ptr_stride.get(&d) {
                new_ps.insert(d, t.clone());
            }
        } else if let Some(t) = scale.get(&d) {
            new_scale.insert(d, t.clone());
        }
    } else if op == "s_mulk_i32" && a.len() >= 2 && dst1.is_some() && matches!(a[1], Arg::Imm(_)) {
        let d = dst1.unwrap();
        let v = a[1].signed16();
        if let Some(Tag::Const(c)) = sym.get(&d).copied() {
            new_sym.insert(
                d,
                Tag::Const(((c as i128 * v as i128) & 0xFFFF_FFFF) as u64),
            );
        } else if valid_stride(Some(v)) {
            new_scale.insert(d, Strides::from([v]));
        }
    }
    for &r in writes {
        match new_sym.get(&r) {
            Some(t) => st.sym.insert(r, *t),
            None => st.sym.remove(&r),
        };
        match new_scale.remove(&r) {
            Some(t) => st.scale.insert(r, t),
            None => st.scale.remove(&r),
        };
        match new_ps.remove(&r) {
            Some(t) => st.pstride.insert(r, t),
            None => st.pstride.remove(&r),
        };
    }
}

// Two paths' tags for one SGPR: kept when equal; the same table's descriptors at different offsets become that table's
// at a dynamic one (two slots joined, as a phi), anything else unknown
fn join_tag(a: Tag, b: Tag) -> Option<Tag> {
    match (a, b) {
        _ if a == b => Some(a),
        (
            Tag::Desc(u, _) | Tag::DescSet(u, _) | Tag::DescMod(u, _),
            Tag::Desc(v, _) | Tag::DescSet(v, _) | Tag::DescMod(v, _),
        ) if u == v => {
            let (_, mut set) = desc_offsets(Some(a))?;
            set.extend(desc_offsets(Some(b))?.1);
            if set.len() > MAX_OFFSET_SET {
                Some(Tag::DescDyn(u))
            } else {
                Some(Tag::DescSet(u, offset_set_id(&set)))
            }
        }
        (
            Tag::Desc(u, _) | Tag::DescDyn(u) | Tag::DescSet(u, _) | Tag::DescMod(u, _),
            Tag::Desc(v, _) | Tag::DescDyn(v) | Tag::DescSet(v, _) | Tag::DescMod(v, _),
        ) if u == v => Some(Tag::DescDyn(u)),
        _ => None,
    }
}

fn merge_sets(dst: &mut Scale, src: &Scale) {
    for (k, v) in src {
        dst.entry(*k).or_default().extend(v.iter().copied());
    }
}

// s_getpc_b64 / s_add_u32 / s_addc_u32 / s_setpc_b64 (or the sub forms) jumping by a constant: one branch, which
// writes no SGPR
fn far_branch(w: &[Inst], args: &mut Args) -> bool {
    let names = [w[0].name(), w[1].name(), w[2].name(), w[3].name()];
    let add = names == ["s_getpc_b64", "s_add_u32", "s_addc_u32", "s_setpc_b64"];
    if !add && names != ["s_getpc_b64", "s_sub_u32", "s_subb_u32", "s_setpc_b64"] {
        return false;
    }
    let mut ops = [[Arg::Other; 3]; 4];
    for (k, inst) in w.iter().enumerate() {
        args.fill(inst);
        for (j, x) in args.a.iter().take(3).enumerate() {
            ops[k][j] = *x;
        }
    }
    let first = |x: Arg| match x {
        Arg::S(r, _) => Some(r),
        _ => None,
    };
    let Some(r) = first(ops[0][0]) else {
        return false;
    };
    let (Arg::Imm(_), Arg::Imm(c2)) = (ops[1][2], ops[2][2]) else {
        return false;
    };
    let hi = c2 & 0xFFFF_FFFF;
    first(ops[1][0]) == Some(r)
        && first(ops[1][1]) == Some(r)
        && first(ops[2][0]) == Some(r + 1)
        && first(ops[2][1]) == Some(r + 1)
        && first(ops[3][0]) == Some(r)
        && (hi == 0 || hi == 0xFFFF_FFFF)
}

// The instructions the analysis walks per block: far branches and the VS fetch call left out
fn walked(p: &Program, vs: bool) -> Vec<Vec<usize>> {
    let mut args = Args::default();
    p.blocks
        .iter()
        .map(|b| {
            let mut out = Vec::with_capacity(b.insts.len());
            let mut i = 0;
            while i < b.insts.len() {
                if i + 4 <= b.insts.len() && far_branch(&b.insts[i..i + 4], &mut args) {
                    i += 4;
                    continue;
                }
                let name = b.insts[i].name();
                if name == "s_endpgm" {
                    break;
                }
                if !(vs && name == "s_swappc_b64") {
                    out.push(i);
                }
                i += 1;
            }
            out
        })
        .collect()
}

fn kind_priority(k: &str) -> i32 {
    match k {
        "const32" => 0,
        "ptr32_lo" => 1,
        "ptr64_lo" | "ptr64_hi" => 2,
        _ => 3,
    }
}

struct InsInfo {
    user_sgpr_reads: Vec<Value>,
    events: Events,
}

fn analyse(p: &Program, user_limit: i64, system: &[i64], vs: bool) -> InsInfo {
    let nblk = p.blocks.len();
    let walk = walked(p, vs);
    let glc = |inst: &Inst| matches!(&inst.fields, Fields::Flat { cache, .. } if cache.glc);
    let user_range: HashSet<i64> = (0..user_limit).filter(|r| !system.contains(r)).collect();
    let mut entry: Vec<Option<State>> = vec![None; nblk];
    entry[0] = Some(State {
        sym: user_range.iter().map(|&r| (r, Tag::User(r))).collect(),
        ..State::default()
    });
    let (mut args, mut reads, mut writes, mut vwrites) =
        (Args::default(), Vec::new(), Vec::new(), Vec::new());
    let mut work = vec![0usize];
    while let Some(b) = work.pop() {
        let mut st = entry[b].clone().unwrap();
        for &i in &walk[b] {
            let inst = &p.blocks[b].insts[i];
            args.fill(inst);
            effects(inst, &mut reads, &mut writes, &mut vwrites);
            step(&mut st, inst.name(), &args, &writes, &vwrites);
            st.written.extend(&writes);
        }
        for s in p.blocks[b].exit.successors() {
            let merged = match &entry[s] {
                None => st.clone(),
                Some(e) => {
                    let mut m = State {
                        written: e.written.intersection(&st.written).copied().collect(),
                        sym: e
                            .sym
                            .iter()
                            .filter_map(|(k, v)| {
                                join_tag(*v, st.sym.get(k).copied()?).map(|t| (*k, t))
                            })
                            .collect(),
                        scale: e.scale.clone(),
                        pstride: e.pstride.clone(),
                        vscale: e.vscale.clone(),
                        spill: e
                            .spill
                            .iter()
                            .filter_map(|(k, v)| {
                                join_tag(*v, st.spill.get(k).copied()?).map(|t| (*k, t))
                            })
                            .collect(),
                    };
                    merge_sets(&mut m.scale, &st.scale);
                    merge_sets(&mut m.pstride, &st.pstride);
                    merge_sets(&mut m.vscale, &st.vscale);
                    m
                }
            };
            if entry[s].as_ref() != Some(&merged) {
                entry[s] = Some(merged);
                work.push(s);
            }
        }
    }
    let mut rbw: BTreeSet<i64> = BTreeSet::new();
    let mut ev = Events::default();
    for b in 0..nblk {
        let Some(e) = &entry[b] else { continue };
        let mut st = e.clone();
        for &i in &walk[b] {
            let inst = &p.blocks[b].insts[i];
            args.fill(inst);
            effects(inst, &mut reads, &mut writes, &mut vwrites);
            for r in &reads {
                if user_range.contains(r) && !st.written.contains(r) {
                    rbw.insert(*r);
                }
            }
            let image = match &inst.fields {
                Fields::Image { dim, a16, d16, .. } => Some(ImageUse {
                    dim: *dim,
                    a16: *a16,
                    d16: *d16,
                }),
                _ => None,
            };
            record(&mut ev, &st, inst.name(), &args, glc(inst), image);
            step(&mut st, inst.name(), &args, &writes, &vwrites);
            st.written.extend(&writes);
        }
    }
    let mut kinds: HashMap<i64, &str> = rbw.iter().map(|&r| (r, "const32")).collect();
    let mut pairs: HashMap<i64, (i64, i64)> = HashMap::default();
    let promote = |kinds: &mut HashMap<i64, &str>, r: i64, k: &'static str| {
        if let Some(old) = kinds.get(&r)
            && kind_priority(k) > kind_priority(old)
        {
            kinds.insert(r, k);
        }
    };
    for &(lo, hi) in &ev.ptr64 {
        if kinds.contains_key(&lo) && kinds.contains_key(&hi) {
            promote(&mut kinds, lo, "ptr64_lo");
            promote(&mut kinds, hi, "ptr64_hi");
            pairs.insert(lo, (lo, hi));
            pairs.insert(hi, (lo, hi));
        }
    }
    for &lo in &ev.ptr64_lo_only {
        promote(&mut kinds, lo, "ptr64_lo");
    }
    for &lo in &ev.ptr32_lo {
        promote(&mut kinds, lo, "ptr32_lo");
    }
    for (k, set) in [
        ("vsharp", &ev.vsharp),
        ("tsharp", &ev.tsharp),
        ("ssharp", &ev.ssharp),
    ] {
        for &r in set {
            promote(&mut kinds, r, k);
        }
    }
    let user_sgpr_reads = rbw
        .iter()
        .map(|&r| {
            let kind = kinds[&r];
            let mut row = json!({"sgpr": r, "kind": kind});
            if let Some(&(lo, hi)) = pairs.get(&r)
                && (kind == "ptr64_lo" || kind == "ptr64_hi")
            {
                row["pair"] = json!([lo, hi]);
            }
            row
        })
        .collect();
    InsInfo {
        user_sgpr_reads,
        events: ev,
    }
}

fn u32_at(d: &[u8], o: usize) -> Option<u32> {
    d.get(o..o + 4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
}

// The ISG1 input signature and the SFI0 (resource, sampler) heap-indexing flags of a DXBC container
fn read_dxbc(data: &[u8]) -> (Option<Value>, Option<(bool, bool)>) {
    if data.len() < 32 || &data[..4] != b"DXBC" {
        return (None, None);
    }
    let cnt = u32_at(data, 28).unwrap() as usize;
    if 32 + 4 * cnt > data.len() {
        return (None, None);
    }
    let mut parts: HashMap<[u8; 4], &[u8]> = HashMap::default();
    for k in 0..cnt {
        let off = u32_at(data, 32 + 4 * k).unwrap() as usize;
        if off + 8 > data.len() {
            continue;
        }
        let four: [u8; 4] = data[off..off + 4].try_into().unwrap();
        let plen = u32_at(data, off + 4).unwrap() as usize;
        if off + 8 + plen <= data.len() {
            parts.insert(four, &data[off + 8..off + 8 + plen]);
        }
    }
    let sig = parts.get(b"ISG1").and_then(|p| input_signature(p));
    let sfi = parts.get(b"SFI0").filter(|p| p.len() >= 8).map(|p| {
        let f = u64::from_le_bytes(p[..8].try_into().unwrap());
        (f & (1 << 25) != 0, f & (1 << 26) != 0)
    });
    (sig, sfi)
}

fn input_signature(p: &[u8]) -> Option<Value> {
    if p.len() < 8 {
        return None;
    }
    let (ecnt, eo) = (u32_at(p, 0)? as usize, u32_at(p, 4)? as usize);
    let strings = eo + 32 * ecnt;
    if !(8 <= eo && strings <= p.len()) {
        return None;
    }
    let mut elems = Vec::new();
    for i in 0..ecnt {
        let base = eo + 32 * i;
        let w = |k: usize| u32_at(p, base + 4 * k).unwrap();
        let (noff, sidx, sysv, ctype, reg) = (w(1) as usize, w(2), w(3), w(4), w(5));
        let (mask, rw) = (p[base + 24], p[base + 25]);
        if !(strings <= noff && noff < p.len()) {
            break;
        }
        let Some(end) = p[noff..].iter().position(|&b| b == 0).map(|e| e + noff) else {
            break;
        };
        if end <= noff {
            break;
        }
        let semantic: String = p[noff..end]
            .iter()
            .map(|&b| if b < 0x80 { b as char } else { '\u{FFFD}' })
            .collect();
        let ct = match ctype {
            1 => json!("uint"),
            2 => json!("sint"),
            3 => json!("float"),
            c => json!(c.to_string()),
        };
        elems.push(json!({
            "semantic": semantic,
            "semantic_index": sidx,
            "register": reg,
            "mask": mask,
            "rw_mask": rw,
            "system_value": sysv,
            "component_type": ct,
        }));
    }
    (!elems.is_empty() && elems.len() == ecnt).then(|| Value::Array(elems))
}

fn sha_file(p: &Path) -> Option<String> {
    if !p.is_file() {
        return None;
    }
    let d = std::fs::read(p).ok()?;
    Some(
        Sha256::digest(&d)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
    )
}

/// The index fields from the program and the files next to its listing: blob hashes, the input signature, the
/// user SGPRs it reads and as what, descriptor strides, table extents and literal samplers
pub fn collect(path: &str, src: &Source, p: &Program) -> Map<String, Value> {
    let mut meta = Map::new();
    let real = std::fs::canonicalize(path).unwrap_or_else(|_| path.into());
    let root = real
        .parent()
        .and_then(Path::parent)
        .unwrap_or(Path::new(""));
    let name = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(path);
    if let Some(d) = sha_file(&root.join("fssm").join(format!("{name}.fssm"))) {
        meta.insert("fssm_sha256".into(), json!(d));
    } else if let Some(d) = sha_file(&root.join("fspx").join(format!("{name}.code"))) {
        meta.insert("fspx_code_sha256".into(), json!(d));
        if let Some(s) = sha_file(&root.join("fspx").join(format!("{name}.state"))) {
            meta.insert("fspx_state_sha256".into(), json!(s));
        }
    }
    let dxbc = root.join(format!("{name}.dxbc"));
    let (sig, sfi) = match std::fs::read(&dxbc) {
        Ok(d) if dxbc.is_file() => read_dxbc(&d),
        _ => (None, None),
    };
    if let Some(s) = sig {
        meta.insert("input_signature".into(), s);
    }
    let user_limit = src
        .cs
        .as_ref()
        .map_or(USER_SGPRS, |c| i64::from(c.user_sgprs));
    let system: &[i64] = if src.stage == "ms" || src.stage == "gs" {
        &[3]
    } else {
        &[]
    };
    let info = analyse(p, user_limit, system, src.stage == "vs");
    let ev = info.events;
    // Both lists name push-block slots, which for a mesh shader are its SGPRs moved down (front::user_push_slot)
    let mesh = src.stage == "ms";
    let slot = |r: i64| i64::from(crate::front::user_push_slot(mesh, r as u32));
    if !info.user_sgpr_reads.is_empty() {
        let mut reads = info.user_sgpr_reads;
        for row in &mut reads {
            if let Some(r) = row["sgpr"].as_i64() {
                row["sgpr"] = json!(slot(r));
            }
            if let Some(pair) = row.get("pair").and_then(|p| p.as_array()).cloned() {
                row["pair"] = json!(
                    pair.iter()
                        .filter_map(|v| v.as_i64())
                        .map(slot)
                        .collect::<Vec<_>>()
                );
            }
        }
        meta.insert("user_sgpr_reads".into(), Value::Array(reads));
    }
    if !ev.strides.is_empty() {
        meta.insert("descriptor_strides".into(), json!(ev.strides));
    }
    // Always written, so an empty list (no table read) is told from an index made before the field existed; the
    // runtime sizes its per-submit table copy from it (d3d12_xs_device.cpp table_count)
    let extents: Vec<Value> = ev
        .table_extent
        .iter()
        .map(|(&r, &v)| match v {
            Some(b) => json!({"sgpr": slot(r), "bytes": b}),
            None => json!({"sgpr": slot(r), "dynamic": true}),
        })
        .collect();
    meta.insert("table_extents".into(), Value::Array(extents));
    // Always written as well: which table descriptors are buffers the shader uses (the runtime's table buffer scan)
    let buffers: Vec<Value> = ev
        .table_buffers
        .iter()
        .map(|(&r, v)| match v {
            Some(o) => json!({"sgpr": slot(r), "offsets": o}),
            None => json!({"sgpr": slot(r), "dynamic": true}),
        })
        .collect();
    meta.insert("table_buffers".into(), Value::Array(buffers));
    meta.insert(
        "table_buffers_complete".into(),
        json!(!ev.table_buffers_incomplete),
    );
    // Every table slot's use, and the loaded dwords no descriptor or pointer use covers (data), for building a
    // dispatch's inputs without a capture (docs/oracle_diff.md, "Capture-free mode")
    let mut slots: Vec<Value> = Vec::new();
    let mut covered: BTreeMap<i64, BTreeSet<u64>> = BTreeMap::new();
    for (&(r, o), s) in &ev.table_slots {
        let mut row =
            json!({"sgpr": slot(r), "offset": o, "kind": s.kind, "dwords": s.dwords, "ops": s.ops});
        if !s.dims.is_empty() {
            row["dims"] = json!(s.dims);
        }
        if s.d16 {
            row["d16"] = json!(true);
        }
        if s.a16 {
            row["a16"] = json!(true);
        }
        if s.conflict {
            row["conflict"] = json!(true);
        }
        slots.push(row);
        let c = covered.entry(r).or_default();
        for i in 0..s.dwords {
            c.insert(o + 4 * i);
        }
    }
    for (&r, loaded) in &ev.table_dwords {
        let data: Vec<u64> = loaded
            .iter()
            .copied()
            .filter(|o| !covered.get(&r).is_some_and(|c| c.contains(o)))
            .collect();
        if !data.is_empty() {
            slots.push(json!({"sgpr": slot(r), "kind": "data", "offsets": data}));
        }
    }
    for (&r, kinds) in &ev.table_dynamic {
        slots.push(json!({"sgpr": slot(r), "kind": "dynamic", "kinds": kinds}));
    }
    meta.insert("table_slots".into(), Value::Array(slots));
    if !ev.literal_samplers.is_empty() {
        meta.insert("literal_samplers".into(), json!(ev.literal_samplers));
    }
    if sfi.is_some() || ev.table_loads || ev.truncates_high {
        let mut d = json!({
            "table_loads": ev.table_loads,
            "truncates_table_ptr_high": ev.truncates_high,
        });
        if let Some((r, s)) = sfi {
            d["resource_heap_directly_indexed"] = json!(r);
            d["sampler_heap_directly_indexed"] = json!(s);
        }
        meta.insert("descriptor_access".into(), d);
    }
    meta
}
