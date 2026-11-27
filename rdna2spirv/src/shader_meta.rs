//! Build-time metadata for the index (`tools/shader_meta.py`): user-SGPR roles, descriptor strides, literal
//! samplers, the ISG1 input signature, SFI0 heap-indexing flags and the blob hashes.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use sha2::{Digest, Sha256};

use crate::ir::{Insn, Operand, RegItem, Val};
use crate::prelude::root_of;
use crate::pystr::Json;
use crate::spirv::pynum::pack;

const NO_SGPR_DST: &[&str] = &[
    "exp",
    "s_cmp_",
    "s_cmpk_",
    "s_bitcmp",
    "s_set",
    "s_rfe",
    "s_sendmsg",
    "s_branch",
    "s_cbranch",
    "s_endpgm",
    "s_waitcnt",
    "s_nop",
    "s_sleep",
    "s_barrier",
    "s_clause",
    "s_delay_alu",
    "s_setprio",
    "s_inst_prefetch",
    "s_dcache_",
    "s_icache_",
    "s_store_",
    "s_buffer_store_",
    "buffer_store",
    "buffer_atomic",
    "global_store",
    "global_atomic",
    "flat_store",
    "flat_atomic",
    "tbuffer_store",
    "image_store",
    "image_atomic",
    "ds_write",
];
const SGPR_RMW: &[&str] = &[
    "s_addk_i32",
    "s_mulk_i32",
    "s_cmovk_i32",
    "s_cmov_b32",
    "s_cmov_b64",
    "s_bitset0_b32",
    "s_bitset1_b32",
    "s_bitset0_b64",
    "s_bitset1_b64",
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

/// shader_meta's own `base_op` (no `_e64_dpp` handling).
fn base_op(op: &str) -> &str {
    for s in ["_e32", "_e64", "_sdwa", "_dpp"] {
        if let Some(b) = op.strip_suffix(s) {
            return b;
        }
    }
    op
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Tag {
    User(i64),
    UserOff(i64),
    Const(u64),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Slot {
    Num(i64),
    Name(String),
}

type Strides = BTreeSet<i64>;
type Sym = HashMap<i64, Tag>;
type Scale = HashMap<i64, Strides>;

fn n1(a: &Operand) -> bool {
    a.nn() == 1
}

fn imm_u32(a: &Operand) -> Option<u64> {
    let mut v = match (a.k.as_str(), &a.v) {
        ("imm", Some(Val::Int(v))) => (*v & 0xFFFF_FFFF) as u64,
        ("imm", Some(Val::Float(f))) => (*f as i128 & 0xFFFF_FFFF) as u64,
        ("fimm", Some(Val::Float(f))) => pack(*f, 32)?,
        ("fimm", Some(Val::Int(i))) => pack(*i as f64, 32)?,
        _ => return None,
    };
    if a.abs == Some(true) {
        v &= 0x7FFF_FFFF;
    }
    if a.neg == Some(true) {
        v ^= 0x8000_0000;
    }
    Some(v)
}

fn sgpr_regs(a: &Operand) -> Vec<i64> {
    match a.k.as_str() {
        "sgpr" => (a.r1()..a.r1() + a.nn()).collect(),
        "slist" => match &a.r {
            Some(crate::ir::Reg::List(l)) => l
                .iter()
                .filter_map(|i| match i {
                    RegItem::Num(n) => Some(*n),
                    RegItem::Name(_) => None,
                })
                .collect(),
            _ => vec![],
        },
        _ => vec![],
    }
}

fn sgpr_slots(a: &Operand, n: usize, exact: bool) -> Option<Vec<Slot>> {
    match a.k.as_str() {
        "sgpr" => {
            let c = a.nn() as usize;
            if (exact && c == n) || (!exact && c >= n) {
                return Some((a.r1()..a.r1() + n as i64).map(Slot::Num).collect());
            }
        }
        "slist" => {
            if let Some(crate::ir::Reg::List(items)) = &a.r {
                if (exact && items.len() == n) || (!exact && items.len() >= n) {
                    return Some(
                        items[..n]
                            .iter()
                            .map(|i| match i {
                                RegItem::Num(x) => Slot::Num(*x),
                                RegItem::Name(s) => Slot::Name(s.clone()),
                            })
                            .collect(),
                    );
                }
            }
        }
        _ => {}
    }
    None
}

fn slot_tag(sym: &Sym, s: &Slot) -> Option<Tag> {
    match s {
        Slot::Num(r) => sym.get(r).copied(),
        Slot::Name(_) => None,
    }
}

fn user_of(t: Option<Tag>) -> Option<i64> {
    match t {
        Some(Tag::User(r) | Tag::UserOff(r)) => Some(r),
        _ => None,
    }
}

fn const_of(sym: &Sym, a: &Operand) -> Option<u64> {
    if let Some(v) = imm_u32(a) {
        return Some(v);
    }
    if a.k == "sgpr" && n1(a) {
        if let Some(Tag::Const(c)) = sym.get(&a.r1()) {
            return Some(*c);
        }
    }
    if a.k == "special" && a.t.as_deref() == Some("null") {
        return Some(0);
    }
    None
}

fn split_operands(ins: &Insn) -> (Vec<i64>, Vec<i64>) {
    let op = base_op(&ins.op);
    let a = &ins.args;
    let all = |xs: &[Operand]| xs.iter().flat_map(sgpr_regs).collect::<Vec<_>>();
    if a.is_empty() {
        return (vec![], vec![]);
    }
    if starts_any(op, NO_SGPR_DST) {
        return (all(a), vec![]);
    }
    if op.starts_with("v_cmpx_") || op.starts_with("v_cmp_") {
        if a.len() <= 2 {
            return (all(a), vec![]);
        }
        return (all(&a[1..]), sgpr_regs(&a[0]));
    }
    if SGPR_RMW.contains(&op) {
        return (all(a), sgpr_regs(&a[0]));
    }
    if (op.starts_with("v_") && op.contains("_co_"))
        || [
            "v_mad_u64_u32",
            "v_mad_i64_i32",
            "v_div_scale_f32",
            "v_div_scale_f64",
        ]
        .contains(&op)
    {
        let mut w = sgpr_regs(&a[0]);
        if a.len() > 1 {
            w.extend(sgpr_regs(&a[1]));
        }
        return (if a.len() > 2 { all(&a[2..]) } else { vec![] }, w);
    }
    (all(&a[1..]), sgpr_regs(&a[0]))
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
        "s_ashr_i32" => {
            let s = if x & 0x8000_0000 != 0 {
                x as i64 - 0x1_0000_0000
            } else {
                x as i64
            };
            ((s >> (y & 31)) as u64) & m
        }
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
    ptr64: HashSet<(i64, i64)>,
    ptr64_lo_only: HashSet<i64>,
    ptr32_lo: HashSet<i64>,
    vsharp: HashSet<i64>,
    tsharp: HashSet<i64>,
    ssharp: HashSet<i64>,
    strides: BTreeSet<i64>,
    literal_samplers: BTreeSet<Vec<u64>>,
    table_loads: bool,
    truncates_high: bool,
    /// User SGPR -> bytes read of the table it points at, None when an offset is known only at run time
    table_extent: BTreeMap<i64, Option<u64>>,
}

/// `_record_table_extent`: how far a scalar load reads into the table a user SGPR points at, the byte past its last
/// dword when the pointer is the user SGPR itself and the offset a constant, else dynamic
fn record_table_extent(ev: &mut Events, sym: &Sym, slots: &[Slot], op: &str, ins: &Insn) {
    let tag = slot_tag(sym, &slots[0]);
    let Some(u) = user_of(tag) else {
        return;
    };
    if matches!(tag, Some(Tag::UserOff(_))) || ev.table_extent.get(&u) == Some(&None) {
        ev.table_extent.insert(u, None);
        return;
    }
    let a = &ins.args;
    let mut off = if a.len() >= 3 {
        const_of(sym, &a[2])
    } else {
        Some(0)
    };
    for m in &ins.mods {
        if let Some(v) = m.strip_prefix("offset:") {
            let extra = v.strip_prefix("0x").map_or_else(
                || v.parse::<i64>().ok(),
                |h| i64::from_str_radix(h, 16).ok(),
            );
            off = match (off, extra) {
                (Some(o), Some(e)) => Some(o.wrapping_add(e as u64)),
                _ => None,
            };
        }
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
        ev.table_extent.insert(u, None);
        return;
    };
    let end = (off & 0xFFFFF) + 4 * width;
    let e = ev.table_extent.entry(u).or_insert(Some(0));
    *e = e.map(|x| x.max(end));
}

fn record_ptr_pair(ev: &mut Events, sym: &Sym, slots: &[Slot], desc: bool) {
    let (lo_t, hi_t) = (slot_tag(sym, &slots[0]), slot_tag(sym, &slots[1]));
    let (u_lo, u_hi) = (user_of(lo_t), user_of(hi_t));
    if let (Some(lo), Some(hi)) = (u_lo, u_hi) {
        ev.ptr64.insert((lo, hi));
    } else if let (Some(lo), Some(Tag::Const(0))) = (u_lo, hi_t) {
        ev.ptr32_lo.insert(lo);
        ev.truncates_high = true;
    } else if let Some(lo) = u_lo {
        ev.ptr64_lo_only.insert(lo);
    } else {
        return;
    }
    if desc {
        ev.table_loads = true;
    }
}

fn get_set(m: &Scale, r: i64) -> Strides {
    m.get(&r).cloned().unwrap_or_default()
}

fn signed16(v: &Operand) -> i64 {
    let v = match v.v {
        Some(Val::Int(i)) => (i & 0xFFFF) as i64,
        _ => 0,
    };
    if v & 0x8000 != 0 { v - 0x10000 } else { v }
}

fn step_state(
    sym: &mut Sym,
    scale: &mut Scale,
    ptr_stride: &mut Scale,
    vscale: &mut Scale,
    ins: &Insn,
    mut events: Option<&mut Events>,
) {
    let op = base_op(&ins.op);
    let a = &ins.args;
    if a.is_empty() {
        return;
    }
    if let Some(ev) = events.as_deref_mut() {
        let users = |sym: &Sym, slots: &[Slot]| -> Option<Vec<i64>> {
            slots
                .iter()
                .map(|s| match slot_tag(sym, s) {
                    Some(Tag::User(r)) => Some(r),
                    _ => None,
                })
                .collect()
        };
        if (op.starts_with("s_load_dword") || op.starts_with("s_store_dword")) && a.len() >= 2 {
            if let Some(slots) = sgpr_slots(&a[1], 2, true) {
                let desc = ["s_load_dwordx4", "s_load_dwordx8", "s_load_dwordx16"].contains(&op);
                record_ptr_pair(ev, sym, &slots, desc);
                if op.starts_with("s_load_dword") {
                    record_table_extent(ev, sym, &slots, op, ins);
                }
                if desc {
                    if let Slot::Num(r) = slots[0] {
                        ev.strides.extend(get_set(ptr_stride, r));
                    }
                    if a.len() >= 3 && a[2].k == "sgpr" && n1(&a[2]) {
                        ev.strides.extend(get_set(scale, a[2].r1()));
                    }
                }
            }
        } else if (op.starts_with("s_buffer_load_dword") || op.starts_with("s_buffer_store_dword"))
            && a.len() >= 2
        {
            if let Some(slots) = sgpr_slots(&a[1], 4, true) {
                if let Some(us) = users(sym, &slots) {
                    ev.vsharp.extend(us);
                }
                if [
                    "s_buffer_load_dwordx4",
                    "s_buffer_load_dwordx8",
                    "s_buffer_load_dwordx16",
                ]
                .contains(&op)
                    && a.len() >= 3
                    && a[2].k == "sgpr"
                    && n1(&a[2])
                {
                    ev.strides.extend(get_set(scale, a[2].r1()));
                }
            }
        } else if (op.starts_with("global_load") || op.starts_with("global_store")) && a.len() >= 3
        {
            if let Some(slots) = sgpr_slots(&a[2], 2, true) {
                record_ptr_pair(ev, sym, &slots, false);
            }
        } else if op.starts_with("global_atomic_") {
            let idx = if ins.mods.iter().any(|m| m == "glc") {
                3
            } else {
                2
            };
            if a.len() > idx {
                if let Some(slots) = sgpr_slots(&a[idx], 2, true) {
                    record_ptr_pair(ev, sym, &slots, false);
                }
            }
        } else if starts_any(
            op,
            &["buffer_load", "buffer_store", "buffer_atomic", "tbuffer_"],
        ) && a.len() >= 3
        {
            if let Some(slots) = sgpr_slots(&a[2], 4, true) {
                if let Some(us) = users(sym, &slots) {
                    ev.vsharp.extend(us);
                }
            }
        } else if op.starts_with("image_") && a.len() >= 3 {
            if let Some(slots) = sgpr_slots(&a[2], 8, false) {
                if let Some(us) = users(sym, &slots) {
                    ev.tsharp.extend(us);
                }
            }
            if starts_any(op, SAMPLER_IMAGE_OPS) && a.len() >= 4 {
                if let Some(s_slots) = sgpr_slots(&a[3], 4, false) {
                    let tags: Vec<Option<Tag>> = s_slots.iter().map(|s| slot_tag(sym, s)).collect();
                    if tags.iter().all(|t| matches!(t, Some(Tag::Const(_)))) {
                        ev.literal_samplers.insert(
                            tags.iter()
                                .map(|t| match t {
                                    Some(Tag::Const(c)) => *c,
                                    _ => 0,
                                })
                                .collect(),
                        );
                    } else if let Some(us) = users(sym, &s_slots) {
                        ev.ssharp.extend(us);
                    }
                }
            }
        }
    }
    if a[0].k == "vgpr" && !starts_any(op, NO_SGPR_DST) && !op.starts_with("v_cmp") {
        let (vd, vn) = (a[0].r1(), a[0].nn());
        let mut new_vs = Strides::new();
        if vn == 1 {
            if op == "v_lshlrev_b32" && a.len() >= 3 {
                if let Some(sh) = imm_u32(&a[1]) {
                    if (2..=12).contains(&sh) {
                        new_vs.insert(1 << sh);
                    }
                }
            } else if ["v_mul_lo_u32", "v_mul_u32_u24", "v_mul_i32_i24"].contains(&op)
                && a.len() >= 3
            {
                let (c1, c2) = (imm_u32(&a[1]), imm_u32(&a[2]));
                let c = if c1.is_none() { c2 } else { c1 }.map(|c| c as i64);
                if valid_stride(c) {
                    new_vs.insert(c.unwrap());
                }
            } else if op == "v_mov_b32" && a.len() >= 2 && a[1].k == "vgpr" && n1(&a[1]) {
                new_vs = get_set(vscale, a[1].r1());
            } else if op == "v_add_nc_u32" && a.len() >= 3 {
                if a[1].k == "vgpr" && imm_u32(&a[2]).is_some() {
                    new_vs = get_set(vscale, a[1].r1());
                } else if a[2].k == "vgpr" && imm_u32(&a[1]).is_some() {
                    new_vs = get_set(vscale, a[2].r1());
                }
            }
        }
        for r in vd..vd + vn {
            if r == vd && !new_vs.is_empty() {
                vscale.insert(r, new_vs.clone());
            } else {
                vscale.remove(&r);
            }
        }
    }
    let (_, writes) = split_operands(ins);
    if writes.is_empty() {
        return;
    }
    let mut new_sym: HashMap<i64, Tag> = HashMap::new();
    let mut new_scale: Scale = HashMap::new();
    let mut new_ps: Scale = HashMap::new();
    let sg1 = |x: &Operand| x.k == "sgpr" && n1(x);
    let m = 0xFFFF_FFFFu64;
    if op == "s_mov_b32" && a.len() >= 2 && sg1(&a[0]) {
        let d = a[0].r1();
        if let Some(c) = const_of(sym, &a[1]) {
            new_sym.insert(d, Tag::Const(c));
        } else if sg1(&a[1]) {
            let s = a[1].r1();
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
    } else if op == "s_brev_b32" && a.len() >= 2 && sg1(&a[0]) {
        if let Some(c) = const_of(sym, &a[1]) {
            new_sym.insert(a[0].r1(), Tag::Const(u64::from((c as u32).reverse_bits())));
        }
    } else if op == "s_movk_i32" && a.len() >= 2 && sg1(&a[0]) && a[1].k == "imm" {
        new_sym.insert(a[0].r1(), Tag::Const((signed16(&a[1]) as u64) & m));
    } else if op == "s_mov_b64" && a.len() >= 2 && a[0].k == "sgpr" && a[0].n == Some(2) {
        let d = a[0].r1();
        if a[1].k == "imm" {
            let v = match a[1].v {
                Some(Val::Int(i)) => (i & 0xFFFF_FFFF_FFFF_FFFF) as u64,
                _ => 0,
            };
            new_sym.insert(d, Tag::Const(v & m));
            new_sym.insert(d + 1, Tag::Const((v >> 32) & m));
        } else if a[1].k == "sgpr" && a[1].n == Some(2) {
            let s = a[1].r1();
            for i in 0..2 {
                if let Some(t) = sym.get(&(s + i)) {
                    new_sym.insert(d + i, *t);
                }
                if let Some(t) = ptr_stride.get(&(s + i)) {
                    new_ps.insert(d + i, t.clone());
                }
            }
        }
    } else if op == "s_not_b32" && a.len() >= 2 && sg1(&a[0]) {
        if let Some(c) = const_of(sym, &a[1]) {
            new_sym.insert(a[0].r1(), Tag::Const(!c & m));
        }
    } else if op == "s_abs_i32" && a.len() >= 2 && sg1(&a[0]) {
        if let Some(c) = const_of(sym, &a[1]) {
            let s = if c & 0x8000_0000 != 0 {
                c as i64 - 0x1_0000_0000
            } else {
                c as i64
            };
            new_sym.insert(a[0].r1(), Tag::Const(s.unsigned_abs() & m));
        }
    } else if op == "v_readfirstlane_b32" && a.len() >= 2 && sg1(&a[0]) {
        if a[1].k == "vgpr" && n1(&a[1]) {
            if let Some(t) = vscale.get(&a[1].r1()) {
                new_scale.insert(a[0].r1(), t.clone());
            }
        }
    } else if let (Some(sh), true) = (
        match op {
            "s_lshl1_add_u32" => Some(1),
            "s_lshl2_add_u32" => Some(2),
            "s_lshl3_add_u32" => Some(3),
            "s_lshl4_add_u32" => Some(4),
            _ => None,
        },
        a.len() >= 3 && sg1(&a[0]),
    ) {
        let d = a[0].r1();
        let stride = 1i64 << sh;
        let base_tag = if sg1(&a[2]) {
            sym.get(&a[2].r1()).copied()
        } else {
            None
        };
        if let Some(u) = user_of(base_tag) {
            new_sym.insert(d, Tag::UserOff(u));
            if valid_stride(Some(stride)) {
                let mut s = get_set(ptr_stride, a[2].r1());
                s.insert(stride);
                new_ps.insert(d, s);
            }
        } else if let (Some(cx), Some(cy)) = (const_of(sym, &a[1]), const_of(sym, &a[2])) {
            new_sym.insert(d, Tag::Const(((cx << sh) + cy) & m));
        }
    } else if ["s_add_u32", "s_add_i32", "s_sub_u32", "s_sub_i32"].contains(&op)
        && a.len() >= 3
        && a[0].k == "sgpr"
    {
        let d = a[0].r1();
        let (cx, cy) = (const_of(sym, &a[1]), const_of(sym, &a[2]));
        if let (Some(x), Some(y)) = (cx, cy) {
            new_sym.insert(d, Tag::Const(fold_scalar_alu(op, x, y).unwrap()));
        } else {
            let tx = if sg1(&a[1]) {
                sym.get(&a[1].r1()).copied()
            } else {
                None
            };
            let ty = if sg1(&a[2]) {
                sym.get(&a[2].r1()).copied()
            } else {
                None
            };
            let (ux, uy) = (user_of(tx), user_of(ty));
            let gs = |mm: &Scale, x: &Operand| {
                if x.k == "sgpr" {
                    get_set(mm, x.r1())
                } else {
                    Strides::new()
                }
            };
            let (sx, sy) = (gs(scale, &a[1]), gs(scale, &a[2]));
            let (psx, psy) = (gs(ptr_stride, &a[1]), gs(ptr_stride, &a[2]));
            if ux.is_some() && uy.is_none() {
                new_sym.insert(d, Tag::UserOff(ux.unwrap()));
                if !psx.is_empty() || !sy.is_empty() {
                    new_ps.insert(d, psx.union(&sy).copied().collect());
                }
            } else if op.starts_with("s_add") && uy.is_some() && ux.is_none() {
                new_sym.insert(d, Tag::UserOff(uy.unwrap()));
                if !psy.is_empty() || !sx.is_empty() {
                    new_ps.insert(d, psy.union(&sx).copied().collect());
                }
            } else if !sx.is_empty() && cy.is_some() {
                new_scale.insert(d, sx);
            } else if op.starts_with("s_add") && !sy.is_empty() && cx.is_some() {
                new_scale.insert(d, sy);
            }
        }
    } else if (op == "s_addc_u32" || op == "s_subb_u32") && a.len() >= 3 && a[0].k == "sgpr" {
        let d = a[0].r1();
        let tx = if sg1(&a[1]) {
            sym.get(&a[1].r1()).copied()
        } else {
            None
        };
        let ty = if sg1(&a[2]) {
            sym.get(&a[2].r1()).copied()
        } else {
            None
        };
        if let Some(u) = user_of(tx) {
            new_sym.insert(d, Tag::UserOff(u));
        } else if let (true, Some(u)) = (op == "s_addc_u32", user_of(ty)) {
            new_sym.insert(d, Tag::UserOff(u));
        } else if const_of(sym, &a[1]) == Some(0) && const_of(sym, &a[2]) == Some(0) {
            new_sym.insert(d, Tag::Const(0));
        }
    } else if FOLD_OPS.contains(&op) && a.len() >= 3 && a[0].k == "sgpr" {
        let d = a[0].r1();
        let (cx, cy) = (const_of(sym, &a[1]), const_of(sym, &a[2]));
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
    } else if op == "s_addk_i32" && a.len() >= 2 && sg1(&a[0]) && a[1].k == "imm" {
        let d = a[0].r1();
        let v = signed16(&a[1]);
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
    } else if op == "s_mulk_i32" && a.len() >= 2 && sg1(&a[0]) && a[1].k == "imm" {
        let d = a[0].r1();
        let v = signed16(&a[1]);
        if let Some(Tag::Const(c)) = sym.get(&d).copied() {
            new_sym.insert(
                d,
                Tag::Const(((c as i128 * v as i128) & 0xFFFF_FFFF) as u64),
            );
        } else if valid_stride(Some(v)) {
            new_scale.insert(d, Strides::from([v]));
        }
    }
    for r in writes {
        match new_sym.get(&r) {
            Some(t) => sym.insert(r, *t),
            None => sym.remove(&r),
        };
        match new_scale.get(&r) {
            Some(t) => scale.insert(r, t.clone()),
            None => scale.remove(&r),
        };
        match new_ps.get(&r) {
            Some(t) => ptr_stride.insert(r, t.clone()),
            None => ptr_stride.remove(&r),
        };
    }
}

#[derive(Clone, PartialEq)]
struct State {
    written: BTreeSet<i64>,
    sym: Sym,
    scale: Scale,
    pstride: Scale,
    vscale: Scale,
}

fn merge_sets(dst: &Scale, src: &Scale) -> Scale {
    let mut out = dst.clone();
    for (k, v) in src {
        out.entry(*k)
            .and_modify(|e| e.extend(v.iter().copied()))
            .or_insert_with(|| v.clone());
    }
    out
}

fn kind_priority(k: &str) -> i32 {
    match k {
        "const32" => 0,
        "ptr32_lo" => 1,
        "ptr64_lo" | "ptr64_hi" => 2,
        _ => 3,
    }
}

pub struct InsInfo {
    pub user_sgpr_reads: Vec<Json>,
    pub descriptor_strides: Vec<i64>,
    pub literal_samplers: Vec<Vec<u64>>,
    pub table_loads: bool,
    pub truncates_high: bool,
    pub table_extent: BTreeMap<i64, Option<u64>>,
}

/// `analyse_instructions`.
pub fn analyse_instructions(
    blocks: &[Vec<Insn>],
    succ: &[Vec<usize>],
    user_limit: i64,
    system: &[i64],
) -> InsInfo {
    let nblk = blocks.len();
    if nblk == 0 {
        return InsInfo {
            user_sgpr_reads: vec![],
            descriptor_strides: vec![],
            literal_samplers: vec![],
            table_loads: false,
            truncates_high: false,
            table_extent: BTreeMap::new(),
        };
    }
    let user_range: HashSet<i64> = (0..user_limit).filter(|r| !system.contains(r)).collect();
    let mut entry: Vec<Option<State>> = vec![None; nblk];
    entry[0] = Some(State {
        written: BTreeSet::new(),
        sym: user_range.iter().map(|&r| (r, Tag::User(r))).collect(),
        scale: HashMap::new(),
        pstride: HashMap::new(),
        vscale: HashMap::new(),
    });
    let mut work = vec![0usize];
    while let Some(b) = work.pop() {
        let mut st = entry[b].clone().unwrap();
        for ins in &blocks[b] {
            if base_op(&ins.op) == "s_endpgm" {
                break;
            }
            let (_, writes) = split_operands(ins);
            step_state(
                &mut st.sym,
                &mut st.scale,
                &mut st.pstride,
                &mut st.vscale,
                ins,
                None,
            );
            st.written.extend(writes);
        }
        for &s in &succ[b] {
            let merged = match &entry[s] {
                None => st.clone(),
                Some(e) => State {
                    written: e.written.intersection(&st.written).copied().collect(),
                    sym: e
                        .sym
                        .iter()
                        .filter(|(k, v)| st.sym.get(k) == Some(v))
                        .map(|(k, v)| (*k, *v))
                        .collect(),
                    scale: merge_sets(&e.scale, &st.scale),
                    pstride: merge_sets(&e.pstride, &st.pstride),
                    vscale: merge_sets(&e.vscale, &st.vscale),
                },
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
        for ins in &blocks[b] {
            if base_op(&ins.op) == "s_endpgm" {
                break;
            }
            let (reads, writes) = split_operands(ins);
            for r in reads {
                if user_range.contains(&r) && !st.written.contains(&r) {
                    rbw.insert(r);
                }
            }
            step_state(
                &mut st.sym,
                &mut st.scale,
                &mut st.pstride,
                &mut st.vscale,
                ins,
                Some(&mut ev),
            );
            st.written.extend(writes);
        }
    }
    let mut kinds: HashMap<i64, &str> = rbw.iter().map(|&r| (r, "const32")).collect();
    let mut pairs: HashMap<i64, (i64, i64)> = HashMap::new();
    let promote = |kinds: &mut HashMap<i64, &str>, r: i64, k: &'static str| {
        if let Some(old) = kinds.get(&r) {
            if kind_priority(k) > kind_priority(old) {
                kinds.insert(r, k);
            }
        }
    };
    let mut p64: Vec<(i64, i64)> = ev.ptr64.iter().copied().collect();
    p64.sort();
    for (lo, hi) in p64 {
        if kinds.contains_key(&lo) && kinds.contains_key(&hi) {
            promote(&mut kinds, lo, "ptr64_lo");
            promote(&mut kinds, hi, "ptr64_hi");
            pairs.insert(lo, (lo, hi));
            pairs.insert(hi, (lo, hi));
        }
    }
    let sorted = |s: &HashSet<i64>| -> Vec<i64> {
        let mut v: Vec<i64> = s.iter().copied().collect();
        v.sort();
        v
    };
    for lo in sorted(&ev.ptr64_lo_only) {
        promote(&mut kinds, lo, "ptr64_lo");
    }
    for lo in sorted(&ev.ptr32_lo) {
        promote(&mut kinds, lo, "ptr32_lo");
    }
    for (k, set) in [
        ("vsharp", &ev.vsharp),
        ("tsharp", &ev.tsharp),
        ("ssharp", &ev.ssharp),
    ] {
        for r in sorted(set) {
            promote(&mut kinds, r, k);
        }
    }
    let user_sgpr_reads = rbw
        .iter()
        .map(|&r| {
            let mut row = vec![
                ("sgpr".to_string(), Json::Int(i128::from(r))),
                ("kind".to_string(), Json::Str(kinds[&r].to_string())),
            ];
            if let Some(&(lo, hi)) = pairs.get(&r) {
                if kinds[&r] == "ptr64_lo" || kinds[&r] == "ptr64_hi" {
                    row.push((
                        "pair".into(),
                        Json::List(vec![Json::Int(i128::from(lo)), Json::Int(i128::from(hi))]),
                    ));
                }
            }
            Json::Map(row)
        })
        .collect();
    InsInfo {
        user_sgpr_reads,
        descriptor_strides: ev.strides.into_iter().collect(),
        literal_samplers: ev.literal_samplers.into_iter().collect(),
        table_loads: ev.table_loads,
        truncates_high: ev.truncates_high,
        table_extent: ev.table_extent,
    }
}

fn u32_at(d: &[u8], o: usize) -> Option<u32> {
    d.get(o..o + 4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
}

/// `read_dxbc_meta`: (input signature, SFI0 (resource, sampler) heap-indexing flags).
fn read_dxbc_meta(data: &[u8]) -> (Option<Json>, Option<(bool, bool)>) {
    if data.len() < 32 || &data[..4] != b"DXBC" {
        return (None, None);
    }
    let cnt = u32_at(data, 28).unwrap() as usize;
    if 32 + 4 * cnt > data.len() {
        return (None, None);
    }
    let mut parts: HashMap<[u8; 4], &[u8]> = HashMap::new();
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
    let mut sig = None;
    if let Some(p) = parts.get(b"ISG1") {
        if p.len() >= 8 {
            let (ecnt, eo) = (
                u32_at(p, 0).unwrap() as usize,
                u32_at(p, 4).unwrap() as usize,
            );
            let strings = eo + 32 * ecnt;
            if 8 <= eo && strings <= p.len() {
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
                        1 => "uint".to_string(),
                        2 => "sint".into(),
                        3 => "float".into(),
                        c => c.to_string(),
                    };
                    elems.push(Json::Map(vec![
                        ("semantic".into(), Json::Str(semantic)),
                        ("semantic_index".into(), Json::Int(i128::from(sidx))),
                        ("register".into(), Json::Int(i128::from(reg))),
                        ("mask".into(), Json::Int(i128::from(mask))),
                        ("rw_mask".into(), Json::Int(i128::from(rw))),
                        ("system_value".into(), Json::Int(i128::from(sysv))),
                        ("component_type".into(), Json::Str(ct)),
                    ]));
                }
                if !elems.is_empty() && elems.len() == ecnt {
                    sig = Some(Json::List(elems));
                }
            }
        }
    }
    let mut sfi = None;
    if let Some(p) = parts.get(b"SFI0") {
        if p.len() >= 8 {
            let f = u64::from_le_bytes(p[..8].try_into().unwrap());
            sfi = Some((f & (1 << 25) != 0, f & (1 << 26) != 0));
        }
    }
    (sig, sfi)
}

fn sha_file(p: &std::path::Path) -> Option<String> {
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

/// `collect`.
pub fn collect(
    path: &str,
    name: &str,
    blocks: &[Vec<Insn>],
    succ: &[Vec<usize>],
    user_limit: i64,
    system: &[i64],
) -> Json {
    let mut meta: Vec<(String, Json)> = Vec::new();
    let root = root_of(path);
    let fssm = root.join("fssm").join(format!("{name}.fssm"));
    if let Some(d) = sha_file(&fssm) {
        meta.push(("fssm_sha256".into(), Json::Str(d)));
    } else if let Some(d) = sha_file(&root.join("fspx").join(format!("{name}.code"))) {
        meta.push(("fspx_code_sha256".into(), Json::Str(d)));
        if let Some(s) = sha_file(&root.join("fspx").join(format!("{name}.state"))) {
            meta.push(("fspx_state_sha256".into(), Json::Str(s)));
        }
    }
    let dxbc = root.join(format!("{name}.dxbc"));
    let (sig, sfi) = if dxbc.is_file() {
        read_dxbc_meta(&std::fs::read(&dxbc).unwrap_or_default())
    } else {
        (None, None)
    };
    if let Some(s) = sig {
        meta.push(("input_signature".into(), s));
    }
    let info = analyse_instructions(blocks, succ, user_limit, system);
    if !info.user_sgpr_reads.is_empty() {
        meta.push(("user_sgpr_reads".into(), Json::List(info.user_sgpr_reads)));
    }
    if !info.descriptor_strides.is_empty() {
        meta.push((
            "descriptor_strides".into(),
            Json::List(
                info.descriptor_strides
                    .iter()
                    .map(|&s| Json::Int(i128::from(s)))
                    .collect(),
            ),
        ));
    }
    // Always written, so an empty list (no table read) is told from an index made before the field existed; the
    // runtime sizes its per-submit table copy from it (d3d12_xs_device.cpp table_count)
    let extents = info
        .table_extent
        .iter()
        .map(|(&r, &v)| {
            let mut row = vec![("sgpr".to_string(), Json::Int(i128::from(r)))];
            row.push(match v {
                Some(b) => ("bytes".into(), Json::Int(i128::from(b))),
                None => ("dynamic".into(), Json::Bool(true)),
            });
            Json::Map(row)
        })
        .collect();
    meta.push(("table_extents".into(), Json::List(extents)));
    if !info.literal_samplers.is_empty() {
        meta.push((
            "literal_samplers".into(),
            Json::List(
                info.literal_samplers
                    .iter()
                    .map(|s| Json::List(s.iter().map(|&v| Json::Int(i128::from(v))).collect()))
                    .collect(),
            ),
        ));
    }
    if sfi.is_some() || info.table_loads || info.truncates_high {
        let mut d = vec![
            ("table_loads".to_string(), Json::Bool(info.table_loads)),
            (
                "truncates_table_ptr_high".to_string(),
                Json::Bool(info.truncates_high),
            ),
        ];
        if let Some((r, s)) = sfi {
            d.push(("resource_heap_directly_indexed".into(), Json::Bool(r)));
            d.push(("sampler_heap_directly_indexed".into(), Json::Bool(s)));
        }
        meta.push(("descriptor_access".into(), Json::Map(d)));
    }
    Json::Map(meta)
}
