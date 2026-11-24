//! Which scalar registers hold a lane mask (`tools/lane_masks.py`; the reasoning is in that module's docstring).
//! Results are keyed by the instruction's position (block, index) where the Python keyed them by `id(ins)`.

use indexmap::IndexMap;
use std::collections::{BTreeSet, HashMap, HashSet};

use crate::ir::{Insn, Operand, Reg, RegItem, Val};
use crate::prelude::base_op;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Mask,
    MaskLo,
    MaskHi,
    /// A constant 0 or -1: no lanes or all lanes, and the same bits when read as data.
    Either,
}

impl Kind {
    pub fn is_mask(self) -> bool {
        matches!(self, Kind::Mask | Kind::MaskLo | Kind::MaskHi)
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Mask => "mask",
            Kind::MaskLo => "mask_lo",
            Kind::MaskHi => "mask_hi",
            Kind::Either => "either",
        }
    }
}

/// A state key: an SGPR number, VCC, a mask parked in one lane of a VGPR, or a mask passing through a VGPR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Key {
    Sgpr(i64),
    Vcc,
    Lane(i64, i64),
    V(i64),
}

impl Key {
    /// The VGPR of a tuple key (`k[1]` in the Python).
    fn vgpr(self) -> Option<i64> {
        match self {
            Key::Lane(v, _) | Key::V(v) => Some(v),
            _ => None,
        }
    }
}

pub type State = IndexMap<Key, Kind>;

const COPIES: &[&str] = &["s_mov_b", "s_not_b", "s_wqm_b"];
const BITWISE: &[&str] = &[
    "s_and_b",
    "s_or_b",
    "s_xor_b",
    "s_andn2_b",
    "s_orn2_b",
    "s_nand_b",
    "s_nor_b",
    "s_xnor_b",
    "s_cselect_b",
];
const NO_DESTINATION: &[&str] = &[
    "s_cmp",
    "s_bitcmp",
    "v_cmpx",
    "s_set",
    "s_rfe",
    "s_store_",
    "s_buffer_store_",
    "s_dcache_",
    "s_icache_",
    "s_sendmsg",
    "s_branch",
    "s_cbranch",
    "s_waitcnt",
    "s_nop",
    "s_sleep",
    "s_barrier",
    "s_endpgm",
    "exp",
    "buffer_store",
    "tbuffer_store",
    "global_store",
    "flat_store",
    "image_store",
    "ds_write",
];
const DS_HAS_DST: &[&str] = &[
    "ds_read",
    "ds_swizzle",
    "ds_permute",
    "ds_bpermute",
    "ds_append",
    "ds_consume",
    "ds_ordered_count",
    "ds_nop",
];
const VGPR_REL_DST: &[&str] = &[
    "v_movreld_b32",
    "v_movrelsd_b32",
    "v_movrelsd_2_b32",
    "v_swaprel_b32",
];
const SGPR_REL_DST: &[&str] = &["s_movreld_b32", "s_movreld_b64", "s_movrelsd_2_b32"];
const VECTOR_BITWISE: &[&str] = &[
    "v_mov_b32",
    "v_or3_b32",
    "v_or_b32",
    "v_and_b32",
    "v_and_or_b32",
    "v_xor_b32",
    "v_xor3_b32",
    "v_xnor_b32",
    "v_bfi_b32",
    "v_not_b32",
];

fn starts_any(op: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| op.starts_with(p))
}

fn reg(a: &Operand) -> i64 {
    match a.r {
        Some(Reg::One(r)) => r,
        _ => 0,
    }
}

fn int_v(a: &Operand) -> Option<i128> {
    match a.v {
        Some(Val::Int(v)) => Some(v),
        _ => None,
    }
}

struct Ctx {
    wave32: bool,
}

impl Ctx {
    /// Wave32: s106 is VCC itself.
    fn key(&self, r: i64) -> Key {
        if self.wave32 && r == 106 {
            Key::Vcc
        } else {
            Key::Sgpr(r)
        }
    }

    fn kind(&self, state: &State, a: &Operand) -> Option<Kind> {
        match a.k.as_str() {
            "special" => {
                let t = a.t.as_deref().unwrap_or("");
                match t {
                    "exec_lo" => Some(Kind::MaskLo),
                    "exec_hi" => Some(Kind::MaskHi),
                    "exec" => Some(Kind::Mask),
                    "vcc" => state.get(&Key::Vcc).copied(),
                    "vcc_lo" | "vcc_hi" => {
                        let vk = state.get(&Key::Vcc).copied();
                        if vk.is_some_and(Kind::is_mask) {
                            Some(if t == "vcc_lo" {
                                Kind::MaskLo
                            } else {
                                Kind::MaskHi
                            })
                        } else if t == "vcc_lo" {
                            vk
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            "sgpr" => {
                let n = a.n.unwrap_or(1);
                let ks: Vec<Option<Kind>> = (0..n)
                    .map(|i| state.get(&self.key(reg(a) + i)).copied())
                    .collect();
                if ks.contains(&None) {
                    return None;
                }
                if n == 2 && ks.iter().any(|k| k.is_some_and(Kind::is_mask)) {
                    return Some(Kind::Mask);
                }
                let first = ks[0];
                if ks.iter().all(|k| *k == first) {
                    first
                } else {
                    None
                }
            }
            "vgpr" if a.n.unwrap_or(1) == 1 => state.get(&Key::V(reg(a))).copied(),
            "imm" if matches!(int_v(a), Some(0) | Some(-1)) => Some(Kind::Either),
            _ => None,
        }
    }

    fn put(&self, state: &mut State, a: &Operand, k: Option<Kind>) {
        let regs: Vec<Key> = match a.k.as_str() {
            "sgpr" => {
                let n = a.n.unwrap_or(1);
                if k == Some(Kind::Mask) && n == 2 {
                    state.insert(self.key(reg(a)), Kind::MaskLo);
                    state.insert(self.key(reg(a) + 1), Kind::MaskHi);
                    return;
                }
                (0..n).map(|i| self.key(reg(a) + i)).collect()
            }
            "slist" => match &a.r {
                Some(Reg::List(items)) => items
                    .iter()
                    .map(|i| match i {
                        RegItem::Num(r) => self.key(*r),
                        RegItem::Name(_) => Key::Vcc,
                    })
                    .collect(),
                _ => vec![],
            },
            "special" if a.t.as_deref() == Some("vcc") => vec![Key::Vcc],
            "special" if matches!(a.t.as_deref(), Some("vcc_lo") | Some("vcc_hi")) => {
                // A mask / 0 / -1 half-write updates that half of %vcc in wave64, keeping VCC a lane mask; a
                // plain-data half-write ends VCC's life as one lane mask.
                if k.is_some() && state.get(&Key::Vcc).is_some_and(|v| v.is_mask()) {
                    state.insert(Key::Vcc, Kind::Mask);
                } else if a.t.as_deref() == Some("vcc_lo") && k.is_some() {
                    state.insert(Key::Vcc, k.unwrap());
                } else {
                    state.shift_remove(&Key::Vcc);
                }
                return;
            }
            _ => return,
        };
        for r in regs {
            match k {
                None => {
                    state.shift_remove(&r);
                }
                Some(k) => {
                    state.insert(r, k);
                }
            }
        }
    }
}

fn maskable_b32(x: &Operand) -> bool {
    x.k == "sgpr"
        || x.k == "imm"
        || (x.k == "special" && {
            let t = x.t.as_deref().unwrap_or("");
            t.starts_with("exec") || t.starts_with("vcc") || t == "null"
        })
}

/// The state key of a mask parked in one lane of a VGPR, None unless both operands are plain.
pub fn lane_slot(vgpr: &Operand, lane: &Operand) -> Option<Key> {
    if vgpr.k != "vgpr" || lane.k != "imm" {
        return None;
    }
    Some(Key::Lane(reg(vgpr), (int_v(lane).unwrap_or(0) & 63) as i64))
}

/// `step(state, ins, wave64)`: update the state for one instruction; true if it writes a mask to a VGPR.
pub fn step(state: &mut State, ins: &Insn, wave64: bool) -> bool {
    let c = Ctx { wave32: !wave64 };
    let op = base_op(&ins.op);
    let a = &ins.args;
    if a.is_empty() || starts_any(op, NO_DESTINATION) {
        return false;
    }
    let mods = &ins.mods;
    let has_mod = |m: &str| mods.iter().any(|x| x == m);
    if (op.starts_with("buffer_load") || op.starts_with("tbuffer_load")) && has_mod("lds") {
        return false;
    }
    if starts_any(
        op,
        &[
            "buffer_atomic",
            "global_atomic",
            "flat_atomic",
            "image_atomic",
            "s_atomic",
            "s_buffer_atomic",
        ],
    ) && !has_mod("glc")
    {
        return false;
    }
    if op.starts_with("ds_") && !starts_any(op, DS_HAS_DST) && !op.contains("_rtn") {
        return false;
    }
    if op == "v_readfirstlane_b32" && a.len() == 2 {
        let k = c.kind(state, &a[1]);
        c.put(state, &a[0], k);
        return false;
    }
    if op == "v_writelane_b32" && a.len() == 3 && lane_slot(&a[0], &a[2]).is_some() {
        state.shift_remove(&Key::V(reg(&a[0])));
        let k = c.kind(state, &a[1]);
        let slot = lane_slot(&a[0], &a[2]).unwrap();
        match k {
            None => {
                state.shift_remove(&slot);
            }
            Some(k) => {
                state.insert(slot, k);
            }
        }
        return false;
    }
    if op == "v_readlane_b32" && a.len() == 3 {
        let k = lane_slot(&a[1], &a[2]).and_then(|s| state.get(&s).copied());
        c.put(state, &a[0], k);
        return false;
    }
    if op.starts_with("v_cmp") {
        let vcc = Operand {
            k: "special".into(),
            t: Some("vcc".into()),
            ..Default::default()
        };
        c.put(
            state,
            if a.len() == 2 { &vcc } else { &a[0] },
            Some(Kind::Mask),
        );
        return false;
    }
    if op == "v_swap_b32" {
        let mut written = HashSet::new();
        for x in a.iter().take(2) {
            if x.k == "vgpr" {
                written.extend(reg(x)..reg(x) + x.n.unwrap_or(1));
            }
        }
        state.retain(|k, _| !k.vgpr().is_some_and(|v| written.contains(&v)));
        return false;
    }
    if VGPR_REL_DST.contains(&op) {
        let n = if op == "v_swaprel_b32" { 2 } else { 1 };
        let lo = a.iter().take(n).filter(|x| x.k == "vgpr").map(reg).min();
        if let Some(lo) = lo {
            state.retain(|k, _| !k.vgpr().is_some_and(|v| v >= lo));
        }
        return false;
    }
    if SGPR_REL_DST.contains(&op) {
        if a[0].k == "sgpr" {
            let lo = reg(&a[0]);
            state.retain(|k, _| !matches!(k, Key::Sgpr(r) if *r >= lo));
        }
        return false;
    }
    if a[0].k == "vgpr" {
        let plain_valu = VECTOR_BITWISE.contains(&op)
            && a[0].n.unwrap_or(1) == 1
            && !(ins.op.ends_with("_sdwa")
                || ins.op.ends_with("_dpp")
                || ins.op.ends_with("_dpp8"))
            && mods.is_empty()
            && !a[1..]
                .iter()
                .any(|x| x.neg == Some(true) || x.abs == Some(true) || x.sext == Some(true));
        let kinds: Vec<Option<Kind>> = if plain_valu {
            a[1..].iter().map(|x| c.kind(state, x)).collect()
        } else {
            vec![None]
        };
        let lo = reg(&a[0]);
        let hi = lo + a[0].n.unwrap_or(1);
        state.retain(|k, _| !k.vgpr().is_some_and(|v| v >= lo && v < hi));
        if !kinds.contains(&None) && kinds.iter().any(|k| k.is_some_and(Kind::is_mask)) {
            let ms: BTreeSet<Kind> = kinds
                .iter()
                .flatten()
                .copied()
                .filter(|k| k.is_mask())
                .collect();
            let k = if ms.len() == 1 {
                *ms.iter().next().unwrap()
            } else {
                Kind::Mask
            };
            state.insert(Key::V(lo), k);
            return op != "v_mov_b32";
        }
    }
    let dst_t = if a[0].k == "special" {
        a[0].t.as_deref()
    } else {
        None
    };
    if op.contains("_saveexec_b") || op.contains("_wrexec_b") {
        c.put(
            state,
            &a[0],
            Some(if op.ends_with("_b32") {
                Kind::MaskLo
            } else {
                Kind::Mask
            }),
        );
    } else if op == "s_bfm_b64" {
        c.put(state, &a[0], if wave64 { Some(Kind::Mask) } else { None });
    } else if starts_any(op, COPIES) && a.len() > 1 {
        let mut k = c.kind(state, &a[1]);
        if matches!(k, None | Some(Kind::Either))
            && op.ends_with("b64")
            && matches!(dst_t, Some("vcc") | Some("vcc_lo"))
            && a[1].k == "imm"
        {
            k = Some(Kind::Mask);
        } else if op == "s_not_b32"
            && matches!(dst_t, Some("vcc") | Some("vcc_lo"))
            && maskable_b32(&a[1])
        {
            k = Some(Kind::Mask);
        } else if op == "s_not_b32"
            && dst_t == Some("vcc_hi")
            && state.get(&Key::Vcc).is_some_and(|v| v.is_mask())
            && maskable_b32(&a[1])
        {
            return false;
        }
        c.put(state, &a[0], k);
    } else if starts_any(op, BITWISE) {
        let kinds: Vec<Option<Kind>> = a[1..].iter().map(|x| c.kind(state, x)).collect();
        let ms: BTreeSet<Kind> = kinds
            .iter()
            .flatten()
            .copied()
            .filter(|k| k.is_mask())
            .collect();
        let pick = |ms: &BTreeSet<Kind>| {
            if ms.len() == 1 {
                *ms.iter().next().unwrap()
            } else {
                Kind::Mask
            }
        };
        let vcc_mask = state.get(&Key::Vcc).is_some_and(|v| v.is_mask());
        if !kinds.contains(&None) {
            if op.ends_with("b32") && dst_t == Some("vcc_hi") && vcc_mask {
                return false;
            }
            let fallback = if op.ends_with("b64") && matches!(dst_t, Some("vcc") | Some("vcc_lo")) {
                Kind::Mask
            } else {
                Kind::Either
            };
            let k = if ms.is_empty() { fallback } else { pick(&ms) };
            c.put(state, &a[0], Some(k));
        } else if op.ends_with("b64")
            && (!ms.is_empty() || matches!(dst_t, Some("vcc") | Some("vcc_lo")))
            && kinds
                .iter()
                .zip(&a[1..])
                .all(|(k, x)| k.is_some() || x.k == "imm")
        {
            let k = if ms.is_empty() { Kind::Mask } else { pick(&ms) };
            c.put(state, &a[0], Some(k));
        } else if op.ends_with("b32")
            && matches!(dst_t, Some("vcc") | Some("vcc_lo"))
            && a[1..].iter().all(maskable_b32)
        {
            c.put(state, &a[0], Some(Kind::Mask));
        } else if op.ends_with("b32")
            && dst_t == Some("vcc_hi")
            && vcc_mask
            && a[1..].iter().all(maskable_b32)
        {
            return false;
        } else {
            c.put(state, &a[0], None);
        }
    } else {
        c.put(state, &a[0], None);
        let carry = (op.starts_with("v_") && op.contains("_co_"))
            || matches!(
                op,
                "v_mad_u64_u32" | "v_mad_i64_i32" | "v_div_scale_f32" | "v_div_scale_f64"
            );
        if carry && a.len() > 1 {
            c.put(state, &a[1], Some(Kind::Mask));
        }
    }
    false
}

/// Instruction position: (block, index in the block).
pub type At = (usize, usize);

pub struct Analysis {
    /// Registers holding a lane mask on every path to the instruction, in state order.
    pub masks: HashMap<At, Vec<(Key, Kind)>>,
    /// Instructions that compute a mask into a VGPR.
    pub writes: HashSet<At>,
    /// Registers holding a constant 0 / -1 at the instruction.
    pub either: HashMap<At, Vec<Key>>,
}

/// `analyse(blocks, succ, include_either=True, wave64=...)`.
pub fn analyse(blocks: &[Vec<Insn>], succ: &[Vec<usize>], wave64: bool) -> Analysis {
    let mut entry: Vec<Option<State>> = vec![None; blocks.len()];
    let mut work = Vec::new();
    if !blocks.is_empty() {
        entry[0] = Some(State::new());
        work.push(0);
    }
    while let Some(n) = work.pop() {
        let mut state = entry[n].clone().unwrap();
        for ins in &blocks[n] {
            step(&mut state, ins, wave64);
        }
        for &s in &succ[n] {
            let merged = match &entry[s] {
                None => state.clone(),
                Some(old) => {
                    // A mask on both paths, or a mask on one and 0 / -1 on the other.
                    let mut m = State::new();
                    for (r, a_k) in old {
                        let Some(b_k) = state.get(r) else { continue };
                        let k = if a_k == b_k {
                            *a_k
                        } else if *a_k == Kind::Either {
                            *b_k
                        } else if *b_k == Kind::Either {
                            *a_k
                        } else {
                            Kind::Mask
                        };
                        m.insert(*r, k);
                    }
                    m
                }
            };
            let same = entry[s].as_ref().is_some_and(|old| {
                old.len() == merged.len() && merged.iter().all(|(k, v)| old.get(k) == Some(v))
            });
            if !same {
                entry[s] = Some(merged);
                work.push(s);
            }
        }
    }
    let mut out = Analysis {
        masks: HashMap::new(),
        writes: HashSet::new(),
        either: HashMap::new(),
    };
    for (n, blk) in blocks.iter().enumerate() {
        let mut state = entry[n].clone().unwrap_or_default();
        for (i, ins) in blk.iter().enumerate() {
            out.masks.insert(
                (n, i),
                state
                    .iter()
                    .filter(|(_, k)| k.is_mask())
                    .map(|(r, k)| (*r, *k))
                    .collect(),
            );
            out.either.insert(
                (n, i),
                state
                    .iter()
                    .filter(|(_, k)| **k == Kind::Either)
                    .map(|(r, _)| *r)
                    .collect(),
            );
            if step(&mut state, ins, wave64) {
                out.writes.insert((n, i));
            }
        }
    }
    out
}

/// `parked(blocks, masks)`: the (vgpr, lane) slots some v_readlane_b32 fetches a mask from, sorted.
pub fn parked(blocks: &[Vec<Insn>], analysis: &Analysis) -> Vec<(i64, i64)> {
    let mut found = BTreeSet::new();
    for (n, blk) in blocks.iter().enumerate() {
        for (i, ins) in blk.iter().enumerate() {
            let a = &ins.args;
            if base_op(&ins.op) == "v_readlane_b32" && a.len() == 3 {
                if let Some(slot @ Key::Lane(v, l)) = lane_slot(&a[1], &a[2]) {
                    if analysis
                        .masks
                        .get(&(n, i))
                        .is_some_and(|m| m.iter().any(|(k, _)| *k == slot))
                    {
                        found.insert((v, l));
                    }
                }
            }
        }
    }
    found.into_iter().collect()
}
