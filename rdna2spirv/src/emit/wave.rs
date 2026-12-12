use victory_shader::hash::{HashMap, HashSet};

use victory_shader::emit::wave::{self, Section, Shape, Sym};
use victory_shader::gfx10::Fields;
use victory_shader::ir::{Inst, Program, Reg, Value};
use victory_shader::structure::Structured;

use super::compute::Lower;
use crate::spirv::builder::Id;
use crate::spirv::enums::{Capability, Op, Scope};

// GroupOperation
const REDUCE: u32 = 0;
const INCLUSIVE_SCAN: u32 = 1;
const CLUSTERED_REDUCE: u32 = 3;
const EXCLUSIVE_SCAN: u32 = 2;

/// Values a whole-wave section writes that something outside it reads, a phi included (VIctory lower.rs
/// find_sections)
pub fn section_out(p: &Program, st: &Structured) -> HashSet<Value> {
    let mut inside: HashMap<Value, (usize, usize, usize)> = HashMap::default();
    // Instructions inside a section, simulated rather than run: their reads count through the shapes
    let mut simulated: HashSet<(usize, usize)> = HashSet::default();
    let mut referenced: HashSet<Value> = HashSet::default();
    for b in 0..p.blocks.len() {
        for (&start, sec) in &wave::sections(p, b) {
            for i in start + 1..sec.end {
                simulated.insert((b, i));
                for &(_, w) in &p.blocks[b].insts[i].writes {
                    inside.insert(w, (b, start, sec.end));
                }
            }
            for sh in sec.shapes.values() {
                match *sh {
                    Shape::Value(v) => {
                        referenced.insert(v);
                    }
                    Shape::Masked(s, _, _)
                    | Shape::Active(_, s, _, _)
                    | Shape::Prefix(_, s, _, _, _)
                    | Shape::Half(_, s, _, _, _) => {
                        referenced.insert(s);
                    }
                    Shape::K(_) => {}
                }
            }
        }
    }
    let mut out = HashSet::default();
    if inside.is_empty() {
        return out;
    }
    // Live: read by an instruction, or an argument of a live phi
    let mut live: HashSet<Value> = referenced;
    // v_writelane keeps the other lanes: its old value matters only where its result does
    let mut through: Vec<(Value, Value)> = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if simulated.contains(&(b, i)) {
                continue;
            }
            let unguarded = st.guards[b][i].is_none();
            // A constant-lane v_readlane of a spill reads the spilled SGPR value instead (`restored`)
            if inst.name() == "v_readlane_b32"
                && inst
                    .writes
                    .first()
                    .is_some_and(|w| st.restored.contains_key(&w.1))
            {
                live.extend(
                    inst.reads
                        .iter()
                        .filter(|r| !matches!(r.0, Reg::V(_)))
                        .map(|r| r.1),
                );
                continue;
            }
            let lane_write = inst.name() == "v_writelane_b32";
            for &(reg, v) in &inst.reads {
                if lane_write && matches!(reg, Reg::V(_)) {
                    if let Some(w) = inst.write(reg) {
                        through.push((w, v));
                    }
                    continue;
                }
                if !(unguarded && overwrites(inst, reg)) {
                    live.insert(v);
                }
            }
        }
    }
    loop {
        let before = live.len();
        for &(w, v) in &through {
            if live.contains(&w) {
                live.insert(v);
            }
        }
        for block in &p.blocks {
            for phi in &block.phis {
                if live.contains(&phi.value) {
                    live.extend(phi.args.iter().copied());
                }
            }
        }
        if live.len() == before {
            break;
        }
    }
    for block in &p.blocks {
        for phi in &block.phis {
            if live.contains(&phi.value) {
                out.extend(phi.args.iter().filter(|a| inside.contains_key(a)));
            }
        }
        for inst in &block.insts {
            for &(_, r) in &inst.reads {
                if inside.contains_key(&r) && live.contains(&r) {
                    out.insert(r);
                }
            }
        }
    }
    out
}

/// Whether every value the section leaves that something reads has a shape the lowering takes
pub fn all_shaped(l: &Lower, insts: &[Inst], sec: &Section) -> bool {
    insts.iter().all(|inst| {
        let scalar = matches!(inst.fields, Fields::Sop { .. } | Fields::Smem { .. });
        scalar
            || inst.writes.iter().all(|&(_, w)| {
                !l.section_out.contains(&w)
                    || matches!(sec.shapes.get(&w), Some(sh) if !matches!(sh, Shape::Half(..) | Shape::Active(wave::Op::AddH, ..)))
            })
    })
}

/// The instructions between a section's start and its EXEC restore: run on the console's whole wave, so a host
/// lane that is elsewhere can't run them; each value they leave is made from what VIctory's simulation found it to
/// be, as subgroup operations over the lanes here
pub fn section(l: &mut Lower, insts: &[Inst], sec: &Section) {
    // What the section reads from before it, as the registers hold it now
    let written: HashSet<Value> = insts
        .iter()
        .flat_map(|i| i.writes.iter().map(|w| w.1))
        .collect();
    let mut before: HashMap<Value, Id> = HashMap::default();
    for inst in insts {
        for &(reg, v) in &inst.reads {
            if !written.contains(&v) && !before.contains_key(&v) {
                let x = l.get(reg);
                before.insert(v, x);
            }
        }
    }
    // Scalar instructions don't depend on EXEC: lowered as anywhere, when what they read is known
    let mut computed: HashSet<Value> = HashSet::default();
    let p = l.p;
    for inst in insts {
        let scalar = matches!(inst.fields, Fields::Sop { .. } | Fields::Smem { .. });
        let known = inst
            .reads
            .iter()
            .all(|r| !written.contains(&r.1) || computed.contains(&r.1));
        if scalar && known {
            let _ = p;
            super::insn::lower(l, 0, 0, inst, None);
            l.after(inst);
            computed.extend(inst.writes.iter().map(|w| w.1));
        }
    }
    for inst in insts {
        for &(reg, w) in &inst.writes {
            if !l.section_out.contains(&w) || computed.contains(&w) {
                continue;
            }
            let Some(&sh) = sec.shapes.get(&w) else {
                match lane_sets(l, sec, w, &before) {
                    Ok(x) => l.set(reg, x),
                    Err(why) => {
                        l.unsupported.insert(format!("wave-section:{why}"));
                    }
                }
                continue;
            };
            match shape(l, sh, &before) {
                Ok(x) => l.set(reg, x),
                Err(why) => {
                    l.unsupported.insert(format!("wave-section:{why}"));
                }
            }
        }
    }
}

fn shape(l: &mut Lower, sh: Shape, before: &HashMap<Value, Id>) -> Result<Id, &'static str> {
    let masked = |l: &mut Lower, src: Value, mask: Value, ident: u32| -> Result<Id, &'static str> {
        let &m = l.st.masks.get(&mask).ok_or("mask")?;
        let on = l.boolean(m);
        let x = *before.get(&src).ok_or("source")?;
        let id = l.u(ident);
        Ok(l.select_u(on, x, id))
    };
    let (op, x, group) = match sh {
        Shape::K(k) => return Ok(l.u(k)),
        Shape::Value(v) => return before.get(&v).copied().ok_or("value"),
        Shape::Masked(src, mask, ident) => return masked(l, src, mask, ident),
        Shape::Active(op, src, mask, ident) => (op, masked(l, src, mask, ident)?, REDUCE),
        Shape::Prefix(op, src, mask, ident, inclusive) => {
            let group = if inclusive {
                INCLUSIVE_SCAN
            } else {
                EXCLUSIVE_SCAN
            };
            (op, masked(l, src, mask, ident)?, group)
        }
        Shape::Half(..) => return Err("half"),
    };
    use wave::Op as W;
    let (opcode, float) = match op {
        W::AddU => (Op::GroupNonUniformIAdd, false),
        W::AddF => (Op::GroupNonUniformFAdd, true),
        W::MinU => (Op::GroupNonUniformUMin, false),
        W::MaxU => (Op::GroupNonUniformUMax, false),
        W::MinI => (Op::GroupNonUniformSMin, false),
        W::MaxI => (Op::GroupNonUniformSMax, false),
        W::MinF => (Op::GroupNonUniformFMin, true),
        W::MaxF => (Op::GroupNonUniformFMax, true),
        W::Or => (Op::GroupNonUniformBitwiseOr, false),
        W::And => (Op::GroupNonUniformBitwiseAnd, false),
        W::Xor => (Op::GroupNonUniformBitwiseXor, false),
        W::AddH => return Err("half"),
    };
    l.need(Capability::GroupNonUniformArithmetic);
    let scope = l.u(Scope::Subgroup.word());
    // A wave32 pixel wave is one 32-lane cluster of its subgroup; a scan has no clustered form
    let mut tail = vec![];
    let group = if l.half_wave {
        if group != REDUCE {
            return Err("a prefix scan in a wave32 pixel shader");
        }
        l.need(Capability::GroupNonUniformClustered);
        tail.push(l.u(32));
        CLUSTERED_REDUCE
    } else {
        group
    };
    let r = if float {
        let f = l.tof(x);
        let mut ops = vec![scope, group, f];
        ops.extend(&tail);
        let r = l.op(opcode, l.t.float, &ops);
        l.tou(r)
    } else {
        let mut ops = vec![scope, group, x];
        ops.extend(&tail);
        l.op(opcode, l.t.uint, &ops)
    };
    if group == REDUCE {
        l.reduced.insert(r);
    }
    Ok(r)
}

// Whether an unguarded instruction's read of `reg` is only the old value its write replaces in every lane (the IR
// has every VGPR write read the old value, for lanes outside EXEC); instructions that keep part of the old value
// read it for real
fn overwrites(inst: &Inst, reg: Reg) -> bool {
    if !matches!(reg, Reg::V(_)) || !inst.writes.iter().any(|w| w.0 == reg) {
        return false;
    }
    let name = inst.name();
    let keeps = [
        "fmac",
        "_mac_",
        "writelane",
        "permlane",
        "_f16",
        "_u16",
        "_i16",
        "_b16",
        "d16",
        "fma_mix",
        "mov_b32",
    ]
    .iter()
    .any(|k| name.contains(k));
    if keeps {
        return false;
    }
    match &inst.fields {
        Fields::Valu(v) => v.dpp.is_none() && v.sdwa.is_none() && v.opsel == 0 && !v.src.iter().any(|s| matches!(s, victory_shader::gfx10::Operand::Vector { reg: r, .. } if Reg::V(*r) == reg)),
        Fields::Buffer { lds: false, tfe: false, .. } | Fields::Ds { .. } | Fields::Flat { lds: false, .. } => true,
        Fields::Image { tfe: false, lwe: false, d16: false, .. } => true,
        _ => false,
    }
}

/// A value whose lanes hold `op` over different lane sets of `mask ? src : ident` (a row's sum, a half-wave sum read
/// back with v_readlane): each lane folds the masked source of every lane in its own set, read by shuffle; a lane
/// outside the mask, which is not running here, gives the identity, as it holds on the console
fn lane_sets(
    l: &mut Lower,
    sec: &Section,
    w: Value,
    before: &HashMap<Value, Id>,
) -> Result<Id, &'static str> {
    let wave_len = if l.wave64 { 64 } else { 32 };
    let syms: Vec<Sym> = match (sec.lanes.get(&w), sec.uniform.get(&w)) {
        (Some(v), _) => v.clone(),
        (None, Some(&u)) => vec![u; wave_len],
        _ => return Err("unsimulated"),
    };
    let mut common: Option<(Value, Value, u32)> = None;
    let mut op: Option<wave::Op> = None;
    let mut sets = Vec::with_capacity(wave_len);
    let mut consts = Vec::new();
    for (lane, s) in syms.iter().enumerate() {
        match *s {
            Sym::Red {
                op: o,
                src,
                mask,
                ident,
                lanes,
            } => {
                if common.is_some_and(|c| c != (src, mask, ident)) {
                    return Err("mixed");
                }
                common = Some((src, mask, ident));
                if let Some(o) = o {
                    if op.is_some_and(|p| p != o) {
                        return Err("mixed");
                    }
                    op = Some(o);
                }
                sets.push(lanes);
            }
            Sym::K(k) => {
                consts.push((lane, k));
                sets.push(0);
            }
            _ => return Err("unsimulated"),
        }
    }
    let (src, mask, ident) = common.ok_or("unsimulated")?;
    // A constant lane is the identity (an exclusive prefix's first lane)
    if consts.iter().any(|&(_, k)| k != ident) {
        return Err("mixed");
    }
    let op = op.unwrap_or(wave::Op::Or);
    if op == wave::Op::AddH {
        return Err("half");
    }
    let &m = l.st.masks.get(&mask).ok_or("mask")?;
    let on = l.boolean(m);
    let x = *before.get(&src).ok_or("source")?;
    let id = l.u(ident);
    let masked = l.select_u(on, x, id);
    let (blo, bhi) = l.ballot(on);
    // This lane's set: a constant when every lane has the same one, else from a table by lane
    let same = sets.iter().all(|&s| s == sets[0]);
    let (set_lo, set_hi) = if same {
        (l.u(sets[0] as u32), l.u((sets[0] >> 32) as u32))
    } else {
        let lo: Vec<u32> = sets.iter().map(|&s| s as u32).collect();
        let hi: Vec<u32> = sets.iter().map(|&s| (s >> 32) as u32).collect();
        let (tlo, thi) = (l.private_table(&lo), l.private_table(&hi));
        let lane = l.lane_index();
        (l.table_word(tlo, lane), l.table_word(thi, lane))
    };
    let info = LaneSets {
        op,
        masked,
        ident: id,
        blo,
        bhi,
        sets,
        wave_len: wave_len as u32,
    };
    let acc = match reduce_shape(l, &info) {
        Some(acc) => acc,
        None => fold_sets(l, &info, set_lo, set_hi),
    };
    l.lane_set_values.insert(acc, info);
    Ok(acc)
}

// lane_pattern: whether lane sets may fold as subgroup reductions (a wave whose subgroup is the console wave)
fn reduces(l: &Lower, info: &LaneSets) -> bool {
    l.emu.is_none()
        && !l.half_wave
        && info.op != wave::Op::AddH
        && super::native(super::Native::LanePattern)
}

// The lane sets as one subgroup reduction when they have its shape: one set for every lane (a Reduce of the source
// outside it as the identity), or each lane's aligned cluster of 2-32 lanes (a ClusteredReduce)
fn reduce_shape(l: &mut Lower, info: &LaneSets) -> Option<Id> {
    if !reduces(l, info) || info.sets.is_empty() {
        return None;
    }
    let s0 = info.sets[0];
    if s0 != 0 && info.sets.iter().all(|&s| s == s0) {
        return Some(reduce_in(l, info, s0));
    }
    let n = info.sets.len();
    for c in [2usize, 4, 8, 16, 32].into_iter().filter(|&c| c < n) {
        let cluster = |k: usize| ((1u64 << c) - 1) << (k & !(c - 1));
        if info.sets.iter().enumerate().all(|(k, &s)| s == cluster(k)) {
            return Some(group_reduce(l, info.op, info.masked, Some(c as u32)));
        }
    }
    block_reduce(l, info)
}

// Each lane's set as aligned power-of-two blocks, each distinct block one uniform reduction (reduce_in), and every
// lane folding the blocks of its own set: for sets that are a few blocks (a row from the other half, the low half
// in some lanes and the wave in others), not a scan's per-lane prefix
fn block_reduce(l: &mut Lower, info: &LaneSets) -> Option<Id> {
    const MOST: usize = 6;
    let blocks_of = |set: u64| {
        let mut out = Vec::new();
        let mut rest = set;
        while rest != 0 {
            let i = rest.trailing_zeros();
            let mut size = 1u32;
            while size < 64 && i % (size * 2) == 0 && i + size * 2 <= 64 {
                let m = if size * 2 == 64 { u64::MAX } else { ((1u64 << (size * 2)) - 1) << i };
                if rest & m != m {
                    break;
                }
                size *= 2;
            }
            let m = if size == 64 { u64::MAX } else { ((1u64 << size) - 1) << i };
            out.push(m);
            rest &= !m;
        }
        out
    };
    // distinct blocks and, for each, the lanes whose set holds it
    let mut blocks: Vec<(u64, u64)> = Vec::new();
    for (k, &s) in info.sets.iter().enumerate() {
        for b in blocks_of(s) {
            match blocks.iter_mut().find(|(m, _)| *m == b) {
                Some((_, lanes)) => *lanes |= 1u64 << k,
                None => blocks.push((b, 1u64 << k)),
            }
            if blocks.len() > MOST {
                return None;
            }
        }
    }
    let mut acc = info.ident;
    let me = l.lane_index();
    for (b, lanes) in blocks {
        let u = reduce_in(l, info, b);
        let all = if info.wave_len >= 64 { u64::MAX } else { (1u64 << info.wave_len) - 1 };
        acc = if lanes & all == all {
            combine(l, info.op, acc, u)
        } else {
            let (lo, hi) = (l.u(lanes as u32), l.u((lanes >> 32) as u32));
            let holds = l.lane_bit_at(lo, hi, me);
            let next = combine(l, info.op, acc, u);
            l.select_u(holds, next, acc)
        };
    }
    Some(acc)
}

// The fold over the lanes of `set` alone, the same in every lane
fn reduce_in(l: &mut Lower, info: &LaneSets, set: u64) -> Id {
    let all = if info.wave_len >= 64 { u64::MAX } else { (1u64 << info.wave_len) - 1 };
    let x = if set & all == all {
        info.masked
    } else {
        let (lo, hi) = (l.u(set as u32), l.u((set >> 32) as u32));
        let me = l.lane_index();
        let inside = l.lane_bit_at(lo, hi, me);
        l.select_u(inside, info.masked, info.ident)
    };
    group_reduce(l, info.op, x, None)
}

fn group_reduce(l: &mut Lower, op: wave::Op, x: Id, cluster: Option<u32>) -> Id {
    use crate::spirv::enums::{Capability, Scope};
    use wave::Op as W;
    let (opc, float) = match op {
        W::AddU => (Op::GroupNonUniformIAdd, false),
        W::AddF => (Op::GroupNonUniformFAdd, true),
        W::MinU => (Op::GroupNonUniformUMin, false),
        W::MaxU => (Op::GroupNonUniformUMax, false),
        W::MinI => (Op::GroupNonUniformSMin, false),
        W::MaxI => (Op::GroupNonUniformSMax, false),
        W::MinF => (Op::GroupNonUniformFMin, true),
        W::MaxF => (Op::GroupNonUniformFMax, true),
        W::Or | W::AddH => (Op::GroupNonUniformBitwiseOr, false),
        W::And => (Op::GroupNonUniformBitwiseAnd, false),
        W::Xor => (Op::GroupNonUniformBitwiseXor, false),
    };
    l.need(Capability::GroupNonUniformArithmetic);
    let scope = l.u(Scope::Subgroup.word());
    let (ty, v) = if float { (l.t.float, l.tof(x)) } else { (l.t.uint, x) };
    let r = match cluster {
        Some(c) => {
            l.need(Capability::GroupNonUniformClustered);
            let kc = l.u(c);
            l.m.value(opc, ty, &[scope, 3, v, kc])
        }
        None => l.m.value(opc, ty, &[scope, 0, v]),
    };
    if float { l.tou(r) } else { r }
}

/// How a lane-sets value is made: each lane folds `op` over the masked source of the lanes in its set
#[derive(Clone)]
pub struct LaneSets {
    op: wave::Op,
    masked: Id,
    ident: Id,
    blo: Id,
    bhi: Id,
    sets: Vec<u64>,
    wave_len: u32,
}

/// What console lane `k` holds of a lane-sets value, folded by the lanes running here (every one gets the same)
pub fn lane_set_at(l: &mut Lower, info: &LaneSets, k: u32) -> Id {
    let set = info.sets.get(k as usize).copied().unwrap_or(0);
    if set != 0 && reduces(l, info) {
        return reduce_in(l, info, set);
    }
    let (lo, hi) = (l.u(set as u32), l.u((set >> 32) as u32));
    fold_sets(l, info, lo, hi)
}

fn fold_sets(l: &mut Lower, info: &LaneSets, set_lo: Id, set_hi: Id) -> Id {
    let union = info.sets.iter().fold(0u64, |a, &b| a | b);
    let me = l.lane_index();
    let mut acc = info.ident;
    for j in (0..info.wave_len).filter(|j| union >> j & 1 != 0) {
        let (word, bit) = if j < 32 {
            (info.blo, j)
        } else {
            (info.bhi, j - 32)
        };
        let kb = l.u(bit);
        let one = l.u(1);
        let t = l.uop(Op::ShiftRightLogical, &[word, kb]);
        let t = l.uop(Op::BitwiseAnd, &[t, one]);
        let on_j = l.ne0(t);
        let kj = l.u(j);
        let safe = l.select_u(on_j, kj, me);
        let xj = l.shuffle(l.t.uint, info.masked, safe);
        let xj = l.select_u(on_j, xj, info.ident);
        let sw = if j < 32 { set_lo } else { set_hi };
        let ts = l.uop(Op::ShiftRightLogical, &[sw, kb]);
        let ts = l.uop(Op::BitwiseAnd, &[ts, one]);
        let inc = l.ne0(ts);
        let next = combine(l, info.op, acc, xj);
        acc = l.select_u(inc, next, acc);
    }
    acc
}

fn combine(l: &mut Lower, op: wave::Op, a: Id, b: Id) -> Id {
    use crate::spirv::enums::Glsl;
    use wave::Op as W;
    let uint = l.t.uint;
    match op {
        W::AddU => l.uop(Op::IAdd, &[a, b]),
        W::AddF => {
            let (fa, fb) = (l.tof(a), l.tof(b));
            let r = l.fop(Op::FAdd, &[fa, fb]);
            l.tou(r)
        }
        W::MinU => l.ext(uint, Glsl::UMin, &[a, b]),
        W::MaxU => l.ext(uint, Glsl::UMax, &[a, b]),
        W::MinI => l.ext(uint, Glsl::SMin, &[a, b]),
        W::MaxI => l.ext(uint, Glsl::SMax, &[a, b]),
        W::MinF | W::MaxF => {
            let (fa, fb) = (l.tof(a), l.tof(b));
            let g = if op == W::MinF {
                Glsl::NMin
            } else {
                Glsl::NMax
            };
            let r = l.ext(l.t.float, g, &[fa, fb]);
            l.tou(r)
        }
        W::Or => l.uop(Op::BitwiseOr, &[a, b]),
        W::And => l.uop(Op::BitwiseAnd, &[a, b]),
        W::Xor => l.uop(Op::BitwiseXor, &[a, b]),
        W::AddH => a,
    }
}
