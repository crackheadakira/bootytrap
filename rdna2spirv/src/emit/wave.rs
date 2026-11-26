use std::collections::{HashMap, HashSet};

use victory_shader::emit::wave::{self, Section, Shape};
use victory_shader::gfx10::Fields;
use victory_shader::ir::{Inst, Program, Reg, Value};
use victory_shader::structure::Structured;

use super::compute::Lower;
use crate::spirv::builder::Id;
use crate::spirv::enums::{Capability, Op, Scope};

// GroupOperation
const REDUCE: u32 = 0;
const INCLUSIVE_SCAN: u32 = 1;
const EXCLUSIVE_SCAN: u32 = 2;

/// Values a whole-wave section writes that something outside it reads, a phi included (VIctory lower.rs
/// find_sections)
pub fn section_out(p: &Program, st: &Structured) -> HashSet<Value> {
    let mut inside: HashMap<Value, (usize, usize, usize)> = HashMap::new();
    // Instructions inside a section, simulated rather than run: their reads count through the shapes
    let mut simulated: HashSet<(usize, usize)> = HashSet::new();
    let mut referenced: HashSet<Value> = HashSet::new();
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
    let mut out = HashSet::new();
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
    let mut before: HashMap<Value, Id> = HashMap::new();
    for inst in insts {
        for &(reg, v) in &inst.reads {
            if !written.contains(&v) && !before.contains_key(&v) {
                let x = l.get(reg);
                before.insert(v, x);
            }
        }
    }
    // Scalar instructions don't depend on EXEC: lowered as anywhere, when what they read is known
    let mut computed: HashSet<Value> = HashSet::new();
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
                l.unsupported.insert("wave-section:unsimulated".into());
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
    Ok(if float {
        let f = l.tof(x);
        let r = l.op(opcode, l.t.float, &[scope, group, f]);
        l.tou(r)
    } else {
        l.op(opcode, l.t.uint, &[scope, group, x])
    })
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
