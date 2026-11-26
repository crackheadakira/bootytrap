use std::collections::{HashMap, HashSet};

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{EXEC, Program, Reg, Value};
use victory_shader::structure::{Atom, LaneExit, Structured};

// VIctory lower.rs uniform_join: every branch into the block is on SCC values, or on compares of scalars and
// constants, which every lane computes alike
fn uniform_join(p: &Program, st: &Structured, b: usize, scalar_cmp: &HashSet<Value>) -> bool {
    p.blocks[b].preds.iter().all(|&q| match st.exits[q] {
        LaneExit::Branch {
            when,
            taken,
            not_taken,
        } if taken != not_taken => st.bools.support(when).iter().all(|a| match a {
            Atom::Uniform(_) => true,
            Atom::Lane(v) => scalar_cmp.contains(v),
            _ => false,
        }),
        _ => true,
    })
}

// Compare results whose operands are all scalars or constants
fn scalar_compares(p: &Program) -> HashSet<Value> {
    let mut out = HashSet::new();
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        let Fields::Valu(v) = &inst.fields else {
            continue;
        };
        if !inst.name().starts_with("v_cmp") || v.dpp.is_some() || v.sdwa.is_some() {
            continue;
        }
        if v.src.iter().all(|o| !matches!(o, Operand::Vector { .. })) {
            out.extend(inst.writes.iter().map(|w| w.1));
        }
    }
    out
}

/// Per-lane joins of scalar registers whose forward edges carry different values, by block: on the console the
/// wave ran every block a lane passed through, scalar writes included, so every lane sees the value of the latest
/// one in code order
pub fn console_joins(p: &Program, st: &Structured) -> HashMap<usize, Vec<Reg>> {
    let scalar_cmp = scalar_compares(p);
    let is_mask = |v: Value| {
        st.masks.contains_key(&v) || st.highs.contains_key(&v) || st.other.contains_key(&v)
    };
    let mut out: HashMap<usize, Vec<Reg>> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        if uniform_join(p, st, b, &scalar_cmp) {
            continue;
        }
        for phi in &block.phis {
            let scalar = matches!(phi.reg, Reg::Scc) || matches!(phi.reg, Reg::S(c) if c < 106);
            if !scalar || matches!(phi.reg, Reg::S(EXEC) | Reg::S(127)) {
                continue;
            }
            if is_mask(phi.value) || phi.args.iter().any(|&a| is_mask(a)) {
                continue;
            }
            let forward: Vec<Value> = block
                .preds
                .iter()
                .zip(&phi.args)
                .filter(|&(&q, _)| q < b)
                .map(|(_, &a)| a)
                .collect();
            if forward.windows(2).any(|w| w[0] != w[1]) {
                out.entry(b).or_default().push(phi.reg);
            }
        }
    }
    out
}
