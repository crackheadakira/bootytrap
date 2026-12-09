use victory_shader::hash::{HashMap, HashSet};

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{EXEC, Program, Reg, VCC, Value};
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
    let mut out = HashSet::default();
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
    let mut out: HashMap<usize, Vec<Reg>> = HashMap::default();
    for (b, block) in p.blocks.iter().enumerate() {
        if uniform_join(p, st, b, &scalar_cmp) {
            continue;
        }
        for phi in &block.phis {
            let vcc = matches!(phi.reg, Reg::S(c) if c == VCC || (p.wave64 && c == VCC + 1));
            let scalar = matches!(phi.reg, Reg::Scc) || matches!(phi.reg, Reg::S(c) if c < VCC);
            if !scalar && !vcc {
                continue;
            }
            let forward: Vec<Value> = block
                .preds
                .iter()
                .zip(&phi.args)
                .filter(|&(&q, _)| q < b)
                .map(|(_, &a)| a)
                .collect();
            // A compare's VCC ballot is one wave register. A lane bypassing the
            // compare keeps its old local copy, which cannot own the joined VCC.
            // Lane masks on every path are mask_joins'; a register that holds a mask on one path and data on another
            // (test16: s10, the heap pointer, swapped through a mask register) is joined as data, the console's
            // latest write in code order
            if !vcc && forward.iter().all(|&a| is_mask(a)) {
                continue;
            }
            if forward.windows(2).any(|w| w[0] != w[1]) {
                out.entry(b).or_default().push(phi.reg);
            }
        }
    }
    out
}

/// A lane mask derived from EXEC and compares (its low word's value)
fn is_mask(st: &Structured, v: Value) -> bool {
    let low = st.highs.get(&v).copied().unwrap_or(v);
    st.masks.contains_key(&low)
}

/// Lane masks (EXEC, saved masks, compare results other than VCC) joined per lane with different values, by block:
/// the low register of each. A lane's copy is right only for its own bit (VIctory's model: SCC of a mask operation is
/// the lane's own bit); read as the wave's mask it must be rebuilt from every lane's own bit, or the first lane's
/// copy stands for all (cap4 meshlet culler: a wave lost every meshlet when lane 0 was culled)
pub fn mask_joins(p: &Program, st: &Structured) -> HashMap<usize, Vec<(Value, Reg)>> {
    let scalar_cmp = scalar_compares(p);
    let mut out: HashMap<usize, Vec<(Value, Reg)>> = HashMap::default();
    for (b, block) in p.blocks.iter().enumerate() {
        // A ballot sees only the lanes at the join: at a forward join a lane not there is not in EXEC there, but at a
        // loop header the lanes that already left are elsewhere and would drop out of the loop's carried masks
        if uniform_join(p, st, b, &scalar_cmp) || block.preds.iter().any(|&q| q >= b) {
            continue;
        }
        let mut bases: Vec<u8> = Vec::new();
        for phi in &block.phis {
            let Reg::S(c) = phi.reg else {
                continue;
            };
            if c == VCC || (p.wave64 && c == VCC + 1) || !(c < VCC || c == EXEC || c == EXEC + 1) {
                continue;
            }
            // Only a mask derived from EXEC and compare results is right in a lane for that lane's own bit; a
            // constant, select or other opaque mask the console wrote for the whole wave is not
            if !is_mask(st, phi.value) {
                continue;
            }
            let forward: Vec<Value> = block
                .preds
                .iter()
                .zip(&phi.args)
                .filter(|&(&q, _)| q < b)
                .map(|(_, &a)| a)
                .collect();
            if forward.windows(2).all(|w| w[0] == w[1]) {
                continue;
            }
            // Every value joined a mask: one from a path where the register held data (a pointer swapped through
            // it, test16's s10 = heap 0xdfc00000) rebuilt as a mask is that data ANDed with EXEC (0x03c00000)
            if !forward.iter().all(|&a| is_mask(st, a)) {
                continue;
            }
            let base = if p.wave64 { c & !1 } else { c };
            if !bases.contains(&base) {
                bases.push(base);
            }
        }
        for base in bases {
            // the low word's phi names the lane's bit; a pair whose low word is not joined has none
            if let Some(phi) = block.phis.iter().find(|ph| ph.reg == Reg::S(base)) {
                out.entry(b).or_default().push((phi.value, phi.reg));
            }
        }
    }
    out
}

/// Loops a lane can leave on its own (a branch on per-lane data), by header: the scalar registers the body writes.
/// On the console the wave kept running the body for the lanes still in it, so after the loop every lane sees the
/// values of the last iteration any lane ran
pub fn divergent_loops(p: &Program, st: &Structured) -> HashMap<usize, Vec<Reg>> {
    let scalar_cmp = scalar_compares(p);
    let mut out = HashMap::default();
    for h in 0..p.blocks.len() {
        let Some(latch) = p.blocks[h].preds.iter().copied().filter(|&q| q >= h).max() else {
            continue;
        };
        let per_lane = (h..=latch).any(|b| match st.exits[b] {
            LaneExit::Branch {
                when,
                taken,
                not_taken,
            } if taken != not_taken => st.bools.support(when).iter().any(|a| match a {
                Atom::Uniform(_) => false,
                Atom::Lane(v) => !scalar_cmp.contains(v),
                _ => true,
            }),
            _ => false,
        });
        if !per_lane {
            continue;
        }
        let mut regs: Vec<Reg> = p.blocks[h..=latch]
            .iter()
            .flat_map(|b| {
                b.phis
                    .iter()
                    .map(|ph| ph.reg)
                    .chain(b.insts.iter().flat_map(|i| i.writes.iter().map(|w| w.0)))
            })
            .filter(|r| matches!(r, Reg::Scc) || matches!(r, Reg::S(c) if *c < 106))
            .collect();
        regs.sort_unstable();
        regs.dedup();
        if !regs.is_empty() {
            out.insert(h, regs);
        }
    }
    out
}
