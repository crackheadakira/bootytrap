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

/// Per-lane joins of scalar registers whose forward edges carry different values, by block. The console wave is one
/// thread of control: it took one side of every branch, and its scalar registers at the join hold what that path
/// wrote. Lanes that rode along on the other side (outside EXEC) carry copies the wave never had, so every lane
/// takes the value of a lane that followed the wave's path (wave_tests, compute.rs wave_path and console_merge).
/// Lane masks too: a compare stores the exact ballot of the lanes that ran it, the console's value, and each lane's
/// bit is read from the merged value. At a loop header only data: a lane mask carried around a loop is the loop's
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
        let header = block.preds.iter().any(|&q| q >= b);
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
            if header && !vcc && forward.iter().all(|&a| is_mask(a)) {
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
fn is_lane_mask(st: &Structured, v: Value) -> bool {
    let low = st.highs.get(&v).copied().unwrap_or(v);
    st.masks.contains_key(&low)
}

/// EXEC joined per lane with different values, by block: the low register. A lane's bit of EXEC is whether it runs,
/// so the wave's EXEC at the join is the ballot of every lane's own bit (compute.rs mask_merge). Forward joins only:
/// at a loop header the lanes that already left are elsewhere and would drop out
pub fn exec_joins(p: &Program, st: &Structured) -> HashMap<usize, Vec<(Value, Reg)>> {
    let scalar_cmp = scalar_compares(p);
    let mut out: HashMap<usize, Vec<(Value, Reg)>> = HashMap::default();
    for (b, block) in p.blocks.iter().enumerate() {
        if uniform_join(p, st, b, &scalar_cmp) || block.preds.iter().any(|&q| q >= b) {
            continue;
        }
        let Some(phi) = block.phis.iter().find(|ph| ph.reg == Reg::S(EXEC)) else {
            continue;
        };
        let forward: Vec<Value> = block
            .preds
            .iter()
            .zip(&phi.args)
            .filter(|&(&q, _)| q < b)
            .map(|(_, &a)| a)
            .collect();
        if forward.windows(2).all(|w| w[0] == w[1]) || !forward.iter().all(|&a| is_lane_mask(st, a)) {
            continue;
        }
        out.entry(b).or_default().push((phi.value, phi.reg));
    }
    out
}

/// Whether block `b` leaves on a branch each lane decides for itself: a wave-wide test of a lane mask (execz, vccz,
/// SCC of a mask operation) that the structure turned into the lane's own bit
fn per_lane_branch(st: &Structured, b: usize, scalar_cmp: &HashSet<Value>) -> bool {
    match st.exits[b] {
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
    }
}

/// The blocks that leave on a per-lane branch: there the wave took the side any lane's bit chose, and the lanes on
/// the other side leave its path (compute.rs wave_path)
pub fn wave_tests(p: &Program, st: &Structured) -> HashSet<usize> {
    let scalar_cmp = scalar_compares(p);
    (0..p.blocks.len())
        .filter(|&b| per_lane_branch(st, b, &scalar_cmp))
        .collect()
}

/// Where lanes that went different ways meet again, by block: a block (not a loop header) with forward edges from
/// two predecessors, or a loop's exit target, where lanes that left in different iterations wait for the wave. The
/// on-path flag is settled there (compute.rs console_merge)
pub fn path_joins(p: &Program, st: &Structured) -> HashSet<usize> {
    let scalar_cmp = scalar_compares(p);
    // (header, latch) of each loop, by the back edge to its header
    let loops: Vec<(usize, usize)> = (0..p.blocks.len())
        .filter_map(|h| {
            p.blocks[h]
                .preds
                .iter()
                .copied()
                .filter(|&q| q >= h)
                .max()
                .map(|latch| (h, latch))
        })
        .collect();
    let mut out = HashSet::default();
    for (b, block) in p.blocks.iter().enumerate() {
        if block.preds.iter().any(|&q| q >= b) || uniform_join(p, st, b, &scalar_cmp) {
            continue;
        }
        let mut forward: Vec<usize> = block.preds.iter().copied().filter(|&q| q < b).collect();
        forward.sort_unstable();
        forward.dedup();
        let loop_exit = forward
            .iter()
            .any(|&q| loops.iter().any(|&(h, l)| (h..=l).contains(&q) && !(h..=l).contains(&b)));
        if forward.len() >= 2 || loop_exit {
            out.insert(b);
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
        let per_lane = (h..=latch).any(|b| per_lane_branch(st, b, &scalar_cmp));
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
