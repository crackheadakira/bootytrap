// Native compute scalar state after SPIR-V control flow has been emitted.
use std::collections::VecDeque;
use victory_shader::hash::{HashMap, HashSet};

use crate::spirv::{builder::Id, enums::Op};

type State = HashMap<Id, Id>;

#[derive(Default)]
pub(super) struct ScalarProof {
    pub entry_values: HashSet<Id>,
    // Result of BroadcastFirst -> original register pointer and its private load ID.
    pub reloads: HashMap<Id, (Id, Id)>,
}

struct Block {
    start: usize,
    end: usize,
    successors: Vec<Id>,
}

fn instructions(code: &[u32], start: usize, end: usize) -> impl Iterator<Item = (usize, &[u32])> {
    let mut offset = start;
    std::iter::from_fn(move || {
        if offset == end {
            return None;
        }
        let pos = offset;
        offset += (code[pos] >> 16) as usize;
        Some((pos, &code[pos..offset]))
    })
}

fn is(inst: &[u32], op: Op) -> bool {
    inst[0] & 0xffff == op.word()
}

fn transfer(inst: &[u32], state: &mut State, registers: &HashSet<Id>, uniform: &State) {
    if is(inst, Op::Store) && registers.contains(&inst[1]) {
        if let Some(&value) = uniform.get(&inst[2]) {
            state.insert(inst[1], value);
        } else {
            state.remove(&inst[1]);
        }
    }
}

impl ScalarProof {
    pub fn simplify(&self, code: &mut Vec<u32>, literals: impl IntoIterator<Item = Id>) {
        if self.reloads.is_empty() {
            return;
        }
        let mut uniform: State = self
            .entry_values
            .iter()
            .copied()
            .chain(literals)
            .map(|value| (value, value))
            .collect();
        let registers: HashSet<_> = self.reloads.values().map(|&(reg, _)| reg).collect();
        loop {
            let before = uniform.len();
            for (_, inst) in instructions(code, 0, code.len()) {
                let op = inst[0] & 0xffff;
                let value = if op == Op::CopyObject.word() {
                    uniform.get(&inst[3]).copied()
                } else if op == Op::Select.word() || op == Op::Phi.word() {
                    let (start, stride) = if op == Op::Select.word() {
                        (4, 1)
                    } else {
                        (3, 2)
                    };
                    uniform.get(&inst[start]).copied().filter(|value| {
                        inst[start..]
                            .iter()
                            .step_by(stride)
                            .all(|arm| uniform.get(arm) == Some(value))
                    })
                } else {
                    None
                };
                if let Some(value) = value {
                    uniform.insert(inst[2], value);
                }
            }
            let replaced = self.simplify_once(code, &uniform, &registers);
            if !replaced && before == uniform.len() {
                break;
            }
        }
    }

    fn simplify_once(&self, code: &mut Vec<u32>, uniform: &State, registers: &HashSet<Id>) -> bool {
        let mut blocks: Vec<Block> = Vec::new();
        let mut labels = HashMap::default();
        for (offset, inst) in instructions(code, 0, code.len()) {
            if is(inst, Op::Label) {
                if let Some(previous) = blocks.last_mut() {
                    previous.end = offset;
                }
                labels.insert(inst[1], blocks.len());
                blocks.push(Block {
                    start: offset,
                    end: code.len(),
                    successors: Vec::new(),
                });
            } else if let Some(block) = blocks.last_mut() {
                if is(inst, Op::Branch) {
                    block.successors.push(inst[1]);
                } else if is(inst, Op::BranchConditional) {
                    block.successors.extend(&inst[2..4]);
                } else if is(inst, Op::Switch) {
                    // The emitter's switches use a 32-bit selector.
                    block.successors.push(inst[2]);
                    block.successors.extend(inst[4..].iter().step_by(2));
                }
            }
        }
        let mut incoming = vec![None; blocks.len()];
        incoming[0] = Some(State::default());
        let mut queue = VecDeque::from([0]);
        while let Some(index) = queue.pop_front() {
            let block = &blocks[index];
            let mut out = incoming[index].as_ref().unwrap().clone();
            for (_, inst) in instructions(code, block.start, block.end) {
                transfer(inst, &mut out, registers, uniform);
            }
            for &label in &block.successors {
                let next = labels[&label];
                if let Some(state) = &mut incoming[next] {
                    let before = state.len();
                    state.retain(|reg, value| out.get(reg) == Some(value));
                    if state.len() != before {
                        queue.push_back(next);
                    }
                } else {
                    incoming[next] = Some(out.clone());
                    queue.push_back(next);
                }
            }
        }

        let mut replace = HashMap::default();
        let mut drop_loads = HashSet::default();
        for (block, state) in blocks.iter().zip(incoming) {
            let Some(mut state) = state else { continue };
            for (offset, inst) in instructions(code, block.start, block.end) {
                transfer(inst, &mut state, registers, uniform);
                if is(inst, Op::GroupNonUniformBroadcastFirst)
                    && let Some(&(reg, load)) = self.reloads.get(&inst[2])
                    && let Some(&value) = state.get(&reg)
                {
                    replace.insert(offset, value);
                    drop_loads.insert(load);
                }
            }
        }
        if replace.is_empty() {
            return false;
        }
        let mut compact = Vec::with_capacity(code.len());
        for (offset, inst) in instructions(code, 0, code.len()) {
            if let Some(&value) = replace.get(&offset) {
                compact.extend([(4 << 16) | Op::CopyObject.word(), inst[1], inst[2], value]);
            } else if !is(inst, Op::Load) || !drop_loads.contains(&inst[2]) {
                compact.extend(inst);
            }
        }
        *code = compact;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::builder::Module;

    #[test]
    fn uniform_reload_proves_a_second_reload_after_a_join() {
        let mut m = Module::new();
        let ty = m.uint();
        let mut proof = ScalarProof::default();
        let ptr = 40;
        let literal = 41;
        m.emit(Op::Label, &[42]);
        m.emit(Op::Store, &[ptr, literal]);
        let first_load = m.value(Op::Load, ty, &[ptr]);
        let first = m.value(Op::GroupNonUniformBroadcastFirst, ty, &[47, first_load]);
        proof.reloads.insert(first, (ptr, first_load));
        m.emit(Op::BranchConditional, &[48, 43, 44]);
        m.emit(Op::Label, &[43]);
        m.emit(Op::Store, &[ptr, first]);
        m.emit(Op::Branch, &[45]);
        m.emit(Op::Label, &[44]);
        m.emit(Op::Branch, &[45]);
        m.emit(Op::Label, &[45]);
        let load = m.value(Op::Load, ty, &[ptr]);
        let second = m.value(Op::GroupNonUniformBroadcastFirst, ty, &[47, load]);
        proof.reloads.insert(second, (ptr, load));
        proof.simplify(&mut m.code, [literal]);
        let copies: Vec<_> = instructions(&m.code, 0, m.code.len())
            .filter(|(_, inst)| is(inst, Op::CopyObject))
            .map(|(_, inst)| (inst[2], inst[3]))
            .collect();
        assert_eq!(copies, [(first, literal), (second, literal)]);
    }

    #[test]
    fn all_reachable_paths_must_agree_even_across_backedges() {
        // The second predecessor is either a diamond arm leaving entry or a backedge from the reload.
        for loop_back in [false, true] {
            for incoming in [None, Some(40), Some(41), Some(99)] {
                let mut m = Module::new();
                let ty = m.uint();
                let (ptr, entry, left, other, join) = (10, 11, 12, 13, 14);
                m.emit(Op::Label, &[entry]);
                if loop_back {
                    m.emit(Op::Branch, &[left]);
                } else {
                    m.emit(Op::BranchConditional, &[98, left, other]);
                }
                m.emit(Op::Label, &[left]);
                m.emit(Op::Store, &[ptr, 40]);
                m.emit(Op::Branch, &[join]);
                m.emit(Op::Label, &[other]);
                if let Some(value) = incoming {
                    m.emit(Op::Store, &[ptr, value]);
                }
                m.emit(Op::Branch, &[join]);
                m.emit(Op::Label, &[join]);
                let load = m.value(Op::Load, ty, &[ptr]);
                let broadcast = m.value(Op::GroupNonUniformBroadcastFirst, ty, &[97, load]);
                if loop_back {
                    m.emit(Op::Branch, &[other]);
                } else {
                    m.emit(Op::Return, &[]);
                }
                let mut proof = ScalarProof::default();
                proof.reloads.insert(broadcast, (ptr, load));
                proof.simplify(&mut m.code, [40, 41]);
                let removed = instructions(&m.code, 0, m.code.len())
                    .any(|(_, inst)| is(inst, Op::CopyObject));
                assert_eq!(
                    removed,
                    incoming == Some(40) || (loop_back && incoming.is_none())
                );
            }
        }
    }
}
