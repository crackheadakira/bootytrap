mod buffer;
pub mod compute;
mod format;
mod format_tables;
mod global;
mod image;
mod insn;
mod joins;
mod lds;
mod valu16;
mod wave;

use crate::cfg_structure::Item;
use crate::spirv::builder::{Id, Module};
use crate::spirv::enums::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, FunctionControl, LoopControl,
    MemoryModel, Op, SelectionControl, StorageClass,
};
use crate::structurize::{Graph, Merge, Term};

const PC_END: u32 = u32::MAX;

/// A compute program's module: decoded and structured by victory-shader, emitted with natural constructs where they
/// express the per-lane graph and the block-number form otherwise
pub fn translate(src: &crate::front::Source) -> Result<Vec<u32>, String> {
    let built =
        std::panic::catch_unwind(|| victory_shader::range::build(&src.code, src.wave64, src.vgprs));
    let (program, structured) = match built {
        Ok(Ok(x)) => x,
        Ok(Err(e)) => return Err(format!("ir: {e}")),
        Err(_) => return Err("ir: panic".into()),
    };
    let s = structured.map_err(|e| format!("structure: {e}"))?;
    translate_built(src, &program, &s)
}

pub fn translate_built(
    src: &crate::front::Source,
    program: &victory_shader::ir::Program,
    s: &victory_shader::structure::Structured,
) -> Result<Vec<u32>, String> {
    let g = crate::structurize::structurize(program.blocks.len(), s)?;
    if crate::structurize::violations(&g).is_empty() {
        return compute::compute_module(src, program, s, Some(&g), None);
    }
    let terms = crate::structurize::lane_terms(program.blocks.len(), s)?;
    let succ: Vec<Vec<usize>> = terms.iter().map(|x| x.succ()).collect();
    let items = crate::cfg_structure::structure(&succ).ok_or("irreducible")?;
    compute::compute_module(src, program, s, None, Some((&terms, &items)))
}

// M1: the structured graph alone, every condition and selector undefined, for spirv-val to judge the structure
pub fn control_flow_module(g: &Graph, local_size: [u32; 3]) -> Vec<u32> {
    let mut m = Module::new();
    m.capability(Capability::Shader);
    m.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = m.void();
    let fty = m.function_type(void);
    let cond = {
        let b = m.bool();
        m.undef(b)
    };
    let selector = {
        let u = m.uint();
        m.undef(u)
    };
    let main = m.id();
    m.entry_point(ExecutionModel::GLCompute, main, "main", &[]);
    m.execution_mode(main, ExecutionMode::LocalSize, &local_size);
    let labels: Vec<Id> = g.nodes.iter().map(|_| m.id()).collect();
    m.emit(
        Op::Function,
        &[void, main, FunctionControl::None.word(), fty],
    );
    for &v in &g.order {
        let n = &g.nodes[v];
        m.emit(Op::Label, &[labels[v]]);
        match n.merge {
            Merge::None => {}
            Merge::Selection(merge) => m.emit(
                Op::SelectionMerge,
                &[labels[merge], SelectionControl::None.word()],
            ),
            Merge::Loop { merge, cont } => m.emit(
                Op::LoopMerge,
                &[labels[merge], labels[cont], LoopControl::None.word()],
            ),
        }
        match &n.term {
            Term::Jump(t) => m.emit(Op::Branch, &[labels[*t]]),
            Term::Branch(a, b) => m.emit(Op::BranchConditional, &[cond, labels[*a], labels[*b]]),
            Term::Switch(arms) => {
                let mut ops = vec![selector, labels[arms[0]]];
                for (i, &a) in arms.iter().enumerate().skip(1) {
                    ops.push(i as u32);
                    ops.push(labels[a]);
                }
                m.emit(Op::Switch, &ops);
            }
            Term::Return => m.emit(Op::Return, &[]),
            Term::Unreachable => m.emit(Op::Unreachable, &[]),
        }
    }
    m.emit(Op::FunctionEnd, &[]);
    m.finish()
}

struct BlockNumbers<'a> {
    m: &'a mut Module,
    terms: &'a [Term],
    pc: Id,
    uint: Id,
    bool_ty: Id,
    cond: Id,
}

impl BlockNumbers<'_> {
    fn number(&mut self, b: u32) -> Id {
        self.m.constant(self.uint, b)
    }

    fn pc_is(&mut self, b: usize) -> Id {
        let v = self.m.id();
        self.m.emit(Op::Load, &[self.uint, v, self.pc]);
        let n = self.number(b as u32);
        let c = self.m.id();
        self.m.emit(Op::IEqual, &[self.bool_ty, c, v, n]);
        c
    }

    fn items(&mut self, items: &[Item]) {
        for item in items {
            match item {
                Item::Block(b) => {
                    let next = match &self.terms[*b] {
                        Term::Jump(t) => self.number(*t as u32),
                        Term::Branch(a, c) => {
                            let (a, c) = (self.number(*a as u32), self.number(*c as u32));
                            let v = self.m.id();
                            self.m.emit(Op::Select, &[self.uint, v, self.cond, a, c]);
                            v
                        }
                        Term::Switch(_) => unreachable!("lane graphs have no dispatch"),
                        Term::Return | Term::Unreachable => self.number(PC_END),
                    };
                    self.m.emit(Op::Store, &[self.pc, next]);
                }
                Item::Guard(b, inner) => {
                    let c = self.pc_is(*b);
                    let (then, merge) = (self.m.id(), self.m.id());
                    self.m
                        .emit(Op::SelectionMerge, &[merge, SelectionControl::None.word()]);
                    self.m.emit(Op::BranchConditional, &[c, then, merge]);
                    self.m.emit(Op::Label, &[then]);
                    self.items(inner);
                    self.m.emit(Op::Branch, &[merge]);
                    self.m.emit(Op::Label, &[merge]);
                }
                Item::Loop(b, inner) => {
                    let (header, body, cont, merge) =
                        (self.m.id(), self.m.id(), self.m.id(), self.m.id());
                    self.m.emit(Op::Branch, &[header]);
                    self.m.emit(Op::Label, &[header]);
                    self.m
                        .emit(Op::LoopMerge, &[merge, cont, LoopControl::None.word()]);
                    self.m.emit(Op::Branch, &[body]);
                    self.m.emit(Op::Label, &[body]);
                    self.items(inner);
                    self.m.emit(Op::Branch, &[cont]);
                    self.m.emit(Op::Label, &[cont]);
                    let c = self.pc_is(*b);
                    self.m.emit(Op::BranchConditional, &[c, header, merge]);
                    self.m.emit(Op::Label, &[merge]);
                }
            }
        }
    }
}

// M1, block-number form (tools/cfg_structure.py): every block stores its successor's number in `pc`, guards and loops
// test it
pub fn block_number_module(terms: &[Term], items: &[Item], local_size: [u32; 3]) -> Vec<u32> {
    let mut m = Module::new();
    m.capability(Capability::Shader);
    m.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = m.void();
    let fty = m.function_type(void);
    let bool_ty = m.bool();
    let cond = m.undef(bool_ty);
    let uint = m.uint();
    let ptr = m.pointer(StorageClass::Function, uint);
    let main = m.id();
    m.entry_point(ExecutionModel::GLCompute, main, "main", &[]);
    m.execution_mode(main, ExecutionMode::LocalSize, &local_size);
    m.emit(
        Op::Function,
        &[void, main, FunctionControl::None.word(), fty],
    );
    let entry = m.id();
    m.emit(Op::Label, &[entry]);
    let pc = m.id();
    m.emit(Op::Variable, &[ptr, pc, StorageClass::Function.word()]);
    let mut e = BlockNumbers {
        m: &mut m,
        terms,
        pc,
        uint,
        bool_ty,
        cond,
    };
    e.items(items);
    m.emit(Op::Return, &[]);
    m.emit(Op::FunctionEnd, &[]);
    m.finish()
}
