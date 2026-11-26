use crate::cfg_structure::Item;
use crate::spirv::builder::{Id, Module, op};
use crate::structurize::{Graph, Merge, Term};

const CAPABILITY_SHADER: u32 = 1;
const ADDRESSING_LOGICAL: u32 = 0;
const MEMORY_GLSL450: u32 = 1;
const MODEL_GLCOMPUTE: u32 = 5;
const MODE_LOCAL_SIZE: u32 = 17;
const SELECTION_NONE: u32 = 0;
const LOOP_NONE: u32 = 0;
const STORAGE_FUNCTION: u32 = 7;
const PC_END: u32 = u32::MAX;

// M1: the structured graph alone, every condition and selector undefined, for spirv-val to judge the structure
pub fn control_flow_module(g: &Graph, local_size: [u32; 3]) -> Vec<u32> {
    let mut m = Module::new();
    m.capability(CAPABILITY_SHADER);
    m.memory_model(ADDRESSING_LOGICAL, MEMORY_GLSL450);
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
    m.entry_point(MODEL_GLCOMPUTE, main, "main", &[]);
    m.execution_mode(main, MODE_LOCAL_SIZE, &local_size);
    let labels: Vec<Id> = g.nodes.iter().map(|_| m.id()).collect();
    m.emit(op::FUNCTION, &[void, main, 0, fty]);
    for &v in &g.order {
        let n = &g.nodes[v];
        m.emit(op::LABEL, &[labels[v]]);
        match n.merge {
            Merge::None => {}
            Merge::Selection(merge) => {
                m.emit(op::SELECTION_MERGE, &[labels[merge], SELECTION_NONE])
            }
            Merge::Loop { merge, cont } => {
                m.emit(op::LOOP_MERGE, &[labels[merge], labels[cont], LOOP_NONE])
            }
        }
        match &n.term {
            Term::Jump(t) => m.emit(op::BRANCH, &[labels[*t]]),
            Term::Branch(a, b) => m.emit(op::BRANCH_CONDITIONAL, &[cond, labels[*a], labels[*b]]),
            Term::Switch(arms) => {
                let mut ops = vec![selector, labels[arms[0]]];
                for (i, &a) in arms.iter().enumerate().skip(1) {
                    ops.push(i as u32);
                    ops.push(labels[a]);
                }
                m.emit(op::SWITCH, &ops);
            }
            Term::Return => m.emit(op::RETURN, &[]),
            Term::Unreachable => m.emit(op::UNREACHABLE, &[]),
        }
    }
    m.emit(op::FUNCTION_END, &[]);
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
        self.m.emit(op::LOAD, &[self.uint, v, self.pc]);
        let n = self.number(b as u32);
        let c = self.m.id();
        self.m.emit(op::IEQUAL, &[self.bool_ty, c, v, n]);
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
                            self.m.emit(op::SELECT, &[self.uint, v, self.cond, a, c]);
                            v
                        }
                        Term::Switch(_) => unreachable!("lane graphs have no dispatch"),
                        Term::Return | Term::Unreachable => self.number(PC_END),
                    };
                    self.m.emit(op::STORE, &[self.pc, next]);
                }
                Item::Guard(b, inner) => {
                    let c = self.pc_is(*b);
                    let (then, merge) = (self.m.id(), self.m.id());
                    self.m.emit(op::SELECTION_MERGE, &[merge, SELECTION_NONE]);
                    self.m.emit(op::BRANCH_CONDITIONAL, &[c, then, merge]);
                    self.m.emit(op::LABEL, &[then]);
                    self.items(inner);
                    self.m.emit(op::BRANCH, &[merge]);
                    self.m.emit(op::LABEL, &[merge]);
                }
                Item::Loop(b, inner) => {
                    let (header, body, cont, merge) =
                        (self.m.id(), self.m.id(), self.m.id(), self.m.id());
                    self.m.emit(op::BRANCH, &[header]);
                    self.m.emit(op::LABEL, &[header]);
                    self.m.emit(op::LOOP_MERGE, &[merge, cont, LOOP_NONE]);
                    self.m.emit(op::BRANCH, &[body]);
                    self.m.emit(op::LABEL, &[body]);
                    self.items(inner);
                    self.m.emit(op::BRANCH, &[cont]);
                    self.m.emit(op::LABEL, &[cont]);
                    let c = self.pc_is(*b);
                    self.m.emit(op::BRANCH_CONDITIONAL, &[c, header, merge]);
                    self.m.emit(op::LABEL, &[merge]);
                }
            }
        }
    }
}

// M1, block-number form (tools/cfg_structure.py): every block stores its successor's number in `pc`, guards and loops
// test it
pub fn block_number_module(terms: &[Term], items: &[Item], local_size: [u32; 3]) -> Vec<u32> {
    let mut m = Module::new();
    m.capability(CAPABILITY_SHADER);
    m.memory_model(ADDRESSING_LOGICAL, MEMORY_GLSL450);
    let void = m.void();
    let fty = m.function_type(void);
    let bool_ty = m.bool();
    let cond = m.undef(bool_ty);
    let uint = m.uint();
    let ptr = m.pointer(STORAGE_FUNCTION, uint);
    let main = m.id();
    m.entry_point(MODEL_GLCOMPUTE, main, "main", &[]);
    m.execution_mode(main, MODE_LOCAL_SIZE, &local_size);
    m.emit(op::FUNCTION, &[void, main, 0, fty]);
    let entry = m.id();
    m.emit(op::LABEL, &[entry]);
    let pc = m.id();
    m.emit(op::VARIABLE, &[ptr, pc, STORAGE_FUNCTION]);
    let mut e = BlockNumbers {
        m: &mut m,
        terms,
        pc,
        uint,
        bool_ty,
        cond,
    };
    e.items(items);
    m.emit(op::RETURN, &[]);
    m.emit(op::FUNCTION_END, &[]);
    m.finish()
}
