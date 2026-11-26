use std::collections::HashMap;

pub type Id = u32;

pub mod op {
    pub const NAME: u16 = 5;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const CONSTANT: u16 = 43;
    pub const UNDEF: u16 = 1;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_END: u16 = 56;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const SELECT: u16 = 169;
    pub const IEQUAL: u16 = 170;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const SWITCH: u16 = 251;
    pub const RETURN: u16 = 253;
    pub const UNREACHABLE: u16 = 255;
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    Void,
    Bool,
    Int(u32, bool),
    Float(u32),
    Vector(Id, u32),
    Pointer(u32, Id),
    Function(Id),
    Constant(Id, u32),
    True,
    False,
    Undef(Id),
}

#[derive(Default)]
pub struct Module {
    next: Id,
    capabilities: Vec<u32>,
    extensions: Vec<u32>,
    imports: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    modes: Vec<u32>,
    names: Vec<u32>,
    decorations: Vec<u32>,
    globals: Vec<u32>,
    pub code: Vec<u32>,
    interned: HashMap<Key, Id>,
}

fn words(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | u32::from(opcode));
    out.extend_from_slice(operands);
}

pub fn string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

impl Module {
    pub fn new() -> Module {
        Module {
            next: 1,
            ..Module::default()
        }
    }

    pub fn id(&mut self) -> Id {
        self.next += 1;
        self.next - 1
    }

    pub fn capability(&mut self, cap: u32) {
        words(&mut self.capabilities, op::CAPABILITY, &[cap]);
    }

    pub fn memory_model(&mut self, addressing: u32, memory: u32) {
        words(
            &mut self.memory_model,
            op::MEMORY_MODEL,
            &[addressing, memory],
        );
    }

    pub fn entry_point(&mut self, model: u32, f: Id, name: &str, interface: &[Id]) {
        let mut ops = vec![model, f];
        ops.extend(string(name));
        ops.extend_from_slice(interface);
        words(&mut self.entry_points, op::ENTRY_POINT, &ops);
    }

    pub fn execution_mode(&mut self, f: Id, mode: u32, literals: &[u32]) {
        let mut ops = vec![f, mode];
        ops.extend_from_slice(literals);
        words(&mut self.modes, op::EXECUTION_MODE, &ops);
    }

    pub fn name(&mut self, target: Id, name: &str) {
        let mut ops = vec![target];
        ops.extend(string(name));
        words(&mut self.names, op::NAME, &ops);
    }

    fn intern(&mut self, key: Key, opcode: u16, operands: &[u32], typed: bool) -> Id {
        if let Some(&id) = self.interned.get(&key) {
            return id;
        }
        let id = self.id();
        let mut ops = Vec::with_capacity(operands.len() + 1);
        if typed {
            ops.push(operands[0]);
            ops.push(id);
            ops.extend_from_slice(&operands[1..]);
        } else {
            ops.push(id);
            ops.extend_from_slice(operands);
        }
        words(&mut self.globals, opcode, &ops);
        self.interned.insert(key, id);
        id
    }

    pub fn void(&mut self) -> Id {
        self.intern(Key::Void, op::TYPE_VOID, &[], false)
    }

    pub fn bool(&mut self) -> Id {
        self.intern(Key::Bool, op::TYPE_BOOL, &[], false)
    }

    pub fn int(&mut self, width: u32, signed: bool) -> Id {
        self.intern(
            Key::Int(width, signed),
            op::TYPE_INT,
            &[width, u32::from(signed)],
            false,
        )
    }

    pub fn uint(&mut self) -> Id {
        self.int(32, false)
    }

    pub fn float(&mut self, width: u32) -> Id {
        self.intern(Key::Float(width), op::TYPE_FLOAT, &[width], false)
    }

    pub fn vector(&mut self, component: Id, count: u32) -> Id {
        self.intern(
            Key::Vector(component, count),
            op::TYPE_VECTOR,
            &[component, count],
            false,
        )
    }

    pub fn pointer(&mut self, storage: u32, pointee: Id) -> Id {
        self.intern(
            Key::Pointer(storage, pointee),
            op::TYPE_POINTER,
            &[storage, pointee],
            false,
        )
    }

    pub fn function_type(&mut self, ret: Id) -> Id {
        self.intern(Key::Function(ret), op::TYPE_FUNCTION, &[ret], false)
    }

    pub fn constant(&mut self, ty: Id, value: u32) -> Id {
        self.intern(Key::Constant(ty, value), op::CONSTANT, &[ty, value], true)
    }

    pub fn constant_bool(&mut self, value: bool) -> Id {
        let ty = self.bool();
        if value {
            self.intern(Key::True, op::CONSTANT_TRUE, &[ty], true)
        } else {
            self.intern(Key::False, op::CONSTANT_FALSE, &[ty], true)
        }
    }

    pub fn undef(&mut self, ty: Id) -> Id {
        self.intern(Key::Undef(ty), op::UNDEF, &[ty], true)
    }

    pub fn emit(&mut self, opcode: u16, operands: &[u32]) {
        words(&mut self.code, opcode, operands);
    }

    pub fn finish(self) -> Vec<u32> {
        let mut out = vec![0x0723_0203, 0x0001_0600, 0, self.next, 0];
        for part in [
            &self.capabilities,
            &self.extensions,
            &self.imports,
            &self.memory_model,
            &self.entry_points,
            &self.modes,
            &self.names,
            &self.decorations,
            &self.globals,
            &self.code,
        ] {
            out.extend_from_slice(part);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::op;

    #[test]
    fn opcodes_match_the_grammar() {
        let named = [
            ("OpName", op::NAME),
            ("OpExtInstImport", op::EXT_INST_IMPORT),
            ("OpMemoryModel", op::MEMORY_MODEL),
            ("OpEntryPoint", op::ENTRY_POINT),
            ("OpExecutionMode", op::EXECUTION_MODE),
            ("OpCapability", op::CAPABILITY),
            ("OpTypeVoid", op::TYPE_VOID),
            ("OpTypeBool", op::TYPE_BOOL),
            ("OpTypeInt", op::TYPE_INT),
            ("OpTypeFloat", op::TYPE_FLOAT),
            ("OpTypeVector", op::TYPE_VECTOR),
            ("OpTypePointer", op::TYPE_POINTER),
            ("OpTypeFunction", op::TYPE_FUNCTION),
            ("OpConstantTrue", op::CONSTANT_TRUE),
            ("OpConstantFalse", op::CONSTANT_FALSE),
            ("OpConstant", op::CONSTANT),
            ("OpUndef", op::UNDEF),
            ("OpFunction", op::FUNCTION),
            ("OpFunctionEnd", op::FUNCTION_END),
            ("OpVariable", op::VARIABLE),
            ("OpLoad", op::LOAD),
            ("OpStore", op::STORE),
            ("OpSelect", op::SELECT),
            ("OpIEqual", op::IEQUAL),
            ("OpPhi", op::PHI),
            ("OpLoopMerge", op::LOOP_MERGE),
            ("OpSelectionMerge", op::SELECTION_MERGE),
            ("OpLabel", op::LABEL),
            ("OpBranch", op::BRANCH),
            ("OpBranchConditional", op::BRANCH_CONDITIONAL),
            ("OpSwitch", op::SWITCH),
            ("OpReturn", op::RETURN),
            ("OpUnreachable", op::UNREACHABLE),
        ];
        for (name, code) in named {
            let grammar = super::super::tables::INSTRUCTIONS
                .iter()
                .find(|i| i.name == name)
                .unwrap_or_else(|| panic!("{name} not in the grammar"));
            assert_eq!(u32::from(code), grammar.opcode as u32, "{name}");
        }
    }
}
