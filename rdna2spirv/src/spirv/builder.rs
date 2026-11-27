use std::collections::HashMap;

use super::enums::{
    AddressingModel, Capability, Decoration, Dim, ExecutionMode, ExecutionModel, ImageFormat,
    MemoryModel, Op, StorageClass,
};

pub type Id = u32;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    Void,
    Bool,
    Int(u32, bool),
    Float(u32),
    Vector(Id, u32),
    Pointer(StorageClass, Id),
    Function(Id),
    Array(Id, Id),
    RuntimeArray(Id),
    Image(Id, u32, u32, u32, u32),
    Sampler,
    SampledImage(Id),
    Pair(Id),
    Constant(Id, u32),
    Constant64(Id, u64),
    True,
    False,
    Undef(Id),
    Null(Id),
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
    // Function code instructions that write memory or variables: stores, image writes, atomics
    pub effects: usize,
}

fn writes_memory(op: Op) -> bool {
    matches!(
        op,
        Op::Store
            | Op::ImageWrite
            | Op::AtomicAnd
            | Op::AtomicOr
            | Op::AtomicXor
            | Op::AtomicExchange
            | Op::AtomicCompareExchange
            | Op::AtomicIAdd
            | Op::AtomicISub
            | Op::AtomicSMin
            | Op::AtomicUMin
            | Op::AtomicSMax
            | Op::AtomicUMax
    )
}

fn words(out: &mut Vec<u32>, opcode: Op, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | opcode.word());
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

    pub fn capability(&mut self, cap: Capability) {
        words(&mut self.capabilities, Op::Capability, &[cap.word()]);
    }

    pub fn memory_model(&mut self, addressing: AddressingModel, memory: MemoryModel) {
        words(
            &mut self.memory_model,
            Op::MemoryModel,
            &[addressing.word(), memory.word()],
        );
    }

    pub fn entry_point(&mut self, model: ExecutionModel, f: Id, name: &str, interface: &[Id]) {
        let mut ops = vec![model.word(), f];
        ops.extend(string(name));
        ops.extend_from_slice(interface);
        words(&mut self.entry_points, Op::EntryPoint, &ops);
    }

    pub fn execution_mode(&mut self, f: Id, mode: ExecutionMode, literals: &[u32]) {
        let mut ops = vec![f, mode.word()];
        ops.extend_from_slice(literals);
        words(&mut self.modes, Op::ExecutionMode, &ops);
    }

    pub fn name(&mut self, target: Id, name: &str) {
        let mut ops = vec![target];
        ops.extend(string(name));
        words(&mut self.names, Op::Name, &ops);
    }

    fn intern(&mut self, key: Key, opcode: Op, operands: &[u32], typed: bool) -> Id {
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
        self.intern(Key::Void, Op::TypeVoid, &[], false)
    }

    pub fn bool(&mut self) -> Id {
        self.intern(Key::Bool, Op::TypeBool, &[], false)
    }

    pub fn int(&mut self, width: u32, signed: bool) -> Id {
        self.intern(
            Key::Int(width, signed),
            Op::TypeInt,
            &[width, u32::from(signed)],
            false,
        )
    }

    pub fn uint(&mut self) -> Id {
        self.int(32, false)
    }

    pub fn float(&mut self, width: u32) -> Id {
        self.intern(Key::Float(width), Op::TypeFloat, &[width], false)
    }

    pub fn vector(&mut self, component: Id, count: u32) -> Id {
        self.intern(
            Key::Vector(component, count),
            Op::TypeVector,
            &[component, count],
            false,
        )
    }

    pub fn pointer(&mut self, storage: StorageClass, pointee: Id) -> Id {
        self.intern(
            Key::Pointer(storage, pointee),
            Op::TypePointer,
            &[storage.word(), pointee],
            false,
        )
    }

    pub fn function_type(&mut self, ret: Id) -> Id {
        self.intern(Key::Function(ret), Op::TypeFunction, &[ret], false)
    }

    pub fn constant(&mut self, ty: Id, value: u32) -> Id {
        self.intern(Key::Constant(ty, value), Op::Constant, &[ty, value], true)
    }

    pub fn constant64(&mut self, ty: Id, value: u64) -> Id {
        self.intern(
            Key::Constant64(ty, value),
            Op::Constant,
            &[ty, value as u32, (value >> 32) as u32],
            true,
        )
    }

    pub fn constant_bool(&mut self, value: bool) -> Id {
        let ty = self.bool();
        if value {
            self.intern(Key::True, Op::ConstantTrue, &[ty], true)
        } else {
            self.intern(Key::False, Op::ConstantFalse, &[ty], true)
        }
    }

    pub fn constant_null(&mut self, ty: Id) -> Id {
        self.intern(Key::Null(ty), Op::ConstantNull, &[ty], true)
    }

    pub fn undef(&mut self, ty: Id) -> Id {
        self.intern(Key::Undef(ty), Op::Undef, &[ty], true)
    }

    pub fn emit(&mut self, opcode: Op, operands: &[u32]) {
        self.effects += usize::from(writes_memory(opcode));
        words(&mut self.code, opcode, operands);
    }

    /// An array type of its own, never shared: a layout decoration on another array of the same shape stays off it
    pub fn array_unique(&mut self, element: Id, length: Id) -> Id {
        let id = self.id();
        words(&mut self.globals, Op::TypeArray, &[id, element, length]);
        id
    }

    pub fn array(&mut self, element: Id, length: Id) -> Id {
        self.intern(
            Key::Array(element, length),
            Op::TypeArray,
            &[element, length],
            false,
        )
    }

    /// OpTypeImage: sampled type, Dim, arrayed, sampled (1 sampled, 2 storage), format; never depth or multisampled
    pub fn image_type(
        &mut self,
        sampled_ty: Id,
        dim: Dim,
        arrayed: bool,
        sampled: u32,
        format: ImageFormat,
    ) -> Id {
        let key = Key::Image(
            sampled_ty,
            dim.word(),
            u32::from(arrayed),
            sampled,
            format.word(),
        );
        self.intern(
            key,
            Op::TypeImage,
            &[
                sampled_ty,
                dim.word(),
                0,
                u32::from(arrayed),
                0,
                sampled,
                format.word(),
            ],
            false,
        )
    }

    pub fn sampler_type(&mut self) -> Id {
        self.intern(Key::Sampler, Op::TypeSampler, &[], false)
    }

    pub fn sampled_image_type(&mut self, image: Id) -> Id {
        self.intern(
            Key::SampledImage(image),
            Op::TypeSampledImage,
            &[image],
            false,
        )
    }

    /// A runtime array of descriptors: no stride
    pub fn descriptor_array(&mut self, element: Id) -> Id {
        let id = self.id();
        words(&mut self.globals, Op::TypeRuntimeArray, &[id, element]);
        id
    }

    /// A function type with parameters, not shared
    pub fn function_type_params(&mut self, ret: Id, params: &[Id]) -> Id {
        let id = self.id();
        let mut ops = vec![id, ret];
        ops.extend_from_slice(params);
        words(&mut self.globals, Op::TypeFunction, &ops);
        id
    }

    /// A runtime array with its ArrayStride decoration
    pub fn runtime_array(&mut self, element: Id, stride: u32) -> Id {
        if let Some(&id) = self.interned.get(&Key::RuntimeArray(element)) {
            return id;
        }
        let id = self.intern(
            Key::RuntimeArray(element),
            Op::TypeRuntimeArray,
            &[element],
            false,
        );
        self.decorate(id, Decoration::ArrayStride, &[stride]);
        id
    }

    /// A struct of two members of one type, shared (the result of OpIAddCarry and the like)
    pub fn struct_type_cached2(&mut self, member: Id) -> Id {
        self.intern(Key::Pair(member), Op::TypeStruct, &[member, member], false)
    }

    pub fn struct_type(&mut self, members: &[Id]) -> Id {
        let id = self.id();
        let mut ops = vec![id];
        ops.extend_from_slice(members);
        words(&mut self.globals, Op::TypeStruct, &ops);
        id
    }

    pub fn constant_composite(&mut self, ty: Id, parts: &[Id]) -> Id {
        let id = self.id();
        let mut ops = vec![ty, id];
        ops.extend_from_slice(parts);
        words(&mut self.globals, Op::ConstantComposite, &ops);
        id
    }

    pub fn global_variable_init(&mut self, ptr: Id, storage: StorageClass, init: Id) -> Id {
        let id = self.id();
        words(
            &mut self.globals,
            Op::Variable,
            &[ptr, id, storage.word(), init],
        );
        id
    }

    pub fn global_variable(&mut self, ptr: Id, storage: StorageClass) -> Id {
        let id = self.id();
        words(&mut self.globals, Op::Variable, &[ptr, id, storage.word()]);
        id
    }

    pub fn decorate(&mut self, target: Id, decoration: Decoration, literals: &[u32]) {
        let mut ops = vec![target, decoration.word()];
        ops.extend_from_slice(literals);
        words(&mut self.decorations, Op::Decorate, &ops);
    }

    pub fn member_decorate(
        &mut self,
        target: Id,
        member: u32,
        decoration: Decoration,
        literals: &[u32],
    ) {
        let mut ops = vec![target, member, decoration.word()];
        ops.extend_from_slice(literals);
        words(&mut self.decorations, Op::MemberDecorate, &ops);
    }

    pub fn ext_inst_import(&mut self, name: &str) -> Id {
        let id = self.id();
        let mut ops = vec![id];
        ops.extend(string(name));
        words(&mut self.imports, Op::ExtInstImport, &ops);
        id
    }

    pub fn extension(&mut self, name: &str) {
        words(&mut self.extensions, Op::Extension, &string(name));
    }

    /// A value-producing instruction in function code
    pub fn value(&mut self, opcode: Op, ty: Id, operands: &[u32]) -> Id {
        self.effects += usize::from(writes_memory(opcode));
        let id = self.id();
        // The hardware rounds each float operation on its own; a driver must not fuse or reorder them
        // (tools/rdna2spirv.py no_contraction, measured differences without it)
        if matches!(
            opcode,
            Op::FMul | Op::FAdd | Op::FSub | Op::FDiv | Op::FNegate | Op::FRem | Op::FMod
        ) {
            self.decorate(id, Decoration::NoContraction, &[]);
        }
        let mut ops = Vec::with_capacity(operands.len() + 2);
        ops.push(ty);
        ops.push(id);
        ops.extend_from_slice(operands);
        words(&mut self.code, opcode, &ops);
        id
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
