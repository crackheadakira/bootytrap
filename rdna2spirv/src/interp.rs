// A SPIR-V interpreter for the compute modules the emitter writes: one workgroup, its invocations stepped in lockstep
// one instruction at a time (the lanes at the lowest program position first, so lanes reconverge after a branch or
// loop as a wave does), subgroup operations over the lanes that reach them together, PhysicalStorageBuffer memory as
// a word map, the push block from its Offset layout, builtins from their decorations

use victory_shader::hash::HashMap;

// RDNA2SPIRV_TRACE: report undefined results (read once: the check runs per instruction)
fn trace_undef() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RDNA2SPIRV_TRACE").is_some())
}

// SPIR-V ids and addresses as keys: a multiply-rotate hash, not SipHash (most of the interpreter's time otherwise)
#[derive(Default, Clone, Copy)]
pub struct IdHasher(u64);

impl std::hash::Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u32(&mut self, i: u32) {
        self.write_u64(i as u64);
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

pub type IdMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<IdHasher>>;

const SCOPE_SUBGROUP: u64 = 3;

#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    S(u64),
    C(Vec<Val>),
    P(Ptr),
    H(Handle),
    Undef,
}

/// An image or sampler taken from a descriptor array (descriptor set binding and array element)
#[derive(Clone, Debug, PartialEq)]
pub struct Handle {
    pub binding: u32,
    pub index: u64,
    pub image: Option<ImageType>,
    pub sampler: Option<(u32, u64)>,
}

/// OpTypeImage: SPIR-V Dim (0 1D, 1 2D, 2 3D, 3 Cube), Arrayed, Sampled (1 sampled, 2 storage), sampled type float
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageType {
    pub dim: u32,
    pub arrayed: bool,
    pub sampled: u32,
    pub float: bool,
}

/// a V#'s 48-bit base address, sign-extended as the GPU's virtual addresses are
fn vsharp_base(d: &[u32; 4]) -> u64 {
    ((((d[0] as u64) | ((d[1] as u64 & 0xffff) << 32)) << 16) as i64 >> 16) as u64
}

/// Image contents for a run (Config::images): texels as 4 dwords, floats as their bits
pub trait ImageAccess {
    /// OpImageSampleExplicitLod: `coord` in normalized units (the last one the layer when arrayed)
    fn sample(&self, image: &Handle, coord: &[f32], lod: f32) -> [u32; 4];
    /// OpImageSampleDrefExplicitLod: comparison result as an f32 bit pattern (including PCF filtering).
    fn sample_dref(&self, image: &Handle, coord: &[f32], lod: f32, reference: f32) -> u32;
    /// OpImageFetch / OpImageRead: texel coordinates (the last one the layer when arrayed)
    fn fetch(&self, image: &Handle, coord: &[i64], lod: u32) -> [u32; 4];
    /// OpImageWrite
    fn write(&self, image: &Handle, coord: &[i64], texel: [u32; 4]);
    /// OpImageQuerySize(Lod): width, height, depth or layers
    fn size(&self, image: &Handle, lod: u32) -> [u32; 3];
    /// OpImageGather: `component` of the 4 texels a bilinear sample at `coord` reads (i0j1, i1j1, i1j0, i0j0)
    fn gather(&self, image: &Handle, coord: &[f32], component: u32) -> [u32; 4];
    /// OpImageQueryLevels: the view's mip levels
    fn levels(&self, _image: &Handle) -> u32 {
        1
    }
    /// Bootytrap.AMD ImageDescriptor / SamplerDescriptor: an array index that names this raw T# (8 words) or S#
    /// (4 words, `sampler`), or None for one nothing in the run matches (read as unbound)
    fn raw_descriptor(&self, _words: &[u32], _sampler: bool) -> Option<u32> {
        None
    }
}

/// An Input or Output variable of the entry point
#[derive(Clone, Debug)]
pub struct Interface {
    pub var: u32,
    pub output: bool,
    pub location: Option<u32>,
    pub builtin: Option<u32>,
    /// scalar components of the variable (a vector's size)
    pub components: u32,
    /// Flat (or an integer type): not interpolated; NoPerspective: linear in screen space
    pub flat: bool,
    pub no_perspective: bool,
    /// a mesh shader output per primitive (PerPrimitiveEXT on the variable or a block member)
    pub per_primitive: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Ptr {
    // a variable's value tree, `path` into it
    Var {
        var: u32,
        path: Vec<u32>,
        ty: u32,
    },
    // byte-addressed: PhysicalStorageBuffer memory or the push block
    Psb {
        addr: u64,
        ty: u32,
    },
    Push {
        off: u32,
        ty: u32,
    },
    // OpImageTexelPointer: one texel of an image, `bits` wide (a 64-bit texel is its first two dwords)
    Texel {
        image: Handle,
        coord: Vec<i64>,
        bits: u32,
    },
}

#[derive(Clone, Debug)]
enum Ty {
    Void,
    Bool,
    Int(u32, bool),
    Float(u32),
    Vector(u32, u32),
    Array(u32, u32),
    RuntimeArray(u32),
    Struct(Vec<u32>),
    // storage class, pointee
    Pointer(#[allow(dead_code)] u32, u32),
    Image(ImageType),
    Sampler,
    SampledImage(#[allow(dead_code)] u32),
    Other,
}

#[derive(Clone, Debug)]
struct Inst {
    op: u16,
    w: Vec<u32>,
}

struct Function {
    params: Vec<u32>,
    blocks: Vec<(u32, Vec<Inst>)>,
    label: IdMap<u32, usize>,
}

pub struct Module {
    types: IdMap<u32, Ty>,
    consts: IdMap<u32, Val>,
    globals: IdMap<u32, (u32, u32)>,
    builtin: IdMap<u32, u32>,
    offsets: IdMap<(u32, u32), u32>,
    strides: IdMap<u32, u32>,
    // a global's (descriptor set, binding)
    sets: IdMap<u32, u32>,
    bindings: IdMap<u32, u32>,
    locations: IdMap<u32, u32>,
    interp_mode: IdMap<u32, u32>,
    // variables and struct types decorated PerPrimitiveEXT
    per_primitive: victory_shader::hash::HashSet<u32>,
    model: u32,
    funcs: IdMap<u32, Function>,
    func_order: Vec<u32>,
    entry: u32,
    glsl: u32,
    // the Bootytrap.AMD set (emit/bvh.rs, buffer.rs, image.rs): the patched RADV's buffer and descriptor instructions
    bootytrap: u32,
    // SPV_AMD_shader_ballot (emit lane_pattern): its masked swizzle runs over the wave like a subgroup operation
    amd_ballot: u32,
    // an OpTypeInt 32 0, for dword loads and stores through memory
    uint32: u32,
    types_of: IdMap<u32, u32>,
    // OpExecutionMode DenormFlushToZero 32: f32 arithmetic flushes denormal inputs and results to a zero of their
    // sign, as RDNA2 does under the game's MODE
    ftz32: bool,
}

// A GFX10 buffer format (V_008F0C_GFX10_FORMAT_*): components, bits each, kind (u uint, i sint, f float, n unorm,
// s snorm); the packed 10/11-bit formats are left out
fn buffer_format(f: u32) -> Option<(u32, u32, char)> {
    Some(match f {
        1 => (1, 8, 'n'),
        2 => (1, 8, 's'),
        5 => (1, 8, 'u'),
        6 => (1, 8, 'i'),
        7 => (1, 16, 'n'),
        8 => (1, 16, 's'),
        11 => (1, 16, 'u'),
        12 => (1, 16, 'i'),
        13 => (1, 16, 'f'),
        14 => (2, 8, 'n'),
        15 => (2, 8, 's'),
        18 => (2, 8, 'u'),
        19 => (2, 8, 'i'),
        20 => (1, 32, 'u'),
        21 => (1, 32, 'i'),
        22 => (1, 32, 'f'),
        23 => (2, 16, 'n'),
        24 => (2, 16, 's'),
        27 => (2, 16, 'u'),
        28 => (2, 16, 'i'),
        29 => (2, 16, 'f'),
        56 => (4, 8, 'n'),
        57 => (4, 8, 's'),
        60 => (4, 8, 'u'),
        61 => (4, 8, 'i'),
        62 => (2, 32, 'u'),
        63 => (2, 32, 'i'),
        64 => (2, 32, 'f'),
        65 => (4, 16, 'n'),
        66 => (4, 16, 's'),
        69 => (4, 16, 'u'),
        70 => (4, 16, 'i'),
        71 => (4, 16, 'f'),
        72 => (3, 32, 'u'),
        73 => (3, 32, 'i'),
        74 => (3, 32, 'f'),
        75 => (4, 32, 'u'),
        76 => (4, 32, 'i'),
        77 => (4, 32, 'f'),
        _ => return None,
    })
}

// opcodes (SPIR-V 1.6 grammar)
#[allow(dead_code)]
mod op {
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const ENTRY_POINT: u16 = 15;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const CONSTANT_NULL: u16 = 46;
    pub const UNDEF: u16 = 1;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_PARAMETER: u16 = 55;
    pub const FUNCTION_END: u16 = 56;
    pub const FUNCTION_CALL: u16 = 57;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const IMAGE_TEXEL_POINTER: u16 = 60;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const VECTOR_EXTRACT_DYNAMIC: u16 = 77;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const COMPOSITE_INSERT: u16 = 82;
    pub const COPY_OBJECT: u16 = 83;
    pub const CONVERT_F_TO_U: u16 = 109;
    pub const CONVERT_F_TO_S: u16 = 110;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const CONVERT_U_TO_F: u16 = 112;
    pub const U_CONVERT: u16 = 113;
    pub const S_CONVERT: u16 = 114;
    pub const F_CONVERT: u16 = 115;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const BITCAST: u16 = 124;
    pub const S_NEGATE: u16 = 126;
    pub const F_NEGATE: u16 = 127;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const F_SUB: u16 = 131;
    pub const I_MUL: u16 = 132;
    pub const F_MUL: u16 = 133;
    pub const U_DIV: u16 = 134;
    pub const S_DIV: u16 = 135;
    pub const F_DIV: u16 = 136;
    pub const U_MOD: u16 = 137;
    pub const S_REM: u16 = 138;
    pub const S_MOD: u16 = 139;
    pub const F_REM: u16 = 140;
    pub const F_MOD: u16 = 141;
    pub const I_ADD_CARRY: u16 = 149;
    pub const I_SUB_BORROW: u16 = 150;
    pub const U_MUL_EXTENDED: u16 = 151;
    pub const S_MUL_EXTENDED: u16 = 152;
    pub const IS_NAN: u16 = 156;
    pub const IS_INF: u16 = 157;
    pub const LOGICAL_EQUAL: u16 = 164;
    pub const LOGICAL_NOT_EQUAL: u16 = 165;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const I_NOT_EQUAL: u16 = 171;
    pub const U_GREATER_THAN: u16 = 172;
    pub const S_GREATER_THAN: u16 = 173;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const S_GREATER_THAN_EQUAL: u16 = 175;
    pub const U_LESS_THAN: u16 = 176;
    pub const S_LESS_THAN: u16 = 177;
    pub const U_LESS_THAN_EQUAL: u16 = 178;
    pub const S_LESS_THAN_EQUAL: u16 = 179;
    pub const F_ORD_EQUAL: u16 = 180;
    pub const F_UNORD_EQUAL: u16 = 181;
    pub const F_ORD_NOT_EQUAL: u16 = 182;
    pub const F_UNORD_NOT_EQUAL: u16 = 183;
    pub const F_ORD_LESS_THAN: u16 = 184;
    pub const F_UNORD_LESS_THAN: u16 = 185;
    pub const F_ORD_GREATER_THAN: u16 = 186;
    pub const F_UNORD_GREATER_THAN: u16 = 187;
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const F_UNORD_LESS_THAN_EQUAL: u16 = 189;
    pub const F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    pub const F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const NOT: u16 = 200;
    pub const BIT_FIELD_INSERT: u16 = 201;
    pub const BIT_FIELD_S_EXTRACT: u16 = 202;
    pub const BIT_FIELD_U_EXTRACT: u16 = 203;
    pub const BIT_REVERSE: u16 = 204;
    pub const BIT_COUNT: u16 = 205;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const MEMORY_BARRIER: u16 = 225;
    pub const ATOMIC_LOAD: u16 = 227;
    pub const ATOMIC_STORE: u16 = 228;
    pub const ATOMIC_EXCHANGE: u16 = 229;
    pub const ATOMIC_COMPARE_EXCHANGE: u16 = 230;
    pub const ATOMIC_I_INCREMENT: u16 = 232;
    pub const ATOMIC_I_DECREMENT: u16 = 233;
    pub const ATOMIC_I_ADD: u16 = 234;
    pub const ATOMIC_I_SUB: u16 = 235;
    pub const ATOMIC_S_MIN: u16 = 236;
    pub const ATOMIC_U_MIN: u16 = 237;
    pub const ATOMIC_S_MAX: u16 = 238;
    pub const ATOMIC_U_MAX: u16 = 239;
    pub const ATOMIC_AND: u16 = 240;
    pub const ATOMIC_OR: u16 = 241;
    pub const ATOMIC_XOR: u16 = 242;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const SWITCH: u16 = 251;
    pub const RETURN: u16 = 253;
    pub const RETURN_VALUE: u16 = 254;
    pub const UNREACHABLE: u16 = 255;
    pub const NAME: u16 = 5;
    pub const GROUP_ELECT: u16 = 333;
    pub const GROUP_ALL: u16 = 334;
    pub const GROUP_ANY: u16 = 335;
    pub const GROUP_BROADCAST: u16 = 337;
    pub const GROUP_BROADCAST_FIRST: u16 = 338;
    pub const GROUP_BALLOT: u16 = 339;
    pub const GROUP_BALLOT_BIT_EXTRACT: u16 = 341;
    pub const GROUP_BALLOT_BIT_COUNT: u16 = 342;
    pub const GROUP_BALLOT_FIND_LSB: u16 = 343;
    pub const GROUP_BALLOT_FIND_MSB: u16 = 344;
    pub const GROUP_SHUFFLE: u16 = 345;
    pub const GROUP_SHUFFLE_XOR: u16 = 346;
    pub const GROUP_SHUFFLE_UP: u16 = 347;
    pub const GROUP_SHUFFLE_DOWN: u16 = 348;
    pub const GROUP_I_ADD: u16 = 349;
    pub const GROUP_F_ADD: u16 = 350;
    pub const GROUP_I_MUL: u16 = 351;
    pub const GROUP_S_MIN: u16 = 353;
    pub const GROUP_U_MIN: u16 = 354;
    pub const GROUP_F_MIN: u16 = 355;
    pub const GROUP_S_MAX: u16 = 356;
    pub const GROUP_U_MAX: u16 = 357;
    pub const GROUP_F_MAX: u16 = 358;
    pub const GROUP_BITWISE_AND: u16 = 359;
    pub const GROUP_BITWISE_OR: u16 = 360;
    pub const GROUP_BITWISE_XOR: u16 = 361;
    pub const GROUP_QUAD_BROADCAST: u16 = 365;
    pub const GROUP_QUAD_SWAP: u16 = 366;
}

const DEC_BUILTIN: u32 = 11;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_OFFSET: u32 = 35;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_LOCATION: u32 = 30;
const DEC_PER_PRIMITIVE: u32 = 5271;
const MODEL_MESH: u32 = 5365;
const OP_SET_MESH_OUTPUTS: u16 = 5295;
const OP_KILL: u16 = 252;
const OP_TERMINATE_INVOCATION: u16 = 4416;
const OP_DEMOTE: u16 = 5380;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_WORKGROUP: u32 = 4;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_UNIFORM_CONSTANT: u32 = 0;

pub const READ_MEMORY: u8 = 0;
pub const READ_PAGER: u8 = 1;
pub const READ_UNMAPPED: u8 = 2;

/// A memory address as the GPU decodes it: the low 48 bits, sign-extended from bit 47. A shader's 64-bit address add
/// can carry past bit 47 (ScreenProbes_TraceRays: console VAs with bit 48 set); the hardware reads the same page as
/// without the carry, and so does the interpreter.
/// In the high half the bit-46-cleared form reaches the same memory, as on the console (its pointers and V#s hold
/// either form; hw_replay_drm maps both): it reads as the bit-46-set address.
pub fn gpu_address(a: u64) -> u64 {
    let a = (((a << 16) as i64) >> 16) as u64;
    if a >> 63 == 1 { a | 1 << 46 } else { a }
}

pub const BI_NUM_WORKGROUPS: u32 = 24;
pub const BI_WORKGROUP_ID: u32 = 26;
pub const BI_LOCAL_INVOCATION_ID: u32 = 27;
pub const BI_GLOBAL_INVOCATION_ID: u32 = 28;
pub const BI_LOCAL_INVOCATION_INDEX: u32 = 29;
pub const BI_SUBGROUP_SIZE: u32 = 36;
pub const BI_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
pub const BI_SUBGROUP_ID: u32 = 40;

impl Module {
    pub fn parse(words: &[u32]) -> Result<Module, String> {
        if words.len() < 5 || words[0] != 0x0723_0203 {
            return Err("not a SPIR-V module".into());
        }
        let mut m = Module {
            types: IdMap::default(),
            consts: IdMap::default(),
            globals: IdMap::default(),
            builtin: IdMap::default(),
            offsets: IdMap::default(),
            strides: IdMap::default(),
            sets: IdMap::default(),
            bindings: IdMap::default(),
            locations: IdMap::default(),
            interp_mode: IdMap::default(),
            per_primitive: Default::default(),
            model: 0,
            ftz32: false,
            funcs: IdMap::default(),
            func_order: Vec::new(),
            entry: 0,
            glsl: u32::MAX,
            bootytrap: u32::MAX,
            amd_ballot: u32::MAX,
            uint32: u32::MAX,
            types_of: IdMap::default(),
        };
        let mut i = 5;
        let mut cur: Option<(u32, Function)> = None;
        while i < words.len() {
            let n = (words[i] >> 16) as usize;
            let opc = (words[i] & 0xffff) as u16;
            if n == 0 || i + n > words.len() {
                return Err("bad instruction length".into());
            }
            let w = words[i + 1..i + n].to_vec();
            i += n;
            if has_result_type(opc) && w.len() >= 2 {
                m.types_of.insert(w[1], w[0]);
            }
            match opc {
                op::EXT_INST_IMPORT => {
                    let name: Vec<u8> = w[1..]
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .take_while(|&b| b != 0)
                        .collect();
                    if name == b"Bootytrap.AMD" {
                        m.bootytrap = w[0];
                    } else if name == b"SPV_AMD_shader_ballot" {
                        m.amd_ballot = w[0];
                    } else {
                        m.glsl = w[0];
                    }
                }
                op::ENTRY_POINT => {
                    m.model = w[0];
                    m.entry = w[1];
                }
                // OpExecutionMode main DenormFlushToZero 32
                16 if w.len() >= 3 && w[1] == 4460 && w[2] == 32 => m.ftz32 = true,
                op::TYPE_VOID => {
                    m.types.insert(w[0], Ty::Void);
                }
                op::TYPE_BOOL => {
                    m.types.insert(w[0], Ty::Bool);
                }
                op::TYPE_INT => {
                    if w[1] == 32 && w[2] == 0 && m.uint32 == u32::MAX {
                        m.uint32 = w[0];
                    }
                    m.types.insert(w[0], Ty::Int(w[1], w[2] != 0));
                }
                op::TYPE_FLOAT => {
                    m.types.insert(w[0], Ty::Float(w[1]));
                }
                op::TYPE_VECTOR => {
                    m.types.insert(w[0], Ty::Vector(w[1], w[2]));
                }
                op::TYPE_ARRAY => {
                    let len = m.const_u(w[2]) as u32;
                    m.types.insert(w[0], Ty::Array(w[1], len));
                }
                op::TYPE_RUNTIME_ARRAY => {
                    m.types.insert(w[0], Ty::RuntimeArray(w[1]));
                }
                op::TYPE_STRUCT => {
                    m.types.insert(w[0], Ty::Struct(w[1..].to_vec()));
                }
                op::TYPE_POINTER => {
                    m.types.insert(w[0], Ty::Pointer(w[1], w[2]));
                }
                // OpTypeImage: result, sampled type, Dim, Depth, Arrayed, MS, Sampled, format
                25 => {
                    let float = matches!(m.types.get(&w[1]), Some(Ty::Float(_)));
                    m.types.insert(
                        w[0],
                        Ty::Image(ImageType {
                            dim: w[2],
                            arrayed: w[4] != 0,
                            sampled: w[6],
                            float,
                        }),
                    );
                }
                26 => {
                    m.types.insert(w[0], Ty::Sampler);
                }
                27 => {
                    m.types.insert(w[0], Ty::SampledImage(w[1]));
                }
                19..=39 => {
                    m.types.insert(w[0], Ty::Other);
                }
                op::CONSTANT_TRUE => {
                    m.consts.insert(w[1], Val::S(1));
                }
                op::CONSTANT_FALSE => {
                    m.consts.insert(w[1], Val::S(0));
                }
                op::CONSTANT => {
                    let v = w[2] as u64 | w.get(3).map_or(0, |&h| (h as u64) << 32);
                    m.consts.insert(w[1], Val::S(v));
                }
                op::CONSTANT_COMPOSITE => {
                    let parts = w[2..].iter().map(|c| m.consts[c].clone()).collect();
                    m.consts.insert(w[1], Val::C(parts));
                }
                op::CONSTANT_NULL => {
                    let z = m.zero(w[0]);
                    m.consts.insert(w[1], z);
                }
                // OpSpecConstantTrue/False/OpSpecConstant/Composite: their default values
                48 => {
                    m.consts.insert(w[1], Val::S(1));
                }
                49 => {
                    m.consts.insert(w[1], Val::S(0));
                }
                50 => {
                    let v = w[2] as u64 | w.get(3).map_or(0, |&h| (h as u64) << 32);
                    m.consts.insert(w[1], Val::S(v));
                }
                51 => {
                    let parts = w[2..]
                        .iter()
                        .map(|c| m.consts.get(c).cloned().unwrap_or(Val::Undef))
                        .collect();
                    m.consts.insert(w[1], Val::C(parts));
                }
                op::DECORATE => match w[1] {
                    DEC_BUILTIN => {
                        m.builtin.insert(w[0], w[2]);
                    }
                    DEC_ARRAY_STRIDE => {
                        m.strides.insert(w[0], w[2]);
                    }
                    DEC_DESCRIPTOR_SET => {
                        m.sets.insert(w[0], w[2]);
                    }
                    DEC_BINDING => {
                        m.bindings.insert(w[0], w[2]);
                    }
                    DEC_LOCATION => {
                        m.locations.insert(w[0], w[2]);
                    }
                    // Flat, NoPerspective
                    14 | 13 => {
                        m.interp_mode.insert(w[0], w[1]);
                    }
                    DEC_PER_PRIMITIVE => {
                        m.per_primitive.insert(w[0]);
                    }
                    _ => {}
                },
                op::MEMBER_DECORATE if w[2] == DEC_OFFSET => {
                    m.offsets.insert((w[0], w[1]), w[3]);
                }
                op::MEMBER_DECORATE if w[2] == DEC_PER_PRIMITIVE => {
                    m.per_primitive.insert(w[0]);
                }
                op::VARIABLE if cur.is_none() => {
                    m.globals.insert(w[1], (w[0], w[2]));
                    if let Some(&init) = w.get(3) {
                        let v = m.consts.get(&init).cloned().unwrap_or(Val::Undef);
                        m.consts.insert(u32::MAX - w[1], v);
                    }
                }
                op::FUNCTION => {
                    cur = Some((
                        w[1],
                        Function {
                            params: Vec::new(),
                            blocks: Vec::new(),
                            label: IdMap::default(),
                        },
                    ));
                }
                op::FUNCTION_PARAMETER => {
                    cur.as_mut()
                        .ok_or("parameter outside a function")?
                        .1
                        .params
                        .push(w[1]);
                }
                op::LABEL => {
                    let f = &mut cur.as_mut().ok_or("label outside a function")?.1;
                    f.label.insert(w[0], f.blocks.len());
                    f.blocks.push((w[0], Vec::new()));
                }
                op::FUNCTION_END => {
                    let (id, f) = cur.take().ok_or("stray OpFunctionEnd")?;
                    m.func_order.push(id);
                    m.funcs.insert(id, f);
                }
                op::NAME => {}
                _ => {
                    if let Some((_, f)) = cur.as_mut() {
                        if let Some(b) = f.blocks.last_mut() {
                            b.1.push(Inst { op: opc, w });
                        }
                    }
                }
            }
        }
        Ok(m)
    }

    /// the Input and Output variables
    pub fn interface(&self) -> Vec<Interface> {
        let mut out = Vec::new();
        for (&var, &(ty, sc)) in &self.globals {
            if sc != SC_INPUT && sc != SC_OUTPUT {
                continue;
            }
            let pointee = match self.types.get(&ty) {
                Some(Ty::Pointer(_, t)) => *t,
                _ => ty,
            };
            let components = match self.types.get(&pointee) {
                Some(Ty::Vector(_, n)) => *n,
                Some(Ty::Array(_, n)) => *n,
                _ => 1,
            };
            let elem = match self.types.get(&pointee) {
                Some(Ty::Vector(e, _)) | Some(Ty::Array(e, _)) => *e,
                _ => pointee,
            };
            let int = matches!(self.types.get(&elem), Some(Ty::Int(..)) | Some(Ty::Bool));
            out.push(Interface {
                var,
                output: sc == SC_OUTPUT,
                location: self.locations.get(&var).copied(),
                builtin: self.builtin.get(&var).copied(),
                components,
                flat: int || self.interp_mode.get(&var) == Some(&14),
                no_perspective: self.interp_mode.get(&var) == Some(&13),
                per_primitive: self.per_primitive.contains(&var)
                    || self.per_primitive.contains(&pointee)
                    || matches!(self.types.get(&pointee), Some(Ty::Array(e, _)) if self.per_primitive.contains(e)),
            });
        }
        out.sort_by_key(|i| i.var);
        out
    }

    pub fn is_mesh(&self) -> bool {
        self.model == MODEL_MESH
    }

    // Workgroup variables, and a mesh shader's outputs: one value the whole workgroup writes
    fn shared_class(&self, sc: u32) -> bool {
        sc == SC_WORKGROUP || (sc == SC_OUTPUT && self.model == MODEL_MESH)
    }

    fn const_u(&self, id: u32) -> u64 {
        match self.consts.get(&id) {
            Some(Val::S(v)) => *v,
            _ => 0,
        }
    }

    fn zero(&self, ty: u32) -> Val {
        match self.types.get(&ty) {
            Some(Ty::Vector(e, n)) => Val::C((0..*n).map(|_| self.zero(*e)).collect()),
            Some(Ty::Array(e, n)) => Val::C((0..*n).map(|_| self.zero(*e)).collect()),
            Some(Ty::Struct(ms)) => Val::C(ms.iter().map(|&t| self.zero(t)).collect()),
            _ => Val::S(0),
        }
    }

    fn undef_of(&self, ty: u32) -> Val {
        match self.types.get(&ty) {
            Some(Ty::Vector(e, n)) => Val::C((0..*n).map(|_| self.undef_of(*e)).collect()),
            Some(Ty::Array(e, n)) => Val::C((0..*n).map(|_| self.undef_of(*e)).collect()),
            Some(Ty::Struct(ms)) => Val::C(ms.iter().map(|&t| self.undef_of(t)).collect()),
            _ => Val::Undef,
        }
    }

    // (bits, float) of a scalar or a vector's element type
    fn scalar(&self, ty: u32) -> (u32, bool, bool) {
        match self.types.get(&ty) {
            Some(Ty::Bool) => (1, false, false),
            Some(Ty::Int(w, s)) => (*w, *s, false),
            Some(Ty::Float(w)) => (*w, false, true),
            Some(Ty::Vector(e, _)) => self.scalar(*e),
            _ => (32, false, false),
        }
    }

    fn size_of(&self, ty: u32) -> u32 {
        match self.types.get(&ty) {
            Some(Ty::Int(w, _)) | Some(Ty::Float(w)) => w / 8,
            Some(Ty::Bool) => 4,
            Some(Ty::Vector(e, n)) => self.size_of(*e) * n,
            Some(Ty::Array(e, n)) => self.strides.get(&ty).copied().unwrap_or(self.size_of(*e)) * n,
            Some(Ty::Struct(ms)) => {
                let last = ms.len() as u32 - 1;
                self.offsets.get(&(ty, last)).copied().unwrap_or(0)
                    + self.size_of(ms[last as usize])
            }
            _ => 4,
        }
    }

    // the byte offset and type of member `i` of an explicitly laid out aggregate
    fn member(&self, ty: u32, i: u32) -> Result<(u32, u32), String> {
        match self.types.get(&ty) {
            Some(Ty::Struct(ms)) => Ok((
                self.offsets.get(&(ty, i)).copied().unwrap_or(0),
                ms[i as usize],
            )),
            Some(Ty::Array(e, _)) | Some(Ty::RuntimeArray(e)) => {
                let stride = self.strides.get(&ty).copied().unwrap_or(self.size_of(*e));
                Ok((stride.wrapping_mul(i), *e))
            }
            Some(Ty::Vector(e, _)) => Ok((self.size_of(*e) * i, *e)),
            t => Err(format!("access into {t:?}")),
        }
    }
}

/// Memory the workgroups of a dispatch share while they run on several threads: sharded maps, atomics serialized
pub struct SharedMemory {
    shards: Vec<std::sync::Mutex<IdMap<u64, u32>>>,
    atomic: std::sync::Mutex<()>,
}

impl Default for SharedMemory {
    fn default() -> Self {
        SharedMemory::from_map(HashMap::default())
    }
}

impl SharedMemory {
    const SHARDS: u64 = 64;

    pub fn from_map(map: HashMap<u64, u32>) -> SharedMemory {
        let mut shards: Vec<IdMap<u64, u32>> =
            (0..Self::SHARDS).map(|_| IdMap::default()).collect();
        for (a, v) in map {
            shards[Self::shard(a)].insert(a, v);
        }
        SharedMemory {
            shards: shards.into_iter().map(std::sync::Mutex::new).collect(),
            atomic: Default::default(),
        }
    }

    fn shard(a: u64) -> usize {
        ((a >> 6) % Self::SHARDS) as usize
    }

    pub fn get(&self, a: u64) -> Option<u32> {
        self.shards[Self::shard(a)].lock().unwrap().get(&a).copied()
    }

    pub fn insert(&self, a: u64, v: u32) {
        self.shards[Self::shard(a)].lock().unwrap().insert(a, v);
    }

    pub fn remove(&self, a: u64) {
        self.shards[Self::shard(a)].lock().unwrap().remove(&a);
    }

    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| s.lock().unwrap().len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// keep the dwords `keep` says yes to
    pub fn retain(&self, keep: impl Fn(u64) -> bool) {
        for s in &self.shards {
            s.lock().unwrap().retain(|&a, _| keep(a));
        }
    }

    pub fn to_map(&self) -> HashMap<u64, u32> {
        let mut out = HashMap::default();
        for s in &self.shards {
            out.extend(s.lock().unwrap().iter().map(|(&a, &v)| (a, v)));
        }
        out
    }
}

/// What one run of a workgroup starts from
pub struct Config {
    pub group: [u32; 3],
    pub workgroup_id: [u32; 3],
    pub num_workgroups: [u32; 3],
    pub subgroup: u32,
    /// invocations that run (the rest of the group does not exist)
    pub running: u32,
    pub push: Vec<u32>,
    pub memory: HashMap<u64, u32>,
    /// memory shared with runs on other threads: used instead of `memory` when set
    pub shared_memory: Option<std::sync::Arc<SharedMemory>>,
    pub max_steps: u64,
    /// memory nothing was loaded into reads as 0 and is recorded (Run::unmapped), as a GPU hang dump's unmapped pages
    pub unmapped_zero: bool,
    /// Function variables without an initializer start at zero instead of undefined: the translation's registers,
    /// which hold whatever the hardware left in them, the same for two translations compared on one input
    pub zero_variables: bool,
    /// dword values whose loads from memory are recorded (Run::found): where a bad value came from
    pub find: Vec<u32>,
    /// storage buffers bound by (descriptor set, binding): their contents are in `memory` at this address
    pub buffers: HashMap<(u32, u32), u64>,
    /// image reads give zero and image writes do nothing (no image contents in a hang dump): control flow only
    pub stub_images: bool,
    /// result ids whose values lane 0 gets are recorded (Run::traced), the first 16 of each
    pub trace: Vec<u32>,
    /// a dword of memory nothing was stored to: asked before `unmapped_zero` applies (memory paged in on demand)
    pub pager: Option<Box<dyn Fn(u64) -> Option<u32>>>,
    /// record every PSB dword read in Run::reads and every dword stored in Run::writes
    pub log_reads: bool,
    /// image contents: image operations go here (unless `stub_images`)
    pub images: Option<Box<dyn ImageAccess>>,
    /// per lane (lane index, Input variable): the value it reads (fragment varyings, FragCoord, VertexIndex)
    pub lane_inputs: HashMap<(u32, u32), Val>,
}

impl Config {
    pub fn new(threads: u32, subgroup: u32) -> Config {
        Config {
            group: [threads, 1, 1],
            workgroup_id: [0; 3],
            num_workgroups: [1; 3],
            subgroup,
            running: threads,
            push: vec![0; 40],
            memory: HashMap::default(),
            shared_memory: None,
            max_steps: 5_000_000,
            unmapped_zero: false,
            find: Vec::new(),
            buffers: HashMap::default(),
            stub_images: false,
            trace: Vec::new(),
            pager: None,
            log_reads: false,
            images: None,
            lane_inputs: HashMap::default(),
            zero_variables: false,
        }
    }
}

struct Frame {
    func: u32,
    block: usize,
    pc: usize,
    prev: u32,
    vals: IdMap<u32, Val>,
    ret_to: Option<u32>,
}

struct Lane {
    index: u32,
    frames: Vec<Frame>,
    vars: IdMap<u32, Val>,
    done: bool,
    helper: bool,
}

pub struct Run<'m> {
    m: &'m Module,
    cfg: Config,
    lanes: Vec<Lane>,
    shared: IdMap<u32, Val>,
    // a function's place in the module (positions compare by it)
    rank: IdMap<u32, usize>,
    /// OpSetMeshOutputsEXT: (vertices, primitives)
    pub mesh_counts: Option<(u32, u32)>,
    pub steps: u64,
    /// lane steps by subgroup
    pub wave_steps: Vec<u64>,
    /// lane steps by (function, block label)
    pub block_steps: HashMap<(u32, u32), u64>,
    /// unmapped dword addresses read, with the first lane that read each and its (function, block label)
    pub unmapped: std::cell::RefCell<std::collections::BTreeMap<u64, (u32, u32, u32)>>,
    /// loads of a Config::find value: (address, value, lane, function, block label), the first 256
    pub found: std::cell::RefCell<Vec<(u64, u32, u32, u32, u32)>>,
    /// with Config::log_reads: PSB dwords read, by where they came from (READ_MEMORY, READ_PAGER, READ_UNMAPPED)
    pub reads: std::cell::RefCell<std::collections::BTreeMap<u64, u8>>,
    /// with Config::log_reads: PSB dwords stored to (whether or not the value changed)
    pub writes: std::cell::RefCell<std::collections::BTreeSet<u64>>,
    /// with Config::log_reads: every raw T# (8 words) and V# (4 words) an instruction used. What the shader really
    /// addressed through descriptors; aligned read words that only look like one (BVH nodes) are not in it.
    pub descriptors: std::cell::RefCell<std::collections::BTreeSet<Vec<u32>>>,
    /// lane 0's values of Config::trace ids, in order
    pub traced: std::cell::RefCell<Vec<(u32, String)>>,
    /// indices into descriptor arrays (UniformConstant globals): binding -> (highest index, accesses)
    pub descriptor_indices: std::cell::RefCell<std::collections::BTreeMap<u32, (u64, u64)>>,
}

impl<'m> Run<'m> {
    pub fn new(m: &'m Module, cfg: Config) -> Run<'m> {
        let mut shared = IdMap::default();
        for (&v, &(_, sc)) in &m.globals {
            if m.shared_class(sc) {
                let ty = m.globals[&v].0;
                let pointee = match m.types.get(&ty) {
                    Some(Ty::Pointer(_, t)) => *t,
                    _ => ty,
                };
                shared.insert(v, m.undef_of(pointee));
            }
        }
        let lanes = (0..cfg.running)
            .map(|index| Lane {
                index,
                frames: vec![Frame {
                    func: m.entry,
                    block: 0,
                    pc: 0,
                    prev: 0,
                    vals: IdMap::default(),
                    ret_to: None,
                }],
                vars: IdMap::default(),
                done: false,
                helper: false,
            })
            .collect();
        let waves = cfg.running.div_ceil(cfg.subgroup.max(1)) as usize;
        Run {
            m,
            cfg,
            lanes,
            shared,
            rank: m
                .func_order
                .iter()
                .enumerate()
                .map(|(k, &f)| (f, k))
                .collect(),
            mesh_counts: None,
            steps: 0,
            wave_steps: vec![0; waves],
            block_steps: HashMap::default(),
            unmapped: Default::default(),
            found: Default::default(),
            reads: Default::default(),
            descriptors: Default::default(),
            writes: Default::default(),
            traced: Default::default(),
            descriptor_indices: Default::default(),
        }
    }

    pub fn memory(&self) -> &HashMap<u64, u32> {
        &self.cfg.memory
    }

    /// a lane's value of a variable (an Output after the run)
    pub fn lane_var(&self, lane: usize, var: u32) -> Val {
        self.lanes[lane]
            .vars
            .get(&var)
            .cloned()
            .unwrap_or(Val::Undef)
    }

    /// whether the lane was demoted to a helper invocation
    pub fn lane_helper(&self, lane: usize) -> bool {
        self.lanes[lane].helper
    }

    /// a workgroup-wide variable (Workgroup, or a mesh shader's Output) after the run
    pub fn shared_var(&self, var: u32) -> Val {
        self.shared.get(&var).cloned().unwrap_or(Val::Undef)
    }

    /// the memory after the run (with its stores), for the run after it
    pub fn into_memory(self) -> HashMap<u64, u32> {
        self.cfg.memory
    }

    // a lane's position: (function order, block, instruction) per frame, compared in order
    fn position(&self, l: usize) -> Vec<(usize, usize, usize)> {
        self.lanes[l]
            .frames
            .iter()
            .map(|f| (self.rank.get(&f.func).copied().unwrap_or(0), f.block, f.pc))
            .collect()
    }

    pub fn run(&mut self) -> Result<(), String> {
        // lanes by position: each step runs the lanes at the earliest one and puts back only those
        let mut queue: std::collections::BTreeMap<Vec<(usize, usize, usize)>, Vec<usize>> =
            Default::default();
        let mut live_n = 0usize;
        for l in 0..self.lanes.len() {
            if !self.lanes[l].done {
                queue.entry(self.position(l)).or_default().push(l);
                live_n += 1;
            }
        }
        loop {
            let Some(first) = queue.keys().next().cloned() else {
                return Ok(());
            };
            self.steps += 1;
            if self.steps > self.cfg.max_steps {
                return Err("step limit".into());
            }
            let mut key = first;
            // a workgroup barrier holds its lanes until every live wave has a lane there; the waves still on their way
            // (further in program order, about to end or to loop back to it) run first
            if self.is_workgroup_barrier(queue[&key][0])? {
                let live: Vec<usize> = queue.values().flatten().copied().collect();
                if self.barrier_waits(&queue[&key], &live)?
                    && let Some(next) = queue.keys().nth(1).cloned()
                {
                    key = next;
                }
            }
            let mut at = queue.remove(&key).unwrap();
            at.sort_unstable();
            let inst = self.inst(at[0]).clone();
            let f = self.lanes[at[0]].frames.last().unwrap();
            let label = self.m.funcs[&f.func].blocks[f.block].0;
            *self.block_steps.entry((f.func, label)).or_default() += at.len() as u64;
            for &l in &at {
                let w = (self.lanes[l].index / self.cfg.subgroup.max(1)) as usize;
                self.wave_steps[w] += 1;
            }
            let swizzle = inst.op == op::EXT_INST && inst.w[2] == self.m.amd_ballot;
            if is_sync(inst.op) || swizzle {
                self.sync(&at, &inst, live_n)?;
            } else {
                for &l in &at {
                    self.step(l)
                        .map_err(|e| format!("{e} (opcode {} {:?}, lane {l})", inst.op, inst.w))?;
                }
            }
            for &l in &at {
                if self.lanes[l].done {
                    live_n -= 1;
                } else {
                    queue.entry(self.position(l)).or_default().push(l);
                }
            }
        }
    }

    fn is_workgroup_barrier(&self, l: usize) -> Result<bool, String> {
        let inst = self.inst(l);
        Ok(inst.op == op::CONTROL_BARRIER && self.s(l, inst.w[0])? != SCOPE_SUBGROUP)
    }

    // lanes at a workgroup-scope barrier that some live wave has not reached
    fn barrier_waits(&self, at: &[usize], live: &[usize]) -> Result<bool, String> {
        let inst = self.inst(at[0]);
        if inst.op != op::CONTROL_BARRIER || self.s(at[0], inst.w[0])? == SCOPE_SUBGROUP {
            return Ok(false);
        }
        let wave = |l: usize| self.lanes[l].index / self.cfg.subgroup.max(1);
        let arrived: victory_shader::hash::HashSet<u32> = at.iter().map(|&l| wave(l)).collect();
        Ok(live.iter().any(|&l| !arrived.contains(&wave(l))))
    }

    fn inst(&self, l: usize) -> &Inst {
        let f = self.lanes[l].frames.last().unwrap();
        &self.m.funcs[&f.func].blocks[f.block].1[f.pc]
    }

    fn frame(&mut self, l: usize) -> &mut Frame {
        self.lanes[l].frames.last_mut().unwrap()
    }

    fn get(&self, l: usize, id: u32) -> Result<Val, String> {
        if let Some(v) = self.lanes[l].frames.last().unwrap().vals.get(&id) {
            return Ok(v.clone());
        }
        if let Some(v) = self.m.consts.get(&id) {
            return Ok(v.clone());
        }
        if let Some(&(ty, sc)) = self.m.globals.get(&id) {
            let pointee = match self.m.types.get(&ty) {
                Some(Ty::Pointer(_, t)) => *t,
                _ => ty,
            };
            if sc == SC_PUSH_CONSTANT {
                return Ok(Val::P(Ptr::Push {
                    off: 0,
                    ty: pointee,
                }));
            }
            if sc == SC_STORAGE_BUFFER
                && let (Some(&set), Some(&binding)) =
                    (self.m.sets.get(&id), self.m.bindings.get(&id))
                && let Some(&addr) = self.cfg.buffers.get(&(set, binding))
            {
                return Ok(Val::P(Ptr::Psb { addr, ty: pointee }));
            }
            return Ok(Val::P(Ptr::Var {
                var: id,
                path: Vec::new(),
                ty: pointee,
            }));
        }
        Err(format!("value %{id} not defined"))
    }

    fn s(&self, l: usize, id: u32) -> Result<u64, String> {
        match self.get(l, id)? {
            Val::S(v) => Ok(v),
            Val::Undef => Err(format!("%{id} is undefined where a value is needed")),
            v => Err(format!("%{id} is not a scalar: {v:?}")),
        }
    }

    fn set(&mut self, l: usize, id: u32, v: Val) {
        if self.cfg.trace.contains(&id) && self.lanes[l].index == 0 {
            let mut t = self.traced.borrow_mut();
            if t.iter().filter(|e| e.0 == id).count() < 16 {
                t.push((id, format!("{v:?}")));
            }
        }
        self.frame(l).vals.insert(id, v);
    }

    fn advance(&mut self, l: usize) {
        self.frame(l).pc += 1;
    }

    fn branch(&mut self, l: usize, target: u32) -> Result<(), String> {
        let (func, block) = {
            let f = self.frame(l);
            (f.func, f.block)
        };
        let cur = self.m.funcs[&func].blocks[block].0;
        let b = *self.m.funcs[&func]
            .label
            .get(&target)
            .ok_or("branch to an unknown label")?;
        let f = self.frame(l);
        f.prev = cur;
        f.block = b;
        f.pc = 0;
        // phis read the edge
        let phis: Vec<Inst> = self.m.funcs[&func].blocks[b]
            .1
            .iter()
            .take_while(|i| i.op == op::PHI)
            .cloned()
            .collect();
        let mut vals = Vec::new();
        for p in &phis {
            let pair = p.w[2..]
                .chunks(2)
                .find(|c| c[1] == cur)
                .ok_or("phi without the incoming edge")?;
            vals.push((p.w[1], self.get(l, pair[0])?));
        }
        for (id, v) in vals {
            self.set(l, id, v);
        }
        self.frame(l).pc = phis.len();
        Ok(())
    }

    fn read_var(&self, l: usize, var: u32) -> Val {
        let (_, sc) = self.m.globals.get(&var).copied().unwrap_or((0, 0));
        let v = if self.m.shared_class(sc) {
            self.shared.get(&var)
        } else {
            self.lanes[l].vars.get(&var)
        };
        v.cloned()
            .or_else(|| self.m.consts.get(&(u32::MAX - var)).cloned())
            .unwrap_or(Val::Undef)
    }

    fn input(&self, l: usize, var: u32) -> Result<Val, String> {
        if let Some(v) = self.cfg.lane_inputs.get(&(self.lanes[l].index, var)) {
            return Ok(v.clone());
        }
        let bi = *self
            .m
            .builtin
            .get(&var)
            .ok_or("an input without a builtin")?;
        let g = self.cfg.group;
        let i = self.lanes[l].index;
        let local = [i % g[0], i / g[0] % g[1], i / (g[0] * g[1])];
        let v3 = |a: [u32; 3]| Val::C(a.iter().map(|&x| Val::S(x as u64)).collect());
        Ok(match bi {
            BI_LOCAL_INVOCATION_ID => v3(local),
            BI_WORKGROUP_ID => v3(self.cfg.workgroup_id),
            BI_NUM_WORKGROUPS => v3(self.cfg.num_workgroups),
            BI_GLOBAL_INVOCATION_ID => {
                let w = self.cfg.workgroup_id;
                v3([0, 1, 2].map(|c| w[c] * g[c] + local[c]))
            }
            BI_LOCAL_INVOCATION_INDEX => Val::S(i as u64),
            BI_SUBGROUP_LOCAL_INVOCATION_ID => Val::S((i % self.cfg.subgroup) as u64),
            BI_SUBGROUP_ID => Val::S((i / self.cfg.subgroup) as u64),
            BI_SUBGROUP_SIZE => Val::S(self.cfg.subgroup as u64),
            b => return Err(format!("builtin {b}")),
        })
    }

    fn load(&self, l: usize, p: &Ptr) -> Result<Val, String> {
        match p {
            Ptr::Texel { image, coord, bits } => {
                let t = self
                    .cfg
                    .images
                    .as_ref()
                    .ok_or("an image texel without images")?
                    .fetch(image, coord, 0);
                Ok(Val::S(if *bits == 64 {
                    t[0] as u64 | (t[1] as u64) << 32
                } else {
                    t[0] as u64
                }))
            }
            Ptr::Var { var, path, .. } => {
                let (_, sc) = self.m.globals.get(var).copied().unwrap_or((0, 0));
                let mut v = if sc == SC_INPUT {
                    self.input(l, *var)?
                } else {
                    self.read_var(l, *var)
                };
                for &i in path {
                    v = match v {
                        Val::C(mut parts) if (i as usize) < parts.len() => {
                            parts.swap_remove(i as usize)
                        }
                        Val::Undef => Val::Undef,
                        _ => return Err("load past a value".into()),
                    };
                }
                Ok(v)
            }
            Ptr::Psb { addr, ty } => self.load_bytes(*addr, *ty, &|a| {
                let a = gpu_address(a);
                if a % 4 != 0 {
                    return Err(format!("unaligned PSB access at {a:#x}"));
                }
                let stored = match &self.cfg.shared_memory {
                    Some(m) => m.get(a),
                    None => self.cfg.memory.get(&a).copied(),
                };
                if self.cfg.log_reads {
                    let from = if stored.is_some() {
                        READ_MEMORY
                    } else if self.cfg.pager.as_ref().and_then(|p| p(a)).is_some() {
                        READ_PAGER
                    } else {
                        READ_UNMAPPED
                    };
                    self.reads.borrow_mut().insert(a, from);
                }
                match stored {
                    Some(w) => {
                        if self.cfg.find.contains(&w) && self.found.borrow().len() < 256 {
                            let f = self.lanes[l].frames.last().unwrap();
                            let label = self.m.funcs[&f.func].blocks[f.block].0;
                            self.found.borrow_mut().push((
                                a,
                                w,
                                self.lanes[l].index,
                                f.func,
                                label,
                            ));
                        }
                        Ok(Val::S(w as u64))
                    }
                    None if self.cfg.pager.as_ref().and_then(|p| p(a)).is_some() => Ok(Val::S(
                        self.cfg.pager.as_ref().and_then(|p| p(a)).unwrap() as u64,
                    )),
                    None if self.cfg.unmapped_zero => {
                        let f = self.lanes[l].frames.last().unwrap();
                        let label = self.m.funcs[&f.func].blocks[f.block].0;
                        self.unmapped.borrow_mut().entry(a).or_insert((
                            self.lanes[l].index,
                            f.func,
                            label,
                        ));
                        Ok(Val::S(0))
                    }
                    None => Ok(Val::Undef),
                }
            }),
            Ptr::Push { off, ty } => self.load_bytes(*off as u64, *ty, &|a| {
                Ok(Val::S(
                    self.cfg.push.get((a / 4) as usize).copied().unwrap_or(0) as u64,
                ))
            }),
        }
    }

    fn load_bytes(
        &self,
        addr: u64,
        ty: u32,
        word: &dyn Fn(u64) -> Result<Val, String>,
    ) -> Result<Val, String> {
        match self.m.types.get(&ty) {
            Some(Ty::Int(64, _)) | Some(Ty::Float(64)) => match (word(addr)?, word(addr + 4)?) {
                (Val::S(lo), Val::S(hi)) => Ok(Val::S(lo | hi << 32)),
                _ => Ok(Val::Undef),
            },
            Some(Ty::Int(..)) | Some(Ty::Float(_)) | Some(Ty::Bool) => word(addr),
            Some(Ty::Vector(..)) | Some(Ty::Array(..)) | Some(Ty::Struct(_)) => {
                let n = match self.m.types.get(&ty) {
                    Some(Ty::Vector(_, n)) | Some(Ty::Array(_, n)) => *n,
                    Some(Ty::Struct(ms)) => ms.len() as u32,
                    _ => 0,
                };
                let mut parts = Vec::new();
                for i in 0..n {
                    let (o, t) = self.m.member(ty, i)?;
                    parts.push(self.load_bytes(addr + o as u64, t, word)?);
                }
                Ok(Val::C(parts))
            }
            t => Err(format!("load of {t:?}")),
        }
    }

    fn store(&mut self, l: usize, p: &Ptr, v: Val) -> Result<(), String> {
        match p {
            Ptr::Texel { image, coord, bits } => {
                let Val::S(x) = v else {
                    return Err("a texel store of a non-scalar".into());
                };
                let hi = if *bits == 64 { (x >> 32) as u32 } else { 0 };
                self.cfg
                    .images
                    .as_ref()
                    .ok_or("an image texel without images")?
                    .write(image, coord, [x as u32, hi, 0, 0]);
                Ok(())
            }
            Ptr::Var { var, path, .. } => {
                let (_, sc) = self.m.globals.get(var).copied().unwrap_or((0, 0));
                let mut root = self.read_var(l, *var);
                set_path(&mut root, path, v)?;
                if self.m.shared_class(sc) {
                    self.shared.insert(*var, root);
                } else {
                    self.lanes[l].vars.insert(*var, root);
                }
                Ok(())
            }
            Ptr::Psb { addr, ty } => self.store_bytes(*addr, *ty, v),
            Ptr::Push { .. } => Err("store to the push block".into()),
        }
    }

    fn mem_insert(&mut self, a: u64, v: u32) {
        if self.cfg.log_reads {
            self.writes.borrow_mut().insert(a);
        }
        match &self.cfg.shared_memory {
            Some(m) => m.insert(a, v),
            None => {
                self.cfg.memory.insert(a, v);
            }
        }
    }

    fn store_bytes(&mut self, addr: u64, ty: u32, v: Val) -> Result<(), String> {
        let addr = gpu_address(addr);
        if addr % 4 != 0 {
            return Err(format!("unaligned PSB store at {addr:#x}"));
        }
        match (self.m.types.get(&ty).cloned(), v) {
            (Some(Ty::Int(64, _)) | Some(Ty::Float(64)), Val::S(x)) => {
                self.mem_insert(addr, x as u32);
                self.mem_insert(addr + 4, (x >> 32) as u32);
                Ok(())
            }
            (_, Val::S(x)) => {
                self.mem_insert(addr, x as u32);
                Ok(())
            }
            (Some(_), Val::C(parts)) => {
                for (i, part) in parts.into_iter().enumerate() {
                    let (o, t) = self.m.member(ty, i as u32)?;
                    self.store_bytes(addr + o as u64, t, part)?;
                }
                Ok(())
            }
            (_, Val::Undef) => Err(format!("store of an undefined value at {addr:#x}")),
            (t, v) => Err(format!("store of {v:?} as {t:?}")),
        }
    }

    fn chain(&self, l: usize, base: Ptr, idx: &[u32], result_ty: u32) -> Result<Ptr, String> {
        let pointee = match self.m.types.get(&result_ty) {
            Some(Ty::Pointer(_, t)) => *t,
            _ => result_ty,
        };
        Ok(match base {
            Ptr::Texel { .. } => return Err("an access chain into an image texel".into()),
            Ptr::Var { var, mut path, .. } => {
                for &i in idx {
                    path.push(self.s(l, i)? as u32);
                }
                Ptr::Var {
                    var,
                    path,
                    ty: pointee,
                }
            }
            Ptr::Psb { mut addr, mut ty } => {
                for &i in idx {
                    let k = self.s(l, i)?;
                    let (o, t) = self.m.member(ty, k as u32)?;
                    let stride = match self.m.types.get(&ty) {
                        Some(Ty::Array(..)) | Some(Ty::RuntimeArray(_)) => {
                            self.m.strides.get(&ty).copied().unwrap_or(4) as u64
                        }
                        _ => 0,
                    };
                    addr = if stride != 0 {
                        addr.wrapping_add(stride.wrapping_mul(k))
                    } else {
                        addr + o as u64
                    };
                    ty = t;
                }
                Ptr::Psb { addr, ty: pointee }
            }
            Ptr::Push { mut off, mut ty } => {
                for &i in idx {
                    let k = self.s(l, i)? as u32;
                    let (o, t) = self.m.member(ty, k)?;
                    off += o;
                    ty = t;
                }
                Ptr::Push { off, ty: pointee }
            }
        })
    }

    fn step(&mut self, l: usize) -> Result<(), String> {
        let inst = self.inst(l).clone();
        let w = &inst.w;
        let m = self.m;
        match inst.op {
            // Config::stub_images: image reads give zero, image writes do nothing (OpSampledImage, OpImageSample*,
            // OpImageFetch, OpImageGather*, OpImageRead, OpImage, OpImageQuery*; OpImageWrite)
            99 if self.cfg.stub_images => self.advance(l),
            o if self.cfg.stub_images && (86..=107).contains(&o) => {
                let z = self.m.zero(w[0]);
                self.set(l, w[1], z);
                self.advance(l);
            }
            op::SELECTION_MERGE | op::LOOP_MERGE | op::MEMORY_BARRIER | op::NAME => self.advance(l),
            op::BRANCH => self.branch(l, w[0])?,
            op::BRANCH_CONDITIONAL => {
                let c = self.s(l, w[0])? != 0;
                self.branch(l, if c { w[1] } else { w[2] })?;
            }
            op::SWITCH => {
                let x = self.s(l, w[0])?;
                let mut t = w[1];
                for c in w[2..].chunks(2) {
                    if c[0] as u64 == x & 0xffff_ffff {
                        t = c[1];
                    }
                }
                self.branch(l, t)?;
            }
            // the lane ends where it is, its outputs discarded (helper, as a demoted lane's)
            OP_KILL | OP_TERMINATE_INVOCATION => {
                self.lanes[l].helper = true;
                self.lanes[l].frames.clear();
                self.lanes[l].done = true;
            }
            op::RETURN | op::RETURN_VALUE => {
                let v = if inst.op == op::RETURN_VALUE {
                    Some(self.get(l, w[0])?)
                } else {
                    None
                };
                let f = self.lanes[l].frames.pop().unwrap();
                // RDC_WATCH_FN=<function id>: a return of it whose low 24 bits are 0 (a descriptor lookup that missed)
                // is printed with the arguments it was called with; "auto": any function of 8 arguments (a descriptor)
                static WATCH: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
                if let Some(watch) = *WATCH.get_or_init(|| {
                    std::env::var("RDC_WATCH_FN").ok().and_then(|v| {
                        if v == "auto" {
                            Some(u32::MAX)
                        } else {
                            v.parse().ok()
                        }
                    })
                }) && (f.func == watch
                    || (watch == u32::MAX && m.funcs[&f.func].params.len() == 8))
                    && let Some(Val::S(r)) = &v
                    && r & 0xff_ffff == 0
                {
                    let params = &m.funcs[&f.func].params;
                    let args: Vec<String> = params
                        .iter()
                        .map(|p| match f.vals.get(p) {
                            Some(Val::S(x)) => format!("{:08x}", *x as u32),
                            _ => "????????".into(),
                        })
                        .collect();
                    eprintln!(
                        "watch: %{} returned {:08x} for ({})",
                        f.func,
                        *r as u32,
                        args.join(" ")
                    );
                }
                if self.lanes[l].frames.is_empty() {
                    self.lanes[l].done = true;
                } else {
                    if let (Some(id), Some(v)) = (f.ret_to, v) {
                        self.set(l, id, v);
                    }
                    self.advance(l);
                }
            }
            op::UNREACHABLE => return Err("OpUnreachable reached".into()),
            op::FUNCTION_CALL => {
                let callee = &m.funcs[&w[2]];
                let mut vals = IdMap::default();
                for (k, &p) in callee.params.iter().enumerate() {
                    vals.insert(p, self.get(l, w[3 + k])?);
                }
                self.lanes[l].frames.push(Frame {
                    func: w[2],
                    block: 0,
                    pc: 0,
                    prev: 0,
                    vals,
                    ret_to: Some(w[1]),
                });
                // the caller advances on return
            }
            op::VARIABLE => {
                // a Function variable: one per frame, kept with the lane's variables under its id
                let init = match w.get(3) {
                    Some(&i) => self.get(l, i)?,
                    None if self.cfg.zero_variables => match m.types.get(&w[0]) {
                        Some(Ty::Pointer(_, t)) => m.zero(*t),
                        _ => Val::Undef,
                    },
                    None => Val::Undef,
                };
                self.lanes[l].vars.insert(w[1], init);
                let pointee = match m.types.get(&w[0]) {
                    Some(Ty::Pointer(_, t)) => *t,
                    _ => w[0],
                };
                self.set(
                    l,
                    w[1],
                    Val::P(Ptr::Var {
                        var: w[1],
                        path: Vec::new(),
                        ty: pointee,
                    }),
                );
                self.advance(l);
            }
            _ => {
                let v = self.value(l, &inst)?;
                if let Some((id, v)) = v {
                    if trace_undef() && has_undef(&v) && inst.op != op::UNDEF {
                        eprintln!(
                            "lane {l}: %{id} undefined from opcode {} {:?}",
                            inst.op, inst.w
                        );
                    }
                    self.set(l, id, v);
                }
                self.advance(l);
            }
        }
        Ok(())
    }

    // the image operations, through Config::images
    fn image_op(&mut self, l: usize, inst: &Inst) -> Result<Option<(u32, Val)>, String> {
        let w = &inst.w;
        let handle = |v: Val| match v {
            Val::H(h) => Ok(h),
            v => Err(format!("image operand is not an image handle: {v:?}")),
        };
        let scalars = |v: Val| -> Vec<u64> {
            match v {
                Val::S(x) => vec![x],
                Val::C(p) => p
                    .into_iter()
                    .map(|x| match x {
                        Val::S(x) => x,
                        _ => 0,
                    })
                    .collect(),
                _ => vec![0],
            }
        };
        let texel = |t: [u32; 4]| Val::C(t.iter().map(|&x| Val::S(x as u64)).collect());
        // the Lod operand (ImageOperands bit 1) after the mask, else 0
        let lod_of = |s: &Self, at: usize| -> Result<Option<u64>, String> {
            match w.get(at) {
                Some(&mask) if mask & 2 != 0 => Ok(Some(s.s(l, w[at + (mask & 1) as usize + 1])?)),
                _ => Ok(None),
            }
        };
        // the image operands from `at`: (Lod, Grad (dx, dy), ConstOffset/Offset)
        let operands = |s: &Self,
                        at: usize|
         -> Result<
            (Option<f32>, Option<(Vec<f32>, Vec<f32>)>, Option<Vec<i64>>),
            String,
        > {
            let Some(&mask) = w.get(at) else {
                return Ok((None, None, None));
            };
            let fl = |v: Val| -> Vec<f32> {
                match v {
                    Val::S(x) => vec![f32::from_bits(x as u32)],
                    Val::C(p) => p
                        .into_iter()
                        .map(|x| {
                            if let Val::S(x) = x {
                                f32::from_bits(x as u32)
                            } else {
                                0.0
                            }
                        })
                        .collect(),
                    _ => vec![],
                }
            };
            let int = |v: Val| -> Vec<i64> {
                match v {
                    Val::S(x) => vec![x as u32 as i32 as i64],
                    Val::C(p) => p
                        .into_iter()
                        .map(|x| {
                            if let Val::S(x) = x {
                                x as u32 as i32 as i64
                            } else {
                                0
                            }
                        })
                        .collect(),
                    _ => vec![],
                }
            };
            let mut k = at + 1;
            let (mut lod, mut grad, mut off) = (None, None, None);
            if mask & 1 != 0 {
                k += 1;
            }
            if mask & 2 != 0 {
                lod = fl(s.get(l, w[k])?).first().copied();
                k += 1;
            }
            if mask & 4 != 0 {
                grad = Some((fl(s.get(l, w[k])?), fl(s.get(l, w[k + 1])?)));
                k += 2;
            }
            if mask & 0x18 != 0 {
                off = Some(int(s.get(l, w[k])?));
            }
            Ok((lod, grad, off))
        };
        let images = self.cfg.images.as_ref().unwrap();
        match inst.op {
            // OpSampledImage: the image with the sampler's descriptor
            86 => {
                let mut img = handle(self.get(l, w[2])?)?;
                let smp = handle(self.get(l, w[3])?)?;
                img.sampler = smp.sampler;
                Ok(Some((w[1], Val::H(img))))
            }
            // OpImageSampleExplicitLod (Lod or Grad, with an offset)
            88 => {
                let img = handle(self.get(l, w[2])?)?;
                let mut c: Vec<f32> = scalars(self.get(l, w[3])?)
                    .iter()
                    .map(|&x| f32::from_bits(x as u32))
                    .collect();
                let (lod, grad, off) = operands(self, 4)?;
                let size = images.size(&img, 0);
                let lod = match (lod, grad) {
                    (Some(x), _) => x,
                    (None, Some((dx, dy))) => {
                        let len = |d: &[f32]| {
                            d.iter()
                                .zip(size.iter())
                                .map(|(v, s)| (v * *s as f32).powi(2))
                                .sum::<f32>()
                                .sqrt()
                        };
                        let rho = len(&dx).max(len(&dy));
                        if rho > 0.0 { rho.log2() } else { 0.0 }
                    }
                    _ => 0.0,
                };
                if let Some(o) = off {
                    let m = lod.max(0.0).round() as u32;
                    for (k, d) in o.iter().enumerate().take(c.len()) {
                        let n = (size.get(k).copied().unwrap_or(1) >> m).max(1) as f32;
                        c[k] += *d as f32 / n;
                    }
                }
                Ok(Some((w[1], texel(images.sample(&img, &c, lod)))))
            }
            // OpImageSampleDrefExplicitLod: sampled image, coordinate, reference, image operands.
            90 => {
                let img = handle(self.get(l, w[2])?)?;
                let mut c: Vec<f32> = scalars(self.get(l, w[3])?)
                    .iter()
                    .map(|&x| f32::from_bits(x as u32))
                    .collect();
                let reference = f32::from_bits(self.s(l, w[4])? as u32);
                let (lod, grad, off) = operands(self, 5)?;
                let size = images.size(&img, 0);
                let lod = match (lod, grad) {
                    (Some(x), _) => x,
                    (None, Some((dx, dy))) => {
                        let len = |d: &[f32]| {
                            d.iter()
                                .zip(size.iter())
                                .map(|(v, s)| (v * *s as f32).powi(2))
                                .sum::<f32>()
                                .sqrt()
                        };
                        let rho = len(&dx).max(len(&dy));
                        if rho > 0.0 { rho.log2() } else { 0.0 }
                    }
                    _ => 0.0,
                };
                if let Some(o) = off {
                    let m = lod.max(0.0).round() as u32;
                    for (k, d) in o.iter().enumerate().take(c.len()) {
                        let n = (size.get(k).copied().unwrap_or(1) >> m).max(1) as f32;
                        // Dref offsets are integer texel offsets at the selected mip.
                        c[k] += *d as f32 / n;
                    }
                }
                Ok(Some((
                    w[1],
                    Val::S(images.sample_dref(&img, &c, lod, reference) as u64),
                )))
            }
            // OpImageGather
            96 => {
                let img = handle(self.get(l, w[2])?)?;
                let mut c: Vec<f32> = scalars(self.get(l, w[3])?)
                    .iter()
                    .map(|&x| f32::from_bits(x as u32))
                    .collect();
                let comp = self.s(l, w[4])? as u32;
                let (_, _, off) = operands(self, 5)?;
                if let Some(o) = off {
                    let size = images.size(&img, 0);
                    for (k, d) in o.iter().enumerate().take(c.len()) {
                        c[k] += *d as f32 / size.get(k).copied().unwrap_or(1).max(1) as f32;
                    }
                }
                Ok(Some((w[1], texel(images.gather(&img, &c, comp)))))
            }
            // OpImageFetch, OpImageRead
            95 | 98 => {
                let img = handle(self.get(l, w[2])?)?;
                let c: Vec<i64> = scalars(self.get(l, w[3])?)
                    .iter()
                    .map(|&x| x as u32 as i32 as i64)
                    .collect();
                let lod = if inst.op == 95 {
                    lod_of(self, 4)?.unwrap_or(0) as u32
                } else {
                    0
                };
                Ok(Some((w[1], texel(images.fetch(&img, &c, lod)))))
            }
            // OpImageWrite: image, coordinate, texel
            99 => {
                let img = handle(self.get(l, w[0])?)?;
                let c: Vec<i64> = scalars(self.get(l, w[1])?)
                    .iter()
                    .map(|&x| x as u32 as i32 as i64)
                    .collect();
                let v = scalars(self.get(l, w[2])?);
                let mut t = [0u32; 4];
                for (k, x) in v.iter().take(4).enumerate() {
                    t[k] = *x as u32;
                }
                images.write(&img, &c, t);
                Ok(None)
            }
            // OpImage: the image of a sampled image
            100 => {
                let mut img = handle(self.get(l, w[2])?)?;
                img.sampler = None;
                Ok(Some((w[1], Val::H(img))))
            }
            // OpImageQuerySizeLod, OpImageQuerySize
            103 | 104 => {
                let img = handle(self.get(l, w[2])?)?;
                let lod = if inst.op == 103 {
                    self.s(l, w[3])? as u32
                } else {
                    0
                };
                let s = images.size(&img, lod);
                let n = match self.m.types.get(&w[0]) {
                    Some(Ty::Vector(_, n)) => *n as usize,
                    _ => 1,
                };
                Ok(Some((
                    w[1],
                    if n == 1 {
                        Val::S(s[0] as u64)
                    } else {
                        Val::C(s[..n.min(3)].iter().map(|&x| Val::S(x as u64)).collect())
                    },
                )))
            }
            // OpImageQueryLevels
            106 => {
                let img = handle(self.get(l, w[2])?)?;
                Ok(Some((w[1], Val::S(images.levels(&img) as u64))))
            }
            o => Err(format!("image opcode {o} is not modelled")),
        }
    }

    // A dword of memory at a device address, as an OpLoad through a PhysicalStorageBuffer pointer reads it
    fn dword(&self, l: usize, addr: u64) -> Result<Val, String> {
        if self.m.uint32 == u32::MAX {
            return Err(
                "Bootytrap.AMD memory access in a module without a 32-bit uint type".into(),
            );
        }
        self.load(
            l,
            &Ptr::Psb {
                addr,
                ty: self.m.uint32,
            },
        )
    }

    /// Bootytrap.AMD (patches/mesa/README.md): the console's buffer instructions on its own V#s, and descriptor
    /// indices for T#/S#s. Buffer accesses follow the V#: 48-bit base (already moved to the device address), stride in
    /// word 1 [29:16], NUM_RECORDS in word 2 (bytes when the stride is 0, else elements); out of range reads 0 and
    /// writes nothing. Image and sampler descriptors become indices no set 0 slot has, so they read as unbound images.
    fn bootytrap_op(&mut self, l: usize, w: &[u32], ty: u32) -> Result<Val, String> {
        let words = |v: Val| -> Result<[u32; 4], String> {
            match v {
                Val::C(p) if p.len() >= 4 => {
                    let mut out = [0u32; 4];
                    for (k, x) in p.iter().take(4).enumerate() {
                        out[k] = match x {
                            Val::S(s) => *s as u32,
                            _ => return Err("an undefined descriptor word".into()),
                        };
                    }
                    Ok(out)
                }
                _ => Err("a descriptor that is not a uvec4".into()),
            }
        };
        let count = match self.m.types.get(&ty) {
            Some(Ty::Vector(_, n)) => *n,
            _ => 1,
        };
        let pack = |xs: Vec<Val>| {
            if xs.len() == 1 {
                xs.into_iter().next().unwrap()
            } else {
                Val::C(xs)
            }
        };
        match w[3] {
            2 | 3 => {
                // the image access names the T#/S# by an index; otherwise one no descriptor set slot has, so the
                // image or sampler reads as unbound (zero)
                let mut raw = words(self.get(l, w[4])?)?.to_vec();
                if w[3] == 2 {
                    raw.extend(words(self.get(l, w[5])?)?);
                }
                if self.cfg.log_reads && w[3] != 3 && raw.len() == 8 {
                    self.descriptors.borrow_mut().insert(raw.clone());
                }
                let index = self
                    .cfg
                    .images
                    .as_ref()
                    .and_then(|i| i.raw_descriptor(&raw, w[3] == 3));
                Ok(Val::S(index.unwrap_or(u32::MAX) as u64))
            }
            8 => {
                // SBufferLoad(V#, byte offset)
                let d = words(self.get(l, w[4])?)?;
                if self.cfg.log_reads {
                    self.descriptors.borrow_mut().insert(d.to_vec());
                }
                let off = self.s(l, w[5])?;
                let base = vsharp_base(&d);
                // the range in bytes: num_records, times the stride when the V# has one
                let stride = ((d[1] >> 16) & 0x3fff) as u64;
                let range = d[2] as u64 * stride.max(1);
                let mut out = Vec::new();
                for k in 0..count as u64 {
                    let o = off.wrapping_add(4 * k) & !3;
                    out.push(if o + 4 <= range {
                        self.dword(l, base + o)?
                    } else {
                        Val::S(0)
                    });
                }
                Ok(pack(out))
            }
            4 | 5 | 6 | 7 => {
                // BufferLoad / BufferLoadFormat / TypedBufferLoad(V#, voffset, soffset, vindex, base, access[, fmt]),
                // BufferStore(data, V#, voffset, soffset, vindex, base, access)
                let store = w[3] == 7;
                let a = if store { 5 } else { 4 };
                let d = words(self.get(l, w[a])?)?;
                if self.cfg.log_reads {
                    self.descriptors.borrow_mut().insert(d.to_vec());
                }
                let voff = self.s(l, w[a + 1])?;
                let soff = self.s(l, w[a + 2])?;
                let vindex = self.s(l, w[a + 3])?;
                let konst = |x: u32| -> u64 {
                    match self.m.consts.get(&x) {
                        Some(Val::S(v)) => *v,
                        _ => 0,
                    }
                };
                let inst_off = konst(w[a + 4]);
                let base = vsharp_base(&d);
                let stride = ((d[1] >> 16) & 0x3fff) as u64;
                let records = d[2] as u64;
                let offset = voff.wrapping_add(inst_off);
                let in_range = |o: u64| -> bool {
                    if stride == 0 {
                        o.wrapping_add(4) <= records
                    } else {
                        vindex < records
                    }
                };
                let at = base
                    .wrapping_add(vindex.wrapping_mul(stride))
                    .wrapping_add(soff);
                if store {
                    let data = self.get(l, w[4])?;
                    let parts = match data {
                        Val::C(p) => p,
                        v => vec![v],
                    };
                    for (k, part) in parts.into_iter().enumerate() {
                        let o = offset.wrapping_add(4 * k as u64);
                        if let Val::S(x) = part
                            && in_range(o)
                        {
                            self.mem_insert(at.wrapping_add(o), x as u32);
                        }
                    }
                    return Ok(Val::Undef);
                }
                let format = if w[3] == 6 {
                    konst(w[a + 6]) as u32
                } else {
                    (d[3] >> 12) & 0x7f
                };
                if w[3] == 4 {
                    let mut out = Vec::new();
                    for k in 0..count as u64 {
                        let o = offset.wrapping_add(4 * k);
                        out.push(if in_range(o) {
                            self.dword(l, at.wrapping_add(o) & !3)?
                        } else {
                            Val::S(0)
                        });
                    }
                    return Ok(pack(out));
                }
                // format loads: the element's components, then DST_SEL (word 3 [11:0], BufferLoadFormat only)
                // packed 32-bit formats: (bit offset, width) per component, R first
                let packed: Option<([(u32, u32); 4], char)> = match format {
                    // 10_10_10_2: R in the high bits; 2_10_10_10: R in the low bits (Vulkan's A2B10G10R10)
                    44..=49 => Some((
                        [(22, 10), (12, 10), (2, 10), (0, 2)],
                        b"nsuuui"[(format - 44) as usize] as char,
                    )),
                    50..=55 => Some((
                        [(0, 10), (10, 10), (20, 10), (30, 2)],
                        b"nsuuui"[(format - 50) as usize] as char,
                    )),
                    _ => None,
                };
                let (comps, bits, kind) = match packed {
                    Some((_, kind)) => (4, 8, kind),
                    None => buffer_format(format).ok_or_else(|| {
                        format!("Bootytrap.AMD buffer format {format} is not modelled")
                    })?,
                };
                let layout: Vec<(u32, u32)> = match packed {
                    Some((l, _)) => l.to_vec(),
                    None => (0..comps).map(|c| (c * bits, bits)).collect(),
                };
                let bytes = (comps * bits / 8) as u64;
                let mut raw = Vec::new();
                for k in 0..bytes.div_ceil(4) {
                    let o = offset.wrapping_add(4 * k);
                    raw.push(
                        match if in_range(offset) {
                            self.dword(l, at.wrapping_add(o) & !3)?
                        } else {
                            Val::S(0)
                        } {
                            Val::S(x) => x as u32,
                            _ => 0,
                        },
                    );
                }
                let field = |c: u32| -> u64 {
                    let (bit, width) = layout[c as usize];
                    let w0 = raw.get((bit / 32) as usize).copied().unwrap_or(0) as u64;
                    (w0 >> (bit % 32)) & ((1u64 << width) - 1)
                };
                let one: u64 = if kind == 'u' || kind == 'i' {
                    1
                } else {
                    1.0f32.to_bits() as u64
                };
                let value = |c: u32| -> u64 {
                    if c >= comps {
                        return if c == 3 { one } else { 0 };
                    }
                    let x = field(c);
                    let bits = layout[c as usize].1;
                    match kind {
                        'u' => x,
                        'i' => (((x << (64 - bits)) as i64) >> (64 - bits)) as u64 & 0xffff_ffff,
                        'f' if bits == 32 => x,
                        'f' if bits == 16 => {
                            half::f16::from_bits(x as u16).to_f32().to_bits() as u64
                        }
                        'n' => ((x as f32) / (((1u64 << bits) - 1) as f32)).to_bits() as u64,
                        's' => {
                            let v = ((x << (64 - bits)) as i64 >> (64 - bits)) as f32;
                            (v / (((1u64 << (bits - 1)) - 1) as f32))
                                .max(-1.0)
                                .to_bits() as u64
                        }
                        _ => x,
                    }
                };
                let sel = |k: u32| -> u64 {
                    if w[3] != 5 {
                        return value(k);
                    }
                    match (d[3] >> (3 * k)) & 7 {
                        0 => 0,
                        1 => one,
                        4..=7 => value(((d[3] >> (3 * k)) & 7) - 4),
                        _ => 0,
                    }
                };
                Ok(pack((0..count).map(|k| Val::S(sel(k))).collect()))
            }
            // BvhIntersectRay(uvec4 descriptor, uvec2 node, float extent, vec3 origin, dir, inverse dir): the node test as
            // the hardware does it (tools/xdxr_bvh.py intersect_node, docs/bvh.md): base = descriptor bits [39:0] in
            // 256-byte units, the node at base + (node & ~7) << 3; a box node returns its children's pointers (misses
            // 0xffffffff, nearest first with descriptor bit 63), a triangle node t numerator, denominator and the I/J
            // numerators. DBG_BVH=1 logs every call.
            1 => {
                let d = words(self.get(l, w[4])?)?;
                let nv = scalars_of(self.get(l, w[5])?);
                let node = nv.first().copied().unwrap_or(0) | (nv.get(1).copied().unwrap_or(0) << 32);
                let fl = |v: u64| f32::from_bits(v as u32);
                let extent = fl(self.s(l, w[6])?);
                let v3 = |s: &Self, id: u32| -> Result<[f32; 3], String> {
                    let x = scalars_of(s.get(l, id)?);
                    Ok([fl(x[0]), fl(x[1]), fl(x[2])])
                };
                let (org, dir, inv) = (v3(self, w[7])?, v3(self, w[8])?, v3(self, w[9])?);
                let base = ((((d[1] & 0xff) as u64) << 32) | d[0] as u64) << 8;
                let addr = base.wrapping_add((node & !7) << 3) & 0xffff_ffff_ffff;
                let kind = (node & 7) as u32;
                let rd = |s: &Self, a: u64| -> Result<u32, String> {
                    match s.dword(l, a)? {
                        Val::S(x) => Ok(x as u32),
                        _ => Err(format!("BVH node word at {a:#x} is undefined")),
                    }
                };
                let out: [u32; 4] = if kind <= 3 {
                    const VERTS: [[u64; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];
                    let mut v = [[0f32; 3]; 3];
                    for (k, &s) in VERTS[kind as usize].iter().enumerate() {
                        for c in 0..3 {
                            v[k][c] = f32::from_bits(rd(self, addr + 12 * s + 4 * c as u64)?);
                        }
                    }
                    let remap = (rd(self, addr + 60)? >> (8 * kind)) & 0xff;
                    bvh_triangle(&v, org, dir, remap).map(f32::to_bits)
                } else if kind == 4 || kind == 5 {
                    let mut kids = [0u32; 4];
                    let mut dist = [f32::INFINITY; 4];
                    for i in 0..4 {
                        kids[i] = rd(self, addr + 4 * i as u64)?;
                        let (lo, hi) = if kind == 4 {
                            let b = addr + 16 + 12 * i as u64;
                            let ws = [rd(self, b)?, rd(self, b + 4)?, rd(self, b + 8)?];
                            let h = |k: usize| {
                                let x = (ws[k / 2] >> (16 * (k % 2))) & 0xffff;
                                f16_to_f32(x).clamp(f32::MIN, f32::MAX)
                            };
                            ([h(0), h(1), h(2)], [h(3), h(4), h(5)])
                        } else {
                            let b = addr + 16 + 24 * i as u64;
                            let mut f = [0f32; 6];
                            for (k, x) in f.iter_mut().enumerate() {
                                *x = f32::from_bits(rd(self, b + 4 * k as u64)?);
                            }
                            ([f[0], f[1], f[2]], [f[3], f[4], f[5]])
                        };
                        dist[i] = bvh_box(extent, org, dir, inv, lo, hi);
                        if !(dist[i] != f32::INFINITY && dist[i] <= extent) {
                            kids[i] = 0xffff_ffff;
                        }
                    }
                    if d[1] >> 31 != 0 {
                        for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
                            if dist[a] > dist[b] {
                                dist.swap(a, b);
                                kids.swap(a, b);
                            }
                        }
                    }
                    kids
                } else {
                    [f32::INFINITY.to_bits(), 1.0f32.to_bits(), 0, 0]
                };
                if std::env::var_os("DBG_BVH").is_some() {
                    eprintln!(
                        "DBG_BVH lane {l} node {node:#x} base {base:#x} addr {addr:#x} kind {kind} -> {:08x} {:08x} {:08x} {:08x}",
                        out[0], out[1], out[2], out[3]
                    );
                }
                Ok(Val::C(out.iter().map(|&x| Val::S(x as u64)).collect()))
            }
            // WorkgroupIndex: the linear index of this workgroup (x fastest)
            9 => {
                let (w, n) = (self.cfg.workgroup_id, self.cfg.num_workgroups);
                Ok(Val::S((w[0] + n[0] * (w[1] + n[1] * w[2])) as u64))
            }
            12 => {
                // MulLegacy(a, b): +0 when either is +-0, inf and NaN included; else a * b
                let a = f32::from_bits(self.s(l, w[4])? as u32);
                let b = f32::from_bits(self.s(l, w[5])? as u32);
                let r = if a == 0.0 || b == 0.0 { 0.0 } else { a * b };
                Ok(Val::S(u64::from(r.to_bits())))
            }
            10 | 11 => Err(format!(
                "Bootytrap.AMD {} is not modelled in the interpreter",
                if w[3] == 10 { "BufferStoreFormat" } else { "BufferLoadFormatD16" }
            )),
            k => Err(format!("Bootytrap.AMD instruction {k}")),
        }
    }

    // an instruction with no control effect: its result, if it has one
    fn value(&mut self, l: usize, inst: &Inst) -> Result<Option<(u32, Val)>, String> {
        let w = &inst.w;
        let m = self.m;
        let ty = w.first().copied().unwrap_or(0);
        let id = w.get(1).copied().unwrap_or(0);
        let out = |v: Val| Ok(Some((id, v)));
        if self.cfg.images.is_some() && !self.cfg.stub_images && (86..=107).contains(&inst.op) {
            return self.image_op(l, inst);
        }
        // no image access at all: an unbound image, as stub_images (reads zero, writes nothing), rather than reading
        // the image operands' literals as ids
        if self.cfg.images.is_none() && (86..=107).contains(&inst.op) {
            return if inst.op == 99 { Ok(None) } else { out(self.m.zero(ty)) };
        }
        // OpDemoteToHelperInvocation, OpIsHelperInvocationEXT
        if inst.op == OP_DEMOTE {
            self.lanes[l].helper = true;
            return Ok(None);
        }
        if inst.op == 5381 {
            return Ok(Some((w[1], Val::S(self.lanes[l].helper as u64))));
        }
        if inst.op == OP_SET_MESH_OUTPUTS {
            let count = |v: Val| match v {
                Val::S(x) => Ok(x as u32),
                _ => Err("undefined mesh output count".to_string()),
            };
            let counts = (count(self.get(l, w[0])?)?, count(self.get(l, w[1])?)?);
            self.mesh_counts = Some(counts);
            return Ok(None);
        }
        match inst.op {
            op::UNDEF => out(m.undef_of(ty)),
            op::IMAGE_TEXEL_POINTER => {
                let Val::P(Ptr::Var { var, path, .. }) = self.get(l, w[2])? else {
                    return Err("a texel pointer into a non-variable".into());
                };
                let binding = *self
                    .m
                    .bindings
                    .get(&var)
                    .ok_or("a texel pointer into an unbound image")?;
                // the variable's pointee, through an array of images, is the image type
                let mut t = self.m.globals.get(&var).map(|g| g.0).unwrap_or(0);
                let image = loop {
                    match m.types.get(&t) {
                        Some(Ty::Pointer(_, p))
                        | Some(Ty::RuntimeArray(p))
                        | Some(Ty::Array(p, _)) => t = *p,
                        Some(Ty::Image(it)) => break *it,
                        _ => return Err("a texel pointer into a non-image".into()),
                    }
                };
                let coord: Vec<i64> = match self.get(l, w[3])? {
                    Val::S(x) => vec![x as u32 as i32 as i64],
                    Val::C(cs) => cs
                        .iter()
                        .map(|c| match c {
                            Val::S(x) => Ok(*x as u32 as i32 as i64),
                            _ => Err("a texel coordinate that is not a number".to_string()),
                        })
                        .collect::<Result<_, _>>()?,
                    _ => return Err("a texel coordinate that is not a number".into()),
                };
                let bits = match m.types.get(&ty) {
                    Some(Ty::Pointer(_, p)) => m.scalar(*p).0,
                    _ => 32,
                };
                let handle = Handle {
                    binding,
                    index: path.first().copied().unwrap_or(0) as u64,
                    image: Some(image),
                    sampler: None,
                };
                out(Val::P(Ptr::Texel {
                    image: handle,
                    coord,
                    bits,
                }))
            }
            op::LOAD => {
                let Val::P(p) = self.get(l, w[2])? else {
                    return Err("load through a non-pointer".into());
                };
                // an image or sampler of a descriptor array: a handle to it
                if self.cfg.images.is_some()
                    && let Ptr::Var { var, path, .. } = &p
                    && matches!(self.m.globals.get(var), Some(&(_, SC_UNIFORM_CONSTANT)))
                    && let Some(&binding) = self.m.bindings.get(var)
                {
                    let index = path.first().copied().unwrap_or(0) as u64;
                    let h = match m.types.get(&ty) {
                        Some(Ty::Image(it)) => Some(Handle {
                            binding,
                            index,
                            image: Some(*it),
                            sampler: None,
                        }),
                        Some(Ty::Sampler) => Some(Handle {
                            binding,
                            index,
                            image: None,
                            sampler: Some((binding, index)),
                        }),
                        _ => None,
                    };
                    if let Some(h) = h {
                        return out(Val::H(h));
                    }
                }
                let v = self.load(l, &p)?;
                out(v)
            }
            op::STORE => {
                let Val::P(p) = self.get(l, w[0])? else {
                    return Err("store through a non-pointer".into());
                };
                let v = self.get(l, w[1])?;
                if matches!(v, Val::Undef) && !matches!(p, Ptr::Var { .. }) {
                    return Err(format!("OpStore of an undefined value %{} to memory", w[1]));
                }
                self.store(l, &p, v)?;
                Ok(None)
            }
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN => {
                let Val::P(base) = self.get(l, w[2])? else {
                    return Err("access chain on a non-pointer".into());
                };
                if let Ptr::Var { var, path, .. } = &base
                    && path.is_empty()
                    && w.len() > 3
                    && matches!(self.m.globals.get(var), Some(&(_, SC_UNIFORM_CONSTANT)))
                    && let Some(&binding) = self.m.bindings.get(var)
                {
                    let k = self.s(l, w[3])?;
                    let mut d = self.descriptor_indices.borrow_mut();
                    let e = d.entry(binding).or_insert((0, 0));
                    e.0 = e.0.max(k);
                    e.1 += 1;
                }
                let p = self.chain(l, base, &w[3..], ty)?;
                out(Val::P(p))
            }
            op::CONVERT_U_TO_PTR => {
                let a = self.s(l, w[2])?;
                let pointee = match m.types.get(&ty) {
                    Some(Ty::Pointer(_, t)) => *t,
                    _ => ty,
                };
                out(Val::P(Ptr::Psb {
                    addr: a,
                    ty: pointee,
                }))
            }
            op::COPY_OBJECT => out(self.get(l, w[2])?),
            op::COMPOSITE_CONSTRUCT => {
                let mut parts = Vec::new();
                for &c in &w[2..] {
                    match (m.types.get(&ty), self.get(l, c)?) {
                        // vector of vectors flattens
                        (Some(Ty::Vector(..)), Val::C(inner)) => parts.extend(inner),
                        (_, v) => parts.push(v),
                    }
                }
                out(Val::C(parts))
            }
            op::COMPOSITE_EXTRACT => {
                let mut v = self.get(l, w[2])?;
                for &i in &w[3..] {
                    v = match v {
                        Val::C(mut p) => p.swap_remove(i as usize),
                        Val::Undef => Val::Undef,
                        _ => return Err("extract from a scalar".into()),
                    };
                }
                out(v)
            }
            op::COMPOSITE_INSERT => {
                let mut c = self.get(l, w[3])?;
                let path: Vec<u32> = w[4..].to_vec();
                set_path(&mut c, &path, self.get(l, w[2])?)?;
                out(c)
            }
            op::VECTOR_EXTRACT_DYNAMIC => {
                let v = self.get(l, w[2])?;
                let i = self.s(l, w[3])? as usize;
                match v {
                    Val::C(p) => out(p.get(i).cloned().unwrap_or(Val::Undef)),
                    _ => Err("dynamic extract from a scalar".into()),
                }
            }
            op::VECTOR_SHUFFLE => {
                let (Val::C(a), Val::C(b)) = (self.get(l, w[2])?, self.get(l, w[3])?) else {
                    return Err("shuffle of non-vectors".into());
                };
                let all: Vec<Val> = a.into_iter().chain(b).collect();
                out(Val::C(
                    w[4..]
                        .iter()
                        .map(|&k| all.get(k as usize).cloned().unwrap_or(Val::Undef))
                        .collect(),
                ))
            }
            op::SELECT => {
                let c = self.get(l, w[2])?;
                let (a, b) = (self.get(l, w[3])?, self.get(l, w[4])?);
                out(match c {
                    Val::S(c) => {
                        if c != 0 {
                            a
                        } else {
                            b
                        }
                    }
                    Val::C(cs) => {
                        let (Val::C(a), Val::C(b)) = (a, b) else {
                            return Err("vector select of scalars".into());
                        };
                        Val::C(
                            cs.iter()
                                .zip(a.into_iter().zip(b))
                                .map(|(c, (x, y))| if *c == Val::S(0) { y } else { x })
                                .collect(),
                        )
                    }
                    _ => return Err("select on an undefined condition".into()),
                })
            }
            // OpFmaKHR: one rounding, as GLSL.std.450 Fma is modelled (the f32 denormal mode applies the same way)
            4427 => {
                let args: Vec<Val> = w[2..5]
                    .iter()
                    .map(|&a| self.get(l, a))
                    .collect::<Result<_, _>>()?;
                let (bits, _, _) = m.scalar(ty);
                let flushes = m.ftz32 && bits == 32;
                out(lanewise_n(&args, &mut |xs| {
                    if bits == 16 {
                        let xs: Vec<u64> = xs.iter().map(|&x| h2f(x)).collect();
                        return Ok(map_scalars(&glsl(50, &xs, 32)?, f2h));
                    }
                    if !flushes {
                        return glsl(50, xs, bits);
                    }
                    let xs: Vec<u64> = xs.iter().map(|&x| ftz(x)).collect();
                    Ok(match glsl(50, &xs, bits)? {
                        Val::S(r) => Val::S(ftz(r)),
                        v => v,
                    })
                })?)
            }
            op::EXT_INST if w[2] == m.bootytrap && m.bootytrap != u32::MAX => {
                let v = self.bootytrap_op(l, w, ty)?;
                out(v)
            }
            op::EXT_INST => {
                if w[2] != m.glsl {
                    return Err("an extended instruction set other than GLSL.std.450".into());
                }
                let args: Vec<Val> = w[4..]
                    .iter()
                    .map(|&a| self.get(l, a))
                    .collect::<Result<_, _>>()?;
                let (bits, _, float) = m.scalar(ty);
                let flushes = m.ftz32 && bits == 32 && GLSL_FLUSHED.contains(&w[3]);
                out(lanewise_n(&args, &mut |xs| {
                    if float && bits == 16 {
                        let xs: Vec<u64> = xs.iter().map(|&x| h2f(x)).collect();
                        return Ok(map_scalars(&glsl(w[3], &xs, 32)?, f2h));
                    }
                    if !flushes {
                        return glsl(w[3], xs, bits);
                    }
                    let xs: Vec<u64> = xs.iter().map(|&x| ftz(x)).collect();
                    Ok(match glsl(w[3], &xs, bits)? {
                        Val::S(r) => Val::S(ftz(r)),
                        v => v,
                    })
                })?)
            }
            op::I_ADD_CARRY | op::I_SUB_BORROW | op::U_MUL_EXTENDED | op::S_MUL_EXTENDED => {
                let (a, b) = (self.s(l, w[2])?, self.s(l, w[3])?);
                let mem = match m.types.get(&ty) {
                    Some(Ty::Struct(ms)) => ms[0],
                    _ => ty,
                };
                let (bits, _, _) = m.scalar(mem);
                let mask = mask(bits);
                let (lo, hi) = match inst.op {
                    op::I_ADD_CARRY => {
                        let s = (a & mask) + (b & mask);
                        (s & mask, (s >> bits) & 1)
                    }
                    op::I_SUB_BORROW => {
                        ((a.wrapping_sub(b)) & mask, ((a & mask) < (b & mask)) as u64)
                    }
                    op::U_MUL_EXTENDED => {
                        let p = (a & mask) as u128 * (b & mask) as u128;
                        ((p as u64) & mask, ((p >> bits) as u64) & mask)
                    }
                    _ => {
                        let p = sext(a, bits) as i128 * sext(b, bits) as i128;
                        ((p as u64) & mask, ((p >> bits) as u64) & mask)
                    }
                };
                out(Val::C(vec![Val::S(lo), Val::S(hi)]))
            }
            op::ATOMIC_LOAD => {
                let Val::P(p) = self.get(l, w[2])? else {
                    return Err("atomic on a non-pointer".into());
                };
                out(self.load(l, &p)?)
            }
            op::ATOMIC_STORE => {
                let Val::P(p) = self.get(l, w[0])? else {
                    return Err("atomic on a non-pointer".into());
                };
                let v = self.get(l, w[3])?;
                self.store(l, &p, v)?;
                Ok(None)
            }
            op::ATOMIC_EXCHANGE..=op::ATOMIC_XOR => {
                let Val::P(p) = self.get(l, w[2])? else {
                    return Err("atomic on a non-pointer".into());
                };
                let shared = self.cfg.shared_memory.clone();
                let _serial = shared.as_ref().map(|m| m.atomic.lock().unwrap());
                let (bits, _, _) = m.scalar(ty);
                let old = match self.load(l, &p)? {
                    Val::S(x) => x,
                    // a replay: workgroup memory nothing wrote yet holds some number on the GPU, here 0
                    Val::Undef if self.cfg.unmapped_zero => 0,
                    _ => return Err("atomic on undefined memory".into()),
                };
                let arg = |k: usize| self.s(l, w[k]);
                let mk = mask(bits);
                let new = match inst.op {
                    op::ATOMIC_EXCHANGE => arg(5)?,
                    op::ATOMIC_COMPARE_EXCHANGE => {
                        let (v, cmp) = (arg(6)?, arg(7)?);
                        if old & mk == cmp & mk { v } else { old }
                    }
                    op::ATOMIC_I_INCREMENT => old.wrapping_add(1),
                    op::ATOMIC_I_DECREMENT => old.wrapping_sub(1),
                    op::ATOMIC_I_ADD => old.wrapping_add(arg(5)?),
                    op::ATOMIC_I_SUB => old.wrapping_sub(arg(5)?),
                    op::ATOMIC_S_MIN => {
                        let a = arg(5)?;
                        if sext(a, bits) < sext(old, bits) {
                            a
                        } else {
                            old
                        }
                    }
                    op::ATOMIC_S_MAX => {
                        let a = arg(5)?;
                        if sext(a, bits) > sext(old, bits) {
                            a
                        } else {
                            old
                        }
                    }
                    op::ATOMIC_U_MIN => old.min(arg(5)? & mk),
                    op::ATOMIC_U_MAX => old.max(arg(5)? & mk),
                    op::ATOMIC_AND => old & arg(5)?,
                    op::ATOMIC_OR => old | arg(5)?,
                    op::ATOMIC_XOR => old ^ arg(5)?,
                    o => return Err(format!("atomic opcode {o}")),
                };
                self.store(l, &p, Val::S(new & mk))?;
                out(Val::S(old))
            }
            _ => {
                let args: Vec<Val> = w[2..]
                    .iter()
                    .map(|&a| self.get(l, a))
                    .collect::<Result<_, _>>()?;
                let opnd_ty = self.type_of_operand(l, w.get(2).copied())?;
                let v = arith(m, inst.op, ty, opnd_ty, &args)?;
                out(v)
            }
        }
    }

    // the type of an operand, for ops whose result type does not give the operands' (compares, conversions)
    fn type_of_operand(&self, _l: usize, id: Option<u32>) -> Result<u32, String> {
        let Some(id) = id else { return Ok(0) };
        Ok(*self.m.types_of.get(&id).unwrap_or(&0))
    }

    // the subgroup operations and barriers: every lane at this instruction answers together
    fn sync(&mut self, at: &[usize], inst: &Inst, live: usize) -> Result<(), String> {
        let m = self.m;
        // OpImageSampleImplicitLod: the LOD from the quad's coordinate differences (fine), then an explicit-LOD sample
        if inst.op == 87 {
            let w = &inst.w;
            let coords = |s: &Self, l: usize| -> Result<Vec<f32>, String> {
                Ok(match s.get(l, w[3])? {
                    Val::S(x) => vec![f32::from_bits(x as u32)],
                    Val::C(p) => p
                        .into_iter()
                        .map(|x| {
                            if let Val::S(x) = x {
                                f32::from_bits(x as u32)
                            } else {
                                0.0
                            }
                        })
                        .collect(),
                    _ => vec![0.0],
                })
            };
            let mut results = Vec::new();
            for &l in at {
                let me = self.lanes[l].index as usize;
                let base = me & !3;
                let (x, y) = (me & 1, (me >> 1) & 1);
                let lane_at = |k: usize| {
                    (0..self.lanes.len())
                        .find(|&o| self.lanes[o].index as usize == base + k && at.contains(&o))
                        .unwrap_or(l)
                };
                let c = |k: usize| coords(self, lane_at(k));
                let (c00, c10) = (c(y * 2)?, c(y * 2 + 1)?);
                let (c0, c1) = (c(x)?, c(2 + x)?);
                let img = match self.get(l, w[2])? {
                    Val::H(h) => h,
                    v => return Err(format!("image operand is not an image handle: {v:?}")),
                };
                let images = self.cfg.images.as_ref().unwrap();
                let size = images.size(&img, 0);
                let len = |a: &[f32], b: &[f32]| {
                    a.iter()
                        .zip(b)
                        .zip(size.iter())
                        .map(|((p, q), s)| ((q - p) * *s as f32).powi(2))
                        .sum::<f32>()
                        .sqrt()
                };
                let rho = len(&c00, &c10).max(len(&c0, &c1));
                let mut lod = if rho > 0.0 { rho.log2() } else { -16.0 };
                let mut coord = coords(self, l)?;
                if let Some(&mask) = w.get(4) {
                    let mut k = 5;
                    if mask & 1 != 0 {
                        lod += f32::from_bits(self.s(l, w[k])? as u32);
                        k += 1;
                    }
                    if mask & 0x18 != 0 {
                        let off: Vec<i64> = match self.get(l, w[k])? {
                            Val::S(v) => vec![v as u32 as i32 as i64],
                            Val::C(p) => p
                                .into_iter()
                                .map(|v| {
                                    if let Val::S(v) = v {
                                        v as u32 as i32 as i64
                                    } else {
                                        0
                                    }
                                })
                                .collect(),
                            _ => vec![],
                        };
                        let mip = lod.max(0.0).round() as u32;
                        for (k, d) in off.iter().enumerate().take(coord.len()) {
                            let n = (size.get(k).copied().unwrap_or(1) >> mip).max(1) as f32;
                            coord[k] += *d as f32 / n;
                        }
                    }
                }
                let t = images.sample(&img, &coord, lod);
                results.push(Val::C(t.iter().map(|&x| Val::S(x as u64)).collect()));
            }
            for (k, &l) in at.iter().enumerate() {
                self.set(l, w[1], results[k].clone());
                self.advance(l);
            }
            let _ = live;
            return Ok(());
        }
        // OpDPdx/OpDPdy/OpFwidth (Fine, Coarse): lanes are 2x2 quads, lane = quad * 4 + y * 2 + x
        if (207..=215).contains(&inst.op) {
            let w = &inst.w;
            let floats = |v: Val| -> Vec<f32> {
                match v {
                    Val::S(x) => vec![f32::from_bits(x as u32)],
                    Val::C(p) => p
                        .into_iter()
                        .map(|x| {
                            if let Val::S(x) = x {
                                f32::from_bits(x as u32)
                            } else {
                                0.0
                            }
                        })
                        .collect(),
                    _ => vec![0.0],
                }
            };
            let vector = matches!(m.types.get(&w[0]), Some(Ty::Vector(..)));
            let mut results = Vec::new();
            for &l in at {
                let me = self.lanes[l].index as usize;
                let base = me & !3;
                let (x, y) = (me & 1, (me >> 1) & 1);
                let value = |k: usize| -> Result<Vec<f32>, String> {
                    let lane = (0..self.lanes.len())
                        .find(|&o| self.lanes[o].index as usize == base + k && at.contains(&o));
                    Ok(floats(self.get(lane.unwrap_or(l), w[2])?))
                };
                let coarse = (213..=215).contains(&inst.op) || (207..=209).contains(&inst.op);
                let (rx, cy) = if coarse { (0, 0) } else { (y, x) };
                let sub = |a: Vec<f32>, b: Vec<f32>| {
                    a.iter()
                        .zip(b.iter())
                        .map(|(p, q)| p - q)
                        .collect::<Vec<f32>>()
                };
                let dx = sub(value(rx * 2 + 1)?, value(rx * 2)?);
                let dy = sub(value(2 + cy)?, value(cy)?);
                let r: Vec<f32> = match inst.op {
                    207 | 210 | 213 => dx,
                    208 | 211 | 214 => dy,
                    _ => dx
                        .iter()
                        .zip(dy.iter())
                        .map(|(a, b)| a.abs() + b.abs())
                        .collect(),
                };
                results.push(if vector {
                    Val::C(r.iter().map(|f| Val::S(f.to_bits() as u64)).collect())
                } else {
                    Val::S(r.first().copied().unwrap_or(0.0).to_bits() as u64)
                });
            }
            for (k, &l) in at.iter().enumerate() {
                self.set(l, w[1], results[k].clone());
                self.advance(l);
            }
            return Ok(());
        }
        if inst.op == op::CONTROL_BARRIER {
            let scope = self.s(at[0], inst.w[0])?;
            // a barrier waits for waves: lanes masked off in a wave that reached it do not hold it
            if scope != SCOPE_SUBGROUP && at.len() != live {
                let wave = |l: usize| self.lanes[l].index / self.cfg.subgroup.max(1);
                let arrived: victory_shader::hash::HashSet<u32> = at.iter().map(|&l| wave(l)).collect();
                if (0..self.lanes.len()).any(|l| !self.lanes[l].done && !arrived.contains(&wave(l)))
                {
                    return Err("a workgroup barrier not reached by every wave".into());
                }
            }
            for &l in at {
                self.advance(l);
            }
            return Ok(());
        }
        // SwizzleInvocationsMaskedAMD (2): lane ((i & and) | or) ^ xor of each 32-lane group, 0 from a lane not here
        if inst.op == op::EXT_INST {
            let w = &inst.w;
            if w[3] != 2 {
                return Err(format!("SPV_AMD_shader_ballot instruction {}", w[3]));
            }
            let Val::C(mask) = self.get(at[0], w[5])? else {
                return Err("a swizzle mask that is not a uvec3".into());
            };
            let k = |i: usize| match mask.get(i) {
                Some(Val::S(x)) => Ok(*x as u32 & 31),
                _ => Err("an undefined swizzle mask".to_string()),
            };
            let (and, or, xor) = (k(0)?, k(1)?, k(2)?);
            let sub = self.cfg.subgroup;
            let mut results = Vec::new();
            for &l in at {
                let me = self.lanes[l].index;
                let src = (me & !31) | ((((me & 31) & and) | or) ^ xor);
                let from = at
                    .iter()
                    .copied()
                    .find(|&o| self.lanes[o].index / sub == me / sub && self.lanes[o].index == src);
                results.push(match from {
                    Some(o) => self.get(o, w[4])?,
                    None => Val::S(0),
                });
            }
            for (k, &l) in at.iter().enumerate() {
                self.set(l, w[1], results[k].clone());
                self.advance(l);
            }
            return Ok(());
        }
        let w = &inst.w;
        let (ty, id) = (w[0], w[1]);
        if self.s(at[0], w[2])? != SCOPE_SUBGROUP {
            return Err("a non-subgroup scope".into());
        }
        let sub = self.cfg.subgroup;
        let mut results = Vec::new();
        for &l in at {
            let me = self.lanes[l].index;
            let group: Vec<usize> = at
                .iter()
                .copied()
                .filter(|&o| self.lanes[o].index / sub == me / sub)
                .collect();
            let lane_of = |o: usize| self.lanes[o].index % sub;
            let value_at = |k: usize| -> Result<Val, String> {
                Ok(Val::C(
                    group
                        .iter()
                        .map(|&o| self.get(o, w[k]))
                        .collect::<Result<Vec<_>, _>>()?,
                ))
            };
            let lanes: Vec<u32> = group.iter().map(|&o| lane_of(o)).collect();
            let vals = |k: usize| -> Result<Vec<Val>, String> {
                let Val::C(v) = value_at(k)? else {
                    unreachable!()
                };
                Ok(v)
            };
            let from_lane = |k: usize, src: u64| -> Result<Val, String> {
                let v = vals(k)?;
                Ok(lanes
                    .iter()
                    .position(|&x| x as u64 == src)
                    .map_or(Val::Undef, |p| v[p].clone()))
            };
            let r = match inst.op {
                op::GROUP_ELECT => Val::S((lanes.iter().min() == Some(&lane_of(l))) as u64),
                op::GROUP_ALL | op::GROUP_ANY => {
                    let v = vals(3)?;
                    let t = v.iter().map(|x| *x == Val::S(1));
                    Val::S(if inst.op == op::GROUP_ALL {
                        t.clone().all(|b| b)
                    } else {
                        t.clone().any(|b| b)
                    } as u64)
                }
                op::GROUP_BALLOT => {
                    let v = vals(3)?;
                    let mut bits = 0u128;
                    for (k, x) in v.iter().enumerate() {
                        if *x == Val::S(1) {
                            bits |= 1 << lanes[k];
                        }
                    }
                    Val::C(
                        (0..4)
                            .map(|q| Val::S(((bits >> (32 * q)) as u64) & 0xffff_ffff))
                            .collect(),
                    )
                }
                op::GROUP_BROADCAST_FIRST => {
                    let v = vals(3)?;
                    let first = (0..lanes.len()).min_by_key(|&k| lanes[k]).unwrap();
                    v[first].clone()
                }
                op::GROUP_BROADCAST | op::GROUP_SHUFFLE | op::GROUP_QUAD_BROADCAST => {
                    let src = self.s(l, w[4])?;
                    let src = match inst.op {
                        op::GROUP_QUAD_BROADCAST => (lane_of(l) as u64 & !3) | (src & 3),
                        _ => src,
                    };
                    from_lane(3, src)?
                }
                op::GROUP_SHUFFLE_XOR => from_lane(3, lane_of(l) as u64 ^ self.s(l, w[4])?)?,
                op::GROUP_SHUFFLE_UP => {
                    from_lane(3, (lane_of(l) as u64).wrapping_sub(self.s(l, w[4])?))?
                }
                op::GROUP_SHUFFLE_DOWN => from_lane(3, lane_of(l) as u64 + self.s(l, w[4])?)?,
                op::GROUP_QUAD_SWAP => {
                    let dir = self.s(l, w[4])?;
                    let me = lane_of(l) as u64;
                    from_lane(3, me ^ [1, 2, 3][dir as usize % 3])?
                }
                op::GROUP_BALLOT_BIT_EXTRACT => {
                    let b = ballot_bits(&self.get(l, w[3])?)?;
                    let i = self.s(l, w[4])?;
                    Val::S(((b >> i) & 1) as u64)
                }
                op::GROUP_BALLOT_BIT_COUNT
                | op::GROUP_BALLOT_FIND_LSB
                | op::GROUP_BALLOT_FIND_MSB => {
                    let k = if inst.op == op::GROUP_BALLOT_BIT_COUNT {
                        4
                    } else {
                        3
                    };
                    let b = ballot_bits(&self.get(l, w[k])?)?;
                    match inst.op {
                        op::GROUP_BALLOT_BIT_COUNT => {
                            let mine = lane_of(l);
                            let b = match w[3] {
                                0 => b,
                                1 => b & ((2u128 << mine) - 1),
                                _ => b & ((1u128 << mine) - 1),
                            };
                            Val::S(b.count_ones() as u64)
                        }
                        op::GROUP_BALLOT_FIND_LSB if b != 0 => Val::S(b.trailing_zeros() as u64),
                        op::GROUP_BALLOT_FIND_MSB if b != 0 => {
                            Val::S(127 - b.leading_zeros() as u64)
                        }
                        _ => Val::Undef,
                    }
                }
                op::GROUP_I_ADD..=op::GROUP_BITWISE_XOR => {
                    let kind = w[3];
                    let v = vals(4)?;
                    let mine = lane_of(l);
                    // ClusteredReduce: the lanes of this lane's aligned cluster
                    let cluster = if kind == 3 { self.s(l, w[5])?.max(1) as u32 } else { 0 };
                    let (bits, signed, float) = m.scalar(ty);
                    let _ = signed;
                    let mut order: Vec<usize> = (0..lanes.len()).collect();
                    order.sort_by_key(|&k| lanes[k]);
                    let pick: Vec<&Val> = order
                        .iter()
                        .filter(|&&k| match kind {
                            0 => true,
                            1 => lanes[k] <= mine,
                            2 => lanes[k] < mine,
                            3 => lanes[k] / cluster == mine / cluster,
                            _ => true,
                        })
                        .map(|&k| &v[k])
                        .collect();
                    let id_val = identity(inst.op, bits, float);
                    let mut acc = id_val;
                    for x in pick {
                        let Val::S(x) = x else {
                            return Err("a reduction over an undefined value".into());
                        };
                        acc = reduce(inst.op, acc, *x, bits);
                    }
                    Val::S(acc)
                }
                // OpGroupNonUniformInverseBallot: this lane's bit of the (uniform) mask
                340 => {
                    let mask = match self.get(l, w[3])? {
                        Val::C(p) => p,
                        _ => return Err("an inverse ballot of a non-vector".into()),
                    };
                    let lane = lane_of(l) as usize;
                    match mask.get(lane / 32) {
                        Some(Val::S(x)) => Val::S((x >> (lane % 32)) & 1),
                        _ => return Err("an inverse ballot of an undefined mask".into()),
                    }
                }
                o => return Err(format!("subgroup opcode {o}")),
            };
            results.push(r);
        }
        for (k, &l) in at.iter().enumerate() {
            self.set(l, id, results[k].clone());
            self.advance(l);
        }
        let _ = ty;
        Ok(())
    }
}

fn has_undef(v: &Val) -> bool {
    match v {
        Val::Undef => true,
        Val::C(p) => p.iter().any(has_undef),
        _ => false,
    }
}

fn has_result_type(o: u16) -> bool {
    match o {
        // OpExtInst (12): a GLSL.std.450 result's type, or a compare reading it falls back to the bool result's width
        op::CONSTANT_TRUE..=op::CONSTANT_NULL
        | op::UNDEF
        | op::FUNCTION_PARAMETER
        | op::VARIABLE
        | op::EXT_INST => true,
        op::STORE
        | op::BRANCH
        | op::BRANCH_CONDITIONAL
        | op::SWITCH
        | op::RETURN
        | op::RETURN_VALUE
        | op::UNREACHABLE
        | op::SELECTION_MERGE
        | op::LOOP_MERGE
        | op::CONTROL_BARRIER
        | op::MEMORY_BARRIER
        | op::ATOMIC_STORE
        | op::LABEL
        | op::FUNCTION
        | op::FUNCTION_END
        | OP_KILL
        | OP_TERMINATE_INVOCATION
        | OP_DEMOTE
        | OP_SET_MESH_OUTPUTS => false,
        o => o >= op::LOAD,
    }
}

fn is_sync(o: u16) -> bool {
    o == op::CONTROL_BARRIER
        || (op::GROUP_ELECT..=op::GROUP_QUAD_SWAP).contains(&o)
        || (207..=215).contains(&o)
        || o == 87
}

fn ballot_bits(v: &Val) -> Result<u128, String> {
    let Val::C(p) = v else {
        return Err("a ballot that is not a uvec4".into());
    };
    let mut b = 0u128;
    for (q, x) in p.iter().enumerate() {
        if let Val::S(x) = x {
            b |= (*x as u128 & 0xffff_ffff) << (32 * q);
        }
    }
    Ok(b)
}

fn identity(o: u16, bits: u32, float: bool) -> u64 {
    match o {
        op::GROUP_I_ADD | op::GROUP_BITWISE_OR | op::GROUP_BITWISE_XOR | op::GROUP_U_MAX => 0,
        op::GROUP_F_ADD => 0,
        op::GROUP_I_MUL => 1,
        op::GROUP_U_MIN | op::GROUP_BITWISE_AND => mask(bits),
        op::GROUP_S_MIN => mask(bits) >> 1,
        op::GROUP_S_MAX => 1 << (bits - 1),
        op::GROUP_F_MIN if float => f32::INFINITY.to_bits() as u64,
        op::GROUP_F_MAX if float => f32::NEG_INFINITY.to_bits() as u64,
        _ => 0,
    }
}

fn reduce(o: u16, a: u64, b: u64, bits: u32) -> u64 {
    let mk = mask(bits);
    let f = |x: u64| f32::from_bits(x as u32);
    match o {
        op::GROUP_I_ADD => a.wrapping_add(b) & mk,
        op::GROUP_I_MUL => a.wrapping_mul(b) & mk,
        op::GROUP_F_ADD => (f(a) + f(b)).to_bits() as u64,
        op::GROUP_F_MIN => {
            if f(b).is_nan() {
                a
            } else if f(a).is_nan() {
                b
            } else {
                f(a).min(f(b)).to_bits() as u64
            }
        }
        op::GROUP_F_MAX => {
            if f(b).is_nan() {
                a
            } else if f(a).is_nan() {
                b
            } else {
                f(a).max(f(b)).to_bits() as u64
            }
        }
        op::GROUP_U_MIN => a.min(b & mk),
        op::GROUP_U_MAX => a.max(b & mk),
        op::GROUP_S_MIN => {
            if sext(b, bits) < sext(a, bits) {
                b & mk
            } else {
                a
            }
        }
        op::GROUP_S_MAX => {
            if sext(b, bits) > sext(a, bits) {
                b & mk
            } else {
                a
            }
        }
        op::GROUP_BITWISE_AND => a & b,
        op::GROUP_BITWISE_OR => a | b,
        _ => a ^ b,
    }
}

fn set_path(root: &mut Val, path: &[u32], v: Val) -> Result<(), String> {
    let Some((&i, rest)) = path.split_first() else {
        *root = v;
        return Ok(());
    };
    match root {
        Val::C(parts) => {
            if parts.len() <= i as usize {
                parts.resize(i as usize + 1, Val::Undef);
            }
            set_path(&mut parts[i as usize], rest, v)
        }
        Val::Undef => {
            // an undefined aggregate takes shape as it is written
            let mut parts = vec![Val::Undef; i as usize + 1];
            set_path(&mut parts[i as usize], rest, v)?;
            *root = Val::C(parts);
            Ok(())
        }
        Val::S(_) | Val::P(_) | Val::H(_) => Err("store into a scalar".into()),
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

fn sext(x: u64, bits: u32) -> i64 {
    if bits >= 64 {
        x as i64
    } else {
        ((x << (64 - bits)) as i64) >> (64 - bits)
    }
}

// a scalar function applied to each lane of vector operands (scalars broadcast)
fn lanewise_n(
    args: &[Val],
    f: &mut dyn FnMut(&[u64]) -> Result<Val, String>,
) -> Result<Val, String> {
    let n = args.iter().find_map(|a| match a {
        Val::C(p) => Some(p.len()),
        _ => None,
    });
    match n {
        None => {
            let mut xs = Vec::new();
            for a in args {
                match a {
                    Val::S(x) => xs.push(*x),
                    _ => return Ok(Val::Undef),
                }
            }
            f(&xs)
        }
        Some(n) => {
            let mut out = Vec::new();
            for k in 0..n {
                let lane: Vec<Val> = args
                    .iter()
                    .map(|a| match a {
                        Val::C(p) => p[k].clone(),
                        s => s.clone(),
                    })
                    .collect();
                out.push(lanewise_n(&lane, f)?);
            }
            Ok(Val::C(out))
        }
    }
}

fn f32v(x: u64) -> f32 {
    f32::from_bits(x as u32)
}

fn fb(x: f32) -> Val {
    Val::S(x.to_bits() as u64)
}

pub fn f16_to_f32(h: u32) -> f32 {
    let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 0x1f, h & 0x3ff);
    let mag = if e == 0 {
        m as f32 * (2f32).powi(-24)
    } else if e == 31 {
        if m == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0 + m as f32 / 1024.0) * (2f32).powi(e as i32 - 15)
    };
    if s == 1 { -mag } else { mag }
}

fn glsl(code: u32, x: &[u64], bits: u32) -> Result<Val, String> {
    if bits == 64 {
        let d = |i: usize| f64::from_bits(x[i]);
        let r = match code {
            4 => d(0).abs(),
            8 => d(0).floor(),
            9 => d(0).ceil(),
            3 => d(0).trunc(),
            31 => d(0).sqrt(),
            32 => 1.0 / d(0).sqrt(),
            43 => d(0).max(d(1)).min(d(2)),
            50 => d(0).mul_add(d(1), d(2)),
            k => return Err(format!("GLSL.std.450 {k} on doubles")),
        };
        return Ok(Val::S(r.to_bits()));
    }
    let a = || f32v(x[0]);
    let b = || f32v(x[1]);
    let c = || f32v(x[2]);
    Ok(match code {
        1 => fb(a().round()),
        2 => fb(a().round_ties_even()),
        3 => fb(a().trunc()),
        4 => fb(a().abs()),
        5 => Val::S((sext(x[0], bits).unsigned_abs()) & mask(bits)),
        6 => fb(if a().is_nan() {
            a()
        } else if a() > 0.0 {
            1.0
        } else if a() < 0.0 {
            -1.0
        } else {
            a()
        }),
        8 => fb(a().floor()),
        9 => fb(a().ceil()),
        10 => fb(a() - a().floor()),
        13 => fb(a().sin()),
        14 => fb(a().cos()),
        15 => fb(a().tan()),
        26 => fb(a().powf(b())),
        27 => fb(a().exp()),
        28 => fb(a().ln()),
        29 => fb(a().exp2()),
        30 => fb(a().log2()),
        31 => fb(a().sqrt()),
        32 => fb(1.0 / a().sqrt()),
        37 => fb(if b() < a() { b() } else { a() }),
        38 => Val::S(x[0].min(x[1]) & mask(bits)),
        39 => Val::S(
            if sext(x[0], bits) < sext(x[1], bits) {
                x[0]
            } else {
                x[1]
            } & mask(bits),
        ),
        40 => fb(if a() < b() { b() } else { a() }),
        41 => Val::S(x[0].max(x[1]) & mask(bits)),
        42 => Val::S(
            if sext(x[0], bits) > sext(x[1], bits) {
                x[0]
            } else {
                x[1]
            } & mask(bits),
        ),
        43 => fb(a().max(b()).min(c())),
        44 => Val::S(x[0].max(x[1]).min(x[2])),
        45 => Val::S(
            (sext(x[0], bits).max(sext(x[1], bits)).min(sext(x[2], bits)) as u64) & mask(bits),
        ),
        46 => fb(a() * (1.0 - c()) + b() * c()),
        50 => fb(a().mul_add(b(), c())),
        53 => fb(a() * (2f32).powi(sext(x[1], 32) as i32)),
        58 => {
            let lo = f32_to_f16(a()) as u64;
            let hi = f32_to_f16(b()) as u64;
            Val::S(lo | hi << 16)
        }
        62 => {
            let w = x[0] as u32;
            return Ok(Val::C(vec![
                fb(f16_to_f32(w & 0xffff)),
                fb(f16_to_f32(w >> 16)),
            ]));
        }
        73 => Val::S(if x[0] & mask(bits) == 0 {
            mask(bits)
        } else {
            x[0].trailing_zeros() as u64
        }),
        74 => {
            let v = sext(x[0], bits);
            let v = if v < 0 { !v } else { v };
            Val::S(if v == 0 {
                mask(bits)
            } else {
                63 - v.leading_zeros() as u64
            })
        }
        75 => Val::S(if x[0] & mask(bits) == 0 {
            mask(bits)
        } else {
            63 - x[0].leading_zeros() as u64
        }),
        79 => fb(if b() < a() || a().is_nan() { b() } else { a() }),
        80 => fb(if b() > a() || a().is_nan() { b() } else { a() }),
        81 => {
            let lo = if a().is_nan() { b() } else { a().max(b()) };
            fb(if lo.is_nan() { c() } else { lo.min(c()) })
        }
        k => return Err(format!("GLSL.std.450 {k}")),
    })
}

pub fn f32_to_f16(f: f32) -> u32 {
    let x = f.to_bits();
    let s = (x >> 16) & 0x8000;
    let e = ((x >> 23) & 0xff) as i32;
    let m = x & 0x7f_ffff;
    if e == 255 {
        return s | 0x7c00 | if m != 0 { 0x200 } else { 0 };
    }
    let e2 = e - 127 + 15;
    if e2 >= 31 {
        return s | 0x7c00;
    }
    if e2 <= 0 {
        if e2 < -10 {
            return s;
        }
        let m = m | 0x80_0000;
        let shift = (14 - e2) as u32;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let r = if rem > mid || (rem == mid && half & 1 == 1) {
            half + 1
        } else {
            half
        };
        return s | r;
    }
    let half = ((e2 as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    let r = if rem > 0x1000 || (rem == 0x1000 && half & 1 == 1) {
        half + 1
    } else {
        half
    };
    s | r
}

// the arithmetic, logical, compare and conversion ops, lanewise
// The GLSL.std.450 float ops an f32 denormal mode applies to: arithmetic, not abs/sign, the integer min/max/clamp
// (38, 39, 41, 42, 44, 45) or the packing ops
const GLSL_FLUSHED: &[u32] = &[
    1, 2, 3, 8, 9, 10, 13, 14, 26, 27, 28, 29, 30, 31, 32, 37, 40, 43, 46, 50, 79, 80, 81,
];

// An f32 denormal flushed to a zero of its sign
fn ftz(x: u64) -> u64 {
    if x & 0x7f80_0000 == 0 && x & 0x007f_ffff != 0 {
        x & 0x8000_0000
    } else {
        x
    }
}

fn arith(m: &Module, o: u16, ty: u32, opnd_ty: u32, args: &[Val]) -> Result<Val, String> {
    let (rbits, rsigned, rfloat) = m.scalar(ty);
    let (obits, _, ofloat) = if opnd_ty != 0 {
        m.scalar(opnd_ty)
    } else {
        (rbits, rsigned, rfloat)
    };
    // 16-bit floats are kept as their bits: computed in f32, the float result rounded back to f16
    if o != op::BITCAST && ((ofloat && obits == 16) || (rfloat && rbits == 16)) {
        let wide: Vec<Val> = if ofloat && obits == 16 {
            args.iter().map(|a| map_scalars(a, h2f)).collect()
        } else {
            args.to_vec()
        };
        let r = arith_exact(m, o, ty, opnd_ty, &wide)?;
        return Ok(if rfloat && rbits == 16 {
            map_scalars(&r, f2h)
        } else {
            r
        });
    }
    let flushed = m.ftz32
        && obits == 32
        && ofloat
        && matches!(
            o,
            op::F_ADD | op::F_SUB | op::F_MUL | op::F_DIV | op::F_REM | op::F_MOD
        ) | (op::F_ORD_EQUAL..=op::F_UNORD_GREATER_THAN_EQUAL).contains(&o);
    if flushed {
        let args: Vec<Val> = args.iter().map(|a| map_scalars(a, ftz)).collect();
        let r = arith_exact(m, o, ty, opnd_ty, &args)?;
        return Ok(if rfloat && rbits == 32 {
            map_scalars(&r, ftz)
        } else {
            r
        });
    }
    arith_exact(m, o, ty, opnd_ty, args)
}

// f16 bits to f32 bits and back (round to nearest even)
fn h2f(x: u64) -> u64 {
    f16_to_f32(x as u32 & 0xffff).to_bits() as u64
}

fn f2h(x: u64) -> u64 {
    f32_to_f16(f32::from_bits(x as u32)) as u64 & 0xffff
}

fn map_scalars(v: &Val, f: fn(u64) -> u64) -> Val {
    match v {
        Val::S(x) => Val::S(f(*x)),
        Val::C(xs) => Val::C(xs.iter().map(|x| map_scalars(x, f)).collect()),
        other => other.clone(),
    }
}

fn arith_exact(m: &Module, o: u16, ty: u32, opnd_ty: u32, args: &[Val]) -> Result<Val, String> {
    let (rbits, rsigned, rfloat) = m.scalar(ty);
    let (obits, _, ofloat) = if opnd_ty != 0 {
        m.scalar(opnd_ty)
    } else {
        (rbits, rsigned, rfloat)
    };
    let rm = mask(rbits);
    let om = mask(obits);
    let b = |x: bool| Val::S(x as u64);
    if o == op::BITCAST {
        // between equal-width scalars and vectors of 32-bit words
        return Ok(bitcast(m, ty, &args[0]));
    }
    lanewise_n(args, &mut |x: &[u64]| {
        let fa = || f32v(x[0]);
        let fbb = || f32v(x[1]);
        let fa64 = || f64::from_bits(x[0]);
        let fl = |v: f64| {
            if rbits == 64 {
                Val::S(v.to_bits())
            } else {
                fb(v as f32)
            }
        };
        let ff = |i: usize| {
            if obits == 64 {
                f64::from_bits(x[i])
            } else {
                f32v(x[i]) as f64
            }
        };
        let _ = (fa, fbb, fa64);
        Ok(match o {
            op::S_NEGATE => Val::S(x[0].wrapping_neg() & rm),
            op::F_NEGATE => {
                if rbits == 64 {
                    Val::S(x[0] ^ (1 << 63))
                } else {
                    Val::S((x[0] ^ 0x8000_0000) & 0xffff_ffff)
                }
            }
            op::I_ADD => Val::S(x[0].wrapping_add(x[1]) & rm),
            op::I_SUB => Val::S(x[0].wrapping_sub(x[1]) & rm),
            op::I_MUL => Val::S(x[0].wrapping_mul(x[1]) & rm),
            op::U_DIV => Val::S(if x[1] & rm == 0 {
                rm
            } else {
                (x[0] & rm) / (x[1] & rm)
            }),
            op::U_MOD => Val::S(if x[1] & rm == 0 {
                0
            } else {
                (x[0] & rm) % (x[1] & rm)
            }),
            op::S_DIV => {
                let (a, d) = (sext(x[0], rbits), sext(x[1], rbits));
                Val::S(if d == 0 {
                    rm
                } else {
                    a.wrapping_div(d) as u64 & rm
                })
            }
            op::S_REM | op::S_MOD => {
                let (a, d) = (sext(x[0], rbits), sext(x[1], rbits));
                Val::S(if d == 0 {
                    0
                } else if o == op::S_REM {
                    a.wrapping_rem(d) as u64 & rm
                } else {
                    a.rem_euclid(d.abs()) as u64 & rm
                })
            }
            op::F_ADD => fl(ff(0) + ff(1)),
            op::F_SUB => fl(ff(0) - ff(1)),
            op::F_MUL => {
                if rbits == 64 {
                    fl(ff(0) * ff(1))
                } else {
                    fb(f32v(x[0]) * f32v(x[1]))
                }
            }
            op::F_DIV => {
                if rbits == 64 {
                    fl(ff(0) / ff(1))
                } else {
                    fb(f32v(x[0]) / f32v(x[1]))
                }
            }
            op::F_REM | op::F_MOD => fb(f32v(x[0]) % f32v(x[1])),
            op::IS_NAN => b(ff(0).is_nan()),
            op::IS_INF => b(ff(0).is_infinite()),
            op::LOGICAL_EQUAL => b(x[0] == x[1]),
            op::LOGICAL_NOT_EQUAL => b(x[0] != x[1]),
            op::LOGICAL_OR => b(x[0] != 0 || x[1] != 0),
            op::LOGICAL_AND => b(x[0] != 0 && x[1] != 0),
            op::LOGICAL_NOT => b(x[0] == 0),
            op::I_EQUAL => b(x[0] & om == x[1] & om),
            op::I_NOT_EQUAL => b(x[0] & om != x[1] & om),
            op::U_GREATER_THAN => b(x[0] & om > x[1] & om),
            op::U_GREATER_THAN_EQUAL => b(x[0] & om >= x[1] & om),
            op::U_LESS_THAN => b(x[0] & om < x[1] & om),
            op::U_LESS_THAN_EQUAL => b(x[0] & om <= x[1] & om),
            op::S_GREATER_THAN => b(sext(x[0], obits) > sext(x[1], obits)),
            op::S_GREATER_THAN_EQUAL => b(sext(x[0], obits) >= sext(x[1], obits)),
            op::S_LESS_THAN => b(sext(x[0], obits) < sext(x[1], obits)),
            op::S_LESS_THAN_EQUAL => b(sext(x[0], obits) <= sext(x[1], obits)),
            op::F_ORD_EQUAL..=op::F_UNORD_GREATER_THAN_EQUAL => {
                let (p, q) = (ff(0), ff(1));
                let unord = p.is_nan() || q.is_nan();
                let r = match (o - op::F_ORD_EQUAL) / 2 {
                    0 => p == q,
                    1 => p != q,
                    2 => p < q,
                    3 => p > q,
                    4 => p <= q,
                    _ => p >= q,
                };
                let ordered = (o - op::F_ORD_EQUAL) % 2 == 0;
                b(if unord { !ordered } else { r })
            }
            op::SHIFT_RIGHT_LOGICAL => Val::S(((x[0] & rm) >> (x[1] % rbits as u64)) & rm),
            op::SHIFT_RIGHT_ARITHMETIC => {
                Val::S((sext(x[0], rbits) >> (x[1] % rbits as u64)) as u64 & rm)
            }
            op::SHIFT_LEFT_LOGICAL => Val::S((x[0] << (x[1] % rbits as u64)) & rm),
            op::BITWISE_OR => Val::S((x[0] | x[1]) & rm),
            op::BITWISE_XOR => Val::S((x[0] ^ x[1]) & rm),
            op::BITWISE_AND => Val::S(x[0] & x[1] & rm),
            op::NOT => Val::S(!x[0] & rm),
            op::BIT_FIELD_INSERT => {
                let (off, cnt) = (x[2] as u32, x[3] as u32);
                if cnt == 0 {
                    Val::S(x[0] & rm)
                } else {
                    let fm = mask(cnt) << off;
                    Val::S(((x[0] & !fm) | ((x[1] << off) & fm)) & rm)
                }
            }
            op::BIT_FIELD_S_EXTRACT | op::BIT_FIELD_U_EXTRACT => {
                let (off, cnt) = (x[1] as u32, x[2] as u32);
                if cnt == 0 {
                    Val::S(0)
                } else {
                    let f = (x[0] >> off) & mask(cnt);
                    Val::S(if o == op::BIT_FIELD_S_EXTRACT {
                        sext(f, cnt) as u64 & rm
                    } else {
                        f
                    })
                }
            }
            op::BIT_REVERSE => Val::S((x[0].reverse_bits() >> (64 - rbits)) & rm),
            op::BIT_COUNT => Val::S((x[0] & om).count_ones() as u64),
            op::CONVERT_F_TO_U => {
                let v = ff(0);
                Val::S(if v.is_nan() { 0 } else { (v as u64).min(rm) })
            }
            op::CONVERT_F_TO_S => {
                let v = ff(0);
                Val::S(if v.is_nan() {
                    0
                } else {
                    (v as i64).clamp(sext(rm >> 1, 64).wrapping_neg() - 1, (rm >> 1) as i64) as u64
                        & rm
                })
            }
            op::CONVERT_U_TO_F => fl((x[0] & om) as f64),
            op::CONVERT_S_TO_F => {
                if rbits == 64 {
                    fl(sext(x[0], obits) as f64)
                } else {
                    fb(sext(x[0], obits) as f32)
                }
            }
            op::U_CONVERT => Val::S(x[0] & om & rm),
            op::S_CONVERT => Val::S(sext(x[0], obits) as u64 & rm),
            op::F_CONVERT => {
                if rbits == 64 {
                    Val::S((f32v(x[0]) as f64).to_bits())
                } else if ofloat && obits == 64 {
                    fb(f64::from_bits(x[0]) as f32)
                } else {
                    Val::S(x[0])
                }
            }
            k => return Err(format!("opcode {k}")),
        })
    })
}

fn bitcast(m: &Module, ty: u32, v: &Val) -> Val {
    // Equal total widths: the source's components packed low first, split into the result's (16-bit halves of a
    // word, words of a 64-bit value, or one for one)
    let src: Vec<u64> = match v {
        Val::S(x) => vec![*x],
        Val::C(p) => match p.iter().map(|x| if let Val::S(y) = x { Some(*y) } else { None }).collect() {
            Some(s) => s,
            None => return Val::Undef,
        },
        _ => return Val::Undef,
    };
    let (rbits, _, _) = m.scalar(ty);
    let rn = match m.types.get(&ty) {
        Some(Ty::Vector(_, n)) => *n,
        _ => 1,
    };
    let total = rbits * rn;
    let sbits = total / src.len() as u32;
    let mut acc: u128 = 0;
    for (i, x) in src.iter().enumerate() {
        acc |= u128::from(x & mask(sbits)) << (i as u32 * sbits);
    }
    let part = |k: u32| Val::S((acc >> (k * rbits)) as u64 & mask(rbits));
    if rn > 1 { Val::C((0..rn).map(part).collect()) } else { part(0) }
}

// A scalar or vector value's components as raw bits (undefined parts as 0)
fn scalars_of(v: Val) -> Vec<u64> {
    match v {
        Val::S(x) => vec![x],
        Val::C(p) => p.into_iter().map(|x| if let Val::S(x) = x { x } else { 0 }).collect(),
        _ => vec![0],
    }
}

// The BVH node test's box entry distance, +inf on a miss (tools/xdxr_bvh.py _box_test)
fn bvh_box(extent: f32, org: [f32; 3], d: [f32; 3], inv: [f32; 3], lo: [f32; 3], hi: [f32; 3]) -> f32 {
    if (0..3).any(|c| lo[c] > hi[c]) {
        return f32::INFINITY;
    }
    let (mut tnear, mut tfar) = (0f32, extent);
    for c in 0..3 {
        if d[c] == 0.0 {
            if org[c] < lo[c] || org[c] > hi[c] {
                return f32::INFINITY;
            }
        } else {
            let t1 = (lo[c] - org[c]) * inv[c];
            let t2 = (hi[c] - org[c]) * inv[c];
            tnear = tnear.max(t1.min(t2));
            tfar = tfar.min(t1.max(t2));
            if tfar < tnear {
                return f32::INFINITY;
            }
        }
    }
    tnear
}

fn bvh_tie_miss(ay: f32, by: f32, cy: f32, winding: bool) -> bool {
    if by == 0.0 && cy == 0.0 {
        return ay > 0.0;
    }
    let below = by < 0.0 || (by == 0.0 && cy > 0.0);
    below != winding
}

// The BVH node test's triangle result: t numerator, denominator, I and J numerators, or (inf, 1, 0, 0) on a miss
// (tools/xdxr_bvh.py triangle_test, the watertight test)
fn bvh_triangle(v: &[[f32; 3]; 3], org: [f32; 3], dir: [f32; 3], remap: u32) -> [f32; 4] {
    let miss = [f32::INFINITY, 1.0, 0.0, 0.0];
    let mag = dir.map(f32::abs);
    let m = mag[0].max(mag[1]).max(mag[2]);
    let perm = if mag[0] == m { [1, 2, 0] } else if mag[1] == m { [2, 0, 1] } else { [0, 1, 2] };
    let sw = |p: [f32; 3]| [p[perm[0]], p[perm[1]], p[perm[2]]];
    let dd = sw(dir);
    let rel: Vec<[f32; 3]> = v.iter().map(|p| sw([p[0] - org[0], p[1] - org[1], p[2] - org[2]])).collect();
    let s = |p: [f32; 3]| [p[0] * dd[2] - dd[0] * p[2], p[1] * dd[2] - dd[1] * p[2], p[2]];
    let (a, b, c) = (s(rel[0]), s(rel[1]), s(rel[2]));
    let u = c[0] * b[1] - c[1] * b[0];
    let vv = a[0] * c[1] - a[1] * c[0];
    let w = b[0] * a[1] - b[1] * a[0];
    let t_num = u * a[2] + vv * b[2] + w * c[2];
    let t_den = (u + vv + w) * dd[2];
    let mut missed = (u < 0.0 || vv < 0.0 || w < 0.0) && (u > 0.0 || vv > 0.0 || w > 0.0);
    missed |= t_den == 0.0;
    missed |= t_num * 1f32.copysign(t_den) <= 0.0;
    missed |= t_num.is_nan();
    let winding = t_den > 0.0;
    if u == 0.0 {
        missed |= bvh_tie_miss(a[1], b[1], c[1], winding);
    }
    if vv == 0.0 {
        missed |= bvh_tie_miss(b[1], c[1], a[1], winding);
    }
    if w == 0.0 {
        missed |= bvh_tie_miss(c[1], a[1], b[1], winding);
    }
    if missed {
        return miss;
    }
    let e = [u, vv, w];
    let pick = |k: u32| if k < 3 { e[k as usize] } else { u };
    [t_num, t_den, pick(remap & 3) * dd[2], pick((remap >> 2) & 3) * dd[2]]
}
