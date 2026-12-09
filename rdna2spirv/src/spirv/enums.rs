// Each enum keeps its variants' names, so the test below checks every one against the grammar
macro_rules! spirv_enum {
    ($name:ident: $repr:ty, $kind:literal { $($v:ident = $n:expr,)* }) => {
        #[repr($repr)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum $name {
            $($v = $n,)*
        }

        impl $name {
            pub const KIND: &str = $kind;
            pub const ALL: &[(&str, u32)] = &[$((stringify!($v), $n),)*];

            pub fn word(self) -> u32 {
                self as u32
            }
        }
    };
}

spirv_enum! {
    Op: u16, "Op" {
        SDiv = 135,
        SetMeshOutputsEXT = 5295,
        ConstantNull = 46,
        CompositeInsert = 82,
        CopyObject = 83,
        EmitVertex = 218,
        EndPrimitive = 219,
        BeginInvocationInterlockEXT = 5364,
        EndInvocationInterlockEXT = 5365,
        ImageQueryLod = 105,
        ImageSampleImplicitLod = 87,
        ImageSampleDrefImplicitLod = 89,
        DPdx = 207,
        DPdy = 208,
        TerminateInvocation = 4416,
        FmaKHR = 4427,
        UMod = 137,
        ReadClockKHR = 5056,
        DemoteToHelperInvocation = 5380,
        VectorShuffle = 79,
        Undef = 1,
        Name = 5,
        Extension = 10,
        ExtInstImport = 11,
        ExtInst = 12,
        MemoryModel = 14,
        EntryPoint = 15,
        ExecutionMode = 16,
        Capability = 17,
        TypeVoid = 19,
        TypeBool = 20,
        TypeInt = 21,
        TypeFloat = 22,
        TypeVector = 23,
        TypeArray = 28,
        TypeRuntimeArray = 29,
        TypeStruct = 30,
        TypePointer = 32,
        TypeFunction = 33,
        ConstantTrue = 41,
        ConstantFalse = 42,
        SpecConstantFalse = 49,
        Constant = 43,
        Function = 54,
        FunctionEnd = 56,
        Variable = 59,
        Load = 61,
        Store = 62,
        AccessChain = 65,
        Decorate = 71,
        MemberDecorate = 72,
        CompositeExtract = 81,
        ConvertFToU = 109,
        ConvertFToS = 110,
        ConvertSToF = 111,
        ConvertUToF = 112,
        UConvert = 113,
        SConvert = 114,
        FConvert = 115,
        ConvertUToPtr = 120,
        Bitcast = 124,
        SNegate = 126,
        FNegate = 127,
        IAdd = 128,
        FAdd = 129,
        ISub = 130,
        FSub = 131,
        IMul = 132,
        FMul = 133,
        UDiv = 134,
        FDiv = 136,
        IAddCarry = 149,
        ISubBorrow = 150,
        UMulExtended = 151,
        SMulExtended = 152,
        IsNan = 156,
        IsInf = 157,
        LogicalEqual = 164,
        LogicalNotEqual = 165,
        LogicalOr = 166,
        LogicalAnd = 167,
        LogicalNot = 168,
        Select = 169,
        IEqual = 170,
        INotEqual = 171,
        UGreaterThan = 172,
        SGreaterThan = 173,
        UGreaterThanEqual = 174,
        SGreaterThanEqual = 175,
        ULessThan = 176,
        SLessThan = 177,
        ULessThanEqual = 178,
        SLessThanEqual = 179,
        FOrdEqual = 180,
        FUnordEqual = 181,
        FOrdNotEqual = 182,
        FUnordNotEqual = 183,
        FOrdLessThan = 184,
        FUnordLessThan = 185,
        FOrdGreaterThan = 186,
        FUnordGreaterThan = 187,
        FOrdLessThanEqual = 188,
        FUnordLessThanEqual = 189,
        FOrdGreaterThanEqual = 190,
        FUnordGreaterThanEqual = 191,
        ShiftRightLogical = 194,
        ShiftRightArithmetic = 195,
        ShiftLeftLogical = 196,
        BitwiseOr = 197,
        BitwiseXor = 198,
        BitwiseAnd = 199,
        Not = 200,
        BitFieldInsert = 201,
        BitFieldSExtract = 202,
        BitFieldUExtract = 203,
        BitReverse = 204,
        BitCount = 205,
        Phi = 245,
        LoopMerge = 246,
        SelectionMerge = 247,
        Label = 248,
        Branch = 249,
        BranchConditional = 250,
        Switch = 251,
        Return = 253,
        Unreachable = 255,
        GroupNonUniformBroadcast = 337,
        GroupNonUniformBroadcastFirst = 338,
        GroupNonUniformBallot = 339,
        GroupNonUniformInverseBallot = 340,
        GroupNonUniformBallotBitCount = 342,
        TypeImage = 25,
        TypeSampler = 26,
        TypeSampledImage = 27,
        FunctionParameter = 55,
        FunctionCall = 57,
        CompositeConstruct = 80,
        SampledImage = 86,
        ImageSampleExplicitLod = 88,
        ImageSampleDrefExplicitLod = 90,
        ImageFetch = 95,
        ImageGather = 96,
        ImageRead = 98,
        ImageWrite = 99,
        ImageQuerySizeLod = 103,
        ImageQueryLevels = 106,
        ReturnValue = 254,
        SMod = 139,
        SRem = 138,
        ConstantComposite = 44,
        AtomicAnd = 240,
        AtomicOr = 241,
        GroupNonUniformIAdd = 349,
        GroupNonUniformFAdd = 350,
        GroupNonUniformSMin = 353,
        GroupNonUniformUMin = 354,
        GroupNonUniformFMin = 355,
        GroupNonUniformSMax = 356,
        GroupNonUniformUMax = 357,
        GroupNonUniformFMax = 358,
        GroupNonUniformBitwiseAnd = 359,
        GroupNonUniformBitwiseOr = 360,
        GroupNonUniformBitwiseXor = 361,
        GroupNonUniformShuffle = 345,
        GroupNonUniformShuffleXor = 346,
        GroupNonUniformQuadBroadcast = 365,
        GroupNonUniformQuadSwap = 366,
        AtomicLoad = 227,
        AtomicExchange = 229,
        AtomicCompareExchange = 230,
        AtomicIAdd = 234,
        AtomicISub = 235,
        AtomicSMin = 236,
        AtomicUMin = 237,
        AtomicSMax = 238,
        AtomicUMax = 239,
        AtomicXor = 242,
        ControlBarrier = 224,
        FRem = 140,
        FMod = 141,
        GroupNonUniformElect = 333,
        ImageTexelPointer = 60,
    }
}

spirv_enum! {
    Glsl: u32, "GLSL.std.450" {
        Pow = 26,
        UClamp = 44,
        PackHalf2x16 = 58,
        RoundEven = 2,
        Trunc = 3,
        FAbs = 4,
        SAbs = 5,
        Floor = 8,
        Ceil = 9,
        Fract = 10,
        Sin = 13,
        Cos = 14,
        Exp2 = 29,
        Log2 = 30,
        Sqrt = 31,
        InverseSqrt = 32,
        FMin = 37,
        UMin = 38,
        SMin = 39,
        FMax = 40,
        UMax = 41,
        SMax = 42,
        FClamp = 43,
        Fma = 50,
        FindILsb = 73,
        FindSMsb = 74,
        FindUMsb = 75,
        NMin = 79,
        NMax = 80,
        NClamp = 81,
        UnpackHalf2x16 = 62,
        SClamp = 45,
    }
}

spirv_enum! {
    Capability: u32, "Capability" {
        MeshShadingEXT = 5283,
        Geometry = 2,
        ClipDistance = 32,
        CullDistance = 33,
        ShaderLayer = 69,
        ShaderViewportIndex = 70,
        DrawParameters = 4427,
        FragmentShaderPixelInterlockEXT = 5378,
        MinLod = 42,
        GroupNonUniformClustered = 67,
        DemoteToHelperInvocation = 5379,
        FragmentBarycentricKHR = 5284,
        Shader = 1,
        Float16 = 9,
        Float64 = 10,
        Int64 = 11,
        Int64Atomics = 12,
        Int64ImageEXT = 5016,
        FMAKHR = 6030,
        ShaderClockKHR = 5055,
        Int16 = 22,
        GroupNonUniform = 61,
        GroupNonUniformBallot = 64,
        DenormPreserve = 4464,
        DenormFlushToZero = 4465,
        SignedZeroInfNanPreserve = 4466,
        PhysicalStorageBufferAddresses = 5347,
        Sampled1D = 43,
        Image1D = 44,
        ImageQuery = 50,
        StorageImageReadWithoutFormat = 55,
        StorageImageWriteWithoutFormat = 56,
        SampledImageArrayDynamicIndexing = 29,
        StorageImageArrayDynamicIndexing = 31,
        RuntimeDescriptorArray = 5302,
        GroupNonUniformArithmetic = 63,
        GroupNonUniformShuffle = 65,
        GroupNonUniformQuad = 68,
        ImageGatherExtended = 25,
    }
}

spirv_enum! {
    AddressingModel: u32, "AddressingModel" {
        Logical = 0,
        PhysicalStorageBuffer64 = 5348,
    }
}

spirv_enum! {
    MemoryModel: u32, "MemoryModel" {
        GLSL450 = 1,
    }
}

spirv_enum! {
    ExecutionModel: u32, "ExecutionModel" {
        MeshEXT = 5365,
        Geometry = 3,
        Vertex = 0,
        Fragment = 4,
        GLCompute = 5,
    }
}

spirv_enum! {
    ExecutionMode: u32, "ExecutionMode" {
        OutputPrimitivesEXT = 5270,
        OutputTrianglesEXT = 5298,
        Invocations = 0,
        Triangles = 22,
        OutputVertices = 26,
        OutputTriangleStrip = 29,
        PixelInterlockOrderedEXT = 5366,
        OriginUpperLeft = 7,
        DepthReplacing = 12,
        LocalSize = 17,
        DenormPreserve = 4459,
        DenormFlushToZero = 4460,
        SignedZeroInfNanPreserve = 4461,
        MaximallyReconvergesKHR = 6023,
    }
}

spirv_enum! {
    StorageClass: u32, "StorageClass" {
        Output = 3,
        Input = 1,
        Function = 7,
        PushConstant = 9,
        PhysicalStorageBuffer = 5349,
        UniformConstant = 0,
        Private = 6,
        StorageBuffer = 12,
        Workgroup = 4,
        Image = 11,
    }
}

spirv_enum! {
    Decoration: u32, "Decoration" {
        PerPrimitiveEXT = 5271,
        Location = 30,
        Flat = 14,
        PerVertexKHR = 5285,
        Block = 2,
        ArrayStride = 6,
        BuiltIn = 11,
        SpecId = 1,
        Offset = 35,
        Coherent = 23,
        NonWritable = 24,
        Binding = 33,
        DescriptorSet = 34,
        NoContraction = 42,
    }
}

spirv_enum! {
    BuiltIn: u32, "BuiltIn" {
        NumWorkgroups = 24,
        LocalInvocationIndex = 29,
        PrimitiveTriangleIndicesEXT = 5296,
        CullPrimitiveEXT = 5299,
        Position = 0,
        ClipDistance = 3,
        CullDistance = 4,
        Layer = 9,
        ViewportIndex = 10,
        VertexIndex = 42,
        InstanceIndex = 43,
        BaseVertex = 4424,
        BaseInstance = 4425,
        FragCoord = 15,
        FrontFacing = 17,
        FragDepth = 22,
        SampleMask = 20,
        BaryCoordKHR = 5286,
        WorkgroupId = 26,
        LocalInvocationId = 27,
        SubgroupLocalInvocationId = 41,
    }
}

spirv_enum! {
    Scope: u32, "Scope" {
        Subgroup = 3,
        Workgroup = 2,
        Device = 1,
    }
}

spirv_enum! {
    MemoryAccess: u32, "MemoryAccess" {
        Volatile = 1,
        Aligned = 2,
    }
}

spirv_enum! {
    SelectionControl: u32, "SelectionControl" {
        None = 0,
        DontFlatten = 2,
    }
}

spirv_enum! {
    LoopControl: u32, "LoopControl" {
        None = 0,
        DontUnroll = 2,
    }
}

spirv_enum! {
    FunctionControl: u32, "FunctionControl" {
        None = 0,
    }
}

#[cfg(test)]
mod tests {
    use super::super::tables::{BIT_ENUMS, GLSL_STD_450, INSTRUCTIONS, VALUE_ENUMS};
    use super::*;

    type Table = [(
        &'static str,
        &'static [(&'static str, u32, &'static [&'static str])],
    )];

    fn check(kind: &str, ours: &[(&str, u32)], grammar: impl Fn(&str) -> Option<u32>) {
        for &(name, value) in ours {
            assert_eq!(grammar(name), Some(value), "{kind} {name}");
        }
    }

    fn in_table(tables: &'static Table, kind: &str) -> impl Fn(&str) -> Option<u32> {
        let (_, entries) = tables
            .iter()
            .find(|t| t.0 == kind)
            .unwrap_or_else(|| panic!("no {kind} in the grammar"));
        move |name| entries.iter().find(|e| e.0 == name).map(|e| e.1)
    }

    #[test]
    fn enums_match_the_grammar() {
        check(Op::KIND, Op::ALL, |name| {
            INSTRUCTIONS
                .iter()
                .find(|i| i.name.strip_prefix("Op") == Some(name))
                .map(|i| i.opcode as u32)
        });
        let dims: Vec<(&str, u32)> = Dim::ALL
            .iter()
            .map(|&(n, v)| (n.trim_start_matches("Dim"), v))
            .collect();
        check(Dim::KIND, &dims, in_table(&VALUE_ENUMS, Dim::KIND));
        check(Glsl::KIND, Glsl::ALL, |name| {
            GLSL_STD_450.iter().find(|g| g.0 == name).map(|g| g.1)
        });
        for (kind, all) in [
            (Capability::KIND, Capability::ALL),
            (AddressingModel::KIND, AddressingModel::ALL),
            (MemoryModel::KIND, MemoryModel::ALL),
            (ExecutionModel::KIND, ExecutionModel::ALL),
            (ExecutionMode::KIND, ExecutionMode::ALL),
            (StorageClass::KIND, StorageClass::ALL),
            (Decoration::KIND, Decoration::ALL),
            (BuiltIn::KIND, BuiltIn::ALL),
            (Scope::KIND, Scope::ALL),
            (ImageFormat::KIND, ImageFormat::ALL),
        ] {
            check(kind, all, in_table(&VALUE_ENUMS, kind));
        }
        for (kind, all) in [
            (MemoryAccess::KIND, MemoryAccess::ALL),
            (SelectionControl::KIND, SelectionControl::ALL),
            (LoopControl::KIND, LoopControl::ALL),
            (FunctionControl::KIND, FunctionControl::ALL),
            (ImageOperands::KIND, ImageOperands::ALL),
        ] {
            check(kind, all, in_table(&BIT_ENUMS, kind));
        }
    }
}

spirv_enum! {
    Dim: u32, "Dim" {
        Dim1D = 0,
        Dim2D = 1,
        Dim3D = 2,
    }
}

spirv_enum! {
    ImageFormat: u32, "ImageFormat" {
        Unknown = 0,
        R32ui = 33,
        R64ui = 40,
    }
}

spirv_enum! {
    ImageOperands: u32, "ImageOperands" {
        Bias = 1,
        Lod = 2,
        Grad = 4,
        Offset = 16,
        MinLod = 128,
    }
}
