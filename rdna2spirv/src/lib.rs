//! RDNA2 → SPIR-V shader translator, ported from `tools/rdna2spirv.py` (docs/rdna2spirv_rust.md). The port is exact:
//! every stage writes what the Python writes, byte for byte.

pub mod ir;
pub mod pystr;
pub mod spirv;
