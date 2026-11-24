//! RDNA2 → SPIR-V shader translator, ported from `tools/rdna2spirv.py` (docs/rdna2spirv_rust.md). The port is exact:
//! every stage writes what the Python writes, byte for byte.

pub mod cfg_structure;
pub mod codegen;
pub mod fssm;
pub mod ir;
pub mod lane_masks;
pub mod prelude;
pub mod pystr;
pub mod spirv;
