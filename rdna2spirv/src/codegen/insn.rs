//! `Gen._insn`: one instruction. The Python is one ordered if/elif chain (first match wins); branches are ported
//! in that order, family by family (docs/rdna2spirv_rust.md, phase 3). Anything not ported yet is refused.

use super::{Gen, NOOPS, R, unsupported};
use crate::ir::Insn;
use crate::prelude::base_op;

impl Gen {
    pub(super) fn translate_insn(&mut self, ins: &Insn) -> R<()> {
        let op = base_op(&ins.op);
        if NOOPS.contains(&op) || op.starts_with("s_waitcnt") {
            return Ok(());
        }
        unsupported(format!("not ported: {op}"))
    }
}
