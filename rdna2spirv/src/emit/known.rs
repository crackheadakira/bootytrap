use std::collections::BTreeSet;
use victory_shader::hash::HashMap;

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Exit, Program, Reg, Value};

// k ^ (the xor of the atoms): equal expressions hold equal data in every lane
#[derive(Clone, PartialEq, Eq)]
struct Expr {
    k: u32,
    atoms: BTreeSet<Value>,
}

impl Expr {
    fn atom(v: Value) -> Self {
        Expr {
            k: 0,
            atoms: BTreeSet::from([v]),
        }
    }

    fn constant(k: u32) -> Self {
        Expr {
            k,
            atoms: BTreeSet::new(),
        }
    }

    fn xor(&self, o: &Expr) -> Expr {
        Expr {
            k: self.k ^ o.k,
            atoms: self.atoms.symmetric_difference(&o.atoms).copied().collect(),
        }
    }
}

/// SGPR values that are one constant on every path, followed through copies, spill restores (v_readlane of a
/// v_writelane slot), xor swaps and phis whose other inputs agree; SCC on the edges of an scc branch
pub fn constants(p: &Program, restored: &HashMap<Value, Value>) -> HashMap<Value, u32> {
    let mut e: HashMap<Value, Expr> = HashMap::default();
    let get =
        |e: &HashMap<Value, Expr>, v: Value| e.get(&v).cloned().unwrap_or_else(|| Expr::atom(v));
    let word = |e: &HashMap<Value, Expr>,
                inst: &victory_shader::ir::Inst,
                o: &Operand,
                d: u8|
     -> Option<Expr> {
        match *o {
            Operand::Scalar { code, .. }
                if let Some(c) = super::insn::scalar_dword(code, d)
                    && super::insn::known_scalar(c) =>
            {
                inst.read(Reg::S(c)).map(|v| get(e, v))
            }
            Operand::Const(c) if d == 0 => super::insn::inline(c).map(Expr::constant),
            Operand::Literal(k) if d == 0 => Some(Expr::constant(k)),
            _ => None,
        }
    };
    // The SCC an scc branch leaves its own way along each edge
    let edge_scc = |b: usize| -> Option<(Value, bool)> {
        let [q] = p.blocks[b].preds.as_slice() else {
            return None;
        };
        let Exit::Branch { taken, not_taken } = p.blocks[*q].exit else {
            return None;
        };
        let last = p.blocks[*q].insts.last()?;
        let one = match last.name() {
            "s_cbranch_scc1" => true,
            "s_cbranch_scc0" => false,
            _ => return None,
        };
        if taken == not_taken {
            return None;
        }
        Some((last.read(Reg::Scc)?, if b == taken { one } else { !one }))
    };
    for _ in 0..64 {
        let mut changed = false;
        let mut set = |e: &mut HashMap<Value, Expr>, v: Value, x: Expr| {
            if x != Expr::atom(v) && e.get(&v) != Some(&x) {
                e.insert(v, x);
                changed = true;
            }
        };
        for (b, block) in p.blocks.iter().enumerate() {
            for ph in &block.phis {
                if !matches!(ph.reg, Reg::S(c) if super::insn::known_scalar(c)) {
                    continue;
                }
                let own = get(&e, ph.value);
                let mut args = ph.args.iter().map(|&a| get(&e, a)).filter(|x| *x != own);
                if let Some(first) = args.next()
                    && args.all(|x| x == first)
                {
                    set(&mut e, ph.value, first);
                }
            }
            let scc = edge_scc(b);
            for inst in &block.insts {
                let Fields::Sop { dst, src, .. } = &inst.fields else {
                    if inst.name() == "v_readlane_b32"
                        && let Some(&(_, w)) = inst.writes.first()
                        && let Some(&k) = restored.get(&w)
                    {
                        let x = get(&e, k);
                        set(&mut e, w, x);
                    }
                    continue;
                };
                let Some(Operand::Scalar { code, .. }) = *dst else {
                    continue;
                };
                let name = inst.name();
                let dwords = if name.ends_with("_b64") { 2 } else { 1 };
                for d in 0..dwords {
                    let Some(c) = super::insn::scalar_dword(code, d).filter(|&c| super::insn::known_scalar(c)) else {
                        continue;
                    };
                    let Some(w) = inst.write(Reg::S(c)) else {
                        continue;
                    };
                    let x = match name {
                        "s_mov_b32" | "s_mov_b64" => match src.first() {
                            Some(Operand::Const(253)) if d == 0 => {
                                match (scc, inst.read(Reg::Scc)) {
                                    (Some((at, k)), Some(now)) if at == now => {
                                        Some(Expr::constant(u32::from(k)))
                                    }
                                    _ => None,
                                }
                            }
                            Some(o @ Operand::Scalar { .. }) => word(&e, inst, o, d),
                            Some(o) if dwords == 1 => word(&e, inst, o, d),
                            _ => None,
                        },
                        "s_movk_i32" => None,
                        "s_xor_b32" | "s_xor_b64" => match (src.first(), src.get(1)) {
                            (Some(a), Some(c)) => {
                                match (word(&e, inst, a, d), word(&e, inst, c, d)) {
                                    (Some(x), Some(y)) => Some(x.xor(&y)),
                                    _ => None,
                                }
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(x) = x {
                        set(&mut e, w, x);
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    e.into_iter()
        .filter(|(_, x)| x.atoms.is_empty())
        .map(|(v, x)| (v, x.k))
        .collect()
}
