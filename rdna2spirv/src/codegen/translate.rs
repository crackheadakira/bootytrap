//! `translate(path)` after the prelude: stage set-up, the straight-line or branching emission, `assemble`.
//! Ported so far: CS set-up and the straight-line path (docs/rdna2spirv_rust.md, phases 1-2, 4).

use super::{CsInfo, Gen, R, unsupported};
use crate::prelude::{BRANCHES, Unsupported, base_op, fold_far_branches, native_paths, prelude};
use crate::spirv::pynum::int0;

/// `ds_const_extent`: dwords from LDS address 0 to the end of a DS access at constant offset `value` of field `key`.
pub fn ds_const_extent(op: &str, key: &str, value: i128) -> i128 {
    let w16 = ["_u16", "_i16", "_b16"].iter().any(|p| op.contains(p));
    let w8 = ["_u8", "_i8", "_b8"].iter().any(|p| op.contains(p));
    let (size, start) = if key == "offset" {
        let size = if op.contains("b128") {
            16
        } else if op.contains("b96") {
            12
        } else if op.contains("b64") {
            8
        } else if w16 {
            2
        } else if w8 {
            1
        } else {
            4
        };
        (size, value)
    } else {
        let size = if op.ends_with("_b64") { 8 } else { 4 };
        (
            size,
            value * size * if op.contains("st64") { 64 } else { 1 },
        )
    };
    (start + size - 1).div_euclid(4) + 1
}

/// `cs_dispatch_state`: (COMPUTE_PGM_RSRC2, group x, y, z) from the FSSM header or an FSPX program's kind-0 entry.
fn cs_dispatch_state(path: &str, name: &str) -> R<(u32, i64, i64, i64)> {
    let (fssm, _, meta) = native_paths(path, name);
    if fssm.is_file() || !meta.is_file() {
        let hdr =
            std::fs::read(&fssm).map_err(|e| Unsupported(format!("EXC FileNotFoundError {e}")))?;
        if hdr.len() < 0x148 {
            return unsupported("EXC struct.error");
        }
        let w = |o: usize| u32::from_le_bytes(hdr[o..o + 4].try_into().unwrap());
        return Ok((
            w(0x138),
            i64::from(w(0x13C)),
            i64::from(w(0x140)),
            i64::from(w(0x144)),
        ));
    }
    let text =
        std::fs::read_to_string(&meta).map_err(|e| Unsupported(format!("EXC OSError {e}")))?;
    let m: serde_json::Value =
        serde_json::from_str(&text).map_err(|_| Unsupported("EXC JSONDecodeError".into()))?;
    let t = &m["threads"];
    Ok((
        m["rsrc2"].as_u64().unwrap_or(0) as u32,
        t[0].as_i64().unwrap_or(0),
        t[1].as_i64().unwrap_or(0),
        t[2].as_i64().unwrap_or(0),
    ))
}

/// The LDS need of the constant offsets in `insns`, at least `need`.
fn lds_need(insns: &[crate::ir::Insn], mut need: i128) -> i128 {
    for ins in insns {
        if !ins.op.starts_with("ds_")
            || ["ds_swizzle", "ds_bpermute", "ds_permute"]
                .iter()
                .any(|p| ins.op.starts_with(p))
        {
            continue;
        }
        for m in &ins.mods {
            let (k, v) = m.split_once(':').unwrap_or((m, ""));
            if !v.chars().next().is_some_and(|c| c.is_ascii_digit()) {
                continue;
            }
            if ["offset", "offset0", "offset1"].contains(&k) {
                let v = int0(v).and_then(|x| x.value()).ok_or(()).unwrap_or(0);
                need = need.max(ds_const_extent(&ins.op, k, v));
            }
        }
    }
    need
}

pub fn translate(path: &str) -> R<(String, Gen)> {
    let p = prelude(path)?;
    let stage = p.stage.as_str();
    let mut g = Gen::new(stage);
    g.exec_static_true = p.exec_static_true;
    g.param_max = p.param_max;
    g.round_mode = p.round_mode;
    g.wave64 = p.wave64;
    let mut insns = p.insns;
    match stage {
        "cs" => {
            let (rsrc2, lx, ly, lz) = cs_dispatch_state(path, &p.name)?;
            if (rsrc2 >> 10) & 1 != 0 {
                return unsupported("CS thread-group-size SGPR");
            }
            if !(1..=1024).contains(&(lx * ly * lz)) {
                return unsupported("CS group size");
            }
            let user = i64::from((rsrc2 >> 1) & 31);
            g.cs = Some(CsInfo {
                user,
                tgid: (0..3)
                    .filter(|c| (rsrc2 >> (7 + c)) & 1 != 0)
                    .map(i64::from)
                    .collect(),
                tid: i64::from((rsrc2 >> 11) & 3),
                size: (lx, ly, lz),
            });
            let declared = i64::from((rsrc2 >> 15) & 0x1FF) * 128;
            let need = lds_need(&insns, i128::from(declared)) as i64;
            g.lds_declared = declared;
            g.lds_need = need;
            if need > declared {
                g.lds_dwords = declared;
                g.lds_bound = Some(declared);
                g.cu(i128::from(declared));
            } else {
                let mut n = 16;
                while n < need {
                    n *= 2;
                }
                g.lds_dwords = n.min(16384);
            }
            g.cu(i128::from(g.lds_dwords.max(1)));
            g.cu(i128::from(g.lds_dwords.max(1) - 1));
            for i in user..user + 3 {
                g.cu(i128::from(i));
            }
        }
        _ => return unsupported(format!("not ported: {stage} set-up")),
    }
    insns = fold_far_branches(insns);
    let branchy = insns.iter().any(|i| BRANCHES.contains(&base_op(&i.op)));
    if insns
        .iter()
        .any(|i| BRANCHES.contains(&base_op(&i.op)) && i.enc.as_ref().is_none_or(|e| e.is_empty()))
    {
        return unsupported("branch without encoding");
    }
    if branchy {
        return unsupported("not ported: branches");
    }
    g.park_masks(std::slice::from_ref(&insns), &[vec![]]);
    g.fit_shared_memory();
    let end = insns
        .iter()
        .position(|i| base_op(&i.op) == "s_endpgm")
        .unwrap_or(insns.len());
    g.exec_changes = insns[..end].iter().any(Gen::may_write_exec);
    g.insns(&insns[..end], 0)?;
    let out = super::assemble::assemble(&mut g)?;
    Ok((out, g))
}
