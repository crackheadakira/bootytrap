//! `translate(path)` after the prelude: stage set-up, the straight-line or branching emission, `assemble`.
//! Ported so far: CS set-up and the straight-line path (docs/rdna2spirv_rust.md, phases 1-2, 4).

use std::collections::{BTreeSet, HashMap, HashSet};

use indexmap::IndexMap;

use super::setup::{
    check_read_methods, interp_copy_sources, interp_ij_analysis, pos_export_layout,
    read_before_write_vgprs, vertex_input_locations,
};
use super::{CsInfo, FragInput, Gen, GsInfo, R, unsupported};
use crate::dxbc::{
    input_signature, input_signature_full, mesh_psv, output_signature, output_signature_full,
};
use crate::fssm;
use crate::ir::Insn;
use crate::prelude::{
    BRANCHES, Unsupported, base_op, fold_far_branches, native_paths, prelude, root_of, writes_exec,
};
use crate::pystr::Json;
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
pub fn cs_dispatch_state(path: &str, name: &str) -> R<(u32, i64, i64, i64)> {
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

/// `translate()` from the prelude to the end of the stage set-up (just before the branch-encoding check): the
/// Gen, the instructions it goes on with, and whether they branch.
pub fn setup(path: &str) -> R<(Gen, Vec<Insn>, bool)> {
    let p = prelude(path)?;
    let stage = p.stage.as_str();
    let name = p.name.as_str();
    let mut g = Gen::new(stage);
    g.exec_static_true = p.exec_static_true;
    g.param_max = p.param_max;
    g.round_mode = p.round_mode;
    g.wave64 = p.wave64;
    let mut insns = p.insns;
    if stage == "gs" {
        let mut ins_by_reg: IndexMap<i64, i64> = IndexMap::new();
        for (reg, _, sv, _) in input_signature(path, name)? {
            if let Some(&old) = ins_by_reg.get(&reg) {
                if (old == 1) != (sv == 1) {
                    return unsupported("gs signature");
                }
            }
            ins_by_reg.entry(reg).or_insert(sv);
        }
        let mut ins_sig: Vec<(i64, i64)> = ins_by_reg.into_iter().collect();
        ins_sig.sort();
        let outs = output_signature(path, name)?;
        if ins_sig.is_empty() || outs.is_empty() {
            return unsupported("gs signature");
        }
        let n_emit = insns
            .iter()
            .filter(|i| {
                base_op(&i.op) == "s_sendmsg"
                    && i.args.iter().any(|x| x.tt().contains("GS_OP_EMIT"))
            })
            .count() as i64;
        if !(1..=64).contains(&n_emit) {
            return unsupported("gs emit count");
        }
        let nreg = outs.iter().map(|o| o.0).max().unwrap() + 1;
        g.gs = Some(GsInfo {
            ins: ins_sig,
            outs,
            nreg,
            maxv: n_emit,
        });
        for i in [0, 1, 3, 8, 64, 128, 0x4000, nreg, 64 << 16] {
            g.cu(i128::from(i));
        }
        for i in 0..=n_emit * nreg {
            g.cu(i128::from(i));
        }
    }
    if stage == "ms" {
        let Some(psv) = mesh_psv(path, name)? else {
            return unsupported("mesh PSV0");
        };
        if psv.topology != 2 {
            return unsupported(format!("mesh topology {}", psv.topology));
        }
        if !(1..=1024).contains(&psv.threads)
            || !(1..=256).contains(&psv.maxv)
            || !(1..=512).contains(&psv.maxp)
        {
            return unsupported("mesh limits");
        }
        g.cu(i128::from(psv.threads));
        let need = lds_need(&insns, i128::from(psv.shared + 3).div_euclid(4)) as i64;
        let mut n = 16;
        while n < need {
            n *= 2;
        }
        g.lds_dwords = n.min(16384);
        g.cu(i128::from(g.lds_dwords));
        g.cu(i128::from(g.lds_dwords - 1));
        for i in [
            2, 3, 5, 6, 10, 12, 20, 24, 31, 63, 0x108, 0x1FF, 0xFFF, psv.maxv, psv.maxp,
        ] {
            g.cu(i128::from(i));
        }
        g.ms = Some(psv);
    }
    if stage == "cs" {
        let (rsrc2, lx, ly, lz) = cs_dispatch_state(path, name)?;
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
    if stage == "ps" {
        let sig = input_signature_full(path, name)?;
        let used = sig.iter().find(|e| e.0 == 1).map_or(0, |e| e.2);
        let mut layout: IndexMap<i64, FragInput> = IndexMap::new();
        let mut nxt = 2;
        for c in 0..4 {
            if (used >> c) & 1 != 0 {
                layout.insert(nxt, FragInput::Comp(c));
                nxt += 1;
            }
        }
        if sig.iter().any(|e| e.0 == 9) {
            layout.insert(nxt, FragInput::Front);
            nxt += 1;
        }
        let no_bary: Vec<Insn> = insns
            .iter()
            .map(|i| {
                let mut i = i.clone();
                if i.op.starts_with("v_interp") {
                    i.args = i
                        .args
                        .into_iter()
                        .enumerate()
                        .filter(|(k, x)| !(x.k == "vgpr" && *k != 0))
                        .map(|(_, x)| x)
                        .collect();
                }
                i
            })
            .collect();
        let reads: HashSet<i64> = read_before_write_vgprs(&no_bary).into_iter().collect();
        for (r, comp) in [(0, FragInput::BaryI), (1, FragInput::BaryJ)] {
            if reads.contains(&r) {
                layout.insert(r, comp);
            }
        }
        if reads.iter().any(|r| *r < nxt && !layout.contains_key(r)) {
            return unsupported("PS system inputs");
        }
        g.frag_inputs = layout;
        let mut attr_reads: HashMap<&str, BTreeSet<i64>> = HashMap::new();
        for ins in &insns {
            let op = base_op(&ins.op);
            if op.starts_with("v_interp_") {
                attr_reads.entry(op).or_default().extend(
                    ins.args
                        .iter()
                        .filter(|x| x.k == "attr")
                        .map(|x| x.a.unwrap_or(0)),
                );
            }
        }
        let get = |k: &str| attr_reads.get(k).cloned().unwrap_or_default();
        let f16_read: BTreeSet<i64> = get("v_interp_p1ll_f16")
            .into_iter()
            .chain(get("v_interp_p1lv_f16"))
            .chain(get("v_interp_p2_f16"))
            .collect();
        let interp32: BTreeSet<i64> = get("v_interp_p1_f32")
            .into_iter()
            .chain(get("v_interp_p2_f32"))
            .collect();
        let mixed_f32: BTreeSet<i64> = get("v_interp_mov_f32")
            .intersection(&interp32)
            .copied()
            .collect();
        let mut mov_delta = BTreeSet::new();
        for i in &insns {
            if base_op(&i.op) == "v_interp_mov_f32"
                && i.args
                    .iter()
                    .any(|x| x.k == "interp" && (x.tt() == "p10" || x.tt() == "p20"))
            {
                mov_delta.extend(
                    i.args
                        .iter()
                        .filter(|x| x.k == "attr")
                        .map(|x| x.a.unwrap_or(0)),
                );
            }
        }
        g.per_vertex = f16_read
            .into_iter()
            .chain(mixed_f32)
            .chain(mov_delta)
            .collect();
        let keys: Vec<i64> = g.frag_inputs.keys().copied().collect();
        for r in keys {
            g.cu(i128::from(r));
        }
        let (count, fp16, methods) =
            match std::fs::read(root_of(path).join("fssm").join(format!("{name}.fssm"))) {
                Ok(blob) => {
                    let (c, m) = fssm::interpolants(&blob);
                    (c, m, fssm::read_methods(&blob))
                }
                Err(_) => (0, 0, vec![]),
            };
        check_read_methods(&methods, &insns)?;
        if count > 0 {
            g.pixel_interpolants = Some((count, fp16));
            g.pixel_flat = methods
                .iter()
                .enumerate()
                .filter(|(_, m)| **m == fssm::READ_MOV)
                .map(|(n, _)| n as i64)
                .collect();
            for n in 0..count as i64 {
                g.inputs.entry(format!("%in_attr{n}")).or_insert(Some(n));
            }
        }
        let mut mrt: Vec<i64> = output_signature_full(path, name)?
            .iter()
            .filter(|e| e.2 == 64)
            .map(|e| e.1)
            .collect();
        mrt.sort();
        mrt.dedup();
        g.mrt_targets = mrt;
    }
    if stage == "vs" || stage == "ms" {
        let (pos_map, misc, clip, cull) = pos_export_layout(&output_signature_full(path, name)?);
        g.pos_map = pos_map;
        g.pos_misc = misc;
        g.clip_count = clip;
        g.cull_count = cull;
    }
    if stage == "vs" && insns.iter().any(|i| base_op(&i.op) == "s_swappc_b64") {
        let sig: Vec<(i64, i64, i64, i64)> = input_signature(path, name)?
            .into_iter()
            .filter(|s| s.2 == 0)
            .collect();
        let predicted: HashSet<i64> = sig
            .iter()
            .flat_map(|s| (0..4).map(move |c| 4 + 4 * s.0 + c))
            .collect();
        if read_before_write_vgprs(&insns)
            .into_iter()
            .any(|r| r >= 4 && !predicted.contains(&r))
        {
            return unsupported("fetch mapping");
        }
        g.vertex_inputs = vertex_input_locations(&sig)?;
        g.vertex_signature = sig
            .iter()
            .map(|&(reg, mask, sv, ctype)| {
                Json::Map(vec![
                    ("register".into(), Json::Int(i128::from(reg))),
                    ("mask".into(), Json::Int(i128::from(mask))),
                    ("system_value".into(), Json::Int(i128::from(sv))),
                    ("component_type".into(), Json::Int(i128::from(ctype))),
                ])
            })
            .collect();
        for (reg, _) in g.vertex_inputs.clone() {
            for c in 0..4 {
                g.cu(i128::from(4 + 4 * reg + c));
            }
        }
        insns.retain(|i| base_op(&i.op) != "s_swappc_b64");
    }
    insns = fold_far_branches(insns);
    let branchy = insns.iter().any(|i| BRANCHES.contains(&base_op(&i.op)));
    if stage == "ps" {
        g.v_interp_copy = interp_copy_sources(&mut insns);
        let pv = interp_ij_analysis(&mut insns, &mut g)?;
        g.per_vertex.extend(pv);
        if insns.iter().any(|i| i.ij.is_some()) {
            let with_ij: Vec<Insn> = insns
                .iter()
                .map(|i| {
                    let mut i = i.clone();
                    if i.op.starts_with("v_interp") && i.ij.is_none() {
                        i.args = i
                            .args
                            .into_iter()
                            .enumerate()
                            .filter(|(k, x)| !(x.k == "vgpr" && *k != 0))
                            .map(|(_, x)| x)
                            .collect();
                    }
                    i
                })
                .collect();
            let ij_reads: HashSet<i64> = read_before_write_vgprs(&with_ij).into_iter().collect();
            let conditional = branchy || insns.iter().any(writes_exec);
            for (r, comp) in [(0, FragInput::BaryI), (1, FragInput::BaryJ)] {
                if (ij_reads.contains(&r) || conditional) && !g.frag_inputs.contains_key(&r) {
                    g.frag_inputs.insert(r, comp);
                    g.cu(i128::from(r));
                }
            }
        }
    }
    Ok((g, insns, branchy))
}

/// The phase 2 check: a program's set-up, then `assemble` with an empty body.
pub fn context(path: &str) -> R<String> {
    let (mut g, _, _) = setup(path)?;
    g.fit_shared_memory();
    super::assemble::assemble(&mut g)
}

pub fn translate(path: &str) -> R<(String, Gen)> {
    let (mut g, insns, branchy) = setup(path)?;
    if g.stage != "cs" {
        return unsupported(format!("not ported: {} body", g.stage));
    }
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

/// The blocks and successors `translate()` hands `shader_meta.collect` and the lane-mask analysis: one block for a
/// straight program, else the basic blocks after node splitting.
pub fn blocks_of(insns: &[Insn], branchy: bool) -> R<(Vec<Vec<Insn>>, Vec<Vec<usize>>)> {
    if insns
        .iter()
        .any(|i| BRANCHES.contains(&base_op(&i.op)) && i.enc.as_ref().is_none_or(|e| e.is_empty()))
    {
        return unsupported("branch without encoding");
    }
    if !branchy {
        return Ok((vec![insns.to_vec()], vec![vec![]]));
    }
    let b = crate::prelude::basic_blocks(insns)?;
    let (mut blocks, mut edges) = (b.blocks, b.raw_edges);
    if let Some((split, orig)) = crate::cfg_structure::split_irreducible(&edges) {
        if split.len() > blocks.len() {
            blocks = orig.iter().map(|&o| blocks[o].clone()).collect();
            edges = split;
        }
    }
    let succ = edges
        .into_iter()
        .map(|e| {
            let mut seen: Vec<usize> = Vec::new();
            for x in e {
                if !seen.contains(&x) {
                    seen.push(x);
                }
            }
            seen
        })
        .collect();
    Ok((blocks, succ))
}

/// The phase 2 metadata check: `shader_meta.collect` on the blocks `translate()` builds.
pub fn meta(path: &str) -> R<Json> {
    let (g, insns, branchy) = setup(path)?;
    let (blocks, succ) = blocks_of(&insns, branchy)?;
    let user_limit = g.cs.as_ref().map_or(super::USER_SGPRS, |c| c.user);
    let system: &[i64] = if g.stage == "ms" || g.stage == "gs" {
        &[3]
    } else {
        &[]
    };
    Ok(crate::shader_meta::collect(
        path,
        crate::pystr::stem(path),
        &blocks,
        &succ,
        user_limit,
        system,
    ))
}
