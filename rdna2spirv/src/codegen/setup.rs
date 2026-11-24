//! The analyses `translate()` runs while setting a stage up (`rdna2spirv.py`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use indexmap::IndexMap;

use super::{FragInput, Gen, R, unsupported};
use crate::fssm;
use crate::ir::{IjTag, Insn, Reg, RegItem};
use crate::prelude::{BRANCHES, base_op, writes_exec};

pub const VGPR_READ_ONLY_PREFIXES: &[&str] = &[
    "exp",
    "buffer_store",
    "tbuffer_store",
    "image_store",
    "v_cmp",
    "ds_write",
    "global_store",
    "flat_store",
    "scratch_store",
];
const READS_DST: &[&str] = &[
    "v_swap_b32",
    "v_fmac_f32",
    "v_mac_f32",
    "v_mac_legacy_f32",
    "v_fmac_f16",
    "v_dot4c_i32_i8",
    "v_pk_fmac_f16",
    "v_dot2c_f32_f16",
    "v_dot2c_i32_i16",
    "v_dot2c_u32_u16",
    "v_dot4c_u32_u8",
    "v_dot8c_i32_i4",
    "v_dot8c_u32_u4",
];

fn starts_any(s: &str, ps: &[&str]) -> bool {
    ps.iter().any(|p| s.starts_with(p))
}

pub fn is_color_export(ins: &Insn) -> bool {
    let a = &ins.args;
    let t = if !a.is_empty() && (a[0].k == "target" || a[0].k == "special") {
        a[0].tt()
    } else {
        ""
    };
    base_op(&ins.op) == "exp"
        && t.starts_with("mrt")
        && t.len() > 3
        && t[3..].chars().all(|c| c.is_ascii_digit())
        && t[3..].chars().next().is_some()
}

/// `exec_changes_after_vm`.
pub fn exec_changes_after_vm(blocks: &[Vec<Insn>], succ: &[Vec<usize>]) -> bool {
    let mut after: Vec<usize> = Vec::new();
    for (n, blk) in blocks.iter().enumerate() {
        let mut seen_vm = false;
        for ins in blk {
            let op = base_op(&ins.op);
            if op == "s_endpgm" || BRANCHES.contains(&op) {
                break;
            }
            if seen_vm && writes_exec(ins) {
                return true;
            }
            if op == "exp" && (ins.mods.iter().any(|m| m == "vm") || is_color_export(ins)) {
                seen_vm = true;
            }
        }
        if seen_vm {
            after.extend(&succ[n]);
        }
    }
    let mut reached = HashSet::new();
    while let Some(n) = after.pop() {
        if reached.contains(&n) || n >= blocks.len() {
            continue;
        }
        reached.insert(n);
        for ins in &blocks[n] {
            let op = base_op(&ins.op);
            if op == "s_endpgm" || BRANCHES.contains(&op) {
                break;
            }
            if writes_exec(ins) {
                return true;
            }
        }
        after.extend(&succ[n]);
    }
    false
}

/// `vgpr_dest_registers`.
pub fn vgpr_dest_registers(ins: &Insn, extra: i64) -> Vec<i64> {
    let args = &ins.args;
    if base_op(&ins.op) == "v_swap_b32" {
        return args
            .iter()
            .take(2)
            .filter(|a| a.k == "vgpr")
            .map(|a| a.r1())
            .collect();
    }
    let d = &args[0];
    (d.r1()..d.r1() + d.nn() + extra).collect()
}

pub fn sdwa_reads_dst(op: &str, mods: &[String]) -> bool {
    op.ends_with("_sdwa")
        && mods.iter().any(|m| m == "dst_unused:UNUSED_PRESERVE")
        && mods
            .iter()
            .any(|m| m.starts_with("dst_sel:BYTE_") || m.starts_with("dst_sel:WORD_"))
}

/// The VGPRs an instruction reads (read_before_write_vgprs' rules; `d16_keeps` adds a d16 load's destination).
fn reads_of(ins: &Insn, reads_all: bool, d16_keeps: bool) -> Vec<i64> {
    let a = &ins.args;
    let op = ins.op.as_str();
    let mut regs = Vec::new();
    let from = if reads_all || sdwa_reads_dst(op, &ins.mods) {
        0
    } else {
        1
    };
    for x in a.iter().skip(from) {
        if x.k == "vgpr" {
            regs.extend(x.r1()..x.r1() + x.nn());
        } else if x.k == "vlist" {
            if let Some(Reg::List(l)) = &x.r {
                regs.extend(l.iter().map(|i| match i {
                    RegItem::Num(n) => *n,
                    RegItem::Name(_) => panic!("vlist with a name"),
                }));
            }
        }
    }
    let keeps = READS_DST.contains(&base_op(op))
        || (d16_keeps
            && (op.starts_with("global_load_") || op.starts_with("buffer_load_"))
            && op.contains("_d16")
            && !op.contains("format"));
    if keeps && a[0].k == "vgpr" {
        regs.push(a[0].r1());
    }
    regs
}

/// `read_before_write_vgprs`, in first-read order.
pub fn read_before_write_vgprs(insns: &[Insn]) -> Vec<i64> {
    let mut written = HashSet::new();
    let mut first: Vec<i64> = Vec::new();
    let mut seen = HashSet::new();
    for ins in insns {
        if ins.args.is_empty() {
            continue;
        }
        let reads_all = starts_any(&ins.op, VGPR_READ_ONLY_PREFIXES)
            || (ins.op.starts_with("global_atomic_") && !ins.mods.iter().any(|m| m == "glc"));
        for r in reads_of(ins, reads_all, true) {
            if !written.contains(&r) && seen.insert(r) {
                first.push(r);
            }
        }
        if !reads_all && ins.args[0].k == "vgpr" {
            written.extend(vgpr_dest_registers(ins, 0));
        }
    }
    first
}

/// `reg_reads_writes`.
fn reg_reads_writes(insns: &[Insn]) -> (HashSet<i64>, HashSet<i64>) {
    let (mut rr, mut ww) = (HashSet::new(), HashSet::new());
    for ins in insns {
        if ins.args.is_empty() {
            continue;
        }
        let reads_all = starts_any(&ins.op, VGPR_READ_ONLY_PREFIXES);
        rr.extend(reads_of(ins, reads_all, false));
        if !reads_all && ins.args[0].k == "vgpr" {
            ww.extend(vgpr_dest_registers(ins, 0));
        }
    }
    (rr, ww)
}

/// `interp_copy_sources`: {vgpr: (root v0/v1, defining instruction's program order)}; numbers `seq`.
pub fn interp_copy_sources(insns: &mut [Insn]) -> HashMap<i64, (i64, i64)> {
    let mut writes: IndexMap<i64, Vec<usize>> = IndexMap::new();
    for (i, ins) in insns.iter_mut().enumerate() {
        ins.seq = Some(i as i64);
        let a = &ins.args;
        let skip = [
            "buffer_store",
            "tbuffer_store",
            "scratch_store",
            "global_store",
            "image_store",
            "ds_write",
        ];
        if a.is_empty() || a[0].k != "vgpr" || starts_any(base_op(&ins.op), &skip) {
            continue;
        }
        let tfe = i64::from(ins.mods.iter().any(|m| m == "tfe"));
        for r in vgpr_dest_registers(ins, tfe) {
            writes.entry(r).or_default().push(i);
        }
    }
    let mut copies: HashMap<i64, (i64, i64)> = HashMap::new();
    let mut grew = true;
    while grew {
        grew = false;
        for (r, ws) in &writes {
            if copies.contains_key(r) || ws.len() != 1 {
                continue;
            }
            let k = ws[0];
            let ins = &insns[k];
            let a = &ins.args;
            let Some(s) = a.get(1) else { continue };
            let plain = base_op(&ins.op) == "v_mov_b32"
                && ins.mods.is_empty()
                && a[0].nn() == 1
                && s.k == "vgpr"
                && s.nn() == 1
                && !s.neg.unwrap_or(false)
                && !s.abs.unwrap_or(false);
            if !plain {
                continue;
            }
            let sr = s.r1();
            let ok = ((sr == 0 || sr == 1)
                && !writes.get(&sr).is_some_and(|w| w.iter().any(|&w| w < k)))
                || copies.get(&sr).is_some_and(|c| c.1 < k as i64);
            if ok {
                let root = if sr == 0 || sr == 1 {
                    sr
                } else {
                    copies[&sr].0
                };
                copies.insert(*r, (root, k as i64));
                grew = true;
            }
        }
    }
    copies
}

struct Site {
    n: usize,
    op: String,
    vdst: i64,
    src: i64,
    partial: Option<i64>,
    attr: i64,
    chan: i64,
    computed: bool,
}

const P1: &[&str] = &["v_interp_p1_f32", "v_interp_p1ll_f16", "v_interp_p1lv_f16"];

/// `interp_ij_analysis`: annotates computed-I/J pairs (`ij`) and returns their attributes.
pub fn interp_ij_analysis(insns: &mut [Insn], g: &mut Gen) -> R<BTreeSet<i64>> {
    let mut writes: HashMap<i64, Vec<usize>> = HashMap::new();
    for (n, ins) in insns.iter().enumerate() {
        if ins.args.is_empty() {
            continue;
        }
        if !starts_any(&ins.op, VGPR_READ_ONLY_PREFIXES) && ins.args[0].k == "vgpr" {
            for r in vgpr_dest_registers(ins, 0) {
                writes.entry(r).or_default().push(n);
            }
        }
    }
    let mut sites: Vec<Site> = Vec::new();
    for (n, ins) in insns.iter().enumerate() {
        let op = base_op(&ins.op);
        if !P1.contains(&op) && op != "v_interp_p2_f32" && op != "v_interp_p2_f16" {
            continue;
        }
        let a = &ins.args;
        let Some(attr) = a.iter().find(|x| x.k == "attr") else {
            continue;
        };
        if a.len() < 2 || a[0].k != "vgpr" || a[1].k != "vgpr" {
            continue;
        }
        let partial = if op == "v_interp_p2_f16" && a.len() > 3 && a[3].k == "vgpr" {
            Some(a[3].r1())
        } else {
            None
        };
        sites.push(Site {
            n,
            op: op.to_string(),
            vdst: a[0].r1(),
            src: a[1].r1(),
            partial,
            attr: attr.a.unwrap_or(0),
            chan: attr.c.unwrap_or(0),
            computed: false,
        });
    }
    let next_pc = |i: &Insn| i.pc + i.enc.as_ref().map_or(4, |e| (e.len() / 2) as i64);
    let branch_target = |i: &Insn| -> i64 {
        if let Some(t) = i.target {
            return t as i64;
        }
        let v = i
            .args
            .iter()
            .find(|x| x.k == "imm")
            .map_or(0, |x| match x.v {
                Some(crate::ir::Val::Int(v)) => (v & 0xFFFF) as i64,
                _ => 0,
            });
        next_pc(i) + 4 * if v & 0x8000 != 0 { v - 0x10000 } else { v }
    };
    let mut leaders: HashSet<i64> = HashSet::from([insns[0].pc]);
    for i in insns.iter() {
        let op = base_op(&i.op);
        if BRANCHES.contains(&op) || op == "s_endpgm" {
            leaders.insert(branch_target(i));
            leaders.insert(next_pc(i));
        }
    }
    let (mut blk, mut cur, mut prev) = (Vec::with_capacity(insns.len()), 0usize, None);
    let mut block_of_pc: HashMap<i64, usize> = HashMap::new();
    for (k, i) in insns.iter().enumerate() {
        if leaders.contains(&i.pc) && prev != Some(i.pc) {
            cur = k;
        }
        prev = Some(i.pc);
        blk.push(cur);
        block_of_pc.insert(i.pc, cur);
    }
    let mut last_of: BTreeMap<usize, usize> = BTreeMap::new();
    for (k, &b) in blk.iter().enumerate() {
        last_of.insert(b, k);
    }
    let mut preds: HashMap<usize, HashSet<usize>> = HashMap::new();
    for (&b, &last) in &last_of {
        let op = base_op(&insns[last].op);
        if op == "s_endpgm" {
            continue;
        }
        let mut tgts = Vec::new();
        if BRANCHES.contains(&op) {
            let Some(&t) = block_of_pc.get(&branch_target(&insns[last])) else {
                return unsupported("branch target outside code");
            };
            tgts.push(t);
        }
        if op != "s_branch" && last + 1 < insns.len() {
            tgts.push(blk[last + 1]);
        }
        for t in tgts {
            preds.entry(t).or_default().insert(b);
        }
    }
    let reaching_write = |reg: i64, n: usize| -> bool {
        let Some(ws) = writes.get(&reg) else {
            return false;
        };
        if ws.is_empty() {
            return false;
        }
        let b = blk[n];
        if ws.iter().any(|&w| w < n && blk[w] == b) {
            return true;
        }
        let write_blocks: HashSet<usize> = ws.iter().map(|&w| blk[w]).collect();
        let (mut seen, mut work) = (HashSet::new(), vec![b]);
        while let Some(x) = work.pop() {
            for &p in preds.get(&x).into_iter().flatten() {
                if seen.insert(p) {
                    if write_blocks.contains(&p) {
                        return true;
                    }
                    work.push(p);
                }
            }
        }
        false
    };
    for s in sites.iter_mut() {
        if s.src == 0 || s.src == 1 {
            s.computed = reaching_write(s.src, s.n);
        } else if reaching_write(s.src, s.n) && !g.v_interp_copy.contains_key(&s.src) {
            s.computed = true;
        }
        if s.computed
            && s.op.ends_with("_f32")
            && g.pixel_interpolants
                .is_some_and(|(_, m)| (m >> s.attr) & 1 != 0)
        {
            return unsupported("computed I/J on 16-bit interpolant through v_interp_*_f32");
        }
    }
    let mut by_key: HashMap<(String, i64, i64, i64), Vec<usize>> = HashMap::new();
    for (k, t) in sites.iter().enumerate() {
        let anchor = if t.op == "v_interp_p2_f16" {
            t.partial.unwrap_or(-1)
        } else {
            t.vdst
        };
        by_key
            .entry((t.op.clone(), anchor, t.attr, t.chan))
            .or_default()
            .push(k);
    }
    let partner = |s: &Site| -> Option<usize> {
        let (want, anchor): (Vec<&str>, Option<i64>) = if P1.contains(&s.op.as_str()) {
            (
                vec![if s.op == "v_interp_p1_f32" {
                    "v_interp_p2_f32"
                } else {
                    "v_interp_p2_f16"
                }],
                Some(s.vdst),
            )
        } else if s.op == "v_interp_p2_f32" {
            (vec!["v_interp_p1_f32"], Some(s.vdst))
        } else {
            (vec!["v_interp_p1ll_f16", "v_interp_p1lv_f16"], s.partial)
        };
        let anchor = anchor.unwrap_or(-1);
        let mut found: Vec<usize> = Vec::new();
        for op in want {
            let Some(ts) = by_key.get(&(op.to_string(), anchor, s.attr, s.chan)) else {
                continue;
            };
            if P1.contains(&s.op.as_str()) {
                let i = ts.partition_point(|&t| sites[t].n <= s.n);
                if i < ts.len() {
                    found.push(ts[i]);
                }
            } else {
                let i = ts.partition_point(|&t| sites[t].n < s.n);
                if i > 0 {
                    found.push(ts[i - 1]);
                }
            }
        }
        if P1.contains(&s.op.as_str()) {
            found.into_iter().min_by_key(|&t| sites[t].n)
        } else {
            found.into_iter().rev().max_by_key(|&t| sites[t].n)
        }
    };
    let pair_of: Vec<Option<usize>> = (0..sites.len()).map(|k| partner(&sites[k])).collect();
    for k in 0..sites.len() {
        if let Some(m) = pair_of[k] {
            if sites[k].computed || sites[m].computed {
                sites[k].computed = true;
                sites[m].computed = true;
            }
        }
    }
    let mut attrs = BTreeSet::new();
    for k in 0..sites.len() {
        if !sites[k].computed {
            continue;
        }
        let s = &sites[k];
        let is_p1 = P1.contains(&s.op.as_str());
        let m = pair_of[k];
        let mut why: Option<String> = None;
        match m {
            None => {
                why = Some(format!(
                    "{} without its {} partner",
                    s.op,
                    if is_p1 { "p2" } else { "p1" }
                ))
            }
            Some(m) => {
                let mm = &sites[m];
                let (lo, hi) = (s.n.min(mm.n), s.n.max(mm.n));
                let p1 = if is_p1 { s } else { mm };
                let kr = p1.vdst;
                if blk[lo] != blk[hi] {
                    why = Some("the pair's ops are not in one basic block".into());
                } else {
                    let (rr, ww) = reg_reads_writes(&insns[lo + 1..hi]);
                    if ww.contains(&kr) {
                        why = Some("the p1 partial is rewritten between the ops".into());
                    } else if rr.contains(&kr) {
                        for t in &insns[lo + 1..hi] {
                            let (r, _) = reg_reads_writes(std::slice::from_ref(t));
                            let p2_reads = base_op(&t.op) == "v_interp_p2_f16"
                                && t.args.len() > 3
                                && t.args[3].k == "vgpr"
                                && t.args[3].r1() == kr;
                            if r.contains(&kr) && !p2_reads {
                                why = Some("the p1 partial is read between the ops".into());
                                break;
                            }
                        }
                    }
                }
            }
        }
        if let Some(why) = why {
            return unsupported(format!("computed I/J pair: {why}"));
        }
        let m = &sites[m.unwrap()];
        let (p1, p2) = if is_p1 { (s, m) } else { (m, s) };
        insns[s.n].ij = Some(IjTag {
            p1: is_p1,
            key: (p1.vdst, p1.attr, p1.chan),
            i: p1.src,
            j: p2.src,
        });
        if s.src == 0 || s.src == 1 {
            g.frag_inputs.insert(
                s.src,
                if s.src == 0 {
                    FragInput::BaryI
                } else {
                    FragInput::BaryJ
                },
            );
        }
        attrs.insert(s.attr);
    }
    Ok(attrs)
}

/// `check_read_methods`.
pub fn check_read_methods(methods: &[u8], insns: &[Insn]) -> R<()> {
    for ins in insns {
        let op = base_op(&ins.op);
        if !op.starts_with("v_interp_") {
            continue;
        }
        let Some(attr) = ins.args.iter().find(|x| x.k == "attr") else {
            continue;
        };
        let a = attr.a.unwrap_or(0);
        if a < 0 || a as usize >= methods.len() {
            continue;
        }
        let want = if op == "v_interp_mov_f32" {
            fssm::READ_MOV
        } else {
            fssm::READ_INTERP
        };
        if methods[a as usize] != want {
            return unsupported(format!(
                "PS input {a} read method {} read by {op}",
                methods[a as usize]
            ));
        }
    }
    Ok(())
}

/// `vertex_input_locations`.
pub fn vertex_input_locations(sig: &[(i64, i64, i64, i64)]) -> R<Vec<(i64, i64)>> {
    let mut seen: IndexMap<i64, i64> = IndexMap::new();
    for &(reg, _, _, ctype) in sig {
        if *seen.entry(reg).or_insert(ctype) != ctype {
            return unsupported("vertex input register with mixed component types");
        }
    }
    Ok(seen.into_iter().collect())
}

pub type PosMap = IndexMap<i64, IndexMap<i64, (String, i64)>>;

/// `pos_export_layout`: (pos_map, misc system values, clip count, cull count).
pub fn pos_export_layout(osg1: &[(i64, i64, i64, i64, i64)]) -> (PosMap, BTreeSet<i64>, i64, i64) {
    let misc: BTreeSet<i64> = osg1
        .iter()
        .map(|e| e.2)
        .filter(|sv| [4, 5, 23].contains(sv))
        .collect();
    let mut clip: Vec<(i64, i64, i64)> = osg1
        .iter()
        .filter(|e| e.2 == 2)
        .map(|e| (e.1, e.0, e.3))
        .collect();
    let mut cull: Vec<(i64, i64, i64)> = osg1
        .iter()
        .filter(|e| e.2 == 3)
        .map(|e| (e.1, e.0, e.3))
        .collect();
    clip.sort();
    cull.sort();
    let mut slots: Vec<(String, i64)> = Vec::new();
    let mut clip_n = 0;
    for &(_, _, mask) in &clip {
        for c in 0..4 {
            if (mask >> c) & 1 != 0 {
                slots.push(("clip".into(), clip_n));
                clip_n += 1;
            }
        }
    }
    let mut cull_n = 0;
    for &(_, _, mask) in &cull {
        for c in 0..4 {
            if (mask >> c) & 1 != 0 {
                slots.push(("cull".into(), cull_n));
                cull_n += 1;
            }
        }
    }
    let base = if misc.is_empty() { 1 } else { 2 };
    let mut pos_map: PosMap = IndexMap::new();
    for (k, t) in slots.into_iter().take(8).enumerate() {
        let k = k as i64;
        pos_map.entry(base + k / 4).or_default().insert(k % 4, t);
    }
    let clip_n = clip_n.min(8);
    let cull_n = cull_n.min((8 - clip_n).max(0));
    (pos_map, misc, clip_n, cull_n)
}
