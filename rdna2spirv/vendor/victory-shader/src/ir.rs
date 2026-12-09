//! One-to-one SSA form of a native program (decision 0003, step 1).
//!
//! Every machine instruction becomes one [`Inst`], except scheduling-only
//! ones (`s_nop`, `s_waitcnt*`, `s_inst_prefetch`...) and redundant conditional
//! branches.
//! Each register dword is a variable: a read names the [`Value`] it sees, a
//! write defines a new one, and [`Phi`]s merge values where control flow
//! joins. Nothing is raised: an instruction keeps its opcode and decoded
//! fields, so its exact semantics stay with it.
//!
//! Implicit operands are explicit: SCC, M0, and EXEC, which every vector
//! instruction reads. A write to a VGPR also reads the register's old value,
//! because lanes disabled in EXEC keep it.
//!
//! M0-relative VGPR access (`v_movrels/d/sd_b32`, `v_swaprel_b32`) names its
//! operand's whole possible range: from the encoded register up to the
//! program's VGPR count, or the largest M0 proven there ([`build_bounded`]),
//! all read (and all written, for a destination).

use crate::hash::HashMap;

use crate::ShaderError;
use crate::gfx10::{self, Fields, Flow, Instruction, Operand};

/// One register dword. Scalar codes as in [`Operand::Scalar`]: 0-105 SGPRs,
/// 106/107 VCC, 108-123 trap temporaries, 124 M0, 126/127 EXEC. Codes from
/// [`PARKED`] up are scalars the compiler parked in VGPR lanes (`unspill`):
/// no machine instruction names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Reg {
    S(u8),
    Scc,
    V(u8),
}

pub const VCC: u8 = 106;
pub const M0: u8 = 124;
pub const EXEC: u8 = 126;
/// The first scalar code past the machine's (0-127): see [`Reg`]. Parked scalars take codes up to [`PARKED_END`].
pub const PARKED: u8 = 128;
/// The end of the parked codes (exclusive): the emitter keeps its own values (scratch words, CAS, routing, rounding
/// mode, PC) under scalar codes from 200 up, which are not registers of the program and may differ per lane.
pub const PARKED_END: u8 = 200;
/// Scalars that hold a different value in each lane (`waterfalls`): codes the emitter keeps per lane, as its own
/// values from 200 up, between its POPS word (239) and its selector (250).
pub const LANE_SCALARS: u8 = 240;
pub const LANE_SCALARS_END: u8 = 250;

/// An SSA value: the content of one register dword (SCC: one bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Value(pub u32);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    pub wave64: bool,
    /// VGPRs v0 up to this exist; bounds M0-relative access.
    pub vgprs: u16,
    /// In code order, then copies made to give every loop one entry; block 0
    /// is the entry.
    pub blocks: Vec<Block>,
    /// Registers read before any write, with their value on entry: what the
    /// hardware or a called fetch routine set up (user SGPRs, system values,
    /// vertex inputs).
    pub inputs: Vec<(Reg, Value)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// Byte offset of the block's first machine instruction (shared by a
    /// block and its copies).
    pub offset: usize,
    pub preds: Vec<usize>,
    pub phis: Vec<Phi>,
    pub insts: Vec<Inst>,
    pub exit: Exit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    Jump(usize),
    /// `s_cbranch_*`, the block's last instruction.
    Branch {
        taken: usize,
        not_taken: usize,
    },
    /// `s_endpgm` and its variants.
    End,
    /// `s_setpc_b64` to an address held in registers, e.g. the handover to
    /// the next half of a merged hardware stage.
    Indirect,
}

impl Exit {
    pub fn successors(&self) -> Vec<usize> {
        match *self {
            Exit::Jump(b) => vec![b],
            Exit::Branch { taken, not_taken } => vec![taken, not_taken],
            Exit::End | Exit::Indirect => vec![],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Phi {
    pub reg: Reg,
    pub value: Value,
    /// One per predecessor, in [`Block::preds`] order.
    pub args: Vec<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inst {
    pub machine: Instruction,
    pub fields: Fields,
    /// Every register dword read, with the value it holds.
    pub reads: Vec<(Reg, Value)>,
    /// Every register dword written, with the value it receives.
    pub writes: Vec<(Reg, Value)>,
}

impl Inst {
    pub fn name(&self) -> &'static str {
        self.machine.name().unwrap_or("")
    }

    /// The value `reg` holds when this instruction reads it.
    pub fn read(&self, reg: Reg) -> Option<Value> {
        self.reads.iter().find(|r| r.0 == reg).map(|r| r.1)
    }

    /// The value this instruction writes to `reg`.
    pub fn write(&self, reg: Reg) -> Option<Value> {
        self.writes.iter().find(|w| w.0 == reg).map(|w| w.1)
    }
}

/// Decodes `code` and builds its SSA form; `vgprs` is the program's VGPR
/// count. Fails on instructions the IR cannot express yet
/// ([`ShaderError::Unsupported`]).
pub fn build(code: &[u8], wave64: bool, vgprs: u16) -> Result<Program, ShaderError> {
    build_bounded(code, wave64, vgprs, &HashMap::default())
}

/// [`build`], with the largest M0 (at most 255) each relative move can see,
/// by instruction offset, bounding the registers it names.
pub fn build_bounded(
    code: &[u8],
    wave64: bool,
    vgprs: u16,
    m0_max: &HashMap<usize, u8>,
) -> Result<Program, ShaderError> {
    let mut list = gfx10::decode(code)?;
    let lanes = 1 + u8::from(wave64);
    let isa = |offset, reason| ShaderError::Isa { offset, reason };
    let lane_renames = waterfalls(&mut list, code.len(), wave64, lanes, vgprs, m0_max);

    let mut flows = Vec::with_capacity(list.len());
    let mut leaders = vec![0];
    for (i, inst) in list.iter().enumerate() {
        let flow = gfx10::control(inst, code.len(), |at| {
            list[..list.partition_point(|i| i.offset < at)].last()
        })?;
        if let Flow::Jump(t) | Flow::Branch(t) = flow {
            leaders.push(t);
        }
        if flow != Flow::Next
            && let Some(next) = list.get(i + 1)
        {
            leaders.push(next.offset);
        }
        flows.push(flow);
    }
    leaders.sort_unstable();
    leaders.dedup();
    let mut list = list;
    let parked = if lane_slots_kept() {
        Vec::new()
    } else {
        unspill(&mut list, &leaders, wave64, lanes, vgprs, m0_max)
    };
    let block_at = |offset: usize| {
        leaders
            .binary_search(&offset)
            .map_err(|_| isa(offset, "jump into a block"))
    };

    let mut blocks: Vec<Block> = leaders
        .iter()
        .map(|&offset| Block {
            offset,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: Vec::new(),
            exit: Exit::End,
        })
        .collect();
    let next_offsets: Vec<Option<usize>> = (0..list.len())
        .map(|i| list.get(i + 1).map(|n| n.offset))
        .collect();
    for (n, ((machine, flow), next)) in list.into_iter().zip(flows).zip(next_offsets).enumerate() {
        let b = leaders.partition_point(|&l| l <= machine.offset) - 1;
        let name = machine.name().ok_or(ShaderError::Unsupported {
            offset: machine.offset,
            what: "unknown opcode",
        })?;
        let mut fields = machine.fields(wave64);
        // A move to or from a scalar parked in a VGPR lane (`unspill`): its register
        // codes may be ones the machine word cannot hold.
        if let Ok(k) = parked.binary_search_by_key(&n, |m| m.0)
            && let Fields::Sop { dst: Some(Operand::Scalar { code: to, .. }), src, .. } = &mut fields
            && let Some(Operand::Scalar { code: from, .. }) = src.first_mut()
        {
            (*to, *from) = (parked[k].1, parked[k].2);
        }
        // A scalar of a waterfall loop made per lane (`waterfalls`): its per-lane code
        if let Ok(k) = lane_renames.binary_search_by_key(&n, |r| r.0) {
            rename_scalars(&mut fields, &lane_renames[k].1);
        }
        let fallthrough = || block_at(next.ok_or(isa(machine.offset, "falls off the code"))?);
        // A conditional SOPP branch to fallthrough has no register effects
        // and contributes one edge to the join. Calls also use Flow::Branch
        // but write a return address.
        if machine.encoding == gfx10::Encoding::Sopp
            && matches!(flow, Flow::Branch(target) if Some(target) == next)
        {
            blocks[b].exit = Exit::Jump(fallthrough()?);
            continue;
        }
        let ends = flow != Flow::Next || next.is_none_or(|n| leaders.binary_search(&n).is_ok());
        if ends {
            blocks[b].exit = match flow {
                Flow::Next => Exit::Jump(fallthrough()?),
                Flow::Jump(t) => Exit::Jump(block_at(t)?),
                Flow::Branch(t) => Exit::Branch {
                    taken: block_at(t)?,
                    not_taken: fallthrough()?,
                },
                Flow::Stop if name == "s_setpc_b64" => Exit::Indirect,
                Flow::Stop => Exit::End,
            };
        }
        let m0 = m0_max.get(&machine.offset).copied();
        if let Some((reads, writes)) = effects(&machine, &fields, name, lanes, vgprs, m0)? {
            blocks[b].insts.push(Inst {
                machine,
                fields,
                reads,
                writes,
            });
        }
    }
    link(&mut blocks);
    if !blocks[0].preds.is_empty() {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "a branch to the program entry",
        });
    }
    split_irreducible(&mut blocks)?;

    let order = reverse_postorder(&blocks);
    let (live_in, live_out) = liveness(&blocks, &order);
    let mut values = 0u32;
    let mut new_value = || {
        values += 1;
        Value(values - 1)
    };
    let mut inputs = Vec::new();
    let mut outs: Vec<Vec<(Reg, Value)>> = vec![Vec::new(); blocks.len()];
    let mut current = [NONE; REGS];
    for &b in &order {
        current.fill(NONE);
        let block = &mut blocks[b];
        for reg in members(&live_in[b]) {
            current[index(reg)] = match block.preds[..] {
                [] => {
                    let v = new_value();
                    inputs.push((reg, v));
                    v
                }
                // A single predecessor comes earlier in reverse postorder.
                [p] => lookup(&outs[p], reg),
                _ => {
                    let value = new_value();
                    block.phis.push(Phi {
                        reg,
                        value,
                        args: Vec::new(),
                    });
                    value
                }
            };
        }
        for inst in &mut block.insts {
            for (reg, v) in &mut inst.reads {
                *v = current[index(*reg)];
                debug_assert_ne!(*v, NONE, "{reg:?} read at {:#x}", inst.machine.offset);
            }
            for (reg, v) in &mut inst.writes {
                *v = new_value();
                current[index(*reg)] = *v;
            }
        }
        outs[b] = members(&live_out[b])
            .map(|reg| (reg, current[index(reg)]))
            .collect();
    }
    for block in &mut blocks {
        for phi in &mut block.phis {
            phi.args = block
                .preds
                .iter()
                .map(|&p| lookup(&outs[p], phi.reg))
                .collect();
            debug_assert!(!phi.args.contains(&NONE), "{phi:?}");
        }
    }
    remove_trivial_phis(&mut blocks, values);
    Ok(Program {
        wave64,
        vgprs,
        blocks,
        inputs,
    })
}

/// Placeholder before renaming.
const NONE: Value = Value(u32::MAX);
/// Scalar codes 0-254 (the machine's 0-127, parked scalars from [`PARKED`]), SCC, VGPRs 0-255.
const SCC_INDEX: usize = 255;
const REGS: usize = SCC_INDEX + 1 + 256;
type RegSet = [u64; REGS.div_ceil(64)];

fn index(reg: Reg) -> usize {
    match reg {
        Reg::S(c) => usize::from(c),
        Reg::Scc => SCC_INDEX,
        Reg::V(r) => SCC_INDEX + 1 + usize::from(r),
    }
}

fn reg_at(i: usize) -> Reg {
    match i {
        0..SCC_INDEX => Reg::S(i as u8),
        SCC_INDEX => Reg::Scc,
        _ => Reg::V((i - SCC_INDEX - 1) as u8),
    }
}

fn insert(set: &mut RegSet, reg: Reg) {
    let i = index(reg);
    set[i / 64] |= 1 << (i % 64);
}

fn contains(set: &RegSet, reg: Reg) -> bool {
    let i = index(reg);
    set[i / 64] >> (i % 64) & 1 != 0
}

/// In [`Reg`] order, which is also index order.
fn members(set: &RegSet) -> impl Iterator<Item = Reg> + '_ {
    let (mut word, mut bits) = (0, set[0]);
    std::iter::from_fn(move || {
        loop {
            if bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                return Some(reg_at(word * 64 + b));
            }
            word += 1;
            if word >= set.len() {
                return None;
            }
            bits = set[word];
        }
    })
}

/// `outs` is sorted by register, and holds every register live out.
fn lookup(outs: &[(Reg, Value)], reg: Reg) -> Value {
    outs.binary_search_by_key(&reg, |&(r, _)| r)
        .map_or(NONE, |i| outs[i].1)
}

pub(crate) fn reverse_postorder(blocks: &[Block]) -> Vec<usize> {
    let mut seen = vec![false; blocks.len()];
    let mut post = Vec::with_capacity(blocks.len());
    let mut stack = vec![(0, 0)];
    seen[0] = true;
    while let Some(top) = stack.last_mut() {
        let (b, i) = *top;
        top.1 += 1;
        match blocks[b].exit.successors().get(i) {
            Some(&s) if !seen[s] => {
                seen[s] = true;
                stack.push((s, 0));
            }
            Some(_) => {}
            None => {
                post.push(b);
                stack.pop();
            }
        }
    }
    post.reverse();
    post
}

/// Recomputes every block's predecessors from the exits.
fn link(blocks: &mut [Block]) {
    for block in blocks.iter_mut() {
        block.preds.clear();
    }
    for b in 0..blocks.len() {
        for s in blocks[b].exit.successors() {
            blocks[s].preds.push(b);
        }
    }
}

/// An edge to an earlier block in reverse postorder whose target does not
/// dominate its source, if any: there the control flow is irreducible.
/// `index` is each block's position in `order`.
pub(crate) fn irreducible_edge(
    blocks: &[Block],
    order: &[usize],
    index: &[usize],
) -> Option<(usize, usize)> {
    let &entry = order.first()?;
    let idom = idoms(blocks, order, index);
    for &b in order {
        for s in blocks[b].exit.successors() {
            if index[s] > index[b] {
                continue;
            }
            let mut d = b;
            while d != s && d != entry {
                d = idom[d];
            }
            if d != s {
                return Some((b, s));
            }
        }
    }
    None
}

/// Each block's immediate dominator (the entry's is itself, unreachable
/// blocks' `usize::MAX`); `order` is reverse postorder, `index` each
/// block's position in it.
pub(crate) fn idoms(blocks: &[Block], order: &[usize], index: &[usize]) -> Vec<usize> {
    let mut idom = vec![usize::MAX; blocks.len()];
    let Some(&entry) = order.first() else {
        return idom;
    };
    idom[entry] = entry;
    let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
        while a != b {
            while index[a] > index[b] {
                a = idom[a];
            }
            while index[b] > index[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let mut new = usize::MAX;
            for &q in blocks[b].preds.iter().filter(|&&q| idom[q] != usize::MAX) {
                new = if new == usize::MAX {
                    q
                } else {
                    intersect(&idom, q, new)
                };
            }
            if idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

/// Node splitting, before SSA. While a loop is entered at several blocks
/// (a compiler-rotated loop whose peeled first test jumps into its body),
/// the entry first in reverse postorder stays the header, and another
/// entry's outside predecessors move to a copy of everything that entry
/// reaches in the loop before the header. The copies run the same
/// instructions, so behaviour is unchanged.
fn split_irreducible(blocks: &mut Vec<Block>) -> Result<(), ShaderError> {
    let limit = 4 * blocks.len() + 64;
    loop {
        let order = reverse_postorder(blocks);
        let mut index = vec![usize::MAX; blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        let Some((from, _)) = irreducible_edge(blocks, &order, &index) else {
            return Ok(());
        };
        let found = multi_entry_loop(blocks, &vec![true; blocks.len()]);
        let Some((region, mut entries)) = found.filter(|_| blocks.len() < limit) else {
            return Err(ShaderError::Unsupported {
                offset: blocks[from].offset,
                what: "irreducible control flow",
            });
        };
        entries.sort_by_key(|&e| index[e]);
        let (header, entry) = (entries[0], entries[1]);

        // What `entry` reaches in the loop before the header, and its copies.
        let mut copy = vec![usize::MAX; blocks.len()];
        let mut copied = Vec::new();
        let mut stack = vec![entry];
        while let Some(b) = stack.pop() {
            if copy[b] != usize::MAX {
                continue;
            }
            copy[b] = blocks.len() + copied.len();
            copied.push(b);
            for s in blocks[b].exit.successors() {
                if region[s] && s != header {
                    stack.push(s);
                }
            }
        }
        let retarget = |exit: &mut Exit, to: &dyn Fn(usize) -> usize| match exit {
            Exit::Jump(s) => *s = to(*s),
            Exit::Branch { taken, not_taken } => {
                *taken = to(*taken);
                *not_taken = to(*not_taken);
            }
            Exit::End | Exit::Indirect => {}
        };
        for &b in &copied {
            let mut block = blocks[b].clone();
            retarget(&mut block.exit, &|s| {
                if copy[s] == usize::MAX { s } else { copy[s] }
            });
            blocks.push(block);
        }
        let outside: Vec<usize> = blocks[entry]
            .preds
            .iter()
            .copied()
            .filter(|&p| !region[p])
            .collect();
        for p in outside {
            retarget(&mut blocks[p].exit, &|s| {
                if s == entry { copy[entry] } else { s }
            });
        }
        link(blocks);
    }
}

/// A loop among the `inside` blocks entered at more than one block, with
/// its entries. Loops nested in a single-entry loop are searched with its
/// header removed, so one is found whenever the control flow is irreducible.
fn multi_entry_loop(blocks: &[Block], inside: &[bool]) -> Option<(Vec<bool>, Vec<usize>)> {
    let reach = |from: usize, forward: bool| {
        let mut seen = vec![false; blocks.len()];
        let mut stack = vec![from];
        while let Some(b) = stack.pop() {
            let next = if forward {
                blocks[b].exit.successors()
            } else {
                blocks[b].preds.clone()
            };
            for n in next {
                if inside[n] && !seen[n] {
                    seen[n] = true;
                    stack.push(n);
                }
            }
        }
        seen
    };
    let mut done = vec![false; blocks.len()];
    for v in (0..blocks.len()).filter(|&v| inside[v]) {
        if done[v] {
            continue;
        }
        // Blocks on a cycle through `v`; `v` itself only if there is one.
        let (ahead, behind) = (reach(v, true), reach(v, false));
        let region: Vec<bool> = ahead.iter().zip(&behind).map(|(a, b)| a & b).collect();
        if !region[v] {
            continue;
        }
        let members = (0..blocks.len()).filter(|&b| region[b]);
        for b in members.clone() {
            done[b] = true;
        }
        let entries: Vec<usize> = members
            .filter(|&b| blocks[b].preds.iter().any(|&p| !region[p]))
            .collect();
        match entries[..] {
            [] => {}
            [header] => {
                let mut nested = region;
                nested[header] = false;
                if let Some(found) = multi_entry_loop(blocks, &nested) {
                    return Some(found);
                }
            }
            _ => return Some((region, entries)),
        }
    }
    None
}

/// Registers live into and out of each block.
fn liveness(blocks: &[Block], order: &[usize]) -> (Vec<RegSet>, Vec<RegSet>) {
    let empty = [0; REGS.div_ceil(64)];
    let mut uses = vec![empty; blocks.len()];
    let mut defs = vec![empty; blocks.len()];
    for (b, block) in blocks.iter().enumerate() {
        for inst in &block.insts {
            for &(reg, _) in &inst.reads {
                if !contains(&defs[b], reg) {
                    insert(&mut uses[b], reg);
                }
            }
            for &(reg, _) in &inst.writes {
                insert(&mut defs[b], reg);
            }
        }
    }
    let mut live_in = vec![empty; blocks.len()];
    let mut live_out = vec![empty; blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().rev() {
            let mut out = empty;
            for s in blocks[b].exit.successors() {
                for (o, i) in out.iter_mut().zip(&live_in[s]) {
                    *o |= i;
                }
            }
            let mut inn = empty;
            for w in 0..inn.len() {
                inn[w] = uses[b][w] | out[w] & !defs[b][w];
            }
            if inn != live_in[b] || out != live_out[b] {
                (live_in[b], live_out[b]) = (inn, out);
                changed = true;
            }
        }
    }
    (live_in, live_out)
}

/// Phis are placed for every live register at every join; those whose
/// arguments are all one value (or the phi itself) are replaced by it.
fn remove_trivial_phis(blocks: &mut [Block], values: u32) {
    remove_trivial_phis_steps(blocks, values);
}

fn remove_trivial_phis_steps(blocks: &mut [Block], values: u32) -> usize {
    fn find(replaced: &mut [Value], v: Value, steps: &mut usize) -> Value {
        let mut root = v;
        while replaced[root.0 as usize] != root {
            *steps += 1;
            root = replaced[root.0 as usize];
        }
        let mut cur = v;
        while replaced[cur.0 as usize] != root {
            *steps += 1;
            let next = replaced[cur.0 as usize];
            replaced[cur.0 as usize] = root;
            cur = next;
        }
        root
    }

    let mut replaced: Vec<Value> = (0..values).map(Value).collect();
    let mut steps = 0usize;
    let mut changed = true;
    while changed {
        changed = false;
        for block in blocks.iter_mut() {
            block.phis.retain(|phi| {
                let mut only = None;
                for &a in &phi.args {
                    let a = find(&mut replaced, a, &mut steps);
                    if a == phi.value || Some(a) == only {
                        continue;
                    }
                    if only.is_some() {
                        return true;
                    }
                    only = Some(a);
                }
                let Some(v) = only else { return true };
                replaced[phi.value.0 as usize] = v;
                changed = true;
                false
            });
        }
    }
    for block in blocks {
        for phi in &mut block.phis {
            for a in &mut phi.args {
                *a = find(&mut replaced, *a, &mut steps);
            }
        }
        for inst in &mut block.insts {
            for (_, v) in &mut inst.reads {
                *v = find(&mut replaced, *v, &mut steps);
            }
        }
    }
    steps
}

/// Scheduling hints, performance counters and tracing: no effect on results.
const DROPPED: &[&str] = &[
    "s_nop",
    "s_waitcnt",
    "s_waitcnt_vscnt",
    "s_waitcnt_vmcnt",
    "s_waitcnt_expcnt",
    "s_waitcnt_lgkmcnt",
    "s_waitcnt_depctr",
    "s_wait_idle",
    "s_inst_prefetch",
    "s_clause",
    "s_setprio",
    "s_sleep",
    "s_ttracedata",
    "s_ttracedata_imm",
    "s_incperflevel",
    "s_decperflevel",
    "v_nop",
    "v_pipeflush",
    "v_clrexcp",
];

/// Registers read, registers written, each with a placeholder value the
/// SSA pass fills in.
type Effects = (Vec<(Reg, Value)>, Vec<(Reg, Value)>);

/// Registers an instruction reads and writes, one per dword, or `None` if
/// the IR drops it.
fn effects(
    inst: &Instruction,
    fields: &Fields,
    name: &'static str,
    lanes: u8,
    vgprs: u16,
    m0_max: Option<u8>,
) -> Result<Option<Effects>, ShaderError> {
    if DROPPED.contains(&name) {
        return Ok(None);
    }
    let unsupported = || ShaderError::Unsupported {
        offset: inst.offset,
        what: name,
    };
    let mask = |code: u8| (0..lanes).map(move |i| (Reg::S(code + i), NONE));
    let (mut r, mut w) = (Vec::new(), Vec::new());
    let regs = |op: &Operand, out: &mut Vec<(Reg, Value)>| {
        add_regs(op, lanes, out).map_err(|_| ShaderError::Isa {
            offset: inst.offset,
            reason: "register range out of bounds",
        })
    };
    let vector = !matches!(
        fields,
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
    );
    match fields {
        Fields::Sop { dst, src, .. } => {
            // s_movrels reads SGPR[S0 + M0]: M0 and every SGPR up to VCC, the emitter picking one
            if name.starts_with("s_movrels_") {
                r.push((Reg::S(M0), NONE));
                for c in 0..108 {
                    r.push((Reg::S(c), NONE));
                }
                if let Some(d) = dst {
                    regs(d, &mut w)?;
                }
                return Ok(Some((r, w)));
            }
            if name.starts_with("s_movrel")
                || name.starts_with("s_subvector_loop")
                || matches!(name, "s_call_b64" | "s_rfe_b64")
            {
                return Err(unsupported());
            }
            for s in src {
                regs(s, &mut r)?;
            }
            if let Some(d) = dst {
                regs(d, &mut w)?;
                // These change (or may keep) the destination's old value.
                if name.starts_with("s_bitset")
                    || name.starts_with("s_cmov")
                    || matches!(name, "s_addk_i32" | "s_mulk_i32")
                {
                    regs(d, &mut r)?;
                }
            }
            if matches!(name, "s_addc_u32" | "s_subb_u32" | "s_cmovk_i32")
                || name.starts_with("s_cselect_")
                || name.starts_with("s_cmov_")
            {
                r.push((Reg::Scc, NONE));
            }
            if name.contains("saveexec") || name.contains("wrexec") {
                r.extend(mask(EXEC));
                w.extend(mask(EXEC));
            }
            if writes_scc(inst.encoding, name) {
                w.push((Reg::Scc, NONE));
            }
        }
        Fields::Sopp { .. } => match name {
            "s_cbranch_scc0" | "s_cbranch_scc1" => r.push((Reg::Scc, NONE)),
            "s_cbranch_vccz" | "s_cbranch_vccnz" => r.extend(mask(VCC)),
            "s_cbranch_execz" | "s_cbranch_execnz" => r.extend(mask(EXEC)),
            "s_sendmsg" | "s_sendmsghalt" => r.push((Reg::S(M0), NONE)),
            "s_endpgm"
            | "s_endpgm_saved"
            | "s_endpgm_ordered_ps_done"
            | "s_code_end"
            | "s_branch"
            | "s_barrier"
            | "s_icache_inv"
            | "s_wakeup"
            | "s_round_mode"
            | "s_denorm_mode" => {}
            _ => return Err(unsupported()),
        },
        Fields::Smem {
            data,
            base,
            soffset,
            ..
        } => match name {
            "s_memtime" | "s_memrealtime" | "s_get_waveid_in_workgroup" => {
                regs(data.as_ref().ok_or_else(unsupported)?, &mut w)?;
            }
            "s_gl1_inv" | "s_dcache_inv" | "s_dcache_wb" => {}
            // address-translation prefetches: no register or memory effect
            "s_atc_probe" | "s_atc_probe_buffer" => {}
            _ if name.contains("_load_") || name.contains("_store_") => {
                regs(base, &mut r)?;
                regs(soffset, &mut r)?;
                let data = data.as_ref().ok_or_else(unsupported)?;
                regs(
                    data,
                    if name.contains("_load_") {
                        &mut w
                    } else {
                        &mut r
                    },
                )?;
            }
            _ => return Err(unsupported()),
        },
        Fields::Valu(v) => {
            let (src_indexed, dst_indexed) = match name {
                "v_movrels_b32" => (true, false),
                "v_movreld_b32" => (false, true),
                "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32" => (true, true),
                _ => (false, false),
            };
            // v[reg + M0] for any M0 that stays inside the program's VGPRs
            // (and below the proven bound).
            let indexed = |op: &Operand, out: &mut Vec<(Reg, Value)>| match *op {
                Operand::Vector { reg, .. } if u16::from(reg) < vgprs => {
                    let end =
                        m0_max.map_or(vgprs, |m| vgprs.min(u16::from(reg) + u16::from(m) + 1));
                    out.extend((u16::from(reg)..end).map(|r| (Reg::V(r as u8), NONE)));
                    Ok(())
                }
                _ => Err(ShaderError::Isa {
                    offset: inst.offset,
                    reason: "relative VGPR base outside the program's VGPRs",
                }),
            };
            for (i, s) in v.src.iter().enumerate() {
                if i == 0 && src_indexed {
                    indexed(s, &mut r)?;
                } else {
                    regs(s, &mut r)?;
                }
            }
            // GFX10 compares into EXEC write nothing else.
            if name.starts_with("v_cmpx") {
                w.extend(mask(EXEC));
            } else if let Some(d) = &v.dst {
                if dst_indexed {
                    indexed(d, &mut w)?;
                } else {
                    regs(d, &mut w)?;
                }
            }
            if let Some(c) = &v.carry {
                regs(c, &mut w)?;
            }
            match name {
                "v_swap_b32" => {
                    regs(&v.src[0], &mut w)?;
                    if let Some(d) = &v.dst {
                        regs(d, &mut r)?;
                    }
                }
                "v_swaprel_b32" => {
                    indexed(&v.src[0], &mut w)?;
                    if let Some(d) = &v.dst {
                        indexed(d, &mut r)?;
                    }
                }
                _ => {}
            }
            if name.starts_with("v_interp_") || src_indexed || dst_indexed {
                r.push((Reg::S(M0), NONE));
            }
        }
        Fields::Vintrp { dst, src, .. } => {
            regs(src, &mut r)?;
            r.push((Reg::S(M0), NONE));
            regs(dst, &mut w)?;
        }
        Fields::Ds {
            dst,
            addr,
            data,
            gds,
            ..
        } => {
            for o in addr.iter().chain(data) {
                regs(o, &mut r)?;
            }
            if let Some(d) = dst {
                regs(d, &mut w)?;
            }
            if *gds
                || name.starts_with("ds_gws")
                || name.contains("addtid")
                || matches!(name, "ds_ordered_count" | "ds_append" | "ds_consume")
            {
                r.push((Reg::S(M0), NONE));
            }
        }
        Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            offen,
            idxen,
            lds,
            cache,
            ..
        } => {
            if *offen || *idxen {
                regs(addr, &mut r)?;
            }
            regs(rsrc, &mut r)?;
            regs(soffset, &mut r)?;
            if *lds {
                r.push((Reg::S(M0), NONE));
            }
            if let Some(d) = data {
                if name.contains("_load_") {
                    if !lds {
                        regs(d, &mut w)?;
                    }
                } else if name.contains("_store_") {
                    regs(d, &mut r)?;
                } else if name.contains("_atomic_") {
                    regs(d, &mut r)?;
                    if cache.glc {
                        regs(&atomic_result(d, name), &mut w)?;
                    }
                } else {
                    return Err(unsupported());
                }
            }
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            cache,
            ..
        } => {
            for a in addr.iter().chain([rsrc]).chain(sampler) {
                regs(a, &mut r)?;
            }
            if name.contains("_store") {
                regs(data, &mut r)?;
            } else if name.contains("_atomic_") {
                regs(data, &mut r)?;
                if cache.glc {
                    regs(&atomic_result(data, name), &mut w)?;
                }
            } else {
                regs(data, &mut w)?;
            }
        }
        Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            ..
        } => {
            for o in [addr, data, saddr].into_iter().flatten() {
                regs(o, &mut r)?;
            }
            if let Some(d) = dst {
                regs(d, &mut w)?;
            }
        }
        Fields::Exp { src, .. } => {
            for s in src.iter().flatten() {
                regs(s, &mut r)?;
            }
        }
    }
    if vector {
        r.extend(mask(EXEC));
        // Lanes disabled in EXEC keep the old value.
        r.extend(w.iter().filter(|(w, _)| matches!(w, Reg::V(_))).cloned());
    }
    let mut seen = Vec::with_capacity(r.len());
    r.retain(|reg| {
        let new = !seen.contains(reg);
        seen.push(*reg);
        new
    });
    Ok(Some((r, w)))
}

/// Scalar ALU opcodes that set SCC (carry, overflow, comparison, or "result
/// is not zero").
fn writes_scc(encoding: gfx10::Encoding, name: &str) -> bool {
    use gfx10::Encoding::*;
    match encoding {
        Sopc => true,
        Sopk => name.starts_with("s_cmpk_") || name == "s_addk_i32",
        _ => {
            let stem = name.split('_').nth(1).unwrap_or("");
            name.contains("saveexec")
                || name.contains("wrexec")
                || matches!(
                    stem,
                    "add"
                        | "sub"
                        | "addc"
                        | "subb"
                        | "min"
                        | "max"
                        | "and"
                        | "or"
                        | "xor"
                        | "andn2"
                        | "orn2"
                        | "nand"
                        | "nor"
                        | "xnor"
                        | "lshl"
                        | "lshr"
                        | "ashr"
                        | "bfe"
                        | "absdiff"
                        | "lshl1"
                        | "lshl2"
                        | "lshl3"
                        | "lshl4"
                        | "not"
                        | "wqm"
                        | "bcnt0"
                        | "bcnt1"
                        | "quadmask"
                        | "abs"
                )
        }
    }
}

/// What an atomic with `glc` returns: the old value (for compare-and-swap,
/// half the data operand).
fn atomic_result(data: &Operand, name: &str) -> Operand {
    match *data {
        Operand::Vector { reg, dwords } if name.contains("cmpswap") => Operand::Vector {
            reg,
            dwords: dwords / 2,
        },
        op => op,
    }
}

/// Appends the register dwords an operand names; reading `vccz`, `execz`,
/// `scc` or `lds_direct` reads the register behind it.
/// RDNA2SPIRV_LANE_SLOTS=1 keeps parked scalars in their VGPR lanes (the emitter's lane slots) instead of
/// `unspill`'s scalar moves: the old translation, for comparing the two.
fn lane_slots_kept() -> bool {
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| std::env::var("RDNA2SPIRV_LANE_SLOTS").is_ok_and(|v| v == "1"))
}

/// Scalar registers the compiler parked in lanes of a VGPR, as scalar moves (larp-shader's pass of the same name).
///
/// When it runs out of SGPRs the console compiler saves one in a lane of a spare VGPR (`v_writelane_b32 vN, sX, K`)
/// and takes it back later (`v_readlane_b32 sX, vN, K`). A VGPR whose every use in the program is one of those two
/// forms with a constant lane is such a store: lane K of it is a scalar register by another name. Each (VGPR, lane)
/// gets a register code the program does not use (the trap temporaries first, then SGPRs it never names, then codes
/// from [`PARKED`] up, which no machine word can hold), and the save and the restore become `s_mov_b32` to and from
/// it. Returns those moves (index in `list`, destination code, source code) in order, for `build_bounded` to put the
/// codes into the decoded fields. They are then copies for every later stage: a parked descriptor is traced to its
/// load, and nothing is left of a cross-lane operation, which a console wave run as host lanes could not do where not
/// every lane runs (the emitter's lane slots fell back to a subgroup broadcast there: the ped resolve shaders'
/// `v_readlane_b32 s52, v142, 8`).
/// A register pair parked in two neighbouring lanes (a lane mask, a 64-bit address) moves as a pair (`s_mov_b64`)
/// when every save and every restore of the two lanes come together, so a parked lane mask comes back as the mask it
/// is; otherwise its halves come back as two scalars.
fn unspill(
    list: &mut [gfx10::Instruction],
    leaders: &[usize],
    wave64: bool,
    lanes: u8,
    vgprs: u16,
    m0_max: &HashMap<usize, u8>,
) -> Vec<(usize, u8, u8)> {
    /// `v_writelane_b32 vN, sX, K` / `v_readlane_b32 sX, vN, K`: (save, N, X, K).
    fn parked(inst: &gfx10::Instruction, fields: &Fields) -> Option<(bool, u8, u8, u32)> {
        let Fields::Valu(v) = fields else { return None };
        if v.abs != 0 || v.neg != 0 || v.opsel != 0 || v.clamp || v.omod != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return None;
        }
        let lane = |op: &Operand| match *op {
            Operand::Const(c @ 128..=191) => Some(u32::from(c) - 128),
            _ => None,
        };
        // Any machine scalar but the trap temporaries (the parked scalars' first codes) and null: the ped resolve
        // programs park VCC and s105 in the lanes their descriptors use (larp takes s0-s104 only, which left those
        // VGPRs, and so every scalar parked in them, to the lane slots)
        let scalar = |code: u8| code <= 107 || code == M0 || code == EXEC || code == EXEC + 1;
        match (inst.name()?, v.dst?, v.src.as_slice()) {
            ("v_writelane_b32", Operand::Vector { reg, .. }, [Operand::Scalar { code, .. }, k]) if scalar(*code) => {
                Some((true, reg, *code, lane(k)?))
            }
            ("v_readlane_b32", Operand::Scalar { code, .. }, [Operand::Vector { reg, .. }, k]) if scalar(code) => {
                Some((false, *reg, code, lane(k)?))
            }
            _ => None,
        }
    }
    if !list.iter().any(|inst| matches!(inst.name(), Some("v_writelane_b32" | "v_readlane_b32"))) {
        return Vec::new();
    }
    // VGPRs used other than by parking, the scalar codes the program uses, and per instruction the scalar codes it
    // writes and reads.
    let mut other = [false; 256];
    let mut used = [false; 128];
    let mut parks: Vec<Option<(bool, u8, u8, u32)>> = Vec::with_capacity(list.len());
    let mut written: Vec<Vec<u8>> = Vec::with_capacity(list.len());
    let mut read: Vec<Vec<u8>> = Vec::with_capacity(list.len());
    for inst in list.iter() {
        let Some(name) = inst.name() else { return Vec::new() };
        let fields = inst.fields(wave64);
        let park = parked(inst, &fields);
        let Ok(effects) = effects(inst, &fields, name, lanes, vgprs, m0_max.get(&inst.offset).copied()) else {
            return Vec::new();
        };
        let mut codes = Vec::new();
        let mut from = Vec::new();
        if let Some((reads, writes)) = effects {
            for &(reg, _) in &writes {
                if let Reg::S(c) = reg {
                    codes.push(c);
                }
            }
            for &(reg, _) in &reads {
                if let Reg::S(c) = reg {
                    from.push(c);
                }
            }
            // An M0-relative read (`v_movrels_b32`) names every VGPR from its base up; the compiler indexes a small
            // array with it, never the lanes it parks scalars in, so it does not make those VGPRs ordinary ones
            // (relative writes still do).
            let relative = name == "v_movrels_b32";
            let n_reads = reads.len();
            for (k, (reg, _)) in reads.into_iter().chain(writes).enumerate() {
                if relative && k < n_reads && matches!(reg, Reg::V(_)) {
                    continue;
                }
                match reg {
                    Reg::S(c) if c < 128 => used[usize::from(c)] = true,
                    Reg::S(_) => {}
                    Reg::V(r) if park.is_some_and(|p| p.1 == r) => {}  // the store's own save or restore
                    Reg::V(r) => other[usize::from(r)] = true,
                    Reg::Scc => {}
                }
            }
        }
        parks.push(park);
        written.push(codes);
        read.push(from);
    }
    for park in parks.iter_mut() {
        if park.is_some_and(|p| other[usize::from(p.1)]) {
            *park = None;
        }
    }
    if parks.iter().all(Option::is_none) {
        return Vec::new();
    }
    let leader = |i: usize| leaders.binary_search(&list[i].offset).is_ok();
    // Lane pairs (register, lower lane) that always move together: each save of the lower lane is followed, in the
    // same block and before its register changes, by the save of the next register into the next lane; each restore
    // of the lower lane is followed by the restore of the next lane into the next register. The second save may come
    // any number of instructions after the first (the compiler puts loads and constants between the two). Only
    // wave64 programs have pairs: a wave32 mask is one dword, and a pair move of it with its neighbour would hide it.
    let mut slots: Vec<(u8, u32)> = parks.iter().flatten().map(|p| (p.1, p.3)).collect();
    slots.sort_unstable();
    slots.dedup();
    // instruction -> the instruction that completes its pair
    let partner = |i: usize| -> Option<usize> {
        let (save, reg, code, lane) = parks[i]?;
        let mut j = i + 1;
        while j < list.len() && !leader(j) {
            if parks[j] == Some((save, reg, code + 1, lane + 1)) {
                return Some(j);
            }
            let clash = if save {
                parks[j].is_some_and(|p| p.1 == reg && (p.3 == lane || p.3 == lane + 1))
            } else {
                // the pair is restored at the first: nothing between may read the second register or save into
                // the lanes
                parks[j].is_some_and(|p| p.0 && p.1 == reg && (p.3 == lane || p.3 == lane + 1))
                    || read[j].contains(&(code + 1))
            };
            if clash || written[j].contains(&code) || written[j].contains(&(code + 1)) {
                return None;
            }
            j += 1;
        }
        None
    };
    let mut pairs: Vec<(u8, u32)> = Vec::new();
    for &(reg, lane) in &slots {
        if !wave64 || pairs.iter().any(|&(r, l)| r == reg && l + 1 == lane) || !slots.contains(&(reg, lane + 1)) {
            continue;
        }
        let lower: Vec<usize> =
            (0..list.len()).filter(|&i| parks[i].is_some_and(|p| (p.1, p.3) == (reg, lane))).collect();
        let upper = parks.iter().flatten().filter(|p| (p.1, p.3) == (reg, lane + 1)).count();
        let partners: Vec<Option<usize>> = lower.iter().map(|&i| partner(i)).collect();
        let mut distinct: Vec<usize> = partners.iter().flatten().copied().collect();
        distinct.sort_unstable();
        distinct.dedup();
        if partners.iter().all(Option::is_some) && distinct.len() == lower.len() && upper == lower.len() {
            pairs.push((reg, lane));
        }
    }
    // Codes for the parked scalars: the trap temporaries (108..=123), then user SGPRs the program never names, from
    // the top, then the codes past the machine's (PARKED..PARKED_END, which the emitter's own values stay clear of). A
    // material resolve program parks up to 63 scalars and leaves about 20 machine codes unused.
    let past = usize::from(PARKED);
    let end = usize::from(PARKED_END);
    let mut free = [false; 256];
    for c in (0..105).chain(108..=123) {
        free[c] = !used[c];
    }
    free[past..end].fill(true);
    let mut codes: Vec<((u8, u32), u8)> = Vec::new();
    for &(reg, lane) in &pairs {
        let at = (108..123).chain((0..104).rev()).chain(past..end - 1).find(|&c| free[c] && free[c + 1]);
        // Not enough spare codes: leave the program as it is.
        let Some(c) = at else { return Vec::new() };
        (free[c], free[c + 1]) = (false, false);
        codes.push(((reg, lane), c as u8));
        codes.push(((reg, lane + 1), c as u8 + 1));
    }
    for &slot in &slots {
        if codes.iter().any(|c| c.0 == slot) {
            continue;
        }
        let Some(c) = (108..=123).chain((0..105).rev()).chain(past..end).find(|&c| free[c]) else {
            return Vec::new();
        };
        free[c] = false;
        codes.push((slot, c as u8));
    }
    let code_of = |reg: u8, lane: u32| codes.iter().find(|c| c.0 == (reg, lane)).map(|c| c.1);
    // `s_mov_b32` / `s_mov_b64 dst, src` (SOP1, opcodes 3 and 4); `s_nop`. A code from PARKED up does not fit the
    // word: s0 stands in for it there, and build_bounded puts the real code into the decoded fields.
    let field = |code: u8| if code < PARKED { u32::from(code) } else { 0 };
    let mov = |wide: bool, dst: u8, src: u8| 0xBE80_0000 | field(dst) << 16 | (3 + u32::from(wide)) << 8 | field(src);
    const NOP: u32 = 0xBF80_0000;
    let mut edits: Vec<(usize, Option<(bool, u8, u8)>)> = Vec::new();
    for i in 0..list.len() {
        let Some((save, reg, code, lane)) = parks[i] else { continue };
        let Some(slot) = code_of(reg, lane) else { return Vec::new() };
        if pairs.contains(&(reg, lane)) {
            let Some(j) = partner(i) else { return Vec::new() };
            // A save moves the pair where its second half is saved; a restore where its first half is restored.
            let (at, gone) = if save { (j, i) } else { (i, j) };
            let (dst, src) = if save { (slot, code) } else { (code, slot) };
            edits.push((at, Some((true, dst, src))));
            edits.push((gone, None));
        } else if lane > 0 && pairs.contains(&(reg, lane - 1)) {
            // the upper half of a pair: moved with the lower
        } else {
            let (dst, src) = if save { (slot, code) } else { (code, slot) };
            edits.push((i, Some((false, dst, src))));
        }
    }
    let mut moves = Vec::new();
    for (i, edit) in edits {
        let offset = list[i].offset;
        match edit {
            Some((wide, dst, src)) => {
                list[i] = gfx10::Instruction::rewritten(offset, gfx10::Encoding::Sop1, 3 + u16::from(wide),
                                                        vec![mov(wide, dst, src)]);
                moves.push((i, dst, src));
            }
            None => list[i] = gfx10::Instruction::rewritten(offset, gfx10::Encoding::Sopp, 0, vec![NOP]),
        }
    }
    moves.sort_unstable();
    moves
}

/// The scalar operands of decoded fields, (destinations, sources), for renaming. An SMEM load's data is its
/// destination (the scalar stores have no other scalar operand to confuse it with).
fn scalar_operands(fields: &mut Fields) -> (Vec<&mut Operand>, Vec<&mut Operand>) {
    let (mut dst, mut src): (Vec<&mut Operand>, Vec<&mut Operand>) = (Vec::new(), Vec::new());
    match fields {
        Fields::Sop { dst: d, src: s, .. } => {
            dst.extend(d.iter_mut());
            src.extend(s.iter_mut());
        }
        Fields::Smem { data, base, soffset, .. } => {
            dst.extend(data.iter_mut());
            src.push(base);
            src.push(soffset);
        }
        Fields::Valu(v) => {
            dst.extend(v.dst.iter_mut());
            dst.extend(v.carry.iter_mut());
            src.extend(v.src.iter_mut());
        }
        Fields::Buffer { rsrc, soffset, .. } => {
            src.push(rsrc);
            src.push(soffset);
        }
        Fields::Image { rsrc, sampler, .. } => {
            src.push(rsrc);
            src.extend(sampler.iter_mut());
        }
        Fields::Flat { saddr, .. } => src.extend(saddr.iter_mut()),
        _ => {}
    }
    dst.retain(|op| matches!(op, Operand::Scalar { .. }));
    src.retain(|op| matches!(op, Operand::Scalar { .. }));
    (dst, src)
}

/// A waterfall instruction's renames, (machine code, per-lane code) per range: its sources' and its destinations'
/// apart, as one range may be read and written with different per-lane codes (`s_load_dwordx4 s[16:19], s[16:17]`).
#[derive(Debug, Clone, Default)]
struct LaneRenames {
    src: Vec<(u8, u8)>,
    dst: Vec<(u8, u8)>,
}

/// Renames the scalar operands of `fields` (each range by its first code; `waterfalls` gives ranges consecutive
/// per-lane codes).
fn rename_scalars(fields: &mut Fields, map: &LaneRenames) {
    let (dst, src) = scalar_operands(fields);
    for (ops, m) in [(dst, &map.dst), (src, &map.src)] {
        for op in ops {
            if let Operand::Scalar { code, .. } = op
                && let Some(&(_, to)) = m.iter().find(|r| r.0 == *code)
            {
                *code = to;
            }
        }
    }
}

/// Waterfall loops made one pass with each lane's own value. The console compiler reads a value that differs between
/// lanes (a descriptor index) into a scalar with `v_readfirstlane_b32`, narrows EXEC to the lanes that hold the same
/// value (`v_cmpx_eq`), runs the access, removes those lanes (`s_andn2_wrexec`) and loops while any remain
/// (`s_cbranch_scc1`). Translated literally the loop needs every lane to take part in each round's ballot and
/// broadcast, which SPIR-V does not promise once lanes leave it (and EXEC is per lane here); larp-shader makes the same
/// loops one pass (resource.rs `Waterfall`). Here: the compare, the loop's branch become `s_nop`, the remaining-lanes
/// update `s_and rR, rR, 0` (the value and SCC of the console's last round), and the `v_readfirstlane_b32` result and
/// every scalar computed from it in the loop take per-lane codes ([`LANE_SCALARS`]): each lane reads its own index and
/// loads its own descriptor. Returns, per instruction index, the (machine code, per-lane code) renames of its scalar
/// operands. A loop with anything else in it (other control flow, other EXEC writes, lane spills, a scalar computed
/// from both kinds) is left alone.
fn waterfalls(
    list: &mut [gfx10::Instruction],
    len: usize,
    wave64: bool,
    lanes: u8,
    vgprs: u16,
    m0_max: &HashMap<usize, u8>,
) -> Vec<(usize, LaneRenames)> {
    const NOP: u32 = 0xBF80_0000;
    // RDNA2SPIRV_NO_WATERFALLS=1: the loops as they are, for comparison
    if std::env::var_os("RDNA2SPIRV_NO_WATERFALLS").is_some() {
        return Vec::new();
    }
    let names: Vec<&str> = list.iter().map(|i| i.name().unwrap_or("")).collect();
    let wrexec = if wave64 { "s_andn2_wrexec_b64" } else { "s_andn2_wrexec_b32" };
    let debug = std::env::var_os("RDNA2SPIRV_WATERFALL_DEBUG").is_some();
    let mut out: Vec<(usize, LaneRenames)> = Vec::new();
    let mut nops: Vec<usize> = Vec::new();
    let mut ands: Vec<(usize, u8)> = Vec::new();
    'loops: for b in 1..list.len() {
        if names[b] != "s_cbranch_scc1" || names[b - 1] != wrexec {
            continue;
        }
        let w = b - 1;
        let Ok(Flow::Branch(target)) = gfx10::control(&list[b], len, |_| None) else { continue };
        let Ok(h) = list.binary_search_by_key(&target, |i| i.offset) else { continue };
        if h >= w {
            continue;
        }
        let Fields::Sop { dst: Some(Operand::Scalar { code: rem, .. }), src, .. } = list[w].fields(wave64) else {
            continue;
        };
        if !matches!(src.first(), Some(Operand::Scalar { code, .. }) if *code == rem) {
            continue;
        }
        // The body: straight-line, no lane spills, EXEC written only by the compares of v_readfirstlane results
        let mut effects_of = Vec::new();
        for i in h..w {
            let f = list[i].fields(wave64);
            let Ok(flow) = gfx10::control(&list[i], len, |_| None) else { continue 'loops };
            if flow != Flow::Next || matches!(names[i], "v_writelane_b32" | "v_readlane_b32") {
                continue 'loops;
            }
            let Ok(Some(e)) = effects(&list[i], &f, names[i], lanes, vgprs, m0_max.get(&list[i].offset).copied())
            else {
                effects_of.push((f, Vec::new(), Vec::new()));
                continue;
            };
            effects_of.push((f, e.0, e.1));
        }
        let fx = |i: usize| &effects_of[i - h];
        // v_readfirstlane_b32 sX, vI and the compare of the two that follows: (read, compare, X, I)
        let mut pairs: Vec<(usize, usize, u8, u8)> = Vec::new();
        for i in h..w {
            if names[i] != "v_readfirstlane_b32" {
                continue;
            }
            let Fields::Valu(v) = &fx(i).0 else { continue 'loops };
            let (Some(Operand::Scalar { code: x, .. }), Some(Operand::Vector { reg: vi, .. })) = (v.dst, v.src.first())
            else {
                continue 'loops;
            };
            let vi = *vi;
            let Some(c) = (i + 1..w).find(|&j| names[j].starts_with("v_cmpx_")) else { continue 'loops };
            let Fields::Valu(cv) = &fx(c).0 else { continue 'loops };
            let ops: Vec<&Operand> = cv.src.iter().collect();
            let compares = matches!(names[c], "v_cmpx_eq_u32" | "v_cmpx_eq_i32")
                && ops.len() == 2
                && ops.iter().any(|o| matches!(o, Operand::Scalar { code, dwords: 1 } if *code == x))
                && ops.iter().any(|o| matches!(o, Operand::Vector { reg, dwords: 1 } if *reg == vi));
            // nothing between changes either
            let touched = (i + 1..c).any(|j| fx(j).2.iter().any(|(r, _)| *r == Reg::S(x) || *r == Reg::V(vi)));
            if !compares || touched || cv.abs != 0 || cv.neg != 0 || cv.sdwa.is_some() || cv.dpp.is_some() {
                continue 'loops;
            }
            pairs.push((i, c, x, vi));
        }
        if pairs.is_empty() {
            continue;
        }
        let exec = |r: &Reg| matches!(r, Reg::S(c) if *c == EXEC || *c == EXEC + 1);
        for i in h..w {
            if fx(i).2.iter().any(|(r, _)| exec(r)) && !pairs.iter().any(|p| p.1 == i) {
                continue 'loops;
            }
        }
        // The per-lane scalars: machine code -> per-lane code, through the body in order
        let mut lane: HashMap<u8, u8> = HashMap::default();
        let mut scc = false;
        let mut next = LANE_SCALARS;
        let mut renames: Vec<(usize, LaneRenames)> = Vec::new();
        for i in h..w {
            if pairs.iter().any(|p| p.1 == i) {
                continue;
            }
            if let Some(p) = pairs.iter().find(|p| p.0 == i) {
                if next >= LANE_SCALARS_END {
                    if debug {
                        eprintln!("waterfall at {:#x}: out of per-lane codes", list[h].offset);
                    }
                    continue 'loops;
                }
                let to = *lane.entry(p.2).or_insert_with(|| {
                    next += 1;
                    next - 1
                });
                renames.push((i, LaneRenames { src: Vec::new(), dst: vec![(p.2, to)] }));
                continue;
            }
            let (fields, reads, writes) = fx(i);
            let tainted_read = reads.iter().any(|(r, _)| match r {
                Reg::S(c) => lane.contains_key(c),
                Reg::Scc => scc,
                _ => false,
            });
            if !tainted_read {
                for (r, _) in writes {
                    match r {
                        Reg::S(c) => {
                            lane.remove(c);
                        }
                        Reg::Scc => scc = false,
                        _ => {}
                    }
                }
                continue;
            }
            // Scalars of both kinds under one code, or a per-lane value into EXEC, VCC or M0: leave the loop
            let mut map = LaneRenames::default();
            let mut fields = fields.clone();
            let (dst_ops, src_ops) = scalar_operands(&mut fields);
            let mut dst_codes: Vec<u8> = Vec::new();
            for (r, _) in writes {
                match r {
                    Reg::S(c) if *c >= VCC => continue 'loops,
                    Reg::S(c) => dst_codes.push(*c),
                    _ => {}
                }
            }
            for (r, _) in reads {
                if let Reg::S(c) = r
                    && !lane.contains_key(c)
                    && dst_codes.contains(c)
                {
                    continue 'loops;
                }
            }
            // sources: every dword of a range per lane, in consecutive codes, or none
            for op in &src_ops {
                let Operand::Scalar { code, dwords } = **op else { continue };
                let mapped: Vec<Option<u8>> = (code..code + dwords).map(|c| lane.get(&c).copied()).collect();
                if mapped.iter().all(Option::is_none) {
                    continue;
                }
                let Some(first) = mapped[0] else { continue 'loops };
                if mapped.iter().enumerate().any(|(k, m)| *m != Some(first + k as u8)) {
                    continue 'loops;
                }
                map.src.push((code, first));
            }
            // destinations: kept codes when the range already has them, consecutive new ones otherwise
            for op in &dst_ops {
                let Operand::Scalar { code, dwords } = **op else { continue };
                if code >= VCC {
                    continue 'loops;
                }
                let kept: Vec<Option<u8>> = (code..code + dwords).map(|c| lane.get(&c).copied()).collect();
                let first = match kept[0] {
                    Some(f) if kept.iter().enumerate().all(|(k, m)| *m == Some(f + k as u8)) => f,
                    _ => {
                        if next + dwords > LANE_SCALARS_END {
                            if debug {
                                eprintln!("waterfall at {:#x}: out of per-lane codes", list[h].offset);
                            }
                            continue 'loops;
                        }
                        next += dwords;
                        next - dwords
                    }
                };
                for k in 0..dwords {
                    lane.insert(code + k, first + k);
                }
                map.dst.push((code, first));
            }
            scc = writes.iter().any(|(r, _)| *r == Reg::Scc);
            renames.push((i, map));
        }
        // Flat, global and scratch accesses through a per-lane address: not met yet, left as they are
        if renames.iter().any(|r| names[r.0].starts_with("global_") || names[r.0].starts_with("flat_")
            || names[r.0].starts_with("scratch_"))
        {
            continue;
        }
        if debug {
            let users: Vec<&str> = renames.iter().map(|r| names[r.0]).collect();
            eprintln!("waterfall at {:#x}..{:#x}: {} compare(s), per-lane: {users:?}", list[h].offset,
                      list[b].offset, pairs.len());
        }
        for p in &pairs {
            nops.push(p.1);
        }
        nops.push(b);
        ands.push((w, rem));
        out.extend(renames);
    }
    for i in nops {
        list[i] = gfx10::Instruction::rewritten(list[i].offset, gfx10::Encoding::Sopp, 0, vec![NOP]);
    }
    for (i, rem) in ands {
        // s_and_b32/b64 rem, rem, 0 (SOP2 0x0e/0x0f): rem and SCC as the console's last round leaves them
        let op = 0x0e + u32::from(wave64);
        let word = 0x8000_0000 | op << 23 | u32::from(rem) << 16 | 0x80 << 8 | u32::from(rem);
        list[i] = gfx10::Instruction::rewritten(list[i].offset, gfx10::Encoding::Sop2, op as u16, vec![word]);
    }
    out.sort_unstable_by_key(|r| r.0);
    out
}

fn add_regs(op: &Operand, lanes: u8, out: &mut Vec<(Reg, Value)>) -> Result<(), ()> {
    match *op {
        Operand::Scalar { code, .. } if code == gfx10::NULL => {}
        Operand::Scalar { code, dwords } => {
            // Machine codes end at 127; codes from PARKED up are parked scalars (`unspill`),
            // which only its moves name
            let end = u16::from(code) + u16::from(dwords);
            if end > SCC_INDEX as u16 {
                return Err(());
            }
            out.extend((code..end as u8).map(|c| (Reg::S(c), NONE)));
        }
        Operand::Vector { reg, dwords } => {
            if u16::from(reg) + u16::from(dwords) > 256 {
                return Err(());
            }
            out.extend((0..dwords).map(|i| (Reg::V(reg + i), NONE)));
        }
        Operand::Const(251) => out.extend((0..lanes).map(|i| (Reg::S(VCC + i), NONE))),
        Operand::Const(252) => out.extend((0..lanes).map(|i| (Reg::S(EXEC + i), NONE))),
        Operand::Const(253) => out.push((Reg::Scc, NONE)),
        Operand::Const(254) => out.push((Reg::S(M0), NONE)),
        Operand::Const(_) | Operand::Literal(_) | Operand::Attr { .. } => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn build_words(words: &[u32], wave64: bool) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        build(&code, wave64, 256).unwrap()
    }

    fn input(p: &Program, reg: Reg) -> Value {
        p.inputs.iter().find(|i| i.0 == reg).expect("input").1
    }

    #[test]
    fn joins_get_phis_only_where_values_differ() {
        let code = [
            0xBF06_0100, // s_cmp_eq_u32 s0, s1
            0xBF85_0001, // s_cbranch_scc1 -> 12
            0xBE82_0380, // s_mov_b32 s2, 0
            0x7E00_0202, // 12: v_mov_b32 v0, s2
            0x7E02_0200, // v_mov_b32 v1, s0
            S_ENDPGM,
        ];
        for wave64 in [false, true] {
            let p = build_words(&code, wave64);
            let [b0, b1, b2] = &p.blocks[..] else {
                panic!("{:?}", p.blocks)
            };
            assert_eq!(
                b0.exit,
                Exit::Branch {
                    taken: 2,
                    not_taken: 1
                }
            );
            assert_eq!(b1.exit, Exit::Jump(2));
            assert_eq!(b2.preds, [0, 1]);
            assert_eq!(b0.insts[1].read(Reg::Scc), b0.insts[0].write(Reg::Scc));

            // s2 differs per path; s0, EXEC, v0 and v1 do not.
            let [phi] = &b2.phis[..] else {
                panic!("{:?}", b2.phis)
            };
            assert_eq!(phi.reg, Reg::S(2));
            assert_eq!(
                phi.args,
                [input(&p, Reg::S(2)), b1.insts[0].write(Reg::S(2)).unwrap()]
            );
            let [mov0, mov1, end] = &b2.insts[..] else {
                panic!()
            };
            assert_eq!(mov0.read(Reg::S(2)), Some(phi.value));
            assert_eq!(mov1.read(Reg::S(0)), Some(input(&p, Reg::S(0))));
            // The old v1 is read: lanes outside EXEC keep it.
            assert_eq!(mov1.read(Reg::V(1)), Some(input(&p, Reg::V(1))));
            assert_eq!(mov1.read(Reg::S(EXEC)), Some(input(&p, Reg::S(EXEC))));
            assert_eq!(mov1.read(Reg::S(EXEC + 1)).is_some(), wave64);
            assert_eq!((end.name(), b2.exit), ("s_endpgm", Exit::End));
        }
    }

    #[test]
    fn in_place_scalar_ops_read_their_destination() {
        let p = build_words(
            &[
                0xBE8D_1D94, // s_bitset1_b32 s13, 20
                0xB78E_0010, // s_addk_i32 s14, 0x10
                0xBE8F_0380, // s_mov_b32 s15, 0
                S_ENDPGM,
            ],
            false,
        );
        let [bitset, addk, mov, _] = &p.blocks[0].insts[..] else {
            panic!("{:?}", p.blocks[0].insts)
        };
        assert_eq!(bitset.read(Reg::S(13)), Some(input(&p, Reg::S(13))));
        assert_eq!(addk.read(Reg::S(14)), Some(input(&p, Reg::S(14))));
        assert_eq!(mov.read(Reg::S(15)), None);
    }

    #[test]
    fn loops_carry_values_through_phis() {
        let p = build_words(
            &[
                0xBE80_0380, // s_mov_b32 s0, 0
                0x8000_8100, // 4: s_add_u32 s0, s0, 1
                0xBF07_8400, // s_cmp_lg_u32 s0, 4
                0xBF85_FFFD, // s_cbranch_scc1 -> 4
                S_ENDPGM,
            ],
            true,
        );
        assert!(p.inputs.is_empty(), "{:?}", p.inputs);
        let [b0, b1, b2] = &p.blocks[..] else {
            panic!()
        };
        assert_eq!(b1.preds, [0, 1]);
        assert_eq!(
            b1.exit,
            Exit::Branch {
                taken: 1,
                not_taken: 2
            }
        );
        let [phi] = &b1.phis[..] else {
            panic!("{:?}", b1.phis)
        };
        let add = &b1.insts[0];
        assert_eq!(phi.reg, Reg::S(0));
        assert_eq!(
            phi.args,
            [
                b0.insts[0].write(Reg::S(0)).unwrap(),
                add.write(Reg::S(0)).unwrap()
            ]
        );
        assert_eq!(add.read(Reg::S(0)), Some(phi.value));
        assert_eq!(b1.insts[1].read(Reg::S(0)), add.write(Reg::S(0)));
        assert_eq!(b2.insts[0].name(), "s_endpgm");
    }

    #[test]
    fn drops_scheduling_and_follows_far_jumps() {
        let p = build_words(
            &[
                0xBF80_0000, // s_nop 0
                0xBE88_1F00, // s_getpc_b64 s[8:9]
                0x8008_FF08,
                20,          // s_add_u32 s8, s8, 20  -> 8 + 20 = 28
                0x8209_8009, // s_addc_u32 s9, s9, 0
                0xBE80_2008, // s_setpc_b64 s[8:9]
                0xFFFF_FFFF, // not code
                S_ENDPGM,
            ],
            false,
        );
        let names: Vec<_> = p.blocks[0].insts.iter().map(Inst::name).collect();
        assert_eq!(
            names,
            ["s_getpc_b64", "s_add_u32", "s_addc_u32", "s_setpc_b64"]
        );
        assert_eq!(p.blocks[0].exit, Exit::Jump(1));
        assert_eq!(p.blocks[1].offset, 28);
        // s_addc_u32 reads the carry s_add_u32 left in SCC.
        let i = &p.blocks[0].insts;
        assert_eq!(i[2].read(Reg::Scc), i[1].write(Reg::Scc));
    }

    #[test]
    fn reports_what_it_cannot_express() {
        let code: Vec<u8> = [0xBE80_3001_u32, S_ENDPGM] // s_movreld_b32 s0, s1
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        assert_eq!(
            build(&code, false, 256),
            Err(ShaderError::Unsupported {
                offset: 0,
                what: "s_movreld_b32"
            })
        );
    }

    #[test]
    fn relative_vgpr_access_spans_up_to_the_vgpr_count() {
        let code: Vec<u8> = [
            0x7E04_8501_u32, // v_movreld_b32 v2, v1: v[2 + m0] = v1
            0x7E00_8704,     // v_movrels_b32 v0, v4: v0 = v[4 + m0]
            S_ENDPGM,
        ]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
        let p = build(&code, false, 6).unwrap();
        let [movreld, movrels, _] = &p.blocks[0].insts[..] else {
            panic!()
        };
        let vgprs = |regs: &[(Reg, Value)]| -> Vec<u8> {
            regs.iter()
                .filter_map(|r| match r.0 {
                    Reg::V(v) => Some(v),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(vgprs(&movreld.writes), [2, 3, 4, 5]);
        // v1 is the source; v2-v5 are read for the lanes and indices not written.
        assert_eq!(vgprs(&movreld.reads), [1, 2, 3, 4, 5]);
        assert!(movreld.read(Reg::S(M0)).is_some());
        assert_eq!(vgprs(&movrels.writes), [0]);
        assert_eq!(vgprs(&movrels.reads), [4, 5, 0]);
        assert_eq!(movrels.read(Reg::V(4)), movreld.write(Reg::V(4)));
        assert!(build(&code, false, 4).is_err(), "v4 is past 4 VGPRs");
    }

    const fn s_branch(simm16: i16) -> u32 {
        0xBF82_0000 | simm16 as u16 as u32
    }

    const fn s_cbranch_scc1(simm16: i16) -> u32 {
        0xBF85_0000 | simm16 as u16 as u32
    }

    #[test]
    fn reverse_order_diamond_chain_eliminates_trivial_phis() {
        const LAYERS: usize = 4096;
        let mut reverse = vec![
            0xBE81_0381, // s_mov_b32 s1, 1
            0xBE82_0382, // s_mov_b32 s2, 2
            s_branch(((LAYERS - 1) * 4) as i16),
        ];
        for k in 0..LAYERS {
            reverse.extend([
                0xBF06_0201, // s_cmp_eq_u32 s1, s2
                s_cbranch_scc1(1),
                0xBF80_0000, // s_nop 0
                if k == 0 {
                    s_branch((LAYERS * 4 - 4) as i16)
                } else {
                    s_branch(-8)
                },
            ]);
        }
        reverse.extend([0x8000_0201, S_ENDPGM]); // s_add_u32 s0, s1, s2

        let mut forward = vec![
            0xBE81_0381, // s_mov_b32 s1, 1
            0xBE82_0382, // s_mov_b32 s2, 2
            s_branch(0),
        ];
        for _ in 0..LAYERS {
            forward.extend([
                0xBF06_0201, // s_cmp_eq_u32 s1, s2
                s_cbranch_scc1(1),
                0xBF80_0000, // s_nop 0
                s_branch(0),
            ]);
        }
        forward.extend([0x8000_0201, S_ENDPGM]); // s_add_u32 s0, s1, s2

        let rev = build_words(&reverse, false);
        let fwd = build_words(&forward, false);
        assert!(rev.inputs.is_empty(), "{:?}", rev.inputs);
        assert!(fwd.inputs.is_empty(), "{:?}", fwd.inputs);
        assert!(rev.blocks.iter().all(|b| b.phis.is_empty()));
        assert!(fwd.blocks.iter().all(|b| b.phis.is_empty()));
        assert_eq!(rev.blocks.len(), fwd.blocks.len());

        let rev_s1 = rev.blocks[0].insts[0].write(Reg::S(1)).unwrap();
        let rev_s2 = rev.blocks[0].insts[1].write(Reg::S(2)).unwrap();
        let rev_exit = rev.blocks.last().unwrap();
        assert_eq!(rev_exit.insts[0].name(), "s_add_u32");
        assert_eq!(rev_exit.insts[0].read(Reg::S(1)), Some(rev_s1));
        assert_eq!(rev_exit.insts[0].read(Reg::S(2)), Some(rev_s2));

        let fwd_s1 = fwd.blocks[0].insts[0].write(Reg::S(1)).unwrap();
        let fwd_s2 = fwd.blocks[0].insts[1].write(Reg::S(2)).unwrap();
        let fwd_exit = fwd.blocks.last().unwrap();
        assert_eq!(fwd_exit.insts[0].name(), "s_add_u32");
        assert_eq!(fwd_exit.insts[0].read(Reg::S(1)), Some(fwd_s1));
        assert_eq!(fwd_exit.insts[0].read(Reg::S(2)), Some(fwd_s2));
    }

    #[test]
    fn remove_trivial_phis_compresses_reverse_chain_in_bounded_steps() {
        const CHAIN: usize = 4096;
        let mut template = build_words(&[0xBE80_0380, S_ENDPGM], false).blocks[0].insts[0].clone();
        template.writes.clear();
        let mut blocks = Vec::with_capacity(CHAIN);
        for k in 0..CHAIN {
            let v1 = Value(2 + 2 * k as u32);
            let v2 = Value(3 + 2 * k as u32);
            let (n1, n2) = if k + 1 < CHAIN {
                (Value(2 + 2 * (k + 1) as u32), Value(3 + 2 * (k + 1) as u32))
            } else {
                (Value(0), Value(1))
            };
            let mut inst = template.clone();
            inst.reads = vec![(Reg::S(1), v1), (Reg::S(2), v2)];
            blocks.push(Block {
                offset: k * 4,
                preds: vec![],
                phis: vec![
                    Phi {
                        reg: Reg::S(1),
                        value: v1,
                        args: vec![n1, n1],
                    },
                    Phi {
                        reg: Reg::S(2),
                        value: v2,
                        args: vec![n2, n2],
                    },
                ],
                insts: vec![inst],
                exit: Exit::End,
            });
        }
        let steps = remove_trivial_phis_steps(&mut blocks, 2 + 2 * CHAIN as u32);
        assert!(blocks.iter().all(|b| b.phis.is_empty()));
        assert!(
            blocks
                .iter()
                .all(|b| b.insts[0].reads == [(Reg::S(1), Value(0)), (Reg::S(2), Value(1))])
        );
        assert!(steps < 100_000, "steps = {steps}");
    }

    #[test]
    fn non_trivial_phis_preserve_compressed_representatives() {
        const LAYERS: usize = 4;
        let mut code = vec![
            0xBE81_0381, // s_mov_b32 s1, 1
            0xBE82_0382, // s_mov_b32 s2, 2
            0xBF06_8000, // s_cmp_eq_u32 s0, 0
            s_cbranch_scc1((2 + (LAYERS - 1) * 4) as i16),
            0xBE81_0383, // s_mov_b32 s1, 3
            s_branch((LAYERS * 4) as i16),
        ];
        for k in 0..LAYERS {
            code.extend([
                0xBF06_0201, // s_cmp_eq_u32 s1, s2
                s_cbranch_scc1(1),
                0xBF80_0000, // s_nop 0
                if k == 0 {
                    s_branch((LAYERS * 4 - 4) as i16)
                } else {
                    s_branch(-8)
                },
            ]);
        }
        code.extend([0x8000_0201, S_ENDPGM]); // s_add_u32 s0, s1, s2

        let p = build_words(&code, false);
        let entry_s1 = p.blocks[0].insts[0].write(Reg::S(1)).unwrap();
        let entry_s2 = p.blocks[0].insts[1].write(Reg::S(2)).unwrap();
        let arm_s1 = p.blocks[1].insts[0].write(Reg::S(1)).unwrap();
        let merge = p.blocks.last().unwrap();
        for b in &p.blocks[..p.blocks.len() - 1] {
            assert!(b.phis.is_empty(), "{:?}", b.phis);
        }
        let [phi] = &merge.phis[..] else {
            panic!("{:?}", merge.phis)
        };
        assert_eq!(phi.reg, Reg::S(1));
        assert_eq!(phi.args, [arm_s1, entry_s1]);
        assert_eq!(merge.insts[0].read(Reg::S(1)), Some(phi.value));
        assert_eq!(merge.insts[0].read(Reg::S(2)), Some(entry_s2));

        let mut loop_code = vec![
            0xBE81_0381, // s_mov_b32 s1, 1
            0xBE82_0382, // s_mov_b32 s2, 2
            s_branch(((LAYERS - 1) * 4) as i16),
        ];
        for k in 0..LAYERS {
            loop_code.extend([
                0xBF06_0201, // s_cmp_eq_u32 s1, s2
                s_cbranch_scc1(1),
                0xBF80_0000, // s_nop 0
                if k == 0 {
                    s_branch((LAYERS * 4 - 4) as i16)
                } else {
                    s_branch(-8)
                },
            ]);
        }
        loop_code.extend([
            0x8001_0201, // s_add_u32 s1, s1, s2
            0xBF07_8401, // s_cmp_lg_u32 s1, 4
            s_cbranch_scc1(-3),
            0x8000_0201, // s_add_u32 s0, s1, s2
            S_ENDPGM,
        ]);

        let lp = build_words(&loop_code, false);
        let lp_s1 = lp.blocks[0].insts[0].write(Reg::S(1)).unwrap();
        let lp_s2 = lp.blocks[0].insts[1].write(Reg::S(2)).unwrap();
        let header = &lp.blocks[lp.blocks.len() - 2];
        let exit = lp.blocks.last().unwrap();
        for b in &lp.blocks[..lp.blocks.len() - 2] {
            assert!(b.phis.is_empty(), "{:?}", b.phis);
        }
        assert!(exit.phis.is_empty(), "{:?}", exit.phis);
        let [loop_phi] = &header.phis[..] else {
            panic!("{:?}", header.phis)
        };
        let next_s1 = header.insts[0].write(Reg::S(1)).unwrap();
        assert_eq!(loop_phi.reg, Reg::S(1));
        assert_eq!(loop_phi.args, [lp_s1, next_s1]);
        assert_eq!(header.insts[0].read(Reg::S(1)), Some(loop_phi.value));
        assert_eq!(header.insts[0].read(Reg::S(2)), Some(lp_s2));
        assert_eq!(exit.insts[0].read(Reg::S(1)), Some(next_s1));
        assert_eq!(exit.insts[0].read(Reg::S(2)), Some(lp_s2));
    }
}
