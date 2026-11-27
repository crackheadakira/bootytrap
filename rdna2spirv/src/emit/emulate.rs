// --wave64-emulate (tools/rdna2spirv.py x_round): a wave64 compute or mesh program exact on any subgroup size, with no
// subgroup operation. The program runs in console form, as a flat dispatch over parts of its blocks, inside a round
// loop every invocation of the group takes together, one workgroup barrier per round. A cross-lane operation is an
// exchange through workgroup memory: its pass sends (a store, or an atomic OR of the lane's bit) and ends the part, the
// barrier makes the values visible, and the next part replays the instruction, which then reads what was sent.
//
// The exchange buffer, in dwords: data[2][waves * 64] (by round parity), then masks[3][waves][2], live[3] and
// arrive[3] (by round mod 3: a slot is reset two rounds after it is written, when no invocation reads it any more)

use victory_shader::ir::Inst;
use victory_shader::structure::Bool;

use super::compute::{Lower, PC, PC_END};
use crate::spirv::builder::Id;
use crate::spirv::enums::{LoopControl, Op, Scope, SelectionControl, StorageClass};
use crate::structurize::Term;

const WORKGROUP: u32 = 2;
// AcquireRelease | WorkgroupMemory
const BARRIER_SEMANTICS: u32 = 0x108;

pub(super) struct Emu {
    waves: u32,
    threads: u32,
    buf: Id,
    // per invocation, computed in the entry block
    li: Id,
    pub(super) lane: Id,
    wave: Id,
    base: Id,
    live_lo: Id,
    live_hi: Id,
    // Function variables
    it: Id,
    yld: Id,
    wait: Id,
    got: Vec<Id>,
    // emission state of the instruction being lowered
    pass: u32,
    calls: u32,
    sent: bool,
    dead: Option<Id>,
    start_effects: usize,
    own_effects: usize,
    scope_depth: usize,
    resume: Option<u32>,
    next_part: u32,
    inst: &'static str,
    // the part being emitted, and the merge of each group of parts' inner switch
    cur_part: u32,
    group_merge: std::collections::BTreeMap<u32, Id>,
}

// Parts per inner switch: spirv-val takes at most 16,383 cases in one OpSwitch
const GROUP_BITS: u32 = 13;

impl Emu {
    fn masks(&self) -> u32 {
        2 * self.waves * 64
    }
    fn live(&self) -> u32 {
        self.masks() + 6 * self.waves
    }
    fn arrive(&self) -> u32 {
        self.live() + 3
    }
    pub(super) fn dwords(&self) -> u32 {
        self.arrive() + 3
    }
}

impl Lower<'_> {
    pub(super) fn emulating(&self) -> bool {
        self.emu.is_some()
    }

    /// The code up to the instruction's next exchange already ran in an earlier pass: an effect there (an atomic)
    /// must not run again
    pub(super) fn emu_replaying(&self) -> bool {
        self.emu.as_ref().is_some_and(|e| e.calls < e.pass)
    }

    /// The effects emitted since `from` are the instruction's own, made once (emu_replaying)
    pub(super) fn emu_own(&mut self, from: usize) {
        let n = self.m.effects - from;
        if let Some(e) = self.emu.as_mut() {
            e.own_effects += n;
        }
    }

    pub(super) fn emu_sent(&self) -> bool {
        self.emu.as_ref().is_some_and(|e| e.sent)
    }

    fn emu(&mut self) -> &mut Emu {
        self.emu.as_mut().expect("wave64 emulation")
    }

    /// Before the entry set-up: the lane and wave of this invocation, the buffer and the loop's variables
    pub(super) fn emu_setup(&mut self, threads: u32, local_index: Id, blocks: usize) {
        let waves = threads.div_ceil(64);
        let k63 = self.u(63);
        let lane = self.uop(Op::BitwiseAnd, &[local_index, k63]);
        let k6 = self.u(6);
        let wave = self.uop(Op::ShiftRightLogical, &[local_index, k6]);
        let base = self.uop(Op::ShiftLeftLogical, &[wave, k6]);
        // The lanes this wave has: all 64 but in a partial last wave
        let kt = self.u(threads);
        let left = self.uop(Op::ISub, &[kt, base]);
        let k64 = self.u(64);
        let n = self.ext(self.t.uint, crate::spirv::enums::Glsl::UMin, &[left, k64]);
        let mask = |l: &mut Self, n: Id| {
            // n in 0..=32: (1 << n) - 1, all ones at 32
            let k32 = l.u(32);
            let full = l.bop(Op::UGreaterThanEqual, &[n, k32]);
            let one = l.u(1);
            let sh = l.uop(Op::ShiftLeftLogical, &[one, n]);
            let m = l.uop(Op::ISub, &[sh, one]);
            let all = l.u(u32::MAX);
            l.select_u(full, all, m)
        };
        let live_lo = mask(self, n);
        let k32 = self.u(32);
        let z = self.u(0);
        let above = self.bop(Op::UGreaterThan, &[n, k32]);
        let n_hi = self.uop(Op::ISub, &[n, k32]);
        let n_hi = self.select_u(above, n_hi, z);
        let live_hi = mask(self, n_hi);
        let mut e = Emu {
            waves,
            threads,
            buf: 0,
            li: local_index,
            lane,
            wave,
            base,
            live_lo,
            live_hi,
            it: 0,
            yld: 0,
            wait: 0,
            got: Vec::new(),
            pass: 0,
            calls: 0,
            sent: false,
            dead: None,
            start_effects: 0,
            own_effects: 0,
            scope_depth: 0,
            resume: None,
            next_part: blocks as u32,
            inst: "",
            cur_part: 0,
            group_merge: std::collections::BTreeMap::new(),
        };
        let n = self.u(e.dwords());
        let arr = self.m.array(self.t.uint, n);
        let ptr = self.m.pointer(StorageClass::Workgroup, arr);
        e.buf = self.m.global_variable(ptr, StorageClass::Workgroup);
        self.m.name(e.buf, "x_buf");
        self.interface.push(e.buf);
        let uptr = self.m.pointer(StorageClass::Function, self.t.uint);
        let bptr = self.m.pointer(StorageClass::Function, self.t.bool);
        e.it = self.m.id();
        e.yld = self.m.id();
        e.wait = self.m.id();
        self.m.name(e.it, "x_it");
        self.m.name(e.yld, "x_yield");
        self.m.name(e.wait, "x_wait");
        let (zero, no) = (self.u(0), self.bk(false));
        self.fn_vars.push((e.it, uptr, Some(zero)));
        self.fn_vars.push((e.yld, bptr, Some(no)));
        self.fn_vars.push((e.wait, bptr, Some(no)));
        self.emu = Some(e);
    }

    fn slot(&mut self, index: Id) -> Id {
        let buf = self.emu().buf;
        let ptr = self.m.pointer(StorageClass::Workgroup, self.t.uint);
        self.op(Op::AccessChain, ptr, &[buf, index])
    }

    fn slot_at(&mut self, offset: u32, index: Id) -> Id {
        let k = self.u(offset);
        let i = self.uop(Op::IAdd, &[k, index]);
        self.slot(i)
    }

    fn load_var(&mut self, var: Id, ty: Id) -> Id {
        self.m.value(Op::Load, ty, &[var])
    }

    // The round's index mod 2 or 3, offset by `by` rounds
    fn round_mod(&mut self, n: u32, by: u32) -> Id {
        let it = self.emu().it;
        let it = self.load_var(it, self.t.uint);
        let kb = self.u(by);
        let x = self.uop(Op::IAdd, &[it, kb]);
        let kn = self.u(n);
        self.uop(Op::UMod, &[x, kn])
    }

    fn got_var(&mut self, k: usize) -> Id {
        while self.emu().got.len() <= k {
            let v = self.m.id();
            let uptr = self.m.pointer(StorageClass::Function, self.t.uint);
            let z = self.u(0);
            self.fn_vars.push((v, uptr, Some(z)));
            self.emu().got.push(v);
        }
        self.emu().got[k]
    }

    /// One exchange of the instruction being lowered: the words it receives, or, in the pass that sends, zeros
    /// in code that never runs
    fn exchange(
        &mut self,
        words: usize,
        send: impl FnOnce(&mut Self),
        recv: impl FnOnce(&mut Self) -> [Id; 2],
    ) -> [Id; 2] {
        let (k, pass, sent) = {
            let e = self.emu();
            let k = e.calls;
            e.calls += 1;
            (k, e.pass, e.sent)
        };
        let zero = self.u(0);
        if sent {
            return [zero, zero];
        }
        if k + 1 < pass {
            let mut out = [zero, zero];
            for (w, o) in out.iter_mut().enumerate().take(words) {
                let v = self.got_var(2 * k as usize + w);
                *o = self.load_var(v, self.t.uint);
            }
            return out;
        }
        if k + 1 == pass {
            let r = recv(self);
            for (w, &x) in r.iter().enumerate().take(words) {
                let v = self.got_var(2 * k as usize + w);
                self.m.emit(Op::Store, &[v, x]);
                self.emu().own_effects += 1;
            }
            return r;
        }
        // k == pass: send, then end the part
        let (start, own, depth) = {
            let e = self.emu();
            (e.start_effects, e.own_effects, e.scope_depth)
        };
        let inst = self.emu().inst;
        if self.m.effects != start + own {
            self.unsupported
                .insert(format!("emulate: a write before an exchange ({inst})"));
        }
        if self.scopes_depth() != depth {
            self.unsupported
                .insert(format!("emulate: an exchange inside a selection ({inst})"));
        }
        send(self);
        self.yield_part();
        [zero, zero]
    }

    // End the part after a send or at s_barrier: the instruction resumes with its next pass in a new part, and the
    // rest of this pass is code that never runs
    fn yield_part(&mut self) {
        let part = {
            let e = self.emu();
            let p = e.next_part;
            e.next_part += 1;
            e.sent = true;
            e.resume = Some(p);
            p
        };
        let k = self.u(part);
        self.set(PC, k);
        let (yld, t) = (self.emu().yld, self.bk(true));
        self.m.emit(Op::Store, &[yld, t]);
        let (dead, merge) = (self.m.id(), self.m.id());
        let f = self.m.constant_bool(false);
        self.m
            .emit(Op::SelectionMerge, &[merge, SelectionControl::None.word()]);
        self.m.emit(Op::BranchConditional, &[f, dead, merge]);
        self.m.emit(Op::Label, &[dead]);
        self.emu().dead = Some(merge);
    }

    /// `x` from lane `src` (0-63) of this wave
    pub(super) fn x_shuffle(&mut self, x: Id, src: Id) -> Id {
        let send = |l: &mut Self| {
            let par = l.round_mod(2, 0);
            let (waves, base, lane) = {
                let e = l.emu();
                (e.waves, e.base, e.lane)
            };
            let k = l.u(waves * 64);
            let off = l.uop(Op::IMul, &[par, k]);
            let at = l.uop(Op::IAdd, &[off, base]);
            let at = l.uop(Op::IAdd, &[at, lane]);
            let p = l.slot(at);
            l.m.emit(Op::Store, &[p, x]);
        };
        let recv = |l: &mut Self| {
            // sent in the round before: parity (it + 1) mod 2
            let par = l.round_mod(2, 1);
            let (waves, base) = {
                let e = l.emu();
                (e.waves, e.base)
            };
            let k = l.u(waves * 64);
            let off = l.uop(Op::IMul, &[par, k]);
            let k63 = l.u(63);
            let s = l.uop(Op::BitwiseAnd, &[src, k63]);
            let at = l.uop(Op::IAdd, &[off, base]);
            let at = l.uop(Op::IAdd, &[at, s]);
            let p = l.slot(at);
            let v = l.m.value(Op::Load, l.t.uint, &[p]);
            let z = l.u(0);
            [v, z]
        };
        self.exchange(1, send, recv)[0]
    }

    /// The wave's lanes where `b` holds. A bit of mask data (the EXEC guard) is that mask's existing lanes, and
    /// a constant all of them, without an exchange
    pub(super) fn x_ballot(&mut self, b: Id) -> (Id, Id) {
        let (live_lo, live_hi) = {
            let e = self.emu();
            (e.live_lo, e.live_hi)
        };
        if let Some(&(lo, hi)) = self.bit_src.get(&b) {
            let lo = self.uop(Op::BitwiseAnd, &[lo, live_lo]);
            let hi = match hi {
                Some(h) => self.uop(Op::BitwiseAnd, &[h, live_hi]),
                None => self.u(0),
            };
            return (lo, hi);
        }
        if b == self.bk(true) {
            return (live_lo, live_hi);
        }
        let send = |l: &mut Self| {
            let slot = l.round_mod(3, 0);
            let (waves, wave, lane, masks) = {
                let e = l.emu();
                (e.waves, e.wave, e.lane, e.masks())
            };
            let k = l.u(2 * waves);
            let off = l.uop(Op::IMul, &[slot, k]);
            let k2 = l.u(2);
            let w2 = l.uop(Op::IMul, &[wave, k2]);
            let k5 = l.u(5);
            let half = l.uop(Op::ShiftRightLogical, &[lane, k5]);
            let at = l.uop(Op::IAdd, &[off, w2]);
            let at = l.uop(Op::IAdd, &[at, half]);
            let p = l.slot_at(masks, at);
            let k31 = l.u(31);
            let sh = l.uop(Op::BitwiseAnd, &[lane, k31]);
            let one = l.u(1);
            let bit = l.uop(Op::ShiftLeftLogical, &[one, sh]);
            let z = l.u(0);
            let v = l.select_u(b, bit, z);
            let _ = l.atomic_scoped(p, "or", v, None, WORKGROUP);
        };
        let recv = |l: &mut Self| {
            // sent in the round before: slot (it + 2) mod 3
            let slot = l.round_mod(3, 2);
            let (waves, wave, masks) = {
                let e = l.emu();
                (e.waves, e.wave, e.masks())
            };
            let k = l.u(2 * waves);
            let off = l.uop(Op::IMul, &[slot, k]);
            let k2 = l.u(2);
            let w2 = l.uop(Op::IMul, &[wave, k2]);
            let at = l.uop(Op::IAdd, &[off, w2]);
            let p = l.slot_at(masks, at);
            let lo = l.m.value(Op::Load, l.t.uint, &[p]);
            let one = l.u(1);
            let at1 = l.uop(Op::IAdd, &[at, one]);
            let p = l.slot_at(masks, at1);
            let hi = l.m.value(Op::Load, l.t.uint, &[p]);
            [lo, hi]
        };
        let [lo, hi] = self.exchange(2, send, recv);
        (lo, hi)
    }

    /// Lane 0 of the wave: GroupNonUniformElect, where every invocation of the console wave is running
    pub(super) fn x_elect(&mut self) -> Id {
        let lane = self.emu().lane;
        let z = self.u(0);
        self.bop(Op::IEqual, &[lane, z])
    }

    /// s_barrier: the wave waits, from the next round, until every wave still running waits too
    pub(super) fn x_barrier(&mut self) {
        let (wait, t) = (self.emu().wait, self.bk(true));
        self.m.emit(Op::Store, &[wait, t]);
        self.yield_part();
    }

    /// The program: the round loop around the dispatch over parts
    pub(super) fn emulated(&mut self, terms: &[Term]) {
        // Zero the masks and counters before the first round
        let (li, threads, masks, total) = {
            let e = self.emu();
            (e.li, e.threads, e.masks(), e.dwords())
        };
        let ctrl = total - masks;
        let z = self.u(0);
        for j in 0..ctrl.div_ceil(threads) {
            let kj = self.u(j * threads);
            let idx = self.uop(Op::IAdd, &[li, kj]);
            let kc = self.u(ctrl);
            let inside = self.bop(Op::ULessThan, &[idx, kc]);
            let merge = self.begin_if(inside);
            let p = self.slot_at(masks, idx);
            self.m.emit(Op::Store, &[p, z]);
            self.end_if(merge);
        }
        self.barrier_wg();
        self.set(PC, z);
        let (rh, rb, rc, rm) = (self.m.id(), self.m.id(), self.m.id(), self.m.id());
        self.m.emit(Op::Branch, &[rh]);
        self.m.emit(Op::Label, &[rh]);
        self.m
            .emit(Op::LoopMerge, &[rm, rc, LoopControl::None.word()]);
        self.m.emit(Op::Branch, &[rb]);
        self.m.emit(Op::Label, &[rb]);
        self.new_block();
        let (yld, wait) = {
            let e = self.emu();
            (e.yld, e.wait)
        };
        let no = self.bk(false);
        self.m.emit(Op::Store, &[yld, no]);
        // The dispatch loop: parts until one yields, the program ends or the wave waits at a barrier
        let (dh, db, dc, dm) = (self.m.id(), self.m.id(), self.m.id(), self.m.id());
        self.m.emit(Op::Branch, &[dh]);
        self.m.emit(Op::Label, &[dh]);
        self.m
            .emit(Op::LoopMerge, &[dm, dc, LoopControl::None.word()]);
        self.m.emit(Op::Branch, &[db]);
        self.m.emit(Op::Label, &[db]);
        self.new_block();
        let w = self.load_var(wait, self.t.bool);
        let pc = self.get(PC);
        let kend = self.u(PC_END);
        let ended = self.bop(Op::IEqual, &[pc, kend]);
        let stop = self.bop(Op::LogicalOr, &[w, ended]);
        let run = self.bop(Op::LogicalNot, &[stop]);
        let (sw, swm) = (self.m.id(), self.m.id());
        self.m
            .emit(Op::SelectionMerge, &[swm, SelectionControl::None.word()]);
        self.m.emit(Op::BranchConditional, &[run, sw, swm]);
        self.m.emit(Op::Label, &[sw]);
        let pc = self.get(PC);
        let sel_merge = self.m.id();
        // The parts go into their own buffer: the switches that list them come first. Each part ends at its group's
        // merge; one group is the whole switch, more are cases of a switch on pc >> GROUP_BITS
        let outer = std::mem::take(&mut self.m.code);
        let mut cases: Vec<(u32, Id, usize)> = Vec::new();
        for b in 0..self.p.blocks.len() {
            self.emit_block_parts(b, terms, &mut cases);
        }
        let parts = std::mem::replace(&mut self.m.code, outer);
        let groups = std::mem::take(&mut self.emu().group_merge);
        let span = |k: usize| {
            let end = cases.get(k + 1).map_or(parts.len(), |c| c.2);
            &parts[cases[k].2..end]
        };
        let inner = |l: &mut Self, merge: Id, group: Option<u32>| {
            l.m.emit(Op::SelectionMerge, &[merge, SelectionControl::None.word()]);
            let mut ops = vec![pc, merge];
            for &(n, label, _) in &cases {
                if group.is_none_or(|g| n >> GROUP_BITS == g) {
                    ops.push(n);
                    ops.push(label);
                }
            }
            l.m.emit(Op::Switch, &ops);
            for (k, c) in cases.iter().enumerate() {
                if group.is_none_or(|g| c.0 >> GROUP_BITS == g) {
                    l.m.code.extend_from_slice(span(k));
                }
            }
            l.m.emit(Op::Label, &[merge]);
        };
        if groups.len() <= 1 {
            let merge = groups.values().next().copied().unwrap_or(sel_merge);
            inner(self, merge, None);
            if merge != sel_merge {
                self.m.emit(Op::Branch, &[sel_merge]);
                self.m.emit(Op::Label, &[sel_merge]);
            }
        } else {
            let kb = self.u(GROUP_BITS);
            let g = self.uop(Op::ShiftRightLogical, &[pc, kb]);
            let labels: Vec<(u32, Id, Id)> =
                groups.iter().map(|(&k, &m)| (k, self.m.id(), m)).collect();
            self.m.emit(
                Op::SelectionMerge,
                &[sel_merge, SelectionControl::None.word()],
            );
            let mut ops = vec![g, sel_merge];
            for &(k, label, _) in &labels {
                ops.push(k);
                ops.push(label);
            }
            self.m.emit(Op::Switch, &ops);
            for &(k, label, merge) in &labels {
                self.m.emit(Op::Label, &[label]);
                inner(self, merge, Some(k));
                self.m.emit(Op::Branch, &[sel_merge]);
            }
            self.m.emit(Op::Label, &[sel_merge]);
        }
        self.m.emit(Op::Branch, &[swm]);
        self.m.emit(Op::Label, &[swm]);
        self.m.emit(Op::Branch, &[dc]);
        self.m.emit(Op::Label, &[dc]);
        self.new_block();
        let y = self.load_var(yld, self.t.bool);
        let w = self.load_var(wait, self.t.bool);
        let pc = self.get(PC);
        let ended = self.bop(Op::IEqual, &[pc, kend]);
        let s1 = self.bop(Op::LogicalOr, &[y, w]);
        let stop = self.bop(Op::LogicalOr, &[s1, ended]);
        self.m.emit(Op::BranchConditional, &[stop, dm, dh]);
        self.m.emit(Op::Label, &[dm]);
        self.new_block();
        // Count the invocations still running, and those waiting at a barrier
        let (live, arrive) = {
            let e = self.emu();
            (e.live(), e.arrive())
        };
        let r3 = self.round_mod(3, 0);
        let pc = self.get(PC);
        let ended = self.bop(Op::IEqual, &[pc, kend]);
        let running = self.bop(Op::LogicalNot, &[ended]);
        let (one, zero) = (self.u(1), self.u(0));
        let inc = self.select_u(running, one, zero);
        let pl = self.slot_at(live, r3);
        let _ = self.atomic_scoped(pl, "add", inc, None, WORKGROUP);
        let w = self.load_var(wait, self.t.bool);
        let inc = self.select_u(w, one, zero);
        let pa = self.slot_at(arrive, r3);
        let _ = self.atomic_scoped(pa, "add", inc, None, WORKGROUP);
        self.barrier_wg();
        let pl = self.slot_at(live, r3);
        let n_live = self.m.value(Op::Load, self.t.uint, &[pl]);
        let pa = self.slot_at(arrive, r3);
        let n_arr = self.m.value(Op::Load, self.t.uint, &[pa]);
        // A barrier is passed when every running invocation waits at one
        let all = self.bop(Op::IEqual, &[n_arr, n_live]);
        let w = self.load_var(wait, self.t.bool);
        let pass = self.bop(Op::LogicalAnd, &[w, all]);
        let still = self.bop(Op::LogicalNot, &[pass]);
        let w2 = self.bop(Op::LogicalAnd, &[w, still]);
        self.m.emit(Op::Store, &[wait, w2]);
        let it = self.emu().it;
        let cur = self.load_var(it, self.t.uint);
        let next = self.uop(Op::IAdd, &[cur, one]);
        self.m.emit(Op::Store, &[it, next]);
        // Reset the slots of two rounds ago: the wave's masks by its lane 0, the counters by invocation 0
        let r = self.round_mod(3, 1);
        let (waves, wave, lane, masks) = {
            let e = self.emu();
            (e.waves, e.wave, e.lane, e.masks())
        };
        let lead = self.bop(Op::IEqual, &[lane, zero]);
        let merge = self.begin_if(lead);
        let k = self.u(2 * waves);
        let off = self.uop(Op::IMul, &[r, k]);
        let k2 = self.u(2);
        let w2x = self.uop(Op::IMul, &[wave, k2]);
        let at = self.uop(Op::IAdd, &[off, w2x]);
        let p = self.slot_at(masks, at);
        self.m.emit(Op::Store, &[p, zero]);
        let at1 = self.uop(Op::IAdd, &[at, one]);
        let p = self.slot_at(masks, at1);
        self.m.emit(Op::Store, &[p, zero]);
        self.end_if(merge);
        let first = self.bop(Op::IEqual, &[li, zero]);
        let merge = self.begin_if(first);
        let p = self.slot_at(live, r);
        self.m.emit(Op::Store, &[p, zero]);
        let p = self.slot_at(arrive, r);
        self.m.emit(Op::Store, &[p, zero]);
        self.end_if(merge);
        let done = self.bop(Op::IEqual, &[n_live, zero]);
        self.m.emit(Op::Branch, &[rc]);
        self.m.emit(Op::Label, &[rc]);
        self.m.emit(Op::BranchConditional, &[done, rm, rh]);
        self.m.emit(Op::Label, &[rm]);
        self.new_block();
        self.mesh_end();
        self.m.emit(Op::Return, &[]);
    }

    fn barrier_wg(&mut self) {
        let wg = self.u(Scope::Workgroup.word());
        let sem = self.u(BARRIER_SEMANTICS);
        self.m.emit(Op::ControlBarrier, &[wg, wg, sem]);
    }

    fn open_case(&mut self, n: u32, cases: &mut Vec<(u32, Id, usize)>) {
        let label = self.m.id();
        cases.push((n, label, self.m.code.len()));
        self.m.emit(Op::Label, &[label]);
        self.emu().cur_part = n;
        self.new_block();
    }

    // Where the part being emitted ends: its group's inner switch merge
    fn part_merge(&mut self) -> Id {
        let g = self.emu().cur_part >> GROUP_BITS;
        if let Some(&m) = self.emu().group_merge.get(&g) {
            return m;
        }
        let m = self.m.id();
        self.emu().group_merge.insert(g, m);
        m
    }

    // Block b as parts: the first one numbered b, one more after every exchange or barrier
    fn emit_block_parts(&mut self, b: usize, terms: &[Term], cases: &mut Vec<(u32, Id, usize)>) {
        self.open_case(b as u32, cases);
        self.block_start(b);
        let p = self.p;
        let insts: &[Inst] = &p.blocks[b].insts;
        for (i, inst) in insts.iter().enumerate() {
            let mut pass = 0;
            loop {
                let effects = self.m.effects;
                let depth = self.scopes_depth();
                {
                    let e = self.emu();
                    e.pass = pass;
                    e.calls = 0;
                    e.sent = false;
                    e.dead = None;
                    e.resume = None;
                    e.start_effects = effects;
                    e.own_effects = 0;
                    e.scope_depth = depth;
                    e.inst = inst.name();
                }
                if inst.name() == "s_barrier" && pass == 0 {
                    self.x_barrier();
                } else if inst.name() != "s_barrier" {
                    let guard = match inst.fields {
                        victory_shader::gfx10::Fields::Sop { .. }
                        | victory_shader::gfx10::Fields::Smem { .. } => None,
                        _ => Some(Bool::TRUE),
                    };
                    super::insn::lower(self, b, i, inst, guard);
                }
                if !self.emu().sent {
                    if inst.name() != "s_barrier" {
                        self.after(inst);
                    }
                    break;
                }
                self.lane_defs.clear();
                let (dead, resume) = {
                    let e = self.emu();
                    (e.dead.take(), e.resume.take())
                };
                if let Some(m) = dead {
                    self.m.emit(Op::Branch, &[m]);
                    self.m.emit(Op::Label, &[m]);
                }
                let end = self.part_merge();
                self.m.emit(Op::Branch, &[end]);
                self.open_case(resume.expect("a resume part"), cases);
                pass += 1;
                if inst.name() == "s_barrier" {
                    break;
                }
            }
        }
        self.block_end(b);
        let next = match &terms[b] {
            Term::Jump(t) => self.u(*t as u32),
            Term::Branch(a, c) => {
                let cond = self.branch_condition_pub(b);
                let (a, c) = (self.u(*a as u32), self.u(*c as u32));
                self.select_u(cond, a, c)
            }
            _ => self.u(PC_END),
        };
        self.set(PC, next);
        let end = self.part_merge();
        self.m.emit(Op::Branch, &[end]);
    }
}
