use std::collections::{BTreeSet, HashMap, HashSet};

use victory_shader::structure::{LaneExit, Structured};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Term {
    Jump(usize),
    Branch(usize, usize),

    /// Arm `i` for edges whose `exit_arm` is `i` (a loop's exit dispatch)
    Switch(Vec<usize>),
    Return,
    Unreachable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Merge {
    None,
    Selection(usize),
    Loop { merge: usize, cont: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    Block(usize),

    /// What the original block's branch became after its loop header was split off
    Branch(usize),
    Forward,
    Continue,
    Exit,
    DeadMerge,
}

#[derive(Clone, Debug)]
pub struct Node {
    pub origin: Origin,
    pub term: Term,
    pub merge: Merge,
    /// The node of the per-lane graph it was built from (structurize_with_copies), usize::MAX for one the
    /// structuring added (continue, exit, forwarding and dead merge blocks)
    pub base: usize,
}

#[derive(Debug, Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub order: Vec<usize>,

    /// (node, successor slot) -> the arm of the exit dispatch that edge takes
    pub exit_arm: HashMap<(usize, usize), usize>,
    pub loops: usize,
    pub forwarders: usize,
    pub dead_merges: usize,
}

impl Term {
    pub fn succ(&self) -> Vec<usize> {
        match self {
            Term::Jump(t) => vec![*t],
            Term::Branch(a, b) => vec![*a, *b],
            Term::Switch(arms) => arms.clone(),
            Term::Return | Term::Unreachable => vec![],
        }
    }

    fn retarget(&mut self, slot: usize, to: usize) {
        match self {
            Term::Jump(t) => *t = to,
            Term::Branch(a, b) => *(if slot == 0 { a } else { b }) = to,
            Term::Switch(arms) => arms[slot] = to,
            Term::Return | Term::Unreachable => unreachable!("no successor slot {slot}"),
        }
    }
}

impl Graph {
    fn add(&mut self, origin: Origin, term: Term) -> usize {
        self.nodes.push(Node {
            origin,
            term,
            merge: Merge::None,
            base: usize::MAX,
        });
        self.nodes.len() - 1
    }

    fn succ(&self) -> Vec<Vec<usize>> {
        self.nodes.iter().map(|n| n.term.succ()).collect()
    }
}

/// The per-lane graph VIctory leaves, as SPIR-V constructs: each loop gets one continue block and one merge (a
/// dispatch when it leaves to several places), loop headers keep no branch of their own, and each selection merges at
/// its immediate post-dominator, a forwarding block where that block already merges another construct, or an
/// unreachable block where its arms only leave by break, continue or return
pub fn structurize(blocks: usize, st: &Structured) -> Result<Graph, String> {
    let base: Vec<(Origin, Term)> = lane_terms(blocks, st)?
        .into_iter()
        .enumerate()
        .map(|(b, t)| (Origin::Block(b), t))
        .collect();
    build(&base)
}

fn build(base: &[(Origin, Term)]) -> Result<Graph, String> {
    let mut g = Graph::default();
    for (i, (origin, term)) in base.iter().enumerate() {
        let v = g.add(*origin, term.clone());
        g.nodes[v].base = i;
    }
    loops(&mut g)?;
    selections(&mut g)?;
    order(&mut g);
    Ok(g)
}

/// Copied blocks at most this many instructions, all copies together at most the program's own instructions, and at
/// most this many rounds
const COPY_BLOCK_MAX: usize = 64;
const COPY_ROUNDS: usize = 32;

/// `structurize`, with the blocks edges jump to from inside a selection they cannot leave copied for those edges (tail
/// duplication): a block two branches of different nesting reach (`if (a) X; else if (b) X; else Y`, the console's
/// skips to the end) is in neither selection, and one such edge sent the whole program to the block-number form.
/// Each round copies, per selection and target block, the target for the edges from inside that selection, and
/// structures again; a copy keeps the original's successors, which a later round copies in turn where needed.
/// `sizes`: each block's instruction count. The last graph is returned, violations and all, when the budget ends.
pub fn structurize_with_copies(
    blocks: usize,
    st: &Structured,
    sizes: &[usize],
) -> Result<Graph, String> {
    let mut base: Vec<(Origin, Term)> = lane_terms(blocks, st)?
        .into_iter()
        .enumerate()
        .map(|(b, t)| (Origin::Block(b), t))
        .collect();
    let mut budget: usize = sizes.iter().sum();
    let mut g = build(&base)?;
    let mut first = usize::MAX;
    for _ in 0..COPY_ROUNDS {
        let v = violations(&g);
        // Four times the violations it started with: diverging, the copies' successors reach more shared blocks (the large
        // FSPX programs, 178 to 1910 over ten rounds), and it takes the block-number form anyway. Some get worse for a
        // round before they converge, so a single worse round is no stop
        if v.is_empty() || v.len() > first.saturating_mul(4) {
            break;
        }
        first = first.min(v.len());
        let mut copies: HashMap<(usize, usize), usize> = HashMap::new();
        let mut changed = false;
        for (h, from, to) in v {
            let (fb, tb) = (g.nodes[from].base, g.nodes[to].base);
            if fb == usize::MAX
                || tb == usize::MAX
                || matches!(g.nodes[to].merge, Merge::Loop { .. })
            {
                continue;
            }
            let Origin::Block(block) = base[tb].0 else {
                continue;
            };
            if !base[fb].1.succ().contains(&tb) {
                continue;
            }
            let copy = match copies.get(&(h, tb)) {
                Some(&c) => c,
                None => {
                    let size = sizes.get(block).copied().unwrap_or(usize::MAX);
                    if size > COPY_BLOCK_MAX || size > budget {
                        continue;
                    }
                    budget -= size;
                    base.push(base[tb].clone());
                    copies.insert((h, tb), base.len() - 1);
                    base.len() - 1
                }
            };
            for slot in 0..base[fb].1.succ().len() {
                if base[fb].1.succ()[slot] == tb {
                    base[fb].1.retarget(slot, copy);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
        g = match build(&base) {
            Ok(next) => next,
            Err(_) => break, // a copy made the graph irreducible: keep the last good one
        };
    }
    Ok(g)
}

/// Each block's way out as one lane takes it
pub fn lane_terms(blocks: usize, st: &Structured) -> Result<Vec<Term>, String> {
    let mut out = Vec::with_capacity(blocks);
    for (b, exit) in st.exits.iter().enumerate().take(blocks) {
        let term = match *exit {
            LaneExit::Jump(t) => Term::Jump(t),
            LaneExit::Branch {
                taken, not_taken, ..
            } if taken == not_taken => Term::Jump(taken),
            // An arm no lane entering the block can take is no edge (the then part's skip of the else: VIctory's
            // lane_edge in emit/lower.rs)
            LaneExit::Branch {
                when,
                taken,
                not_taken,
            } => {
                let reach = st.reach[b];
                let take = st.bools.meet(&[(reach, true), (when, true)]);
                let fall = st.bools.meet(&[(reach, true), (when, false)]);
                match (take, fall) {
                    (true, true) => Term::Branch(taken, not_taken),
                    (true, false) => Term::Jump(taken),
                    (false, true) => Term::Jump(not_taken),
                    (false, false) => Term::Unreachable,
                }
            }
            LaneExit::End => Term::Return,
            LaneExit::Indirect => return Err("indirect branch (s_setpc)".into()),
        };
        out.push(term);
    }
    Ok(out)
}

// Cooper, Harvey and Kennedy over the given successor lists from `entry`; None where unreachable
pub(crate) fn dominators(succ: &[Vec<usize>], entry: usize) -> (Vec<Option<usize>>, Vec<usize>) {
    let n = succ.len();
    let rpo = rpo(succ, entry);
    let mut index = vec![usize::MAX; n];
    for (i, &v) in rpo.iter().enumerate() {
        index[v] = i;
    }
    let mut preds = vec![Vec::new(); n];
    for (v, s) in succ.iter().enumerate() {
        if index[v] == usize::MAX {
            continue;
        }
        for &w in s {
            preds[w].push(v);
        }
    }
    let mut idom: Vec<Option<usize>> = vec![None; n];
    idom[entry] = Some(entry);
    let intersect = |idom: &[Option<usize>], mut a: usize, mut b: usize| {
        while a != b {
            while index[a] > index[b] {
                a = idom[a].unwrap();
            }
            while index[b] > index[a] {
                b = idom[b].unwrap();
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &v in rpo.iter().skip(1) {
            let mut new = None;
            for &p in &preds[v] {
                if idom[p].is_some() {
                    new = Some(match new {
                        None => p,
                        Some(q) => intersect(&idom, p, q),
                    });
                }
            }
            if new.is_some() && idom[v] != new {
                idom[v] = new;
                changed = true;
            }
        }
    }
    (idom, rpo)
}

fn rpo(succ: &[Vec<usize>], entry: usize) -> Vec<usize> {
    let mut seen = vec![false; succ.len()];
    let mut post = Vec::new();
    let mut stack = vec![(entry, 0usize)];
    seen[entry] = true;
    while let Some(&mut (v, ref mut i)) = stack.last_mut() {
        if let Some(&w) = succ[v].get(*i) {
            *i += 1;
            if !seen[w] {
                seen[w] = true;
                stack.push((w, 0));
            }
        } else {
            post.push(v);
            stack.pop();
        }
    }
    post.reverse();
    post
}

fn dominates(idom: &[Option<usize>], a: usize, mut b: usize) -> bool {
    loop {
        if a == b {
            return true;
        }
        match idom[b] {
            Some(p) if p != b => b = p,
            _ => return false,
        }
    }
}

// Loop body: the header and what reaches a latch without passing it
fn body(succ: &[Vec<usize>], header: usize, latches: &[usize]) -> BTreeSet<usize> {
    let mut preds = vec![Vec::new(); succ.len()];
    for (v, s) in succ.iter().enumerate() {
        for &w in s {
            preds[w].push(v);
        }
    }
    let mut body = BTreeSet::from([header]);
    let mut work: Vec<usize> = latches.to_vec();
    while let Some(v) = work.pop() {
        if body.insert(v) {
            work.extend(preds[v].iter().copied());
        }
    }
    body
}

fn loops(g: &mut Graph) -> Result<(), String> {
    let succ = g.succ();
    let (idom, rpo) = dominators(&succ, 0);
    let mut index = vec![usize::MAX; succ.len()];
    for (i, &v) in rpo.iter().enumerate() {
        index[v] = i;
    }
    let mut headers: Vec<usize> = Vec::new();
    for &v in &rpo {
        for &w in &succ[v] {
            if index[w] <= index[v] {
                if !dominates(&idom, w, v) {
                    return Err("irreducible control flow".into());
                }
                if !headers.contains(&w) {
                    headers.push(w);
                }
            }
        }
    }
    // Innermost first: a loop nested in another has the smaller body
    let mut sized: Vec<(usize, usize)> = headers
        .iter()
        .map(|&h| {
            let latches: Vec<usize> = (0..succ.len())
                .filter(|&v| succ[v].contains(&h) && dominates(&idom, h, v))
                .collect();
            (body(&succ, h, &latches).len(), h)
        })
        .collect();
    sized.sort();
    for (_, h) in sized {
        normalize_loop(g, h)?;
        g.loops += 1;
    }
    Ok(())
}

fn normalize_loop(g: &mut Graph, h: usize) -> Result<(), String> {
    let succ = g.succ();
    let (idom, _) = dominators(&succ, 0);
    let latches: Vec<usize> = (0..succ.len())
        .filter(|&v| succ[v].contains(&h) && idom[v].is_some() && dominates(&idom, h, v))
        .collect();
    let body = body(&succ, h, &latches);
    let cont = g.add(Origin::Continue, Term::Jump(h));
    for &l in &latches {
        for (slot, t) in g.nodes[l].term.succ().into_iter().enumerate() {
            if t == h {
                g.nodes[l].term.retarget(slot, cont);
            }
        }
    }
    let mut exits: Vec<(usize, usize, usize)> = Vec::new();
    let mut targets: Vec<usize> = Vec::new();
    for &v in &body {
        for (slot, t) in g.nodes[v].term.succ().into_iter().enumerate() {
            if t != cont && !body.contains(&t) {
                exits.push((v, slot, t));
                if !targets.contains(&t) {
                    targets.push(t);
                }
            }
        }
    }
    let merge = match targets.len() {
        0 => {
            g.dead_merges += 1;
            g.add(Origin::DeadMerge, Term::Unreachable)
        }
        1 => g.add(Origin::Exit, Term::Jump(targets[0])),
        _ => g.add(Origin::Exit, Term::Switch(targets.clone())),
    };
    for (v, slot, t) in exits {
        g.nodes[v].term.retarget(slot, merge);
        if targets.len() > 1 {
            g.exit_arm
                .insert((v, slot), targets.iter().position(|&x| x == t).unwrap());
        }
    }
    // The header's own branch moves to a block of its own: a loop header carries no selection
    if !matches!(g.nodes[h].term, Term::Jump(_)) {
        let term = std::mem::replace(&mut g.nodes[h].term, Term::Unreachable);
        let origin = match g.nodes[h].origin {
            Origin::Block(b) => Origin::Branch(b),
            o => o,
        };
        let split = g.add(origin, term);
        g.nodes[split].base = g.nodes[h].base;
        for slot in 0..g.nodes[split].term.succ().len() {
            if let Some(arm) = g.exit_arm.remove(&(h, slot)) {
                g.exit_arm.insert((split, slot), arm);
            }
        }
        g.nodes[h].term = Term::Jump(split);
    }
    if g.nodes[h].merge != Merge::None {
        return Err(format!("block {h} heads two constructs"));
    }
    g.nodes[h].merge = Merge::Loop { merge, cont };
    Ok(())
}

fn selections(g: &mut Graph) -> Result<(), String> {
    let mut claimed: HashSet<usize> = HashSet::new();
    let mut loop_parts: HashSet<usize> = HashSet::new();
    for n in &g.nodes {
        if let Merge::Loop { merge, cont } = n.merge {
            claimed.insert(merge);
            loop_parts.insert(merge);
            loop_parts.insert(cont);
        }
    }
    let headers: HashSet<usize> = g
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| matches!(n.merge, Merge::Loop { .. }))
        .map(|(i, _)| i)
        .collect();
    let mut done: HashSet<usize> = HashSet::new();
    // Recomputed after a forwarding block, which moves post-dominators; a dead merge is an unreachable leaf and
    // changes neither tree
    let mut trees: Option<(Vec<Option<usize>>, Vec<usize>, Vec<Option<usize>>, usize)> = None;
    loop {
        let (idom, rpo, ipdom, exit) = trees.get_or_insert_with(|| {
            collapse(g);
            let succ = g.succ();
            let (idom, rpo) = dominators(&succ, 0);
            let (ipdom, exit) = post_dominators(&succ, &g.nodes);
            (idom, rpo, ipdom, exit)
        });
        let Some(b) = rpo.iter().copied().find(|&b| {
            !done.contains(&b) && matches!(g.nodes[b].term, Term::Branch(..) | Term::Switch(_))
        }) else {
            return Ok(());
        };
        done.insert(b);
        let pdom = match ipdom[b] {
            Some(p) if p != *exit && p != b => Some(p),
            _ => None,
        };
        let merge = match pdom {
            Some(p)
                if !loop_parts.contains(&p) && !claimed.contains(&p) && !headers.contains(&p) =>
            {
                p
            }
            Some(p) if !loop_parts.contains(&p) => {
                let f = forward(g, idom, b, p);
                trees = None;
                f
            }
            _ => {
                g.dead_merges += 1;
                g.add(Origin::DeadMerge, Term::Unreachable)
            }
        };
        claimed.insert(merge);
        g.nodes[b].merge = Merge::Selection(merge);
    }
}

// Immediate post-dominators with back edges cut (a continue block ends its loop body), and the virtual exit node
fn post_dominators(succ: &[Vec<usize>], nodes: &[Node]) -> (Vec<Option<usize>>, usize) {
    let n = succ.len();
    let exit = n;
    let mut rev = vec![Vec::new(); n + 1];
    for (v, s) in succ.iter().enumerate() {
        if matches!(nodes[v].origin, Origin::Continue) || s.is_empty() {
            rev[exit].push(v);
            continue;
        }
        for &w in s {
            rev[w].push(v);
        }
    }
    let (ipdom, _) = dominators(&rev, exit);
    (ipdom, exit)
}

// A block that takes over the edges into `p` from inside the construct `b` heads, so `b` merges there and `p` stays the
// merge of the construct that claimed it
fn forward(g: &mut Graph, idom: &[Option<usize>], b: usize, p: usize) -> usize {
    let f = g.add(Origin::Forward, Term::Jump(p));
    g.forwarders += 1;
    for v in 0..g.nodes.len() - 1 {
        if idom.get(v).copied().flatten().is_none() || !dominates(idom, b, v) || v == p {
            continue;
        }
        for (slot, t) in g.nodes[v].term.succ().into_iter().enumerate() {
            if t == p {
                g.nodes[v].term.retarget(slot, f);
            }
        }
    }
    f
}

// A branch whose arms now meet at one block is a jump there, unless they pick different arms of an exit dispatch
fn collapse(g: &mut Graph) {
    for v in 0..g.nodes.len() {
        if let Term::Branch(a, b) = g.nodes[v].term
            && a == b
            && g.exit_arm.get(&(v, 0)) == g.exit_arm.get(&(v, 1))
        {
            g.nodes[v].term = Term::Jump(a);
            if let Some(arm) = g.exit_arm.remove(&(v, 0)) {
                g.exit_arm.remove(&(v, 1));
                g.exit_arm.insert((v, 0), arm);
            }
        }
    }
}

fn order(g: &mut Graph) {
    let succ = g.succ();
    let mut order = rpo(&succ, 0);
    let mut reached: HashSet<usize> = order.iter().copied().collect();
    // Merges and continue targets nothing reaches still have to be declared, with what they lead to
    let mut i = 0;
    while i < order.len() {
        let v = order[i];
        let named = match g.nodes[v].merge {
            Merge::None => vec![],
            Merge::Selection(m) => vec![m],
            Merge::Loop { merge, cont } => vec![merge, cont],
        };
        for w in named.into_iter().chain(g.nodes[v].term.succ()) {
            if reached.insert(w) {
                order.push(w);
            }
        }
        i += 1;
    }
    g.order = order;
}

/// Edges that leave a selection other than to its merge or to the innermost enclosing loop's merge or continue
/// target, as (selection header, edge source, edge target)
pub fn violations(g: &Graph) -> Vec<(usize, usize, usize)> {
    let succ = g.succ();
    let n = succ.len();
    if n == 0 {
        return Vec::new();
    }
    let (idom, _) = dominators(&succ, 0);
    let reached = |v: usize| idom[v].is_some();
    // Dominator tree preorder: `a` dominates `v` exactly when v's number lies in a's subtree range
    let mut kids = vec![Vec::new(); n];
    for v in 0..n {
        if let Some(p) = idom[v]
            && p != v
        {
            kids[p].push(v);
        }
    }
    let mut pre = vec![usize::MAX; n];
    let mut end = vec![0; n];
    let mut by_pre = Vec::with_capacity(n);
    pre[0] = 0;
    by_pre.push(0);
    let mut stack = vec![(0usize, 0usize)];
    while let Some(&mut (v, ref mut i)) = stack.last_mut() {
        if let Some(&w) = kids[v].get(*i) {
            *i += 1;
            pre[w] = by_pre.len();
            by_pre.push(w);
            stack.push((w, 0));
        } else {
            end[v] = by_pre.len();
            stack.pop();
        }
    }
    let dom = |a: usize, v: usize| pre[a] <= pre[v] && pre[v] < end[a];
    let inside =
        |v: usize, h: usize, m: usize| reached(v) && dom(h, v) && !(reached(m) && dom(m, v));
    let members = |h: usize, m: usize| {
        let mut out: Vec<usize> = by_pre[pre[h]..end[h]]
            .iter()
            .copied()
            .filter(|&v| !(reached(m) && dom(m, v)))
            .collect();
        out.sort_unstable();
        out
    };
    let loops: Vec<(usize, usize, usize, usize)> = g
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(h, n)| match n.merge {
            Merge::Loop { merge, cont } if reached(h) => {
                Some((h, merge, cont, members(h, merge).len()))
            }
            _ => None,
        })
        .collect();
    let mut out = Vec::new();
    for (b, n) in g.nodes.iter().enumerate() {
        let Merge::Selection(m) = n.merge else {
            continue;
        };
        if !reached(b) {
            continue;
        }
        let innermost = loops
            .iter()
            .filter(|&&(h, lm, _, _)| h != b && inside(b, h, lm))
            .min_by_key(|&&(_, _, _, size)| size);
        for v in members(b, m) {
            // The enclosing loop's continue construct is not part of the selection, the back edge in it neither
            // (a branch to the continue target from an arm is a continue), and nor is what follows the loop's merge (a
            // branch there is a break): counting them sent loops whose latch branches to continue or exit, and code
            // after such a loop, to the dispatch loop
            if innermost.is_some_and(|&(_, lm, lc, _)| {
                (reached(lc) && dom(lc, v)) || (reached(lm) && dom(lm, v))
            }) {
                continue;
            }
            for &t in &succ[v] {
                let ok = t == m
                    || inside(t, b, m)
                    || innermost.is_some_and(|&(_, lm, lc, _)| t == lm || t == lc);
                if !ok {
                    out.push((b, v, t));
                }
            }
        }
    }
    out
}
