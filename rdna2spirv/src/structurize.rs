use std::collections::BTreeSet;
use victory_shader::hash::{HashMap, HashSet};

use victory_shader::structure::{LaneExit, Structured};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Term {
    Jump(usize),
    Branch(usize, usize),

    /// Arm `i` for edges whose `exit_arm` is `i` (a loop's exit dispatch)
    Switch(Vec<usize>),

    /// On the route register: the case whose value it holds, else `default`
    Route {
        default: usize,
        cases: Vec<(u32, usize)>,
    },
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

    /// Where the edges leaving a selection meet, sent on by the route register (route_exits)
    Route,

    /// The header of the loop of one iteration a selection runs in for route_exits
    Once,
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

#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub order: Vec<usize>,

    /// (node, successor slot) -> the arm of the exit dispatch that edge takes
    pub exit_arm: HashMap<(usize, usize), usize>,

    /// (node, successor slot) -> the value that edge leaves in the route register
    pub route_set: HashMap<(usize, usize), u32>,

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
            Term::Route { default, cases } => std::iter::once(*default)
                .chain(cases.iter().map(|&(_, t)| t))
                .collect(),
            Term::Return | Term::Unreachable => vec![],
        }
    }

    fn retarget(&mut self, slot: usize, to: usize) {
        match self {
            Term::Jump(t) => *t = to,
            Term::Branch(a, b) => *(if slot == 0 { a } else { b }) = to,
            Term::Switch(arms) => arms[slot] = to,
            Term::Route { default, .. } if slot == 0 => *default = to,
            Term::Route { cases, .. } => cases[slot - 1].1 = to,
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
/// `joins`: blocks never copied, where lanes from different paths meet and settle the console wave's registers
/// (emit/joins.rs path_joins): a copy would split them, each copy's merge seeing only its own lanes; route_exits
/// moves such a block behind a route node instead, where they arrive together
pub fn structurize_with_copies(
    blocks: usize,
    st: &Structured,
    sizes: &[usize],
    joins: &HashSet<usize>,
) -> Result<Graph, String> {
    structure_terms(lane_terms(blocks, st)?, sizes, joins)
}

fn structure_terms(terms: Vec<Term>, sizes: &[usize], joins: &HashSet<usize>) -> Result<Graph, String> {
    let mut base: Vec<(Origin, Term)> = terms
        .into_iter()
        .enumerate()
        .map(|(b, t)| (Origin::Block(b), t))
        .collect();
    let mut budget: usize = sizes.iter().sum();
    let mut g = build(&base)?;
    let mut first = usize::MAX;
    let mut best: Option<(usize, Graph)> = None;
    for _ in 0..COPY_ROUNDS {
        let v = violations(&g);
        if best.as_ref().is_none_or(|(n, _)| v.len() < *n) {
            best = Some((v.len(), g.clone()));
        }
        // Four times the violations it started with: diverging, the copies' successors reach more shared blocks (the large
        // FSPX programs, 178 to 1910 over ten rounds), and it takes the block-number form anyway. Some get worse for a
        // round before they converge, so a single worse round is no stop
        if v.is_empty() || v.len() > first.saturating_mul(4) {
            break;
        }
        first = first.min(v.len());
        let mut copies: HashMap<(usize, usize), usize> = HashMap::default();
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
            if joins.contains(&block) {
                continue;
            }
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
    if let Some((n, b)) = best
        && n < violations(&g).len()
    {
        g = b;
    }
    route(&mut g);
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

// Immediate dominators over the given successor lists from `entry` (entry's own is itself); None where unreachable.
// Semi-NCA (Georgiadis): a DFS preorder, semidominators by path-compressed evaluation, then each idom as the nearest
// ancestor of the DFS parent numbered at most the semidominator. The tree is unique, so it is the one Cooper, Harvey
// and Kennedy's iteration gave, without that iteration's walks up the idom chain for every predecessor in every pass.
pub(crate) fn dominators(succ: &[Vec<usize>], entry: usize) -> (Vec<Option<usize>>, Vec<usize>) {
    const NONE: usize = usize::MAX;
    let n = succ.len();
    let rpo = rpo(succ, entry);
    // Preorder numbers; vertices and DFS parents by number
    let mut num = vec![NONE; n];
    let mut vert = Vec::with_capacity(rpo.len());
    let mut parent = Vec::with_capacity(rpo.len());
    num[entry] = 0;
    vert.push(entry);
    parent.push(0);
    let mut stack = vec![(entry, 0usize)];
    while let Some(&mut (v, ref mut i)) = stack.last_mut() {
        if let Some(&w) = succ[v].get(*i) {
            *i += 1;
            if num[w] == NONE {
                num[w] = vert.len();
                parent.push(num[v]);
                vert.push(w);
                stack.push((w, 0));
            }
        } else {
            stack.pop();
        }
    }
    let m = vert.len();
    // Predecessors by number, in one flat array
    let mut start = vec![0usize; m + 1];
    for &v in &vert {
        for &w in &succ[v] {
            start[num[w] + 1] += 1;
        }
    }
    for k in 0..m {
        start[k + 1] += start[k];
    }
    let mut fill = start.clone();
    let mut preds = vec![0usize; start[m]];
    for &v in &vert {
        for &w in &succ[v] {
            preds[fill[num[w]]] = num[v];
            fill[num[w]] += 1;
        }
    }
    let mut semi: Vec<usize> = (0..m).collect();
    let mut label: Vec<usize> = (0..m).collect();
    let mut ancestor = vec![NONE; m];
    let mut path = Vec::new();
    for w in (1..m).rev() {
        for &v in &preds[start[w]..start[w + 1]] {
            // eval(v): the vertex of least semidominator on v's path in the linked forest, compressing the path
            let u = if ancestor[v] == NONE {
                v
            } else {
                let mut x = v;
                while ancestor[ancestor[x]] != NONE {
                    path.push(x);
                    x = ancestor[x];
                }
                while let Some(y) = path.pop() {
                    let a = ancestor[y];
                    if semi[label[a]] < semi[label[y]] {
                        label[y] = label[a];
                    }
                    ancestor[y] = ancestor[a];
                }
                label[v]
            };
            if semi[u] < semi[w] {
                semi[w] = semi[u];
            }
        }
        ancestor[w] = parent[w];
    }
    let mut idom_num = vec![0usize; m];
    for w in 1..m {
        let mut x = parent[w];
        while x > semi[w] {
            x = idom_num[x];
        }
        idom_num[w] = x;
    }
    let mut idom: Vec<Option<usize>> = vec![None; n];
    for w in 0..m {
        idom[vert[w]] = Some(vert[idom_num[w]]);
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
        0 => g.add(Origin::DeadMerge, Term::Unreachable),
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
    let mut claimed: HashSet<usize> = HashSet::default();
    let mut claimer: HashMap<usize, usize> = HashMap::default();
    let mut loop_parts: HashSet<usize> = HashSet::default();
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
    // The loops, fixed from here on: rejoin looks for the innermost one around a selection
    let loops: Vec<(usize, usize, usize)> = g
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(h, n)| match n.merge {
            Merge::Loop { merge, cont } => Some((h, merge, cont)),
            _ => None,
        })
        .collect();
    collapse(g);
    // Both trees once, then kept up to date through each forwarding block (Trees::forward). The selections are taken
    // in the reverse postorder of the graph as it is now: a forwarding block changes neither the order of the blocks
    // already there nor which of them branch, so one pass over that order sees them as a rebuilt order would.
    let mut trees = Trees::new(g);
    let check = std::env::var("RDNA2SPIRV_CHECK_TREES").is_ok_and(|v| v == "1");
    let mut next = 0;
    loop {
        let b = loop {
            let Some(&v) = trees.rpo.get(next) else { return Ok(()) };
            next += 1;
            if matches!(g.nodes[v].term, Term::Branch(..) | Term::Switch(_) | Term::Route { .. }) {
                break v;
            }
        };
        let (pdom, rejoined) = match trees.ipdom[b] {
            Some(p) if p == EXIT => (rejoin(g, &trees, &loops, b, &outer_merges(&claimer, &trees, b)), true),
            Some(p) if p != b => (Some(p), false),
            _ => (None, false),
        };
        // A selection inside this one that took the merge first gives it up for a forwarding block of its own:
        // forwarding this one's edges would take the inner one's with them, which then left it by the outer merge
        if let Some(p) = pdom
            && let Some(&c) = claimer.get(&p)
            && c != b
            && trees.dom(b, c)
        {
            let outer = outer_merges(&claimer, &trees, c);
            let f = trees.forward(g, c, p, &outer);
            if check {
                trees.check(g);
            }
            g.nodes[c].merge = Merge::Selection(f);
            claimed.insert(f);
            claimer.insert(f, c);
            claimed.remove(&p);
            claimer.remove(&p);
        }
        let merge = match pdom {
            Some(p)
                if !rejoined
                    && trees.dom(b, p)
                    && !loop_parts.contains(&p)
                    && !claimed.contains(&p)
                    && !headers.contains(&p) =>
            {
                p
            }
            Some(p) if !loop_parts.contains(&p) => {
                let outer = outer_merges(&claimer, &trees, b);
                let f = trees.forward(g, b, p, &outer);
                if check {
                    trees.check(g);
                }
                f
            }
            _ => {
                let d = g.add(Origin::DeadMerge, Term::Unreachable);
                trees.add_dead_merge(d);
                d
            }
        };
        claimed.insert(merge);
        claimer.insert(merge, b);
        g.nodes[b].merge = Merge::Selection(merge);
    }
}

// The merges of the selections around `b` already given one
fn outer_merges(claimer: &HashMap<usize, usize>, tree: &Trees, b: usize) -> Vec<usize> {
    claimer
        .iter()
        .filter(|&(&m, &h)| h != b && tree.inside(b, h, m))
        .map(|(&m, _)| m)
        .collect()
}

// Where a selection some of whose arms return goes on: the one block outside what it dominates that its blocks branch
// to, leaving out the innermost loop's back edge, continue construct, merge and what follows it. Merging there (through
// a forwarding block it dominates) keeps the code after an early return out of the selection; an unreachable merge
// made all of it part of the selection, and its branch to the enclosing merge an edge leaving it. An enclosing
// selection's merge `b` dominates is where its edges leave too, not a block of its own: looking past it merged `b`
// at what follows that merge and left the edge into it breaking out of two selections
fn rejoin(g: &Graph, tree: &Trees, loops: &[(usize, usize, usize)], b: usize, outer: &[usize]) -> Option<usize> {
    let innermost = loops
        .iter()
        .copied()
        .filter(|&(h, merge, _)| h != b && tree.inside(b, h, merge))
        .max_by_key(|&(h, _, _)| tree.pre[h]);
    let mut out = None;
    for v in tree.subtree(b) {
        if innermost.is_some_and(|(_, lm, lc)| tree.dom(lc, v) || tree.dom(lm, v))
            || outer.iter().any(|&m| tree.dom(m, v))
        {
            continue;
        }
        for t in g.nodes[v].term.succ() {
            if tree.dom(b, t) && !outer.contains(&t)
                || innermost.is_some_and(|(h, lm, lc)| t == h || t == lm || t == lc)
            {
                continue;
            }
            match out {
                None => out = Some(t),
                Some(x) if x == t => {}
                _ => return None,
            }
        }
    }
    out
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

// A branch whose arms now meet at one block is a jump there, unless they pick different arms of an exit dispatch or
// leave different routes; a route node's cases to its default go, and with them all of it but the jump
fn collapse(g: &mut Graph) {
    for v in 0..g.nodes.len() {
        collapse_one(g, v);
    }
}

fn collapse_one(g: &mut Graph, v: usize) {
    if let Term::Branch(a, b) = g.nodes[v].term
        && a == b
        && g.exit_arm.get(&(v, 0)) == g.exit_arm.get(&(v, 1))
        && g.route_set.get(&(v, 0)) == g.route_set.get(&(v, 1))
    {
        g.nodes[v].term = Term::Jump(a);
        if let Some(arm) = g.exit_arm.remove(&(v, 0)) {
            g.exit_arm.remove(&(v, 1));
            g.exit_arm.insert((v, 0), arm);
        }
        if let Some(r) = g.route_set.remove(&(v, 0)) {
            g.route_set.remove(&(v, 1));
            g.route_set.insert((v, 0), r);
        }
    }
    if let Term::Route { default, cases } = &mut g.nodes[v].term {
        let d = *default;
        cases.retain(|&(_, t)| t != d);
        if cases.is_empty() {
            g.nodes[v].term = Term::Jump(d);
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
    g.forwarders = order
        .iter()
        .filter(|&&v| g.nodes[v].origin == Origin::Forward)
        .count();
    g.dead_merges = order
        .iter()
        .filter(|&&v| g.nodes[v].origin == Origin::DeadMerge)
        .count();
    g.order = order;
}

// The dominator tree in preorder: `a` dominates `v` exactly when v's number lies in a's subtree range
struct Tree {
    idom: Vec<Option<usize>>,
    rpo: Vec<usize>,
    pre: Vec<usize>,
    end: Vec<usize>,
    by_pre: Vec<usize>,
}

impl Tree {
    fn new(succ: &[Vec<usize>]) -> Tree {
        let n = succ.len();
        let (idom, rpo) = dominators(succ, 0);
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
        Tree {
            idom,
            rpo,
            pre,
            end,
            by_pre,
        }
    }

    fn reached(&self, v: usize) -> bool {
        self.idom.get(v).is_some_and(|d| d.is_some())
    }

    fn dom(&self, a: usize, v: usize) -> bool {
        self.reached(a)
            && self.reached(v)
            && self.pre[a] <= self.pre[v]
            && self.pre[v] < self.end[a]
    }

    fn subtree(&self, a: usize) -> &[usize] {
        if !self.reached(a) {
            return &[];
        }
        &self.by_pre[self.pre[a]..self.end[a]]
    }

    fn inside(&self, v: usize, h: usize, m: usize) -> bool {
        self.dom(h, v) && !self.dom(m, v)
    }
}

/// The post-dominator tree's root, the virtual exit every return and continue block leads to
const EXIT: usize = usize::MAX - 1;

// Both trees of `selections`, kept up to date through each forwarding block instead of rebuilt (a large shader adds
// thousands of them, and rebuilding both trees after each was most of its translation time). Built once by `new`;
// `forward` makes the edit and updates the trees for exactly what it changed, `check` compares them with a rebuild.
//
// Dominators: the blocks of the last full build keep their preorder ranges, which stay right for them, as a
// forwarding block only puts a node on the edges into `p`. A forwarding block's strict dominators are its idom chain,
// and it dominates the blocks of the last full build only when it took over every edge into `p` (`wraps`).
struct Trees {
    /// Blocks at the last full build: they have preorder ranges and an order
    n0: usize,
    idom: Vec<Option<usize>>,
    pre: Vec<usize>,
    end: Vec<usize>,
    by_pre: Vec<usize>,
    rpo: Vec<usize>,
    /// For a block added since (index - n0): the block it became the immediate dominator of
    wraps: Vec<Option<usize>>,
    /// Immediate post-dominators with back edges cut, EXIT for the virtual exit; and their children
    ipdom: Vec<Option<usize>>,
    pkids: Vec<Vec<usize>>,
    /// Predecessors, one entry per edge
    preds: Vec<Vec<usize>>,
    /// Scratch marks for forward's search, by epoch
    seen: Vec<u32>,
    good: Vec<u32>,
    epoch: u32,
}

impl Trees {
    fn new(g: &Graph) -> Trees {
        let succ = g.succ();
        let n = succ.len();
        let t = Tree::new(&succ);
        let (raw, exit) = post_dominators(&succ, &g.nodes);
        let ipdom: Vec<Option<usize>> = raw[..n].iter().map(|d| d.map(|x| if x == exit { EXIT } else { x })).collect();
        let mut pkids = vec![Vec::new(); n];
        for (v, d) in ipdom.iter().enumerate() {
            if let Some(x) = *d
                && x != EXIT
                && x != v
            {
                pkids[x].push(v);
            }
        }
        let mut preds = vec![Vec::new(); n];
        for (v, s) in succ.iter().enumerate() {
            for &w in s {
                preds[w].push(v);
            }
        }
        Trees {
            n0: n,
            idom: t.idom,
            pre: t.pre,
            end: t.end,
            by_pre: t.by_pre,
            rpo: t.rpo,
            wraps: Vec::new(),
            ipdom,
            pkids,
            preds,
            seen: vec![0; n],
            good: vec![0; n],
            epoch: 0,
        }
    }

    fn reached(&self, v: usize) -> bool {
        self.idom.get(v).is_some_and(|d| d.is_some())
    }

    fn dom(&self, a: usize, v: usize) -> bool {
        if !self.reached(a) || !self.reached(v) {
            return false;
        }
        // A block added since is dominated through its idom chain
        let mut v = v;
        while v >= self.n0 {
            if a == v {
                return true;
            }
            v = self.idom[v].unwrap();
        }
        if a == v {
            return true;
        }
        // One added since dominates a block of the full build only through the block it took every edge into
        let mut a = a;
        while a >= self.n0 {
            match self.wraps[a - self.n0] {
                Some(q) => a = q,
                None => return false,
            }
            if a == v {
                return true;
            }
        }
        self.pre[a] <= self.pre[v] && self.pre[v] < self.end[a]
    }

    fn inside(&self, v: usize, h: usize, m: usize) -> bool {
        self.dom(h, v) && !self.dom(m, v)
    }

    /// The blocks `a` dominates
    fn subtree(&self, a: usize) -> Vec<usize> {
        if !self.reached(a) {
            return Vec::new();
        }
        let mut root = a;
        let mut out = Vec::new();
        if root >= self.n0 {
            out.push(root);
            while root >= self.n0 {
                match self.wraps[root - self.n0] {
                    Some(q) => {
                        root = q;
                        if root >= self.n0 {
                            out.push(root);
                        }
                    }
                    None => {
                        root = usize::MAX;
                        break;
                    }
                }
            }
        }
        if root != usize::MAX {
            out.extend_from_slice(&self.by_pre[self.pre[root]..self.end[root]]);
        }
        for v in self.n0..self.idom.len() {
            if !out.contains(&v) && self.dom(a, v) {
                out.push(v);
            }
        }
        out
    }

    fn nca(&self, x: usize, y: usize) -> usize {
        let mut a = x;
        while !self.dom(a, y) {
            a = self.idom[a].unwrap();
        }
        a
    }

    fn push(&mut self) {
        self.idom.push(None);
        self.ipdom.push(None);
        self.pkids.push(Vec::new());
        self.preds.push(Vec::new());
        self.wraps.push(None);
        self.seen.push(0);
        self.good.push(0);
    }

    fn reedge(&mut self, v: usize, old: &[usize], new: &[usize]) {
        for &t in old {
            if let Some(k) = self.preds[t].iter().position(|&q| q == v) {
                self.preds[t].swap_remove(k);
            }
        }
        for &t in new {
            self.preds[t].push(v);
        }
    }

    /// A dead merge: an unreachable block with no successors, whose post-dominator is the exit
    fn add_dead_merge(&mut self, d: usize) {
        self.push();
        debug_assert_eq!(d, self.idom.len() - 1);
        self.ipdom[d] = Some(EXIT);
    }

    // A block that takes over the edges into `p` from inside the construct `b` heads, so `b` merges there and `p` stays
    // the merge of the construct that claimed it. What follows the merge of a construct around `b` is not in b's (an
    // outer selection whose other arm returns has its merge dominated by `b`).
    fn forward(&mut self, g: &mut Graph, b: usize, p: usize, outer: &[usize]) -> usize {
        let f = g.add(Origin::Forward, Term::Jump(p));
        self.push();
        debug_assert_eq!(f, self.idom.len() - 1);
        let mut moved: Vec<usize> = self.preds[p].clone();
        moved.sort_unstable();
        moved.dedup();
        moved.retain(|&v| {
            v != f
                && v != p
                && self.reached(v)
                && self.dom(b, v)
                && !outer.iter().any(|&m| self.reached(m) && self.dom(m, v))
        });
        for &v in &moved {
            let old = g.nodes[v].term.succ();
            for (slot, &t) in old.iter().enumerate() {
                if t == p {
                    g.nodes[v].term.retarget(slot, f);
                }
            }
            collapse_one(g, v);
            let new = g.nodes[v].term.succ();
            self.reedge(v, &old, &new);
        }
        self.reedge(f, &[], &[p]);

        // Dominators: f under the nearest common dominator of the blocks it took edges from; p under f when f took
        // every edge into it. No other block's dominators change: each path through f was a path through p.
        if let Some((&first, rest)) = moved.split_first() {
            let d = rest.iter().fold(first, |d, &v| self.nca(d, v));
            self.idom[f] = Some(d);
            if self.reached(p) && !self.preds[p].iter().any(|&q| q != f && self.reached(q)) {
                self.idom[p] = Some(f);
                self.wraps[f - self.n0] = Some(p);
            }
        }

        // Post-dominators: f's is p. A block whose was p gets f when it can no longer reach p but through f; no other
        // block's changes (one with another post-dominator reaches it, and from it p, as before)
        if self.ipdom[p].is_none() {
            return f;
        }
        self.ipdom[f] = Some(p);
        let kids = std::mem::take(&mut self.pkids[p]);
        let reach = self.reach_avoiding(g, &kids, p, f);
        let (stay, go): (Vec<usize>, Vec<usize>) = kids.into_iter().partition(|&u| reach(u));
        drop(reach);
        for &u in &go {
            self.ipdom[u] = Some(f);
        }
        self.pkids[p] = stay;
        self.pkids[p].push(f);
        self.pkids[f] = go;
        f
    }

    /// Which of `from` reach `p` in the post-dominator graph (back edges cut) without passing `f`: every block met
    /// on the way is one `p` post-dominates
    fn reach_avoiding(&mut self, g: &Graph, from: &[usize], p: usize, f: usize) -> impl Fn(usize) -> bool + '_ {
        self.epoch += 1;
        let epoch = self.epoch;
        let cut = |v: usize| -> Vec<usize> {
            if matches!(g.nodes[v].origin, Origin::Continue) {
                Vec::new()
            } else {
                g.nodes[v].term.succ()
            }
        };
        let mut region = Vec::new();
        let mut stack: Vec<usize> = from.to_vec();
        while let Some(w) = stack.pop() {
            if w == p || w == f || self.seen[w] == epoch {
                continue;
            }
            self.seen[w] = epoch;
            region.push(w);
            stack.extend(cut(w));
        }
        let mut queue: Vec<usize> = region.iter().copied().filter(|&w| cut(w).contains(&p)).collect();
        while let Some(w) = queue.pop() {
            if self.good[w] == epoch {
                continue;
            }
            self.good[w] = epoch;
            for &q in &self.preds[w] {
                if self.seen[q] == epoch && self.good[q] != epoch && !matches!(g.nodes[q].origin, Origin::Continue) {
                    queue.push(q);
                }
            }
        }
        move |u: usize| self.good[u] == epoch
    }

    /// RDNA2SPIRV_CHECK_TREES=1: both trees and the order against a full rebuild, panicking at the first difference
    fn check(&self, g: &Graph) {
        let mut h = g.clone();
        collapse(&mut h);
        for (v, (a, b)) in g.nodes.iter().zip(&h.nodes).enumerate() {
            assert!(a.term == b.term, "collapse left block {v} for a rebuild to change");
        }
        let fresh = Trees::new(g);
        for v in 0..g.nodes.len() {
            assert_eq!(self.idom[v], fresh.idom[v], "idom of {v}");
            assert_eq!(self.ipdom[v], fresh.ipdom[v], "ipdom of {v}");
            if let Some(d) = fresh.idom[v]
                && d != v
            {
                assert!(self.dom(d, v) && !self.dom(v, d), "dominance between {d} and {v}");
            }
        }
        let old: Vec<usize> = fresh.rpo.iter().copied().filter(|&v| v < self.n0).collect();
        assert_eq!(old, self.rpo, "order of the blocks of the full build");
    }
}

// The selections and loops of a structured graph, by dominance
struct Shape {
    succ: Vec<Vec<usize>>,
    t: Tree,
    loop_parts: HashSet<usize>,
    /// (header, merge, the innermost enclosing loop's merge and continue target)
    sels: Vec<(usize, usize, Option<(usize, usize)>)>,
    sel_of: HashMap<usize, usize>,
}

impl Shape {
    fn new(g: &Graph) -> Shape {
        let succ = g.succ();
        let t = Tree::new(&succ);
        let mut loop_parts = HashSet::default();
        let loops: Vec<(usize, usize, usize, usize)> = g
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(h, n)| match n.merge {
                Merge::Loop { merge, cont } if t.reached(h) => {
                    loop_parts.extend([h, merge, cont]);
                    let size = t.subtree(h).iter().filter(|&&v| !t.dom(merge, v)).count();
                    Some((h, merge, cont, size))
                }
                _ => None,
            })
            .collect();
        let mut sels = Vec::new();
        let mut sel_of = HashMap::default();
        for (b, n) in g.nodes.iter().enumerate() {
            let Merge::Selection(m) = n.merge else {
                continue;
            };
            if !t.reached(b) {
                continue;
            }
            let innermost = loops
                .iter()
                .filter(|&&(h, lm, _, _)| h != b && t.inside(b, h, lm))
                .min_by_key(|&&(_, _, _, size)| size)
                .map(|&(_, lm, lc, _)| (lm, lc));
            sel_of.insert(b, sels.len());
            sels.push((b, m, innermost));
        }
        Shape {
            succ,
            t,
            loop_parts,
            sels,
            sel_of,
        }
    }

    // The enclosing loop's continue construct is not part of the selection, the back edge in it neither (a branch to
    // the continue target from an arm is a continue), and nor is what follows the loop's merge (a branch there is a
    // break): counting them sent loops whose latch branches to continue or exit, and code after such a loop, to the
    // dispatch loop
    fn member(&self, s: usize, v: usize) -> bool {
        let (h, m, lp) = self.sels[s];
        self.t.inside(v, h, m) && !lp.is_some_and(|(lm, lc)| self.t.dom(lc, v) || self.t.dom(lm, v))
    }

    fn legal(&self, s: usize, to: usize) -> bool {
        let (h, m, lp) = self.sels[s];
        to == m || self.t.inside(to, h, m) || lp.is_some_and(|(lm, lc)| to == lm || to == lc)
    }

    fn violations(&self) -> Vec<(usize, usize, usize)> {
        let mut out = Vec::new();
        for (s, &(h, _, _)) in self.sels.iter().enumerate() {
            let mut members: Vec<usize> = self
                .t
                .subtree(h)
                .iter()
                .copied()
                .filter(|&v| self.member(s, v))
                .collect();
            members.sort_unstable();
            for &v in &members {
                for &to in &self.succ[v] {
                    if !self.legal(s, to) {
                        out.push((h, v, to));
                    }
                }
            }
            // An edge into the construct from outside other than to its header: from what follows its merge, to a
            // block the header still dominates
            for &v in self.t.subtree(h) {
                if self.member(s, v) || self.t.dom(h, v) && !self.t.reached(v) {
                    continue;
                }
                for &to in &self.succ[v] {
                    if to != h && self.member(s, to) && !self.t.dom(to, v) {
                        out.push((h, v, to));
                    }
                }
            }
        }
        out
    }

    // An edge of violations() that enters the selection instead of leaving it
    fn enters(&self, h: usize, v: usize, to: usize) -> bool {
        let s = self.sel_of[&h];
        !self.member(s, v) && self.member(s, to)
    }

    // The selections `v` is a member of, innermost first
    fn enclosing(&self, v: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut a = v;
        loop {
            if let Some(&s) = self.sel_of.get(&a)
                && self.member(s, v)
            {
                out.push(s);
            }
            match self.t.idom[a] {
                Some(p) if p != a => a = p,
                _ => return out,
            }
        }
    }
}

/// Edges that leave a selection other than to its merge or to the innermost enclosing loop's merge or continue
/// target, as (selection header, edge source, edge target)
pub fn violations(g: &Graph) -> Vec<(usize, usize, usize)> {
    if g.nodes.is_empty() {
        return Vec::new();
    }
    Shape::new(g).violations()
}

/// At most this many rounds of route_exits, and this many in a row that leave no fewer violations
const ROUTE_ROUNDS: usize = 64;
const ROUTE_STALE: usize = 4;

// route_exits until no edge leaves its selections the wrong way, keeping the graph with the fewest that do
fn route(g: &mut Graph) {
    let mut best_v = violations(g).len();
    if best_v == 0 {
        return;
    }
    let mut best = g.clone();
    let mut stale = 0;
    for _ in 0..ROUTE_ROUNDS {
        if !route_exits(g) {
            break;
        }
        reset_selections(g);
        if selections(g).is_err() {
            break;
        }
        let v = violations(g).len();
        if v < best_v {
            best_v = v;
            best = g.clone();
            stale = 0;
            if v == 0 {
                break;
            }
        } else {
            stale += 1;
            if stale >= ROUTE_STALE {
                break;
            }
        }
    }
    *g = best;
    case_blocks(g);
    order(g);
}

// A switch's targets lie in its construct (or are its merge): a route node's edge to what it does not dominate, the
// break to an outer loop's merge, goes through a block of its own
fn case_blocks(g: &mut Graph) {
    let tree = Tree::new(&g.succ());
    for r in 0..g.nodes.len() {
        if !tree.reached(r) || !matches!(g.nodes[r].term, Term::Route { .. }) {
            continue;
        }
        let merge = match g.nodes[r].merge {
            Merge::Selection(m) => Some(m),
            _ => None,
        };
        for (slot, w) in g.nodes[r].term.succ().into_iter().enumerate() {
            if Some(w) != merge && !tree.dom(r, w) {
                let stub = g.add(Origin::Forward, Term::Jump(w));
                g.nodes[r].term.retarget(slot, stub);
            }
        }
    }
}

/// One round: a selection some edge leaves the wrong way runs inside a loop of one iteration, whose merge is a route
/// node: every edge out of the selection becomes a break to it, with the target's node number + 1 in the route register
/// (0 for the selection's own merge), and the route node branches on to the target. The selection wrapped is the
/// outermost one the edge may not leave. A target that is a join inside the innermost selection all its edges come
/// from (`if (a) X; else if (b) X; else Y`, X in neither arm's construct) moves after that selection, behind the route
/// node, with what it dominates. False when nothing changed
fn route_exits(g: &mut Graph) -> bool {
    if g.nodes.is_empty() {
        return false;
    }
    let shape = Shape::new(g);
    let viol = shape.violations();
    if viol.is_empty() {
        return false;
    }
    let tree = &shape.t;
    let n = g.nodes.len();
    let mut preds: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for v in 0..n {
        if tree.reached(v) {
            for (slot, &w) in shape.succ[v].iter().enumerate() {
                preds[w].push((v, slot));
            }
        }
    }
    // Selection -> the targets that move behind its route node
    let mut wraps: HashMap<usize, Vec<usize>> = HashMap::default();
    let mut lifts: HashMap<usize, Option<usize>> = HashMap::default();
    for &(h, v, t) in &viol {
        if shape.enters(h, v, t) {
            let movable = t != 0
                && !shape.loop_parts.contains(&t)
                && !matches!(
                    g.nodes[t].origin,
                    Origin::Route | Origin::Exit | Origin::Continue
                );
            if movable {
                let w = wraps.entry(shape.sel_of[&h]).or_default();
                if !w.contains(&t) {
                    w.push(t);
                }
            }
            continue;
        }
        let tp: Vec<usize> = preds[t]
            .iter()
            .map(|&(p, _)| p)
            .filter(|&p| !tree.dom(t, p))
            .collect();
        let lift = *lifts.entry(t).or_insert_with(|| {
            (t != 0
                && !shape.loop_parts.contains(&t)
                && !matches!(
                    g.nodes[t].origin,
                    Origin::Route | Origin::Exit | Origin::Continue
                ))
            .then(|| {
                shape
                    .enclosing(tp[0])
                    .into_iter()
                    .find(|&s| tp.iter().all(|&q| shape.member(s, q)))
            })
            .flatten()
            .filter(|&s| {
                let (h, m, _) = shape.sels[s];
                tree.inside(t, h, m)
            })
        });
        match lift {
            Some(c) => {
                let w = wraps.entry(c).or_default();
                if !w.contains(&t) {
                    w.push(t);
                }
            }
            None => {
                let Some(s) = shape
                    .enclosing(v)
                    .into_iter()
                    .filter(|&s| !shape.legal(s, t))
                    .last()
                else {
                    continue;
                };
                wraps.entry(s).or_default();
            }
        }
    }
    // Only the outermost of nested ones this round
    let chosen: Vec<usize> = wraps
        .keys()
        .copied()
        .filter(|&s| {
            let h = shape.sels[s].0;
            !wraps.keys().any(|&o| o != s && shape.member(o, h))
        })
        .collect();
    if chosen.is_empty() {
        return false;
    }
    // In a fixed order: the same program gives the same module, which the shader caches key on
    let mut chosen = chosen;
    chosen.sort_unstable();
    for s in chosen {
        wrap(g, &shape, &preds, s, &wraps[&s]);
    }
    true
}

fn wrap(g: &mut Graph, shape: &Shape, preds: &[Vec<(usize, usize)>], s: usize, moved: &[usize]) {
    let tree = &shape.t;
    let (header_of, m, _) = shape.sels[s];
    let mut h = header_of;
    // The entry stays node 0 and a loop's merge where its breaks go: the branch moves to a block of its own, as a loop
    // header's does, and the new loop starts there
    let split = h == 0 || shape.loop_parts.contains(&h);
    if split {
        let term = std::mem::replace(&mut g.nodes[h].term, Term::Unreachable);
        let origin = match g.nodes[h].origin {
            Origin::Block(b) => Origin::Branch(b),
            o => o,
        };
        let b = g.add(origin, term);
        g.nodes[b].base = g.nodes[h].base;
        for slot in 0..g.nodes[b].term.succ().len() {
            if let Some(a) = g.exit_arm.remove(&(h, slot)) {
                g.exit_arm.insert((b, slot), a);
            }
            if let Some(r) = g.route_set.remove(&(h, slot)) {
                g.route_set.insert((b, slot), r);
            }
        }
        h = b;
    }
    let default = if matches!(g.nodes[m].origin, Origin::DeadMerge) || moved.contains(&m) {
        usize::MAX
    } else {
        m
    };
    let lm = g.add(
        Origin::Route,
        Term::Route {
            default,
            cases: Vec::new(),
        },
    );
    let header = g.add(Origin::Once, Term::Jump(h));
    let cont = g.add(Origin::Continue, Term::Jump(header));
    g.nodes[header].merge = Merge::Loop { merge: lm, cont };
    g.loops += 1;
    if split {
        g.nodes[header_of].term = Term::Jump(header);
    } else {
        for &(p, slot) in &preds[h] {
            g.nodes[p].term.retarget(slot, header);
        }
    }
    let mut members: Vec<usize> = tree
        .subtree(header_of)
        .iter()
        .copied()
        .filter(|&v| {
            shape.member(s, v)
                && !(split && v == header_of)
                && !moved.iter().any(|&t| tree.dom(t, v))
        })
        .collect();
    if split {
        members.push(h);
    }
    for v in members {
        let now = g.nodes[v].term.succ();
        for (slot, w) in now.into_iter().enumerate() {
            // An edge another wrap of this round moved waits for the next
            if v < shape.succ.len() && shape.succ[v].get(slot) != Some(&w) {
                continue;
            }
            // The enclosing loop's continue target and merge too: inside the new loop they are no break or continue
            let leaves = moved.contains(&w) || (w != lm && w != h && !shape.member(s, w));
            if !leaves {
                continue;
            }
            // A value this edge already leaves for a route node further on stays: the break goes to a block that sets
            // it again on the way there
            let carried = match &g.nodes[v].term {
                Term::Route { cases, .. } if slot > 0 => Some(cases[slot - 1].0),
                Term::Route { .. } => None,
                _ => g.route_set.get(&(v, slot)).copied(),
            };
            let w = match carried {
                Some(r) => {
                    let stub = g.add(Origin::Forward, Term::Jump(w));
                    g.route_set.insert((stub, 0), r);
                    stub
                }
                None => w,
            };
            let value = if w == m && !moved.contains(&w) {
                0
            } else {
                w as u32 + 1
            };
            if value != 0
                && let Term::Route { cases, .. } = &mut g.nodes[lm].term
                && !cases.iter().any(|&(k, _)| k == value)
            {
                cases.push((value, w));
            }
            redirect(g, v, slot, lm, value);
        }
    }
    if let Term::Route { default, cases } = &mut g.nodes[lm].term
        && *default == usize::MAX
    {
        *default = cases.first().map_or(m, |&(_, t)| t);
    }
}

// Send one edge to a route node with `value`: a route node passes the value it switched on, so its edge only goes
// there directly when that is the value
fn redirect(g: &mut Graph, v: usize, slot: usize, to: usize, value: u32) {
    if let Term::Route { cases, .. } = &g.nodes[v].term {
        let carried = if slot == 0 { 0 } else { cases[slot - 1].0 };
        if carried != value {
            let stub = g.add(Origin::Forward, Term::Jump(to));
            g.route_set.insert((stub, 0), value);
            g.nodes[v].term.retarget(slot, stub);
            return;
        }
    } else {
        g.route_set.insert((v, slot), value);
    }
    g.nodes[v].term.retarget(slot, to);
}

// Selections are made again after route_exits: their merges go, and so do the forwarding blocks that only pass an edge
// on (selections makes the ones still needed)
fn reset_selections(g: &mut Graph) {
    for n in &mut g.nodes {
        if matches!(n.merge, Merge::Selection(_)) {
            n.merge = Merge::None;
        }
    }
    let n = g.nodes.len();
    let fwd: Vec<Option<usize>> = (0..n)
        .map(|f| match (g.nodes[f].origin, &g.nodes[f].term) {
            (Origin::Forward, Term::Jump(p))
                if !g.route_set.contains_key(&(f, 0)) && !g.exit_arm.contains_key(&(f, 0)) =>
            {
                Some(*p)
            }
            _ => None,
        })
        .collect();
    let resolve = |mut v: usize| {
        for _ in 0..n {
            match fwd[v] {
                Some(p) => v = p,
                None => break,
            }
        }
        v
    };
    for v in 0..n {
        if fwd[v].is_some() {
            continue;
        }
        for (slot, t) in g.nodes[v].term.succ().into_iter().enumerate() {
            let to = resolve(t);
            if to != t {
                g.nodes[v].term.retarget(slot, to);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    // The arm block `b` takes on its `k`th visit
    fn decide(seed: u64, b: usize, k: usize) -> usize {
        let mut r = Rng(seed ^ (b as u64).wrapping_mul(0x9e37_79b9) ^ (k as u64) << 40);
        r.next();
        (r.next() & 1) as usize
    }

    const STEPS: usize = 4000;

    fn walk_terms(terms: &[Term], seed: u64) -> Vec<usize> {
        let mut seen = vec![0; terms.len()];
        let (mut v, mut out) = (0, Vec::new());
        while out.len() < STEPS {
            out.push(v);
            let k = seen[v];
            seen[v] += 1;
            v = match terms[v] {
                Term::Jump(t) => t,
                Term::Branch(a, c) => [a, c][decide(seed, v, k)],
                _ => break,
            };
        }
        out
    }

    fn walk_graph(g: &Graph, blocks: usize, seed: u64) -> Vec<usize> {
        let mut seen = vec![0; blocks];
        let (mut v, mut out) = (0, Vec::new());
        let (mut sel, mut route) = (0usize, 0u32);
        let mut k = 0;
        for _ in 0..STEPS * 64 {
            if out.len() >= STEPS {
                break;
            }
            let n = &g.nodes[v];
            match n.origin {
                Origin::Block(b) => {
                    out.push(b);
                    k = seen[b];
                    seen[b] += 1;
                }
                Origin::Branch(b) => k = seen[b] - 1,
                _ => {}
            }
            let slot = match &n.term {
                Term::Jump(_) => 0,
                Term::Branch(..) => {
                    let (Origin::Block(b) | Origin::Branch(b)) = n.origin else {
                        panic!("branch node {v} {:?}", n.origin)
                    };
                    decide(seed, b, k)
                }
                Term::Switch(_) => sel,
                Term::Route { cases, .. } => cases
                    .iter()
                    .position(|&(c, _)| c == route)
                    .map_or(0, |i| i + 1),
                Term::Return | Term::Unreachable => break,
            };
            if let Some(&a) = g.exit_arm.get(&(v, slot)) {
                sel = a;
            }
            // As the emitter stores it: a slot that sets nothing takes the first value another slot sets
            let sets: Vec<u32> = (0..n.term.succ().len())
                .filter_map(|s| g.route_set.get(&(v, s)).copied())
                .collect();
            if let Some(&r) = g.route_set.get(&(v, slot)).or(sets.first()) {
                route = r;
            }
            v = n.term.succ()[slot];
        }
        out
    }

    // A forward graph with some loops: edges to later blocks, back edges from blocks their target dominates
    fn random_terms(r: &mut Rng, n: usize) -> Vec<Term> {
        let mut terms: Vec<Term> = (0..n)
            .map(|i| {
                if i + 1 == n {
                    return Term::Return;
                }
                let far = |r: &mut Rng| i + 1 + r.below((n - i - 1).min(12));
                match r.below(10) {
                    0 => Term::Return,
                    1..=4 => Term::Jump(far(r)),
                    _ => {
                        let (a, c) = (far(r), far(r));
                        if a == c {
                            Term::Jump(a)
                        } else {
                            Term::Branch(a, c)
                        }
                    }
                }
            })
            .collect();
        for _ in 0..r.below(4) {
            let succ: Vec<Vec<usize>> = terms.iter().map(|t| t.succ()).collect();
            let (idom, _) = dominators(&succ, 0);
            let j = 1 + r.below(n - 1);
            if idom[j].is_none() {
                continue;
            }
            let Term::Jump(t) = terms[j] else { continue };
            let mut h = j;
            for _ in 0..r.below(4) {
                if let Some(p) = idom[h].filter(|&p| p != 0) {
                    h = p;
                }
            }
            if h != 0 && h != t {
                terms[j] = Term::Branch(h, t);
            }
        }
        terms
    }

    #[test]
    fn routed_graphs_take_the_lane_paths() {
        let mut r = Rng(7);
        let (mut structured, mut total) = (0, 0);
        for case in 0..20000 {
            let n = 4 + r.below(40);
            let terms = random_terms(&mut r, n);
            let sizes = vec![1000; n];
            let Ok(g) = structure_terms(terms.clone(), &sizes, &HashSet::default()) else {
                continue;
            };
            total += 1;
            if violations(&g).is_empty() {
                structured += 1;
            }
            for seed in 0..8 {
                let want = walk_terms(&terms, seed);
                let got = walk_graph(&g, n, seed);
                if got != want {
                    for (i, n) in g.nodes.iter().enumerate() {
                        let rs: Vec<_> = (0..4)
                            .filter_map(|s| g.route_set.get(&(i, s)).map(|r| (s, *r)))
                            .collect();
                        let ea: Vec<_> = (0..4)
                            .filter_map(|s| g.exit_arm.get(&(i, s)).map(|r| (s, *r)))
                            .collect();
                        eprintln!(
                            "{i}: {:?} {:?} {:?} route {rs:?} arm {ea:?}",
                            n.origin, n.merge, n.term
                        );
                    }
                }
                assert_eq!(got, want, "case {case} seed {seed} terms {terms:?}");
            }
        }
        eprintln!("{structured} of {total} structured");
        assert!(
            structured * 10 >= total * 9,
            "{structured} of {total} structured"
        );
    }

    // if (a) X; else if (b) X; else Y, with X too large to copy
    #[test]
    fn shared_arm_is_structured() {
        let terms = vec![
            Term::Branch(2, 1),
            Term::Branch(2, 3),
            Term::Jump(4),
            Term::Jump(4),
            Term::Return,
        ];
        let g = structure_terms(terms.clone(), &[1000; 5], &HashSet::default()).unwrap();
        assert!(violations(&g).is_empty());
        for seed in 0..8 {
            assert_eq!(walk_graph(&g, 5, seed), walk_terms(&terms, seed));
        }
    }
}
