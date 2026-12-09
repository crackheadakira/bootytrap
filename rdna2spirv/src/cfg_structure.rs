//! A control-flow graph as nested loops and guards driven by a block-number variable (`tools/cfg_structure.py`;
//! the scheme is described in that module's docstring), and node splitting for irreducible graphs.

use std::collections::BTreeSet;
use victory_shader::hash::{HashMap, HashSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Item {
    /// Run block b.
    Block(usize),
    /// If pc == b: run the items.
    Guard(usize, Vec<Item>),
    /// Repeat the items (which start with block b) for as long as pc == b afterwards.
    Loop(usize, Vec<Item>),
}

struct Order {
    rpo: Vec<usize>,
    back: Vec<(usize, usize)>,
    preds: HashMap<usize, Vec<usize>>,
}

/// `_order`: reverse postorder from block 0, the retreating edges of that walk, the predecessors of each block.
fn order(succ: &[Vec<usize>]) -> Order {
    let mut state: HashMap<usize, u8> = HashMap::from_iter([(0, 1)]);
    let mut post = Vec::new();
    let mut back = Vec::new();
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)]; // (node, next successor index)
    while let Some(&mut (v, ref mut i)) = stack.last_mut() {
        let mut pushed = None;
        while *i < succ[v].len() {
            let w = succ[v][*i];
            *i += 1;
            match state.get(&w) {
                None => {
                    state.insert(w, 1);
                    pushed = Some(w);
                    break;
                }
                Some(1) => back.push((v, w)),
                _ => {}
            }
        }
        match pushed {
            Some(w) => stack.push((w, 0)),
            None => {
                state.insert(v, 2);
                post.push(v);
                stack.pop();
            }
        }
    }
    let rpo: Vec<usize> = post.into_iter().rev().collect();
    let mut preds: HashMap<usize, Vec<usize>> = HashMap::default();
    for &v in &rpo {
        for &w in &succ[v] {
            preds.entry(w).or_default().push(v);
        }
    }
    Order { rpo, back, preds }
}

struct Dom {
    idom: HashMap<usize, usize>,
    pos: HashMap<usize, usize>,
}

impl Dom {
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        while self.pos[&b] > self.pos[&a] {
            b = self.idom[&b];
        }
        a == b
    }
}

/// `_dominators`: Cooper, Harvey and Kennedy.
fn dominators(rpo: &[usize], preds: &HashMap<usize, Vec<usize>>) -> Dom {
    let pos: HashMap<usize, usize> = rpo.iter().enumerate().map(|(i, v)| (*v, i)).collect();
    let mut idom: HashMap<usize, usize> = HashMap::from_iter([(rpo[0], rpo[0])]);
    let mut changed = true;
    let empty = Vec::new();
    while changed {
        changed = false;
        for &v in &rpo[1..] {
            let mut new: Option<usize> = None;
            for &p in preds.get(&v).unwrap_or(&empty) {
                if !idom.contains_key(&p) {
                    continue;
                }
                let Some(cur) = new else {
                    new = Some(p);
                    continue;
                };
                let (mut a, mut b) = (p, cur);
                while a != b {
                    while pos[&a] > pos[&b] {
                        a = idom[&a];
                    }
                    while pos[&b] > pos[&a] {
                        b = idom[&b];
                    }
                }
                new = Some(a);
            }
            if idom.get(&v).copied() != new {
                match new {
                    Some(n) => {
                        idom.insert(v, n);
                    }
                    None => {
                        idom.remove(&v);
                    }
                }
                changed = true;
            }
        }
    }
    Dom { idom, pos }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Member {
    B(usize),
    L(usize),
}

impl Member {
    fn x(self) -> usize {
        match self {
            Member::B(x) | Member::L(x) => x,
        }
    }
}

/// `structure(succ)`: the tree, or None when the graph is irreducible.
pub fn structure(succ: &[Vec<usize>]) -> Option<Vec<Item>> {
    let o = order(succ);
    let d = dominators(&o.rpo, &o.preds);
    if !o.back.iter().all(|&(v, w)| d.dominates(w, v)) {
        return None;
    }
    // Natural loops (in the order their back edges were found), and the innermost loop each block is in.
    let mut bodies: Vec<(usize, HashSet<usize>)> = Vec::new();
    let empty = Vec::new();
    for &(v, h) in &o.back {
        let idx = match bodies.iter().position(|(k, _)| *k == h) {
            Some(i) => i,
            None => {
                bodies.push((h, HashSet::from_iter([h])));
                bodies.len() - 1
            }
        };
        let body = &mut bodies[idx].1;
        let mut work = vec![v];
        while let Some(x) = work.pop() {
            if body.insert(x) {
                work.extend(o.preds.get(&x).unwrap_or(&empty).iter().copied());
            }
        }
    }
    let body_of =
        |h: usize| -> &HashSet<usize> { &bodies.iter().find(|(k, _)| *k == h).unwrap().1 };
    let mut inner: HashMap<usize, usize> = HashMap::default();
    let mut by_size: Vec<usize> = bodies.iter().map(|(h, _)| *h).collect();
    by_size.sort_by_key(|h| body_of(*h).len()); // stable: ties keep insertion order
    for h in &by_size {
        for x in body_of(*h) {
            inner.entry(*x).or_insert(*h);
        }
    }
    let mut outer: HashMap<usize, Option<usize>> = HashMap::default();
    for (h, _) in &bodies {
        let around = bodies.iter().filter(|(g, b)| g != h && b.contains(h));
        // min() keeps the first of equal keys, in bodies' order
        let mut best: Option<(usize, usize)> = None;
        for (g, b) in around {
            if best.is_none_or(|(_, n)| b.len() < n) {
                best = Some((*g, b.len()));
            }
        }
        outer.insert(*h, best.map(|(g, _)| g));
    }
    let member = |x: usize, region: Option<usize>| -> Member {
        let mut lp = inner.get(&x).copied();
        if lp == region {
            return Member::B(x);
        }
        while outer[&lp.unwrap()] != region {
            lp = outer[&lp.unwrap()];
        }
        Member::L(lp.unwrap())
    };
    let mut children: HashMap<Member, Vec<Member>> = HashMap::default();
    for &x in &o.rpo[1..] {
        let region = inner.get(&x).copied();
        if region == Some(x) {
            let parent = member(d.idom[&x], outer[&x]);
            children.entry(parent).or_default().push(Member::L(x));
        } else {
            let parent = member(d.idom[&x], region);
            children.entry(parent).or_default().push(Member::B(x));
        }
    }

    // Built iteratively, hoisting dominated tail continuations out of enclosing guards (see the Python).
    const MAX_GUARD_DEPTH: usize = 16;
    // Lists are kept in an arena so tasks can name them.
    let mut lists: Vec<Vec<Pending>> = vec![Vec::new()];
    enum Pending {
        Block(usize),
        Guard(usize, usize),
        Loop(usize, usize),
    }
    enum Task {
        OpenGuard {
            parent: usize,
            m: Member,
            depth: usize,
        },
        Emit {
            out: usize,
            parent: Option<usize>,
            m: Member,
            depth: usize,
        },
    }
    let start = if bodies.iter().any(|(h, _)| *h == 0) {
        Member::L(0)
    } else {
        Member::B(0)
    };
    let mut stack = vec![Task::Emit {
        out: 0,
        parent: None,
        m: start,
        depth: 0,
    }];
    while let Some(task) = stack.pop() {
        match task {
            Task::OpenGuard { parent, m, depth } => {
                lists.push(Vec::new());
                let g = lists.len() - 1;
                lists[parent].push(Pending::Guard(m.x(), g));
                stack.push(Task::Emit {
                    out: g,
                    parent: Some(parent),
                    m,
                    depth,
                });
            }
            Task::Emit {
                out,
                parent,
                m,
                depth,
            } => {
                let mut below = children.get(&m).cloned().unwrap_or_default();
                below.sort_by_key(|c| d.pos[&c.x()]);
                let mut lbody = None;
                match m {
                    Member::L(x) => {
                        lists.push(Vec::new());
                        let l = lists.len() - 1;
                        lists[out].push(Pending::Loop(x, l));
                        lbody = Some(l);
                    }
                    Member::B(x) => lists[out].push(Pending::Block(x)),
                }
                if matches!(m, Member::B(_)) && below.len() == 1 && succ[m.x()] == [below[0].x()] {
                    stack.push(Task::Emit {
                        out,
                        parent,
                        m: below[0],
                        depth,
                    });
                } else {
                    let hoist = parent.is_some()
                        && !below.is_empty()
                        && (below.len() >= 2
                            || matches!(m, Member::L(_))
                            || depth >= MAX_GUARD_DEPTH);
                    let inner_list: &[Member] = if hoist {
                        stack.push(Task::OpenGuard {
                            parent: parent.unwrap(),
                            m: *below.last().unwrap(),
                            depth,
                        });
                        &below[..below.len() - 1]
                    } else {
                        &below
                    };
                    for c in inner_list.iter().rev() {
                        stack.push(Task::OpenGuard {
                            parent: out,
                            m: *c,
                            depth: depth + 1,
                        });
                    }
                }
                if let (Member::L(x), Some(l)) = (m, lbody) {
                    stack.push(Task::Emit {
                        out: l,
                        parent: None,
                        m: Member::B(x),
                        depth: 0,
                    });
                }
            }
        }
    }
    fn build(lists: &[Vec<Pending>], i: usize) -> Vec<Item> {
        lists[i]
            .iter()
            .map(|p| match p {
                Pending::Block(b) => Item::Block(*b),
                Pending::Guard(b, l) => Item::Guard(*b, build(lists, *l)),
                Pending::Loop(b, l) => Item::Loop(*b, build(lists, *l)),
            })
            .collect()
    }
    Some(build(&lists, 0))
}

/// `depth(tree)`: a block is depth 0 and each guard or loop adds one.
pub fn depth(tree: &[Item]) -> usize {
    let mut best = 0;
    let mut stack: Vec<(&[Item], usize)> = vec![(tree, 0)];
    while let Some((items, d)) = stack.pop() {
        for it in items {
            match it {
                Item::Block(_) => best = best.max(d),
                Item::Guard(_, sub) | Item::Loop(_, sub) => {
                    best = best.max(d + 1);
                    stack.push((sub, d + 1));
                }
            }
        }
    }
    best
}

/// `_sccs`: iterative Tarjan over `nodes`; the SCCs with at least two nodes.
fn sccs(nodes: &[usize], adj: &HashMap<usize, Vec<usize>>) -> Vec<BTreeSet<usize>> {
    let mut index: HashMap<usize, usize> = HashMap::default();
    let mut low: HashMap<usize, usize> = HashMap::default();
    let mut on_stack: HashSet<usize> = HashSet::default();
    let mut stack: Vec<usize> = Vec::new();
    let mut out = Vec::new();
    let mut nxt = 0;
    let empty = Vec::new();
    for &start in nodes {
        if index.contains_key(&start) {
            continue;
        }
        index.insert(start, nxt);
        low.insert(start, nxt);
        nxt += 1;
        stack.push(start);
        on_stack.insert(start);
        let mut call: Vec<(usize, usize)> = vec![(start, 0)];
        while let Some(&mut (v, ref mut i)) = call.last_mut() {
            let succs = adj.get(&v).unwrap_or(&empty);
            let mut pushed = None;
            while *i < succs.len() {
                let w = succs[*i];
                *i += 1;
                if !index.contains_key(&w) {
                    index.insert(w, nxt);
                    low.insert(w, nxt);
                    nxt += 1;
                    stack.push(w);
                    on_stack.insert(w);
                    pushed = Some(w);
                    break;
                }
                if on_stack.contains(&w) && index[&w] < low[&v] {
                    low.insert(v, index[&w]);
                }
            }
            if let Some(w) = pushed {
                call.push((w, 0));
                continue;
            }
            if low[&v] == index[&v] {
                let mut comp = BTreeSet::new();
                loop {
                    let x = stack.pop().unwrap();
                    on_stack.remove(&x);
                    comp.insert(x);
                    if x == v {
                        break;
                    }
                }
                if comp.len() >= 2 {
                    out.push(comp);
                }
            }
            call.pop();
            if let Some(&(p, _)) = call.last() {
                if low[&v] < low[&p] {
                    low.insert(p, low[&v]);
                }
            }
        }
    }
    out
}

/// `split_irreducible(succ, max_factor=2, max_splits=64)`: (new_succ, orig_of), the input unchanged when it is
/// reducible, None when splitting would grow past the limits.
pub fn split_irreducible(succ: &[Vec<usize>]) -> Option<(Vec<Vec<usize>>, Vec<usize>)> {
    let n0 = succ.len();
    if n0 == 0 {
        return Some((succ.to_vec(), vec![]));
    }
    let max_blocks = (n0 * 2).min(n0 + 64);
    let mut g: Option<Vec<Vec<usize>>> = None;
    let mut orig: Vec<usize> = Vec::new();
    loop {
        let cur: &[Vec<usize>] = g.as_deref().unwrap_or(succ);
        let o = order(cur);
        let d = dominators(&o.rpo, &o.preds);
        if o.back.iter().all(|&(v, w)| d.dominates(w, v)) {
            return Some(match g {
                None => (succ.to_vec(), (0..n0).collect()),
                Some(g) => (g, orig),
            });
        }
        if g.is_none() {
            g = Some(succ.to_vec());
            orig = (0..n0).collect();
        }
        let gm = g.as_mut().unwrap();
        if gm.len() >= max_blocks {
            return None;
        }
        // Strip dominating back-edges so nested irreducible cycles inside reducible loops surface as SCCs.
        let adj: HashMap<usize, Vec<usize>> = o
            .rpo
            .iter()
            .map(|&v| {
                (
                    v,
                    gm[v]
                        .iter()
                        .copied()
                        .filter(|&w| !d.dominates(w, v))
                        .collect(),
                )
            })
            .collect();
        let found = sccs(&o.rpo, &adj);
        if found.is_empty() {
            return None;
        }
        // The smallest irreducible SCC, ties by earliest RPO position.
        let scc = found
            .iter()
            .min_by_key(|c| (c.len(), c.iter().map(|x| d.pos[x]).min().unwrap()))
            .unwrap();
        let empty = Vec::new();
        let entries: Vec<usize> = scc
            .iter()
            .copied()
            .filter(|&x| {
                x == 0
                    || o.preds
                        .get(&x)
                        .unwrap_or(&empty)
                        .iter()
                        .any(|p| !scc.contains(p))
            })
            .collect();
        let mut best: Option<((usize, usize, isize), usize, usize, BTreeSet<usize>)> = None;
        for &h in &entries {
            for &e in &entries {
                if e == h || e == 0 {
                    continue;
                }
                let mut region = BTreeSet::from([e]);
                let mut work = vec![e];
                while let Some(u) = work.pop() {
                    for &w in &gm[u] {
                        if scc.contains(&w) && w != h && region.insert(w) {
                            work.push(w);
                        }
                    }
                }
                let key = (region.len(), d.pos[&h], -(d.pos[&e] as isize));
                if best.as_ref().is_none_or(|b| key < b.0) {
                    best = Some((key, h, e, region));
                }
            }
        }
        let (_, _h, e, region) = best?;
        if gm.len() + region.len() > max_blocks {
            return None;
        }
        let mut reg_ordered: Vec<usize> = region.iter().copied().collect();
        reg_ordered.sort_by_key(|x| d.pos[x]);
        let mut clone_of: HashMap<usize, usize> = HashMap::default();
        for &u in &reg_ordered {
            clone_of.insert(u, gm.len());
            orig.push(orig[u]);
            gm.push(Vec::new());
        }
        for &u in &reg_ordered {
            let mapped = gm[u]
                .iter()
                .map(|w| *clone_of.get(w).unwrap_or(w))
                .collect();
            gm[clone_of[&u]] = mapped;
        }
        let ext_preds: Vec<usize> = o
            .preds
            .get(&e)
            .unwrap_or(&empty)
            .iter()
            .copied()
            .filter(|p| !scc.contains(p))
            .collect();
        let ce = clone_of[&e];
        for p in ext_preds {
            gm[p] = gm[p].iter().map(|&w| if w == e { ce } else { w }).collect();
        }
    }
}
