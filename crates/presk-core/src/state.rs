//! A module's state in a training run (plan 0.19.0 §3.4, step 3, D224;
//! the reference's definition "Step").
//!
//! A `state` is a leaf of a module's tree that the gradient does not reach
//! and no optimizer updates. In the training mode, `batch_norm` computes
//! its value over the batch's statistics and the new values of its two
//! states (`lower/expr.rs`); the lowering records them as *writes* of the
//! function it is in: a tree of the function (`θ`), a path in it, and the
//! `let` that holds the new value. This pass carries the writes to the
//! callers, from the callees up: a function that writes states returns
//! `(value, (w₁, …, wₖ))` and [`Program::writes`] names the leaf of each
//! `wᵢ` as a parameter of the function and a path in it, so that a caller
//! that passes a tree, or a sub-tree of its own (`l1.apply(x)` passes
//! `θ.l1`), writes the same leaves under its own name for them. The
//! objective of a training run then returns its loss and every state the
//! step writes, which the run puts in `θ` after the optimizer's step
//! (`presk-train`).
//!
//! What cannot be carried is refused when a training run's objective
//! reaches it (`E5003`), and left alone otherwise, since only a training
//! run reads the writes: a write in a function that a `stack` folds or a
//! lambda wraps, whose result type is the fold's or the closure's; a write
//! into a tree that is not a parameter of the function, followed through
//! its fields; and a leaf written twice in one evaluation, which would
//! read the first write.

use std::collections::{BTreeSet, HashMap, HashSet};

use presk_syntax::{Diagnostic, Span};
use presk_types::ty::Ty;

use crate::ir::{FuncId, Let, Origin, Program, Rhs, StateLeaf, VarId};

/// A state a function writes: `value` is the new value of the leaf under
/// `path` in the tree `tree`, a variable of the function.
#[derive(Clone, Debug)]
pub struct Write {
    pub tree: VarId,
    pub path: Vec<String>,
    pub value: VarId,
    pub span: Span,
}

/// Carries `own`, the writes the lowering recorded, to the callers (see
/// the module's documentation); returns the refusals of what an objective
/// in `objectives` reaches and cannot be carried.
pub fn thread(prog: &mut Program, mut own: HashMap<FuncId, Vec<Write>>, objectives: &[FuncId]) -> Vec<Diagnostic> {
    let n = prog.funcs.len();
    let callees: Vec<Vec<FuncId>> = prog.funcs.iter().map(|f| f.body.lets.iter().filter_map(|l| callee(&l.rhs)).collect()).collect();
    // Functions whose result type is another construct's: a fold's body,
    // a closure's function, the lowering's own functions.
    let mut fixed: HashSet<FuncId> = HashSet::new();
    for f in &prog.funcs {
        for l in &f.body.lets {
            match &l.rhs {
                Rhs::Fold { body, .. } => {
                    fixed.insert(*body);
                }
                Rhs::Closure { f, .. } => {
                    fixed.insert(*f);
                }
                _ => {}
            }
        }
    }
    for (i, f) in prog.funcs.iter().enumerate() {
        if matches!(f.origin, Origin::Lambda { .. } | Origin::Init(_) | Origin::Optimizer { .. }) {
            fixed.insert(FuncId(i as u32));
        }
    }
    // Callees first.
    let mut order: Vec<FuncId> = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    fn visit(f: FuncId, callees: &[Vec<FuncId>], seen: &mut [bool], order: &mut Vec<FuncId>) {
        if seen[f.0 as usize] {
            return;
        }
        seen[f.0 as usize] = true;
        for g in &callees[f.0 as usize] {
            visit(*g, callees, seen, order);
        }
        order.push(f);
    }
    for i in 0..n {
        visit(FuncId(i as u32), &callees, &mut seen, &mut order);
    }
    let mut refused: Vec<(FuncId, Diagnostic)> = Vec::new();
    for f in order {
        let mut writes = own.remove(&f).unwrap_or_default();
        writes.extend(rewrite_calls(prog, f));
        if writes.is_empty() {
            continue;
        }
        let name = prog.func(f).name.clone();
        if fixed.contains(&f) {
            let why = match prog.func(f).origin {
                Origin::Lambda { .. } => "inside a lambda, whose closure's result is its value alone",
                _ => "in a function that a `stack` folds, whose result is the fold's accumulator",
            };
            let mut spans: Vec<Span> = writes.iter().map(|w| w.span).collect();
            spans.dedup();
            for span in spans {
                refused.push((f, refuse(span, format!("a training run does not update these states: they are written {why}"), &name)));
            }
            continue;
        }
        // Each write's tree, followed through its fields to a parameter.
        let defs: HashMap<VarId, Rhs> = prog.func(f).body.lets.iter().map(|l| (l.var, l.rhs.clone())).collect();
        let params: Vec<VarId> = prog.func(f).params.iter().map(|p| p.var).collect();
        let mut leaves: Vec<(StateLeaf, VarId)> = Vec::new();
        let mut done: BTreeSet<StateLeaf> = BTreeSet::new();
        for w in writes {
            let (mut tree, mut path) = (w.tree, w.path.clone());
            let leaf = loop {
                if let Some(i) = params.iter().position(|p| *p == tree) {
                    break Some(StateLeaf { param: i, path });
                }
                match defs.get(&tree) {
                    Some(Rhs::Field(t, n)) => {
                        path.insert(0, n.clone());
                        tree = *t;
                    }
                    _ => break None,
                }
            };
            let Some(leaf) = leaf else {
                refused.push((f, refuse(w.span, "a training run does not update this state: its tree is not a parameter of the function, or a field of one".into(), &name)));
                continue;
            };
            if !done.insert(leaf.clone()) {
                refused.push((f, refuse(w.span, format!("the state `{}` is updated twice in one evaluation", leaf.dotted()), &name)));
                continue;
            }
            leaves.push((leaf, w.value));
        }
        if leaves.is_empty() {
            continue;
        }
        let func = &mut prog.funcs[f.0 as usize];
        let tys: HashMap<VarId, Ty> = func.body.lets.iter().map(|l| (l.var, l.ty.clone())).chain(func.params.iter().map(|p| (p.var, p.ty.clone()))).collect();
        let mut next = fresh(func);
        let span = func.span;
        let wty = Ty::Tuple(leaves.iter().map(|(_, v)| tys[v].clone()).collect());
        let wt = VarId(next);
        next += 1;
        func.body.lets.push(Let { var: wt, name: Some("state'".into()), ty: wty.clone(), rhs: Rhs::Tuple(leaves.iter().map(|(_, v)| *v).collect()), span });
        let ret = Ty::Tuple(vec![func.ret.clone(), wty]);
        let out = VarId(next);
        func.body.lets.push(Let { var: out, name: None, ty: ret.clone(), rhs: Rhs::Tuple(vec![func.body.result, wt]), span });
        func.body.result = out;
        func.ret = ret;
        prog.writes.insert(name, leaves.into_iter().map(|(l, _)| l).collect());
    }
    // Refused where an objective reaches.
    let mut reached = vec![false; n];
    let mut work: Vec<FuncId> = objectives.to_vec();
    while let Some(f) = work.pop() {
        if std::mem::replace(&mut reached[f.0 as usize], true) {
            continue;
        }
        work.extend(callees[f.0 as usize].iter().copied());
    }
    refused.into_iter().filter(|(f, _)| reached[f.0 as usize]).map(|(_, d)| d).collect()
}

fn refuse(span: Span, msg: String, func: &str) -> Diagnostic {
    Diagnostic::error("E5003", msg).label(span, format!("in `{func}`, which the training run's objective reaches")).note("a training run carries a module's states from the function that writes them up to its objective, through calls of module functions on their trees")
}

/// The function a right-hand side calls, folds or closes over.
fn callee(rhs: &Rhs) -> Option<FuncId> {
    match rhs {
        Rhs::Call { f, .. } | Rhs::Closure { f, .. } => Some(*f),
        Rhs::Fold { body, .. } => Some(*body),
        _ => None,
    }
}

/// The first variable number free in `f`.
fn fresh(f: &crate::ir::Func) -> u32 {
    f.params.iter().map(|p| p.var.0).chain(f.body.lets.iter().map(|l| l.var.0)).max().map_or(0, |m| m + 1)
}

/// Rewrites every call in `f` of a function that writes states: `%v = call
/// g(…)` becomes `%r = call g(…)`, `%v = proj %r 0` (`%v` keeps its number,
/// so its readers are unchanged), and the new values `proj (proj %r 1) i`;
/// returns the writes they are in `f`, each into the tree `g` was passed.
fn rewrite_calls(prog: &mut Program, f: FuncId) -> Vec<Write> {
    let stateful: HashMap<FuncId, Vec<StateLeaf>> = prog.funcs.iter().enumerate().filter_map(|(i, g)| prog.writes.get(&g.name).map(|w| (FuncId(i as u32), w.clone()))).collect();
    if stateful.is_empty() {
        return vec![];
    }
    let rets: HashMap<FuncId, Ty> = stateful.keys().map(|g| (*g, prog.func(*g).ret.clone())).collect();
    let func = &mut prog.funcs[f.0 as usize];
    if !func.body.lets.iter().any(|l| matches!(&l.rhs, Rhs::Call { f: g, .. } if stateful.contains_key(g))) {
        return vec![];
    }
    let mut next = fresh(func);
    let mut fresh_var = || {
        let v = VarId(next);
        next += 1;
        v
    };
    let mut lets = Vec::with_capacity(func.body.lets.len());
    let mut writes = Vec::new();
    for l in std::mem::take(&mut func.body.lets) {
        let Rhs::Call { f: g, args, dim_args } = &l.rhs else {
            lets.push(l);
            continue;
        };
        let Some(leaves) = stateful.get(g) else {
            lets.push(l);
            continue;
        };
        // The callee's result in the caller's dimensions.
        let ret = rets[g].subst(dim_args);
        let Ty::Tuple(parts) = &ret else { unreachable!("a function that writes states returns a pair") };
        let Ty::Tuple(wtys) = &parts[1] else { unreachable!("its writes are a tuple") };
        let r = fresh_var();
        let args = args.clone();
        lets.push(Let { var: r, name: None, ty: ret.clone(), rhs: l.rhs.clone(), span: l.span });
        lets.push(Let { var: l.var, name: l.name.clone(), ty: l.ty.clone(), rhs: Rhs::Proj(r, 0), span: l.span });
        let w = fresh_var();
        lets.push(Let { var: w, name: None, ty: parts[1].clone(), rhs: Rhs::Proj(r, 1), span: l.span });
        for (i, leaf) in leaves.iter().enumerate() {
            let v = fresh_var();
            lets.push(Let { var: v, name: Some(format!("{}'", leaf.dotted())), ty: wtys[i].clone(), rhs: Rhs::Proj(w, i), span: l.span });
            writes.push(Write { tree: args[leaf.param], path: leaf.path.clone(), value: v, span: l.span });
        }
    }
    func.body.lets = lets;
    writes
}
