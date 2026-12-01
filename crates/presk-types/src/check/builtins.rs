//! The builtin functions of 0.1.0 and their typing rules.

use presk_syntax::{Diagnostic, Span};

use super::expr::TArg;
use super::{Checker, Env};
use crate::dim::DimExpr;
use crate::ty::{Axis, Shape, Ty};

const ELEMENTWISE: &[&str] = &["gelu", "relu", "exp", "tanh", "sqrt", "abs", "log", "sigmoid", "sin", "cos"];
const NOT_IMPLEMENTED: &[&str] = &["vjp", "jvp"];
const ALL: &[&str] = &[
    "mean", "sum", "softmax", "embed", "one_hot", "merge", "split", "dropout", "split_key", "cross_entropy", "argmax", "sample", "real", "split_heads", "merge_heads", "positions", "causal_mask", "grad", "matmul", "concat", "max", "min", "clamp", "window", "max_pool", "repeat", "batch_norm",
];

impl Checker<'_> {
    pub(crate) fn is_builtin(&self, name: &str) -> bool {
        ELEMENTWISE.contains(&name) || NOT_IMPLEMENTED.contains(&name) || ALL.contains(&name)
    }

    /// `Some(result)` if `name` is a builtin (result `None` on error).
    pub(crate) fn builtin(&mut self, name: &str, args: &[TArg], span: Span, _env: &Env) -> Option<Option<Ty>> {
        if !self.is_builtin(name) {
            return None;
        }
        Some(self.builtin_inner(name, args, span))
    }

    fn one_tensor(&mut self, name: &str, args: &[TArg], span: Span) -> Option<(Ty, Shape)> {
        let [TArg::Pos(t, s)] = args else {
            self.error(Diagnostic::error("E2004", format!("`{name}` takes one tensor argument")).label(span, format!("{} given", args.len())));
            return None;
        };
        match self.zonk(t) {
            Ty::Real(sh) => Some((Ty::Real(sh.clone()), sh)),
            other => {
                let st = self.show(&other);
                self.error(Diagnostic::error("E2002", format!("`{name}` expects a real tensor, found `{st}`")).label(*s, "not a real tensor"));
                None
            }
        }
    }

    /// `(axis a, x)`: the tensor's shape and the position of `a` in it.
    fn axis_and_tensor(&mut self, name: &str, args: &[TArg], span: Span) -> Option<(Shape, usize)> {
        let [TArg::Axis(a, aspan), TArg::Pos(t, s)] = args else {
            self.error(Diagnostic::error("E2004", format!("`{name}` takes `(axis NAME, tensor)`")).label(span, "wrong arguments"));
            return None;
        };
        let Ty::Real(sh) = self.zonk(t) else {
            let st = self.show(t);
            self.error(Diagnostic::error("E2002", format!("`{name}` expects a real tensor, found `{st}`")).label(*s, "not a real tensor"));
            return None;
        };
        let Some(pos) = sh.axes.iter().position(|x| x.name.as_deref() == Some(a)) else {
            self.no_axis(a, &sh, *aspan);
            return None;
        };
        self.typed.axis_pos.insert(*aspan, pos);
        Some((sh, pos))
    }

    /// The shape of a real tensor argument of `name`.
    fn real_arg(&mut self, name: &str, t: &Ty, s: Span) -> Option<Shape> {
        match self.zonk(t) {
            Ty::Real(sh) => Some(sh),
            other => {
                let st = self.show(&other);
                self.error(Diagnostic::error("E2002", format!("`{name}` expects a real tensor, found `{st}`")).label(s, "not a real tensor").help("a hyperparameter enters as a real through `real(x)` or `(x : ℝ)`"));
                None
            }
        }
    }

    /// `concat(axis a, x, y)`: both operands carry `a` by name and agree on
    /// every other axis; the result has `a` of the sum of their lengths
    /// (reference, section "The standard library"; plan 0.17.0 step 6).
    fn concat(&mut self, args: &[TArg], span: Span) -> Option<Ty> {
        let [TArg::Axis(a, aspan), TArg::Pos(x, xs), TArg::Pos(y, ys)] = args else {
            self.error(Diagnostic::error("E2004", "`concat` takes `(axis A, tensor, tensor)`").label(span, "wrong arguments"));
            return None;
        };
        let xsh = self.real_arg("concat", x, *xs)?;
        let ysh = self.real_arg("concat", y, *ys)?;
        let (xsh, ysh) = (self.resolve_shape(&xsh), self.resolve_shape(&ysh));
        let find = |sh: &Shape| sh.axes.iter().position(|ax| ax.name.as_deref() == Some(a.as_str()));
        let (Some(p), Some(q)) = (find(&xsh), find(&ysh)) else {
            let (sh, s) = if find(&xsh).is_none() { (&xsh, *xs) } else { (&ysh, *ys) };
            let n = self.prog.names();
            let shown = sh.display(&n);
            self.error(
                Diagnostic::error("E2008", format!("`concat` operand without the axis `{a}`"))
                    .label(s, format!("this operand has shape `{shown}`"))
                    .note("both operands of `concat` carry the axis by name; there is no implicit axis of length one")
                    .help(format!("a slice `e[{a}: i..i+1]` keeps an axis of length one")),
            );
            return None;
        };
        if p != q || xsh.axes.len() != ysh.axes.len() || xsh.prefix.is_some() != ysh.prefix.is_some() {
            let n = self.prog.names();
            let (sx, sy) = (xsh.display(&n), ysh.display(&n));
            self.error(Diagnostic::error("E2003", format!("`concat` along `{a}` of `ℝ{sx}` and `ℝ{sy}`")).label(span, "the operands' shapes differ by more than the length of the axis"));
            return None;
        }
        // The second operand's shape with the first's length on `a`: the
        // two must then be the same shape, names included.
        let mut yy = ysh.clone();
        yy.axes[q].len = xsh.axes[p].len.clone();
        if !self.unify_shape(&xsh, &yy, *ys) {
            return None;
        }
        self.typed.axis_pos.insert(*aspan, p);
        let mut out = self.resolve_shape(&xsh);
        out.axes[p] = Axis { name: Some(a.clone()), len: xsh.axes[p].len.add(&ysh.axes[q].len) };
        Some(Ty::Real(out))
    }

    /// `window(axis a, off: K, stride = s, dilation = d, pad = (p0, p1), x)`
    /// (plan 0.19.0 §3.1, question 88, D222). `K` and the padding are
    /// dimensions, `K ≥ 1`; the stride and the dilation positive constants,
    /// so that the length is a floor by a constant and the access `s·i +
    /// d·k − p0` is affine. The new axis follows `a`. A window with no
    /// position, `N + p0 + p1 < d·(K − 1) + 1`, is refused (`E2017`) when
    /// its length is a constant; when it depends on the dimensions, an
    /// entry is refused at the dimensions where it has none (`E7003`), as
    /// `mean` over an axis of length 0 is.
    pub(crate) fn window(&mut self, args: &[presk_syntax::ast::Arg], span: Span, env: &mut Env) -> Option<Ty> {
        self.window_like("window", args, span, env)
    }

    /// `max_pool(axis a, off: K, stride = s, dilation = d, pad = (p0, p1),
    /// x)` (plan 0.19.0 §3.2, D223): the max over each window of `x`'s axis
    /// `a`, of the positions it reads inside the axis, the padding read as
    /// no value. It is `max(axis off, window(…, x), where = window(…, m))`,
    /// `m` a mask of `true` over the axis, and every position of the window
    /// must read an element of the axis (`E2018`).
    pub(crate) fn max_pool(&mut self, args: &[presk_syntax::ast::Arg], span: Span, env: &mut Env) -> Option<Ty> {
        self.window_like("max_pool", args, span, env)
    }

    fn window_like(&mut self, name: &str, args: &[presk_syntax::ast::Arg], span: Span, env: &mut Env) -> Option<Ty> {
        use presk_syntax::ast::{Arg, Expr};
        let usage = format!("`{name}` takes `(axis A, OFF: K, stride = S, dilation = D, pad = (P0, P1), tensor)`, the three named arguments optional");
        let usage = usage.as_str();
        let (mut axis, mut off, mut x) = (None, None, None);
        let (mut stride, mut dilation, mut pad) = (1u64, 1u64, (DimExpr::nat(0), DimExpr::nat(0)));
        let mut seen: Vec<&str> = Vec::new();
        for a in args {
            match a {
                Arg::Axis(id) if axis.is_none() => axis = Some((id.name.clone(), id.span)),
                Arg::NamedAxis { name, value } if off.is_none() => {
                    let Some(k) = self.dim_of_expr(value, env) else {
                        self.error(Diagnostic::error("E2001", "not a dimension").label(value.span(), "expected a constant or a dimension in scope"));
                        return None;
                    };
                    off = Some((name.name.clone(), k, name.span.to(value.span())));
                }
                Arg::Named { name, value } if ["stride", "dilation", "pad"].contains(&name.name.as_str()) && !seen.contains(&name.name.as_str()) => {
                    seen.push(match name.name.as_str() {
                        "stride" => "stride",
                        "dilation" => "dilation",
                        _ => "pad",
                    });
                    if name.name == "pad" {
                        let Expr::Tuple { elems, .. } = value else {
                            self.error(Diagnostic::error("E2004", "`pad` is a pair `(before, after)`").label(value.span(), "not a pair of dimensions").help("`pad = (1, 1)` pads one element before the axis and one after it"));
                            return None;
                        };
                        let [p0, p1] = elems.as_slice() else {
                            self.error(Diagnostic::error("E2004", "`pad` is a pair `(before, after)`").label(value.span(), format!("{} elements", elems.len())));
                            return None;
                        };
                        let mut both = Vec::new();
                        for p in [p0, p1] {
                            let Some(d) = self.dim_of_expr(p, env) else {
                                self.error(Diagnostic::error("E2001", "not a dimension").label(p.span(), "expected a constant or a dimension in scope"));
                                return None;
                            };
                            if !self.at_least(&d, 0, p.span(), "a padding") {
                                return None;
                            }
                            both.push(d);
                        }
                        pad = (both[0].clone(), both[1].clone());
                    } else {
                        let n = self.dim_of_expr(value, env).and_then(|d| d.as_nat()).filter(|n| *n > 0);
                        let Some(n) = n else {
                            self.error(
                                Diagnostic::error("E1007", format!("the `{}` of a window must be a positive constant", name.name))
                                    .label(value.span(), "not a positive constant")
                                    .note("the window's length is a floor by its stride, and its access `s·i + d·k − p0` multiplies the positions by the stride and the dilation: both are literals or `const`s"),
                            );
                            return None;
                        };
                        if name.name == "stride" { stride = n } else { dilation = n }
                    }
                }
                Arg::Pos(e) if x.is_none() => x = Some((self.expr(e, env)?, e.span())),
                other => {
                    let s = match other {
                        Arg::Pos(e) => e.span(),
                        Arg::Named { name, value } | Arg::NamedAxis { name, value } => name.span.to(value.span()),
                        Arg::Axis(id) => id.span,
                    };
                    self.error(Diagnostic::error("E2004", format!("unexpected argument of `{name}`")).label(s, format!("not an argument `{name}` takes here")).note(usage));
                    return None;
                }
            }
        }
        let (Some((a, aspan)), Some((off, k, kspan)), Some((x, xs))) = (axis, off, x) else {
            self.error(Diagnostic::error("E2004", format!("`{name}` needs an axis, the new axis with its length, and a tensor")).label(span, "wrong arguments").note(usage));
            return None;
        };
        if !self.at_least(&k, 1, kspan, "a window's length") {
            return None;
        }
        // A mask's window is a mask, `false` in the padding (D223, question
        // 88); a pool's operand is real.
        let (sh, mask) = match self.zonk(&x) {
            Ty::Truth(sh) if name == "window" => (sh, true),
            _ => (self.real_arg(name, &x, xs)?, false),
        };
        let sh = self.resolve_shape(&sh);
        let Some(p) = sh.axes.iter().position(|ax| ax.name.as_deref() == Some(a.as_str())) else {
            self.no_axis(&a, &sh, aspan);
            return None;
        };
        if sh.axes.iter().any(|ax| ax.name.as_deref() == Some(off.as_str())) {
            let n = self.prog.names();
            self.error(Diagnostic::error("E2003", format!("the window's new axis `{off}` is already an axis of the tensor")).label(kspan, format!("the tensor has shape `{}`", sh.display(&n))).help("name the window's axis apart from the tensor's"));
            return None;
        }
        let w = super::Window { axis: a.clone(), off: off.clone(), k: k.clone(), stride, dilation, pad };
        let n = sh.axes[p].len.clone();
        // The facts entail that the window has a position, d·(K − 1) + 1 ≤
        // N + p0 + p1; where N is symbolic, a program states it by a static
        // assertion (D222; until then such a window was refused at the run's
        // dimensions, E7003).
        let spans = k.sub(&DimExpr::nat(1)).scale(&crate::dim::rat(dilation as i64)).add(&DimExpr::nat(1));
        let padded = n.add(&w.pad.0).add(&w.pad.1);
        let goal = crate::presburger::Constraint::Le(self.resolve_dim(&spans), self.resolve_dim(&padded));
        let why = match crate::presburger::entails(&self.prog.facts, &goal) {
            crate::presburger::Validity::Valid => None,
            crate::presburger::Validity::Invalid(wit) if !wit.is_empty() => Some(format!(", which fails for {}", crate::presburger::display_assignment(&wit, &goal, &|v| self.prog.dim_name(v)))),
            crate::presburger::Validity::Invalid(_) => Some(String::new()),
            crate::presburger::Validity::Unknown => Some(", which the facts do not entail".into()),
        };
        if let Some(why) = why {
            let (sn, sk) = (self.show_dim(&n), self.show_dim(&k));
            let mut d = Diagnostic::error("E2017", format!("the window has no position: `{off}: {sk}` does not fit in an axis of length `{sn}`"))
                .label(span, format!("the dilated window spans {}, the padded axis {}{why}", self.show_dim(&spans), self.show_dim(&padded)))
                .note("a window has a position when N + p0 + p1 ≥ d·(K − 1) + 1");
            let n = self.resolve_dim(&n);
            if !n.coeffs.is_empty() && n.floors.is_empty() {
                let need = self.resolve_dim(&spans.sub(&w.pad.0).sub(&w.pad.1));
                // A module's type parameter is stated in the module (D224).
                let tps = self.fn_id.and_then(|f| self.prog.function(f).owner).map(|m| self.prog.module(m).typarams.clone()).unwrap_or_default();
                let place = if n.vars().any(|v| tps.contains(&v)) { "in the module" } else { "before the function" };
                d = d.help(format!("state it {place}: `static assert {} >= {}`", self.show_dim(&n), self.show_dim(&need)));
            }
            self.error(d);
            return None;
        }
        self.typed.axis_pos.insert(aspan, p);
        let mut out = sh.clone();
        let len = self.resolve_dim(&w.len(&n));
        out.axes[p] = Axis { name: Some(a.clone()), len: len.clone() };
        out.axes.insert(p + 1, Axis { name: Some(off.clone()), len: k.clone() });
        if name == "max_pool" {
            if !self.pool_reads(&w, &n, &len, span) {
                return None;
            }
            let one = |axes: Vec<Axis>| Ty::Truth(Shape { prefix: None, axes });
            let pool = super::Pool {
                windowed: Ty::Real(out.clone()),
                mask: one(vec![Axis { name: Some(a.clone()), len: self.resolve_dim(&n) }]),
                mask_windowed: one(vec![Axis { name: Some(a), len }, Axis { name: Some(off), len: k }]),
            };
            self.typed.pools.insert(span, pool);
            self.typed.windows.insert(span, w);
            out.axes.remove(p + 1);
            return Some(Ty::Real(out));
        }
        self.typed.windows.insert(span, w);
        Some(if mask { Ty::Truth(out) } else { Ty::Real(out) })
    }

    /// Every position of a pool's window reads an element of the axis (D223,
    /// `E2018`): position `i` reads `s·i + d·k − p0` for `k` in `0..K`.
    /// With numbers, each position is tried; with dimensions, the facts
    /// must entail that the first position reaches the axis, `p0 ≤ d·(K −
    /// 1)`, that the last starts inside it, `s·(N′ − 1) − p0 ≤ N − 1`, and,
    /// for a dilation `d > 1`, `d ≤ N`, under which a window that straddles
    /// the axis cannot step over it.
    fn pool_reads(&mut self, w: &super::Window, n: &DimExpr, len: &DimExpr, span: Span) -> bool {
        use crate::presburger::{Constraint, Validity, display_assignment, entails};
        let (s, d) = (w.stride as i128, w.dilation as i128);
        let numbers = [n, &w.k, &w.pad.0, &w.pad.1, len].map(|e| self.resolve_dim(e).as_nat().map(|v| v as i128));
        let note = "a pool's padding holds no value: the max is over the positions its window reads inside the axis, and a window of padding alone has none";
        if let [Some(nn), Some(k), Some(p0), _, Some(l)] = numbers {
            for i in 0..l {
                let reads: Vec<i128> = (0..k).map(|q| s * i + d * q - p0).collect();
                if reads.iter().all(|j| *j < 0 || *j >= nn) {
                    let shown: Vec<String> = reads.iter().map(|j| j.to_string()).collect();
                    self.error(
                        Diagnostic::error("E2018", format!("position {i} of the pool along `{}` reads only padding", w.axis))
                            .label(span, format!("it reads {} of an axis of length {nn}", shown.join(", ")))
                            .note(note)
                            .help(format!("pad by at most d·(K − 1) = {} on each side", d * (k - 1))),
                    );
                    return false;
                }
            }
            return true;
        }
        let reach = w.k.sub(&DimExpr::nat(1)).scale(&crate::dim::rat(w.dilation as i64));
        let last = len.sub(&DimExpr::nat(1)).scale(&crate::dim::rat(w.stride as i64));
        let mut goals = vec![
            ("the first position reaches the axis", Constraint::Le(self.resolve_dim(&w.pad.0), self.resolve_dim(&reach))),
            ("the last position starts inside the axis", Constraint::Le(self.resolve_dim(&last), self.resolve_dim(&n.add(&w.pad.0).sub(&DimExpr::nat(1))))),
        ];
        if w.dilation > 1 {
            goals.push(("the axis is at least as long as the dilation", Constraint::Le(DimExpr::nat(w.dilation), self.resolve_dim(n))));
        }
        for (what, goal) in goals {
            let why = match entails(&self.prog.facts, &goal) {
                Validity::Valid => continue,
                Validity::Invalid(wit) if !wit.is_empty() => format!("fails for {}", display_assignment(&wit, &goal, &|v| self.prog.dim_name(v))),
                Validity::Invalid(_) => "is false".into(),
                Validity::Unknown => "is not entailed by the facts".into(),
            };
            self.error(Diagnostic::error("E2018", format!("a position of the pool along `{}` may read only padding", w.axis)).label(span, format!("{what}: `{}` {why}", goal.display(&|v| self.prog.dim_name(v)))).note(note));
            return false;
        }
        true
    }

    /// `repeat(axis a, n, x)` (plan 0.19.0 §3.3, D223): axis `a`, of length
    /// `N`, read as an axis of length `n·N`, element `j` being `x[a: ⌊j /
    /// n⌋]`; `n` a positive constant, as a window's stride is (D222).
    pub(crate) fn repeat(&mut self, args: &[presk_syntax::ast::Arg], span: Span, env: &mut Env) -> Option<Ty> {
        use presk_syntax::ast::Arg;
        let usage = "`repeat` takes `(axis A, N, tensor)`, `N` a positive constant";
        let [Arg::Axis(id), Arg::Pos(ne), Arg::Pos(xe)] = args else {
            self.error(Diagnostic::error("E2004", "wrong arguments of `repeat`").label(span, "wrong arguments").note(usage));
            return None;
        };
        let Some(n) = self.dim_of_expr(ne, env).and_then(|d| d.as_nat()).filter(|n| *n > 0) else {
            self.error(
                Diagnostic::error("E1007", "the count of `repeat` must be a positive constant")
                    .label(ne.span(), "not a positive constant")
                    .note("the repeated axis's length is the count times the axis's, and its element `j` reads `⌊j / n⌋`: the count is a literal or a `const`"),
            );
            return None;
        };
        let x = self.expr(xe, env)?;
        let sh = self.real_arg("repeat", &x, xe.span())?;
        let sh = self.resolve_shape(&sh);
        let Some(p) = sh.axes.iter().position(|ax| ax.name.as_deref() == Some(id.name.as_str())) else {
            self.no_axis(&id.name, &sh, id.span);
            return None;
        };
        self.typed.axis_pos.insert(id.span, p);
        self.typed.repeats.insert(span, n);
        let mut out = sh;
        out.axes[p].len = out.axes[p].len.scale(&crate::dim::rat(n as i64));
        Some(Ty::Real(out))
    }

    /// `batch_norm(axis c, x, weight, bias, mean, var, momentum = m, eps =
    /// e)` (plan 0.19.0 §3.4, step 3, D224), PyTorch's `F.batch_norm` over
    /// the channel axis `c` of `x`, whose every other axis it normalizes
    /// over. `weight`, `bias`, `mean` and `var` are vectors of the axis `c`
    /// by name; `mean` and `var` are states of the module of the function
    /// (`E2019`), which a training run's evaluation reads and updates and
    /// every other evaluation reads. `m` (0.1) and `e` (1e-5) are decimal
    /// constants, `0 ≤ m ≤ 1` and `e > 0`. The result has `x`'s type.
    pub(crate) fn batch_norm(&mut self, args: &[presk_syntax::ast::Arg], span: Span, env: &mut Env) -> Option<Ty> {
        use presk_syntax::ast::{Arg, Expr, Lit};
        let usage = "`batch_norm` takes `(axis C, x, weight, bias, mean, var, momentum = m, eps = e)`, `mean` and `var` states of the module";
        let pos: Vec<&Expr> = args.iter().filter_map(|a| if let Arg::Pos(e) = a { Some(e) } else { None }).collect();
        let axis = args.iter().find_map(|a| if let Arg::Axis(id) = a { Some(id) } else { None });
        let (Some(id), [xe, we, be, me, ve]) = (axis, &pos[..]) else {
            self.error(Diagnostic::error("E2004", "wrong arguments of `batch_norm`").label(span, "wrong arguments").note(usage));
            return None;
        };
        let mut consts = [("momentum", "0.1".to_string()), ("eps", "1e-5".to_string())];
        for a in args {
            match a {
                Arg::Pos(_) | Arg::Axis(_) => {}
                Arg::Named { name, value } if consts.iter().any(|(k, _)| *k == name.name) => {
                    let text = match value {
                        Expr::Lit { lit: Lit::Float(f) | Lit::Nat(f), .. } => f.clone(),
                        _ => {
                            self.error(Diagnostic::error("E2004", format!("`{}` of `batch_norm` must be a decimal constant", name.name)).label(value.span(), "not a literal").note(usage));
                            return None;
                        }
                    };
                    let v: f64 = text.parse().unwrap_or(f64::NAN);
                    let ok = if name.name == "momentum" { (0.0..=1.0).contains(&v) } else { v > 0.0 };
                    if !ok {
                        let want = if name.name == "momentum" { "between 0 and 1" } else { "positive" };
                        self.error(Diagnostic::error("E2004", format!("`{}` of `batch_norm` must be {want}", name.name)).label(value.span(), format!("`{text}`")));
                        return None;
                    }
                    consts.iter_mut().find(|(k, _)| *k == name.name).unwrap().1 = text;
                }
                Arg::Named { name, .. } | Arg::NamedAxis { name, .. } => {
                    self.error(Diagnostic::error("E2004", format!("`batch_norm` has no argument `{}`", name.name)).label(name.span, "unknown argument").note(usage));
                    return None;
                }
            }
        }
        // The two statistics: states of this function's module, by name.
        let owner = self.fn_id.and_then(|f| self.prog.function(f).owner);
        let mut names = Vec::new();
        for (e, what) in [(me, "mean"), (ve, "variance")] {
            let state = match (e, owner) {
                (Expr::Var { path }, Some(mid)) if path.segs.len() == 1 && env.is_member(&path.segs[0].name) => self.prog.module(mid).params.iter().find(|p| p.name == path.segs[0].name && p.state).map(|p| p.name.clone()),
                _ => None,
            };
            let Some(state) = state else {
                self.error(
                    Diagnostic::error("E2019", format!("the running {what} of `batch_norm` must be a `state` of its module"))
                        .label(e.span(), "not a state of the module")
                        .note("a training run updates the running statistics where `batch_norm` reads them: they are leaves of the module's tree that the gradient does not reach and no optimizer updates")
                        .help("declare them in the module, `state run_mean : ℝ[ch: C] init = zeros` and `state run_var : ℝ[ch: C] init = ones`, and name them here"),
                );
                return None;
            };
            names.push(state);
        }
        let x = self.expr(xe, env)?;
        let sh = self.real_arg("batch_norm", &x, xe.span())?;
        let sh = self.resolve_shape(&sh);
        if sh.prefix.is_some() || sh.axes.iter().any(|a| a.name.is_none()) {
            let n = self.prog.names();
            let shown = sh.display(&n);
            self.error(
                Diagnostic::error("E2002", "`batch_norm` normalizes over every axis of its operand but the channel's: each needs a name")
                    .label(xe.span(), format!("this operand has shape `{shown}`"))
                    .help("give the operand a closed shape with named axes, `ℝ[batch: B, ch: C, h: H, w: W]`"),
            );
            return None;
        }
        let Some(p) = sh.axes.iter().position(|ax| ax.name.as_deref() == Some(id.name.as_str())) else {
            self.no_axis(&id.name, &sh, id.span);
            return None;
        };
        self.typed.axis_pos.insert(id.span, p);
        let vec = Shape { prefix: None, axes: vec![sh.axes[p].clone()] };
        for (e, what) in [(we, "weight"), (be, "bias"), (me, "mean"), (ve, "variance")] {
            let t = self.expr(e, env)?;
            let vs = self.real_arg("batch_norm", &t, e.span())?;
            let vs = self.resolve_shape(&vs);
            let named = vs.prefix.is_none() && vs.axes.len() == 1 && vs.axes[0].name.as_deref() == Some(id.name.as_str());
            if !named || !self.unify_shape(&vec, &vs, e.span()) {
                let n = self.prog.names();
                let (want, got) = (vec.display(&n), vs.display(&n));
                if !named {
                    self.error(
                        Diagnostic::error("E2003", format!("the {what} of `batch_norm` must be `ℝ{want}`, found `ℝ{got}`"))
                            .label(e.span(), "not a vector of the channel axis by name")
                            .note("the vector broadcasts into the operand by the axis's name, wherever the axis is"),
                    );
                }
                return None;
            }
        }
        let reduced: Vec<Axis> = sh.axes.iter().enumerate().filter(|(i, _)| *i != p).map(|(_, a)| a.clone()).collect();
        let [(_, momentum), (_, eps)] = consts;
        self.typed.batch_norms.insert(span, super::BatchNorm { axis: id.name.clone(), reduced, mean: names[0].clone(), var: names[1].clone(), momentum, eps });
        Some(Ty::Real(sh))
    }

    /// `d ≥ m` for every value of the dimensions, or an error.
    fn at_least(&mut self, d: &DimExpr, m: u64, span: Span, what: &str) -> bool {
        use crate::presburger::{Constraint, Validity, display_assignment, entails};
        let d = self.resolve_dim(d);
        let goal = Constraint::Le(DimExpr::nat(m), d.clone());
        match entails(&self.prog.facts, &goal) {
            Validity::Valid => true,
            other => {
                let why = match other {
                    Validity::Invalid(w) if !w.is_empty() => format!("fails for {}", display_assignment(&w, &goal, &|v| self.prog.dim_name(v))),
                    Validity::Invalid(_) => "is false".into(),
                    _ => "cannot be proved".into(),
                };
                let sd = self.show_dim(&d);
                self.error(Diagnostic::error("E2017", format!("{what} must be at least {m}")).label(span, format!("`{m} ≤ {sd}` {why}")));
                false
            }
        }
    }

    /// A mask `where = m` of `name` over a tensor of shape `sh`: a tensor of
    /// truth values that broadcasts into it without widening it.
    fn mask_into(&mut self, name: &str, sh: &Shape, m: &Ty, ms: Span) -> Option<()> {
        let Ty::Truth(msh) = self.zonk(m) else {
            let st = self.show(m);
            self.error(
                Diagnostic::error("E2002", format!("the mask of `{name}` must be a tensor of truth values `bool[…]`, found `{st}`"))
                    .label(ms, "not a mask")
                    .note("`where = m` keeps the positions where `m` is true; a real mask added to the scores is no longer a mask"),
            );
            return None;
        };
        let joined = self.broadcast(sh, &msh, ms)?;
        self.unify_shape(&joined, sh, ms).then_some(())
    }

    fn builtin_inner(&mut self, name: &str, args: &[TArg], span: Span) -> Option<Ty> {
        if ELEMENTWISE.contains(&name) {
            return self.one_tensor(name, args, span).map(|(t, _)| t);
        }
        if NOT_IMPLEMENTED.contains(&name) {
            self.error(Diagnostic::error("E2012", format!("`{name}` is not implemented in 0.1.0")).label(span, "specification builtin without an implementation yet"));
            return None;
        }
        match name {
            // `max(axis a, x)`, `min(axis a, x)`, with a mask `where = m` as
            // `softmax`'s (plan 0.19.0 §3.2, D223): axis `a` removed.
            "max" | "min" if matches!(args.first(), Some(TArg::Axis(..))) => {
                let (plain, mask) = match args {
                    [_, _] => (args, None),
                    [_, _, TArg::Named(n, m, ms)] if n == "where" => (&args[..2], Some((m, *ms))),
                    _ => {
                        self.error(Diagnostic::error("E2004", format!("`{name}` over an axis takes `(axis NAME, tensor)` or `(axis NAME, tensor, where = mask)`")).label(span, "wrong arguments"));
                        return None;
                    }
                };
                let (mut sh, pos) = self.axis_and_tensor(name, plain, span)?;
                if let Some((m, ms)) = mask {
                    self.mask_into(name, &sh, m, ms)?;
                }
                sh.axes.remove(pos);
                Some(Ty::Real(sh))
            }
            "max" | "min" => {
                let [TArg::Pos(x, xs), TArg::Pos(y, ys)] = args else {
                    self.error(Diagnostic::error("E2004", format!("`{name}` takes two tensors")).label(span, "wrong arguments"));
                    return None;
                };
                let (a, b) = (self.real_arg(name, x, *xs)?, self.real_arg(name, y, *ys)?);
                Some(Ty::Real(self.broadcast(&a, &b, span)?))
            }
            "clamp" => {
                let [TArg::Pos(x, xs), TArg::Pos(lo, ls), TArg::Pos(hi, hs)] = args else {
                    self.error(Diagnostic::error("E2004", "`clamp` takes `(tensor, lo, hi)`").label(span, "wrong arguments"));
                    return None;
                };
                let (a, l, h) = (self.real_arg(name, x, *xs)?, self.real_arg(name, lo, *ls)?, self.real_arg(name, hi, *hs)?);
                let al = self.broadcast(&a, &l, span)?;
                self.typed.clamp_inner.insert(span, Ty::Real(al.clone()));
                Some(Ty::Real(self.broadcast(&al, &h, span)?))
            }
            "concat" => self.concat(args, span),
            "mean" | "sum" => match args {
                [TArg::Pos(..)] => {
                    self.one_tensor(name, args, span)?;
                    Some(Ty::scalar_real())
                }
                _ => {
                    let (mut sh, pos) = self.axis_and_tensor(name, args, span)?;
                    sh.axes.remove(pos);
                    Some(Ty::Real(sh))
                }
            },
            "softmax" => {
                // `softmax(axis a, x)`, or with a mask, `softmax(axis a, x,
                // where = m)`, `m : bool[S2]` with S ⊔ S2 = S (plan 0.10.0
                // step 7b; the reference's signature of `softmax`).
                let (plain, mask) = match args {
                    [_, _] => (args, None),
                    [_, _, TArg::Named(n, m, ms)] if n == "where" => (&args[..2], Some((m, *ms))),
                    _ => {
                        self.error(Diagnostic::error("E2004", "`softmax` takes `(axis NAME, tensor)` or `(axis NAME, tensor, where = mask)`").label(span, "wrong arguments"));
                        return None;
                    }
                };
                let (sh, _) = self.axis_and_tensor(name, plain, span)?;
                if let Some((m, ms)) = mask {
                    self.mask_into(name, &sh, m, ms)?;
                }
                Some(Ty::Real(sh))
            }
            "real" => {
                let [TArg::Pos(t, s)] = args else {
                    self.error(Diagnostic::error("E2004", "`real` takes one argument").label(span, "wrong arguments"));
                    return None;
                };
                match self.zonk(t) {
                    Ty::Nat | Ty::Int | Ty::Rat | Ty::F64 => Some(Ty::scalar_real()),
                    Ty::Idx { shape, .. } => Some(Ty::Real(shape)),
                    other => {
                        let st = self.show(&other);
                        self.error(Diagnostic::error("E2002", format!("`real` expects a number or an index tensor, found `{st}`")).label(*s, "cannot be injected into ℝ"));
                        None
                    }
                }
            }
            "embed" => {
                let [TArg::Pos(w, ws), TArg::Pos(t, ts)] = args else {
                    self.error(Diagnostic::error("E2004", "`embed` takes `(table, indices)`").label(span, "wrong arguments"));
                    return None;
                };
                let Ty::Real(wsh) = self.zonk(w) else {
                    let st = self.show(w);
                    self.error(Diagnostic::error("E2002", format!("`embed` table must be a real tensor `ℝ[V, D]`, found `{st}`")).label(*ws, "not a real tensor"));
                    return None;
                };
                let Ty::Idx { bound, shape } = self.zonk(t) else {
                    let st = self.show(t);
                    self.error(Diagnostic::error("E2002", format!("`embed` indices must be an index tensor `idx[V][…]`, found `{st}`")).label(*ts, "not an index tensor"));
                    return None;
                };
                if wsh.prefix.is_some() || wsh.axes.len() != 2 {
                    let n = self.prog.names();
                    self.error(Diagnostic::error("E2003", "`embed` table must have rank 2").label(*ws, format!("this has shape `{}`", wsh.display(&n))));
                    return None;
                }
                self.unify_dim(&wsh.axes[0].len, &bound, *ts);
                let mut out = shape.clone();
                // The table's column name, when it has one, names the new axis;
                // otherwise it stays unnamed and the context names it.
                out.axes.push(Axis { name: wsh.axes[1].name.clone(), len: wsh.axes[1].len.clone() });
                Some(Ty::Real(out))
            }
            "cross_entropy" => {
                let [TArg::Pos(l, ls), TArg::Pos(y, ys)] = args else {
                    self.error(Diagnostic::error("E2004", "`cross_entropy` takes `(logits, targets)`").label(span, "wrong arguments"));
                    return None;
                };
                let Ty::Real(lsh) = self.zonk(l) else {
                    let st = self.show(l);
                    self.error(Diagnostic::error("E2002", format!("`cross_entropy` logits must be a real tensor, found `{st}`")).label(*ls, "not a real tensor"));
                    return None;
                };
                let Ty::Idx { bound, shape } = self.zonk(y) else {
                    let st = self.show(y);
                    self.error(Diagnostic::error("E2002", format!("`cross_entropy` targets must be an index tensor, found `{st}`")).label(*ys, "not an index tensor"));
                    return None;
                };
                let (lsh, shape) = (self.resolve_shape(&lsh), self.resolve_shape(&shape));
                if lsh.axes.is_empty() {
                    self.error(Diagnostic::error("E2003", "`cross_entropy` logits need a last axis of size the vocabulary").label(*ls, "scalar logits"));
                    return None;
                }
                let v = lsh.axes.last().unwrap().len.clone();
                self.unify_dim(&v, &bound, *ys);
                let lead = Shape { prefix: lsh.prefix, axes: lsh.axes[..lsh.axes.len() - 1].to_vec() };
                self.unify_shape(&lead, &shape, *ys);
                Some(Ty::Real(shape))
            }
            "split_key" => {
                let [TArg::Pos(k, ks)] = args else {
                    self.error(Diagnostic::error("E2004", "`split_key` takes one key").label(span, format!("{} given", args.len())));
                    return None;
                };
                if !matches!(self.zonk(k), Ty::Key) {
                    let st = self.show(k);
                    self.error(Diagnostic::error("E2002", format!("`split_key` expects a key, found `{st}`")).label(*ks, "not a key"));
                    return None;
                }
                Some(Ty::Tuple(vec![Ty::Key, Ty::Key]))
            }
            "dropout" => {
                let [TArg::Pos(r, rs), TArg::Pos(k, ks), TArg::Pos(t, ts)] = args else {
                    self.error(Diagnostic::error("E2004", "`dropout` takes `(rate, key, tensor)`").label(span, "wrong arguments"));
                    return None;
                };
                match self.zonk(r) {
                    Ty::F64 | Ty::Nat | Ty::Rat | Ty::Real(_) => {}
                    other => {
                        let st = self.show(&other);
                        self.error(Diagnostic::error("E2002", format!("`dropout` rate must be a number, found `{st}`")).label(*rs, "not a rate"));
                        return None;
                    }
                }
                if !matches!(self.zonk(k), Ty::Key) {
                    let st = self.show(k);
                    self.error(
                        Diagnostic::error("E2002", format!("`dropout` needs a key, found `{st}`"))
                            .label(*ks, "not a key")
                            .note("the mask is a function of the key alone, so differentiation recomputes the same one; a function that drops out takes a `key` parameter, as an initializer does"),
                    );
                    return None;
                }
                let Ty::Real(sh) = self.zonk(t) else {
                    let st = self.show(t);
                    self.error(Diagnostic::error("E2002", format!("`dropout` expects a real tensor, found `{st}`")).label(*ts, "not a real tensor"));
                    return None;
                };
                Some(Ty::Real(sh))
            }
            "merge" => {
                let [TArg::Axis(a, aspan), TArg::Axis(b, bspan), TArg::Pos(t, s)] = args else {
                    self.error(Diagnostic::error("E2004", "`merge` takes `(axis A, axis B, tensor)`").label(span, "wrong arguments"));
                    return None;
                };
                let Ty::Real(sh) = self.zonk(t) else {
                    let st = self.show(t);
                    self.error(Diagnostic::error("E2002", format!("`merge` expects a real tensor, found `{st}`")).label(*s, "not a real tensor"));
                    return None;
                };
                let sh = self.resolve_shape(&sh);
                let n = self.prog.names();
                let Some(p) = sh.axes.iter().position(|x| x.name.as_deref() == Some(a.as_str())) else {
                    self.no_axis(a, &sh, *aspan);
                    return None;
                };
                let Some(q) = sh.axes.iter().position(|x| x.name.as_deref() == Some(b.as_str())) else {
                    self.no_axis(b, &sh, *bspan);
                    return None;
                };
                if q != p + 1 {
                    self.error(
                        Diagnostic::error("E2003", format!("`merge` needs `{a}` immediately followed by `{b}`"))
                            .label(span, format!("`{a}` is axis {p} and `{b}` is axis {q} of `ℝ{}`", sh.display(&n)))
                            .note("merging axes that are not adjacent would also transpose; `merge` never moves data"),
                    );
                    return None;
                }
                let Some(len) = sh.axes[p].len.mul(&sh.axes[q].len) else {
                    self.error(
                        Diagnostic::error("E1007", format!("`merge` of `{a}` and `{b}` multiplies two symbolic dimensions"))
                            .label(span, format!("`{}` · `{}` is outside the decidable fragment", sh.axes[p].len.display(&*n.dim), sh.axes[q].len.display(&*n.dim)))
                            .help("at least one of the two axes must have a constant length"),
                    );
                    return None;
                };
                self.typed.axis_pos.insert(*aspan, p);
                self.typed.axis_pos.insert(*bspan, q);
                let mut axes: Vec<Axis> = sh.axes[..p].to_vec();
                axes.push(Axis { name: None, len });
                axes.extend_from_slice(&sh.axes[q + 1..]);
                Some(Ty::Real(Shape { prefix: sh.prefix, axes }))
            }
            "split" => {
                let [TArg::Axis(a, aspan), TArg::NamedAxis(n1, l1, _), TArg::NamedAxis(n2, l2, s2), TArg::Pos(t, ts)] = args else {
                    self.error(
                        Diagnostic::error("E2004", "`split` takes `(axis A, n1: L1, n2: L2, tensor)`")
                            .label(span, "wrong arguments")
                            .note("the two new axes are named at the split site, because neither half is named by `A`"),
                    );
                    return None;
                };
                let Ty::Real(sh) = self.zonk(t) else {
                    let st = self.show(t);
                    self.error(Diagnostic::error("E2002", format!("`split` expects a real tensor, found `{st}`")).label(*ts, "not a real tensor"));
                    return None;
                };
                let sh = self.resolve_shape(&sh);
                let Some(p) = sh.axes.iter().position(|x| x.name.as_deref() == Some(a.as_str())) else {
                    self.no_axis(a, &sh, *aspan);
                    return None;
                };
                if n1 == n2 {
                    self.error(Diagnostic::error("E2003", format!("`split` gives both halves the name `{n1}`")).label(*s2, "the two new axes must have different names"));
                    return None;
                }
                let n = self.prog.names();
                let Some(prod) = l1.mul(l2) else {
                    self.error(
                        Diagnostic::error("E1007", format!("`split` of `{a}` multiplies two symbolic dimensions"))
                            .label(span, format!("`{}` · `{}` is outside the decidable fragment", l1.display(&*n.dim), l2.display(&*n.dim)))
                            .help("at least one of the two new axes must have a constant length"),
                    );
                    return None;
                };
                // `L1 · L2 = |A|`: the split moves no data, so it must account
                // for every element. When both sides are known the arithmetic
                // is the whole story and deserves to be told as arithmetic;
                // otherwise the decision procedure takes it, and may solve an
                // inferred length on the way.
                let have = self.resolve_dim(&sh.axes[p].len);
                match (prod.as_nat(), have.as_nat()) {
                    (Some(g), Some(h)) if g != h => {
                        self.error(
                            Diagnostic::error("E2006", format!("`split` of `{a}` does not account for every element"))
                                .label(span, format!("`{n1}` · `{n2}` is {g}, but `{a}` has length {h}"))
                                .help(format!("the two new lengths must multiply to {h}")),
                        );
                        return None;
                    }
                    _ if !self.unify_dim(&prod, &have, span) => return None,
                    _ => {}
                }
                self.typed.axis_pos.insert(*aspan, p);
                let mut axes: Vec<Axis> = sh.axes[..p].to_vec();
                axes.push(Axis { name: Some(n1.clone()), len: l1.clone() });
                axes.push(Axis { name: Some(n2.clone()), len: l2.clone() });
                axes.extend_from_slice(&sh.axes[p + 1..]);
                Some(Ty::Real(Shape { prefix: sh.prefix, axes }))
            }
            "one_hot" => {
                let [TArg::Pos(t, s)] = args else {
                    self.error(Diagnostic::error("E2004", "`one_hot` takes one index tensor").label(span, format!("{} given", args.len())));
                    return None;
                };
                let Ty::Idx { bound, shape } = self.zonk(t) else {
                    let st = self.show(t);
                    self.error(Diagnostic::error("E2002", format!("`one_hot` expects an index tensor `idx[V][…]`, found `{st}`")).label(*s, "not an index tensor"));
                    return None;
                };
                let mut out = self.resolve_shape(&shape);
                out.axes.push(Axis { name: None, len: bound });
                Some(Ty::Real(out))
            }
            "argmax" | "sample" => {
                // `sample(key, logits)`: it draws from its key, one uniform
                // per position (plan 0.10.0 step 7b; the reference's chapter
                // 3, definition "Draws").
                let args = if name == "sample" {
                    let [TArg::Pos(k, ks), rest @ ..] = args else {
                        self.error(Diagnostic::error("E2004", "`sample` takes `(key, logits)`").label(span, "wrong arguments"));
                        return None;
                    };
                    if !matches!(self.zonk(k), Ty::Key) {
                        let st = self.show(k);
                        self.error(
                            Diagnostic::error("E2002", format!("`sample` needs a key, found `{st}`"))
                                .label(*ks, "not a key")
                                .note("the draw is a function of the key, one uniform per position; a function that samples takes a `key` parameter, as one that drops out does"),
                        );
                        return None;
                    }
                    rest
                } else {
                    args
                };
                let (_, sh) = self.one_tensor(name, args, span)?;
                let sh = self.resolve_shape(&sh);
                let Some(last) = sh.axes.last() else {
                    self.error(Diagnostic::error("E2003", format!("`{name}` needs a last axis to reduce")).label(span, "scalar argument"));
                    return None;
                };
                let bound = last.len.clone();
                Some(Ty::Idx { bound, shape: Shape { prefix: sh.prefix, axes: sh.axes[..sh.axes.len() - 1].to_vec() } })
            }
            "split_heads" | "merge_heads" => {
                let (_, sh) = self.one_tensor(name, args, span)?;
                let sh = self.resolve_shape(&sh);
                let (Some(h), Some(hd)) = (self.const_named("H"), self.const_named("HD")) else {
                    self.error(Diagnostic::error("E2012", format!("`{name}` needs the constants `H` and `HD` in scope")).label(span, "0.1.0 reads the number of heads from `const H` and the head size from `const HD`"));
                    return None;
                };
                let n = self.prog.names();
                if name == "split_heads" {
                    let Some(last) = sh.axes.last() else {
                        self.error(Diagnostic::error("E2003", "`split_heads` needs a trailing model axis").label(span, "scalar argument"));
                        return None;
                    };
                    self.unify_dim(&last.len, &DimExpr::nat(h * hd), span);
                    if sh.axes.len() < 2 {
                        self.error(Diagnostic::error("E2003", "`split_heads` expects `ℝ[batch, seq, model]`").label(span, format!("this has shape `{}`", sh.display(&n))));
                        return None;
                    }
                    let k = sh.axes.len();
                    let mut axes = sh.axes[..k - 2].to_vec();
                    axes.push(Axis { name: Some("heads".into()), len: DimExpr::nat(h) });
                    axes.push(sh.axes[k - 2].clone());
                    axes.push(Axis { name: Some("hd".into()), len: DimExpr::nat(hd) });
                    Some(Ty::Real(Shape { prefix: sh.prefix, axes }))
                } else {
                    let k = sh.axes.len();
                    if k < 3 || sh.axes[k - 3].name.as_deref() != Some("heads") || sh.axes[k - 1].name.as_deref() != Some("hd") {
                        self.error(Diagnostic::error("E2003", "`merge_heads` expects `ℝ[batch, heads, seq, hd]`").label(span, format!("this has shape `{}`", sh.display(&n))));
                        return None;
                    }
                    self.unify_dim(&sh.axes[k - 3].len, &DimExpr::nat(h), span);
                    self.unify_dim(&sh.axes[k - 1].len, &DimExpr::nat(hd), span);
                    let mut axes = sh.axes[..k - 3].to_vec();
                    axes.push(sh.axes[k - 2].clone());
                    axes.push(Axis { name: Some("model".into()), len: DimExpr::nat(h * hd) });
                    Some(Ty::Real(Shape { prefix: sh.prefix, axes }))
                }
            }
            "positions" | "causal_mask" => {
                let [TArg::NamedAxis(a, len, _)] = args else {
                    self.error(Diagnostic::error("E2004", format!("`{name}` takes one named axis, e.g. `{name}(seq: T)`")).label(span, "wrong arguments"));
                    return None;
                };
                if name == "positions" {
                    Some(Ty::Idx { bound: len.clone(), shape: Shape::closed(vec![Axis { name: Some(a.clone()), len: len.clone() }]) })
                } else {
                    // A mask: position (i, j) allowed when j ≤ i (plan 0.10.0
                    // step 7b).
                    Some(Ty::Truth(Shape::closed(vec![Axis { name: Some(a.clone()), len: len.clone() }, Axis { name: Some(format!("{a}2")), len: len.clone() }])))
                }
            }
            "grad" => {
                let [TArg::Pos(f, fs)] = args else {
                    self.error(Diagnostic::error("E2004", "`grad` takes one function").label(span, "wrong arguments"));
                    return None;
                };
                let Ty::Fn { params, ret } = self.zonk(f) else {
                    let st = self.show(f);
                    self.error(Diagnostic::error("E2002", format!("`grad` expects a function `λ θ. …`, found `{st}`")).label(*fs, "not a function"));
                    return None;
                };
                if params.len() != 1 {
                    self.error(Diagnostic::error("E2004", "`grad` differentiates a function of one argument").label(*fs, format!("{} parameters", params.len())));
                    return None;
                }
                self.unify(&Ty::scalar_real(), &ret, *fs);
                Some(Ty::Fn { params: params.clone(), ret: Box::new(params[0].clone()) })
            }
            "matmul" => {
                let [TArg::Pos(a, sa), TArg::Pos(b, sb)] = args else {
                    self.error(Diagnostic::error("E2004", "`matmul` takes two matrices").label(span, "wrong arguments"));
                    return None;
                };
                let (Ty::Real(x), Ty::Real(y)) = (self.zonk(a), self.zonk(b)) else {
                    self.error(Diagnostic::error("E2002", "`matmul` expects real tensors").label(span, "not real tensors"));
                    return None;
                };
                let (x, y) = (self.resolve_shape(&x), self.resolve_shape(&y));
                if x.rank() != Some(2) || y.rank() != Some(2) {
                    self.error(Diagnostic::error("E2003", "`matmul` expects rank-2 tensors").label(*sa, "left operand").label(*sb, "right operand"));
                    return None;
                }
                self.unify_dim(&x.axes[1].len, &y.axes[0].len, span);
                Some(Ty::Real(Shape::closed(vec![x.axes[0].clone(), y.axes[1].clone()])))
            }
            _ => unreachable!("builtin table"),
        }
    }

    fn const_named(&self, name: &str) -> Option<u64> {
        self.prog.units[self.unit].consts.get(name).map(|c| c.value)
    }
}
