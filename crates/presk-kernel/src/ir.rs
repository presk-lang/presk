//! PSK-Kernel v0: one kernel per PSK-Core tensor primitive at concrete
//! shapes and one machine type — a loop nest over buffers with scalar
//! operations. Buffers are row-major; inputs are numbered `0..n`, the output
//! is buffer `n`. The textual form (`Display`) is what `presk dump --stage
//! kernel` prints.

use std::fmt;

/// The machine type of a kernel's real buffers. Defined at the runtime seam
/// since 0.5.0 step 2, because a realization assigns it per site and the
/// backends must agree on what the sites mean.
pub use presk_rt::Dtype;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufKind {
    /// Reals in the kernel's dtype.
    Real,
    /// Indices, `i64`.
    Idx,
    /// A parameter stored as integers with a scale per channel, the scales
    /// constant along the `span` axes from axis `over` of the kernel's view
    /// (0.6.0 step 5b, D44). A `Load` or `VLoad` of it yields `f32(q)·s` in
    /// the kernel's arithmetic type. The lowering never produces it: it
    /// emits ordinary real loads, and the host marks an input it hands
    /// integer weights to ([`BufKind::of_quant`]), so no kernel shape needs
    /// to know about quantisation. `span` is one unless the program reads
    /// the parameter through `split` of the axis the scales are constant
    /// along, as the Llama decoder reads its output projection (D104,
    /// plan 0.10.1 step 6).
    Quant { bits: u8, over: usize, span: usize },
    /// Reals stored in a machine type narrower than the kernel's, `f32` or
    /// `bf16` (plan 0.12.0 step 2, D121): a parameter the realization stores
    /// in its own type (`params`), read by a kernel of a wider one. A `Load`
    /// or `VLoad` of it widens it, exactly, to the kernel's arithmetic type.
    /// As for integer weights, the lowering never produces it: the host
    /// marks the input it hands such a buffer ([`BufKind::widened`]), so
    /// that no copy of it is converted at the kernel's edge.
    Wide(Dtype),
}

impl BufKind {
    /// The kind of a kernel input of reals of type `stored` read by a kernel
    /// of type `kernel`: [`BufKind::Wide`] when `stored` is narrower, so
    /// that the kernel's loads widen it exactly; `None` when it is the same
    /// type or a wider one, which the host converts at the edge as it
    /// always has (a `bf16` kernel's inputs are `bf16`).
    pub fn widened(stored: Dtype, kernel: Dtype) -> Option<BufKind> {
        (stored.bytes() < kernel.bytes()).then_some(BufKind::Wide(stored))
    }

    /// The kind of a kernel input of integer weights `q` read through a view
    /// of axes `dims`, the elements in their stored order: the run of the
    /// view's axes that is the stored axis the scales are constant along,
    /// found by the elements after it (`q.inner`) and its length (`q.k`).
    /// The stored axis itself when the view keeps it (a parameter, the slice
    /// of a stacked one); several when `split` cut it (D104). `None` when no
    /// run of the view's axes is exactly that axis, as after a `merge` of it
    /// with another: the host then hands the kernel the weights' values,
    /// `f32(q)·s`, which is what every load of them computes.
    pub fn of_quant(q: &presk_rt::QBuf, dims: &[usize]) -> Option<BufKind> {
        if q.over < dims.len() && dims[q.over] == q.k && dims[q.over + 1..].iter().product::<usize>() == q.inner {
            return Some(BufKind::Quant { bits: q.bits, over: q.over, span: 1 });
        }
        let mut a = dims.len();
        let mut p = 1;
        while p < q.inner {
            a = a.checked_sub(1)?;
            p *= dims[a];
        }
        let end = a;
        let mut k = 1;
        while k < q.k {
            a = a.checked_sub(1)?;
            k *= dims[a];
        }
        (p == q.inner && k == q.k).then_some(BufKind::Quant { bits: q.bits, over: a, span: end - a })
    }
}

impl BufSpec {
    /// The strides of the scales of a [`BufKind::Quant`] buffer, one per
    /// axis, zero along the `span` axes from `over`: the scale of element
    /// `ix` is at `Σ ix_a · sstride_a`.
    pub fn scale_strides(&self) -> Vec<usize> {
        let BufKind::Quant { over, span, .. } = self.kind else { return vec![0; self.dims.len()] };
        let mut s = vec![0; self.dims.len()];
        let mut acc = 1;
        for a in (0..self.dims.len()).rev() {
            if !(over..over + span).contains(&a) {
                s[a] = acc;
                acc *= self.dims[a];
            }
        }
        s
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BufSpec {
    pub dims: Vec<usize>,
    pub kind: BufKind,
    /// Axis names, for the textual form (`batch`, `_`).
    pub names: Vec<Option<String>>,
}

impl BufSpec {
    pub fn numel(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn strides(&self) -> Vec<usize> {
        let mut s = vec![1; self.dims.len()];
        for i in (0..self.dims.len().saturating_sub(1)).rev() {
            s[i] = s[i + 1] * self.dims[i + 1];
        }
        s
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    /// Integer arithmetic on index expressions.
    IAdd,
    IMul,
    /// An addition of a sum, rounded to the kernel's accumulation format
    /// (plan 0.18.0 step 3, D206): every addition of a contraction's or a
    /// reduction's running sum, and the additions that combine partial
    /// sums. An `Add` wherever the kernel's formats are one.
    Accum,
    /// A product that is a term of a sum, rounded to the kernel's product
    /// format (D206). A `Mul` wherever the kernel's formats are one.
    Product,
}

impl BinOp {
    /// The operation a backend that computes in one format performs:
    /// `Accum` an addition, `Product` a multiplication, every other itself.
    pub fn plain(self) -> BinOp {
        match self {
            BinOp::Accum => BinOp::Add,
            BinOp::Product => BinOp::Mul,
            op => op,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Exp,
    Log,
    Tanh,
    Sqrt,
    Sin,
    Cos,
    Erf,
    Abs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
}

/// Scalar expressions. `Iv`, `Si`, `I`, `LoadI`, `IAdd`/`IMul` and `ToI` are
/// integers; everything else is a real of the kernel's dtype. `Cmp` compares
/// two reals and `ICmp` two integers; both are used only as the condition of
/// `Select` and `If`.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    F(f64),
    I(i64),
    /// Load a real from buffer `.0` at the index expressions `.1` (one per axis).
    Load(usize, Vec<Expr>),
    LoadI(usize, Vec<Expr>),
    /// A loop variable.
    Iv(usize),
    /// A real scalar variable.
    Sv(usize),
    /// An integer scalar variable.
    Si(usize),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Un(UnOp, Box<Expr>),
    Cmp(CmpOp, Box<Expr>, Box<Expr>),
    /// The comparison of two integer expressions (plan 0.19.0 step 1,
    /// D222): a window's guard, `0 ≤ s·i + d·k − p0 < N`, exact at any
    /// length, where a comparison through `ToF` would round an index above
    /// the kernel type's significand (2048 in binary16).
    ICmp(CmpOp, Box<Expr>, Box<Expr>),
    Select(Box<Expr>, Box<Expr>, Box<Expr>),
    ToF(Box<Expr>),
    ToI(Box<Expr>),

    // ----- the vector form (0.6.0 step 1) -----
    //
    // A *lane* is an independent element of the same computation, never a
    // partial sum of one: the blocked contraction's accumulators are
    // different output columns, so lanes touch no addition's position and a
    // vector kernel is bit-identical to its scalar form (D42). Nothing here
    // may be used to split a reduction — that would be an `Interleaved`
    // order and owes a declared reassociation.
    /// A vector variable of the kernel's lane width.
    Vv(usize),
    /// `width` contiguous reals from buffer `.0`, the index naming the first.
    VLoad(usize, Vec<Expr>),
    /// The same scalar in every lane.
    VSplat(Box<Expr>),
    /// Lane-wise arithmetic.
    VBin(BinOp, Box<Expr>, Box<Expr>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    For { var: usize, bound: usize, body: Vec<Stmt> },
    Set { var: usize, value: Expr },
    SetI { var: usize, value: Expr },
    /// Assign a *loop* variable — the one an index expression reads through
    /// [`Expr::Iv`]. A `For` is the only other thing that writes one, so this
    /// is what lets a lowering unroll an index: `k = cb·n + t` for a literal
    /// `t`, which is how an interleaved contraction addresses its terms
    /// (0.5.0 step 7). The variable is not a loop bound and carries no
    /// iteration of its own.
    SetL { var: usize, value: Expr },
    /// Assign a vector variable (0.6.0 step 1).
    VSet { var: usize, value: Expr },
    /// Store a vector to `width` contiguous reals, the index naming the first.
    VStore { buf: usize, index: Vec<Expr>, value: Expr },
    Store { buf: usize, index: Vec<Expr>, value: Expr },
    StoreI { buf: usize, index: Vec<Expr>, value: Expr },
    If { cond: Expr, then: Vec<Stmt> },
}

/// How a kernel's iterations are divided among workers (0.7.0 step 3): what a
/// kernel carries of its plan's thread split. A backend may run any of them on
/// one worker, all being bit-identical.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Threads {
    /// The executor's own choice: the outermost loop, when it is parallel
    /// ([`Kernel::parallel_outer`]), over every worker, above a work threshold.
    #[default]
    Default,
    /// One worker.
    One,
    /// The loop at `depth`, parallel in the sense of [`Kernel::parallel_at`],
    /// divided among `workers`, whatever the work.
    At { depth: usize, workers: usize },
}

/// The formats a kernel's operations are rounded to (plan 0.18.0 step 3,
/// D206): its arithmetic format, every operation's but the two below; its
/// product format, a sum's products of terms' ([`BinOp::Product`]); and its
/// accumulation format, a sum's additions' ([`BinOp::Accum`]); and, where
/// its result is stored in an affine format rather than in its storage
/// type, that format (step 4, D207), which its store rounds to by its
/// rescaling. Every kernel of a native realization computes in its storage
/// type's arithmetic type alone and stores in its storage type
/// ([`Arith::native`]); any other is the kernel interpreter's to emulate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Arith {
    pub arith: presk_format::Format,
    pub product: presk_format::Format,
    pub accum: presk_format::Format,
    pub store: Option<presk_format::Format>,
}

impl Arith {
    /// One format for every operation, the result stored in the storage
    /// type.
    pub fn one(f: presk_format::Format) -> Arith {
        Arith { arith: f, product: f, accum: f, store: None }
    }

    /// The arithmetic type of `dtype` for every operation, α(τ): how every
    /// kernel computed before 0.18.0.
    pub fn native(dtype: Dtype) -> Arith {
        Arith::one(presk_format::Format::Float(dtype.arith().format()))
    }

    /// Whether a kernel stored in `dtype` with these formats is one a
    /// native backend computes: a native type, or binary16 or `e8m15`
    /// (plan 0.18.2 step 2, D216), in its arithmetic type.
    pub fn is_native(self, dtype: Dtype) -> bool {
        (dtype.is_native() || dtype.coded()) && self == Arith::native(dtype)
    }
}

impl fmt::Display for Arith {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "arith {} product {} accum {}", self.arith, self.product, self.accum)?;
        match self.store {
            Some(s) => write!(f, " store {s}"),
            None => Ok(()),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Kernel {
    /// `add`, `softmax axis seq2`, …: the primitive it realizes.
    pub name: String,
    /// The storage type of its real buffers.
    pub dtype: Dtype,
    /// What its operations are rounded to (plan 0.18.0 step 3, D206):
    /// [`Arith::native`] of `dtype` but where a realization says otherwise.
    pub arith: Arith,
    pub inputs: Vec<BufSpec>,
    pub output: BufSpec,
    /// Numbers of loop variables, real scalars and integer scalars.
    pub nloops: usize,
    pub nreal: usize,
    pub nint: usize,
    /// Vector variables, and how many lanes each holds. A width of one is a
    /// scalar kernel, which is every kernel before 0.6.0.
    pub nvec: usize,
    pub lanes: usize,
    pub body: Vec<Stmt>,
    /// The thread split the kernel's plan states (0.7.0 step 3). Not part
    /// of the textual form.
    pub threads: Threads,
}

impl Kernel {
    pub fn out_buf(&self) -> usize {
        self.inputs.len()
    }

    /// Whether the kernel stores reals into binary16 or `e8m15`, each store
    /// a narrowing from `f32` that the overflow guard checks (plan 0.18.2
    /// step 4, D218): the kernels whose call has a flag.
    pub fn guarded(&self) -> bool {
        self.dtype.coded() && self.output.kind == BufKind::Real
    }

    /// The bound of the outermost loop when splitting it across threads is
    /// safe. Two conditions: the body is a single loop nest, and every store
    /// indexes the output with that loop's variable *directly*, so different
    /// iterations write different elements. A reduction over the outer axis
    /// fails the second (its store has no such index), and so does a
    /// scatter like `embed_vjp`, whose index is a loaded value.
    ///
    /// Splitting on such an axis is exact: each output element is computed by
    /// the same inner loops in the same order, only on another thread.
    pub fn parallel_outer(&self) -> Option<usize> {
        let [Stmt::For { var, bound, body }] = self.body.as_slice() else { return None };
        let (mut stores, mut ok) = (0usize, true);
        fn walk(stmts: &[Stmt], var: usize, stores: &mut usize, ok: &mut bool) {
            for s in stmts {
                match s {
                    Stmt::For { body, .. } => walk(body, var, stores, ok),
                    Stmt::If { then, .. } => walk(then, var, stores, ok),
                    Stmt::Store { index, .. } | Stmt::StoreI { index, .. } => {
                        *stores += 1;
                        if !index.iter().any(|e| matches!(e, Expr::Iv(v) if *v == var)) {
                            *ok = false;
                        }
                    }
                    // An assignment to the parallel candidate's own
                    // variable would break the disjointness the analysis is
                    // about, so it disqualifies the axis.
                    Stmt::SetL { var: v, .. } if *v == var => *ok = false,
                    Stmt::VStore { index, .. } => {
                        *stores += 1;
                        if !index.iter().any(|e| matches!(e, Expr::Iv(v) if *v == var)) {
                            *ok = false;
                        }
                    }
                    Stmt::Set { .. } | Stmt::SetI { .. } | Stmt::SetL { .. } | Stmt::VSet { .. } => {}
                }
            }
        }
        walk(body, *var, &mut stores, &mut ok);
        if ok && stores > 0 { Some(*bound) } else { None }
    }
}

impl Kernel {
    /// The bound of the loop at `depth` when dividing its iterations among
    /// workers is exact (language reference, definition "Parallel loop"):
    /// the loops down to it form a perfect nest, its variable `v` is never
    /// assigned in its body, and there is one position of the output buffer
    /// at which every store to that buffer, and every load from it, is
    /// indexed by `c·v + t` for a constant `c` and a constant `t` whose lanes
    /// all lie in `[0, c)`. Distinct iterations then touch disjoint elements
    /// of the output, so each output element is computed by the same
    /// statements in the same order whichever worker runs it. Depth 0 with
    /// `c = 1, t = 0` is [`Kernel::parallel_outer`]'s case, which stays the
    /// analysis of the executor's default split.
    pub fn parallel_at(&self, depth: usize) -> Option<usize> {
        let mut stmts = self.body.as_slice();
        let mut d = 0;
        loop {
            let [Stmt::For { var, bound, body }] = stmts else { return None };
            if d == depth {
                return self.writes_disjoint(*var, body).then_some(*bound);
            }
            stmts = body;
            d += 1;
        }
    }

    fn writes_disjoint(&self, v: usize, body: &[Stmt]) -> bool {
        let out = self.out_buf();
        // Every access to the output: its index, and whether it spans the
        // kernel's lanes along the last axis.
        let mut accesses: Vec<(Vec<Expr>, bool)> = Vec::new();
        let mut stores = 0usize;
        let mut assigned = false;
        fn exprs(e: &Expr, out: usize, acc: &mut Vec<(Vec<Expr>, bool)>) {
            match e {
                Expr::Load(b, ix) | Expr::LoadI(b, ix) => {
                    if *b == out {
                        acc.push((ix.clone(), false));
                    }
                    ix.iter().for_each(|x| exprs(x, out, acc));
                }
                Expr::VLoad(b, ix) => {
                    if *b == out {
                        acc.push((ix.clone(), true));
                    }
                    ix.iter().for_each(|x| exprs(x, out, acc));
                }
                Expr::Bin(_, a, b) | Expr::Cmp(_, a, b) | Expr::ICmp(_, a, b) | Expr::VBin(_, a, b) => {
                    exprs(a, out, acc);
                    exprs(b, out, acc);
                }
                Expr::Un(_, a) | Expr::ToF(a) | Expr::ToI(a) | Expr::VSplat(a) => exprs(a, out, acc),
                Expr::Select(c, a, b) => {
                    exprs(c, out, acc);
                    exprs(a, out, acc);
                    exprs(b, out, acc);
                }
                Expr::F(_) | Expr::I(_) | Expr::Iv(_) | Expr::Sv(_) | Expr::Si(_) | Expr::Vv(_) => {}
            }
        }
        fn walk(stmts: &[Stmt], v: usize, out: usize, acc: &mut Vec<(Vec<Expr>, bool)>, stores: &mut usize, assigned: &mut bool) {
            for s in stmts {
                match s {
                    Stmt::For { body, .. } => walk(body, v, out, acc, stores, assigned),
                    Stmt::If { cond, then } => {
                        exprs(cond, out, acc);
                        walk(then, v, out, acc, stores, assigned);
                    }
                    Stmt::Store { buf, index, value } | Stmt::StoreI { buf, index, value } | Stmt::VStore { buf, index, value } => {
                        if *buf == out {
                            *stores += 1;
                            acc.push((index.clone(), matches!(s, Stmt::VStore { .. })));
                        }
                        index.iter().for_each(|x| exprs(x, out, acc));
                        exprs(value, out, acc);
                    }
                    Stmt::SetL { var, value } => {
                        if *var == v {
                            *assigned = true;
                        }
                        exprs(value, out, acc);
                    }
                    Stmt::Set { value, .. } | Stmt::SetI { value, .. } | Stmt::VSet { value, .. } => exprs(value, out, acc),
                }
            }
        }
        walk(body, v, out, &mut accesses, &mut stores, &mut assigned);
        if assigned || stores == 0 {
            return false;
        }
        // `c·v + t` at a position: `(c, t)`, or nothing.
        let affine = |e: &Expr| -> Option<(i64, i64)> {
            match e {
                Expr::Iv(x) if *x == v => Some((1, 0)),
                Expr::Bin(BinOp::IMul, a, b) => match (a.as_ref(), b.as_ref()) {
                    (Expr::Iv(x), Expr::I(c)) | (Expr::I(c), Expr::Iv(x)) if *x == v => Some((*c, 0)),
                    _ => None,
                },
                Expr::Bin(BinOp::IAdd, a, b) => match (a.as_ref(), b.as_ref()) {
                    (Expr::Bin(BinOp::IMul, p, q), Expr::I(t)) => match (p.as_ref(), q.as_ref()) {
                        (Expr::Iv(x), Expr::I(c)) | (Expr::I(c), Expr::Iv(x)) if *x == v => Some((*c, *t)),
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            }
        };
        let rank = self.output.dims.len();
        (0..rank).any(|p| {
            accesses.iter().all(|(ix, vector)| {
                let span = if *vector && p + 1 == rank { self.lanes as i64 } else { 1 };
                matches!(ix.get(p).and_then(affine), Some((c, t)) if c >= 1 && t >= 0 && t + span <= c)
            })
        })
    }
}

// ----- textual form ----------------------------------------------------------

fn spec(s: &BufSpec, dtype: Dtype) -> String {
    let axes: Vec<String> = s.dims.iter().zip(&s.names).map(|(d, n)| match n {
        Some(n) => format!("{n}: {d}"),
        None => d.to_string(),
    }).collect();
    let t = match s.kind {
        BufKind::Real => dtype.to_string(),
        BufKind::Wide(d) => d.to_string(),
        BufKind::Idx => "i64".into(),
        BufKind::Quant { bits, over, span: 1 } => format!("int{bits}/{over}"),
        BufKind::Quant { bits, over, span } => format!("int{bits}/{over}..{}", over + span),
    };
    format!("{t}[{}]", axes.join(", "))
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expr::F(x) => write!(f, "{x}"),
            Expr::I(i) => write!(f, "{i}"),
            Expr::Load(b, ix) | Expr::LoadI(b, ix) => write!(f, "%{b}[{}]", ix.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(", ")),
            Expr::Iv(v) => write!(f, "i{v}"),
            Expr::Sv(v) => write!(f, "s{v}"),
            Expr::Si(v) => write!(f, "n{v}"),
            Expr::Vv(v) => write!(f, "v{v}"),
            Expr::VLoad(b, ix) => write!(f, "%{b}[{}]<v>", ix.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(", ")),
            Expr::VSplat(x) => write!(f, "splat({x})"),
            Expr::VBin(op, a, b) => write!(f, "({a} {} {b})<v>", match op {
                BinOp::Add | BinOp::IAdd | BinOp::Accum => "+",
                BinOp::Sub => "-",
                BinOp::Mul | BinOp::IMul | BinOp::Product => "*",
                BinOp::Div => "/",
            }),
            Expr::Bin(op, a, b) => {
                let s = match op {
                    BinOp::Add | BinOp::IAdd | BinOp::Accum => "+",
                    BinOp::Sub => "-",
                    BinOp::Mul | BinOp::IMul | BinOp::Product => "*",
                    BinOp::Div => "/",
                };
                write!(f, "({a} {s} {b})")
            }
            Expr::Un(op, a) => write!(f, "{}({a})", format!("{op:?}").to_lowercase()),
            Expr::Cmp(op, a, b) | Expr::ICmp(op, a, b) => {
                let s = match op {
                    CmpOp::Lt => "<",
                    CmpOp::Le => "<=",
                    CmpOp::Gt => ">",
                    CmpOp::Ge => ">=",
                    CmpOp::Eq => "==",
                };
                write!(f, "({a} {s} {b})")
            }
            Expr::Select(c, a, b) => write!(f, "select({c}, {a}, {b})"),
            Expr::ToF(a) => write!(f, "real({a})"),
            Expr::ToI(a) => write!(f, "int({a})"),
        }
    }
}

fn fmt_stmts(stmts: &[Stmt], indent: usize, out: &mut String) {
    let pad = "  ".repeat(indent);
    for s in stmts {
        match s {
            Stmt::For { var, bound, body } => {
                out.push_str(&format!("{pad}for i{var} in 0..{bound} {{\n"));
                fmt_stmts(body, indent + 1, out);
                out.push_str(&format!("{pad}}}\n"));
            }
            Stmt::Set { var, value } => out.push_str(&format!("{pad}s{var} = {value}\n")),
            Stmt::SetI { var, value } => out.push_str(&format!("{pad}n{var} = {value}\n")),
            Stmt::SetL { var, value } => out.push_str(&format!("{pad}i{var} = {value}\n")),
            Stmt::VSet { var, value } => out.push_str(&format!("{pad}v{var} = {value}\n")),
            Stmt::VStore { buf, index, value } => out.push_str(&format!("{pad}%{buf}[{}] <v= {value}\n", index.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(", "))),
            Stmt::Store { buf, index, value } | Stmt::StoreI { buf, index, value } => {
                out.push_str(&format!("{pad}%{buf}[{}] = {value}\n", index.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(", ")));
            }
            Stmt::If { cond, then } => {
                out.push_str(&format!("{pad}if {cond} {{\n"));
                fmt_stmts(then, indent + 1, out);
                out.push_str(&format!("{pad}}}\n"));
            }
        }
    }
}

impl fmt::Display for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ins: Vec<String> = self.inputs.iter().enumerate().map(|(i, s)| format!("%{i} : {}", spec(s, self.dtype))).collect();
        // The formats are written only where they are not the storage
        // type's arithmetic type, so that every native kernel's text is
        // what it was before 0.18.0.
        let arith = if self.arith == Arith::native(self.dtype) { String::new() } else { format!(" {}", self.arith) };
        writeln!(f, "kernel {} ({}) -> %{} : {}{arith} {{", self.name, ins.join(", "), self.out_buf(), spec(&self.output, self.dtype))?;
        let mut body = String::new();
        fmt_stmts(&self.body, 1, &mut body);
        f.write_str(&body)?;
        f.write_str("}\n")
    }
}
