//! The conformance suite of the Cranelift backend (plan 0.3.0 §3.4): every example
//! entry and every tensor primitive against the reference interpreter at 256
//! bits, in f64 and in f32, within a stated tolerance per realization
//! `|x − x̂| ≤ ε·(|x| + a)`; in `bf16`, and since plan 0.18.2 step 2 (D216)
//! in binary16 and `e8m15`, `bf16`'s band in their units.

use std::path::{Path, PathBuf};
use std::sync::Once;

use presk_interp::{Interp, RunOptions};
use presk_cranelift::native_backend;
use presk_rt::layout::Split;
use presk_rt::{Backend, Dtype, Realization, Value};
use presk_syntax::diag::render_all;
use presk_syntax::{SourceMap, parse_file};
use presk_types::check;
use presk_types::elab::{self, ElabProgram, Options};
use rug::Float;

type IValue = presk_interp::Value<Float>;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn chdir_root() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| std::env::set_current_dir(repo_root()).unwrap());
}

fn prepare(rel: &str, consts: &[(&str, u64)]) -> (ElabProgram, presk_core::Program) {
    chdir_root();
    let mut sm = SourceMap::new();
    let id = sm.load(Path::new(rel)).unwrap();
    let (program, diags) = parse_file(&sm, id);
    assert!(diags.iter().all(|d| !d.is_error()), "{}", render_all(&diags, &sm, false));
    let opts = Options { const_overrides: consts.iter().map(|(n, v)| (n.to_string(), *v)).collect() };
    let (prog, diags) = elab::elaborate(&mut sm, id, program, &opts);
    assert!(diags.iter().all(|d| !d.is_error()), "{}", render_all(&diags, &sm, false));
    let (typed, diags) = check::check(&sm, &prog);
    assert!(diags.iter().all(|d| !d.is_error()), "{}", render_all(&diags, &sm, false));
    let (mut core, diags) = presk_core::lower(&prog, &typed);
    assert!(diags.is_empty(), "{}", render_all(&diags, &sm, false));
    let diags = presk_core::ad::transform(&mut core);
    assert!(diags.is_empty(), "{}", render_all(&diags, &sm, false));
    presk_core::verify(&core).unwrap();
    (prog, core)
}

/// The tolerance of a realization: `(ε, a)`. Since 0.5.0 step 2 the suite is
/// parameterized by a `Realization` rather than a machine type, so a mixed or
/// reassociated one is reported the same way a uniform one is (D34). The
/// bands are the storage type's, loosened by the reduction order when it
/// reassociates.
fn tol(r: &Realization) -> (f64, f64) {
    let (eps, a) = match r.default {
        Dtype::F64 => (2f64.powi(-40), 2f64.powi(-50)),
        Dtype::F32 => (2f64.powi(-15), 2f64.powi(-20)),
        // bf16 keeps eight bits of significand, so `u = 2⁻⁸`, and a value of
        // order one carries an absolute error of up to `2⁻⁸` before anything
        // has happened to it (the comment said `2⁻⁹` until 0.10.0 step 8). The floor `a` is what makes the band mean
        // something: without it a result near a cancellation has unbounded
        // *relative* error, which says nothing about the kernel. Measured
        // worst over the examples: 3.2e-2 (0.7.0 step 2). The programs of
        // tests/ report their bf16 gap without asserting it (D58).
        Dtype::BF16 => (2f64.powi(-4), 2f64.powi(-5)),
        // binary16 and `e8m15` (plan 0.18.2 step 2, D216): `bf16`'s relative
        // band in their units (`u = 2⁻¹¹` and `2⁻¹⁶`), with its floor.
        // Measured worst over the examples: 5.5e-3 and 1.9e-4.
        Dtype::F16 => (2f64.powi(-7), 2f64.powi(-5)),
        Dtype::E8M15 => (2f64.powi(-12), 2f64.powi(-5)),
        d => d.unreachable(),
    };
    if r.order.is_exact() { (eps, a) } else { (eps * 8.0, a) }
}

/// The largest `|x − x̂| / (|x| + a)` over the leaves, and the leaf path of the worst.
fn worst(reference: &IValue, got: &Value, a: f64, path: &str, out: &mut (f64, String)) {
    match (reference, got) {
        (IValue::Real(t), Value::Real(g)) => {
            assert_eq!(t.axes.iter().map(|x| x.len).collect::<Vec<_>>(), g.axes.iter().map(|x| x.len).collect::<Vec<_>>(), "{path}: shapes");
            let gd = g.data.to_f64();
            for (i, (x, y)) in t.data.iter().zip(&gd).enumerate() {
                let xf = x.to_f64();
                if xf.is_infinite() && y.is_infinite() && (xf > 0.0) == (*y > 0.0) {
                    continue;
                }
                let r = (xf - y).abs() / (xf.abs() + a);
                if r > out.0 || r.is_nan() {
                    *out = (if r.is_nan() { f64::INFINITY } else { r }, format!("{path}[{i}]: {xf} vs {y}"));
                }
            }
        }
        (IValue::Idx { t, .. }, Value::Idx { t: g, .. }) => {
            let gd = g.data.to_f64();
            for (i, (x, y)) in t.data.iter().zip(&gd).enumerate() {
                if *x as f64 != *y {
                    *out = (f64::INFINITY, format!("{path}[{i}]: index {x} vs {y}"));
                }
            }
        }
        (IValue::Tuple(xs), Value::Tuple(ys)) => xs.iter().zip(ys).enumerate().for_each(|(i, (x, y))| worst(x, y, a, &format!("{path}.{i}"), out)),
        (IValue::Record(xs), Value::Record(ys)) => xs.iter().zip(ys).for_each(|((n, x), (_, y))| worst(x, y, a, &format!("{path}.{n}"), out)),
        (IValue::Nat(x), Value::Nat(y)) => assert_eq!(x, y),
        (IValue::F64(x), Value::F64(y)) => assert_eq!(x, y),
        (x, y) => panic!("{path}: {} vs {}", x.kind(), y.kind()),
    }
}

fn check_entry(rel: &str, consts: &[(&str, u64)], entry: &str, dims: &[(&str, u64)], realize: &Realization) -> f64 {
    let (prog, core) = prepare(rel, consts);
    let opts = RunOptions { entry: entry.into(), dims: dims.iter().map(|(n, v)| (n.to_string(), *v)).collect(), seed: 0, bits: 256, digits: 17 };
    let reference = presk_interp::run(&core, &prog, &opts).unwrap_or_else(|e| panic!("{entry}: {}", e.message));
    let mut backend = native_backend(&core, &prog, realize).unwrap();
    let out = presk_rt::run_with(&mut backend, &core, &prog, &opts, realize).unwrap_or_else(|e| panic!("{entry} on the kernel backend: {}", e.message));
    let got = Value::from_interp(&out.result).unwrap();
    let (eps, a) = tol(realize);
    let mut w = (0.0, String::new());
    worst(&reference.result, &got, a, entry, &mut w);
    // The band is asserted on the examples, which the language reference's
    // conformance definition covers, in every realization; on the compiler's
    // own test programs in f64 and f32. Their bf16 gap is reported: on
    // stack_prefix_grad's gradient, where a small result is left over from
    // larger terms cancelling, it crosses the band on some inputs and not
    // others, with 0.6.0's kernels as with these (D58).
    // binary16's AdamW step is reported too: its ε = 10⁻⁸ rounds to zero,
    // and a second moment of zero divides by it (the `f16` study; D208's
    // range rules refuse such a site at a solve).
    let reported = realize.default == Dtype::BF16 && !rel.starts_with("examples/spec/") || realize.default == Dtype::F16 && entry == "adamw.step";
    if !reported {
        assert!(w.0 <= eps, "{rel} {entry} ({}): gap {:.3e} > {eps:.3e} at {}", realize.label(), w.0, w.1);
    }
    w.0
}

const TINY: &[(&str, u64)] = &[("V", 64), ("D", 16), ("H", 2), ("L", 2)];
// The MLPerf transcription, executed since 0.6.0 step 8 (D53): BERT-large's
// program at tiny constants — post-normalized, three embeddings, the span head.
const BERT_TINY: &[(&str, u64)] = &[("V", 100), ("D", 16), ("H", 2), ("L", 2)];

#[test]
fn examples_conform() {
    type Case = (&'static str, &'static [(&'static str, u64)], &'static str, &'static [(&'static str, u64)]);
    let cases: &[Case] = &[
        ("examples/spec/mlp/mlp.psk", &[], "mse", &[("D", 4), ("B", 2)]),
        ("examples/spec/mlp/mlp.psk", &[], "mse_grad", &[("D", 4), ("B", 2)]),
        ("examples/spec/layernorm/layernorm.psk", &[], "LayerNorm{8}.apply", &[("batch", 3)]),
        ("examples/spec/layernorm/layernorm.psk", &[], "RMSNorm{8}.apply", &[("batch", 3)]),
        ("examples/spec/minigpt/minigpt.psk", TINY, "MiniGPT.apply", &[("B", 2), ("T", 8)]),
        ("examples/spec/minigpt/train_minigpt.psk", TINY, "loss", &[("B", 2), ("T", 8)]),
        ("examples/spec/minigpt/train_minigpt.psk", TINY, "adamw.step", &[("B", 2), ("T", 8)]),
        ("examples/spec/minigpt/serve_minigpt.psk", TINY, "next_token", &[("B", 2), ("T", 8)]),
        ("examples/tests/data/stack_grad.psk", &[], "loss_grad", &[("B", 2)]),
        ("examples/tests/data/stack_prefix_grad.psk", &[], "loss_grad", &[("B", 3)]),
        ("examples/tests/train/mlp_regression.psk", &[], "loss", &[("B", 4)]),
        ("examples/coverage/bert.psk", BERT_TINY, "BertSquad.apply", &[("B", 2), ("T", 8)]),
        // `batch_norm` over its states, its gradient, `sgd.step` (D224).
        ("examples/tests/train/bn_sgd.psk", &[], "Reg.apply", &[("B", 4)]),
        ("examples/tests/train/bn_sgd.psk", &[], "loss_grad", &[("B", 4)]),
        ("examples/tests/train/bn_sgd.psk", &[], "sgd.step", &[("B", 4)]),
    ];
    let mut report = String::new();
    for (rel, consts, entry, dims) in cases {
        let g64 = check_entry(rel, consts, entry, dims, &Realization::uniform(Dtype::F64));
        let g32 = check_entry(rel, consts, entry, dims, &Realization::uniform(Dtype::F32));
        let gbf = check_entry(rel, consts, entry, dims, &Realization::uniform(Dtype::BF16));
        let g16 = check_entry(rel, consts, entry, dims, &Realization::uniform(Dtype::F16));
        let ge8 = check_entry(rel, consts, entry, dims, &Realization::uniform(Dtype::E8M15));
        report.push_str(&format!("{entry:22} f64 {g64:.1e}  f32 {g32:.1e}  bf16 {gbf:.1e}  f16 {g16:.1e}  e8m15 {ge8:.1e}\n"));
    }
    eprintln!("{report}");
}

/// Every tensor primitive on random operands, in every uniform realization.
#[test]
fn primitives_conform() {
    use presk_core::PrimOp;
    let (prog, core) = prepare("examples/spec/mlp/mlp.psk", &[]);
    let mut interp: Interp<Float> = Interp::new(&core, &prog, 256);
    let ax = |name: Option<&str>, len: usize| presk_interp::value::Axis { name: name.map(String::from), len };
    let real = |axes: Vec<presk_interp::value::Axis>, seed: u64| -> IValue {
        let n: usize = axes.iter().map(|a| a.len).product();
        let mut s = seed;
        let data = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                Float::with_val(256, ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0)
            })
            .collect();
        IValue::Real(presk_interp::Tensor { axes, data })
    };
    let idx = |axes: Vec<presk_interp::value::Axis>, bound: u64, seed: u64| -> IValue {
        let n: usize = axes.iter().map(|a| a.len).product();
        IValue::Idx { bound, t: presk_interp::Tensor { axes, data: (0..n as u64).map(|i| ((i * 7 + seed) % bound) as i64).collect() } }
    };
    let x = real(vec![ax(Some("batch"), 2), ax(Some("model"), 3)], 1);
    let y = real(vec![ax(Some("batch"), 2), ax(Some("model"), 3)], 2);
    let row = real(vec![ax(Some("model"), 3)], 3);
    let scalar = real(vec![], 4);
    let w = real(vec![ax(None, 3), ax(None, 4)], 5);
    let q = real(vec![ax(Some("batch"), 2), ax(Some("heads"), 2), ax(Some("seq"), 3), ax(Some("hd"), 2)], 6);
    let k = real(vec![ax(Some("batch"), 2), ax(Some("heads"), 2), ax(Some("seq"), 3), ax(Some("hd"), 2)], 7);
    let table = real(vec![ax(None, 5), ax(None, 3)], 8);
    let ids = idx(vec![ax(Some("batch"), 2), ax(Some("seq"), 4)], 5, 1);
    let logits = real(vec![ax(Some("batch"), 2), ax(Some("vocab"), 5)], 9);
    let targets = idx(vec![ax(Some("batch"), 2)], 5, 2);
    let ct2 = real(vec![ax(Some("batch"), 2)], 10);
    let ct3 = real(vec![ax(Some("batch"), 2), ax(Some("seq"), 4), ax(None, 3)], 11);
    let sm = real(vec![ax(Some("batch"), 2), ax(Some("seq"), 3), ax(Some("model"), 4)], 12);
    let cases: Vec<(PrimOp, Vec<IValue>)> = vec![
        (PrimOp::Add, vec![x.clone(), y.clone()]),
        (PrimOp::Sub, vec![x.clone(), row.clone()]),
        (PrimOp::Mul, vec![x.clone(), scalar.clone()]),
        (PrimOp::Div, vec![x.clone(), ct2.clone()]),
        (PrimOp::Neg, vec![x.clone()]),
        (PrimOp::Pow(3), vec![x.clone()]),
        (PrimOp::Exp, vec![x.clone()]),
        (PrimOp::Tanh, vec![x.clone()]),
        (PrimOp::Sin, vec![x.clone()]),
        (PrimOp::Cos, vec![x.clone()]),
        (PrimOp::Abs, vec![x.clone()]),
        (PrimOp::Gelu, vec![x.clone()]),
        (PrimOp::GeluDeriv, vec![x.clone()]),
        (PrimOp::Relu, vec![x.clone()]),
        (PrimOp::Heaviside, vec![x.clone()]),
        (PrimOp::Sign, vec![x.clone()]),
        (PrimOp::Sigmoid, vec![x.clone()]),
        (PrimOp::Dot, vec![x.clone(), w.clone()]),
        (PrimOp::DotVjpL, vec![real(vec![ax(Some("batch"), 2), ax(None, 4)], 13), w.clone()]),
        (PrimOp::DotVjpR, vec![x.clone(), real(vec![ax(Some("batch"), 2), ax(None, 4)], 14)]),
        (PrimOp::Ein { operands: vec![vec!["batch".into(), "heads".into(), "seq".into(), "hd".into()], vec!["batch".into(), "heads".into(), "seq2".into(), "hd".into()]], output: vec!["batch".into(), "heads".into(), "seq".into(), "seq2".into()] }, vec![q.clone(), k.clone()]),
        (PrimOp::SumAll, vec![x.clone()]),
        (PrimOp::MeanAll, vec![x.clone()]),
        (PrimOp::Sum { axis: "model".into() }, vec![x.clone()]),
        (PrimOp::Mean { axis: "model".into() }, vec![x.clone()]),
        (PrimOp::MeanVjp { axis: Some("model".into()) }, vec![ct2.clone(), x.clone()]),
        (PrimOp::MeanVjp { axis: None }, vec![scalar.clone(), x.clone()]),
        (PrimOp::Softmax { axis: "model".into() }, vec![x.clone()]),
        (PrimOp::Embed, vec![table.clone(), ids.clone()]),
        (PrimOp::EmbedVjp, vec![table.clone(), ids.clone(), ct3.clone()]),
        (PrimOp::CrossEntropy, vec![logits.clone(), targets.clone()]),
        (PrimOp::CrossEntropyVjp, vec![logits.clone(), targets.clone(), ct2.clone()]),
        (PrimOp::Argmax, vec![logits.clone()]),
        (PrimOp::IndexConst { axis: "seq".into(), index: -1 }, vec![sm.clone()]),
        (PrimOp::ScatterIndex { axis: "seq".into(), index: 1 }, vec![sm.clone(), real(vec![ax(Some("batch"), 2), ax(Some("model"), 4)], 15)]),
        // plan 0.17.0 step 6: max and min (with a broadcast), a slice of a
        // real and of an index tensor, its adjoint, and a concatenation.
        (PrimOp::Max, vec![x.clone(), y.clone()]),
        (PrimOp::Min, vec![x.clone(), row.clone()]),
        (PrimOp::Slice { axis: "seq".into(), lo: presk_types::dim::DimExpr::nat(1), hi: presk_types::dim::DimExpr::nat(3) }, vec![sm.clone()]),
        (PrimOp::Slice { axis: "seq".into(), lo: presk_types::dim::DimExpr::nat(0), hi: presk_types::dim::DimExpr::nat(3) }, vec![ids.clone()]),
        (PrimOp::SliceVjp { axis: "seq".into(), lo: presk_types::dim::DimExpr::nat(1), hi: presk_types::dim::DimExpr::nat(3) }, vec![sm.clone(), real(vec![ax(Some("batch"), 2), ax(Some("seq"), 2), ax(Some("model"), 4)], 16)]),
        (PrimOp::Concat { axis: "seq".into() }, vec![sm.clone(), real(vec![ax(Some("batch"), 2), ax(Some("seq"), 2), ax(Some("model"), 4)], 17)]),
        // plan 0.19.0 step 1 (D222): a window, strided and padded on both
        // sides, one dilated and padded after the axis alone, and the
        // overlap-add, its adjoint.
        (PrimOp::Window(win("seq", "k", 2, 2, 1, (1, 1))), vec![sm.clone()]),
        (PrimOp::Window(win("model", "k", 3, 1, 2, (0, 1))), vec![sm.clone()]),
        (PrimOp::WindowVjp(win("seq", "k", 2, 2, 1, (1, 1))), vec![sm.clone(), real(vec![ax(Some("batch"), 2), ax(Some("seq"), 2), ax(Some("k"), 2), ax(Some("model"), 4)], 18)]),
        (PrimOp::WindowVjp(win("model", "k", 2, 1, 1, (1, 1))), vec![sm.clone(), real(vec![ax(Some("batch"), 2), ax(Some("seq"), 3), ax(Some("model"), 5), ax(Some("k"), 2)], 19)]),
        // plan 0.19.0 step 2 (D223): a max and a min over an axis, plain
        // and over a mask, the indicators of their positions, `repeat`, and
        // a mask's window, `false` in its padding. The mask's rows along
        // `model` each allow a position.
        (PrimOp::MaxAxis { axis: "model".into() }, vec![sm.clone()]),
        (PrimOp::MinAxis { axis: "seq".into() }, vec![sm.clone()]),
        (PrimOp::MaxAxis { axis: "model".into() }, vec![sm.clone(), idx(vec![ax(Some("seq"), 3), ax(Some("model"), 4)], 2, 1)]),
        (PrimOp::MaxIndicator { axis: "seq".into() }, vec![sm.clone()]),
        (PrimOp::MinIndicator { axis: "model".into() }, vec![sm.clone(), idx(vec![ax(Some("seq"), 3), ax(Some("model"), 4)], 2, 1)]),
        (PrimOp::Repeat { axis: "seq".into(), n: 2 }, vec![sm.clone()]),
        (PrimOp::Window(win("seq", "k", 2, 1, 1, (1, 0))), vec![idx(vec![ax(Some("seq"), 3), ax(Some("model"), 4)], 2, 1)]),
        (PrimOp::SplitHeads { h: 2, hd: 2 }, vec![sm.clone()]),
        (PrimOp::MergeHeads { h: 2, hd: 2 }, vec![q.clone()]),
        (PrimOp::SumTo, vec![x.clone(), row.clone()]),
        (PrimOp::BroadcastLike, vec![row.clone(), x.clone()]),
        (PrimOp::SumSquares, vec![x.clone()]),
        (PrimOp::Real, vec![ids.clone()]),
    ];
    for realize in [Realization::uniform(Dtype::F64), Realization::uniform(Dtype::F32), Realization::uniform(Dtype::BF16), Realization::uniform(Dtype::F16), Realization::uniform(Dtype::E8M15)] {
        let (eps, a) = tol(&realize);
        let mut backend = native_backend(&core, &prog, &realize).unwrap();
        for (op, args) in &cases {
            let reference = interp.prim_public(op, args).unwrap_or_else(|e| panic!("{}: {}", op.name(), e.message));
            let rargs: Vec<Value> = args.iter().map(|v| Value::from_interp(v).unwrap().realize(realize.default)).collect();
            let got = backend.prim(op, &rargs, &presk_types::ty::Ty::Nat, &Default::default()).unwrap_or_else(|e| panic!("{} on the kernel backend: {}", op.name(), e.message));
            let mut w = (0.0, String::new());
            worst(&reference, &got, a, &op.name(), &mut w);
            assert!(w.0 <= eps, "{} ({realize:?}): gap {:.3e} > {eps:.3e} at {}", op.name(), w.0, w.1);
        }
    }
}

/// The textual form of the kernels of a small entry.
#[test]
fn kernel_dump_snapshot() {
    let (prog, core) = prepare("examples/tutorial/01_linear.psk", &[]);
    let opts = RunOptions { entry: "Linear{3, 2}.apply".into(), dims: vec![("batch".into(), 4)], seed: 0, bits: 64, digits: 12 };
    let mut backend = native_backend(&core, &prog, &Realization::uniform(Dtype::F32)).unwrap();
    presk_rt::run_with(&mut backend, &core, &prog, &opts, &Realization::uniform(Dtype::F32)).unwrap();
    let text: String = backend.kernels.iter().map(|k| k.to_string()).collect();
    assert!(text.contains("kernel dot"));
}

/// Training natively agrees with the reference: the regression's 200 steps
/// on the interpreter at 256 bits against the native backend in f64 and f32
/// (same seed, hence the same θ₀ and batches).
#[test]
fn native_training_matches_reference() {
    use presk_train::{TrainOptions, prepare_training, train};
    chdir_root();
    let mut sm = SourceMap::new();
    let id = sm.load(Path::new("examples/tests/train/mlp_regression.psk")).unwrap();
    let (program, _) = parse_file(&sm, id);
    let (prog, _) = elab::elaborate(&mut sm, id, program, &Options::default());
    let (typed, _) = check::check(&sm, &prog);
    let (mut core, _) = presk_core::lower(&prog, &typed);
    presk_core::ad::transform(&mut core);
    let fns = prepare_training(&mut core, &prog, &typed).unwrap();
    let opts = TrainOptions { data: None, steps: Some(200), epochs: None, seed: 0, bits: 256, realize: Realization::uniform(Dtype::F64), ckpt: None, checkpoints: false, weights: None, optimizer_state: false };
    let reference = train(&mut presk_rt::InterpBackend::new(&core, &prog, 256), &core, &prog, &typed, &fns, &opts, |_| {}).unwrap();
    for (realize, bound) in [(Realization::uniform(Dtype::F64), 1e-9), (Realization::uniform(Dtype::F32), 1e-3)] {
        let o = TrainOptions { realize: realize.clone(), ..opts.clone() };
        let native = train(&mut native_backend(&core, &prog, &realize).unwrap(), &core, &prog, &typed, &fns, &o, |_| {}).unwrap();
        assert_eq!(native.batches, reference.batches, "same batches from the same seed");
        let (mut w, _) = (0.0f64, ());
        let mut leaves_ref = Vec::new();
        let mut leaves_nat = Vec::new();
        reference.theta.map_leaves(&mut |l| {
            leaves_ref.push(l.clone());
            l.clone()
        });
        native.theta.map_leaves(&mut |l| {
            leaves_nat.push(l.clone());
            l.clone()
        });
        for (r, n) in leaves_ref.iter().zip(&leaves_nat) {
            if let (Value::Real(rt), Value::Real(nt)) = (r, n) {
                for (a, b) in rt.data.to_f64().iter().zip(nt.data.to_f64()) {
                    w = w.max((a - b).abs() / (a.abs() + 1e-12));
                }
            }
        }
        assert!(w < bound, "{realize:?}: relative gap {w:.3e} after 200 steps");
        assert!((native.logs.last().unwrap().loss - reference.logs.last().unwrap().loss).abs() < bound);
        eprintln!("native {realize:?} vs reference after 200 steps: worst relative gap {w:.3e}");
    }
}

/// A training run with states (plan 0.19.0 step 3, D224): `bn_sgd.psk`'s
/// six steps, `batch_norm` over each batch updating its two states, then
/// `sgd.step`, on the kernel interpreter and natively in each uniform type,
/// give the same bits, the parameters, the states and SGD's buffers; and in
/// `f64` the reference's to within 10⁻¹².
#[test]
fn training_with_states_conforms() {
    use presk_train::{TrainOptions, prepare_training, train};
    chdir_root();
    let mut sm = SourceMap::new();
    let id = sm.load(Path::new("examples/tests/train/bn_sgd.psk")).unwrap();
    let (program, _) = parse_file(&sm, id);
    let (prog, _) = elab::elaborate(&mut sm, id, program, &Options::default());
    let (typed, _) = check::check(&sm, &prog);
    let (mut core, diags) = presk_core::lower(&prog, &typed);
    assert!(diags.is_empty(), "{}", render_all(&diags, &sm, false));
    presk_core::ad::transform(&mut core);
    let fns = prepare_training(&mut core, &prog, &typed).unwrap();
    assert_eq!(fns.writes.iter().map(|w| w.dotted()).collect::<Vec<_>>(), ["bn.mean", "bn.var"]);
    let opts = TrainOptions { data: None, steps: Some(6), epochs: None, seed: 0, bits: 256, realize: Realization::uniform(Dtype::F64), ckpt: None, checkpoints: false, weights: None, optimizer_state: false };
    let reference = train(&mut presk_rt::InterpBackend::new(&core, &prog, 256), &core, &prog, &typed, &fns, &opts, |_| {}).unwrap();
    let leaves = |v: &Value| {
        let mut out = Vec::new();
        v.clone().map_leaves(&mut |l| {
            if let Value::Real(t) = l {
                out.push(t.data.to_f64().to_vec());
            }
            l.clone()
        });
        out
    };
    for d in [Dtype::F64, Dtype::F32, Dtype::BF16, Dtype::F16, Dtype::E8M15] {
        let realize = Realization::uniform(d);
        let o = TrainOptions { realize: realize.clone(), ..opts.clone() };
        let kernel = train(&mut presk_kernel::KernelBackend::new(&core, &prog, &realize), &core, &prog, &typed, &fns, &o, |_| {}).unwrap();
        let native = train(&mut native_backend(&core, &prog, &realize).unwrap(), &core, &prog, &typed, &fns, &o, |_| {}).unwrap();
        let bits = |v: &Value| leaves(v).into_iter().flatten().map(f64::to_bits).collect::<Vec<_>>();
        assert_eq!(bits(&kernel.theta), bits(&native.theta), "{d:?}: θ after 6 steps, states included");
        assert_eq!(bits(&kernel.state), bits(&native.state), "{d:?}: SGD's buffers after 6 steps");
        assert_ne!(leaves(&kernel.theta)[5], leaves(&reference.theta0)[5], "{d:?}: the running mean moved");
        if d == Dtype::F64 {
            for (r, n) in leaves(&reference.theta).iter().zip(leaves(&native.theta)) {
                for (a, b) in r.iter().zip(&n) {
                    assert!((a - b).abs() <= 1e-12 * (1.0 + a.abs()), "f64 against the reference: {a} vs {b}");
                }
            }
        }
    }
}

/// Splitting a kernel's outermost axis across threads (0.4.0 step 5) changes
/// nothing but the time: each output element is computed by the same inner
/// loops in the same order, so one worker and twelve must agree bit for bit.
#[test]
fn threads_do_not_change_a_single_bit() {
    let (prog, core) = prepare("examples/corpus/nlp/05_gpt.psk", &[("V", 92), ("D", 64), ("H", 2), ("L", 2)]);
    for realize in [Realization::uniform(Dtype::F64), Realization::uniform(Dtype::F32)] {
        // Batch 1 is the regime where the outermost loop has one iteration
        // and the default splits nothing; a split at a depth still can.
        for batch in [4u64, 1] {
            let opts = presk_interp::RunOptions { entry: "GPT.apply".into(), dims: vec![("B".into(), batch), ("T".into(), 24)], seed: 0, bits: 64, digits: 12 };
            let (func, dims, inputs) = presk_interp::run::prepare_run(&core, &prog, &opts).unwrap();
            let args: Vec<Value> = inputs.iter().map(|(_, v)| Value::from_interp(v).unwrap()).collect();
            // `split`: the backend's default split for every nest, applied where
            // the nest's loop at that depth is parallel (0.7.0 step 3).
            let run = |threads: usize, split: Option<Split>| -> (Vec<f64>, usize) {
                let mut b = presk_cranelift::native_backend_with_threads(&core, &prog, &realize, threads).unwrap();
                b.default_layout.split = split;
                let p = presk_rt::Backend::prepare(&mut b, func, &dims, &realize).unwrap();
                let out = presk_rt::Backend::call(&mut b, &p, args.clone()).unwrap();
                let Value::Real(t) = out else { panic!("the model returns logits") };
                let at = b.kernels.iter().filter(|k| matches!(k.threads, presk_kernel::Threads::At { .. })).count();
                (t.data.to_f64(), at)
            };
            let (one, _) = run(1, None);
            assert!(one.len() > 200, "a real tensor, not a scalar: {} elements", one.len());
            let mut cases: Vec<(usize, Option<Split>)> = [2, 5, 12].iter().map(|t| (*t, None)).collect();
            for depth in 0..=2 {
                for workers in [2, 5, 12] {
                    cases.push((12, Some(Split::At { depth, workers })));
                }
            }
            for (threads, split) in cases {
                let (many, at) = run(threads, split);
                if let Some(Split::At { depth, .. }) = split {
                    assert!(at > 0 || (batch == 1 && depth == 0), "{realize:?}, batch {batch}: no kernel split at depth {depth}");
                }
                assert_eq!(one.len(), many.len());
                for (i, (a, b)) in one.iter().zip(&many).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{realize:?}, batch {batch}, {threads} threads, split {split:?}, element {i}: {a} against {b}");
                }
            }
        }
    }
}

/// The blocked contraction (0.4.0 step 6) holds a tile of the result in
/// registers across the whole sum. Each accumulator still adds `k` in
/// increasing order, so the result is bit-identical to the form used when the
/// width is not a multiple of the tile — which is what this compares.
#[test]
fn the_blocked_contraction_is_exact() {
    chdir_root();
    for realize in [Realization::uniform(Dtype::F64), Realization::uniform(Dtype::F32)] {
        // 16 is a multiple of the tile and 12 is not, so the two widths take
        // the two paths; the shared prefix of the results must agree exactly.
        let wide = gemm_row(16, &realize);
        let narrow = gemm_row(12, &realize);
        assert_eq!(wide.len(), 16);
        assert_eq!(narrow.len(), 12);
        for (i, (a, b)) in wide.iter().zip(&narrow).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{} column {i}: blocked {a} against row-wise {b}", realize.label());
        }
    }
}

/// One row of `a · b` where `b` has `n` columns, `a` and the shared part of
/// `b` being the same values whatever `n`.
fn gemm_row(n: usize, realize: &Realization) -> Vec<f64> {
    use presk_rt::{Axis, Buf, Tensor};
    let k = 37;
    let a: Vec<f64> = (0..k).map(|i| ((i * 7 + 1) as f64).sin()).collect();
    let b: Vec<f64> = (0..k).flat_map(|i| (0..n).map(move |j| ((i * 31 + j * 3) as f64).cos())).collect();
    let (prog, core) = prepare("examples/tests/data/gemm_exact.psk", &[("K", k as u64), ("N", n as u64)]);
    let f = core.find("gemm").unwrap();
    let dims: presk_interp::eval::Dims = core.func(f).dims.iter().map(|d| (*d, 1)).collect();
    let mut back = presk_cranelift::native_backend(&core, &prog, realize).unwrap();
    let mk = |axes: Vec<Axis>, data: Vec<f64>| Value::Real(Tensor { axes, data: Buf::of(realize.default, &data) });
    let args = vec![
        mk(vec![Axis { name: Some("row".into()), len: 1 }, Axis { name: None, len: k }], a),
        mk(vec![Axis { name: None, len: k }, Axis { name: None, len: n }], b),
    ];
    let p = presk_rt::Backend::prepare(&mut back, f, &dims, realize).unwrap();
    let out = presk_rt::Backend::call(&mut back, &p, args).unwrap();
    let Value::Real(t) = out else { panic!("a real tensor") };
    t.data.to_f64()
}


/// Statement H on the *compiled* path: the emitted vector kernel is
/// bit-identical to the emitted scalar one. Step 1 checked this on the
/// interpreter; a backend that got it wrong would be a silent wrong answer,
/// which is the failure mode this whole design exists to prevent.
#[test]
fn the_emitted_vector_kernel_is_bit_identical() {
    chdir_root();
    type Case = (&'static str, &'static [(&'static str, u64)], &'static str, &'static [(&'static str, u64)]);
    let cases: &[Case] = &[
        ("examples/spec/mlp/mlp.psk", &[], "mse", &[("D", 32), ("B", 4)]),
        ("examples/spec/mlp/mlp.psk", &[], "mse_grad", &[("D", 32), ("B", 4)]),
        ("examples/spec/minigpt/minigpt.psk", &[("V", 64), ("D", 64), ("H", 2), ("L", 2)], "MiniGPT.apply", &[("B", 2), ("T", 8)]),
    ];
    for (rel, consts, entry, dims) in cases {
        for (d, lanes) in [(Dtype::F64, 2usize), (Dtype::F32, 4)] {
            let r = Realization::uniform(d);
            let (prog, core) = prepare(rel, consts);
            let opts = RunOptions { entry: (*entry).into(), dims: dims.iter().map(|(n, v)| (n.to_string(), *v)).collect(), seed: 0, bits: 256, digits: 17 };
            let (func, fdims, inputs) = presk_interp::run::prepare_run(&core, &prog, &opts).unwrap();
            let args: Vec<Value> = inputs.iter().map(|(_, v)| Value::from_interp(v).unwrap().realize(d)).collect();
            let run = |n: usize| -> Vec<u64> {
                let mut b = presk_cranelift::native_backend(&core, &prog, &r).unwrap();
                b.set_default_lanes(n);
                let p = presk_rt::Backend::prepare(&mut b, func, &fdims, &r).unwrap();
                let out = presk_rt::Backend::call(&mut b, &p, args.clone()).unwrap();
                leaf_bits(&out)
            };
            assert_eq!(run(1), run(lanes), "{rel} {entry} ({d}, {lanes} lanes): the emitted vector kernel must be bit-identical");
        }
    }
}

/// A closure applied inside a differentiated function, natively (0.10.0 step
/// 3, defect 3a of the reference's chapter 5; `presk-interp`'s
/// `ad_through_applied_closures_matches_finite_differences` checks the
/// reference): each gradient of `examples/tests/data/closure_grad.psk` in `f64`
/// agrees with central finite differences of its primal, both run
/// natively, h = 2^-12, to 2^-30 relative.
#[test]
fn applied_closures_differentiate_natively() {
    let rel = "examples/tests/data/closure_grad.psk";
    let (prog, core) = prepare(rel, &[]);
    let realize = Realization::uniform(Dtype::F64);
    let mut backend = native_backend(&core, &prog, &realize).unwrap();
    let h = 2f64.powi(-12);
    for (entry, primal) in [("d_two", "two"), ("d_one", "one"), ("d_captured", "captured")] {
        let opts = RunOptions { entry: entry.into(), dims: vec![], seed: 0, bits: 256, digits: 17 };
        let out = presk_rt::run_with(&mut backend, &core, &prog, &opts, &realize).unwrap_or_else(|e| panic!("{entry}: {}", e.message));
        let (Value::Real(g), Value::Real(x)) = (Value::from_interp(&out.result).unwrap(), Value::from_interp(&out.inputs[0].1).unwrap()) else { panic!("{entry}: tensors") };
        let (g, x0) = (g.data.to_f64(), x.data.to_f64());
        let y = Value::from_interp(&out.inputs[1].1).unwrap();
        let p = backend.prepare(core.find(primal).unwrap(), &Default::default(), &realize).unwrap();
        for i in 0..x0.len() {
            let mut at = |d: f64| {
                let mut xs = x0.clone();
                xs[i] += d;
                let arg = Value::Real(presk_rt::Tensor { axes: x.axes.clone(), data: presk_rt::Buf::F64(xs.into()) });
                let Value::Real(t) = backend.call(&p, vec![arg, y.clone()]).unwrap() else { panic!("{primal}: a scalar") };
                t.data.to_f64()[0]
            };
            let fd = (at(h) - at(-h)) / (2.0 * h);
            assert!((fd - g[i]).abs() <= 2f64.powi(-30) * g[i].abs().max(1.0), "{entry}[{i}]: native ad = {}, fd = {fd}", g[i]);
        }
    }
}

/// The gradient of a stacked module that drops, training on, natively (0.10.0
/// step 4, defect 3f of the reference's chapter 5; `presk-interp`'s
/// `ad_through_stacked_dropout_matches_finite_differences` checks the
/// reference): `examples/tests/data/stack_dropout_grad.psk`'s gradient in `f64`
/// agrees with central finite differences of its loss, both run natively
/// with the same key, h = 2^-20, to 2^-24 relative. The kernel host kept the
/// first key of the stacked accumulators for every layer, as the
/// interpreter did: 77 % off at layer 1.
#[test]
fn stacked_dropout_differentiates_natively() {
    let rel = "examples/tests/data/stack_dropout_grad.psk";
    let (prog, core) = prepare(rel, &[]);
    let realize = Realization::uniform(Dtype::F64);
    let mut backend = native_backend(&core, &prog, &realize).unwrap();
    backend.set_training(true);
    let opts = RunOptions { entry: "loss_grad".into(), dims: vec![("B".into(), 8)], seed: 0, bits: 256, digits: 17 };
    let out = presk_rt::run_with(&mut backend, &core, &prog, &opts, &realize).unwrap_or_else(|e| panic!("loss_grad: {}", e.message));
    let args: Vec<Value> = out.inputs.iter().map(|(_, v)| Value::from_interp(v).unwrap().realize(Dtype::F64)).collect();
    let grad = Value::from_interp(&out.result).unwrap();
    let Some(Value::Real(g)) = grad.field("blocks").and_then(|b| b.field("γ")) else { panic!("the gradient of blocks.γ") };
    let Some(Value::Real(t)) = args[0].field("blocks").and_then(|b| b.field("γ")) else { panic!("blocks.γ") };
    let (g, t0) = (g.data.to_f64(), t.data.to_f64());
    let lopts = RunOptions { entry: "loss".into(), dims: vec![("B".into(), 8)], seed: 0, bits: 256, digits: 17 };
    let (lf, dims, _) = presk_interp::run::prepare_run(&core, &prog, &lopts).unwrap();
    let p = backend.prepare(lf, &dims, &realize).unwrap();
    let h = 2f64.powi(-20);
    let mut at = |i: usize, d: f64| {
        let mut xs = t0.clone();
        xs[i] += d;
        let gamma = Value::Real(presk_rt::Tensor { axes: t.axes.clone(), data: presk_rt::Buf::F64(xs.into()) });
        let theta = Value::Record(vec![("blocks".into(), Value::Record(vec![("γ".into(), gamma)]))]);
        let Value::Real(l) = backend.call(&p, vec![theta, args[1].clone(), args[2].clone()]).unwrap() else { panic!("loss: a scalar") };
        l.data.to_f64()[0]
    };
    assert_eq!(g.len(), 3 * 4, "every element of the three layers");
    for i in 0..g.len() {
        let fd = (at(i, h) - at(i, -h)) / (2.0 * h);
        assert!((fd - g[i]).abs() <= 2f64.powi(-24) * g[i].abs().max(1.0), "γ[{i}]: native ad = {}, fd = {fd}", g[i]);
    }
}

fn leaf_bits(v: &Value) -> Vec<u64> {
    match v {
        Value::Real(t) => t.data.to_f64().into_iter().map(|x| x.to_bits()).collect(),
        Value::Tuple(xs) => xs.iter().flat_map(leaf_bits).collect(),
        Value::Record(xs) => xs.iter().flat_map(|(_, x)| leaf_bits(x)).collect(),
        _ => vec![],
    }
}

/// Integer weights (0.6.0 steps 5b and 5c, D44). A kernel handed `int8` or
/// `int4` weights loads them as `f32(q)·s`, which is exactly the value the
/// reference path of step 5a substituted for them — so running on the integers must be
/// **bit-identical** to running on their dequantised `f32` values, on both
/// executors, scalar and in lanes, in `f32` and in `f64`. The integers are
/// storage; nothing about the arithmetic may change. Each case gives the axis
/// the matrices are quantised over, and where the kernels' views have the
/// scales constant: `(over, span)`.
#[test]
fn integer_weights_load_as_their_values() {
    chdir_root();
    type Case = (&'static str, &'static [(&'static str, u64)], &'static str, &'static [(&'static str, u64)], i64, (usize, usize));
    let cases: &[Case] = &[
        ("examples/spec/minigpt/minigpt.psk", &[("V", 64), ("D", 64), ("H", 2), ("L", 2)], "MiniGPT.apply", &[("B", 2), ("T", 8)], -2, (0, 1)),
        // Odd widths: an `int4` row of 13 starts every other row mid-byte.
        ("examples/tests/quant/odd.psk", &[], "L.apply", &[("B", 3)], -2, (0, 1)),
        // A matrix read through `split` of the axis its scales are constant
        // along, and of the other one (D104, plan 0.10.1 step 6): the
        // native backend read past the scales.
        ("examples/tests/quant/split.psk", &[], "M.apply", &[("B", 3)], -2, (0, 2)),
        ("examples/tests/quant/split.psk", &[], "M.apply", &[("B", 3)], -1, (2, 1)),
    ];
    for (rel, consts, entry, dims, axis, over) in cases {
        integer_weights_case(rel, consts, entry, dims, *axis, *over);
    }
}

fn integer_weights_case(rel: &str, consts: &[(&str, u64)], entry: &str, dims: &[(&str, u64)], axis: i64, (over, span): (usize, usize)) {
    use presk_rt::quant::{dequantize_params, param_paths, quantize_params, quantized_leaves};
    use presk_rt::{AxisRef, Quant, QuantScheme};
    let (prog, core) = prepare(rel, consts);
    let opts = RunOptions { entry: entry.into(), dims: dims.iter().map(|(n, v)| (n.to_string(), *v)).collect(), seed: 0, bits: 256, digits: 17 };
    let (func, fdims, inputs) = presk_interp::run::prepare_run(&core, &prog, &opts).unwrap();
    let args: Vec<Value> = inputs.iter().map(|(_, v)| Value::from_interp(v).unwrap().realize(Dtype::F64)).collect();
    for (bits, scheme) in [(8u8, QuantScheme::Absmax), (8, QuantScheme::Pow2), (4, QuantScheme::Absmax), (4, QuantScheme::Pow2)] {
        // Every matrix, stacked ones included, over the case's axis.
        let mut r = Realization::uniform(Dtype::F32);
        for p in param_paths(&args[0]) {
            if p == "w" || p.ends_with(".w") {
                r.quant.insert(p, Quant { bits, over: AxisRef::Pos(axis), scheme });
            }
        }
        assert!(!r.quant.is_empty(), "{:?}", r.quant.keys());
        let qs = quantize_params(&args[0], &r.quant).unwrap();
        for d in [Dtype::F32, Dtype::F64] {
            let r = Realization { default: d, ..r.clone() };
            let with = |theta: Value| -> Vec<Value> {
                let mut a: Vec<Value> = args.iter().map(|v| v.realize(d)).collect();
                a[0] = theta;
                a
            };
            let ints = with(quantized_leaves(&args[0].realize(d), &qs));
            let floats = with(dequantize_params(&args[0].realize(d), &qs));
            let reference = |n: usize| {
                let mut b = presk_cranelift::native_backend(&core, &prog, &Realization::uniform(d)).unwrap();
                b.set_default_lanes(n);
                let p = presk_rt::Backend::prepare(&mut b, func, &fdims, &Realization::uniform(d)).unwrap();
                leaf_bits(&presk_rt::Backend::call(&mut b, &p, floats.clone()).unwrap())
            };
            let expected = reference(1);
            assert_eq!(expected, reference(d.natural_lanes()), "{d}: the float path itself is lane-exact");
            for n in [1, d.natural_lanes()] {
                let mut b = presk_cranelift::native_backend(&core, &prog, &r).unwrap();
                b.set_default_lanes(n);
                let p = presk_rt::Backend::prepare(&mut b, func, &fdims, &r).unwrap();
                let got = leaf_bits(&presk_rt::Backend::call(&mut b, &p, ints.clone()).unwrap());
                assert!(b.kernels.iter().any(|k| k.inputs.iter().any(|s| s.kind == presk_kernel::ir::BufKind::Quant { bits, over, span })), "{rel} int{bits}: no kernel loaded integers");
                assert_eq!(got, expected, "int{bits} {scheme:?} {d}, {n} lane(s): native on integers against native on f32(q·s)");
            }
            let mut b = presk_kernel::KernelBackend::new(&core, &prog, &r);
            let p = presk_rt::Backend::prepare(&mut b, func, &fdims, &r).unwrap();
            assert_eq!(leaf_bits(&presk_rt::Backend::call(&mut b, &p, ints.clone()).unwrap()), expected, "int{bits} {scheme:?} {d}: the kernel interpreter on integers");
        }
    }
}

/// `presk bench --host-profile` (plan 0.10.0 step 5) only reads the clock: a
/// call with the host's timers gives the bits a call without them gives, on
/// both executors and with launches divided among threads, for a forward
/// pass, a gradient and an optimizer's step over a tree; and the profile
/// accounts for the call: every launch counted, the phases within the call's
/// time.
#[test]
fn the_host_profile_reads_only_the_clock() {
    use presk_kernel::profile::{HostProfile, Phase, same_bits};
    let minigpt: &[(&str, u64)] = &[("V", 64), ("D", 16), ("H", 2), ("L", 2)];
    type Case = (&'static str, &'static [(&'static str, u64)], &'static str);
    let cases: &[Case] = &[
        ("examples/corpus/nlp/05_gpt.psk", &[("V", 92), ("D", 16), ("H", 2), ("L", 2)], "GPT.apply"),
        ("examples/tests/plan/minigpt_grad.psk", minigpt, "loss_grad"),
        ("examples/spec/minigpt/train_minigpt.psk", minigpt, "adamw.step"),
    ];
    let realize = Realization::uniform(Dtype::F32);
    for (rel, consts, entry) in cases {
        let (prog, core) = prepare(rel, consts);
        let opts = presk_interp::RunOptions { entry: entry.to_string(), dims: vec![("B".into(), 2), ("T".into(), 8)], seed: 0, bits: 64, digits: 12 };
        let (func, dims, inputs) = presk_interp::run::prepare_run(&core, &prog, &opts).unwrap();
        let args: Vec<Value> = inputs.iter().map(|(_, v)| Value::from_interp(v).unwrap().realize(Dtype::F32)).collect();
        for native in [true, false] {
            let mut b = if native {
                let mut b = presk_cranelift::native_backend_with_threads(&core, &prog, &realize, 4).unwrap();
                // Every nest whose outer loop is parallel divided among two.
                b.default_layout.split = Some(Split::At { depth: 0, workers: 2 });
                b
            } else {
                presk_kernel::KernelBackend::new(&core, &prog, &realize)
            };
            let p = b.prepare(func, &dims, &realize).unwrap();
            let without = b.call(&p, args.clone()).unwrap();
            let profile = HostProfile::shared();
            b.set_host_profile(Some(profile.clone()));
            let before = b.launches;
            let t0 = std::time::Instant::now();
            let with = b.call(&p, args.clone()).unwrap();
            let elapsed = t0.elapsed().as_secs_f64();
            let launched = b.launches - before;
            b.set_host_profile(None);
            let what = format!("{rel} {entry} on the {} executor", if native { "native" } else { "kernel" });
            assert!(same_bits(&without, &with), "{what}: a call with the timers gives other bits");
            assert!(same_bits(&b.call(&p, args.clone()).unwrap(), &with), "{what}: a call after the profile gives other bits");
            let prof = profile.borrow();
            assert_eq!(prof.launches, launched, "{what}: every launch timed");
            assert!(prof.launches > 0 && prof.seconds(Phase::Kernel) > 0.0, "{what}: no kernel timed");
            assert!(prof.total() <= elapsed, "{what}: the phases take {} s of a {elapsed} s call", prof.total());
            assert_eq!(prof.seconds(Phase::Lower), 0.0, "{what}: the second call compiled");
            if native {
                assert!(prof.divided > 0 && prof.threads >= 2 * prof.divided, "{what}: no launch divided ({} of {})", prof.divided, prof.launches);
            } else {
                assert_eq!((prof.divided, prof.seconds(Phase::Threads)), (0, 0.0), "{what}: the kernel interpreter runs every kernel on one thread");
            }
        }
    }
}

/// A training dropout mask drawn in pieces on the workers (plan 0.10.0 step
/// 6, D96) is the mask one stream drawn in order gives, bit for bit, in the
/// three types, at lengths that divide unevenly among the pieces; outside
/// training it is ones.
#[test]
fn a_dropout_mask_drawn_apart_is_drawn_in_order() {
    use presk_core::PrimOp;
    use presk_interp::key::{Key, uniform01};
    use presk_rt::{Axis, Buf, Tensor};
    let (prog, core) = prepare("examples/spec/mlp/mlp.psk", &[]);
    for dtype in [Dtype::F64, Dtype::F32, Dtype::BF16] {
        let r = Realization::uniform(dtype);
        for (n, rate, seed) in [(10usize, 0.5, 1u64), ((1 << 17) + 3, 0.2, 7), (10 * (1 << 16) + 11, 0.1, 42), ((1 << 20) - 1, 0.25, 0xdead)] {
            let key = Key::from_seed(seed);
            // One stream in order, as the host drew it before step 6.
            let mut rng = key.rng();
            let want = Buf::of(dtype, &(0..n).map(|_| if uniform01(&mut rng) < 1.0 - rate { 1.0 / (1.0 - rate) } else { 0.0 }).collect::<Vec<_>>());
            let x = Value::Real(Tensor { axes: vec![Axis { name: None, len: n }], data: Buf::zeros(dtype, n) });
            let args = [Value::F64(rate), Value::Key(key.clone()), x.clone()];
            for threads in [1, 3, 10] {
                let mut b = presk_cranelift::native_backend_with_threads(&core, &prog, &r, threads).unwrap();
                b.set_training(true);
                let Value::Real(got) = b.prim(&PrimOp::DropoutMask, &args, &presk_types::ty::Ty::F64, &Default::default()).unwrap() else { panic!("a mask") };
                assert!(got.data == want && got.data.dtype() == want.dtype(), "{dtype} n = {n} on {threads} threads");
                b.set_training(false);
                let Value::Real(ones) = b.prim(&PrimOp::DropoutMask, &args, &presk_types::ty::Ty::F64, &Default::default()).unwrap() else { panic!("a mask") };
                assert!(ones.data == Buf::of(dtype, &vec![1.0; n]), "{dtype} n = {n}: ones outside training");
            }
        }
    }
}

/// A window of numbers (D222): `axis`, the new axis `off` of `k`, the
/// stride, the dilation and the padding.
fn win(axis: &str, off: &str, k: u64, stride: u64, dilation: u64, pad: (u64, u64)) -> presk_core::ir::Window {
    use presk_types::dim::DimExpr;
    presk_core::ir::Window { axis: axis.into(), off: off.into(), k: DimExpr::nat(k), stride, dilation, pad: (DimExpr::nat(pad.0), DimExpr::nat(pad.1)) }
}
