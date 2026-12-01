//! `presk train`: the loop of a `training run` over a [`Backend`] (plan 0.2.0
//! step 5, rewritten over the runtime seam in 0.3.0 step 1).
//!
//! ```text
//! θ₀ = M.init(key(seed))        s₀ = adamw.init(θ₀)        t = 0
//! for epoch in 1..=epochs:
//!   for batch in pipeline(epoch):
//!     t += 1
//!     ℓ = objective(θ, batch);   g = objective.vjp(θ, batch, 1).θ
//!     (θ, s) = adamw.step(θ, s, g, t, total)
//!     log; checkpoint every N steps
//! write ckpt/final.psk.d
//! ```
//!
//! Everything with a semantics is PSK-Core (the objective, its `vjp`, the
//! optimizer) or the documented data pipeline; this crate only sequences them
//! through the backend and converts between `.psk.d` samples and runtime
//! values. With the interpreter behind the seam, exact values pass through
//! untouched and the loop reproduces the reference digit for digit.

use std::collections::BTreeMap;
use std::path::PathBuf;

use presk_core::{FuncId, Program};
use presk_data::{Layout, Leaf, Pipeline, Reader};
use presk_interp::eval::Dims;
use presk_interp::key::Key;
pub use presk_rt::{Backend, Buf, Realization, Tensor, Value, load_params, params_from_data, params_to_data, save_params};
use presk_rt::{Axis, Plan, Prepared, RtError};
use presk_syntax::Span;
use presk_types::check::TypedProgram;
use presk_types::check::training::TrainingRun;
use presk_types::elab::ElabProgram;
use presk_types::ty::{ModRef, Ty};

pub mod step;

#[derive(Clone, Debug)]
pub struct TrainOptions {
    /// Overrides the run's `data` path.
    pub data: Option<PathBuf>,
    /// Stop after this many steps (the schedule's horizon becomes this too).
    pub steps: Option<u64>,
    /// Overrides the run's `epochs`.
    pub epochs: Option<u64>,
    pub seed: u64,
    pub bits: u32,
    /// The machine type of a native backend (ignored by the interpreter).
    pub realize: Realization,
    /// Overrides the run's checkpoint directory.
    pub ckpt: Option<PathBuf>,
    /// Write checkpoints and `final.psk.d` at all (the conformance replay does not).
    pub checkpoints: bool,
    /// Start from these weights instead of the initializer's (plan 0.19.0
    /// step 3, D224): a checkpoint of the model's tree, states included.
    pub weights: Option<PathBuf>,
    /// Write the optimizer's state beside `final.psk.d`
    /// ([`save_optimizer_state`]).
    pub optimizer_state: bool,
}

#[derive(Clone, Debug)]
pub struct StepLog {
    pub step: u64,
    pub epoch: u64,
    pub loss: f64,
    pub lr: f64,
    pub grad_norm: f64,
    /// Wall time of the step in milliseconds: the objective, its gradient,
    /// the learning rate and the update; not the batch's assembly.
    pub ms: f64,
}

/// The median step time, the first step excluded (it pays the native
/// backend's compilation); `None` under two steps.
pub fn median_step_ms(logs: &[StepLog]) -> Option<f64> {
    let mut v: Vec<f64> = logs.iter().skip(1).map(|l| l.ms).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    Some(if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) })
}

#[derive(Debug)]
pub struct TrainOutput {
    pub model: String,
    pub logs: Vec<StepLog>,
    /// The initial parameters (from the initializer and `--seed`).
    pub theta0: Value,
    /// The sample indices of every batch, in step order (what the K-step
    /// conformance test replays).
    pub batches: Vec<Vec<usize>>,
    pub theta: Value,
    /// `ckpt/final.psk.d` when a checkpoint directory was known.
    pub final_path: Option<PathBuf>,
    pub checkpoints: Vec<PathBuf>,
    pub total: u64,
    /// The optimizer's state after the last step.
    pub state: Value,
}

#[derive(Clone, Debug)]
pub struct TrainError {
    pub code: &'static str,
    pub message: String,
    pub span: Option<Span>,
}

pub type Result<T> = std::result::Result<T, TrainError>;

fn err<T>(code: &'static str, message: impl Into<String>) -> Result<T> {
    Err(TrainError { code, message: message.into(), span: None })
}

impl From<RtError> for TrainError {
    fn from(e: RtError) -> Self {
        TrainError { code: e.code, message: e.message, span: e.span }
    }
}

impl From<presk_data::DataError> for TrainError {
    fn from(e: presk_data::DataError) -> Self {
        TrainError { code: e.code, message: e.message, span: None }
    }
}

/// The Core functions a training run needs, resolved from the typed program.
/// `prepare_training` generates the objective's `vjp` and `value_vjp` into
/// `core`; a backend is then built over the final program.
#[derive(Clone, Debug)]
pub struct TrainingFns {
    pub model: String,
    /// The objective takes a per-step key between `θ` and the batch.
    pub key: bool,
    pub objective: FuncId,
    pub vjp: FuncId,
    /// `objective.value_vjp`: the objective's value, then the `vjp`'s
    /// cotangents, from one forward pass (0.10.0 step 3). The training loop
    /// calls it once a step, where it called the objective, for the loss it
    /// logs, and then the `vjp`.
    pub value_vjp: FuncId,
    /// The objective's `let`s that `value_vjp` computes again for its value,
    /// and their copies there ([`presk_core::ad::ValueVjp::again`]).
    pub again: Vec<(presk_core::VarId, presk_core::VarId)>,
    pub init: FuncId,
    pub opt_init: FuncId,
    pub opt_step: FuncId,
    pub opt_lr: FuncId,
    /// The states the objective writes (plan 0.19.0 step 3, D224), leaves
    /// of `θ`: its value is then `(loss, (w₁, …, wₖ))`, and the loop puts
    /// each `wᵢ` in `θ` after the optimizer's step.
    pub writes: Vec<presk_core::ir::StateLeaf>,
}

pub fn prepare_training(core: &mut Program, elab: &ElabProgram, typed: &TypedProgram) -> Result<TrainingFns> {
    prepare_training_as(core, elab, typed, presk_core::ad::Options::default())
}

/// [`prepare_training`] under a policy for the forward pass's values
/// (`presk train --remat`): stored, the objective's `.vjp` and `.value_vjp`
/// are its `.bwd` after its `.fwd`, one forward pass a step; and keeping
/// the fusion groups or not, as the realizations the step runs under need
/// (`presk_core::ad::Options::groups`, 0.10.0 step 4b).
pub fn prepare_training_as(core: &mut Program, elab: &ElabProgram, typed: &TypedProgram, opts: impl Into<presk_core::ad::Options>) -> Result<TrainingFns> {
    let Some(run) = typed.training.first() else {
        return err("E7001", "no `training run` in this file");
    };
    let ModRef::Inst { def, .. } = &run.model else {
        return err("E7001", "the model of a training run must be a plain module");
    };
    let model = elab.module(*def).name.clone();
    // By origin, not by name: an imported file may define a function of the same name.
    let objective = core
        .funcs
        .iter()
        .position(|f| matches!(f.origin, presk_core::ir::Origin::Source(id) if id == run.objective))
        .map(|i| FuncId(i as u32))
        .ok_or_else(|| TrainError { code: "E7001", message: "objective not lowered".into(), span: None })?;
    let presk_core::ad::ValueVjp { vjp, value_vjp, again, diags } = presk_core::ad::value_vjp_function_as(core, objective, opts);
    if let Some(d) = diags.iter().find(|d| d.is_error()) {
        return Err(TrainError { code: "E6001", message: format!("cannot differentiate the objective: {}", d.message), span: d.primary_span() });
    }
    presk_core::verify(core).map_err(|e| TrainError { code: "E7001", message: format!("internal error after differentiation: {}", e.join("; ")), span: None })?;
    let init = core.find(&format!("{model}.init")).ok_or_else(|| TrainError { code: "E7001", message: "no initializer".into(), span: None })?;
    let opt = &run.optimizer;
    let (Some(opt_init), Some(opt_step), Some(opt_lr)) = (core.find(&format!("{opt}.init")), core.find(&format!("{opt}.step")), core.find(&format!("{opt}.lr"))) else {
        return err("E7001", format!("optimizer `{opt}` has no lowered functions (the optimizers are `adamw` and `sgd`)"));
    };
    let writes = core.writes.get(&core.func(objective).name).cloned().unwrap_or_default();
    if let Some(w) = writes.iter().find(|w| w.param != 0) {
        return err("E7001", format!("the objective updates the state `{}` of its parameter {}, which is not the model's tree", w.dotted(), w.param + 1));
    }
    Ok(TrainingFns {
        key: matches!(core.func(objective).params.get(1).map(|p| &p.ty), Some(Ty::Key)), model, objective, vjp, value_vjp, again, init, opt_init, opt_step, opt_lr, writes })
}

/// The plan the training loop runs under, from the one given for the
/// program (0.10.0 step 3). The loop calls the objective's `.value_vjp`
/// where it called the objective and its `.vjp`: what the plan states of
/// the `.vjp`'s sites (its types, its layouts) it states of the
/// `.value_vjp`'s, whose bindings share the `.vjp`'s numbers up to the end
/// of the reverse sweep; and what it states of the objective's sites, of the
/// copies `.value_vjp` computes its value with. A realization solved over a
/// step (`presk solve --step`, which measures the `.vjp`) and a plan made for
/// the gradient (`presk plan --entry loss_grad` on a program whose functions
/// are named as `presk train` names them) then give the loop the types and
/// layouts they gave before, and the loss it logs is the objective's.
pub fn plan_for_loop(plan: &Plan, core: &Program, fns: &TrainingFns) -> Plan {
    let mut p = plan.clone();
    let (obj, vjp, vv) = (&core.func(fns.objective).name, &core.func(fns.vjp).name, &core.func(fns.value_vjp).name);
    let given = &plan.realization;
    if let Some(d) = given.functions.get(vjp) {
        p.realization.functions.entry(vv.clone()).or_insert(*d);
    }
    let of_vjp = |k: &String| k.strip_prefix(vjp.as_str()).filter(|r| r.starts_with('/')).map(|r| format!("{vv}{r}"));
    for (k, d) in &given.storage {
        if let Some(site) = of_vjp(k) {
            p.realization.storage.entry(site).or_insert(*d);
        }
    }
    // The formats a site computes in, as its accumulation type always was
    // (plan 0.18.0 step 3).
    for (from, to) in [(&given.arith, &mut p.realization.arith), (&given.product, &mut p.realization.product), (&given.accum, &mut p.realization.accum)] {
        for (k, f) in from {
            if let Some(site) = of_vjp(k) {
                to.entry(site).or_insert(*f);
            }
        }
    }
    // A value stored in an affine format (step 4).
    for (k, sc) in &given.scaled {
        if let Some(site) = of_vjp(k) {
            p.realization.scaled.entry(site).or_insert_with(|| sc.clone());
        }
    }
    for (k, l) in &plan.layout {
        if let Some(nest) = of_vjp(k) {
            p.layout.entry(nest).or_insert_with(|| l.clone());
        }
    }
    for (a, b) in &fns.again {
        let (site, copy) = (format!("{obj}/%{}", a.0), format!("{vv}/%{}", b.0));
        if p.realization.dtype_at(&copy) != given.dtype_at(&site) {
            p.realization.storage.insert(copy.clone(), given.dtype_at(&site));
        }
        if p.realization.arith_at(&copy) != given.arith_at(&site) {
            p.realization.arith.insert(copy.clone(), given.arith_at(&site));
        }
        if p.realization.product_at(&copy) != given.product_at(&site) {
            p.realization.product.insert(copy.clone(), given.product_at(&site));
        }
        if p.realization.accum_at(&copy) != given.accum_at(&site) {
            p.realization.accum.insert(copy.clone(), given.accum_at(&site));
        }
        if let Some(sc) = given.scaled.get(&site) {
            p.realization.scaled.insert(copy.clone(), sc.clone());
        }
        if let Some(l) = plan.layout.get(&site) {
            p.layout.insert(copy, l.clone());
        }
    }
    p
}

/// The sites of the optimizer's step that are its state (plan 0.17.0 step
/// 5, D178): the components of its result, `θ′` and the moments, followed
/// through its tuples and records. A training step keeps them in the
/// default type, the master weights and AdamW's moments, as
/// [`refuse_params`] keeps the parameters (the plan's question 6), so the
/// step's per-value solver does not offer them.
pub fn state_sites(core: &Program, fns: &TrainingFns) -> std::collections::BTreeSet<String> {
    use presk_core::ir::Rhs;
    let f = core.func(fns.opt_step);
    let rhs: std::collections::HashMap<presk_core::VarId, &Rhs> = f.body.lets.iter().map(|l| (l.var, &l.rhs)).collect();
    let mut out = std::collections::BTreeSet::new();
    let mut work = vec![f.body.result];
    while let Some(v) = work.pop() {
        match rhs.get(&v) {
            Some(Rhs::Tuple(xs)) => work.extend(xs.iter().copied()),
            Some(Rhs::Record(fs)) => work.extend(fs.iter().map(|(_, x)| *x)),
            Some(_) => {
                out.insert(format!("{}/%{}", f.name, v.0));
            }
            None => {}
        }
    }
    out
}

/// A training step keeps its parameters in the default type: they are the
/// master weights it updates, and a narrower type at rest loses updates
/// (plan 0.12.0, §5). So a realization that stores parameters in their own
/// types (`params`) is refused, as one that quantises them is.
pub fn refuse_params(realize: &Realization) -> Result<()> {
    if realize.params.is_empty() {
        return Ok(());
    }
    err("E7001", "the realization stores parameters in their own types, which applies to trained weights: train with the parameters in the default type, then run or serve the result with this one")
}

/// Runs the (first) `training run` of the program over `backend`, built
/// over the program returned by [`prepare_training`].
pub fn train(backend: &mut dyn Backend, core: &Program, elab: &ElabProgram, typed: &TypedProgram, fns: &TrainingFns, opts: &TrainOptions, mut on_step: impl FnMut(&StepLog)) -> Result<TrainOutput> {
    if !opts.realize.quant.is_empty() {
        // Quantisation is of trained weights (D44): gradients and optimizer
        // state are never integers here, and a quantised forward pass inside
        // a training step would be quantisation-aware training, which this
        // compiler does not do.
        return err("E7001", "the realization quantises parameters, which applies to trained weights: train with a float realization, then run or serve the result with this one");
    }
    refuse_params(&opts.realize)?;
    let run: &TrainingRun = typed.training.first().ok_or_else(|| TrainError { code: "E7001", message: "no `training run` in this file".into(), span: None })?;
    // Data.
    let Some(pipe) = &run.data else {
        return err("E7001", "the training run has no `data` field");
    };
    let path = opts.data.clone().unwrap_or_else(|| pipe.path.clone());
    let mut reader = Reader::open(&path)?;
    let layout = reader.layout()?.clone();
    let count = reader.len();
    let pipeline = Pipeline { shuffle: pipe.shuffle, batch: pipe.batch, take: pipe.take };
    let per_epoch = pipeline.batches_per_epoch(count) as u64;
    if per_epoch == 0 {
        return err("E9003", format!("{}: {count} samples, fewer than one batch of {}", path.display(), pipe.batch));
    }
    let epochs = opts.epochs.or(run.epochs).unwrap_or(1);
    let total = opts.steps.unwrap_or(epochs * per_epoch).max(1);
    // Dimensions, by name, for every function called: the run's, or those
    // `--data FILE` binds (D224).
    let run_dims = match &opts.data {
        Some(p) => presk_types::check::training::bind_data(elab, run, p).map_err(|m| TrainError { code: "E9005", message: format!("{}: {m}", p.display()), span: None })?,
        None => run.dims.clone(),
    };
    let names: BTreeMap<String, u64> = run_dims.iter().map(|(v, n)| (elab.dim_name(*v), *n)).collect();
    let dims_of = |f: FuncId| -> Result<Dims> {
        let mut d = Dims::new();
        for v in &core.func(f).dims {
            let name = elab.dim_name(*v);
            match names.get(&name) {
                Some(n) => {
                    d.insert(*v, *n);
                }
                None => return err("E7001", format!("dimension `{name}` of `{}` is not fixed by the training run (bind it in the data or the batch)", core.func(f).name)),
            }
        }
        Ok(d)
    };
    let d_obj = dims_of(fns.objective)?;
    let value_vjp: Prepared = backend.prepare(fns.value_vjp, &d_obj, &opts.realize)?;
    let init = backend.prepare(fns.init, &dims_of(fns.init)?, &opts.realize)?;
    let d_opt = dims_of(fns.opt_step)?;
    let opt_init = backend.prepare(fns.opt_init, &d_opt, &opts.realize)?;
    let opt_step = backend.prepare(fns.opt_step, &d_opt, &opts.realize)?;
    let opt_lr = backend.prepare(fns.opt_lr, &Dims::new(), &opts.realize)?;
    // Checkpoints.
    let ckpt_dir: Option<PathBuf> = if opts.checkpoints { opts.ckpt.clone().or_else(|| run.checkpoint.as_ref().map(|(_, dir)| run.dir.join(dir))) } else { None };
    let every = run.checkpoint.as_ref().map(|(k, _)| *k).filter(|k| *k > 0);
    if let Some(dir) = &ckpt_dir {
        std::fs::create_dir_all(dir).map_err(|e| TrainError { code: "E9003", message: format!("{}: {e}", dir.display()), span: None })?;
    }
    // θ₀, s₀.
    let run_key = Key::from_seed(opts.seed);
    // A training run trains: `dropout` drops here and nowhere else.
    backend.set_training(true);
    let mut theta = backend.call(&init, vec![Value::Key(run_key.clone())])?;
    if let Some(w) = &opts.weights {
        // Read against the initializer's tree, so that a checkpoint of
        // other dimensions is refused (D48).
        theta = load_params(w, &theta).map_err(|e| TrainError { code: e.code, message: format!("{}: {}", w.display(), e.message), span: None })?;
    }
    let theta0 = theta.clone();
    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut state = backend.call(&opt_init, vec![theta.clone()])?;
    let one = Value::Real(Tensor::scalar_f64(1.0));
    let mut logs = Vec::new();
    let mut checkpoints = Vec::new();
    let mut t = 0u64;
    'epochs: for epoch in 1..=epochs {
        for group in pipeline.batches(count, epoch) {
            t += 1;
            batches.push(group.clone());
            let samples: Vec<presk_data::Value> = group.iter().map(|i| reader.get(*i)).collect::<std::result::Result<_, _>>()?;
            let refs: Vec<&presk_data::Value> = samples.iter().collect();
            let batch = batch_value(&run.batch_ty, &layout, &refs, &d_obj)?;
            // A fresh key per step, derived from the run's seed: `dropout`
            // draws its mask from it, and the backward pass, which recomputes
            // the forward, recomputes the same mask from the same key.
            let mut vjp_args = vec![theta.clone()];
            if fns.key {
                vjp_args.push(Value::Key(run_key.child(t)));
            }
            vjp_args.push(batch);
            vjp_args.push(one.clone());
            let t0 = std::time::Instant::now();
            let (value, g) = value_and_gradient(backend, &value_vjp, vjp_args)?;
            let (loss, written) = split_states(value, &fns.writes)?;
            let grad_norm = g.sum_squares_f64().sqrt();
            let lr = backend.call(&opt_lr, vec![Value::Nat(t), Value::Nat(total)])?;
            (theta, state) = update(backend, &opt_step, theta, state, g, t, total)?;
            theta = put_states(theta, &fns.writes, written)?;
            let log = StepLog { step: t, epoch, loss: loss.scalar_f64(), lr: lr.scalar_f64(), grad_norm, ms: t0.elapsed().as_secs_f64() * 1e3 };
            on_step(&log);
            logs.push(log);
            if let (Some(dir), Some(k)) = (&ckpt_dir, every)
                && t % k == 0
            {
                let p = dir.join(format!("step-{t}.psk.d"));
                save_params(&p, &fns.model, &theta)?;
                checkpoints.push(p);
            }
            if t >= total {
                break 'epochs;
            }
        }
    }
    let final_path = match &ckpt_dir {
        Some(dir) => {
            let p = dir.join("final.psk.d");
            save_params(&p, &fns.model, &theta)?;
            Some(p)
        }
        None => None,
    };
    if let (Some(path), true) = (&final_path, opts.optimizer_state) {
        save_optimizer_state(path, &fns.model, &state)?;
    }
    Ok(TrainOutput { model: fns.model.clone(), logs, theta0, batches, theta, final_path, checkpoints, total, state })
}

/// The objective's value, split into the loss and the states it writes
/// (D224): `(loss, (w₁, …, wₖ))` when it writes `k > 0` of them.
pub fn split_states(value: Value, writes: &[presk_core::ir::StateLeaf]) -> Result<(Value, Vec<Value>)> {
    if writes.is_empty() {
        return Ok((value, vec![]));
    }
    match value {
        Value::Tuple(mut parts) if parts.len() == 2 => match parts.pop().unwrap() {
            Value::Tuple(ws) if ws.len() == writes.len() => Ok((parts.pop().unwrap(), ws)),
            other => err("E7001", format!("the objective's states are a {}", other.kind())),
        },
        other => err("E7001", format!("the objective returned a {} where its loss and its states were expected", other.kind())),
    }
}

/// `θ` with each state leaf `writes[i]` replaced by `values[i]` (D224).
pub fn put_states(mut theta: Value, writes: &[presk_core::ir::StateLeaf], values: Vec<Value>) -> Result<Value> {
    fn set(v: &mut Value, path: &[String], x: Value) -> Result<()> {
        let Value::Record(fields) = v else { return err("E7001", "a state's path leaves the parameter tree") };
        let Some((_, sub)) = fields.iter_mut().find(|(n, _)| *n == path[0]) else {
            return err("E7001", format!("no field `{}` in the parameter tree", path[0]));
        };
        if path.len() == 1 {
            *sub = x;
            Ok(())
        } else {
            set(sub, &path[1..], x)
        }
    }
    for (w, x) in writes.iter().zip(values) {
        set(&mut theta, &w.path, x)?;
    }
    Ok(theta)
}

/// The optimizer's state beside `final.psk.d` (D224, `presk train
/// --optimizer-state`): `final.opt.psk.d` when it is one tree (`sgd`'s
/// buffers), `final.opt.<i>.psk.d` for each tree of a tuple (`adamw`'s two
/// moments).
pub fn save_optimizer_state(final_path: &std::path::Path, model: &str, state: &Value) -> Result<Vec<PathBuf>> {
    let dir = final_path.parent().map(std::path::Path::to_path_buf).unwrap_or_default();
    let mut out = Vec::new();
    match state {
        Value::Tuple(parts) => {
            for (i, p) in parts.iter().enumerate() {
                let path = dir.join(format!("final.opt.{i}.psk.d"));
                save_params(&path, model, p)?;
                out.push(path);
            }
        }
        other => {
            let path = dir.join("final.opt.psk.d");
            save_params(&path, model, other)?;
            out.push(path);
        }
    }
    Ok(out)
}

/// `objective.vjp(θ, [key,] batch, 1).θ`: the gradient, the first of the
/// cotangents.
pub fn gradient(backend: &mut dyn Backend, vjp: &Prepared, args: Vec<Value>) -> Result<Value> {
    match backend.call(vjp, args)? {
        Value::Tuple(mut parts) if !parts.is_empty() => Ok(parts.swap_remove(0)),
        other => err("E7001", format!("vjp returned a {}", other.kind())),
    }
}

/// `objective.value_vjp(θ, [key,] batch, 1)`: the objective's value and the
/// gradient, the first of the cotangents, from one call.
pub fn value_and_gradient(backend: &mut dyn Backend, value_vjp: &Prepared, args: Vec<Value>) -> Result<(Value, Value)> {
    match backend.call(value_vjp, args)? {
        Value::Tuple(mut parts) if parts.len() >= 2 => {
            parts.truncate(2);
            let g = parts.pop().unwrap();
            Ok((parts.pop().unwrap(), g))
        }
        other => err("E7001", format!("value_vjp returned a {}", other.kind())),
    }
}

/// `adamw.step(θ, s, g, t, total)`, split into the new `θ` and state.
pub fn update(backend: &mut dyn Backend, opt_step: &Prepared, theta: Value, state: Value, g: Value, t: u64, total: u64) -> Result<(Value, Value)> {
    match backend.call(opt_step, vec![theta, state, g, Value::Nat(t), Value::Nat(total)])? {
        Value::Tuple(mut parts) if parts.len() == 2 => {
            let state = parts.pop().unwrap();
            Ok((parts.pop().unwrap(), state))
        }
        other => err("E7001", format!("optimizer step returned a {}", other.kind())),
    }
}

/// `presk run --data FILE.psk.d`: evaluate an entry with its **last** parameter
/// taken from a data file instead of synthesized, the others synthesized as
/// usual. The `batch` axis of that parameter is bound to the number of samples
/// read, so an objective can be evaluated on its own dataset and a plain
/// function on a corpus.
pub fn run_on_data(backend: &mut dyn Backend, core: &Program, elab: &ElabProgram, opts: &presk_interp::RunOptions, realize: Realization, path: &std::path::Path, samples: Option<usize>) -> Result<presk_interp::RunOutput> {
    run_on_data_from(backend, core, elab, opts, realize, path, 0, samples)
}

/// The same, on the `samples` entries starting at `from`. Two calls with
/// disjoint ranges give two independent measurements of the same program,
/// which is how the magnitude envelope's stability is tested (0.5.0 step 3).
#[allow(clippy::too_many_arguments)]
pub fn run_on_data_from(backend: &mut dyn Backend, core: &Program, elab: &ElabProgram, opts: &presk_interp::RunOptions, realize: Realization, path: &std::path::Path, from: usize, samples: Option<usize>) -> Result<presk_interp::RunOutput> {
    let (func, fdims, inputs, mut args) = args_on_data(core, elab, opts, path, from, samples)?;
    realize.store_params(&mut args)?;
    let prepared = backend.prepare(func, &fdims, &realize)?;
    let result = backend.call(&prepared, args)?;
    let dims_named: Vec<(String, u64)> = fdims.iter().map(|(v, n)| (elab.dim_name(*v), *n)).collect();
    Ok(presk_interp::RunOutput { entry: opts.entry.clone(), func, dims: dims_named, inputs, result: result.to_interp(opts.bits) })
}

/// The arguments of an entry whose last one is filled from `samples` entries
/// of a data file starting at `from`, the others synthesized as `presk run`
/// does: the entry, its dimensions (the `batch` axis bound to the number of
/// samples read), the inputs, and the arguments at the seam. The inputs are
/// the arguments the entry runs on, the last one the data's: until D118's
/// follow-up they were the synthesized ones, so `presk run --json --data`
/// printed a batch it did not run on.
pub type DataArgs = (FuncId, Dims, presk_interp::run::Inputs, Vec<Value>);

pub fn args_on_data(core: &Program, elab: &ElabProgram, opts: &presk_interp::RunOptions, path: &std::path::Path, from: usize, samples: Option<usize>) -> Result<DataArgs> {
    args_on_data_as(core, elab, opts, path, from, samples, false).map(|(args, _)| args)
}

/// [`args_on_data`] for an entry whose first argument, a module's
/// parameters, a checkpoint gives (0.17.0 step 7, D180): that argument is
/// described and not drawn ([`presk_interp::run::prepare_run_given_params`]),
/// `Value::Nat(0)` in its place until the caller reads the checkpoint.
pub fn args_on_data_given_params(core: &Program, elab: &ElabProgram, opts: &presk_interp::RunOptions, path: &std::path::Path, from: usize, samples: Option<usize>) -> Result<(DataArgs, Option<presk_interp::run::Shaped>)> {
    args_on_data_as(core, elab, opts, path, from, samples, true)
}

fn args_on_data_as(core: &Program, elab: &ElabProgram, opts: &presk_interp::RunOptions, path: &std::path::Path, from: usize, samples: Option<usize>, given: bool) -> Result<(DataArgs, Option<presk_interp::run::Shaped>)> {
    let to_train = |e: presk_interp::RunError| TrainError { code: e.code.unwrap_or("E7001"), message: e.message, span: e.span };
    let (entry_fn, _, _) = presk_interp::run::resolve_entry(core, elab, &opts.entry).map_err(to_train)?;
    let Some(last) = core.func(entry_fn).params.last() else {
        return err("E7001", format!("`{}` takes no argument to fill from a data file", opts.entry));
    };
    let last_ty = last.ty.clone();
    let mut reader = Reader::open(path)?;
    let available = reader.len().saturating_sub(from);
    let count = samples.unwrap_or(usize::MAX).min(available);
    if count == 0 {
        return err("E9003", format!("{}: no samples to read from {from} (the file holds {})", path.display(), reader.len()));
    }
    let layout = reader.layout()?.clone();
    // The batch dimension of that parameter is the number of samples taken.
    let mut dims = opts.dims.clone();
    if let Some(name) = batch_dim(&last_ty, elab)
        && !dims.iter().any(|(n, _)| *n == name)
    {
        dims.push((name, count as u64));
    }
    let opts = presk_interp::RunOptions { entry: opts.entry.clone(), dims, seed: opts.seed, bits: opts.bits, digits: opts.digits };
    let (func, fdims, mut inputs, described) = if given {
        presk_interp::run::prepare_run_given_params(core, elab, &opts).map_err(to_train)?
    } else {
        let (func, fdims, inputs) = presk_interp::run::prepare_run(core, elab, &opts).map_err(to_train)?;
        (func, fdims, inputs, None)
    };
    let values: Vec<presk_data::Value> = (from..from + count).map(|i| reader.get(i)).collect::<std::result::Result<_, _>>()?;
    let refs: Vec<&presk_data::Value> = values.iter().collect();
    let batch = batch_value_in(&last_ty, &layout, &refs, &fdims, &reader.header().encodings, &mut 0)?;
    let mut args: Vec<Value> = inputs.iter().map(|(_, v)| Value::from_interp(v)).collect::<std::result::Result<_, _>>()?;
    inputs.last_mut().unwrap().1 = batch.to_interp(opts.bits);
    *args.last_mut().unwrap() = batch;
    Ok(((func, fdims, inputs, args), described))
}

/// `dims` without the dimension that lengths the `batch` axis of `entry`'s
/// data argument, so that reading another slice of a data file binds it to
/// that slice's length: one sample's count of elements (D157) and
/// `--narrow heldout`'s samples, under an envelope calibrated with `--dim
/// B=N` beside `--samples N` (D228).
pub fn without_batch_dim(core: &Program, elab: &ElabProgram, entry: &str, dims: &[(String, u64)]) -> Vec<(String, u64)> {
    let batch = presk_interp::run::resolve_entry(core, elab, entry)
        .ok()
        .and_then(|(f, _, _)| core.func(f).params.last().map(|p| p.ty.clone()))
        .and_then(|ty| batch_dim(&ty, elab));
    dims.iter().filter(|(n, _)| Some(n) != batch.as_ref()).cloned().collect()
}

/// The name of the dimension that lengths the `batch` axis of `ty`, when it is
/// a single dimension variable.
fn batch_dim(ty: &Ty, elab: &ElabProgram) -> Option<String> {
    match ty {
        Ty::Real(s) | Ty::Idx { shape: s, .. } => s.axes.iter().find(|a| a.name.as_deref() == Some("batch")).and_then(|a| {
            let vs: Vec<_> = a.len.vars().collect();
            if vs.len() == 1 && a.len == presk_types::dim::DimExpr::var(vs[0]) { Some(elab.dim_name(vs[0])) } else { None }
        }),
        Ty::Tuple(ts) => ts.iter().find_map(|t| batch_dim(t, elab)),
        _ => None,
    }
}

/// `B` samples stacked under the `batch` axis of every leaf of the batch type,
/// as `f64` buffers (the data file's precision).
fn batch_value(ty: &Ty, layout: &Layout, samples: &[&presk_data::Value], dims: &Dims) -> Result<Value> {
    batch_value_in(ty, layout, samples, dims, &[], &mut 0)
}

/// [`batch_value`] with the file's encodings, its real leaves in storage
/// order from `leaf` on: a leaf of a format given by its parameters (a
/// version 3 file) holds that format's values and is that format's buffer,
/// −0 included, which no conversion into a format whose underflow is +0
/// gives (plan 0.18.0 step 6, D209); every other leaf is `f64`, as before.
fn batch_value_in(ty: &Ty, layout: &Layout, samples: &[&presk_data::Value], dims: &Dims, encs: &[presk_data::Enc], leaf: &mut usize) -> Result<Value> {
    let b = samples.len();
    match (ty, layout) {
        (Ty::Tuple(ts), Layout::Tuple(ls)) => {
            let mut out = Vec::new();
            for (k, (t, l)) in ts.iter().zip(ls).enumerate() {
                let subs: Vec<&presk_data::Value> = samples
                    .iter()
                    .map(|s| match s {
                        presk_data::Value::Tuple(vs) => Ok(&vs[k]),
                        _ => err("E9005", "sample is not a tuple"),
                    })
                    .collect::<Result<_>>()?;
                out.push(batch_value_in(t, l, &subs, dims, encs, leaf)?);
            }
            Ok(Value::Tuple(out))
        }
        (Ty::Real(shape), Layout::Leaf(Leaf::Real { .. })) => {
            let axes = presk_rt::axes_of(shape, dims)?;
            let data = fill(&axes, b, |i| match samples[i] {
                presk_data::Value::Real(d) => Ok(d.clone()),
                _ => err("E9005", "reals expected in the sample"),
            })?;
            let enc = encs.get(*leaf).copied();
            *leaf += 1;
            Ok(Value::Real(Tensor { axes, data: match enc {
                // binary16 and `e8m15` as their codes (plan 0.18.2 step 1).
                Some(presk_data::Enc::Format(f)) => Buf::in_format(presk_format::Format::Float(f), &data),
                _ => Buf::F64(data.into()),
            } }))
        }
        (Ty::Idx { bound, shape }, Layout::Leaf(Leaf::Idx { .. })) => {
            let axes = presk_rt::axes_of(shape, dims)?;
            let map: BTreeMap<_, _> = dims.iter().map(|(v, n)| (*v, presk_types::dim::rat(*n as i64))).collect();
            let bound = bound.eval(&map).and_then(|r| r.to_integer().to_string().parse::<u64>().ok()).ok_or_else(|| TrainError { code: "E7001", message: "unbound index bound".into(), span: None })?;
            *leaf += 1;
            let data = fill(&axes, b, |i| match samples[i] {
                presk_data::Value::Idx(d) => Ok(d.iter().map(|x| *x as i64).collect()),
                _ => err("E9005", "indices expected in the sample"),
            })?;
            Ok(Value::Idx { bound, t: Tensor { axes, data: Buf::I64(data.into()) } })
        }
        _ => err("E9005", "the batch type and the file's layout disagree"),
    }
}

/// Lays `b` samples along the axis named `batch` (any position) of `axes`.
fn fill<T: Clone>(axes: &[Axis], b: usize, sample: impl Fn(usize) -> Result<Vec<T>>) -> Result<Vec<T>> {
    let p = axes.iter().position(|a| a.name.as_deref() == Some("batch")).ok_or_else(|| TrainError { code: "E7001", message: "batch type without a `batch` axis".into(), span: None })?;
    if axes[p].len != b {
        return err("E7001", format!("batch axis of length {}, {b} samples", axes[p].len));
    }
    let total: usize = axes.iter().map(|a| a.len).product();
    let inner: Vec<usize> = axes.iter().enumerate().filter(|(i, _)| *i != p).map(|(_, a)| a.len).collect();
    let n: usize = inner.iter().product();
    let mut out: Vec<Option<T>> = vec![None; total];
    for bi in 0..b {
        let s = sample(bi)?;
        if s.len() != n {
            return err("E9005", format!("sample of {} values, {n} expected", s.len()));
        }
        for (j, x) in s.into_iter().enumerate() {
            let mut rem = j;
            let mut idx: Vec<usize> = vec![0; inner.len()];
            for k in (0..inner.len()).rev() {
                idx[k] = rem % inner[k];
                rem /= inner[k];
            }
            let mut full = Vec::with_capacity(axes.len());
            let mut it = idx.into_iter();
            for k in 0..axes.len() {
                full.push(if k == p { bi } else { it.next().unwrap() });
            }
            let mut flat = 0;
            for (k, a) in axes.iter().enumerate() {
                flat = flat * a.len + full[k];
            }
            out[flat] = Some(x);
        }
    }
    Ok(out.into_iter().map(|x| x.unwrap()).collect())
}

/// One text line per step, for the terminal.
pub fn format_step(l: &StepLog, total: u64) -> String {
    format!("step {}/{total}  epoch {}  loss {:.6}  lr {:.3e}  |g| {:.4e}", l.step, l.epoch, l.loss, l.lr, l.grad_norm)
}

/// The plan a training run runs under when its realization types no mask
/// (0.16.0, D160; the reference's requirement 3.30). A realization solved
/// on an entry is a realization of its inference reading, which has no
/// `dropout_mask`; a training run's program has them, and under such a
/// realization each mask and the product by it take the storage type of
/// the product's operand: its site's type, else its function's, else the
/// default. A mask a realization types keeps its type, and one in a
/// function the realization types as a whole takes that function's, so
/// that a step's realization (`presk solve --step`) and a uniform one run
/// as before. `core` is the program as written, before differentiation.
pub fn masks_typed(plan: &Plan, core: &Program) -> Plan {
    let mut out = plan.clone();
    let r = &mut out.realization;
    for m in presk_core::inference::masks(core) {
        let site = |v: presk_core::ir::VarId| format!("{}/%{}", m.func, v.0);
        if r.storage.contains_key(&site(m.mask)) || r.storage.contains_key(&site(m.product)) || r.functions.contains_key(&m.func) {
            continue;
        }
        let d = match m.operand {
            presk_core::inference::Operand::Let(x) => r.storage.get(&site(x)).copied().unwrap_or(r.default),
            presk_core::inference::Operand::Param(_) => r.default,
        };
        if d != r.default {
            r.storage.insert(site(m.mask), d);
            r.storage.insert(site(m.product), d);
        }
    }
    out
}
