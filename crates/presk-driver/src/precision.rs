//! The precision stages as values: the envelope (`presk calibrate
//! --precision`), the bound (`presk check --precision`), the sensitivities
//! (`presk dump --stage sensitivity`) and the solve (`presk solve`). Each
//! returns what its command prints, and its errors as values; the command
//! prints both, as before 0.11.0.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use presk_core::FuncId;
use presk_interp::RunOptions;
use presk_interp::eval::Dims;
use presk_precision::envelope::{DataSlice, Envelope};
use presk_precision::propagate::{Analysis, Model};
use presk_precision::quant::QuantSolution;
use presk_precision::sensitivity::Sensitivity;
use presk_precision::solve::{self, Machine, Menu, Solution};
use presk_rt::{Backend, Buf, Dtype, F64InterpBackend, InterpBackend, QuantScheme, Realization, Tensor, Value};
use presk_syntax::SourceMap;
use presk_syntax::diag::has_errors;
use presk_types::elab::ElabProgram;

use crate::Report;
use crate::entry::{entry_args, entry_dims};
use crate::gap::{leaf_gap, leaf_max, params_cotangent};

/// Whether an entry returns a scalar `ℝ[]`, which a sensitivity `∂L/∂v`
/// needs.
pub fn returns_scalar(core: &presk_core::Program, f: FuncId) -> bool {
    matches!(core.func(f).ret, presk_types::ty::Ty::Real(ref s) if s.axes.is_empty() && s.prefix.is_none())
}

/// The cotangent `1` of a scalar output.
fn seed_one() -> Value {
    Value::Real(Tensor { axes: vec![], data: Buf::F64(vec![1.0].into()) })
}

/// What `presk calibrate --precision` measures an envelope of.
pub struct Calibrate<'a> {
    /// The program's file, as the envelope names it.
    pub file: &'a Path,
    pub entry: &'a str,
    /// `--dim` pairs.
    pub dims: Vec<(String, u64)>,
    /// `--const` as given, which the envelope keeps.
    pub consts: &'a [String],
    pub data: Option<&'a Path>,
    pub samples: Option<usize>,
    pub from: usize,
    pub seed: u64,
    pub bits: u32,
    pub weights: Option<&'a Path>,
    /// Also record each site's smallest and largest value (`--range`, plan
    /// 0.18.0 step 4).
    pub range: bool,
    /// Also record each site's rounding in these formats, beside `f64`,
    /// `f32` and `bf16` (`--formats`, plan 0.18.0 step 5).
    pub formats: Vec<presk_format::Float>,
}

/// An envelope with the exact result of the run it was measured on
/// (`presk calibrate --result`, plan 0.19.0 step 7, D228).
pub struct Calibrated {
    pub env: Envelope,
    /// The entry, whose return type the result is printed by.
    pub func: FuncId,
    /// The entry's dimensions, named, as `presk run --json` prints them.
    pub dims: Vec<(String, u64)>,
    /// The entry's result on the reference interpreter at the envelope's
    /// bits: the exact reals of the run whose magnitudes are recorded.
    pub result: Value,
}

/// The magnitude envelope of an entry (plan 0.5.0 §3.2): the entry run once
/// on the reference interpreter, the largest `|x|` at every site recorded,
/// with the floors, the element counts, the operations and the sums' terms.
/// The error is the message `presk calibrate: ` prefixes.
pub fn calibrate(core: &presk_core::Program, prog: &ElabProgram, c: &Calibrate) -> Result<Envelope, String> {
    calibrate_result(core, prog, c).map(|c| c.env)
}

/// [`calibrate`], the run's exact result kept: what the envelope is
/// measured on is also the exact reference of a gap, which a model taking
/// hours a run on the reference interpreter is not run twice for.
pub fn calibrate_result(core: &presk_core::Program, prog: &ElabProgram, c: &Calibrate) -> Result<Calibrated, String> {
    let opts = RunOptions { entry: c.entry.into(), dims: c.dims.clone(), seed: c.seed, bits: c.bits, digits: 17 };
    let mut backend = InterpBackend::new(core, prog, c.bits);
    backend.interp.magnitudes = Some(Default::default());
    backend.interp.minima = Some(Default::default());
    if c.range {
        backend.interp.ranges = Some(Default::default());
    }
    backend.interp.roundings = Some(Default::default());
    for f in &c.formats {
        if !backend.interp.rounding_formats.contains(f) {
            backend.interp.rounding_formats.push(*f);
        }
    }
    backend.interp.elems = Some(Default::default());
    backend.interp.ops = Some(Default::default());
    backend.interp.terms = Some(Default::default());
    let today = presk_precision::envelope::today();
    let mut env = Envelope::new(&c.file.display().to_string(), c.entry, c.bits, &today);
    env.dims = opts.dims.clone();
    env.consts = c.consts.to_vec();
    env.weights = c.weights.map(|w| w.display().to_string());
    env.data = c.data.map(|d| DataSlice { path: d.display().to_string(), from: c.from, samples: c.samples });
    let (func, dims, result) = entry_args(core, prog, &opts, env.data.as_ref(), c.weights).and_then(|(func, fdims, args)| {
        let one = Realization::uniform(Dtype::F64);
        let dims = fdims.iter().map(|(v, n)| (prog.dim_name(*v), *n)).collect();
        Backend::prepare(&mut backend, func, &fdims, &one).and_then(|p| Backend::call(&mut backend, &p, args)).map(|r| (func, dims, r)).map_err(|e| e.message)
    })?;
    env.observe(&backend.interp.magnitudes.take().unwrap_or_default());
    env.observe_minima(&backend.interp.minima.take().unwrap_or_default());
    env.observe_range(&backend.interp.ranges.take().unwrap_or_default());
    env.observe_rounding(&backend.interp.roundings.take().unwrap_or_default());
    env.observe_elems(&backend.interp.elems.take().unwrap_or_default());
    env.observe_ops(&backend.interp.ops.take().unwrap_or_default());
    env.observe_terms(&backend.interp.terms.take().unwrap_or_default());
    env.samples = c.samples.unwrap_or(1).max(1);
    // One sample's elements (D157): the batch's are N samples' at most
    // sites and the model's at a few, so the counts of a batch of one are
    // taken by running the entry again on the first sample alone. The
    // values are not kept, so 64 bits do; the counts depend on no value.
    // The batch's dimension is the slice's, 1, even when `--dim` gave the
    // batch's (D228).
    if let Some(d) = env.data.as_ref().filter(|d| d.samples != Some(1)) {
        let one = DataSlice { path: d.path.clone(), from: d.from, samples: Some(1) };
        let bits = c.bits.min(64);
        let dims = presk_train::without_batch_dim(core, prog, c.entry, &c.dims);
        let opts = RunOptions { entry: c.entry.into(), dims, seed: c.seed, bits, digits: 17 };
        let mut counter = InterpBackend::new(core, prog, bits);
        counter.interp.elems = Some(Default::default());
        entry_args(core, prog, &opts, Some(&one), c.weights).and_then(|(func, fdims, args)| {
            let r = Realization::uniform(Dtype::F64);
            Backend::prepare(&mut counter, func, &fdims, &r).and_then(|p| Backend::call(&mut counter, &p, args)).map_err(|e| e.message)
        })?;
        env.per_sample = counter.interp.elems.take().unwrap_or_default();
    }
    Ok(Calibrated { env, func, dims, result })
}

/// The bound of `presk check --precision`, by every rule asked, and the gap
/// measured beside it.
pub struct Bounded {
    pub entry: FuncId,
    /// The dimensions the bound is at: the envelope's, and a module entry's
    /// own arguments.
    pub dims: Dims,
    /// The realization run on the kernel interpreter against the exact
    /// reference, on the envelope's own inputs and weights (`--measure`).
    pub measured: Option<f64>,
    /// One analysis per rule, in the order asked.
    pub runs: Vec<Analysis>,
}

/// Why a bound was not given.
pub enum BoundError {
    /// The envelope's entry is not one of this program.
    NotEntry,
    /// The measurement failed; the message `presk check: ` prefixes.
    Measure(String),
    /// The realization computes a nest in formats the error analysis does
    /// not bound yet (plan 0.18.0 step 3,
    /// [`presk_precision::propagate::bounded_formats`]): the message.
    Formats(String),
}

/// The bound of the entry the envelope was measured on, under `realize`, by
/// each of `models`, at the envelope's shapes (`k` in a contraction's rule
/// is a shape, so a bound at other dimensions is about another program),
/// and with `measure` the gap first, since every rule is compared with it.
pub fn bound(core: &presk_core::Program, prog: &ElabProgram, env: &Envelope, realize: &Realization, models: &[Model], measure: bool) -> Result<Bounded, BoundError> {
    let Ok((entry, dims)) = entry_dims(core, prog, &env.entry, &env.dims) else {
        return Err(BoundError::NotEntry);
    };
    presk_precision::propagate::bounded_formats(realize).map_err(BoundError::Formats)?;
    let measured = if measure {
        let opts = RunOptions { entry: env.entry.clone(), dims: env.dims.clone(), seed: 0, bits: env.bits, digits: 17 };
        let weights = env.weights.as_ref().map(PathBuf::from);
        let (func, fdims, args) = entry_args(core, prog, &opts, env.data.as_ref(), weights.as_deref()).map_err(BoundError::Measure)?;
        let one = Realization::uniform(Dtype::F64);
        let mut exact = InterpBackend::new(core, prog, env.bits);
        let reference = Backend::prepare(&mut exact, func, &fdims, &one).and_then(|p| Backend::call(&mut exact, &p, args.clone()));
        let mut b = presk_kernel::KernelBackend::new(core, prog, realize);
        let got = realize.realize_args(&args).and_then(|a| Backend::prepare(&mut b, func, &fdims, realize).and_then(|p| Backend::call(&mut b, &p, a)));
        match (reference, got) {
            (Ok(r), Ok(g)) => Some(leaf_gap(&r, &g)),
            (Err(e), _) | (_, Err(e)) => return Err(BoundError::Measure(e.message)),
        }
    } else {
        None
    };
    let runs = models.iter().map(|m| presk_precision::propagate::propagate_with(core, prog, entry, &dims, env, realize, *m)).collect();
    Ok(Bounded { entry, dims, measured, runs })
}

/// Why the sensitivities were not given; each is printed by the command.
pub enum SensitivityError {
    NotEntry,
    NotScalar,
    /// The reverse sweep's diagnostics, reported, had an error.
    Diagnostics,
    /// The inputs could not be bound.
    Inputs,
    /// The sweep or the weights failed: the message.
    Run(String),
}

/// `‖∂L/∂v‖₁` at every site of `entry`, read off one reverse sweep on the
/// reference interpreter at `bits` (plan 0.5.0 §3.3), on the inputs of
/// `seed` and, when given, the trained `weights`.
#[allow(clippy::too_many_arguments)]
pub fn sensitivity(core: &mut presk_core::Program, prog: &ElabProgram, sm: &SourceMap, entry: &str, dims: Vec<(String, u64)>, seed: u64, bits: u32, weights: Option<&Path>, report: &mut dyn Report) -> Result<Sensitivity, SensitivityError> {
    let Ok((f, _, _)) = presk_interp::run::resolve_entry(core, prog, entry) else {
        return Err(SensitivityError::NotEntry);
    };
    if !returns_scalar(core, f) {
        return Err(SensitivityError::NotScalar);
    }
    // The reverse sweep already computes the adjoint of every intermediate;
    // this only asks where each one ended up.
    let (vjp, adjoints, diags) = presk_core::ad::vjp_with_adjoints(core, f);
    report.diagnostics(&diags, sm);
    if has_errors(&diags) {
        return Err(SensitivityError::Diagnostics);
    }
    let opts = RunOptions { entry: entry.into(), dims, seed, bits, digits: 17 };
    // With a checkpoint, the parameters are described and not drawn (D180).
    let prepared = if weights.is_some() {
        presk_interp::run::prepare_run_given_params(core, prog, &opts)
    } else {
        presk_interp::run::prepare_run(core, prog, &opts).map(|(f, d, i)| (f, d, i, None))
    };
    let Ok((_, fdims, inputs, described)) = prepared else {
        return Err(SensitivityError::Inputs);
    };
    let mut backend = InterpBackend::new(core, prog, bits);
    backend.interp.sums = Some(Default::default());
    // The vjp takes the forward arguments and a cotangent; seeding it with 1
    // is what makes the adjoints `∂L/∂v` rather than a scaled multiple.
    let mut args: Vec<Value> = inputs.iter().map(|(_, v)| Value::from_interp(v).unwrap()).collect();
    if let Some(path) = weights {
        let read = match &described {
            Some(s) => crate::entry::read_given_params(core, prog, s, path),
            None => presk_rt::load_params(path, &args[0]),
        };
        args[0] = read.map_err(|e| SensitivityError::Run(e.message))?;
    }
    args.push(seed_one());
    let one = Realization::uniform(Dtype::F64);
    let p = Backend::prepare(&mut backend, vjp, &fdims, &one).map_err(|e| SensitivityError::Run(e.message))?;
    Backend::call(&mut backend, &p, args).map_err(|e| SensitivityError::Run(e.message))?;
    let sums = backend.interp.sums.take().unwrap_or_default();
    Ok(presk_precision::sensitivity::from_run(core, f, &adjoints, &sums))
}

/// What `presk solve` solves under.
pub struct SolveArgs<'a> {
    /// The budget, relative to the output's largest magnitude or absolute
    /// (`--budget-abs`, plan 0.12.0).
    pub budget: solve::Budget,
    pub weights: Option<&'a Path>,
    /// Verify by measurement (no `--no-verify`).
    pub verify: bool,
    pub bits: u32,
    pub seed: u64,
    /// A machine profile: the objective is then time, and traffic without.
    pub profile: Option<&'a Path>,
    /// Also offer the matrix parameters as `int8` or `int4`, in a pass
    /// after the solve.
    pub quant: Option<QuantScheme>,
    /// The menu: the float types, and with `--menu`'s integers the rungs
    /// a parameter of rank two or more is offered in the solve itself (plan
    /// 0.17.0 step 4, D177).
    pub menu: Menu,
    /// The estimate's rounding term and the narrowing step (D155): the
    /// default is the solver of record.
    pub options: solve::Options,
    /// What the sweep and the measurements run on (plan 0.17.1 §4, D185):
    /// the default is the solver of record.
    pub exec: SolveExec,
}

/// What a solve's sweep and measurements run on (plan 0.17.1 §4, D185).
/// Neither changes what decides: the sweep's sensitivities rank the sites,
/// and the measurement against the exact reference at `bits` accepts or
/// widens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SolveExec {
    pub sweep: Sweep,
    pub measure: Measure,
}

/// The arithmetic of the sensitivity sweep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Sweep {
    /// The reference interpreter at the solve's `bits`, MPFR: about 80
    /// bytes a real, and every parameter's cotangent returned whole, so
    /// 2.7 times an exact run's memory (D185).
    #[default]
    Exact,
    /// The same evaluator in binary64 (`presk solve --sweep f64`): 8 bytes
    /// a real, for a model whose sweep MPFR does not fit (Llama 3.2 1B).
    F64,
}

/// The executor of the measurements (the widening, `--narrow`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Measure {
    /// The kernel interpreter.
    #[default]
    Kernel,
    /// The native backend (`presk solve --measure native`), which computes
    /// the kernel interpreter's bits: the same gaps, about twenty times
    /// faster.
    Native,
}

/// What `presk solve` found.
pub struct Solved {
    pub entry: FuncId,
    pub sens: Sensitivity,
    pub solution: Solution,
    /// The parameter menu's, with `--quant`.
    pub quant: Option<QuantSolution>,
    /// The largest `|x|` of the exact output.
    pub reference_max: f64,
    /// The site of the entry's result.
    pub output_site: String,
    /// The output's elements: 1 for a loss, more for a tensor entry, whose
    /// sensitivities are per element (plan 0.12.0 step 4).
    pub outputs: usize,
    /// The exhaustive search under the same estimate, when the space is
    /// small enough: its cost.
    pub optimal: Option<f64>,
    /// Every site the solver offered, its type, its term of the estimate
    /// and its cost, beside the widest type's (plan 0.11.0 step 2).
    pub breakdown: Vec<presk_precision::solve::SiteCost>,
    /// Whether the costs are times, a profile's roofline pricing them, or
    /// bytes.
    pub time: bool,
    /// The menu it was solved over, and the parameters it offered, their
    /// integer rungs among them (D177).
    pub menu: Menu,
    pub params: Vec<solve::ParamSite>,
    /// What the sweep and the measurements ran on (D185).
    pub exec: SolveExec,
    /// What the formats' overflow rules produced in the emulated
    /// measurements (plan 0.18.0 step 5, D208): the realization returned's,
    /// and every measurement's summed, with how many were emulated.
    pub counts: Option<presk_format::Counts>,
    pub all_counts: presk_format::Counts,
    pub emulated: usize,
}

/// Why `presk solve` gave no realization; each is printed by the command.
pub enum SolveError {
    NotEntry,
    NotScalar,
    /// The inputs could not be bound: the message.
    Inputs(String),
    /// The reverse sweep failed: the message.
    NoGradient(String),
    /// The exact reference failed: the message.
    Reference(String),
    /// `--quant` without the parameters' gradient.
    QuantWithoutGradient,
    /// `--narrow heldout` on an envelope whose samples are not a slice of a
    /// data file of known size, which no held-out samples follow.
    NoHeldout(String),
}

/// A machine profile's roofline, pricing *time*: 0.5.0 minimised traffic
/// and lost, since on a compute-bound site narrowing buys nothing and the
/// conversions cost.
struct Roofline(presk_opt::Profile);

impl Machine for Roofline {
    fn seconds(&self, d: Dtype, work: f64, bytes: f64) -> f64 {
        self.0.predict_for(d.name(), work, bytes)
    }
}

/// Solve for a realization of the envelope's entry under a budget (plan
/// 0.5.0 §3.4): the sites and, since 0.12.0, the parameters ranked by one
/// reverse sweep, a greedy proposal under the first-order estimate,
/// verified against the exact reference and widened until it holds; with
/// `--quant`, the integer menu on top.
///
/// An entry whose result is a tensor (plan 0.12.0 step 4, its question 5):
/// the sweep is seeded with ones over the output, which gives each site the
/// sensitivity `‖∂(Σ y)/∂v‖₁`; the solver reads it per output element,
/// divided by the output's elements, so that its estimate is the first-order
/// change of a mean element, which it compares with the budget on the
/// largest. It ranks; the measurement of the largest elementwise gap
/// decides, and the solver widens while it exceeds the budget, as since D41.
pub fn solve(core: &mut presk_core::Program, prog: &ElabProgram, env: &Envelope, a: &SolveArgs) -> Result<Solved, SolveError> {
    let Ok((entry, _, _)) = presk_interp::run::resolve_entry(core, prog, &env.entry) else {
        return Err(SolveError::NotEntry);
    };
    // The sites are ranked by the output's sensitivity `∂y/∂v`: an entry
    // whose result is no real tensor is refused here, before anything runs.
    if !returns_real(core, entry) {
        return Err(SolveError::NotScalar);
    }
    let opts = RunOptions { entry: env.entry.clone(), dims: env.dims.clone(), seed: a.seed, bits: a.bits, digits: 17 };
    // The envelope's own inputs: synthesized, or the data slice it was
    // measured on (0.6.0 step 6). A checkpoint that does not load is an
    // error, never a fallback to the initial parameters: 0.5.0 read a
    // `T = 256` checkpoint at `T = 32` without a word (D48).
    let (_, fdims, args) = entry_args(core, prog, &opts, env.data.as_ref(), a.weights).map_err(SolveError::Inputs)?;
    let one = Realization::uniform(Dtype::F64);

    // The exact value, to measure candidates against, and the shape the
    // sweep's seed takes.
    let reference = {
        let core: &presk_core::Program = core;
        let mut exact = InterpBackend::new(core, prog, a.bits);
        Backend::prepare(&mut exact, entry, &fdims, &one).and_then(|p| Backend::call(&mut exact, &p, args.clone())).map_err(|e| SolveError::Reference(e.message))?
    };
    let reference_max = leaf_max(&reference);
    let outputs = count_reals(&reference).max(1);

    // Where the budget should *not* be spent: one reverse sweep.
    let (vjp, adjoints, _) = presk_core::ad::vjp_with_adjoints(core, entry);
    let core: &presk_core::Program = core;
    let mut vargs = args.clone();
    vargs.push(ones_like(&reference));
    // The same sweep's cotangent of the parameters, `∂L/∂θ`: each leaf's
    // 1-norm ranks the parameters (plan 0.12.0, its question 3), read as the
    // sweep returns it and dropped, so that it is never kept whole; kept
    // only when `--quant` prices the integer menu with it (0.6.0 step 5d,
    // plan 0.10.1 step 3).
    let swept = match a.exec.sweep {
        Sweep::Exact => {
            let mut sb = InterpBackend::new(core, prog, a.bits);
            sb.interp.sums = Some(Default::default());
            Backend::prepare(&mut sb, vjp, &fdims, &one).and_then(|p| Backend::call(&mut sb, &p, vargs)).map(|g| (g, sb.interp.sums.take().unwrap_or_default()))
        }
        Sweep::F64 => {
            let mut sb = F64InterpBackend::new(core, prog);
            sb.interp.sums = Some(Default::default());
            Backend::prepare(&mut sb, vjp, &fdims, &one).and_then(|p| Backend::call(&mut sb, &p, vargs)).map(|g| (g, sb.interp.sums.take().unwrap_or_default()))
        }
    };
    let (mut sens, mut param_sens, grad_theta) = match swept {
        Ok((g, sums)) => {
            let sens = presk_precision::sensitivity::from_run(core, entry, &adjoints, &sums);
            let ct = params_cotangent(&g, &args[0]);
            drop(g);
            let norms = ct.as_ref().map(leaf_norms).unwrap_or_default();
            (sens, norms, if a.quant.is_some() { ct } else { None })
        }
        Err(e) => return Err(SolveError::NoGradient(e.message)),
    };
    // Per output element.
    if outputs > 1 {
        let n = outputs as f64;
        sens.sites.values_mut().for_each(|x| *x /= n);
        param_sens.values_mut().for_each(|x| *x /= n);
    }
    let output_site = format!("{}/%{}", core.func(entry).name, core.func(entry).body.result.0);

    let on = a.exec.measure;
    // Each emulated measurement's counts (D208), by realization.
    let mut counted: Vec<(Realization, presk_format::Counts)> = Vec::new();
    let mut measure = |r: &Realization| -> f64 {
        let mut b = measuring_backend(on, core, prog, r);
        let Ok(a) = r.realize_args(&args) else {
            return f64::INFINITY;
        };
        let got = Backend::prepare(&mut b, entry, &fdims, r).and_then(|p| Backend::call(&mut b, &p, a));
        if let Some(c) = Backend::counts(&b) {
            counted.push((r.clone(), c));
        }
        match got {
            Ok(v) => leaf_gap(&reference, &v),
            Err(_) => f64::INFINITY,
        }
    };
    // The held-out samples of `--narrow heldout` (D161): the ones after the
    // envelope's in its data file, as many as its own unless asked, their
    // exact value computed once.
    let held = if a.options.narrow == solve::Narrow::Heldout {
        let Some(d) = env.data.as_ref() else {
            return Err(SolveError::NoHeldout("the envelope was not calibrated on a data file".into()));
        };
        let Some(n) = d.samples else {
            return Err(SolveError::NoHeldout("the envelope was calibrated on every sample of its data file".into()));
        };
        let slice = DataSlice { path: d.path.clone(), from: d.from + n, samples: Some(a.options.heldout.unwrap_or(n)) };
        // The batch's dimension is the held-out slice's (D228).
        let hopts = RunOptions { entry: opts.entry.clone(), dims: presk_train::without_batch_dim(core, prog, &opts.entry, &opts.dims), seed: opts.seed, bits: opts.bits, digits: opts.digits };
        let (_, hdims, hargs) = entry_args(core, prog, &hopts, Some(&slice), a.weights).map_err(SolveError::NoHeldout)?;
        let mut exact = InterpBackend::new(core, prog, a.bits);
        let href = Backend::prepare(&mut exact, entry, &hdims, &one).and_then(|p| Backend::call(&mut exact, &p, hargs.clone())).map_err(|e| SolveError::Reference(e.message))?;
        Some((hdims, hargs, href))
    } else {
        None
    };
    let mut measure_heldout = |r: &Realization| -> f64 {
        let Some((hdims, hargs, href)) = held.as_ref() else {
            return f64::INFINITY;
        };
        let mut b = measuring_backend(on, core, prog, r);
        let Ok(a) = r.realize_args(hargs) else {
            return f64::INFINITY;
        };
        match Backend::prepare(&mut b, entry, hdims, r).and_then(|p| Backend::call(&mut b, &p, a)) {
            Ok(v) => leaf_gap(href, &v),
            Err(_) => f64::INFINITY,
        }
    };
    let menu = a.menu.clone();
    let (machine, time): (Box<dyn Machine>, bool) = match a.profile.map(presk_opt::Profile::load) {
        Some(Ok(p)) => (Box::new(Roofline(p)), true),
        _ => (Box::new(solve::Traffic), false),
    };
    // The sites that are the solver's to choose and how the others are
    // rounded (plan 0.11.0 step 2b, D112); the parameters, each with the
    // field sites that read it (plan 0.12.0 step 4).
    let params = param_sites(core, prog, entry, &args[0], &param_sens, &menu);
    let mut roles = solve::Roles::of(core).with_params(params.clone());
    // Under a target, each sum's terms, read off the types at the
    // envelope's shapes as the error analysis reads them (D208).
    if menu.2.is_some()
        && let Ok((e, dims)) = entry_dims(core, prog, &env.entry, &env.dims)
    {
        let sums = presk_precision::propagate::propagate(core, prog, e, &dims, env, &Realization::uniform(Dtype::F64)).sums;
        roles = roles.with_sums(&sums);
    }
    let default = menu.default_type();
    let mut sol = if a.verify {
        let heldout: Option<&mut dyn FnMut(&Realization) -> f64> = if held.is_some() { Some(&mut measure_heldout) } else { None };
        solve::solve_with_heldout(env, &sens, &roles, &output_site, a.budget, &menu, default, machine.as_ref(), Some(&mut measure), heldout, a.options)
    } else {
        solve::solve_with(env, &sens, &roles, &output_site, a.budget, &menu, default, machine.as_ref(), None, a.options)
    };
    // The integer menu, on top of the float assignment and under what it
    // left of the budget (0.6.0 step 5d). Verified, the measurement is of
    // the whole realization, so the budget is the whole budget. A parameter
    // it quantises leaves `params`.
    let quant = match (a.quant, &grad_theta) {
        (Some(scheme), Some(g)) => {
            // Ranks as declared, so a stacked vector is not taken for a matrix.
            let declared = declared_ranks(core, prog, entry);
            let r0 = sol.realization.clone();
            let float_bytes = |path: &str| r0.params.get(path).copied().unwrap_or(r0.default).bytes();
            let cands = presk_precision::quant::candidates(&args[0], g, &declared, &float_bytes, scheme);
            let q = if a.verify {
                presk_precision::quant::solve(cands, sol.budget_abs, &sol.realization, scheme, Some(&mut measure))
            } else {
                let left = (sol.budget_abs - sol.estimated_error).max(0.0);
                presk_precision::quant::solve(cands, left, &sol.realization, scheme, None)
            };
            for p in q.quant.keys() {
                sol.realization.params.remove(p);
            }
            sol.realization.quant = q.quant.clone();
            Some(q)
        }
        (Some(_), None) => return Err(SolveError::QuantWithoutGradient),
        _ => None,
    };
    let optimal = solve::exhaustive_with(env, &sens, &roles, &output_site, a.budget, &menu, default, machine.as_ref(), 200_000, a.options).map(|(_, bytes)| bytes);
    let breakdown = solve::breakdown_with(env, &sens, &roles, &sol.realization, &menu, default, machine.as_ref(), a.options.rounding);
    let counts = counted.iter().rev().find(|(r, _)| *r == sol.realization).map(|(_, c)| *c);
    let mut all_counts = presk_format::Counts::default();
    for (_, c) in &counted {
        all_counts.add(*c);
    }
    Ok(Solved { entry, sens, solution: sol, quant, reference_max, output_site, outputs, optimal, breakdown, time, menu, params, exec: a.exec, counts, all_counts, emulated: counted.len() })
}

/// Whether `f` returns a real tensor, of any shape, an open prefix bound at
/// the run included: what `presk solve` takes since 0.12.0.
pub fn returns_real(core: &presk_core::Program, f: FuncId) -> bool {
    matches!(core.func(f).ret, presk_types::ty::Ty::Real(_))
}

/// The seed of a sweep over `v`'s output: ones of its shape (plan 0.12.0,
/// its question 5; the cotangent `1` of a scalar).
/// The backend a candidate realization is measured on: the kernel
/// interpreter, or the native backend with its bits ([`Measure`]); the
/// kernel interpreter where the native backend is unavailable.
fn measuring_backend<'p>(on: Measure, core: &'p presk_core::Program, prog: &'p ElabProgram, r: &Realization) -> presk_kernel::KernelBackend<'p> {
    match on {
        // A realization the native backend does not compute is emulated
        // (plan 0.18.0 step 5, D208); one storing values in binary16 and
        // `e8m15` it computes since plan 0.18.2 step 2, and measures since
        // step 4 (D218).
        Measure::Native if r.check_executor("the native backend", true).is_ok() => presk_cranelift::native_backend(core, prog, r).unwrap_or_else(|_| presk_kernel::KernelBackend::new(core, prog, r)),
        Measure::Native | Measure::Kernel => presk_kernel::KernelBackend::new(core, prog, r),
    }
}

fn ones_like(v: &Value) -> Value {
    v.map_leaves(&mut |l| match l {
        Value::Real(t) => Value::Real(Tensor { axes: t.axes.clone(), data: Buf::F64(vec![1.0; t.numel()].into()) }),
        other => other.clone(),
    })
}

/// How many reals a value holds.
fn count_reals(v: &Value) -> usize {
    let mut n = 0;
    v.map_leaves(&mut |l| {
        if let Value::Real(t) = l {
            n += t.numel();
        }
        Value::Nat(0)
    });
    n
}

/// Each leaf's 1-norm, by path.
fn leaf_norms(v: &Value) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    v.map_leaves_at(&mut |path, l| {
        if let Value::Real(t) = l {
            out.insert(path.to_string(), t.data.to_f64().iter().map(|x| x.abs()).sum());
        }
        Value::Nat(0)
    });
    out
}

/// The parameters the solver offers: every real leaf of the entry's
/// parameter tree, with its elements, its largest magnitude, its 1-norm
/// cotangent (`sens`, a leaf the sweep gave none is not offered) and the
/// field sites that read it (`solve::param_reads`). An entry whose first
/// argument is not a parameter tree has none: until D128 a tensor there was
/// offered as the parameter of path ``, which no executor runs in a type
/// of its own (`Realization::store_params` refuses it), so every
/// measurement narrowing it failed, read as an infinite gap, and the
/// solver widened the other sites back one by one until it came to it.
///
/// With the menu's integer rungs (D177), a parameter of rank two or more as
/// declared is priced in each: quantized over the axis its readers contract
/// (`solve::contracted_axes`, else −2), the largest move `max |ŵ − w|` of
/// its values and the bytes of its integers and scales.
fn param_sites(core: &presk_core::Program, prog: &ElabProgram, entry: FuncId, theta: &Value, sens: &BTreeMap<String, f64>, menu: &Menu) -> Vec<solve::ParamSite> {
    if !matches!(theta, Value::Record(_)) {
        return Vec::new();
    }
    let (declared, axes) = if menu.1.is_empty() { (BTreeMap::new(), BTreeMap::new()) } else { (declared_ranks(core, prog, entry), solve::contracted_axes(core, entry)) };
    let reads = solve::param_reads(core, entry);
    let mut fields: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    for (site, paths) in &reads {
        for p in paths {
            fields.entry(p.as_str()).or_default().push(site.clone());
        }
    }
    let mut out = Vec::new();
    theta.map_leaves_at(&mut |path, l| {
        if let (Value::Real(t), Some(s)) = (l, sens.get(path)) {
            let values = t.data.to_f64();
            let mag = values.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            // Its rounding at rest in each type, from its own values: they
            // are doubles, so the `f64` term is 0 (D155).
            let formats = [presk_format::F64, presk_format::F32, presk_format::BF16];
            let round = values.iter().map(|x| presk_interp::eval::rounding_of_f64(*x, &formats)).fold(vec![0.0f64; 3], |a, b| a.into_iter().zip(b).map(|(a, b)| a.max(b)).collect());
            let round = formats.into_iter().zip(round).collect();
            let ints = if declared.get(path).copied().unwrap_or(t.rank()) >= 2 { int_rungs(t, &values, &menu.1, axes.get(path).copied()) } else { Vec::new() };
            out.push(solve::ParamSite { path: path.to_string(), elems: t.numel() as f64, mag, sens: *s, fields: fields.get(path).cloned().unwrap_or_default(), round: Some(presk_precision::envelope::Rounding::of(round)), ints });
        }
        Value::Nat(0)
    });
    out
}

/// Each leaf's rank as its module declares it, without the axes
/// `stack{n}` prepends: a stacked bias is a vector.
fn declared_ranks(core: &presk_core::Program, prog: &ElabProgram, entry: FuncId) -> BTreeMap<String, usize> {
    match &core.func(entry).params.first().map(|p| &p.ty) {
        Some(presk_types::ty::Ty::Params(m)) => prog.params_tree(m).declared_ranks().into_iter().collect(),
        _ => Default::default(),
    }
}

/// A leaf's integer rungs (D177), one per `(bits, scheme)` of the menu: its
/// values `w` quantized over `axis` (−2 when its readers contract no single
/// axis), the largest `|ŵ − w|` with `ŵ` the dequantized `f32(q·s)`, and the
/// bytes of the integers and their `f32` scales. A rung that does not
/// quantize (no such axis) is not offered.
fn int_rungs(t: &Tensor, values: &[f64], rungs: &[(u8, QuantScheme)], axis: Option<i64>) -> Vec<solve::IntRung> {
    rungs
        .iter()
        .filter_map(|(bits, scheme)| {
            let q = presk_rt::Quant { bits: *bits, over: presk_rt::AxisRef::Pos(axis.unwrap_or(-2)), scheme: *scheme };
            let qt = presk_rt::quant::QTensor::quantize(t, &q).ok()?;
            let round = qt.dequantize().data.to_f64().iter().zip(values).fold(0.0f64, |m, (h, w)| m.max((h - w).abs()));
            Some(solve::IntRung { bits: *bits, scheme: *scheme, axis: axis.unwrap_or(-2), contracted: axis.is_some(), round, bytes: qt.bytes() as f64 })
        })
        .collect()
}

/// The program of the sensitivities' sweep (plan 0.11.0 step 2): the
/// entry's `.vjp` that keeps the adjoint of every intermediate, which `presk
/// dump --stage sensitivity` and `presk solve` run and no stage printed. It
/// is added to `core`; the functions added are returned, the sweep first,
/// with differentiation's diagnostics.
pub fn sensitivity_program(core: &mut presk_core::Program, entry: FuncId) -> (Vec<FuncId>, Vec<presk_syntax::Diagnostic>) {
    let before = core.funcs.len();
    let (vjp, _, diags) = presk_core::ad::vjp_with_adjoints(core, entry);
    let mut added: Vec<FuncId> = vec![vjp];
    added.extend((before..core.funcs.len()).map(|i| FuncId(i as u32)).filter(|f| *f != vjp));
    (added, diags)
}

