//! `presk export --train`: the `training run` of the source as a PyTorch
//! loop (`train.py`) over a generated reader of `.psk.d` files (`pskd.py`).
//!
//! The loop uses the exported objective as is (`loss(θ, batch)` with `θ` a
//! dict of the model's parameters, differentiated by autograd), the block's
//! hyperparameters in `torch.optim.AdamW`, the schedule as a multiplier set
//! before every step, `clip_grad_norm_` for `grad_clip`, and PyTorch's own
//! shuffling. The interpreter's permutation is not reproduced: the K-step
//! conformance test replays the interpreter's batches instead. An objective
//! that takes a per-step key gets `None` for it and the `training` switch
//! on, so that `dropout` drops here as it does under `presk train`, with
//! masks PyTorch draws (D54).

use crate::Generated;

/// The fields of `optimizer sgd` the loop reads (D224).
#[derive(Clone, Debug)]
pub struct SgdSpec {
    pub momentum: String,
    pub weight_decay: String,
    pub nesterov: bool,
}

/// `train.py`'s lines that name AdamW, as SGD's (D224): the constants and the
/// optimizer, the text of an `adamw` run left as it was.
pub(crate) fn sgd_lines(text: &str, sgd: &SgdSpec, lr: &str) -> String {
    text.replace("# next to this script), the same batch size, AdamW with the block's", "# next to this script), the same batch size, SGD with the block's")
        .replace(
            "opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)",
            "opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY, nesterov=NESTEROV)",
        )
        .lines()
        .map(|l| if l.starts_with("LR, BETAS, EPS, WEIGHT_DECAY = ") { format!("LR, MOMENTUM, WEIGHT_DECAY, NESTEROV = {lr}, {}, {}, {}", sgd.momentum, sgd.weight_decay, if sgd.nesterov { "True" } else { "False" }) } else { l.to_string() })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

/// `theta`, the dict the objective reads the model from: its parameters,
/// and with states its buffers too, which `F.batch_norm` updates in place.
pub(crate) const THETA_STATES: &str = "theta = {**dict(model.named_parameters()), **dict(model.named_buffers())}";

/// The schedule of an `optimizer` block.
#[derive(Clone, Debug, PartialEq)]
pub enum Schedule {
    Constant,
    Linear { warmup: u64 },
    Cosine { warmup: u64 },
}

/// What `train.py` needs from the source and the run.
#[derive(Clone, Debug)]
pub struct TrainSpec {
    /// Source file, for the header comment.
    pub source: String,
    /// Python module (stem) defining the model class, and the class constructor call.
    pub model_stem: String,
    pub ctor: String,
    /// Python module (stem) defining the objective, and its name.
    pub objective_stem: String,
    pub objective: String,
    pub lr: String,
    pub betas: (String, String),
    pub eps: String,
    pub weight_decay: String,
    pub grad_clip: Option<String>,
    pub schedule: Schedule,
    pub batch: usize,
    pub shuffle: Option<u64>,
    pub epochs: u64,
    pub checkpoint_every: Option<u64>,
    /// The `checkpoint … to "dir"` clause, relative to the output directory.
    pub checkpoint_dir: Option<String>,
    /// The objective takes a per-step key between `θ` and the batch.
    pub key: bool,
    /// The objective `uses Rand`, or reaches a `batch_norm`, so it has the
    /// `training` switch.
    pub rand: bool,
    /// `optimizer sgd` (D224): its momentum, weight decay and `nesterov`;
    /// `None` for `adamw`.
    pub sgd: Option<SgdSpec>,
    /// The model has states, buffers the objective reads from `θ` and a
    /// training step updates in place (D224).
    pub states: bool,
    /// Dimensions fixed by the run (`B = 32, T = 8`), for the header.
    pub dims: Vec<(String, u64)>,
    /// The `parallel` and `precision` clauses, reproduced as comments.
    pub comments: Vec<String>,
}

/// The learning-rate multiplier at step `t` (from 1) of `total`, as a Python
/// expression over `t` and `total` (floats).
pub fn schedule_py(s: &Schedule) -> String {
    match s {
        Schedule::Constant => "1.0".into(),
        Schedule::Linear { warmup } => {
            let w = *warmup as f64;
            let warm = if *warmup == 0 { "1.0".to_string() } else { format!("min(1.0, t / {w})") };
            format!("{warm} * (1.0 - min(1.0, max(0.0, (t - {w}) / max(total - {w}, 1.0))))")
        }
        Schedule::Cosine { warmup } => {
            let w = *warmup as f64;
            let warm = if *warmup == 0 { "1.0".to_string() } else { format!("min(1.0, t / {w})") };
            format!("{warm} * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, (t - {w}) / max(total - {w}, 1.0)))))")
        }
    }
}

fn describe(s: &Schedule) -> String {
    match s {
        Schedule::Constant => "constant()".into(),
        Schedule::Linear { warmup } => format!("linear(warmup = {warmup})"),
        Schedule::Cosine { warmup } => format!("cosine(warmup = {warmup})"),
    }
}

fn py_opt<T: std::fmt::Display>(v: &Option<T>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "None".into(),
    }
}

/// `pskd.py` and `train.py`.
pub fn train_files(spec: &TrainSpec) -> Vec<Generated> {
    vec![Generated { name: "pskd.py".into(), content: PSKD_PY.to_string() }, Generated { name: "train.py".into(), content: train_py(spec) }]
}

/// The objective's call on one batch: `None` for a per-step key (the export
/// threads keys as values and never draws from them), the `training` switch
/// on when the objective has it.
pub fn objective_call(objective: &str, key: bool, rand: bool) -> String {
    let mut args = vec!["theta"];
    if key {
        args.push("None");
    }
    args.push("batch");
    if rand {
        args.push("training=True");
    }
    format!("{objective}({})", args.join(", "))
}

fn train_py(s: &TrainSpec) -> String {
    let comments: String = s.comments.iter().map(|c| format!("# {c}\n")).collect();
    let dims: String = s.dims.iter().map(|(n, v)| format!("{n} = {v}")).collect::<Vec<_>>().join(", ");
    let rand_note = if s.rand {
        "# The objective `uses Rand`: it is called with `training=True`, so `dropout`\n# drops as it does under `presk train`, with masks PyTorch draws from its\n# global generator (seeded by `--seed`), not the masks of the Presk key, which\n# is passed as `None` and never read.\n"
    } else {
        ""
    };
    let text = format!(
        r#"# Generated by `presk export --train` from {source}. Do not edit by hand.
# The `training run` of the source as a PyTorch loop: the same data file (copied
# next to this script), the same batch size, AdamW with the block's
# hyperparameters, the same schedule ({sched_desc}), `clip_grad_norm_` for
# `grad_clip`. Shuffling is PyTorch's (the .psk.d pipeline's permutation is
# not reproduced; the K-step conformance test replays the interpreter's
# batches). The batch axis is the leading axis of every tensor of the batch.
# Dimensions fixed by the run: {dims}.
{rand_note}{comments}import argparse
import math
import os
import statistics
import time

import torch
from torch.utils.data import DataLoader

from {model_stem} import *
from {objective_stem} import {objective}
from pskd import PskdDataset

HERE = os.path.dirname(os.path.abspath(__file__))
OBJECTIVE = {objective}
LR, BETAS, EPS, WEIGHT_DECAY = {lr}, ({b1}, {b2}), {eps}, {wd}
GRAD_CLIP = {clip}
BATCH, SHUFFLE_SEED, EPOCHS = {batch}, {shuffle}, {epochs}
CHECKPOINT_EVERY, CHECKPOINT_DIR = {every}, {ckpt_dir}
DATA = os.path.join(HERE, "data.psk.d")


def schedule(t, total):
    """Learning-rate multiplier at step t (from 1) of total: {sched_desc}."""
    t, total = float(t), float(total)
    return {sched}


def make_model():
    return {ctor}


def step_loss(theta, batch):
    """The objective on one batch, as the loop calls it."""
    return {call}


def main():
    ap = argparse.ArgumentParser(description="Train the model of the Presk source with PyTorch.")
    ap.add_argument("--data", default=DATA, help=".psk.d file of samples")
    ap.add_argument("--steps", type=int, default=None, help="stop after N steps (the schedule's horizon becomes N)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--ckpt", default=CHECKPOINT_DIR, help="checkpoint directory (final.pt is written there)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--seed", type=int, default=0, help="seed of the parameter initialization")
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--threads", type=int, default=None, help="intra-op threads (default: the machine's cores)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads or os.cpu_count())
    dtype = getattr(torch, args.dtype)
    print(f"train.py: torch {{torch.__version__}} on cpu, {{torch.get_num_threads()}} threads, {{args.dtype}}")
    dataset = PskdDataset(args.data, dtype)
    generator = torch.Generator().manual_seed(SHUFFLE_SEED) if SHUFFLE_SEED is not None else None
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=SHUFFLE_SEED is not None, drop_last=True, generator=generator)
    model = make_model().to(dtype)
    theta = dict(model.named_parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)
    total = args.steps if args.steps is not None else args.epochs * len(loader)
    ckpt = os.path.join(HERE, args.ckpt) if args.ckpt and not os.path.isabs(args.ckpt) else args.ckpt
    if ckpt:
        os.makedirs(ckpt, exist_ok=True)
    t, start, times = 0, time.time(), []
    for epoch in range(1, args.epochs + 1):
        for batch in loader:
            t += 1
            t0 = time.perf_counter()
            for group in opt.param_groups:
                group["lr"] = LR * schedule(t, total)
            opt.zero_grad()
            value = step_loss(theta, batch)
            value.backward()
            if GRAD_CLIP is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            times.append(time.perf_counter() - t0)
            if args.log_every and t % args.log_every == 0:
                print(f"step {{t}}/{{total}}  epoch {{epoch}}  loss {{value.item():.6f}}  lr {{opt.param_groups[0]['lr']:.3e}}")
            if ckpt and CHECKPOINT_EVERY and t % CHECKPOINT_EVERY == 0:
                torch.save(model.state_dict(), os.path.join(ckpt, f"step-{{t}}.pt"))
            if t >= total:
                break
        if t >= total:
            break
    if ckpt:
        torch.save(model.state_dict(), os.path.join(ckpt, "final.pt"))
    if len(times) > 1:
        # The step's wall time, the first excluded (it pays the allocations
        # and the kernels' warm-up), as `presk train` reports it.
        print(f"train.py: {{1e3 * statistics.median(times[1:]):.1f}} ms a step, median of {{len(times) - 1}} (the first excluded)")
    print(f"train.py: {{t}} steps in {{time.time() - start:.1f}} s, final loss {{value.item():.6f}}" + (f", weights in {{ckpt}}/final.pt" if ckpt else ""))


if __name__ == "__main__":
    main()
"#,
        source = s.source,
        sched_desc = describe(&s.schedule),
        dims = if dims.is_empty() { "none".to_string() } else { dims },
        comments = comments,
        model_stem = s.model_stem,
        objective_stem = s.objective_stem,
        objective = s.objective,
        lr = s.lr,
        b1 = s.betas.0,
        b2 = s.betas.1,
        eps = s.eps,
        wd = s.weight_decay,
        clip = py_opt(&s.grad_clip),
        batch = s.batch,
        shuffle = py_opt(&s.shuffle),
        epochs = s.epochs,
        every = py_opt(&s.checkpoint_every),
        ckpt_dir = match &s.checkpoint_dir {
            Some(d) => format!("{d:?}"),
            None => "None".into(),
        },
        sched = schedule_py(&s.schedule),
        ctor = s.ctor,
        call = objective_call(&s.objective, s.key, s.rand),
    );
    let text = if s.states { text.replace("    theta = dict(model.named_parameters())\n", &format!("    {THETA_STATES}\n")) } else { text };
    match &s.sgd {
        Some(sgd) => sgd_lines(&text, sgd, &s.lr),
        None => text,
    }
}

/// A reader of `.psk.d` files as a `torch.utils.data.Dataset`; the sample
/// type of the header is parsed for the closed subset a data file can hold.
pub(crate) const PSKD_PY: &str = r#"# Generated by `presk export`: a reader of Presk `.psk.d` data files.
# A .psk.d file is a sequence of samples of one Presk type: header (magic
# "PSKD", version u16, the type in Presk syntax, count u64; in version 2 a u32
# count of leaves and one encoding byte per leaf, 0 f64, 1 f32, 2 bf16), then
# the samples back to back — idx[N] as the smallest of u8/u16/u32/u64 holding
# N−1, ℝ in its leaf's encoding (f64 in version 1, a bf16 the upper half of
# an f32), little-endian, tensors in row-major order, tuples leaf by leaf.
import re
import struct

import numpy as np
import torch
from torch.utils.data import Dataset


def _parse_type(text):
    """The leaf layout of a closed sample type: a nested list of ("idx", N, shape) / ("real", shape)."""
    pos = [0]

    def ws():
        while pos[0] < len(text) and text[pos[0]].isspace():
            pos[0] += 1

    def axes():
        assert text[pos[0]] == "["
        pos[0] += 1
        shape = []
        while True:
            ws()
            if text[pos[0]] == "]":
                pos[0] += 1
                return shape
            m = re.match(r"(?:[^\W\d]\w*\s*:\s*)?(\d+)", text[pos[0]:])
            assert m, f"bad axis at {text[pos[0]:]!r}"
            shape.append(int(m.group(1)))
            pos[0] += m.end()
            ws()
            if text[pos[0]] == ",":
                pos[0] += 1

    def ty():
        ws()
        if text.startswith("(", pos[0]):
            pos[0] += 1
            elems = []
            while True:
                elems.append(ty())
                ws()
                if text[pos[0]] == ",":
                    pos[0] += 1
                    continue
                assert text[pos[0]] == ")"
                pos[0] += 1
                return ("tuple", elems)
        if text.startswith("idx", pos[0]):
            pos[0] += 3
            ws()
            bound = axes()
            assert len(bound) == 1
            ws()
            shape = axes() if pos[0] < len(text) and text[pos[0]] == "[" else []
            return ("idx", bound[0], shape)
        for kw in ("ℝ", "Real"):
            if text.startswith(kw, pos[0]):
                pos[0] += len(kw)
                ws()
                shape = axes() if pos[0] < len(text) and text[pos[0]] == "[" else []
                return ("real", shape)
        raise ValueError(f"not a data type: {text!r}")

    return ty()


def _idx_dtype(bound):
    n = bound - 1
    return np.uint8 if n <= 0xFF else np.uint16 if n <= 0xFFFF else np.uint32 if n <= 0xFFFFFFFF else np.uint64


def _leaves(layout):
    if layout[0] == "tuple":
        return [l for e in layout[1] for l in _leaves(e)]
    return [layout]


_REAL_WIDTH = {0: 8, 1: 4, 2: 2}


def _sample_bytes(layout, encodings):
    total = 0
    for k, leaf in enumerate(_leaves(layout)):
        n = int(np.prod(leaf[-1])) if leaf[-1] else 1
        total += n * (np.dtype(_idx_dtype(leaf[1])).itemsize if leaf[0] == "idx" else _REAL_WIDTH[encodings[k]])
    return total


class PskdDataset(Dataset):
    """Samples of a .psk.d file as tensors (idx leaves as int64, reals as `dtype`);
    a tuple sample is a tuple of tensors."""

    def __init__(self, path, dtype=torch.float32):
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != b"PSKD":
                raise ValueError(f"{path}: not a .psk.d file")
            (version,) = struct.unpack("<H", f.read(2))
            if version not in (1, 2):
                raise ValueError(f"{path}: .psk.d version {version}, this reader knows versions 1 and 2")
            (tlen,) = struct.unpack("<I", f.read(4))
            self.type_text = f.read(tlen).decode("utf-8")
            (self.count,) = struct.unpack("<Q", f.read(8))
            codes = None
            if version == 2:
                (nleaves,) = struct.unpack("<I", f.read(4))
                codes = list(f.read(nleaves))
            self.data = f.read()
        self.layout = _parse_type(self.type_text)
        nleaves = len(_leaves(self.layout))
        self.encodings = codes if codes is not None else [0] * nleaves
        if len(self.encodings) != nleaves or any(c not in _REAL_WIDTH for c in self.encodings):
            raise ValueError(f"{path}: encodings {self.encodings} for {nleaves} leaves")
        self.size = _sample_bytes(self.layout, self.encodings)
        if len(self.data) < self.count * self.size:
            raise ValueError(f"{path}: truncated")
        self.dtype = dtype

    def __len__(self):
        return self.count

    def _decode(self, layout, buf, pos, leaf):
        if layout[0] == "tuple":
            out = []
            for e in layout[1]:
                v, pos, leaf = self._decode(e, buf, pos, leaf)
                out.append(v)
            return tuple(out), pos, leaf
        shape = layout[-1]
        n = int(np.prod(shape)) if shape else 1
        if layout[0] == "idx":
            dt = _idx_dtype(layout[1])
            arr = np.frombuffer(buf, dtype=dt, count=n, offset=pos).astype(np.int64)
            pos += n * np.dtype(dt).itemsize
            return torch.from_numpy(arr.reshape(shape)), pos, leaf + 1
        code = self.encodings[leaf]
        if code == 2:
            # A bf16 is the upper half of an f32: exact in float64.
            half = np.frombuffer(buf, dtype="<u2", count=n, offset=pos).astype(np.uint32) << 16
            arr = half.view("<f4").astype(np.float64)
        else:
            arr = np.frombuffer(buf, dtype="<f8" if code == 0 else "<f4", count=n, offset=pos).astype(np.float64)
        pos += _REAL_WIDTH[code] * n
        return torch.from_numpy(arr.reshape(shape).copy()).to(self.dtype), pos, leaf + 1

    def __getitem__(self, i):
        if i < 0 or i >= self.count:
            raise IndexError(i)
        v, _, _ = self._decode(self.layout, self.data, i * self.size, 0)
        return v


def collate(samples):
    """Stacks samples along a new leading (batch) axis, leaf by leaf."""
    if isinstance(samples[0], tuple):
        return tuple(collate([s[k] for s in samples]) for k in range(len(samples[0])))
    return torch.stack(list(samples))


def _slice_tree(v, i):
    if isinstance(v, dict):
        return {k: _slice_tree(t, i) for k, t in v.items()}
    return v[i] if torch.is_tensor(v) else v


def _flatten_params(tree, module, prefix=""):
    """A Presk parameter tree as a state dict of `module`: a stacked
    sub-module (nn.ModuleList) splits the leading axis of its leaves."""
    out = {}
    for name, v in tree.items():
        sub = getattr(module, name, None) if module is not None else None
        key = prefix + name
        if isinstance(sub, torch.nn.ModuleList):
            for i, m in enumerate(sub):
                out.update(_flatten_params(_slice_tree(v, i), m, f"{key}.{i}."))
        elif isinstance(v, dict):
            out.update(_flatten_params(v, sub, key + "."))
        else:
            out[key] = v
    return out


def read_params(path, layout, model):
    """A `params M` .psk.d checkpoint of `presk train` as a state dict of
    `model` (the exported class of `M`). `layout` is the tree written by the
    export: a leaf is None, a module a dict of its fields in order, a
    `stack{L}(M)` is ["stack", layout of M] (its leaves carry a leading axis
    of length L, the length of the nn.ModuleList). Leaves are float64 in the
    file, in the order of the tree; their shapes are the model's."""
    with open(path, "rb") as f:
        if f.read(4) != b"PSKD":
            raise ValueError(f"{path}: not a .psk.d file")
        (version,) = struct.unpack("<H", f.read(2))
        if version != 1:
            raise ValueError(f"{path}: .psk.d version {version}, this reader knows version 1")
        (tlen,) = struct.unpack("<I", f.read(4))
        type_text = f.read(tlen).decode("utf-8")
        (count,) = struct.unpack("<Q", f.read(8))
        data = f.read()
    if not type_text.startswith("params ") or count != 1:
        raise ValueError(f"{path}: expected one sample of a `params M` type, found {count} of `{type_text}`")
    buf = np.frombuffer(data, dtype="<f8")
    pos = [0]
    dtype = next(model.parameters()).dtype

    def take(shape):
        n = int(np.prod(shape)) if shape else 1
        v = buf[pos[0] : pos[0] + n].reshape(shape).copy()
        pos[0] += n
        return torch.from_numpy(v).to(dtype)

    def read(lay, module, lead):
        if lay is None:
            return take(lead + list(module.shape))
        if isinstance(lay, list):
            return read(lay[1], module[0], lead + [len(module)])
        return {k: read(v, getattr(module, k), lead) for k, v in lay.items()}

    tree = read(layout, model, [])
    if pos[0] != len(buf):
        raise ValueError(f"{path}: {len(buf)} values, {pos[0]} consumed by the layout")
    return _flatten_params(tree, model)
"#;
