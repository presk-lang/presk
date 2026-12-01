#!/usr/bin/env python3
"""bert_to_pskd.py — MLPerf's BERT-large SQuAD checkpoint, `model.pytorch`,
as the `.psk.d` parameter file of `examples/coverage/bert_squad.psk` (plan
0.19.0 step 6, presk D227).

    bert_to_pskd.py MODEL.pytorch -o OUT.psk.d [--program examples/coverage/bert_squad.psk]
        [--model BertSquad] [--seq 384] [--presk target/release/presk] [--encoding f32|f64]

Run in `.venv-hf`. The checkpoint is a PyTorch state dict, read by
`torch.load(weights_only=True)`, which builds tensors and nothing else from
the pickle. Its names are Hugging Face's `BertForQuestionAnswering`'s,
the ones the harness's reference implementation reads. The leaves are
presk's, in the order `presk dump --stage elab` lists them:
- each mapped to a tensor by its name, the layers stacked along a leading
  axis;
- a projection's `weight`, which a `Linear` stores as ℝ[out, in],
  transposed to presk's ℝ[in, out];
- the position table's first `--seq` rows, bert.psk's `pos : ℝ[T, D]` at
  T = `--seq`, the positions a feature of that length reads.

Every tensor of the checkpoint is a leaf's but the pooler's two, which the
span head does not read and the reference's loader drops. The numbers are
the checkpoint's own, `float32`, written in `f32` (a version 2 file) or
widened exactly to `f64` (version 1).
"""

import argparse
import re
import struct
import subprocess
import sys

import numpy as np

# presk's path -> (the checkpoint's name, {i} the layer; transposed).
MAP = {
    "bert.emb.tok": ("bert.embeddings.word_embeddings.weight", False),
    "bert.emb.pos": ("bert.embeddings.position_embeddings.weight", False),
    "bert.emb.seg": ("bert.embeddings.token_type_embeddings.weight", False),
    "bert.emb.ln.γ": ("bert.embeddings.LayerNorm.weight", False),
    "bert.emb.ln.β": ("bert.embeddings.LayerNorm.bias", False),
    "head.span.w": ("qa_outputs.weight", True),
    "head.span.b": ("qa_outputs.bias", False),
}
_LAYER = "bert.encoder.layer.{i}."
for ours, theirs in [("attn.wq", "attention.self.query"), ("attn.wk", "attention.self.key"),
                     ("attn.wv", "attention.self.value"), ("attn.wo", "attention.output.dense"),
                     ("up", "intermediate.dense"), ("down", "output.dense")]:
    MAP[f"bert.blocks.{ours}.w"] = (_LAYER + theirs + ".weight", True)
    MAP[f"bert.blocks.{ours}.b"] = (_LAYER + theirs + ".bias", False)
for ours, theirs in [("ln1", "attention.output.LayerNorm"), ("ln2", "output.LayerNorm")]:
    MAP[f"bert.blocks.{ours}.γ"] = (_LAYER + theirs + ".weight", False)
    MAP[f"bert.blocks.{ours}.β"] = (_LAYER + theirs + ".bias", False)
UNREAD = ("bert.pooler.",)


def presk_leaves(presk, program, model, seq):
    """The model's leaves `(path, shape)` in storage order, from presk, T = `seq`."""
    out = subprocess.run([presk, "dump", "--stage", "elab", program], check=True, capture_output=True, text=True).stdout
    lines = out.splitlines()
    try:
        start = lines.index(f"{model}:")
    except ValueError:
        raise SystemExit(f"{program}: no instance `{model}` in `presk dump --stage elab`")
    leaves = []
    for line in lines[start + 1:]:
        if not line.startswith("  "):
            break
        m = re.match(r"\s+(\S+) : ℝ\[(.*)\]$", line)
        if not m:
            raise SystemExit(f"not a real leaf: {line!r}")
        dims = [a.rpartition(":")[2].strip() for a in m.group(2).split(",") if a.strip()]
        leaves.append((m.group(1), [seq if d == "T" else int(d) for d in dims]))
    return leaves


def checkpoint(path):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    return {k: v.detach().numpy() for k, v in state.items()}


def leaf_array(ck, path, shape):
    if path not in MAP:
        raise SystemExit(f"no checkpoint tensor for presk's `{path}`")
    name, transpose = MAP[path]

    def one(i=None):
        key = name.format(i=i)
        if key not in ck:
            raise SystemExit(f"the checkpoint has no tensor `{key}`")
        t = ck[key]
        return t.T if transpose else t

    arr = np.stack([one(i) for i in range(shape[0])]) if "{i}" in name else one()
    if path == "bert.emb.pos":
        arr = arr[: shape[0]]
    if list(arr.shape) != list(shape):
        raise SystemExit(f"`{path}`: the checkpoint gives {list(arr.shape)}, the program {shape}")
    return arr


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--program", default="examples/coverage/bert_squad.psk")
    ap.add_argument("--model", default="BertSquad")
    ap.add_argument("--seq", type=int, default=384, help="T, the features' length (MLPerf's 384)")
    ap.add_argument("--presk", default="target/release/presk")
    ap.add_argument("--encoding", choices=["f32", "f64"], default="f32")
    a = ap.parse_args()

    leaves = presk_leaves(a.presk, a.program, a.model, a.seq)
    ck = checkpoint(a.checkpoint)
    used = set()
    for path, shape in leaves:
        name = MAP.get(path, ("", False))[0]
        used.update(name.format(i=i) for i in range(shape[0])) if "{i}" in name else used.add(name)
    left = sorted(k for k in set(ck) - used if not k.startswith(UNREAD))
    if left:
        raise SystemExit(f"tensors of the checkpoint no leaf reads: {left[:5]}{' …' if len(left) > 5 else ''}")
    ty = f"params {a.model}".encode()
    total = 0
    with open(a.out, "wb") as f:
        f.write(b"PSKD")
        f.write(struct.pack("<H", 2 if a.encoding == "f32" else 1))
        f.write(struct.pack("<I", len(ty)) + ty)
        f.write(struct.pack("<Q", 1))
        if a.encoding == "f32":
            f.write(struct.pack("<I", len(leaves)) + bytes([1] * len(leaves)))
        for path, shape in leaves:
            arr = leaf_array(ck, path, shape)
            if arr.dtype != np.float32:
                raise SystemExit(f"`{path}`: {arr.dtype}, not float32")
            out = arr.astype("<f4") if a.encoding == "f32" else arr.astype("<f8")
            f.write(np.ascontiguousarray(out).tobytes())
            total += arr.size
    print(f"{a.out}: {len(leaves)} leaves, {total} parameters in {a.encoding}, from {a.checkpoint}; "
          f"left out: {sorted(k for k in ck if k.startswith(UNREAD))}", file=sys.stderr)


if __name__ == "__main__":
    main()
