#!/usr/bin/env python3
"""cb5.py — CB5 of plan 0.19.0 (presk D228): one input of each core
benchmark through the exact reference, the f64 run's gap under its static
bound. `experiments/cb5.sh` runs the rows; this script checks the parts'
checkpoints, writes Whisper's decoder input, measures a row's gap and writes
the report.

    cb5.py parts   --out OUT --s5 S5 --s6 S6
    cb5.py context --out OUT --utterance UTT.psk.d --states ENCODER/exact.json
    cb5.py gap     --row OUT/ROW
    cb5.py report  --out OUT

- **parts:** Whisper's encoder and decoder checkpoints are, byte for byte,
  the whole model's two halves (S5's `whisper-large-v3.psk.d`), and Llama's
  block 0 the whole model's layer 0 of each stacked leaf (S6's
  `llama-3.1-8b.psk.d`); it also writes block 0's input, prompt 0's 422
  token rows of the table, `bf16` widened exactly.
- **context:** the decoder's input, `(Tokens, Enc)`: the window's transcript
  from its utterance file and the encoder's exact states, each rounded to
  the nearest `f64`.
- **gap:** the largest |f64 − exact| over the row's output, the exact result
  read as two doubles (its 17 digits' nearest and the rest), against the
  bounds `presk check --precision` printed; CB5 holds on the row when the
  gap is at most the default rule's (`cond`) bound. Writes `ROW/gap.json`.
- **report:** `OUT/report.md` and `OUT/report.json` from the rows' files.
"""

import argparse
import decimal
import glob
import json
import mmap
import os
import re
import struct
import sys

import numpy as np

ROWS = ["resnet50", "yolo11", "bert", "llama31-block", "whisper-encoder", "whisper-decoder"]
WHAT = {
    "resnet50": "ResNet-50's logits, the first image of `val_map.txt`",
    "yolo11": "YOLO11-L's three raw head outputs, 000000397133.jpg at 448×640",
    "bert": "BERT-large's start and end logits, the dev set's first feature",
    "llama31-block": "Llama 3.1 8B's block 0, CNN/DailyMail prompt 0's 422 token rows",
    "whisper-encoder": "Whisper Large v3's encoder states, LibriSpeech window 0",
    "whisper-decoder": "Whisper Large v3's decoder logits, window 0's 87 tokens against the encoder's exact states",
}


def open_pskd(path):
    """`(map, type, encodings, offset of the first sample)` of a `.psk.d`."""
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if m[:4] != b"PSKD":
        sys.exit(f"{path}: not a .psk.d file")
    ver, = struct.unpack_from("<H", m, 4)
    n, = struct.unpack_from("<I", m, 6)
    ty = m[10:10 + n].decode()
    o = 10 + n + 8
    enc = None
    if ver >= 2:
        k, = struct.unpack_from("<I", m, o)
        o += 4
        enc = list(m[o:o + k])
        o += k
    return m, ty, enc, o


def write_pskd(path, ty, payload):
    t = ty.encode()
    with open(path, "wb") as f:
        f.write(b"PSKD" + struct.pack("<H", 1) + struct.pack("<I", len(t)) + t + struct.pack("<Q", 1) + payload)


def parts(a):
    w, _, we, wo = open_pskd(os.path.join(a.s5, "whisper", "whisper-large-v3.psk.d"))
    e, _, ee, eo = open_pskd(os.path.join(a.out, "whisper-encoder.psk.d"))
    d, _, de, do = open_pskd(os.path.join(a.out, "whisper-decoder.psk.d"))
    ne, nd = len(e) - eo, len(d) - do
    if we != ee + de or len(w) - wo != ne + nd or w[wo:wo + ne] != e[eo:] or w[wo + ne:] != d[do:]:
        sys.exit("Whisper's halves are not the whole model's")
    print(f"whisper: the encoder's {ne} bytes and the decoder's {nd} are the whole model's")
    V, D, L = 128256, 4096, 32
    shapes = [(4096, 4096), (4096, 1024), (4096, 1024), (4096, 4096), (4096, 14336), (4096, 14336), (14336, 4096), (4096,), (4096,)]
    w, _, we, wo = open_pskd(os.path.join(a.s6, "llama31", "llama-3.1-8b.psk.d"))
    b, _, be, bo = open_pskd(os.path.join(a.out, "llama31-block0.psk.d"))
    if set(we) != {2} or set(be) != {2}:
        sys.exit("Llama's checkpoints are not bf16")
    # Llama31's leaves: tok, head, the blocks' nine stacked [32, ...], norm.
    o, p = wo + 2 * (2 * V * D), bo
    for shape in shapes:
        n = int(np.prod(shape))
        if w[o:o + 2 * n] != b[p:p + 2 * n]:
            sys.exit(f"block 0's leaf of shape {shape} is not the whole model's layer 0")
        o += 2 * n * L
        p += 2 * n
    if p != len(b) or o != len(w) - 2 * D:
        sys.exit("block 0's file is not the whole model's nine leaves")
    print(f"llama31: block 0's nine leaves, {(p - bo) // 2} parameters, are the whole model's layer 0")
    # Block 0's input: prompt 0's tokens (D227's file pads them to 448).
    T = 422
    m, ty, _, io = open_pskd(os.path.join(a.s6, "llama31", "cb2", "ids000.psk.d"))
    if ty != "idx[128256][batch: 1, seq: 448]":
        sys.exit(f"ids000.psk.d: {ty}")
    ids = np.frombuffer(m, dtype="<u4", count=448, offset=io)[:T]
    tok = np.frombuffer(w, dtype="<u2", count=V * D, offset=wo).reshape(V, D)
    x = (tok[ids].astype(np.uint32) << 16).view(np.float32).astype("<f8")
    write_pskd(os.path.join(a.out, "llama31-x0.psk.d"), f"ℝ[batch: 1, seq: {T}, model: {D}]", np.ascontiguousarray(x).tobytes())
    print(f"llama31-x0.psk.d: {T} tokens from {ids[:3].tolist()}…, |x| ≤ {np.abs(x).max():.4g}")


def strings(d, out):
    if isinstance(d, list):
        for x in d:
            strings(x, out)
    else:
        out.append(d)


def exact(path):
    """The exact result as two doubles a number, `hi + lo`: its decimal's
    nearest double and the rest's, and its shape."""
    r = json.load(open(path))["result"]
    s = []
    strings(r["data"], s)
    shape = [ax["len"] for ax in r["axes"]]
    hi = np.array([float(x) for x in s], dtype=np.float64)
    ctx = decimal.Context(prec=60)
    lo = np.array([float(ctx.subtract(decimal.Decimal(x), decimal.Decimal(float(h)))) for x, h in zip(s, hi)], dtype=np.float64)
    return hi.reshape(shape), lo.reshape(shape)


def f64(path):
    m, ty, _, o = open_pskd(path)
    shape = [int(a.rpartition(":")[2]) for a in re.match(r"ℝ\[(.*)\]$", ty).group(1).split(",")]
    return np.frombuffer(m, dtype="<f8", count=int(np.prod(shape)), offset=o).reshape(shape), ty


def context(a):
    m, ty, _, o = open_pskd(a.utterance)
    g = re.match(r"\(ℝ\[(\d+), (\d+)\], idx\[(\d+)\]\[(\d+)\]\)$", ty)
    if not g:
        sys.exit(f"{a.utterance}: {ty}")
    mel, frames, vocab, t = map(int, g.groups())
    ids = np.frombuffer(m, dtype="<u2", count=t, offset=o + 8 * mel * frames)
    hi, _ = exact(a.states)
    states = hi.reshape(hi.shape[-2], hi.shape[-1])
    out = os.path.join(a.out, "whisper-context0.psk.d")
    write_pskd(out, f"(idx[{vocab}][{t}], ℝ[{states.shape[0]}, {states.shape[1]}])", ids.astype("<u2").tobytes() + np.ascontiguousarray(states).astype("<f8").tobytes())
    print(f"{out}: {t} tokens from {ids[:3].tolist()}…, the encoder's exact states {list(states.shape)} rounded to f64")


def bounds(path):
    b = {}
    for line in open(path):
        m = re.match(r"\s+(bound|estimate)\s+(\w+)\s+(\S+)", line)
        if m:
            b[m.group(2)] = float(m.group(3))
        m = re.match(r"\s+magnitude\s+(\S+)", line)
        if m:
            b["magnitude"] = float(m.group(1))
    return b


def time_of(path):
    t = {}
    if os.path.exists(path):
        for line in open(path):
            if "Elapsed (wall clock)" in line:
                t["elapsed"] = line.rsplit(": ", 1)[1].strip()
            if "Maximum resident" in line:
                t["peak_kb"] = int(line.rsplit(": ", 1)[1])
    return t


def gap(a):
    hi, lo = exact(os.path.join(a.row, "exact.json"))
    got, ty = f64(os.path.join(a.row, "f64.psk.d"))
    if list(got.shape) != list(hi.shape):
        sys.exit(f"{a.row}: f64 {list(got.shape)} against exact {list(hi.shape)}")
    d = np.abs((got - hi) - lo)
    g = float(d.max()) if np.isfinite(d).all() else float("inf")
    big = float(np.abs(hi).max())
    b = bounds(os.path.join(a.row, "bound.txt"))
    res = {"row": os.path.basename(a.row), "type": ty, "elements": int(hi.size), "gap": g, "largest": big,
           "relative": g / big if big else None, "bounds": b, "holds": g <= b["cond"],
           "holds_normwise": g <= b["normwise"], "calibrate": time_of(os.path.join(a.row, "calibrate.time")),
           "f64": time_of(os.path.join(a.row, "f64.time"))}
    json.dump(res, open(os.path.join(a.row, "gap.json"), "w"), indent=1)
    print(f"{res['row']}: gap {g:.4e} ({res['relative']:.3e} of {big:.4g}); bound cond {b['cond']:.4e} "
          f"({b['cond'] / g if g else float('inf'):.3g}x), normwise {b['normwise']:.4e}, k {b['k']:.4e}: {'holds' if res['holds'] else 'FAILS'}")


def report(a):
    rows = [json.load(open(p)) for name in ROWS for p in glob.glob(os.path.join(a.out, name, "gap.json"))]
    json.dump(rows, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    L = ["# CB5: one input of each core benchmark through the exact reference\n",
         "Each row: the entry's envelope and exact result from one run of `presk calibrate --precision --bits 128 "
         "--result`; the f64 run natively; the bound by `presk check --precision --realize f64 --model all`. "
         "The gap is the largest |f64 − exact| over the output; CB5 holds on a row when it is at most the default "
         "rule's (`cond`) bound.\n",
         "| row | output | elements | largest | gap | relative | bound cond | normwise | k | rss (estimate) | cond / gap | exact run | peak | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b = r["bounds"]
        c = r["calibrate"]
        L.append(f"| {r['row']} | {WHAT[r['row']]} | {r['elements']} | {r['largest']:.4g} | {r['gap']:.3e} | {r['relative']:.2e} | "
                 f"{b['cond']:.3e} | {b['normwise']:.3e} | {b['k']:.3e} | {b['rss']:.3e} | {b['cond'] / r['gap'] if r['gap'] else float('inf'):.3g} | "
                 f"{c.get('elapsed', '')} | {c.get('peak_kb', 0) / 1e6:.1f} GB | {'holds' if r['holds'] else 'fails'} |")
    missing = [n for n in ROWS if not os.path.exists(os.path.join(a.out, n, "gap.json"))]
    if missing:
        L.append(f"\nNot run: {', '.join(missing)}.")
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parts")
    p.add_argument("--out", required=True)
    p.add_argument("--s5", required=True)
    p.add_argument("--s6", required=True)
    p = sub.add_parser("context")
    p.add_argument("--out", required=True)
    p.add_argument("--utterance", required=True)
    p.add_argument("--states", required=True)
    p = sub.add_parser("gap")
    p.add_argument("--row", required=True)
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"parts": parts, "context": context, "gap": gap, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
