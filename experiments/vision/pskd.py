"""`.psk.d` files for the vision readers (plan 0.19.0 step 3, D224).

A `.psk.d` file (the manual's `data` chapter) is a header, the magic `PSKD`,
a version u16, the length u32 and text of a Presk type, a count u64, then
the samples back to back, little-endian: a real tensor as its `f64`
elements in row-major order (version 1), `idx[N]` as the smallest of u8,
u16, u32 and u64 that holds N − 1, a tuple leaf by leaf. A checkpoint is
one sample of `params M`, its leaves in the order `presk dump --stage elab`
lists the instance's tree.
"""

import array
import re
import struct
import subprocess
import sys

MAGIC = b"PSKD"


def leaves(presk, program, model, consts=()):
    """`[(path, shape)]` of `params model`, in storage order, from presk."""
    cmd = [presk, "dump", "--stage", "elab", program] + [a for c in consts for a in ("--const", c)]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.splitlines()
    try:
        start = out.index(f"{model}:")
    except ValueError:
        sys.exit(f"{program}: no instance `{model}` in `presk dump --stage elab`")
    res = []
    for line in out[start + 1:]:
        if not line.startswith("  "):
            break
        m = re.match(r"\s+(\S+) : ℝ\[(.*)\]$", line)
        if not m:
            sys.exit(f"not a real leaf: {line!r}")
        shape = [int(a.rpartition(":")[2]) for a in m.group(2).split(",") if a.strip()]
        res.append((m.group(1), shape))
    return res


def numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def header(ty, count):
    t = ty.encode()
    return MAGIC + struct.pack("<H", 1) + struct.pack("<I", len(t)) + t + struct.pack("<Q", count)


def write_params(path, model, layout, values):
    """One checkpoint of `params model`: `values[p]`, a flat sequence of
    floats, for every `(p, shape)` of `layout`, in its order."""
    with open(path, "wb") as f:
        f.write(header(f"params {model}", 1))
        for p, shape in layout:
            v = values[p]
            if len(v) != numel(shape):
                sys.exit(f"{p}: {len(v)} values, the shape {shape} holds {numel(shape)}")
            f.write(array.array("d", v).tobytes())


def read_params(path, layout):
    """The checkpoint at `path` as `{path: [floats]}` against `layout`."""
    raw = open(path, "rb").read()
    if raw[:4] != MAGIC or int.from_bytes(raw[4:6], "little") != 1:
        sys.exit(f"{path}: not a version 1 .psk.d file")
    n = int.from_bytes(raw[6:10], "little")
    data = array.array("d")
    data.frombytes(raw[18 + n:])
    if sys.byteorder != "little":
        data.byteswap()
    out, k = {}, 0
    for p, shape in layout:
        c = numel(shape)
        out[p] = list(data[k:k + c])
        k += c
    if k != len(data):
        sys.exit(f"{path}: {len(data)} reals, the tree holds {k}")
    return out
