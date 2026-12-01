"""CIFAR-10 images as a `.psk.d` of samples `(ℝ[3, 32, 32], idx[10])`.

    cifar_to_pskd.py DIR OUT [--split train|test] [--from I] [--count N]

DIR is the extracted `cifar-10-batches-py` of the dataset's Python
version: the training split is `data_batch_1` to `data_batch_5` in order,
50 000 images, the test split `test_batch`, 10 000. Each image is its three
planes of 32 × 32 bytes, read as `p / 255`, then normalized by the channel's
mean and standard deviation, the reference's validation transform
(`ToTensor` and `Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994,
0.2010))`), in binary64; its label an index below 10 (plan 0.19.0 step 3,
D224, `resnet20.psk`'s data).

The batches are Python pickles: they are unpickled by an unpickler that
admits numpy's array reconstruction alone, so that a file that names any
other object stops the reading instead of running it.
"""

import argparse
import array
import os
import pickle
import struct
import sys

import numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pskd  # noqa: E402

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


class Arrays(pickle.Unpickler):
    """An unpickler of dicts, lists, bytes and numpy arrays, and nothing else."""

    def find_class(self, module, name):
        if (module, name) in {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct")}:
            core = getattr(numpy, "_core", None) or numpy.core
            return core.multiarray._reconstruct
        if (module, name) == ("numpy", "ndarray"):
            return numpy.ndarray
        if (module, name) == ("numpy", "dtype"):
            return numpy.dtype
        raise pickle.UnpicklingError(f"the batch names `{module}.{name}`, which this reader does not admit")


def batch(path):
    with open(path, "rb") as f:
        d = Arrays(f, encoding="bytes").load()
    data, labels = d[b"data"], d[b"labels"]
    if data.dtype != numpy.uint8 or data.shape[1:] != (3072,) or len(labels) != data.shape[0]:
        sys.exit(f"{path}: not a CIFAR-10 batch ({data.dtype}, {data.shape}, {len(labels)} labels)")
    return data, labels


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dir")
    ap.add_argument("out")
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--count", type=int, default=None)
    a = ap.parse_args()
    names = [f"data_batch_{i}" for i in range(1, 6)] if a.split == "train" else ["test_batch"]
    parts = [batch(os.path.join(a.dir, n)) for n in names]
    data = numpy.concatenate([p[0] for p in parts])
    labels = [y for p in parts for y in p[1]]
    end = len(labels) if a.count is None else a.start + a.count
    if not 0 <= a.start < end <= len(labels):
        sys.exit(f"--from {a.start} --count {a.count}: the {a.split} split holds {len(labels)} images")
    with open(a.out, "wb") as f:
        f.write(pskd.header("(ℝ[3, 32, 32], idx[10])", end - a.start))
        for i in range(a.start, end):
            px = data[i]
            x = [(int(px[c * 1024 + j]) / 255.0 - MEAN[c]) / STD[c] for c in range(3) for j in range(1024)]
            f.write(array.array("d", x).tobytes())
            f.write(struct.pack("<B", labels[i]))
    print(f"{a.out}: {end - a.start} images of the {a.split} split from {a.start}", file=sys.stderr)


if __name__ == "__main__":
    main()
