"""ImageNet validation images as a `.psk.d` of samples `ℝ[3, 224, 224]`.

    imagenet_to_pskd.py VAL_DIR OUT --reference DIR [--from I] [--count N] [--labels OUT.json]

VAL_DIR holds the validation set's 50 000 JPEG files and MLPerf's
`val_map.txt` (one `name label` per line, the label below 1 000). The
images `I` to `I + N − 1` of that list are read by OpenCV and preprocessed
by the reference's own `pre_process_vgg`, imported from DIR, the harness's
`inference/mlperf_resnet50/python` (its `dataset.py`): RGB, resized with
`INTER_AREA` so that the shorter side is 256 (224 / 0.875), cropped to
224 × 224 at the centre, the channel means (123.68, 116.78, 103.94)
subtracted, as `float32`, channels first. OUT holds the N images in that
order, one sample each, their `float32` values exact in binary64, which
`presk run --data` stacks under the entry's `batch` axis (plan 0.19.0 step
4, D225, `resnet50.psk`'s data). `--labels` writes the names
and labels as JSON; the model's class of a label is the label plus 1, its
class 0 being TensorFlow's background.

`images(...)` is the same in memory, what `resnet50_check.py` calls.
"""

import argparse
import importlib.util
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pskd  # noqa: E402

SIZE = 224


def val_map(val_dir):
    """`[(name, label)]` of `val_map.txt`, in its order."""
    out = []
    with open(os.path.join(val_dir, "val_map.txt")) as f:
        for line in f:
            name, label = line.split()
            out.append((name, int(label)))
    return out


def preprocess(reference):
    """The harness's `pre_process_vgg`, from its `dataset.py` under `reference`."""
    spec = importlib.util.spec_from_file_location("mlperf_dataset", os.path.join(reference, "dataset.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.pre_process_vgg


def images(val_dir, items, reference):
    """The preprocessed images of `items`, a `float32` array `[N, 3, 224, 224]`."""
    import cv2
    import numpy

    pre = preprocess(reference)
    out = numpy.empty((len(items), 3, SIZE, SIZE), dtype=numpy.float32)
    for i, (name, _) in enumerate(items):
        img = cv2.imread(os.path.join(val_dir, name))
        if img is None:
            sys.exit(f"{name}: OpenCV reads no image")
        out[i] = pre(img, dims=[SIZE, SIZE, 3], need_transpose=True)
    return out


def write(path, x):
    """The images of `x` (`[N, 3, 224, 224]`) in binary64, one sample each."""
    with open(path, "wb") as f:
        f.write(pskd.header(f"ℝ[3, {SIZE}, {SIZE}]", x.shape[0]))
        f.write(x.astype("<f8").tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("val_dir")
    ap.add_argument("out")
    ap.add_argument("--reference", required=True, help="the harness's inference/mlperf_resnet50/python")
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--count", type=int, default=16)
    ap.add_argument("--labels")
    a = ap.parse_args()
    items = val_map(a.val_dir)
    if not 0 <= a.start < a.start + a.count <= len(items):
        sys.exit(f"--from {a.start} --count {a.count}: val_map.txt lists {len(items)} images")
    items = items[a.start:a.start + a.count]
    write(a.out, images(a.val_dir, items, a.reference))
    if a.labels:
        json.dump([{"name": n, "label": y} for n, y in items], open(a.labels, "w"), indent=0)
    print(f"{a.out}: {len(items)} images from {a.start}", file=sys.stderr)


if __name__ == "__main__":
    main()
