"""CB7's PyTorch row: `resnet50_native.py`'s forward pass in eager mode, timed.

    resnet50_torch_time.py --reference DIR --onnx resnet50_v1.onnx --inputs INPUTS.psk.d
                           [--threads 10] [--warmup 1] [--repeat 7] [--logits OUT.npy]

The reference (DIR, the harness's `inference/mlperf_resnet50/python`) on
MLPerf's weights in `float32`, as MLPerf runs it: `ResNet50Native.logits`
under `torch.no_grad()`, PyTorch's own fused operators (`F.conv2d`,
`F.max_pool2d`), on the batch INPUTS holds, the input `presk export
--target c` synthesized for its program (`conformance/inputs.psk.d`), so
that every side of the row computes on the same numbers. `--threads`
threads (`torch.set_num_threads`), `--warmup` calls left out, then
`--repeat` calls timed one by one; prints the median and the fastest in ms,
as the other timing scripts do (plan 0.19.0 §4, CB7, step 4, D225).
"""

import argparse
import importlib.util
import os
import statistics
import sys
import time


def read_input(path):
    """The one sample of a `.psk.d` version 1 file of a real tensor `[N, 3, 224, 224]`, as float64."""
    import numpy

    raw = open(path, "rb").read()
    if raw[:4] != b"PSKD" or int.from_bytes(raw[4:6], "little") != 1:
        sys.exit(f"{path}: not a version 1 .psk.d file")
    n = int.from_bytes(raw[6:10], "little")
    ty = raw[10:10 + n].decode()
    count = int.from_bytes(raw[10 + n:18 + n], "little")
    data = numpy.frombuffer(raw[18 + n:], dtype="<f8")
    if count != 1 or data.size % (3 * 224 * 224):
        sys.exit(f"{path}: {count} samples of `{ty}`, {data.size} reals; one image batch expected")
    return data.reshape(-1, 3, 224, 224), ty


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--reference", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=7)
    ap.add_argument("--logits")
    a = ap.parse_args()
    import numpy
    import torch

    torch.set_num_threads(a.threads)
    spec = importlib.util.spec_from_file_location("resnet50_native", os.path.join(a.reference, "resnet50_native.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.build_native_resnet50(a.onnx, dtype=torch.float32)
    data, ty = read_input(a.inputs)
    x = torch.from_numpy(data.astype(numpy.float32))
    times = []
    with torch.no_grad():
        for _ in range(a.warmup):
            out = model.logits(x)
        for _ in range(a.repeat):
            t0 = time.perf_counter()
            out = model.logits(x)
            times.append(1e3 * (time.perf_counter() - t0))
    if a.logits:
        numpy.save(a.logits, out.numpy())
    print(f"pytorch forward: resnet50_native.py, torch {torch.__version__}, {torch.get_num_threads()} threads, float32, "
          f"batch {x.shape[0]} of `{ty}`, {a.repeat} calls after {a.warmup}, median {statistics.median(times):.3f} ms, best {min(times):.3f} ms")


if __name__ == "__main__":
    main()
