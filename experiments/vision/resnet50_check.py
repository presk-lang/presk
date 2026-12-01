"""CB2 (a) and CB4's ResNet-50 row: `resnet50.psk` on MLPerf's weights
against the reference, `resnet50_native.py`.

    resnet50_check.py cb2 --reference DIR --onnx resnet50_v1.onnx --val VAL_DIR --out OUT
                      [--from 0] [--count 16] [--presk target/release/presk] [--backend native]
    resnet50_check.py cb4 --reference DIR --onnx resnet50_v1.onnx --val VAL_DIR --out OUT
                      [--from 0] [--count 1000] [--batch 50] [--jobs 4] [...]

Plan 0.19.0 §4, step 4 (D225). DIR is the harness's
`inference/mlperf_resnet50/python`, whose `resnet50_native.py` is the
reference: MLPerf's ONNX graph written in PyTorch's operators, its weights
loaded from the ONNX file by its own strict loader. The ONNX file is
converted once by `onnx_to_pskd.py --map resnet50` into
`OUT/resnet50_v1.psk.d`, and the images are preprocessed once by the
harness's `pre_process_vgg` (`imagenet_to_pskd.py`); PyTorch reads back the
same numbers presk reads.

- **cb2:** the logits of `ResNet50.apply`, presk in `f64` on `--backend`,
  against the reference in `float64`, on the images `--from` to `--from +
  --count − 1` of `val_map.txt`. CB2 (a) holds when, on every image, the
  largest gap of its 1 001 logits is at most 10⁻⁸ of its largest absolute
  logit. Exits 1 when it fails.
- **cb4:** reported, not a bound. presk natively in `f32` against the
  reference in `float32`, as MLPerf runs it, on `--count` images in batches
  of `--batch`, `--jobs` presk processes at a time: the top-1 decisions that
  differ, each with its margins (the gap between the first two logits) in
  both runs and in the reference in `float64`, and the top-1 accuracy of
  the three against the labels (the class is the label plus 1).

Each writes `OUT/<cb>/report.json` and `report.md`.
"""

import argparse
import concurrent.futures
import importlib.util
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import imagenet_to_pskd  # noqa: E402
import onnx_to_pskd  # noqa: E402
import pskd  # noqa: E402

PROGRAM = "examples/coverage/resnet50.psk"
MODEL = "ResNet50"
CLASSES = 1001
BOUND = 1e-8


def reference(path, onnx, dtype):
    """The harness's `ResNet50Native` on `onnx`'s weights, in `dtype`."""
    spec = importlib.util.spec_from_file_location("resnet50_native", os.path.join(path, "resnet50_native.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_native_resnet50(onnx, dtype=dtype)


def weights(a):
    """`OUT/resnet50_v1.psk.d`, converted from the ONNX file once."""
    path = os.path.join(a.out, "resnet50_v1.psk.d")
    if not os.path.exists(path):
        import onnx

        graph = onnx.load(a.onnx).graph
        mapping, attrs = onnx_to_pskd.resnet50_map()
        onnx_to_pskd.check_convs(graph, attrs)
        onnx_to_pskd.write(path, MODEL, pskd.leaves(a.presk, PROGRAM, MODEL), graph, mapping)
    return path


def numbers(d):
    if isinstance(d, list):
        return [v for x in d for v in numbers(x)]
    return [float(d)]


def presk_logits(a, ckpt, data, n, realize, log):
    """presk's `[n, 1001]` logits of the batch in `data`, as floats."""
    import numpy

    cmd = [a.presk, "run", PROGRAM, "--entry", f"{MODEL}.apply", "--dim", f"B={n}", "--weights", ckpt, "--data", data,
           "--backend", a.backend, "--realize", realize, "--json", "--result-only", "--digits", "17"]
    t0 = time.perf_counter()
    run = subprocess.run(cmd, capture_output=True, text=True)
    s = time.perf_counter() - t0
    with open(log, "w") as f:
        f.write(" ".join(cmd) + "\n" + run.stderr)
    if run.returncode != 0:
        sys.exit(f"presk run failed ({run.returncode}):\n{run.stderr}")
    return numpy.array(numbers(json.loads(run.stdout)["result"]["data"]), dtype=numpy.float64).reshape(n, CLASSES), s


def top2(row):
    """The first class and the gap between the two largest logits."""
    import numpy

    order = numpy.argsort(-row, kind="stable")
    return int(order[0]), float(row[order[0]] - row[order[1]])


def cb2(a):
    import numpy
    import torch

    out = os.path.join(a.out, "cb2")
    os.makedirs(out, exist_ok=True)
    ckpt = weights(a)
    items = imagenet_to_pskd.val_map(a.val)[a.start:a.start + a.count]
    x = imagenet_to_pskd.images(a.val, items, a.reference)
    data = os.path.join(out, "images.psk.d")
    imagenet_to_pskd.write(data, x)
    got, presk_s = presk_logits(a, ckpt, data, len(items), "f64", os.path.join(out, "presk-run.log"))
    model = reference(a.reference, a.onnx, torch.float64)
    t0 = time.perf_counter()
    with torch.no_grad():
        want = model.logits(torch.from_numpy(x.astype(numpy.float64))).numpy()
    torch_s = time.perf_counter() - t0
    rows = []
    for i, (name, label) in enumerate(items):
        gap = float(numpy.abs(got[i] - want[i]).max())
        big = float(numpy.abs(want[i]).max())
        c_got, m_got = top2(got[i])
        c_want, m_want = top2(want[i])
        rows.append({"image": name, "label": label, "gap": gap, "largest": big, "relative": gap / big,
                     "class": {"presk": c_got, "reference": c_want}, "margin": {"presk": m_got, "reference": m_want}})
    worst = max(r["relative"] for r in rows)
    holds = worst <= BOUND
    report = {"statement": "CB2 (a)", "bound": BOUND, "holds": holds, "worst": worst, "images": len(rows), "from": a.start,
              "backend": a.backend, "seconds": {"presk_run": presk_s, "pytorch": torch_s}, "torch": torch.__version__, "rows": rows}
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("# CB2 (a): ResNet-50's logits, presk in f64 against `resnet50_native.py` in float64\n\n")
        f.write(f"{len(rows)} ImageNet validation images from {a.start} of `val_map.txt`, MLPerf's weights, presk on `{a.backend}`, torch {torch.__version__}.\n\n")
        f.write(f"Worst gap, relative to the image's largest absolute logit: {worst:.3e}, bound {BOUND:g}: **{'holds' if holds else 'fails'}**.\n\n")
        f.write("| image | label | gap | largest logit | relative | class (presk, reference) | margin (presk, reference) |\n|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| `{r['image']}` | {r['label']} | {r['gap']:.3e} | {r['largest']:.6g} | {r['relative']:.3e} | "
                    f"{r['class']['presk']}, {r['class']['reference']} | {r['margin']['presk']:.6g}, {r['margin']['reference']:.6g} |\n")
    print(f"CB2 (a): {len(rows)} images, worst relative gap {worst:.3e} (bound {BOUND:g}): {'holds' if holds else 'FAILS'}")
    return 0 if holds else 1


def cb4(a):
    import numpy
    import torch

    out = os.path.join(a.out, "cb4")
    os.makedirs(out, exist_ok=True)
    ckpt = weights(a)
    items = imagenet_to_pskd.val_map(a.val)[a.start:a.start + a.count]
    chunks = [(k, items[k:k + a.batch]) for k in range(0, len(items), a.batch)]
    xs = {}
    for k, chunk in chunks:
        xs[k] = imagenet_to_pskd.images(a.val, chunk, a.reference)
        imagenet_to_pskd.write(os.path.join(out, f"images{k:05d}.psk.d"), xs[k])

    def one(job):
        k, chunk = job
        return k, presk_logits(a, ckpt, os.path.join(out, f"images{k:05d}.psk.d"), len(chunk), "f32", os.path.join(out, f"presk{k:05d}.log"))

    got, presk_s = {}, 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for k, (logits, s) in ex.map(one, chunks):
            got[k] = logits
            presk_s += s
    got = numpy.concatenate([got[k] for k, _ in chunks])
    x = numpy.concatenate([xs[k] for k, _ in chunks])
    want = {}
    for name, dtype in [("float32", torch.float32), ("float64", torch.float64)]:
        model = reference(a.reference, a.onnx, dtype)
        res = []
        with torch.no_grad():
            for k, chunk in chunks:
                res.append(model.logits(torch.from_numpy(xs[k].astype(numpy.float32 if dtype == torch.float32 else numpy.float64))).double().numpy())
        want[name] = numpy.concatenate(res)
    numpy.save(os.path.join(out, "presk_f32.npy"), got)
    numpy.save(os.path.join(out, "reference_f32.npy"), want["float32"])
    numpy.save(os.path.join(out, "reference_f64.npy"), want["float64"])
    rows, differ, right = [], [], {"presk_f32": 0, "reference_f32": 0, "reference_f64": 0}
    for i, (name, label) in enumerate(items):
        c = {}
        m = {}
        for key, arr in [("presk_f32", got), ("reference_f32", want["float32"]), ("reference_f64", want["float64"])]:
            c[key], m[key] = top2(arr[i])
            right[key] += c[key] == label + 1
        row = {"image": name, "label": label, "class": c, "margin": m}
        rows.append(row)
        if c["presk_f32"] != c["reference_f32"]:
            differ.append(row)
    gaps = [float(numpy.abs(got[i] - want["float32"][i]).max() / numpy.abs(want["float64"][i]).max()) for i in range(len(items))]
    report = {"statement": "CB4 (ResNet-50)", "images": len(items), "from": a.start, "batch": a.batch,
              "differ": len(differ), "differ_rows": differ,
              "presk_vs_f64": sum(r["class"]["presk_f32"] != r["class"]["reference_f64"] for r in rows),
              "reference_f32_vs_f64": sum(r["class"]["reference_f32"] != r["class"]["reference_f64"] for r in rows),
              "top1": {k: v / len(items) for k, v in right.items()},
              "gap_f32": {"largest": max(gaps), "median": float(numpy.median(gaps))},
              "smallest_margin_f64": min(r["margin"]["reference_f64"] for r in rows),
              "seconds": {"presk_run_sum": presk_s}, "torch": torch.__version__, "torch_threads": torch.get_num_threads(), "rows": rows}
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("# CB4, ResNet-50: top-1 decisions, presk natively in f32 against `resnet50_native.py` in float32\n\n")
        f.write(f"{len(items)} ImageNet validation images from {a.start} of `val_map.txt`, MLPerf's weights, presk on `{a.backend}` in batches of {a.batch}, torch {torch.__version__}.\n\n")
        f.write(f"- Decisions that differ: **{len(differ)}** of {len(items)}; presk against the reference in float64: {report['presk_vs_f64']}; the reference in float32 against float64: {report['reference_f32_vs_f64']}.\n")
        f.write(f"- Top-1 against the labels: presk f32 {report['top1']['presk_f32']:.3f}, reference float32 {report['top1']['reference_f32']:.3f}, reference float64 {report['top1']['reference_f64']:.3f}.\n")
        f.write(f"- The logits' gap, presk f32 to the reference float32, relative to the image's largest float64 logit: largest {max(gaps):.3e}, median {report['gap_f32']['median']:.3e}.\n")
        f.write(f"- The smallest float64 margin among the images: {report['smallest_margin_f64']:.3e}.\n\n")
        if differ:
            f.write("| image | label | class (presk, ref f32, ref f64) | margin (presk, ref f32, ref f64) |\n|---|---|---|---|\n")
            for r in differ:
                c, m = r["class"], r["margin"]
                f.write(f"| `{r['image']}` | {r['label']} | {c['presk_f32']}, {c['reference_f32']}, {c['reference_f64']} | "
                        f"{m['presk_f32']:.3e}, {m['reference_f32']:.3e}, {m['reference_f64']:.3e} |\n")
    print(f"CB4 (ResNet-50): {len(differ)} of {len(items)} top-1 decisions differ; top-1 presk {report['top1']['presk_f32']:.3f}, "
          f"reference f32 {report['top1']['reference_f32']:.3f}, f64 {report['top1']['reference_f64']:.3f}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["cb2", "cb4"])
    ap.add_argument("--reference", required=True, help="the harness's inference/mlperf_resnet50/python")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--val", required=True, help="the validation images with val_map.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--count", type=int)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--presk", default="target/release/presk")
    ap.add_argument("--backend", default="native")
    a = ap.parse_args()
    if a.count is None:
        a.count = 16 if a.what == "cb2" else 1000
    os.makedirs(a.out, exist_ok=True)
    sys.exit(cb2(a) if a.what == "cb2" else cb4(a))


if __name__ == "__main__":
    main()
