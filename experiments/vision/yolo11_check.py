"""CB2 (b) and CB4's YOLO11-L row: `yolo11.psk` on Ultralytics' weights
against Ultralytics' own model (plan 0.19.0 §4, step 5, D226).

    yolo11_check.py weights --pt yolo11l.pt --out OUT
    yolo11_check.py cb2 --pt yolo11l.pt --coco COCO_DIR --out OUT [--count 8]
    yolo11_check.py cb4 --pt yolo11l.pt --coco COCO_DIR --out OUT [--count 100] [--jobs 4] [--batch 10]
                        [--presk target/release/presk] [--backend native]

Run in `.venv-yolo` (`make venv-yolo`), Ultralytics' environment of its
own: Ultralytics and its weights are AGPL-3.0, read here for the check and
never copied into presk. The network is not used (`YOLO_OFFLINE`, no
automatic installs).

- **weights:** the checkpoint's `state_dict` as `OUT/yolo11l.psk.d`, one
  sample of `params Yolo11` in presk's leaf order, each leaf from the
  tensor `torch_key` names (`torch_to_pskd.write`). Every tensor is read
  but each BatchNorm's `num_batches_tracked` and the DFL's fixed kernel,
  checked to be 0, 1, …, 15: the program's `positions(bin: 16)`.
- **The images:** MLPerf's COCO subset in `yolo_loadgen.py`'s order (the
  annotations' `images`, those in the folder), each letterboxed by the
  predictor `model.predict(…, conf=0.001)` sets up, as MLPerf calls it:
  the longer side to 640, the shorter padded to a multiple of 32, RGB in
  [0, 1]. The images of one shape are one `.psk.d` file, run with
  `--const HN=… --const WN=…`.
- **cb2:** the head's raw outputs (`Yolo11.apply`) and the decoded
  predictions (`detect`), presk in `f64` on `--backend`, against
  Ultralytics' model in double, its BatchNorm unfused, on the first
  `--count` images. CB2 (b) holds when on every image each scale's raw
  outputs are within 10⁻⁸ of their largest absolute value. Exits 1 when it
  fails.
- **cb4:** reported. presk's `detect` natively in `f32` against the model
  as MLPerf runs it (fused, `float32`) and in double: the detections after
  the predictor's own non-maximum suppression, as `(anchor, class)` pairs,
  those that differ with their scores and margins, and each run's
  mAP@0.5:0.95 on the images by `pycocotools`, MLPerf's metric.

Each writes `OUT/<cb>/report.json` and `report.md`.
"""

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time

os.environ["YOLO_OFFLINE"] = "1"
os.environ["YOLO_AUTOINSTALL"] = "false"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pskd  # noqa: E402
import torch_to_pskd  # noqa: E402

PROGRAM = "examples/coverage/yolo11.psk"
MODEL = "Yolo11"
BOUND = 1e-8
CONF = 0.001  # yolo_loadgen.py's `conf`
# yolo_loadgen.py's COCO_80_TO_91.
COCO_80_TO_91 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32,
                 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
                 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]
# presk's sub-modules of the head, as the Sequential indices of the checkpoint.
HEAD = {"c0": "0", "c1": "1", "dw0": "0.0", "pw0": "0.1", "dw1": "1.0", "pw1": "1.1", "out": "2"}
BN = {"weight": "weight", "bias": "bias", "mean": "running_mean", "var": "running_var"}


def torch_key(path):
    """The checkpoint's name of presk's leaf `path`: `l16.m0.m1.cv2.k` is
    `model.16.m.0.m.1.cv2.conv.weight`, `box0.out.b` `model.23.cv2.0.2.bias`."""
    *mods, leaf = path.split(".")
    out, plain = [], False
    for t in mods:
        if m := re.fullmatch(r"l(\d+)", t):
            out += ["model", m.group(1)]
        elif m := re.fullmatch(r"(box|cls)(\d)", t):
            out += ["model", "23", "cv2" if m.group(1) == "box" else "cv3", m.group(2)]
        elif m := re.fullmatch(r"(m|ffn)(\d)", t):
            out += [m.group(1), m.group(2)]
        elif t in HEAD:
            out.append(HEAD[t])
            plain = t == "out"
        else:
            out.append(t)
    if mods and mods[-1] == "bn":
        out.append(BN[leaf])
    elif plain:
        out.append({"k": "weight", "b": "bias"}[leaf])
    else:
        out += ["conv", "weight"] if leaf == "k" else [leaf]
    return ".".join(out)


def load(pt):
    from ultralytics import YOLO

    return YOLO(pt)


def weights(a):
    """`OUT/yolo11l.psk.d`, converted from the checkpoint once."""
    path = os.path.join(a.out, "yolo11l.psk.d")
    if os.path.exists(path):
        return path
    import torch

    os.makedirs(a.out, exist_ok=True)
    state = load(a.pt).model.state_dict()
    layout = pskd.leaves(a.presk, PROGRAM, MODEL)
    mapping = {p: torch_key(p) for p, _ in layout}
    used = set(mapping.values())
    if len(used) != len(mapping):
        sys.exit("two leaves map to one tensor")
    left = sorted(k for k in state if k not in used and not k.endswith("num_batches_tracked"))
    dfl = "model.23.dfl.conv.weight"
    if left != [dfl]:
        sys.exit(f"tensors no leaf reads: {left}")
    if not torch.equal(state[dfl].flatten().double(), torch.arange(16, dtype=torch.float64)):
        sys.exit("the DFL's kernel is not 0, 1, ..., 15")
    torch_to_pskd.write(path, MODEL, layout, state, mapping)
    n = sum(pskd.numel(s) for _, s in layout)
    json.dump({"leaves": len(layout), "reals": n, "map": mapping}, open(os.path.join(a.out, "yolo11l-map.json"), "w"), indent=0)
    print(f"{path}: {len(layout)} leaves, {n} reals", file=sys.stderr)
    return path


def coco_images(coco, count):
    """`[(file, id)]`: the first `count` images in yolo_loadgen.py's order."""
    folder = os.path.join(coco, "val2017_safe")
    ann = json.load(open(os.path.join(folder, "annotations", "instances_val2017.json")))
    out = []
    for img in ann["images"]:
        p = os.path.join(folder, img["file_name"])
        if os.path.exists(p):
            out.append((p, img["id"]))
        if len(out) == count:
            break
    return out


class Images:
    """The predictor `model.predict(…, conf=0.001)` sets up, its letterbox
    and its non-maximum suppression, as MLPerf runs them."""

    def __init__(self, model, first):
        import cv2

        self.cv2 = cv2
        model.predict(cv2.imread(first), conf=CONF, verbose=False)
        self.p = model.predictor

    def tensor(self, path):
        """The image as the model reads it, `[1, 3, H, W]` `float32`, and the original."""
        im0 = self.cv2.imread(path)
        if im0 is None:
            sys.exit(f"{path}: OpenCV reads no image")
        return self.p.preprocess([im0]), im0

    def nms(self, y):
        """The kept `(anchor, class)` pairs and the rows `[x1 y1 x2 y2 conf cls]`."""
        from ultralytics.utils import nms

        args = self.p.args
        out, idx = nms.non_max_suppression(y, args.conf, args.iou, args.classes, args.agnostic_nms, max_det=args.max_det,
                                           nc=0, end2end=False, rotated=False, return_idxs=True)
        return out[0], idx[0]

    def boxes(self, y, im, im0):
        """The detections in the original image's pixels, as `Results.boxes`."""
        r = self.p.postprocess(y, im, [im0])[0].boxes
        return r.xyxy.double().numpy(), r.conf.double().numpy(), r.cls.int().numpy()


def groups(items, images):
    """The images by their letterboxed shape: `{(H, W): [(k, file, id, x)]}`."""
    out = {}
    for k, (path, iid) in enumerate(items):
        x, _ = images.tensor(path)
        out.setdefault(tuple(x.shape[2:]), []).append((k, path, iid, x))
    return out


def presk_run(a, ckpt, entry, shape, xs, realize, out, tag):
    """presk's result of `entry` on the images `xs` of one shape, `[n, C, A]`."""
    import numpy

    h, w = shape
    data = os.path.join(out, f"images-{tag}.psk.d")
    with open(data, "wb") as f:
        f.write(pskd.header(f"ℝ[3, {h}, {w}]", len(xs)))
        for x in xs:
            f.write(x.double().numpy().astype("<f8").tobytes())
    cmd = [a.presk, "run", PROGRAM, "--entry", entry, "--const", f"HN={h // 32}", "--const", f"WN={w // 32}",
           "--dim", f"B={len(xs)}", "--weights", ckpt, "--data", data, "--backend", a.backend, "--realize", realize,
           "--json", "--result-only", "--digits", "17"]
    t0 = time.perf_counter()
    run = subprocess.run(cmd, capture_output=True, text=True)
    s = time.perf_counter() - t0
    with open(os.path.join(out, f"presk-{entry.replace('.', '_')}-{tag}.log"), "w") as f:
        f.write(" ".join(cmd) + "\n" + run.stderr)
    if run.returncode != 0:
        sys.exit(f"presk run failed ({run.returncode}):\n{run.stderr}")
    res = numpy.array(json.loads(run.stdout)["result"]["data"], dtype=numpy.float64)
    if res.shape[0] != len(xs) or res.shape[2] != 21 * (h // 32) * (w // 32):
        sys.exit(f"presk's result is {res.shape}")
    return res, s


def scales(h, w):
    """The anchors' ranges of the three scales on a `h × w` image."""
    n3, n4, n5 = (h // 8) * (w // 8), (h // 16) * (w // 16), (h // 32) * (w // 32)
    return [("P3/8", 0, n3), ("P4/16", n3, n3 + n4), ("P5/32", n3 + n4, n3 + n4 + n5)]


def cb2(a):
    import numpy
    import torch

    out = os.path.join(a.out, "cb2")
    os.makedirs(out, exist_ok=True)
    ckpt = weights(a)
    model = load(a.pt)
    items = coco_images(a.coco, a.count)
    images = Images(model, items[0][0])
    net = load(a.pt).model.double().eval()  # unfused: the checkpoint's modules as they are
    rows, presk_s, torch_s = [], 0.0, 0.0
    for shape, group in sorted(groups(items, images).items()):
        tag = f"{shape[0]}x{shape[1]}"
        xs = [g[3] for g in group]
        raw, s1 = presk_run(a, ckpt, f"{MODEL}.apply", shape, xs, "f64", out, tag)
        det, s2 = presk_run(a, ckpt, "detect", shape, xs, "f64", out, tag)
        presk_s += s1 + s2
        t0 = time.perf_counter()
        with torch.no_grad():
            y, preds = net(torch.cat(xs).double())
        torch_s += time.perf_counter() - t0
        want_raw = torch.cat((preds["boxes"], preds["scores"]), 1).numpy()
        want_det = y.numpy()
        for j, (k, path, iid, _) in enumerate(group):
            r = {"image": os.path.basename(path), "id": iid, "shape": list(shape), "scales": []}
            for name, lo, hi in scales(*shape):
                g = float(numpy.abs(raw[j][:, lo:hi] - want_raw[j][:, lo:hi]).max())
                big = float(numpy.abs(want_raw[j][:, lo:hi]).max())
                r["scales"].append({"scale": name, "gap": g, "largest": big, "relative": g / big})
            g = float(numpy.abs(det[j] - want_det[j]).max())
            big = float(numpy.abs(want_det[j]).max())
            r["decoded"] = {"gap": g, "largest": big, "relative": g / big}
            r["relative"] = max(s["relative"] for s in r["scales"])
            rows.append((k, r))
    rows = [r for _, r in sorted(rows, key=lambda kr: kr[0])]
    worst = max(r["relative"] for r in rows)
    worst_det = max(r["decoded"]["relative"] for r in rows)
    holds = worst <= BOUND
    report = {"statement": "CB2 (b)", "bound": BOUND, "holds": holds, "worst": worst, "worst_decoded": worst_det,
              "images": len(rows), "backend": a.backend, "seconds": {"presk_run": presk_s, "pytorch": torch_s},
              "torch": torch.__version__, "ultralytics": __import__("ultralytics").__version__, "rows": rows}
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("# CB2 (b): YOLO11-L's raw head outputs, presk in f64 against Ultralytics' model in double\n\n")
        f.write(f"The first {len(rows)} images of MLPerf's COCO subset, letterboxed by the predictor, Ultralytics "
                f"{report['ultralytics']}, torch {torch.__version__}, presk on `{a.backend}`.\n\n")
        f.write(f"Worst gap of a scale's raw outputs, relative to their largest absolute value: {worst:.3e}, bound "
                f"{BOUND:g}: **{'holds' if holds else 'fails'}**. The decoded predictions: {worst_det:.3e}.\n\n")
        f.write("| image | shape | P3/8 | P4/16 | P5/32 | decoded |\n|---|---|---|---|---|---|\n")
        for r in rows:
            s = " | ".join(f"{x['relative']:.3e}" for x in r["scales"])
            f.write(f"| `{r['image']}` | {r['shape'][0]} × {r['shape'][1]} | {s} | {r['decoded']['relative']:.3e} |\n")
    print(f"CB2 (b): {len(rows)} images, worst relative gap {worst:.3e} (bound {BOUND:g}): {'holds' if holds else 'FAILS'}")
    return 0 if holds else 1


def coco_map(coco, ids, dets):
    """mAP@0.5:0.95 and @0.5 of `dets` (`[{image_id, category_id, bbox, score}]`) on the images `ids`."""
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(os.path.join(coco, "val2017_safe", "annotations", "instances_val2017.json"))
        dt = gt.loadRes(dets) if dets else None
        if dt is None:
            return 0.0, 0.0
        ev = COCOeval(gt, dt, iouType="bbox")
        ev.params.imgIds = ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return float(ev.stats[0]), float(ev.stats[1])


def cb4(a):
    import numpy
    import torch

    out = os.path.join(a.out, "cb4")
    os.makedirs(out, exist_ok=True)
    ckpt = weights(a)
    model = load(a.pt)
    items = coco_images(a.coco, a.count)
    images = Images(model, items[0][0])
    fused = images.p.model  # the predictor's: fused, float32
    net64 = load(a.pt).model.double().eval()
    by_shape = sorted(groups(items, images).items())

    jobs = [(shape, c, group[c:c + a.batch]) for shape, group in by_shape for c in range(0, len(group), a.batch)]

    def one(job):
        shape, c, chunk = job
        return shape, c, presk_run(a, ckpt, "detect", shape, [g[3] for g in chunk], "f32", out, f"{shape[0]}x{shape[1]}-{c:03d}")

    parts, presk_s = {}, 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for shape, c, (det, s) in ex.map(one, jobs):
            parts[(shape, c)] = det
            presk_s += s
    got = {shape: numpy.concatenate([parts[(shape, c)] for c in range(0, len(group), a.batch)]) for shape, group in by_shape}
    rows, differ, differ64 = [], [], []
    dets = {"presk_f32": [], "reference_f32": [], "reference_f64": []}
    total = {k: 0 for k in dets}
    gaps = []
    for shape, group in by_shape:
        for j, (k, path, iid, x) in enumerate(group):
            im0 = images.cv2.imread(path)
            with torch.no_grad():
                y32 = fused(x)
                y32 = y32[0] if isinstance(y32, (list, tuple)) else y32
                y64 = net64(x.double())[0]
            ys = {"presk_f32": torch.from_numpy(got[shape][j:j + 1].astype(numpy.float32)),
                  "reference_f32": y32.float(), "reference_f64": y64}
            kept = {}
            for key, y in ys.items():
                rows_k, idx = images.nms(y.clone())
                kept[key] = {(int(i), int(c)): float(s) for i, c, s in zip(idx.tolist(), rows_k[:, 5].tolist(), rows_k[:, 4].tolist())}
                total[key] += len(kept[key])
                xyxy, conf, cls = images.boxes(y.float() if key != "reference_f64" else y, x, im0)
                for b, s, c in zip(xyxy, conf, cls):
                    dets[key].append({"image_id": iid, "category_id": COCO_80_TO_91[int(c)],
                                      "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], "score": float(s)})
            y64n = y64[0].numpy()
            gaps.append(float(numpy.abs(got[shape][j] - y64n).max() / numpy.abs(y64n).max()))
            r = {"image": os.path.basename(path), "id": iid, "shape": list(shape),
                 "detections": {kk: len(v) for kk, v in kept.items()}}
            pa, ra = set(kept["presk_f32"]), set(kept["reference_f32"])
            diff = sorted(pa ^ ra)
            r["differ"] = len(diff)
            r["differ_f64"] = {"presk_f32": len(pa ^ set(kept["reference_f64"])),
                               "reference_f32": len(ra ^ set(kept["reference_f64"]))}
            def margins(anchor, c, kept_by):
                s64 = y64n[4:, anchor]
                order = numpy.argsort(-s64, kind="stable")
                return {"image": r["image"], "anchor": anchor, "class": c, "kept_by": kept_by,
                        "score_f64": float(s64[c]), "above_conf": float(s64[c] - CONF),
                        "class_margin_f64": float(s64[order[0]] - s64[order[1]]), "top_f64": int(order[0])}

            for anchor, c in diff:
                differ.append(margins(anchor, c, "presk_f32" if (anchor, c) in pa else "reference_f32"))
            p64 = set(kept["reference_f64"])
            for anchor, c in sorted(pa ^ p64):
                differ64.append(margins(anchor, c, "presk_f32" if (anchor, c) in pa else "reference_f64"))
            rows.append((k, r))
    rows = [r for _, r in sorted(rows, key=lambda kr: kr[0])]
    ids = [iid for _, iid in items]
    maps = {k: coco_map(a.coco, ids, v) for k, v in dets.items()}
    report = {"statement": "CB4 (YOLO11-L)", "images": len(rows), "conf": CONF, "iou": images.p.args.iou,
              "max_det": images.p.args.max_det, "detections": total,
              "differ": sum(r["differ"] for r in rows), "images_differing": sum(r["differ"] > 0 for r in rows),
              "differ_f64": {k: sum(r["differ_f64"][k] for r in rows) for k in ("presk_f32", "reference_f32")},
              "differ_rows": differ, "differ_f64_rows": differ64, "map": {k: {"map50_95": m[0], "map50": m[1]} for k, m in maps.items()},
              "gap_f32": {"largest": max(gaps), "median": float(numpy.median(gaps))},
              "seconds": {"presk_run": presk_s}, "jobs": a.jobs, "batch": a.batch, "shapes": len(by_shape),
              "torch": torch.__version__, "ultralytics": __import__("ultralytics").__version__, "rows": rows}
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("# CB4: YOLO11-L's detections, presk natively in f32 against the model as MLPerf runs it\n\n")
        f.write(f"The first {len(rows)} images of MLPerf's COCO subset ({len(by_shape)} letterboxed shapes), the "
                f"predictor's non-maximum suppression (conf {CONF}, IoU {images.p.args.iou}, at most "
                f"{images.p.args.max_det}), Ultralytics {report['ultralytics']}.\n\n")
        f.write(f"- detections kept: presk `f32` {total['presk_f32']}, the reference in `float32` (fused) "
                f"{total['reference_f32']}, in double {total['reference_f64']};\n")
        f.write(f"- `(anchor, class)` pairs kept by one `f32` run and not the other: **{report['differ']}**, on "
                f"{report['images_differing']} images; against double: presk {report['differ_f64']['presk_f32']}, "
                f"the reference {report['differ_f64']['reference_f32']};\n")
        f.write(f"- presk's `f32` predictions against double, relative to an image's largest: largest "
                f"{max(gaps):.3e}, median {numpy.median(gaps):.3e};\n")
        f.write("- mAP@0.5:0.95 (mAP@0.5) on these images: " + ", ".join(
            f"{k} {m[0]:.4f} ({m[1]:.4f})" for k, m in maps.items()) + ".\n\n")
        if differ:
            f.write("| image | anchor | class | kept by | score (double) | above conf | class margin (double) |\n"
                    "|---|---|---|---|---|---|---|\n")
            for d in differ:
                f.write(f"| `{d['image']}` | {d['anchor']} | {d['class']} | {d['kept_by']} | {d['score_f64']:.6g} | "
                        f"{d['above_conf']:.3e} | {d['class_margin_f64']:.3e} |\n")
        if differ64:
            f.write("\nAgainst double, the pairs presk's `f32` run keeps and double does not, or the other way:\n\n"
                    "| image | anchor | class | kept by | score (double) | above conf | class margin (double) |\n"
                    "|---|---|---|---|---|---|---|\n")
            for d in differ64:
                f.write(f"| `{d['image']}` | {d['anchor']} | {d['class']} | {d['kept_by']} | {d['score_f64']:.6g} | "
                        f"{d['above_conf']:.3e} | {d['class_margin_f64']:.3e} |\n")
    print(f"CB4 (YOLO11-L): {len(rows)} images, {report['differ']} detections differ; mAP " +
          ", ".join(f"{k} {m[0]:.4f}" for k, m in maps.items()))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["weights", "cb2", "cb4"])
    ap.add_argument("--pt", required=True)
    ap.add_argument("--coco")
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=10, help="cb4: images of one shape per presk run, at most")
    ap.add_argument("--presk", default="target/release/presk")
    ap.add_argument("--backend", default="native")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    if a.what == "weights":
        weights(a)
        return 0
    if a.count is None:
        a.count = 8 if a.what == "cb2" else 100
    return cb2(a) if a.what == "cb2" else cb4(a)


if __name__ == "__main__":
    sys.exit(main())
