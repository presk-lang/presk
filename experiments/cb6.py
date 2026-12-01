#!/usr/bin/env python3
"""cb6.py — CB6 of plan 0.19.0 (presk D228), reported: ResNet-50's logits
solved at ε*(δ = 1 %) read off the exact margins of a calibration sample of
images (D118's method, D186's form), and the realization judged on held-out
images; and at MLPerf's δ beside it, 1 % of the reference's 76.46 % top-1
(0.7646 %, the user's choice of 2026-11-22), each realization's top-1 on the
held-out images against the labels. `experiments/cb6.sh` runs the stages; this script does the images,
the jobs' list, the margins, the gaps and the report.

    cb6.py images   --reference DIR --val VAL_DIR --out OUT [--from 1000] [--count 1000]
    cb6.py jobs     --out OUT --heldout S4/cb4 --count 1000 --cal-from 1000 --cal-count 1000
    cb6.py exact    --out OUT
    cb6.py eps      --out OUT [--deltas "1e-1 3e-2 1e-2 7.646e-3"] [--alpha 0.05]
    cb6.py measure  --out OUT --name NAME
    cb6.py report   --out OUT

- **images:** the calibration sample, the images after CB4's 1 000 in
  `val_map.txt` (D225's choice 2), preprocessed by the harness's own
  `pre_process_vgg` as CB4's were, 50 a file (`OUT/cal/imagesNNNNN.psk.d`).
  The held-out images are CB4's own files.
- **jobs:** one line per image, `INDEX FILE OFFSET`, for the exact runs.
- **exact:** each exact run's JSON (`exact/NNNNN.json`, `presk run
  --backend interp --bits 128 --json --digits 30`) as its logits in two
  doubles (`NNNNN.hilo`) and its decision: the exact top-1, the margin
  between the first two logits computed in decimal from the 30 digits, the
  largest |logit| (`exact.json`).
- **eps:** ε*(δ), half the (k+1)-th smallest margin of the calibration
  sample, k from the one-sided Clopper–Pearson bound at α (`margins.py`'s
  rule, D186's form); `margins.json`.
- **measure:** a realization's held-out logits (`run/NAME/NNNNN.npy`, a
  chunk of 50 each) against the exact ones: the largest |z − exact|, the
  decisions that differ from the exact top-1, #{m < 2g} over the
  held-out margins, and the top-1 against the labels (the class is the
  label plus 1), the exact decisions' beside it; `measure-NAME.json`.
- **report:** `report.md` and `report.json`, one solve per δ that has a
  directory `solve-δ` (δ as Python prints it: `solve-0.01`,
  `solve-0.007646`), realizations `solved-δ`; a solve of its own,
  `solve-TAG-δ` (`cb6.sh`'s TAG), is the realization `solved-TAG-δ`, and
  every solve is listed with its menu, its options and what it printed.
"""

import argparse
import glob
import json
import math
import os
import re
import sys
from decimal import Decimal, getcontext

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "vision"))
import margins as M  # noqa: E402

getcontext().prec = 60
CLASSES = 1001
CHUNK = 50


def images(a):
    import imagenet_to_pskd

    os.makedirs(os.path.join(a.out, "cal"), exist_ok=True)
    items = imagenet_to_pskd.val_map(a.val)
    for k in range(a.start, a.start + a.count, CHUNK):
        path = os.path.join(a.out, "cal", f"images{k:05d}.psk.d")
        if os.path.exists(path):
            continue
        chunk = items[k:min(k + CHUNK, a.start + a.count)]
        imagenet_to_pskd.write(path, imagenet_to_pskd.images(a.val, chunk, a.reference))
        print(f"{path}: {len(chunk)} images from {chunk[0][0]}")
    json.dump([{"index": i, "image": n, "label": l} for i, (n, l) in enumerate(items[:a.start + a.count])],
              open(os.path.join(a.out, "labels.json"), "w"))


def jobs(a):
    lines = []
    for i in range(a.count):
        lines.append(f"{i} {os.path.join(a.heldout, f'images{i // CHUNK * CHUNK:05d}.psk.d')} {i % CHUNK}")
    for i in range(a.cal_from, a.cal_from + a.cal_count):
        k = (i - a.cal_from) // CHUNK * CHUNK + a.cal_from
        lines.append(f"{i} {os.path.join(a.out, 'cal', f'images{k:05d}.psk.d')} {i - k}")
    open(os.path.join(a.out, "jobs.txt"), "w").write("\n".join(lines) + "\n")
    print(f"{len(lines)} exact runs: held-out 0–{a.count - 1}, calibration {a.cal_from}–{a.cal_from + a.cal_count - 1}")


def strings(d, out):
    if isinstance(d, list):
        for x in d:
            strings(x, out)
    else:
        out.append(d)


def exact(a):
    d = os.path.join(a.out, "exact")
    rows = {}
    old = os.path.join(a.out, "exact.json")
    if os.path.exists(old):
        rows = {int(k): v for k, v in json.load(open(old)).items()}
    for path in sorted(glob.glob(os.path.join(d, "[0-9]*.json"))):
        i = int(os.path.basename(path)[:-5])
        if i in rows and os.path.exists(os.path.join(d, f"{i:05d}.hilo")):
            continue
        s = []
        strings(json.load(open(path))["result"]["data"], s)
        if len(s) != CLASSES:
            sys.exit(f"{path}: {len(s)} logits")
        ys = [Decimal(x) for x in s]
        hi = [float(y) for y in ys]
        lo = [float(y - Decimal(h)) for y, h in zip(ys, hi)]
        np.array([hi, lo], dtype="<f8").T.tofile(os.path.join(d, f"{i:05d}.hilo"))
        # The exact top-1: the greatest index among equal maxima, as `argmax`.
        top = max(range(CLASSES), key=lambda c: (ys[c], c))
        second = max((y for c, y in enumerate(ys) if c != top))
        rows[i] = {"top": top, "margin": str(ys[top] - second), "ymax": float(max(abs(y) for y in ys))}
    json.dump({str(k): v for k, v in sorted(rows.items())}, open(old, "w"))
    print(f"{len(rows)} exact decisions")


def load_exact(out):
    return {int(k): v for k, v in json.load(open(os.path.join(out, "exact.json"))).items()}


def split(out, rows):
    cfg = json.load(open(os.path.join(out, "config.json")))
    held = [i for i in range(cfg["count"])]
    cal = [i for i in range(cfg["cal_from"], cfg["cal_from"] + cfg["cal_count"])]
    missing = [i for i in held + cal if i not in rows]
    if missing:
        sys.exit(f"{len(missing)} exact runs missing, the first {missing[:5]}")
    return held, cal


def eps(a):
    rows = load_exact(a.out)
    held, cal = split(a.out, rows)
    res = {"alpha": a.alpha}
    for name, idx in [("calibration", cal), ("heldout", held)]:
        sm = sorted(Decimal(rows[i]["margin"]) for i in idx)
        n = len(sm)
        part = {"images": n, "ties": sum(1 for m in sm if m == 0), "ymax": max(rows[i]["ymax"] for i in idx),
                "smallest": [float(m) for m in sm[:10]],
                "quantiles": {str(q): float(sm[min(n - 1, int(q * n))]) for q in (0.001, 0.01, 0.03, 0.1, 0.5)}, "eps": {}}
        for dl in (float(x) for x in a.deltas.split()):
            k = M.k_clopper_pearson(n, dl, a.alpha)
            part["eps"][str(dl)] = {"delta": dl, "allowed": math.floor(dl * n), "k_cp": k, "eps_cp": float(M.eps_star(sm, k)),
                                    "k_raw": math.floor(dl * n), "eps_raw": float(M.eps_star(sm, math.floor(dl * n)))}
        res[name] = part
    json.dump(res, open(os.path.join(a.out, "margins.json"), "w"), indent=1)
    c = res["calibration"]
    print(f"calibration: {c['images']} images, smallest margins {c['smallest'][:5]}")
    for e in c["eps"].values():
        print(f"  ε*({e['delta']:g}) = {e['eps_cp']:.4e} (k = {e['k_cp']} of {e['allowed']} allowed)")


def measure(a):
    rows = load_exact(a.out)
    held, _ = split(a.out, rows)
    d = os.path.join(a.out, "run", a.name)
    z = np.concatenate([np.load(os.path.join(d, f"{k:05d}.npy")) for k in range(0, len(held), CHUNK)])
    if z.shape != (len(held), CLASSES):
        sys.exit(f"{d}: {z.shape}")
    g, worst, flips = -1.0, None, []
    rel = 0.0
    for i in held:
        hl = np.fromfile(os.path.join(a.out, "exact", f"{i:05d}.hilo"), dtype="<f8").reshape(CLASSES, 2)
        e = np.abs((z[i] - hl[:, 0]) - hl[:, 1])
        gi = float(e.max()) if np.isfinite(e).all() else float("inf")
        if gi > g:
            g, worst = gi, i
        rel = max(rel, gi / rows[i]["ymax"])
        top = int(len(z[i]) - 1 - np.argmax(z[i][::-1]))
        if top != rows[i]["top"]:
            flips.append({"image": i, "exact": rows[i]["top"], "got": top, "margin": float(Decimal(rows[i]["margin"]))})
    margins = [Decimal(rows[i]["margin"]) for i in held]
    at_risk = sum(1 for m in margins if m < 2 * Decimal(g)) if math.isfinite(g) else len(held)
    labels = {r["index"]: r["label"] for r in json.load(open(os.path.join(a.out, "labels.json")))}
    tops = {i: int(len(z[i]) - 1 - np.argmax(z[i][::-1])) for i in held}
    top1 = sum(1 for i in held if tops[i] == labels[i] + 1) / len(held)
    exact_top1 = sum(1 for i in held if rows[i]["top"] == labels[i] + 1) / len(held)
    res = {"name": a.name, "images": len(held), "gap": g, "worst_image": worst, "relative": rel, "flips": flips,
           "at_risk": at_risk, "top1": top1, "exact_top1": exact_top1}
    json.dump(res, open(os.path.join(a.out, f"measure-{a.name}.json"), "w"), indent=1)
    print(f"{a.name}: gap {g:.4e} (image {worst}), relative {rel:.3e}, {len(flips)} decisions differ, #{{m < 2g}} = {at_risk}, "
          f"top-1 {top1:.3f} (exact {exact_top1:.3f})")


def solve_lines(path):
    """The bytes at rest and the traffic the solve printed."""
    r = {}
    for line in open(path):
        m = re.match(r"\s+parameters\s.*?: (\S+) bytes at rest against (\S+) in f64", line)
        if m:
            r["rest"], r["rest_f64"] = float(m.group(1)), float(m.group(2))
        m = re.match(r"\s+cost\s+(\S+) against (\S+) all-f64", line)
        if m:
            r["traffic"], r["traffic_f64"] = float(m.group(1)), float(m.group(2))
        m = re.match(r"\s+measured\s+(\S+) against the exact reference, after (\d+) widening", line)
        if m:
            r["measured"], r["rounds"] = float(m.group(1)), int(m.group(2))
        m = re.match(r"\s+sites\s+(\d+) narrowable, (\d+) assigned away from f64", line)
        if m:
            r["sites"], r["sites_away"] = int(m.group(1)), int(m.group(2))
        # "35 offered of 108, 35 stored away", or "108 offered, 108 stored away" when every one is offered
        m = re.match(r"\s+parameters\s+(\d+) offered(?: of (\d+))?, (\d+) stored away from f64 ?(\([^)]*\))?", line)
        if m:
            r["params_offered"], r["params_away"] = int(m.group(1)), int(m.group(3))
            r["params"] = int(m.group(2) or m.group(1))
            r["params_types"] = (m.group(4) or "").strip("()")
    t = os.path.join(os.path.dirname(path), "solve.time")
    if os.path.exists(t):
        for line in open(t):
            if "Command being timed" in line:
                m = re.search(r"--menu (\S+)", line)
                r["menu"] = m.group(1) if m else None
                m = re.search(r"--min-gain (\S+)", line)
                r["min_gain"] = m.group(1) if m else None
            m = re.match(r"\s+Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)", line)
            if m:
                r["elapsed"] = m.group(1)
    return r


def report(a):
    mj = json.load(open(os.path.join(a.out, "margins.json")))
    cfg = json.load(open(os.path.join(a.out, "config.json")))
    c, h = mj["calibration"], mj["heldout"]
    solves = [k for k in c["eps"] if os.path.isdir(os.path.join(a.out, f"solve-{k}"))]
    L = ["# CB6: ResNet-50's logits solved at ε*(δ) from the exact margins\n",
         f"Calibration sample: images {cfg['cal_from']}–{cfg['cal_from'] + cfg['cal_count'] - 1} of `val_map.txt`, "
         f"held-out: images 0–{cfg['count'] - 1} (CB4's), each through the exact reference at 128 bits. "
         "δ = 1 % is CB6's; δ = 0.7646 % is MLPerf's rule, 1 % of the reference's 76.46 % top-1: at most δ of "
         "the decisions changed moves the top-1 by at most δ.\n",
         "## The exact margins\n",
         "| sample | images | ties | smallest margin | 1 % quantile | median | largest |logit| |", "|---|---|---|---|---|---|---|",
         f"| calibration | {c['images']} | {c['ties']} | {c['smallest'][0]:.4e} | {c['quantiles']['0.01']:.4e} | {c['quantiles']['0.5']:.4e} | {c['ymax']:.4g} |",
         f"| held-out | {h['images']} | {h['ties']} | {h['smallest'][0]:.4e} | {h['quantiles']['0.01']:.4e} | {h['quantiles']['0.5']:.4e} | {h['ymax']:.4g} |",
         "", "| δ | allowed | k (Clopper–Pearson, α = %g) | ε*(δ) | raw (k = δ·N) |" % mj["alpha"], "|---|---|---|---|---|"]
    for x in c["eps"].values():
        L.append(f"| {x['delta']:g} | {x['allowed']} | {x['k_cp']} | {x['eps_cp']:.4e} | {x['eps_raw']:.4e} |")
    L += ["", "Solved at " + ", ".join(f"ε*({float(k):g}) = {c['eps'][k]['eps_cp']:.4e}" for k in solves) + ".\n",
          "## On the held-out images\n",
          "| realization | bytes at rest | traffic | gap | relative | " + " | ".join(f"gap / ε*({float(k):g})" for k in solves)
          + " | decisions changed | #{m < 2g} | top-1 | exact top-1 |",
          "|---|---|---|---|---|" + "---|" * len(solves) + "---|---|---|---|"]
    sls = {os.path.basename(d)[len("solve-"):]: solve_lines(os.path.join(d, "solve.txt"))
           for d in sorted(glob.glob(os.path.join(a.out, "solve-*")))
           if os.path.exists(os.path.join(d, "solve.txt"))}
    any_sl = next((sls[k] for k in solves if k in sls), {})
    rows = []
    for p in sorted(glob.glob(os.path.join(a.out, "measure-*.json"))):
        r = json.load(open(p))
        if r["name"].startswith("solved-"):
            sl = sls.get(r["name"][len("solved-"):], {})
            rest, traffic = sl.get("rest"), sl.get("traffic")
        elif r["name"] == "f32":
            rest, traffic = (any_sl.get("rest_f64", 0) / 2 or None), (any_sl.get("traffic_f64", 0) / 2 or None)
        elif r["name"] == "f64":
            rest, traffic = any_sl.get("rest_f64"), any_sl.get("traffic_f64")
        else:
            rest = traffic = None
        r["rest"], r["traffic"] = rest, traffic
        rows.append(r)
        fmt = lambda x: f"{x:.4e}" if x else "–"
        ratios = " | ".join(f"{r['gap'] / c['eps'][k]['eps_cp']:.3g}" for k in solves)
        L.append(f"| {r['name']} | {fmt(rest)} | {fmt(traffic)} | {r['gap']:.4e} | {r['relative']:.3e} | {ratios} | "
                 f"{len(r['flips'])} | {r['at_risk']} | {r.get('top1', float('nan')):.3f} | {r.get('exact_top1', float('nan')):.3f} |")
    L += ["", "## The solves\n",
          "| solve | menu | rule 2 (`--min-gain`) | parameters away from f64 | sites away from f64 | measured on the sample | widening rounds | traffic | time |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, sl in sls.items():
        mg = sl.get("min_gain")
        L.append(f"| solve-{k} | {sl.get('menu') or '–'} | {'off (0)' if mg is not None and float(mg) == 0 else (mg or 'on (1e-3)')} | "
                 f"{sl.get('params_away', '–')} of {sl.get('params_offered', '–')} offered, {sl.get('params', '–')} in all ({sl.get('params_types') or '–'}) | "
                 f"{sl.get('sites_away', '–')} of {sl.get('sites', '–')} | {sl.get('measured', float('nan')):.4e} | {sl.get('rounds', '–')} | "
                 f"{sl.get('traffic', float('nan')):.4e} | {sl.get('elapsed', '–')} |")
    json.dump({"margins": mj, "solves": sls, "rows": rows}, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("images")
    p.add_argument("--reference", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--from", dest="start", type=int, default=1000)
    p.add_argument("--count", type=int, default=1000)
    p = sub.add_parser("jobs")
    p.add_argument("--out", required=True)
    p.add_argument("--heldout", required=True)
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--cal-from", type=int, default=1000)
    p.add_argument("--cal-count", type=int, default=1000)
    for name in ("exact", "report"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
    p = sub.add_parser("eps")
    p.add_argument("--out", required=True)
    p.add_argument("--deltas", default="1e-1 3e-2 1e-2 7.646e-3")
    p.add_argument("--alpha", type=float, default=0.05)
    p = sub.add_parser("measure")
    p.add_argument("--out", required=True)
    p.add_argument("--name", required=True)
    a = ap.parse_args()
    if a.cmd == "jobs":
        json.dump({"count": a.count, "cal_from": a.cal_from, "cal_count": a.cal_count}, open(os.path.join(a.out, "config.json"), "w"))
    {"images": images, "jobs": jobs, "exact": exact, "eps": eps, "measure": measure, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
