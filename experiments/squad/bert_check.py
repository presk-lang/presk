"""CB2 (d), CB3 (b) and CB4's BERT row: `bert_squad.psk` on MLPerf's
BERT-large SQuAD checkpoint against the harness's reference implementation
(plan 0.19.0 §4, step 6, D227).

    bert_check.py cb2 --reference DIR --bert BERT_DIR --dev dev-v1.1.json --out OUT [--count 16] [--threads 10]
    bert_check.py cb4 --reference DIR --bert BERT_DIR --dev dev-v1.1.json --out OUT [--count 100] [--batch 25] [--threads 10]
    bert_check.py cb3 --reference DIR --bert BERT_DIR --dev dev-v1.1.json --out OUT [--count 4]
                      [--presk target/release/presk] [--backend native]

Run in `.venv-hf`. DIR is the harness's `inference/mlperf_bert`, whose
`bert_native.py` is the reference: BERT-large for SQuAD written in PyTorch's
operators, MLPerf's `model.pytorch` loaded by its own strict loader. BERT_DIR
holds `model.pytorch` and `vocab.txt`, converted once by `bert_to_pskd.py`
into `OUT/bert-large-squad.psk.d`. The features are the harness's own
(`squad_to_pskd.py`), the first of its query sample library's order.

- **cb2:** `squad`'s start and end logits, presk in `f64` on `--backend`
  under the frozen profile's plan on `--threads` workers (a layout gives the
  same bits), against the reference in `float64`, on `--count` features.
  CB2 (d) holds when on every feature the largest gap of its 768 logits is
  at most 10⁻⁸ of their largest absolute value. Exits 1 when it fails.
- **cb4:** reported. Each feature's answer span as the harness's
  post-processing chooses it (`accuracy-squad.py`'s `write_predictions`
  within the feature: the 20 best starts and the 20 best ends, a span
  inside the document part where the feature holds the start's longest
  context, the end not before the start, at most 30 tokens, the largest sum
  of the two logits), from presk natively in `f32` under the plan, in
  batches of `--batch`, and from the reference in `float32`, as MLPerf runs
  it, and in `float64`: the spans that differ, each with the margin between
  the best span's score and the second's in `float64`.
- **cb3:** one step of the fine-tuning, `bert_squad.psk`'s `training run`
  (`squad_loss`, AdamW at its hyperparameters) by `presk train --steps 1` in
  `f64` from the checkpoint, on `--count` labeled features, against the
  reference under autograd in `float64` with `torch.optim.AdamW` at the
  same hyperparameters, its weight decay on every parameter as one group.
  CB3 (b) holds when every new parameter and both of AdamW's moments are
  within 10⁻⁸ of each tensor's largest absolute value. The position table
  is compared on its first 384 rows, the program's; the reference's last
  128, which no feature reads, are only decayed. Exits 1 when it fails.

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

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bert_to_pskd as b2p  # noqa: E402
import squad_to_pskd as s2p  # noqa: E402

PROGRAM = "examples/coverage/bert_squad.psk"
MODEL = "BertSquad"
BOUND = 1e-8
N_BEST, MAX_ANSWER = 20, 30  # accuracy-squad.py's write_predictions(…, 20, 30, …)
SEQ = s2p.MAX_SEQ
FROZEN = os.path.expanduser("~/presk-data/ra4-model-0.8.0/profile.json")
# bert_squad.psk's optimizer.
LR, BETAS, EPS, WD = 3e-5, (0.9, 0.999), 1e-8, 0.01


def reference(path, model, dtype):
    """The harness's `BertNativeForQuestionAnswering` on MLPerf's checkpoint, in `dtype`."""
    import torch

    spec = importlib.util.spec_from_file_location("bert_native", os.path.join(path, "bert_native.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_native_bert(config_path=os.path.join(path, "bert_config.json"), checkpoint=model,
                                 dtype=getattr(torch, dtype))


def inputs(feats):
    """The harness's model inputs: the ids, the 1/0 mask and the segment ids."""
    import torch

    ids = torch.tensor([f.input_ids for f in feats])
    mask = torch.tensor([f.input_mask for f in feats])
    seg = torch.tensor([f.segment_ids for f in feats])
    return ids, mask, seg


def presk_run(a, data, n, realize, log, plan=None):
    cmd = [a.presk, "run", PROGRAM, "--entry", "squad", "--dim", f"B={n}", "--dim", f"T={SEQ}", "--weights", a.ckpt,
           "--data", data, "--backend", a.backend, "--json", "--result-only", "--digits", "17"]
    cmd += ["--plan", f"@{plan}", "--threads", str(a.threads)] if plan else ["--realize", realize]
    t0 = time.perf_counter()
    run = subprocess.run(cmd, capture_output=True, text=True)
    s = time.perf_counter() - t0
    with open(log, "w") as f:
        f.write(" ".join(cmd) + "\n" + run.stderr)
    if run.returncode != 0:
        sys.exit(f"presk run failed ({run.returncode}): {log}\n{run.stderr[-2000:]}")
    return np.array(json.loads(run.stdout)["result"]["data"], dtype=np.float64), s


def make_plan(a, realize, n, out):
    """The frozen profile's plan for `squad` in `realize` at B = n."""
    path = os.path.join(out, f"plan-squad-{realize}-B{n}-T{SEQ}.json")
    if not os.path.exists(path):
        cmd = [a.presk, "plan", PROGRAM, "--entry", "squad", "--dim", f"B={n}", "--dim", f"T={SEQ}", "--realize", realize,
               "--profile", FROZEN, "--out", path]
        run = subprocess.run(cmd, capture_output=True, text=True)
        open(path + ".log", "w").write(" ".join(cmd) + "\n" + run.stdout + run.stderr)
        if run.returncode != 0:
            sys.exit(f"presk plan failed: {path}.log")
    return path


def write_features(a, feats, path, labeled=False):
    s2p.write(a.presk, path, [s2p.line(f, labeled) for f in feats], labeled)


def harness_features(a, labeled=False):
    return s2p.features(a.reference, os.path.join(a.bert, "vocab.txt"), a.dev, labeled)


def cb2(a):
    import torch

    out = os.path.join(a.out, "cb2")
    os.makedirs(out, exist_ok=True)
    _, feats = harness_features(a)
    feats = feats[:a.count]
    data = os.path.join(out, "features.psk.d")
    write_features(a, feats, data)
    plan = make_plan(a, "f64", len(feats), out) if a.threads else None
    got, presk_s = presk_run(a, data, len(feats), "f64", os.path.join(out, "presk.log"), plan)
    model = reference(a.reference, os.path.join(a.bert, "model.pytorch"), "float64")
    t0 = time.perf_counter()
    with torch.no_grad():
        start, end = model(*inputs(feats))
    torch_s = time.perf_counter() - t0
    want = np.stack([start.numpy(), end.numpy()], axis=-1)  # [batch, seq, ends]
    rows = []
    for k, f in enumerate(feats):
        g = float(np.abs(got[k] - want[k]).max())
        big = float(np.abs(want[k]).max())
        rows.append({"feature": f.unique_id, "tokens": len(f.tokens), "gap": g, "largest": big, "relative": g / big,
                     "argmax_same": bool((got[k].argmax(0) == want[k].argmax(0)).all())})
        print(f"{k}: {f.unique_id} relative gap {g / big:.3e}", file=sys.stderr, flush=True)
    worst = max(r["relative"] for r in rows)
    holds = worst <= BOUND
    report = {"statement": "CB2 (d)", "bound": BOUND, "holds": holds, "worst": worst, "features": len(rows), "backend": a.backend,
              "threads": a.threads, "seconds": {"presk_run": presk_s, "pytorch": torch_s}, "torch": torch.__version__, "rows": rows}
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("# CB2 (d): BERT-large's start and end logits, presk in f64 against the reference in float64\n\n")
        f.write(f"The first {len(rows)} features of the harness's dev set, torch {torch.__version__}, presk on `{a.backend}`"
                f"{f' under the frozen profile plan on {a.threads} workers' if a.threads else ''}.\n\n")
        f.write(f"Worst gap, relative to the feature's largest absolute logit: {worst:.3e}, bound {BOUND:g}: "
                f"**{'holds' if holds else 'fails'}**.\n\n")
        f.write("| feature | tokens | relative gap | argmax the same |\n|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['feature']} | {r['tokens']} | {r['relative']:.3e} | {'yes' if r['argmax_same'] else 'no'} |\n")
    print(f"CB2 (d): {len(rows)} features, worst relative gap {worst:.3e} (bound {BOUND:g}): {'holds' if holds else 'FAILS'}")
    return 0 if holds else 1


def best(logits, n):
    """The `n` best positions, as `_get_best_indexes` orders them (a stable sort, ties in position order)."""
    return [i for i, _ in sorted(enumerate(logits.tolist()), key=lambda x: x[1], reverse=True)[:n]]


def spans(f, start, end):
    """The feature's candidate spans `(score, start, end)` in the order the
    harness's post-processing ranks them, the chosen one first."""
    doc = set(f.token_to_orig_map)
    prelim = []
    for s in best(start, N_BEST):
        for e in best(end, N_BEST):
            if s >= len(f.tokens) or e >= len(f.tokens) or s not in doc or e not in doc:
                continue
            if not f.token_is_max_context.get(s, False) or e < s or e - s + 1 > MAX_ANSWER:
                continue
            prelim.append((float(start[s] + end[e]), s, e))
    return sorted(prelim, key=lambda x: x[0], reverse=True)


def cb4(a):
    import torch

    out = os.path.join(a.out, "cb4")
    os.makedirs(out, exist_ok=True)
    _, feats = harness_features(a)
    feats = feats[:a.count]
    chunks = [list(range(c, min(c + a.batch, len(feats)))) for c in range(0, len(feats), a.batch)]
    plans = {n: make_plan(a, "f32", n, out) for n in sorted({len(c) for c in chunks})} if a.threads else {}

    def one(chunk):
        data = os.path.join(out, f"features{chunk[0]:03d}.psk.d")
        write_features(a, [feats[k] for k in chunk], data)
        got, s = presk_run(a, data, len(chunk), "f32", os.path.join(out, f"presk{chunk[0]:03d}.log"), plans.get(len(chunk)))
        return chunk, got, s

    got, presk_s = {}, 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for chunk, res, s in ex.map(one, chunks):
            for j, k in enumerate(chunk):
                got[k] = res[j]
            presk_s += s
    want = {}
    for dtype in ("float32", "float64"):
        model = reference(a.reference, os.path.join(a.bert, "model.pytorch"), dtype)
        res = []
        with torch.no_grad():
            for c in range(0, len(feats), a.batch):
                st, en = model(*inputs(feats[c:c + a.batch]))
                res += [np.stack([x, y], axis=-1) for x, y in zip(st.double().numpy(), en.double().numpy())]
        want[dtype] = res
        del model
    counts = {"presk_vs_f32": 0, "presk_vs_f64": 0, "reference_f32_vs_f64": 0}
    differ, margins, none = [], [], 0
    for k, f in enumerate(feats):
        p, r32, r64 = (spans(f, x[:, 0], x[:, 1]) for x in (got[k], want["float32"][k], want["float64"][k]))
        if not r64:
            none += 1
        span = lambda c: tuple(c[0][1:]) if c else None  # noqa: E731
        m64 = r64[0][0] - r64[1][0] if len(r64) > 1 else float("inf")
        margins.append(m64)
        counts["presk_vs_f32"] += int(span(p) != span(r32))
        counts["presk_vs_f64"] += int(span(p) != span(r64))
        counts["reference_f32_vs_f64"] += int(span(r32) != span(r64))
        if span(p) != span(r32):
            differ.append({"feature": f.unique_id, "presk_f32": span(p), "reference_f32": span(r32), "reference_f64": span(r64),
                           "margin_f64": m64})
    finite = [m for m in margins if m != float("inf")]
    report = {"statement": "CB4 (BERT)", "features": len(feats), "differ": counts["presk_vs_f32"], "counts": counts,
              "differ_rows": differ, "no_span": none, "smallest_margin_f64": min(finite),
              "margin_f64_percentiles": {q: float(np.percentile(finite, q)) for q in (0, 1, 5, 50)}, "batch": a.batch,
              "jobs": a.jobs, "threads": a.threads, "seconds": {"presk_run": presk_s}, "torch": torch.__version__,
              "spans": [{"feature": f.unique_id, "presk_f32": list(spans(f, got[k][:, 0], got[k][:, 1])[0][1:]),
                         "margin_f64": margins[k]} for k, f in enumerate(feats)]}
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("# CB4: BERT-large's answer spans, presk natively in f32 against the reference in float32\n\n")
        f.write(f"The first {len(feats)} features of the harness's dev set, the span each feature's logits give under "
                f"the harness's post-processing (n-best {N_BEST}, at most {MAX_ANSWER} tokens), torch {torch.__version__}.\n\n")
        f.write(f"- spans that differ: presk `f32` against the reference `float32` **{counts['presk_vs_f32']}**, against "
                f"`float64` {counts['presk_vs_f64']}; the reference `float32` against `float64` {counts['reference_f32_vs_f64']};\n")
        f.write(f"- the smallest `float64` margin between the best span's score and the second's: {min(finite):.3e} "
                f"(1st percentile {report['margin_f64_percentiles'][1]:.3e}).\n\n")
        if differ:
            f.write("| feature | presk f32 | reference f32 | reference f64 | margin (f64) |\n|---|---|---|---|---|\n")
            for d in differ:
                f.write(f"| {d['feature']} | {d['presk_f32']} | {d['reference_f32']} | {d['reference_f64']} | {d['margin_f64']:.3e} |\n")
    print(f"CB4 (BERT): {len(feats)} features, {counts['presk_vs_f32']} spans differ")
    return 0


def read_tree(path, leaves):
    """A version 1 `.psk.d` parameter file as `{path: array}` against `leaves`."""
    raw = open(path, "rb").read()
    if raw[:4] != b"PSKD" or int.from_bytes(raw[4:6], "little") != 1:
        sys.exit(f"{path}: not a version 1 .psk.d file")
    n = int.from_bytes(raw[6:10], "little")
    data = np.frombuffer(raw[18 + n:], dtype="<f8")
    out, k = {}, 0
    for p, shape in leaves:
        c = int(np.prod(shape))
        out[p] = data[k:k + c].reshape(shape)
        k += c
    if k != data.size:
        sys.exit(f"{path}: {data.size} reals, the tree holds {k}")
    return out


def torch_leaf(tensors, path, shape):
    """presk's leaf `path` from the reference's tensors by name, as `bert_to_pskd.py` maps them."""
    name, transpose = b2p.MAP[path]

    def one(i=None):
        t = tensors[name.format(i=i)].detach().double().numpy()
        return t.T if transpose else t

    arr = np.stack([one(i) for i in range(shape[0])]) if "{i}" in name else one()
    return arr[:shape[0]] if path == "bert.emb.pos" else arr


def cb3(a):
    import torch
    import torch.nn.functional as F

    out = os.path.join(a.out, "cb3")
    os.makedirs(out, exist_ok=True)
    _, feats = harness_features(a, labeled=True)
    feats = feats[:a.count]
    data = os.path.join(out, "labeled.psk.d")
    write_features(a, feats, data, labeled=True)
    ckpt = os.path.join(out, "presk")
    cmd = [a.presk, "train", PROGRAM, "--data", data, "--weights", a.ckpt, "--steps", "1", "--optimizer-state", "--ckpt", ckpt,
           "--backend", a.backend, "--realize", "f64", "--json"]
    t0 = time.perf_counter()
    run = subprocess.run(cmd, capture_output=True, text=True)
    presk_s = time.perf_counter() - t0
    open(os.path.join(out, "presk.log"), "w").write(" ".join(cmd) + "\n" + run.stderr)
    if run.returncode != 0:
        sys.exit(f"presk train failed ({run.returncode}): {out}/presk.log\n{run.stderr[-2000:]}")
    log = json.loads(run.stdout)
    leaves = b2p.presk_leaves(a.presk, PROGRAM, MODEL, SEQ)
    trees = {name: read_tree(os.path.join(ckpt, f"final{sfx}.psk.d"), leaves)
             for name, sfx in [("parameters", ""), ("exp_avg", ".opt.0"), ("exp_avg_sq", ".opt.1")]}

    torch.set_default_dtype(torch.float64)
    model = reference(a.reference, os.path.join(a.bert, "model.pytorch"), "float64")
    named = dict(model.named_parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)
    ids, mask, seg = inputs(feats)
    sp = torch.tensor([f.start_position for f in feats])
    ep = torch.tensor([f.end_position for f in feats])
    t0 = time.perf_counter()
    start, end = model(ids, mask, seg)
    loss = (F.cross_entropy(start, sp) + F.cross_entropy(end, ep)) / 2
    opt.zero_grad()
    loss.backward()
    opt.step()
    torch_s = time.perf_counter() - t0
    state = {n: opt.state[p] for n, p in named.items()}
    want = {"parameters": named, "exp_avg": {n: s["exp_avg"] for n, s in state.items()},
            "exp_avg_sq": {n: s["exp_avg_sq"] for n, s in state.items()}}
    rows, worst = [], 0.0
    for tree in ("parameters", "exp_avg", "exp_avg_sq"):
        for p, shape in leaves:
            w = torch_leaf(want[tree], p, shape)
            g = trees[tree][p]
            gap = float(np.abs(g - w).max())
            big = float(np.abs(w).max())
            rel = gap / big if big else (0.0 if gap == 0 else float("inf"))
            rows.append({"tree": tree, "leaf": p, "gap": gap, "largest": big, "relative": rel})
            worst = max(worst, rel)
    holds = worst <= BOUND
    report = {"statement": "CB3 (b)", "bound": BOUND, "holds": holds, "worst": worst, "features": len(feats),
              "loss": {"presk": log["log"][0]["loss"], "pytorch": loss.item()},
              "hyperparameters": {"lr": LR, "betas": BETAS, "eps": EPS, "weight_decay": WD},
              "seconds": {"presk_train": presk_s, "pytorch": torch_s}, "torch": torch.__version__, "rows": rows}
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("# CB3 (b): one AdamW step of BERT-large's SQuAD fine-tuning, presk in f64 against the reference in float64\n\n")
        f.write(f"The first {len(feats)} labeled features of the dev set, from MLPerf's checkpoint, AdamW lr {LR:g}, betas "
                f"{BETAS}, eps {EPS:g}, weight decay {WD:g}; torch {torch.__version__}. Loss: presk "
                f"{report['loss']['presk']:.17g}, PyTorch {report['loss']['pytorch']:.17g}.\n\n")
        f.write(f"Worst gap, relative to each tensor's largest absolute value: {worst:.3e}, bound {BOUND:g}: "
                f"**{'holds' if holds else 'fails'}**.\n\n")
        # A tensor whose largest value is negligible beside its tree's is
        # rounding noise on both sides, whatever its relative gap: shown apart.
        tiny = [r for r in rows if r["largest"] < 1e-12 * max(x["largest"] for x in rows if x["tree"] == r["tree"])]
        if tiny:
            f.write("Tensors whose largest absolute value is under 10⁻¹² of their tree's largest, with their absolute gaps:\n\n"
                    "| tree | leaf | largest | gap | relative gap |\n|---|---|---|---|---|\n")
            for r in tiny:
                f.write(f"| {r['tree']} | `{r['leaf']}` | {r['largest']:.3e} | {r['gap']:.3e} | {r['relative']:.3e} |\n")
            rest = [r["relative"] for r in rows if r not in tiny]
            f.write(f"\nThe {len(rest)} other tensors: worst relative gap {max(rest):.3e}.\n\n")
        f.write("| tree | leaf | relative gap |\n|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['tree']} | `{r['leaf']}` | {r['relative']:.3e} |\n")
    print(f"CB3 (b): worst relative gap {worst:.3e} over {len(rows)} tensors (bound {BOUND:g}): {'holds' if holds else 'FAILS'}")
    return 0 if holds else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["cb2", "cb3", "cb4"])
    ap.add_argument("--reference", required=True, help="the harness's inference/mlperf_bert")
    ap.add_argument("--bert", required=True, help="the directory of model.pytorch and vocab.txt")
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=10, help="workers under the frozen profile's plan; 0: the default layout")
    ap.add_argument("--presk", default="target/release/presk")
    ap.add_argument("--backend", default="native")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    a.ckpt = os.path.join(a.out, "bert-large-squad.psk.d")
    if not os.path.exists(a.ckpt):
        sys.exit(f"{a.ckpt}: convert the checkpoint first (bert_to_pskd.py)")
    if a.count is None:
        a.count = {"cb2": 16, "cb3": 4, "cb4": 100}[a.what]
    return {"cb2": cb2, "cb3": cb3, "cb4": cb4}[a.what](a)


if __name__ == "__main__":
    sys.exit(main())
