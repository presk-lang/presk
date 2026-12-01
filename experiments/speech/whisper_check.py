"""CB2 (c) and CB4's Whisper row: `whisper.psk` on Whisper Large v3's
weights against `transformers` (plan 0.19.0 §4, step 5, D226).

    whisper_check.py transcripts --model MODEL_DIR --dataset DATASET_DIR --out OUT [--count 50]
    whisper_check.py cb2 --model MODEL_DIR --dataset DATASET_DIR --out OUT [--count 8] [--threads 10]
    whisper_check.py cb4 --model MODEL_DIR --dataset DATASET_DIR --out OUT [--count 50] [--batch 2] [--jobs 1] [--threads 10]
                         [--presk target/release/presk] [--backend native]

Run in `.venv-hf`. MODEL_DIR is `openai/whisper-large-v3` at MLPerf's
revision, converted once by `hf_to_pskd.py --map whisper --encoding f32`
into `OUT/whisper-large-v3.psk.d`; DATASET_DIR is MLPerf's Whisper
dataset. The windows are the manifest's first, their features
`whisper_to_pskd.py`'s.

- **transcripts:** the transcript each window's decoder reads, the
  reference's own greedy decoding in `float32` (`transformers`, its own
  attention): MLPerf's prompt, then at each step the token of the largest
  logit, to the end of the text or MLPerf's 200 tokens
  (`OUT/transcripts.json`, shared by cb2 and cb4). No token is suppressed:
  the decision is the argmax of the logits.
- **cb2:** presk in `f64` on `--backend`, under the frozen profile's plan
  on `--threads` workers (a layout gives the same bits), against
  `transformers` in `float64` (eager attention): the encoder's states
  (`Whisper.encode`) and the decoder's logits at every position of the
  transcript (`logits`, teacher forcing). CB2 (c) holds when on every
  window each is within 10⁻⁸ of its largest absolute value. Exits 1 when
  it fails.
- **cb4:** reported. presk's greedy decision at each position (`greedy`,
  natively in `f32` under the frozen profile's plan on `--threads` workers,
  `--batch` windows a run, `--jobs` runs at a time) against the reference's teacher-forced logits
  in `float32` and in `float64`: the positions whose decision differs,
  each with the margin between the first two logits in `float64`. The
  positions are those that predict a transcript's tokens, from the last
  token of the prompt to the one before the end of the text.

Each writes `OUT/<cb>/report.json` and `report.md`.
"""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import whisper_to_pskd as w2p  # noqa: E402

PROGRAM = "examples/coverage/whisper.psk"
MODEL = "Whisper"
BOUND = 1e-8
MAX_NEW = 200  # MLPerf's max_tokens
FROZEN = os.path.expanduser("~/presk-data/ra4-model-0.8.0/profile.json")


def reference(model_dir, dtype, attn):
    import torch
    from transformers import WhisperForConditionalGeneration

    m = WhisperForConditionalGeneration.from_pretrained(model_dir, dtype=dtype, attn_implementation=attn)
    return m.eval().to(torch.float64 if dtype == "float64" else torch.float32)


def greedy(model, feats, prompt, eot):
    """The reference's greedy tokens after `prompt`, its KV cache as in generation."""
    import torch
    from transformers import DynamicCache, EncoderDecoderCache

    out = []
    with torch.no_grad():
        enc = model.model.encoder(input_features=feats).last_hidden_state
        cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
        step = torch.tensor([prompt])
        for _ in range(MAX_NEW):
            o = model.model.decoder(input_ids=step, encoder_hidden_states=enc, past_key_values=cache, use_cache=True)
            cache = o.past_key_values
            t = int(model.proj_out(o.last_hidden_state[:, -1]).argmax(-1))
            out.append(t)
            if t == eot:
                break
            step = torch.tensor([[t]])
    return out


def transcripts(a, count):
    """`[{wav, transcript, prompt, tokens, text}]` for the first `count` windows."""
    path = os.path.join(a.out, "transcripts.json")
    have = json.load(open(path)) if os.path.exists(path) else []
    if len(have) >= count:
        return have[:count]
    import torch

    tok = w2p.tokenizer(a.model)
    prompt, eot = w2p.prompt_ids(tok), tok.eos_token_id
    fe = w2p.extractor(a.model)
    model = reference(a.model, "float32", "sdpa")
    items = w2p.samples(a.dataset)
    for k in range(len(have), count):
        wav, truth, dur = items[k]
        x = torch.from_numpy(w2p.features(fe, [wav]))
        g = greedy(model, x, prompt, eot)
        have.append({"wav": os.path.basename(wav), "duration": dur, "reference_transcript": truth, "prompt": prompt,
                     "tokens": g, "ended": g[-1] == eot, "text": tok.decode(g, skip_special_tokens=True)})
        json.dump(have, open(path, "w"), indent=0)
        print(f"{k}: {len(g)} tokens, {have[-1]['text'][:60]!r}", file=sys.stderr, flush=True)
    return have


def sequence(t):
    """The decoder's input: the prompt and every token but the last; position
    i predicts input i + 1, the last the end of the text (or the 200th token)."""
    return t["prompt"] + t["tokens"][:-1]


def presk_run(a, entry, data, n, t_len, realize, log, plan=None):
    cmd = [a.presk, "run", PROGRAM, "--entry", entry, "--dim", f"B={n}", "--dim", f"T={t_len}", "--weights", a.ckpt,
           "--data", data, "--backend", a.backend, "--json", "--result-only", "--digits", "17"]
    cmd += ["--plan", f"@{plan}", "--threads", str(a.threads)] if plan else ["--realize", realize]
    t0 = time.perf_counter()
    run = subprocess.run(cmd, capture_output=True, text=True)
    s = time.perf_counter() - t0
    with open(log, "w") as f:
        f.write(" ".join(cmd) + "\n" + run.stderr)
    if run.returncode != 0:
        sys.exit(f"presk run failed ({run.returncode}): {log}\n{run.stderr[-2000:]}")
    return json.loads(run.stdout)["result"]["data"], s


def make_plan(a, entry, realize, n, t_len, out):
    """The frozen profile's plan for `entry` in `realize` at B = n and T = t_len."""
    path = os.path.join(out, f"plan-{entry.replace('.', '_')}-{realize}-B{n}-T{t_len}.json")
    if not os.path.exists(path):
        cmd = [a.presk, "plan", PROGRAM, "--entry", entry, "--dim", f"B={n}", "--dim", f"T={t_len}", "--realize", realize,
               "--profile", FROZEN, "--out", path]
        run = subprocess.run(cmd, capture_output=True, text=True)
        open(path + ".log", "w").write(" ".join(cmd) + "\n" + run.stdout + run.stderr)
        if run.returncode != 0:
            sys.exit(f"presk plan failed: {path}.log")
    return path


def cb2(a):
    import numpy
    import torch

    out = os.path.join(a.out, "cb2")
    os.makedirs(out, exist_ok=True)
    trs = transcripts(a, a.count)
    fe = w2p.extractor(a.model)
    items = w2p.samples(a.dataset)
    model = reference(a.model, "float64", "eager")
    rows, presk_s, torch_s = [], 0.0, 0.0
    # One length for every window, so that one plan serves them all: a
    # sequence padded with its last token, which the causal attention keeps
    # out of every earlier position; only its own positions are compared.
    t_all = max(len(sequence(t)) for t in trs)
    plan_e = make_plan(a, f"{MODEL}.encode", "f64", 1, t_all, out) if a.threads else None
    plan_l = make_plan(a, "logits", "f64", 1, t_all, out) if a.threads else None
    for k, t in enumerate(trs):
        wav = items[k][0]
        x = w2p.features(fe, [wav])
        seq = sequence(t)
        mels, utt = os.path.join(out, f"mel{k:03d}.psk.d"), os.path.join(out, f"utt{k:03d}.psk.d")
        w2p.write_mels(mels, x)
        w2p.write(utt, x, [seq], t_all, seq[-1])
        enc, s1 = presk_run(a, f"{MODEL}.encode", mels, 1, t_all, "f64", os.path.join(out, f"presk-encode{k:03d}.log"), plan_e)
        lg, s2 = presk_run(a, "logits", utt, 1, t_all, "f64", os.path.join(out, f"presk-logits{k:03d}.log"), plan_l)
        presk_s += s1 + s2
        enc, lg = numpy.array(enc, dtype=numpy.float64)[0], numpy.array(lg, dtype=numpy.float64)[0][:len(seq)]
        t0 = time.perf_counter()
        with torch.no_grad():
            xt = torch.from_numpy(x.astype(numpy.float64))
            want_enc = model.model.encoder(input_features=xt).last_hidden_state[0].numpy()
            want_lg = model(input_features=xt, decoder_input_ids=torch.tensor([seq])).logits[0].numpy()
        torch_s += time.perf_counter() - t0
        r = {"window": t["wav"], "tokens": len(seq)}
        for name, got, want in [("encoder", enc, want_enc), ("logits", lg, want_lg)]:
            g = float(numpy.abs(got - want).max())
            big = float(numpy.abs(want).max())
            r[name] = {"gap": g, "largest": big, "relative": g / big}
        r["argmax_same"] = bool((lg.argmax(-1) == want_lg.argmax(-1)).all())
        rows.append(r)
        print(f"{k}: encoder {r['encoder']['relative']:.3e}, logits {r['logits']['relative']:.3e}", file=sys.stderr, flush=True)
    worst = max(max(r["encoder"]["relative"], r["logits"]["relative"]) for r in rows)
    holds = worst <= BOUND
    report = {"statement": "CB2 (c)", "bound": BOUND, "holds": holds, "worst": worst,
              "worst_encoder": max(r["encoder"]["relative"] for r in rows),
              "worst_logits": max(r["logits"]["relative"] for r in rows), "windows": len(rows), "backend": a.backend,
              "threads": a.threads, "length": t_all, "seconds": {"presk_run": presk_s, "pytorch": torch_s}, "torch": torch.__version__,
              "transformers": __import__("transformers").__version__, "rows": rows}
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("# CB2 (c): Whisper's encoder states and logits, presk in f64 against `transformers` in float64\n\n")
        f.write(f"The first {len(rows)} windows of MLPerf's dataset, each decoder reading the reference's own greedy "
                f"transcript, transformers {report['transformers']}, torch {torch.__version__}, presk on `{a.backend}`"
                f"{f' under the frozen profile plan on {a.threads} workers' if a.threads else ''}.\n\n")
        f.write(f"Worst gap, relative to the largest absolute value: encoder {report['worst_encoder']:.3e}, logits "
                f"{report['worst_logits']:.3e}, bound {BOUND:g}: **{'holds' if holds else 'fails'}**.\n\n")
        f.write("| window | tokens | encoder | logits | argmax the same |\n|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| `{r['window']}` | {r['tokens']} | {r['encoder']['relative']:.3e} | {r['logits']['relative']:.3e} | "
                    f"{'yes' if r['argmax_same'] else 'no'} |\n")
    print(f"CB2 (c): {len(rows)} windows, worst relative gap {worst:.3e} (bound {BOUND:g}): {'holds' if holds else 'FAILS'}")
    return 0 if holds else 1


def cb4(a):
    import numpy
    import torch

    out = os.path.join(a.out, "cb4")
    os.makedirs(out, exist_ok=True)
    trs = transcripts(a, a.count)
    fe = w2p.extractor(a.model)
    items = w2p.samples(a.dataset)
    xs = [w2p.features(fe, [items[k][0]]) for k in range(len(trs))]
    seqs = [sequence(t) for t in trs]
    chunks = [list(range(c, min(c + a.batch, len(trs)))) for c in range(0, len(trs), a.batch)]
    t_all = max(len(s) for s in seqs)  # one length, one plan (cb2's padding)
    plans = {}
    if a.threads:
        for n in sorted({len(c) for c in chunks}):
            plans[n] = make_plan(a, "greedy", "f32", n, t_all, out)

    def one(chunk):
        data = os.path.join(out, f"utt{chunk[0]:03d}.psk.d")
        w2p.write(data, numpy.concatenate([xs[k] for k in chunk]), [seqs[k] for k in chunk], t_all, trs[chunk[0]]["tokens"][-1])
        got, s = presk_run(a, "greedy", data, len(chunk), t_all, "f32", os.path.join(out, f"presk{chunk[0]:03d}.log"),
                           plans.get(len(chunk)))
        return chunk, got, s

    got, presk_s = {}, 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for chunk, res, s in ex.map(one, chunks):
            for j, k in enumerate(chunk):
                got[k] = res[j]
            presk_s += s
    want = {}
    for name, dtype, attn in [("reference_f32", "float32", "sdpa"), ("reference_f64", "float64", "eager")]:
        model = reference(a.model, dtype, attn)
        res = []
        with torch.no_grad():
            for k in range(len(trs)):
                xt = torch.from_numpy(xs[k].astype(numpy.float32 if dtype == "float32" else numpy.float64))
                res.append(model(input_features=xt, decoder_input_ids=torch.tensor([seqs[k]])).logits[0].double().numpy())
        want[name] = res
        del model
    rows, differ, total = [], [], 0
    counts = {"presk_vs_f32": 0, "presk_vs_f64": 0, "reference_f32_vs_f64": 0}
    margins = []
    for k, t in enumerate(trs):
        n = len(seqs[k])
        first = len(t["prompt"]) - 1  # the prompt's last token predicts the first of the transcript
        p = numpy.array(got[k][:n])
        a32 = want["reference_f32"][k].argmax(-1)
        l64 = want["reference_f64"][k]
        a64 = l64.argmax(-1)
        top2 = numpy.sort(l64, axis=-1)[:, -2:]
        m64 = top2[:, 1] - top2[:, 0]
        pos = range(first, n)
        total += len(pos)
        margins += [float(m64[i]) for i in pos]
        row = {"window": t["wav"], "positions": len(pos), "differ": []}
        for i in pos:
            if p[i] != a32[i]:
                d = {"window": t["wav"], "position": i, "presk_f32": int(p[i]), "reference_f32": int(a32[i]),
                     "reference_f64": int(a64[i]), "margin_f64": float(m64[i])}
                row["differ"].append(d)
                differ.append(d)
            counts["presk_vs_f32"] += int(p[i] != a32[i])
            counts["presk_vs_f64"] += int(p[i] != a64[i])
            counts["reference_f32_vs_f64"] += int(a32[i] != a64[i])
        row["greedy_is_reference"] = bool((a32[first:n] == numpy.array(t["tokens"])).all())
        rows.append(row)
    report = {"statement": "CB4 (Whisper)", "windows": len(rows), "positions": total, "differ": counts["presk_vs_f32"],
              "counts": counts, "differ_rows": differ, "smallest_margin_f64": min(margins),
              "margin_f64_percentiles": {q: float(numpy.percentile(margins, q)) for q in (0, 1, 5, 50)},
              "teacher_forced_is_greedy": sum(r["greedy_is_reference"] for r in rows), "batch": a.batch, "jobs": a.jobs,
              "threads": a.threads, "length": t_all,
              "seconds": {"presk_run": presk_s}, "torch": torch.__version__,
              "transformers": __import__("transformers").__version__, "rows": rows}
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("# CB4: Whisper's greedy decisions, presk natively in f32 against `transformers` in float32\n\n")
        f.write(f"The first {len(rows)} windows of MLPerf's dataset, {total} positions, each decoder reading the "
                f"reference's own greedy transcript in float32, transformers {report['transformers']}.\n\n")
        f.write(f"- decisions that differ: presk `f32` against the reference `float32` **{counts['presk_vs_f32']}**, "
                f"against `float64` {counts['presk_vs_f64']}; the reference `float32` against `float64` "
                f"{counts['reference_f32_vs_f64']};\n")
        f.write(f"- the smallest `float64` margin between the first two logits: {min(margins):.3e} (1st percentile "
                f"{report['margin_f64_percentiles'][1]:.3e});\n")
        f.write(f"- windows whose teacher-forced `float32` decisions are the reference's own greedy tokens: "
                f"{report['teacher_forced_is_greedy']} of {len(rows)}.\n\n")
        if differ:
            f.write("| window | position | presk f32 | reference f32 | reference f64 | margin (f64) |\n|---|---|---|---|---|---|\n")
            for d in differ:
                f.write(f"| `{d['window']}` | {d['position']} | {d['presk_f32']} | {d['reference_f32']} | "
                        f"{d['reference_f64']} | {d['margin_f64']:.3e} |\n")
    print(f"CB4 (Whisper): {len(rows)} windows, {total} positions, {counts['presk_vs_f32']} decisions differ")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["transcripts", "cb2", "cb4"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=10, help="workers under the frozen profile's plan; 0: the default layout, one thread")
    ap.add_argument("--presk", default="target/release/presk")
    ap.add_argument("--backend", default="native")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    a.ckpt = os.path.join(a.out, "whisper-large-v3.psk.d")
    if not os.path.exists(a.ckpt):
        sys.exit(f"{a.ckpt}: convert the checkpoint first (hf_to_pskd.py --map whisper --encoding f32)")
    if a.what == "transcripts":
        transcripts(a, a.count or 50)
        return 0
    if a.count is None:
        a.count = 8 if a.what == "cb2" else 50
    return cb2(a) if a.what == "cb2" else cb4(a)


if __name__ == "__main__":
    sys.exit(main())
