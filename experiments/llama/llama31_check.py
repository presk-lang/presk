"""CB2 (e) and CB4's Llama row: `llama31.psk` on Llama 3.1 8B Instruct's
weights against `transformers` (plan 0.19.0 §4, step 6, D227).

    llama31_check.py continuations --model MODEL_DIR --prompts sample_cnn_eval_5000.json --out OUT [--count 50]
    llama31_check.py cb2 --model MODEL_DIR --prompts sample_cnn_eval_5000.json --out OUT [--count 8] [--threads 10]
    llama31_check.py cb4 --model MODEL_DIR --prompts sample_cnn_eval_5000.json --out OUT [--count 50] [--threads 10]
                         [--presk target/release/presk] [--backend native]
    llama31_check.py layers --model MODEL_DIR --prompts … --out OUT    (the layer-by-layer reference against the whole model, on Llama 3.2 1B)

Run in `.venv-hf`. MODEL_DIR is `meta-llama/Llama-3.1-8B-Instruct`,
converted once by `hf_to_pskd.py --map llama31` into
`OUT/llama-3.1-8b.psk.d` in the checkpoint's own `bf16`. The prompts are
MLPerf's CNN/DailyMail set, already tokenized with its instruction
(`tok_input`), taken in the file's order.

**presk** runs natively under a realization that stores every parameter in
`bf16`, the checkpoint's numbers exactly, and computes in `f64` (cb2) or
`f32` (cb4) everywhere else, under the frozen profile's plan on `--threads`
workers: what `f64` and `f32` compute, the parameters held in 16 GB rather
than 64 or 32 (D227 checks the bits on a short prompt).

**The reference** is Hugging Face's `LlamaForCausalLM`, SDPA attention:
- in `float32`, as its users load it, the whole model (32 GB);
- in `float64` with `rw2.py`'s patches (its RoPE and RMSNorm in
  `float64`, D180), whose 64 GB do not fit with the rest: its own decoder
  layers one at a time, each loaded once from the checkpoint and run on
  every context before the next, as `LlamaModel.forward` runs them on one
  (`layers` checks this order on Llama 3.2 1B, whose whole model fits: the
  same bits).

- **continuations:** the reference's greedy continuation of each prompt in
  `float32`, its KV cache as in generation: at each step the token of the
  largest logit, to an end-of-turn token or MLPerf's 128 new tokens
  (`OUT/continuations.json`). A context is a prompt and its continuation
  but the last token.
- **cb2:** `logits` on the first `--count` prompts, presk in `f64` (written
  by `presk run --out`) against the reference in `float64`. CB2 (e) holds
  when on every prompt the largest gap of its logits is within 10⁻⁸ of their
  largest absolute value. Exits 1 when it fails.
- **cb4:** reported. presk's greedy decision at every position of each
  context (`greedy`, `f32`) against the reference's teacher-forced logits
  in `float32` and in `float64`, with the `float64` margin between the
  first two logits of each position that differs; the positions of the
  prompt and those of the continuation are also counted apart.

Each writes `OUT/<cb>/report.json` and `report.md`.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PROGRAM = "examples/coverage/llama31.psk"
MODEL = "Llama31"
BOUND = 1e-8
MAX_NEW = 128  # MLPerf's max_new_tokens for Llama 3.1 8B
BUCKET = 64  # a context is padded to a multiple of this, one plan per length
FROZEN = os.path.expanduser("~/presk-data/ra4-model-0.8.0/profile.json")
VOCAB = 128256


def prompts(path, count):
    return [d["tok_input"] for d in json.load(open(path))[:count]]


def eos_ids(model_dir):
    e = json.load(open(os.path.join(model_dir, "generation_config.json")))["eos_token_id"]
    return set(e if isinstance(e, list) else [e])


# ----- the reference ----------------------------------------------------------


def float32_model(model_dir):
    import torch
    from transformers import LlamaForCausalLM

    return LlamaForCausalLM.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="sdpa").eval()


class Float64Layers:
    """Hugging Face's Llama in `float64`, its decoder layers one at a time.

    The embedding, the final norm, the head and the rotary embedding are the
    model's own, built from a one-layer copy of the configuration; the
    decoder layer is one `LlamaDecoderLayer`, its weights replaced by each
    layer's in turn. `logits` runs `LlamaModel.forward`'s loop on several
    contexts, layer by layer: on each context the same operations in the
    same order as the whole model's forward pass."""

    def __init__(self, model_dir):
        import torch
        from safetensors import safe_open
        from transformers import LlamaConfig, LlamaForCausalLM
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer

        import rw2

        torch.set_default_dtype(torch.float64)
        rw2.float64_rmsnorm()
        self.cfg = LlamaConfig.from_pretrained(model_dir)
        self.cfg._attn_implementation = "sdpa"
        one = LlamaConfig.from_pretrained(model_dir)
        one.num_hidden_layers = 1
        self.model = LlamaForCausalLM._from_config(one, attn_implementation="sdpa", dtype=torch.float64).eval()
        index = os.path.join(model_dir, "model.safetensors.index.json")
        files = sorted(set(json.load(open(index))["weight_map"].values())) if os.path.exists(index) else ["model.safetensors"]
        self.where = {}
        for name in files:
            f = safe_open(os.path.join(model_dir, name), framework="pt")
            for k in f.keys():
                self.where[k] = f
        own = {k: v for k, v in self.model.state_dict().items() if not k.startswith("model.layers.")}
        tied = self.cfg.tie_word_embeddings
        self.model.load_state_dict({k: self.tensor("model.embed_tokens.weight" if (tied and k == "lm_head.weight") else k)
                                    for k in own}, strict=False)
        self.frequencies = rw2.float64_rope(self.model)
        self.layer = LlamaDecoderLayer(self.cfg, layer_idx=0).to(torch.float64).eval()

    def tensor(self, name):
        import torch

        return self.where[name].get_tensor(name).to(torch.float64)

    def load_layer(self, i):
        sd = {k: self.tensor(f"model.layers.{i}.{k}") for k in self.layer.state_dict()}
        self.layer.load_state_dict(sd, strict=True)

    def logits(self, contexts, consume):
        """`consume(k, logits)` for each context `k`, its logits `[T, V]` in float64."""
        import torch
        from transformers.masking_utils import create_causal_mask

        m = self.model.model
        with torch.no_grad():
            hs, masks, pes, pids = [], [], [], []
            for ids in contexts:
                x = torch.tensor([ids])
                e = m.embed_tokens(x)
                pid = torch.arange(e.shape[1]).unsqueeze(0)
                masks.append(create_causal_mask(config=self.cfg, inputs_embeds=e, attention_mask=None, past_key_values=None,
                                                position_ids=pid))
                pes.append(m.rotary_emb(e, position_ids=pid))
                pids.append(pid)
                hs.append(e)
            for i in range(self.cfg.num_hidden_layers):
                self.load_layer(i)
                for k in range(len(hs)):
                    hs[k] = self.layer(hs[k], attention_mask=masks[k], position_embeddings=pes[k], position_ids=pids[k],
                                       past_key_values=None, use_cache=False)
                print(f"float64 layer {i + 1}/{self.cfg.num_hidden_layers}", file=sys.stderr, flush=True)
            for k, h in enumerate(hs):
                consume(k, self.model.lm_head(m.norm(h))[0].numpy())
                hs[k] = None


def greedy(model, prompt, eos):
    """The reference's greedy continuation of `prompt`, its KV cache as in generation."""
    import torch
    from transformers import DynamicCache

    out = []
    with torch.no_grad():
        cache = DynamicCache(config=model.config)
        step = torch.tensor([prompt])
        for _ in range(MAX_NEW):
            o = model(input_ids=step, past_key_values=cache, use_cache=True)
            cache = o.past_key_values
            t = int(o.logits[0, -1].argmax())
            out.append(t)
            if t in eos:
                break
            step = torch.tensor([[t]])
    return out


def continuations(a, count):
    path = os.path.join(a.out, "continuations.json")
    have = json.load(open(path)) if os.path.exists(path) else []
    if len(have) >= count:
        return have[:count]
    eos = eos_ids(a.model)
    model = float32_model(a.model)
    ps = prompts(a.prompts, count)
    for k in range(len(have), count):
        g = greedy(model, ps[k], eos)
        have.append({"prompt": k, "prompt_tokens": len(ps[k]), "tokens": g, "ended": g[-1] in eos})
        json.dump(have, open(path, "w"), indent=0)
        print(f"{k}: {len(ps[k])} + {len(g)} tokens", file=sys.stderr, flush=True)
    return have


# ----- presk ------------------------------------------------------------------


def realization(a, default, out):
    """Every parameter stored in `bf16`, the checkpoint's own type; `default` elsewhere."""
    path = os.path.join(out, f"bf16-params-{default}.json")
    if not os.path.exists(path):
        leaves = subprocess.run([a.presk, "dump", "--stage", "elab", PROGRAM], check=True, capture_output=True, text=True).stdout.splitlines()
        start = leaves.index(f"{MODEL}:")
        paths = []
        for line in leaves[start + 1:]:
            if not line.startswith("  "):
                break
            paths.append(line.split(" : ")[0].strip())
        json.dump({"default": default, "order": {"kind": "sequential"}, "params": {p: "bf16" for p in paths}}, open(path, "w"), indent=2)
    return path


def make_plan(a, entry, realize, t_len, out):
    path = os.path.join(out, f"plan-{entry}-{os.path.basename(realize)[:-5]}-T{t_len}.json")
    if not os.path.exists(path):
        cmd = [a.presk, "plan", PROGRAM, "--entry", entry, "--dim", "B=1", "--dim", f"T={t_len}", "--realize", f"@{realize}",
               "--profile", FROZEN, "--out", path]
        run = subprocess.run(cmd, capture_output=True, text=True)
        open(path + ".log", "w").write(" ".join(cmd) + "\n" + run.stdout + run.stderr)
        if run.returncode != 0:
            sys.exit(f"presk plan failed: {path}.log")
    return path


def write_ids(a, path, ids, t_len):
    """One context as `idx[V][batch: 1, seq: t_len]`, padded with its last token,
    which the causal attention keeps out of every earlier position."""
    text = path + ".txt"
    with open(text, "w") as f:
        f.write(" ".join(map(str, list(ids) + [ids[-1]] * (t_len - len(ids)))) + "\n")
    subprocess.run([a.presk, "data", "pack", "--type", f"idx[{VOCAB}][batch: 1, seq: {t_len}]", "-o", path, text], check=True,
                   capture_output=True)
    os.remove(text)


def presk_run(a, entry, data, t_len, plan, log, out_file=None):
    cmd = [a.presk, "run", PROGRAM, "--entry", entry, "--dim", "B=1", "--dim", f"T={t_len}", "--weights", a.ckpt, "--data", data,
           "--backend", a.backend, "--plan", f"@{plan}", "--threads", str(a.threads)]
    cmd += ["--out", out_file] if out_file else ["--json", "--result-only"]
    t0 = time.perf_counter()
    run = subprocess.run(cmd, capture_output=True, text=True)
    s = time.perf_counter() - t0
    with open(log, "w") as f:
        f.write(" ".join(cmd) + "\n" + run.stderr)
    if run.returncode != 0:
        sys.exit(f"presk run failed ({run.returncode}): {log}\n{run.stderr[-2000:]}")
    return (None if out_file else json.loads(run.stdout)["result"]["data"]), s


def read_reals(path, shape):
    raw = open(path, "rb").read()
    n = int.from_bytes(raw[6:10], "little")
    if raw[:4] != b"PSKD" or int.from_bytes(raw[4:6], "little") != 1:
        sys.exit(f"{path}: not a version 1 .psk.d file")
    return np.frombuffer(raw[18 + n:], dtype="<f8").reshape(shape)


def bucket(n):
    return -(-n // BUCKET) * BUCKET


# ----- the statements ---------------------------------------------------------


def cb2(a):
    import torch

    out = os.path.join(a.out, "cb2")
    os.makedirs(out, exist_ok=True)
    ps = prompts(a.prompts, a.count)
    rz = realization(a, "f64", out)
    presk_s = 0.0
    for k, ids in enumerate(ps):
        res = os.path.join(out, f"presk{k:03d}.psk.d")
        if os.path.exists(res):
            continue
        t_len = bucket(len(ids))
        plan = make_plan(a, "logits", rz, t_len, out)
        data = os.path.join(out, f"ids{k:03d}.psk.d")
        write_ids(a, data, ids, t_len)
        _, s = presk_run(a, "logits", data, t_len, plan, os.path.join(out, f"presk{k:03d}.log"), res + ".part")
        os.replace(res + ".part", res)
        presk_s += s
        print(f"presk {k}: {len(ids)} tokens (T = {t_len}) in {s:.0f} s", file=sys.stderr, flush=True)
    rows = [None] * len(ps)

    def consume(k, want):
        n = len(ps[k])
        got = read_reals(os.path.join(out, f"presk{k:03d}.psk.d"), (1, bucket(n), VOCAB))[0, :n]
        g = float(np.abs(got - want).max())
        big = float(np.abs(want).max())
        rows[k] = {"prompt": k, "tokens": n, "gap": g, "largest": big, "relative": g / big,
                   "argmax_same": int((got.argmax(-1) == want.argmax(-1)).sum())}
        print(f"{k}: {n} tokens, relative gap {g / big:.3e}, argmax the same at {rows[k]['argmax_same']} of {n}",
              file=sys.stderr, flush=True)

    t0 = time.perf_counter()
    ref = Float64Layers(a.model)
    ref.logits(ps, consume)
    torch_s = time.perf_counter() - t0
    worst = max(r["relative"] for r in rows)
    holds = worst <= BOUND
    report = {"statement": "CB2 (e)", "bound": BOUND, "holds": holds, "worst": worst, "prompts": len(rows),
              "frequencies_f64_vs_f32": ref.frequencies, "backend": a.backend, "threads": a.threads,
              "seconds": {"presk_run": presk_s, "pytorch": torch_s}, "torch": torch.__version__,
              "transformers": __import__("transformers").__version__, "rows": rows}
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("# CB2 (e): Llama 3.1 8B's logits, presk in f64 against `transformers` in float64\n\n")
        f.write(f"The first {len(rows)} of MLPerf's CNN/DailyMail prompts, each given whole; transformers "
                f"{report['transformers']}, torch {torch.__version__}, its decoder layers one at a time; presk on "
                f"`{a.backend}`, its parameters in `bf16` and `f64` elsewhere, under the frozen profile's plan on "
                f"{a.threads} workers.\n\n")
        f.write(f"Worst gap, relative to the prompt's largest absolute logit: {worst:.3e}, bound {BOUND:g}: "
                f"**{'holds' if holds else 'fails'}**.\n\n| prompt | tokens | relative gap | argmax the same |\n|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['prompt']} | {r['tokens']} | {r['relative']:.3e} | {r['argmax_same']} of {r['tokens']} |\n")
    print(f"CB2 (e): {len(rows)} prompts, worst relative gap {worst:.3e} (bound {BOUND:g}): {'holds' if holds else 'FAILS'}")
    return 0 if holds else 1


def cb4(a):
    import torch

    out = os.path.join(a.out, "cb4")
    os.makedirs(out, exist_ok=True)
    ps = prompts(a.prompts, a.count)
    cont = continuations(a, a.count)
    ctx = [ps[k] + c["tokens"][:-1] for k, c in enumerate(cont)]
    rz = realization(a, "f32", out)
    got_path = os.path.join(out, "presk.json")
    got = json.load(open(got_path)) if os.path.exists(got_path) else {}
    presk_s = 0.0
    for k, ids in enumerate(ctx):
        if str(k) in got:
            continue
        t_len = bucket(len(ids))
        plan = make_plan(a, "greedy", rz, t_len, out)
        data = os.path.join(out, f"ids{k:03d}.psk.d")
        write_ids(a, data, ids, t_len)
        res, s = presk_run(a, "greedy", data, t_len, plan, os.path.join(out, f"presk{k:03d}.log"))
        got[str(k)] = {"tokens": res[0][:len(ids)], "seconds": s}
        json.dump(got, open(got_path, "w"))
        presk_s += s
        print(f"presk {k}: {len(ids)} positions (T = {t_len}) in {s:.0f} s", file=sys.stderr, flush=True)
    ref32 = []
    model = float32_model(a.model)
    with torch.no_grad():
        for ids in ctx:
            ref32.append(model(torch.tensor([ids])).logits[0].argmax(-1).numpy())
    del model
    rows, differ = [None] * len(ctx), []
    counts = {"presk_vs_f32": 0, "presk_vs_f64": 0, "reference_f32_vs_f64": 0}
    parts = {"prompt": dict(counts), "continuation": dict(counts)}
    margins = {"prompt": [], "continuation": []}

    def consume(k, l64):
        n, first = len(ctx[k]), len(ps[k]) - 1  # the prompt's last position predicts the continuation's first token
        p = np.array(got[str(k)]["tokens"])
        a32 = ref32[k]
        a64 = l64.argmax(-1)
        top2 = np.partition(l64, -2, axis=-1)[:, -2:]
        m64 = np.abs(top2[:, 1] - top2[:, 0])
        row = {"prompt": k, "positions": n, "prompt_positions": first, "differ": 0}
        for i in range(n):
            part = "prompt" if i < first else "continuation"
            margins[part].append(float(m64[i]))
            for key, x, y in [("presk_vs_f32", p[i], a32[i]), ("presk_vs_f64", p[i], a64[i]), ("reference_f32_vs_f64", a32[i], a64[i])]:
                counts[key] += int(x != y)
                parts[part][key] += int(x != y)
            if p[i] != a32[i]:
                row["differ"] += 1
                differ.append({"prompt": k, "position": i, "part": part, "presk_f32": int(p[i]), "reference_f32": int(a32[i]),
                               "reference_f64": int(a64[i]), "margin_f64": float(m64[i])})
        row["greedy_is_reference"] = bool((a32[first:n] == np.array(cont[k]["tokens"])).all())
        rows[k] = row
        print(f"{k}: {n} positions, {row['differ']} differ", file=sys.stderr, flush=True)

    Float64Layers(a.model).logits(ctx, consume)
    allm = margins["prompt"] + margins["continuation"]
    total = sum(r["positions"] for r in rows)
    report = {"statement": "CB4 (Llama 3.1 8B)", "prompts": len(rows), "positions": total, "differ": counts["presk_vs_f32"],
              "counts": counts, "by_part": parts, "positions_by_part": {k: len(v) for k, v in margins.items()},
              "differ_rows": differ, "smallest_margin_f64": min(allm),
              "margin_f64_percentiles": {q: float(np.percentile(allm, q)) for q in (0, 1, 5, 50)},
              "smallest_margin_f64_by_part": {k: min(v) for k, v in margins.items() if v},
              "teacher_forced_is_greedy": sum(r["greedy_is_reference"] for r in rows), "threads": a.threads, "bucket": BUCKET,
              "seconds": {"presk_run": sum(g["seconds"] for g in got.values())}, "torch": torch.__version__,
              "transformers": __import__("transformers").__version__, "rows": rows}
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("# CB4: Llama 3.1 8B's greedy decisions, presk natively in f32 against `transformers` in float32\n\n")
        f.write(f"The first {len(rows)} of MLPerf's CNN/DailyMail prompts, each followed by the reference's own greedy "
                f"continuation in float32 (at most {MAX_NEW} tokens), {total} positions "
                f"({len(margins['prompt'])} in the prompts, {len(margins['continuation'])} predicting the continuations); "
                f"transformers {report['transformers']}.\n\n")
        f.write(f"- decisions that differ: presk `f32` against the reference `float32` **{counts['presk_vs_f32']}** "
                f"({parts['prompt']['presk_vs_f32']} in the prompts, {parts['continuation']['presk_vs_f32']} in the "
                f"continuations), against `float64` {counts['presk_vs_f64']}; the reference `float32` against `float64` "
                f"{counts['reference_f32_vs_f64']};\n")
        f.write(f"- the smallest `float64` margin between the first two logits: {min(allm):.3e} (1st percentile "
                f"{report['margin_f64_percentiles'][1]:.3e});\n")
        f.write(f"- contexts whose teacher-forced `float32` decisions are the reference's own greedy tokens: "
                f"{report['teacher_forced_is_greedy']} of {len(rows)}.\n\n")
        if differ:
            f.write("| prompt | position | part | presk f32 | reference f32 | reference f64 | margin (f64) |\n|---|---|---|---|---|---|---|\n")
            for d in differ:
                f.write(f"| {d['prompt']} | {d['position']} | {d['part']} | {d['presk_f32']} | {d['reference_f32']} | "
                        f"{d['reference_f64']} | {d['margin_f64']:.3e} |\n")
    print(f"CB4 (Llama 3.1 8B): {len(rows)} prompts, {total} positions, {counts['presk_vs_f32']} decisions differ")
    return 0


def layers(a):
    """The layer-by-layer `float64` reference against `rw2.py`'s whole model,
    on Llama 3.2 1B (`--model`), whose whole model fits: the same bits."""
    import torch
    from transformers import LlamaForCausalLM

    import rw2

    ps = [p[:a.length] for p in prompts(a.prompts, a.count)]
    got = {}
    Float64Layers(a.model).logits(ps, lambda k, l: got.__setitem__(k, l))
    torch.set_default_dtype(torch.float64)
    rw2.float64_rmsnorm()
    model = LlamaForCausalLM.from_pretrained(a.model, dtype=torch.float64, attn_implementation="sdpa").eval()
    rw2.float64_rope(model)
    same = []
    with torch.no_grad():
        for k, ids in enumerate(ps):
            want = model(torch.tensor([ids])).logits[0].numpy()
            same.append(bool(np.array_equal(got[k].view(np.uint64), want.view(np.uint64))))
            print(f"{k}: {len(ids)} tokens, the same bits: {same[-1]}", file=sys.stderr, flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"model": a.model, "prompts": len(ps), "length": a.length, "same_bits": same},
              open(os.path.join(a.out, "layers.json"), "w"), indent=1)
    print(f"layers: {sum(same)} of {len(same)} contexts the same bits")
    return 0 if all(same) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["continuations", "cb2", "cb4", "layers"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int)
    ap.add_argument("--length", type=int, default=64, help="layers: the prompts' first tokens")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--presk", default="target/release/presk")
    ap.add_argument("--backend", default="native")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    a.ckpt = os.path.join(a.out, "llama-3.1-8b.psk.d")
    if a.what == "layers":
        a.count = a.count or 2
        return layers(a)
    if not os.path.exists(a.ckpt):
        sys.exit(f"{a.ckpt}: convert the checkpoint first (hf_to_pskd.py --map llama31)")
    if a.what == "continuations":
        continuations(a, a.count or 50)
        return 0
    if a.count is None:
        a.count = 8 if a.what == "cb2" else 50
    return cb2(a) if a.what == "cb2" else cb4(a)


if __name__ == "__main__":
    sys.exit(main())
