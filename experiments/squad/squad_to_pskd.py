#!/usr/bin/env python3
"""squad_to_pskd.py — SQuAD 1.1 features as MLPerf's BERT harness builds
them, as data for `examples/coverage/bert_squad.psk` (plan 0.19.0 step 6,
presk D227).

    squad_to_pskd.py --reference DIR --vocab vocab.txt --dev dev-v1.1.json -o OUT.psk.d
        [--meta OUT.json] [--from 0] [--count 16] [--labeled] [--presk target/release/presk]

Run in `.venv-hf`. DIR is the harness's `inference/mlperf_bert`: its
`create_squad_data.py` turns the dev set into features exactly as its
query sample library does (`squad_QSL.py`): Hugging Face's `BertTokenizer`
on MLPerf's `vocab.txt`, 384 tokens, a document stride of 128, questions
of at most 64 tokens, `[CLS]` question `[SEP]` context `[SEP]` and the
padding. The features are taken in the library's order, `--from` to
`--from + --count − 1`.

Each sample is `squad`'s feature, `(idx[30522][seq: 384], idx[2][seq: 384],
ℝ[seq2: 384])`: the token ids, the segment ids and the additive mask, 0 on
a real token and −10 000 on the padding. With `--labeled`, the examples are
read as a training set reads them (`is_training`, each question with its
first answer), and each sample adds the answer's span, `idx[384][ends: 2]`,
for `squad_loss`: the harness's `start_position` and `end_position`, (0, 0)
when the answer is outside the feature's part of the document.

`--meta` writes what the span's choice needs beside the logits, per feature:
its unique id, its example, its question's id, its tokens' count, the
positions that map into the document (`token_to_orig_map`'s keys), those
where the feature holds the token's longest context
(`token_is_max_context`), and the span with `--labeled`.

The harness's `create_squad_data.py` imports `six` and the tokenization
module of NVIDIA's BERT examples, which it carries; that module imports
`file_utils` for a download helper the conversion never calls, and
`file_utils` imports the AWS libraries. `six` is in `.venv-hf`, and
`file_utils` is given here as a module whose helper refuses to download.
"""

import argparse
import importlib
import json
import os
import subprocess
import sys
import types

MAX_SEQ, DOC_STRIDE, MAX_QUERY = 384, 128, 64  # squad_QSL.py's
VOCAB = 30522
MASKED = -10000


def harness(path):
    """The harness's `create_squad_data` module."""
    nvidia = os.path.join(path, "DeepLearningExamples", "PyTorch", "LanguageModeling", "BERT")
    stub = types.ModuleType("file_utils")

    def cached_path(*_a, **_k):
        raise RuntimeError("no download: the vocabulary is a local file")

    stub.cached_path = cached_path
    sys.modules.setdefault("file_utils", stub)
    for p in (path, nvidia):
        if p not in sys.path:
            sys.path.insert(0, p)
    return importlib.import_module("create_squad_data")


def features(reference, vocab, dev, labeled):
    """`(examples, features)` as the harness's query sample library builds
    them; labeled, as its training reader does, from a copy of the dev set
    whose every question keeps its first answer, the one that reader takes
    (it refuses a question of several, and the dev set's have three)."""
    import tempfile

    from transformers import BertTokenizer

    csd = harness(reference)
    tok = BertTokenizer(vocab)
    if labeled:
        data = json.load(open(dev))
        for entry in data["data"]:
            for par in entry["paragraphs"]:
                for qa in par["qas"]:
                    qa["answers"] = qa["answers"][:1]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as t:
            json.dump(data, t)
        try:
            examples = csd.read_squad_examples(input_file=t.name, is_training=True, version_2_with_negative=False)
        finally:
            os.remove(t.name)
    else:
        examples = csd.read_squad_examples(input_file=dev, is_training=False, version_2_with_negative=False)
    feats = []
    csd.convert_examples_to_features(examples=examples, tokenizer=tok, max_seq_length=MAX_SEQ, doc_stride=DOC_STRIDE,
                                     max_query_length=MAX_QUERY, is_training=labeled, output_fn=feats.append,
                                     verbose_logging=False)
    return examples, feats


def line(f, labeled):
    mask = ["0" if m else str(MASKED) for m in f.input_mask]
    s = " ".join(map(str, list(f.input_ids) + list(f.segment_ids))) + " " + " ".join(mask)
    if labeled:
        s += f" {f.start_position} {f.end_position}"
    return s


def meta(f, ex, labeled):
    m = {"unique_id": f.unique_id, "example_index": f.example_index, "qas_id": ex.qas_id, "doc_span_index": f.doc_span_index,
         "tokens": len(f.tokens), "in_document": sorted(int(k) for k in f.token_to_orig_map),
         "max_context": sorted(int(k) for k, v in f.token_is_max_context.items() if v)}
    if labeled:
        m["span"] = [f.start_position, f.end_position]
    return m


def data_type(labeled):
    t = f"(idx[{VOCAB}][seq: {MAX_SEQ}], idx[2][seq: {MAX_SEQ}], ℝ[seq2: {MAX_SEQ}]"
    return t + (f", idx[{MAX_SEQ}][ends: 2])" if labeled else ")")


def write(presk, out, lines, labeled):
    text = out + ".txt"
    with open(text, "w") as f:
        f.write("\n".join(lines) + "\n")
    subprocess.run([presk, "data", "pack", "--type", data_type(labeled), text, "-o", out], check=True, capture_output=True)
    os.remove(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--reference", required=True, help="the harness's inference/mlperf_bert")
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--meta")
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--count", type=int, default=16)
    ap.add_argument("--labeled", action="store_true")
    ap.add_argument("--presk", default="target/release/presk")
    a = ap.parse_args()
    examples, feats = features(a.reference, a.vocab, a.dev, a.labeled)
    chosen = feats[a.start:a.start + a.count]
    if len(chosen) < a.count:
        sys.exit(f"{len(feats)} features, {a.count} asked from {a.start}")
    write(a.presk, a.out, [line(f, a.labeled) for f in chosen], a.labeled)
    if a.meta:
        with open(a.meta, "w") as f:
            json.dump({"features": [meta(x, examples[x.example_index], a.labeled) for x in chosen], "from": a.start,
                       "count": a.count, "all_features": len(feats), "labeled": a.labeled}, f, indent=0)
    print(f"{a.out}: features {a.start} to {a.start + a.count - 1} of {len(feats)}", file=sys.stderr)


if __name__ == "__main__":
    main()
