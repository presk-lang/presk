"""Whisper's front end as the data's preparation (plan 0.19.0 §3.6, step 5,
D226): MLPerf's 30-s LibriSpeech samples as the log-mel features
`whisper.psk` reads, and their transcripts' tokens.

    whisper_to_pskd.py DATASET_DIR OUT.psk.d --model MODEL_DIR [--from 0] [--count 8]

DATASET_DIR is MLPerf's Whisper dataset (`dev-all-repack.json` and the
folder `dev-all-repack/` of 16-kHz WAV files), MODEL_DIR the checkpoint's
folder at MLPerf's revision, whose `preprocessor_config.json` the feature
extractor reads. Run in `.venv-hf`.

- **The samples** in the manifest's order, as MLPerf's QSL reads them.
- **The audio:** each file's 16-bit samples over 32 768, as `librosa.load(…,
  sr=16000)` reads a 16-kHz file (MLPerf's QSL), checked to be mono and at
  16 kHz.
- **The features:** `transformers`' `WhisperFeatureExtractor`, the
  processor MLPerf's reference hands the audio to: padded to 30 s, the
  STFT of 400 points every 160 samples, 128 mel filters, the log, clipped
  and scaled, `[128, 3000]` in `float32`.
- **The tokens:** MLPerf's prompt, `<|startoftranscript|><|en|><|transcribe|>
  <|notimestamps|>`, then a transcript's tokens.

`write` stores a set of utterances as one `.psk.d` file of the program's
`Utterance`, `(ℝ[128, 3000], idx[51866][T])` per sample, every token
sequence padded to `T` with the end of the text, which the causal
attention keeps out of every earlier position; `write_mels` stores the
features alone, `ℝ[128, 3000]`, for `Whisper.encode`. The command line
writes the features of `--count` samples from `--from`.
"""

import argparse
import json
import os
import struct
import sys
import wave

import numpy

PROMPT = "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"
RATE = 16000
VOCAB = 51866
MELS, FRAMES = 128, 3000


def samples(dataset):
    """`[(wav, transcript, duration)]` in the manifest's order."""
    folder = os.path.join(dataset, "dev-all-repack")
    out = []
    for item in json.load(open(os.path.join(dataset, "dev-all-repack.json"))):
        (f,) = item["files"]
        out.append((os.path.join(folder, os.path.basename(f["fname"])), item["transcript"], f["duration"]))
    return out


def audio(path):
    """The file's samples in [−1, 1), `float32`."""
    with wave.open(path, "rb") as w:
        if w.getnchannels() != 1 or w.getframerate() != RATE or w.getsampwidth() != 2:
            sys.exit(f"{path}: not 16-bit mono at {RATE} Hz")
        raw = w.readframes(w.getnframes())
    return (numpy.frombuffer(raw, dtype="<i2").astype(numpy.float32) / numpy.float32(32768.0))


def extractor(model_dir):
    from transformers import WhisperFeatureExtractor

    return WhisperFeatureExtractor.from_pretrained(model_dir)


def tokenizer(model_dir):
    from transformers import WhisperTokenizer

    return WhisperTokenizer.from_pretrained(model_dir)


def prompt_ids(tok):
    ids = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
    if any(i is None or i == tok.unk_token_id for i in ids):
        sys.exit("the tokenizer lacks a token of the prompt")
    return ids


def features(fe, paths):
    """`[N, 128, 3000]` `float32`, one window each."""
    x = fe([audio(p) for p in paths], sampling_rate=RATE, return_tensors="np").input_features
    if x.shape[1:] != (MELS, FRAMES) or x.dtype != numpy.float32:
        sys.exit(f"the features are {x.shape} {x.dtype}")
    return x


def write(path, mels, seqs, t, pad):
    """Utterances `(mel, ids)`, every `ids` padded to `t` with `pad`."""
    with open(path, "wb") as f:
        ty = f"(ℝ[{MELS}, {FRAMES}], idx[{VOCAB}][{t}])".encode()
        f.write(b"PSKD" + struct.pack("<H", 1) + struct.pack("<I", len(ty)) + ty + struct.pack("<Q", len(seqs)))
        for m, s in zip(mels, seqs):
            if len(s) > t:
                sys.exit(f"a sequence of {len(s)} tokens, the file holds {t}")
            f.write(numpy.asarray(m, dtype="<f8").tobytes())
            f.write(numpy.asarray(list(s) + [pad] * (t - len(s)), dtype="<u2").tobytes())


def write_mels(path, mels):
    with open(path, "wb") as f:
        ty = f"ℝ[{MELS}, {FRAMES}]".encode()
        f.write(b"PSKD" + struct.pack("<H", 1) + struct.pack("<I", len(ty)) + ty + struct.pack("<Q", len(mels)))
        for m in mels:
            f.write(numpy.asarray(m, dtype="<f8").tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--count", type=int, default=8)
    a = ap.parse_args()
    items = samples(a.dataset)[a.start:a.start + a.count]
    write_mels(a.out, features(extractor(a.model), [p for p, _, _ in items]))
    print(f"{a.out}: {len(items)} windows from {a.start}", file=sys.stderr)


if __name__ == "__main__":
    main()
