#!/bin/bash
# CB5 of plan 0.19.0 (presk D228): one input of each core benchmark through
# the exact reference at 128 bits, and the f64 run's gap to it under the
# program's static bound.
#
# A row is one entry on one input:
# resnet50        `ResNet50.apply` on the first image of val_map.txt (D225's)
# yolo11          `Yolo11.apply`, the three raw head outputs, on the first
#                 image of MLPerf's COCO subset (000000397133.jpg, 448x640,
#                 D226's)
# bert            `squad` on the first of the dev set's features (D227's)
# llama31-block   `block`, block 0 of Llama 3.1 8B, on the first CNN/DailyMail
#                 prompt's 422 token rows (D227's prompt 0)
# whisper-encoder `Encoder.apply` on the first LibriSpeech window (D226's)
# whisper-decoder `decode` on that window's transcript, against the encoder's
#                 exact states rounded to f64 (the row before must have run)
#
# Each row, in OUT/ROW/:
# 1. `presk calibrate --precision --bits 128 --result`: the envelope and the
#    exact result, one run on the reference interpreter, in a scope of its own
#    (MemoryMax=$MEM, no swap), timed by /usr/bin/time -v;
# 2. `presk check --precision --realize f64 --model all`: the bound by each
#    rule (k, normwise, cond; rss an estimate);
# 3. the f64 run natively (`presk run --out`);
# 4. `cb5.py gap`: the largest |f64 − exact| against the bounds.
# `cb5.py report` writes OUT/report.md from the rows that ran.
#
# The parts' checkpoints, Llama's block 0 and Whisper's two halves, are
# written by `hf_to_pskd.py --within … [--layer 0]` from the checkpoints the
# earlier steps read, and checked against the whole models' files byte for
# byte (`cb5.py parts`); the inputs are the earlier steps' files.
#
#   experiments/cb5.sh ROW [ROW…] | inputs | report
#
# PRESK names the binary (a copy under out/bin while rows run), OUT the
# outputs (out/cb5), S4, S5, S6 the records of steps 4, 5 and 6 on falicon.
set -u
cd "$(dirname "$0")/.."
P=${PRESK:-target/release/presk}
OUT=${OUT:-out/cb5}
S4=${S4:-out/step4-0.19.0}
S5=${S5:-out/step5-0.19.0}
S6=${S6:-out/step6-0.19.0}
LLAMA_CK=${LLAMA_CK:-$HOME/presk-data/benchmarks/llama31-8b}
WHISPER_CK=${WHISPER_CK:-$HOME/presk-data/benchmarks/whisper/model}
MEM=${MEM:-100G}
PY=.venv-hf/bin/python
mkdir -p "$OUT"
say() { echo "== $(date -Is) $*"; }

# program entry weights data then presk's options (dims, consts, samples)
row() {
  case $1 in
    resnet50) echo "examples/coverage/resnet50.psk ResNet50.apply $S4/resnet50_v1.psk.d $S4/cb2/images.psk.d --samples 1 --dim B=1" ;;
    yolo11) echo "examples/coverage/yolo11.psk Yolo11.apply $S5/yolo11/yolo11l.psk.d $S5/yolo11/cb2/images-448x640.psk.d --samples 1 --dim B=1 --const HN=14 --const WN=20" ;;
    bert) echo "examples/coverage/bert_squad.psk squad $S6/bert/bert-large-squad.psk.d $S6/bert/cb2/features.psk.d --samples 1 --dim B=1 --dim T=384" ;;
    llama31-block) echo "examples/coverage/llama31.psk block $OUT/llama31-block0.psk.d $OUT/llama31-x0.psk.d --samples 1 --dim B=1 --dim T=422" ;;
    whisper-encoder) echo "examples/coverage/whisper.psk Encoder.apply $OUT/whisper-encoder.psk.d $S5/whisper/cb2/mel000.psk.d --samples 1 --dim B=1 --dim T=87" ;;
    whisper-decoder) echo "examples/coverage/whisper.psk decode $OUT/whisper-decoder.psk.d $OUT/whisper-context0.psk.d --samples 1 --dim B=1 --dim T=87" ;;
    *) return 1 ;;
  esac
}

if [ "${1:-}" = inputs ]; then
  say inputs
  [ -f "$OUT/llama31-block0.psk.d" ] || $PY -I experiments/llama/hf_to_pskd.py "$LLAMA_CK" -o "$OUT/llama31-block0.psk.d" --program examples/coverage/llama31.psk \
    --model Block --map llama31 --within blocks --layer 0 --presk "$P" || exit 1
  [ -f "$OUT/whisper-encoder.psk.d" ] || $PY -I experiments/llama/hf_to_pskd.py "$WHISPER_CK" -o "$OUT/whisper-encoder.psk.d" --program examples/coverage/whisper.psk \
    --model Encoder --map whisper --within encoder --encoding f32 --presk "$P" || exit 1
  [ -f "$OUT/whisper-decoder.psk.d" ] || $PY -I experiments/llama/hf_to_pskd.py "$WHISPER_CK" -o "$OUT/whisper-decoder.psk.d" --program examples/coverage/whisper.psk \
    --model Decoder --map whisper --within decoder --encoding f32 --presk "$P" || exit 1
  $PY -I experiments/cb5.py parts --out "$OUT" --s5 "$S5" --s6 "$S6" || exit 1
  exit 0
fi
if [ "${1:-}" = report ]; then
  $PY -I experiments/cb5.py report --out "$OUT"
  exit $?
fi

for name in "$@"; do
  spec=$(row "$name") || { echo "no row $name"; exit 2; }
  # shellcheck disable=SC2086 # the options are words
  set -- $spec
  file=$1 entry=$2 w=$3 d=$4
  shift 4
  opts="$*"
  R=$OUT/$name
  mkdir -p "$R"
  if [ "$name" = whisper-decoder ] && [ ! -f "$d" ]; then
    $PY -I experiments/cb5.py context --out "$OUT" --utterance "$S5/whisper/cb2/utt000.psk.d" --states "$OUT/whisper-encoder/exact.json" || exit 1
  fi
  for f in "$w" "$d"; do [ -f "$f" ] || { echo "$name: no $f (run the inputs first)"; exit 1; }; done
  if [ ! -f "$R/exact.json" ]; then
    say "$name: calibrate at 128 bits"
    # shellcheck disable=SC2086
    /usr/bin/time -v -o "$R/calibrate.time" systemd-run --user --scope -q -p MemoryMax="$MEM" -p MemorySwapMax=0 \
      $P calibrate --precision "$file" --entry "$entry" --weights "$w" --data "$d" $opts --bits 128 \
      --out "$R/envelope.json.tmp" --result "$R/exact.json.tmp" > "$R/calibrate.txt" 2>&1 < /dev/null \
      && mv "$R/envelope.json.tmp" "$R/envelope.json" && mv "$R/exact.json.tmp" "$R/exact.json"
    grep -E "Elapsed|Maximum resident|Exit status" "$R/calibrate.time"
    [ -f "$R/exact.json" ] || { echo "$name: the calibration failed: $R/calibrate.txt"; exit 1; }
  fi
  say "$name: the bound"
  $P check --precision "$R/envelope.json" "$file" --realize f64 --model all > "$R/bound.txt" 2> "$R/bound.err" < /dev/null || { cat "$R/bound.err"; exit 1; }
  cat "$R/bound.txt"
  say "$name: f64 natively"
  # shellcheck disable=SC2086
  /usr/bin/time -v -o "$R/f64.time" $P run "$file" --entry "$entry" --weights "$w" --data "$d" $opts --backend native --realize f64 \
    --out "$R/f64.psk.d" > "$R/f64.log" 2>&1 < /dev/null || { cat "$R/f64.log"; exit 1; }
  $PY -I experiments/cb5.py gap --row "$R" || exit 1
done
