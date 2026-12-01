#!/bin/bash
# CB6 of plan 0.19.0 (presk D228), reported: ResNet-50's logits
# (`ResNet50.apply` of examples/coverage/resnet50.psk on MLPerf's weights)
# solved at ε*(δ = 1 %) read off the exact margins of a calibration sample of
# images (D118's method, D186's form), the realization judged on held-out
# images: its gap against the budget, the decisions it changes, its bytes
# against all-f32's; and at MLPerf's δ beside it, 1 % of the reference's
# 76.46 % top-1 (0.7646 %, the user's choice of 2026-11-22), with each
# realization's top-1.
#
# The images (D225's choice 2): held-out, CB4's 1 000, the first of
# val_map.txt, CB4's own files; the calibration sample, the NC images after
# them, preprocessed by the harness's own `pre_process_vgg` as CB4's were.
#
# The stages, each reusing the outputs that exist:
# images    the calibration sample's files (cb6.py images), the jobs' list
# exact     every image through the reference at 128 bits, one image a run,
#           JOBS runs side by side, each in a scope of its own (8 GB, no
#           swap); `--digits 30`; then each run's logits as two doubles and
#           its exact decision (cb6.py exact)
# eps       the calibration sample's margins, ε*(δ) for DELTAS (cb6.py eps)
# calibrate the envelope on NE calibration images at 128 bits, alone, the
#           batch axis bound by the samples read (with `--dim B=NE` beside
#           `--samples NE` compiler 0.19.0 runs the whole calibration, then
#           stops in the count of one sample's elements, E7001, D228)
# solve     for each δ of SOLVES, `presk solve --budget-abs ε*(δ)` under the
#           one menu (f64, f32, bf16, int8, int4), `--narrow measured --sweep
#           f64 --measure native`, as D187's solves at ε*(δ), into solve-δ
# measure   each solved realization, all-f32 and all-f64 natively on the
#           held-out images, 50 a run, one thread a run (cb6.py measure)
# report    report.md (cb6.py report)
#
#   experiments/cb6.sh [images|exact|eps|calibrate|solve|measure|report|all]
#
# A solve of its own (D228's addendum, the user's "Do both (d) and (e)",
# 2026-11-23): TAG names it, into solve-TAG-δ and realizations
# solved-TAG-δ, which the measure stage then runs alone; MENU replaces the
# menu and SOLVE_ARGS adds options, e.g. TAG=rule2-off SOLVE_ARGS="--min-gain
# 0" (rule 2 off, D169) or TAG=menu-f32 MENU=f64,f32. SOLVE_MEM is the
# solve's memory scope (60G).
#
# REF names the harness's inference/mlperf_resnet50/python, VAL ImageNet's
# validation images with val_map.txt, S4 step 4's record (its converted
# weights and CB4's image files), OUT the outputs, PRESK the binary.
set -u
cd "$(dirname "$0")/.."
P=${PRESK:-target/release/presk}
OUT=${OUT:-out/cb6}
S4=${S4:-out/step4-0.19.0}
REF=${REF:-}
VAL=${VAL:-$HOME/presk-data/benchmarks/imagenet/val}
W=${W:-$S4/resnet50_v1.psk.d}
NH=${NH:-1000}
NC=${NC:-1000}
NE=${NE:-4}
JOBS=${JOBS:-12}
DELTAS=${DELTAS:-1e-1 3e-2 1e-2 7.646e-3}
SOLVES=${SOLVES:-1e-2 7.646e-3}
MENU=${MENU:-f64,f32,bf16,int8,int4}
TAG=${TAG:-}
SOLVE_ARGS=${SOLVE_ARGS:-}
SOLVE_MEM=${SOLVE_MEM:-60G}
# δ as cb6.py's margins.json keys it (Python's str of the float)
key() { python3 -c "import sys; print(str(float(sys.argv[1])))" "$1"; }
STAGE=${1:-all}
PROG=examples/coverage/resnet50.psk
ENTRY=ResNet50.apply
PY=.venv/bin/python
mkdir -p "$OUT"
want() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }
say() { echo "== $(date -Is) $*"; }
[ -f "$W" ] || { echo "no $W: run resnet50_check.py cb2 first (step 4)"; exit 2; }

if want images; then
  say images
  if [ "$(ls "$OUT"/cal/images*.psk.d 2>/dev/null | wc -l)" -lt $(((NC + 49) / 50)) ]; then
    [ -n "$REF" ] || { echo "REF: the harness's inference/mlperf_resnet50/python"; exit 2; }
    $PY -I experiments/cb6.py images --reference "$REF" --val "$VAL" --out "$OUT" --from "$NH" --count "$NC" || exit 1
  fi
  $PY -I experiments/cb6.py jobs --out "$OUT" --heldout "$S4/cb4" --count "$NH" --cal-from "$NH" --cal-count "$NC" || exit 1
fi

if want exact; then
  say "exact: $(wc -l < "$OUT/jobs.txt") images, $JOBS at a time"
  mkdir -p "$OUT/exact"
  one() {
    i=$1 f=$2 k=$3
    o=$(printf '%s/exact/%05d' "$OUT" "$i")
    [ -f "$o.json" ] && return 0
    systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
      "$P" run "$PROG" --entry "$ENTRY" --dim B=1 --weights "$W" --data "$f" --from "$k" --samples 1 \
      --backend interp --bits 128 --json --result-only --digits 30 > "$o.json.tmp" 2> "$o.err" < /dev/null \
      && mv "$o.json.tmp" "$o.json" && rm -f "$o.err"
  }
  export -f one
  export OUT P PROG ENTRY W
  xargs -P "$JOBS" -L 1 bash -c 'one "$@"' _ < "$OUT/jobs.txt"
  n=$(ls "$OUT"/exact/[0-9]*.json 2>/dev/null | wc -l)
  echo "$n exact runs of $(wc -l < "$OUT/jobs.txt")"
  $PY -I experiments/cb6.py exact --out "$OUT" || exit 1
fi

if want eps; then
  say eps
  $PY -I experiments/cb6.py eps --out "$OUT" --deltas "$DELTAS" || exit 1
fi

ENV=$OUT/envelope/envelope.json
if want calibrate && [ ! -f "$ENV" ]; then
  say "calibrate on $NE calibration images"
  mkdir -p "$OUT/envelope"
  /usr/bin/time -v -o "$OUT/envelope/calibrate.time" systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 \
    "$P" calibrate --precision "$PROG" --entry "$ENTRY" --weights "$W" --data "$(printf '%s/cal/images%05d.psk.d' "$OUT" "$NH")" \
    --samples "$NE" --bits 128 --out "$ENV.tmp" > "$OUT/envelope/calibrate.txt" 2>&1 < /dev/null && mv "$ENV.tmp" "$ENV"
  grep -E "Elapsed|Maximum resident|Exit status" "$OUT/envelope/calibrate.time"
  [ -f "$ENV" ] || { echo "the calibration failed: $OUT/envelope/calibrate.txt"; exit 1; }
fi

if want solve; then
  for dl in $SOLVES; do
    k=$(key "$dl")
    S=$OUT/solve-${TAG:+$TAG-}$k
    [ -f "$S/solved.json" ] && continue
    eps=$(python3 -c "import json, sys; print(repr(json.load(open(sys.argv[1]))['calibration']['eps'][sys.argv[2]]['eps_cp']))" "$OUT/margins.json" "$k") || exit 1
    say "solve at ε*($dl) = $eps"
    mkdir -p "$S"
    # shellcheck disable=SC2086  # SOLVE_ARGS is split on purpose
    /usr/bin/time -v -o "$S/solve.time" systemd-run --user --scope -q -p MemoryMax="$SOLVE_MEM" -p MemorySwapMax=0 \
      "$P" solve "$PROG" --precision "$ENV" --budget-abs "$eps" --menu "$MENU" --narrow measured \
      --sweep f64 --measure native --weights "$W" --sites 40 $SOLVE_ARGS --out "$S/solved.json.tmp" > "$S/solve.txt" 2>&1 < /dev/null \
      && mv "$S/solved.json.tmp" "$S/solved.json"
    grep -E "Elapsed|Maximum resident|Exit status" "$S/solve.time"
    grep -E "^  (measured|parameters|cost|narrowing)" "$S/solve.txt"
    [ -f "$S/solved.json" ] || { echo "the solve failed: $S/solve.txt"; exit 1; }
  done
fi

if want measure; then
  names=""
  [ -n "$TAG" ] || names="f32 f64"
  for dl in $SOLVES; do names="$names solved-${TAG:+$TAG-}$(key "$dl")"; done
  for name in $names; do
    case $name in solved-*) R=@$OUT/solve-${name#solved-}/solved.json ;; *) R=$name ;; esac
    d=$OUT/run/$name
    mkdir -p "$d"
    say "measure $name"
    for ((k = 0; k < NH; k += 50)); do
      o=$(printf '%s/%05d' "$d" "$k")
      [ -f "$o.npy" ] && continue
      "$P" run "$PROG" --entry "$ENTRY" --dim B=50 --weights "$W" --data "$(printf '%s/cb4/images%05d.psk.d' "$S4" "$k")" \
        --backend native --realize "$R" --threads 1 --json --result-only --digits 17 > "$o.json" 2> "$o.err" < /dev/null || { cat "$o.err"; exit 1; } &
      while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
    done
    wait
    $PY -I - "$d" "$NH" <<'EOF'
import json, os, sys
import numpy as np
d, n = sys.argv[1], int(sys.argv[2])
def flat(x, out):
    if isinstance(x, list):
        for y in x:
            flat(y, out)
    else:
        out.append(float(x))
for k in range(0, n, 50):
    p = os.path.join(d, f"{k:05d}")
    if os.path.exists(p + ".npy"):
        continue
    v = []
    flat(json.load(open(p + ".json"))["result"]["data"], v)
    np.save(p + ".npy", np.array(v, dtype=np.float64).reshape(-1, 1001))
    os.remove(p + ".json")
EOF
    $PY -I experiments/cb6.py measure --out "$OUT" --name "$name" || exit 1
  done
fi

if want report; then
  $PY -I experiments/cb6.py report --out "$OUT"
fi
