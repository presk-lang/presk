#!/bin/bash
# CB7 of plan 0.19.0 (step 4, D225), reported: what a convolution costs
# untiled. ResNet-50's forward pass (`ResNet50.apply` of
# examples/coverage/resnet50.psk) at batch 1 in f32 on MLPerf's weights,
# natively, on the LLVM backend and in the exported C (GCC 16.2), against
# the reference `resnet50_native.py` in PyTorch's eager mode, on the same
# ten X925 cores.
#
# Each presk side under two layouts: the default, untiled, which divides no
# launch among threads; and the plan `presk plan` gives with the frozen
# profile (FROZEN), which divides the nests it can among ten workers and
# tiles the dense layer, not the convolutions, whose six-axis contractions
# the layout space has no tile for.
#
# Every row: ten X925 (taskset -c 5-9,15-19); D126's protocol, PROCS
# processes per row (5), the rows alternated round by round, each process a
# warm-up call and REPEAT (7) timed ones, its median and fastest; per row
# the median of the medians and the fastest. `presk bench --native-only
# --plan-only --threads 10` for the two backends, the C program's own `-r`
# loop under OMP_NUM_THREADS=10 and GOMP_SPINCOUNT=8M (T4's row of record,
# as FC4's), `resnet50_torch_time.py` under 10 threads for PyTorch. Inputs:
# the weights (`onnx_to_pskd.py --map resnet50`) and the image batch the C
# export draws from its seed, the same on every side (PyTorch reads the
# export's `conformance/inputs.psk.d`; `presk bench` draws it from the same
# seed). Every C program is checked against the native backend bit for bit
# (C1), and PyTorch's logits are compared with the native backend's.
#
#   experiments/vision/cb7.sh [prep|time|report|all]
#
# REF is the harness's inference/mlperf_resnet50/python, ONNX MLPerf's
# resnet50_v1.onnx. `time` must run alone on falicon.
set -u -o pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
PRESK=${PRESK:-target/release/presk}
case $PRESK in /*) ;; *) PRESK=$ROOT/$PRESK ;; esac
PY=${PY:-$ROOT/.venv/bin/python}
OUT=${OUT:-out/step4-0.19.0/cb7}
case $OUT in /*) ;; *) OUT=$ROOT/$OUT ;; esac
REF=${REF:?REF: the harness's inference/mlperf_resnet50/python}
ONNX=${ONNX:?ONNX: MLPerf's resnet50_v1.onnx}
WEIGHTS=${WEIGHTS:-$(dirname "$OUT")/resnet50_v1.psk.d}
PROCS=${PROCS:-5}
REPEAT=${REPEAT:-7}
CORES=${CORES:-5-9,15-19}
G16=$ROOT/.gcc/bin/gcc
G16LIB=$(dirname "$("$G16" -print-file-name=libgomp.so)")
FROZEN=${FROZEN:-$HOME/presk-data/ra4-model-0.8.0/profile.json}
PROGRAM=examples/coverage/resnet50.psk
FWD=("$PROGRAM" --entry ResNet50.apply --dim B=1 --weights "$WEIGHTS")
CFLAGS_C="-std=c11 -ffp-contract=off -O2 -Wall -Wextra -fopenmp"
P=$OUT/plans
C=$OUT/c
mkdir -p "$OUT/log" "$OUT/times" "$P" "$C"
say() { echo "== $(date -Is) $*"; }
for f in "$PRESK" "$PY" "$G16" "$FROZEN" "$REF/resnet50_native.py" "$ONNX"; do
    [ -e "$f" ] || { echo "cb7.sh: missing $f" >&2; exit 1; }
done

# --- prep: weights, plans, exports, builds (not timed) ------------------------
c_export() { # name: export under the plan P/name.json, build with GCC 16.2, C1
    local d=$C/$1 a
    if [ ! -f "$d/conformance/native.psk.d" ]; then
        "$PRESK" export "${FWD[@]}" --target c --plan "@$P/$1.json" --threads 10 --no-exact -o "$d" > "$C/$1.log" 2>&1 || { echo "export $1 failed: $C/$1.log"; exit 1; }
    fi
    # shellcheck disable=SC2086 # the flags are words
    (cd "$d" && "$G16" $CFLAGS_C -o model main.c model.c presk_rt.c presk_libm.c -lm) || { echo "build $1 failed"; exit 1; }
    a=$(c_args "$d" conformance/c1.psk.d)
    (cd "$d" && eval "LD_LIBRARY_PATH=$G16LIB OMP_NUM_THREADS=10 ./model $a" && cmp -s conformance/c1.psk.d conformance/native.psk.d) \
        || { echo "$1: C1 fails"; exit 1; }
    echo "$1: built by GCC 16.2, C1 holds" | tee -a "$OUT/c1.txt"
}
c_args() { # dir out: the program's arguments as its check.sh gives them
    grep '^\./model ' "$1/conformance/check.sh" | sed "s#^\./model ##; s#conformance/out.psk.d#$2#"
}
prep() {
    if [ ! -s "$WEIGHTS" ]; then
        say "MLPerf's weights"
        "$PY" -I experiments/vision/onnx_to_pskd.py "$ONNX" "$WEIGHTS" --program "$PROGRAM" --model ResNet50 --map resnet50 --presk "$PRESK" || exit 1
    fi
    echo '{"realization": "f32", "layout": {}}' > "$P/default.json"
    say "the plan (the frozen profile)"
    "$PRESK" plan "${FWD[@]:0:5}" --realize f32 --profile "$FROZEN" --out "$P/plan.json" > "$P/plan.log" 2>&1 || { echo "plan failed: $P/plan.log"; exit 1; }
    : > "$OUT/c1.txt"
    say "the C programs"
    c_export default
    c_export plan
    cmp "$C/default/conformance/inputs.psk.d" "$C/plan/conformance/inputs.psk.d" || { echo "the two exports' inputs differ"; exit 1; }
    grep -h "^presk export" "$C"/*.log > "$OUT/exports.txt"
    say "PyTorch's logits against the native backend's"
    "$PY" -I experiments/vision/resnet50_torch_time.py --reference "$REF" --onnx "$ONNX" --inputs "$C/default/conformance/inputs.psk.d" \
        --repeat 1 --logits "$OUT/pytorch-logits.npy" > "$OUT/log/pytorch-logits.log" 2>&1 || { echo "pytorch failed"; exit 1; }
    "$PY" -I - "$C/default/conformance/native.psk.d" "$OUT/pytorch-logits.npy" <<'EOF' | tee "$OUT/agree.txt"
import sys, numpy
raw = open(sys.argv[1], "rb").read()
n = int.from_bytes(raw[6:10], "little")
native = numpy.frombuffer(raw[18 + n:], dtype="<f8")
torch = numpy.load(sys.argv[2]).astype(numpy.float64).reshape(-1)
gap = numpy.abs(native - torch).max() / numpy.abs(native).max()
print(f"PyTorch float32 against presk's native f32 on the timing input: largest gap {gap:.3e} of the largest logit; top-1 {int(torch.argmax())} and {int(native.argmax())}")
EOF
    touch "$OUT/prep.done"
}

# --- time: the rows, alone ------------------------------------------------------
# key | how | layout
ROWS=(
    "native.default|bench|default"  "native.plan|bench|plan"
    "llvm.default|bench --llvm|default"  "llvm.plan|bench --llvm|plan"
    "c.default|c|default"  "c.plan|c|plan"
    "pytorch|py|-"
)
row() { # round key how layout
    local r=$1 key=$2 how=$3 what=$4 log=$OUT/log/$2.$1.log res
    case $how in
        bench*)
            local flag=${how#bench}
            # shellcheck disable=SC2086 # the flag is a word or none
            taskset -c "$CORES" "$PRESK" bench "${FWD[@]}" --plan "@$P/$what.json" $flag --native-only --plan-only --warmup 1 --repeat "$REPEAT" --threads 10 > "$log" 2>&1
            res=$(awk '/ plan / { print $(NF-2), $(NF-1) }' "$log")
            ;;
        c)
            local d=$C/$what a
            a=$(c_args "$d" conformance/time.psk.d)
            (cd "$d" && eval "LD_LIBRARY_PATH=$G16LIB OMP_NUM_THREADS=10 GOMP_SPINCOUNT=8M taskset -c $CORES ./model -r $REPEAT $a") > "$log" 2>&1
            res=$(sed -n 's/.*median \([0-9.]*\) ms, best \([0-9.]*\) ms.*/\1 \2/p' "$log")
            ;;
        py)
            taskset -c "$CORES" "$PY" -I experiments/vision/resnet50_torch_time.py --reference "$REF" --onnx "$ONNX" \
                --inputs "$C/default/conformance/inputs.psk.d" --threads 10 --warmup 1 --repeat "$REPEAT" > "$log" 2>&1
            res=$(sed -n 's/.*median \([0-9.]*\) ms, best \([0-9.]*\) ms.*/\1 \2/p' "$log")
            ;;
    esac
    [ -n "$res" ] || res="failed -"
    echo "$r $key $res" | tee -a "$OUT/times/rows.txt"
}
machine() {
    {
        echo "date $(date -Iseconds)"
        echo "presk $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- crates experiments || echo -dirty), $("$PRESK" --version), sha256 $(sha256sum "$PRESK" | cut -c1-16)"
        echo "kernel $(uname -sr), $(nproc) cores"
        echo "load $(cut -d' ' -f1-3 /proc/loadavg)"
        "$G16" --version | sed -n 1p
        echo "c flags $CFLAGS_C"
        "$PY" -I -c "import torch; print('torch', torch.__version__); print(torch.__config__.parallel_info())"
    } >> "$OUT/machine.txt"
}
timed() {
    [ -f "$OUT/prep.done" ] || { echo "time: run the phase prep first"; exit 1; }
    : > "$OUT/times/rows.txt"
    : > "$OUT/machine.txt"
    machine
    for r in $(seq 1 "$PROCS"); do
        say "round $r of $PROCS"
        for spec in "${ROWS[@]}"; do
            IFS='|' read -r key how what <<< "$spec"
            row "$r" "$key" "$how" "$what"
        done
    done
    echo "load after $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/machine.txt"
}

# --- report ---------------------------------------------------------------------
report() {
    "$PY" -I - "$OUT" <<'EOF' > "$OUT/report.md"
import collections, statistics, sys
out = sys.argv[1]
med, best = collections.defaultdict(list), collections.defaultdict(list)
for line in open(f"{out}/times/rows.txt"):
    r, key, m, b = line.split()
    if m != "failed":
        med[key].append(float(m)); best[key].append(float(b))
rows = {k: (statistics.median(v), min(best[k]), len(v)) for k, v in med.items()}
torch = rows["pytorch"][0]
print("# CB7: ResNet-50's forward pass at batch 1 in f32, against `resnet50_native.py` in PyTorch's eager mode\n")
print(open(f"{out}/machine.txt").read().replace("\n", "  \n"))
print(open(f"{out}/agree.txt").read())
print("| row | processes | median of the medians, ms | fastest, ms | against PyTorch (medians) |\n|---|---|---|---|---|")
names = {"native.default": "native, default layout", "native.plan": "native, the plan", "llvm.default": "LLVM, default layout",
         "llvm.plan": "LLVM, the plan", "c.default": "C (GCC 16.2), default layout", "c.plan": "C (GCC 16.2), the plan",
         "pytorch": "PyTorch eager, `resnet50_native.py`"}
for k in names:
    if k in rows:
        m, b, n = rows[k]
        print(f"| {names[k]} | {n} | {m:.3f} | {b:.3f} | {m / torch:.2f}× |")
EOF
    cat "$OUT/report.md"
}

case ${1:-all} in
    prep) prep ;;
    time) timed ;;
    report) report ;;
    all) prep; timed; report ;;
    *) echo "usage: experiments/vision/cb7.sh [prep|time|report|all]" >&2; exit 2 ;;
esac
say "done ${1:-all}"
