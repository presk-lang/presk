"""CB3 (a): ResNet-20's training step in presk against PyTorch's, in float64.

    resnet20_step.py --reference RESNET_PY --cifar DIR --out OUT [--batch 128]
                     [--seed 0] [--presk target/release/presk] [--backend native]

Plan 0.19.0 §4, CB3 (a), step 3 (D224). The reference is the benchmark
harness's `resnet.py`, its `ResNet20` an `nn.Module` (its file also imports
`torchvision` for its data, which this script does not need: a stand-in
module takes its place when `torchvision` is missing). The step:

1. `torch.manual_seed(seed)`, then `ResNet20()` in float64: PyTorch's own
   initialization, written by `torch_to_pskd.py` as `OUT/init.psk.d`, the
   BatchNorm buffers included, in `examples/coverage/resnet20.psk`'s leaf
   order;
2. the first `batch` images of CIFAR-10's training split, normalized as the
   reference's validation transform does, as `OUT/batch.psk.d`
   (`cifar_to_pskd.py`), and read back for PyTorch, so that both read the
   same binary64 numbers;
3. PyTorch's step: `model.train()`, `nn.CrossEntropyLoss`,
   `torch.optim.SGD(lr = 0.1, momentum = 0.9, weight_decay = 5e-4)`, one
   `backward` and one `step`; the new parameters, the momentum buffers and
   the running statistics;
4. presk's: `presk train resnet20.psk --weights OUT/init.psk.d --data
   OUT/batch.psk.d --steps 1 --optimizer-state`, the batch the run's
   pipeline makes of the file's `batch` samples (its shuffle permutes them,
   which no sum over the batch depends on), in `f64` on `--backend`;
5. each tensor compared: CB3 (a) holds when every one is within 10⁻⁸ of its
   largest absolute value, the reference's, the momentum buffers of the
   parameters and the states of the tree among them.

Writes `OUT/report.json` and `OUT/report.md`, and exits 1 when CB3 (a) fails.
"""

import argparse
import array
import importlib.util
import json
import os
import subprocess
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pskd  # noqa: E402
import torch_to_pskd  # noqa: E402

PROGRAM = "examples/coverage/resnet20.psk"
MODEL = "ResNet20"
BOUND = 1e-8


def mapping():
    """presk's leaf path → the reference's `state_dict` key."""
    m = {}

    def conv(p, t):
        m[f"{p}.k"] = f"{t}.weight"

    def bn(p, t):
        for a, b in [("weight", "weight"), ("bias", "bias"), ("mean", "running_mean"), ("var", "running_var")]:
            m[f"{p}.{a}"] = f"{t}.{b}"

    conv("stem", "stem.0")
    bn("stem_bn", "stem.1")
    for stage in (1, 2, 3):
        for b in range(3):
            p, t = f"l{stage}b{b}", f"layer{stage}.{b}"
            conv(f"{p}.conv1", f"{t}.conv1")
            bn(f"{p}.bn1", f"{t}.bn1")
            conv(f"{p}.conv2", f"{t}.conv2")
            bn(f"{p}.bn2", f"{t}.bn2")
            if stage > 1 and b == 0:
                conv(f"{p}.sc", f"{t}.shortcut.0")
                bn(f"{p}.sc_bn", f"{t}.shortcut.1")
    m["fc_w"] = "fc.weight"
    m["fc_b"] = "fc.bias"
    return m


def reference_model(path):
    """`ResNet20` from the reference's file, `torchvision` stood in for when missing."""
    try:
        import torchvision  # noqa: F401
    except ImportError:

        class Anything:
            def __init__(self, *a, **k):
                pass

            def __call__(self, *a, **k):
                return Anything()

            def __getattr__(self, name):
                return Anything()

        stub = types.ModuleType("torchvision")
        stub.datasets, stub.transforms = Anything(), Anything()
        sys.modules["torchvision"] = stub
    spec = importlib.util.spec_from_file_location("resnet_reference", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ResNet20


def read_batch(path, count):
    """The images and labels of a `(ℝ[3, 32, 32], idx[10])` file."""
    raw = open(path, "rb").read()
    n = int.from_bytes(raw[6:10], "little")
    pos = 18 + n
    xs, ys = [], []
    for _ in range(count):
        a = array.array("d")
        a.frombytes(raw[pos:pos + 3072 * 8])
        xs.append(list(a))
        ys.append(raw[pos + 3072 * 8])
        pos += 3072 * 8 + 1
    return xs, ys


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--reference", required=True, help="the harness's resnet.py")
    ap.add_argument("--cifar", required=True, help="the extracted cifar-10-batches-py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--presk", default="target/release/presk")
    ap.add_argument("--backend", default="native")
    a = ap.parse_args()
    import torch

    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.set_default_dtype(torch.float64)
    model = reference_model(a.reference)().double()
    layout = pskd.leaves(a.presk, PROGRAM, MODEL)
    m = mapping()
    init = os.path.join(a.out, "init.psk.d")
    torch_to_pskd.write(init, MODEL, layout, model.state_dict(), m)
    data = os.path.join(a.out, "batch.psk.d")
    subprocess.run([sys.executable, "-I", os.path.join(HERE, "cifar_to_pskd.py"), a.cifar, data, "--count", str(a.batch)], check=True)
    xs, ys = read_batch(data, a.batch)
    x = torch.tensor(xs).reshape(a.batch, 3, 32, 32)
    y = torch.tensor(ys, dtype=torch.long)

    # PyTorch's step.
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    t0 = time.perf_counter()
    loss = torch.nn.CrossEntropyLoss()(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    torch_s = time.perf_counter() - t0
    state = model.state_dict()
    named = dict(model.named_parameters())
    bufs = {k: opt.state[p]["momentum_buffer"] for k, p in named.items()}

    # presk's.
    ck = os.path.join(a.out, "presk")
    cmd = [a.presk, "train", PROGRAM, "--weights", init, "--data", data, "--steps", "1", "--backend", a.backend, "--realize", "f64", "--ckpt", ck, "--optimizer-state", "--json"]
    t0 = time.perf_counter()
    run = subprocess.run(cmd, capture_output=True, text=True)
    presk_s = time.perf_counter() - t0
    open(os.path.join(a.out, "presk-train.log"), "w").write(run.stdout + run.stderr)
    if run.returncode != 0:
        sys.exit(f"presk train failed ({run.returncode}):\n{run.stderr}")
    theta = pskd.read_params(os.path.join(ck, "final.psk.d"), layout)
    buffer = pskd.read_params(os.path.join(ck, "final.opt.psk.d"), layout)
    presk_loss = json.loads(run.stdout)["log"][-1]["loss"]

    rows = []
    for path, shape in layout:
        key = m[path]
        ref = state[key].flatten().tolist()
        is_state = key.endswith("running_mean") or key.endswith("running_var")
        pairs = [("θ'" if not is_state else "state", theta[path], ref)]
        if not is_state:
            pairs.append(("b'", buffer[path], bufs[key].flatten().tolist()))
        for what, got, want in pairs:
            big = max(abs(v) for v in want) or 1.0
            gap = max(abs(g - w) for g, w in zip(got, want)) / big
            rows.append({"leaf": path, "reference": key, "what": what, "elements": len(want), "largest": big, "gap": gap})
    worst = max(r["gap"] for r in rows)
    holds = worst <= BOUND
    report = {
        "statement": "CB3 (a)",
        "bound": BOUND,
        "holds": holds,
        "worst": worst,
        "batch": a.batch,
        "seed": a.seed,
        "backend": a.backend,
        "loss": {"pytorch": loss.item(), "presk": presk_loss},
        "seconds": {"pytorch": torch_s, "presk_train": presk_s},
        "torch": torch.__version__,
        "rows": rows,
    }
    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write(f"# CB3 (a): ResNet-20's SGD step, presk against PyTorch in float64\n\n")
        f.write(f"Batch of {a.batch} CIFAR-10 training images, seed {a.seed}, presk on `{a.backend}` in `f64`, torch {torch.__version__}.\n\n")
        f.write(f"Loss: PyTorch {loss.item():.17g}, presk {presk_loss}.\n\n")
        f.write(f"Worst gap, relative to each tensor's largest absolute value: {worst:.3e}, bound {BOUND:g}: **{'holds' if holds else 'fails'}**.\n\n")
        f.write("| leaf | reference | value | elements | gap |\n|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| `{r['leaf']}` | `{r['reference']}` | {r['what']} | {r['elements']} | {r['gap']:.3e} |\n")
    print(f"CB3 (a): {len(rows)} tensors, worst gap {worst:.3e} (bound {BOUND:g}): {'holds' if holds else 'FAILS'}; loss PyTorch {loss.item():.12g}, presk {presk_loss}")
    sys.exit(0 if holds else 1)


if __name__ == "__main__":
    main()
