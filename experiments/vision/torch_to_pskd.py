"""A PyTorch model's tensors as a presk checkpoint (plan 0.19.0 §3.5).

    torch_to_pskd.py STATE.pt OUT --program P.psk --model M --map MAP.json

writes the tensors of a `state_dict` saved by `torch.save` (read with
`weights_only=True`: tensors only, no object of the file is run) as one
sample of `params M`, every leaf of the tree in presk's order (`presk dump
--stage elab`), each from the tensor `MAP.json` names for its path, in its
own layout. A module's states are buffers in PyTorch, a BatchNorm's
`running_mean` and `running_var`, and leaves of the tree in presk: the map
names them as it names the parameters. A tensor the map does not name, a
BatchNorm's `num_batches_tracked` for one, is left out; a leaf it does not
name, or whose tensor has another shape, stops the conversion.

`write(...)` is the same from a `state_dict` in memory, what
`resnet20_step.py` calls on the reference's initialization.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pskd  # noqa: E402


def values(state, mapping, layout):
    """`{path: [floats]}` for every leaf of `layout`, from `state`."""
    out = {}
    for path, shape in layout:
        key = mapping.get(path)
        if key is None:
            sys.exit(f"the map names no tensor for the leaf `{path}`")
        if key not in state:
            sys.exit(f"`{path}`: the state has no tensor `{key}`")
        t = state[key].detach().to("cpu").double()
        if list(t.shape) != list(shape):
            sys.exit(f"`{path}` is {shape} in presk, `{key}` is {list(t.shape)}")
        out[path] = t.flatten().tolist()
    return out


def write(path, model, layout, state, mapping):
    pskd.write_params(path, model, layout, values(state, mapping, layout))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("state")
    ap.add_argument("out")
    ap.add_argument("--program", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--map", required=True, help="JSON object: presk leaf path → state_dict key")
    ap.add_argument("--presk", default="target/release/presk")
    ap.add_argument("--const", action="append", default=[])
    a = ap.parse_args()
    import torch

    state = torch.load(a.state, map_location="cpu", weights_only=True)
    mapping = json.load(open(a.map))
    layout = pskd.leaves(a.presk, a.program, a.model, a.const)
    write(a.out, a.model, layout, state, mapping)
    print(f"{a.out}: {len(layout)} leaves of params {a.model} from {a.state}", file=sys.stderr)


if __name__ == "__main__":
    main()
