"""An ONNX model's initializers as a presk checkpoint (plan 0.19.0 §3.5).

    onnx_to_pskd.py MODEL.onnx OUT --program P.psk --model M --map resnet50|MAP.json
                    [--presk target/release/presk] [--const NAME=N]...

writes the initializers of an ONNX graph, read by the `onnx` package, as one
sample of `params M`, every leaf of the tree in presk's order (`presk dump
--stage elab`), each from the initializer the map names for its path, in
its own layout, its float32 values exact in binary64. A leaf the map does
not name, an initializer the graph does not hold or one of another shape
stops the conversion, and so does an initializer of more than four elements
that no leaf reads: a weight left out.

`--map resnet50` is MLPerf's ResNet-50 v1.5 (`resnet50_v1.onnx`, the
TensorFlow model converted with BatchNorm folded, "fused_bn") onto
`examples/coverage/resnet50.psk`. Its convolutions are numbered in the
order the TensorFlow builder made them: the stem is `conv2d`, and a
stage's first block makes its projection before its three convolutions,
so stage 1's first block is `conv2d_1` (the projection) and `conv2d_2` to
`conv2d_4`, its second `conv2d_5` to `conv2d_7`, and so on to `conv2d_52`;
the dense layer is `dense`. With it the converter also checks each
convolution node's strides, padding and kernel against the program's
module, so that a wrong map stops it rather than giving another network.

`write(...)` is the same from a graph in memory, what `resnet50_check.py`
calls.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pskd  # noqa: E402

# ResNet-50 v1.5's stages: (blocks, width), the channels four times the width.
STAGES = [(3, 64), (4, 128), (6, 256), (3, 512)]


def resnet50_layers():
    """`[(presk prefix, TF layer name, stride, pad, kernel)]`, every layer."""
    out = [("stem", "conv2d", 2, 3, 7)]
    k = 1
    for s, (n, _) in enumerate(STAGES):
        for i in range(n):
            p = f"l{s + 1}b{i}"
            stride = 2 if i == 0 and s > 0 else 1
            if i == 0:
                out.append((f"{p}.downsample", f"conv2d_{k}", stride, 0, 1))
                k += 1
            for c, (st, pad, ker) in zip(("conv1", "conv2", "conv3"), [(1, 0, 1), (stride, 1, 3), (1, 0, 1)]):
                out.append((f"{p}.{c}", f"conv2d_{k}", st, pad, ker))
                k += 1
    return out


def resnet50_map():
    """presk's leaf path → the initializer's name, and the convolutions'
    attributes `{weight initializer: (strides, pads, kernel)}`."""
    m, attrs = {}, {}
    for p, t, stride, pad, ker in resnet50_layers():
        w = f"resnet_model/{t}/Conv2D_weights_fused_bn"
        m[f"{p}.k"] = w
        m[f"{p}.b"] = f"resnet_model/{t}/Conv2D_bias_fused_bn"
        attrs[w] = ([stride] * 2, [pad] * 4, [ker] * 2)
    m["fc_w"] = "resnet_model/dense/kernel/read:0"
    m["fc_b"] = "resnet_model/dense/bias/read:0"
    return m, attrs


def check_convs(graph, attrs):
    """Each named convolution's strides, pads and kernel are `attrs`'."""
    import onnx

    seen = set()
    for node in graph.node:
        if node.op_type != "Conv" or node.input[1] not in attrs:
            continue
        a = {x.name: onnx.helper.get_attribute_value(x) for x in node.attribute}
        got = (list(a.get("strides", [1, 1])), list(a.get("pads", [0, 0, 0, 0])), list(a.get("kernel_shape", [])))
        if list(a.get("dilations", [1, 1])) != [1, 1] or a.get("group", 1) != 1:
            sys.exit(f"{node.input[1]}: dilations {a.get('dilations')}, group {a.get('group')}")
        if got != attrs[node.input[1]]:
            sys.exit(f"{node.input[1]}: strides, pads and kernel {got}, the program's {attrs[node.input[1]]}")
        seen.add(node.input[1])
    missing = sorted(set(attrs) - seen)
    if missing:
        sys.exit(f"no Conv node reads {missing[0]} (and {len(missing) - 1} more)")
    return len(seen)


def values(graph, mapping, layout):
    """`{path: [floats]}` for every leaf of `layout`, from the graph's initializers."""
    from onnx import numpy_helper

    inits = {t.name: t for t in graph.initializer}
    out, used = {}, set()
    for path, shape in layout:
        key = mapping.get(path)
        if key is None:
            sys.exit(f"the map names no initializer for the leaf `{path}`")
        if key not in inits:
            sys.exit(f"`{path}`: the graph has no initializer `{key}`")
        t = numpy_helper.to_array(inits[key])
        if list(t.shape) != list(shape):
            sys.exit(f"`{path}` is {shape} in presk, `{key}` is {list(t.shape)}")
        out[path] = t.astype("float64").reshape(-1).tolist()
        used.add(key)
    left = [n for n, t in inits.items() if n not in used and pskd.numel(list(t.dims)) > 4]
    if left:
        sys.exit(f"no leaf reads the initializer {left[0]} (and {len(left) - 1} more)")
    return out


def write(path, model, layout, graph, mapping):
    pskd.write_params(path, model, layout, values(graph, mapping, layout))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("onnx")
    ap.add_argument("out")
    ap.add_argument("--program", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--map", required=True, help="`resnet50`, or a JSON object: presk leaf path → initializer name")
    ap.add_argument("--presk", default="target/release/presk")
    ap.add_argument("--const", action="append", default=[])
    a = ap.parse_args()
    import onnx

    graph = onnx.load(a.onnx).graph
    if a.map == "resnet50":
        mapping, attrs = resnet50_map()
        n = check_convs(graph, attrs)
        print(f"{a.onnx}: {n} convolutions' strides, pads and kernels as the program's", file=sys.stderr)
    else:
        mapping = json.load(open(a.map))
    layout = pskd.leaves(a.presk, a.program, a.model, a.const)
    write(a.out, a.model, layout, graph, mapping)
    print(f"{a.out}: {len(layout)} leaves of params {a.model} from {a.onnx}", file=sys.stderr)


if __name__ == "__main__":
    main()
