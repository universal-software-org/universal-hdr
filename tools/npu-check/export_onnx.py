#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Builds the ONNX graph of one of our luma doublers (shared/ai/models.json) from its shader blob, so the very same network can be run by
OpenVINO (Intel GPU / NPU), ONNX Runtime (CUDA, DirectML, Core ML / Neural Engine) and compared on power with the WebGPU passes.

    python3 tools/npu-check/export_onnx.py c2f12 out.onnx [--size 1080x1920] [--verify]

The graph follows scripts/ai_ref.py: replicate-padded 3x3 convolutions (the shader clamps at the edges), the same ReLU / skip layout, depth-to-space(2)
and, for the residual models, the 2x bicubic (a = -0.75) of the input, then clamp(0, 1). --size fixes the input shape (NPUs need static shapes);
without it the shape is dynamic. --verify runs ONNX Runtime on the CPU and checks the output against ai_ref.forward on a small image.
"""
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
AI = os.path.join(ROOT, "shared", "ai") + os.sep


def layers(m):
    """[(weight (out, in, 3, 3), bias (out,))] for L0, the mid + 1 hidden layers and the last layer, undoing the blob packing of gen-ai-wgsl.py."""
    G, mid = m["ch"] // 4, m["mid"]
    v = np.fromfile(AI + m["file"], "<f4").reshape(-1, 4)
    hid = 36 * G * G + G
    assert len(v) == 10 * G + (mid + 1) * hid + 36 * G + 1, (m["id"], len(v))
    w0 = np.zeros((4 * G, 1, 3, 3), np.float32)
    b0 = np.zeros(4 * G, np.float32)
    for og in range(G):
        for t in range(9):
            w0[4 * og:4 * og + 4, 0, t // 3, t % 3] = v[og * 9 + t]
        b0[4 * og:4 * og + 4] = v[9 * G + og]
    out = [(w0, b0)]

    def conv(base, n_og, n_ig):
        w = np.zeros((4 * n_og, 4 * n_ig, 3, 3), np.float32)
        b = np.zeros(4 * n_og, np.float32)
        for og in range(n_og):
            for ig in range(n_ig):
                for t in range(9):
                    o = base + ((og * n_ig + ig) * 9 + t) * 4
                    w[4 * og:4 * og + 4, 4 * ig:4 * ig + 4, t // 3, t % 3] = v[o:o + 4].T  # rows = input channels
            b[4 * og:4 * og + 4] = v[base + 36 * n_og * n_ig + og]
        return w, b

    for k in range(mid + 1):
        out.append(conv(10 * G + hid * k, G, G))
    out.append(conv(10 * G + hid * (mid + 1), 1, G))
    return out


def build_null(size=None):
    """No compute: a 2x nearest resize and a clamp, with the same input and output sizes as a real model. Run on a backend it measures the cost of
    the harness itself (frame copies, runtime, python), which a real offload also pays in some form and which is subtracted from the real models."""
    nodes = [helper.make_node("Resize", ["y", "", numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "scales").name], ["up"], mode="nearest"),
             helper.make_node("Clip", ["up", "lo", "hi"], ["out"])]
    inits = [numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "scales"), numpy_helper.from_array(np.float32(0), "lo"), numpy_helper.from_array(np.float32(1), "hi")]
    shape_in = [1, 1, size[0], size[1]] if size else [1, 1, "h", "w"]
    shape_out = [1, 1, size[0] * 2, size[1] * 2] if size else [1, 1, "h2", "w2"]
    g = helper.make_graph(nodes, "null", [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape_in)],
                          [helper.make_tensor_value_info("out", TensorProto.FLOAT, shape_out)], inits)
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def build(m, size=None, pad="edge", resize=True):
    """pad: "edge" (replicate, like the shader) or "zero" (plain Conv padding, what NPUs run best); resize=False drops the residual bicubic (diagnosis only)."""
    ls = layers(m)
    allrelu = bool(m.get("allRelu", False))
    nodes, inits = [], []
    n = [0]

    def name(p):
        n[0] += 1
        return f"{p}{n[0]}"

    def const(a, p):
        nm = name(p)
        inits.append(numpy_helper.from_array(np.asarray(a), nm))
        return nm

    def conv(x, w, b):
        y = name("conv")
        if pad == "zero":
            nodes.append(helper.make_node("Conv", [x, const(w, "w"), const(b, "b")], [y], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
            return y
        padded = name("pad")
        nodes.append(helper.make_node("Pad", [x, const(np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64), "pads")], [padded], mode="edge"))
        nodes.append(helper.make_node("Conv", [padded, const(w, "w"), const(b, "b")], [y], kernel_shape=[3, 3]))
        return y

    def relu(x):
        y = name("relu")
        nodes.append(helper.make_node("Relu", [x], [y]))
        return y

    f0 = conv("y", *ls[0])
    if allrelu:
        f0 = relu(f0)
    x = f0
    for k in range(m["mid"] + 1):
        x = conv(x, *ls[1 + k])
        if allrelu or k < m["mid"]:
            x = relu(x)
    if not allrelu:
        s = name("skip")
        nodes.append(helper.make_node("Add", [x, f0], [s]))
        x = s
    x = conv(x, *ls[-1])
    up = name("d2s")
    nodes.append(helper.make_node("DepthToSpace", [x], [up], blocksize=2, mode="CRD"))
    if m["residual"] and resize:
        bic = name("bicubic")
        nodes.append(helper.make_node("Resize", ["y", "", const(np.array([1, 1, 2, 2], np.float32), "scales")], [bic], mode="cubic",
                                      cubic_coeff_a=-0.75, coordinate_transformation_mode="half_pixel"))
        s = name("res")
        nodes.append(helper.make_node("Add", [up, bic], [s]))
        up = s
    nodes.append(helper.make_node("Clip", [up, const(np.float32(0), "lo"), const(np.float32(1), "hi")], ["out"]))
    shape_in = [1, 1, size[0], size[1]] if size else [1, 1, "h", "w"]
    shape_out = [1, 1, size[0] * 2, size[1] * 2] if size else [1, 1, "h2", "w2"]
    g = helper.make_graph(nodes, m["id"], [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape_in)],
                          [helper.make_tensor_value_info("out", TensorProto.FLOAT, shape_out)], inits)
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def model_entry(model_id):
    if model_id == "null":
        return {"id": "null"}
    for m in json.load(open(AI + "models.json"))["models"]:
        if m["id"] == model_id:
            return m
    raise SystemExit(f"unknown model {model_id!r}; see shared/ai/models.json")


def verify(m, model):
    import onnxruntime as ort
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import ai_ref
    img = (np.round(ai_ref.test_image(48, 40) * 255) / 255).astype(np.float32)
    ref = np.clip(ai_ref.forward(img.astype(np.float64), m), 0, 1)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"y": img[None, None]})[0][0, 0]
    err = float(np.abs(got - ref).max())
    print(f"{m['id']}: max |onnx - ai_ref| = {err:.2e} on a 48x40 image")
    if err > 2e-4:
        raise SystemExit("ONNX graph does not match the reference")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        raise SystemExit(__doc__)
    size = None
    if "--size" in sys.argv:
        h, w = sys.argv[sys.argv.index("--size") + 1].split("x")
        size = (int(h), int(w))
        args = [a for a in args if a != sys.argv[sys.argv.index("--size") + 1]]
    m = model_entry(args[0])
    model = build(m, size)
    if "--verify" in sys.argv:
        verify(m, model if size is None else build(m, None))
    onnx.save(model, args[1])
    print("wrote", args[1])
