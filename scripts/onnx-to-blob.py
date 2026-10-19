#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Converts an ArtCNN C4F16-family ONNX file (https://github.com/Artoriuz/ArtCNN, MIT) into the shader blob layout of shared/ai (see gen-ai-wgsl.py).

    python3 scripts/onnx-to-blob.py ArtCNN_C4F16_DS.onnx shared/ai/artcnn-ds.bin        (needs numpy and onnx)

The graph is the 7-convolution ArtCNN C4F16 (L0 1->16, four 16->16 + ReLU, 16->16, a long skip from L0, 16->4, depth-to-space, clamp); the script checks that
and only repacks the weights: for every vec4 group of output channels, 4 vec4 columns per tap (column j = weights from input channel 4*ig + j).
"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper


def pack(layers):
    """[(weight (out, in, 3, 3), bias (out,))] -> float32 (n, 4) array in the blob layout."""
    g = layers[0][0].shape[0] // 4
    n_hidden = len(layers) - 2
    l0, hid = 10 * g, 36 * g * g + g
    v = np.zeros((l0 + hid * n_hidden + 36 * g + 1, 4), np.float32)
    w0, b0 = layers[0]
    for og in range(g):
        for t in range(9):
            v[og * 9 + t] = w0[4 * og:4 * og + 4, 0, t // 3, t % 3]
        v[9 * g + og] = b0[4 * og:4 * og + 4]
    bases = [(k, l0 + hid * (k - 1), g, g, 36 * g * g) for k in range(1, n_hidden + 1)] + [(n_hidden + 1, l0 + hid * n_hidden, 1, g, 36 * g)]
    for k, base, n_og, n_ig, wsz in bases:
        w, b = layers[k]
        for og in range(n_og):
            for ig in range(n_ig):
                for t in range(9):
                    o = base + ((og * n_ig + ig) * 9 + t) * 4
                    v[o:o + 4] = w[4 * og:4 * og + 4, 4 * ig:4 * ig + 4, t // 3, t % 3].T  # rows = input channels
            v[base + wsz + og] = b[4 * og:4 * og + 4]
    return v


def main(src, dst):
    m = onnx.load(src)
    ops = [n.op_type for n in m.graph.node]
    assert ops == ["Conv", "Conv", "Relu", "Conv", "Relu", "Conv", "Relu", "Conv", "Relu", "Conv", "Add", "Conv", "DepthToSpace", "Clip"], ops
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    layers = []
    for n in m.graph.node:
        if n.op_type == "Conv":
            w, b = init[n.input[1]], init[n.input[2]]
            assert w.shape[2:] == (3, 3), w.shape
            layers.append((w, b))
    assert [w.shape for w, _ in layers] == [(16, 1, 3, 3)] + [(16, 16, 3, 3)] * 5 + [(4, 16, 3, 3)]
    open(dst, "wb").write(pack(layers).astype("<f4").tobytes())
    print(f"wrote {dst}: {pack(layers).shape[0]} vec4s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
