#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Converts ArtCNN_C4F16.glsl (https://github.com/Artoriuz/ArtCNN, MIT) into the flat float32 weight blob read by the AI
upscaler passes (fs_ai_* in shared/shaders.wgsl). Offline tool: run by hand, the blob is committed. Standard library only.

    python3 scripts/convert-artcnn.py path/to/ArtCNN_C4F16.glsl shared/ai/artcnn_c4f16.bin

Network (all 3x3, luma only, at source resolution; channels packed in groups of 4):
  L0 1->16 | L1..L4 16->16 + ReLU | L5 16->16 | L6 (L5 + L0) 16->4 | depth-to-space(2) | clamp(0, 1)
Blob layout in vec4 units; must match the AI_* constants in shared/shaders.wgsl.
"mat" = 4 vec4 columns (the 16 floats of a GLSL M4 in constructor order): column j = weights from input channel 4*ig+j to
output channels 4*og..4*og+3, so mat4x4(c0..c3) * in_group is one 4x4 block of the conv. Taps are row-major (dy*3+dx).
  L0     : W [og(4)][tap(9)] vec4 (36), B [og(4)]                          -> 40
  L1..L5 : W [og(4)][ig(4)][tap(9)] mat (576), B [og(4)]                   -> 580 each
  L6     : W [ig(4)][tap(9)] mat (144), B [1]                              -> 145
"""
import re
import struct
import sys


def parse(path):
    secs = open(path, encoding="utf-8").read().split("//!DESC")[1:]
    layers = []
    for s in secs:
        if "Depth-To-Space" in s.splitlines()[0]:
            continue
        bias = {int(m[1]): [float(x) for x in m[2].split(",")] for m in re.finditer(r"V4 result(\d) = V4\(([^)]*)\);", s)}
        w = {}
        for m in re.finditer(r"result(\d) \+= (?:M4|V4)\(([^)]*)\) \* inp_(\d)_(\d)_(\d);", s):
            # inp_{k}_{dx}_{dy}: input group k at tap offset (dx, dy)
            w[(int(m[1]), int(m[3]), int(m[4]), int(m[5]))] = [float(x) for x in m[2].split(",")]
        relu = "max(result0" in s
        layers.append((bias, w, relu))
    return layers


def main(src, out):
    layers = parse(src)
    assert len(layers) == 7, len(layers)
    relus = [l[2] for l in layers]
    assert relus == [False, True, True, True, True, False, False], relus
    blob = []
    for i, (bias, w, _) in enumerate(layers):
        n_og, n_ig = (4, 1) if i == 0 else (4, 4) if i < 6 else (1, 4)
        assert sorted(bias) == list(range(n_og)), (i, sorted(bias))
        assert len(w) == n_og * n_ig * 9, (i, len(w))
        for og in range(n_og):
            for ig in range(n_ig):
                for t in range(9):
                    v = w[(og, ig, t % 3, t // 3)]
                    assert len(v) == (4 if i == 0 else 16), (i, len(v))
                    blob += v
        for og in range(n_og):
            blob += bias[og]
    assert len(blob) % 4 == 0
    open(out, "wb").write(struct.pack(f"<{len(blob)}f", *blob))
    print(f"wrote {out}: {len(blob) // 4} vec4 ({len(blob) * 4} bytes)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
