#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""CPU reference (numpy) of the luma doublers in shared/ai/models.json, reading the blobs with the same indexing as the WGSL passes.
Used to produce the golden values (shared/ai/golden.json) for tools/ai-browser-check, and to check the blob layout.

    L0 1->C | L1..Lmid C->C + ReLU | L(mid+1) C->C | L(mid+2) (L(mid+1) + L0) C->4 | depth-to-space(2) [+ bicubic(y) (a = -0.75) when residual] | clamp(0, 1)

C = 8 or 16 channels. Edges are clamped (replicate), like the shader. Blob layout: see the docstring of gen-ai-wgsl.py.

    python3 scripts/ai_ref.py --golden        (print golden values per model; numpy only)
    python3 scripts/ai_ref.py --write-golden  (rewrite shared/ai/golden.json)
"""
import json, sys
import numpy as np

AI = __file__.replace("scripts/ai_ref.py", "shared/ai/")
MODELS = json.load(open(AI + "models.json"))["models"]


def shift(x, dy, dx):
    """x at (y+dy, x+dx), clamped to the image."""
    H, W = x.shape[:2]
    return x[np.clip(np.arange(H) + dy, 0, H - 1)][:, np.clip(np.arange(W) + dx, 0, W - 1)]


def d2s(g):
    H, W = g.shape[:2]
    return g.reshape(H, W, 2, 2).transpose(0, 2, 1, 3).reshape(H * 2, W * 2)


def cubic(x, a=-0.75):
    x = abs(x)
    if x <= 1:
        return (a + 2) * x ** 3 - (a + 3) * x ** 2 + 1
    return a * x ** 3 - 5 * a * x ** 2 + 8 * a * x - 4 * a if x < 2 else 0.0


# 1-D taps of the 2x bicubic for the even (source - 0.25) and odd (source + 0.25) output sample: offsets -2..+2 from the source pixel
BIC = np.zeros((2, 5))
for d, p in enumerate((-0.25, 0.25)):
    for k in range(-2, 3):
        BIC[d, k + 2] = cubic(k - p)


def bicubic2x(y):
    """(H, W) -> (2H, 2W), same as torch F.interpolate(mode='bicubic', align_corners=False) with edge clamp."""
    H, W = y.shape
    out = np.zeros((H, W, 4))
    for dy in range(2):
        for dx in range(2):
            acc = np.zeros((H, W))
            for ky in range(-2, 3):
                for kx in range(-2, 3):
                    acc += BIC[dy, ky + 2] * BIC[dx, kx + 2] * shift(y, ky, kx)
            out[..., dy * 2 + dx] = acc
    return d2s(out)


def blob_size(g, mid):
    """Blob size in vec4s: L0 10g, mid+1 hidden layers of 36g^2 + g, last 36g + 1."""
    return 10 * g + (mid + 1) * (36 * g * g + g) + 36 * g + 1


def forward(y, m):
    """m: a models.json entry. y: (H, W) luma in 0..1 -> (2H, 2W), unclamped (the output is clamp(., 0, 1))."""
    G, mid = m["ch"] // 4, m["mid"]
    v = np.fromfile(AI + m["file"], "<f4").reshape(-1, 4).astype(np.float64)
    H, W = y.shape
    mat = lambda o: v[o:o + 4]  # rows are the columns c0..c3: out = sum_j c_j * x[j] = x @ rows
    hid = 36 * G * G + G
    assert len(v) == blob_size(G, mid), (m["id"], len(v))

    def conv(groups, base, relu):
        out = []
        for og in range(G):
            acc = np.broadcast_to(v[base + G * G * 36 + og], (H, W, 4)).copy()
            for ig in range(G):
                for t in range(9):
                    acc += shift(groups[ig], t // 3 - 1, t % 3 - 1) @ mat(base + ((og * G + ig) * 9 + t) * 4)
            out.append(np.maximum(acc, 0) if relu else acc)
        return out

    f0 = []
    for og in range(G):
        acc = np.broadcast_to(v[9 * G + og], (H, W, 4)).copy()
        for t in range(9):
            acc += shift(y[..., None], t // 3 - 1, t % 3 - 1) * v[og * 9 + t]
        f0.append(acc)
    allrelu = bool(m.get("allRelu", False))  # ReLU after L0 and every hidden layer, no long skip
    if allrelu:
        f0 = [np.maximum(a, 0) for a in f0]
    x = f0
    for k in range(mid + 1):
        x = conv(x, 10 * G + hid * k, relu=allrelu or k < mid)
    if not allrelu:
        x = [a + b for a, b in zip(x, f0)]
    last = 10 * G + (mid + 1) * hid
    acc = np.broadcast_to(v[last + 36 * G], (H, W, 4)).copy()
    for ig in range(G):
        for t in range(9):
            acc += shift(x[ig], t // 3 - 1, t % 3 - 1) @ mat(last + (ig * 9 + t) * 4)
    out = d2s(acc)
    return out + bicubic2x(y) if m["residual"] else out


def test_image(w, h):
    """Deterministic synthetic luma used by tools/ai-browser-check (same formula there)."""
    yy, xx = np.mgrid[0:h, 0:w]
    base = ((xx * 5 + yy * 3) % 256) / 256.0 * 0.5
    box = ((xx >= 10) & (xx < 30) & (yy >= 8) & (yy < 24)) * 0.4
    tex = 0.05 * ((xx * yy) % 7) / 6.0
    return base + box + tex


POINTS = [(40, 36), (41, 37), (50, 30), (33, 44), (60, 50), (45, 28)]


def golden():
    W, H = 48, 40
    img = np.round(test_image(W, H) * 255) / 255  # the GPU sees the 8-bit image
    return {m["id"]: [[x, y, round(float(np.clip(forward(img, m)[y, x], 0, 1)), 6)] for x, y in POINTS] for m in MODELS}


if __name__ == "__main__":
    if "--golden" in sys.argv or "--write-golden" in sys.argv:
        g = golden()
        if "--write-golden" in sys.argv:
            json.dump(g, open(AI + "golden.json", "w"), indent=1)
            open(AI + "golden.json", "a").write("\n")
        for k, rows in g.items():
            print(k, rows)
