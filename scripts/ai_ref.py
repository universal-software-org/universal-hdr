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
_LIST = json.load(open(AI + "models.json"))
MODELS = _LIST["models"]
MICRO = _LIST.get("micro", [])  # MicroSR-1Pass kernel predictors (fs_easu_micro), see micro_forward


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


def micro_vec4s(g):
    """Blob size in vec4s of a MicroSR net with hid = 4g: L1 20g + g, L2 4g^2 + g, L3 16g + 4."""
    return 4 * g * g + 38 * g + 4


def micro_forward(y, m, oh, ow):
    """MicroSR-1Pass (fs_easu_micro) on a luma plane (H, W) -> (oh, ow), unclamped (the shader clamps to 0..1; for gray input it equals the RGB result).

    Per output pixel, EASU addressing: sp = (o + 0.5) / out * in - 0.5, base = floor(sp), phase = sp - base. The 16 taps of the 4x4 window
    (row-major from base - 1) minus the mean of the 4 nearest, plus (phase - 0.5): 18 inputs -> hid ReLU -> hid ReLU -> 16 kernel corrections
    added to the bicubic (a = -0.75) kernel of the phase, re-centred to sum 1; the output is the kernel applied to the taps, clamped to the min / max of the 4 nearest.
    A window whose taps span at most 3/255 skips the network: the bicubic kernel alone."""
    g = m["hid"] // 4
    v = np.fromfile(AI + m["file"], "<f4").reshape(-1, 4).astype(np.float64)
    assert len(v) == micro_vec4s(g), (m["id"], len(v))
    H, W = y.shape
    sx = (np.arange(ow) + 0.5) / ow * W - 0.5
    sy = (np.arange(oh) + 0.5) / oh * H - 0.5
    bx, by = np.floor(sx).astype(int), np.floor(sy).astype(int)
    px, py = sx - bx, sy - by
    taps = np.stack([y[np.clip(by + dy, 0, H - 1)[:, None], np.clip(bx + dx, 0, W - 1)[None, :]] for dy in range(-1, 3) for dx in range(-1, 3)], -1)
    near = taps[..., [5, 6, 9, 10]].mean(-1, keepdims=True)
    x = np.concatenate([taps - near, (px[None, :] - 0.5)[..., None] + 0 * near, (py[:, None] - 0.5)[..., None] + 0 * near,
                        np.zeros_like(near), np.zeros_like(near)], -1)  # (oh, ow, 20) = 5 vec4
    xv = [x[..., 4 * j:4 * j + 4] for j in range(5)]
    mat = lambda o: v[o:o + 4]  # columns c0..c3: out = sum_j c_j * x[j] = x @ rows
    o2 = 21 * g
    o3 = o2 + 4 * g * g + g
    h1 = []
    for og in range(g):
        acc = np.broadcast_to(v[20 * g + og], x.shape[:2] + (4,)).copy()
        for j in range(5):
            acc += xv[j] @ mat((og * 5 + j) * 4)
        h1.append(np.maximum(acc, 0))
    h2 = []
    for og in range(g):
        acc = np.broadcast_to(v[o2 + 4 * g * g + og], x.shape[:2] + (4,)).copy()
        for ig in range(g):
            acc += h1[ig] @ mat(o2 + (og * g + ig) * 4)
        h2.append(np.maximum(acc, 0))
    corr = []
    for og in range(4):
        acc = np.broadcast_to(v[o3 + 16 * g + og], x.shape[:2] + (4,)).copy()
        for ig in range(g):
            acc += h2[ig] @ mat(o3 + (og * g + ig) * 4)
        corr.append(acc)
    d = np.arange(-1, 3)
    kx = np.stack([cubic(float(dd) - p) for p in px for dd in d]).reshape(ow, 4)  # (ow, 4)
    ky = np.stack([cubic(float(dd) - p) for p in py for dd in d]).reshape(oh, 4)
    bicubic = (ky[:, None, :, None] * kx[None, :, None, :]).reshape(oh, ow, 16)
    k = bicubic + np.concatenate(corr, -1)
    k = k - (k.sum(-1, keepdims=True) - 1) / 16
    k = np.where(np.ptp(taps, axis=-1, keepdims=True) <= 3 / 255, bicubic, k)
    out = (k * taps).sum(-1)
    return np.clip(out, taps[..., [5, 6, 9, 10]].min(-1), taps[..., [5, 6, 9, 10]].max(-1))  # deringing: the 4 nearest texels' range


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


MICRO_SRC, MICRO_DST = (48, 40), (72, 60)  # 1.5x
MICRO_POINTS = [(10, 8), (31, 22), (50, 30), (33, 44), (60, 50), (45, 28), (3, 5), (70, 58)]


def golden_micro():
    W, H = MICRO_SRC
    img = np.round(test_image(W, H) * 255) / 255
    return {m["id"]: [[x, y, round(float(np.clip(micro_forward(img, m, MICRO_DST[1], MICRO_DST[0])[y, x], 0, 1)), 6)] for x, y in MICRO_POINTS]
            for m in MICRO}


if __name__ == "__main__":
    if "--write-golden" in sys.argv:
        gm = golden_micro()
        json.dump(gm, open(AI + "golden_micro.json", "w"), indent=1)
        open(AI + "golden_micro.json", "a").write("\n")
        print("micro", gm)
    if "--golden" in sys.argv or "--write-golden" in sys.argv:
        g = golden()
        if "--write-golden" in sys.argv:
            json.dump(g, open(AI + "golden.json", "w"), indent=1)
            open(AI + "golden.json", "a").write("\n")
        for k, rows in g.items():
            print(k, rows)
