#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""CPU reference (numpy) of the ArtCNN C4F16 luma doubler, reading shared/ai/artcnn_c4f16.bin with the same indexing as the
WGSL passes. Used to check the converter, to produce golden values, and to compare against
Lanczos on real images. Zero padding (like the original GLSL); the shader clamps instead, so only interiors are comparable.

    python3 scripts/artcnn_ref.py [--golden] [image ...]      (numpy; Pillow for images)
"""
import sys
import numpy as np

BLOB = __file__.replace("scripts/artcnn_ref.py", "shared/ai/artcnn_c4f16.bin")


def shift(x, dy, dx):
    """x at (y+dy, x+dx), zero padded."""
    H, W = x.shape[:2]
    out = np.zeros_like(x)
    ys, ye, xs, xe = max(0, -dy), min(H, H - dy), max(0, -dx), min(W, W - dx)
    out[ys:ye, xs:xe] = x[ys + dy:ye + dy, xs + dx:xe + dx]
    return out


def d2s(g):
    H, W = g.shape[:2]
    return g.reshape(H, W, 2, 2).transpose(0, 2, 1, 3).reshape(H * 2, W * 2)


def forward(y, path=BLOB):
    v = np.fromfile(path, "<f4").reshape(-1, 4).astype(np.float64)
    assert len(v) == 3085
    H, W = y.shape
    mat = lambda o: v[o:o + 4]  # rows are the columns c0..c3: out = sum_j c_j * x[j] = x @ rows

    def conv(groups, base, n_og, relu):
        wsz = n_og * 4 * 9 * 4
        out = []
        for og in range(n_og):
            acc = np.broadcast_to(v[base + wsz + og], (H, W, 4)).copy()
            for ig in range(4):
                for t in range(9):
                    acc += shift(groups[ig], t // 3 - 1, t % 3 - 1) @ mat(base + ((og * 4 + ig) * 9 + t) * 4)
            out.append(np.maximum(acc, 0) if relu else acc)
        return out

    f0 = []
    for og in range(4):
        acc = np.broadcast_to(v[36 + og], (H, W, 4)).copy()
        for t in range(9):
            acc += shift(y[..., None], t // 3 - 1, t % 3 - 1) * v[og * 9 + t]
        f0.append(acc)
    x = f0
    for k in range(1, 6):
        x = conv(x, 40 + 580 * (k - 1), 4, relu=k <= 4)
    x = [a + b for a, b in zip(x, f0)]
    acc = np.broadcast_to(v[3084], (H, W, 4)).copy()
    for ig in range(4):
        for t in range(9):
            acc += shift(x[ig], t // 3 - 1, t % 3 - 1) @ mat(2940 + (ig * 9 + t) * 4)
    return d2s(acc)  # unclamped; the network output is clamp(., 0, 1)


def test_image(w, h):
    """Deterministic synthetic luma used (same formula there)."""
    yy, xx = np.mgrid[0:h, 0:w]
    base = ((xx * 5 + yy * 3) % 256) / 255.0 * 0.5
    box = ((xx >= 10) & (xx < 30) & (yy >= 8) & (yy < 24)) * 0.4
    tex = 0.05 * ((xx * yy) % 7) / 6.0
    return base + box + tex


def psnr(a, b):
    return 10 * np.log10(1.0 / np.mean((a - b) ** 2))


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--golden" in args:
        W, H = 48, 40
        out = forward(test_image(W, H))
        for (x, y) in [(40, 36), (41, 37), (50, 30), (33, 44), (60, 50), (45, 28)]:
            print(f"({x}, {y}, {out[y, x]:.6f}),")
    imgs = [a for a in args if not a.startswith("--")]
    if imgs:
        from PIL import Image, ImageFilter
        Y = lambda im: np.asarray(im.convert("YCbCr"), np.float64)[..., 0] / 255
        for p in imgs:
            im = Image.open(p).convert("RGB")
            w, h = im.size
            s = min(w, h, 256)
            im = im.crop((w // 2 - s // 2, h // 2 - s // 2, w // 2 + s // 2, h // 2 + s // 2))
            lr = im.resize((s // 2, s // 2), Image.BICUBIC)
            sr = np.clip(forward(Y(lr)), 0, 1)
            lz = lr.resize((s, s), Image.LANCZOS)
            sh = lz.filter(ImageFilter.UnsharpMask(radius=1.0, percent=60, threshold=0))
            print(f"{p}: lanczos {psnr(Y(lz), Y(im)):.2f}  lanczos+sharpen {psnr(Y(sh), Y(im)):.2f}  artcnn {psnr(sr, Y(im)):.2f} dB")
