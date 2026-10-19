#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""README figures for the SDR-to-HDR grade: SDR frame | where the HDR grade adds light (luminance gain map).

    ../tiny-video-sr/.venv/bin/python tools/make_hdr_figures.py --out docs/images --sintel Sintel.mkv --bbb bbb.mp4 --tos tears_of_steel_720p.mov

Uses the same frame-picking rule as tiny-video-sr/make_figures.py (candidate times, most edge detail), so each figure shows the same frame as that README.
The grade is the torch port in sdr-hdr-pairs/hdrgrade.py with the extension defaults (peak 1000 nits, paper white 203, strength 1.0, Adaptive HDR 1.0, fixed curve).
A PNG cannot carry HDR brightness, so the right tile shows the per-pixel luma gain (output / input) as a heat map over a dimmed copy of the frame.
"""
import argparse, os, sys, tempfile

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "../../tiny-video-sr"), os.path.join(HERE, "../../sdr-hdr-pairs")]
import hdrgrade as hg  # noqa: E402
from make_figures import edge_energy, frame_pair  # noqa: E402

PEAK, PAPER = 1000.0, 203.0
STOPS = np.array([[0, 0, 0], [40, 40, 120], [20, 160, 200], [250, 230, 60], [255, 255, 255]], np.float32)


def grade(rgb):
    g = torch.from_numpy(rgb.astype(np.float32) / 255.0)
    stats = hg.scene_stats(g)
    share = hg.flat_white_share(g)
    lin = hg.srgb_to_linear(g)
    out = hg.grade_and_tonemap(lin, stats, curve="rtx", strength=1.0, adaptive=1.0, peakNits=PEAK, paperWhite=PAPER, share=share)
    y_in = (lin * hg.Y709).sum(-1)
    y_out = (out * hg.Y709).sum(-1)
    return (y_out / y_in.clamp(min=1e-4)).numpy(), (y_out * PAPER).numpy(), share


def heat(gain, h_max):
    t = np.clip((gain - 1.0) / (h_max - 1.0), 0, 1) * (len(STOPS) - 1)
    i = np.minimum(t.astype(int), len(STOPS) - 2)
    f = (t - i)[..., None]
    return (STOPS[i] * (1 - f) + STOPS[i + 1] * f).astype(np.uint8)


def figure(rgb, caption, out):
    gain, nits, share = grade(rgb)
    h_max = PEAK / PAPER
    dim = (rgb.astype(np.float32) * 0.35)
    mask = np.clip((gain - 1.0) / 0.05, 0, 1)[..., None]
    hm = (dim * (1 - mask) + heat(gain, h_max).astype(np.float32) * mask).astype(np.uint8)
    h, w, _ = rgb.shape
    s = 960 / w
    size = (960, round(h * s))
    tiles = [Image.fromarray(rgb).resize(size, Image.LANCZOS), Image.fromarray(hm).resize(size, Image.LANCZOS)]
    f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    pad, cap = 8, 74
    im = Image.new("RGB", (size[0] * 2 + pad, size[1] + cap), (24, 24, 24))
    d = ImageDraw.Draw(im)
    for i, t in enumerate(tiles):
        im.paste(t, (i * (size[0] + pad), 0))
    d.rectangle([0, 0, size[0] * 2 + pad, 34], fill=(0, 0, 0))
    d.text((10, 8), "SDR source", font=f, fill=(255, 255, 255))
    peak_now = float(np.percentile(nits, 99.9))
    d.text((size[0] + pad + 10, 8), f"Luma gain from the HDR grade (99.9th percentile of output: {peak_now:.0f} nits)", font=f, fill=(255, 255, 255))
    x0, y0 = size[0] + pad + 10, size[1] + 10
    bar = heat(np.linspace(1, h_max, 300)[None, :].repeat(14, 0), h_max)
    im.paste(Image.fromarray(bar), (x0, y0))
    d.text((x0 + 310, y0 - 2), f"1.0x  ->  {h_max:.1f}x (peak {PEAK:.0f} nits / paper white {PAPER:.0f}); dim = unchanged", font=f, fill=(220, 220, 220))
    d.text((10, size[1] + 10), caption, font=f, fill=(200, 200, 200))
    d.text((10, size[1] + 36), f"Extension defaults. Flat-white share of the frame: {share:.0%} (Adaptive HDR eases the grade above 15%).", font=f, fill=(200, 200, 200))
    im.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sintel")
    ap.add_argument("--bbb")
    ap.add_argument("--tos")
    ap.add_argument("--times", type=float, nargs="+", default=[60, 120, 180, 240, 300, 360])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for key, src, credit in [("sintel", a.sintel, "Sintel"), ("bbb", a.bbb, "Big Buck Bunny"), ("tears-of-steel", a.tos, "Tears of Steel")]:
        if not src:
            continue
        best = None
        with tempfile.TemporaryDirectory() as d:
            for t in a.times:
                try:
                    ref, _ = frame_pair(src, t, 28, d)
                except Exception:
                    continue
                e = edge_energy(ref)
                if best is None or e > best[0]:
                    best = (e, t, ref)
        _, t, ref = best
        figure(ref, f"{credit} (c) Blender Foundation, CC-BY 3.0. Frame at t = {t:.0f} s.", f"{a.out}/hdr-{key}.png")
        print("wrote", key, "t =", t)


if __name__ == "__main__":
    main()
