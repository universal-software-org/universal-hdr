#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""HDR stills (10-bit PQ / BT.2020 AVIF) and an HDR10 clip comparing SDR playback with the HDR grade, on the same frames as make_hdr_figures.py.

    ../tiny-video-sr/.venv/bin/python tools/make_hdr_media.py --out docs/hdr --sintel Sintel.mkv --bbb bbb.mp4 --tos tears_of_steel_720p.mov

SDR is shown the way an HDR display shows it with the extension off (SDR white at 203 nits); HDR is the offline port of the grade in sdr-hdr-pairs/hdrgrade.py
with the extension defaults (peak 1000 nits, strength 1.0, Adaptive HDR 1.0). Needs ffmpeg with libaom-av1 and libx265. View on an HDR display in Chrome.
"""
import argparse, os, subprocess, sys, tempfile

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "../../tiny-video-sr"), os.path.join(HERE, "../../sdr-hdr-pairs"), HERE]
import hdrgrade as hg  # noqa: E402
from make_figures import edge_energy, frame_pair  # noqa: E402
from make_hdr_figures import PAPER, PEAK  # noqa: E402

W, H, FPS, SEG = 1920, 1080, 24, 2.5
TAGS = ["-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc", "-color_range", "tv"]
CONV = "scale=out_color_matrix=bt2020:out_range=tv,format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=tv"
X265 = ("hdr10=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:"
        "master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=1000,203")


def lin_pair(rgb):
    """(SDR, HDR) as linear Rec.709 with 1.0 = 203 nits."""
    g = torch.from_numpy(rgb.astype(np.float32) / 255.0)
    lin = hg.srgb_to_linear(g)
    out = hg.grade_and_tonemap(lin, hg.scene_stats(g), curve="rtx", strength=1.0, adaptive=1.0, peakNits=PEAK, paperWhite=PAPER, share=hg.flat_white_share(g))
    return lin, out


def to_pq16(lin):
    """Linear Rec.709 (1.0 = paper white) -> PQ-encoded BT.2020 as rgb48le bytes."""
    rgb2020 = (lin.clamp(min=0) * PAPER) @ hg.M709_TO_2020.T
    pq = hg.nits_to_pq(rgb2020.clamp(0, 10000)).clamp(0, 1)
    return (pq * 65535 + 0.5).to(torch.int32).numpy().astype("<u2").tobytes()


def fit(lin):
    """Letterbox to W x H (black), keeping the aspect ratio."""
    h, w, _ = lin.shape
    s = min(W / w, H / h)
    nw, nh = round(w * s), round(h * s)
    r = torch.nn.functional.interpolate(lin.permute(2, 0, 1)[None], size=(nh, nw), mode="bicubic", align_corners=False)[0].permute(1, 2, 0).clamp(min=0)
    out = torch.zeros(H, W, 3)
    y0, x0 = (H - nh) // 2, (W - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out


def label(lin, text):
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
    box = d.textbbox((40, 36), text, font=f)
    d.rectangle([box[0] - 14, box[1] - 10, box[2] + 14, box[3] + 10], fill=90)
    d.text((40, 36), text, font=f, fill=255)
    m = torch.from_numpy(np.asarray(im, np.float32) / 255.0)[..., None]
    box_m = (m > 0).float()
    return lin * (1 - box_m) + box_m * (0.04 + 0.7 * (m > 0.9).float())


def run(cmd, data):
    subprocess.run(cmd, input=data, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def avif(lin, path):
    h, w, _ = lin.shape
    run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{w}x{h}", "-i", "-", "-vf", CONV, "-frames:v", "1",
         "-c:v", "libaom-av1", "-crf", "16", "-cpu-used", "4", "-still-picture", "1", *TAGS, path], to_pq16(lin))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sintel")
    ap.add_argument("--bbb")
    ap.add_argument("--tos")
    ap.add_argument("--times", type=float, nargs="+", default=[60, 120, 180, 240, 300, 360])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    segs = []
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
        sdr, hdr = lin_pair(ref)
        avif(sdr, f"{a.out}/{key}-sdr.avif")
        avif(hdr, f"{a.out}/{key}-hdr.avif")
        print("wrote", key, "t =", t)
        segs += [label(fit(sdr), f"{credit}: SDR (extension off)"), label(fit(hdr), f"{credit}: HDR grade")]
    if not segs:
        return
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", CONV,
                          "-c:v", "libx265", "-preset", "medium", "-crf", "18", "-x265-params", X265, *TAGS, "-tag:v", "hvc1", "-movflags", "+faststart", f"{a.out}/hdr-comparison.mp4"],
                         stdin=subprocess.PIPE)
    for lin in segs:
        raw = to_pq16(lin)
        for _ in range(round(SEG * FPS)):
            p.stdin.write(raw)
    p.stdin.close()
    p.wait()
    print("wrote clip")


if __name__ == "__main__":
    main()
