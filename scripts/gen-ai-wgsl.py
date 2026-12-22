#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Generates shared/shaders_ai.wgsl, the AI upscaler passes (straight-line code with constant indices: loops over local arrays compile
to slow indexed temporaries with FXC).

    python3 scripts/gen-ai-wgsl.py [--check]      (--check fails if shaders_ai.wgsl is not up to date)

One set of passes is generated for every network shape in shared/ai/models.json (channels, ReLU layers, residual or not); all models
of a shape share its entry points and only differ in the weights uploaded to `aiw`. Blob layout (vec4 units),
g = channels / 4 groups: L0 W [og(g)][tap(9)] + B[g] = 10g; every hidden layer (mid + 1 of them, g -> g): mat W [og(g)][ig(g)][tap(9)]
(36 g^2) + B[g]; last (g -> 4): mat W [ig(g)][tap(9)] (36 g) + B[1].
"""
import json
import re
import struct
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from ai_ref import BIC, MICRO, MODELS, blob_size

TAPS = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]  # tap t = (dy + 1) * 3 + dx + 1


def f(x):
    return f"{x:.9f}"


def key(ch, mid, residual, allrelu=False):
    return f"c{ch}m{mid}{'r' if residual else ''}{'a' if allrelu else ''}"


def archs():
    """[(key, ch, mid, residual, allrelu)] in models.json order, one per distinct shape."""
    seen = {}
    for m in MODELS:
        ar = bool(m.get("allRelu", False))
        seen.setdefault(key(m["ch"], m["mid"], m["residual"], ar), (m["ch"], m["mid"], m["residual"], ar))
    return [(k, *v) for k, v in seen.items()]


def gen_micro(w):
    """MicroSR-1Pass: one fragment pass that replaces fs_easu. Per output pixel it reads the 4x4 source window at EASU's position, runs
    18 -> hid -> hid -> 16 (ReLU) on the luma taps and the phase, and applies the resulting normalised 4x4 kernel (bicubic + learned correction)
    to the RGB taps, so chroma needs no second upscaler. The result is clamped per channel to the min / max of the 4 nearest texels (EASU's deringing). A window whose luma spans at most 3 codes skips the network: the bicubic kernel alone, same clamp. Weights at the start of `aiw` (layout: scripts/ai_ref.py micro_forward)."""
    w("// MicroSR-1Pass: a kernel-predicting network in the upscale pass itself (entry point fs_easu_micro_<hid>)")
    w("// 4x4 taps around EASU's base texel (row-major from base - 1): luma minus the mean of the 4 nearest, plus (phase - 0.5) = 18 inputs; hid -> hid ReLU;")
    w("// 16 outputs correct the bicubic (a = -0.75) kernel of the phase, re-centred to sum 1. The kernel is applied to the RGB taps, then clamped to the 4 nearest texels' range. No textures between layers.")
    w("// Flat windows (luma range of the 16 taps <= 3/255) skip the network and use the bicubic kernel as is.")
    w("fn micro_cub(x: f32) -> f32 {")
    w("  let d = abs(x);")
    w("  if (d <= 1.0) {")
    w("    return 1.25 * d * d * d - 2.25 * d * d + 1.0;")
    w("  }")
    w("  return -0.75 * d * d * d + 3.75 * d * d - 6.0 * d + 3.0;")
    w("}")
    w("")
    for hid in sorted({m["hid"] for m in MICRO}):
        g = hid // 4
        o2 = 21 * g
        o3 = o2 + 4 * g * g + g
        w(f"fn micro_core_{hid}(pos: vec4<f32>) -> vec4<f32> {{")
        w("  let sf = src_fetch(pos);")
        w("  if (!sf.upscaled) {")
        w("    return src_passthrough(sf.uv);")
        w("  }")
        w("  let pp = sf.pp;")
        w("  let fp = sf.fp;")
        w("  let mx = sf.mx;")
        for k in range(16):
            w(f"  let c{k} = src_load(fp, vec2<i32>({k % 4 - 1}, {k // 4 - 1}), mx);")
        for k in range(16):
            w(f"  let t{k} = luma709(c{k});")

        def fold(op, a, b):
            """op over t{a} .. t{b-1} as a balanced tree."""
            if b - a == 1:
                return f"t{a}"
            mid = (a + b) // 2
            return f"{op}({fold(op, a, mid)}, {fold(op, mid, b)})"

        w(f"  let tmin = {fold('min', 0, 16)};")
        w(f"  let tmax = {fold('max', 0, 16)};")
        w("  let wx = vec4<f32>(micro_cub(-1.0 - pp.x), micro_cub(-pp.x), micro_cub(1.0 - pp.x), micro_cub(2.0 - pp.x));")
        w("  let wy = vec4<f32>(micro_cub(-1.0 - pp.y), micro_cub(-pp.y), micro_cub(1.0 - pp.y), micro_cub(2.0 - pp.y));")
        w("  // Deringing range: the 4 nearest texels.")
        w("  let lo = min(min(c5, c6), min(c9, c10));")
        w("  let hi = max(max(c5, c6), max(c9, c10));")
        w("  if (tmax - tmin <= 3.0 / 255.0) {")
        rows = " + ".join(f"wy[{r}] * (" + " + ".join(f"wx[{c}] * c{r * 4 + c}" for c in range(4)) + ")" for r in range(4))
        w(f"    return vec4<f32>(clamp({rows}, lo, hi), 1.0);")
        w("  }")
        w("  let m = (t5 + t6 + t9 + t10) * 0.25;")
        for j in range(4):
            w(f"  let x{j} = vec4<f32>(t{4 * j} - m, t{4 * j + 1} - m, t{4 * j + 2} - m, t{4 * j + 3} - m);")
        w("  let x4 = vec4<f32>(pp.x - 0.5, pp.y - 0.5, 0.0, 0.0);")
        for og in range(g):
            terms = " + ".join(f"ai_mat({(og * 5 + j) * 4}u) * x{j}" for j in range(5))
            w(f"  let h{og} = max({terms} + aiw[{20 * g + og}u], vec4<f32>(0.0));")
        for og in range(g):
            terms = " + ".join(f"ai_mat({o2 + (og * g + ig) * 4}u) * h{ig}" for ig in range(g))
            w(f"  let q{og} = max({terms} + aiw[{o2 + 4 * g * g + og}u], vec4<f32>(0.0));")
        for og in range(4):
            terms = " + ".join(f"ai_mat({o3 + (og * g + ig) * 4}u) * q{ig}" for ig in range(g))
            w(f"  let k{og} = {terms} + aiw[{o3 + 16 * g + og}u];")
        for r in range(4):
            w(f"  let r{r} = wy[{r}] * wx + k{r};")
        w("  let corr = ((r0.x + r0.y + r0.z + r0.w) + (r1.x + r1.y + r1.z + r1.w) + (r2.x + r2.y + r2.z + r2.w) + (r3.x + r3.y + r3.z + r3.w) - 1.0) * 0.0625;")
        terms = " + ".join(f"(r{k // 4}[{k % 4}] - corr) * c{k}" for k in range(16))
        w(f"  return vec4<f32>(clamp({terms}, lo, hi), 1.0);")
        w("}")
        w("")
        w("@fragment")
        w(f"fn fs_easu_micro_{hid}(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{ return micro_core_{hid}(pos); }}")
        w("")


def gen():
    chans = sorted({ch for _, ch, _, _, _ in archs()})
    max_vec4s = max(blob_size(ch // 4, mid) for _, ch, mid, _, _ in archs())
    o = []
    w = o.append
    w("// AI_BEGIN (generated by scripts/gen-ai-wgsl.py; edit the generator, not this section)")
    w("// AI upscaler: small luma doublers (3x3 convs at source resolution), one set of passes per network shape in shared/ai/models.json.")
    w("//   L0 1->C | L1..Lmid C->C + ReLU | L(mid+1) C->C | L(mid+2) (L(mid+1) + L0) C->4 | depth-to-space(2) [+ bicubic(luma)] | clamp.")
    w("//   'All-ReLU' shapes (suffix a): ReLU after L0 and after every hidden layer, no long skip (same layers and cost).")
    w("// C = 8, 12 or 16 channels = 2, 3 or 4 rgba16float textures (MRT). Entry points are fs_ai_<shape>_l<k>, k = 0 .. mid + 2.")
    w("// Weights: shared/ai/*.bin (see shared/ai/README.md). AI_MAX_VEC4S in src/content/aimodels.ts must")
    w("// match the array size; a smaller blob is padded.")
    w("")
    w(f"@group(0) @binding(9) var<uniform> aiw: array<vec4<f32>, {max_vec4s}>;")
    w("// Feature-map groups of the previous layer (11 .. 14) and of L0 for the skip connection (15 .. 18).")
    for i in range(4):
        w(f"@group(0) @binding({11 + i}) var aiIn{i}: texture_2d<f32>;")
    for i in range(4):
        w(f"@group(0) @binding({15 + i}) var aiSkip{i}: texture_2d<f32>;")
    w("// Last layer output (4 depth-to-space components per source pixel), read by fs_final_ai.")
    w("@group(0) @binding(19) var aiOut: texture_2d<f32>;")
    w("")
    w("// Source luma from the YCbCr prepass (prepassTex, see shaders.wgsl fs_ycc_prepass), edges clamped.")
    w("fn ai_luma(p: vec2<i32>, mx: vec2<i32>) -> f32 {")
    w("  return textureLoad(prepassTex, clamp(p, vec2<i32>(0), mx), 0).r;")
    w("}")
    w("")
    for n in sorted({ch // 4 for ch in chans}):
        w(f"struct AiOut{n} {{")
        for i in range(n):
            w(f"  @location({i}) c{i}: vec4<f32>,")
        w("};")
        w("")
    w("fn ai_mat(o: u32) -> mat4x4<f32> {")
    w("  return mat4x4<f32>(aiw[o], aiw[o + 1u], aiw[o + 2u], aiw[o + 3u]);")
    w("}")
    w("")
    # bicubic base
    w("// Bicubic (a = -0.75, edges clamped) 2x of the source luma: the 4 depth-to-space samples of the source pixel at `fp`, read from the")
    w("// 5x5 source neighbourhood. Residual networks add their correction to this.")
    w("fn ai_bicubic(fp: vec2<i32>) -> vec4<f32> {")
    w("  let sm = vec2<i32>(textureDimensions(prepassTex)) - vec2<i32>(1);")
    for r in range(-2, 3):
        w(f"  let r{r + 2} = array<f32, 5>(" + ", ".join(f"ai_luma(fp + vec2<i32>({c}, {r}), sm)" for c in range(-2, 3)) + ");")
    for r in range(5):
        for d in range(2):
            terms = " + ".join(f"{f(BIC[d, c])} * r{r}[{c}]" for c in range(5) if abs(BIC[d, c]) > 1e-9)
            w(f"  let h{d}_{r} = {terms};")
    out = []
    for dy in range(2):
        for dx in range(2):
            out.append(" + ".join(f"{f(BIC[dy, r])} * h{dx}_{r}" for r in range(5) if abs(BIC[dy, r]) > 1e-9))
    w("  return vec4<f32>(" + ",\n    ".join(out) + ");")
    w("}")
    w("")

    for ch in chans:
        g = ch // 4  # groups = textures per feature map
        out_t = f"AiOut{g}"
        ctor = lambda names: f"{out_t}({', '.join(names)})"
        acc = [f"a{i}" for i in range(g)]
        w(f"// {ch} channels")
        w(f"fn ai_l0_{ch}(pos: vec4<f32>, relu: bool) -> {out_t} {{")
        w("  let mx = vec2<i32>(textureDimensions(prepassTex)) - vec2<i32>(1);")
        w("  let fp = vec2<i32>(pos.xy);")
        for og in range(g):
            w(f"  var a{og} = aiw[{9 * g + og}u];")
        for t, (dx, dy) in enumerate(TAPS):
            w("  {")
            w(f"    let y = ai_luma(fp + vec2<i32>({dx}, {dy}), mx);")
            for og in range(g):
                w(f"    a{og} = a{og} + aiw[{og * 9 + t}u] * y;")
            w("  }")
        w("  if (relu) {")
        for og in range(g):
            w(f"    a{og} = max(a{og}, vec4<f32>(0.0));")
        w("  }")
        w(f"  return {ctor(acc)};")
        w("}")
        w("")
        w(f"// One {ch}->{ch} 3x3 conv layer whose weights start at `base` (vec4 index).")
        w(f"fn ai_hidden_{ch}(pos: vec4<f32>, base: u32, relu: bool) -> {out_t} {{")
        w("  let fp = vec2<i32>(pos.xy);")
        w("  let mx = vec2<i32>(textureDimensions(aiIn0)) - vec2<i32>(1);")
        for og in range(g):
            w(f"  var a{og} = aiw[base + {36 * g * g + og}u];")
        for t, (dx, dy) in enumerate(TAPS):
            w("  {")
            w(f"    let p = clamp(fp + vec2<i32>({dx}, {dy}), vec2<i32>(0), mx);")
            for ig in range(g):
                w(f"    let i{ig} = textureLoad(aiIn{ig}, p, 0);")
            for og in range(g):
                for ig in range(g):
                    w(f"    a{og} = a{og} + ai_mat(base + {(og * g + ig) * 36 + 4 * t}u) * i{ig};")
            w("  }")
        w("  if (relu) {")
        for og in range(g):
            w(f"    a{og} = max(a{og}, vec4<f32>(0.0));")
        w("  }")
        w(f"  return {ctor(acc)};")
        w("}")
        w("")
        w(f"// Last layer: input is L(mid+1) + L0 (long skip); the 4 outputs are the 2x2 depth-to-space samples of the doubled luma (plus the")
        w("// bicubic base when `residual`).")
        w(f"fn ai_last_{ch}(pos: vec4<f32>, base: u32, residual: bool, skip: bool) -> vec4<f32> {{")
        w("  let fp = vec2<i32>(pos.xy);")
        w("  let mx = vec2<i32>(textureDimensions(aiIn0)) - vec2<i32>(1);")
        w(f"  var a = aiw[base + {36 * g}u];")
        for t, (dx, dy) in enumerate(TAPS):
            w("  {")
            w(f"    let p = clamp(fp + vec2<i32>({dx}, {dy}), vec2<i32>(0), mx);")
            for ig in range(g):
                w(f"    var s{ig} = textureLoad(aiIn{ig}, p, 0);")
            w("    if (skip) {")
            for ig in range(g):
                w(f"      s{ig} = s{ig} + textureLoad(aiSkip{ig}, p, 0);")
            w("    }")
            for ig in range(g):
                w(f"    a = a + ai_mat(base + {ig * 36 + 4 * t}u) * s{ig};")
            w("  }")
        w("  if (residual) {")
        w("    a = a + ai_bicubic(fp);")
        w("  }")
        w("  return a;")
        w("}")
        w("")

    for k, ch, mid, residual, allrelu in archs():
        g = ch // 4
        hid = 36 * g * g + g
        w(f"// shape {k}: {ch} channels, {mid} ReLU layers{', residual' if residual else ''}{', all-ReLU, no skip' if allrelu else ''}; {blob_size(g, mid)} vec4 of weights")
        w("@fragment")
        w(f"fn fs_ai_{k}_l0(@builtin(position) pos: vec4<f32>) -> AiOut{g} {{ return ai_l0_{ch}(pos, {'true' if allrelu else 'false'}); }}")
        for layer in range(1, mid + 2):
            w("@fragment")
            w(f"fn fs_ai_{k}_l{layer}(@builtin(position) pos: vec4<f32>) -> AiOut{g} {{ return ai_hidden_{ch}(pos, {10 * g + (layer - 1) * hid}u, "
              f"{'true' if allrelu or layer <= mid else 'false'}); }}")
        w("@fragment")
        w(f"fn fs_ai_{k}_l{mid + 2}(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{ return ai_last_{ch}(pos, "
          f"{10 * g + (mid + 1) * hid}u, {'true' if residual else 'false'}, {'false' if allrelu else 'true'}); }}")
        w("")
    gen_micro(w)
    w("// AI_END")
    return "\n".join(o) + "\n"


def same_f32(text):
    """Float literals reduced to f32 precision, so --check ignores digits beyond what the shader can represent."""
    def r(m):
        return repr(struct.unpack("f", struct.pack("f", float(m.group(0))))[0])
    return re.sub(r"\d+\.\d{11,}", r, text)


if __name__ == "__main__":
    path = __file__.replace("scripts/gen-ai-wgsl.py", "shared/shaders_ai.wgsl")
    out = gen()
    if "--check" in sys.argv:
        src = open(path).read()
        sys.exit(0 if same_f32(out) == same_f32(src) else "shared/shaders_ai.wgsl is not up to date: run scripts/gen-ai-wgsl.py")
    open(path, "w").write(out)
