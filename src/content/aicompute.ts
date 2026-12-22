// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// WGSL of the AI upscaler's compute + f16 path, generated at run time per model with its weights baked in as literals: pure, no GPU,
// so unit-testable.
//
// Every layer is one 32x8 workgroup per output tile: the 256 invocations first load the tile's halo of the input into workgroup memory
// together, then each computes one pixel from it (SIMD32 where the GPU offers it). Same networks, blob layout and depth-to-space
// output as the fragment passes (scripts/gen-ai-wgsl.py).
//
// Only the tiles that need it run (aiSparseWgsl flags them; every pass is dispatched over the whole grid of tiles, so they run in
// the picture's own order, and a workgroup whose tile is not flagged for it returns at once): a tile whose source luma is bit for
// bit that of the previous frame, neighbours included, is skipped and keeps its output; a FLAT one gets the bicubic base alone
// (cs_ai_bicubic_flat); a NET one runs the network, with the ring of tiles around it for the layers before the last.
import { aiGroups } from './aimodels';
import type { AiModel } from './aimodels';
import { B } from './bindings';

/** Output pixels per workgroup. */
export const AI_TILE = { w: 32, h: 8 } as const;
/** Workgroups that cover a `w` x `h` video. */
export const aiDispatch = (w: number, h: number): [number, number] => [
  Math.ceil(w / AI_TILE.w),
  Math.ceil(h / AI_TILE.h),
];
/** The entry points of `model`'s module, in the order they run. */
export const aiComputeEntries = (model: AiModel): string[] => [
  'cs_ai_l0',
  ...Array.from({ length: model.mid + 1 }, (_, i) => `cs_ai_l${i + 1}`),
  'cs_ai_last',
  'cs_ai_bicubic_flat',
];

/**
 * How far, in source pixels, an output pixel of the network looks: one for each of its 3x3 convolutions. At most a tile's height,
 * so all a tile depends on lies in the 3x3 tiles around it.
 */
export const aiHaloRadius = (model: AiModel): number => model.mid + 3;
/** Luma range (10-bit codes of the prepass, neighbouring tiles included) up to which a tile is FLAT: 3 / 255. */
export const AI_FLAT_CODES = Math.floor((3 * 1023) / 255);
/** The bits of a tile's flags: what runs on it. */
export const AI_RUN = {
  /** cs_ai_bicubic_flat: a FLAT tile. */
  flat: 1,
  /** cs_ai_l0 .. cs_ai_l<mid + 1>: a NET tile, or a neighbour of one. */
  ring: 2,
  /** cs_ai_last: a NET tile. */
  net: 4,
} as const;
/** Tiles per workgroup of cs_ai_dilate and cs_ai_ring. */
export const AI_TILE_GROUP = 64;

const F32 = new Float32Array(1);
const U32 = new Uint32Array(F32.buffer);

/** `v` rounded to the nearest binary16 value (ties to even), as a JavaScript number. */
function toF16(v: number): number {
  F32[0] = v;
  const x = U32[0]!;
  const sign = x >>> 31 ? -1 : 1;
  const e = ((x >>> 23) & 0xff) - 127;
  if (e === 128) return NaN;
  // The spacing of f16 values around `v`: 10 mantissa bits, and a fixed 2^-24 below the smallest normal 2^-14.
  const step = 2 ** (Math.max(e, -14) - 10);
  const t = Math.abs(F32[0]) / step;
  const low = Math.floor(t);
  const up = t - low > 0.5 || (t - low === 0.5 && low % 2 === 1);
  return sign * (low + (up ? 1 : 0)) * step;
}

/** The WGSL f16 literal of a weight: exactly the value the GPU would store in an f16. Throws when f16 cannot hold it. */
export function f16Literal(v: number): string {
  const r = toF16(v);
  if (!(Math.abs(r) <= 65504)) throw new Error(`weight ${v} does not fit f16`);
  return `${r}h`;
}

const seq = (n: number): number[] => Array.from({ length: n }, (_, i) => i);
const TAPS = [-1, 0, 1].flatMap((dy) => [-1, 0, 1].map((dx) => ({ dx, dy })));

/** Bicubic kernel, a = -0.75, as in scripts/ai_ref.py. */
function cubic(x: number): number {
  const d = Math.abs(x);
  if (d <= 1) return 1.25 * d ** 3 - 2.25 * d ** 2 + 1;
  return d < 2 ? -0.75 * d ** 3 + 3.75 * d ** 2 - 6 * d + 3 : 0;
}
/** The 1-D taps (offsets -2..+2) of the 2x bicubic for the even and the odd output sample. */
const BIC = [-0.25, 0.25].map((p) => seq(5).map((i) => cubic(i - 2 - p)));

/** `index + offset` as a u32 expression. */
const at = (index: string, offset: number): string => `${index} ${offset < 0 ? '-' : '+'} ${Math.abs(offset)}u`;

/**
 * Loads the tile's halo of radius `r` into workgroup memory, clamped to the image (`mx`): `store` writes texel `p` to slot `n`. The
 * invocations share the work, each taking every 256th slot.
 */
function halo(r: number, store: string): string {
  const w = AI_TILE.w + 2 * r;
  return `  for (var n = li; n < ${w * (AI_TILE.h + 2 * r)}u; n = n + ${AI_TILE.w * AI_TILE.h}u) {
    let p = clamp(tile + vec2<i32>(i32(n % ${w}u), i32(n / ${w}u)) - vec2<i32>(${r}), vec2<i32>(0), mx);
${store}  }
`;
}

/**
 * One entry point, one workgroup per tile: out at once unless the tile's flags have the bit `run` (a branch that is the same for
 * the whole workgroup, as the barrier after it requires), then the halo loads, the barrier and the pixel's own work in `body`.
 * `dimsOf` is a texture of the video's size.
 */
function entry(name: string, run: number, subgroup32: boolean, dimsOf: string, loads: string, body: string): string {
  const tile = `vec2<u32>(${AI_TILE.w}u, ${AI_TILE.h}u)`;
  return `@compute @workgroup_size(${AI_TILE.w}, ${AI_TILE.h})${subgroup32 ? ' @subgroup_size(32)' : ''}
fn ${name}(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  if ((tileFlags[wg.y * nw.x + wg.x] & ${run}u) == 0u) {
    return;
  }
  let dim = vec2<i32>(textureDimensions(${dimsOf}));
  let mx = dim - vec2<i32>(1);
  let corner = wg.xy * ${tile};
  let tile = vec2<i32>(corner);
${loads}  workgroupBarrier();
  let px = corner + lid.xy;
  if (px.x >= u32(dim.x) || px.y >= u32(dim.y)) {
    return;
  }
  let c = (lid.y + 1u) * ${AI_TILE.w + 2}u + lid.x + 1u;
${body}}
`;
}

/**
 * The module for `model` with `weights` (decodeWeights) baked in. `subgroup32` asks for SIMD32, which needs the `subgroups` and
 * `subgroup-size-control` device features. `r16` writes the output as the doubled luma itself, one r16float texel per sample at
 * twice the video's size (clamped to 0..1), which needs `texture-formats-tier1`; else its four samples per source pixel go into one
 * rgba16float texel.
 */
export function aiComputeWgsl(model: AiModel, weights: Float32Array, subgroup32: boolean, r16 = false): string {
  const g = aiGroups(model);
  const groups = seq(g);
  const relu = model.allRelu === true;
  const hidden = 36 * g * g + g;
  /** The vec4 at vec4 index `i` of the blob, as a literal. */
  const lit = (i: number): string =>
    `vec4<f16>(${seq(4)
      .map((k) => f16Literal(weights[i * 4 + k]!))
      .join(', ')})`;
  const rectify = (outputs: number[]) => outputs.map((o) => `  a${o} = max(a${o}, vec4<f16>(0.0h));\n`).join('');
  const store = (outputs: number[]) => outputs.map((o) => `  textureStore(out${o}, px, vec4<f32>(a${o}));\n`).join('');
  /** The network's output, the four depth-to-space samples in the vec4 `v`, into the output texture. */
  const storeOutput = (v: string): string => {
    if (!r16) return `  textureStore(out0, px, ${v});\n`;
    let s = `  let y2 = clamp(${v}, vec4<f32>(0.0), vec4<f32>(1.0));\n`;
    for (const i of seq(4)) {
      const texel = `vec2<i32>(px * 2u) + vec2<i32>(${i & 1}, ${i >> 1})`;
      s += `  textureStore(outTex, ${texel}, vec4<f32>(y2.${'xyzw'[i]}, 0.0, 0.0, 1.0));\n`;
    }
    return s;
  };
  const smSize = (AI_TILE.w + 2) * (AI_TILE.h + 2);
  const neighbour = (dx: number, dy: number) => at('c', dy * (AI_TILE.w + 2) + dx);

  /** `outputs` vec4s from the `g` groups in `sm`, a 3x3 conv whose weights start at vec4 `base`: mat [og][ig][tap], then the bias. */
  const conv = (base: number, outputs: number[]): string => {
    const bias = base + 36 * g * outputs.length;
    let s = outputs.map((o) => `  var a${o} = ${lit(bias + o)};\n`).join('');
    TAPS.forEach(({ dx, dy }, t) => {
      s += '  {\n';
      for (const i of groups) s += `    let i${i} = sm[(${neighbour(dx, dy)}) * ${g}u + ${i}u];\n`;
      for (const o of outputs)
        for (const i of groups)
          for (const j of seq(4))
            s += `    a${o} = fma(${lit(base + ((o * g + i) * 9 + t) * 4 + j)}, vec4<f16>(i${i}.${'xyzw'[j]}), a${o});\n`;
      s += '  }\n';
    });
    return s;
  };
  const loadGroups = (skip: boolean): string =>
    halo(
      1,
      groups
        .map((i) => {
          const sum = `textureLoad(aiIn${i}, p, 0)` + (skip ? ` + textureLoad(aiSkip${i}, p, 0)` : '');
          return `    sm[n * ${g}u + ${i}u] = vec4<f16>(${sum});\n`;
        })
        .join(''),
    );

  const first = (): string => {
    let body = groups.map((o) => `  var a${o} = ${lit(9 * g + o)};\n`).join('');
    TAPS.forEach(({ dx, dy }, t) => {
      body += `  {\n    let y = vec4<f16>(smY[${neighbour(dx, dy)}]);\n`;
      for (const o of groups) body += `    a${o} = fma(${lit(o * 9 + t)}, y, a${o});\n`;
      body += '  }\n';
    });
    const load = halo(1, '    smY[n] = f16(textureLoad(prepassTex, p, 0).r);\n');
    return entry(
      'cs_ai_l0',
      AI_RUN.ring,
      subgroup32,
      'prepassTex',
      load,
      body + (relu ? rectify(groups) : '') + store(groups),
    );
  };

  const middle = (k: number): string => {
    const body = conv(10 * g + (k - 1) * hidden, groups) + (relu || k <= model.mid ? rectify(groups) : '');
    return entry(`cs_ai_l${k}`, AI_RUN.ring, subgroup32, 'aiIn0', loadGroups(false), body + store(groups));
  };

  // The bicubic base comes from a 5x5 window of the source luma, so from a halo of radius 2.
  const bw = AI_TILE.w + 4;
  const bicubic = (): string => {
    let s = `  let cb = (lid.y + 2u) * ${bw}u + lid.x + 2u;\n`;
    for (const r of seq(5)) for (const x of seq(5)) s += `  let s${r}_${x} = smB[${at('cb', (r - 2) * bw + x - 2)}];\n`;
    const sum = (taps: number[], of: (i: number) => string) =>
      seq(5)
        .filter((i) => Math.abs(taps[i]!) > 1e-9)
        .map((i) => `${taps[i]} * ${of(i)}`)
        .join(' + ');
    for (const r of seq(5)) for (const d of seq(2)) s += `  let h${d}_${r} = ${sum(BIC[d]!, (x) => `s${r}_${x}`)};\n`;
    const out = seq(4).map((i) => sum(BIC[i >> 1]!, (r) => `h${i & 1}_${r}`));
    return s + `  let bicubic = vec4<f32>(${out.join(',\n    ')});\n`;
  };
  const sourceHalo = (): string => halo(2, '    smB[n] = textureLoad(prepassTex, p, 0).r;\n');

  const last = (): string => {
    let loads = loadGroups(!relu);
    let body = conv(10 * g + (model.mid + 1) * hidden, [0]);
    if (model.residual) {
      loads += sourceHalo();
      body += bicubic() + storeOutput('vec4<f32>(a0) + bicubic');
    } else body += storeOutput('vec4<f32>(a0)');
    return entry('cs_ai_last', AI_RUN.net, subgroup32, 'aiIn0', loads, body);
  };

  const flat = (): string =>
    entry(
      'cs_ai_bicubic_flat',
      AI_RUN.flat,
      subgroup32,
      'prepassTex',
      sourceHalo(),
      bicubic() + storeOutput('bicubic'),
    );

  const texture = (binding: number, name: string) => `@group(0) @binding(${binding}) var ${name}: texture_2d<f32>;\n`;
  return [
    'enable f16;\n',
    subgroup32 ? 'enable subgroups;\nenable subgroup_size_control;\n' : '',
    texture(B.PREPASS, 'prepassTex'),
    ...groups.map((i) => texture(B.AI_IN + i, `aiIn${i}`)),
    ...(relu ? [] : groups.map((i) => texture(B.AI_SKIP + i, `aiSkip${i}`))),
    ...groups.map(
      (i) => `@group(0) @binding(${B.AI_STORE + i}) var out${i}: texture_storage_2d<rgba16float, write>;\n`,
    ),
    // The last layer's own output texture: it shares a slot with out0, which that layer does not use.
    r16 ? `@group(0) @binding(${B.AI_STORE}) var outTex: texture_storage_2d<r16float, write>;\n` : '',
    `@group(0) @binding(${B.TILE_FLAGS}) var<storage, read> tileFlags: array<u32>;\n`,
    `var<workgroup> smY: array<f16, ${smSize}>;\n`,
    `var<workgroup> sm: array<vec4<f16>, ${smSize * g}>;\n`,
    `var<workgroup> smB: array<f32, ${bw * (AI_TILE.h + 4)}>;\n`,
    first(),
    ...seq(model.mid + 1).map((i) => middle(i + 1)),
    last(),
    flat(),
  ].join('');
}

/**
 * The module that schedules the tiles of a frame, three steps that each write one u32 per tile:
 * - `cs_ai_classify` (one workgroup per tile, one pixel per invocation) summarises the tile's own pixels: highest and lowest luma
 *   code, and whether one differs from the previous frame (all do with `forceFull`);
 * - `cs_ai_dilate` classes it from the summaries of the 3x3 tiles around it, which cover its receptive field (aiHaloRadius):
 *   SKIP (nothing changed), FLAT or NET;
 * - `cs_ai_ring` adds the flag for the layers before the last to the tiles within one tile of a NET one.
 */
export function aiSparseWgsl(): string {
  const { w, h } = AI_TILE;
  const storage = (binding: number, name: string) =>
    `@group(0) @binding(${binding}) var<storage, read_write> ${name}: array<u32>;\n`;
  /** The head of a step that takes one tile `t` per invocation. */
  const perTile = (name: string) => `@compute @workgroup_size(${AI_TILE_GROUP})
fn ${name}(@builtin(global_invocation_id) id: vec3<u32>) {
  let t = id.x;
  if (t >= sp.tiles.x * sp.tiles.y) {
    return;
  }
`;
  return `struct SparseParams {
  tiles: vec2<u32>,
  forceFull: u32,
};
@group(0) @binding(${B.SPARSE_PARAMS}) var<uniform> sp: SparseParams;
@group(0) @binding(${B.PREPASS}) var prepassTex: texture_2d<f32>;
@group(0) @binding(${B.PREPASS_PREV}) var prevTex: texture_2d<f32>;
${storage(B.TILE_SUMMARY, 'summary')}${storage(B.TILE_CLASS, 'tileClass')}${storage(B.TILE_FLAGS, 'tileFlags')}
// Over the tile, zero at the start of each workgroup: the highest luma code, the highest 1023 - code (so the lowest code), and
// whether a pixel differs from the previous frame. A summary packs them into bits 0..9, 10..19 and 20.
var<workgroup> hi: atomic<u32>;
var<workgroup> lo: atomic<u32>;
var<workgroup> diff: atomic<u32>;

@compute @workgroup_size(${w}, ${h})
fn cs_ai_classify(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let mx = vec2<i32>(textureDimensions(prepassTex)) - vec2<i32>(1);
  let p = min(vec2<i32>(wg.xy * vec2<u32>(${w}u, ${h}u) + lid.xy), mx);
  let y = textureLoad(prepassTex, p, 0).r;
  let code = u32(y * 1023.0 + 0.5);
  atomicMax(&hi, code);
  atomicMax(&lo, 1023u - code);
  if (sp.forceFull != 0u || y != textureLoad(prevTex, p, 0).r) {
    atomicStore(&diff, 1u);
  }
  workgroupBarrier();
  if (li == 0u) {
    summary[wg.y * nw.x + wg.x] = atomicLoad(&hi) | (atomicLoad(&lo) << 10u) | (atomicLoad(&diff) << 20u);
  }
}

// The tile at offset (i % 3 - 1, i / 3 - 1) from tile \`t\`, inside the grid.
fn neighbour(t: u32, i: u32) -> u32 {
  let p = vec2<i32>(i32(t % sp.tiles.x), i32(t / sp.tiles.x)) + vec2<i32>(i32(i % 3u), i32(i / 3u)) - vec2<i32>(1);
  let q = vec2<u32>(clamp(p, vec2<i32>(0), vec2<i32>(sp.tiles) - vec2<i32>(1)));
  return q.y * sp.tiles.x + q.x;
}

${perTile('cs_ai_dilate')}  var high = 0u;
  var low = 0u;
  var changed = 0u;
  for (var i = 0u; i < 9u; i = i + 1u) {
    let s = summary[neighbour(t, i)];
    high = max(high, s & 1023u);
    low = max(low, (s >> 10u) & 1023u);
    changed = changed | (s >> 20u);
  }
  var c = 0u;
  if (changed != 0u) {
    c = select(${AI_RUN.net}u, ${AI_RUN.flat}u, high + low - 1023u <= ${AI_FLAT_CODES}u);
  }
  tileClass[t] = c;
}

${perTile('cs_ai_ring')}  var near = 0u;
  for (var i = 0u; i < 9u; i = i + 1u) {
    near = near | tileClass[neighbour(t, i)];
  }
  tileFlags[t] = tileClass[t] | select(0u, ${AI_RUN.ring}u, (near & ${AI_RUN.net}u) != 0u);
}
`;
}
