/** Bind-group slots, as declared by `@group(0) @binding(n)` in shared/shaders.wgsl, shaders_ai.wgsl and aicompute.ts: one table so a renumbering there is a one-place change here. */
export const B = {
  UNIFORMS: 0,
  SAMPLER: 1,
  EXTERNAL: 2,
  MID: 3,
  STATS: 4,
  /** The AI upscaler's YCbCr copy of the source. */
  PREPASS: 5,
  HIST: 7,
  STATS_RW: 8,
  WEIGHTS: 9,
  TONE_LUT: 10,
  /** Feature maps of the previous layer: AI_IN + i for i < 4. */
  AI_IN: 11,
  /** Layer-0 feature maps for the long skip: AI_SKIP + i for i < 4. */
  AI_SKIP: 15,
  AI_OUT: 19,
  /** Storage outputs of a compute AI layer: AI_STORE + i for i < 4 (the last layer writes AI_STORE). */
  AI_STORE: 20,
  /** Which layers run on each 32x8 tile (aicompute.ts AI_RUN), read by the compute AI layers. */
  TILE_FLAGS: 24,
  /** The tile scheduler (aicompute.ts aiSparseWgsl): the previous frame's PREPASS, its parameters and its per-tile results. */
  PREPASS_PREV: 25,
  SPARSE_PARAMS: 26,
  TILE_SUMMARY: 27,
  TILE_CLASS: 28,
} as const;
