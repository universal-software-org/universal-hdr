/** Bind-group slots, as declared by `@group(0) @binding(n)` in shared/shaders.wgsl and shaders_ai.wgsl: one table so a renumbering there is a one-place change here. */
export const B = {
  UNIFORMS: 0,
  SAMPLER: 1,
  EXTERNAL: 2,
  MID: 3,
  STATS: 4,
  CLEAN: 5,
  PREV: 6,
  HIST: 7,
  STATS_RW: 8,
  WEIGHTS: 9,
  TONE_LUT: 10,
  /** Feature maps of the previous layer: AI_IN + i for i < 4. */
  AI_IN: 11,
  /** Layer-0 feature maps for the long skip: AI_SKIP + i for i < 4. */
  AI_SKIP: 15,
  AI_OUT: 19,
} as const;
