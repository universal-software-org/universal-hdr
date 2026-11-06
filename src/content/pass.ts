export const CLEAR_BLACK = { r: 0, g: 0, b: 0, a: 1 };

/** One full-screen triangle into `targets` (cleared to black first): the shape of every render pass the overlay encodes. */
export function fullscreenPass(
  encoder: GPUCommandEncoder,
  {
    targets,
    pipeline,
    bindGroup,
    timestampWrites,
  }: {
    targets: GPUTextureView[];
    pipeline: GPURenderPipeline;
    bindGroup: GPUBindGroup;
    timestampWrites?: GPURenderPassTimestampWrites;
  },
): void {
  const p = encoder.beginRenderPass({
    colorAttachments: targets.map((view) => ({
      view,
      loadOp: 'clear' as const,
      storeOp: 'store' as const,
      clearValue: CLEAR_BLACK,
    })),
    ...(timestampWrites ? { timestampWrites } : {}),
  });
  p.setPipeline(pipeline);
  p.setBindGroup(0, bindGroup);
  p.draw(3);
  p.end();
}
