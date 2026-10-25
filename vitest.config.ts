import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['tests/**/*.test.ts'],
    environment: 'node',
    coverage: {
      provider: 'v8',
      include: ['src/**'],
      // Entry points only call start*(); the .d.ts declares the build's virtual modules. The WebGPU modules (device, passes, overlay)
      // need a real GPU, so they are left out of the number; the math they use (aimath, uniforms) is covered.
      exclude: [
        'src/entrypoints/**',
        'src/**/*.d.ts',
        'src/content/gpu.ts',
        'src/content/ai.ts',
        'src/content/micro.ts',
        'src/content/overlay.ts',
      ],
      reporter: ['text', 'text-summary', 'html', 'lcov'],
      // Just under the measured totals; raise them when coverage grows.
      thresholds: { statements: 90, branches: 84, functions: 85, lines: 90 },
    },
  },
});
