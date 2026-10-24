import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['tests/**/*.test.ts'],
    environment: 'node',
    coverage: {
      provider: 'v8',
      include: ['src/**'],
      // Entry points only call start*(); the .d.ts declares the build's virtual modules.
      exclude: ['src/entrypoints/**', 'src/**/*.d.ts'],
      reporter: ['text', 'text-summary', 'html', 'lcov'],
      // Just under the measured totals (the WebGPU modules have no unit tests); raise them when coverage grows.
      thresholds: { statements: 50, branches: 54, functions: 65, lines: 49 },
    },
  },
});
