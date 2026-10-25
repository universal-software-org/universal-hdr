import { defineConfig } from 'vitest/config';
import { virtualAssets } from './scripts/assets.mjs';

export default defineConfig({
  // The shader source and the AI weights, as in the build.
  plugins: [virtualAssets()],
  test: {
    include: ['tests/**/*.test.ts'],
    environment: 'node',
    coverage: {
      provider: 'v8',
      include: ['src/**'],
      // Entry points only call start*(); the .d.ts declares the build's virtual modules.
      exclude: ['src/entrypoints/**', 'src/**/*.d.ts'],
      reporter: ['text', 'text-summary', 'html', 'lcov'],
      // Just under the measured totals; raise them when coverage grows.
      thresholds: { statements: 95, branches: 88, functions: 95, lines: 97 },
    },
  },
});
