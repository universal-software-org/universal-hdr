import { defineConfig } from 'vitest/config';
import { virtualAssets } from './scripts/assets.mjs';

export default defineConfig({
  // The shader source and the AI weights, as in the build.
  plugins: [virtualAssets()],
  test: {
    include: ['tests/**/*.test.ts'],
    environment: 'node',
    pool: 'threads',
    coverage: {
      provider: 'v8',
      include: ['src/**'],
      // Entry points only call start*(); the .d.ts declares the build's virtual modules.
      exclude: ['src/entrypoints/**', 'src/**/*.d.ts'],
      reporter: ['text', 'text-summary', 'html', 'lcov'],
      // Recalibrated after pruning mock-heavy unit tests (real GPU/AI wiring is covered by e2e/).
      thresholds: { statements: 88, branches: 79, functions: 90, lines: 91 },
    },
  },
});
