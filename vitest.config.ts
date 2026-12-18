import { defineConfig } from 'vitest/config';

/** Unit tests (`npm test`). Long Monte Carlo runs live in data/sims and run with `npm run sims` (vitest.sims.config.ts). */
export default defineConfig({
  test: {
    testTimeout: 60_000,
  },
});
