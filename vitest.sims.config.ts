import { defineConfig } from 'vitest/config';

/**
 * Long Monte Carlo runs whose results are quoted in the text of a page (data/sims/*.sim.ts). Not part of `npm test`.
 * Run with `npm run sims`, or one file: `npm run sims -- data/sims/compare-random-structures.sim.ts`.
 */
export default defineConfig({
  test: {
    include: ['data/sims/**/*.sim.ts'],
    testTimeout: 6 * 3600 * 1000,
  },
});
