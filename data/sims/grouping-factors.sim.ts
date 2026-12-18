/**
 * Numbers quoted on "Grouping factors and levels" (src/content/topics/design/grouping-factors.mdx): how precisely a
 * between-group SD is estimated from J groups of 10 observations (true τ = 0.5 residual SDs), by REML
 * (y ~ 1 + (1 | g), closed form for balanced data, identical to lme4; checked in __tests__/designmath.test.ts).
 * 10,000 datasets per J. Writes data/results/grouping-factors.json.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { balancedInterceptREML } from '../../src/lib/lmm/designmath';
import { mulberry32, normal } from '../../src/lib/lmm/random';

it('few levels', () => {
  const n = 10;
  const tau = 0.5;
  const NSIM = 10000;
  const out: Record<string, unknown> = { n, tau, nsim: NSIM };
  for (const J of [3, 5, 8, 10, 20, 40]) {
    const z = normal(mulberry32(J));
    const y = new Float64Array(J * n);
    const est: number[] = [];
    for (let r = 0; r < NSIM; r++) {
      for (let j = 0; j < J; j++) {
        const u = tau * z();
        for (let k = 0; k < n; k++) y[j * n + k] = u + z();
      }
      const f = balancedInterceptREML(y, J, n);
      est.push(f.tau);
    }
    est.sort((a, b) => a - b);
    const q = (p: number) => est[Math.floor(p * NSIM)];
    out[`J${J}`] = { zeroRate: est.filter((v) => v === 0).length / NSIM, q10: q(0.1), median: q(0.5), q90: q(0.9) };
  }
  writeFileSync(join(__dirname, '../results/grouping-factors.json'), JSON.stringify(out, null, 1));
});
