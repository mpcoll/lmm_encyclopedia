/**
 * Numbers quoted on "Fixed and random effects" (src/content/topics/foundations/fixed-vs-random.mdx): how precisely the
 * between-level SD of a random intercept is estimated from 3, 5, 10 or 30 levels (10 observations per level,
 * residual SD 1, true between-level SD 0.5), by REML (closed form for balanced data, identical to lme4).
 * 20,000 datasets per setting; the exact probability of a zero estimate is computed alongside as a check:
 * P(τ̂ = 0) = P(F(J − 1, J(n − 1)) < 1 / (1 + n τ² / σ²)). Writes data/results/fixed-vs-random.json.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { onewayReml } from '../../src/lib/lmm/oneway';
import { pFUpper } from '../../src/lib/lmm/distributions';
import { mulberry32, normal } from '../../src/lib/lmm/random';

const NSIM = 20000;
const n = 10;
const tau = 0.5;

it('few levels', () => {
  const out: Record<string, unknown> = {};
  for (const J of [3, 5, 10, 30]) {
    const z = normal(mulberry32(1000 + J));
    const est: number[] = [];
    let singular = 0;
    for (let r = 0; r < NSIM; r++) {
      const groups = Array.from({ length: J }, () => {
        const u = tau * z();
        return Array.from({ length: n }, () => u + z());
      });
      const e = onewayReml(groups);
      est.push(e.tau);
      if (e.singular) singular++;
    }
    est.sort((a, b) => a - b);
    const q = (p: number) => est[Math.round((NSIM - 1) * p)];
    out[`J${J}`] = {
      levels: J,
      perLevel: n,
      tau,
      nsim: NSIM,
      singularRate: singular / NSIM,
      singularExact: 1 - pFUpper(1 / (1 + (n * tau * tau) / 1), J - 1, J * (n - 1)),
      q10: q(0.1),
      median: q(0.5),
      q90: q(0.9),
    };
  }
  writeFileSync(join(__dirname, '../results/fixed-vs-random.json'), JSON.stringify(out, null, 1));
});
