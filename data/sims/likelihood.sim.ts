/**
 * Numbers quoted on "Likelihood in brief" (src/content/topics/foundations/likelihood.mdx): the demo's design
 * (participants with 6 trials each, true τ = 40 ms, σ = 60 ms, random-intercept model), simulated 2000 times for 4,
 * 10 and 40 participants. For each sample, the REML estimate of τ and its 95% profile-likelihood interval (computed
 * on a 0.25 ms grid, as in the demo but finer). Writes data/results/likelihood.json. A few seconds.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { mulberry32, normal } from '../../src/lib/lmm/random';
import { groupStats, profileSigma } from '../../src/lib/lmm/onewayLik';

const NSIM = 2000;
const TAU = 40;
const SIGMA = 60;
const N_TRIALS = 6;
const out: Record<string, unknown> = {};

for (const J of [4, 10, 40]) {
  it(`J = ${J}`, () => {
    let atZero = 0;
    let lowerZero = 0;
    let upperAbove2Tau = 0;
    let covers = 0;
    const taus = Array.from({ length: 1201 }, (_, i) => i * 0.25);
    for (let s = 1; s <= NSIM; s++) {
      const z = normal(mulberry32(123456 + s));
      const y: number[] = [];
      const g: number[] = [];
      for (let j = 0; j < J; j++) {
        const u = z();
        for (let i = 0; i < N_TRIALS; i++) {
          y.push(500 + TAU * u + SIGMA * z());
          g.push(j);
        }
      }
      const groups = groupStats(y, g);
      const prof = taus.map((t) => profileSigma(groups, t, true, 5, 400).logLik);
      const max = Math.max(...prof);
      const inside = taus.filter((_, i) => prof[i] >= max - 1.92);
      if (prof.indexOf(max) === 0) atZero++;
      if (inside[0] === 0) lowerZero++;
      if (inside[inside.length - 1] > 2 * TAU) upperAbove2Tau++;
      if (inside[0] <= TAU && inside[inside.length - 1] >= TAU) covers++;
    }
    out[`J${J}`] = {
      J,
      nTrials: N_TRIALS,
      tau: TAU,
      sigma: SIGMA,
      nsim: NSIM,
      estimateAtZero: atZero / NSIM,
      intervalStartsAtZero: lowerZero / NSIM,
      intervalAbove2Tau: upperAbove2Tau / NSIM,
      coverage: covers / NSIM,
    };
    writeFileSync(join(__dirname, '../results/likelihood.json'), JSON.stringify(out, null, 1));
  });
}
