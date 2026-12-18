/**
 * The scenarios quoted on "Aggregating first: what you lose" (src/content/topics/foundations/aggregation.mdx): the
 * demo's design (two groups of 12 participants, residual SD 100 ms) with equal (21) or unequal (2 to 60) trials per
 * participant, between-participant SD 20 or 60 ms, and a true group difference of 0 or 40 ms. Each simulated
 * experiment is analysed by a t test on participant means and by a random-intercept mixed model (Satterthwaite).
 * 2000 experiments per scenario. Writes data/results/aggregation.json.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { EQUAL, UNEQUAL, analyse, simulate } from '../../src/components/demos/foundations/AggregationDemo';

const NSIM = 2000;
const out: Record<string, unknown> = {};

const summary = (rs: { est: number; se: number; p: number }[], truth: number) => {
  const n = rs.length;
  const m = rs.reduce((s, r) => s + r.est, 0) / n;
  return {
    n,
    mean: m,
    sd: Math.sqrt(rs.reduce((s, r) => s + (r.est - m) ** 2, 0) / (n - 1)),
    meanSE: rs.reduce((s, r) => s + r.se, 0) / n,
    reject: rs.filter((r) => r.p < 0.05).length / n,
    truth,
  };
};

for (const counts of ['equal', 'unequal'] as const) {
  for (const tau of [20, 60]) {
    for (const effect of [0, 40]) {
      const name = `${counts}_tau${tau}_effect${effect}`;
      it(name, () => {
        const agg = [];
        const lmm = [];
        let singular = 0;
        let identical = 0;
        for (let r = 0; r < NSIM; r++) {
          const res = analyse(simulate(counts === 'equal' ? EQUAL : UNEQUAL, tau, effect, 100000 + r));
          agg.push(res.agg);
          lmm.push(res.lmm);
          if (res.singular) singular++;
          if (Math.abs(res.agg.p - res.lmm.p) < 1e-4) identical++;
        }
        out[name] = {
          counts,
          tau,
          effect,
          nsim: NSIM,
          aggregate: summary(agg, effect),
          mixed: summary(lmm, effect),
          singularRate: singular / NSIM,
          sameP: identical / NSIM,
        };
        writeFileSync(join(__dirname, '../results/aggregation.json'), JSON.stringify(out, null, 1));
      });
    }
  }
}
