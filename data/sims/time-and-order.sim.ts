/**
 * Numbers quoted on "Time, order and practice" (src/content/topics/design/time-and-order.mdx): a two-condition
 * within-participant experiment with a practice effect (responses speed up over the session) and no true condition
 * effect. Three trial orders (fixed blocks, counterbalanced blocks, random) × two practice shapes (linear, levels off)
 * × analyses with and without a term for time. 1000 datasets per cell, lmer default optimizer, Satterthwaite df.
 * Run one design per process with -t fixed / -t counterbalanced / -t random; results are merged into
 * data/results/time-and-order.json.
 */
import { it } from 'vitest';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { lmer } from '../../src/lib/lmm/fit';
import { coefTable } from '../../src/lib/lmm/inference';
import { simulateOrder, type OrderDesign, type OrderSpec } from '../../src/lib/lmm/designsim';

export const base: Omit<OrderSpec, 'design' | 'shape'> = {
  nSubj: 24, trialsPerCond: 40, beta0: 600, effect: 0, sdInt: 60, sdEffect: 20, practice: 80, sdPractice: 30, sigma: 80,
};
const analyses: Record<string, string> = {
  ignore: 'rt ~ cond + (1 + cond | subj)',
  trial: 'rt ~ cond + trial_c + (1 + cond + trial_c | subj)',
  half: 'rt ~ cond + half + (1 + cond | subj)',
};
const NSIM = 1000;
const out = join(__dirname, '../results/time-and-order.json');

for (const design of ['fixed', 'counterbalanced', 'random'] as OrderDesign[]) {
  it(design, () => {
    const res: Record<string, unknown> = {};
    for (const shape of ['linear', 'levels-off'] as const) {
      const spec: OrderSpec = { ...base, design, shape };
      // In the fixed design, half is identical to cond, so that analysis is not identifiable.
      const keys = Object.keys(analyses).filter((k) => !(design === 'fixed' && k === 'half'));
      const acc: Record<string, { p: number[]; est: number[]; se: number[]; singular: number }> = {};
      for (const k of keys) acc[k] = { p: [], est: [], se: [], singular: 0 };
      for (let r = 1; r <= NSIM; r++) {
        const data = simulateOrder(spec, r);
        for (const k of keys) {
          const fit = lmer(analyses[k], data);
          const row = coefTable(fit)[1];
          acc[k].p.push(row.p);
          acc[k].est.push(row.estimate);
          acc[k].se.push(row.se);
          if (fit.singular) acc[k].singular++;
        }
      }
      const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
      const sd = (v: number[]) => Math.sqrt(v.reduce((a, b) => a + (b - mean(v)) ** 2, 0) / (v.length - 1));
      const cell: Record<string, unknown> = { spec };
      for (const k of keys)
        cell[k] = {
          formula: analyses[k],
          falsePositive: mean(acc[k].p.map((p) => (p < 0.05 ? 1 : 0))),
          meanEstimate: mean(acc[k].est),
          sdEstimate: sd(acc[k].est),
          meanSE: mean(acc[k].se),
          singular: acc[k].singular / NSIM,
        };
      res[shape] = cell;
    }
    const all = existsSync(out) ? JSON.parse(readFileSync(out, 'utf8')) : {};
    all[design] = { nsim: NSIM, ...res };
    writeFileSync(out, JSON.stringify(all, null, 1));
  });
}
