/**
 * Numbers quoted on "Missing and unbalanced data" (src/content/topics/design/missing-unbalanced.mdx): a five-wave
 * longitudinal study with dropout that is absent, completely at random (MCAR), at random given the previous observed
 * score (MAR) or not at random (depends on the score that goes missing, MNAR). The average change per wave is
 * estimated by a mixed model on all available data, a mixed model on completers only (what repeated-measures ANOVA
 * uses), and the slope of the observed wave means. 1000 datasets per mechanism. Scenarios can be run separately
 * (`-t MAR`); each run merges its results into data/results/missing-unbalanced.json.
 */
import { it } from 'vitest';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { lmer } from '../../src/lib/lmm/fit';
import { coefTable } from '../../src/lib/lmm/inference';
import { qT2 } from '../../src/lib/lmm/distributions';
import { simulateDropout, type DropoutMechanism, type DropoutSpec } from '../../src/lib/lmm/designsim';

export const base: Omit<DropoutSpec, 'mechanism'> = { nSubj: 60, waves: 5, beta0: 50, beta1: -2, sd0: 8, sd1: 1.5, sigma: 4, rate: 0.15, strength: 1.5 };
const NSIM = 1000;
const RESULTS = join(__dirname, '../results/missing-unbalanced.json');
const F = 'y ~ time + (1 + time | subj)';

function waveMeansSlope(y: (number | null)[], time: number[], waves: number): number {
  const sum = new Array(waves).fill(0);
  const cnt = new Array(waves).fill(0);
  y.forEach((v, i) => {
    if (v !== null) {
      sum[time[i]] += v;
      cnt[time[i]]++;
    }
  });
  const t = [...Array(waves).keys()].filter((k) => cnt[k] > 0);
  const m = t.map((k) => sum[k] / cnt[k]);
  const mt = t.reduce((a, b) => a + b, 0) / t.length;
  const mm = m.reduce((a, b) => a + b, 0) / m.length;
  return t.reduce((a, k, j) => a + (k - mt) * (m[j] - mm), 0) / t.reduce((a, k) => a + (k - mt) ** 2, 0);
}

for (const mech of ['none', 'MCAR', 'MAR', 'MNAR'] as DropoutMechanism[]) {
  it(mech, () => {
    const spec: DropoutSpec = { ...base, mechanism: mech };
    const acc = { lmm: [] as number[][], completers: [] as number[][], means: [] as number[], nObs: [] as number[], nCompleters: [] as number[] };
    for (let r = 1; r <= NSIM; r++) {
      const d = simulateDropout(spec, r);
      const all = { y: d.y, time: d.time, subj: d.subj };
      const keep = d.completer.map((c, i) => (c ? i : -1)).filter((i) => i >= 0);
      const comp = { y: keep.map((i) => d.y[i]), time: keep.map((i) => d.time[i]), subj: keep.map((i) => d.subj[i]) };
      for (const [k, data] of [['lmm', all], ['completers', comp]] as const) {
        const row = coefTable(lmer(F, data), 'satterthwaite', 2)[1];
        const q = qT2(0.05, row.df);
        acc[k].push([row.estimate, row.se, row.estimate - q * row.se <= base.beta1 && base.beta1 <= row.estimate + q * row.se ? 1 : 0]);
      }
      acc.means.push(waveMeansSlope(d.y, d.time, base.waves));
      acc.nObs.push(d.y.filter((v) => v !== null).length);
      acc.nCompleters.push(keep.length / base.waves);
    }
    const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
    const sd = (v: number[]) => Math.sqrt(v.reduce((a, b) => a + (b - mean(v)) ** 2, 0) / (v.length - 1));
    const summ = (rows: number[][]) => ({
      meanEstimate: mean(rows.map((r) => r[0])),
      bias: mean(rows.map((r) => r[0])) - base.beta1,
      sdEstimate: sd(rows.map((r) => r[0])),
      meanSE: mean(rows.map((r) => r[1])),
      coverage: mean(rows.map((r) => r[2])),
    });
    const out = existsSync(RESULTS) ? JSON.parse(readFileSync(RESULTS, 'utf8')) : {};
    out[mech] = {
      spec,
      nsim: NSIM,
      formula: F,
      meanObservedRows: mean(acc.nObs),
      meanCompleters: mean(acc.nCompleters),
      lmmAllData: summ(acc.lmm),
      lmmCompleters: summ(acc.completers),
      waveMeans: { meanEstimate: mean(acc.means), bias: mean(acc.means) - base.beta1, sdEstimate: sd(acc.means) },
    };
    writeFileSync(RESULTS, JSON.stringify(out, null, 1));
  });
}
