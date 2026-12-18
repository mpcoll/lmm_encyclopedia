/**
 * Numbers quoted on "Shrinkage" (src/content/topics/foundations/shrinkage.mdx): the demo's design (20 participants
 * observed on 3 to 10 days), simulated 2000 times per scenario. For each participant, the error of their own
 * least-squares slope and intercept (no pooling) and of the mixed model's estimate (fixed effects + conditional modes
 * of y ~ day + (1 + day | subj), REML), binned by days observed; the bias for participants with extreme true slopes;
 * and the spread of the conditional modes. Writes data/results/shrinkage.json. About a minute per scenario.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { shrinkageErrors, shrinkageRun, type GrowthSpec, type ShrinkageRow } from '../../src/lib/lmm/growth';

export const N_OBS = [3, 3, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 10, 10, 10, 10];
const BINS = [
  { label: '3 days', min: 3, max: 3 },
  { label: '4-5 days', min: 4, max: 5 },
  { label: '6-8 days', min: 6, max: 8 },
  { label: '10 days', min: 10, max: 10 },
  { label: 'all', min: 0, max: 99 },
];
const base: GrowthSpec = { nObs: N_OBS, beta: [250, 10], tau: [25, 6], sigma: 30 };
const scenarios: Record<string, GrowthSpec> = {
  default: base,
  slopeSD0: { ...base, tau: [25, 0] },
  slopeSD15: { ...base, tau: [25, 15] },
};
const NSIM = 2000;
const out: Record<string, unknown> = {};

for (const [name, spec] of Object.entries(scenarios)) {
  it(name, () => {
    const runs: ShrinkageRow[][] = [];
    let singular = 0;
    let sdCm = 0;
    let sdEst = 0;
    // Bias for participants whose true slope is more than one true SD above the mean.
    let nExt = 0;
    let biasOls = 0;
    let biasCm = 0;
    for (let s = 1; s <= NSIM; s++) {
      const { rows, fit } = shrinkageRun(spec, 50000 + s);
      runs.push(rows);
      if (fit.singular) singular++;
      const cms = rows.map((r) => r.cm[1]);
      const m = cms.reduce((a, b) => a + b, 0) / cms.length;
      sdCm += Math.sqrt(cms.reduce((a, b) => a + (b - m) ** 2, 0) / (cms.length - 1));
      sdEst += fit.varcorr[0].sd[1];
      for (const r of rows) {
        if (spec.tau[1] > 0 && r.truth[1] > spec.beta[1] + spec.tau[1]) {
          nExt++;
          biasOls += r.ols![1] - r.truth[1];
          biasCm += r.cm[1] - r.truth[1];
        }
      }
    }
    out[name] = {
      spec,
      nsim: NSIM,
      slope: shrinkageErrors(runs, 1, BINS),
      intercept: shrinkageErrors(runs, 0, BINS),
      singularRate: singular / NSIM,
      meanSdOfConditionalModes: sdCm / NSIM,
      meanEstimatedSlopeSd: sdEst / NSIM,
      extremeSlopes: nExt ? { count: nExt, biasOls: biasOls / nExt, biasCm: biasCm / nExt } : null,
    };
    writeFileSync(join(__dirname, '../results/shrinkage.json'), JSON.stringify(out, null, 1));
  });
}
