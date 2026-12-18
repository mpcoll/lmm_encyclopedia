/**
 * The numbers quoted on "Random-effect correlations" (src/content/topics/specification/random-correlations.mdx):
 * how precisely lme4-style REML estimates the correlation between by-participant intercepts and condition slopes.
 * Two-condition within-participant design, 20 trials per condition, intercept SD 60, slope SD 40, residual SD 100,
 * true correlation 0.3; 12, 24, 48 or 96 participants; 1000 simulated experiments each. Also a scenario with slope
 * SD 20. Writes data/results/random-correlations.json.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { CorrelationRunner, summarizeCorr } from '../../src/lib/lmm/corrsim';
import type { SimSpec } from '../../src/lib/lmm/montecarlo';

const base: SimSpec = {
  nSubj: 24,
  nItem: 0,
  reps: 20,
  layout: 'within',
  beta: [500, 30],
  subj: { int: 60, slope: 40, cor: 0.3 },
  item: { int: 0, slope: 0, cor: 0 },
  sigma: 100,
};

const scenarios: Record<string, SimSpec> = {
  subj12: { ...base, nSubj: 12 },
  subj24: base,
  subj48: { ...base, nSubj: 48 },
  subj96: { ...base, nSubj: 96 },
  subj24_slope20: { ...base, subj: { ...base.subj, slope: 20 } },
};

const NSIM = 1000;
const out: Record<string, unknown> = {};

for (const [name, spec] of Object.entries(scenarios)) {
  it(name, () => {
    const runner = new CorrelationRunner(spec);
    const reps = Array.from({ length: NSIM }, (_, i) => runner.replicate(1 + i));
    out[name] = { spec, nsim: NSIM, summary: summarizeCorr(reps), nonConverged: reps.filter((r) => !r.converged).length };
    writeFileSync(join(__dirname, '../results/random-correlations.json'), JSON.stringify(out, null, 1));
  });
}
