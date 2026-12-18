/**
 * ML vs REML estimates of a between-group variance, quoted on "ML vs REML"
 * (src/content/topics/estimation/ml-reml.mdx). Random-intercept data: K groups × 10 observations, τ = 50, σ = 100,
 * with 0 or 3 group-level noise covariates in the fixed effects (K = 3 is skipped with 3 covariates: unidentifiable). Each dataset is fitted by ML and by REML.
 * Writes data/results/ml-reml.json.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { buildDesign } from '../../src/lib/lmm/design';
import { LmerModel } from '../../src/lib/lmm/fit';
import { groupLayout, simulateGroups, fixedPart, type GroupSpec } from '../../src/components/demos/estimation/simgroups';

const NSIM = 4000;
const TAU = 50;
const out: Record<string, unknown> = {};

function summary(v: number[], truth: number) {
  const s = [...v].sort((a, b) => a - b);
  const mean = v.reduce((a, b) => a + b, 0) / v.length;
  const v2 = v.map((x) => x * x);
  const mean2 = v2.reduce((a, b) => a + b, 0) / v.length;
  const sd2 = Math.sqrt(v2.reduce((a, b) => a + (b - mean2) ** 2, 0) / (v.length - 1));
  return {
    meanSD: mean,
    medianSD: s[Math.floor(s.length / 2)],
    meanVar: mean2,
    relBiasVar: mean2 / (truth * truth) - 1,
    mcseRelBiasVar: sd2 / Math.sqrt(v.length) / (truth * truth),
    propZero: v.filter((x) => x < 1e-3).length / v.length,
  };
}

for (const cov of [0, 3])
  for (const K of [3, 5, 8, 12, 20, 40]) {
    // With 3 groups, an intercept and 3 group-level predictors fit the group means exactly: nothing left to estimate.
    if (K <= cov + 1) continue;
    const name = `K${K}_cov${cov}`;
    it(name, () => {
      const spec: GroupSpec = { groups: K, perGroup: 10, tau: TAU, sigma: 100, covariates: cov };
      const data = groupLayout(spec);
      const design = buildDesign(`y ~ ${fixedPart(spec)} + (1 | g)`, data);
      const reml = LmerModel.fromDesign(design, true);
      const ml = LmerModel.fromDesign(design, false);
      const tauML: number[] = [];
      const tauREML: number[] = [];
      const sigML: number[] = [];
      const sigREML: number[] = [];
      for (let r = 0; r < NSIM; r++) {
        const { y } = simulateGroups(spec, 1 + r);
        const fr = reml.withResponse(y).fit('reml');
        const fm = ml.withResponse(y).fit('ml');
        tauREML.push(fr.varcorr[0].sd[0]);
        tauML.push(fm.varcorr[0].sd[0]);
        sigREML.push(fr.sigma);
        sigML.push(fm.sigma);
      }
      out[name] = {
        spec,
        nsim: NSIM,
        ML: summary(tauML, TAU),
        REML: summary(tauREML, TAU),
        sigmaML: summary(sigML, 100),
        sigmaREML: summary(sigREML, 100),
      };
      writeFileSync(join(__dirname, '../results/ml-reml.json'), JSON.stringify(out, null, 1));
    });
  }
