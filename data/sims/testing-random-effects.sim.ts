/**
 * Likelihood-ratio tests of variance components, quoted on "Testing random effects"
 * (src/content/topics/inference/testing-random-effects.mdx). Writes data/results/testing-random-effects.json.
 *
 * 1. One variance: y ~ 1 + (1 | g) against the linear model y ~ 1 (K groups × n observations, σ = 100, between-group
 *    SD τ), by REML and by ML. The LRT statistic is the criterion at θ = 0 minus the criterion at the estimate.
 *    Rejection at α = .05 with the naive χ²₁ reference (critical value 3.841) and with the 50:50 χ²₀:χ²₁ mixture
 *    (2.706).
 * 2. A random slope and its covariance: y ~ c + (1 + c | g) against y ~ c + (1 | g), c = ±0.5 alternating within
 *    groups, intercept SD 40, σ = 100, slope SD τ₁, REML. Naive χ²₂ (5.991) and the 50:50 χ²₁:χ²₂ mixture (5.138).
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { buildDesign } from '../../src/lib/lmm/design';
import { LmerModel } from '../../src/lib/lmm/fit';
import { groupLayout, simulateGroups, type GroupSpec } from '../../src/components/demos/estimation/simgroups';
import { chibarCritical, MIX_ONE_VARIANCE, MIX_SLOPE_AND_COVARIANCE } from '../../src/lib/lmm/boundary';

const out: Record<string, unknown> = {};
const save = () => writeFileSync(join(__dirname, '../results/testing-random-effects.json'), JSON.stringify(out, null, 1));
const crit1 = 3.841458820694124;
const critMix01 = chibarCritical(0.05, MIX_ONE_VARIANCE);
const crit2 = 5.991464547107979;
const critMix12 = chibarCritical(0.05, MIX_SLOPE_AND_COVARIANCE);
const mcse = (p: number, n: number) => Math.sqrt((p * (1 - p)) / n);

// 1. One variance
const oneVar: [number, number, number][] = [
  // [groups, per group, tau]
  [5, 6, 0],
  [10, 6, 0],
  [30, 6, 0],
  [10, 20, 0],
  [10, 6, 20],
  [10, 6, 40],
  [30, 6, 20],
];
for (const REML of [true, false])
  for (const [K, n, tau] of oneVar) {
    const name = `intercept_${REML ? 'REML' : 'ML'}_K${K}_n${n}_tau${tau}`;
    it(name, () => {
      const nsim = tau === 0 ? 20000 : 5000;
      const spec: GroupSpec = { groups: K, perGroup: n, tau, sigma: 100, beta0: 500 };
      const design = buildDesign('y ~ 1 + (1 | g)', groupLayout(spec));
      const model = LmerModel.fromDesign(design, REML);
      let zero = 0;
      let naive = 0;
      let mix = 0;
      const stats: number[] = [];
      for (let r = 0; r < nsim; r++) {
        const m = model.withResponse(simulateGroups(spec, 100000 * (REML ? 1 : 2) + 1000 * K + r).y);
        const fit = m.fit('y ~ 1 + (1 | g)');
        const stat = Math.max(0, m.evaluate([0])!.objective - fit.objective);
        stats.push(stat);
        if (stat < 1e-6) zero++;
        if (stat > crit1) naive++;
        if (stat > critMix01) mix++;
      }
      const s = [...stats].sort((a, b) => a - b);
      out[name] = {
        groups: K,
        perGroup: n,
        tau,
        sigma: 100,
        REML,
        nsim,
        propZero: zero / nsim,
        rejectNaiveChisq1: naive / nsim,
        rejectMixture: mix / nsim,
        mcse: mcse(Math.max(naive, mix) / nsim, nsim),
        quantile95: s[Math.floor(0.95 * nsim)],
      };
      save();
    });
  }

// 2. Slope + covariance
const slopeCases: [number, number, number][] = [
  [10, 10, 0],
  [30, 10, 0],
  [30, 10, 20],
  [30, 10, 40],
];
for (const [K, n, tau1] of slopeCases) {
  const name = `slope_REML_K${K}_n${n}_tau1${tau1}`;
  it(name, () => {
    const nsim = tau1 === 0 ? 5000 : 2000;
    const spec: GroupSpec = { groups: K, perGroup: n, tau: 40, sigma: 100, beta0: 500, effect: 0, slopeSD: tau1 };
    const data = groupLayout(spec);
    const big = LmerModel.fromDesign(buildDesign('y ~ c + (1 + c | g)', data), true);
    const small = LmerModel.fromDesign(buildDesign('y ~ c + (1 | g)', data), true);
    let naive = 0;
    let mix = 0;
    let zero = 0;
    let singular = 0;
    for (let r = 0; r < nsim; r++) {
      const y = simulateGroups(spec, 500000 + 1000 * K + 37 * tau1 + r).y;
      const fb = big.withResponse(y).fit('big');
      const fs = small.withResponse(y).fit('small');
      const stat = Math.max(0, fs.objective - fb.objective);
      if (stat < 1e-6) zero++;
      if (fb.singular) singular++;
      if (stat > crit2) naive++;
      if (stat > critMix12) mix++;
    }
    out[name] = {
      groups: K,
      perGroup: n,
      tauIntercept: 40,
      tauSlope: tau1,
      sigma: 100,
      REML: true,
      nsim,
      propZero: zero / nsim,
      propSingular: singular / nsim,
      rejectNaiveChisq2: naive / nsim,
      rejectMixture: mix / nsim,
      mcse: mcse(Math.max(naive, mix) / nsim, nsim),
    };
    save();
  });
}
