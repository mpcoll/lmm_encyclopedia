/**
 * Coverage of 95% confidence intervals for a between-group SD and for the intercept, quoted on "Confidence intervals"
 * (src/content/topics/inference/confidence-intervals.mdx). Writes data/results/confidence-intervals.json.
 *
 * Data: y ~ 1 + (1 | g), K groups × 8 observations, between-group SD τ = 40, residual SD σ = 100, intercept 500.
 * For the SD τ (ML fits, as lme4's profile): Wald (estimate ± 1.96 SE from the observed information in the
 * (SD, σ) parametrization), profile likelihood, and the parametric-bootstrap percentile interval (199 refits).
 * For the intercept (REML fit): Wald z (estimate ± 1.96 SE) and t with Satterthwaite's df.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { buildDesign } from '../../src/lib/lmm/design';
import { LmerModel, refit, simulate } from '../../src/lib/lmm/fit';
import { contest1D } from '../../src/lib/lmm/inference';
import { qT2 } from '../../src/lib/lmm/distributions';
import { percentileCI, profileCI, waldCI, waldSD } from '../../src/lib/lmm/profile';
import { groupLayout, simulateGroups, type GroupSpec } from '../../src/components/demos/estimation/simgroups';

const NSIM = 1000;
const NBOOT = 199;
const TAU = 40;
const out: Record<string, unknown> = {};

for (const K of [6, 12, 30]) {
  it(`K${K}`, () => {
    const spec: GroupSpec = { groups: K, perGroup: 8, tau: TAU, sigma: 100, beta0: 500 };
    const design = buildDesign('y ~ 1 + (1 | g)', groupLayout(spec));
    const ml = LmerModel.fromDesign(design, false);
    const reml = LmerModel.fromDesign(design, true);
    const hit = { wald: 0, profile: 0, boot: 0, waldNegLower: 0, waldUndefined: 0, interceptZ: 0, interceptT: 0 };
    const width = { wald: [] as number[], profile: [] as number[], boot: [] as number[] };
    let zeroEst = 0;
    for (let r = 0; r < NSIM; r++) {
      const y = simulateGroups(spec, 7000 * K + r).y;
      const fm = ml.withResponse(y).fit('ml');
      const sd = fm.varcorr[0].sd[0];
      if (sd < 1e-6) zeroEst++;
      // Wald
      const w = waldSD(fm);
      if (Number.isFinite(w.se[0])) {
        const ci = waldCI(sd, w.se[0]);
        if (ci.lower < 0) hit.waldNegLower++;
        if (ci.lower <= TAU && TAU <= ci.upper) hit.wald++;
        width.wald.push(ci.upper - Math.max(0, ci.lower));
      } else hit.waldUndefined++;
      // Profile
      const pr = profileCI(fm, 0);
      if (pr.lower <= TAU && TAU <= pr.upper) hit.profile++;
      width.profile.push(pr.upper - pr.lower);
      // Parametric bootstrap (percentile)
      const boots: number[] = [];
      for (let b = 0; b < NBOOT; b++) boots.push(refit(fm, simulate(fm, 1e6 * K + 1000 * r + b)).varcorr[0].sd[0]);
      const bc = percentileCI(boots);
      if (bc.lower <= TAU && TAU <= bc.upper) hit.boot++;
      width.boot.push(bc.upper - bc.lower);
      // Intercept, REML fit
      const fr = reml.withResponse(y).fit('reml');
      const c = contest1D(fr, [1]);
      if (Math.abs(c.estimate - 500) <= 1.959963984540054 * c.se) hit.interceptZ++;
      if (Math.abs(c.estimate - 500) <= qT2(0.05, c.df) * c.se) hit.interceptT++;
    }
    const med = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];
    const nW = NSIM - hit.waldUndefined;
    out[`K${K}`] = {
      groups: K,
      perGroup: 8,
      tau: TAU,
      sigma: 100,
      nsim: NSIM,
      nboot: NBOOT,
      propZeroML: zeroEst / NSIM,
      coverage: {
        waldSD: hit.wald / nW,
        waldSDUndefined: hit.waldUndefined / NSIM,
        waldSDNegativeLower: hit.waldNegLower / nW,
        profileSD: hit.profile / NSIM,
        bootSD: hit.boot / NSIM,
        interceptWaldZ: hit.interceptZ / NSIM,
        interceptSatterthwaiteT: hit.interceptT / NSIM,
      },
      medianWidth: { wald: med(width.wald), profile: med(width.profile), boot: med(width.boot) },
      mcse95: Math.sqrt((0.95 * 0.05) / NSIM),
    };
    writeFileSync(join(__dirname, '../results/confidence-intervals.json'), JSON.stringify(out, null, 1));
  });
}
