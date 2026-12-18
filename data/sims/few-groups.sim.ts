/**
 * Few groups, quoted on "Few groups" (src/content/topics/estimation/few-groups.mdx).
 * K sites × 20 observations (c = ±0.5, 10 each), site intercept SD 50, site SD of the effect of c as set (0, 25, 50),
 * correlation 0, residual SD 100, average effect 0 (false-positive rates) or 40 (power). The same datasets are
 * analysed five ways:
 *   maxSat:  y ~ c + (1 + c | g), REML, Satterthwaite t test (lmerTest)
 *   maxWald: the same fit, Wald z test (normal reference)
 *   intSat:  y ~ c + (1 | g), REML, Satterthwaite
 *   fixed:   lm(y ~ g + c), site intercepts as fixed effects
 *   paired:  one-sample t test on the K per-site differences (K − 1 df)
 * Also records the REML estimates of the site intercept SD and the slope SD of the maximal model (median, share at 0),
 * the share of singular maximal fits (and the Satterthwaite rejection rate among singular and non-singular fits) and
 * the median Satterthwaite df. 2000 datasets per setting.
 * Writes data/results/few-groups.json.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { buildDesign } from '../../src/lib/lmm/design';
import { LmerModel } from '../../src/lib/lmm/fit';
import { coefTable } from '../../src/lib/lmm/inference';
import { fixedGroupsTest, pairedGroupTest } from '../../src/lib/lmm/sitetests';
import { groupLayout, simulateGroups, type GroupSpec } from '../../src/components/demos/estimation/simgroups';

const NSIM = 2000;
const out: Record<string, unknown> = {};
const save = () => writeFileSync(join(__dirname, '../results/few-groups.json'), JSON.stringify(out, null, 1));
const median = (v: number[]) => {
  const s = [...v].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

const settings: { K: number; slopeSD: number; effect: number }[] = [];
for (const K of [3, 4, 5, 6, 8, 12, 20]) {
  for (const slopeSD of [0, 25, 50]) settings.push({ K, slopeSD, effect: 0 });
  settings.push({ K, slopeSD: 25, effect: 40 });
}

for (const { K, slopeSD, effect } of settings) {
  const name = `K${K}_slope${slopeSD}_effect${effect}`;
  it(name, () => {
    const spec: GroupSpec = { groups: K, perGroup: 20, tau: 50, sigma: 100, effect, slopeSD };
    const layout = groupLayout(spec);
    const max = LmerModel.fromDesign(buildDesign('y ~ c + (1 + c | g)', layout), true);
    const int = LmerModel.fromDesign(buildDesign('y ~ c + (1 | g)', layout), true);
    const gi = Array.from({ length: K * 20 }, (_, r) => Math.floor(r / 20));
    const c = layout.c as number[];
    const rej = { maxSat: 0, maxWald: 0, intSat: 0, fixed: 0, paired: 0 };
    let singular = 0;
    let rejSing = 0;
    const intSD: number[] = [];
    const slSD: number[] = [];
    const dfs: number[] = [];
    const ses = { maxSat: [] as number[], intSat: [] as number[], fixed: [] as number[], paired: [] as number[] };
    for (let r = 0; r < NSIM; r++) {
      const y = simulateGroups(spec, 1 + r).y;
      const fm = max.withResponse(y).fit('max');
      const fi = int.withResponse(y).fit('int');
      const sat = coefTable(fm, 'satterthwaite', 2)[1];
      const wald = coefTable(fm, 'wald')[1];
      const si = coefTable(fi, 'satterthwaite', 2)[1];
      const fx = fixedGroupsTest(y, gi, c);
      const pr = pairedGroupTest(y, gi, c);
      if (sat.p < 0.05) rej.maxSat++;
      if (wald.p < 0.05) rej.maxWald++;
      if (si.p < 0.05) rej.intSat++;
      if (fx.p < 0.05) rej.fixed++;
      if (pr.p < 0.05) rej.paired++;
      if (fm.singular) {
        singular++;
        if (sat.p < 0.05) rejSing++;
      }
      intSD.push(fm.varcorr[0].sd[0]);
      slSD.push(fm.varcorr[0].sd[1]);
      dfs.push(sat.df);
      ses.maxSat.push(sat.se);
      ses.intSat.push(si.se);
      ses.fixed.push(fx.se);
      ses.paired.push(pr.se);
    }
    out[name] = {
      spec,
      nsim: NSIM,
      reject: Object.fromEntries(Object.entries(rej).map(([k, v]) => [k, v / NSIM])),
      singular: singular / NSIM,
      maxSatRejectWhenSingular: singular ? rejSing / singular : null,
      maxSatRejectWhenNotSingular: NSIM - singular ? (rej.maxSat - rejSing) / (NSIM - singular) : null,
      interceptSD: { median: median(intSD), atZero: intSD.filter((v) => v < 1e-3).length / NSIM, q10: [...intSD].sort((a, b) => a - b)[Math.floor(0.1 * NSIM)], q90: [...intSD].sort((a, b) => a - b)[Math.floor(0.9 * NSIM)] },
      slopeSD: { median: median(slSD), atZero: slSD.filter((v) => v < 1e-3).length / NSIM },
      medianDf: median(dfs),
      medianSE: Object.fromEntries(Object.entries(ses).map(([k, v]) => [k, median(v)])),
    };
    save();
  });
}
