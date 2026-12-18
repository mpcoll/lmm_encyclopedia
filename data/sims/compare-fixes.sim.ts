/**
 * Fixes for troubled maximal models, quoted on "Compare: fixes for fitting problems"
 * (src/content/topics/estimation/compare-fixes.mdx). Same design as the page's demo: K participants × n trials,
 * c = ±0.5 alternating, participant intercept SD 50, slope SD as set (correlation 0), residual SD 100.
 * Analyses of each dataset:
 *   max:   y ~ c + (1 + c | subj), REML, Nelder–Mead, Satterthwaite t test
 *   bfgs:  the same model with the quasi-Newton optimizer
 *   zcp:   y ~ c + (1 + c || subj)
 *   int:   y ~ c + (1 | subj)
 *   sel:   max; if singular, zcp; if that is singular too, int
 *   prior: max with blme's default Wishart prior (penalized REML); t test with K − 1 df (blme reports no df)
 * Records rejection rates, singular fits, median SE, median estimated slope SD, how often the two optimizers agree
 * and where the simplification stopped. 2000 datasets per setting. Writes data/results/compare-fixes.json.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { buildDesign } from '../../src/lib/lmm/design';
import { LmerModel, type LmerFit } from '../../src/lib/lmm/fit';
import { coefTable } from '../../src/lib/lmm/inference';
import { pT2 } from '../../src/lib/lmm/distributions';
import { blmerFit } from '../../src/lib/lmm/penalized';
import { groupLayout, simulateGroups, type GroupSpec } from '../../src/components/demos/estimation/simgroups';

const NSIM = 2000;
const out: Record<string, unknown> = {};
const save = () => writeFileSync(join(__dirname, '../results/compare-fixes.json'), JSON.stringify(out, null, 1));
const median = (v: number[]) => {
  const s = [...v].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

const settings = [
  { K: 10, n: 10, slopeSD: 0, effect: 0 },
  { K: 10, n: 10, slopeSD: 20, effect: 0 },
  { K: 10, n: 10, slopeSD: 50, effect: 0 },
  { K: 10, n: 10, slopeSD: 20, effect: 50 },
  { K: 30, n: 10, slopeSD: 20, effect: 0 },
  { K: 30, n: 10, slopeSD: 50, effect: 0 },
  { K: 30, n: 10, slopeSD: 50, effect: 30 },
];
const KEYS = ['max', 'bfgs', 'zcp', 'int', 'sel', 'prior'] as const;

for (const { K, n, slopeSD, effect } of settings) {
  const name = `K${K}_n${n}_slope${slopeSD}_effect${effect}`;
  it(name, () => {
    const spec: GroupSpec = { groups: K, perGroup: n, tau: 50, sigma: 100, effect, slopeSD };
    const layout = { ...groupLayout(spec) };
    layout.subj = layout.g;
    const mMax = LmerModel.fromDesign(buildDesign('y ~ c + (1 + c | subj)', layout), true);
    const mZ = LmerModel.fromDesign(buildDesign('y ~ c + (1 + c || subj)', layout), true);
    const mI = LmerModel.fromDesign(buildDesign('y ~ c + (1 | subj)', layout), true);
    const acc = Object.fromEntries(KEYS.map((k) => [k, { rej: 0, sing: 0, se: [] as number[], sd: [] as number[] }]));
    let optSame = 0;
    const steps = [0, 0, 0];
    for (let r = 0; r < NSIM; r++) {
      const y = simulateGroups(spec, 1 + r).y;
      const sat = (f: LmerFit) => coefTable(f, 'satterthwaite', 2)[1];
      const fMax = mMax.withResponse(y).fit('max');
      const fB = mMax.withResponse(y).fit('max', undefined, { method: 'bfgs' });
      const fZ = mZ.withResponse(y).fit('zcp');
      const fI = mI.withResponse(y).fit('int');
      const fP = blmerFit(mMax.withResponse(y), 'prior');
      const res = {
        max: { f: fMax, t: sat(fMax), sd: fMax.varcorr[0].sd[1] },
        bfgs: { f: fB, t: sat(fB), sd: fB.varcorr[0].sd[1] },
        zcp: { f: fZ, t: sat(fZ), sd: fZ.varcorr[1].sd[0] },
        int: { f: fI, t: sat(fI), sd: 0 },
        prior: { f: fP, t: { p: pT2(fP.beta[1] / fP.se[1], K - 1), se: fP.se[1] }, sd: fP.varcorr[0].sd[1] },
      };
      const step = !fMax.singular ? 0 : !fZ.singular ? 1 : 2;
      steps[step]++;
      const all = { ...res, sel: [res.max, res.zcp, res.int][step] };
      for (const k of KEYS) {
        const a = acc[k];
        const v = all[k];
        if (v.t.p < 0.05) a.rej++;
        if (v.f.singular) a.sing++;
        a.se.push(v.t.se);
        a.sd.push(v.sd);
      }
      if (Math.abs(fB.beta[1] - fMax.beta[1]) < 0.01 * fMax.se[1]) optSame++;
    }
    out[name] = {
      spec,
      nsim: NSIM,
      ...Object.fromEntries(
        KEYS.map((k) => [k, { reject: acc[k].rej / NSIM, singular: acc[k].sing / NSIM, medianSE: median(acc[k].se), medianSlopeSD: median(acc[k].sd) }]),
      ),
      optimizersAgree: optSame / NSIM,
      selectionStoppedAt: { maximal: steps[0] / NSIM, zeroCorrelation: steps[1] / NSIM, interceptsOnly: steps[2] / NSIM },
    };
    save();
  });
}
