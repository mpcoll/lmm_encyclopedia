/**
 * Numbers quoted on "Nested vs crossed factors" (src/content/topics/design/nested-crossed.mdx): pupils in classes in
 * schools, with a class-level teaching method and no true method effect. Class labels reused across schools
 * (1, 2, 3, 4 in every school) and fitted as (1 | school) + (1 | class) vs the correct nesting. 1000 datasets.
 * Writes data/results/nested-crossed.json.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { lmer } from '../../src/lib/lmm/fit';
import { coefTable } from '../../src/lib/lmm/inference';
import { simulateSchools, type SchoolsSpec } from '../../src/lib/lmm/designsim';

export const spec: SchoolsSpec = { nSchool: 8, classesPerSchool: 4, pupilsPerClass: 12, mean: 50, schoolSD: 4, classSD: 6, sigma: 10, methodEffect: 0 };
const formulas = {
  nested: 'score ~ method + (1 | school/class)',
  unique: 'score ~ method + (1 | school) + (1 | classid)',
  reused: 'score ~ method + (1 | school) + (1 | class)',
};
const NSIM = 1000;

it('reused class labels', () => {
  const acc: Record<string, { p: number[]; est: number[]; se: number[]; df: number[]; classSD: number[]; singular: number }> = {};
  for (const k of Object.keys(formulas)) acc[k] = { p: [], est: [], se: [], df: [], classSD: [], singular: 0 };
  for (let r = 1; r <= NSIM; r++) {
    const data = simulateSchools(spec, r);
    for (const [k, f] of Object.entries(formulas)) {
      const fit = lmer(f, data);
      const row = coefTable(fit)[1];
      acc[k].p.push(row.p);
      acc[k].est.push(row.estimate);
      acc[k].se.push(row.se);
      acc[k].df.push(row.df);
      acc[k].classSD.push(fit.varcorr.find((v) => v.group.startsWith('class'))!.sd[0]);
      if (fit.singular) acc[k].singular++;
    }
  }
  const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
  const sd = (v: number[]) => Math.sqrt(v.reduce((a, b) => a + (b - mean(v)) ** 2, 0) / (v.length - 1));
  const median = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];
  const out: Record<string, unknown> = { spec, nsim: NSIM, formulas };
  for (const [k, a] of Object.entries(acc))
    out[k] = {
      falsePositive: mean(a.p.map((p) => (p < 0.05 ? 1 : 0))),
      sdEstimate: sd(a.est),
      meanSE: mean(a.se),
      medianDf: median(a.df),
      meanClassSD: mean(a.classSD),
      singular: a.singular / NSIM,
    };
  writeFileSync(join(__dirname, '../results/nested-crossed.json'), JSON.stringify(out, null, 1));
});
