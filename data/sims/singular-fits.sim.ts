/**
 * How often fits are singular, quoted on "Singular fits" (src/content/topics/estimation/singular-fits.mdx).
 * 1. Random intercepts: K groups × 10 observations, residual SD 100, true between-group SD τ; y ~ 1 + (1 | g).
 * 2. Random intercepts and slopes: K groups × 10 observations (c = ±0.5, 5 each), intercept SD 50, slope SD as set,
 *    correlation 0, true effect of c = 0; y ~ c + (1 + c | g). Records singular fits, |r| > 0.99, and the
 *    false-positive rate of the Satterthwaite t test of c, overall and among singular fits.
 * REML throughout, 2000 datasets per setting. Writes data/results/singular-fits.json.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { buildDesign } from '../../src/lib/lmm/design';
import { LmerModel } from '../../src/lib/lmm/fit';
import { coefTable } from '../../src/lib/lmm/inference';
import { groupLayout, simulateGroups, type GroupSpec } from '../../src/components/demos/estimation/simgroups';

const NSIM = 2000;
const out: Record<string, unknown> = {};
const save = () => writeFileSync(join(__dirname, '../results/singular-fits.json'), JSON.stringify(out, null, 1));

for (const K of [5, 10, 20, 40])
  for (const tau of [0, 10, 25, 50]) {
    const name = `intercept_K${K}_tau${tau}`;
    it(name, () => {
      const spec: GroupSpec = { groups: K, perGroup: 10, tau, sigma: 100 };
      const model = LmerModel.fromDesign(buildDesign('y ~ 1 + (1 | g)', groupLayout(spec)), true);
      let singular = 0;
      for (let r = 0; r < NSIM; r++) {
        const f = model.withResponse(simulateGroups(spec, 1 + r).y).fit('m');
        if (f.singular) singular++;
      }
      out[name] = { spec, nsim: NSIM, singular: singular / NSIM };
      save();
    });
  }

for (const K of [10, 20, 40])
  for (const slopeSD of [0, 10, 25, 50]) {
    const name = `slope_K${K}_slope${slopeSD}`;
    it(name, () => {
      const spec: GroupSpec = { groups: K, perGroup: 10, tau: 50, sigma: 100, effect: 0, slopeSD };
      const model = LmerModel.fromDesign(buildDesign('y ~ c + (1 + c | g)', groupLayout(spec)), true);
      let singular = 0;
      let corr1 = 0;
      let slope0 = 0;
      let rej = 0;
      let rejSing = 0;
      let rejNonSing = 0;
      for (let r = 0; r < NSIM; r++) {
        const f = model.withResponse(simulateGroups(spec, 1 + r).y).fit('m');
        const vc = f.varcorr[0];
        const p = coefTable(f, 'satterthwaite', 2)[1].p;
        if (f.singular) singular++;
        if (Math.abs(vc.corr[1][0]) > 0.99) corr1++;
        if (vc.sd[1] < 1e-3 * f.sigma) slope0++;
        if (p < 0.05) {
          rej++;
          if (f.singular) rejSing++;
          else rejNonSing++;
        }
      }
      out[name] = {
        spec,
        nsim: NSIM,
        singular: singular / NSIM,
        corrAtOne: corr1 / NSIM,
        slopeAtZero: slope0 / NSIM,
        typeI: rej / NSIM,
        typeISingular: singular ? rejSing / singular : null,
        typeINonSingular: NSIM - singular ? rejNonSing / (NSIM - singular) : null,
      };
      save();
    });
  }
