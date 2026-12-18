/**
 * When residual autocorrelation matters for the fixed-effect tests, quoted on "Residual autocorrelation"
 * (src/content/topics/diagnostics/autocorrelation.mdx).
 *
 * Data from src/components/demos/diagnostics/autocorrsim.ts: 20 participants × 40 trials, y = 500 + u0 + e with
 * SD(u0) = 60 and AR(1) noise within participant (SD 100, lag-1 correlation φ); no true effect of condition c or of
 * time (trial). c is randomized over trials, alternates in blocks of 10 trials, or switches at half time
 * (counterbalanced). Four analyses per dataset, REML and Satterthwaite t tests:
 *   c_int:       y ~ c + trial + (1 | subj),             test of c
 *   c_slope:     y ~ c + trial + (1 + c | subj),         test of c
 *   trial_int:   y ~ c + trial + (1 | subj),             test of trial
 *   trial_slope: y ~ c + trial + (1 + trial | subj),     test of trial
 * Also the mean lag-1 autocorrelation of the conditional residuals of the first model.
 * 1000 datasets per setting (NSIM to override). Writes data/results/autocorrelation.json.
 */
import { it } from 'vitest';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { buildDesign } from '../../src/lib/lmm/design';
import { LmerModel } from '../../src/lib/lmm/fit';
import { coefTable } from '../../src/lib/lmm/inference';
import { lag1 } from '../../src/lib/lmm/autocorr';
import { autocorrLayout, simulateAutocorr, type AutocorrSpec, type Order } from '../../src/components/demos/diagnostics/autocorrsim';

const env = (globalThis as unknown as { process: { env: Record<string, string | undefined> } }).process.env;
const NSIM = Number(env.NSIM ?? 1000);
const file = join(__dirname, `../results/autocorrelation${env.NSIM ? '-test' : ''}.json`);
// RESUME=1 keeps the settings already in the results file and runs only the missing ones.
const out: Record<string, unknown> = env.RESUME && existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : {};
const save = () => writeFileSync(file, JSON.stringify(out, null, 1));

for (const order of ['random', 'blocks', 'halves'] as Order[])
  for (const phi of [0, 0.3, 0.6]) {
    const name = `${order}_phi${phi}`;
    it(name, () => {
      if (out[name]) return;
      const spec: AutocorrSpec = { subjects: 20, trials: 40, phi, order };
      const layout = { ...autocorrLayout(spec), y: new Array(spec.subjects * spec.trials).fill(0) };
      const mInt = LmerModel.fromDesign(buildDesign('y ~ c + trial + (1 | subj)', layout), true);
      const mC = LmerModel.fromDesign(buildDesign('y ~ c + trial + (1 + c | subj)', layout), true);
      const mT = LmerModel.fromDesign(buildDesign('y ~ c + trial + (1 + trial | subj)', layout), true);
      const rej = { c_int: 0, c_slope: 0, trial_int: 0, trial_slope: 0 };
      let acf1 = 0;
      for (let r = 0; r < NSIM; r++) {
        const y = simulateAutocorr(spec, 1 + r);
        const fInt = mInt.withResponse(y).fit('int');
        const tInt = coefTable(fInt, 'satterthwaite', 2);
        if (tInt[1].p < 0.05) rej.c_int++;
        if (tInt[2].p < 0.05) rej.trial_int++;
        acf1 += lag1(fInt.residuals, layout.subj) / NSIM;
        if (coefTable(mC.withResponse(y).fit('c'), 'satterthwaite', 2)[1].p < 0.05) rej.c_slope++;
        if (coefTable(mT.withResponse(y).fit('t'), 'satterthwaite', 2)[2].p < 0.05) rej.trial_slope++;
      }
      out[name] = {
        spec,
        nsim: NSIM,
        typeI: Object.fromEntries(Object.entries(rej).map(([k, v]) => [k, v / NSIM])),
        meanLag1ResidualACF: acf1,
      };
      save();
    });
  }
