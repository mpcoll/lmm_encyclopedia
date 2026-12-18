/**
 * Which assumptions matter for the fixed-effect tests, quoted on "Assumptions, ranked"
 * (src/content/topics/diagnostics/assumptions.mdx).
 *
 * Data from src/components/demos/diagnostics/assumptionsim.ts: S participants × 40 trials, condition c = ±0.5 within
 * participants (true effect 0), participant covariate w (true effect 0), y = 500 + u0 + u1·c + e with SD(u0) = 60,
 * SD(u1) = 40, SD(e) = 100, and one assumption violated at a time (same SDs). Analysis: y ~ c + w + (1 + c | subj)
 * (y ~ c + w + (1 | subj) for "omitSlope"), REML, Satterthwaite t tests.
 * Records the false-positive rates for c and w, coverage of the 95% CI of the intercept (truth 500), mean estimated
 * SDs relative to the truth, and the share of singular fits. 2000 datasets per setting (NSIM to override).
 * Writes data/results/assumptions.json.
 */
import { it } from 'vitest';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { buildDesign } from '../../src/lib/lmm/design';
import { LmerModel } from '../../src/lib/lmm/fit';
import { coefTable } from '../../src/lib/lmm/inference';
import { qT2 } from '../../src/lib/lmm/distributions';
import { BETA0, SIGMA, TAU0, formulaFor, simulateViolation, type ViolationSpec, type Violation } from '../../src/components/demos/diagnostics/assumptionsim';

const env = (globalThis as unknown as { process: { env: Record<string, string | undefined> } }).process.env;
const NSIM = Number(env.NSIM ?? 2000);
const file = join(__dirname, `../results/assumptions${env.NSIM ? '-test' : ''}.json`);
// RESUME=1 keeps the settings already in the results file and runs only the missing ones.
const out: Record<string, unknown> = env.RESUME && existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : {};
const save = () => writeFileSync(file, JSON.stringify(out, null, 1));

const settings: { name: string; violation: Violation; order?: 'random' | 'blocked'; severity?: number; slopeSD?: number }[] = [
  { name: 'none', violation: 'none' },
  { name: 'skewedRE', violation: 'skewedRE' },
  { name: 'bimodalRE', violation: 'bimodalRE' },
  { name: 'heavyResid', violation: 'heavyResid' },
  { name: 'skewedResid', violation: 'skewedResid' },
  { name: 'heteroCond', violation: 'heteroCond' },
  { name: 'heteroSubj', violation: 'heteroSubj', severity: 0.5 },
  { name: 'ar1_random', violation: 'ar1', severity: 0.5 },
  { name: 'ar1_blocked', violation: 'ar1', severity: 0.5, order: 'blocked' },
  { name: 'none_blocked', violation: 'none', order: 'blocked' },
  { name: 'omitSlope', violation: 'omitSlope' },
  { name: 'omitSlope20', violation: 'omitSlope', slopeSD: 20 },
];

for (const S of [12, 30])
  for (const st of settings) {
    const name = `${st.name}_S${S}`;
    it(name, () => {
      if (out[name]) return;
      const spec: ViolationSpec = { violation: st.violation, subjects: S, trials: 40, effect: 0, slopeSD: st.slopeSD ?? 40, severity: st.severity, order: st.order };
      const first = simulateViolation(spec, 0).data;
      const model = LmerModel.fromDesign(buildDesign(formulaFor(st.violation), first), true);
      let rejC = 0;
      let rejW = 0;
      let cover = 0;
      let singular = 0;
      let tau0 = 0;
      let tau1 = 0;
      let sigma = 0;
      for (let r = 0; r < NSIM; r++) {
        const { data } = simulateViolation(spec, 1 + r);
        const f = model.withResponse(data.y as number[]).fit('m');
        const tab = coefTable(f, 'satterthwaite', 2);
        if (tab[1].p < 0.05) rejC++;
        if (tab[2].p < 0.05) rejW++;
        const half = qT2(0.05, tab[0].df) * tab[0].se;
        if (Math.abs(tab[0].estimate - BETA0) <= half) cover++;
        if (f.singular) singular++;
        tau0 += f.varcorr[0].sd[0];
        if (f.varcorr[0].sd.length > 1) tau1 += f.varcorr[0].sd[1];
        sigma += f.sigma;
      }
      out[name] = {
        spec,
        nsim: NSIM,
        typeI_c: rejC / NSIM,
        typeI_w: rejW / NSIM,
        coverage_intercept: cover / NSIM,
        singular: singular / NSIM,
        tau0_ratio: tau0 / NSIM / TAU0,
        tau1_ratio: st.violation === 'omitSlope' ? null : tau1 / NSIM / (st.slopeSD ?? 40),
        sigma_ratio: sigma / NSIM / SIGMA,
      };
      save();
    });
  }
