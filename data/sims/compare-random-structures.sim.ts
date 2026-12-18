/**
 * The four scenarios quoted on "Compare: random-effects structures"
 * (src/content/topics/specification/compare-random-structures.mdx): slopes present or absent, true effect 0 or
 * 25 ms, 1000 simulated experiments each, analysed by every model of the page's arena. Writes
 * data/results/compare-random-structures.json. About 5 minutes per scenario on one core.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { MonteCarloRunner, summarize, type Analysis, type SimSpec } from '../../src/lib/lmm/montecarlo';

const F = {
  maximal: 'y ~ c + (1 + c | subj) + (1 + c | item)',
  zcp: 'y ~ c + (1 + c || subj) + (1 + c || item)',
  zcpSubj: 'y ~ c + (1 + c || subj) + (1 | item)',
  subjSlopes: 'y ~ c + (1 + c | subj) + (1 | item)',
  intercepts: 'y ~ c + (1 | subj) + (1 | item)',
};

export const analyses: Analysis[] = [
  { id: 'max', label: 'Maximal', kind: 'lmer', formula: F.maximal },
  { id: 'zcp', label: 'Zero-correlation', kind: 'lmer', formula: F.zcp },
  { id: 'subj', label: 'Participant slopes only', kind: 'lmer', formula: F.subjSlopes },
  { id: 'int', label: 'Intercepts only', kind: 'lmer', formula: F.intercepts },
  {
    id: 'sel',
    label: 'Selected by LRT (α = .2)',
    kind: 'select',
    formulas: [F.maximal, F.zcp, F.zcpSubj, F.intercepts],
    names: ['maximal', 'zero-correlation', 'participant slopes', 'intercepts only'],
    alpha: 0.2,
  },
  { id: 'f1', label: 'By-participant t test (F1)', kind: 'aggregate', by: 'subj' },
  { id: 'f2', label: 'By-item t test (F2)', kind: 'aggregate', by: 'item' },
];

const base: SimSpec = {
  nSubj: 24,
  nItem: 16,
  reps: 1,
  layout: 'within',
  beta: [500, 0],
  subj: { int: 60, slope: 50, cor: 0 },
  item: { int: 40, slope: 40, cor: 0 },
  sigma: 100,
};

const scenarios: Record<string, SimSpec> = {
  slopes_null: base,
  noslopes_null: { ...base, subj: { ...base.subj, slope: 0 }, item: { ...base.item, slope: 0 } },
  noslopes_effect: { ...base, beta: [500, 25], subj: { ...base.subj, slope: 0 }, item: { ...base.item, slope: 0 } },
  slopes_effect: { ...base, beta: [500, 25] },
};

const NSIM = 1000;
const out: Record<string, unknown> = {};

for (const [name, spec] of Object.entries(scenarios)) {
  it(name, () => {
    const runner = new MonteCarloRunner(spec, analyses);
    const results = Array.from({ length: NSIM }, (_, i) => runner.replicate(1 + i));
    out[name] = { spec, nsim: NSIM, summaries: summarize(analyses, results, spec.beta[1]) };
    writeFileSync(join(__dirname, '../results/compare-random-structures.json'), JSON.stringify(out, null, 1));
  });
}
