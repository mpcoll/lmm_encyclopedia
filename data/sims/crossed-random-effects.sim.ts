/**
 * The numbers quoted on "Crossed random effects" (src/content/topics/specification/crossed-random-effects.mdx):
 * a counterbalanced design (every participant sees every item once, each participant and each item in both
 * conditions), no true effect, analysed with participants and items, participants only, items only, F1 and F2.
 * Scenarios: both slope SDs present, item slopes absent, participant slopes absent; 1000 experiments each.
 * Writes data/results/crossed-random-effects.json.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { MonteCarloRunner, summarize, type Analysis, type SimSpec } from '../../src/lib/lmm/montecarlo';

export const analyses: Analysis[] = [
  { id: 'both', label: 'Participants and items', kind: 'lmer', formula: 'y ~ c + (1 + c | subj) + (1 + c | item)' },
  { id: 'subj', label: 'Participants only', kind: 'lmer', formula: 'y ~ c + (1 + c | subj)' },
  { id: 'item', label: 'Items only', kind: 'lmer', formula: 'y ~ c + (1 + c | item)' },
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
  bothSlopes: base,
  noItemSlopes: { ...base, item: { ...base.item, slope: 0 } },
  noSubjSlopes: { ...base, subj: { ...base.subj, slope: 0 } },
};

const NSIM = 1000;
const out: Record<string, unknown> = {};

for (const [name, spec] of Object.entries(scenarios)) {
  it(name, () => {
    const runner = new MonteCarloRunner(spec, analyses);
    const results = Array.from({ length: NSIM }, (_, i) => runner.replicate(1 + i));
    out[name] = { spec, nsim: NSIM, summaries: summarize(analyses, results, spec.beta[1]) };
    writeFileSync(join(__dirname, '../results/crossed-random-effects.json'), JSON.stringify(out, null, 1));
  });
}
