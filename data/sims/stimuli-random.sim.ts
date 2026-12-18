/**
 * Numbers quoted on "Stimuli as a random factor" (src/content/topics/design/stimuli-random.mdx): Clark's design
 * (every participant sees every item once; each item belongs to one condition), analysed with and without items as a
 * random factor, with 24 and 96 participants, under H0 and with a 40 ms effect. 1000 experiments per scenario with
 * 24 participants, 500 with 96 (each fit takes about a second). Scenarios can be run separately in parallel
 * (`-t s96_null`); each run merges its results into data/results/stimuli-random.json.
 */
import { it } from 'vitest';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { MonteCarloRunner, summarize, type Analysis, type SimSpec } from '../../src/lib/lmm/montecarlo';
import { itemsAsFixedFalsePositive } from '../../src/lib/lmm/designmath';

export const analyses: Analysis[] = [
  { id: 'crossed', label: 'Crossed: (1 + c | subj) + (1 | item)', kind: 'lmer', formula: 'y ~ c + (1 + c | subj) + (1 | item)' },
  { id: 'subj', label: 'Participants only: (1 + c | subj)', kind: 'lmer', formula: 'y ~ c + (1 + c | subj)' },
  { id: 'f1', label: 'By-participant t test (F1)', kind: 'aggregate', by: 'subj' },
  { id: 'f2', label: 'By-item t test (F2)', kind: 'aggregate', by: 'item' },
];

const base: SimSpec = {
  nSubj: 24,
  nItem: 16,
  reps: 1,
  layout: 'between-items',
  beta: [500, 0],
  subj: { int: 60, slope: 30, cor: 0 },
  item: { int: 40, slope: 0, cor: 0 },
  sigma: 100,
};

const scenarios: Record<string, SimSpec> = {
  s24_null: base,
  s96_null: { ...base, nSubj: 96 },
  s24_effect: { ...base, beta: [500, 40] },
  s96_effect: { ...base, nSubj: 96, beta: [500, 40] },
  s24_items48_effect: { ...base, nItem: 48, beta: [500, 40] },
};

const RESULTS = join(__dirname, '../results/stimuli-random.json');

for (const [name, spec] of Object.entries(scenarios)) {
  it(name, () => {
    const NSIM = spec.nSubj > 24 ? 500 : 1000;
    const runner = new MonteCarloRunner(spec, analyses);
    const results = Array.from({ length: NSIM }, (_, i) => runner.replicate(1 + i));
    const f1Predicted = itemsAsFixedFalsePositive({
      nSubj: spec.nSubj,
      nItem: spec.nItem,
      itemSD: spec.item.int,
      subjSlopeSD: spec.subj.slope,
      sigma: spec.sigma,
    });
    const out = existsSync(RESULTS) ? JSON.parse(readFileSync(RESULTS, 'utf8')) : {};
    out[name] = { spec, nsim: NSIM, f1PredictedUnderH0: f1Predicted, summaries: summarize(analyses, results, spec.beta[1]) };
    writeFileSync(RESULTS, JSON.stringify(out, null, 1));
  });
}
