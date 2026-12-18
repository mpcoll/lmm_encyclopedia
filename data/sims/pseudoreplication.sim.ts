/**
 * The scenarios quoted on "Pseudoreplication" (src/content/topics/foundations/pseudoreplication.mdx).
 *
 * 1. Between-participant comparison (12 participants, 6 per group, no items), no true effect: false-positive rate of
 *    a t test on trials, a t test on participant means and a random-intercept model, for ICC 0.05, 0.2 and 0.5
 *    (residual SD 100, intercept SD 100 × sqrt(ICC / (1 − ICC))) and 2, 10 or 50 trials per participant.
 * 2. Within-participant comparison (16 participants, 20 trials per condition), no true effect, participant slope SD
 *    0 or 40 ms: the same analyses plus a random-slopes model.
 *
 * 2000 simulated experiments per scenario. Writes data/results/pseudoreplication.json.
 *
 * The mixed models are fitted with lmer()'s default optimizer (Nelder–Mead), not with MonteCarloRunner, whose
 * quasi-Newton refits can stop at θ = 0 for random-intercept models (the profiled deviance has zero slope there),
 * which reports a singular fit and the ordinary-regression SE in some replicates where lme4 finds τ > 0.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { MonteCarloRunner, summarize, type Analysis, type RepResult, type SimSpec } from '../../src/lib/lmm/montecarlo';
import { lmer } from '../../src/lib/lmm/fit';
import { coefTable } from '../../src/lib/lmm/inference';
import { qT2 } from '../../src/lib/lmm/distributions';

/** Fit a formula with lmer's default optimizer and test c with Satterthwaite's df. */
function lmerTest(formula: string, data: Record<string, ArrayLike<number | string>>): RepResult {
  const fit = lmer(formula, data);
  const row = coefTable(fit).find((r) => r.name === 'c')!;
  const q = qT2(0.05, row.df);
  return {
    estimate: row.estimate,
    se: row.se,
    df: row.df,
    p: row.p,
    lo: row.estimate - q * row.se,
    hi: row.estimate + q * row.se,
    singular: fit.singular,
    failed: !fit.converged || !Number.isFinite(row.se),
  };
}

const simple: Analysis[] = [
  { id: 'lm', label: 't test on trials', kind: 'lm' },
  { id: 'agg', label: 't test on participant means', kind: 'aggregate', by: 'subj' },
];
const mixed = [
  { id: 'lmer', label: 'Mixed model (1 | subj)', formula: 'y ~ c + (1 | subj)' },
  { id: 'slopes', label: 'Mixed model (1 + c | subj)', formula: 'y ~ c + (1 + c | subj)' },
];
/** Same summaries as the arena: the simple analyses by MonteCarloRunner, the mixed models by lmer(). */
function run(spec: SimSpec, models: typeof mixed) {
  const runner = new MonteCarloRunner(spec, simple);
  const all: Analysis[] = [...simple, ...models.map((m) => ({ ...m, kind: 'lmer' as const }))];
  const results = Array.from({ length: NSIM }, (_, i) => {
    const seed = 1 + i;
    const data = runner.data(seed);
    return [...runner.replicate(seed), ...models.map((m) => lmerTest(m.formula, data as Record<string, ArrayLike<number | string>>))];
  });
  return summarize(all, results, 0);
}

const NSIM = 2000;
const out: Record<string, unknown> = {};
const save = () => writeFileSync(join(__dirname, '../results/pseudoreplication.json'), JSON.stringify(out, null, 1));

for (const icc of [0.05, 0.2, 0.5]) {
  for (const reps of [1, 5, 25]) {
    const spec: SimSpec = {
      nSubj: 12,
      nItem: 0,
      reps, // between-subjects without items: 2 × reps trials per participant
      layout: 'between-subjects',
      beta: [500, 0],
      subj: { int: 100 * Math.sqrt(icc / (1 - icc)), slope: 0, cor: 0 },
      item: { int: 0, slope: 0, cor: 0 },
      sigma: 100,
    };
    const name = `between_icc${icc}_trials${2 * reps}`;
    it(name, () => {
      out[name] = { icc, trialsPerParticipant: 2 * reps, spec, nsim: NSIM, summaries: run(spec, mixed.slice(0, 1)) };
      save();
    });
  }
}

for (const slope of [0, 40]) {
  const spec: SimSpec = {
    nSubj: 16,
    nItem: 0,
    reps: 20,
    layout: 'within',
    beta: [500, 0],
    subj: { int: 60, slope, cor: 0 },
    item: { int: 0, slope: 0, cor: 0 },
    sigma: 100,
  };
  const name = `within_slope${slope}`;
  it(name, () => {
    out[name] = { spec, nsim: NSIM, summaries: run(spec, mixed) };
    save();
  });
}
