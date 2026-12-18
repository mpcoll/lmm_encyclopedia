/**
 * Actual vs nominal Type I error, and power, of five p-value methods for a fixed effect, quoted on
 * "Compare: p-value methods" (src/content/topics/inference/compare-pvalue-methods.mdx). Writes
 * data/results/compare-pvalue-methods.json.
 *
 * Part A (crossed): two-condition experiments with participants and items (every participant sees every item once,
 * condition counterbalanced), analysed with the maximal model y ~ c + (1 + c | subj) + (1 + c | item) and tested by
 * Wald z, LRT (ML), Satterthwaite t and Kenward–Roger t. 1000 experiments per cell.
 * Part B (participants only): K participants × 2 conditions × 10 trials, model y ~ c + (1 + c | subj); the same four
 * methods on 2000 experiments per cell, and the parametric bootstrap (99 samples per experiment) on the first 500.
 *
 * Replicate r uses seed r. The cells are independent; to use several cores, run shards in parallel:
 *   SIM_SHARD=0/2 npx vitest run --config vitest.sims.config.ts data/sims/compare-pvalue-methods.sim.ts
 *   SIM_SHARD=1/2 npx vitest run --config vitest.sims.config.ts data/sims/compare-pvalue-methods.sim.ts
 * Each finished cell is merged into the results file. About 2 hours of CPU in all.
 */
import { it } from 'vitest';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import type { SimSpec } from '../../src/lib/lmm/montecarlo';
import { PvalueRunner, summarizePvalues, type PvalueRep, type PvalueMethod } from '../../src/lib/lmm/pvalues';

// Environment variables, without depending on Node's type definitions (the site's type check includes this file).
const env = (globalThis as unknown as { process: { env: Record<string, string | undefined> } }).process.env;
/** SIM_QUICK=<path>: a few replicates per cell, written to <path> instead (to check that everything runs). */
const QUICK = env.SIM_QUICK;
const OUT = QUICK ?? join(__dirname, '../results/compare-pvalue-methods.json');
const [shard, nShards] = (env.SIM_SHARD ?? '0/1').split('/').map(Number);
/** SIM_ONLY=<regex>: run only the cells whose key matches (combined with SIM_SHARD). */
const ONLY = env.SIM_ONLY ? new RegExp(env.SIM_ONLY) : null;

const crossed: SimSpec = {
  nSubj: 12,
  nItem: 16,
  reps: 1,
  layout: 'within',
  beta: [500, 0],
  subj: { int: 60, slope: 50, cor: 0 },
  item: { int: 40, slope: 40, cor: 0 },
  sigma: 100,
};
const subjOnly: SimSpec = {
  nSubj: 6,
  nItem: 0,
  reps: 10,
  layout: 'within',
  beta: [500, 0],
  subj: { int: 60, slope: 50, cor: 0 },
  item: { int: 0, slope: 0, cor: 0 },
  sigma: 100,
};
const F = {
  crossed: { full: 'y ~ c + (1 + c | subj) + (1 + c | item)', reduced: 'y ~ 1 + (1 + c | subj) + (1 + c | item)' },
  subj: { full: 'y ~ c + (1 + c | subj)', reduced: 'y ~ 1 + (1 + c | subj)' },
};
const EFFECT_CROSSED = 40;
const EFFECT_SUBJ = 50;

interface Cell {
  key: string;
  part: 'crossed' | 'subj';
  spec: SimSpec;
  nsim: number;
  /** Bootstrap samples per replicate, and on how many replicates (the first ones). */
  pb?: { samples: number; reps: number };
}

const cells: Cell[] = [];
for (const s of [6, 12, 24])
  for (const i of [8, 16, 32]) {
    cells.push({ key: `crossed_null_${s}x${i}`, part: 'crossed', spec: { ...crossed, nSubj: s, nItem: i }, nsim: 1000 });
  }
for (const [s, i] of [[6, 8], [12, 16], [24, 32]])
  cells.push({ key: `crossed_effect_${s}x${i}`, part: 'crossed', spec: { ...crossed, nSubj: s, nItem: i, beta: [500, EFFECT_CROSSED] }, nsim: 1000 });
for (const k of [4, 6, 8, 12]) {
  cells.push({ key: `subj_null_${k}`, part: 'subj', spec: { ...subjOnly, nSubj: k }, nsim: 2000, pb: { samples: 99, reps: 500 } });
  cells.push({ key: `subj_effect_${k}`, part: 'subj', spec: { ...subjOnly, nSubj: k, beta: [500, EFFECT_SUBJ] }, nsim: 2000, pb: { samples: 99, reps: 300 } });
}

const median = (v: number[]) => {
  const s = v.filter(Number.isFinite).sort((a, b) => a - b);
  return s.length ? s[s.length >> 1] : NaN;
};
const meanOf = (v: number[]) => {
  const s = v.filter(Number.isFinite);
  return s.reduce((a, b) => a + b, 0) / s.length;
};

function summary(reps: PvalueRep[], truth: number, methods: readonly PvalueMethod[]) {
  const ok = reps.filter((r) => r.converged);
  const est = ok.map((r) => r.estimate);
  const m = meanOf(est);
  return {
    n: reps.length,
    notConverged: reps.length - ok.length,
    rates: summarizePvalues(reps, 0.05, methods),
    rates01: summarizePvalues(reps, 0.01, methods),
    singularRate: ok.filter((r) => r.singular).length / ok.length,
    medianDfSat: median(ok.map((r) => r.dfSat)),
    medianDfKR: median(ok.map((r) => r.dfKR)),
    meanSE: meanOf(ok.map((r) => r.se)),
    meanSEKR: meanOf(ok.map((r) => r.seKR)),
    sdEstimate: Math.sqrt(est.reduce((s, x) => s + (x - m) ** 2, 0) / (est.length - 1)),
    bias: m - truth,
  };
}

cells.forEach((cell, idx) => {
  it.runIf(idx % nShards === shard && (!ONLY || ONLY.test(cell.key)))(cell.key, () => {
    const t0 = Date.now();
    const formulas = cell.part === 'crossed' ? F.crossed : F.subj;
    const runner = new PvalueRunner(cell.spec, formulas, 0);
    const nsim = QUICK ? 10 : cell.nsim;
    const reps = Array.from({ length: nsim }, (_, r) => runner.replicate(1 + r));
    const res: Record<string, unknown> = {
      spec: cell.spec,
      formulas,
      nsim,
      analytic: summary(reps, cell.spec.beta[1], ['wald', 'lrt', 'satterthwaite', 'kr']),
    };
    if (cell.pb) {
      const pbRunner = new PvalueRunner(cell.spec, formulas, cell.pb.samples);
      const pbReps = Array.from({ length: QUICK ? 2 : cell.pb.reps }, (_, r) => pbRunner.replicate(1 + r));
      res.pb = { samples: cell.pb.samples, ...summary(pbReps, cell.spec.beta[1], ['wald', 'lrt', 'satterthwaite', 'kr', 'pb']) };
    }
    res.seconds = (Date.now() - t0) / 1000;
    const all = existsSync(OUT) ? JSON.parse(readFileSync(OUT, 'utf8')) : {};
    all[cell.key] = res;
    const sorted = Object.fromEntries(cells.filter((c) => all[c.key]).map((c) => [c.key, all[c.key]]));
    writeFileSync(OUT, JSON.stringify(sorted, null, 1));
  });
});
