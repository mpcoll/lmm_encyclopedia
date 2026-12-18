/**
 * The numbers quoted on "Nested random effects" (src/content/topics/specification/nested-random-effects.mdx): a
 * teaching method randomized to half the classes of each school, no true effect; class IDs reused in every school.
 * False-positive rates of (1 | school/class), (1 | school) + (1 | class) and (1 | school), 1000 simulated studies
 * per scenario. Writes data/results/nested-random-effects.json.
 */
import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { NestedRunner, type NestedSpec } from '../../src/lib/lmm/nested';
import { wilson } from '../../src/lib/lmm/montecarlo';

const FORMULAS = ['y ~ treat + (1 | school/class)', 'y ~ treat + (1 | school) + (1 | class)', 'y ~ treat + (1 | school)'];
const base: NestedSpec = { nSchool: 8, nClass: 4, nPupil: 10, beta: [500, 0], sdSchool: 30, sdClass: 20, sigma: 50 };
const scenarios: Record<string, NestedSpec> = {
  default: base,
  pupils25: { ...base, nPupil: 25 },
  noClassVariance: { ...base, sdClass: 0 },
};

const NSIM = 1000;
const out: Record<string, unknown> = {};

for (const [name, spec] of Object.entries(scenarios)) {
  it(name, () => {
    const runner = new NestedRunner(spec, FORMULAS, 'reused', 1);
    const reps = Array.from({ length: NSIM }, (_, i) => runner.replicate(1000 + i));
    out[name] = {
      spec,
      nsim: NSIM,
      results: FORMULAS.map((f, k) => {
        const rate = reps.filter((r) => r[k].p < 0.05).length / NSIM;
        const est = reps.map((r) => r[k].estimate);
        const m = est.reduce((a, b) => a + b, 0) / NSIM;
        return {
          formula: f,
          falsePositiveRate: rate,
          wilson95: wilson(rate, NSIM),
          sdEstimate: Math.sqrt(est.reduce((a, b) => a + (b - m) ** 2, 0) / (NSIM - 1)),
          meanSE: reps.reduce((a, r) => a + r[k].se, 0) / NSIM,
          singularRate: reps.filter((r) => r[k].singular).length / NSIM,
        };
      }),
    };
    writeFileSync(join(__dirname, '../results/nested-random-effects.json'), JSON.stringify(out, null, 1));
  });
}
