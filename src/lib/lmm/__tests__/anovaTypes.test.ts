/** Type II and Type III F tests against lmerTest 3.1-3 anova(type = 2 / 3) on an unbalanced 2 × 3 between-participant
 * design with a within-participant factor (fixture written by an R script). */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { lmer } from '../fit';
import { anovaTerms } from '../inference';
import { type2Tests } from '../anovaTypes';

const fx = JSON.parse(readFileSync(join(__dirname, 'fixtures', 'estimates', 'anova_types.json'), 'utf8'));
const rel = (a: number, b: number) => Math.abs(a - b) / Math.abs(b);

describe('Type II and III tests, y ~ A * B + W + (1 | subj)', () => {
  const trt = lmer(fx.formula, fx.data);
  const sum = lmer(fx.formula, fx.data, { contrasts: { A: 'sum', B: 'sum', W: 'sum' } });
  it('Type II (any coding) matches lmerTest', () => {
    for (const fit of [trt, sum]) {
      const t2 = type2Tests(fit);
      t2.forEach((r, i) => {
        expect(r.term).toBe(fx.type2.term[i]);
        expect(r.numDF).toBe(fx.type2.numDF[i]);
        expect(rel(r.F, fx.type2.F[i])).toBeLessThan(1e-4);
        expect(rel(r.denDF, fx.type2.denDF[i])).toBeLessThan(1e-3);
      });
    }
  });
  it('Type III = joint tests of the coefficients under sum coding, as lmerTest', () => {
    anovaTerms(sum).forEach((r, i) => {
      expect(r.term).toBe(fx.type3.term[i]);
      expect(rel(r.F, fx.type3.F[i])).toBeLessThan(1e-4);
    });
  });
  it('with treatment coding, joint tests of the coefficients differ from Type III for terms inside interactions', () => {
    const a = anovaTerms(trt);
    expect(rel(a[0].F, fx.type3.F[0])).toBeGreaterThan(0.1); // A: a simple effect at the reference level of B
    expect(rel(a[3].F, fx.type3.F[3])).toBeLessThan(1e-4); // the interaction itself is unaffected
  });
});
