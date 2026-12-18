import { describe, expect, it } from 'vitest';
import { rmAnova } from '../rmanova';
import { lmer } from '../fit';
import { anovaTerms } from '../inference';

// Reference values from R 4.3: summary(aov(y ~ cond + Error(subj / cond))) and
// anova(lm(Y ~ 1), X = ~1, test = "Spherical").
const Y = [
  [512, 530, 561],
  [455, 470, 470],
  [601, 590, 640],
  [498, 520, 509],
  [530, 548, 600],
  [470, 500, 455],
  [555, 570, 610],
  [490, 485, 530],
];

describe('rmAnova', () => {
  it('matches aov() and the Greenhouse–Geisser correction of anova.mlm()', () => {
    const r = rmAnova(Y);
    expect(r.nUsed).toBe(8);
    expect(r.df1).toBe(2);
    expect(r.df2).toBe(14);
    expect(r.F).toBeCloseTo(6.0861, 3);
    expect(r.p).toBeCloseTo(0.012532, 5);
    expect(r.eps).toBeCloseTo(0.5914, 4);
    expect(r.pGG).toBeCloseTo(0.034223, 5);
  });

  it('drops participants with a missing cell', () => {
    const r = rmAnova([...Y, [500, NaN, 520]]);
    expect(r.nUsed).toBe(8);
    expect(r.F).toBeCloseTo(6.0861, 3);
  });

  it('equals the F test of a random-intercept mixed model when the participant variance is positive', () => {
    const data = { y: [] as number[], cond: [] as string[], subj: [] as string[] };
    Y.forEach((row, s) => row.forEach((v, k) => (data.y.push(v), data.cond.push('ABC'[k]), data.subj.push(`s${s}`))));
    const fit = lmer('y ~ cond + (1 | subj)', data, { contrasts: { cond: 'sum' } });
    const a = anovaTerms(fit)[0];
    expect(fit.singular).toBe(false);
    expect(a.F).toBeCloseTo(rmAnova(Y).F, 4);
    expect(a.denDF).toBeCloseTo(14, 3);
  });
});
