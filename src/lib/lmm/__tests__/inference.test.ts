/** p-value functions against R, likelihood-ratio tests against lme4's anova(), and simulate/refit behaviour. */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { pChisqUpper, pFUpper, pNormUpper, pT2, qT2 } from '../distributions';
import { lmer, refit, simulate } from '../fit';
import { lrt } from '../inference';

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b) / Math.max(Math.abs(b), 1e-300)).toBeLessThan(tol);

describe('distribution functions (values from R 4.3)', () => {
  it('t', () => {
    close(pT2(2.1, 7.3), 0.0722467134248534);
    close(pT2(0.4, 23), 0.692847279554324);
    close(pT2(-5, 2.5), 0.0234511899708618);
  });
  it('F', () => {
    close(pFUpper(3.2, 2, 17.4), 0.0655479228187655);
    close(pFUpper(0.5, 3, 40), 0.684413776619142);
  });
  it('chi-square and normal', () => {
    close(pChisqUpper(3.84, 1), 0.0500435212487052);
    close(pChisqUpper(10.2, 3), 0.0169403735225339);
    close(pChisqUpper(0.2, 2), 0.90483741803596);
    close(2 * pNormUpper(1.96), 0.0499957902964409);
  });
  it('t quantile inverts the two-sided p-value', () => {
    close(pT2(qT2(0.05, 12), 12), 0.05, 1e-8);
  });
});

const sleep = JSON.parse(readFileSync(join(__dirname, 'fixtures', 'sleep_slopes.json'), 'utf8')).data;

describe('likelihood-ratio tests (values from lme4 anova())', () => {
  const m1 = lmer('Reaction ~ Days + (Days | Subject)', sleep);
  it('random slope: REML fits refitted with ML', () => {
    const r = lrt(lmer('Reaction ~ Days + (1 | Subject)', sleep), m1);
    expect(r.df).toBe(2);
    expect(Math.abs(r.chisq - 50.4001042452289)).toBeLessThan(1e-3);
    close(r.p, 1.13698940952153e-11, 1e-3);
  });
  it('fixed effect', () => {
    const r = lrt(lmer('Reaction ~ 1 + (Days | Subject)', sleep), m1);
    expect(r.df).toBe(1);
    expect(Math.abs(r.chisq - 23.1098682740001)).toBeLessThan(1e-3);
    close(r.p, 1.53003424148596e-6, 1e-3);
  });
});

describe('simulate and refit', () => {
  const fit = lmer('Reaction ~ Days + (Days | Subject)', sleep);
  it('is reproducible for a given seed and differs between seeds', () => {
    const a = simulate(fit, 3);
    expect(Array.from(simulate(fit, 3))).toEqual(Array.from(a));
    expect(simulate(fit, 4)[0]).not.toBe(a[0]);
    expect(a.length).toBe(fit.nobs);
  });
  it('refitting the observed response reproduces the fit', () => {
    const again = refit(fit, fit.model.response.y);
    expect(Math.abs(again.objective - fit.objective)).toBeLessThan(1e-6);
  });
  it('recovers the parameters on average over simulated datasets', () => {
    const n = 60;
    let slope = 0;
    let sdInt = 0;
    for (let s = 1; s <= n; s++) {
      const f = refit(fit, simulate(fit, s));
      slope += f.beta[1] / n;
      sdInt += f.varcorr[0].sd[0] / n;
    }
    expect(Math.abs(slope - fit.beta[1]) / fit.se[1]).toBeLessThan(0.5);
    expect(Math.abs(sdInt - fit.varcorr[0].sd[0]) / fit.varcorr[0].sd[0]).toBeLessThan(0.15);
  });
});

describe('formula handling', () => {
  const d = {
    y: [1, 2, 3, 4, 5, 6, 7, 8.5, 9, 10.2, 11, 12.4],
    a: ['p', 'q', 'r', 'p', 'q', 'r', 'p', 'q', 'r', 'p', 'q', 'r'],
    g: ['g1', 'g1', 'g1', 'g2', 'g2', 'g2', 'g3', 'g3', 'g3', 'g4', 'g4', 'g4'],
    x: [0.1, 0.5, 0.2, 0.9, 0.3, 0.7, 0.4, 0.8, 0.6, 0.15, 0.55, 0.95],
  };
  it('names columns as R does', () => {
    expect(lmer('y ~ a * x + (1 | g)', d).coefNames).toEqual(['(Intercept)', 'aq', 'ar', 'x', 'aq:x', 'ar:x']);
    expect(lmer('y ~ 0 + a + x + (1 | g)', d).coefNames).toEqual(['ap', 'aq', 'ar', 'x']);
    expect(lmer('y ~ a + (1 | g)', d, { contrasts: { a: 'sum' } }).coefNames).toEqual(['(Intercept)', 'a1', 'a2']);
    expect(lmer('y ~ x - 1 + (1 | g)', d).coefNames).toEqual(['x']);
  });
  it('drops rows with missing values', () => {
    const dm = { ...d, y: d.y.map((v, i) => (i === 2 ? null : v)) };
    expect(lmer('y ~ x + (1 | g)', dm).nobs).toBe(11);
  });
  it('rejects unsupported syntax with a clear message', () => {
    expect(() => lmer('y ~ log(x) + (1 | g)', d)).toThrow(/not supported|unexpected/);
    expect(() => lmer('y ~ x', d)).toThrow(/no random-effects/);
    expect(() => lmer('y ~ z + (1 | g)', d)).toThrow(/not found/);
  });
});
