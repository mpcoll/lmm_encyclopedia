/** Profile-likelihood and Wald intervals for random-effect SDs, against lme4 (confint(method = "profile"), and
 * numDeriv::hessian of lme4:::devfun2 for the Wald SEs). Reference values computed in R 4.3 with lme4 1.1-35 on the same fixture data. */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { lmer } from '../fit';
import { mlVersion, percentileCI, profileCI, profileSD, qChisq1, qNormUpper, waldSD } from '../profile';

const fx = (name: string) => JSON.parse(readFileSync(join(__dirname, 'fixtures', name), 'utf8'));
const rel = (a: number, b: number) => Math.abs(a - b) / Math.abs(b);

describe('quantiles', () => {
  it('chi-square(1) and normal', () => {
    expect(Math.abs(qChisq1(0.95) - 3.841458820694124)).toBeLessThan(1e-9);
    expect(Math.abs(qNormUpper(0.025) - 1.959963984540054)).toBeLessThan(1e-9);
    expect(Math.abs(qNormUpper(0.05) - 1.644853626951472)).toBeLessThan(1e-9);
  });
  it('percentile interval (R quantile type 7)', () => {
    const ci = percentileCI([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.9);
    expect(ci.lower).toBeCloseTo(1.45, 10);
    expect(ci.upper).toBeCloseTo(9.55, 10);
  });
});

describe('sleepstudy, Reaction ~ Days + (1 | Subject)', () => {
  const sleep = fx('sleep_slopes.json').data; // the fixture's version of the sleepstudy data
  const reml = lmer('Reaction ~ Days + (1 | Subject)', sleep);
  const ml = mlVersion(reml);
  it('profile interval for the SD, from the ML deviance even for a REML fit (lme4 on the fixture data: 26.730362, 53.917663)', () => {
    const ci = profileCI(ml, 0);
    expect(rel(ci.lower, 26.730362085)).toBeLessThan(2e-5);
    expect(rel(ci.upper, 53.91766312)).toBeLessThan(2e-5);
  });
  it('profile is zero at the estimate and positive away from it', () => {
    const p = profileSD(ml, 0, [ml.varcorr[0].sd[0], 20, 60]);
    expect(p[0].delta).toBeLessThan(1e-6);
    expect(p[1].delta).toBeGreaterThan(3.84);
    expect(p[2].delta).toBeGreaterThan(3.84);
  });
  it('Wald SEs of (SD, sigma) from the ML Hessian (numDeriv on devfun2: 6.505242, 1.588845)', () => {
    const w = waldSD(ml);
    expect(rel(w.se[0], 6.505242367)).toBeLessThan(2e-3);
    expect(rel(w.se[1], 1.588844606)).toBeLessThan(2e-3);
  });
});

describe('crossed random intercepts, rt ~ cond + (1 | subj) + (1 | item)', () => {
  const f = fx('crossed_treatment.json');
  const ml = lmer('rt ~ cond + (1 | subj) + (1 | item)', f.data, { REML: false, levels: f.levels });
  it('profile intervals for both SDs (lme4: subj 54.20277, 91.99509; item 17.23224, 37.08703)', () => {
    const subj = profileCI(ml, 0);
    const item = profileCI(ml, 1);
    expect(rel(subj.lower, 54.20277358)).toBeLessThan(5e-4);
    expect(rel(subj.upper, 91.99508697)).toBeLessThan(5e-4);
    expect(rel(item.lower, 17.23224314)).toBeLessThan(5e-4);
    expect(rel(item.upper, 37.08703441)).toBeLessThan(5e-4);
  });
  it('Wald SEs (numDeriv on devfun2: 9.275723, 4.789662, 1.774789)', () => {
    const w = waldSD(ml);
    expect(rel(w.se[0], 9.275723422)).toBeLessThan(3e-3);
    expect(rel(w.se[1], 4.789661789)).toBeLessThan(3e-3);
    expect(rel(w.se[2], 1.774789088)).toBeLessThan(3e-3);
  });
});
