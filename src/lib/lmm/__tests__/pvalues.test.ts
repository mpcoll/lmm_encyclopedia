/** The p-value helpers of pvalues.ts: LRT statistic, parametric bootstrap, and the five-method replicate runner. */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { lmer } from '../fit';
import { coefTable, lrt } from '../inference';
import { krContrast } from '../kenwardroger';
import { ParametricBootstrap, PvalueRunner, lrtStat, summarizePvalues } from '../pvalues';
import { layoutData, simulateY, type SimSpec } from '../montecarlo';

const sleep = JSON.parse(readFileSync(join(__dirname, 'fixtures', 'sleep_slopes.json'), 'utf8')).data;

describe('likelihood-ratio statistic', () => {
  it('matches lrt() (lme4 anova)', () => {
    const m0 = lmer('Reaction ~ 1 + (Days | Subject)', sleep);
    const m1 = lmer('Reaction ~ Days + (Days | Subject)', sleep);
    const a = lrtStat(m0, m1);
    expect(a.df).toBe(1);
    expect(Math.abs(a.stat - lrt(m0, m1).chisq)).toBeLessThan(1e-8);
    expect(Math.abs(a.stat - 23.1098682740001)).toBeLessThan(1e-3);
  });
});

const spec: SimSpec = {
  nSubj: 5,
  nItem: 0,
  reps: 8,
  layout: 'within',
  beta: [500, 0],
  subj: { int: 60, slope: 40, cor: 0 },
  item: { int: 0, slope: 0, cor: 0 },
  sigma: 100,
};
const F = { full: 'y ~ c + (1 + c | subj)', reduced: 'y ~ 1 + (1 + c | subj)' };

describe('parametric bootstrap', () => {
  const runner = new PvalueRunner(spec, F);
  const data = layoutData(spec, runner.layout, simulateY(spec, runner.layout, 3));
  const large = lmer(F.full, data);
  const small = lmer(F.reduced, data);

  it('is reproducible for a seed and gives pbkrtest-style p-values', () => {
    const a = new ParametricBootstrap(small, large, 5);
    a.step(30);
    const b = new ParametricBootstrap(small, large, 5);
    b.step(10);
    b.step(20);
    expect(b.ref).toEqual(a.ref);
    const pos = a.ref.filter((v) => v > 0);
    expect(a.p).toBeCloseTo((1 + pos.filter((v) => v > a.observed).length) / (1 + pos.length), 12);
    expect(a.p).toBeGreaterThan(0);
    expect(a.p).toBeLessThanOrEqual(1);
    expect(a.ref.every((v) => v >= 0)).toBe(true);
  });

  it('simulated statistics under H0 are roughly χ²(1) in size', () => {
    const pb = new ParametricBootstrap(small, large, 11);
    pb.step(200);
    const mean = pb.ref.reduce((s, v) => s + v, 0) / pb.ref.length;
    expect(mean).toBeGreaterThan(0.6);
    expect(mean).toBeLessThan(1.8);
  });
});

describe('PvalueRunner', () => {
  it('reproduces the single-method computations on the same simulated data', () => {
    const runner = new PvalueRunner(spec, F, 20);
    const rep = runner.replicate(7);
    const data = layoutData(spec, runner.layout, simulateY(spec, runner.layout, 7));
    const fit = lmer(F.full, data, { optimizer: { method: 'bfgs' } });
    expect(Math.abs(rep.estimate - fit.beta[1])).toBeLessThan(1e-4);
    expect(Math.abs(rep.wald - coefTable(fit, 'wald')[1].p)).toBeLessThan(1e-4);
    expect(Math.abs(rep.satterthwaite - coefTable(fit, 'satterthwaite')[1].p)).toBeLessThan(2e-3);
    expect(Math.abs(rep.kr - krContrast(fit, [0, 1]).p)).toBeLessThan(1e-4);
    const l = lrt(lmer(F.reduced, data), fit);
    expect(Math.abs(rep.lrt - l.p)).toBeLessThan(1e-4);
    expect(rep.pb).toBeGreaterThan(0);
    const s = summarizePvalues([rep, runner.replicate(8)]);
    expect(s.map((x) => x.method)).toEqual(['wald', 'lrt', 'satterthwaite', 'kr', 'pb']);
  });
});
