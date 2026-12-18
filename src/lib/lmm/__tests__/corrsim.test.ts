import { describe, expect, it } from 'vitest';
import { CorrelationRunner, summarizeCorr } from '../corrsim';
import { lmer } from '../fit';
import { layoutData, simulateY, type SimSpec } from '../montecarlo';

const spec: SimSpec = {
  nSubj: 24,
  nItem: 0,
  reps: 20,
  layout: 'within',
  beta: [500, 30],
  subj: { int: 60, slope: 40, cor: 0.5 },
  item: { int: 0, slope: 0, cor: 0 },
  sigma: 100,
};

describe('CorrelationRunner', () => {
  it('matches a direct lmer fit of the same simulated data', () => {
    const runner = new CorrelationRunner(spec);
    const rep = runner.replicate(7);
    const fit = lmer('y ~ c + (1 + c | subj)', layoutData(spec, runner.layout, simulateY(spec, runner.layout, 7)));
    expect(rep.rho).toBeCloseTo(fit.varcorr[0].corr[1][0], 3);
    expect(rep.sd0).toBeCloseTo(fit.varcorr[0].sd[0], 2);
    expect(rep.sd1).toBeCloseTo(fit.varcorr[0].sd[1], 2);
  });

  it('recovers the correlation on average when there are many participants', () => {
    const runner = new CorrelationRunner({ ...spec, nSubj: 100, reps: 20 });
    const reps = Array.from({ length: 12 }, (_, i) => runner.replicate(i + 1));
    const s = summarizeCorr(reps);
    expect(s.median).toBeGreaterThan(0.35);
    expect(s.median).toBeLessThan(0.65);
  }, 60000);

  it('summarizes boundary estimates', () => {
    const s = summarizeCorr([
      { rho: 1, sd0: 1, sd1: 1, singular: true, converged: true },
      { rho: 0.2, sd0: 1, sd1: 1, singular: false, converged: true },
      { rho: NaN, sd0: 1, sd1: 0, singular: true, converged: true },
      { rho: -0.4, sd0: 1, sd1: 1, singular: false, converged: true },
    ]);
    expect(s.atBoundary).toBe(0.25);
    expect(s.singular).toBe(0.5);
    expect(s.median).toBeCloseTo(0.2, 10);
  });
});
