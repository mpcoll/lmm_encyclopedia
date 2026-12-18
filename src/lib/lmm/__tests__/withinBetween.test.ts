import { describe, expect, it } from 'vitest';
import { simulateWithinBetween, withinBetween, type WithinBetweenSpec } from '../withinBetween';
import { lmer } from '../fit';

const spec: WithinBetweenSpec = {
  nUnits: 8,
  nPerUnit: 12,
  muX: 60,
  sdXBetween: 12,
  sdXWithin: 6,
  b0: 5,
  betaWithin: 0.2,
  betaBetween: -0.1,
  tau: 0.8,
  sigma: 1,
};

describe('withinBetween', () => {
  it('matches a hand computation', () => {
    // Two units: within each, y rises by 1 per unit of x; the unit means fall.
    const s = withinBetween([0, 1, 10, 11], [5, 6, 0, 1], ['a', 'a', 'b', 'b']);
    expect(s.within).toBeCloseTo(1, 12);
    expect(s.between).toBeCloseTo(-0.5, 12);
    expect(s.meanX).toEqual([0.5, 10.5]);
  });
  it('splits the pooled slope into within and between parts', () => {
    const d = simulateWithinBetween(spec, 2);
    const s = withinBetween(d.x, d.y, d.unit);
    expect(s.pooled).toBeCloseTo((s.Wxy + s.Bxy) / (s.Wxx + s.Bxx), 10);
  });
  it('recovers the two true effects in a large sample', () => {
    const d = simulateWithinBetween({ ...spec, nUnits: 400, nPerUnit: 20 }, 3);
    const s = withinBetween(d.x, d.y, d.unit);
    expect(s.within).toBeCloseTo(0.2, 1);
    expect(s.between).toBeCloseTo(-0.1, 1);
  });
});

describe('random-intercept model', () => {
  const d = simulateWithinBetween(spec, 2);
  const s = withinBetween(d.x, d.y, d.unit);
  it('gives a slope that is a weighted blend of the within and between slopes (balanced data)', () => {
    const fit = lmer('y ~ x + (1 | u)', { y: d.y, x: d.x, u: d.unit });
    const tau2 = fit.varcorr[0].sd[0] ** 2;
    const s2 = fit.sigma ** 2;
    const lambda = s2 / (s2 + spec.nPerUnit * tau2);
    expect(fit.beta[1]).toBeCloseTo((s.Wxy + lambda * s.Bxy) / (s.Wxx + lambda * s.Bxx), 6);
  });
  it('separates the two effects when x is split into its unit mean and the deviation from it', () => {
    const mx = new Map(s.levels.map((l, j) => [l, s.meanX[j]]));
    const xw = d.x.map((v, i) => v - mx.get(d.unit[i])!);
    const xb = d.unit.map((u) => mx.get(u)!);
    const fit = lmer('y ~ xw + xb + (1 | u)', { y: d.y, xw, xb, u: d.unit });
    expect(fit.beta[1]).toBeCloseTo(s.within, 8);
  });
});
