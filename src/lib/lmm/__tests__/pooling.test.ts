import { describe, expect, it } from 'vitest';
import { partialPooling, pooledMean, poolingWeight } from '../pooling';
import { mulberry32, normal } from '../random';

describe('poolingWeight', () => {
  it('goes from complete pooling (tau = 0) to no pooling (tau large)', () => {
    expect(poolingWeight(10, 0, 1)).toBe(0);
    expect(poolingWeight(10, 1e6, 1)).toBeCloseTo(1, 9);
  });
  it('gives more weight to the own mean of larger groups', () => {
    expect(poolingWeight(50, 0.5, 1)).toBeGreaterThan(poolingWeight(5, 0.5, 1));
  });
  it('equals tau^2 / (tau^2 + sigma^2 / n)', () => {
    expect(poolingWeight(4, 1, 2)).toBeCloseTo(1 / (1 + 4 / 4), 12);
  });
});

describe('pooledMean', () => {
  const groups = [
    { n: 2, mean: 10 },
    { n: 98, mean: 0 },
  ];
  it('is the mean of all observations when tau = 0', () => {
    expect(pooledMean(groups, 0, 1)).toBeCloseTo((2 * 10 + 98 * 0) / 100, 12);
  });
  it('tends to the unweighted mean of group means as tau grows', () => {
    expect(pooledMean(groups, 1e4, 1)).toBeCloseTo(5, 4);
  });
});

describe('partialPooling', () => {
  it('puts every estimate between its group mean and the overall mean', () => {
    const groups = [
      { n: 3, mean: 4 },
      { n: 20, mean: -1 },
      { n: 8, mean: 1.5 },
    ];
    const { mu, estimates } = partialPooling(groups, 0.8, 2);
    groups.forEach((g, j) => {
      expect(estimates[j]).toBeGreaterThanOrEqual(Math.min(g.mean, mu) - 1e-12);
      expect(estimates[j]).toBeLessThanOrEqual(Math.max(g.mean, mu) + 1e-12);
    });
  });
  it('estimates true group means better than no pooling, on average', () => {
    const z = normal(mulberry32(7));
    const tau = 0.5;
    const sigma = 2;
    let errNo = 0;
    let errPartial = 0;
    for (let rep = 0; rep < 200; rep++) {
      const truth = Array.from({ length: 12 }, () => tau * z());
      const groups = truth.map((u, j) => {
        const n = 2 + j;
        return { n, mean: u + (sigma / Math.sqrt(n)) * z() };
      });
      const { estimates } = partialPooling(groups, tau, sigma);
      truth.forEach((u, j) => {
        errNo += (groups[j].mean - u) ** 2;
        errPartial += (estimates[j] - u) ** 2;
      });
    }
    expect(errPartial).toBeLessThan(errNo);
  });
});
