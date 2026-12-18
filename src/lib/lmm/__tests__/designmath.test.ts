import { describe, expect, it } from 'vitest';
import {
  betweenItemsVariance,
  designEffect,
  designEffectUnequal,
  designEffectWithin,
  itemsAsFixedFalsePositive,
  optimalPerGroup,
  varTwoLevel,
} from '../designmath';
import { MonteCarloRunner, summarize, type SimSpec } from '../montecarlo';
import { mulberry32, normal } from '../random';

describe('varTwoLevel and optimalPerGroup', () => {
  it('matches the variance of simulated grand means', () => {
    const z = normal(mulberry32(7));
    const [tau, sigma, n, S] = [30, 100, 8, 20];
    const est: number[] = [];
    for (let r = 0; r < 4000; r++) {
      let sum = 0;
      for (let s = 0; s < S; s++) {
        const u = tau * z();
        for (let k = 0; k < n; k++) sum += u + sigma * z();
      }
      est.push(sum / (S * n));
    }
    const m = est.reduce((a, b) => a + b, 0) / est.length;
    const v = est.reduce((a, b) => a + (b - m) ** 2, 0) / (est.length - 1);
    expect(v / varTwoLevel(tau, sigma, n, S)).toBeGreaterThan(0.94);
    expect(v / varTwoLevel(tau, sigma, n, S)).toBeLessThan(1.06);
  });
  it('minimizes the variance at a fixed budget', () => {
    const [tau, sigma, cost, budget] = [40, 120, 20, 5000];
    const nStar = optimalPerGroup(tau, sigma, cost);
    const varAt = (n: number) => varTwoLevel(tau, sigma, n, budget / (cost + n));
    expect(varAt(nStar)).toBeLessThan(varAt(nStar * 0.8));
    expect(varAt(nStar)).toBeLessThan(varAt(nStar * 1.25));
    expect(optimalPerGroup(0, 1, 5)).toBe(Infinity);
  });
});

describe('design effects', () => {
  it('reduce to Kish with equal clusters', () => {
    expect(designEffect(1, 0.3)).toBe(1);
    expect(designEffect(21, 0.05)).toBeCloseTo(2, 12);
    expect(designEffectUnequal(21, 0, 0.05)).toBeCloseTo(2, 12);
  });
  it('within-cluster version matches simulation', () => {
    // m observations per cluster, half per condition; ratio of the true variance of the effect estimate to OLS's.
    const z = normal(mulberry32(3));
    const [J, m, tau0, tau1, sigma] = [30, 10, 50, 40, 100];
    const est: number[] = [];
    for (let r = 0; r < 4000; r++) {
      let d = 0;
      for (let j = 0; j < J; j++) {
        const u1 = tau1 * z();
        let a = 0;
        let b = 0;
        for (let k = 0; k < m / 2; k++) {
          a += -0.5 * u1 + sigma * z();
          b += 0.5 * u1 + sigma * z();
        }
        d += (b - a) / (m / 2);
      }
      est.push(d / J);
    }
    const mean = est.reduce((a, b) => a + b, 0) / est.length;
    const vTrue = est.reduce((a, b) => a + (b - mean) ** 2, 0) / (est.length - 1);
    const V = tau0 ** 2 + tau1 ** 2 / 4 + sigma ** 2;
    const vOLS = (4 * V) / (J * m); // OLS: Var(c) = 1/4 with all residual variance V
    const ratio = vTrue / vOLS;
    const deff = designEffectWithin(m, tau0 ** 2 / V, tau1 ** 2 / 4 / V);
    expect(ratio / deff).toBeGreaterThan(0.94);
    expect(ratio / deff).toBeLessThan(1.06);
  });
});

describe('items as fixed (between-items design)', () => {
  const spec: SimSpec = {
    nSubj: 30,
    nItem: 16,
    reps: 1,
    layout: 'between-items',
    beta: [500, 0],
    subj: { int: 60, slope: 30, cor: 0 },
    item: { int: 40, slope: 0, cor: 0 },
    sigma: 100,
  };
  it('splits the variance of the estimate into item, participant and residual parts', () => {
    const v = betweenItemsVariance({ nSubj: 30, nItem: 16, itemSD: 40, subjSlopeSD: 30, sigma: 100 });
    expect(v.items).toBeCloseTo(400, 10);
    expect(v.participants).toBeCloseTo(30, 10);
    expect(v.residual).toBeCloseTo(4 * 10000 / 480, 10);
  });
  it('predicts the F1 false-positive rate', () => {
    const runner = new MonteCarloRunner(spec, [{ id: 'f1', label: 'F1', kind: 'aggregate', by: 'subj' }]);
    const results = Array.from({ length: 3000 }, (_, i) => runner.replicate(1 + i));
    const [s] = summarize(runner.analyses, results, 0);
    const predicted = itemsAsFixedFalsePositive({ nSubj: 30, nItem: 16, itemSD: 40, subjSlopeSD: 30, sigma: 100 });
    expect(Math.abs(s.rejectRate - predicted)).toBeLessThan(3 * Math.sqrt((predicted * (1 - predicted)) / 3000));
  });
  it('is nominal without item variance', () => {
    expect(itemsAsFixedFalsePositive({ nSubj: 30, nItem: 16, itemSD: 0, subjSlopeSD: 30, sigma: 100 })).toBeCloseTo(0.05, 6);
  });
});

describe('balancedInterceptREML', () => {
  it('matches lmer on balanced data, including fits with the variance at zero', async () => {
    const { lmer } = await import('../fit');
    const { balancedInterceptREML } = await import('../designmath');
    for (const [seed, tau] of [[1, 40], [2, 5], [3, 0], [4, 80]]) {
      const z = normal(mulberry32(seed));
      const S = 12;
      const n = 6;
      const y: number[] = [];
      const g: string[] = [];
      for (let s = 0; s < S; s++) {
        const u = tau * z();
        for (let k = 0; k < n; k++) {
          y.push(500 + u + 100 * z());
          g.push(`s${String(s).padStart(2, '0')}`);
        }
      }
      const fit = lmer('y ~ 1 + (1 | g)', { y, g });
      const b = balancedInterceptREML(y, S, n);
      expect(b.estimate).toBeCloseTo(fit.beta[0], 6);
      expect(b.se).toBeCloseTo(fit.se[0], 3);
      expect(b.tau).toBeCloseTo(fit.varcorr[0].sd[0], 2);
      expect(b.sigma).toBeCloseTo(fit.sigma, 3);
    }
  });
});
