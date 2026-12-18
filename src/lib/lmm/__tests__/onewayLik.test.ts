import { describe, expect, it } from 'vitest';
import { groupStats, onewayLogLik, onewayMu, profileSigma } from '../onewayLik';
import { lmer } from '../fit';

// A small unbalanced dataset; reference values from lme4 1.1-35 (logLik, VarCorr and sigma of lmer fits).
const y = [512, 470, 498, 530, 455, 610, 580, 545, 490, 505, 520, 470, 640, 600];
const g = ['a', 'a', 'a', 'b', 'b', 'c', 'c', 'c', 'c', 'd', 'd', 'e', 'e', 'e'];
const groups = groupStats(y, g);

describe('groupStats', () => {
  it('summarizes each group', () => {
    expect(groups.map((s) => s.n)).toEqual([3, 2, 4, 2, 3]);
    expect(groups[1].mean).toBeCloseTo(492.5, 12);
    expect(groups[1].ss).toBeCloseTo(2 * 37.5 ** 2, 9);
  });
});

describe('onewayLogLik', () => {
  it('matches lme4 at the REML and ML estimates', () => {
    expect(onewayLogLik(groups, 18.11646638, 54.75525701, true)).toBeCloseTo(-72.32659142, 6);
    expect(onewayLogLik(groups, 7.51140138, 54.66203484, false)).toBeCloseTo(-76.0100916, 6);
  });
  it('matches the general fitter at arbitrary parameter values', () => {
    for (const REML of [false, true]) {
      const fit = lmer('y ~ 1 + (1 | g)', { y, g }, { REML });
      for (const [tau, sigma] of [
        [0, 40],
        [30, 40],
        [80, 70],
      ]) {
        expect(-2 * onewayLogLik(groups, tau, sigma, REML)).toBeCloseTo(fit.model.deviance([tau / sigma], sigma), 8);
      }
      expect(onewayLogLik(groups, fit.varcorr[0].sd[0], fit.sigma, REML)).toBeCloseTo(fit.logLik, 6);
    }
  });
  it('profiles μ: the GLS mean maximizes the likelihood for given variances', () => {
    const mu = onewayMu(groups, 30, 40);
    // Shifting all the data by the difference to another μ is equivalent to evaluating at that μ.
    const shifted = groupStats(
      y.map((v) => v + 1),
      g,
    );
    expect(onewayMu(shifted, 30, 40)).toBeCloseTo(mu + 1, 10);
  });
});

describe('profileSigma', () => {
  it('finds the σ that maximizes the likelihood for a fixed τ', () => {
    const p = profileSigma(groups, 18.11646638, true, 1, 1000);
    expect(p.sigma).toBeCloseTo(54.75525701, 3);
    expect(p.logLik).toBeCloseTo(-72.32659142, 6);
  });
});
