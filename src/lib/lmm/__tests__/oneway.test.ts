import { describe, expect, it } from 'vitest';
import { onewayReml } from '../oneway';
import { lmer } from '../fit';
import { mulberry32, normal } from '../random';

/** lme4 1.1-35 on the same balanced layouts gives the ANOVA (REML) estimates; here the browser fitter, itself checked
 *  against lme4, stands in for it. */
describe('onewayReml', () => {
  for (const [J, n, tau, seed] of [
    [4, 10, 1, 1],
    [8, 3, 0.5, 2],
    [20, 5, 0.3, 3],
    [3, 25, 2, 4],
  ] as const) {
    it(`matches lmer for ${J} groups of ${n}`, () => {
      const z = normal(mulberry32(seed));
      const groups = Array.from({ length: J }, () => {
        const u = tau * z();
        return Array.from({ length: n }, () => 10 + u + z());
      });
      const est = onewayReml(groups);
      const fit = lmer('y ~ 1 + (1 | g)', { y: groups.flat(), g: groups.flatMap((v, j) => v.map(() => `g${j}`)) });
      expect(est.sigma).toBeCloseTo(fit.sigma, 4);
      expect(est.tau).toBeCloseTo(fit.varcorr[0].sd[0], 3);
      expect(est.singular).toBe(fit.singular);
    });
  }

  it('reports a zero variance when the group means vary less than chance', () => {
    const est = onewayReml([
      [1, 2, 3],
      [2, 3, 1],
      [3, 1, 2],
    ]);
    expect(est.tau).toBe(0);
    expect(est.singular).toBe(true);
  });
});
