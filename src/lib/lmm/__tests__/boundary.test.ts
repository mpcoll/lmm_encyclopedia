/** Mixture p-values and the no-random-effects criterion (against R's lm() logLik and pchisq()). */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { lmer } from '../fit';
import { chibarCritical, chibarPValue, criterionWithoutRandom, MIX_ONE_VARIANCE, MIX_SLOPE_AND_COVARIANCE } from '../boundary';

describe('chi-bar-square mixtures', () => {
  it('one variance: half the chi-square(1) p-value', () => {
    expect(chibarPValue(3.2, MIX_ONE_VARIANCE)).toBeCloseTo(0.5 * 0.07363827, 8);
    expect(chibarPValue(0, MIX_ONE_VARIANCE)).toBe(1);
  });
  it('critical values: 2.705543 (0:1 mixture) and 5.138381 (1:2 mixture) at alpha = .05', () => {
    expect(chibarCritical(0.05, MIX_ONE_VARIANCE)).toBeCloseTo(2.705543454, 6);
    expect(chibarCritical(0.05, MIX_SLOPE_AND_COVARIANCE)).toBeCloseTo(5.138380785, 6);
  });
});

describe('criterion without random effects equals lm()', () => {
  const sleep = JSON.parse(readFileSync(join(__dirname, 'fixtures', 'sleep_slopes.json'), 'utf8')).data;
  it('REML: -2 logLik(lm, REML = TRUE) = 1887.297344', () => {
    const fit = lmer('Reaction ~ Days + (1 | Subject)', sleep);
    expect(fit.objective).toBeCloseTo(1762.12433372, 4);
    expect(criterionWithoutRandom(fit)).toBeCloseTo(1887.29734357, 6);
  });
  it('ML: -2 logLik(lm) = 1893.855205', () => {
    const fit = lmer('Reaction ~ Days + (1 | Subject)', sleep, { REML: false });
    expect(criterionWithoutRandom(fit)).toBeCloseTo(1893.85520477, 6);
  });
});
