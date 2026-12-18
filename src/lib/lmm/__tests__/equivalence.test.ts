/** TOST with Satterthwaite df and the BIC Bayes factor, against lmerTest + pt() in R 4.3 (fixture sleepstudy data). */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { lmer } from '../fit';
import { bicBF01, tost } from '../equivalence';

const sleep = JSON.parse(readFileSync(join(__dirname, 'fixtures', 'sleep_slopes.json'), 'utf8')).data;
const rel = (a: number, b: number) => Math.abs(a - b) / Math.abs(b);

describe('TOST on the Days slope, bounds [5, 15]', () => {
  const fit = lmer('Reaction ~ Days + (Days | Subject)', sleep);
  const r = tost(fit, [0, 1], 5, 15);
  it('one-sided p-values and the 90% CI', () => {
    expect(rel(r.estimate, 9.6474890817)).toBeLessThan(1e-6);
    expect(rel(r.df, 17.0001537264)).toBeLessThan(1e-3);
    expect(rel(r.pLower, 0.0025720948)).toBeLessThan(1e-3);
    expect(rel(r.pUpper, 0.0008965026)).toBeLessThan(1e-3);
    expect(rel(r.ciLower, 7.1282639481)).toBeLessThan(1e-5);
    expect(rel(r.ciUpper, 12.1667142154)).toBeLessThan(1e-5);
    expect(r.equivalent).toBe(true);
    expect(r.p).toBe(r.pLower);
  });
  it('BIC Bayes factor for dropping Days (ML fits)', () => {
    const m0 = lmer('Reaction ~ 1 + (Days | Subject)', sleep, { REML: false });
    const m1 = lmer('Reaction ~ Days + (Days | Subject)', sleep, { REML: false });
    expect(rel(bicBF01(m0, m1), 0.000128644766)).toBeLessThan(2e-3);
  });
});
