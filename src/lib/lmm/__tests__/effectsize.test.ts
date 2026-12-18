/** Marginal and conditional R² against performance::r2_nakagawa() 0.x / insight::get_variance() (R 4.3), on the
 * fixtures' sleepstudy data and crossed design. */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { lmer } from '../fit';
import { r2Nakagawa, standardizedDifferences } from '../effectsize';

const fx = (name: string) => JSON.parse(readFileSync(join(__dirname, 'fixtures', name), 'utf8'));
const ref = fx('estimates/r2.json');
const rel = (a: number, b: number) => Math.abs(a - b) / Math.abs(b);

describe('Nakagawa R²', () => {
  const sleep = fx('sleep_slopes.json').data;
  const crossed = fx('crossed_treatment.json');
  const cases: [string, Record<string, ArrayLike<string | number>>, Record<string, string[]>?][] = [
    ['Reaction ~ Days + (1 | Subject)', sleep],
    ['Reaction ~ Days + (Days | Subject)', sleep],
    ['Reaction ~ Days + (Days || Subject)', sleep],
    ['rt ~ cond + (1 + cond | subj) + (1 | item)', crossed.data, crossed.levels],
  ];
  for (const [f, data, levels] of cases) {
    it(f, () => {
      const r = r2Nakagawa(lmer(f, data, { levels }));
      const e = ref[f];
      expect(rel(r.varFixed, e.fixed)).toBeLessThan(1e-5);
      expect(rel(r.varRandom, e.random)).toBeLessThan(1e-3);
      expect(rel(r.varResidual, e.resid)).toBeLessThan(1e-4);
      expect(Math.abs(r.marginal - e.marginal)).toBeLessThan(1e-4);
      expect(Math.abs(r.conditional - e.conditional)).toBeLessThan(1e-4);
    });
  }
});

describe('standardized differences', () => {
  it('denominators', () => {
    const d = Object.fromEntries(standardizedDifferences(20, 60, 40, 100, 25).map((v) => [v.id, v.sd]));
    expect(d.total).toBeCloseTo(Math.sqrt(3600 + 400 + 10000), 10);
    expect(d.resid).toBe(100);
    expect(d.dz).toBeCloseTo(Math.sqrt(1600 + 800), 10);
    expect(d.means).toBeCloseTo(Math.sqrt(3600 + 400 + 400), 10);
    expect(d.slope).toBe(40);
  });
});
