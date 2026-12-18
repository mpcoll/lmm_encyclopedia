import { describe, expect, it } from 'vitest';
import { fixedGroupsTest, pairedGroupTest } from '../sitetests';

// Reference values from R 4.3: summary(lm(y ~ factor(g) + c)) and t.test(per-group differences).
const y = [109.299, 111.143, 93.638, 89.63, 89.949, 99.507, 115.887, 127.332, 115.329, 111.283, 94.257, 111.417, 125.534, 137.1, 126.14, 119.846, 109.961, 109.915, 123.498, 141.829, 138.458, 138.299, 118.099, 120.314];
const g = Array.from({ length: 24 }, (_, i) => Math.floor(i / 6));
const c = Array.from({ length: 24 }, (_, i) => (i % 2 === 0 ? -0.5 : 0.5));

describe('site-level tests', () => {
  it('fixed group intercepts match lm(y ~ g + c)', () => {
    const r = fixedGroupsTest(y, g, c);
    expect(r.estimate).toBeCloseTo(4.797166666667, 9);
    expect(r.se).toBeCloseTo(4.186629666035, 9);
    expect(r.df).toBe(19);
    expect(r.p).toBeCloseTo(0.266092796987, 8);
  });
  it('paired test on group differences matches t.test', () => {
    const r = pairedGroupTest(y, g, c);
    expect(r.estimate).toBeCloseTo(4.7971666666667, 9);
    expect(r.estimate / r.se).toBeCloseTo(3.0211791196849, 8);
    expect(r.df).toBe(3);
    expect(r.p).toBeCloseTo(0.0567060504976, 8);
  });
});
