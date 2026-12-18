import { describe, expect, it } from 'vitest';
import { ols } from '../ols';

// Reference: R 4.3, summary(lm(y ~ g * x)).
const x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 2, 4, 6, 8, 1, 3, 5, 7, 9];
const g = [...new Array(10).fill(0), ...new Array(10).fill(1)];
const y = [251, 262, 268, 285, 290, 301, 318, 322, 336, 344, 240, 275, 301, 330, 362, 255, 292, 318, 341, 371];

describe('ols', () => {
  it('matches lm() for a model with an interaction', () => {
    const r = ols(x.map((xi, i) => [1, g[i], xi, g[i] * xi]), y);
    const ref = [
      [250.381818182, 1.7863385764, 3.777139501e-26],
      [-7.036363636, 2.5262642418, 1.323696456e-2],
      [10.515151515, 0.3346118731, 8.259060179e-16],
      [3.963636364, 0.473212649, 3.040616215e-7],
    ];
    ref.forEach(([b, se, p], i) => {
      expect(r.coef[i]).toBeCloseTo(b, 6);
      expect(r.se[i]).toBeCloseTo(se, 6);
      expect(r.p[i] / p).toBeCloseTo(1, 3);
    });
    expect(r.df).toBe(16);
    expect(r.sigma).toBeCloseTo(3.039263268, 6);
  });
});
