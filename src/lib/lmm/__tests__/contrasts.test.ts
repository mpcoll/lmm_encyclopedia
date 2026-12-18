/**
 * Contrast matrices against R 4.3 (stats::contr.*, MASS::contr.sdif, MASS::ginv), and the coefficients of lmer fits
 * under each coding against the cell means.
 */
import { describe, expect, it } from 'vitest';
import { codingFromHypothesis, codingMatrix, hypothesisMatrix, invert } from '../contrasts';
import { lmer } from '../fit';
import { coefTable, contest1D } from '../inference';

const close = (a: number[][], b: number[][], tol = 1e-9) => {
  expect(a.length).toBe(b.length);
  a.forEach((r, i) => r.forEach((v, j) => expect(v).toBeCloseTo(b[i][j], -Math.log10(tol))));
};

describe('coding matrices match R', () => {
  it('contr.treatment(3)', () => close(codingMatrix('treatment', 3), [[0, 0], [1, 0], [0, 1]]));
  it('contr.sum(4)', () => close(codingMatrix('sum', 4), [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]]));
  it('contr.helmert(4)', () => close(codingMatrix('helmert', 4), [[-1, -1, -1], [1, -1, -1], [0, 2, -1], [0, 0, 3]]));
  it('MASS::contr.sdif(4)', () =>
    close(codingMatrix('sdif', 4), [[-0.75, -0.5, -0.25], [0.25, -0.5, -0.25], [0.25, 0.5, -0.25], [0.25, 0.5, 0.75]]));
  it('contr.poly(4)', () =>
    close(
      codingMatrix('poly', 4),
      [
        [-0.6708203932, 0.5, -0.2236067977],
        [-0.2236067977, -0.5, 0.6708203932],
        [0.2236067977, -0.5, -0.6708203932],
        [0.6708203932, 0.5, 0.2236067977],
      ],
      1e-9,
    ));
});

describe('hypothesis matrices match MASS::ginv(cbind(1, C))', () => {
  it('sum', () => close(hypothesisMatrix(codingMatrix('sum', 3)), [[1 / 3, 1 / 3, 1 / 3], [2 / 3, -1 / 3, -1 / 3], [-1 / 3, 2 / 3, -1 / 3]]));
  it('helmert', () => close(hypothesisMatrix(codingMatrix('helmert', 3)), [[1 / 3, 1 / 3, 1 / 3], [-0.5, 0.5, 0], [-1 / 6, -1 / 6, 1 / 3]]));
  it('deviation: differences from the first level, intercept at the grand mean', () =>
    close(hypothesisMatrix(codingMatrix('deviation', 3)), [[1 / 3, 1 / 3, 1 / 3], [-1, 1, 0], [-1, 0, 1]]));
  it('sdif: successive differences', () => close(hypothesisMatrix(codingMatrix('sdif', 3)), [[1 / 3, 1 / 3, 1 / 3], [-1, 1, 0], [0, -1, 1]]));
  it('treatment: intercept is the first level', () => close(hypothesisMatrix(codingMatrix('treatment', 3)), [[1, 0, 0], [-1, 1, 0], [-1, 0, 1]]));
});

describe('custom contrasts from comparisons', () => {
  it('successive differences reproduce contr.sdif', () => close(codingFromHypothesis([[-1, 1, 0], [0, -1, 1]]), codingMatrix('sdif', 3)));
  it('matches MASS::ginv for a non-orthogonal pair', () =>
    close(codingFromHypothesis([[-1, 0.5, 0.5], [0, -1, 1]]), [[-2 / 3, 0], [1 / 3, -0.5], [1 / 3, 0.5]]));
  it('round trip', () => {
    const C = codingMatrix('helmert', 4);
    close(codingFromHypothesis(hypothesisMatrix(C).slice(1)), C);
  });
  it('invert', () => close(invert([[2, 1], [1, 1]]), [[1, -1], [-1, 2]]));
});

describe('lmer coefficients equal the hypothesis matrix times the cell means', () => {
  // Unbalanced data, one factor: each coefficient is a fixed combination of the cell means, whatever the coding.
  const levels = ['a', 'b', 'c'];
  const g: string[] = [];
  const f: string[] = [];
  const y: number[] = [];
  let s = 1;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647) - 0.5;
  for (let j = 0; j < 12; j++) {
    const u = 3 * rnd();
    levels.forEach((l, k) => {
      for (let t = 0; t < 2 + ((j + k) % 3); t++) {
        g.push('g' + j);
        f.push(l);
        y.push(10 + 2 * k + u + rnd());
      }
    });
  }
  const fits = (['treatment', 'sum', 'helmert'] as const).map((sc) => ({ sc, fit: lmer('y ~ f + (1 | g)', { y, f, g }, { contrasts: { f: sc }, levels: { f: levels } }) }));
  const base = fits[0].fit;
  const cellMeans = [base.beta[0], base.beta[0] + base.beta[1], base.beta[0] + base.beta[2]];
  for (const { sc, fit } of fits) {
    it(sc, () => {
      const H = hypothesisMatrix(codingMatrix(sc, 3));
      H.forEach((row, j) => expect(fit.beta[j]).toBeCloseTo(row.reduce((t, w, i) => t + w * cellMeans[i], 0), 6));
      expect(fit.sigma).toBeCloseTo(base.sigma, 6);
    });
  }
});

describe('recoding a fitted 2 x 2 model equals refitting it', () => {
  // Coefficients of treatment coding computed from a deviation-coded fit (L = H_treat X_dev) match a treatment fit.
  let s = 7;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647) - 0.5;
  const rt: number[] = [];
  const c: number[] = [];
  const g: number[] = [];
  const cond: string[] = [];
  const group: string[] = [];
  const subj: string[] = [];
  for (let j = 0; j < 16; j++) {
    const u0 = 60 * rnd();
    const u1 = 40 * rnd();
    for (let ci = 0; ci < 2; ci++)
      for (let t = 0; t < 6; t++) {
        rt.push(600 + 40 * (j % 2) + ci * (20 + 30 * (j % 2) + u1) + u0 + 80 * rnd());
        c.push(ci - 0.5);
        g.push((j % 2) - 0.5);
        cond.push(ci ? 'b' : 'a');
        group.push(j % 2 ? 'y' : 'x');
        subj.push('s' + j);
      }
  }
  const dev = lmer('rt ~ c * g + (1 + c | subj)', { rt, c, g, subj });
  const treat = lmer('rt ~ cond * group + (1 + cond | subj)', { rt, cond, group, subj });
  const cells = [
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1],
  ];
  const Xdev = cells.map(([a, b]) => [1, a - 0.5, b - 0.5, (a - 0.5) * (b - 0.5)]);
  const Xtr = cells.map(([a, b]) => [1, a, b, a * b]);
  const L = invert(Xtr).map((h) => [0, 1, 2, 3].map((j) => h.reduce((t, w, cell) => t + w * Xdev[cell][j], 0)));
  const ctTreat = coefTable(treat);
  it('estimates, SEs and Satterthwaite df', () => {
    L.forEach((l, j) => {
      const r = contest1D(dev, l);
      expect(r.estimate).toBeCloseTo(ctTreat[j].estimate, 3);
      expect(Math.abs(r.se / ctTreat[j].se - 1)).toBeLessThan(1e-3);
      expect(Math.abs(r.df / ctTreat[j].df - 1)).toBeLessThan(1e-2);
    });
  });
});
