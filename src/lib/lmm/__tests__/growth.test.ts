import { describe, expect, it } from 'vitest';
import { olsByGroup, olsLine, shrinkageErrors, shrinkageRun, simulateGrowth } from '../growth';
import { lmer } from '../fit';

describe('olsLine', () => {
  it('matches a hand computation', () => {
    const [a, b] = olsLine([0, 1, 2, 3], [1, 3, 2, 5])!;
    expect(b).toBeCloseTo(1.1, 12);
    expect(a).toBeCloseTo(1.1, 12);
  });
  it('is null when x does not vary', () => {
    expect(olsLine([2, 2, 2], [1, 2, 3])).toBeNull();
  });
});

describe('olsByGroup', () => {
  it('fits one line per group, in level order', () => {
    const lines = olsByGroup(['b', 'a'], ['a', 'a', 'b', 'b', 'b'], [0, 1, 0, 1, 2], [1, 3, 5, 4, 3]);
    expect(lines[0]![1]).toBeCloseTo(-1, 12);
    expect(lines[1]![0]).toBeCloseTo(1, 12);
    expect(lines[1]![1]).toBeCloseTo(2, 12);
  });
});

describe('simulateGrowth', () => {
  const spec = { nObs: [2, 5, 10], beta: [250, 10] as [number, number], tau: [25, 6] as [number, number], sigma: 30 };
  it('has one row per observation and is reproducible', () => {
    const a = simulateGrowth(spec, 3);
    const b = simulateGrowth(spec, 3);
    expect(a.y.length).toBe(17);
    expect(a.y).toEqual(b.y);
    expect(a.levels).toEqual(['P01', 'P02', 'P03']);
  });
  it('keeps the true lines when only the noise changes', () => {
    expect(simulateGrowth({ ...spec, sigma: 5 }, 3).truth).toEqual(simulateGrowth(spec, 3).truth);
  });
  it('draws intercepts and slopes with the requested SDs and correlation', () => {
    const big = simulateGrowth({ nObs: new Array(20000).fill(1), beta: [0, 0], tau: [2, 3], rho: 0.5, sigma: 1 }, 1);
    const a = big.truth.map((t) => t[0]);
    const b = big.truth.map((t) => t[1]);
    const m = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length;
    const sd = (v: number[]) => Math.sqrt(m(v.map((x) => (x - m(v)) ** 2)));
    const r = m(a.map((x, i) => (x - m(a)) * (b[i] - m(b)))) / (sd(a) * sd(b));
    expect(sd(a)).toBeCloseTo(2, 1);
    expect(sd(b)).toBeCloseTo(3, 1);
    expect(r).toBeCloseTo(0.5, 1);
  });
});

describe('partial pooling of lines', () => {
  it('conditional modes equal the precision-weighted average of each OLS line and the fixed effects', () => {
    const d = simulateGrowth({ nObs: [3, 4, 5, 6, 8, 10, 10, 10, 10, 10], beta: [250, 10], tau: [25, 8], rho: 0.3, sigma: 25 }, 6);
    const fit = lmer('y ~ day + (1 + day | subj)', { y: d.y, day: d.day, subj: d.subj });
    expect(fit.singular).toBe(false); // the formula needs an invertible Σ
    const vc = fit.varcorr[0];
    const S = [
      [vc.sd[0] ** 2, vc.corr[0][1] * vc.sd[0] * vc.sd[1]],
      [vc.corr[0][1] * vc.sd[0] * vc.sd[1], vc.sd[1] ** 2],
    ];
    const inv2 = (M: number[][]) => {
      const det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
      return [
        [M[1][1] / det, -M[0][1] / det],
        [-M[1][0] / det, M[0][0] / det],
      ];
    };
    const Si = inv2(S);
    const s2 = fit.sigma ** 2;
    const re = fit.ranef[0];
    d.levels.forEach((lv) => {
      // X_j'X_j and X_j'y_j for this participant.
      let n = 0, sx = 0, sxx = 0, sy = 0, sxy = 0;
      d.subj.forEach((g, i) => {
        if (g !== lv) return;
        n++;
        sx += d.day[i];
        sxx += d.day[i] ** 2;
        sy += d.y[i];
        sxy += d.day[i] * d.y[i];
      });
      const P = [
        [Si[0][0] + n / s2, Si[0][1] + sx / s2],
        [Si[1][0] + sx / s2, Si[1][1] + sxx / s2],
      ];
      const r = [Si[0][0] * fit.beta[0] + Si[0][1] * fit.beta[1] + sy / s2, Si[1][0] * fit.beta[0] + Si[1][1] * fit.beta[1] + sxy / s2];
      const Pi = inv2(P);
      const theta = [Pi[0][0] * r[0] + Pi[0][1] * r[1], Pi[1][0] * r[0] + Pi[1][1] * r[1]];
      const k = re.levels.indexOf(lv);
      expect(fit.beta[0] + re.values[k][0]).toBeCloseTo(theta[0], 6);
      expect(fit.beta[1] + re.values[k][1]).toBeCloseTo(theta[1], 6);
    });
  });
});

describe('shrinkageRun and shrinkageErrors', () => {
  const spec = { nObs: [3, 3, 5, 10, 10, 10], beta: [250, 10] as [number, number], tau: [25, 6] as [number, number], sigma: 30 };
  it('returns one row per participant with their own least-squares line', () => {
    const { rows, data } = shrinkageRun(spec, 2);
    expect(rows.length).toBe(6);
    const own = olsLine(
      data.day.filter((_, i) => data.subj[i] === 'P04'),
      data.y.filter((_, i) => data.subj[i] === 'P04'),
    )!;
    expect(rows[3].ols![1]).toBeCloseTo(own[1], 10);
  });
  it('bins errors by number of observations', () => {
    const rows = [
      { n: 3, truth: [0, 0] as [number, number], ols: [0, 3] as [number, number], cm: [0, 1] as [number, number] },
      { n: 3, truth: [0, 0] as [number, number], ols: [0, -4] as [number, number], cm: [0, -5] as [number, number] },
      { n: 10, truth: [0, 0] as [number, number], ols: [0, 1] as [number, number], cm: [0, 1] as [number, number] },
    ];
    const [small, big] = shrinkageErrors([rows], 1, [
      { label: '3', min: 3, max: 3 },
      { label: '10', min: 10, max: 10 },
    ]);
    expect(small.count).toBe(2);
    expect(small.rmseOls).toBeCloseTo(Math.sqrt((9 + 16) / 2), 12);
    expect(small.rmseCm).toBeCloseTo(Math.sqrt((1 + 25) / 2), 12);
    expect(small.closer).toBe(0.5);
    expect(big.closer).toBe(0);
  });
});
