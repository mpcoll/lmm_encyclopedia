/**
 * Model-checking helpers against R (data/scripts/make_diagnostics_fixtures.R): residuals and conditional variances
 * (lme4), lowess and qnorm (base R), the within-group ACF (nlme), leave-one-participant-out Cook's distance and
 * DFBETAS (influence.ME), the KS test (ks.test, asymptotic); plus properties of the simulation-based residuals.
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { lmer } from '../fit';
import { condVarRanef, lmmResiduals, lowess, ppoints, qnorm, qqNormal, skewness } from '../diagnostics';
import { leaveOneGroupOut } from '../influence';
import { acfWithin, ar1 } from '../autocorr';
import { dispersionTest, ksUniform, scaledResiduals, simulateResiduals } from '../simresid';
import { mulberry32, normal } from '../random';

const R = JSON.parse(readFileSync(join(__dirname, 'diag-fixtures/diagnostics.json'), 'utf8'));
const fixture = (name: string) => JSON.parse(readFileSync(join(__dirname, 'fixtures', `${name}.json`), 'utf8'));

const sleep = fixture('sleep_slopes');
const sleepFit = lmer(R.sleep.formula, sleep.data);

const close = (a: number[], b: number[], tol: number) => {
  expect(a.length).toBe(b.length);
  a.forEach((v, i) => expect(Math.abs(v - b[i])).toBeLessThan(tol));
};

describe('residuals and conditional variances (lme4)', () => {
  it('conditional and marginal residuals', () => {
    close(lmmResiduals(sleepFit, 'conditional'), R.sleep.cond_resid, 1e-3);
    close(lmmResiduals(sleepFit, 'marginal'), R.sleep.marg_resid, 1e-3);
  });

  it('condVar of random intercepts and slopes', () => {
    const [cv] = condVarRanef(sleepFit);
    expect(cv.levels).toEqual(R.sleep.levels);
    cv.condVar.forEach((V, l) => {
      const ref: number[][] = R.sleep.condvar[l];
      for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) expect(V[i][j]).toBeCloseTo(ref[i][j], 1);
      expect(V[0][0] / ref[0][0]).toBeCloseTo(1, 3);
      expect(V[1][1] / ref[1][1]).toBeCloseTo(1, 3);
    });
    // The conditional modes are those of fit.ranef.
    expect(cv.values[3][1]).toBe(sleepFit.ranef[0].values[3][1]);
  });

  it('condVar with crossed participants and items', () => {
    const cx = fixture('crossed_sum');
    const fit = lmer(cx.formula, cx.data, { contrasts: cx.contrasts, levels: cx.levels });
    const terms = condVarRanef(fit);
    for (const ref of R.crossed.condvar) {
      const t = terms.find((x) => x.group === ref.group)!;
      expect(t.levels).toEqual(ref.levels);
      t.condVar.forEach((V, l) => {
        const rv: number[][] = ref.condVar[l];
        expect(V[0][0] / rv[0][0]).toBeCloseTo(1, 3);
        expect(V[1][1] / rv[1][1]).toBeCloseTo(1, 3);
        expect(V[0][1] / Math.sqrt(rv[0][0] * rv[1][1])).toBeCloseTo(rv[0][1] / Math.sqrt(rv[0][0] * rv[1][1]), 3);
      });
    }
  });
});

describe('base R helpers', () => {
  it('qnorm and ppoints', () => {
    close(R.qnorm.p.map(qnorm), R.qnorm.q, 1e-9);
    close(ppoints(5), R.ppoints.n5, 1e-12);
    close(ppoints(12), R.ppoints.n12, 1e-12);
    const qq = qqNormal([3, 1, 2]);
    expect(qq.sample).toEqual([1, 2, 3]);
    expect(qq.theoretical[1]).toBeCloseTo(0, 12);
  });

  it('lowess without and with robustness iterations', () => {
    const r = lmmResiduals(sleepFit);
    const a = lowess(sleepFit.fitted, r, 2 / 3, 0);
    close(a.x, R.sleep.lowess0.x, 1e-3);
    close(a.y, R.sleep.lowess0.y, 1e-3);
    const b = lowess(sleepFit.fitted, r, 0.3, 3);
    close(b.y, R.sleep.lowess3.y, 1e-3);
  });

  it('skewness', () => {
    expect(skewness(R.skew.x)).toBeCloseTo(R.skew.value, 10);
  });

  it('KS test against the uniform (asymptotic, as ks.test(exact = FALSE))', () => {
    const k = ksUniform(R.ks.u);
    expect(k.D).toBeCloseTo(R.ks.D, 12);
    expect(k.p).toBeCloseTo(R.ks.p, 8);
  });
});

describe('autocorrelation (nlme ACF)', () => {
  it('pooled within-group ACF of the conditional residuals', () => {
    // sleep_slopes rows are ordered by Subject, then Days.
    const acf = acfWithin(lmmResiduals(sleepFit), sleep.data.Subject, 5).map((a) => a.acf);
    close(acf, R.sleep.acf, 2e-3);
  });

  it('AR(1) noise has the requested lag-1 correlation and SD', () => {
    const z = normal(mulberry32(3));
    const e: number[] = [];
    const g: string[] = [];
    for (let s = 0; s < 400; s++) {
      e.push(...ar1(50, 0.6, 2, z));
      g.push(...Array(50).fill(`s${s}`));
    }
    const a = acfWithin(e, g, 2);
    expect(a[1].acf).toBeCloseTo(0.6, 1);
    expect(a[2].acf).toBeCloseTo(0.36, 1);
    const v = e.reduce((s, x) => s + x * x, 0) / e.length;
    expect(Math.sqrt(v)).toBeCloseTo(2, 1);
  });
});

describe('influence (influence.ME)', () => {
  it("leave-one-participant-out Cook's distance and DFBETAS", () => {
    const { deletions } = leaveOneGroupOut(R.sleep.formula, sleep.data, 'Subject');
    const byLevel = new Map(deletions.map((d) => [d.level, d]));
    const del = new Map(leaveOneGroupOut(R.sleep.formula, sleep.data, 'Subject', {}, undefined, 'deleted').deletions.map((d) => [d.level, d]));
    R.sleep.cooks_levels.forEach((lv: string, i: number) => {
      expect(byLevel.get(lv)!.cooks / R.sleep.cooks_full[i]).toBeCloseTo(1, 2);
      expect(del.get(lv)!.cooks / R.sleep.cooks[i]).toBeCloseTo(1, 2);
    });
    R.sleep.dfbetas_levels.forEach((lv: string, i: number) => {
      const d = byLevel.get(lv)!.dfbetas;
      expect(d[0]).toBeCloseTo(R.sleep.dfbetas[i][0], 2);
      expect(d[1]).toBeCloseTo(R.sleep.dfbetas[i][1], 2);
    });
  });
});

describe('simulation-based residuals', () => {
  it('are close to uniform when the model is right', () => {
    const { u, ks, dispersion } = simulateResiduals(sleepFit, 300, 11);
    expect(u.every((v) => v >= 0 && v <= 1)).toBe(true);
    expect(ks.p).toBeGreaterThan(0.01);
    expect(dispersion.ratio).toBeGreaterThan(0.8);
    expect(dispersion.ratio).toBeLessThan(1.25);
  });

  it('match DHARMa on average (KS statistic and dispersion ratio over 100 seeds)', () => {
    for (const ref of R.dharma) {
      let D = 0;
      let disp = 0;
      for (let s = 1; s <= 100; s++) {
        const r = simulateResiduals(sleepFit, 250, s, ref.simulateREs === 'conditional');
        D += r.ks.D / 100;
        disp += r.dispersion.ratio / 100;
      }
      expect(Math.abs(D - ref.ks_D)).toBeLessThan(0.01);
      expect(Math.abs(disp - ref.dispersion)).toBeLessThan(0.02);
    }
  });

  it('rank observations among simulations, with randomized ties', () => {
    const sims = [[1, 5], [2, 5], [3, 5], [4, 5]];
    const u = scaledResiduals([2.5, 5], sims, 1);
    expect(u[0]).toBe(0.5);
    expect(u[1]).toBeGreaterThanOrEqual(0);
    expect(u[1]).toBeLessThanOrEqual(1);
  });

  it('flag a model that is too narrow for the data', () => {
    const fitted = [0, 0, 0, 0, 0, 0];
    const y = [3, -3, 3, -3, 3, -3];
    const z = normal(mulberry32(2));
    const sims = Array.from({ length: 200 }, () => fitted.map(() => z()));
    const d = dispersionTest(y, sims, fitted);
    expect(d.ratio).toBeGreaterThan(4);
    expect(d.p).toBeLessThan(0.05);
  });
});
