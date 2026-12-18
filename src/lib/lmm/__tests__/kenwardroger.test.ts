/**
 * Kenward–Roger tests against pbkrtest 0.5.2 and lmerTest 3.1-3 (fixtures made by data/scripts/make_kr_fixtures.R):
 * the adjusted covariance matrix (vcovAdj), t tests of each coefficient (summary(ddf = "Kenward-Roger")), F tests of
 * each term (anova(ddf = "Kenward-Roger")) and a multi-df test (KRmodcomp).
 *
 * Tolerances: the fits themselves agree with lme4 to about 1e-6 in the criterion, which moves the variance
 * parameters (and so everything computed from them) by up to ~1e-4 relative; covariances and SEs are compared to
 * 1e-3 relative, df to 2e-3 relative, F and p to 1e-3.
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { lmer, type LmerFit } from '../fit';
import type { ContrastSpec } from '../design';
import { coefTable } from '../inference';
import { anovaTermsKR, coefTableKR, krAdjust, krContrast, krTest } from '../kenwardroger';

interface KRFixture {
  name: string;
  formula: string;
  contrasts: Record<string, ContrastSpec>;
  levels: Record<string, string[]>;
  data: Record<string, (number | string | null)[]>;
  expected: {
    singular: boolean;
    names: string[];
    estimate: number[];
    vcov: number[][];
    vcovAdj: number[][];
    se: number[];
    df: number[];
    t: number[];
    p: number[];
    satterthwaiteDf: number[];
    anova: { term: string; F: number; numDF: number; denDF: number; p: number }[];
    multi: { L: number[][]; F: number; numDF: number; denDF: number; Fscaling: number; p: number } | null;
  };
}

const fixtures: KRFixture[] = JSON.parse(readFileSync(join(__dirname, 'fixtures', 'kr', 'kr_reference.json'), 'utf8'));
const rel = (a: number, b: number) => Math.abs(a - b) / Math.max(Math.abs(b), 1e-12);
const fits = new Map<string, LmerFit>();
const fitOf = (fx: KRFixture) => {
  let f = fits.get(fx.name);
  if (!f) {
    f = lmer(fx.formula, fx.data, { contrasts: fx.contrasts, levels: fx.levels, optimizer: { method: 'bfgs' } });
    fits.set(fx.name, f);
  }
  return f;
};
const asMatrix = (m: number[][] | number[] | number): number[][] => (typeof m === 'number' ? [[m]] : Array.isArray(m[0]) ? (m as number[][]) : (m as number[]).map((v) => [v]));

describe.each(fixtures.map((f) => [f.name, f] as const))('Kenward–Roger: %s', (_name, fx) => {
  const e = fx.expected;

  it('adjusted covariance matrix (pbkrtest::vcovAdj)', () => {
    const adj = krAdjust(fitOf(fx));
    const Va = asMatrix(e.vcovAdj);
    // Off-diagonal elements relative to sqrt(V_ii V_jj): a small covariance is compared on the scale of the variances.
    Va.forEach((row, i) =>
      row.forEach((v, j) => {
        const mine = adj.vcovAdj[i][j];
        expect(Math.abs(mine - v) / Math.sqrt(Va[i][i] * Va[j][j]), `[${i},${j}] ${mine} vs ${v}`).toBeLessThan(1e-3);
      }),
    );
    // The adjustment only ever inflates: Φ_A − Φ is positive semi-definite in these designs.
    adj.vcovAdj.forEach((row, i) => expect(row[i]).toBeGreaterThanOrEqual(adj.vcov[i][i] * (1 - 1e-9)));
  });

  it('t tests of the coefficients (lmerTest, ddf = "Kenward-Roger")', () => {
    const tab = coefTableKR(fitOf(fx));
    expect(tab.map((r) => r.name)).toEqual(e.names);
    tab.forEach((r, i) => {
      expect(rel(r.se, e.se[i]), `${r.name} SE ${r.se} vs ${e.se[i]}`).toBeLessThan(1e-3);
      expect(rel(r.df, e.df[i]), `${r.name} df ${r.df} vs ${e.df[i]}`).toBeLessThan(2e-3);
      expect(Math.abs(r.t - e.t[i]) / Math.max(1, Math.abs(e.t[i])), `${r.name} t`).toBeLessThan(1e-3);
      expect(Math.abs(r.p - e.p[i]), `${r.name} p`).toBeLessThan(1e-3 * Math.max(e.p[i], 1e-3));
    });
  });

  it('F tests of the terms (lmerTest anova, ddf = "Kenward-Roger")', () => {
    const tab = anovaTermsKR(fitOf(fx));
    expect(tab.map((r) => r.term)).toEqual(e.anova.map((r) => r.term));
    tab.forEach((r, i) => {
      const x = e.anova[i];
      expect(r.numDF).toBe(x.numDF);
      expect(rel(r.denDF, x.denDF), `${r.term} denDF ${r.denDF} vs ${x.denDF}`).toBeLessThan(2e-3);
      expect(rel(r.F, x.F), `${r.term} F ${r.F} vs ${x.F}`).toBeLessThan(1e-3);
      expect(Math.abs(r.p - x.p), `${r.term} p`).toBeLessThan(1e-3 * Math.max(x.p, 1e-3));
    });
  });

  it.runIf(fx.expected.multi)('multi-df test (pbkrtest::KRmodcomp)', () => {
    const m = e.multi!;
    const r = krTest(fitOf(fx), asMatrix(m.L));
    expect(r.numDF).toBe(m.numDF);
    expect(rel(r.denDF, m.denDF)).toBeLessThan(2e-3);
    expect(rel(r.Fscaling, m.Fscaling)).toBeLessThan(1e-3);
    expect(rel(r.F, m.F)).toBeLessThan(1e-3);
  });
});

describe('Kenward–Roger: properties', () => {
  const fx = fixtures.find((f) => f.name === 'sites_unbalanced')!;
  it('a single contrast has F scaling 1 and the same df as the 1-row F test', () => {
    const fit = fitOf(fx);
    const L = [0, 1];
    const t1 = krContrast(fit, L);
    const f1 = krTest(fit, [L]);
    expect(Math.abs(f1.Fscaling - 1)).toBeLessThan(1e-8);
    expect(rel(f1.denDF, t1.df)).toBeLessThan(1e-8);
    expect(rel(f1.F, t1.t * t1.t)).toBeLessThan(1e-8);
  });
  it('differs from Satterthwaite in a small unbalanced design, as in R', () => {
    const fit = fitOf(fx);
    const kr = coefTableKR(fit)[1];
    const sat = coefTable(fit)[1];
    expect(rel(sat.df, fx.expected.satterthwaiteDf[1])).toBeLessThan(5e-3);
    expect(kr.df - sat.df).toBeGreaterThan(1);
    expect(kr.se).toBeGreaterThan(sat.se);
  });
  it('refits an ML fit with REML first, as pbkrtest does', () => {
    const ml = lmer(fx.formula, fx.data, { contrasts: fx.contrasts, levels: fx.levels, REML: false });
    const a = coefTableKR(ml)[1];
    const b = coefTableKR(fitOf(fx))[1];
    expect(rel(a.df, b.df)).toBeLessThan(1e-3);
    expect(rel(a.se, b.se)).toBeLessThan(1e-3);
  });
});

describe('Kenward–Roger at given variance parameters', () => {
  it('gives K − 1 df for a within-participant effect in a balanced design, whatever the variances', async () => {
    const { buildDesign } = await import('../design');
    const { LmerModel } = await import('../fit');
    const { krAdjustAt, krDf } = await import('../kenwardroger');
    const K = 7;
    const data = { y: [] as number[], c: [] as number[], g: [] as string[] };
    for (let k = 0; k < K; k++) for (let i = 0; i < 12; i++) {
      data.y.push(0);
      data.c.push(i % 2 ? 0.5 : -0.5);
      data.g.push(`g${k}`);
    }
    const m = LmerModel.fromDesign(buildDesign('y ~ c + (1 + c | g)', data), true);
    for (const theta of [[0.6, 0, 0.4], [1.2, 0.3, 0.1], [0.5, 0, 2]]) {
      const df = krDf(krAdjustAt(m, theta, 1), [0, 1]);
      expect(Math.abs(df - (K - 1))).toBeLessThan(1e-6);
    }
  });
});
