/** EMMs, pairwise contrasts and multiplicity adjustments against R's emmeans 1.x with lmer.df = "satterthwaite"
 * (fixture written by an R script: unbalanced 3 × 2 design with a covariate, y ~ cond * grp + x + (1 | subj)). */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { lmer } from '../fit';
import { adjustP, emmeans, pairwise, ptukey, qtukey, referenceGrid, type Adjust } from '../emmeans';

const fx = JSON.parse(readFileSync(join(__dirname, 'fixtures', 'estimates', 'emmeans.json'), 'utf8'));
const rel = (a: number, b: number) => Math.abs(a - b) / Math.max(Math.abs(b), 1e-12);

describe('studentized range', () => {
  it('ptukey matches R', () => {
    fx.ptukey.q.forEach((q: number, i: number) => {
      expect(Math.abs(ptukey(q, fx.ptukey.k[i], fx.ptukey.df[i]) - fx.ptukey.p[i])).toBeLessThan(2e-6);
    });
  });
  it('qtukey matches R', () => {
    fx.qtukey.k.forEach((k: number, i: number) => {
      expect(rel(qtukey(0.95, k, fx.qtukey.df[i]), fx.qtukey.q[i])).toBeLessThan(1e-5);
    });
  });
  it('Holm, Bonferroni and Sidak as p.adjust', () => {
    const p = [0.01, 0.04, 0.03];
    expect(adjustP(p, 'holm')).toEqual([0.03, 0.06, 0.06].map((v, i) => (i === 0 ? 0.03 : v)));
    expect(adjustP(p, 'bonferroni')[1]).toBeCloseTo(0.12, 12);
    expect(adjustP(p, 'sidak')[0]).toBeCloseTo(1 - 0.99 ** 3, 12);
  });
});

describe('emmeans for y ~ cond * grp + x + (1 | subj)', () => {
  const fit = lmer(fx.formula, fx.data);
  it('reference grid has the model columns', () => {
    const g = referenceGrid(fx.formula, fx.data);
    expect(g.factors).toEqual(['cond', 'grp']);
    expect(g.cells.length).toBe(6);
    expect(g.cells[0].x.length).toBe(fit.coefNames.length);
  });
  const emm = emmeans(fit, fx.data, ['cond']);
  it('EMMs averaged over grp, covariate at its mean', () => {
    emm.forEach((e, i) => {
      expect(rel(e.estimate, fx.emm.estimate[i])).toBeLessThan(1e-6);
      expect(rel(e.se, fx.emm.se[i])).toBeLessThan(1e-4);
      expect(rel(e.df, fx.emm.df[i])).toBeLessThan(2e-3);
    });
  });
  for (const adj of ['none', 'bonferroni', 'holm', 'sidak', 'tukey'] as Adjust[]) {
    it(`pairwise contrasts, adjust = ${adj}`, () => {
      const pr = pairwise(fit, emm, ['cond'], adj);
      const ref = fx[`pairs_${adj}`];
      pr.forEach((r, i) => {
        expect(r.label.replace(' − ', ' - ')).toBe(ref.contrast[i]);
        expect(rel(r.estimate, ref.estimate[i])).toBeLessThan(1e-6);
        expect(rel(r.se, ref.se[i])).toBeLessThan(1e-4);
        expect(Math.abs(r.pAdjusted - ref.p[i])).toBeLessThan(2e-4);
        expect(rel(r.lower, ref.lower[i])).toBeLessThan(1e-3);
        expect(rel(r.upper, ref.upper[i])).toBeLessThan(1e-3);
      });
    });
  }
  it('EMMs and Tukey contrasts within each group (cond | grp)', () => {
    const eb = emmeans(fit, fx.data, ['cond'], {}, ['grp']);
    // emmeans orders cond fastest within grp.
    eb.forEach((e) => {
      const i = fx.emm_by.cond.findIndex((c: string, j: number) => c === e.levels.cond && fx.emm_by.grp[j] === e.levels.grp);
      expect(rel(e.estimate, fx.emm_by.estimate[i])).toBeLessThan(1e-6);
    });
    const pr = pairwise(fit, eb, ['cond'], 'tukey', 0.95, ['grp']);
    pr.forEach((r) => {
      const i = fx.pairs_by.contrast.findIndex((c: string, j: number) => c === r.label.replace(' − ', ' - ') && fx.pairs_by.grp[j] === r.by.grp);
      expect(i).toBeGreaterThanOrEqual(0);
      expect(rel(r.estimate, fx.pairs_by.estimate[i])).toBeLessThan(1e-6);
      expect(Math.abs(r.pAdjusted - fx.pairs_by.p[i])).toBeLessThan(2e-4);
    });
  });
});
