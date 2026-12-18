/**
 * The browser fitter against lme4/lmerTest on the same data (fixtures made by data/scripts/make_lmm_fixtures.R).
 * Tolerances: the optimum of the criterion to 1e-4 (absolute); fixed effects, standard errors and standard
 * deviations to 1e-3 relative (both optimizers stop within ~1e-6 of the optimum, which moves estimates slightly
 * more in flat directions); conditional modes to 1e-2 relative to their spread.
 */
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { lmer, type LmerFit } from '../fit';
import type { ContrastSpec } from '../design';
import { anovaTerms, coefTable } from '../inference';

interface Fixture {
  name: string;
  note: string;
  formula: string;
  REML: boolean;
  contrasts: Record<string, ContrastSpec>;
  levels: Record<string, string[]>;
  data: Record<string, (number | string | null)[]>;
  expected: {
    nobs: number;
    ngrps: Record<string, number>;
    fixef: { names: string[]; estimate: number[]; se: number[]; df: number[] | null; t: number[] };
    sigma: number;
    varcorr: { group: string; names: string[] | string; sd: number[] | number; corr: number[][] | number }[];
    ranef: { group: string; levels: string[]; names: string[] | string; values: number[][] }[];
    objective: number;
    logLik: number;
    AIC: number;
    BIC: number;
    singular: boolean;
    anova: { term: string; F: number; numDF: number; denDF: number }[] | null;
  };
}

const dir = join(__dirname, 'fixtures');
export const fixtures: Fixture[] = readdirSync(dir)
  .filter((f) => f.endsWith('.json'))
  .map((f) => JSON.parse(readFileSync(join(dir, f), 'utf8')));

const arr = <T>(x: T | T[]): T[] => (Array.isArray(x) ? x : [x]);
const rel = (a: number, b: number, scale = Math.abs(b)) => Math.abs(a - b) / Math.max(scale, 1e-8);

/** lme4 names duplicate groups 'g', 'g.1' in its own term order; match on group base name and effect names. */
function findTerm<T extends { group: string; names: string[] }>(terms: T[], group: string, names: string[]): T | undefined {
  const base = group.replace(/\.\d+$/, '');
  return terms.find((t) => t.group === base && t.names.join('|') === names.join('|'));
}

const fits = new Map<string, LmerFit>();
function fitOf(fx: Fixture): LmerFit {
  if (!fits.has(fx.name)) fits.set(fx.name, lmer(fx.formula, fx.data, { REML: fx.REML, contrasts: fx.contrasts, levels: fx.levels }));
  return fits.get(fx.name)!;
}

describe.each(fixtures.map((f) => [f.name, f] as const))('%s', (_name, fx) => {
  const e = fx.expected;

  it('reaches the same optimum', () => {
    const fit = fitOf(fx);
    expect(fit.nobs).toBe(e.nobs);
    expect(fit.ngrps).toEqual(e.ngrps);
    expect(fit.objective).toBeLessThan(e.objective + 1e-4);
    expect(Math.abs(fit.objective - e.objective)).toBeLessThan(1e-4);
    expect(Math.abs(fit.logLik - e.logLik)).toBeLessThan(1e-4);
    expect(Math.abs(fit.AIC - e.AIC)).toBeLessThan(1e-4);
    expect(Math.abs(fit.BIC - e.BIC)).toBeLessThan(1e-4);
    expect(fit.singular).toBe(e.singular);
  });

  it('reaches the same optimum with the quasi-Newton optimizer', () => {
    const fit = lmer(fx.formula, fx.data, { REML: fx.REML, contrasts: fx.contrasts, levels: fx.levels, optimizer: { method: 'bfgs' } });
    expect(Math.abs(fit.objective - e.objective)).toBeLessThan(1e-6);
    expect(fit.singular).toBe(e.singular);
  });

  it('matches fixed effects and standard errors', () => {
    const fit = fitOf(fx);
    expect(fit.coefNames).toEqual(e.fixef.names);
    const scale = Math.max(...e.fixef.se);
    e.fixef.estimate.forEach((b, i) => expect(Math.abs(fit.beta[i] - b) / scale).toBeLessThan(1e-3));
    e.fixef.se.forEach((s, i) => expect(rel(fit.se[i], s)).toBeLessThan(1e-3));
    expect(rel(fit.sigma, e.sigma)).toBeLessThan(1e-4);
  });

  it('matches variance components', () => {
    const fit = fitOf(fx);
    expect(fit.varcorr.length).toBe(e.varcorr.length);
    for (const ev of e.varcorr) {
      const names = arr(ev.names);
      const t = findTerm(fit.varcorr, ev.group, names);
      expect(t, `${ev.group}: ${names.join(', ')}`).toBeDefined();
      const sds = arr(ev.sd);
      // Absolute tolerance relative to the residual SD, so that a variance near zero is compared sensibly.
      sds.forEach((s, i) => expect(Math.abs(t!.sd[i] - s) / e.sigma).toBeLessThan(2e-3));
      if (names.length > 1 && !e.singular) {
        const corr = ev.corr as number[][];
        corr.forEach((row, i) => row.forEach((c, j) => expect(Math.abs(t!.corr[i][j] - c)).toBeLessThan(5e-3)));
      }
    }
  });

  it('matches conditional modes', () => {
    const fit = fitOf(fx);
    for (const er of e.ranef) {
      const names = arr(er.names);
      const t = fit.ranef.find((r) => r.group === er.group && r.names.join('|') === names.join('|'))!;
      expect(t).toBeDefined();
      const index = new Map(t.levels.map((l, i) => [l, i]));
      names.forEach((_, j) => {
        const col = er.values.map((row) => row[j]);
        const spread = Math.max(...col.map(Math.abs), e.sigma * 1e-3);
        er.levels.forEach((l, i) => {
          const mine = t.values[index.get(l)!][j];
          expect(Math.abs(mine - er.values[i][j]) / spread, `${er.group} ${l} ${names[j]}`).toBeLessThan(1e-2);
        });
      });
    }
  });
});

describe('speed', () => {
  it('reports fitting time and evaluations per fixture', () => {
    const rows = fixtures.map((fx) => {
      const t0 = performance.now();
      const fit = lmer(fx.formula, fx.data, { REML: fx.REML, contrasts: fx.contrasts, levels: fx.levels });
      return `${fx.name.padEnd(22)} n=${String(fit.nobs).padStart(5)} θ=${String(fit.theta.length).padStart(2)} evals=${String(fit.evals).padStart(5)} ${(performance.now() - t0).toFixed(0).padStart(5)} ms`;
    });
    console.log(rows.join('\n'));
  });
});

describe('Satterthwaite degrees of freedom and F tests (lmerTest)', () => {
  const withDf = fixtures.filter((f) => f.expected.fixef.df);
  it.each(withDf.map((f) => [f.name, f] as const))('%s: t tests', (_n, fx) => {
    const tab = coefTable(fitOf(fx));
    fx.expected.fixef.df!.forEach((df, i) => {
      expect(rel(tab[i].df, df), `${tab[i].name}: ${tab[i].df} vs ${df}`).toBeLessThan(5e-3);
      expect(Math.abs(tab[i].t - fx.expected.fixef.t[i]) / Math.max(1, Math.abs(fx.expected.fixef.t[i]))).toBeLessThan(2e-3);
    });
  });
  const withAnova = fixtures.filter((f) => f.expected.anova);
  it.each(withAnova.map((f) => [f.name, f] as const))('%s: F tests', (_n, fx) => {
    const rows = anovaTerms(fitOf(fx));
    for (const ea of fx.expected.anova!) {
      const r = rows.find((x) => x.term === ea.term)!;
      expect(r, ea.term).toBeDefined();
      expect(r.numDF).toBe(ea.numDF);
      expect(rel(r.F, ea.F)).toBeLessThan(2e-3);
      expect(rel(r.denDF, ea.denDF), `${ea.term}: ${r.denDF} vs ${ea.denDF}`).toBeLessThan(5e-3);
    }
  });
});
