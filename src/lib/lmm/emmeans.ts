/**
 * Estimated marginal means and contrasts for fitted mixed models, as R's emmeans computes them for lmer fits:
 *  - the reference grid crosses every level of every factor in the fixed effects, with numeric predictors at their
 *    mean; the EMM of a level averages the grid's predictions over the other factors with equal weights;
 *  - standard errors from vcov(β); degrees of freedom by Satterthwaite's method (as emmeans with
 *    lmer.df = "satterthwaite", the default used by pymer4);
 *  - multiplicity adjustments: none, Bonferroni, Holm, Šidák and Tukey (studentized range, via ptukey()).
 */
import { buildDesign, type Data, type DesignOptions } from './design';
import type { LmerFit } from './fit';
import { parseFormula } from './formula';
import { contest1D } from './inference';
import { qT2, pT2 } from './distributions';
import { dnorm, logGamma, pnorm } from './normaldist';

export type Adjust = 'none' | 'bonferroni' | 'holm' | 'sidak' | 'tukey';

/* ---------- Studentized range ---------- */

/** Simpson's rule on [a, b] with n (even) intervals. */
function simpson(f: (x: number) => number, a: number, b: number, n: number): number {
  const h = (b - a) / n;
  let s = f(a) + f(b);
  for (let i = 1; i < n; i++) s += (i % 2 ? 4 : 2) * f(a + i * h);
  return (s * h) / 3;
}

/** P(range of k standard normals < w). */
function prangeNormal(w: number, k: number): number {
  if (w <= 0) return 0;
  const f = (z: number) => dnorm(z) * Math.pow(Math.max(0, pnorm(z) - pnorm(z - w)), k - 1);
  return Math.min(1, k * simpson(f, -8.5, 8.5 + w, 340));
}

/**
 * Distribution function of the studentized range: P(Q < q) for `k` means and `df` degrees of freedom (R's ptukey with
 * nranges = 1). Numerical integration over the distribution of s = √(χ²_df / df).
 */
export function ptukey(q: number, k: number, df: number): number {
  if (q <= 0) return 0;
  if (!Number.isFinite(df) || df > 5000) return prangeNormal(q, k);
  const logC = (df / 2) * Math.log(df) - logGamma(df / 2) - (df / 2 - 1) * Math.log(2);
  const dens = (s: number) => (s <= 0 ? 0 : Math.exp(logC + (df - 1) * Math.log(s) - (df * s * s) / 2));
  const sd = 1 / Math.sqrt(2 * df);
  const lo = Math.max(0, 1 - 12 * sd);
  const hi = Math.sqrt((df + 12 * Math.sqrt(2 * df) + 60) / df);
  return Math.min(1, simpson((s) => dens(s) * prangeNormal(q * s, k), lo, hi, 240));
}

/** Quantile of the studentized range (secant iterations on ptukey). */
export function qtukey(p: number, k: number, df: number): number {
  let x0 = 3;
  let x1 = 4;
  let f0 = ptukey(x0, k, df) - p;
  let f1 = ptukey(x1, k, df) - p;
  for (let i = 0; i < 30 && Math.abs(f1) > 1e-9; i++) {
    const x2 = Math.max(0.01, x1 - (f1 * (x1 - x0)) / (f1 - f0));
    x0 = x1;
    f0 = f1;
    x1 = x2;
    f1 = ptukey(x1, k, df) - p;
  }
  return x1;
}

/* ---------- p-value adjustment ---------- */

/**
 * Adjusted p-values for a family of tests. For Tukey, pass the t ratios, their df and the number of means compared
 * (emmeans: p = 1 − ptukey(√2 |t|, k, df)).
 */
export function adjustP(p: number[], method: Adjust, tukey?: { t: number[]; df: number[]; k: number }): number[] {
  const m = p.length;
  if (method === 'none') return [...p];
  if (method === 'bonferroni') return p.map((v) => Math.min(1, v * m));
  if (method === 'sidak') return p.map((v) => 1 - Math.pow(1 - v, m));
  if (method === 'holm') {
    const order = p.map((v, i) => [v, i] as const).sort((a, b) => a[0] - b[0]);
    const out = new Array(m).fill(0);
    let run = 0;
    order.forEach(([v, i], r) => {
      run = Math.max(run, Math.min(1, (m - r) * v));
      out[i] = run;
    });
    return out;
  }
  if (!tukey) throw new Error('Tukey adjustment needs the t ratios, df and number of means');
  return tukey.t.map((t, i) => 1 - ptukey(Math.SQRT2 * Math.abs(t), tukey.k, tukey.df[i]));
}

/** Two-sided critical value for adjusted confidence intervals of a family of `m` contrasts among `k` means. */
export function criticalValue(method: Adjust, level: number, df: number, m: number, k: number): number {
  const a = 1 - level;
  if (method === 'none') return qT2(a, df);
  if (method === 'bonferroni' || method === 'holm') return qT2(a / m, df); // emmeans uses Bonferroni intervals for Holm
  if (method === 'sidak') return qT2(1 - Math.pow(1 - a, 1 / m), df);
  return qtukey(level, k, df) / Math.SQRT2;
}

/* ---------- Reference grid and EMMs ---------- */

export interface GridCell {
  /** Factor levels of this cell. */
  levels: Record<string, string>;
  /** Row of the fixed-effects model matrix for this cell. */
  x: number[];
}

/** Factor levels as buildDesign orders them: given levels, or sorted distinct values. */
function factorLevels(data: Data, v: string, options: DesignOptions): string[] {
  if (options.levels?.[v]) return options.levels[v];
  const vals = new Set<string>();
  for (let i = 0; i < data[v].length; i++) {
    const x = data[v][i];
    if (x !== null && x !== undefined) vals.add(String(x));
  }
  return [...vals].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
}

/** The reference grid of a model's fixed effects: every combination of factor levels, numeric predictors at their mean. */
export function referenceGrid(formula: string, data: Data, options: DesignOptions = {}): { factors: string[]; cells: GridCell[] } {
  const f = parseFormula(formula);
  const fixedVars = [...new Set(f.fixed.terms.flat())];
  const factors: string[] = [];
  const means: Record<string, number> = {};
  const levels: Record<string, string[]> = {};
  for (const v of fixedVars) {
    const col = data[v];
    const isFactor = options.levels?.[v] !== undefined || typeof col[0] === 'string';
    if (isFactor) {
      factors.push(v);
      levels[v] = factorLevels(data, v, options);
    } else {
      let s = 0;
      let n = 0;
      for (let i = 0; i < col.length; i++) if (typeof col[i] === 'number' && Number.isFinite(col[i] as number)) (s += col[i] as number), n++;
      means[v] = s / n;
    }
  }
  // All combinations, first factor varying fastest (as emmeans' grid).
  let combos: Record<string, string>[] = [{}];
  for (const v of factors) combos = levels[v].flatMap((l) => combos.map((c) => ({ ...c, [v]: l })));
  const grid: Data = { [f.response]: combos.map(() => 0) };
  for (const v of factors) grid[v] = combos.map((c) => c[v]);
  for (const v of Object.keys(means)) grid[v] = combos.map(() => means[v]);
  const variables = f.variables.filter((v) => v === f.response || fixedVars.includes(v));
  const design = buildDesign({ ...f, random: [], variables }, grid, { ...options, levels: { ...options.levels, ...levels } });
  const p = design.X.cols;
  const cells = combos.map((c, i) => ({ levels: c, x: Array.from(design.X.data.subarray(i * p, (i + 1) * p)) }));
  return { factors, cells };
}

export interface EmmRow {
  /** Levels that define the row, e.g. { cond: 'B' } or { cond: 'B', group: 'old' }. */
  levels: Record<string, string>;
  /** The linear combination of β. */
  L: number[];
  estimate: number;
  se: number;
  df: number;
}

/**
 * Estimated marginal means of `specs` (one or more factors), optionally separately for each level of `by`. The fit
 * must have been fitted with the same formula, data and options.
 */
export function emmeans(fit: LmerFit, data: Data, specs: string[], options: DesignOptions = {}, by: string[] = []): EmmRow[] {
  const { cells } = referenceGrid(fit.formula, data, options);
  const keys = [...by, ...specs];
  const groups = new Map<string, { levels: Record<string, string>; xs: number[][] }>();
  for (const c of cells) {
    const lv = Object.fromEntries(keys.map((k) => [k, c.levels[k]]));
    const key = keys.map((k) => c.levels[k]).join('\u0000');
    if (!groups.has(key)) groups.set(key, { levels: lv, xs: [] });
    groups.get(key)!.xs.push(c.x);
  }
  return [...groups.values()].map(({ levels, xs }) => {
    const L = xs[0].map((_, j) => xs.reduce((s, x) => s + x[j], 0) / xs.length);
    const c = contest1D(fit, L);
    return { levels, L, estimate: c.estimate, se: c.se, df: c.df };
  });
}

export interface ContrastRow {
  label: string;
  /** Levels of the `by` factors this contrast belongs to. */
  by: Record<string, string>;
  L: number[];
  estimate: number;
  se: number;
  df: number;
  t: number;
  p: number;
  pAdjusted: number;
  lower: number;
  upper: number;
}

/**
 * All pairwise differences between EMMs (first minus second, in level order, as emmeans' "pairwise"), adjusted
 * within each `by` group.
 */
export function pairwise(fit: LmerFit, emms: EmmRow[], specs: string[], adjust: Adjust = 'tukey', level = 0.95, by: string[] = []): ContrastRow[] {
  const groups = new Map<string, EmmRow[]>();
  for (const e of emms) {
    const key = by.map((b) => e.levels[b]).join('\u0000');
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(e);
  }
  const out: ContrastRow[] = [];
  for (const rows of groups.values()) {
    const fam: Omit<ContrastRow, 'pAdjusted' | 'lower' | 'upper'>[] = [];
    for (let i = 0; i < rows.length; i++)
      for (let j = i + 1; j < rows.length; j++) {
        const L = rows[i].L.map((v, k) => v - rows[j].L[k]);
        const c = contest1D(fit, L);
        const name = (r: EmmRow) => specs.map((s) => r.levels[s]).join(' ');
        fam.push({
          label: `${name(rows[i])} − ${name(rows[j])}`,
          by: Object.fromEntries(by.map((b) => [b, rows[i].levels[b]])),
          L,
          estimate: c.estimate,
          se: c.se,
          df: c.df,
          t: c.t,
          p: pT2(c.t, c.df),
        });
      }
    const k = rows.length;
    const padj = adjustP(
      fam.map((r) => r.p),
      adjust,
      { t: fam.map((r) => r.t), df: fam.map((r) => r.df), k },
    );
    fam.forEach((r, i) => {
      const crit = criticalValue(adjust, level, r.df, fam.length, k);
      out.push({ ...r, pAdjusted: padj[i], lower: r.estimate - crit * r.se, upper: r.estimate + crit * r.se });
    });
  }
  return out;
}
