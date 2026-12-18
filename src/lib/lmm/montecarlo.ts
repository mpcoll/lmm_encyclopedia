/**
 * Monte Carlo experiments for the simulation arenas: simulate many datasets from one stated data-generating process,
 * analyse each one with several methods, and summarize how often each method rejects H0, how biased its estimate
 * is, and whether its confidence intervals cover the truth.
 *
 * Everything here is plain data in, plain data out, so it runs unchanged in a Web Worker (mc.worker.ts) or in the
 * tests. The design (who sees which item in which condition) is built once; each replicate only draws new random
 * effects and residuals, so the model matrices are reused across replicates.
 *
 * The data-generating process is the standard one for a two-condition experiment with participants and items:
 *
 *   y = β0 + S0[s] + I0[i] + (β1 + S1[s] + I1[i]) · c + ε,   c = −0.5 / +0.5,
 *   (S0, S1) ~ N(0, Σ_subj),  (I0, I1) ~ N(0, Σ_item),  ε ~ N(0, σ²).
 */
import { buildDesign, type Data } from './design';
import { LmerModel, type LmerFit } from './fit';
import { coefTable, lrt } from './inference';
import { pNormUpper, pT2, qT2 } from './distributions';
import { mulberry32, normal } from './random';

export type ConditionLayout =
  /** Each participant sees each item in one condition, counterbalanced: condition varies within participants and within items. */
  | 'within'
  /** Each participant is in one condition; every item appears in both. */
  | 'between-subjects'
  /** Each item belongs to one condition; every participant sees both (Clark's language-as-fixed-effect design). */
  | 'between-items';

export interface RandomSpec {
  /** SD of the random intercepts. */
  int: number;
  /** SD of the random condition slopes. */
  slope: number;
  /** Correlation between intercepts and slopes. */
  cor: number;
}

export interface SimSpec {
  nSubj: number;
  /** Number of items; 0 for a design without items (trials are then exchangeable repetitions). */
  nItem: number;
  /** Repetitions of each participant × item pair (or, without items, trials per participant and condition). */
  reps: number;
  layout: ConditionLayout;
  /** Intercept and condition effect (difference between conditions). */
  beta: [number, number];
  subj: RandomSpec;
  item: RandomSpec;
  sigma: number;
}

export type Analysis =
  | {
      id: string;
      label: string;
      kind: 'lmer';
      /** Formula with response `y`, predictor `c` (−0.5/+0.5) and groups `subj` and `item`. */
      formula: string;
      /** How the t statistic of `c` is turned into a p-value. Default Satterthwaite. */
      df?: 'satterthwaite' | 'wald';
      REML?: boolean;
    }
  /** Ordinary regression of y on c, treating every trial as independent. */
  | { id: string; label: string; kind: 'lm' }
  /** Average to one value per participant (F1) or per item (F2) and condition, then a t test. */
  | { id: string; label: string; kind: 'aggregate'; by: 'subj' | 'item' }
  /**
   * Backward selection of the random effects (Matuschek et al., 2017): start from the first formula, move to the
   * next (simpler, nested) one while a REML likelihood-ratio test of the difference has p ≥ alpha, then test c in
   * the model reached. A model that does not converge also counts as a reason to move on.
   */
  | {
      id: string;
      label: string;
      kind: 'select';
      /** Formulas from the most to the least complex, each nested in the previous one, with the same fixed effects. */
      formulas: string[];
      /** Short names of the formulas, for reporting which one was chosen. */
      names?: string[];
      /** Keep the more complex model when the LRT has p < alpha. Default 0.2. */
      alpha?: number;
      df?: 'satterthwaite' | 'wald';
    };

export interface RepResult {
  estimate: number;
  se: number;
  df: number;
  p: number;
  lo: number;
  hi: number;
  singular: boolean;
  failed: boolean;
  /** For 'select' analyses: the index of the formula chosen. */
  choice?: number;
}

export interface AnalysisSummary {
  id: string;
  label: string;
  /** Replicates analysed (failed ones excluded). */
  n: number;
  failed: number;
  /** Proportion of p < alpha: the false-positive rate if the true effect is 0, power otherwise. */
  rejectRate: number;
  /** Monte Carlo standard error of rejectRate. */
  rejectSE: number;
  meanEstimate: number;
  bias: number;
  /** SD of the estimates across replicates: the true standard error. */
  sdEstimate: number;
  /** Average reported standard error. */
  meanSE: number;
  /** Proportion of 95% confidence intervals that contain the true effect. */
  coverage: number;
  singularRate: number;
  /** For 'select' analyses: proportion of replicates ending at each formula. */
  choiceRates?: number[];
}

/** Variable names used by the simulated data and the analyses' formulas. */
export const SIM_VARS = { y: 'y', c: 'c', subj: 'subj', item: 'item' } as const;

export interface SimLayout {
  n: number;
  subj: Int32Array;
  item: Int32Array;
  c: Float64Array;
}

/** Who sees what: the row layout of the design, without the outcome. */
export function simLayout(spec: SimSpec): SimLayout {
  const rows: [number, number, number][] = [];
  const nItem = spec.nItem;
  if (nItem > 0) {
    for (let s = 0; s < spec.nSubj; s++)
      for (let i = 0; i < nItem; i++) {
        const cond =
          spec.layout === 'within' ? (s + i) % 2 : spec.layout === 'between-subjects' ? s % 2 : i % 2;
        for (let r = 0; r < spec.reps; r++) rows.push([s, i, cond]);
      }
  } else {
    for (let s = 0; s < spec.nSubj; s++) {
      if (spec.layout === 'between-subjects') for (let r = 0; r < 2 * spec.reps; r++) rows.push([s, -1, s % 2]);
      else for (let cond = 0; cond < 2; cond++) for (let r = 0; r < spec.reps; r++) rows.push([s, -1, cond]);
    }
  }
  return {
    n: rows.length,
    subj: Int32Array.from(rows, (r) => r[0]),
    item: Int32Array.from(rows, (r) => r[1]),
    c: Float64Array.from(rows, (r) => (r[2] === 0 ? -0.5 : 0.5)),
  };
}

const pad = (k: number, n: number) => String(k + 1).padStart(String(n).length, '0');

/** The layout as a data table (outcome filled with zeros), with the variable names the formulas use. */
export function layoutData(spec: SimSpec, lay: SimLayout, y?: ArrayLike<number>): Data {
  const data: Data = {
    y: y ? Array.from(y) : new Array(lay.n).fill(0),
    c: Array.from(lay.c),
    subj: Array.from(lay.subj, (s) => `s${pad(s, spec.nSubj)}`),
  };
  if (spec.nItem > 0) data.item = Array.from(lay.item, (i) => `i${pad(i, spec.nItem)}`);
  return data;
}

/** Hash a replicate number into a generator seed, so consecutive replicates start far apart in the generator. */
function scrambleSeed(seed: number): number {
  let h = Math.imul((seed >>> 0) ^ 0x9e3779b9, 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return (h ^ (h >>> 16)) >>> 0;
}

/** Draw a pair (intercept, slope) with the given SDs and correlation. */
function drawPair(z: () => number, r: RandomSpec): [number, number] {
  const a = z();
  const b = z();
  const rho = Math.max(-1, Math.min(1, r.cor));
  return [r.int * a, r.slope * (rho * a + Math.sqrt(1 - rho * rho) * b)];
}

/** Simulate one outcome vector for the layout. */
export function simulateY(spec: SimSpec, lay: SimLayout, seed: number): Float64Array {
  const z = normal(mulberry32(scrambleSeed(seed)));
  const S = Array.from({ length: spec.nSubj }, () => drawPair(z, spec.subj));
  const I = Array.from({ length: Math.max(spec.nItem, 0) }, () => drawPair(z, spec.item));
  const y = new Float64Array(lay.n);
  for (let r = 0; r < lay.n; r++) {
    const s = S[lay.subj[r]];
    const i = lay.item[r] >= 0 ? I[lay.item[r]] : [0, 0];
    const c = lay.c[r];
    y[r] = spec.beta[0] + s[0] + i[0] + (spec.beta[1] + s[1] + i[1]) * c + spec.sigma * z();
  }
  return y;
}

const fail: RepResult = { estimate: NaN, se: NaN, df: NaN, p: NaN, lo: NaN, hi: NaN, singular: false, failed: true };

function tResult(estimate: number, se: number, df: number): RepResult {
  if (!(se > 0) || !Number.isFinite(estimate)) return fail;
  const t = estimate / se;
  const inf = !Number.isFinite(df);
  const p = inf ? 2 * pNormUpper(Math.abs(t)) : pT2(t, df);
  const q = inf ? 1.959963984540054 : qT2(0.05, df);
  return { estimate, se, df, p, lo: estimate - q * se, hi: estimate + q * se, singular: false, failed: false };
}

/** OLS of y on (1, c). */
function olsSlope(c: ArrayLike<number>, y: ArrayLike<number>): RepResult {
  const n = y.length;
  let mc = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mc += c[i];
    my += y[i];
  }
  mc /= n;
  my /= n;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    sxx += (c[i] - mc) ** 2;
    sxy += (c[i] - mc) * (y[i] - my);
  }
  const b = sxy / sxx;
  const a = my - b * mc;
  let rss = 0;
  for (let i = 0; i < n; i++) rss += (y[i] - a - b * c[i]) ** 2;
  return tResult(b, Math.sqrt(rss / (n - 2) / sxx), n - 2);
}

/** F1 / F2: cell means per unit and condition, then a paired or a two-sample t test. */
function aggregateTest(unit: Int32Array, nUnits: number, c: Float64Array, y: Float64Array): RepResult {
  const sum = new Float64Array(nUnits * 2);
  const cnt = new Float64Array(nUnits * 2);
  for (let r = 0; r < y.length; r++) {
    if (unit[r] < 0) continue;
    const k = unit[r] * 2 + (c[r] > 0 ? 1 : 0);
    sum[k] += y[r];
    cnt[k]++;
  }
  const both: number[] = [];
  const onlyA: number[] = [];
  const onlyB: number[] = [];
  for (let u = 0; u < nUnits; u++) {
    const a = cnt[2 * u] > 0 ? sum[2 * u] / cnt[2 * u] : NaN;
    const b = cnt[2 * u + 1] > 0 ? sum[2 * u + 1] / cnt[2 * u + 1] : NaN;
    if (Number.isFinite(a) && Number.isFinite(b)) both.push(b - a);
    else if (Number.isFinite(a)) onlyA.push(a);
    else if (Number.isFinite(b)) onlyB.push(b);
  }
  const mean = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length;
  const ss = (v: number[], m: number) => v.reduce((s, x) => s + (x - m) ** 2, 0);
  if (both.length >= 2 && both.length >= onlyA.length + onlyB.length) {
    // Condition varies within the unit: paired t test on the differences.
    const m = mean(both);
    return tResult(m, Math.sqrt(ss(both, m) / (both.length - 1) / both.length), both.length - 1);
  }
  if (onlyA.length >= 2 && onlyB.length >= 2) {
    // Condition varies between units: two-sample t test with pooled variance.
    const ma = mean(onlyA);
    const mb = mean(onlyB);
    const df = onlyA.length + onlyB.length - 2;
    const sp2 = (ss(onlyA, ma) + ss(onlyB, mb)) / df;
    return tResult(mb - ma, Math.sqrt(sp2 * (1 / onlyA.length + 1 / onlyB.length)), df);
  }
  return fail;
}

/**
 * Runs replicates of one experiment. Create one per worker; `replicate(seed)` is deterministic in the seed, so
 * splitting seeds across workers gives the same results as running them in one place.
 */
export class MonteCarloRunner {
  readonly layout: SimLayout;
  private models = new Map<string, { model: LmerModel; cIndex: number }>();
  private data0: Data;
  /** Fits of the current replicate, by formula, shared between analyses. */
  private fits = new Map<string, LmerFit>();

  constructor(
    readonly spec: SimSpec,
    readonly analyses: Analysis[],
  ) {
    this.layout = simLayout(spec);
    this.data0 = layoutData(spec, this.layout);
    // Build every model once up front, so formula errors surface immediately.
    for (const a of analyses) {
      if (a.kind === 'lmer') this.modelFor(a.formula, a.REML ?? true, a.label);
      if (a.kind === 'select') a.formulas.forEach((f) => this.modelFor(f, true, a.label));
    }
  }

  private modelFor(formula: string, REML: boolean, label = formula) {
    const key = `${REML ? 'REML' : 'ML'} ${formula}`;
    let entry = this.models.get(key);
    if (!entry) {
      const design = buildDesign(formula, this.data0);
      const cIndex = design.xNames.indexOf('c');
      if (cIndex < 0) throw new Error(`Analysis "${label}": the formula must contain the predictor c`);
      entry = { model: LmerModel.fromDesign(design, REML), cIndex };
      this.models.set(key, entry);
    }
    return { key, ...entry };
  }

  /** Fit a formula to the current replicate's outcome, once per replicate. */
  private fitOf(formula: string, REML: boolean, y: Float64Array): { fit: LmerFit; cIndex: number } {
    const { key, model, cIndex } = this.modelFor(formula, REML);
    let fit = this.fits.get(key);
    if (!fit) {
      // Always the same start (not the previous replicate's estimates), so a replicate depends only on its seed and
      // splitting seeds across workers cannot change the results.
      fit = model.withResponse(y).fit(formula, undefined, { method: 'bfgs' });
      this.fits.set(key, fit);
    }
    return { fit, cIndex };
  }

  /** The simulated dataset for a seed, as a data table (for showing one example dataset). */
  data(seed: number): Data {
    return layoutData(this.spec, this.layout, simulateY(this.spec, this.layout, seed));
  }

  replicate(seed: number): RepResult[] {
    const y = simulateY(this.spec, this.layout, seed);
    this.fits.clear();
    return this.analyses.map((a) => {
      try {
        return this.analyse(a, y);
      } catch {
        return fail;
      }
    });
  }

  private analyse(a: Analysis, y: Float64Array): RepResult {
    const lay = this.layout;
    if (a.kind === 'lm') return olsSlope(lay.c, y);
    if (a.kind === 'aggregate') {
      if (a.by === 'item' && this.spec.nItem === 0) return fail;
      return aggregateTest(a.by === 'subj' ? lay.subj : lay.item, a.by === 'subj' ? this.spec.nSubj : this.spec.nItem, lay.c, y);
    }
    if (a.kind === 'select') {
      const alpha = a.alpha ?? 0.2;
      let k = 0;
      let cur = this.fitOf(a.formulas[0], true, y);
      while (k + 1 < a.formulas.length) {
        const next = this.fitOf(a.formulas[k + 1], true, y);
        const keep = cur.fit.converged && lrt(next.fit, cur.fit, false).p < alpha;
        if (keep) break;
        cur = next;
        k++;
      }
      return { ...this.test(cur.fit, cur.cIndex, a.df), choice: k };
    }
    const { fit, cIndex } = this.fitOf(a.formula, a.REML ?? true, y);
    return this.test(fit, cIndex, a.df);
  }

  private test(fit: LmerFit, cIndex: number, df?: 'satterthwaite' | 'wald'): RepResult {
    const row = coefTable(fit, df ?? 'satterthwaite', 2)[cIndex];
    const res = tResult(row.estimate, row.se, df === 'wald' ? Infinity : row.df);
    return { ...res, singular: fit.singular, failed: res.failed || !fit.converged };
  }
}

/** Summaries of the replicates so far, one per analysis. `results[r][a]` is replicate r, analysis a. */
export function summarize(analyses: Analysis[], results: RepResult[][], truth: number, alpha = 0.05): AnalysisSummary[] {
  return analyses.map((a, k) => {
    const ok = results.map((r) => r[k]).filter((r) => r && !r.failed);
    const n = ok.length;
    const failed = results.length - n;
    const mean = (f: (r: RepResult) => number) => (n ? ok.reduce((s, r) => s + f(r), 0) / n : NaN);
    const rejectRate = mean((r) => (r.p < alpha ? 1 : 0));
    const meanEstimate = mean((r) => r.estimate);
    const sdEstimate = n > 1 ? Math.sqrt(ok.reduce((s, r) => s + (r.estimate - meanEstimate) ** 2, 0) / (n - 1)) : NaN;
    return {
      id: a.id,
      label: a.label,
      n,
      failed,
      rejectRate,
      rejectSE: n ? Math.sqrt((rejectRate * (1 - rejectRate)) / n) : NaN,
      meanEstimate,
      bias: meanEstimate - truth,
      sdEstimate,
      meanSE: mean((r) => r.se),
      coverage: mean((r) => (r.lo <= truth && truth <= r.hi ? 1 : 0)),
      singularRate: mean((r) => (r.singular ? 1 : 0)),
      choiceRates:
        a.kind === 'select' && n ? a.formulas.map((_, f) => ok.filter((r) => r.choice === f).length / n) : undefined,
    };
  });
}

/** A Wilson 95% interval for a proportion, for the error bars on rejection rates. */
export function wilson(p: number, n: number, z = 1.959963984540054): [number, number] {
  if (!n) return [0, 1];
  const d = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Math.max(0, c - h), Math.min(1, c + h)];
}
