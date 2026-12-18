/**
 * Simulated "growth" data for the pooling and shrinkage demos: each participant is measured on days 0, 1, …, n_j − 1,
 * with their own intercept and slope,
 *   y_jd = (β0 + u0_j) + (β1 + u1_j) d + e_jd,   (u0_j, u1_j) ~ N(0, Σ),   e_jd ~ N(0, σ²),
 * and helpers for per-participant least-squares lines (no pooling).
 *
 * The draws are standardized and rescaled, in a fixed order (per participant: z0, z1, then maxObs residuals), so
 * changing a variance or a number of observations with the same seed changes the data smoothly instead of redrawing it.
 */
import { mulberry32, normal } from './random';
import { lmer, type LmerFit } from './fit';

export interface GrowthSpec {
  /** Number of observations (days 0 … n − 1) for each participant. */
  nObs: number[];
  /** Average intercept (at day 0) and slope. */
  beta: [number, number];
  /** SDs of the participant intercepts and slopes. */
  tau: [number, number];
  /** Correlation between intercepts and slopes (default 0). */
  rho?: number;
  /** Residual SD. */
  sigma: number;
  /** Residual draws reserved per participant (default: max of nObs). */
  maxObs?: number;
}

export interface GrowthData {
  /** Participant labels P01, P02, … in data order (they sort in participant order). */
  levels: string[];
  subj: string[];
  day: number[];
  y: number[];
  /** True intercept and slope of each participant. */
  truth: [number, number][];
}

export function simulateGrowth(spec: GrowthSpec, seed: number): GrowthData {
  const z = normal(mulberry32(seed));
  const maxObs = spec.maxObs ?? Math.max(...spec.nObs);
  const rho = spec.rho ?? 0;
  const pad = String(spec.nObs.length).length < 2 ? 2 : String(spec.nObs.length).length;
  const levels = spec.nObs.map((_, j) => `P${String(j + 1).padStart(pad, '0')}`);
  const subj: string[] = [];
  const day: number[] = [];
  const y: number[] = [];
  const truth: [number, number][] = [];
  spec.nObs.forEach((n, j) => {
    const z0 = z();
    const z1 = z();
    const e = Array.from({ length: maxObs }, () => z());
    const a = spec.beta[0] + spec.tau[0] * z0;
    const b = spec.beta[1] + spec.tau[1] * (rho * z0 + Math.sqrt(1 - rho * rho) * z1);
    truth.push([a, b]);
    for (let d = 0; d < Math.min(n, maxObs); d++) {
      subj.push(levels[j]);
      day.push(d);
      y.push(a + b * d + spec.sigma * e[d]);
    }
  });
  return { levels, subj, day, y, truth };
}

/** Least-squares intercept and slope of y on x; null if x does not vary. */
export function olsLine(x: ArrayLike<number>, y: ArrayLike<number>): [number, number] | null {
  const n = x.length;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += x[i];
    my += y[i];
  }
  mx /= n;
  my /= n;
  let sxy = 0;
  let sxx = 0;
  for (let i = 0; i < n; i++) {
    sxy += (x[i] - mx) * (y[i] - my);
    sxx += (x[i] - mx) ** 2;
  }
  if (!(sxx > 0)) return null;
  const b = sxy / sxx;
  return [my - b * mx, b];
}

/** One least-squares line per group (no pooling), in the order of `levels`. */
export function olsByGroup(levels: string[], group: string[], x: ArrayLike<number>, y: ArrayLike<number>): ([number, number] | null)[] {
  const index = new Map(levels.map((l, i) => [l, i]));
  const xs: number[][] = levels.map(() => []);
  const ys: number[][] = levels.map(() => []);
  group.forEach((g, i) => {
    const k = index.get(g);
    if (k === undefined) return;
    xs[k].push(x[i]);
    ys[k].push(y[i]);
  });
  return levels.map((_, k) => (xs[k].length >= 2 ? olsLine(xs[k], ys[k]) : null));
}

export interface ShrinkageRow {
  /** Number of observations of the participant. */
  n: number;
  truth: [number, number];
  /** Own least-squares line (no pooling); null with fewer than two distinct days. */
  ols: [number, number] | null;
  /** Mixed-model estimate: fixed effects plus the participant's conditional modes. */
  cm: [number, number];
}

/**
 * Simulate one growth dataset, fit y ~ day + (1 + day | subj) by REML and return, for every participant, the true
 * line, the no-pooling line and the partially pooled line, plus the fit.
 */
export function shrinkageRun(spec: GrowthSpec, seed: number): { rows: ShrinkageRow[]; fit: LmerFit; data: GrowthData } {
  const data = simulateGrowth(spec, seed);
  const ols = olsByGroup(data.levels, data.subj, data.day, data.y);
  const fit = lmer('y ~ day + (1 + day | subj)', { y: data.y, day: data.day, subj: data.subj });
  const re = fit.ranef[0];
  const index = new Map(re.levels.map((l, i) => [l, i]));
  const rows = data.levels.map((lv, j) => {
    const v = re.values[index.get(lv)!];
    return { n: spec.nObs[j], truth: data.truth[j], ols: ols[j], cm: [fit.beta[0] + v[0], fit.beta[1] + v[1]] as [number, number] };
  });
  return { rows, fit, data };
}

export interface ShrinkageBin {
  label: string;
  /** Participants in the bin (over all datasets). */
  count: number;
  /** Root-mean-square error against the true values: own least-squares estimate and mixed-model estimate. */
  rmseOls: number;
  rmseCm: number;
  /** Share of participants whose mixed-model estimate is closer to the truth than their own estimate. */
  closer: number;
}

/**
 * Errors of the no-pooling and partial-pooling estimates of the intercept (k = 0) or slope (k = 1), pooled over
 * datasets and binned by the participants' number of observations. Participants without an OLS line are skipped.
 */
export function shrinkageErrors(runs: ShrinkageRow[][], k: 0 | 1, bins: { label: string; min: number; max: number }[]): ShrinkageBin[] {
  return bins.map((bin) => {
    let count = 0;
    let so = 0;
    let sc = 0;
    let closer = 0;
    for (const rows of runs) {
      for (const r of rows) {
        if (r.n < bin.min || r.n > bin.max || !r.ols) continue;
        const eo = r.ols[k] - r.truth[k];
        const ec = r.cm[k] - r.truth[k];
        count++;
        so += eo * eo;
        sc += ec * ec;
        if (Math.abs(ec) < Math.abs(eo)) closer++;
      }
    }
    return { label: bin.label, count, rmseOls: Math.sqrt(so / count), rmseCm: Math.sqrt(sc / count), closer: closer / count };
  });
}
