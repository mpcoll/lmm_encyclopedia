/**
 * Model checks for fitted linear mixed models (the "Checking the model" section): conditional and marginal residuals,
 * conditional variances of the random effects (lme4's condVar), normal quantiles for QQ plots, a lowess smoother for
 * residual plots, and a few summary statistics used by predictive checks.
 *
 *   conditional residual  y − Xβ̂ − Zb̂   (what resid(fit) returns in lme4)
 *   marginal residual     y − Xβ̂        (resid(fit, re.form = NA) is not available; y − predict(fit, re.form = NA))
 */
import type { LmerFit } from './fit';
import { cholesky, cholInverse, matvec, zeros } from './linalg';

/** Population-level fitted values Xβ̂ (lme4: predict(fit, re.form = NA)). */
export function marginalFitted(fit: LmerFit): number[] {
  return Array.from(matvec(fit.model.design.X, fit.beta));
}

/** Residuals of a fitted model: 'conditional' (y − Xβ̂ − Zb̂, as resid(fit)) or 'marginal' (y − Xβ̂). */
export function lmmResiduals(fit: LmerFit, type: 'conditional' | 'marginal' = 'conditional'): number[] {
  if (type === 'conditional') return [...fit.residuals];
  const xb = marginalFitted(fit);
  const y = fit.model.response.y;
  return xb.map((v, i) => y[i] - v);
}

export interface CondVarTerm {
  group: string;
  names: string[];
  levels: string[];
  /** Conditional modes, one row per level (as fit.ranef, but per term). */
  values: number[][];
  /** Conditional covariance matrix (k × k) of each level's random effects. */
  condVar: number[][][];
}

/**
 * Conditional variances of the random effects given the data, at the estimates (lme4's ranef(fit, condVar = TRUE)):
 *   Var(b | y) = σ̂² Λ (Λ'Z'ZΛ + I)⁻¹ Λ'
 * β̂, θ̂ and σ̂ are treated as known. Dense: for the site's demo sizes (q up to a few hundred).
 */
export function condVarRanef(fit: LmerFit): CondVarTerm[] {
  const m = fit.model;
  const d = m.design;
  const q = d.q;
  const T = m.blocks(fit.theta);
  // Λ as a dense q × q matrix, column by column.
  const Lam = zeros(q, q);
  const e = new Float64Array(q);
  for (let j = 0; j < q; j++) {
    e.fill(0);
    e[j] = 1;
    const col = m.lambda(T, e);
    for (let i = 0; i < q; i++) Lam.data[i * q + j] = col[i];
  }
  // M = Λ'Z'ZΛ + I
  const ZtZL = zeros(q, q);
  for (let i = 0; i < q; i++)
    for (let k = 0; k < q; k++) {
      const a = d.ZtZ.data[i * q + k];
      if (a === 0) continue;
      for (let j = 0; j < q; j++) ZtZL.data[i * q + j] += a * Lam.data[k * q + j];
    }
  const M = zeros(q, q);
  for (let k = 0; k < q; k++)
    for (let i = 0; i < q; i++) {
      const a = Lam.data[k * q + i];
      if (a === 0) continue;
      for (let j = 0; j < q; j++) M.data[i * q + j] += a * ZtZL.data[k * q + j];
    }
  for (let i = 0; i < q; i++) M.data[i * q + i] += 1;
  const L = cholesky(M);
  if (!L) throw new Error('Λ\'Z\'ZΛ + I is not positive definite');
  const Minv = cholInverse(L);
  const s2 = fit.sigma * fit.sigma;
  return d.re.map((t) => {
    const k = t.k;
    const values: number[][] = [];
    const condVar: number[][][] = [];
    for (let l = 0; l < t.levels.length; l++) {
      const o = t.offset + l * k;
      // Rows o..o+k−1 of Λ have non-zeros only in columns o..o+k−1 (block diagonal).
      const V = Array.from({ length: k }, (_, r) =>
        Array.from({ length: k }, (_, c) => {
          let s = 0;
          for (let a = 0; a < k; a++) {
            const la = Lam.data[(o + r) * q + o + a];
            if (la === 0) continue;
            for (let bb = 0; bb < k; bb++) s += la * Minv.data[(o + a) * q + o + bb] * Lam.data[(o + c) * q + o + bb];
          }
          return s * s2;
        }),
      );
      condVar.push(V);
    }
    const rf = fit.ranef.find((r) => r.group === t.group)!;
    const start = rf.names.indexOf(t.names[0]);
    for (let l = 0; l < t.levels.length; l++) {
      const idx = rf.levels.indexOf(t.levels[l]);
      values.push(rf.values[idx].slice(start, start + k));
    }
    return { group: t.group, names: t.names, levels: t.levels, values, condVar };
  });
}

/** Standard normal quantile (Wichura's AS 241, accurate to about 1e-16). */
export function qnorm(p: number): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  const q = p - 0.5;
  if (Math.abs(q) <= 0.425) {
    const r = 0.180625 - q * q;
    return (
      (q *
        (((((((r * 2509.0809287301226727 + 33430.575583588128105) * r + 67265.770927008700853) * r + 45921.953931549871457) * r +
          13731.693765509461125) *
          r +
          1971.5909503065514427) *
          r +
          133.14166789178437745) *
          r +
          3.387132872796366608)) /
      (((((((r * 5226.495278852545925 + 28729.085735721942674) * r + 39307.89580009271061) * r + 21213.794301586595867) * r +
        5394.1960214247511077) *
        r +
        687.1870074920579083) *
        r +
        42.313330701600911252) *
        r +
        1)
    );
  }
  let r = q < 0 ? p : 1 - p;
  r = Math.sqrt(-Math.log(r));
  let val: number;
  if (r <= 5) {
    r -= 1.6;
    val =
      (((((((r * 7.7454501427834140764e-4 + 0.0227238449892691845833) * r + 0.24178072517745061177) * r + 1.27045825245236838258) * r +
        3.64784832476320460504) *
        r +
        5.7694972214606914055) *
        r +
        4.6303378461565452959) *
        r +
        1.42343711074968357734) /
      (((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r + 0.0151986665636164571966) * r + 0.14810397642748007459) * r +
        0.68976733498510000455) *
        r +
        1.6763848301838038494) *
        r +
        2.05319162663775882187) *
        r +
        1);
  } else {
    r -= 5;
    val =
      (((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r + 0.0012426609473880784386) * r + 0.026532189526576123093) * r +
        0.29656057182850489123) *
        r +
        1.7848265399172913358) *
        r +
        5.4637849111641143699) *
        r +
        6.6579046435011037772) /
      (((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r + 7.868691311456132591e-4) * r +
        0.0148753612908506148525) *
        r +
        0.13692988092273580531) *
        r +
        0.59983220655588793769) *
        r +
        1);
  }
  return q < 0 ? -val : val;
}

/** R's ppoints(n): (i − a) / (n + 1 − 2a), a = 3/8 for n ≤ 10, else 1/2. */
export function ppoints(n: number): number[] {
  const a = n <= 10 ? 3 / 8 : 0.5;
  return Array.from({ length: n }, (_, i) => (i + 1 - a) / (n + 1 - 2 * a));
}

/** Points of a normal QQ plot, as qqnorm(): sorted values against normal quantiles of ppoints(n). */
export function qqNormal(values: ArrayLike<number>): { theoretical: number[]; sample: number[]; order: number[] } {
  const n = values.length;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => values[a] - values[b]);
  const pp = ppoints(n);
  return { theoretical: pp.map(qnorm), sample: order.map((i) => values[i]), order };
}

/**
 * Locally weighted linear regression (Cleveland's lowess with tricube weights), without robustness iterations by
 * default; matches R's lowess(x, y, f, iter, delta = 0). Returns the smoothed value at each sorted x.
 */
export function lowess(x: ArrayLike<number>, y: ArrayLike<number>, f = 2 / 3, iter = 0): { x: number[]; y: number[] } {
  const n = x.length;
  const ord = Array.from({ length: n }, (_, i) => i).sort((a, b) => x[a] - x[b]);
  const xs = ord.map((i) => x[i]);
  const ys = ord.map((i) => y[i]);
  const ns = Math.max(2, Math.min(n, Math.floor(f * n + 1e-7)));
  const rw = new Array(n).fill(1);
  let fit = new Array(n).fill(0);
  for (let it = 0; it <= iter; it++) {
    fit = new Array(n).fill(0);
    let nleft = 0;
    let nright = ns - 1;
    for (let i = 0; i < n; i++) {
      // Move the window of ns nearest neighbours.
      while (nright < n - 1 && xs[i] - xs[nleft] > xs[nright + 1] - xs[i]) {
        nleft++;
        nright++;
      }
      const h = Math.max(xs[i] - xs[nleft], xs[nright] - xs[i]);
      const h9 = 0.999 * h;
      const h1 = 0.001 * h;
      const w = new Array(n).fill(0);
      let sw = 0;
      let j = nleft;
      for (; j < n; j++) {
        const r = Math.abs(xs[j] - xs[i]);
        if (r <= h9) {
          w[j] = r <= h1 ? 1 : (1 - (r / h) ** 3) ** 3;
          w[j] *= rw[j];
          sw += w[j];
        } else if (xs[j] > xs[i]) break;
      }
      const nrt = j - 1;
      if (sw <= 0) {
        fit[i] = ys[i];
        continue;
      }
      for (let k = nleft; k <= nrt; k++) w[k] /= sw;
      if (h > 0) {
        let a = 0;
        for (let k = nleft; k <= nrt; k++) a += w[k] * xs[k];
        let b = xs[i] - a;
        let c = 0;
        for (let k = nleft; k <= nrt; k++) c += w[k] * (xs[k] - a) ** 2;
        const range = xs[n - 1] - xs[0];
        if (Math.sqrt(c) > 0.001 * range) {
          b /= c;
          for (let k = nleft; k <= nrt; k++) w[k] *= b * (xs[k] - a) + 1;
        }
      }
      let s = 0;
      for (let k = nleft; k <= nrt; k++) s += w[k] * ys[k];
      fit[i] = s;
    }
    if (it < iter) {
      const res = ys.map((v, i) => Math.abs(v - fit[i]));
      const sorted = [...res].sort((a, b) => a - b);
      const m1 = Math.floor(n / 2);
      const cmad = 3 * (sorted[m1] + sorted[n - m1 - 1]);
      for (let i = 0; i < n; i++) {
        const r = res[i];
        rw[i] = r <= 0.001 * cmad ? 1 : r > 0.999 * cmad ? 0 : (1 - (r / cmad) ** 2) ** 2;
      }
    }
  }
  return { x: xs, y: fit };
}

export function mean(v: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i];
  return s / v.length;
}

/** Sample standard deviation (n − 1). */
export function sd(v: ArrayLike<number>): number {
  const m = mean(v);
  let s = 0;
  for (let i = 0; i < v.length; i++) s += (v[i] - m) ** 2;
  return Math.sqrt(s / (v.length - 1));
}

/** Moment skewness, m3 / m2^1.5 (as e1071::skewness type 1 and moments::skewness). */
export function skewness(v: ArrayLike<number>): number {
  const m = mean(v);
  let m2 = 0;
  let m3 = 0;
  for (let i = 0; i < v.length; i++) {
    const d = v[i] - m;
    m2 += d * d;
    m3 += d * d * d;
  }
  m2 /= v.length;
  m3 /= v.length;
  return m3 / m2 ** 1.5;
}

/** Values of y split by group label, in order of first appearance. */
export function splitBy<T>(values: ArrayLike<T>, group: ArrayLike<string>): Map<string, T[]> {
  const out = new Map<string, T[]>();
  for (let i = 0; i < values.length; i++) {
    const g = group[i];
    let a = out.get(g);
    if (!a) out.set(g, (a = []));
    a.push(values[i]);
  }
  return out;
}

/** Linear-interpolated quantile (R's type 7). */
export function quantile(v: ArrayLike<number>, p: number): number {
  const s = Array.from(v).sort((a, b) => a - b);
  const h = (s.length - 1) * p;
  const lo = Math.floor(h);
  const hi = Math.ceil(h);
  return s[lo] + (h - lo) * (s[hi] - s[lo]);
}
