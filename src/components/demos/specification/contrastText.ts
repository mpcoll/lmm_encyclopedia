/**
 * Helpers shared by the contrast-coding demos: reading a row of a hypothesis matrix (weights on the cell means) as a
 * comparison in words, and the two group means it compares (for drawing it).
 */

/** A fraction such as 1/2 or 2/3 when x is one (denominator up to 12), else x to 3 significant digits. */
export function frac(x: number): string {
  const sign = x < 0 ? '−' : '';
  const a = Math.abs(x);
  if (Math.abs(a - Math.round(a)) < 1e-9) return sign + String(Math.round(a));
  for (let d = 2; d <= 12; d++) {
    const n = a * d;
    if (Math.abs(n - Math.round(n)) < 1e-9) return `${sign}${Math.round(n)}/${d}`;
  }
  return sign + Number(a.toPrecision(3)).toString();
}

const eps = 1e-9;
const isUniform = (w: number[]) => w.every((v) => Math.abs(v - w[0]) < eps);
const unitIndex = (w: number[]) => {
  const nz = w.map((v, i) => [v, i] as const).filter(([v]) => Math.abs(v) > eps);
  return nz.length === 1 && Math.abs(nz[0][0] - 1) < eps ? nz[0][1] : -1;
};

function groupName(idx: number[], w: number[], levels: string[]): string {
  if (idx.length === 1) return levels[idx[0]];
  const equal = idx.every((i) => Math.abs(Math.abs(w[i]) - Math.abs(w[idx[0]])) < eps);
  return `${equal ? 'mean' : 'weighted mean'} of ${idx.map((i) => levels[i]).join(' & ')}`;
}

export interface Comparison {
  /** In words, e.g. "related − unrelated" or "1/2 × (related − unrelated)". */
  text: string;
  /** The coefficient equals scale × (to − from). */
  scale: number;
  /** Levels averaged on each side (indices), for drawing. */
  toLevels: number[];
  fromLevels: number[];
  /** Weights to apply to the cell means to get the two sides. */
  toValue: (mu: number[]) => number;
  fromValue: (mu: number[]) => number;
  /** "level − grand mean" type: the comparison is against the intercept. */
  vsIntercept: boolean;
}

/** The intercept row in words. */
export function describeIntercept(h0: number[], levels: string[]): string {
  const u = unitIndex(h0);
  if (u >= 0) return `mean of ${levels[u]}`;
  if (isUniform(h0)) return 'grand mean (unweighted mean of the condition means)';
  return h0.map((w, i) => `${frac(w)}×${levels[i]}`).join(' + ');
}

/** A row of the hypothesis matrix as a comparison between two groups of levels. */
export function describeComparison(row: number[], h0: number[], levels: string[]): Comparison {
  const plusIntercept = row.map((w, i) => w + h0[i]);
  const a = unitIndex(plusIntercept);
  if (a >= 0 && unitIndex(h0) < 0) {
    const others = levels.map((_, i) => i);
    return {
      text: `${levels[a]} − ${isUniform(h0) ? 'grand mean' : 'intercept'}`,
      scale: 1,
      toLevels: [a],
      fromLevels: others,
      toValue: (mu) => mu[a],
      fromValue: (mu) => h0.reduce((s, w, i) => s + w * mu[i], 0),
      vsIntercept: true,
    };
  }
  const P = row.map((w, i) => [w, i] as const).filter(([w]) => w > eps).map(([, i]) => i);
  const N = row.map((w, i) => [w, i] as const).filter(([w]) => w < -eps).map(([, i]) => i);
  const scale = P.reduce((s, i) => s + row[i], 0);
  const diff = `${groupName(P, row, levels)} − ${groupName(N, row, levels)}`;
  return {
    text: Math.abs(scale - 1) < eps ? diff : `${frac(scale)} × (${diff})`,
    scale,
    toLevels: P,
    fromLevels: N,
    toValue: (mu) => P.reduce((s, i) => s + row[i] * mu[i], 0) / scale,
    fromValue: (mu) => N.reduce((s, i) => s - row[i] * mu[i], 0) / scale,
    vsIntercept: false,
  };
}

/** p-value as the site prints it. */
export function pText(p: number): string {
  if (!Number.isFinite(p)) return '–';
  if (p < 0.001) return '< .001';
  return p.toFixed(3).replace(/^0/, '');
}
