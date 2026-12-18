/**
 * Basis columns for curved effects of a continuous predictor, to add to the data as ordinary numeric columns (the
 * site's formula parser has no functions of variables):
 *
 *   polyBasis(x, 3)          // orthogonal polynomials: same column space as R's poly(x, 3)
 *   nsBasis(x, 4)            // natural cubic spline with 4 df: same column space as R's splines::ns(x, df = 4)
 *
 * nsBasis uses the truncated-power form of the natural cubic spline (Harrell's restricted cubic spline) with R's knot
 * placement for ns(x, df): boundary knots at the range of x and df - 1 interior knots at equally spaced quantiles
 * (type 7). The columns differ from R's B-spline-based ns() columns, but span the same space together with the
 * intercept, so fitted values, likelihoods and AIC are identical.
 */

/** Quantile of sorted values, R's default type 7. */
export function quantile7(sorted: ArrayLike<number>, p: number): number {
  const n = sorted.length;
  const h = (n - 1) * p;
  const lo = Math.floor(h);
  const hi = Math.min(n - 1, lo + 1);
  return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo]);
}

/** Knots of R's ns(x, df): [min, interior quantiles..., max]. */
export function nsKnots(x: ArrayLike<number>, df: number): number[] {
  if (df < 1) throw new Error('df must be at least 1');
  const s = Float64Array.from(x).sort();
  const knots = [s[0]];
  for (let j = 1; j < df; j++) knots.push(quantile7(s, j / df));
  knots.push(s[s.length - 1]);
  return knots;
}

/**
 * Natural cubic spline basis with the given knots (at least 2): one linear column (x - first knot, scaled) and
 * k - 2 nonlinear columns, linear beyond the boundary knots. Columns are scaled by the knot range for numerical
 * stability. Returns one array per column.
 */
export function rcsBasis(x: ArrayLike<number>, knots: number[]): Float64Array[] {
  const k = knots.length;
  if (k < 2) throw new Error('A natural spline needs at least two knots');
  const t = knots;
  const range = t[k - 1] - t[0] || 1;
  const n = x.length;
  const cube = (v: number) => (v > 0 ? v * v * v : 0);
  const cols: Float64Array[] = [Float64Array.from({ length: n }, (_, i) => (x[i] - t[0]) / range)];
  for (let j = 0; j < k - 2; j++) {
    const c = new Float64Array(n);
    const a = (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2]);
    const b = (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2]);
    for (let i = 0; i < n; i++) {
      c[i] = (cube(x[i] - t[j]) - a * cube(x[i] - t[k - 2]) + b * cube(x[i] - t[k - 1])) / (range * range * range);
    }
    cols.push(c);
  }
  return cols;
}

/** Natural cubic spline basis with df columns, knots placed as R's ns(x, df). */
export function nsBasis(x: ArrayLike<number>, df: number): Float64Array[] {
  return rcsBasis(x, nsKnots(x, df));
}

/**
 * Orthogonal polynomial basis of the given degree over the observed x (as R's poly(x, degree)): each column centred,
 * orthogonal to the others and of unit length. Columns agree with R's up to sign.
 */
export function polyBasis(x: ArrayLike<number>, degree: number): Float64Array[] {
  const n = x.length;
  const mean = Array.from(x).reduce((s, v) => s + v, 0) / n;
  const basis: Float64Array[] = [new Float64Array(n).fill(1 / Math.sqrt(n))];
  const out: Float64Array[] = [];
  for (let d = 1; d <= degree; d++) {
    const v = Float64Array.from({ length: n }, (_, i) => (x[i] - mean) ** d);
    // Modified Gram-Schmidt, twice for accuracy.
    for (let pass = 0; pass < 2; pass++) {
      for (const b of basis) {
        let p = 0;
        for (let i = 0; i < n; i++) p += b[i] * v[i];
        for (let i = 0; i < n; i++) v[i] -= p * b[i];
      }
    }
    let norm = 0;
    for (let i = 0; i < n; i++) norm += v[i] * v[i];
    norm = Math.sqrt(norm);
    if (norm < 1e-10) throw new Error(`x has too few distinct values for degree ${d}`);
    for (let i = 0; i < n; i++) v[i] /= norm;
    basis.push(v);
    out.push(v);
  }
  return out;
}
