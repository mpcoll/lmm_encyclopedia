/**
 * Contrast coding for factors, as R builds it, and the translation between a coding matrix (what goes into the model
 * matrix) and a hypothesis matrix (what each coefficient estimates, as weights on the cell means). See
 * Schad, Vasishth, Hohenstein & Kliegl (2020), "How to capitalize on a priori contrasts in linear (mixed) models".
 *
 *   codingMatrix('sum', 3)                 // R's contr.sum(3): one row per level, one column per contrast
 *   hypothesisMatrix(codingMatrix('sum', 3)) // rows: intercept, then each coefficient, as weights on the k cell means
 *   codingFromHypothesis([[-1, 1, 0], [0, -1, 1]]) // custom contrasts from the comparisons you want (like hypr, or
 *                                                  // pymer4's set_contrasts with numeric rows)
 *
 * For a model whose only fixed effect is the factor, beta = H %*% mu, where mu are the model's cell means and H is the
 * hypothesis matrix; this holds in balanced and unbalanced data alike.
 */

/** Built-in schemes, named after R's functions (sdif is MASS::contr.sdif; deviation is contr.treatment(k) - 1/k). */
export type Scheme = 'treatment' | 'sum' | 'deviation' | 'helmert' | 'sdif' | 'poly';

/** The k x (k - 1) coding matrix of a built-in scheme, one row per level in level order (R's conventions). */
export function codingMatrix(scheme: Scheme, k: number): number[][] {
  if (k < 2) throw new Error('A factor needs at least two levels');
  const rows = Array.from({ length: k }, (_, i) => i);
  const cols = Array.from({ length: k - 1 }, (_, j) => j);
  switch (scheme) {
    case 'treatment':
      return rows.map((i) => cols.map((j) => (i === j + 1 ? 1 : 0)));
    case 'deviation':
      return rows.map((i) => cols.map((j) => (i === j + 1 ? 1 : 0) - 1 / k));
    case 'sum':
      return rows.map((i) => cols.map((j) => (i === k - 1 ? -1 : i === j ? 1 : 0)));
    case 'helmert':
      return rows.map((i) => cols.map((j) => (i <= j ? -1 : i === j + 1 ? j + 1 : 0)));
    case 'sdif':
      // MASS::contr.sdif: column j is -(k - j - 1)/k for levels up to j, (j + 1)/k after.
      return rows.map((i) => cols.map((j) => (i <= j ? -(k - j - 1) / k : (j + 1) / k)));
    case 'poly': {
      // Orthonormal polynomials on 1..k (R's contr.poly with equally spaced scores): Gram-Schmidt on 1, x, x^2, ...
      const basis: number[][] = [rows.map(() => 1 / Math.sqrt(k))];
      for (let d = 1; d < k; d++) {
        const v = rows.map((i) => (i + 1) ** d);
        for (const b of basis) {
          const p = b.reduce((s, bi, i) => s + bi * v[i], 0);
          for (let i = 0; i < k; i++) v[i] -= p * b[i];
        }
        const norm = Math.sqrt(v.reduce((s, x) => s + x * x, 0));
        basis.push(v.map((x) => x / norm));
      }
      return rows.map((i) => cols.map((j) => basis[j + 1][i]));
    }
  }
}

/** Inverse of a square matrix by Gauss-Jordan elimination with partial pivoting. */
export function invert(m: number[][]): number[][] {
  const n = m.length;
  const a = m.map((r, i) => [...r, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
    if (Math.abs(a[p][c]) < 1e-12) throw new Error('Singular matrix: the contrasts are linearly dependent');
    [a[c], a[p]] = [a[p], a[c]];
    const d = a[c][c];
    for (let j = 0; j < 2 * n; j++) a[c][j] /= d;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = a[r][c];
      if (f !== 0) for (let j = 0; j < 2 * n; j++) a[r][j] -= f * a[c][j];
    }
  }
  return a.map((r) => r.slice(n));
}

/**
 * What each coefficient estimates: the inverse of [1 | C]. Row 0 is the intercept, row j the j-th contrast, each as
 * weights on the k cell means (in level order).
 */
export function hypothesisMatrix(coding: number[][]): number[][] {
  return invert(coding.map((r) => [1, ...r]));
}

/**
 * The coding matrix that makes the coefficients estimate the given comparisons (k - 1 rows of weights on the cell
 * means). The intercept estimates `intercept` (default: the unweighted mean of the cell means), which requires each
 * comparison's weights to sum to zero for the usual interpretation. Equivalent to MASS::ginv() of the full hypothesis
 * matrix, to hypr's contrast matrix, and to pymer4's conversion of numeric contrasts.
 */
export function codingFromHypothesis(comparisons: number[][], intercept?: number[]): number[][] {
  const k = comparisons[0].length;
  if (comparisons.length !== k - 1) throw new Error(`Give ${k - 1} comparisons for ${k} levels`);
  const H = [intercept ?? Array.from({ length: k }, () => 1 / k), ...comparisons];
  return invert(H).map((r) => r.slice(1));
}
