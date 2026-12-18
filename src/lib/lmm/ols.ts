/**
 * Ordinary least squares with standard errors and t tests, as R's summary(lm()), for the site's regression demos.
 * Small dense problems only (a handful of columns); X is given row by row and should include the intercept column.
 */
import { pT2 } from './distributions';

export interface OlsResult {
  coef: number[];
  se: number[];
  t: number[];
  p: number[];
  /** Residual degrees of freedom, n − p. */
  df: number;
  /** Residual standard error. */
  sigma: number;
  residuals: number[];
  fitted: number[];
}

/** Inverse of a small symmetric positive-definite matrix by Gauss–Jordan elimination with partial pivoting. */
function invert(A: number[][]): number[][] {
  const p = A.length;
  const M = A.map((r, i) => [...r, ...Array.from({ length: p }, (_, j) => (i === j ? 1 : 0))]);
  for (let c = 0; c < p; c++) {
    let piv = c;
    for (let r = c + 1; r < p; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    if (Math.abs(M[piv][c]) < 1e-12) throw new Error('ols: the design matrix is rank deficient');
    [M[c], M[piv]] = [M[piv], M[c]];
    const d = M[c][c];
    for (let j = 0; j < 2 * p; j++) M[c][j] /= d;
    for (let r = 0; r < p; r++) {
      if (r === c) continue;
      const f = M[r][c];
      if (f !== 0) for (let j = 0; j < 2 * p; j++) M[r][j] -= f * M[c][j];
    }
  }
  return M.map((r) => r.slice(p));
}

export function ols(X: number[][], y: ArrayLike<number>): OlsResult {
  const n = X.length;
  const p = X[0].length;
  const XtX = Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => X.reduce((a, r) => a + r[i] * r[j], 0)));
  const Xty = Array.from({ length: p }, (_, i) => X.reduce((a, r, k) => a + r[i] * y[k], 0));
  const inv = invert(XtX);
  const coef = inv.map((r) => r.reduce((a, v, j) => a + v * Xty[j], 0));
  const fitted = X.map((r) => r.reduce((a, v, j) => a + v * coef[j], 0));
  const residuals = fitted.map((f, k) => y[k] - f);
  const df = n - p;
  const sigma = Math.sqrt(residuals.reduce((a, r) => a + r * r, 0) / df);
  const se = inv.map((r, i) => sigma * Math.sqrt(r[i]));
  const t = coef.map((b, i) => b / se[i]);
  return { coef, se, t, p: t.map((v) => pT2(v, df)), df, sigma, residuals, fitted };
}
