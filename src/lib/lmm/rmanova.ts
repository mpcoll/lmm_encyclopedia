/**
 * One-way repeated-measures ANOVA on a participants × conditions matrix (one value per cell), as R's
 * aov(y ~ cond + Error(subj / cond)), with the Greenhouse–Geisser correction as in anova.mlm(test = "Spherical").
 * Rows with a missing value are dropped (complete cases), as a repeated-measures ANOVA does.
 */
import { pFUpper } from './distributions';

export interface RmAnovaResult {
  /** Participants analysed (complete rows). */
  nUsed: number;
  F: number;
  df1: number;
  df2: number;
  /** p-value with sphericity assumed. */
  p: number;
  /** Greenhouse–Geisser epsilon. */
  eps: number;
  /** p-value with the Greenhouse–Geisser correction (both df multiplied by epsilon). */
  pGG: number;
}

/** Orthonormal Helmert-type contrasts: K − 1 rows of length K, orthogonal to the constant. */
function orthonormalContrasts(K: number): number[][] {
  return Array.from({ length: K - 1 }, (_, j) => {
    const c = Array.from({ length: K }, (_, k) => (k < j + 1 ? -1 : k === j + 1 ? j + 1 : 0));
    const norm = Math.sqrt(c.reduce((a, v) => a + v * v, 0));
    return c.map((v) => v / norm);
  });
}

export function rmAnova(Y: number[][]): RmAnovaResult {
  const rows = Y.filter((r) => r.every(Number.isFinite));
  const n = rows.length;
  const K = rows[0]?.length ?? 0;
  if (n < 2 || K < 2) throw new Error('rmAnova needs at least two complete participants and two conditions');
  const gm = rows.reduce((a, r) => a + r.reduce((b, v) => b + v, 0), 0) / (n * K);
  const cm = Array.from({ length: K }, (_, k) => rows.reduce((a, r) => a + r[k], 0) / n);
  const sm = rows.map((r) => r.reduce((a, b) => a + b, 0) / K);
  const ssCond = n * cm.reduce((a, m) => a + (m - gm) ** 2, 0);
  const ssSubj = K * sm.reduce((a, m) => a + (m - gm) ** 2, 0);
  const ssTot = rows.reduce((a, r) => a + r.reduce((b, v) => b + (v - gm) ** 2, 0), 0);
  const ssErr = ssTot - ssCond - ssSubj;
  const df1 = K - 1;
  const df2 = (K - 1) * (n - 1);
  const F = ssCond / df1 / (ssErr / df2);
  // Greenhouse–Geisser: eps = tr(V)² / ((K − 1) tr(V²)), V the covariance matrix of the orthonormal contrasts.
  const C = orthonormalContrasts(K);
  const z = rows.map((r) => C.map((c) => c.reduce((a, ck, k) => a + ck * r[k], 0)));
  const zm = C.map((_, j) => z.reduce((a, v) => a + v[j], 0) / n);
  const V = C.map((_, i) => C.map((__, j) => z.reduce((a, v) => a + (v[i] - zm[i]) * (v[j] - zm[j]), 0) / (n - 1)));
  const tr = V.reduce((a, r, i) => a + r[i], 0);
  const tr2 = V.reduce((a, r) => a + r.reduce((b, v) => b + v * v, 0), 0);
  const eps = (tr * tr) / ((K - 1) * tr2);
  return { nUsed: n, F, df1, df2, p: pFUpper(F, df1, df2), eps, pGG: pFUpper(F, df1 * eps, df2 * eps) };
}
