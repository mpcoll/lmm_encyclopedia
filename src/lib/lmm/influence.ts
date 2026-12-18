/**
 * Influence of groups (participants, items) on the fixed effects, by deleting one group at a time and refitting
 * (as influence.ME's influence(fit, group = ...) and HLMdiag's case-deletion diagnostics).
 *
 *   Cook's distance  D_j = (β̂ − β̂₍₋ⱼ₎)' V̂⁻¹ (β̂ − β̂₍₋ⱼ₎) / p,   V̂ = vcov(β̂) of the full fit (default, the usual
 *                    definition, as HLMdiag) or of the fit without group j (vcov: 'deleted', as influence.ME)
 *   DFBETAS          (β̂ − β̂₍₋ⱼ₎) / SE₍₋ⱼ₎(β̂)
 *
 * The refits are exact (no one-step approximation), so they cost one fit per group.
 */
import { lmer, type LmerFit, type LmerOptions } from './fit';
import type { Data } from './design';
import { cholesky, cholInverse, fromRows, toRows } from './linalg';

export interface GroupDeletion {
  level: string;
  /** Rows removed. */
  n: number;
  beta: number[];
  se: number[];
  cooks: number;
  dfbetas: number[];
  /** The fit without this group. */
  fit: LmerFit;
}

/** Cook's distance between two coefficient vectors, scaled by the full model's covariance matrix. */
export function cooksDistance(beta: number[], betaDel: number[], vcov: number[][], which?: number[]): number {
  const idx = which ?? beta.map((_, i) => i);
  const V = fromRows(idx.map((i) => idx.map((j) => vcov[i][j])));
  const L = cholesky(V);
  if (!L) return NaN;
  const Vi = toRows(cholInverse(L));
  const d = idx.map((i) => beta[i] - betaDel[i]);
  let s = 0;
  for (let a = 0; a < d.length; a++) for (let b = 0; b < d.length; b++) s += d[a] * Vi[a][b] * d[b];
  return s / d.length;
}

/** Subset of a column-oriented data object. */
export function subsetRows(data: Data, keep: (i: number) => boolean): Data {
  const n = Object.values(data)[0]?.length ?? 0;
  const rows: number[] = [];
  for (let i = 0; i < n; i++) if (keep(i)) rows.push(i);
  const out: Data = {};
  for (const [k, col] of Object.entries(data)) out[k] = rows.map((i) => col[i]);
  return out;
}

/**
 * Delete each level of `group` in turn and refit. `which` limits Cook's distance to some coefficients (indices into
 * fit.beta); by default all of them, as influence.ME.
 */
export function leaveOneGroupOut(
  formula: string,
  data: Data,
  group: string,
  options: LmerOptions = {},
  which?: number[],
  vcov: 'full' | 'deleted' = 'full',
): { full: LmerFit; deletions: GroupDeletion[] } {
  const full = lmer(formula, data, options);
  const g = data[group];
  const levels = [...new Set(Array.from(g as ArrayLike<string | number>, String))];
  const deletions = levels.map((level) => {
    const sub = subsetRows(data, (i) => String(g[i]) !== level);
    const fit = lmer(formula, sub, { ...options, start: full.theta });
    return {
      level,
      n: (g.length as number) - fit.nobs,
      beta: fit.beta,
      se: fit.se,
      cooks: cooksDistance(full.beta, fit.beta, vcov === 'full' ? full.vcov : fit.vcov, which),
      dfbetas: full.beta.map((b, i) => (b - fit.beta[i]) / fit.se[i]),
      fit,
    };
  });
  return { full, deletions };
}
