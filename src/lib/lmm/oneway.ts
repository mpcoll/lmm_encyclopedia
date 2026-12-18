/**
 * Closed-form REML estimates for the balanced one-way random-effects model y_ij = μ + u_j + ε_ij
 * (J groups, n observations each): σ̂² = MS_within and τ̂² = (MS_between − MS_within) / n when that is positive, else
 * τ̂ = 0 and σ̂² = SS_total / (Jn − 1). In balanced data
 * these are exactly what lme4 returns for y ~ 1 + (1 | g), so a demo can draw thousands of variance estimates without
 * calling the iterative fitter.
 */
export interface OnewayReml {
  /** Estimated between-group SD. */
  tau: number;
  /** Estimated within-group (residual) SD. */
  sigma: number;
  /** τ̂ estimated at exactly zero (lme4 would report a singular fit). */
  singular: boolean;
  msBetween: number;
  msWithin: number;
}

/** REML for a balanced one-way layout: `groups[j]` holds the n observations of group j. */
export function onewayReml(groups: ArrayLike<number>[]): OnewayReml {
  const J = groups.length;
  const n = groups[0]?.length ?? 0;
  if (J < 2 || n < 2 || groups.some((g) => g.length !== n)) throw new Error('onewayReml needs ≥ 2 groups of equal size ≥ 2');
  const means = groups.map((g) => {
    let s = 0;
    for (let i = 0; i < n; i++) s += g[i];
    return s / n;
  });
  const gm = means.reduce((a, b) => a + b, 0) / J;
  let ssW = 0;
  groups.forEach((g, j) => {
    for (let i = 0; i < n; i++) ssW += (g[i] - means[j]) ** 2;
  });
  const ssB = n * means.reduce((a, m) => a + (m - gm) ** 2, 0);
  const msWithin = ssW / (J * (n - 1));
  const msBetween = ssB / (J - 1);
  const tau2 = (msBetween - msWithin) / n;
  // On the boundary (τ̂ = 0) the model is ordinary regression on the intercept: σ̂² = SS_total / (Jn − 1).
  const sigma = tau2 > 0 ? Math.sqrt(msWithin) : Math.sqrt((ssW + ssB) / (J * n - 1));
  return { tau: Math.sqrt(Math.max(0, tau2)), sigma, singular: tau2 <= 0, msBetween, msWithin };
}
