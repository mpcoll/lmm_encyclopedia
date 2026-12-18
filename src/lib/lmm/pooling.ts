/**
 * Partial pooling for the simplest mixed model, a random-intercept model with known variances:
 *   y_ij = mu + u_j + e_ij,   u_j ~ N(0, tau^2),   e_ij ~ N(0, sigma^2).
 * Given the variances, the conditional mode (BLUP) of each group mean is a precision-weighted compromise between
 * the group's own mean and the overall mean. lme4 does the same once it has estimated tau and sigma.
 */

export interface GroupSummary {
  /** Number of observations in the group. */
  n: number;
  /** Observed group mean (the no-pooling estimate). */
  mean: number;
}

/** Weight given to a group's own mean: tau^2 / (tau^2 + sigma^2 / n). 0 = complete pooling, 1 = no pooling. */
export function poolingWeight(n: number, tau: number, sigma: number): number {
  const between = tau * tau;
  const within = (sigma * sigma) / n;
  if (between === 0 && within === 0) return 1;
  return between / (between + within);
}

/**
 * Overall mean under the random-intercept model: groups weighted by 1 / (tau^2 + sigma^2 / n), the inverse variance
 * of their means. With tau = 0 this is the mean of all observations; as tau grows it tends to the mean of group means.
 */
export function pooledMean(groups: GroupSummary[], tau: number, sigma: number): number {
  let num = 0;
  let den = 0;
  for (const g of groups) {
    const w = 1 / (tau * tau + (sigma * sigma) / g.n);
    num += w * g.mean;
    den += w;
  }
  return num / den;
}

/** Partial-pooling estimate of each group mean. */
export function partialPooling(groups: GroupSummary[], tau: number, sigma: number): { mu: number; estimates: number[]; weights: number[] } {
  const mu = pooledMean(groups, tau, sigma);
  const weights = groups.map((g) => poolingWeight(g.n, tau, sigma));
  const estimates = groups.map((g, j) => weights[j] * g.mean + (1 - weights[j]) * mu);
  return { mu, estimates, weights };
}
