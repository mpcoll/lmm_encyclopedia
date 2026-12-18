/**
 * Likelihood-ratio tests of variance components and the boundary problem (Self & Liang, 1987; Stram & Lee, 1994).
 *
 * Under H0 a variance is 0, on the edge of its parameter space, so the LRT statistic does not follow χ² with df equal
 * to the number of dropped parameters. For one variance (with no covariances) the null distribution is a 50:50
 * mixture of χ²₀ (a point mass at 0) and χ²₁; for a random slope with its covariance added to a random intercept it is
 * a 50:50 mixture of χ²₁ and χ²₂. These are large-sample results; in small samples the true null distribution can
 * differ, which is why exact (RLRsim) or parametric-bootstrap tests exist.
 */
import type { LmerFit } from './fit';
import { pChisqUpper } from './distributions';

export interface MixtureComponent {
  df: number;
  weight: number;
}

/** Upper-tail p-value of a mixture of χ² distributions (df 0 = point mass at 0). */
export function chibarPValue(stat: number, components: MixtureComponent[]): number {
  if (stat <= 0) return 1;
  return components.reduce((s, c) => s + c.weight * (c.df === 0 ? 0 : pChisqUpper(stat, c.df)), 0);
}

/** The usual 50:50 mixtures: one variance (χ²₀:χ²₁), a slope variance and its covariance (χ²₁:χ²₂). */
export const MIX_ONE_VARIANCE: MixtureComponent[] = [
  { df: 0, weight: 0.5 },
  { df: 1, weight: 0.5 },
];
export const MIX_SLOPE_AND_COVARIANCE: MixtureComponent[] = [
  { df: 1, weight: 0.5 },
  { df: 2, weight: 0.5 },
];

/** Critical value of a mixture at level alpha (bisection). */
export function chibarCritical(alpha: number, components: MixtureComponent[]): number {
  let lo = 1e-9;
  let hi = 100;
  for (let i = 0; i < 200; i++) {
    const mid = (lo + hi) / 2;
    if (chibarPValue(mid, components) > alpha) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

/**
 * The criterion (REML or ML, as the fit) of the same fixed effects with every random-effect variance set to 0, i.e.
 * the linear model: lme4's criterion at θ = 0 equals −2 log-likelihood (REML or ML) of lm().
 */
export function criterionWithoutRandom(fit: LmerFit): number {
  const s = fit.model.evaluate(fit.theta.map(() => 0));
  if (!s) throw new Error('Could not evaluate the model at θ = 0');
  return s.objective;
}

/** LRT statistic between two fits that differ only in their random effects (same fixed effects and criterion). */
export function lrtStatistic(small: { objective: number }, large: { objective: number }): number {
  return Math.max(0, small.objective - large.objective);
}
