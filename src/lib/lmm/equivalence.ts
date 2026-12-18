/**
 * Equivalence testing for one fixed-effect contrast: two one-sided tests (TOST; Schuirmann, 1987) with Satterthwaite's
 * degrees of freedom, and the matching 1 − 2α confidence interval. The effect is declared equivalent to zero (within
 * [lower, upper]) when both one-sided tests reject, which happens exactly when the 1 − 2α interval lies inside the
 * bounds.
 */
import type { LmerFit } from './fit';
import { contest1D } from './inference';
import { pT2, qT2 } from './distributions';

/** One-sided upper-tail p-value of a t statistic. */
function pUpper(t: number, df: number): number {
  const two = pT2(t, df);
  return t >= 0 ? two / 2 : 1 - two / 2;
}

export interface TostResult {
  estimate: number;
  se: number;
  df: number;
  /** p-value of H0: effect ≤ lower (against effect > lower). */
  pLower: number;
  /** p-value of H0: effect ≥ upper (against effect < upper). */
  pUpper: number;
  /** The TOST p-value: the larger of the two. */
  p: number;
  /** The (1 − 2α) confidence interval. */
  ciLower: number;
  ciUpper: number;
  equivalent: boolean;
}

export function tostFromEstimate(estimate: number, se: number, df: number, lower: number, upper: number, alpha = 0.05): TostResult {
  const pL = pUpper((estimate - lower) / se, df);
  const pU = pUpper((upper - estimate) / se, df);
  const crit = qT2(2 * alpha, df);
  const p = Math.max(pL, pU);
  return { estimate, se, df, pLower: pL, pUpper: pU, p, ciLower: estimate - crit * se, ciUpper: estimate + crit * se, equivalent: p < alpha };
}

/** TOST for the contrast L'β of a fitted model (Satterthwaite df). */
export function tost(fit: LmerFit, L: number[], lower: number, upper: number, alpha = 0.05): TostResult {
  const c = contest1D(fit, L);
  return tostFromEstimate(c.estimate, c.se, c.df, lower, upper, alpha);
}

/**
 * BIC approximation to the Bayes factor in favour of the smaller model (Wagenmakers, 2007): BF01 ≈ exp((BIC1 − BIC0)/2).
 * Both fits must be ML fits of the same data. It corresponds to a "unit-information" prior on the extra parameters.
 */
export function bicBF01(fit0: { BIC: number }, fit1: { BIC: number }): number {
  return Math.exp((fit1.BIC - fit0.BIC) / 2);
}
