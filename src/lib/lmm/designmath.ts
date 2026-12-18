/**
 * Closed-form design calculations for the "Design & data" pages: how the variance of an estimate depends on the
 * numbers of participants, trials and items, the design effect of clustered samples, and the false-positive rate of
 * an analysis that treats stimuli as fixed. All formulas are for balanced designs with known variances; the pages
 * check them against simulations fitted with lmer.
 */
import { pT2, qT2 } from './distributions';

/**
 * Variance of the estimated average of a participant-level quantity (a mean level, or an effect) when S participants
 * each contribute n observations: Var = (τ² + σ²/n) / S, where τ is the SD of the true quantity across participants
 * and σ²/n the sampling variance of one participant's own estimate.
 */
export function varTwoLevel(tau: number, sigma: number, n: number, S: number): number {
  return (tau * tau + (sigma * sigma) / n) / S;
}

/**
 * Number of observations per participant that minimizes Var = (τ² + σ²/n)/S for a fixed budget
 * S × (costParticipant + n), with the cost of one observation set to 1: n* = (σ/τ) √costParticipant.
 * Returns Infinity when τ = 0 and costParticipant > 0 (between-participant variance does not matter then).
 */
export function optimalPerGroup(tau: number, sigma: number, costParticipant: number): number {
  if (tau <= 0) return costParticipant > 0 ? Infinity : 1;
  return (sigma / tau) * Math.sqrt(costParticipant);
}

/** Kish's design effect for a mean (or a cluster-level predictor) with clusters of size m: 1 + (m − 1) × ICC. */
export function designEffect(m: number, icc: number): number {
  return 1 + (m - 1) * icc;
}

/**
 * Design effect with unequal cluster sizes (Eldridge, Ashby & Kerry, 2006): 1 + ((cv² + 1) m̄ − 1) × ICC, where m̄ is
 * the mean cluster size and cv the coefficient of variation of the cluster sizes.
 */
export function designEffectUnequal(meanSize: number, cv: number, icc: number): number {
  return 1 + ((cv * cv + 1) * meanSize - 1) * icc;
}

/**
 * Design effect for the effect of a two-level predictor that varies within clusters (coded ±0.5, half of each
 * cluster's m observations in each condition), relative to ordinary regression on all observations:
 * 1 + (m − 1) ρ₁ − ρ₀, where, with total variance V = τ₀² + τ₁²/4 + σ², ρ₀ = τ₀²/V is the share of the random
 * intercepts and ρ₁ = (τ₁²/4)/V the share of the random slopes. Below 1 when slopes do not vary: a within-cluster
 * comparison removes the intercept variance.
 */
export function designEffectWithin(m: number, rho0: number, rho1: number): number {
  return 1 + (m - 1) * rho1 - rho0;
}

export interface BetweenItemsSpec {
  nSubj: number;
  /** Total number of items, half in each condition. */
  nItem: number;
  /** SD of the item intercepts. */
  itemSD: number;
  /** SD of the participants' condition effects (random slopes). */
  subjSlopeSD: number;
  /** Trial-level residual SD. */
  sigma: number;
  alpha?: number;
}

/**
 * Variance components of the estimated condition effect in Clark's design: every participant sees every item once,
 * and each item belongs to one condition (c = ±0.5). The estimate is the difference between the condition means.
 */
export function betweenItemsVariance(s: BetweenItemsSpec): { items: number; participants: number; residual: number; total: number } {
  const items = (4 * s.itemSD * s.itemSD) / s.nItem;
  const participants = (s.subjSlopeSD * s.subjSlopeSD) / s.nSubj;
  const residual = (4 * s.sigma * s.sigma) / (s.nSubj * s.nItem);
  return { items, participants, residual, total: items + participants + residual };
}

/**
 * False-positive rate of the by-participant analysis (a paired t test on participants' condition means, F1) in
 * Clark's design when the true effect is 0. The F1 statistic is √r × t(S − 1), where r is the true variance of the
 * estimate over the variance F1 assumes (which leaves out the item term), so the rate is exact for normal data:
 * P(|t(S − 1)| > t_crit / √r). A mixed model with participants as the only random factor behaves almost identically
 * in a balanced design.
 */
export function itemsAsFixedFalsePositive(s: BetweenItemsSpec): number {
  const v = betweenItemsVariance(s);
  const assumed = v.participants + v.residual;
  const r = v.total / assumed;
  const df = s.nSubj - 1;
  return pT2(qT2(s.alpha ?? 0.05, df) / Math.sqrt(r), df);
}

/**
 * The REML fit of y ~ 1 + (1 | g) for balanced data (S groups of n ≥ 2 observations, rows grouped by group), in
 * closed form: the estimate is the grand mean, τ̂² = max(0, (MSB − MSW)/n), and the reported SE is √(MSB/(Sn)), or
 * √(σ̂²/(Sn)) with σ̂² = SS_total/(Sn − 1) when τ̂² is truncated at 0. Identical to lme4 for balanced data, and fast
 * enough to repeat thousands of times in a demo.
 */
export function balancedInterceptREML(y: ArrayLike<number>, S: number, n: number): { estimate: number; se: number; tau: number; sigma: number } {
  let grand = 0;
  for (let i = 0; i < S * n; i++) grand += y[i];
  grand /= S * n;
  let ssb = 0;
  let ssw = 0;
  for (let s = 0; s < S; s++) {
    let m = 0;
    for (let k = 0; k < n; k++) m += y[s * n + k];
    m /= n;
    ssb += n * (m - grand) ** 2;
    for (let k = 0; k < n; k++) ssw += (y[s * n + k] - m) ** 2;
  }
  const msb = ssb / (S - 1);
  const msw = ssw / (S * (n - 1));
  if (msb > msw) {
    return { estimate: grand, se: Math.sqrt(msb / (S * n)), tau: Math.sqrt((msb - msw) / n), sigma: Math.sqrt(msw) };
  }
  const s2 = (ssb + ssw) / (S * n - 1);
  return { estimate: grand, se: Math.sqrt(s2 / (S * n)), tau: 0, sigma: Math.sqrt(s2) };
}
