/**
 * Confidence intervals for the standard deviations of random effects, for models whose random-effect terms are all
 * scalar (random intercepts, or single uncorrelated slopes): (1 | subj) + (1 | item), (1 | g), ...
 *
 *  - profile likelihood, as lme4's confint(method = "profile"): the ML deviance is minimized over all other variance
 *    parameters for each fixed value of one SD, and the interval is where the profiled deviance is within
 *    qchisq(level, 1) of its minimum. lme4 profiles the ML deviance even for REML fits, and so does this module;
 *  - Wald: estimate ± z · SE, with the SE from the Hessian of the deviance in the (SD, σ) parametrization at the
 *    estimate (the fit's own criterion: REML or ML).
 *
 * Parametric-bootstrap intervals need only simulate() and refit() (see fit.ts).
 */
import { refit, type LmerFit } from './fit';
import { hessian } from './inference';
import { cholesky, cholInverse, fromRows, toRows } from './linalg';
import { minimize } from './optimize';
import { qChisq1, qNormUpper } from './normaldist';

export { qChisq1, qNormUpper };

function assertScalar(fit: LmerFit) {
  if (fit.model.design.re.some((t) => t.k !== 1)) throw new Error('Profiles are implemented for scalar random-effect terms only');
}

/** The same model refitted by maximum likelihood (or the fit itself if it is ML). */
export function mlVersion(fit: LmerFit): LmerFit {
  return fit.REML ? refit(fit, fit.model.response.y, { REML: false }) : fit;
}

/** Deviance (−2 log-likelihood, or the REML criterion for REML models) at given SDs of the random effects and σ. */
export function devianceSD(fit: LmerFit, sds: number[], sigma: number): number {
  return fit.model.deviance(
    sds.map((s) => s / sigma),
    sigma,
  );
}

/** Estimated SDs of the random-effect terms, in the order of the terms. */
export function termSDs(fit: LmerFit): number[] {
  return fit.varcorr.map((v) => v.sd[0]);
}

/**
 * ML deviance profiled for the SD of term `term` fixed at `value`: minimized over σ and the other terms' SDs.
 * `fit` must be an ML fit (use mlVersion()).
 */
export function profiledDeviance(fit: LmerFit, term: number, value: number): number {
  if (fit.REML) throw new Error('Pass an ML fit (mlVersion(fit))');
  assertScalar(fit);
  const sds = termSDs(fit);
  const others = sds.map((_, j) => j).filter((j) => j !== term);
  const s0 = fit.sigma;
  // Free parameters, relative to σ̂: σ / σ̂ and the other SDs / σ̂.
  const unpack = (x: number[]) => {
    const all = [...sds];
    all[term] = value;
    others.forEach((j, i) => (all[j] = x[1 + i] * s0));
    return { all, sigma: x[0] * s0 };
  };
  const f = (x: number[]) => {
    if (x[0] <= 0) return Infinity;
    const { all, sigma } = unpack(x);
    return devianceSD(fit, all, sigma);
  };
  const x0 = [1, ...others.map((j) => sds[j] / s0)];
  const lower = [1e-6, ...others.map(() => 0)];
  let best = minimize(f, x0, { lower, step: 0.1, ftol: 1e-12, xtol: 1e-10 });
  // A second start guards against a poor first simplex when the profiled value is far from the estimate.
  const again = minimize(f, best.x.map((v, i) => (i === 0 ? v * 1.05 : v + 0.05)), { lower, step: 0.05, ftol: 1e-12, xtol: 1e-10 });
  if (again.value < best.value) best = again;
  return best.value;
}

export interface ProfilePoint {
  value: number;
  /** Profiled ML deviance minus its minimum. */
  delta: number;
}

/** The profiled deviance on a grid of values of one SD (as differences from the ML minimum). */
export function profileSD(fitML: LmerFit, term: number, values: number[]): ProfilePoint[] {
  const dmin = fitML.objective;
  return values.map((value) => ({ value, delta: Math.max(0, profiledDeviance(fitML, term, value) - dmin) }));
}

export interface Interval {
  lower: number;
  upper: number;
}

/**
 * Profile-likelihood interval for the SD of one term (lme4's confint(method = "profile")). `fitML` must be an ML
 * fit. The lower limit is 0 when the profiled deviance at SD = 0 is within the cut-off.
 */
export function profileCI(fitML: LmerFit, term: number, level = 0.95): Interval {
  const cut = qChisq1(level);
  const est = termSDs(fitML)[term];
  const dmin = fitML.objective;
  const g = (v: number) => profiledDeviance(fitML, term, v) - dmin - cut;
  const bisect = (a: number, b: number) => {
    // g(a) and g(b) have opposite signs.
    let ga = g(a);
    for (let i = 0; i < 60; i++) {
      const m = (a + b) / 2;
      const gm = g(m);
      if (Math.sign(gm) === Math.sign(ga)) {
        a = m;
        ga = gm;
      } else b = m;
      if (Math.abs(b - a) < 1e-7 * Math.max(1, est)) break;
    }
    return (a + b) / 2;
  };
  const lower = g(0) <= 0 ? 0 : bisect(0, est);
  let hi = Math.max(est, fitML.sigma * 0.05) * 2;
  for (let i = 0; i < 60 && g(hi) < 0; i++) hi *= 2;
  const upper = bisect(Math.max(est, 1e-9), hi);
  return { lower, upper };
}

export interface WaldSD {
  /** Estimated SDs of the terms, then σ. */
  estimate: number[];
  /** Their standard errors (NaN when the Hessian is not positive definite, e.g. at an SD of 0). */
  se: number[];
}

/**
 * Wald standard errors of the SDs (and σ) from the observed information: 2 H⁻¹, with H the Hessian of the fit's
 * criterion (ML deviance or REML criterion) in the (SD₁, …, SD_m, σ) parametrization.
 */
export function waldSD(fit: LmerFit): WaldSD {
  assertScalar(fit);
  const sds = termSDs(fit);
  const x = [...sds, fit.sigma];
  const m = sds.length;
  const f = (v: number[]) => (v[m] <= 0 ? Infinity : devianceSD(fit, v.slice(0, m), v[m]));
  if (sds.some((s) => s < 1e-6 * fit.sigma)) return { estimate: x, se: x.map(() => NaN) };
  const H = hessian(f, x);
  const L = cholesky(fromRows(H));
  if (!L) return { estimate: x, se: x.map(() => NaN) };
  const V = toRows(cholInverse(L)).map((row) => row.map((v) => 2 * v));
  return { estimate: x, se: V.map((row, i) => Math.sqrt(row[i])) };
}

/** Wald interval estimate ± z SE (not truncated at zero, so a negative lower limit shows the problem). */
export function waldCI(estimate: number, se: number, level = 0.95): Interval {
  const z = qNormUpper((1 - level) / 2);
  return { lower: estimate - z * se, upper: estimate + z * se };
}

/** Percentile interval of a sample (type 7 quantiles, as R's quantile()). */
export function percentileCI(values: number[], level = 0.95): Interval {
  const s = values.filter(Number.isFinite).sort((a, b) => a - b);
  const q = (p: number) => {
    const h = (s.length - 1) * p;
    const lo = Math.floor(h);
    return s[lo] + (h - lo) * ((s[Math.min(lo + 1, s.length - 1)] ?? s[lo]) - s[lo]);
  };
  return { lower: q((1 - level) / 2), upper: q(1 - (1 - level) / 2) };
}
