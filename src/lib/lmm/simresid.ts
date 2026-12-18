/**
 * Simulation-based (scaled, "quantile") residuals, after the DHARMa package (Hartig): simulate many new responses
 * from the fitted model, and for each observation record where the observed value falls among its simulated values.
 * If the model is right, these probability-integral-transform (PIT) values are uniform on (0, 1), whatever the
 * outcome distribution, so one set of plots and tests serves LMMs and GLMMs alike.
 *
 *   u_i = #{ sims < y_i } / nsim, randomized between #{sims < y_i} and #{sims ≤ y_i} when there are ties
 *
 * Simulations either keep the conditional modes of the random effects and draw only new residuals (conditional, the
 * default of DHARMa since version 0.5.0, simulateREs = "conditional"), or draw new random effects as well
 * (unconditional: lme4's simulate() default and DHARMa's default before 0.5.0).
 */
import { simulate, type LmerFit } from './fit';
import { mulberry32, normal } from './random';
import { marginalFitted } from './diagnostics';

/** nsim simulated response vectors (rows = simulations). */
export function simulateResponses(fit: LmerFit, nsim: number, seed = 1, conditional = true): Float64Array[] {
  if (!conditional) return Array.from({ length: nsim }, (_, s) => simulate(fit, seed * 100003 + s));
  const z = normal(mulberry32(seed));
  return Array.from({ length: nsim }, () => Float64Array.from(fit.fitted, (v) => v + fit.sigma * z()));
}

/** Scaled residuals: the rank of each observation among its simulations, on (0, 1). */
export function scaledResiduals(y: ArrayLike<number>, sims: ArrayLike<number>[], seed = 1): number[] {
  const rand = mulberry32(seed);
  const nsim = sims.length;
  return Array.from({ length: y.length }, (_, i) => {
    let lo = 0;
    let le = 0;
    for (let s = 0; s < nsim; s++) {
      const v = sims[s][i];
      if (v < y[i]) lo++;
      if (v <= y[i]) le++;
    }
    const a = lo / nsim;
    const b = le / nsim;
    return a === b ? a : a + (b - a) * rand();
  });
}

/** Kolmogorov distribution P(K ≤ x) (asymptotic), as R's ks.test(..., exact = FALSE). */
function pKolmogorov(x: number): number {
  if (x <= 0) return 0;
  if (x < 1) {
    // Small x: the theta-function form converges fast.
    const z = -(Math.PI * Math.PI) / (8 * x * x);
    const w = Math.log(x);
    let s = 0;
    for (let k = 1; k < 200; k += 2) s += Math.exp(k * k * z - w);
    return (Math.sqrt(2 * Math.PI) * s);
  }
  let s = 0;
  for (let k = 1; k <= 100; k++) s += (k % 2 === 1 ? 1 : -1) * Math.exp(-2 * k * k * x * x);
  return 1 - 2 * s;
}

/** One-sample Kolmogorov–Smirnov test against the uniform distribution (asymptotic p-value). */
export function ksUniform(u: ArrayLike<number>): { D: number; p: number } {
  const s = Array.from(u).sort((a, b) => a - b);
  const n = s.length;
  let D = 0;
  for (let i = 0; i < n; i++) {
    const x = Math.min(1, Math.max(0, s[i]));
    D = Math.max(D, (i + 1) / n - x, x - i / n);
  }
  return { D, p: Math.min(1, Math.max(0, 1 - pKolmogorov(Math.sqrt(n) * D))) };
}

/**
 * Simulation-based dispersion test, as DHARMa's testDispersion(type = "DHARMa"): the variance of the observed
 * residuals around the fitted values, divided by the average variance of the simulated responses around the same
 * fitted values. Ratio > 1: the data vary more than the model predicts. Two-sided p from the simulated ratios.
 * DHARMa uses the population-level predictions Xβ̂ as the fitted values (predict(fit, re.form = ~0)).
 */
export function dispersionTest(y: ArrayLike<number>, sims: ArrayLike<number>[], fitted: ArrayLike<number>): { ratio: number; p: number } {
  const spread = (v: ArrayLike<number>) => {
    let m = 0;
    for (let i = 0; i < v.length; i++) m += v[i] - fitted[i];
    m /= v.length;
    let s = 0;
    for (let i = 0; i < v.length; i++) s += (v[i] - fitted[i] - m) ** 2;
    return s / (v.length - 1);
  };
  const obs = spread(y);
  const sim = sims.map(spread);
  const meanSim = sim.reduce((a, b) => a + b, 0) / sim.length;
  const geq = sim.filter((v) => v >= obs).length / sim.length;
  const leq = sim.filter((v) => v <= obs).length / sim.length;
  return { ratio: obs / meanSim, p: Math.min(1, 2 * Math.min(geq, leq)) };
}

/** Convenience: simulate, compute scaled residuals and the two tests for a fitted model. */
export function simulateResiduals(fit: LmerFit, nsim = 250, seed = 1, conditional = true) {
  const sims = simulateResponses(fit, nsim, seed, conditional);
  const y = fit.model.response.y;
  const u = scaledResiduals(y, sims, seed + 7);
  return { sims, u, ks: ksUniform(u), dispersion: dispersionTest(y, sims, marginalFitted(fit)) };
}
