/**
 * Effect sizes for linear mixed models.
 *
 *  - r2Nakagawa: marginal and conditional R² (Nakagawa & Schielzeth, 2013), with random slopes handled as in
 *    Johnson (2014) and Nakagawa, Johnson & Schielzeth (2017): the variance contributed by a random-effect term is the
 *    mean over observations of z_i' Σ z_i, where z_i is the observation's row of that term's model matrix. Matches
 *    performance::r2_nakagawa() / insight::get_variance() for linear mixed models.
 *  - standardizedDifferences: a mean difference divided by the several SDs one could use for a two-condition
 *    within-participant design with ±0.5 coding, to show why "Cohen's d" is not one number for a mixed model.
 */
import type { LmerFit } from './fit';

export interface R2 {
  marginal: number;
  conditional: number;
  /** Variance of the fixed-effects predictions, var(Xβ) with the n − 1 denominator. */
  varFixed: number;
  /** Sum of the random-effect variances (Johnson's average over observations for random slopes). */
  varRandom: number;
  varResidual: number;
}

export function r2Nakagawa(fit: LmerFit): R2 {
  const d = fit.model.design;
  const n = d.n;
  const p = d.X.cols;
  const xb = new Float64Array(n);
  for (let r = 0; r < n; r++) for (let j = 0; j < p; j++) xb[r] += d.X.data[r * p + j] * fit.beta[j];
  const mean = xb.reduce((a, b) => a + b, 0) / n;
  const varFixed = xb.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1);
  let varRandom = 0;
  d.re.forEach((t, ti) => {
    const vc = fit.varcorr[ti];
    const k = t.k;
    const S = vc.corr.map((row, i) => row.map((c, j) => c * vc.sd[i] * vc.sd[j]));
    let s = 0;
    for (let r = 0; r < n; r++) {
      const z = t.rowValues.subarray(r * k, (r + 1) * k);
      for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) s += z[i] * S[i][j] * z[j];
    }
    varRandom += s / n;
  });
  const varResidual = fit.sigma * fit.sigma;
  const total = varFixed + varRandom + varResidual;
  return { marginal: varFixed / total, conditional: (varFixed + varRandom) / total, varFixed, varRandom, varResidual };
}

export interface DVariant {
  id: string;
  label: string;
  /** The SD in the denominator. */
  sd: number;
  d: number;
}

/**
 * The effect of a two-level within-participant factor coded ±0.5 (so `effect` is the difference between the condition
 * means), divided by different SDs. `tau0` and `tau1` are the SDs of the participant intercepts and of the
 * participants' effects, `sigma` the residual SD and `trials` the number of trials per condition and participant.
 */
export function standardizedDifferences(effect: number, tau0: number, tau1: number, sigma: number, trials: number): DVariant[] {
  const v = (id: string, label: string, sd: number): DVariant => ({ id, label, sd, d: effect / sd });
  return [
    v('total', 'SD of a single observation, all components', Math.sqrt(tau0 * tau0 + (tau1 * tau1) / 4 + sigma * sigma)),
    v('resid', 'Residual SD only', sigma),
    v('means', 'SD of participants’ condition means', Math.sqrt(tau0 * tau0 + (tau1 * tau1) / 4 + (sigma * sigma) / trials)),
    v('dz', 'SD of participants’ difference scores (d_z)', Math.sqrt(tau1 * tau1 + (2 * sigma * sigma) / trials)),
    v('slope', 'SD of the true effect across participants', tau1),
  ];
}
