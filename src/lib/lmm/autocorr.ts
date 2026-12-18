/**
 * Serial dependence of residuals within groups: the empirical autocorrelation function pooled over groups (as nlme's
 * ACF() for an lme fit), and AR(1) noise for simulations.
 *
 *   ACF(k) = [ Σ_g Σ_t r_gt r_g,t+k / N_k ] / [ Σ_g Σ_t r_gt² / N_0 ]
 *
 * where N_k is the number of pairs at lag k across all groups. Observations must be in time order within each group.
 */
export function acfWithin(resid: ArrayLike<number>, group: ArrayLike<string | number>, maxLag = 10): { lag: number; acf: number; pairs: number }[] {
  const byGroup = new Map<string, number[]>();
  for (let i = 0; i < resid.length; i++) {
    const g = String(group[i]);
    let a = byGroup.get(g);
    if (!a) byGroup.set(g, (a = []));
    a.push(resid[i]);
  }
  const sums = new Array(maxLag + 1).fill(0);
  const counts = new Array(maxLag + 1).fill(0);
  for (const r of byGroup.values())
    for (let k = 0; k <= maxLag; k++)
      for (let t = 0; t + k < r.length; t++) {
        sums[k] += r[t] * r[t + k];
        counts[k]++;
      }
  const c0 = sums[0] / counts[0];
  return sums.map((s, k) => ({ lag: k, acf: counts[k] > 0 ? s / counts[k] / c0 : NaN, pairs: counts[k] }));
}

/** Stationary AR(1) series of length n with innovation scaled so the marginal SD is `sd`. */
export function ar1(n: number, phi: number, sd: number, z: () => number): number[] {
  const out = new Array(n);
  const innov = sd * Math.sqrt(1 - phi * phi);
  out[0] = sd * z();
  for (let t = 1; t < n; t++) out[t] = phi * out[t - 1] + innov * z();
  return out;
}

/** Lag-1 autocorrelation of the residuals, pooled within groups. */
export function lag1(resid: ArrayLike<number>, group: ArrayLike<string | number>): number {
  return acfWithin(resid, group, 1)[1].acf;
}
