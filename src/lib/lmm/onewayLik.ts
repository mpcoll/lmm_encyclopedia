/**
 * Closed-form likelihood of the random-intercept ("one-way random effects") model
 *   y_ij = μ + u_j + e_ij,   u_j ~ N(0, τ²),   e_ij ~ N(0, σ²),
 * as a function of (τ, σ), with μ profiled out (set to its GLS estimate given τ and σ). Cheap enough to evaluate on a
 * grid in the browser, for plotting likelihood surfaces. Matches lme4's deviance and REML criterion (see the tests).
 *
 * Group j contributes through n_j, its mean ȳ_j and its within sum of squares SS_j = Σ_i (y_ij − ȳ_j)²:
 *   −2 log L = Σ_j [ n_j log 2π + (n_j − 1) log σ² + log(σ² + n_j τ²) + SS_j / σ² + n_j (ȳ_j − μ)² / (σ² + n_j τ²) ]
 * REML adds log Σ_j n_j / (σ² + n_j τ²) − log 2π (one fixed effect).
 */

export interface GroupStats {
  n: number;
  mean: number;
  /** Within-group sum of squares around the group mean. */
  ss: number;
}

export function groupStats(y: ArrayLike<number>, group: ArrayLike<string | number>): GroupStats[] {
  const index = new Map<string | number, number>();
  const n: number[] = [];
  const s: number[] = [];
  const s2: number[] = [];
  for (let i = 0; i < y.length; i++) {
    let j = index.get(group[i]);
    if (j === undefined) {
      j = n.length;
      index.set(group[i], j);
      n.push(0);
      s.push(0);
      s2.push(0);
    }
    n[j]++;
    s[j] += y[i];
  }
  const means = s.map((v, j) => v / n[j]);
  for (let i = 0; i < y.length; i++) {
    const j = index.get(group[i])!;
    s2[j] += (y[i] - means[j]) ** 2;
  }
  return n.map((nj, j) => ({ n: nj, mean: means[j], ss: s2[j] }));
}

/** GLS estimate of μ given τ and σ: group means weighted by n_j / (σ² + n_j τ²). */
export function onewayMu(groups: GroupStats[], tau: number, sigma: number): number {
  let num = 0;
  let den = 0;
  for (const g of groups) {
    const w = g.n / (sigma * sigma + g.n * tau * tau);
    num += w * g.mean;
    den += w;
  }
  return num / den;
}

/** Log-likelihood (ML) or REML log-likelihood at (τ, σ), with μ at its GLS estimate. */
export function onewayLogLik(groups: GroupStats[], tau: number, sigma: number, REML = false): number {
  const s2 = sigma * sigma;
  const t2 = tau * tau;
  const mu = onewayMu(groups, tau, sigma);
  let dev = 0;
  let info = 0;
  for (const g of groups) {
    const v = s2 + g.n * t2;
    dev += g.n * Math.log(2 * Math.PI) + (g.n - 1) * Math.log(s2) + Math.log(v) + g.ss / s2 + (g.n * (g.mean - mu) ** 2) / v;
    info += g.n / v;
  }
  if (REML) dev += Math.log(info) - Math.log(2 * Math.PI);
  return -dev / 2;
}

/** Maximize over σ for a fixed τ (golden-section search on log σ within [lo, hi]). Returns σ and the log-likelihood. */
export function profileSigma(groups: GroupStats[], tau: number, REML: boolean, lo: number, hi: number): { sigma: number; logLik: number } {
  const f = (ls: number) => -onewayLogLik(groups, tau, Math.exp(ls), REML);
  let a = Math.log(lo);
  let b = Math.log(hi);
  const r = (Math.sqrt(5) - 1) / 2;
  let c = b - r * (b - a);
  let d = a + r * (b - a);
  let fc = f(c);
  let fd = f(d);
  for (let it = 0; it < 80 && b - a > 1e-9; it++) {
    if (fc < fd) {
      b = d;
      d = c;
      fd = fc;
      c = b - r * (b - a);
      fc = f(c);
    } else {
      a = c;
      c = d;
      fc = fd;
      d = a + r * (b - a);
      fd = f(d);
    }
  }
  const sigma = Math.exp((a + b) / 2);
  return { sigma, logLik: onewayLogLik(groups, tau, sigma, REML) };
}
