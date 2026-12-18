/**
 * Normal-distribution helpers used by the inference pages (profile intervals, Tukey adjustment, TOST): the error
 * function, the normal CDF and quantile, the χ²₁ quantile, and log Γ. Accurate to about 1e-14 (series) and 1e-12
 * (continued fraction), checked against R in __tests__/normaldist.test.ts.
 */

/** Error function: Taylor series for |x| < 3, continued fraction for erfc beyond. */
export function erf(x: number): number {
  const s = Math.sign(x);
  const a = Math.abs(x);
  if (a < 3) {
    let term = a;
    let sum = a;
    for (let n = 1; n < 300; n++) {
      term *= (-a * a) / n;
      const add = term / (2 * n + 1);
      sum += add;
      if (Math.abs(add) < 1e-17 * Math.abs(sum)) break;
    }
    return (s * 2 * sum) / Math.sqrt(Math.PI);
  }
  return s * (1 - erfcLarge(a));
}

/** erfc(a) for a ≥ 3 by a continued fraction. */
function erfcLarge(a: number): number {
  let f = 0;
  for (let n = 80; n >= 1; n--) f = n / 2 / (a + f);
  return Math.exp(-a * a) / Math.sqrt(Math.PI) / (a + f);
}

/** Standard normal CDF Φ(z), accurate in both tails. */
export function pnorm(z: number): number {
  const x = z / Math.SQRT2;
  if (x < -3) return 0.5 * erfcLarge(-x);
  if (x > 3) return 1 - 0.5 * erfcLarge(x);
  return 0.5 * (1 + erf(x));
}

/** Standard normal density. */
export function dnorm(z: number): number {
  return Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
}

/** Upper-tail normal quantile: qNormUpper(0.025) = 1.959964. */
export function qNormUpper(p: number): number {
  let lo = -40;
  let hi = 40;
  for (let i = 0; i < 200; i++) {
    const mid = (lo + hi) / 2;
    if (1 - pnorm(mid) > p) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

/** χ²₁ quantile: qChisq1(0.95) = 3.841459. */
export function qChisq1(level: number): number {
  const z = qNormUpper((1 - level) / 2);
  return z * z;
}

/** log Γ(x) for x > 0 (Lanczos approximation, g = 7, n = 9). */
export function logGamma(x: number): number {
  const c = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
    12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - logGamma(1 - x);
  const xx = x - 1;
  let a = c[0];
  const t = xx + 7.5;
  for (let i = 1; i < 9; i++) a += c[i] / (xx + i);
  return 0.5 * Math.log(2 * Math.PI) + (xx + 0.5) * Math.log(t) - t + Math.log(a);
}
