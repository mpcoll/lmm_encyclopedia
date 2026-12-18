/**
 * Simple analyses of a two-condition effect measured within each of a few groups (sites, animals, schools), used by
 * the "Few groups" page to compare with mixed models:
 *
 *  - fixedGroupsTest: ordinary least squares with one fixed intercept per group, y ~ group + c (R: lm(y ~ g + c)).
 *    Inference is about these groups only; variation of the effect between groups is ignored.
 *  - pairedGroupTest: one difference (mean of c = +0.5 minus mean of c = −0.5) per group, then a one-sample t test
 *    with K − 1 df (R: t.test(d)). Equivalent to the fixed-effects model y ~ g * c tested against the g:c term in a
 *    balanced design; it generalizes to new groups.
 *
 * Both return the estimate, its standard error, the degrees of freedom and the two-sided p-value.
 */
import { pT2 } from './distributions';

export interface SimpleTest {
  estimate: number;
  se: number;
  df: number;
  p: number;
}

/** OLS of y on group indicators and c. `group` holds integer group indices 0..K−1; c is a numeric predictor. */
export function fixedGroupsTest(y: ArrayLike<number>, group: ArrayLike<number>, c: ArrayLike<number>): SimpleTest {
  const n = y.length;
  let K = 0;
  for (let i = 0; i < n; i++) K = Math.max(K, group[i] + 1);
  // Within-group centering removes the group intercepts (Frisch–Waugh–Lovell).
  const sy = new Float64Array(K);
  const sc = new Float64Array(K);
  const cnt = new Float64Array(K);
  for (let i = 0; i < n; i++) {
    sy[group[i]] += y[i];
    sc[group[i]] += c[i];
    cnt[group[i]]++;
  }
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    const g = group[i];
    const cc = c[i] - sc[g] / cnt[g];
    const yy = y[i] - sy[g] / cnt[g];
    sxx += cc * cc;
    sxy += cc * yy;
  }
  const b = sxy / sxx;
  let rss = 0;
  for (let i = 0; i < n; i++) {
    const g = group[i];
    const r = y[i] - sy[g] / cnt[g] - b * (c[i] - sc[g] / cnt[g]);
    rss += r * r;
  }
  const df = n - K - 1;
  const se = Math.sqrt(rss / df / sxx);
  return { estimate: b, se, df, p: pT2(b / se, df) };
}

/** One-sample t test on per-group differences between the conditions c > 0 and c < 0. */
export function pairedGroupTest(y: ArrayLike<number>, group: ArrayLike<number>, c: ArrayLike<number>): SimpleTest {
  let K = 0;
  for (let i = 0; i < y.length; i++) K = Math.max(K, group[i] + 1);
  const s = new Float64Array(2 * K);
  const m = new Float64Array(2 * K);
  for (let i = 0; i < y.length; i++) {
    const k = 2 * group[i] + (c[i] > 0 ? 1 : 0);
    s[k] += y[i];
    m[k]++;
  }
  const d = Array.from({ length: K }, (_, g) => s[2 * g + 1] / m[2 * g + 1] - s[2 * g] / m[2 * g]);
  const mean = d.reduce((a, v) => a + v, 0) / K;
  const sd = Math.sqrt(d.reduce((a, v) => a + (v - mean) ** 2, 0) / (K - 1));
  const se = sd / Math.sqrt(K);
  return { estimate: mean, se, df: K - 1, p: pT2(mean / se, K - 1) };
}
