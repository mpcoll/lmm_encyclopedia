/**
 * Within- and between-unit relationships in clustered data, for the "Within- vs between-unit effects" demo.
 *
 *   x_ij = c_j + e^x_ij                         (c_j: unit j's own average of x)
 *   y_ij = b0 + βB (c_j − μx) + βW (x_ij − c_j) + u_j + e_ij
 *
 * βW is the within-unit effect (what happens to y when a unit's x is higher than usual for that unit), βB the
 * between-unit effect (how units with higher average x differ in average y). They are free to differ in size and sign.
 */
import { mulberry32, normal } from './random';

export interface WithinBetweenSpec {
  nUnits: number;
  nPerUnit: number;
  /** Mean of x and the SDs of the unit averages of x and of x around each unit's average. */
  muX: number;
  sdXBetween: number;
  sdXWithin: number;
  b0: number;
  betaWithin: number;
  betaBetween: number;
  /** SD of the unit intercepts not explained by the unit's average x, and residual SD. */
  tau: number;
  sigma: number;
}

export interface WithinBetweenData {
  unit: string[];
  x: number[];
  y: number[];
  levels: string[];
}

/** Standardized draws in a fixed order (per unit: c, u, then max(nPerUnit, maxN) pairs), rescaled by the spec. */
export function simulateWithinBetween(spec: WithinBetweenSpec, seed: number, maxN = 60): WithinBetweenData {
  const z = normal(mulberry32(seed));
  const unit: string[] = [];
  const x: number[] = [];
  const y: number[] = [];
  const levels: string[] = [];
  for (let j = 0; j < spec.nUnits; j++) {
    const lv = `U${String(j + 1).padStart(2, '0')}`;
    levels.push(lv);
    const c = spec.muX + spec.sdXBetween * z();
    const u = spec.tau * z();
    const pairs = Array.from({ length: Math.max(maxN, spec.nPerUnit) }, () => [z(), z()]);
    for (let i = 0; i < spec.nPerUnit; i++) {
      const xi = c + spec.sdXWithin * pairs[i][0];
      unit.push(lv);
      x.push(xi);
      y.push(spec.b0 + spec.betaBetween * (c - spec.muX) + spec.betaWithin * (xi - c) + u + spec.sigma * pairs[i][1]);
    }
  }
  return { unit, x, y, levels };
}

export interface WithinBetweenSummary {
  levels: string[];
  meanX: number[];
  meanY: number[];
  /** Pooled within-unit slope: y on x after removing each unit's means (the "fixed effects" estimator). */
  within: number;
  /** Slope of the unit means of y on the unit means of x, one point per unit. */
  between: number;
  /** Ordinary least-squares slope of y on x, ignoring units. */
  pooled: number;
  /** Within-unit and between-unit sums of squares and cross-products (between ones weighted by unit size). */
  Wxx: number;
  Wxy: number;
  Bxx: number;
  Bxy: number;
}

export function withinBetween(x: ArrayLike<number>, y: ArrayLike<number>, unit: string[]): WithinBetweenSummary {
  const levels = [...new Set(unit)].sort();
  const index = new Map(levels.map((l, i) => [l, i]));
  const k = levels.length;
  const n = new Float64Array(k);
  const sx = new Float64Array(k);
  const sy = new Float64Array(k);
  for (let i = 0; i < unit.length; i++) {
    const j = index.get(unit[i])!;
    n[j]++;
    sx[j] += x[i];
    sy[j] += y[i];
  }
  const meanX = Array.from(sx, (v, j) => v / n[j]);
  const meanY = Array.from(sy, (v, j) => v / n[j]);
  const N = unit.length;
  let gx = 0;
  let gy = 0;
  for (let i = 0; i < N; i++) {
    gx += x[i];
    gy += y[i];
  }
  gx /= N;
  gy /= N;
  let Wxx = 0;
  let Wxy = 0;
  let Txx = 0;
  let Txy = 0;
  for (let i = 0; i < N; i++) {
    const j = index.get(unit[i])!;
    Wxx += (x[i] - meanX[j]) ** 2;
    Wxy += (x[i] - meanX[j]) * (y[i] - meanY[j]);
    Txx += (x[i] - gx) ** 2;
    Txy += (x[i] - gx) * (y[i] - gy);
  }
  let Bxx = 0;
  let Bxy = 0;
  // Unweighted regression of unit means (one point per unit).
  const mx = meanX.reduce((a, b) => a + b, 0) / k;
  const my = meanY.reduce((a, b) => a + b, 0) / k;
  let uxx = 0;
  let uxy = 0;
  for (let j = 0; j < k; j++) {
    Bxx += n[j] * (meanX[j] - gx) ** 2;
    Bxy += n[j] * (meanX[j] - gx) * (meanY[j] - gy);
    uxx += (meanX[j] - mx) ** 2;
    uxy += (meanX[j] - mx) * (meanY[j] - my);
  }
  return { levels, meanX, meanY, within: Wxy / Wxx, between: uxy / uxx, pooled: Txy / Txx, Wxx, Wxy, Bxx, Bxy };
}
