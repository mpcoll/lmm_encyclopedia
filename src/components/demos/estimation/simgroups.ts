/**
 * Simulated grouped data for the demos of the "Fitting the model" section: K groups (participants, sites, animals)
 * with n observations each, a random intercept per group, optional group-level covariates and an optional
 * within-group condition with a random slope. Seeded, so a demo shows the same data for the same settings.
 *
 *   y = β0 + Σ_k 0 · w_k[g] + u0[g] + (β1 + u1[g]) · c + ε,   u0 ~ N(0, τ0²), u1 ~ N(0, τ1²), ε ~ N(0, σ²)
 *
 * The group-level covariates w_k are standard normal noise with true coefficient 0: they only use up degrees of
 * freedom, which is what the ML vs REML demo needs.
 */
import { mulberry32, normal } from '../../../lib/lmm/random';
import type { Data } from '../../../lib/lmm/design';

export interface GroupSpec {
  groups: number;
  perGroup: number;
  tau: number;
  sigma: number;
  beta0?: number;
  /** Number of group-level noise covariates w1, w2, ... (true coefficients 0). */
  covariates?: number;
  /** Add a within-group condition c = ±0.5 (half the observations each) with this effect and slope SD. */
  effect?: number;
  slopeSD?: number;
}

const pad = (k: number, n: number) => String(k + 1).padStart(String(n).length, '0');

/** Layout columns (group labels, condition, covariates) that do not depend on the seed. */
export function groupLayout(spec: GroupSpec): Data {
  const n = spec.groups * spec.perGroup;
  const g: string[] = new Array(n);
  const c: number[] = new Array(n);
  for (let j = 0; j < spec.groups; j++)
    for (let i = 0; i < spec.perGroup; i++) {
      g[j * spec.perGroup + i] = `g${pad(j, spec.groups)}`;
      c[j * spec.perGroup + i] = i % 2 === 0 ? -0.5 : 0.5;
    }
  const data: Data = { y: new Array(n).fill(0), g };
  if (spec.effect !== undefined || spec.slopeSD) data.c = c;
  for (let k = 0; k < (spec.covariates ?? 0); k++) {
    // Fixed covariate values (seed independent of the replicate), standardized.
    const z = normal(mulberry32(7919 * (k + 1)));
    const w = Array.from({ length: spec.groups }, () => z());
    data[`w${k + 1}`] = Array.from({ length: n }, (_, r) => w[Math.floor(r / spec.perGroup)]);
  }
  return data;
}

/** One simulated outcome vector for the layout. Returns y and the true group effects. */
export function simulateGroups(spec: GroupSpec, seed: number): { y: Float64Array; u0: number[]; u1: number[] } {
  const z = normal(mulberry32(Math.imul(seed + 1, 0x9e3779b1) >>> 0));
  const u0 = Array.from({ length: spec.groups }, () => spec.tau * z());
  const u1 = Array.from({ length: spec.groups }, () => (spec.slopeSD ?? 0) * z());
  const n = spec.groups * spec.perGroup;
  const y = new Float64Array(n);
  for (let r = 0; r < n; r++) {
    const j = Math.floor(r / spec.perGroup);
    const c = (r % spec.perGroup) % 2 === 0 ? -0.5 : 0.5;
    const slope = spec.effect !== undefined || spec.slopeSD ? ((spec.effect ?? 0) + u1[j]) * c : 0;
    y[r] = (spec.beta0 ?? 0) + u0[j] + slope + spec.sigma * z();
  }
  return { y, u0, u1 };
}

/** Formula for the fixed part: intercept, covariates, and the condition if present. */
export function fixedPart(spec: GroupSpec): string {
  const terms = ['1'];
  for (let k = 0; k < (spec.covariates ?? 0); k++) terms.push(`w${k + 1}`);
  if (spec.effect !== undefined || spec.slopeSD) terms.push('c');
  return terms.join(' + ');
}
