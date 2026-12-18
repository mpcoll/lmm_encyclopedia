/**
 * Data with one assumption of the linear mixed model violated at a time, for the "Assumptions, ranked" page (its demo
 * and data/sims/assumptions.sim.ts).
 *
 * Design: S participants × T trials in time order; a condition c = ±0.5 (half the trials each), randomized over
 * trials or in two counterbalanced blocks; a participant-level covariate w (standardized, true effect 0).
 *
 *   y = 500 + u0 + (β1 + u1) · c + 0 · w + e,   SD(u0) = 60, SD(u1) = slopeSD (default 40), SD(e) = 100 (on average)
 *
 * Every violation keeps these SDs, so only the shape or the dependence changes:
 *   skewedRE    u0, u1 = SD × (Exp(1) − 1)                   (skewness 2)
 *   bimodalRE   u0, u1 = SD × (±0.8 + 0.6 z)                 (two subgroups, equal halves)
 *   heavyResid  e = 100 × t₃ / √3                             (t with 3 df)
 *   skewedResid e = 100 × (Exp(1) − 1)                        (skewness 2, like response times)
 *   heteroCond  SD(e) = 100·√(2/(1+r²)) in A and r times that in B  (r = ratio)
 *   heteroSubj  SD(e) differs between participants: 100 × exp(s z) / √E[exp(2 s z)]
 *   ar1         e is AR(1) within participant with lag-1 correlation φ
 *   omitSlope   the data are correct; the analysis leaves out the random slope
 */
import { mulberry32, normal } from '../../../lib/lmm/random';
import type { Data } from '../../../lib/lmm/design';

export type Violation = 'none' | 'skewedRE' | 'bimodalRE' | 'heavyResid' | 'skewedResid' | 'heteroCond' | 'heteroSubj' | 'ar1' | 'omitSlope';

export interface ViolationSpec {
  violation: Violation;
  subjects: number;
  trials: number;
  /** True condition effect (0 for false-positive rates). */
  effect?: number;
  slopeSD?: number;
  /** Severity: SD ratio for heteroCond (default 3), log-SD s for heteroSubj (default 0.5), φ for ar1 (default 0.5). */
  severity?: number;
  /** Condition order: random over trials (default) or two blocks, counterbalanced across participants. */
  order?: 'random' | 'blocked';
}

export const TAU0 = 60;
export const SLOPE_SD = 40;
export const SIGMA = 100;
export const BETA0 = 500;

export const defaultSeverity: Partial<Record<Violation, number>> = { heteroCond: 3, heteroSubj: 0.5, ar1: 0.5 };

export const fullFormula = 'y ~ c + w + (1 + c | subj)';
export const formulaFor = (v: Violation) => (v === 'omitSlope' ? 'y ~ c + w + (1 | subj)' : fullFormula);

const pad = (k: number, n: number) => String(k + 1).padStart(String(n).length, '0');

/** One simulated dataset. Rows are in time order within participant (column `trial`). */
export function simulateViolation(spec: ViolationSpec, seed: number): { data: Data; u0: number[]; u1: number[] } {
  const { subjects: S, trials: T, violation: v } = spec;
  const slopeSD = spec.slopeSD ?? SLOPE_SD;
  const effect = spec.effect ?? 0;
  const sev = spec.severity ?? defaultSeverity[v] ?? 0;
  const rand = mulberry32(Math.imul(seed + 1, 0x9e3779b1) >>> 0);
  const z = normal(rand);
  const exp1 = () => -Math.log(1 - rand());
  const draw = (sd: number) => {
    if (v === 'skewedRE') return sd * (exp1() - 1);
    if (v === 'bimodalRE') return sd * ((rand() < 0.5 ? -0.8 : 0.8) + 0.6 * z());
    return sd * z();
  };
  const u0 = Array.from({ length: S }, () => draw(TAU0));
  const u1 = Array.from({ length: S }, () => draw(slopeSD));
  // Participant covariate: fixed across replicates (its own seed), standardized.
  const zw = normal(mulberry32(4242));
  const wRaw = Array.from({ length: S }, () => zw());
  const wm = wRaw.reduce((a, b) => a + b, 0) / S;
  const wsd = Math.sqrt(wRaw.reduce((a, b) => a + (b - wm) ** 2, 0) / (S - 1));
  const w = wRaw.map((x) => (x - wm) / wsd);
  const y: number[] = [];
  const c: number[] = [];
  const subj: string[] = [];
  const trial: number[] = [];
  const ww: number[] = [];
  const hA = Math.sqrt(2 / (1 + sev * sev));
  const subjScale = v === 'heteroSubj' ? Math.exp(sev * sev) : 1; // √E[exp(2 s z)] = exp(s²)
  for (let j = 0; j < S; j++) {
    // Condition sequence: half −0.5, half +0.5.
    const cs: number[] = Array.from({ length: T }, (_, t) => (t < T / 2 ? -0.5 : 0.5));
    if ((spec.order ?? 'random') === 'random') {
      // The trial order is part of the design: the same in every replicate, so one design matrix serves all fits.
      const ro = mulberry32(7919 + j);
      for (let t = T - 1; t > 0; t--) {
        const k = Math.floor(ro() * (t + 1));
        [cs[t], cs[k]] = [cs[k], cs[t]];
      }
    } else if (j % 2 === 1) cs.reverse();
    const sj = v === 'heteroSubj' ? Math.exp(sev * z()) / subjScale : 1;
    let prev = 0;
    for (let t = 0; t < T; t++) {
      let e: number;
      if (v === 'heavyResid') {
        const chi = z() ** 2 + z() ** 2 + z() ** 2;
        e = (SIGMA * z()) / Math.sqrt(chi / 3) / Math.sqrt(3);
      } else if (v === 'skewedResid') e = SIGMA * (exp1() - 1);
      else if (v === 'heteroCond') e = SIGMA * hA * (cs[t] > 0 ? sev : 1) * z();
      else if (v === 'heteroSubj') e = SIGMA * sj * z();
      else if (v === 'ar1') {
        e = t === 0 ? SIGMA * z() : sev * prev + SIGMA * Math.sqrt(1 - sev * sev) * z();
        prev = e;
      } else e = SIGMA * z();
      y.push(BETA0 + u0[j] + (effect + u1[j]) * cs[t] + e);
      c.push(cs[t]);
      subj.push(`p${pad(j, S)}`);
      trial.push(t + 1);
      ww.push(w[j]);
    }
  }
  return { data: { y, c, w: ww, subj, trial }, u0, u1 };
}
