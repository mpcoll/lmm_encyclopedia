/**
 * Trials in time order with AR(1) noise, for the "Residual autocorrelation" page (its demo and
 * data/sims/autocorrelation.sim.ts).
 *
 *   y = 500 + u0 + 0 · c + 0 · trial + e,   SD(u0) = 60,   e AR(1) within participant, lag-1 correlation φ, SD 100
 *
 * No true effect of condition or of time, and no random slopes, so with φ = 0 the model y ~ c + trial + (1 | subj) is
 * correct. c = ±0.5 is randomized over trials (the same order in every replicate), alternates in blocks of 10 trials,
 * or switches once at half time; the starting condition alternates between participants. trial is the trial number
 * centred and divided by the number of trials (from −0.5 to 0.5).
 */
import { mulberry32, normal } from '../../../lib/lmm/random';
import { ar1 } from '../../../lib/lmm/autocorr';

export type Order = 'random' | 'blocks' | 'halves';

export interface AutocorrSpec {
  subjects: number;
  trials: number;
  phi: number;
  order: Order;
}

export const TAU0 = 60;
export const SIGMA = 100;

/** The design columns (participant, condition, trial), which do not depend on the seed. */
export function autocorrLayout(spec: AutocorrSpec): { c: number[]; trial: number[]; subj: string[] } {
  const { subjects: S, trials: T, order } = spec;
  const c: number[] = [];
  const trial: number[] = [];
  const subj: string[] = [];
  for (let j = 0; j < S; j++) {
    let cs: number[];
    if (order === 'random') {
      cs = Array.from({ length: T }, (_, t) => (t < T / 2 ? -0.5 : 0.5));
      const ro = mulberry32(31337 + j);
      for (let t = T - 1; t > 0; t--) {
        const k = Math.floor(ro() * (t + 1));
        [cs[t], cs[k]] = [cs[k], cs[t]];
      }
    } else if (order === 'blocks') cs = Array.from({ length: T }, (_, t) => (Math.floor(t / 10) % 2 === 0 ? -0.5 : 0.5));
    else cs = Array.from({ length: T }, (_, t) => (t < T / 2 ? -0.5 : 0.5));
    if (order !== 'random' && j % 2 === 1) cs = cs.map((v) => -v);
    for (let t = 0; t < T; t++) {
      c.push(cs[t]);
      trial.push((t - (T - 1) / 2) / T);
      subj.push(`p${String(j + 1).padStart(String(S).length, '0')}`);
    }
  }
  return { c, trial, subj };
}

export function simulateAutocorr(spec: AutocorrSpec, seed: number): number[] {
  const z = normal(mulberry32(Math.imul(seed + 11, 0x9e3779b1) >>> 0));
  const y: number[] = [];
  for (let j = 0; j < spec.subjects; j++) {
    const u0 = TAU0 * z();
    const e = ar1(spec.trials, spec.phi, SIGMA, z);
    for (let t = 0; t < spec.trials; t++) y.push(500 + u0 + e[t]);
  }
  return y;
}
