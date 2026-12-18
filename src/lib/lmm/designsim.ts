/**
 * Data generators for the "Design & data" demos and the simulations quoted on those pages. Each returns a plain
 * long-format data table (one row per observation) that `lmer` accepts, and is deterministic in its seed.
 */
import type { Data } from './design';
import { mulberry32, normal } from './random';

export interface SchoolsSpec {
  nSchool: number;
  classesPerSchool: number;
  pupilsPerClass: number;
  mean: number;
  schoolSD: number;
  classSD: number;
  sigma: number;
  /** Effect of a class-level teaching method (half of each school's classes get method B). */
  methodEffect: number;
}

/**
 * Pupils in classes in schools. Classes are labelled twice: `class` reuses the labels 1, 2, … in every school (the
 * common coding that makes lme4 treat class as crossed with school) and `classid` is unique (school_class).
 * The teaching method is assigned at random to half of the classes within each school.
 */
export function simulateSchools(spec: SchoolsSpec, seed: number): Data {
  const rand = mulberry32(seed);
  const z = normal(rand);
  const score: number[] = [];
  const school: string[] = [];
  const cls: string[] = [];
  const classid: string[] = [];
  const method: number[] = [];
  const pad = (k: number) => String(k + 1).padStart(2, '0');
  for (let s = 0; s < spec.nSchool; s++) {
    const uS = spec.schoolSD * z();
    // Random half of the classes get method B (+0.5), the rest method A (−0.5).
    const order = Array.from({ length: spec.classesPerSchool }, (_, k) => k);
    for (let k = order.length - 1; k > 0; k--) {
      const j = Math.floor(rand() * (k + 1));
      [order[k], order[j]] = [order[j], order[k]];
    }
    const isB = new Array(spec.classesPerSchool).fill(false);
    order.slice(0, Math.floor(spec.classesPerSchool / 2)).forEach((k) => (isB[k] = true));
    for (let c = 0; c < spec.classesPerSchool; c++) {
      const uC = spec.classSD * z();
      const m = isB[c] ? 0.5 : -0.5;
      for (let p = 0; p < spec.pupilsPerClass; p++) {
        score.push(spec.mean + uS + uC + spec.methodEffect * m + spec.sigma * z());
        school.push(`S${pad(s)}`);
        cls.push(String(c + 1));
        classid.push(`S${pad(s)}_${c + 1}`);
        method.push(m);
      }
    }
  }
  return { score, school, class: cls, classid, method };
}

export type DropoutMechanism = 'none' | 'MCAR' | 'MAR' | 'MNAR';

export interface DropoutSpec {
  nSubj: number;
  /** Number of waves (time = 0, 1, …, waves − 1). */
  waves: number;
  beta0: number;
  /** Average change per wave. */
  beta1: number;
  /** SDs of the participant intercepts and slopes (uncorrelated). */
  sd0: number;
  sd1: number;
  sigma: number;
  mechanism: DropoutMechanism;
  /** Baseline probability of dropping out before each wave after the first. */
  rate: number;
  /**
   * Log-odds change of dropping out per SD of the outcome: under MAR the outcome at the previous (observed) wave,
   * under MNAR the outcome at the wave about to be missed. Positive: high scores drop out.
   */
  strength: number;
}

/**
 * Longitudinal data with monotone dropout (once a participant misses a wave, they miss all later ones). Returns the complete data (`y_full`) and the observed data (`y`, null
 * once a participant has dropped out), with `time`, `subj` and `completer` (1 if all waves were observed).
 */
export function simulateDropout(spec: DropoutSpec, seed: number): Data & { y: (number | null)[]; y_full: number[]; time: number[]; subj: string[]; completer: number[] } {
  const z = normal(mulberry32(seed));
  // A separate stream for the dropout decisions, so the same seed gives the same people under every mechanism.
  const drop = mulberry32((Math.imul(seed, 7919) + 13) >>> 0);
  const y: (number | null)[] = [];
  const yFull: number[] = [];
  const time: number[] = [];
  const subj: string[] = [];
  const completer: number[] = [];
  const logit = (p: number) => Math.log(p / (1 - p));
  const expit = (x: number) => 1 / (1 + Math.exp(-x));
  for (let s = 0; s < spec.nSubj; s++) {
    const u0 = spec.sd0 * z();
    const u1 = spec.sd1 * z();
    const ys = Array.from({ length: spec.waves }, (_, t) => spec.beta0 + u0 + (spec.beta1 + u1) * t + spec.sigma * z());
    let last = spec.waves; // first wave not observed
    for (let t = 1; t < spec.waves && last === spec.waves; t++) {
      const mean = (k: number) => spec.beta0 + spec.beta1 * k;
      const sd = (k: number) => Math.sqrt(spec.sd0 ** 2 + (spec.sd1 * k) ** 2 + spec.sigma ** 2);
      let p = 0;
      if (spec.mechanism === 'MCAR') p = spec.rate;
      else if (spec.mechanism === 'MAR') p = expit(logit(spec.rate) + (spec.strength * (ys[t - 1] - mean(t - 1))) / sd(t - 1));
      else if (spec.mechanism === 'MNAR') p = expit(logit(spec.rate) + (spec.strength * (ys[t] - mean(t))) / sd(t));
      if (drop() < p) last = t;
    }
    for (let t = 0; t < spec.waves; t++) {
      y.push(t < last ? ys[t] : null);
      yFull.push(ys[t]);
      time.push(t);
      subj.push(`p${String(s + 1).padStart(3, '0')}`);
      completer.push(last === spec.waves ? 1 : 0);
    }
  }
  return { y, y_full: yFull, time, subj, completer };
}

export type OrderDesign = 'fixed' | 'counterbalanced' | 'random';

export interface OrderSpec {
  nSubj: number;
  /** Trials per condition; each participant does 2 × trialsPerCond trials. */
  trialsPerCond: number;
  design: OrderDesign;
  beta0: number;
  /** True effect of condition B − A (cond coded −0.5 / +0.5). */
  effect: number;
  /** By-participant SDs of the intercept and the condition effect. */
  sdInt: number;
  sdEffect: number;
  /** Average speed-up from the first to the last trial of the session (ms), and its by-participant SD. */
  practice: number;
  sdPractice: number;
  /** 'linear': steady speed-up; 'levels-off': fast at first, then flat (exponential, time constant = a quarter of the session). */
  shape: 'linear' | 'levels-off';
  sigma: number;
}

/**
 * A two-condition within-participant experiment with a practice effect: responses get faster over the session.
 * 'fixed': every participant does all A trials, then all B trials. 'counterbalanced': half do A then B, half B then
 * A (alternating by participant). 'random': the 2 × trialsPerCond trials are shuffled for each participant.
 * Columns: rt, cond (−0.5 = A, +0.5 = B), trial (1…T), trial_c (trial centred and divided by T, so a unit is the
 * whole session), half (−0.5 = first half of the session, +0.5 = second), order ('AB', 'BA' or 'random'), subj.
 */
export function simulateOrder(spec: OrderSpec, seed: number): Data & { rt: number[]; cond: number[]; trial: number[]; subj: string[] } {
  const rand = mulberry32(seed);
  const z = normal(rand);
  const T = 2 * spec.trialsPerCond;
  const rt: number[] = [];
  const cond: number[] = [];
  const trial: number[] = [];
  const trialC: number[] = [];
  const half: number[] = [];
  const order: string[] = [];
  const subj: string[] = [];
  const tau = T / 4;
  const shapeAt = (t: number) =>
    spec.shape === 'linear'
      ? 0.5 - (t - 1) / (T - 1)
      : (Math.exp(-(t - 1) / tau) - Math.exp(-(T - 1) / tau)) / (1 - Math.exp(-(T - 1) / tau));
  for (let s = 0; s < spec.nSubj; s++) {
    const u0 = spec.sdInt * z();
    const u1 = spec.sdEffect * z();
    const p = spec.practice + spec.sdPractice * z();
    let seq: number[];
    let ord: string;
    const A = new Array(spec.trialsPerCond).fill(-0.5);
    const B = new Array(spec.trialsPerCond).fill(0.5);
    if (spec.design === 'fixed' || (spec.design === 'counterbalanced' && s % 2 === 0)) {
      seq = [...A, ...B];
      ord = 'AB';
    } else if (spec.design === 'counterbalanced') {
      seq = [...B, ...A];
      ord = 'BA';
    } else {
      seq = [...A, ...B];
      for (let k = seq.length - 1; k > 0; k--) {
        const j = Math.floor(rand() * (k + 1));
        [seq[k], seq[j]] = [seq[j], seq[k]];
      }
      ord = 'random';
    }
    for (let t = 1; t <= T; t++) {
      const c = seq[t - 1];
      rt.push(spec.beta0 + u0 + (spec.effect + u1) * c + p * shapeAt(t) + spec.sigma * z());
      cond.push(c);
      trial.push(t);
      trialC.push((t - (T + 1) / 2) / T);
      half.push(t > T / 2 ? 0.5 : -0.5);
      order.push(ord);
      subj.push(`s${String(s + 1).padStart(2, '0')}`);
    }
  }
  return { rt, cond, trial, trial_c: trialC, half, order, subj };
}
