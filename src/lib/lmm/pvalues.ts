/**
 * Five ways to get a p-value for one fixed effect of a linear mixed model, side by side, and the parametric
 * bootstrap of the likelihood-ratio statistic. Used by the Inference pages' demos and by
 * data/sims/compare-pvalue-methods.sim.ts.
 *
 *  - Wald z: the t statistic of the REML fit referred to a standard normal distribution;
 *  - likelihood-ratio test: both models refitted with ML, 2 × difference in log-likelihood referred to χ²(1);
 *  - Satterthwaite t (lmerTest's default);
 *  - Kenward–Roger t (adjusted SE and df; kenwardroger.ts);
 *  - parametric bootstrap of the LRT statistic, as pbkrtest::PBmodcomp: simulate from the ML fit of the null model,
 *    refit both models with ML, and count how often the simulated statistic exceeds the observed one:
 *    p = (1 + #{T* > T}) / (1 + #{T* > 0}).
 */
import { buildDesign } from './design';
import { LmerModel, refit, simulate, type LmerFit } from './fit';
import { coefTable } from './inference';
import { krContrast } from './kenwardroger';
import { pChisqUpper } from './distributions';
import { layoutData, simLayout, simulateY, type SimLayout, type SimSpec } from './montecarlo';

/** The ML log-likelihood ratio statistic of two nested fits (ML or REML; REML fits are refitted with ML). */
export function lrtStat(small: LmerFit, large: LmerFit): { stat: number; df: number; smallML: LmerFit; largeML: LmerFit } {
  const ml = (f: LmerFit) => (f.REML ? refit(f, f.model.response.y, { REML: false }) : f);
  const smallML = ml(small);
  const largeML = ml(large);
  return { stat: Math.max(0, smallML.objective - largeML.objective), df: largeML.npar - smallML.npar, smallML, largeML };
}

/**
 * Parametric bootstrap of the LRT, run step by step so a demo can show progress. Each step simulates one dataset from
 * the null model (seeded by seed + step), refits both models with ML and records the statistic.
 */
export class ParametricBootstrap {
  readonly observed: number;
  readonly df: number;
  readonly ref: number[] = [];
  private smallML: LmerFit;
  private largeML: LmerFit;
  constructor(
    small: LmerFit,
    large: LmerFit,
    readonly seed = 1,
  ) {
    const l = lrtStat(small, large);
    this.observed = l.stat;
    this.df = l.df;
    this.smallML = l.smallML;
    this.largeML = l.largeML;
  }

  /** Simulate and refit `k` more datasets. */
  step(k = 1): void {
    for (let i = 0; i < k; i++) {
      const y = simulate(this.smallML, this.seed + this.ref.length);
      // Always the same start (the original ML estimates), so a bootstrap sample depends only on its seed.
      const s = refit(this.smallML, y, { optimizer: { method: 'bfgs' } });
      const l = refit(this.largeML, y, { optimizer: { method: 'bfgs' } });
      this.ref.push(Math.max(0, s.objective - l.objective));
    }
  }

  /** pbkrtest's PB p-value: (1 + number of simulated statistics above the observed) / (1 + number above 0). */
  get p(): number {
    const pos = this.ref.filter((v) => v > 0);
    return (1 + pos.filter((v) => v > this.observed).length) / (1 + pos.length);
  }

  /** The asymptotic χ² p-value of the same statistic. */
  get pChisq(): number {
    return pChisqUpper(this.observed, this.df);
  }
}

export interface PvalueRep {
  estimate: number;
  /** p-values; NaN if the method failed. */
  wald: number;
  lrt: number;
  satterthwaite: number;
  kr: number;
  pb: number;
  /** Satterthwaite and Kenward–Roger df, and the two standard errors. */
  dfSat: number;
  dfKR: number;
  se: number;
  seKR: number;
  singular: boolean;
  converged: boolean;
}

export const PVALUE_METHODS = ['wald', 'lrt', 'satterthwaite', 'kr', 'pb'] as const;
export type PvalueMethod = (typeof PVALUE_METHODS)[number];

/**
 * Replicates of the two-condition participants × items experiment of montecarlo.ts, each tested five ways.
 * `full` must contain the predictor c; `reduced` is the same model without it (for the LRT and the bootstrap).
 */
export class PvalueRunner {
  readonly layout: SimLayout;
  private full: LmerModel;
  private fullML: LmerModel;
  private reducedML: LmerModel;
  private cIndex: number;
  constructor(
    readonly spec: SimSpec,
    readonly formulas: { full: string; reduced: string },
    /** Bootstrap samples per replicate (0: no parametric bootstrap). */
    readonly pbSamples = 0,
  ) {
    this.layout = simLayout(spec);
    const data = layoutData(spec, this.layout);
    const dFull = buildDesign(formulas.full, data);
    this.cIndex = dFull.xNames.indexOf('c');
    if (this.cIndex < 0) throw new Error('The full model must contain the predictor c');
    this.full = LmerModel.fromDesign(dFull, true);
    this.fullML = LmerModel.fromDesign(dFull, false);
    this.reducedML = LmerModel.fromDesign(buildDesign(formulas.reduced, data), false);
  }

  replicate(seed: number): PvalueRep {
    const y = simulateY(this.spec, this.layout, seed);
    const opt = { method: 'bfgs' as const };
    const fit = this.full.withResponse(y).fit(this.formulas.full, undefined, opt);
    const nan = NaN;
    const out: PvalueRep = {
      estimate: fit.beta[this.cIndex],
      wald: nan,
      lrt: nan,
      satterthwaite: nan,
      kr: nan,
      pb: nan,
      dfSat: nan,
      dfKR: nan,
      se: fit.se[this.cIndex],
      seKR: nan,
      singular: fit.singular,
      converged: fit.converged,
    };
    const L = fit.beta.map((_, j) => (j === this.cIndex ? 1 : 0));
    try {
      out.wald = coefTable(fit, 'wald')[this.cIndex].p;
      const sat = coefTable(fit, 'satterthwaite', 2)[this.cIndex];
      out.satterthwaite = sat.p;
      out.dfSat = sat.df;
    } catch {
      /* left NaN */
    }
    try {
      const kr = krContrast(fit, L);
      out.kr = kr.p;
      out.dfKR = kr.df;
      out.seKR = kr.se;
    } catch {
      /* left NaN */
    }
    try {
      const large = this.fullML.withResponse(y).fit(this.formulas.full, undefined, opt);
      const small = this.reducedML.withResponse(y).fit(this.formulas.reduced, undefined, opt);
      out.lrt = pChisqUpper(Math.max(0, small.objective - large.objective), large.npar - small.npar);
      if (this.pbSamples > 0) {
        const pb = new ParametricBootstrap(small, large, 1_000_003 * seed);
        pb.step(this.pbSamples);
        out.pb = pb.p;
      }
    } catch {
      /* left NaN */
    }
    return out;
  }
}

export interface PvalueSummary {
  method: PvalueMethod;
  /** Replicates with a p-value for this method. */
  n: number;
  rejectRate: number;
  rejectSE: number;
}

/** Rejection rates at level alpha, over the replicates whose full model converged. */
export function summarizePvalues(reps: PvalueRep[], alpha = 0.05, methods: readonly PvalueMethod[] = PVALUE_METHODS): PvalueSummary[] {
  const ok = reps.filter((r) => r.converged);
  return methods.map((m) => {
    const ps = ok.map((r) => r[m]).filter((p) => Number.isFinite(p));
    const n = ps.length;
    const rate = n ? ps.filter((p) => p < alpha).length / n : NaN;
    return { method: m, n, rejectRate: rate, rejectSE: n ? Math.sqrt((rate * (1 - rate)) / n) : NaN };
  });
}
