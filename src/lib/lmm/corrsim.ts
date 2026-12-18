/**
 * Sampling distribution of an estimated intercept–slope correlation: simulate many experiments from one
 * data-generating process (montecarlo.ts's two-condition design), fit a model with a correlated random intercept and
 * slope to each, and collect the estimated correlation and SDs. Used by the random-correlations page's demo and by
 * data/sims/random-correlations.sim.ts, so the numbers quoted in the text come from the same code.
 */
import { buildDesign } from './design';
import { LmerModel } from './fit';
import { layoutData, simLayout, simulateY, type SimLayout, type SimSpec } from './montecarlo';

export interface CorrRep {
  /** Estimated correlation between the first two random effects of the first term (NaN if undefined). */
  rho: number;
  sd0: number;
  sd1: number;
  /** A variance on its boundary (lme4's isSingular), which includes |rho| = 1. */
  singular: boolean;
  converged: boolean;
}

export interface CorrSummary {
  n: number;
  median: number;
  /** 5th and 95th percentiles of the finite estimates. */
  q05: number;
  q95: number;
  /** Proportion of estimates with |rho| > 0.99. */
  atBoundary: number;
  /** Proportion of singular fits. */
  singular: number;
}

export class CorrelationRunner {
  readonly layout: SimLayout;
  private model: LmerModel;

  constructor(
    readonly spec: SimSpec,
    readonly formula = 'y ~ c + (1 + c | subj)',
  ) {
    this.layout = simLayout(spec);
    this.model = LmerModel.fromDesign(buildDesign(formula, layoutData(spec, this.layout)), true);
  }

  /** One simulated experiment; deterministic in the seed. */
  replicate(seed: number): CorrRep {
    const y = simulateY(this.spec, this.layout, seed);
    const fit = this.model.withResponse(y).fit(this.formula, undefined, { method: 'bfgs' });
    const vc = fit.varcorr[0];
    const rho = vc.corr.length > 1 ? vc.corr[1][0] : NaN;
    return { rho: Number.isFinite(rho) ? rho : NaN, sd0: vc.sd[0], sd1: vc.sd[1] ?? NaN, singular: fit.singular, converged: fit.converged };
  }
}

function quantile(sorted: number[], p: number): number {
  if (sorted.length === 0) return NaN;
  const h = (sorted.length - 1) * p;
  const lo = Math.floor(h);
  return sorted[lo] + (h - lo) * ((sorted[Math.min(lo + 1, sorted.length - 1)] ?? sorted[lo]) - sorted[lo]);
}

export function summarizeCorr(reps: CorrRep[]): CorrSummary {
  const r = reps.map((x) => x.rho).filter(Number.isFinite).sort((a, b) => a - b);
  return {
    n: reps.length,
    median: quantile(r, 0.5),
    q05: quantile(r, 0.05),
    q95: quantile(r, 0.95),
    atBoundary: reps.filter((x) => Math.abs(x.rho) > 0.99).length / reps.length,
    singular: reps.filter((x) => x.singular).length / reps.length,
  };
}
