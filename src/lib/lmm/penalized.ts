/**
 * Penalized (posterior-mode) REML or ML fits, as blme's blmer() with its default covariance prior: for each
 * random-effects term with k effects, a Wishart prior with df = k + 2.5 and infinite scale on the covariance matrix
 * relative to the residual variance (common.scale = TRUE). On the deviance scale this adds
 *
 *     −(df − k − 1) · log|T T'| = −1.5 · Σ_j log T_jj²
 *
 * to the profiled criterion, where T is the term's relative covariance factor (θ). The penalty grows without bound
 * as a variance approaches zero, so the estimates stay off the boundary (Chung et al., 2013, 2015). The residual
 * variance is profiled as in lmer(). Standard errors of the fixed effects are computed at the penalized estimate,
 * as vcov() of a blmer fit.
 */
import type { LmerFit, LmerModel } from './fit';
import { nelderMead } from './optimize';

export interface PenalizedFit extends LmerFit {
  /** The penalty (prior deviance) at the estimate; `objective` is the unpenalized criterion there. */
  priorDeviance: number;
}

/** −2 log prior of blme's default Wishart covariance prior, up to a constant, as a function of θ. */
export function wishartPenalty(model: LmerModel, theta: ArrayLike<number>, extraDf = 2.5): number {
  let pen = 0;
  for (const tab of model.layout.index) {
    const k = tab.length;
    const coef = extraDf - 1; // df − k − 1 with df = k + extraDf
    for (let j = 0; j < k; j++) {
      const t = Math.abs(theta[tab[j][j]]);
      if (t <= 0) return Infinity;
      pen -= coef * Math.log(t * t);
    }
  }
  return pen;
}

/** Fit `model` by minimizing the profiled criterion plus the Wishart penalty. */
export function blmerFit(model: LmerModel, formula: string, extraDf = 2.5): PenalizedFit {
  const lay = model.layout;
  const f = (th: number[]) => {
    const s = model.evaluate(th);
    return s ? s.objective + wishartPenalty(model, th, extraDf) : Infinity;
  };
  const opt = nelderMead(f, lay.start, { lower: lay.lower.map((v) => (v === 0 ? 1e-8 : v)) });
  const s = model.evaluate(opt.x);
  if (!s) throw new Error('Model could not be evaluated at the optimum');
  const fit = model.summarize(formula, opt.x, s, opt.converged, opt.evals);
  return { ...fit, priorDeviance: wishartPenalty(model, opt.x, extraDf) };
}
