/**
 * Linear mixed models fitted as lme4 fits them (Bates, Mächler, Bolker & Walker, 2015, J. Stat. Softw. 67(1)):
 *
 *   y = X β + Z b + ε,   b = Λθ u,   u ~ N(0, σ² I),   ε ~ N(0, σ² I)
 *
 * Λθ is block diagonal: for each random-effects term, one lower-triangular k × k block Tθ per level of its grouping
 * factor, so the term's covariance is σ² T T'. For a given θ, β and u solve a penalized least-squares problem;
 * profiling out β and σ leaves a deviance in θ alone, which is minimized numerically:
 *
 *   ML:   d(θ) = log|L|² + n (1 + log(2π r²/n))
 *   REML: d(θ) = log|L|² + log|RX|² + (n − p)(1 + log(2π r²/(n − p)))
 *
 * where L L' = Λ'Z'ZΛ + I, RX RX' = X'X − RZX'RZX is the Schur complement for β, and r² is the penalized residual
 * sum of squares ‖y − Xβ − ZΛu‖² + ‖u‖². Dense matrices: fine for the site's demos (up to a few hundred random
 * effects and a few thousand observations).
 */
import { buildDesign, zVec, ztVec, type Data, type Design, type DesignOptions } from './design';
import {
  backSolveT,
  cholInverse,
  cholesky,
  crossprod,
  forwardSolve,
  forwardSolveMat,
  logDetChol,
  matvec,
  tmatvec,
  toRows,
  zeros,
  type Mat,
} from './linalg';
import { minimize, type MinimizeOptions } from './optimize';
import { mulberry32, normal } from './random';

export interface LmerOptions extends DesignOptions {
  /** REML (default) or maximum likelihood. */
  REML?: boolean;
  /** Starting values for θ (default: identity blocks, as lme4). */
  start?: number[];
  optimizer?: MinimizeOptions;
}

export interface VarCorrTerm {
  /** Grouping factor, e.g. 'subj'. */
  group: string;
  /** Unique label as lme4 prints it when a group has several terms: 'Subject', 'Subject.1'. */
  label: string;
  names: string[];
  /** Standard deviations of the random effects. */
  sd: number[];
  /** Correlation matrix (identity for a single effect). */
  corr: number[][];
}

export interface RanefTerm {
  group: string;
  levels: string[];
  names: string[];
  /** Conditional modes: one row per level, one column per effect. */
  values: number[][];
}

/** The y-dependent part of a fit, so a model can be refitted to new data quickly. */
interface Response {
  y: Float64Array;
  Zty: Float64Array;
  Xty: Float64Array;
}

/** Everything the penalized least-squares step produces for one θ. */
export interface PlsState {
  objective: number;
  ldL2: number;
  ldRX2: number;
  pwrss: number;
  beta: Float64Array;
  u: Float64Array;
  b: Float64Array;
  fitted: Float64Array;
  /** Lower Cholesky factor of X'X − RZX'RZX; σ² times the inverse of their product is vcov(β). */
  RX: Mat;
}

export interface LmerFit {
  formula: string;
  REML: boolean;
  nobs: number;
  ngrps: Record<string, number>;
  coefNames: string[];
  beta: number[];
  se: number[];
  /** vcov(β) = σ² (RX'RX)⁻¹. */
  vcov: number[][];
  sigma: number;
  theta: number[];
  varcorr: VarCorrTerm[];
  ranef: RanefTerm[];
  /** REML criterion (REML fits) or deviance (ML fits): −2 log-likelihood at the optimum. */
  objective: number;
  logLik: number;
  /** Number of parameters: fixed effects + θ + σ. */
  npar: number;
  AIC: number;
  BIC: number;
  /** A variance estimated at zero (θ on its lower bound, within 1e-4), as lme4's isSingular(). */
  singular: boolean;
  converged: boolean;
  evals: number;
  fitted: number[];
  residuals: number[];
  /** The model behind the fit: design, response and the PLS evaluator (for refits, simulation and df). */
  model: LmerModel;
}

/** θ layout: per term, the lower triangle of T in column-major order (lme4's order within a term). */
export interface ThetaLayout {
  /** For each term: the θ index of T[i][j] (i ≥ j), as a k × k table (−1 above the diagonal). */
  index: number[][][];
  lower: number[];
  start: number[];
}

export function thetaLayout(d: Design): ThetaLayout {
  const index: number[][][] = [];
  const lower: number[] = [];
  const start: number[] = [];
  for (const t of d.re) {
    const tab = Array.from({ length: t.k }, () => new Array(t.k).fill(-1));
    for (let j = 0; j < t.k; j++) {
      for (let i = j; i < t.k; i++) {
        tab[i][j] = lower.length;
        lower.push(i === j ? 0 : -Infinity);
        start.push(i === j ? 1 : 0);
      }
    }
    index.push(tab);
  }
  return { index, lower, start };
}

export class LmerModel {
  readonly layout: ThetaLayout;
  readonly p: number;
  constructor(
    readonly design: Design,
    readonly REML: boolean,
    readonly response: Response,
  ) {
    this.layout = thetaLayout(design);
    this.p = design.X.cols;
  }

  static fromDesign(design: Design, REML: boolean, y: ArrayLike<number> = design.y): LmerModel {
    const yy = Float64Array.from(y);
    return new LmerModel(design, REML, { y: yy, Zty: ztVec(design, yy), Xty: tmatvec(design.X, yy) });
  }

  /** The same design and estimation method with a new response vector. */
  withResponse(y: ArrayLike<number>): LmerModel {
    return LmerModel.fromDesign(this.design, this.REML, y);
  }

  withREML(REML: boolean): LmerModel {
    return new LmerModel(this.design, REML, this.response);
  }

  /** T blocks for each term, row-major k × k. */
  blocks(theta: ArrayLike<number>): Float64Array[] {
    return this.design.re.map((t, ti) => {
      const T = new Float64Array(t.k * t.k);
      const tab = this.layout.index[ti];
      for (let i = 0; i < t.k; i++) for (let j = 0; j <= i; j++) T[i * t.k + j] = theta[tab[i][j]];
      return T;
    });
  }

  /** Λ v. */
  lambda(T: Float64Array[], v: ArrayLike<number>): Float64Array {
    const out = new Float64Array(this.design.q);
    this.design.re.forEach((t, ti) => {
      const k = t.k;
      const B = T[ti];
      for (let l = 0; l < t.levels.length; l++) {
        const o = t.offset + l * k;
        for (let i = 0; i < k; i++) {
          let s = 0;
          for (let j = 0; j <= i; j++) s += B[i * k + j] * v[o + j];
          out[o + i] = s;
        }
      }
    });
    return out;
  }

  /** Λ' v. */
  lambdaT(T: Float64Array[], v: ArrayLike<number>): Float64Array {
    const out = new Float64Array(this.design.q);
    this.design.re.forEach((t, ti) => {
      const k = t.k;
      const B = T[ti];
      for (let l = 0; l < t.levels.length; l++) {
        const o = t.offset + l * k;
        for (let i = 0; i < k; i++) {
          let s = 0;
          for (let j = i; j < k; j++) s += B[j * k + i] * v[o + j];
          out[o + i] = s;
        }
      }
    });
    return out;
  }

  /** Λ' A for a q × m matrix A (rows transformed block by block). */
  private lambdaTLeft(T: Float64Array[], A: Mat): Mat {
    const m = A.cols;
    const out = zeros(A.rows, m);
    this.design.re.forEach((t, ti) => {
      const k = t.k;
      const B = T[ti];
      for (let l = 0; l < t.levels.length; l++) {
        const o = t.offset + l * k;
        for (let i = 0; i < k; i++) {
          const ro = (o + i) * m;
          for (let j = i; j < k; j++) {
            const tji = B[j * k + i];
            if (tji === 0) continue;
            const so = (o + j) * m;
            for (let c = 0; c < m; c++) out.data[ro + c] += tji * A.data[so + c];
          }
        }
      }
    });
    return out;
  }

  /** A Λ for an r × q matrix A (columns transformed block by block). */
  private lambdaRight(T: Float64Array[], A: Mat): Mat {
    const q = A.cols;
    const out = zeros(A.rows, q);
    for (let r = 0; r < A.rows; r++) {
      const ro = r * q;
      this.design.re.forEach((t, ti) => {
        const k = t.k;
        const B = T[ti];
        for (let l = 0; l < t.levels.length; l++) {
          const o = t.offset + l * k;
          for (let i = 0; i < k; i++) {
            let s = 0;
            for (let j = i; j < k; j++) s += A.data[ro + o + j] * B[j * k + i];
            out.data[ro + o + i] = s;
          }
        }
      });
    }
    return out;
  }

  /** Penalized least squares and the profiled deviance (or REML criterion) at θ. */
  evaluate(theta: ArrayLike<number>): PlsState | null {
    const d = this.design;
    const { y, Zty, Xty } = this.response;
    const n = d.n;
    const p = this.p;
    const q = d.q;
    const T = this.blocks(theta);
    // M = Λ'Z'ZΛ + I
    const M = this.lambdaTLeft(T, this.lambdaRight(T, d.ZtZ));
    for (let i = 0; i < q; i++) M.data[i * q + i] += 1;
    const L = cholesky(M);
    if (!L) return null;
    const RZX = forwardSolveMat(L, this.lambdaTLeft(T, d.ZtX));
    const XtVX = crossprod(RZX, RZX);
    for (let i = 0; i < p * p; i++) XtVX.data[i] = d.XtX.data[i] - XtVX.data[i];
    const RX = cholesky(XtVX);
    if (!RX) return null;
    const cu = forwardSolve(L, this.lambdaT(T, Zty));
    const rhs = Float64Array.from(Xty);
    const rzxcu = tmatvec(RZX, cu);
    for (let j = 0; j < p; j++) rhs[j] -= rzxcu[j];
    const beta = backSolveT(RX, forwardSolve(RX, rhs));
    const rzxb = matvec(RZX, beta);
    for (let i = 0; i < q; i++) cu[i] -= rzxb[i];
    const u = backSolveT(L, cu);
    const b = this.lambda(T, u);
    const fitted = matvec(d.X, beta);
    const zb = zVec(d, b);
    let pwrss = 0;
    for (let i = 0; i < n; i++) {
      fitted[i] += zb[i];
      pwrss += (y[i] - fitted[i]) ** 2;
    }
    for (let i = 0; i < q; i++) pwrss += u[i] * u[i];
    const ldL2 = logDetChol(L);
    const ldRX2 = logDetChol(RX);
    const nmp = this.REML ? n - p : n;
    const objective = ldL2 + (this.REML ? ldRX2 : 0) + nmp * (1 + Math.log((2 * Math.PI * pwrss) / nmp));
    return { objective, ldL2, ldRX2, pwrss, beta, u, b, fitted, RX };
  }

  /** −2 log-likelihood (ML) or REML criterion at θ and a given σ (not profiled). Used for Satterthwaite's df. */
  deviance(theta: ArrayLike<number>, sigma: number): number {
    const s = this.evaluate(theta);
    if (!s) return Infinity;
    const s2 = sigma * sigma;
    const n = this.design.n;
    let dev = s.ldL2 + s.pwrss / s2 + n * Math.log(2 * Math.PI * s2);
    if (this.REML) dev += s.ldRX2 - this.p * Math.log(2 * Math.PI * s2);
    return dev;
  }

  sigmaOf(s: PlsState): number {
    return Math.sqrt(s.pwrss / (this.REML ? this.design.n - this.p : this.design.n));
  }

  /** Minimize the profiled criterion and collect the results. */
  fit(formula: string, start?: number[], optimizer: MinimizeOptions = {}): LmerFit {
    const lay = this.layout;
    const f = (th: number[]) => this.evaluate(th)?.objective ?? Infinity;
    let opt: ReturnType<typeof minimize>;
    if (optimizer.method === 'bfgs') {
      // The likelihood depends on Λ only through ΛΛ', which does not change when a column of a term's T block changes
      // sign. So the quasi-Newton search runs without the bounds θ_jj ≥ 0 and the signs are normalized afterwards.
      // With the bounds, a search that reaches θ_jj = 0 stops there, because the deviance is flat in θ_jj at 0
      // (it depends on θ_jj²) even when the optimum is inside. A variance that ends near zero is checked by restarting
      // from a point away from zero, keeping the better fit.
      const diag = lay.index.flatMap((tab) => tab.map((_, j) => tab[j][j]));
      const offZero = (x: number[]) => x.map((v, i) => (diag.includes(i) && Math.abs(v) < 1e-3 ? 0.3 : v));
      const x0 = offZero(start ?? lay.start);
      const free = { ...optimizer, lower: undefined, upper: undefined };
      opt = minimize(f, x0, free);
      if (diag.some((i) => Math.abs(opt.x[i]) < 1e-3)) {
        const again = minimize(f, offZero(opt.x), free);
        opt = again.value < opt.value ? { ...again, evals: opt.evals + again.evals } : { ...opt, evals: opt.evals + again.evals };
      }
      opt = { ...opt, x: this.canonicalTheta(opt.x) };
    } else {
      opt = minimize(f, start ?? lay.start, { lower: lay.lower, ...optimizer });
    }
    const theta = opt.x;
    const s = this.evaluate(theta);
    if (!s) throw new Error('Model could not be evaluated at the optimum');
    return this.summarize(formula, theta, s, opt.converged, opt.evals);
  }

  /** θ with each column of every T block signed so that its diagonal entry is non-negative (as lme4 reports it). */
  canonicalTheta(theta: number[]): number[] {
    const out = [...theta];
    for (const tab of this.layout.index)
      for (let j = 0; j < tab.length; j++)
        if (out[tab[j][j]] < 0) for (let i = j; i < tab.length; i++) out[tab[i][j]] = -out[tab[i][j]];
    return out;
  }

  summarize(formula: string, theta: number[], s: PlsState, converged: boolean, evals: number): LmerFit {
    const d = this.design;
    const p = this.p;
    const sigma = this.sigmaOf(s);
    const unscaled = cholInverse(s.RX);
    const vcov = toRows(unscaled).map((row) => row.map((v) => v * sigma * sigma));
    const T = this.blocks(theta);
    const counts = new Map<string, number>();
    const labels = d.re.map((t) => {
      const c = counts.get(t.group) ?? 0;
      counts.set(t.group, c + 1);
      return c === 0 ? t.group : `${t.group}.${c}`;
    });
    const varcorr: VarCorrTerm[] = d.re.map((t, ti) => {
      const k = t.k;
      const B = T[ti];
      const cov = Array.from({ length: k }, (_, i) =>
        Array.from({ length: k }, (_, j) => {
          let v = 0;
          for (let m = 0; m <= Math.min(i, j); m++) v += B[i * k + m] * B[j * k + m];
          return v * sigma * sigma;
        }),
      );
      const sd = cov.map((row, i) => Math.sqrt(row[i]));
      const corr = cov.map((row, i) => row.map((v, j) => (i === j ? 1 : sd[i] > 0 && sd[j] > 0 ? v / (sd[i] * sd[j]) : 0)));
      return { group: t.group, label: labels[ti], names: t.names, sd, corr };
    });
    // As lme4's ranef(): terms that share a grouping factor are merged into one table.
    const ranef: RanefTerm[] = [];
    d.re.forEach((t) => {
      const values = t.levels.map((_, l) => Array.from({ length: t.k }, (_, j) => s.b[t.offset + l * t.k + j]));
      const prev = ranef.find((r) => r.group === t.group);
      if (!prev) {
        ranef.push({ group: t.group, levels: t.levels, names: [...t.names], values });
        return;
      }
      const index = new Map(t.levels.map((lv, i) => [lv, i]));
      prev.names.push(...t.names);
      prev.values.forEach((row, i) => row.push(...values[index.get(prev.levels[i])!]));
    });
    const ngrps: Record<string, number> = {};
    for (const t of d.re) ngrps[t.group] = t.levels.length;
    const npar = p + theta.length + 1;
    const singular = theta.some((v, i) => this.layout.lower[i] === 0 && v < 1e-4);
    return {
      formula,
      REML: this.REML,
      nobs: d.n,
      ngrps,
      coefNames: d.xNames,
      beta: Array.from(s.beta),
      se: vcov.map((row, i) => Math.sqrt(row[i])),
      vcov,
      sigma,
      theta: [...theta],
      varcorr,
      ranef,
      objective: s.objective,
      logLik: -s.objective / 2,
      npar,
      AIC: s.objective + 2 * npar,
      BIC: s.objective + Math.log(d.n) * npar,
      singular,
      converged,
      evals,
      fitted: Array.from(s.fitted),
      residuals: Array.from(this.response.y, (v, i) => v - s.fitted[i]),
      model: this,
    };
  }
}

/**
 * Fit a linear mixed model, lme4-style:
 *   lmer('rt ~ cond + (1 + cond | subj) + (1 | item)', data, { contrasts: { cond: 'sum' } })
 * `data` is an object of equal-length columns; string columns are factors.
 */
export function lmer(formula: string, data: Data, options: LmerOptions = {}): LmerFit {
  const design = buildDesign(formula, data, options);
  if (design.re.length === 0) throw new Error('The formula has no random-effects terms; use ordinary regression');
  const model = LmerModel.fromDesign(design, options.REML ?? true);
  return model.fit(formula, options.start, options.optimizer);
}

/** Refit the same model to a new response (e.g. simulated data), starting from the previous estimates. */
export function refit(fit: LmerFit, y: ArrayLike<number>, options: { REML?: boolean; optimizer?: MinimizeOptions } = {}): LmerFit {
  let model = fit.model.withResponse(y);
  if (options.REML !== undefined && options.REML !== fit.REML) model = model.withREML(options.REML);
  return model.fit(fit.formula, fit.theta, options.optimizer);
}

/**
 * Simulate a new response from the fitted model (random effects and residuals drawn afresh), as lme4's simulate().
 * Pass a seed for reproducible draws.
 */
export function simulate(fit: LmerFit, seed = 1): Float64Array {
  const m = fit.model;
  const z = normal(mulberry32(seed));
  const u = Float64Array.from({ length: m.design.q }, () => z());
  const b = m.lambda(m.blocks(fit.theta), u);
  const zb = zVec(m.design, b);
  const xb = matvec(m.design.X, fit.beta);
  return Float64Array.from(xb, (v, i) => v + fit.sigma * (zb[i] + z()));
}
