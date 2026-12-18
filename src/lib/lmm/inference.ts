/**
 * Tests of fixed effects for fitted mixed models:
 *  - t and F tests with Satterthwaite's denominator degrees of freedom, computed as lmerTest computes them
 *    (Kuznetsova, Brockhoff & Christensen, 2017): the variance parameters are (θ, σ); their asymptotic covariance is
 *    2 H⁻¹, with H the Hessian of the deviance; the gradient of a contrast's variance comes from the Jacobian of
 *    vcov(β) in those parameters. Derivatives are numerical (central differences with Richardson extrapolation).
 *  - Wald z tests (what you get by treating the t statistic as normal);
 *  - likelihood-ratio tests between nested models (refitted with ML, as lme4's anova() does).
 */
import { refit, type LmerFit } from './fit';
import { cholInverse, cholesky, fromRows, matmul, symEigen, toRows, zeros, type Mat } from './linalg';
import { pChisqUpper, pFUpper, pNormUpper, pT2 } from './distributions';

/* ---------- Numerical derivatives ---------- */

/** Step sizes as numDeriv: 0.1 |x| (or 1e-4 at zero), halved r times, combined by Richardson extrapolation. */
function steps(x: number[], d = 0.1, eps = 1e-4): number[] {
  return x.map((v) => (Math.abs(v) < 1e-6 ? eps : d * Math.abs(v)));
}

function richardson(estimates: number[]): number {
  // estimates[i] made with step h / 2^i; error O(h²).
  let R = [...estimates];
  for (let k = 1; k < R.length; k++) {
    const f = 4 ** k;
    R = R.slice(0, -1).map((v, i) => (f * R[i + 1] - v) / (f - 1));
  }
  return R[0];
}

/** Hessian of f at x. */
export function hessian(f: (x: number[]) => number, x: number[], r = 4): number[][] {
  const d = x.length;
  const h0 = steps(x);
  const f0 = f(x);
  const at = (delta: number[]) => f(x.map((v, i) => v + delta[i]));
  const H = Array.from({ length: d }, () => new Array(d).fill(0));
  for (let i = 0; i < d; i++) {
    for (let j = 0; j <= i; j++) {
      const est: number[] = [];
      for (let k = 0; k < r; k++) {
        const hi = h0[i] / 2 ** k;
        const hj = h0[j] / 2 ** k;
        if (i === j) {
          const e = new Array(d).fill(0);
          e[i] = hi;
          const em = e.map((v) => -v);
          est.push((at(e) - 2 * f0 + at(em)) / (hi * hi));
        } else {
          const pp = new Array(d).fill(0);
          pp[i] = hi;
          pp[j] = hj;
          const pm = [...pp];
          pm[j] = -hj;
          const mp = [...pp];
          mp[i] = -hi;
          const mm = pp.map((v) => -v);
          est.push((at(pp) - at(pm) - at(mp) + at(mm)) / (4 * hi * hj));
        }
      }
      H[i][j] = H[j][i] = richardson(est);
    }
  }
  return H;
}

/** Jacobian of a vector function g at x: rows = outputs, columns = inputs. */
export function jacobian(g: (x: number[]) => number[], x: number[], r = 4): number[][] {
  const h0 = steps(x);
  const m = g(x).length;
  const J = Array.from({ length: m }, () => new Array(x.length).fill(0));
  for (let i = 0; i < x.length; i++) {
    const est: number[][] = [];
    for (let k = 0; k < r; k++) {
      const h = h0[i] / 2 ** k;
      const up = g(x.map((v, j) => (j === i ? v + h : v)));
      const dn = g(x.map((v, j) => (j === i ? v - h : v)));
      est.push(up.map((u, o) => (u - dn[o]) / (2 * h)));
    }
    for (let o = 0; o < m; o++) J[o][i] = richardson(est.map((e) => e[o]));
  }
  return J;
}

/* ---------- Satterthwaite ---------- */

export interface Satterthwaite {
  /** Asymptotic covariance of the variance parameters (θ, σ). */
  vcovVarpar: number[][];
  /** ∂ vcov(β) / ∂ varpar_m, one p × p matrix per variance parameter. */
  jac: number[][][];
  /** False if the Hessian is not positive definite (e.g. at a singular fit): df are then unreliable. */
  ok: boolean;
}

const satCache = new WeakMap<LmerFit, Map<number, Satterthwaite>>();

/**
 * The ingredients of Satterthwaite's df. `richardson` is the number of step sizes combined by Richardson
 * extrapolation in the numerical derivatives: 4 (the default) reproduces lmerTest closely; 2 is several times
 * cheaper and is used for the hundreds of refits of a simulation.
 */
export function satterthwaite(fit: LmerFit, richardson = 4): Satterthwaite {
  let byR = satCache.get(fit);
  if (!byR) satCache.set(fit, (byR = new Map()));
  const cached = byR.get(richardson);
  if (cached) return cached;
  const m = fit.model;
  const varpar = [...fit.theta, fit.sigma];
  const nth = fit.theta.length;
  const dev = (vp: number[]) => m.deviance(vp.slice(0, nth), vp[nth]);
  const H = hessian(dev, varpar, richardson);
  const Hm = fromRows(H);
  const L = cholesky(Hm);
  const ok = L !== null;
  let vcovVarpar: number[][];
  if (L) vcovVarpar = toRows(cholInverse(L)).map((row) => row.map((v) => 2 * v));
  else {
    // Pseudo-inverse through the eigen-decomposition, dropping non-positive directions (as a fallback only).
    const { values, vectors } = symEigen(Hm);
    const n = values.length;
    vcovVarpar = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_, j) => {
        let s = 0;
        for (let k = 0; k < n; k++) if (values[k] > 1e-8 * Math.abs(values[0])) s += (vectors.data[i * n + k] * vectors.data[j * n + k]) / values[k];
        return 2 * s;
      }),
    );
  }
  const p = fit.beta.length;
  const vcovFlat = (vp: number[]) => {
    const s = m.evaluate(vp.slice(0, nth));
    if (!s) return new Array(p * p).fill(NaN);
    const inv = cholInverse(s.RX);
    const s2 = vp[nth] * vp[nth];
    return Array.from(inv.data, (v) => v * s2);
  };
  const J = jacobian(vcovFlat, varpar, richardson);
  const jac = varpar.map((_, k) => Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => J[i * p + j][k])));
  const res = { vcovVarpar, jac, ok };
  byR.set(richardson, res);
  return res;
}

const qform = (x: number[], A: number[][]) => x.reduce((s, xi, i) => s + xi * A[i].reduce((t, a, j) => t + a * x[j], 0), 0);

export interface Contrast1D {
  estimate: number;
  se: number;
  df: number;
  t: number;
  p: number;
}

/** t test of a single contrast L'β with Satterthwaite's df (lmerTest's contest1D). */
export function contest1D(fit: LmerFit, L: number[], richardson = 4): Contrast1D {
  const sat = satterthwaite(fit, richardson);
  const estimate = L.reduce((s, l, i) => s + l * fit.beta[i], 0);
  const v = qform(L, fit.vcov);
  const grad = sat.jac.map((Jm) => qform(L, Jm));
  const df = (2 * v * v) / qform(grad, sat.vcovVarpar);
  const t = estimate / Math.sqrt(v);
  return { estimate, se: Math.sqrt(v), df, t, p: pT2(t, df) };
}

export interface ContrastMD {
  F: number;
  numDF: number;
  denDF: number;
  p: number;
}

/** F test of several contrasts at once, L β = 0 (lmerTest's contestMD with Satterthwaite's df). */
export function contestMD(fit: LmerFit, L: number[][]): ContrastMD {
  if (L.length === 1) {
    const c = contest1D(fit, L[0]);
    return { F: c.t * c.t, numDF: 1, denDF: c.df, p: pFUpper(c.t * c.t, 1, c.df) };
  }
  const Lm = fromRows(L);
  const V = fromRows(fit.vcov);
  const VLL = matmul(matmul(Lm, V), transpose(Lm));
  const { values, vectors } = symEigen(VLL);
  const q = values.filter((v) => v > 1e-8 * values[0]).length;
  const PtL = matmul(transpose(vectors), Lm);
  let sumT2 = 0;
  const nu: number[] = [];
  for (let m = 0; m < q; m++) {
    const row = Array.from(PtL.data.subarray(m * PtL.cols, (m + 1) * PtL.cols));
    const est = row.reduce((s, l, i) => s + l * fit.beta[i], 0);
    sumT2 += (est * est) / values[m];
    nu.push(contest1D(fit, row).df);
  }
  const F = sumT2 / q;
  let denDF: number;
  if (nu.every((v) => Math.abs(v - nu[0]) < 1e-8)) denDF = nu.reduce((a, b) => a + b, 0) / q;
  else if (nu.some((v) => v <= 2)) denDF = 2;
  else {
    const E = nu.reduce((s, v) => s + v / (v - 2), 0);
    denDF = (2 * E) / (E - q);
  }
  return { F, numDF: q, denDF, p: pFUpper(F, q, denDF) };
}

function transpose(a: Mat): Mat {
  const t = zeros(a.cols, a.rows);
  for (let i = 0; i < a.rows; i++) for (let j = 0; j < a.cols; j++) t.data[j * a.rows + i] = a.data[i * a.cols + j];
  return t;
}

/* ---------- Tables ---------- */

export interface CoefRow {
  name: string;
  estimate: number;
  se: number;
  df: number;
  t: number;
  p: number;
}

export type DfMethod = 'satterthwaite' | 'wald';

/** Coefficient table, as summary() of an lmerTest model (Satterthwaite) or with Wald z tests (df = Infinity). */
export function coefTable(fit: LmerFit, method: DfMethod = 'satterthwaite', richardson = 4): CoefRow[] {
  return fit.coefNames.map((name, i) => {
    const L = fit.beta.map((_, j) => (j === i ? 1 : 0));
    if (method === 'wald') {
      const t = fit.beta[i] / fit.se[i];
      return { name, estimate: fit.beta[i], se: fit.se[i], df: Infinity, t, p: 2 * pNormUpper(Math.abs(t)) };
    }
    const c = contest1D(fit, L, richardson);
    return { name, estimate: c.estimate, se: c.se, df: c.df, t: c.t, p: c.p };
  });
}

export interface AnovaRow extends ContrastMD {
  term: string;
}

/**
 * F test of each fixed-effect term: all of the term's coefficients jointly equal to zero. With sum-to-zero contrasts
 * this is the Type III test of lmerTest's anova(); with treatment coding it tests simple effects at the reference
 * levels, which is rarely what is wanted for models with interactions.
 */
export function anovaTerms(fit: LmerFit): AnovaRow[] {
  const p = fit.beta.length;
  return fit.model.design.xTerms.map((t) => {
    const L = t.columns.map((c) => Array.from({ length: p }, (_, j) => (j === c ? 1 : 0)));
    return { term: t.name, ...contestMD(fit, L) };
  });
}

export interface LrtResult {
  chisq: number;
  df: number;
  p: number;
  /** ML deviances of the smaller and larger model. */
  deviance: [number, number];
}

/**
 * Likelihood-ratio test of two nested models fitted to the same data. REML fits are refitted with ML first, as
 * lme4's anova() does; for models that differ only in random effects, pass refitML = false to compare REML fits.
 */
export function lrt(small: LmerFit, large: LmerFit, refitML = true): LrtResult {
  const ml = (f: LmerFit) => (refitML && f.REML ? refit(f, f.model.response.y, { REML: false }) : f);
  const a = ml(small);
  const b = ml(large);
  const chisq = Math.max(0, a.objective - b.objective);
  const df = b.npar - a.npar;
  return { chisq, df, p: pChisqUpper(chisq, df), deviance: [a.objective, b.objective] };
}
