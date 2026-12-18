/**
 * Kenward–Roger tests of fixed effects (Kenward & Roger, 1997), computed as pbkrtest computes them (Halekoh &
 * Højsgaard, 2014; pbkrtest 0.5.2: vcovAdj, KRmodcomp, Lb_ddf), which is also what lmerTest reports with
 * ddf = "Kenward-Roger".
 *
 * The marginal covariance of y is written as a linear combination V = Σ_r γ_r G_r of known matrices: for every
 * random-effects term, one G per variance and covariance of its random effects (G = Z_a Z_b' + Z_b Z_a' summed over
 * the levels of the grouping factor), and the identity for the residual variance. With Φ = (X'V⁻¹X)⁻¹ the usual
 * covariance of β̂ (from the REML fit), pbkrtest computes
 *
 *   P_r = −X'V⁻¹ G_r V⁻¹ X,   Q_rs = X'V⁻¹ G_r V⁻¹ G_s V⁻¹ X,
 *   I_rs = tr(V⁻¹G_r V⁻¹G_s) − 2 tr(Φ Q_rs) + tr(Φ P_r Φ P_s)      (twice the expected REML information),
 *   W = 2 I⁻¹                                                        (asymptotic covariance of γ̂),
 *   Φ_A = Φ + 2 Φ [Σ_rs W_rs (Q_rs − P_r Φ P_s)] Φ                   (the adjusted covariance of β̂),
 *
 * and, for a hypothesis L β = 0 with q rows, the scaled F statistic and its denominator df from the quantities
 * A1 = Σ W_rs tr(ΘΦP_rΦ) tr(ΘΦP_sΦ) and A2 = Σ W_rs tr(ΘΦP_rΦ ΘΦP_sΦ), Θ = L'(LΦL')⁻¹L.
 * Because V is linear in γ, the second-derivative term of Kenward and Roger's adjustment is zero (pbkrtest drops it
 * too).
 *
 * Everything is computed in the space of the random effects (q columns of Z), never with n × n matrices: with
 * V = σ²(I + ZΛΛ'Z'), Woodbury's identity gives V⁻¹ = σ⁻²(I − Z S Z') with S = Λ(Λ'Z'ZΛ + I)⁻¹Λ', so every product
 * above reduces to products of Z'Z, Z'X, X'X and S. That keeps the cost of one test at a few milliseconds for the
 * site's designs, small enough for Monte Carlo studies.
 *
 * Scope and limits (checked against pbkrtest and lmerTest on the fixtures in __tests__/fixtures/kr): Gaussian
 * linear mixed models fitted by lmer() with any combination of random-effects terms the fitter supports (correlated,
 * uncorrelated, crossed, nested). ML fits are refitted with REML first, as pbkrtest does. At a singular fit the
 * method is computed as pbkrtest computes it (a zero variance is kept as a parameter, and a pseudo-inverse replaces
 * I⁻¹ if I is numerically singular), but its df are then no more trustworthy than pbkrtest's. Residual
 * correlation structures and GLMMs are not covered (pbkrtest does not cover them either).
 */
import { refit, type LmerFit, type LmerModel } from './fit';
import { cholesky, cholInverse, symEigen, fromRows, type Mat } from './linalg';
import { pFUpper, pT2 } from './distributions';

type M = number[][];

const zerosM = (r: number, c: number): M => Array.from({ length: r }, () => new Array(c).fill(0));
const mul = (A: M, B: M): M => {
  const r = A.length;
  const k = B.length;
  const c = k ? B[0].length : 0;
  const out = zerosM(r, c);
  for (let i = 0; i < r; i++) {
    const oi = out[i];
    const ai = A[i];
    for (let m = 0; m < k; m++) {
      const a = ai[m];
      if (a === 0) continue;
      const bm = B[m];
      for (let j = 0; j < c; j++) oi[j] += a * bm[j];
    }
  }
  return out;
};
const tr = (A: M): M => (A.length ? A[0].map((_, j) => A.map((row) => row[j])) : []);
/** A' B. */
const tmul = (A: M, B: M): M => mul(tr(A), B);
const add = (A: M, B: M, b = 1): M => A.map((row, i) => row.map((v, j) => v + b * B[i][j]));
const scale = (A: M, s: number): M => A.map((row) => row.map((v) => v * s));
const trace = (A: M): number => A.reduce((s, row, i) => s + row[i], 0);
/** Σ_ij A_ij B_ji = tr(A B). */
const traceProd = (A: M, B: M): number => {
  let s = 0;
  for (let i = 0; i < A.length; i++) for (let j = 0; j < A[i].length; j++) s += A[i][j] * B[j][i];
  return s;
};
/** Σ_ij A_ij B_ij = tr(A' B). */
const sumProd = (A: M, B: M): number => {
  let s = 0;
  for (let i = 0; i < A.length; i++) for (let j = 0; j < A[i].length; j++) s += A[i][j] * B[i][j];
  return s;
};
const fromMat = (m: Mat): M => Array.from({ length: m.rows }, (_, i) => Array.from(m.data.subarray(i * m.cols, (i + 1) * m.cols)));

/** Inverse of a symmetric matrix as R's solve(), or MASS::ginv() if it is numerically singular (as pbkrtest). */
function symInverse(A: M): { inv: M; condition: number } {
  const n = A.length;
  const { values, vectors } = symEigen(fromRows(A));
  const condition = Math.min(...values.map(Math.abs));
  const maxAbs = Math.max(...values.map(Math.abs));
  const keep = condition > 1e-10 ? () => true : (v: number) => Math.abs(v) > Math.sqrt(2.220446e-16) * maxAbs;
  if (condition > 1e-10) {
    const L = cholesky(fromRows(A));
    if (L) return { inv: fromMat(cholInverse(L)), condition };
  }
  const inv = zerosM(n, n);
  for (let k = 0; k < n; k++) {
    if (!keep(values[k])) continue;
    for (let i = 0; i < n; i++) {
      const vik = vectors.data[i * n + k] / values[k];
      for (let j = 0; j < n; j++) inv[i][j] += vik * vectors.data[j * n + k];
    }
  }
  return { inv, condition };
}

/** One variance parameter γ_r: element (i, j) of a term's covariance matrix, or the residual variance. */
interface VarParam {
  name: string;
  value: number;
  /** Term index and the two components; undefined for the residual. */
  term?: number;
  i?: number;
  j?: number;
}

export interface KRAdjustment {
  /** Fixed-effect estimates at the variance parameters used (the REML estimates for krAdjust). */
  beta: number[];
  /** Unadjusted covariance of β̂, Φ. */
  vcov: M;
  /** Kenward–Roger adjusted covariance of β̂, Φ_A (pbkrtest::vcovAdj). */
  vcovAdj: M;
  /** The variance parameters γ, in pbkrtest's order: per term, the lower triangle of its covariance by column; then σ². */
  params: { name: string; value: number }[];
  /** P_r, one p × p matrix per variance parameter. */
  P: M[];
  /** W = 2 I⁻¹, the asymptotic covariance of the variance parameters. */
  W: M;
  /** Smallest absolute eigenvalue of I; below 1e-10 a pseudo-inverse was used. */
  condition: number;
}

const krCache = new WeakMap<LmerFit, KRAdjustment>();

/** The Kenward–Roger adjusted covariance matrix of the fixed effects and its ingredients (pbkrtest::vcovAdj). */
export function krAdjust(fit0: LmerFit): KRAdjustment {
  const cached = krCache.get(fit0);
  if (cached) return cached;
  const fit = fit0.REML ? fit0 : refit(fit0, fit0.model.response.y, { REML: true });
  const out = krAdjustAt(fit.model, fit.theta, fit.sigma);
  krCache.set(fit0, out);
  return out;
}

/**
 * The same quantities at given variance parameters (θ in lme4's parametrization and σ) instead of their estimates:
 * for example at the true values of a simulation, to show the df an approximation aims at when the variances are
 * known. Φ is then (X'V⁻¹X)⁻¹ at those parameters.
 */
export function krAdjustAt(model: LmerModel, theta: number[], sigma: number): KRAdjustment {
  const d = model.design;
  const q = d.q;
  const p = model.p;
  const n = d.n;
  const s2 = sigma * sigma;
  const T = model.blocks(theta);
  const state = model.evaluate(theta);
  if (!state) throw new Error('Kenward–Roger: the model cannot be evaluated at these parameters');

  // Λ (q × q, block diagonal) and S = Λ (Λ'Z'ZΛ + I)⁻¹ Λ'.
  const Lam = zerosM(q, q);
  d.re.forEach((t, ti) => {
    for (let l = 0; l < t.levels.length; l++) {
      const o = t.offset + l * t.k;
      for (let i = 0; i < t.k; i++) for (let j = 0; j <= i; j++) Lam[o + i][o + j] = T[ti][i * t.k + j];
    }
  });
  const W0 = fromMat(d.ZtZ);
  const Zx = fromMat(d.ZtX);
  const XX = fromMat(d.XtX);
  const Mm = add(tmul(Lam, mul(W0, Lam)), zerosM(q, q).map((row, i) => row.map((_, j) => (i === j ? 1 : 0))));
  const Lc = cholesky(fromRows(Mm));
  if (!Lc) throw new Error('Kenward–Roger: Λ\'Z\'ZΛ + I is not positive definite');
  const S = mul(mul(Lam, fromMat(cholInverse(Lc))), tr(Lam));

  // Products with R = I − Z S Z' (V⁻¹ = R / σ²).
  const SW = mul(S, W0);
  const SZx = mul(S, Zx);
  const Wr = add(W0, mul(W0, SW), -1); // Z'RZ
  const Fr = add(Zx, mul(W0, SZx), -1); // Z'RX
  const Xr = add(XX, tmul(Zx, SZx), -1); // X'RX
  const ZR2Z = add(Wr, mul(Wr, SW), -1); // Z'R²Z
  const ZR2X = add(Fr, mul(Wr, SZx), -1); // Z'R²X
  const XR2X = add(Xr, tmul(Fr, SZx), -1); // X'R²X
  const XR3X = add(add(Xr, tmul(Fr, SZx), -2), tmul(SZx, mul(Wr, SZx))); // X'R³X
  const trR2 = n - 2 * trace(SW) + traceProd(SW, SW);

  const C = scale(Wr, 1 / s2); // Z'V⁻¹Z
  const F = scale(Fr, 1 / s2); // Z'V⁻¹X
  const C2 = scale(ZR2Z, 1 / (s2 * s2)); // Z'V⁻²Z
  const F2 = scale(ZR2X, 1 / (s2 * s2)); // Z'V⁻²X
  const XV2X = scale(XR2X, 1 / (s2 * s2));
  const XV3X = scale(XR3X, 1 / (s2 * s2 * s2));
  const trV2 = trR2 / (s2 * s2);
  const Phi = fromMat(cholInverse(state.RX)).map((row) => row.map((v) => v * s2));

  // Variance parameters, in pbkrtest's order.
  const params: VarParam[] = [];
  d.re.forEach((t, ti) => {
    const cov = (i: number, j: number) => {
      let v = 0;
      for (let m = 0; m <= Math.min(i, j); m++) v += T[ti][i * t.k + m] * T[ti][j * t.k + m];
      return v * s2;
    };
    for (let j = 0; j < t.k; j++)
      for (let i = j; i < t.k; i++)
        params.push({ name: i === j ? `var(${t.group}: ${t.names[i]})` : `cov(${t.group}: ${t.names[i]}, ${t.names[j]})`, value: cov(i, j), term: ti, i, j });
  });
  params.push({ name: 'residual variance', value: s2 });
  const R = params.length;
  const res = R - 1;

  /** D_r A: D_r is the q × q matrix with G_r = Z D_r Z'. */
  const applyD = (r: number, A: M): M => {
    const { term, i, j } = params[r];
    const t = d.re[term!];
    const out = zerosM(q, A[0].length);
    for (let l = 0; l < t.levels.length; l++) {
      const a = t.offset + l * t.k + i!;
      const b = t.offset + l * t.k + j!;
      if (a === b) out[a] = [...A[a]];
      else {
        out[a] = [...A[b]];
        out[b] = [...A[a]];
      }
    }
    return out;
  };
  /** tr(D_r B). */
  const traceD = (r: number, B: M): number => {
    const { term, i, j } = params[r];
    const t = d.re[term!];
    let s = 0;
    for (let l = 0; l < t.levels.length; l++) {
      const a = t.offset + l * t.k + i!;
      const b = t.offset + l * t.k + j!;
      s += a === b ? B[a][a] : B[a][b] + B[b][a];
    }
    return s;
  };

  const DF: M[] = [];
  const CDF: M[] = [];
  const DC: M[] = [];
  const P: M[] = [];
  for (let r = 0; r < res; r++) {
    DF[r] = applyD(r, F);
    CDF[r] = mul(C, DF[r]);
    DC[r] = applyD(r, C);
    P[r] = scale(tmul(F, DF[r]), -1);
  }
  P[res] = scale(XV2X, -1);
  const Q = (r: number, s: number): M => {
    if (r < res && s < res) return tmul(DF[r], CDF[s]);
    if (r === res && s === res) return XV3X;
    if (r === res) return tmul(F2, DF[s]);
    return tmul(DF[r], F2);
  };
  const K = (r: number, s: number): number => {
    if (r < res && s < res) return traceProd(DC[r], DC[s]);
    if (r === res && s === res) return trV2;
    return traceD(r === res ? s : r, C2);
  };

  const QQ: M[][] = Array.from({ length: R }, () => new Array(R));
  const IE2 = zerosM(R, R);
  const PhiP = P.map((Pr) => mul(Phi, Pr));
  for (let r = 0; r < R; r++)
    for (let s = r; s < R; s++) {
      const Qrs = Q(r, s);
      QQ[r][s] = Qrs;
      QQ[s][r] = tr(Qrs);
      IE2[r][s] = IE2[s][r] = K(r, s) - 2 * sumProd(Phi, Qrs) + traceProd(PhiP[r], PhiP[s]);
    }
  const { inv, condition } = symInverse(IE2);
  const W = scale(inv, 2);
  let U = zerosM(p, p);
  for (let r = 0; r < R; r++)
    for (let s = 0; s < R; s++) {
      if (W[r][s] === 0) continue;
      U = add(U, add(QQ[r][s], mul(P[r], PhiP[s]), -1), W[r][s]);
    }
  const vcovAdj = add(Phi, mul(mul(Phi, U), Phi), 2).map((row, i, A) => row.map((v, j) => (v + A[j][i]) / 2));
  return { beta: Array.from(state.beta), vcov: Phi, vcovAdj, params: params.map(({ name, value }) => ({ name, value })), P, W, condition };
}

export interface KRTest {
  /** Scaled F statistic (KRmodcomp's "Ftest"). */
  F: number;
  numDF: number;
  /** Kenward–Roger denominator degrees of freedom. */
  denDF: number;
  p: number;
  /** The scaling factor λ applied to the Wald F statistic (exactly 1 for a single contrast). */
  Fscaling: number;
  /** Unscaled Wald F with the adjusted covariance, and its p-value on (numDF, denDF). */
  FU: number;
  pU: number;
}

const divZero = (x: number, y: number, tol = 1e-14) => (Math.abs(x) < tol && Math.abs(y) < tol ? 1 : x / y);

function numericRank(L: M): number {
  const { values } = symEigen(fromRows(mul(L, tr(L))));
  const max = Math.max(...values.map(Math.abs));
  return values.filter((v) => Math.abs(v) > 1e-10 * max).length;
}

/** The df ingredients A1, A2 of a hypothesis L β = 0. */
function krA(adj: KRAdjustment, L: M): { A1: number; A2: number } {
  const Phi = adj.vcov;
  const LPhiLinv = symInverse(mul(mul(L, Phi), tr(L))).inv;
  const Theta = mul(mul(tr(L), LPhiLinv), L);
  const ThetaPhi = mul(Theta, Phi);
  const u = adj.P.map((Pr) => mul(mul(ThetaPhi, Pr), Phi));
  const tru = u.map(trace);
  let A1 = 0;
  let A2 = 0;
  const R = u.length;
  for (let i = 0; i < R; i++)
    for (let j = i; j < R; j++) {
      const e = i === j ? 1 : 2;
      A1 += e * adj.W[i][j] * tru[i] * tru[j];
      A2 += e * adj.W[i][j] * traceProd(u[i], u[j]);
    }
  return { A1, A2 };
}

/** Kenward–Roger F test of L β = 0 (pbkrtest::KRmodcomp with a restriction matrix; lmerTest's anova with KR df). */
export function krTest(fit: LmerFit, Lrows: number[][], betaH?: number[]): KRTest {
  const adj = krAdjust(fit);
  const L = Lrows;
  const q = numericRank(L);
  const { A1, A2 } = krA(adj, L);
  const B = (A1 + 6 * A2) / (2 * q);
  const g = ((q + 1) * A1 - (q + 4) * A2) / ((q + 2) * A2);
  const den = 3 * q + 2 * (1 - g);
  const c1 = g / den;
  const c2 = (q - g) / den;
  const c3 = (q + 2 - g) / den;
  let V0 = 1 + c1 * B;
  const V1 = 1 - c2 * B;
  const V2 = 1 - c3 * B;
  if (Math.abs(V0) < 1e-10) V0 = 0;
  const rho = (1 / q) * divZero(1 - A2 / q, V1) ** 2 * (V0 / V2);
  const df2 = 4 + (q + 2) / (q * rho - 1);
  const Fscaling = Math.abs(df2 - 2) < 0.01 ? 1 : (df2 * (1 - A2 / q)) / (df2 - 2);
  const beta = adj.beta.map((b, i) => b - (betaH?.[i] ?? 0));
  const Lb = L.map((row) => row.reduce((s, l, i) => s + l * beta[i], 0));
  const VLinv = symInverse(mul(mul(L, adj.vcovAdj), tr(L))).inv;
  const wald = Lb.reduce((s, a, i) => s + a * VLinv[i].reduce((t, v, j) => t + v * Lb[j], 0), 0);
  const FU = wald / q;
  const F = Fscaling * FU;
  return { F, numDF: q, denDF: df2, p: pFUpper(F, q, df2), Fscaling, FU, pU: pFUpper(FU, q, df2) };
}

export interface KRContrast {
  estimate: number;
  /** Standard error from the adjusted covariance Φ_A. */
  se: number;
  /** Unadjusted standard error (from Φ, as lme4 reports it). */
  seUnadjusted: number;
  df: number;
  t: number;
  p: number;
}

/** t test of one contrast L'β with Kenward–Roger's adjusted SE and df (lmerTest's contest1D, ddf = "Kenward-Roger"). */
export function krContrast(fit: LmerFit, L: number[]): KRContrast {
  const adj = krAdjust(fit);
  const df = krDf(adj, L);
  const estimate = L.reduce((s, l, i) => s + l * adj.beta[i], 0);
  const qf = (V: M) => L.reduce((s, a, i) => s + a * V[i].reduce((t, v, j) => t + v * L[j], 0), 0);
  const se = Math.sqrt(qf(adj.vcovAdj));
  const t = estimate / se;
  return { estimate, se, seUnadjusted: Math.sqrt(qf(adj.vcov)), df, t, p: pT2(t, df) };
}

/** Kenward–Roger df of one contrast (pbkrtest::Lb_ddf). */
export function krDf(adj: KRAdjustment, L: number[]): number {
  const { A2 } = krA(adj, [L]);
  // pbkrtest::ddf_Lb: the general formula with q = 1, where A1 = A2 and the result reduces to 2 / A2.
  const A1 = A2;
  const B = (A1 + 6 * A2) / 2;
  const g = (2 * A1 - 5 * A2) / (3 * A2);
  const c1 = g / (3 + 2 * (1 - g));
  const c2 = (1 - g) / (3 + 2 * (1 - g));
  const c3 = (3 - g) / (3 + 2 * (1 - g));
  let V0 = 1 + c1 * B;
  const V1 = 1 - c2 * B;
  const V2 = 1 - c3 * B;
  if (Math.abs(V0) < 1e-10) V0 = 0;
  const rho = divZero(1 - A2, V1) ** 2 * (V0 / V2);
  return 4 + 3 / (rho - 1);
}

export interface KRCoefRow extends KRContrast {
  name: string;
}

/** Coefficient table with Kenward–Roger t tests, as summary(fit, ddf = "Kenward-Roger") in lmerTest. */
export function coefTableKR(fit: LmerFit): KRCoefRow[] {
  return fit.coefNames.map((name, i) => ({ name, ...krContrast(fit, fit.beta.map((_, j) => (j === i ? 1 : 0))) }));
}

export interface KRAnovaRow extends KRTest {
  term: string;
}

/** F test of each fixed-effect term with Kenward–Roger's method (lmerTest anova(fit, ddf = "Kenward-Roger")). */
export function anovaTermsKR(fit: LmerFit): KRAnovaRow[] {
  const p = fit.beta.length;
  return fit.model.design.xTerms.map((t) => {
    const L = t.columns.map((c) => Array.from({ length: p }, (_, j) => (j === c ? 1 : 0)));
    return { term: t.name, ...krTest(fit, L) };
  });
}
