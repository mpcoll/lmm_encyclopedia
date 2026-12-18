/**
 * Type II F tests for the fixed-effect terms of a mixed model (Type III tests are anovaTerms() in inference.ts on a
 * model fitted with sum-to-zero contrasts).
 *
 * The Type II hypothesis for a term F is the one an ordinary least-squares Type II sum of squares tests: F adjusted
 * for every term that does not contain it, ignoring the terms that contain it (its interactions). Its contrast matrix
 * is L = X_F' (I − P_O) X, where O are the columns of the terms that do not contain F (intercept included) and P_O the
 * projection onto them; the rows of L are then tested jointly with Satterthwaite's df (contestMD), as lmerTest's
 * anova(type = 2) does. In a balanced design Types II and III coincide.
 */
import type { LmerFit } from './fit';
import { contestMD, type AnovaRow } from './inference';
import { cholesky, cholInverse, fromRows, toRows } from './linalg';

const varsOf = (term: string) => term.split(':');
const contains = (big: string, small: string) => big !== small && varsOf(small).every((v) => varsOf(big).includes(v));

export function type2Tests(fit: LmerFit): AnovaRow[] {
  const d = fit.model.design;
  const n = d.n;
  const p = d.X.cols;
  const X = (i: number, j: number) => d.X.data[i * p + j];
  return d.xTerms.map((term) => {
    const owned = new Set(d.xTerms.filter((t) => t.name === term.name || contains(t.name, term.name)).flatMap((t) => t.columns));
    const O = Array.from({ length: p }, (_, j) => j).filter((j) => !owned.has(j));
    // Residualize every column of X on X_O: R = (I − P_O) X.
    const XtX = (a: number[], b: number[]) => a.map((i) => b.map((j) => { let s = 0; for (let r = 0; r < n; r++) s += X(r, i) * X(r, j); return s; }));
    let R: number[][]; // n × p
    const all = Array.from({ length: p }, (_, j) => j);
    if (O.length === 0) R = Array.from({ length: n }, (_, r) => all.map((j) => X(r, j)));
    else {
      const G = cholesky(fromRows(XtX(O, O)));
      if (!G) throw new Error('Singular design');
      const Ginv = toRows(cholInverse(G));
      const B = XtX(O, all); // |O| × p
      const coef = Ginv.map((row) => all.map((j) => row.reduce((s, g, k) => s + g * B[k][j], 0))); // (X_O'X_O)⁻¹ X_O'X
      R = Array.from({ length: n }, (_, r) => all.map((j) => X(r, j) - O.reduce((s, o, k) => s + X(r, o) * coef[k][j], 0)));
    }
    // L = X_F' R (rows: the term's columns).
    const L = term.columns.map((c) => all.map((j) => { let s = 0; for (let r = 0; r < n; r++) s += X(r, c) * R[r][j]; return s; }));
    // Scale rows for numerical stability (the test does not depend on the scale of L's rows).
    const Ls = L.map((row) => { const m = Math.max(...row.map(Math.abs)) || 1; return row.map((v) => v / m); });
    return { term: term.name, ...contestMD(fit, Ls) };
  });
}
