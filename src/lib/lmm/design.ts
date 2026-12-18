/**
 * Model frame and design matrices for a mixed model: the fixed-effects matrix X, the random-effects matrix Z (stored
 * sparsely, row by row) and the cross-products the fitter needs. Follows R's and lme4's conventions so that
 * coefficient names and estimates match theirs:
 *  - string columns are factors; levels are sorted unless given;
 *  - contrasts default to treatment coding; `contrasts` applies to the fixed effects only, as in lme4, and random-effect
 *    terms use treatment coding unless `randomContrasts` is given;
 *  - a factor gets full indicator coding when the term without it is absent (R's rule), e.g. (0 + cond | subj);
 *  - rows with a missing value in any variable used by the model are dropped (na.omit).
 */
import { parseFormula, termName, type ParsedFormula, type Term, type TermSet } from './formula';
import { zeros, type Mat } from './linalg';

export type Column = ArrayLike<number | string | null | undefined>;
export type Data = Record<string, Column>;

/** Built-in codings, or a custom matrix: one row per level (in level order), one column per contrast. */
export type ContrastSpec = 'treatment' | 'sum' | 'helmert' | { matrix: number[][]; names?: string[] };

export interface DesignOptions {
  /** Contrast coding of factors in the fixed effects. Default: treatment. */
  contrasts?: Record<string, ContrastSpec>;
  /** Contrast coding of factors inside random-effect terms. Default: treatment (as lme4). */
  randomContrasts?: Record<string, ContrastSpec>;
  /** Level order of factors (the first level is the reference for treatment coding). Default: sorted. */
  levels?: Record<string, string[]>;
}

export interface ReTerm {
  /** Grouping factor name as lme4 prints it, e.g. 'subj' or 'class:school'. */
  group: string;
  /** Names of the random effects within each level, e.g. ['(Intercept)', 'Days']. */
  names: string[];
  /** Number of random effects per level. */
  k: number;
  /** Levels of the grouping factor. */
  levels: string[];
  /** Position of this term's first column in Z. */
  offset: number;
  /** Level index of each observation. */
  rowLevel: Int32Array;
  /** k values per observation (row-major n x k): the term's model-matrix row. */
  rowValues: Float64Array;
}

export interface Design {
  formula: ParsedFormula;
  n: number;
  /** Fixed-effects matrix (n x p) and its column names. */
  X: Mat;
  xNames: string[];
  /** Fixed-effect terms and the columns of X each one owns (for F tests); the intercept is not a term. */
  xTerms: { name: string; columns: number[] }[];
  y: Float64Array;
  re: ReTerm[];
  /** Total number of random effects (columns of Z). */
  q: number;
  /** Indices of the rows of the input data that were kept. */
  rows: number[];
  /** Precomputed cross-products that do not depend on y. */
  ZtZ: Mat;
  ZtX: Mat;
  XtX: Mat;
}

const isMissing = (v: unknown) => v === null || v === undefined || (typeof v === 'number' && Number.isNaN(v));

function contrastMatrix(spec: ContrastSpec, levels: string[], v: string): { matrix: number[][]; names: string[] } {
  const k = levels.length;
  if (k < 2) throw new Error(`Factor "${v}" has fewer than two levels`);
  if (typeof spec === 'object') {
    if (spec.matrix.length !== k) throw new Error(`Contrast matrix for "${v}" needs ${k} rows (one per level)`);
    const m = spec.matrix[0].length;
    return { matrix: spec.matrix, names: (spec.names ?? Array.from({ length: m }, (_, j) => String(j + 1))).map((s) => v + s) };
  }
  if (spec === 'treatment') {
    return { matrix: levels.map((_, i) => levels.slice(1).map((_, j) => (i === j + 1 ? 1 : 0))), names: levels.slice(1).map((l) => v + l) };
  }
  if (spec === 'sum') {
    return {
      matrix: levels.map((_, i) => Array.from({ length: k - 1 }, (_, j) => (i === k - 1 ? -1 : i === j ? 1 : 0))),
      names: Array.from({ length: k - 1 }, (_, j) => `${v}${j + 1}`),
    };
  }
  if (spec === 'helmert') {
    return {
      matrix: levels.map((_, i) => Array.from({ length: k - 1 }, (_, j) => (i <= j ? -1 : i === j + 1 ? j + 1 : 0))),
      names: Array.from({ length: k - 1 }, (_, j) => `${v}${j + 1}`),
    };
  }
  throw new Error(`Unknown contrast "${String(spec)}"`);
}

interface Frame {
  n: number;
  numeric: Record<string, Float64Array>;
  factor: Record<string, { levels: string[]; codes: Int32Array }>;
}

/** Columns of the model matrix for a term set, R-style. */
function buildColumns(ts: TermSet, frame: Frame, contrasts: Record<string, ContrastSpec>): { names: string[]; cols: Float64Array[]; termCols: { name: string; columns: number[] }[] } {
  const names: string[] = [];
  const cols: Float64Array[] = [];
  const termCols: { name: string; columns: number[] }[] = [];
  const n = frame.n;
  if (ts.intercept) {
    names.push('(Intercept)');
    cols.push(new Float64Array(n).fill(1));
  }
  const present = new Set(ts.terms.map((t) => [...t].sort().join(':')));
  let emptyPresent = ts.intercept;
  for (const term of ts.terms) {
    // For each variable: its coding (columns over observations) and names.
    const parts = term.map((v): { names: string[]; cols: Float64Array[] } => {
      if (frame.numeric[v]) return { names: [v], cols: [frame.numeric[v]] };
      const f = frame.factor[v];
      if (!f) throw new Error(`Variable "${v}" not found in the data`);
      const rest = term.filter((w) => w !== v);
      const marginPresent = rest.length === 0 ? emptyPresent : present.has([...rest].sort().join(':'));
      const coding = marginPresent
        ? contrastMatrix(contrasts[v] ?? 'treatment', f.levels, v)
        : { matrix: f.levels.map((_, i) => f.levels.map((_, j) => (i === j ? 1 : 0))), names: f.levels.map((l) => v + l) };
      if (!marginPresent && rest.length === 0) emptyPresent = true; // R: only the first such factor is fully coded
      const m = coding.names.length;
      const out = Array.from({ length: m }, () => new Float64Array(n));
      for (let r = 0; r < n; r++) {
        const row = coding.matrix[f.codes[r]];
        for (let j = 0; j < m; j++) out[j][r] = row[j];
      }
      return { names: coding.names, cols: out };
    });
    // Product of the parts; the first variable varies fastest (R's order).
    let accNames = [''];
    let accCols: Float64Array[] = [new Float64Array(n).fill(1)];
    parts.forEach((part, pi) => {
      const nn: string[] = [];
      const nc: Float64Array[] = [];
      for (let b = 0; b < part.names.length; b++) {
        for (let a = 0; a < accNames.length; a++) {
          nn.push(pi === 0 ? part.names[b] : `${accNames[a]}:${part.names[b]}`);
          const c = new Float64Array(n);
          for (let r = 0; r < n; r++) c[r] = accCols[a][r] * part.cols[b][r];
          nc.push(c);
        }
      }
      accNames = nn;
      accCols = nc;
    });
    termCols.push({ name: termName(term), columns: accNames.map((_, i) => names.length + i) });
    names.push(...accNames);
    cols.push(...accCols);
  }
  return { names, cols, termCols };
}

export function buildDesign(formula: string | ParsedFormula, data: Data, options: DesignOptions = {}): Design {
  const f = typeof formula === 'string' ? parseFormula(formula) : formula;
  const vars = f.variables;
  for (const v of vars) if (!(v in data)) throw new Error(`Variable "${v}" not found in the data`);
  const nAll = data[vars[0]].length;
  const rows: number[] = [];
  for (let r = 0; r < nAll; r++) if (vars.every((v) => !isMissing(data[v][r]))) rows.push(r);
  const n = rows.length;
  if (n === 0) throw new Error('No complete observations');

  const groupingVars = new Set(f.random.flatMap((t) => t.group));
  const frame: Frame = { n, numeric: {}, factor: {} };
  for (const v of vars) {
    const col = data[v];
    const isFactor = typeof col[rows[0]] === 'string' || options.levels?.[v] !== undefined || groupingVars.has(v);
    if (!isFactor) {
      const a = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const x = col[rows[i]];
        if (typeof x !== 'number') throw new Error(`Column "${v}" mixes numbers and strings`);
        a[i] = x;
      }
      frame.numeric[v] = a;
    } else {
      const vals = rows.map((r) => String(col[r]));
      const numericIds = typeof col[rows[0]] === 'number';
      const levels =
        options.levels?.[v] ??
        [...new Set(vals)].sort((a, b) => (numericIds ? Number(a) - Number(b) : a < b ? -1 : a > b ? 1 : 0));
      const index = new Map(levels.map((l, i) => [l, i]));
      const codes = new Int32Array(n);
      vals.forEach((x, i) => {
        const c = index.get(x);
        if (c === undefined) throw new Error(`Value "${x}" of "${v}" is not among the given levels`);
        codes[i] = c;
      });
      frame.factor[v] = { levels, codes };
    }
  }
  if (frame.factor[f.response]) throw new Error(`The response "${f.response}" must be numeric`);

  const fixed = buildColumns(f.fixed, frame, options.contrasts ?? {});
  const p = fixed.names.length;
  const X = zeros(n, p);
  for (let r = 0; r < n; r++) for (let j = 0; j < p; j++) X.data[r * p + j] = fixed.cols[j][r];
  const y = Float64Array.from(frame.numeric[f.response]);

  // Random-effect terms. lme4 orders them by decreasing number of levels (stable).
  const reRaw = f.random.map((t) => {
    const labels = Array.from({ length: n }, (_, i) => t.group.map((g) => frame.factor[g].levels[frame.factor[g].codes[i]]).join(':'));
    const seen = new Set(labels);
    const levels = t.group.length === 1 ? frame.factor[t.group[0]].levels.filter((l) => seen.has(l)) : [...seen].sort();
    const index = new Map(levels.map((l, i) => [l, i]));
    const lhs = buildColumns(t.lhs, frame, options.randomContrasts ?? {});
    const k = lhs.names.length;
    if (k === 0) throw new Error(`Random-effects term for "${t.groupName}" has no columns`);
    const rowLevel = Int32Array.from(labels, (l) => index.get(l)!);
    const rowValues = new Float64Array(n * k);
    for (let i = 0; i < n; i++) for (let j = 0; j < k; j++) rowValues[i * k + j] = lhs.cols[j][i];
    return { group: t.groupName, names: lhs.names, k, levels, offset: 0, rowLevel, rowValues };
  });
  const re: ReTerm[] = reRaw.map((t, i) => ({ t, i })).sort((a, b) => b.t.levels.length - a.t.levels.length || a.i - b.i).map((x) => x.t);
  let q = 0;
  for (const t of re) {
    t.offset = q;
    q += t.k * t.levels.length;
  }

  // Cross-products. Each row of Z has sum(k) non-zeros.
  const ZtZ = zeros(q, q);
  const ZtX = zeros(q, p);
  const XtX = zeros(p, p);
  const idx: number[] = [];
  const val: number[] = [];
  for (let r = 0; r < n; r++) {
    idx.length = 0;
    val.length = 0;
    for (const t of re) {
      const base = t.offset + t.rowLevel[r] * t.k;
      for (let j = 0; j < t.k; j++) {
        idx.push(base + j);
        val.push(t.rowValues[r * t.k + j]);
      }
    }
    for (let a = 0; a < idx.length; a++) {
      if (val[a] === 0) continue;
      const ro = idx[a] * q;
      for (let b = 0; b < idx.length; b++) ZtZ.data[ro + idx[b]] += val[a] * val[b];
      const xo = idx[a] * p;
      for (let j = 0; j < p; j++) ZtX.data[xo + j] += val[a] * X.data[r * p + j];
    }
    for (let i = 0; i < p; i++) {
      const xi = X.data[r * p + i];
      if (xi === 0) continue;
      for (let j = 0; j < p; j++) XtX.data[i * p + j] += xi * X.data[r * p + j];
    }
  }
  return { formula: f, n, X, xNames: fixed.names, xTerms: fixed.termCols, y, re, q, rows, ZtZ, ZtX, XtX };
}

/** Z' v for a vector over observations. */
export function ztVec(d: Design, v: ArrayLike<number>): Float64Array {
  const out = new Float64Array(d.q);
  for (const t of d.re) {
    for (let r = 0; r < d.n; r++) {
      const base = t.offset + t.rowLevel[r] * t.k;
      for (let j = 0; j < t.k; j++) out[base + j] += t.rowValues[r * t.k + j] * v[r];
    }
  }
  return out;
}

/** Z b for a vector over random effects. */
export function zVec(d: Design, b: ArrayLike<number>): Float64Array {
  const out = new Float64Array(d.n);
  for (const t of d.re) {
    for (let r = 0; r < d.n; r++) {
      const base = t.offset + t.rowLevel[r] * t.k;
      let s = 0;
      for (let j = 0; j < t.k; j++) s += t.rowValues[r * t.k + j] * b[base + j];
      out[r] += s;
    }
  }
  return out;
}

export type { Term };
