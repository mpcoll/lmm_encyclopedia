/**
 * Describing the structure of a long-format dataset before modelling it: how two grouping factors relate (nested,
 * crossed or partially crossed), whether a predictor varies within the levels of a grouping factor, and how many
 * observations each level has. Used by the "Design & data" demos; the same checks are given as Python and R code on
 * those pages.
 */
import type { Column } from './design';

const key = (v: unknown) => (v === null || v === undefined ? null : String(v));

export interface Relation {
  /** Every level of `inner` occurs with exactly one level of `outer` (inner is nested in outer). */
  nested: boolean;
  /** Every level of `outer` occurs with exactly one level of `inner`. */
  nestedReverse: boolean;
  /** Proportion of the inner × outer combinations that occur in the data. 1 = fully crossed. */
  filled: number;
  /** 'nested', 'crossed' (every combination present), 'partially crossed', or 'nested (reverse)'. */
  kind: 'nested' | 'nested (reverse)' | 'crossed' | 'partially crossed';
  nInner: number;
  nOuter: number;
}

/** How two grouping factors relate in the data. Rows with a missing value in either are ignored. */
export function relation(inner: Column, outer: Column): Relation {
  const outersOf = new Map<string, Set<string>>();
  const innersOf = new Map<string, Set<string>>();
  for (let r = 0; r < inner.length; r++) {
    const a = key(inner[r]);
    const b = key(outer[r]);
    if (a === null || b === null) continue;
    if (!outersOf.has(a)) outersOf.set(a, new Set());
    if (!innersOf.has(b)) innersOf.set(b, new Set());
    outersOf.get(a)!.add(b);
    innersOf.get(b)!.add(a);
  }
  const nInner = outersOf.size;
  const nOuter = innersOf.size;
  let pairs = 0;
  outersOf.forEach((s) => (pairs += s.size));
  const nested = [...outersOf.values()].every((s) => s.size === 1);
  const nestedReverse = [...innersOf.values()].every((s) => s.size === 1);
  const filled = nInner && nOuter ? pairs / (nInner * nOuter) : 0;
  const kind = nested && nOuter > 1 ? 'nested' : nestedReverse && nInner > 1 ? 'nested (reverse)' : filled === 1 ? 'crossed' : 'partially crossed';
  return { nested, nestedReverse, filled, kind, nInner, nOuter };
}

export interface WithinSplit {
  /** Proportion of the grouping factor's levels in which the predictor takes more than one value. */
  levelsVarying: number;
  /**
   * For a numeric predictor, the share of its total sum of squares that lies within levels (0 = purely between,
   * 1 = purely within, e.g. a counterbalanced condition). For a categorical predictor, the same computed on the
   * indicator of each level, averaged.
   */
  withinShare: number;
  /** 'within', 'between' or 'both', from withinShare (thresholds 0.98 and 0.02). */
  kind: 'within' | 'between' | 'both';
}

function sumsOfSquares(x: number[], g: string[]): { within: number; total: number } {
  const n = x.length;
  const mean = x.reduce((s, v) => s + v, 0) / n;
  const sums = new Map<string, [number, number]>();
  x.forEach((v, i) => {
    const e = sums.get(g[i]) ?? [0, 0];
    e[0] += v;
    e[1]++;
    sums.set(g[i], e);
  });
  let within = 0;
  let total = 0;
  x.forEach((v, i) => {
    const [s, c] = sums.get(g[i])!;
    within += (v - s / c) ** 2;
    total += (v - mean) ** 2;
  });
  return { within, total };
}

/** Does `x` vary within the levels of the grouping factor `g`, between them, or both? */
export function withinSplit(x: Column, g: Column): WithinSplit {
  const rows: number[] = [];
  for (let r = 0; r < x.length; r++) if (key(x[r]) !== null && key(g[r]) !== null) rows.push(r);
  const gs = rows.map((r) => String(g[r]));
  const values = new Map<string, Set<string>>();
  rows.forEach((r, i) => {
    if (!values.has(gs[i])) values.set(gs[i], new Set());
    values.get(gs[i])!.add(String(x[r]));
  });
  const levelsVarying = [...values.values()].filter((s) => s.size > 1).length / Math.max(1, values.size);
  const numeric = rows.every((r) => typeof x[r] === 'number');
  let withinShare: number;
  if (numeric) {
    const { within, total } = sumsOfSquares(rows.map((r) => x[r] as number), gs);
    withinShare = total > 0 ? within / total : 0;
  } else {
    const levels = [...new Set(rows.map((r) => String(x[r])))];
    let w = 0;
    let t = 0;
    for (const lev of levels) {
      const { within, total } = sumsOfSquares(rows.map((r) => (String(x[r]) === lev ? 1 : 0)), gs);
      w += within;
      t += total;
    }
    withinShare = t > 0 ? w / t : 0;
  }
  const kind = withinShare >= 0.98 ? 'within' : withinShare <= 0.02 ? 'between' : 'both';
  return { levelsVarying, withinShare, kind };
}

/** Numbers of observations per level of a grouping factor. */
export function levelCounts(g: Column): { levels: number; min: number; median: number; max: number } {
  const counts = new Map<string, number>();
  for (let r = 0; r < g.length; r++) {
    const k = key(g[r]);
    if (k !== null) counts.set(k, (counts.get(k) ?? 0) + 1);
  }
  const c = [...counts.values()].sort((a, b) => a - b);
  if (!c.length) return { levels: 0, min: 0, median: 0, max: 0 };
  const mid = Math.floor(c.length / 2);
  return { levels: c.length, min: c[0], median: c.length % 2 ? c[mid] : (c[mid - 1] + c[mid]) / 2, max: c[c.length - 1] };
}
