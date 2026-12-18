import { describe, expect, it } from 'vitest';
import { levelCounts, relation, withinSplit } from '../designcheck';

describe('relation', () => {
  it('recognizes nested, crossed and partially crossed factors', () => {
    // classes nested in schools (unique class labels)
    const school = ['A', 'A', 'A', 'A', 'B', 'B', 'B', 'B'];
    const cls = ['A1', 'A1', 'A2', 'A2', 'B1', 'B1', 'B2', 'B2'];
    expect(relation(cls, school).kind).toBe('nested');
    expect(relation(school, cls).kind).toBe('nested (reverse)');
    // reused labels 1, 2 in each school look crossed
    const clsReused = ['1', '1', '2', '2', '1', '1', '2', '2'];
    expect(relation(clsReused, school).kind).toBe('crossed');
    // every participant sees every item
    const subj = ['s1', 's1', 's2', 's2'];
    const item = ['i1', 'i2', 'i1', 'i2'];
    expect(relation(item, subj)).toMatchObject({ kind: 'crossed', filled: 1, nInner: 2, nOuter: 2 });
    // each participant sees two of three items
    const subj2 = ['s1', 's1', 's2', 's2', 's3', 's3'];
    const item2 = ['i1', 'i2', 'i2', 'i3', 'i3', 'i1'];
    const r = relation(item2, subj2);
    expect(r.kind).toBe('partially crossed');
    expect(r.filled).toBeCloseTo(6 / 9, 12);
  });
  it('ignores rows with missing values', () => {
    expect(relation(['a', 'b', null], ['x', 'y', 'x']).kind).toBe('nested');
  });
});

describe('withinSplit', () => {
  const subj = ['s1', 's1', 's1', 's1', 's2', 's2', 's2', 's2'];
  it('classifies a counterbalanced condition as within', () => {
    const r = withinSplit(['A', 'B', 'A', 'B', 'A', 'B', 'A', 'B'], subj);
    expect(r.kind).toBe('within');
    expect(r.levelsVarying).toBe(1);
    expect(r.withinShare).toBeCloseTo(1, 12);
  });
  it('classifies a group factor as between', () => {
    const r = withinSplit(['ctl', 'ctl', 'ctl', 'ctl', 'pat', 'pat', 'pat', 'pat'], subj);
    expect(r).toMatchObject({ kind: 'between', levelsVarying: 0, withinShare: 0 });
  });
  it('splits a numeric predictor into within and between sums of squares', () => {
    // participant means 1 and 3; deviations ±1 around them
    const x = [0, 2, 0, 2, 2, 4, 2, 4];
    const r = withinSplit(x, subj);
    // within SS = 8 × 1 = 8, total SS = 8 + 8 × 1 = 16
    expect(r.withinShare).toBeCloseTo(0.5, 12);
    expect(r.kind).toBe('both');
  });
});

describe('levelCounts', () => {
  it('summarizes observations per level', () => {
    expect(levelCounts(['a', 'a', 'a', 'b', 'c', 'c'])).toEqual({ levels: 3, min: 1, median: 2, max: 3 });
  });
});
