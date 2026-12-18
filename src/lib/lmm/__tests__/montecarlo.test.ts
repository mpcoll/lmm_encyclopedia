import { describe, expect, it } from 'vitest';
import { MonteCarloRunner, layoutData, simLayout, simulateY, summarize, wilson, type Analysis, type SimSpec } from '../montecarlo';
import { lmer } from '../fit';
import { coefTable, lrt } from '../inference';
import { pT2 } from '../distributions';

const base: SimSpec = {
  nSubj: 12,
  nItem: 8,
  reps: 1,
  layout: 'within',
  beta: [500, 0],
  subj: { int: 60, slope: 40, cor: 0.3 },
  item: { int: 40, slope: 30, cor: 0 },
  sigma: 80,
};

describe('simLayout', () => {
  it('counterbalances a within-participant, within-item condition', () => {
    const lay = simLayout(base);
    expect(lay.n).toBe(96);
    for (let s = 0; s < base.nSubj; s++) {
      const cs = Array.from(lay.c).filter((_, r) => lay.subj[r] === s);
      expect(cs.filter((c) => c > 0).length).toBe(4);
    }
    for (let i = 0; i < base.nItem; i++) {
      const cs = Array.from(lay.c).filter((_, r) => lay.item[r] === i);
      expect(cs.filter((c) => c > 0).length).toBe(6);
    }
  });

  it('puts each participant in one condition in a between-participants design', () => {
    const lay = simLayout({ ...base, layout: 'between-subjects' });
    for (let s = 0; s < base.nSubj; s++) {
      const cs = new Set(Array.from(lay.c).filter((_, r) => lay.subj[r] === s));
      expect(cs.size).toBe(1);
    }
  });

  it('builds a design without items from repetitions', () => {
    const lay = simLayout({ ...base, nItem: 0, reps: 5 });
    expect(lay.n).toBe(12 * 2 * 5);
    expect(Array.from(lay.item).every((i) => i === -1)).toBe(true);
  });
});

describe('MonteCarloRunner', () => {
  const analyses: Analysis[] = [
    { id: 'max', label: 'Maximal', kind: 'lmer', formula: 'y ~ c + (1 + c | subj) + (1 + c | item)' },
    { id: 'int', label: 'Intercepts only', kind: 'lmer', formula: 'y ~ c + (1 | subj) + (1 | item)', df: 'wald' },
    { id: 'lm', label: 'Regression', kind: 'lm' },
    { id: 'f1', label: 'F1', kind: 'aggregate', by: 'subj' },
  ];
  const runner = new MonteCarloRunner(base, analyses);

  it('is deterministic in the seed', () => {
    expect(runner.replicate(3)).toEqual(runner.replicate(3));
    expect(runner.replicate(3)[2].estimate).not.toBe(runner.replicate(4)[2].estimate);
  });

  it('gives the same mixed-model answer as fitting the dataset directly', () => {
    const res = runner.replicate(7);
    const data = runner.data(7);
    const fit = lmer('y ~ c + (1 + c | subj) + (1 + c | item)', data);
    const row = coefTable(fit)[1];
    expect(res[0].estimate).toBeCloseTo(row.estimate, 4);
    expect(res[0].se).toBeCloseTo(row.se, 4);
    expect(Math.abs(res[0].df - row.df) / row.df).toBeLessThan(1e-3);
    const fitInt = lmer('y ~ c + (1 | subj) + (1 | item)', data);
    expect(res[1].estimate).toBeCloseTo(fitInt.beta[1], 4);
    expect(res[1].df).toBe(Infinity);
  });

  it('computes the by-participant (F1) paired t test', () => {
    const data = runner.data(5);
    const diffs: number[] = [];
    for (let s = 0; s < base.nSubj; s++) {
      const rows = Array.from({ length: data.y.length }, (_, r) => r).filter((r) => data.subj[r] === `s${String(s + 1).padStart(2, '0')}`);
      const m = (c: number) => {
        const v = rows.filter((r) => (data.c[r] as number) === c).map((r) => data.y[r] as number);
        return v.reduce((a: number, b: number) => a + b, 0) / v.length;
      };
      diffs.push(m(0.5) - m(-0.5));
    }
    const mean = diffs.reduce((a, b) => a + b, 0) / diffs.length;
    const sd = Math.sqrt(diffs.reduce((a, b) => a + (b - mean) ** 2, 0) / (diffs.length - 1));
    const t = mean / (sd / Math.sqrt(diffs.length));
    const res = runner.replicate(5)[3];
    expect(res.estimate).toBeCloseTo(mean, 8);
    expect(res.df).toBe(11);
    expect(res.p).toBeCloseTo(pT2(t, 11), 10);
  });

  it('shows the inflated false-positive rate of treating trials as independent', () => {
    // Large by-participant slope variance and many trials per participant: regression on trials is anticonservative,
    // the by-participant analysis is not.
    const spec: SimSpec = { ...base, nItem: 0, reps: 20, subj: { int: 50, slope: 60, cor: 0 }, sigma: 80 };
    const quick: Analysis[] = [
      { id: 'lm', label: 'Regression', kind: 'lm' },
      { id: 'f1', label: 'F1', kind: 'aggregate', by: 'subj' },
    ];
    const r = new MonteCarloRunner(spec, quick);
    const results = Array.from({ length: 400 }, (_, i) => r.replicate(1000 + i));
    const [lm, f1] = summarize(quick, results, 0);
    expect(lm.rejectRate).toBeGreaterThan(0.3);
    expect(f1.rejectRate).toBeGreaterThan(0.02);
    expect(f1.rejectRate).toBeLessThan(0.09);
    expect(f1.coverage).toBeGreaterThan(0.91);
    expect(lm.meanSE).toBeLessThan(lm.sdEstimate / 2);
  });
});

describe('selection of the random effects', () => {
  const formulas = ['y ~ c + (1 + c | subj) + (1 + c | item)', 'y ~ c + (1 + c | subj) + (1 | item)', 'y ~ c + (1 | subj) + (1 | item)'];
  const sel: Analysis = { id: 'sel', label: 'Selected', kind: 'select', formulas, alpha: 0.2 };

  it('follows the likelihood-ratio tests and tests c in the model it reaches', () => {
    const runner = new MonteCarloRunner(base, [sel]);
    const data = runner.data(11);
    const fits = formulas.map((f) => lmer(f, data));
    let k = 0;
    while (k + 1 < fits.length && !(lrt(fits[k + 1], fits[k], false).p < 0.2)) k++;
    const res = runner.replicate(11)[0];
    expect(res.choice).toBe(k);
    expect(res.estimate).toBeCloseTo(coefTable(fits[k])[1].estimate, 4);
    expect(res.se).toBeCloseTo(coefTable(fits[k])[1].se, 3);
  });

  it('keeps the slopes when they are large and drops them when they are absent', () => {
    const big = new MonteCarloRunner({ ...base, nSubj: 30, nItem: 20, subj: { int: 60, slope: 80, cor: 0 }, item: { int: 40, slope: 70, cor: 0 } }, [sel]);
    const none = new MonteCarloRunner({ ...base, nSubj: 30, nItem: 20, subj: { int: 60, slope: 0, cor: 0 }, item: { int: 40, slope: 0, cor: 0 } }, [sel]);
    const choices = (r: MonteCarloRunner) => Array.from({ length: 12 }, (_, i) => r.replicate(200 + i)[0].choice);
    expect(choices(big).filter((c) => c === 0).length).toBeGreaterThanOrEqual(10);
    expect(choices(none).filter((c) => c === 2).length).toBeGreaterThanOrEqual(7);
  });

  it('shares fits between analyses without changing the results', () => {
    const one = new MonteCarloRunner(base, [{ id: 'm', label: 'm', kind: 'lmer', formula: formulas[0] }]);
    const both = new MonteCarloRunner(base, [sel, { id: 'm', label: 'm', kind: 'lmer', formula: formulas[0] }]);
    expect(both.replicate(5)[1]).toEqual(one.replicate(5)[0]);
  });
});

describe('quasi-Newton fits near a zero variance', () => {
  it('does not stop at θ = 0 when lme4 (Nelder–Mead) finds a positive variance', () => {
    // Small ICC, few participants: the profiled deviance is flat at θ = 0, where a bounded search used to stop.
    const spec: SimSpec = { ...base, nSubj: 12, nItem: 0, reps: 25, layout: 'between-subjects', subj: { int: 22.9, slope: 0, cor: 0 }, sigma: 100 };
    const lay = simLayout(spec);
    let worse = 0;
    for (let s = 1; s <= 60; s++) {
      const d = layoutData(spec, lay, simulateY(spec, lay, s));
      const nm = lmer('y ~ c + (1 | subj)', d);
      const bf = lmer('y ~ c + (1 | subj)', d, { optimizer: { method: 'bfgs' } });
      if (bf.objective > nm.objective + 1e-6) worse++;
      expect(bf.singular).toBe(nm.singular);
    }
    expect(worse).toBe(0);
  });
});

describe('summaries', () => {
  it('computes rejection rates, bias and coverage', () => {
    const a: Analysis[] = [{ id: 'x', label: 'x', kind: 'lm' }];
    const mk = (estimate: number, p: number, lo: number, hi: number) => [{ estimate, se: 1, df: 10, p, lo, hi, singular: false, failed: false }];
    const s = summarize(a, [mk(1, 0.01, 0.5, 1.5), mk(3, 0.2, 2, 4), [{ ...mk(0, 0, 0, 0)[0], failed: true }]], 1)[0];
    expect(s.n).toBe(2);
    expect(s.failed).toBe(1);
    expect(s.rejectRate).toBe(0.5);
    expect(s.bias).toBe(1);
    expect(s.coverage).toBe(0.5);
  });

  it('gives Wilson intervals', () => {
    const [lo, hi] = wilson(0.05, 1000);
    expect(lo).toBeCloseTo(0.0382, 3);
    expect(hi).toBeCloseTo(0.0652, 3);
  });
});
