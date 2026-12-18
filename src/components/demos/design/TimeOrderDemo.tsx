import { useMemo, useState } from 'react';
import { Segmented, Slider } from '../ui';
import CurvePlot, { type Curve } from './CurvePlot';
import { lmer } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { qT2 } from '../../../lib/lmm/distributions';
import { simulateOrder, type OrderDesign, type OrderSpec } from '../../../lib/lmm/designsim';

/**
 * Practice effects and trial order. Two conditions, 40 trials each, responses speeding up over the session. The trial
 * order is fixed (all A, then all B), counterbalanced (half the participants A then B, half B then A) or random. The
 * plot shows mean RT per block of 8 trials for each condition; the table fits the condition effect with and without
 * a term for time.
 */
const TPC = 40;
const T = 2 * TPC;
const BIN = 8;

const ANALYSES = [
  { id: 'ignore', label: 'Ignore time', formula: 'rt ~ cond + (1 + cond | subj)' },
  { id: 'trial', label: '+ linear trial', formula: 'rt ~ cond + trial_c + (1 + cond + trial_c | subj)' },
  { id: 'half', label: '+ half of session', formula: 'rt ~ cond + half + (1 + cond | subj)' },
];

export default function TimeOrderDemo() {
  const [design, setDesign] = useState<OrderDesign>('fixed');
  const [shape, setShape] = useState<OrderSpec['shape']>('levels-off');
  const [practice, setPractice] = useState(80);
  const [effect, setEffect] = useState(0);
  const [seed, setSeed] = useState(1);

  const res = useMemo(() => {
    const spec: OrderSpec = { nSubj: 24, trialsPerCond: TPC, design, beta0: 600, effect, sdInt: 60, sdEffect: 20, practice, sdPractice: 30, shape, sigma: 80 };
    const d = simulateOrder(spec, seed);
    // Mean RT per bin of trials and condition, over participants.
    const nb = T / BIN;
    const sum = { A: new Array(nb).fill(0), B: new Array(nb).fill(0) };
    const cnt = { A: new Array(nb).fill(0), B: new Array(nb).fill(0) };
    d.rt.forEach((v, i) => {
      const b = Math.floor((d.trial[i] - 1) / BIN);
      const c = d.cond[i] < 0 ? 'A' : 'B';
      sum[c][b] += v;
      cnt[c][b]++;
    });
    const curve = (c: 'A' | 'B') => {
      const x: number[] = [];
      const y: number[] = [];
      for (let b = 0; b < nb; b++)
        if (cnt[c][b] > 0) {
          x.push(b * BIN + (BIN + 1) / 2);
          y.push(sum[c][b] / cnt[c][b]);
        }
      return { x, y };
    };
    const fits = ANALYSES.filter((a) => !(design === 'fixed' && a.id === 'half')).map((a) => {
      const fit = lmer(a.formula, d);
      const r = coefTable(fit, 'satterthwaite', 2)[1];
      const q = qT2(0.05, r.df);
      return { ...a, est: r.estimate, se: r.se, lo: r.estimate - q * r.se, hi: r.estimate + q * r.se, p: r.p, singular: fit.singular };
    });
    return { A: curve('A'), B: curve('B'), fits };
  }, [design, shape, practice, effect, seed]);

  const tau = T / 4;
  const shapeAt = (t: number) =>
    shape === 'linear' ? 0.5 - (t - 1) / (T - 1) : (Math.exp(-(t - 1) / tau) - Math.exp(-(T - 1) / tau)) / (1 - Math.exp(-(T - 1) / tau));
  const tt = Array.from({ length: T }, (_, k) => k + 1);
  const curves: Curve[] = [
    { x: tt, y: tt.map((t) => 600 + practice * shapeAt(t)), label: 'practice alone', color: 'var(--text-muted)', dashed: true, width: 1.4 },
    { ...res.A, label: 'condition A', color: 'var(--c-decide)', width: 2.2 },
    { ...res.B, label: 'condition B', color: 'var(--accent)', width: 2.2 },
  ];
  const ally = curves.flatMap((c) => c.y);
  const lo = Math.floor((Math.min(...ally) - 10) / 20) * 20;
  const hi = Math.ceil((Math.max(...ally) + 10) / 20) * 20;

  return (
    <div>
      <Segmented
        label="Trial order"
        options={[
          { value: 'fixed', label: 'Same for everyone: A, then B' },
          { value: 'counterbalanced', label: 'Counterbalanced: AB or BA' },
          { value: 'random', label: 'Random' },
        ]}
        value={design}
        onChange={(v) => setDesign(v)}
      />
      <Segmented
        label="Practice effect"
        options={[
          { value: 'levels-off', label: 'Fast at first, then levels off' },
          { value: 'linear', label: 'Steady (linear)' },
        ]}
        value={shape}
        onChange={(v) => setShape(v)}
      />
      <CurvePlot
        ariaLabel="Mean response time per block of 8 trials for conditions A and B, over the session, with the practice curve"
        curves={curves}
        xDomain={[1, T]}
        yDomain={[lo, hi]}
        xLabel="Trial (mean of each block of 8 trials over 24 participants)"
        yLabel="Response time (ms)"
        height={260}
        labelSpace={110}
      />
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Analysis</th>
              <th>Effect of B − A (truth {effect})</th>
              <th>SE</th>
              <th>95% CI</th>
              <th>p</th>
            </tr>
          </thead>
          <tbody>
            {res.fits.map((f) => (
              <tr key={f.id}>
                <td>
                  {f.label}: <code>{f.formula}</code>
                  {f.singular && <span className="arena-se"> (singular)</span>}
                </td>
                <td>{f.est.toFixed(1)}</td>
                <td>{f.se.toFixed(1)}</td>
                <td>
                  {f.lo.toFixed(1)} to {f.hi.toFixed(1)}
                </td>
                <td>{f.p < 0.001 ? '< .001' : f.p.toFixed(3)}</td>
              </tr>
            ))}
            {design === 'fixed' && (
              <tr>
                <td>
                  + half of session: <code>rt ~ cond + half + …</code>
                </td>
                <td colSpan={4} className="arena-se">
                  Not estimable: with a fixed order, the half of the session is the condition.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <div className="demo-controls">
        <Slider label="Speed-up over the session" value={practice} min={0} max={200} step={10} unit="ms" onChange={setPractice} />
        <Slider label="True effect of B − A" value={effect} min={0} max={40} step={5} unit="ms" onChange={setEffect} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample
        </button>
      </div>
    </div>
  );
}
