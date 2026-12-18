import { useMemo, useRef, useState } from 'react';
import { Segmented, Slider } from '../ui';
import CurvePlot, { type Curve } from './CurvePlot';
import { lmer } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { qT2 } from '../../../lib/lmm/distributions';
import { simulateDropout, type DropoutMechanism, type DropoutSpec } from '../../../lib/lmm/designsim';

/**
 * Dropout in a five-wave study. The same simulated participants under four dropout mechanisms; the average change
 * per wave is estimated three ways: a mixed model on all available observations, a mixed model on completers only
 * (as repeated-measures ANOVA does), and the slope of the observed wave means. A button repeats the experiment to
 * show the average of each estimate.
 */
const WAVES = 5;
const T = [0, 1, 2, 3, 4];
const F = 'y ~ time + (1 + time | subj)';
const TRUE_SLOPE = -2;

type Method = 'lmm' | 'completers' | 'means';
const LABELS: Record<Method, string> = {
  lmm: 'Mixed model, all available data',
  completers: 'Completers only (as rmANOVA)',
  means: 'Slope of the observed wave means',
};

function analyse(spec: DropoutSpec, seed: number) {
  const d = simulateDropout(spec, seed);
  const keep = d.completer.map((c, i) => (c ? i : -1)).filter((i) => i >= 0);
  const fitAll = lmer(F, { y: d.y, time: d.time, subj: d.subj });
  const fitComp = keep.length >= 3 * WAVES ? lmer(F, { y: keep.map((i) => d.y[i]), time: keep.map((i) => d.time[i]), subj: keep.map((i) => d.subj[i]) }) : null;
  const sum = new Array(WAVES).fill(0);
  const cnt = new Array(WAVES).fill(0);
  const csum = new Array(WAVES).fill(0);
  const ccnt = new Array(WAVES).fill(0);
  d.y.forEach((v, i) => {
    if (v === null) return;
    sum[d.time[i]] += v;
    cnt[d.time[i]]++;
    if (d.completer[i]) {
      csum[d.time[i]] += v;
      ccnt[d.time[i]]++;
    }
  });
  const means = T.map((t) => (cnt[t] ? sum[t] / cnt[t] : NaN));
  const tt = T.filter((t) => cnt[t] > 0);
  const mt = tt.reduce((a, b) => a + b, 0) / tt.length;
  const mm = tt.reduce((a, t) => a + means[t], 0) / tt.length;
  const meansSlope = tt.reduce((a, t) => a + (t - mt) * (means[t] - mm), 0) / tt.reduce((a, t) => a + (t - mt) ** 2, 0);
  const row = (fit: ReturnType<typeof lmer> | null) => {
    if (!fit) return null;
    const r = coefTable(fit, 'satterthwaite', 2)[1];
    const q = qT2(0.05, r.df);
    return { est: r.estimate, se: r.se, lo: r.estimate - q * r.se, hi: r.estimate + q * r.se, b0: fit.beta[0] };
  };
  return {
    cnt,
    means,
    compMeans: T.map((t) => (ccnt[t] ? csum[t] / ccnt[t] : NaN)),
    completers: keep.length / WAVES,
    rows: { lmm: row(fitAll), completers: row(fitComp), means: { est: meansSlope, se: NaN, lo: NaN, hi: NaN, b0: NaN } },
  };
}

export default function DropoutDemo() {
  const [mech, setMech] = useState<DropoutMechanism>('MAR');
  const [rate, setRate] = useState(0.15);
  const [strength, setStrength] = useState(1.5);
  const [seed, setSeed] = useState(2);
  const [rep, setRep] = useState<{ key: string; n: number; sums: Record<Method, number>; target: number } | null>(null);
  const runId = useRef(0);

  const spec: DropoutSpec = { nSubj: 60, waves: WAVES, beta0: 50, beta1: TRUE_SLOPE, sd0: 8, sd1: 1.5, sigma: 4, mechanism: mech, rate, strength };
  const key = JSON.stringify({ mech, rate, strength });
  const res = useMemo(() => analyse(spec, seed), [key, seed]); // eslint-disable-line react-hooks/exhaustive-deps

  const lmmRow = res.rows.lmm!;
  const curves: Curve[] = [
    { x: T, y: T.map((t) => 50 + TRUE_SLOPE * t), label: 'true population mean', color: 'var(--c-decide)', dashed: true, width: 1.6 },
    { x: T, y: res.means, label: 'observed wave means', color: 'var(--c-pitfall)', width: 2 },
    { x: T, y: res.compMeans, label: 'completers’ means', color: 'var(--text-muted)', width: 1.6 },
    { x: T, y: T.map((t) => lmmRow.b0 + lmmRow.est * t), label: 'mixed model', color: 'var(--accent)', width: 2.4 },
  ];
  const ally = curves.flatMap((c) => c.y).filter(Number.isFinite);

  const runMany = () => {
    const id = ++runId.current;
    const target = 100;
    const sums: Record<Method, number> = { lmm: 0, completers: 0, means: 0 };
    let n = 0;
    let s = 1000;
    const step = () => {
      if (id !== runId.current) return;
      const a = analyse(spec, s++);
      if (a.rows.completers) {
        sums.lmm += a.rows.lmm!.est;
        sums.completers += a.rows.completers.est;
        sums.means += a.rows.means.est;
        n++;
      }
      setRep({ key, n, sums: { ...sums }, target });
      if (n < target) setTimeout(step, 0);
    };
    setTimeout(step, 0);
  };

  return (
    <div>
      <Segmented
        label="Who drops out"
        options={[
          { value: 'none', label: 'Nobody' },
          { value: 'MCAR', label: 'At random (MCAR)' },
          { value: 'MAR', label: 'Depends on last score (MAR)' },
          { value: 'MNAR', label: 'Depends on missed score (MNAR)' },
        ]}
        value={mech}
        onChange={(v) => setMech(v)}
      />
      <CurvePlot
        ariaLabel="Mean symptom score at each wave: true population mean, observed means, completers' means and the mixed-model estimate"
        curves={curves}
        xDomain={[0, 4]}
        yDomain={[Math.floor(Math.min(...ally) - 2), Math.ceil(Math.max(...ally) + 2)]}
        xLabel={`Wave · participants observed: ${res.cnt.join(', ')}`}
        yLabel="Symptom score"
        height={270}
        labelSpace={150}
      />
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Estimate of the change per wave (truth −2)</th>
              <th>This dataset</th>
              <th>95% CI</th>
              <th>Average over repeated datasets</th>
            </tr>
          </thead>
          <tbody>
            {(Object.keys(LABELS) as Method[]).map((k) => {
              const r = res.rows[k];
              return (
                <tr key={k}>
                  <td>{LABELS[k]}</td>
                  <td>{r ? r.est.toFixed(2) : '–'}</td>
                  <td>{r && Number.isFinite(r.lo) ? `${r.lo.toFixed(2)} to ${r.hi.toFixed(2)}` : '–'}</td>
                  <td className={rep && rep.key !== key ? 'arena-se' : undefined}>{rep && rep.n ? (rep.sums[k] / rep.n).toFixed(2) : ''}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="demo-readout">
        <span>
          Completers: <b>{res.completers}</b> of 60
        </span>
        {rep && (
          <span>
            Repeated datasets: <b>{rep.n}</b> / {rep.target}
            {rep.key !== key && ' (for earlier settings)'}
          </span>
        )}
      </div>
      <div className="demo-controls">
        <Slider label="Dropout probability per wave" value={rate} min={0.02} max={0.4} step={0.01} format={(v) => v.toFixed(2)} onChange={setRate} />
        <Slider label="Selectivity (MAR, MNAR)" value={strength} min={0} max={3} step={0.25} format={(v) => v.toFixed(2)} onChange={setStrength} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.7rem', flexWrap: 'wrap' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample
        </button>
        <button
          type="button"
          className="demo-button arena-go"
          onClick={runMany}
        >
          Repeat 100 datasets
        </button>
      </div>
    </div>
  );
}
