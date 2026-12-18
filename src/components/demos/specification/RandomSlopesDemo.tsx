import { useMemo, useState } from 'react';
import { Slider, Segmented, linearScale, niceTicks, fmt } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { layoutData, simLayout, simulateY, type SimSpec } from '../../../lib/lmm/montecarlo';

/**
 * Random slopes, one dataset at a time. Sixteen simulated participants each do the same number of trials in two
 * conditions; the effect of condition differs between participants by the slope SD. Two models are fitted live:
 * random intercepts only, and random intercepts and slopes. The plot shows each participant's line as observed or as
 * fitted by either model; the table shows what each model concludes about the average effect.
 */
const N_SUBJ = 16;
type View = 'observed' | 'intercepts' | 'slopes';

export default function RandomSlopesDemo() {
  const [slopeSD, setSlopeSD] = useState(50);
  const [trials, setTrials] = useState(20);
  const [effect, setEffect] = useState(0);
  const [seed, setSeed] = useState(3);
  const [view, setView] = useState<View>('observed');

  const res = useMemo(() => {
    const spec: SimSpec = {
      nSubj: N_SUBJ,
      nItem: 0,
      reps: trials,
      layout: 'within',
      beta: [500, effect],
      subj: { int: 60, slope: slopeSD, cor: 0 },
      item: { int: 0, slope: 0, cor: 0 },
      sigma: 100,
    };
    const lay = simLayout(spec);
    const data = layoutData(spec, lay, simulateY(spec, lay, seed));
    // Observed condition means per participant.
    const sum = new Float64Array(N_SUBJ * 2);
    const cnt = new Float64Array(N_SUBJ * 2);
    for (let r = 0; r < lay.n; r++) {
      const k = lay.subj[r] * 2 + (lay.c[r] > 0 ? 1 : 0);
      sum[k] += data.y[r] as number;
      cnt[k]++;
    }
    const observed = Array.from({ length: N_SUBJ }, (_, s) => [sum[2 * s] / cnt[2 * s], sum[2 * s + 1] / cnt[2 * s + 1]] as [number, number]);

    const fitI = lmer('y ~ c + (1 | subj)', data);
    const fitS = lmer('y ~ c + (1 + c | subj)', data);
    const lines = (fit: typeof fitI, slopes: boolean) => {
      const re = fit.ranef[0];
      return re.levels.map((_, s) => {
        const u0 = re.values[s][0];
        const u1 = slopes ? re.values[s][1] : 0;
        const a = fit.beta[0] + u0 - 0.5 * (fit.beta[1] + u1);
        const b = fit.beta[0] + u0 + 0.5 * (fit.beta[1] + u1);
        return [a, b] as [number, number];
      });
    };
    return {
      observed,
      fitted: { intercepts: lines(fitI, false), slopes: lines(fitS, true) },
      rows: [
        { label: 'Random intercepts: (1 | subj)', fit: fitI, c: coefTable(fitI)[1] },
        { label: 'Random slopes: (1 + c | subj)', fit: fitS, c: coefTable(fitS)[1] },
      ],
      mean: (fitS.beta[0] as number),
      beta1: fitS.beta[1] as number,
      singular: fitS.singular,
    };
  }, [slopeSD, trials, effect, seed]);

  const shown = view === 'observed' ? res.observed : res.fitted[view];
  const W = 640;
  const H = 300;
  const m = { top: 16, right: 110, bottom: 34, left: 110 };
  const all = [...res.observed.flat(), ...res.fitted.slopes.flat(), ...res.fitted.intercepts.flat()];
  const lo = Math.min(...all) - 10;
  const hi = Math.max(...all) + 10;
  const sy = linearScale([lo, hi], [H - m.bottom, m.top]);
  const xA = m.left + 40;
  const xB = W - m.right - 40;
  const ticks = niceTicks(lo, hi, 5);
  const fixedA = res.mean - res.beta1 / 2;
  const fixedB = res.mean + res.beta1 / 2;

  return (
    <div>
      <Segmented
        label="Lines show each participant's"
        options={[
          { value: 'observed', label: 'Observed means' },
          { value: 'intercepts', label: 'Fit: random intercepts' },
          { value: 'slopes', label: 'Fit: random slopes' },
        ]}
        value={view}
        onChange={setView}
      />
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Each participant's mean response time in conditions A and B, joined by a line">
        {ticks.map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={m.left - 8} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        <text x={m.left - 50} y={(m.top + H - m.bottom) / 2} className="label" textAnchor="middle" transform={`rotate(-90 ${m.left - 50} ${(m.top + H - m.bottom) / 2})`}>
          Mean RT (ms)
        </text>
        <text x={xA} y={H - 10} className="label" textAnchor="middle">
          Condition A
        </text>
        <text x={xB} y={H - 10} className="label" textAnchor="middle">
          Condition B
        </text>
        {shown.map(([a, b], s) => (
          <g key={s}>
            <line x1={xA} x2={xB} y1={sy(a)} y2={sy(b)} stroke="var(--text-muted)" strokeWidth={1.2} opacity={0.75} />
            <circle cx={xA} cy={sy(a)} r={3} fill="var(--text-muted)" />
            <circle cx={xB} cy={sy(b)} r={3} fill="var(--text-muted)" />
          </g>
        ))}
        <line x1={xA} x2={xB} y1={sy(fixedA)} y2={sy(fixedB)} stroke="var(--accent)" strokeWidth={3} />
        <text x={xB + 10} y={sy(fixedB) + 4} className="tick" fill="var(--accent)">
          average effect
        </text>
      </svg>
      <div className="demo-controls">
        <Slider label="True slope SD (how much the effect varies)" value={slopeSD} min={0} max={100} step={5} unit="ms" onChange={setSlopeSD} />
        <Slider label="Trials per condition" value={trials} min={2} max={60} step={2} onChange={setTrials} />
        <Slider label="True average effect" value={effect} min={0} max={80} step={5} unit="ms" onChange={setEffect} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of participants
        </button>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>Effect of condition</th>
              <th>SE</th>
              <th>df</th>
              <th>p</th>
              <th>Slope SD (estimated)</th>
            </tr>
          </thead>
          <tbody>
            {res.rows.map((r, k) => (
              <tr key={k}>
                <td>{r.label}</td>
                <td>{r.c.estimate.toFixed(1)} ms</td>
                <td>{r.c.se.toFixed(1)}</td>
                <td>{r.c.df.toFixed(0)}</td>
                <td>{r.c.p < 0.001 ? '< .001' : fmt(r.c.p, 2)}</td>
                <td>{k === 0 ? 'assumed 0' : `${r.fit.varcorr[0].sd[1].toFixed(0)} ms${res.singular ? ' (singular fit)' : ''}`}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
