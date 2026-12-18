import { useMemo, useState } from 'react';
import { Slider, linearScale, niceTicks } from '../ui';
import { buildDesign } from '../../../lib/lmm/design';
import { LmerModel } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { krContrast } from '../../../lib/lmm/kenwardroger';
import { qT2 } from '../../../lib/lmm/distributions';
import { groupLayout, simulateGroups, type GroupSpec } from '../estimation/simgroups';
import { useChunkedRuns } from '../estimation/useChunkedRuns';
import { dnorm, dt, pct } from './pvalueParts';

/**
 * Why there is no single right p-value: the t statistic of a within-participant effect, simulated under H0 many
 * times, against the reference distributions one could use (normal, t with K − 1 df, t with N − 2 df), and the
 * Satterthwaite and Kenward–Roger approximations, which pick a df for each dataset.
 */
const NSIM = 500;
const SIGMA = 100;
const INT_SD = 60;

interface Rep {
  t: number;
  pSat: number;
  dfSat: number;
  pKR: number;
  dfKR: number;
  singular: boolean;
}

export default function NullTDemo() {
  const [K, setK] = useState(6);
  const [trials, setTrials] = useState(10);
  const [slopeSD, setSlopeSD] = useState(40);

  const spec: GroupSpec = { groups: K, perGroup: 2 * trials, tau: INT_SD, sigma: SIGMA, effect: 0, slopeSD };
  const key = JSON.stringify(spec);
  const model = useMemo(() => LmerModel.fromDesign(buildDesign('y ~ c + (1 + c | g)', groupLayout(spec)), true), [key]); // eslint-disable-line react-hooks/exhaustive-deps

  const { results, done } = useChunkedRuns<Rep>(key, NSIM, (r) => {
    const fit = model.withResponse(simulateGroups(spec, 1 + r).y).fit('m', undefined, { method: 'bfgs' });
    const s = coefTable(fit, 'satterthwaite', 2)[1];
    let pKR = NaN;
    let dfKR = NaN;
    try {
      const kr = krContrast(fit, [0, 1]);
      pKR = kr.p;
      dfKR = kr.df;
    } catch {
      /* left NaN */
    }
    return { t: s.t, pSat: s.p, dfSat: s.df, pKR, dfKR, singular: fit.singular };
  });

  const n = results.length;
  const N = K * 2 * trials;
  const share = (f: (r: Rep) => boolean) => (n ? results.filter(f).length / n : NaN);
  const median = (v: number[]) => {
    const s = v.filter(Number.isFinite).sort((a, b) => a - b);
    return s.length ? s[s.length >> 1] : NaN;
  };
  const critK = qT2(0.05, K - 1);
  const critN = qT2(0.05, N - 2);
  const rows = [
    { label: 'Normal (Wald z)', crit: '1.96', rate: share((r) => Math.abs(r.t) > 1.959964) },
    { label: `t with N − 2 = ${N - 2} df (every trial counts)`, crit: critN.toFixed(2), rate: share((r) => Math.abs(r.t) > critN) },
    { label: `t with K − 1 = ${K - 1} df (every participant counts once)`, crit: critK.toFixed(2), rate: share((r) => Math.abs(r.t) > critK) },
    { label: `Satterthwaite (median df ${median(results.map((r) => r.dfSat)).toFixed(1)})`, crit: 'per dataset', rate: share((r) => r.pSat < 0.05) },
    { label: `Kenward–Roger (median df ${median(results.map((r) => r.dfKR)).toFixed(1)})`, crit: 'per dataset', rate: share((r) => r.pKR < 0.05) },
  ];

  // Histogram of t with two reference densities.
  const W = 640;
  const H = 250;
  const m = { top: 14, right: 16, bottom: 42, left: 50 };
  const lim = 6;
  const bins = 48;
  const bw = (2 * lim) / bins;
  const counts = new Array(bins).fill(0);
  let outside = 0;
  for (const r of results) {
    if (!Number.isFinite(r.t)) continue;
    if (Math.abs(r.t) >= lim) {
      outside++;
      continue;
    }
    counts[Math.floor((r.t + lim) / bw)]++;
  }
  const dens = counts.map((c) => (n ? c / (n * bw) : 0));
  const ymax = Math.max(0.45, ...dens) * 1.05;
  const sx = linearScale([-lim, lim], [m.left, W - m.right]);
  const sy = linearScale([0, ymax], [H - m.bottom, m.top]);
  const xs = Array.from({ length: 241 }, (_, i) => -lim + (i * 2 * lim) / 240);
  const path = (f: (x: number) => number) => xs.map((x, i) => `${i ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(f(x)).toFixed(1)}`).join('');

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Number of participants (K)" value={K} min={3} max={30} step={1} onChange={setK} />
        <Slider label="Trials per condition" value={trials} min={4} max={40} step={2} onChange={setTrials} />
        <Slider label="Between-participant SD of the effect" value={slopeSD} min={0} max={80} step={5} unit="ms" onChange={setSlopeSD} />
      </div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Histogram of the t statistic under the null hypothesis, with normal and t densities">
        {niceTicks(-lim, lim, 7).map((v) => (
          <g key={v}>
            <line className="grid" x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} />
            <text className="tick" x={sx(v)} y={H - m.bottom + 15} textAnchor="middle">
              {v}
            </text>
          </g>
        ))}
        {dens.map((d, i) =>
          d > 0 ? <rect key={i} x={sx(-lim + i * bw) + 0.5} y={sy(d)} width={Math.max(0, sx(bw) - sx(0) - 1)} height={sy(0) - sy(d)} fill="var(--accent)" opacity={0.3} /> : null,
        )}
        <path d={path(dnorm)} fill="none" stroke="var(--c-pitfall)" strokeWidth={1.8} />
        <path d={path((x) => dt(x, K - 1))} fill="none" stroke="var(--c-decide)" strokeWidth={1.8} strokeDasharray="6 4" />
        <g transform={`translate(${W - m.right - 210}, ${m.top + 8})`}>
          <line x1={0} x2={22} y1={0} y2={0} stroke="var(--c-pitfall)" strokeWidth={1.8} />
          <text className="tick" x={28} y={4}>
            normal (what a Wald z test assumes)
          </text>
          <line x1={0} x2={22} y1={18} y2={18} stroke="var(--c-decide)" strokeWidth={1.8} strokeDasharray="6 4" />
          <text className="tick" x={28} y={22}>
            t with K − 1 = {K - 1} df
          </text>
          <rect x={4} y={30} width={14} height={10} fill="var(--accent)" opacity={0.3} />
          <text className="tick" x={28} y={40}>
            simulated t statistics
          </text>
        </g>
        <text className="label" x={(m.left + W - m.right) / 2} y={H - 6} textAnchor="middle">
          t statistic of the condition effect (true effect 0){outside ? ` · ${outside} beyond ±${lim} not shown` : ''}
        </text>
      </svg>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Reference distribution</th>
              <th>Critical |t| at .05</th>
              <th>Datasets with p &lt; .05</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.label}>
                <td>{r.label}</td>
                <td>{r.crit}</td>
                <td>{pct(r.rate)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="demo-readout">
        <span>
          Datasets: <b>{n}</b>
          {done ? '' : ` of ${NSIM}…`}
        </span>
        <span>
          Singular fits: <b>{pct(share((r) => r.singular), 0)}</b>
        </span>
        <span>
          Monte Carlo uncertainty of a 5% rate: <b>±{n ? (196 * Math.sqrt(0.0475 / n)).toFixed(1) : '–'} points</b>
        </span>
      </div>
    </div>
  );
}
