import { useMemo, useRef, useState } from 'react';
import { Segmented, Slider, linearScale, niceTicks } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { krContrast } from '../../../lib/lmm/kenwardroger';
import { layoutData, simLayout, simulateY, type SimSpec } from '../../../lib/lmm/montecarlo';
import { ParametricBootstrap, lrtStat } from '../../../lib/lmm/pvalues';
import { pChisqUpper } from '../../../lib/lmm/distributions';
import { useChunkedRuns } from '../estimation/useChunkedRuns';
import { dchisq } from './pvalueParts';

/**
 * A parametric bootstrap of the likelihood-ratio test in the browser: simulate from the ML fit of the model without
 * the effect, refit both models, and compare the observed statistic with the simulated ones.
 */
const FULL = 'y ~ c + (1 + c | subj)';
const REDUCED = 'y ~ 1 + (1 + c | subj)';

export default function BootstrapDemo() {
  const [K, setK] = useState(6);
  const [effect, setEffect] = useState(30);
  const [seed, setSeed] = useState(1);
  const [B, setB] = useState<'100' | '250' | '500' | '1000'>('250');
  const [run, setRun] = useState(0);

  const spec: SimSpec = {
    nSubj: K,
    nItem: 0,
    reps: 10,
    layout: 'within',
    beta: [500, effect],
    subj: { int: 60, slope: 40, cor: 0 },
    item: { int: 0, slope: 0, cor: 0 },
    sigma: 100,
  };
  const dataKey = JSON.stringify({ spec, seed });
  const fits = useMemo(() => {
    const lay = simLayout(spec);
    const data = layoutData(spec, lay, simulateY(spec, lay, seed));
    const large = lmer(FULL, data, { optimizer: { method: 'bfgs' } });
    const small = lmer(REDUCED, data, { optimizer: { method: 'bfgs' } });
    const sat = coefTable(large)[1];
    const kr = krContrast(large, [0, 1]);
    const obs = lrtStat(small, large).stat;
    return { large, small, sat, kr, obs, pChisq: pChisqUpper(obs, 1) };
  }, [dataKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const pbRef = useRef<{ key: string; pb: ParametricBootstrap } | null>(null);
  const runKey = `${dataKey}|${B}|${run}`;
  const nB = run > 0 ? Number(B) : 0;
  const getPb = () => {
    if (!pbRef.current || pbRef.current.key !== runKey) pbRef.current = { key: runKey, pb: new ParametricBootstrap(fits.small, fits.large, 1000 * seed + 1) };
    return pbRef.current.pb;
  };
  const { results, done } = useChunkedRuns<number>(runKey, nB, (r) => {
    const pb = getPb();
    while (pb.ref.length <= r) pb.step(1);
    return pb.ref[r];
  });
  const obs = fits.obs;
  const pos = results.filter((v) => v > 0);
  const pPB = results.length ? (1 + pos.filter((v) => v > obs).length) / (1 + pos.length) : NaN;

  // Histogram of the bootstrap statistics with the χ²(1) density.
  const W = 640;
  const H = 240;
  const m = { top: 14, right: 16, bottom: 42, left: 50 };
  const xmax = Math.max(8, Math.ceil(obs + 1));
  const bins = 40;
  const bw = xmax / bins;
  const counts = new Array(bins).fill(0);
  let beyond = 0;
  for (const v of results) {
    if (v >= xmax) beyond++;
    else counts[Math.floor(v / bw)]++;
  }
  const dens = counts.map((c) => (results.length ? c / (results.length * bw) : 0));
  const ymax = Math.min(1.2, Math.max(0.6, ...dens.slice(1))) * 1.05;
  const sx = linearScale([0, xmax], [m.left, W - m.right]);
  const sy = linearScale([0, ymax], [H - m.bottom, m.top]);
  const xs = Array.from({ length: 200 }, (_, i) => 0.04 + (i * (xmax - 0.04)) / 199);
  const chi = xs.map((x, i) => `${i ? 'L' : 'M'}${sx(x).toFixed(1)},${Math.max(m.top, sy(dchisq(x, 1))).toFixed(1)}`).join('');
  const fmtP = (p: number) => (!Number.isFinite(p) ? '–' : p < 0.001 ? '< .001' : p.toFixed(3));

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Number of participants" value={K} min={3} max={16} step={1} onChange={setK} />
        <Slider label="True effect" value={effect} min={0} max={80} step={10} unit="ms" onChange={setEffect} />
        <Segmented
          label="Bootstrap samples"
          options={[
            { value: '100', label: '100' },
            { value: '250', label: '250' },
            { value: '500', label: '500' },
            { value: '1000', label: '1000' },
          ]}
          value={B}
          onChange={setB}
        />
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New dataset
        </button>
        <button type="button" className="demo-button" onClick={() => setRun((r) => r + 1)}>
          Run the bootstrap
        </button>
      </div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Bootstrap distribution of the likelihood-ratio statistic with the chi-square density">
        {niceTicks(0, xmax, 8).map((v) => (
          <g key={v}>
            <line className="grid" x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} />
            <text className="tick" x={sx(v)} y={H - m.bottom + 15} textAnchor="middle">
              {v}
            </text>
          </g>
        ))}
        {dens.map((d, i) =>
          d > 0 ? <rect key={i} x={sx(i * bw) + 0.5} y={Math.max(m.top, sy(d))} width={Math.max(0, sx(bw) - sx(0) - 1)} height={sy(0) - Math.max(m.top, sy(d))} fill="var(--accent)" opacity={0.3} /> : null,
        )}
        <path d={chi} fill="none" stroke="var(--c-pitfall)" strokeWidth={1.8} />
        <line x1={sx(obs)} x2={sx(obs)} y1={m.top} y2={H - m.bottom} stroke="var(--text)" strokeWidth={1.5} strokeDasharray="5 3" />
        <text className="tick" x={sx(obs) + 5} y={m.top + 12} textAnchor="start" fill="var(--text)">
          observed {obs.toFixed(2)}
        </text>
        <g transform={`translate(${W - m.right - 230}, ${m.top + 30})`}>
          <line x1={0} x2={22} y1={0} y2={0} stroke="var(--c-pitfall)" strokeWidth={1.8} />
          <text className="tick" x={28} y={4}>
            χ² with 1 df (the asymptotic reference)
          </text>
          <rect x={4} y={12} width={14} height={10} fill="var(--accent)" opacity={0.3} />
          <text className="tick" x={28} y={22}>
            bootstrap statistics
          </text>
        </g>
        <text className="label" x={(m.left + W - m.right) / 2} y={H - 6} textAnchor="middle">
          Likelihood-ratio statistic (ML), model with vs without the effect{beyond ? ` · ${beyond} beyond ${xmax}` : ''}
        </text>
        {run === 0 && (
          <text className="label" x={(m.left + W - m.right) / 2} y={H / 2} textAnchor="middle">
            Press “Run the bootstrap” to simulate datasets from the null model.
          </text>
        )}
      </svg>
      <div className="demo-readout">
        <span>
          Bootstrap samples: <b>{results.length}</b>
          {run > 0 && !done ? ` of ${nB}…` : ''}
        </span>
        <span>
          p, bootstrap: <b>{fmtP(pPB)}</b>
        </span>
        <span>
          p, χ²: <b>{fmtP(fits.pChisq)}</b>
        </span>
        <span>
          p, Satterthwaite: <b>{fmtP(fits.sat.p)}</b>
        </span>
        <span>
          p, Kenward–Roger: <b>{fmtP(fits.kr.p)}</b> (df {fits.kr.df.toFixed(1)})
        </span>
      </div>
    </div>
  );
}
