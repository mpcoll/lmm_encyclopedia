import { useEffect, useRef, useState } from 'react';
import { Slider, linearScale } from '../ui';
import { CorrelationRunner, summarizeCorr, type CorrRep } from '../../../lib/lmm/corrsim';
import type { SimSpec } from '../../../lib/lmm/montecarlo';

/**
 * How precisely can an intercept–slope correlation be estimated? Simulate 100 experiments from the same model,
 * fit (1 + c | subj) to each, and show the histogram of the estimated correlations, with the share stuck at ±1.
 * Fits run in small batches so the page stays responsive.
 */
const NSIM = 100;
const BINS = 20; // width 0.1 from −1 to 1; estimates at exactly ±1 get their own bars

export default function CorrelationPrecisionDemo() {
  const [nSubj, setNSubj] = useState(24);
  const [rho, setRho] = useState(0.3);
  const [trials, setTrials] = useState(20);
  const [reps, setReps] = useState<CorrRep[]>([]);
  const [runKey, setRunKey] = useState('');
  const [running, setRunning] = useState(false);
  const cancel = useRef<{ stop: boolean }>({ stop: false });
  const key = `${nSubj}|${rho}|${trials}`;

  useEffect(() => () => void (cancel.current.stop = true), []);

  const run = () => {
    cancel.current.stop = true;
    const token = { stop: false };
    cancel.current = token;
    const spec: SimSpec = {
      nSubj,
      nItem: 0,
      reps: trials,
      layout: 'within',
      beta: [500, 30],
      subj: { int: 60, slope: 40, cor: rho },
      item: { int: 0, slope: 0, cor: 0 },
      sigma: 100,
    };
    const runner = new CorrelationRunner(spec);
    const out: CorrRep[] = [];
    setReps([]);
    setRunKey(key);
    setRunning(true);
    const step = () => {
      if (token.stop) return;
      const t0 = performance.now();
      while (out.length < NSIM && performance.now() - t0 < 60) out.push(runner.replicate(out.length + 1));
      setReps([...out]);
      if (out.length < NSIM) setTimeout(step, 0);
      else setRunning(false);
    };
    setTimeout(step, 0);
  };

  const finite = reps.filter((r) => Number.isFinite(r.rho));
  const atMinus = finite.filter((r) => r.rho < -0.99).length;
  const atPlus = finite.filter((r) => r.rho > 0.99).length;
  const counts = new Array(BINS).fill(0);
  for (const r of finite) if (Math.abs(r.rho) <= 0.99) counts[Math.min(BINS - 1, Math.floor((r.rho + 1) * 10))]++;
  const maxCount = Math.max(5, ...counts, atMinus, atPlus);
  const s = reps.length ? summarizeCorr(reps) : null;
  const stale = reps.length > 0 && runKey !== key;
  const truth = runKey ? Number(runKey.split('|')[1]) : rho;

  const W = 680;
  const H = 230;
  const m = { top: 14, right: 70, bottom: 42, left: 70 };
  const sx = linearScale([-1, 1], [m.left, W - m.right]);
  const sy = linearScale([0, maxCount], [H - m.bottom, m.top]);
  const bw = (sx(1) - sx(-1)) / BINS;

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Participants" value={nSubj} min={8} max={80} step={4} onChange={setNSubj} />
        <Slider label="Trials per condition" value={trials} min={5} max={40} step={5} onChange={setTrials} />
        <Slider label="True correlation" value={rho} min={-0.9} max={0.9} step={0.1} format={(v) => v.toFixed(1)} onChange={setRho} />
      </div>
      <div className="arena-run">
        <button type="button" className="demo-button arena-go" onClick={run}>
          Simulate {NSIM} experiments
        </button>
        <span className="arena-progress">
          {running ? `${reps.length} / ${NSIM} fitted` : reps.length ? `${reps.length} experiments` : 'Each experiment is simulated and fitted in your browser.'}
          {stale && <span className="arena-stale"> · settings changed: run again</span>}
        </span>
      </div>
      <div className={stale ? 'arena-results is-stale' : 'arena-results'}>
        <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Histogram of the estimated intercept–slope correlations">
          {[0, 0.5, 1].map((f) => {
            const v = Math.round(f * maxCount);
            return (
              <g key={f}>
                <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
                <text x={m.left - 30} y={sy(v) + 4} className="tick" textAnchor="end">
                  {v}
                </text>
              </g>
            );
          })}
          {counts.map((c, b) => (
            <rect key={b} x={sx(-1) + b * bw + 1} y={sy(c)} width={bw - 2} height={sy(0) - sy(c)} fill="var(--accent)" opacity={0.75} />
          ))}
          {[
            { n: atMinus, x: m.left - 22, label: '−1' },
            { n: atPlus, x: W - m.right + 8, label: '+1' },
          ].map((e) => (
            <g key={e.label}>
              <rect x={e.x} y={sy(e.n)} width={14} height={sy(0) - sy(e.n)} fill="var(--c-pitfall)" />
              <text x={e.x + 7} y={H - m.bottom + 16} className="tick" textAnchor="middle">
                {e.label}
              </text>
            </g>
          ))}
          {[-1, -0.5, 0, 0.5, 1].map((v) => (
            <text key={v} x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">
              {v === -1 || v === 1 ? '' : v}
            </text>
          ))}
          <line x1={m.left} x2={W - m.right} y1={sy(0)} y2={sy(0)} className="axis" />
          <line x1={sx(truth)} x2={sx(truth)} y1={m.top} y2={sy(0)} stroke="var(--text)" strokeDasharray="4 3" />
          <text x={sx(truth) + 4} y={m.top + 10} className="tick">
            truth
          </text>
          <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
            Estimated intercept–slope correlation (bars at the edges: estimates at exactly ±1)
          </text>
          <text x={16} y={(m.top + H - m.bottom) / 2} className="label" textAnchor="middle" transform={`rotate(-90 16 ${(m.top + H - m.bottom) / 2})`}>
            Experiments
          </text>
        </svg>
        {s && (
          <div className="demo-readout">
            <span>
              median estimate <b>{s.median.toFixed(2)}</b>
            </span>
            <span>
              90% of estimates between <b>{s.q05.toFixed(2)}</b> and <b>{s.q95.toFixed(2)}</b>
            </span>
            <span>
              at ±1: <b>{Math.round(100 * s.atBoundary)}%</b>
            </span>
            <span>
              singular fits: <b>{Math.round(100 * s.singular)}%</b>
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
