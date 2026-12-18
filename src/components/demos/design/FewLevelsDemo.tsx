import { useMemo, useState } from 'react';
import { Slider, linearScale, niceTicks } from '../ui';
import { balancedInterceptREML } from '../../../lib/lmm/designmath';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * How well can a variance be estimated from a few groups? 1,000 simulated datasets of J groups × n observations,
 * y = group effect (SD τ) + noise (SD 1), each fitted by REML (y ~ 1 + (1 | g), closed form for balanced data,
 * identical to lme4). The histogram shows the estimated between-group SD across datasets.
 */
const NSIM = 1000;
const BINS = 30;

export default function FewLevelsDemo() {
  const [J, setJ] = useState(6);
  const [n, setN] = useState(10);
  const [tau, setTau] = useState(0.5);

  const res = useMemo(() => {
    const z = normal(mulberry32(17));
    const y = new Float64Array(J * n);
    const est: number[] = [];
    for (let r = 0; r < NSIM; r++) {
      for (let j = 0; j < J; j++) {
        const u = tau * z();
        for (let k = 0; k < n; k++) y[j * n + k] = u + z();
      }
      est.push(balancedInterceptREML(y, J, n).tau);
    }
    est.sort((a, b) => a - b);
    const q = (p: number) => est[Math.min(NSIM - 1, Math.floor(p * NSIM))];
    const xmax = Math.max(1.6, Math.ceil(q(0.99) * 5) / 5);
    const counts = new Array(BINS).fill(0);
    let zeros = 0;
    for (const v of est) {
      if (v === 0) zeros++;
      counts[Math.min(BINS - 1, Math.floor((v / xmax) * BINS))]++;
    }
    return { counts, zeros: zeros / NSIM, xmax, q10: q(0.1), q50: q(0.5), q90: q(0.9) };
  }, [J, n, tau]);

  const W = 640;
  const H = 250;
  const m = { top: 14, right: 16, bottom: 42, left: 56 };
  const sx = linearScale([0, res.xmax], [m.left, W - m.right]);
  const ymax = Math.max(...res.counts) / NSIM;
  const sy = linearScale([0, ymax * 1.08], [H - m.bottom, m.top]);
  const bw = (W - m.left - m.right) / BINS;

  return (
    <div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Histogram of the estimated between-group SD across simulated datasets, with the true value marked">
        {niceTicks(0, ymax * 1.08, 4).map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {Math.round(v * 100)}%
            </text>
          </g>
        ))}
        {res.counts.map((c, b) => (
          <rect
            key={b}
            x={m.left + b * bw + 1}
            y={sy(c / NSIM)}
            width={bw - 2}
            height={H - m.bottom - sy(c / NSIM)}
            fill={b === 0 && res.zeros > 0 ? 'var(--c-pitfall)' : 'var(--accent)'}
            opacity={0.8}
          />
        ))}
        {niceTicks(0, res.xmax, 6).map((v) => (
          <text key={v} x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">
            {v}
          </text>
        ))}
        <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} className="axis" />
        <line x1={sx(tau)} x2={sx(tau)} y1={m.top} y2={H - m.bottom} stroke="var(--c-decide)" strokeWidth={2} strokeDasharray="5 3" />
        <text x={sx(tau) + 6} y={m.top + 12} className="tick" style={{ fill: 'var(--text)' }}>
          true τ = {tau}
        </text>
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
          Estimated between-group SD (in units of the residual SD)
        </text>
        <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Share of datasets
        </text>
      </svg>
      <div className="demo-readout">
        <span>
          Estimated at exactly 0 (singular fit): <b>{(100 * res.zeros).toFixed(0)}%</b>
        </span>
        <span>
          Middle 80% of estimates: <b>{res.q10.toFixed(2)}</b> to <b>{res.q90.toFixed(2)}</b> (median {res.q50.toFixed(2)})
        </span>
      </div>
      <div className="demo-controls">
        <Slider label="Levels of the grouping factor (J)" value={J} min={2} max={50} step={1} onChange={setJ} />
        <Slider label="Observations per level (n)" value={n} min={2} max={100} step={1} onChange={setN} />
        <Slider label="True between-group SD (τ)" value={tau} min={0} max={1.5} step={0.05} format={(v) => v.toFixed(2)} onChange={setTau} />
      </div>
    </div>
  );
}
