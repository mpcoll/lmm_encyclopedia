import { useMemo, useState } from 'react';
import { Slider, linearScale, niceTicks } from '../ui';
import { onewayReml } from '../../../lib/lmm/oneway';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * How well can a random effect's SD be estimated from a few levels? For a balanced one-way layout (J levels, n
 * observations each, residual SD 1), 2000 datasets are simulated and the between-level SD τ is estimated by REML each
 * time (closed form, identical to lme4 for balanced data). The histogram shows the spread of the estimates and how often
 * the estimate is exactly zero (a singular fit).
 */
const NSIM = 2000;
const BINS = 30;

function quantile(sorted: number[], q: number): number {
  const i = (sorted.length - 1) * q;
  const lo = Math.floor(i);
  return sorted[lo] + (sorted[Math.min(lo + 1, sorted.length - 1)] - sorted[lo]) * (i - lo);
}

export default function FewLevelsDemo() {
  const [J, setJ] = useState(4);
  const [n, setN] = useState(10);
  const [tau, setTau] = useState(0.5);

  const res = useMemo(() => {
    const z = normal(mulberry32(20261218 + 97 * J + n));
    const est: number[] = [];
    let singular = 0;
    for (let r = 0; r < NSIM; r++) {
      const groups = Array.from({ length: J }, () => {
        const u = tau * z();
        return Array.from({ length: n }, () => u + z());
      });
      const e = onewayReml(groups);
      est.push(e.tau);
      if (e.singular) singular++;
    }
    const sorted = [...est].sort((a, b) => a - b);
    return { est, singular: singular / NSIM, q10: quantile(sorted, 0.1), q50: quantile(sorted, 0.5), q90: quantile(sorted, 0.9) };
  }, [J, n, tau]);

  const xmax = Math.max(1.5, Math.ceil(Math.max(tau * 2.5, quantile([...res.est].sort((a, b) => a - b), 0.99)) * 2) / 2);
  const width = xmax / BINS;
  const counts = new Array(BINS).fill(0);
  let zero = 0;
  for (const v of res.est) {
    if (v === 0) zero++;
    else counts[Math.min(BINS - 1, Math.floor(v / width))]++;
  }
  const W = 640;
  const H = 260;
  const mg = { top: 22, right: 16, bottom: 44, left: 56 };
  const zeroW = 34; // a separate bar for exact zeros
  const sx = linearScale([0, xmax], [mg.left + zeroW + 10, W - mg.right]);
  const ymax = Math.max(zero, ...counts) / NSIM;
  const sy = linearScale([0, ymax * 1.1], [H - mg.bottom, mg.top]);
  const yt = niceTicks(0, ymax * 1.1, 4);
  const xt = niceTicks(0, xmax, 6);

  return (
    <div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Histogram of the estimated between-level SD across simulated datasets, with a separate bar for estimates of exactly zero">
        {yt.map((v) => (
          <g key={v}>
            <line x1={mg.left} x2={W - mg.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={mg.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {Math.round(v * 100)}%
            </text>
          </g>
        ))}
        <rect x={mg.left + 4} y={sy(zero / NSIM)} width={zeroW - 8} height={sy(0) - sy(zero / NSIM)} fill="var(--c-pitfall)" opacity={0.85} />
        <text x={mg.left + zeroW / 2} y={H - mg.bottom + 16} className="tick" textAnchor="middle">
          = 0
        </text>
        {counts.map((c, b) => (
          <rect key={b} x={sx(b * width) + 0.5} y={sy(c / NSIM)} width={Math.max(0, sx(width) - sx(0) - 1)} height={sy(0) - sy(c / NSIM)} fill="var(--accent)" opacity={0.75} />
        ))}
        {xt.map((v) => (
          <text key={v} x={sx(v)} y={H - mg.bottom + 16} className="tick" textAnchor="middle">
            {v}
          </text>
        ))}
        <line x1={sx(tau)} x2={sx(tau)} y1={mg.top - 6} y2={H - mg.bottom} stroke="var(--c-decide)" strokeWidth={2} strokeDasharray="5 3" />
        <text x={sx(tau) + 5} y={mg.top + 4} className="tick" style={{ fill: 'var(--text)' }}>
          true SD {tau.toFixed(2)}
        </text>
        <text x={(mg.left + W - mg.right) / 2} y={H - 6} className="label" textAnchor="middle">
          Estimated between-level SD (residual SD = 1)
        </text>
        <text transform={`translate(14 ${(mg.top + H - mg.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Share of datasets
        </text>
      </svg>
      <div className="demo-controls">
        <Slider label="Number of levels" value={J} min={2} max={30} step={1} onChange={setJ} />
        <Slider label="Observations per level" value={n} min={2} max={50} step={1} onChange={setN} />
        <Slider label="True between-level SD" value={tau} min={0} max={2} step={0.1} format={(v) => v.toFixed(1)} onChange={setTau} />
      </div>
      <div className="demo-readout">
        <span>
          Estimated at exactly 0 (singular fit): <b>{(100 * res.singular).toFixed(1)}%</b>
        </span>
        <span>
          Median estimate: <b>{res.q50.toFixed(2)}</b>
        </span>
        <span>
          80% of estimates between <b>{res.q10.toFixed(2)}</b> and <b>{res.q90.toFixed(2)}</b>
        </span>
      </div>
    </div>
  );
}
