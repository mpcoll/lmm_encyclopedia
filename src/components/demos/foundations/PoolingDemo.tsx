import { useMemo, useState } from 'react';
import { Slider, linearScale, niceTicks, fmt } from '../ui';
import { partialPooling } from '../../../lib/lmm/pooling';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * Partial pooling in a random-intercept model: eight participants with very different numbers of trials. Each row
 * shows the participant's own mean (open circle, no pooling) and the mixed-model estimate (filled dot), pulled toward
 * the overall mean. The variances are treated as known so the arithmetic stays visible; lme4 estimates them first.
 */
const TRIALS = [2, 3, 5, 8, 12, 20, 40, 80];
const TRUE_MEAN = 500; // ms
const SIGMA = 120; // within-participant (trial-to-trial) SD, ms

export default function PoolingDemo() {
  const [tau, setTau] = useState(40);
  const [scale, setScale] = useState(1);

  const data = useMemo(() => {
    const z = normal(mulberry32(11));
    // Fixed true deviations and fixed standardized sampling noise, rescaled by the sliders, so only the model changes.
    const zTrue = TRIALS.map(() => z());
    const zNoise = TRIALS.map(() => z());
    const groups = TRIALS.map((n0, j) => {
      const n = Math.max(1, Math.round(n0 * scale));
      const truth = TRUE_MEAN + 40 * zTrue[j];
      return { n, truth, mean: truth + (SIGMA / Math.sqrt(n)) * zNoise[j] };
    });
    const { mu, estimates, weights } = partialPooling(groups, tau, SIGMA);
    return { groups, mu, estimates, weights };
  }, [tau, scale]);

  const W = 640;
  const rowH = 30;
  const m = { top: 14, right: 18, bottom: 40, left: 120 };
  const H = m.top + rowH * TRIALS.length + m.bottom;
  const all = data.groups.flatMap((g) => [g.mean, g.truth]);
  const lo = Math.min(...all, data.mu) - 20;
  const hi = Math.max(...all, data.mu) + 20;
  const sx = linearScale([lo, hi], [m.left, W - m.right]);
  const ticks = niceTicks(lo, hi, 6);
  const y = (j: number) => m.top + rowH * (j + 0.5);

  return (
    <div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Participant means without pooling and with partial pooling">
        {ticks.map((v) => (
          <g key={v}>
            <line x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} className="grid" />
            <text x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">{v}</text>
          </g>
        ))}
        <line x1={sx(data.mu)} x2={sx(data.mu)} y1={m.top - 4} y2={H - m.bottom} stroke="var(--c-choose)" strokeWidth={1.5} strokeDasharray="4 3" />
        {data.groups.map((g, j) => (
          <g key={j}>
            <text x={m.left - 10} y={y(j) + 4} className="tick" textAnchor="end">P{j + 1} · {g.n} trial{g.n > 1 ? 's' : ''}</text>
            <line x1={sx(g.mean)} x2={sx(data.estimates[j])} y1={y(j)} y2={y(j)} stroke="var(--text-muted)" strokeWidth={1.2} />
            <circle cx={sx(g.mean)} cy={y(j)} r={5} fill="var(--bg-elev)" stroke="var(--text-muted)" strokeWidth={1.5} />
            <circle cx={sx(data.estimates[j])} cy={y(j)} r={5} fill="var(--accent)" />
            <path d={`M${sx(g.truth)} ${y(j) - 7}l-4 -6h8z`} fill="var(--c-decide)" />
          </g>
        ))}
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">Mean response time (ms)</text>
      </svg>
      <div className="demo-readout">
        <span>○ own mean (no pooling)</span>
        <span style={{ color: 'var(--accent)' }}>● mixed-model estimate</span>
        <span style={{ color: 'var(--c-decide)' }}>▼ true mean</span>
        <span style={{ color: 'var(--c-choose)' }}>┆ overall mean <b>{Math.round(data.mu)} ms</b></span>
        <span>
          weight on own mean: <b>{fmt(data.weights[0], 2)}</b> (P1) to <b>{fmt(data.weights[TRIALS.length - 1], 2)}</b> (P8)
        </span>
      </div>
      <div className="demo-controls">
        <Slider label="Between-participant SD (τ)" unit="ms" min={0} max={150} step={5} value={tau} onChange={setTau} />
        <Slider label="Trials per participant" min={0.5} max={4} step={0.5} value={scale} format={(v) => `× ${v}`} onChange={setScale} />
      </div>
    </div>
  );
}
