import { useMemo, useState } from 'react';
import { Slider, Segmented, linearScale, niceTicks, fmt } from '../ui';
import { buildDesign } from '../../../lib/lmm/design';
import { LmerModel } from '../../../lib/lmm/fit';
import { chibarCritical, MIX_ONE_VARIANCE } from '../../../lib/lmm/boundary';
import { wilson } from '../../../lib/lmm/montecarlo';
import { groupLayout, simulateGroups, type GroupSpec } from '../estimation/simgroups';
import { useChunkedRuns } from '../estimation/useChunkedRuns';

/**
 * The likelihood-ratio statistic for a single variance, y ~ 1 + (1 | g) against y ~ 1, over many simulated datasets:
 * its histogram (with the share of statistics that are exactly 0), the χ²₁ density that the naive test assumes, and the
 * χ²₁ half of the 50:50 χ²₀:χ²₁ mixture of the boundary theory. Rejection rates at α = .05 for both references.
 */
const NSIM = 1000;
const SIGMA = 100;
const XMAX = 10;
const BW = 0.25;
const CRIT_NAIVE = 3.841458820694124;
const CRIT_MIX = chibarCritical(0.05, MIX_ONE_VARIANCE);
const dchisq1 = (x: number) => Math.exp(-x / 2) / Math.sqrt(2 * Math.PI * x);

export default function BoundaryDemo() {
  const [groups, setGroups] = useState(10);
  const [perGroup, setPerGroup] = useState(6);
  const [tau, setTau] = useState(0);
  const [crit, setCrit] = useState<'REML' | 'ML'>('REML');

  const model = useMemo(() => {
    const spec: GroupSpec = { groups, perGroup, tau, sigma: SIGMA, beta0: 500 };
    return { spec, m: LmerModel.fromDesign(buildDesign('y ~ 1 + (1 | g)', groupLayout(spec)), crit === 'REML') };
  }, [groups, perGroup, tau, crit]);

  const key = `${groups}-${perGroup}-${tau}-${crit}`;
  const { results, done } = useChunkedRuns(key, NSIM, (r) => {
    const m = model.m.withResponse(simulateGroups(model.spec, 1 + r).y);
    const fit = m.fit('y ~ 1 + (1 | g)');
    return Math.max(0, m.evaluate([0])!.objective - fit.objective);
  });

  const n = results.length;
  const zero = results.filter((s) => s < 1e-6).length;
  const naive = results.filter((s) => s > CRIT_NAIVE).length;
  const mix = results.filter((s) => s > CRIT_MIX).length;
  const nb = Math.round(XMAX / BW);
  const counts = new Array(nb).fill(0);
  let beyond = 0;
  for (const s of results) {
    if (s < 1e-6) continue;
    if (s >= XMAX) beyond++;
    else counts[Math.floor(s / BW)]++;
  }

  const W = 640;
  const H = 280;
  const m = { top: 16, right: 16, bottom: 42, left: 56 };
  const yMax = 1.2;
  const sx = linearScale([-0.6, XMAX], [m.left, W - m.right]);
  const sy = linearScale([0, yMax], [H - m.bottom, m.top]);
  const curve = (scale: number) =>
    Array.from({ length: 200 }, (_, i) => {
      const x = 0.02 + (i * (XMAX - 0.02)) / 199;
      return `${i ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(Math.min(yMax, scale * dchisq1(x))).toFixed(1)}`;
    }).join('');
  const pct = (k: number) => (n ? `${fmt((100 * k) / n, 2)}%` : '–');
  const ci = (k: number) => {
    if (!n) return '';
    const w = wilson(k / n, n);
    return ` (${fmt(100 * w[0], 2)}–${fmt(100 * w[1], 2)})`;
  };

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Number of groups" value={groups} min={4} max={40} step={1} onChange={setGroups} />
        <Slider label="Observations per group" value={perGroup} min={2} max={30} step={1} onChange={setPerGroup} />
        <Slider label="True between-group SD τ" value={tau} min={0} max={60} step={5} onChange={setTau} />
      </div>
      <Segmented
        label="Criterion"
        options={[
          { value: 'REML', label: 'REML' },
          { value: 'ML', label: 'ML' },
        ]}
        value={crit}
        onChange={setCrit}
      />
      <p className="demo-panel-title" style={{ marginTop: '0.6rem' }}>
        Likelihood-ratio statistic for τ = 0 over {n} simulated datasets{done ? '' : '…'}
      </p>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Histogram of the likelihood-ratio statistic with chi-square densities">
        {niceTicks(0, yMax, 4).map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {niceTicks(0, XMAX, 6).map((v) => (
          <text key={v} x={sx(v)} y={H - m.bottom + 15} className="tick" textAnchor="middle">
            {v}
          </text>
        ))}
        {counts.map((c, i) =>
          c > 0 ? (
            <rect key={i} x={sx(i * BW) + 0.5} y={sy(Math.min(yMax, c / (n * BW)))} width={sx(BW) - sx(0) - 1} height={sy(0) - sy(Math.min(yMax, c / (n * BW)))} fill="var(--accent)" opacity={0.45} />
          ) : null,
        )}
        {n > 0 && (
          <g>
            <rect x={sx(-0.45)} y={sy(Math.min(yMax, zero / n))} width={sx(0) - sx(-0.45) - 2} height={sy(0) - sy(Math.min(yMax, zero / n))} fill="var(--text)" opacity={0.75} />
            {/* Two short lines, so the label stays above the narrow bar instead of running over the histogram. */}
            <text x={sx(-0.22)} y={sy(Math.min(yMax, zero / n)) - 19} className="tick" textAnchor="middle" style={{ fill: 'var(--text)' }}>
              <tspan x={sx(-0.22)}>{pct(zero)}</tspan>
              <tspan x={sx(-0.22)} dy={13}>at 0</tspan>
            </text>
          </g>
        )}
        <path d={curve(1)} fill="none" stroke="var(--c-pitfall)" strokeWidth={1.6} strokeDasharray="5 4" />
        <path d={curve(0.5)} fill="none" stroke="var(--c-decide)" strokeWidth={1.8} />
        {[
          { x: CRIT_NAIVE, label: '3.84' },
          { x: CRIT_MIX, label: '2.71' },
        ].map((v) => (
          <g key={v.label}>
            <line x1={sx(v.x)} x2={sx(v.x)} y1={m.top} y2={H - m.bottom} stroke="var(--text-muted)" strokeDasharray="3 3" />
            <text x={sx(v.x) + 4} y={m.top + 10} className="tick">
              {v.label}
            </text>
          </g>
        ))}
        <line x1={m.left} x2={W - m.right} y1={sy(0)} y2={sy(0)} className="axis" />
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
          LRT statistic (−2 × difference in log-likelihood){beyond ? `; ${beyond} values above ${XMAX} not shown` : ''}
        </text>
        <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Density (bar at 0: proportion)
        </text>
      </svg>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>χ²₁ density (the naive reference)</span>
        <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>½ χ²₁ density (the continuous half of the 50:50 mixture)</span>
        <span>dashed verticals: critical values 3.84 (χ²₁) and 2.71 (mixture)</span>
      </div>
      <table className="demo-table">
        <thead>
          <tr>
            <th>Statistic exactly 0</th>
            <th>Rejected with χ²₁ (p &lt; .05)</th>
            <th>Rejected with the 50:50 mixture</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>{pct(zero)}</td>
            <td>
              {pct(naive)}
              {ci(naive)}
            </td>
            <td>
              {pct(mix)}
              {ci(mix)}
            </td>
          </tr>
        </tbody>
      </table>
      <p className="demo-note">{tau === 0 ? 'True τ = 0: rejections are false positives; a calibrated test rejects 5%.' : `True τ = ${tau}: rejections are hits (power).`} Brackets: 95% Wilson intervals for the Monte Carlo uncertainty.</p>
    </div>
  );
}
