import { useMemo, useState } from 'react';
import { Slider, LinePlot, linearScale, niceTicks, fmt } from '../ui';
import { buildDesign } from '../../../lib/lmm/design';
import { LmerModel, refit, simulate } from '../../../lib/lmm/fit';
import { percentileCI, profileCI, profileSD, qChisq1, waldCI, waldSD, type Interval } from '../../../lib/lmm/profile';
import { groupLayout, simulateGroups, type GroupSpec } from '../estimation/simgroups';
import { useChunkedRuns } from '../estimation/useChunkedRuns';

/**
 * Three 95% intervals for a between-group SD from one simulated dataset, y ~ 1 + (1 | g):
 *  - the profile likelihood: the ML deviance minimized over σ for each value of the SD, cut at χ²₁(0.95) = 3.84;
 *  - Wald: the quadratic approximation to the same curve at the estimate (estimate ± 1.96 SE);
 *  - a parametric-bootstrap percentile interval (on request: 300 simulate-and-refit runs).
 * Everything is on the ML deviance, as lme4's profile() and confint() use.
 */
const SIGMA = 100;
const NBOOT = 300;

export default function ProfileCIDemo() {
  const [groups, setGroups] = useState(8);
  const [perGroup, setPerGroup] = useState(6);
  const [tau, setTau] = useState(40);
  const [seed, setSeed] = useState(7);
  const [bootOn, setBootOn] = useState(false);

  const res = useMemo(() => {
    const spec: GroupSpec = { groups, perGroup, tau, sigma: SIGMA, beta0: 500 };
    const data = groupLayout(spec);
    data.y = Array.from(simulateGroups(spec, seed).y);
    const design = buildDesign('y ~ 1 + (1 | g)', data);
    const fit = LmerModel.fromDesign(design, false).fit('y ~ 1 + (1 | g)');
    const reml = LmerModel.fromDesign(design, true).fit('y ~ 1 + (1 | g)');
    const est = fit.varcorr[0].sd[0];
    const prof = profileCI(fit, 0);
    const w = waldSD(fit);
    const wald: Interval | null = Number.isFinite(w.se[0]) ? waldCI(est, w.se[0]) : null;
    const xmax = Math.max(prof.upper * 1.2, tau * 1.25, 20);
    const grid = Array.from({ length: 61 }, (_, i) => (xmax * i) / 60);
    const curve = profileSD(fit, 0, grid).map((p) => p.delta);
    const quad = wald ? grid.map((s) => ((s - est) / w.se[0]) ** 2) : null;
    return { fit, reml, est, prof, wald, se: w.se[0], grid, curve, quad, xmax };
  }, [groups, perGroup, tau, seed]);

  const bootKey = `${groups}-${perGroup}-${tau}-${seed}`;
  const boot = useChunkedRuns(bootKey, bootOn ? NBOOT : 0, (r) => refit(res.fit, simulate(res.fit, 7919 * seed + r)).varcorr[0].sd[0]);
  const bootCI = boot.results.length >= 20 ? percentileCI(boot.results) : null;
  const cut = qChisq1(0.95);
  const yMax = 8;

  const rows: { label: string; ci: Interval | null; note?: string }[] = [
    { label: 'Wald', ci: res.wald, note: res.wald ? undefined : 'undefined: SD estimated at 0' },
    { label: 'Profile likelihood', ci: res.prof },
    { label: 'Parametric bootstrap', ci: bootCI, note: bootOn ? `${boot.results.length} of ${NBOOT} refits…` : 'press Run bootstrap' },
  ];

  // Interval chart
  const W = 640;
  const rowH = 34;
  const m = { top: 12, right: 100, bottom: 40, left: 150 };
  const H = m.top + m.bottom + rows.length * rowH;
  const lo = Math.min(0, res.wald?.lower ?? 0) - 2;
  const sx = linearScale([lo, res.xmax], [m.left, W - m.right]);
  const ticks = niceTicks(lo, res.xmax, 6);

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Number of groups" value={groups} min={4} max={40} step={1} onChange={setGroups} />
        <Slider label="Observations per group" value={perGroup} min={2} max={30} step={1} onChange={setPerGroup} />
        <Slider label="True between-group SD τ" value={tau} min={0} max={100} step={5} onChange={setTau} />
      </div>
      <div className="spin-buttons" style={{ margin: '0.4rem 0' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((v) => v + 1)}>
          New dataset
        </button>
        <button type="button" className="demo-button" onClick={() => setBootOn(true)} disabled={bootOn && boot.results.length > 0 && !boot.done}>
          Run bootstrap ({NBOOT} refits)
        </button>
      </div>
      <p className="demo-panel-title">Profiled ML deviance of the between-group SD (change from its minimum)</p>
      <LinePlot
        x={res.grid}
        height={260}
        series={[
          { y: res.curve, label: 'profile', color: 'var(--accent)' },
          ...(res.quad ? [{ y: res.quad, label: 'Wald', color: 'var(--c-pitfall)', dashed: true }] : []),
          { y: res.grid.map(() => cut), label: 'cut-off', color: 'var(--text-muted)', dashed: true },
        ]}
        yDomain={[0, yMax]}
        xLabel="Between-group SD τ"
        yLabel="Δ deviance"
        vlines={[{ x: tau, label: `true τ = ${tau}`, color: 'var(--text)' }]}
        dots={[{ x: res.est, y: 0, color: 'var(--text)', r: 4 }]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>profiled deviance</span>
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>quadratic (Wald) approximation</span>
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>cut-off χ²₁(0.95) = 3.84: the interval is where a curve is below it</span>
        <span>dot: ML estimate</span>
      </div>
      <p className="demo-panel-title" style={{ marginTop: '0.8rem' }}>95% intervals for τ</p>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Three confidence intervals for the between-group SD">
        {ticks.map((v) => (
          <g key={v}>
            <line x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} className="grid" />
            <text x={sx(v)} y={H - m.bottom + 15} className="tick" textAnchor="middle">
              {v}
            </text>
          </g>
        ))}
        <rect x={m.left} y={m.top} width={Math.max(0, sx(0) - m.left)} height={H - m.top - m.bottom} fill="var(--c-pitfall)" opacity={0.08} />
        {sx(0) - m.left > 30 && (
          <text x={m.left + 4} y={H - m.bottom - 4} className="tick">
            SD &lt; 0
          </text>
        )}
        <line x1={sx(tau)} x2={sx(tau)} y1={m.top} y2={H - m.bottom} stroke="var(--text)" strokeDasharray="4 3" />
        {rows.map((r, i) => {
          const y = m.top + i * rowH + rowH / 2;
          return (
            <g key={r.label}>
              <text x={m.left - 10} y={y + 4} className="label" textAnchor="end" style={{ fill: 'var(--text)' }}>
                {r.label}
              </text>
              {r.ci ? (
                <g>
                  <line x1={sx(r.ci.lower)} x2={sx(r.ci.upper)} y1={y} y2={y} stroke="var(--accent)" strokeWidth={3} />
                  <line x1={sx(r.ci.lower)} x2={sx(r.ci.lower)} y1={y - 6} y2={y + 6} stroke="var(--accent)" strokeWidth={1.5} />
                  <line x1={sx(r.ci.upper)} x2={sx(r.ci.upper)} y1={y - 6} y2={y + 6} stroke="var(--accent)" strokeWidth={1.5} />
                  <circle cx={sx(res.est)} cy={y} r={3.5} fill="var(--text)" />
                  <text x={sx(r.ci.upper) + 8} y={y + 4} className="tick">
                    {fmt(r.ci.lower, 2)} to {fmt(r.ci.upper, 2)}
                  </text>
                </g>
              ) : (
                <text x={sx(0) + 6} y={y + 4} className="tick">
                  {r.note}
                </text>
              )}
            </g>
          );
        })}
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
          Between-group SD τ (dashed line: true value)
        </text>
      </svg>
      <div className="demo-readout">
        <span>
          ML estimate <b>{fmt(res.est, 2)}</b>
        </span>
        <span>
          REML estimate <b>{fmt(res.reml.varcorr[0].sd[0], 2)}</b>
        </span>
        <span>
          Wald SE <b>{Number.isFinite(res.se) ? fmt(res.se, 2) : '–'}</b>
        </span>
        <span>
          residual SD (ML) <b>{fmt(res.fit.sigma, 3)}</b>
        </span>
      </div>
    </div>
  );
}
