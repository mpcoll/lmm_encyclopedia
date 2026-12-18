import { useMemo, useState } from 'react';
import { Slider, linearScale, niceTicks, fmt } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { r2Nakagawa, standardizedDifferences } from '../../../lib/lmm/effectsize';
import { layoutData, simLayout, simulateY, type SimSpec } from '../../../lib/lmm/montecarlo';

/**
 * One effect, five standardized sizes. A two-condition within-participant design (c = ±0.5) with participant
 * intercepts and slopes; the same mean difference is divided by five different SDs, computed from the true variance
 * components (bars) and from a model fitted to one simulated dataset (dots). Marginal and conditional R² are shown for
 * the fitted model.
 */
const N_SUBJ = 20;
const TAU0 = 60;
const SIGMA = 100;

export default function EffectSizesDemo() {
  const [effect, setEffect] = useState(30);
  const [slopeSD, setSlopeSD] = useState(30);
  const [trials, setTrials] = useState(10);
  const [seed, setSeed] = useState(1);

  const truth = useMemo(() => standardizedDifferences(effect, TAU0, slopeSD, SIGMA, trials), [effect, slopeSD, trials]);
  const fitted = useMemo(() => {
    const spec: SimSpec = {
      nSubj: N_SUBJ,
      nItem: 0,
      reps: trials,
      layout: 'within',
      beta: [500, effect],
      subj: { int: TAU0, slope: slopeSD, cor: 0 },
      item: { int: 0, slope: 0, cor: 0 },
      sigma: SIGMA,
    };
    const lay = simLayout(spec);
    const data = layoutData(spec, lay, simulateY(spec, lay, seed));
    const fit = lmer('y ~ c + (1 + c | subj)', data);
    const vc = fit.varcorr[0];
    return {
      fit,
      d: standardizedDifferences(fit.beta[1], vc.sd[0], vc.sd[1], fit.sigma, trials),
      r2: r2Nakagawa(fit),
    };
  }, [effect, slopeSD, trials, seed]);

  const varF = (effect * effect) / 4;
  const total = varF + TAU0 * TAU0 + (slopeSD * slopeSD) / 4 + SIGMA * SIGMA;
  const r2mTrue = varF / total;
  const r2cTrue = (varF + TAU0 * TAU0 + (slopeSD * slopeSD) / 4) / total;

  const W = 640;
  const rowH = 40;
  const m = { top: 10, right: 30, bottom: 40, left: 290 };
  const H = m.top + m.bottom + truth.length * rowH;
  const vals = [...truth.map((t) => t.d), ...fitted.d.map((t) => t.d)].filter(Number.isFinite);
  const dMax = Math.min(4, Math.max(1, ...vals) * 1.1);
  const dMin = Math.min(0, ...vals);
  const sx = linearScale([dMin, dMax], [m.left, W - m.right]);
  const clamp = (v: number) => Math.max(dMin, Math.min(dMax, v));

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Mean difference" value={effect} min={0} max={80} step={5} unit=" ms" onChange={setEffect} />
        <Slider label="SD of the effect across participants" value={slopeSD} min={0} max={80} step={5} unit=" ms" onChange={setSlopeSD} />
        <Slider label="Trials per condition" value={trials} min={2} max={40} step={1} onChange={setTrials} />
      </div>
      <div className="spin-buttons" style={{ margin: '0.4rem 0' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((v) => v + 1)}>
          New sample
        </button>
      </div>
      <p className="demo-panel-title">The same mean difference divided by five different SDs</p>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Standardized effect sizes with different denominators">
        {niceTicks(dMin, dMax, 6).map((v) => (
          <g key={v}>
            <line x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} className="grid" />
            <text x={sx(v)} y={H - m.bottom + 15} className="tick" textAnchor="middle">
              {v}
            </text>
          </g>
        ))}
        {truth.map((t, i) => {
          const y = m.top + i * rowH + rowH / 2;
          const f = fitted.d[i];
          return (
            <g key={t.id}>
              <text x={m.left - 10} y={y + 4} className="label" textAnchor="end" style={{ fill: 'var(--text)' }}>
                {t.label}
              </text>
              {Number.isFinite(t.d) ? (
                <>
                  <rect x={sx(Math.min(0, t.d))} y={y - 9} width={Math.abs(sx(clamp(t.d)) - sx(0))} height={18} fill="var(--accent)" opacity={0.5} />
                  <text x={Math.min(sx(clamp(t.d)) + 6, W - m.right - 26)} y={y - 11} className="tick" style={{ fill: 'var(--text)' }}>
                    {t.d > dMax ? `${fmt(t.d, 2)} →` : fmt(t.d, 2)}
                  </text>
                </>
              ) : (
                <text x={sx(0) + 6} y={y + 4} className="tick">
                  undefined (SD = 0)
                </text>
              )}
              {Number.isFinite(f.d) && <circle cx={sx(clamp(f.d))} cy={y} r={4} fill="var(--text)" />}
            </g>
          );
        })}
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
          Standardized difference d (mean difference / SD)
        </text>
      </svg>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>from the true variance components</span>
        <span>dot: from the model fitted to the simulated sample</span>
      </div>
      <div className="demo-readout">
        <span>
          fitted difference <b>{fmt(fitted.fit.beta[1], 3)} ms</b>
        </span>
        <span>
          marginal R² <b>{fitted.r2.marginal.toFixed(3)}</b> (true {r2mTrue.toFixed(3)})
        </span>
        <span>
          conditional R² <b>{fitted.r2.conditional.toFixed(3)}</b> (true {r2cTrue.toFixed(3)})
        </span>
      </div>
    </div>
  );
}
