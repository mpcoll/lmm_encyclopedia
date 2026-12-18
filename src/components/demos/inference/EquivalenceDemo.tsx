import { useMemo, useState } from 'react';
import { Slider, linearScale, niceTicks, fmt } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { contest1D } from '../../../lib/lmm/inference';
import { qT2 } from '../../../lib/lmm/distributions';
import { tostFromEstimate } from '../../../lib/lmm/equivalence';
import { layoutData, simLayout, simulateY, type SimSpec } from '../../../lib/lmm/montecarlo';

/**
 * Two one-sided tests on the condition effect of a within-participant experiment. The model is fitted once per
 * simulated dataset; the equivalence bounds can then be moved freely. The plot shows the estimate with its 90% CI
 * (the TOST interval) and its 95% CI (the usual test), against the equivalence region.
 */
const TRIALS = 10;

export default function EquivalenceDemo() {
  const [effect, setEffect] = useState(0);
  const [nSubj, setNSubj] = useState(24);
  const [bound, setBound] = useState(20);
  const [seed, setSeed] = useState(3);

  const est = useMemo(() => {
    const spec: SimSpec = {
      nSubj,
      nItem: 0,
      reps: TRIALS,
      layout: 'within',
      beta: [500, effect],
      subj: { int: 50, slope: 25, cor: 0 },
      item: { int: 0, slope: 0, cor: 0 },
      sigma: 100,
    };
    const lay = simLayout(spec);
    const fit = lmer('y ~ c + (1 + c | subj)', layoutData(spec, lay, simulateY(spec, lay, seed)));
    return contest1D(fit, [0, 1]);
  }, [effect, nSubj, seed]);

  const r = tostFromEstimate(est.estimate, est.se, est.df, -bound, bound);
  const c95 = qT2(0.05, est.df) * est.se;
  const sig = est.p < 0.05;
  const verdict = r.equivalent
    ? sig
      ? 'Different from 0 and equivalent: a significant but negligible effect.'
      : 'Equivalent: the effect is within the bounds.'
    : sig
      ? 'Different from 0, not shown to be within the bounds.'
      : 'Inconclusive: neither different from 0 nor shown to be within the bounds.';

  const W = 640;
  const H = 170;
  const m = { top: 20, right: 20, bottom: 42, left: 20 };
  const span = Math.max(60, bound * 1.4, Math.abs(est.estimate) + c95 + 10);
  const sx = linearScale([-span, span], [m.left, W - m.right]);
  const yE = 70;
  return (
    <div>
      <div className="demo-controls">
        <Slider label="True effect" value={effect} min={-40} max={40} step={2} unit=" ms" onChange={setEffect} />
        <Slider label="Participants" value={nSubj} min={8} max={60} step={2} onChange={setNSubj} />
        <Slider label="Equivalence bound ±Δ" value={bound} min={2} max={50} step={1} unit=" ms" onChange={setBound} />
      </div>
      <div className="spin-buttons" style={{ margin: '0.4rem 0' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((v) => v + 1)}>
          New sample
        </button>
      </div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Estimate with 90 and 95 percent confidence intervals against the equivalence bounds">
        <rect x={sx(-bound)} y={m.top} width={sx(bound) - sx(-bound)} height={H - m.top - m.bottom} fill="var(--c-choose)" opacity={0.15} />
        <text x={sx(0)} y={m.top + 12} className="tick" textAnchor="middle">
          equivalence region [−{bound}, {bound}]
        </text>
        {niceTicks(-span, span, 8).map((v) => (
          <g key={v}>
            <line x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} className="grid" />
            <text x={sx(v)} y={H - m.bottom + 15} className="tick" textAnchor="middle">
              {v}
            </text>
          </g>
        ))}
        <line x1={sx(0)} x2={sx(0)} y1={m.top + 18} y2={H - m.bottom} stroke="var(--text)" strokeWidth={1} />
        <line x1={sx(est.estimate - c95)} x2={sx(est.estimate + c95)} y1={yE} y2={yE} stroke="var(--text-muted)" strokeWidth={1.5} />
        <line x1={sx(r.ciLower)} x2={sx(r.ciUpper)} y1={yE} y2={yE} stroke="var(--accent)" strokeWidth={5} />
        <circle cx={sx(est.estimate)} cy={yE} r={5} fill="var(--text)" />
        <text x={sx(est.estimate)} y={yE + 22} className="tick" textAnchor="middle" style={{ fill: 'var(--text)' }}>
          estimate {fmt(est.estimate, 3)} ms
        </text>
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
          Condition effect (ms)
        </text>
      </svg>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>90% CI (the TOST interval)</span>
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>95% CI (the usual two-sided test)</span>
      </div>
      <div className="demo-readout">
        <span>
          t test of 0: <b>p = {est.p < 0.001 ? '< .001' : est.p.toFixed(3)}</b> (df {est.df.toFixed(1)})
        </span>
        <span>
          effect &gt; −Δ: <b>p = {r.pLower < 0.001 ? '< .001' : r.pLower.toFixed(3)}</b>
        </span>
        <span>
          effect &lt; +Δ: <b>p = {r.pUpper < 0.001 ? '< .001' : r.pUpper.toFixed(3)}</b>
        </span>
        <span>
          TOST p <b>{r.p < 0.001 ? '< .001' : r.p.toFixed(3)}</b>
        </span>
      </div>
      <p className="demo-note" style={{ fontWeight: 600 }}>{verdict}</p>
    </div>
  );
}
