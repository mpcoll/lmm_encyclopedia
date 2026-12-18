import { useMemo, useState } from 'react';
import { Slider, Segmented, linearScale, niceTicks, fmt } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { adjustP, emmeans, pairwise, qtukey, type Adjust } from '../../../lib/lmm/emmeans';
import { qT2 } from '../../../lib/lmm/distributions';
import { mulberry32, normal } from '../../../lib/lmm/random';
import type { Data } from '../../../lib/lmm/design';
import { useChunkedRuns } from '../estimation/useChunkedRuns';

/**
 * Estimated marginal means of a four-level within-participant factor and all six pairwise comparisons, with a choice
 * of multiplicity adjustment; plus a Monte Carlo run of null experiments that counts how often at least one of the
 * six comparisons comes out significant under each adjustment (the family-wise error rate).
 */
const LEVELS = ['A', 'B', 'C', 'D'];
const TRIALS = 8;
const SUBJ_SD = 50;
const SIGMA = 80;
type Pattern = 'null' | 'one' | 'trend';
const ADJ: { value: Adjust; label: string }[] = [
  { value: 'none', label: 'None' },
  { value: 'bonferroni', label: 'Bonferroni' },
  { value: 'holm', label: 'Holm' },
  { value: 'sidak', label: 'Šidák' },
  { value: 'tukey', label: 'Tukey' },
];

function means(pattern: Pattern, effect: number): number[] {
  if (pattern === 'null') return [0, 0, 0, 0];
  if (pattern === 'one') return [0, 0, 0, effect];
  return [0, effect / 3, (2 * effect) / 3, effect];
}

function simulateData(nSubj: number, mu: number[], seed: number): Data {
  const z = normal(mulberry32(Math.imul(seed + 17, 0x9e3779b1) >>> 0));
  const y: number[] = [];
  const cond: string[] = [];
  const subj: string[] = [];
  for (let s = 0; s < nSubj; s++) {
    const u = SUBJ_SD * z();
    for (let c = 0; c < 4; c++)
      for (let t = 0; t < TRIALS; t++) {
        y.push(500 + u + mu[c] + SIGMA * z());
        cond.push(LEVELS[c]);
        subj.push(`s${String(s + 1).padStart(2, '0')}`);
      }
  }
  return { y, cond, subj };
}

const OPTS = { levels: { cond: LEVELS } };
const FORMULA = 'y ~ cond + (1 | subj)';

export default function EmmeansDemo() {
  const [nSubj, setNSubj] = useState(20);
  const [pattern, setPattern] = useState<Pattern>('one');
  const [effect, setEffect] = useState(30);
  const [adjust, setAdjust] = useState<Adjust>('tukey');
  const [seed, setSeed] = useState(2);
  const [runs, setRuns] = useState(0);

  const res = useMemo(() => {
    const data = simulateData(nSubj, means(pattern, effect), seed);
    const fit = lmer(FORMULA, data, OPTS);
    const emm = emmeans(fit, data, ['cond'], OPTS);
    return { fit, data, emm };
  }, [nSubj, pattern, effect, seed]);
  const pairs = useMemo(() => pairwise(res.fit, res.emm, ['cond'], adjust), [res, adjust]);

  // Family-wise error under the null: does any of the six comparisons reach p < .05?
  const tukeyCrit = useMemo(() => new Map<string, number>(), []);
  const fw = useChunkedRuns(`${nSubj}-${runs}`, runs > 0 ? 200 : 0, (r) => {
    const data = simulateData(nSubj, [0, 0, 0, 0], 100000 + 1000 * runs + r);
    const fit = lmer(FORMULA, data, OPTS);
    const pr = pairwise(fit, emmeans(fit, data, ['cond'], OPTS), ['cond'], 'none');
    const p = pr.map((x) => x.p);
    const out: Record<string, boolean> = {};
    for (const a of ['none', 'bonferroni', 'holm', 'sidak'] as Adjust[]) out[a] = adjustP(p, a).some((v) => v < 0.05);
    const key = pr[0].df.toFixed(1);
    if (!tukeyCrit.has(key)) tukeyCrit.set(key, qtukey(0.95, 4, pr[0].df) / Math.SQRT2);
    out.tukey = pr.some((x) => Math.abs(x.t) > tukeyCrit.get(key)!);
    return out;
  });

  // EMM plot
  const W = 360;
  const H = 260;
  const m = { top: 16, right: 16, bottom: 40, left: 56 };
  const tcrit = res.emm.map((e) => qT2(0.05, e.df));
  const lo = Math.min(...res.emm.map((e, i) => e.estimate - tcrit[i] * e.se)) - 5;
  const hi = Math.max(...res.emm.map((e, i) => e.estimate + tcrit[i] * e.se)) + 5;
  const sy = linearScale([lo, hi], [H - m.bottom, m.top]);
  const sx = (i: number) => m.left + ((i + 0.5) * (W - m.left - m.right)) / 4;

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Participants" value={nSubj} min={6} max={40} step={1} onChange={setNSubj} />
        <Slider label="True difference" value={effect} min={0} max={80} step={5} unit=" ms" onChange={setEffect} />
      </div>
      <div className="demo-row">
        <Segmented
          label="True pattern"
          options={[
            { value: 'null', label: 'All equal' },
            { value: 'one', label: 'D differs' },
            { value: 'trend', label: 'Linear trend A→D' },
          ]}
          value={pattern}
          onChange={setPattern}
        />
        <Segmented label="Multiplicity adjustment" options={ADJ} value={adjust} onChange={setAdjust} />
      </div>
      <div className="spin-buttons" style={{ margin: '0.5rem 0' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((v) => v + 1)}>
          New sample
        </button>
      </div>
      <div style={{ display: 'grid', gap: '0.8rem' }}>
        <div>
          <p className="demo-panel-title">Estimated marginal means with 95% CIs</p>
          <svg className="demo-plot" style={{ maxWidth: 440 }} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Estimated marginal means of the four conditions">
            {niceTicks(lo, hi, 5).map((v) => (
              <g key={v}>
                <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
                <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
                  {v}
                </text>
              </g>
            ))}
            {res.emm.map((e, i) => (
              <g key={i}>
                <line x1={sx(i)} x2={sx(i)} y1={sy(e.estimate - tcrit[i] * e.se)} y2={sy(e.estimate + tcrit[i] * e.se)} stroke="var(--accent)" strokeWidth={2} />
                <circle cx={sx(i)} cy={sy(e.estimate)} r={4.5} fill="var(--accent)" />
                <text x={sx(i)} y={H - m.bottom + 16} className="tick" textAnchor="middle">
                  {LEVELS[i]}
                </text>
              </g>
            ))}
            <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
              Condition
            </text>
            <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
              Mean RT (ms)
            </text>
          </svg>
        </div>
        <div>
          <p className="demo-panel-title">Pairwise comparisons ({ADJ.find((a) => a.value === adjust)!.label.toLowerCase()} adjustment)</p>
          <div className="arena-table-wrap">
            <table className="demo-table">
              <thead>
                <tr>
                  <th>Contrast</th>
                  <th>Estimate</th>
                  <th>SE</th>
                  <th>df</th>
                  <th>p</th>
                  <th>p adjusted</th>
                </tr>
              </thead>
              <tbody>
                {pairs.map((r) => (
                  <tr key={r.label}>
                    <td>{r.label}</td>
                    <td>{r.estimate.toFixed(1)}</td>
                    <td>{r.se.toFixed(1)}</td>
                    <td>{r.df.toFixed(0)}</td>
                    <td>{r.p < 0.001 ? '< .001' : r.p.toFixed(3)}</td>
                    <td style={{ fontWeight: r.pAdjusted < 0.05 ? 700 : 400 }}>{r.pAdjusted < 0.001 ? '< .001' : r.pAdjusted.toFixed(3)}{r.pAdjusted < 0.05 ? ' *' : ''}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="demo-note">* adjusted p &lt; .05. Estimates are the first condition minus the second, in ms.</p>
        </div>
      </div>
      <p className="demo-panel-title" style={{ marginTop: '0.9rem' }}>How often does at least one of the six comparisons come out significant when all four means are equal?</p>
      <div className="spin-buttons">
        <button type="button" className="demo-button" onClick={() => setRuns((v) => v + 1)}>
          Simulate 200 null experiments
        </button>
        <span className="demo-note">{runs === 0 ? `Uses the current number of participants (${nSubj}).` : `${fw.results.length} of 200 experiments with ${nSubj} participants`}</span>
      </div>
      {fw.results.length > 0 && (
        <table className="demo-table">
          <thead>
            <tr>
              {ADJ.map((a) => (
                <th key={a.value}>{a.label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr>
              {ADJ.map((a) => (
                <td key={a.value}>{fmt((100 * fw.results.filter((x) => x[a.value]).length) / fw.results.length, 2)}%</td>
              ))}
            </tr>
          </tbody>
        </table>
      )}
    </div>
  );
}
