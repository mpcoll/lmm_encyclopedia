import { useMemo, useState } from 'react';
import { Slider, Segmented, linearScale, niceTicks } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { anovaTerms, type AnovaRow } from '../../../lib/lmm/inference';
import { type2Tests } from '../../../lib/lmm/anovaTypes';
import { emmeans } from '../../../lib/lmm/emmeans';
import { mulberry32, normal } from '../../../lib/lmm/random';
import type { Data } from '../../../lib/lmm/design';

/**
 * An unbalanced 2 × 2 between-participant design (training × age group, each participant measured on several trials),
 * analysed three ways: Type II tests, Type III tests (coding-invariant, as lmerTest or emmeans::joint_tests), and joint
 * tests of the coefficients of a treatment-coded model (what car::Anova(type = 3) reports for a model fitted with R's
 * default contrasts).
 */
const YOUNG = 24;
const TRIALS = 6;
const SUBJ_SD = 40;
const SIGMA = 80;
const OPTS_LEVELS = { training: ['control', 'trained'], age: ['young', 'old'] };

function simulate(nOld: number, effYoung: number, effOld: number, seed: number): Data {
  const z = normal(mulberry32(Math.imul(seed + 3, 0x9e3779b1) >>> 0));
  const y: number[] = [];
  const training: string[] = [];
  const age: string[] = [];
  const subj: string[] = [];
  let id = 0;
  for (const a of ['young', 'old'])
    for (const t of ['control', 'trained']) {
      const n = a === 'young' ? YOUNG : nOld;
      for (let s = 0; s < n; s++) {
        id++;
        const u = SUBJ_SD * z();
        const mu = 600 + (a === 'old' ? 60 : 0) - (t === 'trained' ? (a === 'old' ? effOld : effYoung) : 0);
        for (let k = 0; k < TRIALS; k++) {
          y.push(mu + u + SIGMA * z());
          training.push(t);
          age.push(a);
          subj.push(`p${id}`);
        }
      }
    }
  return { y, training, age, subj };
}

const FORMULA = 'y ~ training * age + (1 | subj)';
const pfmt = (p: number) => (p < 0.001 ? '< .001' : p.toFixed(3));

export default function AnovaTypesDemo() {
  const [nOld, setNOld] = useState(6);
  const [effYoung, setEffYoung] = useState(60);
  const [effOld, setEffOld] = useState(0);
  const [ref, setRef] = useState<'young' | 'old'>('young');
  const [seed, setSeed] = useState(1);

  const res = useMemo(() => {
    const data = simulate(nOld, effYoung, effOld, seed);
    const levels = { training: OPTS_LEVELS.training, age: ref === 'young' ? ['young', 'old'] : ['old', 'young'] };
    const sum = lmer(FORMULA, data, { levels, contrasts: { training: 'sum', age: 'sum' } });
    const trt = lmer(FORMULA, data, { levels });
    const cells = emmeans(sum, data, ['training', 'age'], { levels, contrasts: { training: 'sum', age: 'sum' } });
    const cell = (t: string, a: string) => cells.find((c) => c.levels.training === t && c.levels.age === a)!.estimate;
    const simple = { young: cell('control', 'young') - cell('trained', 'young'), old: cell('control', 'old') - cell('trained', 'old') };
    const w = (n: number) => (n * n) / (2 * n); // n1 n2 / (n1 + n2) with equal training groups
    const wy = w(YOUNG);
    const wo = w(nOld);
    return {
      type2: type2Tests(sum),
      type3: anovaTerms(sum),
      coef: anovaTerms(trt),
      cells: { cy: cell('control', 'young'), ty: cell('trained', 'young'), co: cell('control', 'old'), to: cell('trained', 'old') },
      simple,
      equal: (simple.young + simple.old) / 2,
      weighted: (wy * simple.young + wo * simple.old) / (wy + wo),
    };
  }, [nOld, effYoung, effOld, ref, seed]);

  const rows = ['training', 'age', 'training:age'];
  const label: Record<string, string> = { training: 'Training', age: 'Age group', 'training:age': 'Training × age' };
  const get = (tab: AnovaRow[], t: string) => tab.find((r) => r.term === t)!;

  // Interaction plot
  const W = 340;
  const H = 250;
  const m = { top: 16, right: 70, bottom: 40, left: 56 };
  const vals = Object.values(res.cells);
  const lo = Math.min(...vals) - 15;
  const hi = Math.max(...vals) + 15;
  const sy = linearScale([lo, hi], [H - m.bottom, m.top]);
  const xC = m.left + 40;
  const xT = W - m.right - 30;
  const line = (a: number, b: number, n: number, name: string, dashed: boolean) => (
    <g>
      <line x1={xC} x2={xT} y1={sy(a)} y2={sy(b)} stroke="var(--accent)" strokeWidth={2} strokeDasharray={dashed ? '6 4' : undefined} />
      <circle cx={xC} cy={sy(a)} r={4} fill="var(--accent)" />
      <circle cx={xT} cy={sy(b)} r={4} fill="var(--accent)" />
      <text x={xT + 8} y={sy(b) + 4} className="tick" style={{ fill: 'var(--text)' }}>
        {name} (n = {n})
      </text>
    </g>
  );

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Old participants per training group" value={nOld} min={4} max={24} step={1} onChange={setNOld} />
        <Slider label="Training effect in the young" value={effYoung} min={0} max={100} step={5} unit=" ms" onChange={setEffYoung} />
        <Slider label="Training effect in the old" value={effOld} min={0} max={100} step={5} unit=" ms" onChange={setEffOld} />
      </div>
      <div className="demo-row">
        <Segmented
          label="Reference age group for treatment coding"
          options={[
            { value: 'young', label: 'young' },
            { value: 'old', label: 'old' },
          ]}
          value={ref}
          onChange={setRef}
        />
        <div className="spin-buttons" style={{ alignSelf: 'flex-end' }}>
          <button type="button" className="demo-button" onClick={() => setSeed((v) => v + 1)}>
            New sample
          </button>
        </div>
      </div>
      <div style={{ display: 'grid', gap: '0.8rem' }}>
        <div>
          <p className="demo-panel-title">Estimated cell means</p>
          <svg className="demo-plot" style={{ maxWidth: 440 }} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Cell means of the 2 by 2 design">
            {niceTicks(lo, hi, 5).map((v) => (
              <g key={v}>
                <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
                <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
                  {v}
                </text>
              </g>
            ))}
            {line(res.cells.cy, res.cells.ty, YOUNG, 'young', false)}
            {line(res.cells.co, res.cells.to, nOld, 'old', true)}
            <text x={xC} y={H - m.bottom + 16} className="tick" textAnchor="middle">
              control
            </text>
            <text x={xT} y={H - m.bottom + 16} className="tick" textAnchor="middle">
              trained
            </text>
            <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
              Training
            </text>
            <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
              Mean RT (ms)
            </text>
          </svg>
          <div className="demo-readout">
            <span>
              training effect, young <b>{res.simple.young.toFixed(1)}</b>
            </span>
            <span>
              old <b>{res.simple.old.toFixed(1)}</b>
            </span>
            <span>
              equal-weight average (Type III) <b>{res.equal.toFixed(1)}</b>
            </span>
            <span>
              cell-size-weighted average (Type II) <b>{res.weighted.toFixed(1)}</b>
            </span>
          </div>
        </div>
        <div>
          <p className="demo-panel-title">F tests (Satterthwaite df)</p>
          <div className="arena-table-wrap">
            <table className="demo-table">
              <thead>
                <tr>
                  <th>Term</th>
                  <th>Type II</th>
                  <th>Type III</th>
                  <th>Coefficients, treatment coding</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((t) => (
                  <tr key={t}>
                    <td>{label[t]}</td>
                    {[res.type2, res.type3, res.coef].map((tab, i) => {
                      const r = get(tab, t);
                      return (
                        <td key={i} style={{ fontWeight: r.p < 0.05 ? 700 : 400 }}>
                          F = {r.F.toFixed(2)}, p {r.p < 0.001 ? '' : '= '}
                          {pfmt(r.p)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="demo-note">
            Bold: p &lt; .05. With treatment coding the &ldquo;training&rdquo; row tests the training effect in the reference age group ({ref}) only, and the
            &ldquo;age&rdquo; row the age difference in the control group.
          </p>
        </div>
      </div>
    </div>
  );
}
