import { useMemo, useState } from 'react';
import { Slider, Segmented, linearScale, niceTicks } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { mulberry32, normal } from '../../../lib/lmm/random';
import { pText } from './contrastText';

/**
 * What a fixed-effect coefficient means once there is an interaction. A placebo study: every participant rates heat
 * stimuli of intensities 1-9 twice with a control cream and twice with a placebo cream. The placebo effect grows with
 * intensity (the interaction). The reader chooses the model (additive or with the interaction), where intensity is
 * zero (raw or centred at 5) and how cream is coded (0/1 or ±0.5); the plot marks where "zero" is and the table says
 * what each coefficient estimates there.
 */
const N_SUBJ = 20;
const LEVELS = [1, 2, 3, 4, 5, 6, 7, 8, 9];
const REPS = 2;

type Form = 'additive' | 'interaction';
type Centre = 'raw' | 'centred';
type Coding = 'treatment' | 'deviation';

function simulate(seed: number, gamma: number) {
  const rnd = normal(mulberry32(seed));
  const rating: number[] = [];
  const intensity: number[] = [];
  const placebo: number[] = [];
  const subj: string[] = [];
  for (let s = 0; s < N_SUBJ; s++) {
    const u0 = 10 * rnd();
    const u1 = 5 * rnd();
    for (const p of [0, 1])
      for (const x of LEVELS)
        for (let r = 0; r < REPS; r++) {
          rating.push(10 + 7 * x + p * (-8 + u1 + gamma * (x - 5)) + u0 + 10 * rnd());
          intensity.push(x);
          placebo.push(p);
          subj.push(`s${s + 1}`);
        }
  }
  return { rating, intensity, placebo, subj };
}

export default function FixedEffectsDemo() {
  const [form, setForm] = useState<Form>('interaction');
  const [centre, setCentre] = useState<Centre>('raw');
  const [coding, setCoding] = useState<Coding>('treatment');
  const [gamma, setGamma] = useState(-1.5);
  const [seed, setSeed] = useState(1);

  const data = useMemo(() => simulate(seed, gamma), [seed, gamma]);
  const c0 = centre === 'raw' ? 0 : 5;
  const res = useMemo(() => {
    const x = data.intensity.map((v) => v - c0);
    const cream = data.placebo.map((p) => (coding === 'treatment' ? p : p - 0.5));
    const f = form === 'additive' ? 'rating ~ cream + x + (1 + cream | subj)' : 'rating ~ cream * x + (1 + cream | subj)';
    const fit = lmer(f, { rating: data.rating, x, cream, subj: data.subj });
    return { fit, ct: coefTable(fit) };
  }, [data, c0, coding, form]);

  const b = res.fit.beta;
  const bInt = form === 'interaction' ? b[3] : 0;
  const code = (p: number) => (coding === 'treatment' ? p : p - 0.5);
  const pred = (p: number, intensity: number) => b[0] + b[1] * code(p) + b[2] * (intensity - c0) + bInt * code(p) * (intensity - c0);

  // Observed means per cream and intensity.
  const means = [0, 1].map((p) =>
    LEVELS.map((x) => {
      let s = 0;
      let n = 0;
      data.rating.forEach((v, i) => {
        if (data.placebo[i] === p && data.intensity[i] === x) {
          s += v;
          n++;
        }
      });
      return s / n;
    }),
  );

  // ---- plot ----
  const W = 640;
  const H = 300;
  const m = { top: 16, right: 120, bottom: 40, left: 56 };
  const sx = linearScale([-0.3, 9.5], [m.left, W - m.right]);
  const ys = [...means.flat(), pred(0, 0), pred(1, 0), pred(0, 9.5), pred(1, 9.5)];
  const lo = Math.min(...ys) - 5;
  const hi = Math.max(...ys) + 5;
  const sy = linearScale([lo, hi], [H - m.bottom, m.top]);
  const creams = [
    { p: 0, name: 'control cream', dash: undefined as string | undefined },
    { p: 1, name: 'placebo cream', dash: '6 4' },
  ];
  const gap = [pred(0, c0), pred(1, c0)];

  const ref = coding === 'treatment' ? 'control cream' : 'the average of the two creams';
  const at = `intensity ${c0}${c0 === 0 ? ' (outside the data)' : ''}`;
  const meaning =
    form === 'additive'
      ? ['rating for ' + ref + ' at ' + at, 'placebo − control, assumed the same at every intensity', 'rating change per intensity step, assumed the same for both creams']
      : [
          'rating for ' + ref + ' at ' + at,
          `placebo − control at ${at}`,
          coding === 'treatment' ? 'rating change per intensity step with the control cream' : 'rating change per intensity step, averaged over creams',
          'how much the placebo effect changes per intensity step',
        ];

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Model"
          options={[
            { value: 'additive', label: 'cream + intensity' },
            { value: 'interaction', label: 'cream * intensity' },
          ]}
          value={form}
          onChange={setForm}
        />
        <Segmented
          label="Intensity"
          options={[
            { value: 'raw', label: 'raw (1 to 9)' },
            { value: 'centred', label: 'centred at 5' },
          ]}
          value={centre}
          onChange={setCentre}
        />
        <Segmented
          label="Cream coding"
          options={[
            { value: 'treatment', label: 'control 0, placebo 1' },
            { value: 'deviation', label: '−0.5 / +0.5' },
          ]}
          value={coding}
          onChange={setCoding}
        />
      </div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Pain ratings against stimulus intensity for the control and placebo creams, with fitted lines and the point where the predictors are zero">
        {niceTicks(lo, hi, 5).map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {[0, ...LEVELS].map((v) => (
          <text key={v} x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">
            {v}
          </text>
        ))}
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
          Stimulus intensity (raw scale)
        </text>
        <text x={14} y={(m.top + H - m.bottom) / 2} className="label" textAnchor="middle" transform={`rotate(-90 14 ${(m.top + H - m.bottom) / 2})`}>
          Pain rating (0–100)
        </text>
        {creams.map((c) => (
          <g key={c.p}>
            <line x1={sx(-0.3)} x2={sx(1)} y1={sy(pred(c.p, -0.3))} y2={sy(pred(c.p, 1))} stroke="var(--accent)" strokeWidth={1.5} strokeDasharray="2 3" opacity={0.7} />
            <line x1={sx(1)} x2={sx(9.5)} y1={sy(pred(c.p, 1))} y2={sy(pred(c.p, 9.5))} stroke="var(--accent)" strokeWidth={2} strokeDasharray={c.dash} />
            {means[c.p].map((v, k) => (
              <circle key={k} cx={sx(LEVELS[k])} cy={sy(v)} r={3.2} fill={c.p === 0 ? 'var(--accent)' : 'var(--bg-elev)'} stroke="var(--accent)" strokeWidth={1.2} />
            ))}
            <text x={sx(9.5) + 6} y={sy(pred(c.p, 9.5)) + (c.p === 0 ? -2 : 12)} className="label" style={{ fill: 'var(--text)' }}>
              {c.name}
            </text>
          </g>
        ))}
        {/* where the predictors are zero */}
        <line x1={sx(c0)} x2={sx(c0)} y1={m.top} y2={H - m.bottom} stroke="var(--c-decide)" strokeDasharray="5 4" />
        <line x1={sx(c0) + 5} x2={sx(c0) + 5} y1={sy(gap[0])} y2={sy(gap[1])} stroke="var(--c-decide)" strokeWidth={3} />
        <text x={sx(c0) + 10} y={(sy(gap[0]) + sy(gap[1])) / 2 + 4} className="tick" style={{ fill: 'var(--text)', paintOrder: 'stroke', stroke: 'var(--bg-elev)', strokeWidth: 3 }}>
          cream coefficient {(gap[1] - gap[0]).toFixed(1)}
        </text>
        <text x={sx(c0) + 4} y={m.top + 10} className="tick">
          intensity predictor = 0
        </text>
      </svg>
      <p className="demo-note">Dots: observed means (filled: control, open: placebo). Lines: the fitted model (solid: control, dashed: placebo; dotted below the lowest intensity, where there are no data).</p>
      <div className="demo-controls">
        <Slider label="True change in the placebo effect per intensity step" value={gamma} min={-3} max={1} step={0.25} unit="points" onChange={setGamma} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of participants
        </button>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Coefficient</th>
              <th>Estimates</th>
              <th>Estimate</th>
              <th>SE</th>
              <th>p</th>
            </tr>
          </thead>
          <tbody>
            {res.ct.map((r, j) => (
              <tr key={j}>
                <td>
                  <code>{r.name.replace(/\bx\b/g, 'intensity')}</code>
                </td>
                <td>{meaning[j]}</td>
                <td>{r.estimate.toFixed(2)}</td>
                <td>{r.se.toFixed(2)}</td>
                <td style={{ whiteSpace: 'nowrap' }}>{j === 0 ? '' : pText(r.p)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
