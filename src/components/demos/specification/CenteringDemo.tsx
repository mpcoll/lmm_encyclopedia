import { useMemo, useState } from 'react';
import { Slider, Segmented, linearScale, niceTicks } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * Centering and scaling a continuous predictor with a random slope. Eighteen simulated participants are measured on
 * days 0-9 (as in lme4's sleepstudy). The predictor is re-expressed as (days - centre) / unit and the model
 * y ~ x + (1 + x | subj) is refitted live. The plot always shows days on the x axis: the participant lines do not move,
 * only where the "intercept" is read off them.
 */
const N_SUBJ = 18;
const DAYS = Array.from({ length: 10 }, (_, d) => d);
const B0 = 250;
const B1 = 10;
const TAU0 = 25;
const TAU1 = 6;
const SIGMA = 25;
const SD_DAYS = Math.sqrt(DAYS.reduce((s, d) => s + (d - 4.5) ** 2, 0) / (DAYS.length * N_SUBJ - 1) * N_SUBJ);

type Unit = 'days' | 'weeks' | 'sd';
const UNITS: Record<Unit, { label: string; size: number; name: string }> = {
  days: { label: 'Days', size: 1, name: 'day' },
  weeks: { label: 'Weeks', size: 7, name: 'week' },
  sd: { label: 'SD units', size: SD_DAYS, name: 'SD' },
};

function simulate(seed: number) {
  const rnd = normal(mulberry32(seed));
  const y: number[] = [];
  const days: number[] = [];
  const subj: string[] = [];
  for (let s = 0; s < N_SUBJ; s++) {
    const u0 = TAU0 * rnd();
    const u1 = TAU1 * rnd();
    for (const d of DAYS) {
      y.push(B0 + u0 + (B1 + u1) * d + SIGMA * rnd());
      days.push(d);
      subj.push(`p${s + 1}`);
    }
  }
  return { y, days, subj };
}

export default function CenteringDemo() {
  const [centre, setCentre] = useState(0);
  const [unit, setUnit] = useState<Unit>('days');
  const [seed, setSeed] = useState(2);
  const data = useMemo(() => simulate(seed), [seed]);
  const size = UNITS[unit].size;

  const res = useMemo(() => {
    const x = data.days.map((d) => (d - centre) / size);
    const fit = lmer('y ~ x + (1 + x | subj)', { y: data.y, x, subj: data.subj });
    const ct = coefTable(fit);
    const vc = fit.varcorr[0];
    const re = fit.ranef[0];
    const lines = re.values.map((v) => [fit.beta[0] + v[0], fit.beta[1] + v[1]] as [number, number]);
    return { fit, ct, sd: vc.sd, cor: vc.corr[0][1], lines };
  }, [data, centre, size]);

  // True values for this centring and unit (the true correlation at day 0 is 0).
  const trueSd0 = Math.sqrt(TAU0 ** 2 + centre ** 2 * TAU1 ** 2);
  const truth = {
    b0: B0 + B1 * centre,
    b1: B1 * size,
    sd0: trueSd0,
    sd1: TAU1 * size,
    cor: (centre * TAU1) / trueSd0,
  };

  // ---- plot, always in days ----
  const W = 640;
  const H = 300;
  const m = { top: 16, right: 20, bottom: 40, left: 60 };
  const dMin = -6;
  const dMax = 15;
  const sx = linearScale([dMin, dMax], [m.left, W - m.right]);
  const yAt = (l: [number, number], d: number) => l[0] + (l[1] * (d - centre)) / size;
  const ys = res.lines.flatMap((l) => [yAt(l, dMin), yAt(l, dMax)]);
  const lo = Math.min(...ys, 150);
  const hi = Math.max(...ys, 450);
  const sy = linearScale([lo, hi], [H - m.bottom, m.top]);
  const yt = niceTicks(lo, hi, 5);
  const xt = niceTicks(dMin, dMax, 8);
  const fixed: [number, number] = [res.fit.beta[0], res.fit.beta[1]];
  const segs = (l: [number, number]) => [
    { a: dMin, b: 0, dash: '2 3' },
    { a: 0, b: 9, dash: undefined as string | undefined },
    { a: 9, b: dMax, dash: '2 3' },
  ].map((s) => ({ ...s, ya: yAt(l, s.a), yb: yAt(l, s.b) }));
  const sd0 = res.sd[0];

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Centre days at (new zero)" value={centre} min={-5} max={14} step={0.5} unit="days" onChange={setCentre} />
        <Segmented label="Unit of the predictor" options={(Object.keys(UNITS) as Unit[]).map((u) => ({ value: u, label: UNITS[u].label }))} value={unit} onChange={setUnit} />
      </div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Fitted lines of 18 participants against days, with the point where the intercept is defined marked">
        {yt.map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {xt.map((v) => (
          <text key={v} x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">
            {v}
          </text>
        ))}
        <rect x={sx(0)} y={m.top} width={sx(9) - sx(0)} height={H - m.top - m.bottom} fill="var(--text-muted)" opacity={0.06} />
        <text x={sx(4.5)} y={m.top + 12} className="tick" textAnchor="middle">
          observed days 0–9
        </text>
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
          Days of sleep restriction (original scale)
        </text>
        <text x={14} y={(m.top + H - m.bottom) / 2} className="label" textAnchor="middle" transform={`rotate(-90 14 ${(m.top + H - m.bottom) / 2})`}>
          Reaction time (ms)
        </text>
        {res.lines.map((l, i) => (
          <g key={i}>
            {segs(l).map((s, k) => (
              <line key={k} x1={sx(s.a)} x2={sx(s.b)} y1={sy(s.ya)} y2={sy(s.yb)} stroke="var(--text-muted)" strokeWidth={1} strokeDasharray={s.dash} opacity={0.7} />
            ))}
          </g>
        ))}
        <line x1={sx(dMin)} x2={sx(dMax)} y1={sy(yAt(fixed, dMin))} y2={sy(yAt(fixed, dMax))} stroke="var(--accent)" strokeWidth={2.5} />
        {/* where the intercept is defined */}
        <line x1={sx(centre)} x2={sx(centre)} y1={m.top} y2={H - m.bottom} stroke="var(--c-decide)" strokeDasharray="5 4" />
        <line x1={sx(centre)} x2={sx(centre)} y1={sy(fixed[0] - sd0)} y2={sy(fixed[0] + sd0)} stroke="var(--c-decide)" strokeWidth={5} opacity={0.6} />
        <circle cx={sx(centre)} cy={sy(fixed[0])} r={4.5} fill="var(--c-decide)" />
        <text
          x={sx(centre) + (centre > 9 ? -8 : 8)}
          y={sy(fixed[0] + sd0) - 6}
          className="tick"
          textAnchor={centre > 9 ? 'end' : 'start'}
          style={{ fill: 'var(--text)', paintOrder: 'stroke', stroke: 'var(--bg-elev)', strokeWidth: 3 }}
        >
          intercept ± 1 SD (x = 0 here)
        </text>
      </svg>
      <p className="demo-note">Grey: each participant's fitted line (conditional modes), dotted outside the observed days. Accent: the average line.</p>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of participants
        </button>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Parameter</th>
              <th>Estimate</th>
              <th>True value</th>
              <th>Changes with</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Intercept (RT at day {centre})</td>
              <td>
                {res.ct[0].estimate.toFixed(1)} ms (SE {res.ct[0].se.toFixed(1)})
              </td>
              <td>{truth.b0.toFixed(1)}</td>
              <td>centre</td>
            </tr>
            <tr>
              <td>Slope (per {UNITS[unit].name})</td>
              <td>
                {res.ct[1].estimate.toFixed(2)} ms (SE {res.ct[1].se.toFixed(2)}, t {res.ct[1].t.toFixed(2)})
              </td>
              <td>{truth.b1.toFixed(2)}</td>
              <td>unit</td>
            </tr>
            <tr>
              <td>Intercept SD (participants)</td>
              <td>{res.sd[0].toFixed(1)} ms</td>
              <td>{truth.sd0.toFixed(1)}</td>
              <td>centre</td>
            </tr>
            <tr>
              <td>Slope SD (participants, per {UNITS[unit].name})</td>
              <td>{res.sd[1].toFixed(2)} ms</td>
              <td>{truth.sd1.toFixed(2)}</td>
              <td>unit</td>
            </tr>
            <tr>
              <td>Intercept–slope correlation</td>
              <td>{res.cor.toFixed(2)}</td>
              <td>{truth.cor.toFixed(2)}</td>
              <td>centre</td>
            </tr>
            <tr>
              <td>Residual SD</td>
              <td>{res.fit.sigma.toFixed(2)} ms</td>
              <td>{SIGMA}</td>
              <td>nothing</td>
            </tr>
          </tbody>
        </table>
      </div>
      {res.fit.singular && <p className="demo-note">This fit is singular (a variance at zero or a correlation at ±1).</p>}
    </div>
  );
}
