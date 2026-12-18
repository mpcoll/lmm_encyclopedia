import { useMemo, useState } from 'react';
import { Slider, Segmented, Checkbox, linearScale, niceTicks, fmt } from '../ui';
import { ols } from '../../../lib/lmm/ols';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * One regression, several parameterizations. Reaction time against days of sleep restriction for two groups
 * (placebo, caffeine). The reader chooses how the group is coded (0/1 or −0.5/+0.5), whether days are centred, and
 * whether the model has an interaction; the fitted lines barely change (not at all, without a change of model), but
 * what each coefficient means does.
 */
const N_PER_GROUP = 30;
const MEAN_DAYS = 4.5;

type Coding = 'treatment' | 'deviation';

export default function RegressionDemo() {
  const [coding, setCoding] = useState<Coding>('treatment');
  const [centre, setCentre] = useState(false);
  const [interaction, setInteraction] = useState(true);
  const [slopeDiff, setSlopeDiff] = useState(-6);
  const [seed, setSeed] = useState(1);

  const draws = useMemo(() => {
    const rand = mulberry32(300 + seed);
    const z = normal(rand);
    return Array.from({ length: 2 * N_PER_GROUP }, (_, i) => ({
      group: i < N_PER_GROUP ? 0 : 1,
      days: Math.floor(rand() * 10),
      e: z(),
    }));
  }, [seed]);

  const res = useMemo(() => {
    const data = draws.map((d) => ({ ...d, rt: 280 + 12 * d.days - 10 * d.group + slopeDiff * d.group * d.days + 30 * d.e }));
    const gcode = (g: number) => (coding === 'treatment' ? g : g - 0.5);
    const xc = (x: number) => (centre ? x - MEAN_DAYS : x);
    const row = (g: number, x: number) => (interaction ? [1, gcode(g), xc(x), gcode(g) * xc(x)] : [1, gcode(g), xc(x)]);
    const fit = ols(data.map((d) => row(d.group, d.days)), data.map((d) => d.rt));
    const predict = (g: number, x: number) => row(g, x).reduce((a, v, j) => a + v * fit.coef[j], 0);
    return { data, fit, predict };
  }, [draws, coding, centre, interaction, slopeDiff]);

  const at = centre ? `the mean number of days (${MEAN_DAYS})` : 'day 0';
  const meaning: string[] =
    coding === 'treatment'
      ? [
          `Predicted RT of the placebo group (coded 0) at ${at}`,
          interaction ? `Caffeine − placebo at ${at}` : 'Caffeine − placebo, the same at every day (parallel lines)',
          interaction ? 'Slope of days in the placebo group (ms per day)' : 'Slope of days, common to both groups (ms per day)',
          'Caffeine slope − placebo slope (ms per day)',
        ]
      : [
          `Average of the two groups' predicted RT at ${at}`,
          interaction ? `Caffeine − placebo at ${at}` : 'Caffeine − placebo, the same at every day (parallel lines)',
          interaction ? 'Average of the two groups\u2019 slopes (ms per day)' : 'Slope of days, common to both groups (ms per day)',
          'Caffeine slope − placebo slope (ms per day)',
        ];
  const names = ['(Intercept)', 'group', 'days', 'group:days'];

  const W = 640;
  const H = 300;
  const mg = { top: 16, right: 100, bottom: 44, left: 58 };
  const sx = linearScale([-0.5, 9.5], [mg.left, W - mg.right]);
  const ys = res.data.map((d) => d.rt);
  const lo = Math.min(...ys) - 10;
  const hi = Math.max(...ys) + 10;
  const sy = linearScale([lo, hi], [H - mg.bottom, mg.top]);
  const yt = niceTicks(lo, hi, 5);
  const ref = centre ? MEAN_DAYS : 0;

  return (
    <div>
      <div className="demo-row">
        <Segmented
          label="Group coding"
          options={[
            { value: 'treatment', label: 'Treatment: 0 / 1' },
            { value: 'deviation', label: 'Deviation: −0.5 / +0.5' },
          ]}
          value={coding}
          onChange={setCoding}
        />
        <Segmented
          label="Days"
          options={[
            { value: 'raw', label: 'As measured (0 to 9)' },
            { value: 'centred', label: 'Centred at 4.5' },
          ]}
          value={centre ? 'centred' : 'raw'}
          onChange={(v) => setCentre(v === 'centred')}
        />
      </div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Reaction time against days for two groups, with the fitted regression lines">
        {yt.map((v) => (
          <g key={v}>
            <line x1={mg.left} x2={W - mg.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={mg.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((v) => (
          <text key={v} x={sx(v)} y={H - mg.bottom + 16} className="tick" textAnchor="middle">
            {v}
          </text>
        ))}
        <line x1={sx(ref)} x2={sx(ref)} y1={mg.top} y2={H - mg.bottom} stroke="var(--c-decide)" strokeDasharray="4 3" />
        <text x={sx(ref) + 4} y={mg.top + 10} className="tick">
          {centre ? 'days = 0 after centring' : 'days = 0'}
        </text>
        {res.data.map((d, i) => {
          const x = sx(d.days) + (d.group === 0 ? -4 : 4);
          return d.group === 0 ? (
            <circle key={i} cx={x} cy={sy(d.rt)} r={3.2} fill="var(--bg-elev)" stroke="var(--accent)" strokeWidth={1.4} />
          ) : (
            <path key={i} d={`M${x} ${sy(d.rt) - 4}l3.6 6.5h-7.2z`} fill="var(--c-math)" />
          );
        })}
        {[0, 1].map((g) => (
          <g key={g}>
            <line
              x1={sx(0)}
              x2={sx(9)}
              y1={sy(res.predict(g, 0))}
              y2={sy(res.predict(g, 9))}
              stroke={g === 0 ? 'var(--accent)' : 'var(--c-math)'}
              strokeWidth={2.2}
              strokeDasharray={g === 1 ? '7 4' : undefined}
            />
            <text x={sx(9) + 8} y={sy(res.predict(g, 9)) + 4} className="tick" style={{ fill: 'var(--text)' }}>
              {g === 0 ? 'placebo' : 'caffeine'}
            </text>
          </g>
        ))}
        <text x={(mg.left + W - mg.right) / 2} y={H - 6} className="label" textAnchor="middle">
          Days of sleep restriction
        </text>
        <text transform={`translate(14 ${(mg.top + H - mg.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Reaction time (ms)
        </text>
      </svg>
      <div className="demo-readout">
        <span>○ placebo (solid line)</span>
        <span>▲ caffeine (dashed line)</span>
      </div>
      <div className="demo-controls">
        <Slider label="True difference in slopes (caffeine − placebo)" value={slopeDiff} min={-12} max={12} step={1} unit="ms/day" onChange={setSlopeDiff} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem', flexWrap: 'wrap' }}>
        <Checkbox label="Include the group × days interaction" checked={interaction} onChange={setInteraction} />
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample
        </button>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Coefficient</th>
              <th>Estimate</th>
              <th>SE</th>
              <th>p</th>
              <th>What it means here</th>
            </tr>
          </thead>
          <tbody>
            {res.fit.coef.map((b, i) => (
              <tr key={i}>
                <td>
                  <code>{names[i]}</code>
                </td>
                <td>{b.toFixed(1)}</td>
                <td>{res.fit.se[i].toFixed(1)}</td>
                <td>{res.fit.p[i] < 0.001 ? '< .001' : fmt(res.fit.p[i], 2)}</td>
                <td>{meaning[i]}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="demo-note">
        Residual SD: {res.fit.sigma.toFixed(1)} ms on {res.fit.df} df (true 30 ms).
      </p>
    </div>
  );
}
