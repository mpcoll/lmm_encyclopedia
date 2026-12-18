import { useMemo, useState } from 'react';
import { Slider, Checkbox, linearScale, niceTicks } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { simulateWithinBetween, withinBetween, type WithinBetweenSpec } from '../../../lib/lmm/withinBetween';

/**
 * Within- vs between-person effects: typing speed and typing errors. Within a person, typing faster than usual brings
 * more errors; between people, those who type faster on average make fewer errors. The plot shows each person's
 * observations, their own within-person line, the line through the person means, one line for all data, and the slope
 * of a random-intercept mixed model fitted live; the table lists every estimate next to the two true effects.
 */
const BASE: Omit<WithinBetweenSpec, 'betaWithin' | 'betaBetween' | 'nPerUnit'> = {
  nUnits: 8,
  muX: 60,
  sdXBetween: 12,
  sdXWithin: 6,
  b0: 5,
  tau: 0.8,
  sigma: 1,
};

export default function WithinBetweenDemo() {
  const [bw, setBw] = useState(0.2);
  const [bb, setBb] = useState(-0.1);
  const [n, setN] = useState(12);
  const [seed, setSeed] = useState(2);
  const [show, setShow] = useState({ within: true, between: true, pooled: false, ri: false });

  const res = useMemo(() => {
    const d = simulateWithinBetween({ ...BASE, nPerUnit: n, betaWithin: bw, betaBetween: bb }, 500 + seed);
    const s = withinBetween(d.x, d.y, d.unit);
    const ri = lmer('y ~ x + (1 | person)', { y: d.y, x: d.x, person: d.unit });
    const mx = new Map(s.levels.map((l, j) => [l, s.meanX[j]]));
    const xw = d.x.map((v, i) => v - mx.get(d.unit[i])!);
    const xb = d.unit.map((u) => mx.get(u)!);
    const split = lmer('y ~ x_within + x_between + (1 | person)', { y: d.y, x_within: xw, x_between: xb, person: d.unit });
    const tau2 = ri.varcorr[0].sd[0] ** 2;
    const s2 = ri.sigma ** 2;
    const lambda = s2 / (s2 + n * tau2);
    const wWithin = s.Wxx / (s.Wxx + lambda * s.Bxx);
    // Pooled OLS intercept, for drawing.
    const gx = d.x.reduce((a, b) => a + b, 0) / d.x.length;
    const gy = d.y.reduce((a, b) => a + b, 0) / d.y.length;
    const mmx = s.meanX.reduce((a, b) => a + b, 0) / s.meanX.length;
    const mmy = s.meanY.reduce((a, b) => a + b, 0) / s.meanY.length;
    return { d, s, ri, split, wWithin, gx, gy, mmx, mmy };
  }, [bw, bb, n, seed]);

  const { d, s } = res;
  const W = 640;
  const H = 340;
  const m = { top: 12, right: 16, bottom: 40, left: 56 };
  const xlo = Math.min(...d.x) - 2;
  const xhi = Math.max(...d.x) + 2;
  const ylo = Math.min(...d.y) - 0.5;
  const yhi = Math.max(...d.y) + 0.5;
  const sx = linearScale([xlo, xhi], [m.left, W - m.right]);
  const sy = linearScale([ylo, yhi], [H - m.bottom, m.top]);
  const line = (x0: number, x1: number, a: number, b: number) => ({ x1: sx(x0), x2: sx(x1), y1: sy(a + b * x0), y2: sy(a + b * x1) });
  const byUnit = s.levels.map((lv) => d.x.flatMap((v, i) => (d.unit[i] === lv ? [v] : [])));
  const toggle = (k: keyof typeof show) => (v: boolean) => setShow((o) => ({ ...o, [k]: v }));
  const f = (v: number) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2);

  return (
    <div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Typing errors against typing speed for eight people">
        <defs>
          <clipPath id="wb-clip">
            <rect x={m.left} y={m.top} width={W - m.left - m.right} height={H - m.top - m.bottom} />
          </clipPath>
        </defs>
        {niceTicks(xlo, xhi, 6).map((v) => (
          <g key={`x${v}`}>
            <line x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} className="grid" />
            <text x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">
              {v}
            </text>
          </g>
        ))}
        {niceTicks(ylo, yhi, 5).map((v) => (
          <g key={`y${v}`}>
            <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        <g clipPath="url(#wb-clip)">
          {d.x.map((v, i) => (
            <circle key={i} cx={sx(v)} cy={sy(d.y[i])} r={2.4} fill="var(--text-muted)" opacity={0.6} />
          ))}
          {show.within &&
            s.levels.map((lv, j) => {
              const xs = byUnit[j];
              const lo = Math.min(...xs);
              const hi = Math.max(...xs);
              return <line key={lv} {...line(lo, hi, s.meanY[j] - s.within * s.meanX[j], s.within)} stroke="var(--accent)" strokeWidth={1.8} />;
            })}
          {show.between && (
            <>
              <line {...line(xlo, xhi, res.mmy - s.between * res.mmx, s.between)} stroke="var(--c-choose)" strokeWidth={1.6} strokeDasharray="7 4" />
              {s.levels.map((lv, j) => (
                <path key={lv} d={`M${sx(s.meanX[j])} ${sy(s.meanY[j]) - 6}l6 6l-6 6l-6 -6z`} fill="var(--bg-elev)" stroke="var(--c-choose)" strokeWidth={1.8} />
              ))}
            </>
          )}
          {show.pooled && <line {...line(xlo, xhi, res.gy - s.pooled * res.gx, s.pooled)} stroke="var(--text-muted)" strokeWidth={1.6} strokeDasharray="2 3" />}
          {show.ri && <line {...line(xlo, xhi, res.ri.beta[0], res.ri.beta[1])} stroke="var(--c-math)" strokeWidth={2} strokeDasharray="10 3 2 3" />}
        </g>
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
          Typing speed (words per minute)
        </text>
        <text transform={`translate(16 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Errors per 100 words
        </text>
      </svg>
      <div className="demo-controls" style={{ marginTop: 0 }}>
        <Checkbox label="Within-person lines (solid)" checked={show.within} onChange={toggle('within')} />
        <Checkbox label="Between-person line and person means (dashed, ◇)" checked={show.between} onChange={toggle('between')} />
        <Checkbox label="One line for all data (dotted)" checked={show.pooled} onChange={toggle('pooled')} />
        <Checkbox label="Random-intercept model (dash-dot)" checked={show.ri} onChange={toggle('ri')} />
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Slope of errors on speed (errors per 100 words, per wpm)</th>
              <th>Estimate</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>True within-person effect</td>
              <td>{f(bw)}</td>
            </tr>
            <tr>
              <td>True between-person effect</td>
              <td>{f(bb)}</td>
            </tr>
            <tr>
              <td>Within-person estimate (each person centred on their own mean)</td>
              <td>{f(s.within)}</td>
            </tr>
            <tr>
              <td>Between-person estimate (regression of the 8 person means)</td>
              <td>{f(s.between)}</td>
            </tr>
            <tr>
              <td>One regression for all data, ignoring persons</td>
              <td>{f(s.pooled)}</td>
            </tr>
            <tr>
              <td>
                Mixed model <code>errors ~ speed + (1 | person)</code>
              </td>
              <td>{f(res.ri.beta[1])}</td>
            </tr>
            <tr>
              <td>
                Mixed model with speed split into its within and between parts (
                <a href="../../specification/within-between-decomposition/">how</a>)
              </td>
              <td>
                {f(res.split.beta[1])} within, {f(res.split.beta[2])} between
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="demo-note">
        The random-intercept slope is a weighted blend: {Math.round(100 * res.wWithin)}% within-person estimate, {Math.round(100 * (1 - res.wWithin))}%
        between-person estimate, with weights set by the number of observations per person and the estimated variances.
      </p>
      <div className="demo-controls">
        <Slider label="True within-person effect" min={-0.4} max={0.4} step={0.05} value={bw} format={(v) => v.toFixed(2)} onChange={setBw} />
        <Slider label="True between-person effect" min={-0.4} max={0.4} step={0.05} value={bb} format={(v) => v.toFixed(2)} onChange={setBb} />
        <Slider label="Observations per person" min={3} max={40} step={1} value={n} onChange={setN} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((v) => v + 1)}>
          New sample of people
        </button>
      </div>
    </div>
  );
}
