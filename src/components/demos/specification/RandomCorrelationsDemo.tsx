import { useMemo, useState } from 'react';
import { Slider, Segmented, linearScale, niceTicks } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { layoutData, simLayout, simulateY, type SimSpec } from '../../../lib/lmm/montecarlo';

/**
 * What an intercept–slope correlation means, and why it depends on the coding of the predictor. Twenty-four
 * simulated participants do 20 trials in each of two conditions; their intercepts and condition effects are drawn
 * with the chosen correlation (defined with ±0.5 coding, where the intercept is the participant's overall mean).
 * The reader switches the coding of the condition to 0/1, where the intercept becomes the participant's mean in A:
 * the same participants then have a different intercept SD and a different correlation. The full model gives the same
 * fit and the same test of the condition effect under either coding; the zero-correlation model does not.
 */
const N_SUBJ = 24;
const TAU0 = 60;
const TAU1 = 40;
type Coding = 'dev' | 'trt';

export default function RandomCorrelationsDemo() {
  const [rho, setRho] = useState(0);
  const [coding, setCoding] = useState<Coding>('dev');
  const [seed, setSeed] = useState(2);

  const res = useMemo(() => {
    const spec: SimSpec = {
      nSubj: N_SUBJ,
      nItem: 0,
      reps: 20,
      layout: 'within',
      beta: [500, 30],
      subj: { int: TAU0, slope: TAU1, cor: rho },
      item: { int: 0, slope: 0, cor: 0 },
      sigma: 100,
    };
    const lay = simLayout(spec);
    const y = simulateY(spec, lay, seed);
    const data = layoutData(spec, lay, y);
    // The same data with the condition coded 0/1 (A = 0, B = 1).
    const data01 = { ...data, c: Array.from(lay.c, (v) => v + 0.5) };
    const fits = {
      dev: { full: lmer('y ~ c + (1 + c | subj)', data), zcp: lmer('y ~ c + (1 + c || subj)', data) },
      trt: { full: lmer('y ~ c + (1 + c | subj)', data01), zcp: lmer('y ~ c + (1 + c || subj)', data01) },
    };
    // Observed condition means per participant, for the plot.
    const sum = new Float64Array(N_SUBJ * 2);
    const cnt = new Float64Array(N_SUBJ * 2);
    for (let r = 0; r < lay.n; r++) {
      const k = lay.subj[r] * 2 + (lay.c[r] > 0 ? 1 : 0);
      sum[k] += y[r];
      cnt[k]++;
    }
    const means = Array.from({ length: N_SUBJ }, (_, s) => [sum[2 * s] / cnt[2 * s], sum[2 * s + 1] / cnt[2 * s + 1]] as [number, number]);
    const row = (f: (typeof fits)['dev']['full'], label: string) => {
      const c = coefTable(f)[1];
      const vc = f.varcorr[0];
      const zc = f.varcorr.length > 1;
      return {
        label,
        sd0: vc.sd[0],
        sd1: zc ? f.varcorr[1].sd[0] : vc.sd[1],
        cor: zc ? null : vc.corr[1][0],
        se: c.se,
        p: c.p,
        logLik: f.logLik,
        singular: f.singular,
      };
    };
    return {
      means,
      rows: {
        dev: [row(fits.dev.full, '(1 + c | subj)'), row(fits.dev.zcp, '(1 + c || subj)')],
        trt: [row(fits.trt.full, '(1 + c | subj)'), row(fits.trt.zcp, '(1 + c || subj)')],
      },
    };
  }, [rho, seed]);

  // Implied true values under the chosen coding: with 0/1 coding the intercept is u0 − 0.5·u1.
  const trueSd0 = coding === 'dev' ? TAU0 : Math.sqrt(TAU0 * TAU0 - rho * TAU0 * TAU1 + 0.25 * TAU1 * TAU1);
  const trueCor = coding === 'dev' ? rho : (rho * TAU0 * TAU1 - 0.5 * TAU1 * TAU1) / (trueSd0 * TAU1);

  // Plot: participant lines from A to B (left), and intercept vs effect (right) under the chosen coding.
  const W = 680;
  const H = 280;
  const left = { x0: 60, x1: 300 };
  const right = { x0: 400, x1: 660 };
  const top = 18;
  const bottom = H - 40;
  const allY = res.means.flat();
  const lo = Math.min(...allY) - 10;
  const hi = Math.max(...allY) + 10;
  const sy = linearScale([lo, hi], [bottom, top]);
  const ticks = niceTicks(lo, hi, 5);
  const pts = res.means.map(([a, b]) => ({ x: coding === 'dev' ? (a + b) / 2 : a, y: b - a }));
  const px = pts.map((p) => p.x);
  const py = pts.map((p) => p.y);
  const sxR = linearScale([Math.min(...px) - 10, Math.max(...px) + 10], [right.x0, right.x1]);
  const syR = linearScale([Math.min(...py) - 10, Math.max(...py) + 10], [bottom, top]);
  const xtR = niceTicks(Math.min(...px) - 10, Math.max(...px) + 10, 4);
  const ytR = niceTicks(Math.min(...py) - 10, Math.max(...py) + 10, 4);
  const xA = left.x0 + 30;
  const xB = left.x1 - 30;
  const rows = res.rows[coding];
  const cor = (v: number | null) => (v === null ? 'fixed at 0' : v.toFixed(2));

  return (
    <div>
      <Segmented
        label="Code condition as"
        options={[
          { value: 'dev', label: 'A = −0.5, B = +0.5 (intercept = overall mean)' },
          { value: 'trt', label: 'A = 0, B = 1 (intercept = mean in A)' },
        ]}
        value={coding}
        onChange={setCoding}
      />
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Participant lines between conditions, and each participant's intercept against their effect">
        {ticks.map((v) => (
          <g key={v}>
            <line x1={left.x0} x2={left.x1} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={left.x0 - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {res.means.map(([a, b], s) => (
          <line key={s} x1={xA} x2={xB} y1={sy(a)} y2={sy(b)} stroke="var(--text-muted)" strokeWidth={1.1} opacity={0.7} />
        ))}
        <text x={xA} y={bottom + 18} className="label" textAnchor="middle">
          A
        </text>
        <text x={xB} y={bottom + 18} className="label" textAnchor="middle">
          B
        </text>
        <text x={(left.x0 + left.x1) / 2} y={H - 4} className="label" textAnchor="middle">
          Each participant's mean RT (ms) by condition
        </text>
        {ytR.map((v) => (
          <g key={`y${v}`}>
            <line x1={right.x0} x2={right.x1} y1={syR(v)} y2={syR(v)} className="grid" />
            <text x={right.x0 - 6} y={syR(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {xtR.map((v) => (
          <text key={`x${v}`} x={sxR(v)} y={bottom + 16} className="tick" textAnchor="middle">
            {v}
          </text>
        ))}
        <line x1={right.x0} x2={right.x1} y1={bottom} y2={bottom} className="axis" />
        {pts.map((p, s) => (
          <circle key={s} cx={sxR(p.x)} cy={syR(p.y)} r={3.5} fill="var(--accent)" opacity={0.8} />
        ))}
        <text x={(right.x0 + right.x1) / 2} y={H - 4} className="label" textAnchor="middle">
          {coding === 'dev' ? "Participant's overall mean (ms)" : "Participant's mean in A (ms)"}
        </text>
        <text x={right.x0 - 40} y={(top + bottom) / 2} className="label" textAnchor="middle" transform={`rotate(-90 ${right.x0 - 40} ${(top + bottom) / 2})`}>
          Effect B − A (ms)
        </text>
      </svg>
      <div className="demo-controls">
        <Slider label="True correlation (±0.5 coding)" value={rho} min={-0.9} max={0.9} step={0.1} format={(v) => v.toFixed(1)} onChange={setRho} />
        <div className="spin-buttons" style={{ alignItems: 'flex-end' }}>
          <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
            New sample of participants
          </button>
        </div>
      </div>
      <div className="demo-readout">
        <span>
          With this coding, the true intercept SD is <b>{trueSd0.toFixed(0)} ms</b> and the true correlation <b>{trueCor.toFixed(2)}</b>
        </span>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Random effects</th>
              <th>Intercept SD</th>
              <th>Slope SD</th>
              <th>Correlation</th>
              <th>SE of condition effect</th>
              <th>p</th>
              <th>log-likelihood (REML)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.label}>
                <td>
                  <code>{r.label}</code>
                </td>
                <td>{r.sd0.toFixed(1)} ms</td>
                <td>{r.sd1.toFixed(1)} ms</td>
                <td>
                  {cor(r.cor)}
                  {r.singular ? ' (singular)' : ''}
                </td>
                <td>{r.se.toFixed(2)} ms</td>
                <td>{r.p < 0.001 ? '< .001' : r.p.toFixed(3).replace(/^0\./, '.')}</td>
                <td>{r.logLik.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
