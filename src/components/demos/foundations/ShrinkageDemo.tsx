import { useEffect, useMemo, useRef, useState } from 'react';
import { Slider, Checkbox, linearScale, niceTicks } from '../ui';
import { shrinkageErrors, shrinkageRun, type GrowthSpec, type ShrinkageBin, type ShrinkageRow } from '../../../lib/lmm/growth';

/**
 * Shrinkage of intercepts and slopes. Twenty simulated participants are observed on 3 to 10 days. For each, the plot
 * shows their own least-squares estimate (open circle) and the mixed model's estimate (filled dot: fixed effects plus
 * conditional modes from a live lmer fit), joined by a line; the second plot shows how far each is from the true
 * slope. A button repeats the whole experiment many times and summarizes the errors by number of days observed.
 */
const N_OBS = [3, 3, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 10, 10, 10, 10];
const BETA: [number, number] = [250, 10];
const TAU0 = 25;
const BINS = [
  { label: '3 days', min: 3, max: 3 },
  { label: '4–5 days', min: 4, max: 5 },
  { label: '6–8 days', min: 6, max: 8 },
  { label: '10 days', min: 10, max: 10 },
  { label: 'All participants', min: 0, max: 99 },
];
const NREP = 200;

export default function ShrinkageDemo() {
  const [tau1, setTau1] = useState(6);
  const [sigma, setSigma] = useState(30);
  const [seed, setSeed] = useState(3);
  const [truth, setTruth] = useState(true);
  const [mc, setMc] = useState<{ done: number; bins: ShrinkageBin[] | null; key: string } | null>(null);
  const runId = useRef(0);

  const spec: GrowthSpec = useMemo(() => ({ nObs: N_OBS, beta: BETA, tau: [TAU0, tau1], sigma }), [tau1, sigma]);
  const key = `${tau1}-${sigma}`;
  const res = useMemo(() => shrinkageRun(spec, 7000 + seed), [spec, seed]);

  // Stop a running Monte Carlo when the settings change.
  useEffect(() => {
    runId.current++;
  }, [key]);

  const runMc = () => {
    const id = ++runId.current;
    const runs: ShrinkageRow[][] = [];
    setMc({ done: 0, bins: null, key });
    const step = (s: number) => {
      if (runId.current !== id) return;
      const end = Math.min(NREP, s + 10);
      for (let r = s; r < end; r++) runs.push(shrinkageRun(spec, 90000 + r).rows);
      if (end < NREP) {
        setMc({ done: end, bins: null, key });
        setTimeout(() => step(end), 0);
      } else {
        setMc({ done: NREP, bins: shrinkageErrors(runs, 1, BINS), key });
      }
    };
    setTimeout(() => step(0), 0);
  };

  const rows = res.rows;
  const errOls = rows.map((r) => r.ols![1] - r.truth[1]);
  const errCm = rows.map((r) => r.cm[1] - r.truth[1]);
  const rms = (e: number[]) => Math.sqrt(e.reduce((a, b) => a + b * b, 0) / e.length);
  const closer = rows.filter((_, j) => Math.abs(errCm[j]) < Math.abs(errOls[j])).length;
  const cmSlopes = rows.map((r) => r.cm[1]);
  const mean = cmSlopes.reduce((a, b) => a + b, 0) / cmSlopes.length;
  const sdCm = Math.sqrt(cmSlopes.reduce((a, b) => a + (b - mean) ** 2, 0) / (cmSlopes.length - 1));
  const vc = res.fit.varcorr[0];

  // ---- Plot 1: intercept × slope ----
  const W = 640;
  const H1 = 340;
  const m1 = { top: 14, right: 16, bottom: 40, left: 56 };
  const xs = rows.flatMap((r) => [r.ols![0], r.cm[0], ...(truth ? [r.truth[0]] : [])]);
  const ys = rows.flatMap((r) => [r.ols![1], r.cm[1], ...(truth ? [r.truth[1]] : [])]);
  const xlo = Math.min(...xs) - 8;
  const xhi = Math.max(...xs) + 8;
  const ylo = Math.min(...ys) - 3;
  const yhi = Math.max(...ys) + 3;
  const sx = linearScale([xlo, xhi], [m1.left, W - m1.right]);
  const sy = linearScale([ylo, yhi], [H1 - m1.bottom, m1.top]);
  const rad = (n: number) => 2.2 + 0.35 * n;
  // 95% ellipse of the estimated distribution of participants' lines, N(β̂, Σ̂).
  const s0 = vc.sd[0];
  const s1 = vc.sd[1];
  const r01 = vc.corr[0][1];
  const c95 = Math.sqrt(5.991);
  const ell = Array.from({ length: 73 }, (_, i) => {
    const t = (i / 72) * 2 * Math.PI;
    // Cholesky of Σ̂ applied to the unit circle.
    const a = s0 * Math.cos(t);
    const b = s1 * (r01 * Math.cos(t) + Math.sqrt(Math.max(0, 1 - r01 * r01)) * Math.sin(t));
    return `${i ? 'L' : 'M'}${sx(res.fit.beta[0] + c95 * a).toFixed(1)},${sy(res.fit.beta[1] + c95 * b).toFixed(1)}`;
  }).join('');

  // ---- Plot 2: absolute error of the slope by days observed ----
  const H2 = 230;
  const m2 = { top: 12, right: 16, bottom: 40, left: 56 };
  const emax = Math.max(...errOls.map(Math.abs), ...errCm.map(Math.abs)) * 1.05 + 0.5;
  const ex = linearScale([2.4, 10.6], [m2.left, W - m2.right]);
  const ey = linearScale([0, emax], [H2 - m2.bottom, m2.top]);
  const seen = new Map<number, number>();
  const offsets = rows.map((r) => {
    const k = seen.get(r.n) ?? 0;
    seen.set(r.n, k + 1);
    const total = N_OBS.filter((n) => n === r.n).length;
    return (k - (total - 1) / 2) * 0.13;
  });

  return (
    <div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H1}`} role="img" aria-label="Each participant's intercept and slope: own estimate, mixed-model estimate and true value">
        {niceTicks(xlo, xhi, 6).map((v) => (
          <g key={`x${v}`}>
            <line x1={sx(v)} x2={sx(v)} y1={m1.top} y2={H1 - m1.bottom} className="grid" />
            <text x={sx(v)} y={H1 - m1.bottom + 16} className="tick" textAnchor="middle">
              {v}
            </text>
          </g>
        ))}
        {niceTicks(ylo, yhi, 5).map((v) => (
          <g key={`y${v}`}>
            <line x1={m1.left} x2={W - m1.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={m1.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {vc.sd[1] > 1e-6 && <path d={ell} fill="none" stroke="var(--text-muted)" strokeDasharray="4 3" strokeWidth={1} />}
        {rows.map((r, j) => (
          <line key={`a${j}`} x1={sx(r.ols![0])} y1={sy(r.ols![1])} x2={sx(r.cm[0])} y2={sy(r.cm[1])} stroke="var(--text-muted)" strokeWidth={1} opacity={0.8} />
        ))}
        {truth &&
          rows.map((r, j) => (
            <path key={`t${j}`} d={`M${sx(r.truth[0])} ${sy(r.truth[1]) - 4}l-3.5 6h7z`} fill="var(--c-decide)" opacity={0.9} />
          ))}
        {rows.map((r, j) => (
          <circle key={`o${j}`} cx={sx(r.ols![0])} cy={sy(r.ols![1])} r={rad(r.n)} fill="var(--bg-elev)" stroke="var(--text-muted)" strokeWidth={1.3} />
        ))}
        {rows.map((r, j) => (
          <circle key={`c${j}`} cx={sx(r.cm[0])} cy={sy(r.cm[1])} r={rad(r.n)} fill="var(--accent)" opacity={0.9} />
        ))}
        <path d={`M${sx(res.fit.beta[0]) - 7} ${sy(res.fit.beta[1])}h14M${sx(res.fit.beta[0])} ${sy(res.fit.beta[1]) - 7}v14`} stroke="var(--text)" strokeWidth={2} />
        <text x={(m1.left + W - m1.right) / 2} y={H1 - 6} className="label" textAnchor="middle">
          Intercept: RT at day 0 (ms)
        </text>
        <text transform={`translate(16 ${(m1.top + H1 - m1.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Slope (ms per day)
        </text>
      </svg>
      <div className="demo-readout">
        <span>○ own least-squares estimate</span>
        <span style={{ color: 'var(--accent)' }}>● mixed-model estimate</span>
        {truth && <span style={{ color: 'var(--c-decide)' }}>▲ true value</span>}
        <span>+ fixed effects · dashed: estimated 95% range of participants · dot size: days observed</span>
      </div>

      <svg className="demo-plot" viewBox={`0 0 ${W} ${H2}`} role="img" aria-label="Error of each participant's slope estimate by number of days observed" style={{ marginTop: '0.6rem' }}>
        {niceTicks(0, emax, 4).map((v) => (
          <g key={`e${v}`}>
            <line x1={m2.left} x2={W - m2.right} y1={ey(v)} y2={ey(v)} className="grid" />
            <text x={m2.left - 6} y={ey(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {[3, 4, 5, 6, 7, 8, 9, 10].map((d) => (
          <text key={d} x={ex(d)} y={H2 - m2.bottom + 16} className="tick" textAnchor="middle">
            {d}
          </text>
        ))}
        <line x1={m2.left} x2={W - m2.right} y1={ey(0)} y2={ey(0)} className="axis" />
        {rows.map((r, j) => {
          const x = ex(r.n + offsets[j]);
          return (
            <g key={j}>
              <line x1={x} x2={x} y1={ey(Math.abs(errOls[j]))} y2={ey(Math.abs(errCm[j]))} stroke="var(--text-muted)" strokeWidth={1} />
              <circle cx={x} cy={ey(Math.abs(errOls[j]))} r={3.5} fill="var(--bg-elev)" stroke="var(--text-muted)" strokeWidth={1.3} />
              <circle cx={x} cy={ey(Math.abs(errCm[j]))} r={3.5} fill="var(--accent)" />
            </g>
          );
        })}
        <text x={(m2.left + W - m2.right) / 2} y={H2 - 6} className="label" textAnchor="middle">
          Days observed
        </text>
        <text transform={`translate(16 ${(m2.top + H2 - m2.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          |Slope error| (ms/day)
        </text>
      </svg>
      <div className="demo-readout">
        <span>
          Slope error (root mean square): own estimates <b>{rms(errOls).toFixed(1)}</b>, mixed model <b>{rms(errCm).toFixed(1)}</b> ms/day
        </span>
        <span>
          mixed model closer to the truth for <b>{closer}</b> of {rows.length} participants
        </span>
        <span>
          SD of the mixed-model slopes <b>{sdCm.toFixed(1)}</b> · estimated slope SD <b>{vc.sd[1].toFixed(1)}</b> · true {tau1} ms/day
          {res.fit.singular ? ' · singular fit' : ''}
        </span>
      </div>

      <div className="demo-controls">
        <Slider label="Between-participant SD of slopes (τ₁)" unit="ms/day" min={0} max={20} step={1} value={tau1} onChange={setTau1} />
        <Slider label="Day-to-day noise SD (σ)" unit="ms" min={5} max={60} step={5} value={sigma} onChange={setSigma} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem', flexWrap: 'wrap' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of participants
        </button>
        <Checkbox label="Show true values" checked={truth} onChange={setTruth} />
        <button type="button" className="demo-button" onClick={runMc}>
          Repeat {NREP} times
        </button>
        {mc && !mc.bins && mc.key === key && (
          <span className="demo-note">
            {mc.done} / {NREP} samples…
          </span>
        )}
      </div>
      {mc?.bins && (
        <div className={`arena-table-wrap${mc.key !== key ? ' arena-results is-stale' : ''}`}>
          <table className="demo-table">
            <caption className="demo-note" style={{ captionSide: 'top', textAlign: 'left' }}>
              Slopes over {NREP} simulated samples{mc.key !== key ? ' (settings have changed since this run)' : ''}
            </caption>
            <thead>
              <tr>
                <th>Participants with</th>
                <th>Error of own estimate</th>
                <th>Error of mixed model</th>
                <th>Mixed model closer</th>
              </tr>
            </thead>
            <tbody>
              {mc.bins.map((b) => (
                <tr key={b.label}>
                  <td>{b.label}</td>
                  <td>{b.rmseOls.toFixed(1)} ms/day</td>
                  <td>{b.rmseCm.toFixed(1)} ms/day</td>
                  <td>{Math.round(100 * b.closer)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
