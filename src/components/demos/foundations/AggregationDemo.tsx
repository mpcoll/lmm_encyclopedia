import { useEffect, useMemo, useRef, useState } from 'react';
import { Slider, Segmented, linearScale, niceTicks, fmt } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { pT2 } from '../../../lib/lmm/distributions';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * Aggregate first, or model the trials? Two groups of 12 participants (a between-participant comparison). Each
 * participant contributes a number of trials: either the same for everyone, or very different numbers (as after trial
 * exclusions). Two analyses: a t test on the participant means, which weights every participant equally, and a mixed
 * model with a random intercept per participant, which weights each participant by the precision of their mean.
 * The plot shows one dataset; the button runs many experiments to compare the two analyses' precision and error rates.
 */
export const UNEQUAL = [2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 50, 60];
export const EQUAL = UNEQUAL.map(() => 21);
const SIGMA = 100;
const NSIM = 400;

type Counts = 'equal' | 'unequal';

interface Sim {
  y: number[];
  c: number[];
  subj: string[];
  means: { n: number; mean: number; group: 0 | 1 }[];
}

export function simulate(counts: number[], tau: number, effect: number, seed: number): Sim {
  const z = normal(mulberry32(seed));
  const y: number[] = [];
  const c: number[] = [];
  const subj: string[] = [];
  const means: Sim['means'] = [];
  for (const g of [0, 1] as const) {
    counts.forEach((n, j) => {
      const u = tau * z();
      const cc = g === 0 ? -0.5 : 0.5;
      let s = 0;
      for (let k = 0; k < n; k++) {
        const v = 500 + effect * cc + u + SIGMA * z();
        y.push(v);
        c.push(cc);
        subj.push(`g${g}s${String(j).padStart(2, '0')}`);
        s += v;
      }
      means.push({ n, mean: s / n, group: g });
    });
  }
  return { y, c, subj, means };
}

interface Result {
  est: number;
  se: number;
  p: number;
  df: number;
}

export function analyse(sim: Sim): { agg: Result; lmm: Result; tau: number; singular: boolean } {
  const a = sim.means.filter((m) => m.group === 0).map((m) => m.mean);
  const b = sim.means.filter((m) => m.group === 1).map((m) => m.mean);
  const mean = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length;
  const ma = mean(a);
  const mb = mean(b);
  const df = a.length + b.length - 2;
  const sp2 = (a.reduce((s, x) => s + (x - ma) ** 2, 0) + b.reduce((s, x) => s + (x - mb) ** 2, 0)) / df;
  const se = Math.sqrt(sp2 * (1 / a.length + 1 / b.length));
  const agg = { est: mb - ma, se, df, p: pT2((mb - ma) / se, df) };
  const fit = lmer('y ~ c + (1 | subj)', { y: sim.y, c: sim.c, subj: sim.subj });
  const row = coefTable(fit)[1];
  return { agg, lmm: { est: row.estimate, se: row.se, p: row.p, df: row.df }, tau: fit.varcorr[0].sd[0], singular: fit.singular };
}

interface McState {
  key: string;
  done: number;
  agg: Result[];
  lmm: Result[];
  running: boolean;
}

export default function AggregationDemo() {
  const [counts, setCounts] = useState<Counts>('unequal');
  const [tau, setTau] = useState(20);
  const [effect, setEffect] = useState(0);
  const [seed, setSeed] = useState(1);
  const [mc, setMc] = useState<McState | null>(null);
  const runId = useRef(0);

  const nList = counts === 'equal' ? EQUAL : UNEQUAL;
  const key = `${counts}|${tau}|${effect}`;

  const one = useMemo(() => {
    const sim = simulate(nList, tau, effect, 500 + seed);
    return { sim, ...analyse(sim) };
  }, [nList, tau, effect, seed]);

  useEffect(() => () => void (runId.current += 1), []);

  const run = () => {
    const id = ++runId.current;
    const state: McState = { key, done: 0, agg: [], lmm: [], running: true };
    setMc({ ...state });
    const step = () => {
      if (runId.current !== id) return;
      const t0 = performance.now();
      while (state.done < NSIM && performance.now() - t0 < 40) {
        const r = analyse(simulate(nList, tau, effect, 100000 + state.done));
        state.agg.push(r.agg);
        state.lmm.push(r.lmm);
        state.done++;
      }
      state.running = state.done < NSIM;
      setMc({ ...state, agg: [...state.agg], lmm: [...state.lmm] });
      if (state.running) setTimeout(step, 0);
    };
    setTimeout(step, 0);
  };

  const summary = (rs: Result[]) => {
    const n = rs.length;
    const m = rs.reduce((s, r) => s + r.est, 0) / n;
    const sd = Math.sqrt(rs.reduce((s, r) => s + (r.est - m) ** 2, 0) / (n - 1));
    const se = rs.reduce((s, r) => s + r.se, 0) / n;
    const rej = rs.filter((r) => r.p < 0.05).length / n;
    return { sd, se, rej, n };
  };
  const stale = mc !== null && mc.key !== key;

  // Plot: participant means against their number of trials.
  const W = 640;
  const H = 280;
  const mg = { top: 14, right: 16, bottom: 44, left: 60 };
  const lx = (v: number) => Math.log10(v);
  const sx = linearScale([lx(1.5), lx(80)], [mg.left, W - mg.right]);
  const vals = one.sim.means.map((m) => m.mean);
  const lo = Math.min(...vals, 400);
  const hi = Math.max(...vals, 600);
  const sy = linearScale([lo, hi], [H - mg.bottom, mg.top]);
  const yt = niceTicks(lo, hi, 5);
  const off = (m: { group: number }) => (m.group === 0 ? -4 : 4);

  return (
    <div>
      <Segmented
        label="Trials per participant"
        options={[
          { value: 'unequal', label: 'Unequal (2 to 60)' },
          { value: 'equal', label: 'Equal (21 each)' },
        ]}
        value={counts}
        onChange={setCounts}
      />
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Each participant's mean response time against their number of trials, with plus or minus one standard error">
        {yt.map((v) => (
          <g key={v}>
            <line x1={mg.left} x2={W - mg.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={mg.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {[2, 5, 10, 20, 50].map((v) => (
          <text key={v} x={sx(lx(v))} y={H - mg.bottom + 16} className="tick" textAnchor="middle">
            {v}
          </text>
        ))}
        {one.sim.means.map((m, k) => {
          const x = sx(lx(m.n)) + off(m);
          const e = SIGMA / Math.sqrt(m.n);
          return (
            <g key={k}>
              <line x1={x} x2={x} y1={sy(Math.min(hi, m.mean + e))} y2={sy(Math.max(lo, m.mean - e))} stroke="var(--text-muted)" strokeWidth={1} opacity={0.6} />
              {m.group === 0 ? (
                <circle cx={x} cy={sy(m.mean)} r={4} fill="var(--bg-elev)" stroke="var(--accent)" strokeWidth={1.6} />
              ) : (
                <path d={`M${x} ${sy(m.mean) - 5}l4.5 8h-9z`} fill="var(--c-math)" />
              )}
            </g>
          );
        })}
        <text x={(mg.left + W - mg.right) / 2} y={H - 6} className="label" textAnchor="middle">
          Trials contributed by the participant (log scale)
        </text>
        <text transform={`translate(14 ${(mg.top + H - mg.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Participant mean RT (ms)
        </text>
      </svg>
      <div className="demo-readout">
        <span>○ group A participant</span>
        <span>▲ group B participant</span>
        <span>bars: ± 1 SE of the participant's mean from trial noise alone (100 / √trials)</span>
      </div>
      <div className="demo-controls">
        <Slider label="Between-participant SD (τ)" value={tau} min={0} max={100} step={5} unit="ms" onChange={setTau} />
        <Slider label="True group difference" value={effect} min={0} max={80} step={5} unit="ms" onChange={setEffect} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New dataset
        </button>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>This dataset</th>
              <th>Group difference</th>
              <th>SE</th>
              <th>df</th>
              <th>p</th>
            </tr>
          </thead>
          <tbody>
            {[
              { label: 't test on participant means', r: one.agg },
              { label: 'Mixed model (1 | subj)', r: one.lmm },
            ].map(({ label, r }) => (
              <tr key={label}>
                <td>{label}</td>
                <td>{r.est.toFixed(1)} ms</td>
                <td>{r.se.toFixed(1)}</td>
                <td>{r.df.toFixed(1)}</td>
                <td>{r.p < 0.001 ? '< .001' : fmt(r.p, 2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="demo-note">
          Estimated between-participant SD: {one.tau.toFixed(1)} ms{one.singular ? ' (singular fit: estimated at 0)' : ''}.
        </p>
      </div>

      <div className="arena-run">
        <div className="arena-buttons">
          <button type="button" className="demo-button arena-go" onClick={run} disabled={mc?.running}>
            {mc ? `Run ${NSIM} experiments again` : `Run ${NSIM} experiments`}
          </button>
          {mc && (
            <span className="arena-progress" aria-live="polite">
              <progress max={NSIM} value={mc.done} /> {mc.done} / {NSIM}
            </span>
          )}
        </div>
      </div>
      {stale && <p className="demo-note arena-stale">The settings changed since the last run: run again to update the table.</p>}
      {mc && mc.done > 1 && (
        <div className={stale ? 'arena-results is-stale' : 'arena-results'}>
          <div className="arena-table-wrap">
            <table className="demo-table">
              <thead>
                <tr>
                  <th>Across {mc.done} experiments</th>
                  <th>SD of the estimates</th>
                  <th>Mean reported SE</th>
                  <th>{mc.key.endsWith('|0') ? 'False positives' : 'Power'}</th>
                </tr>
              </thead>
              <tbody>
                {[
                  { label: 't test on participant means', s: summary(mc.agg) },
                  { label: 'Mixed model (1 | subj)', s: summary(mc.lmm) },
                ].map(({ label, s }) => (
                  <tr key={label}>
                    <td>{label}</td>
                    <td>{s.sd.toFixed(1)} ms</td>
                    <td>{s.se.toFixed(1)} ms</td>
                    <td>{(100 * s.rej).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="demo-note">
            The SD of the estimates is the real precision of each analysis; an honest analysis reports a mean SE close to
            it. With {mc.done} experiments, a false-positive rate near 5% is uncertain by about ±{(196 * Math.sqrt(0.05 * 0.95 / mc.done)).toFixed(1)} points.
          </p>
        </div>
      )}
    </div>
  );
}
