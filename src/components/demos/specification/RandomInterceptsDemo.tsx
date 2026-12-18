import { useMemo, useState } from 'react';
import { Slider, Segmented, linearScale, niceTicks } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { pT2 } from '../../../lib/lmm/distributions';
import { mulberry32 } from '../../../lib/lmm/random';
import { layoutData, simLayout, simulateY, type SimSpec } from '../../../lib/lmm/montecarlo';

/**
 * Random intercepts, one dataset at a time. Sixteen simulated participants, each with their own baseline; the
 * predictor c varies either between participants (each is in one group) or within participants (each does both
 * conditions). Ordinary regression, which treats every trial as independent, and the random-intercept model
 * y ~ c + (1 | subj) are fitted live. The plot shows each participant's trials, their observed mean and the model's
 * estimate of their baseline (the conditional mode); the table shows what each analysis concludes about c.
 */
const N_SUBJ = 16;
const SIGMA = 100;
type Kind = 'between' | 'within';

/** Ordinary least squares of y on (1, c): slope, SE and residual df. */
function ols(c: ArrayLike<number>, y: ArrayLike<number>) {
  const n = y.length;
  let mc = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mc += c[i];
    my += y[i];
  }
  mc /= n;
  my /= n;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    sxx += (c[i] - mc) ** 2;
    sxy += (c[i] - mc) * (y[i] - my);
  }
  const b = sxy / sxx;
  const a = my - b * mc;
  let rss = 0;
  for (let i = 0; i < n; i++) rss += (y[i] - a - b * c[i]) ** 2;
  const df = n - 2;
  const se = Math.sqrt(rss / df / sxx);
  return { estimate: b, se, df, p: pT2(b / se, df) };
}

const pFmt = (p: number) => (p < 0.001 ? '< .001' : p.toFixed(p < 0.01 ? 3 : 2).replace(/^0\./, '.'));

export default function RandomInterceptsDemo() {
  const [kind, setKind] = useState<Kind>('between');
  const [tau, setTau] = useState(60);
  const [trials, setTrials] = useState(20);
  const [seed, setSeed] = useState(1);

  const res = useMemo(() => {
    const spec: SimSpec = {
      nSubj: N_SUBJ,
      nItem: 0,
      reps: trials / 2,
      layout: kind === 'between' ? 'between-subjects' : 'within',
      beta: [500, 0],
      subj: { int: tau, slope: 0, cor: 0 },
      item: { int: 0, slope: 0, cor: 0 },
      sigma: SIGMA,
    };
    const lay = simLayout(spec);
    const y = simulateY(spec, lay, seed);
    const data = layoutData(spec, lay, y);
    const sum = new Float64Array(N_SUBJ);
    const cnt = new Float64Array(N_SUBJ);
    for (let r = 0; r < lay.n; r++) {
      sum[lay.subj[r]] += y[r];
      cnt[lay.subj[r]]++;
    }
    const fit = lmer('y ~ c + (1 | subj)', data);
    const cRow = coefTable(fit)[1];
    const re = fit.ranef[0];
    // Participant s's group (between) or 0 (within): their baseline is β0 + β1·group + u_s.
    const groupOf = (s: number) => (kind === 'between' ? (s % 2 === 0 ? -0.5 : 0.5) : 0);
    const subjects = Array.from({ length: N_SUBJ }, (_, s) => {
      const lvl = re.levels.indexOf(data.subj[lay.subj.indexOf(s)] as string);
      return {
        s,
        group: groupOf(s),
        mean: sum[s] / cnt[s],
        mode: fit.beta[0] + fit.beta[1] * groupOf(s) + re.values[lvl][0],
      };
    });
    const tauHat = fit.varcorr[0].sd[0];
    const n = trials;
    const trueSE =
      kind === 'between' ? Math.sqrt((4 * (tau * tau + (SIGMA * SIGMA) / n)) / N_SUBJ) : Math.sqrt((4 * SIGMA * SIGMA) / (n * N_SUBJ));
    return {
      lay,
      y,
      subjects,
      fit,
      rows: [
        { label: 'Ordinary regression: every trial independent', ...ols(lay.c, y) },
        { label: 'Random intercepts: y ~ c + (1 | subj)', ...cRow },
      ],
      tauHat,
      sigmaHat: fit.sigma,
      icc: (tauHat * tauHat) / (tauHat * tauHat + fit.sigma * fit.sigma),
      trueSE,
    };
  }, [kind, tau, trials, seed]);

  // Layout: participants on the x axis, ordered by group (between) and then by observed mean.
  const order = [...res.subjects].sort((a, b) => a.group - b.group || a.mean - b.mean);
  const W = 680;
  const H = 320;
  const m = { top: 26, right: 16, bottom: 40, left: 64 };
  const gap = kind === 'between' ? 1 : 0;
  const slots = N_SUBJ + gap;
  const slotW = (W - m.left - m.right) / slots;
  const xOf = (k: number, group: number) => m.left + slotW * (k + (group > 0 ? gap : 0) + 0.5);
  const lo = Math.min(...Array.from(res.y)) - 10;
  const hi = Math.max(...Array.from(res.y)) + 10;
  const sy = linearScale([lo, hi], [H - m.bottom, m.top]);
  const ticks = niceTicks(lo, hi, 5);
  const jitter = mulberry32(7);
  const pos = new Map(order.map((p, k) => [p.s, xOf(k, p.group)]));
  const fixedLines =
    kind === 'between'
      ? [-0.5, 0.5].map((g) => {
          const ks = order.map((p, k) => ({ p, k })).filter(({ p }) => p.group === g);
          return { x1: xOf(ks[0].k, g) - slotW / 2, x2: xOf(ks[ks.length - 1].k, g) + slotW / 2, v: res.fit.beta[0] + res.fit.beta[1] * g, label: g < 0 ? 'Group A' : 'Group B' };
        })
      : [{ x1: m.left, x2: W - m.right, v: res.fit.beta[0], label: '' }];

  return (
    <div>
      <Segmented
        label="The predictor c varies"
        options={[
          { value: 'between', label: 'Between participants (group)' },
          { value: 'within', label: 'Within participants (condition)' },
        ]}
        value={kind}
        onChange={setKind}
      />
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Each participant's trials, observed mean and estimated baseline">
        {ticks.map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={m.left - 8} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        <text x={16} y={(m.top + H - m.bottom) / 2} className="label" textAnchor="middle" transform={`rotate(-90 16 ${(m.top + H - m.bottom) / 2})`}>
          RT (ms)
        </text>
        <text x={(m.left + W - m.right) / 2} y={H - 8} className="label" textAnchor="middle">
          Participants{kind === 'between' ? ', by group,' : ''} ordered by their observed mean
        </text>
        {Array.from(res.y, (v, r) => {
          const x = (pos.get(res.lay.subj[r]) as number) + (jitter() - 0.5) * slotW * 0.5;
          return <circle key={r} cx={x} cy={sy(v)} r={1.6} fill="var(--text-muted)" opacity={0.28} />;
        })}
        {fixedLines.map((l, k) => (
          <g key={k}>
            <line x1={l.x1} x2={l.x2} y1={sy(l.v)} y2={sy(l.v)} stroke="var(--accent)" strokeWidth={1.5} strokeDasharray="5 4" />
            {l.label && (
              <text x={(l.x1 + l.x2) / 2} y={m.top - 10} className="tick" textAnchor="middle">
                {l.label}
              </text>
            )}
          </g>
        ))}
        {order.map((p) => {
          const x = pos.get(p.s) as number;
          return (
            <g key={p.s}>
              <line x1={x} x2={x} y1={sy(p.mean)} y2={sy(p.mode)} stroke="var(--text-muted)" strokeWidth={1} />
              <circle cx={x} cy={sy(p.mean)} r={4.5} fill="var(--bg-elev)" stroke="var(--text-muted)" strokeWidth={1.5} />
              <circle cx={x} cy={sy(p.mode)} r={4} fill="var(--accent)" />
            </g>
          );
        })}
      </svg>
      <div className="demo-readout">
        <span>· trials</span>
        <span>○ participant's observed mean</span>
        <span style={{ color: 'var(--accent)' }}>● estimated baseline (conditional mode)</span>
        <span style={{ color: 'var(--accent)' }}>╌ fixed-effect mean{kind === 'between' ? ' of each group' : ''}</span>
      </div>
      <div className="demo-controls">
        <Slider label="Participant intercept SD (τ)" value={tau} min={0} max={120} step={10} unit="ms" onChange={setTau} />
        <Slider label="Trials per participant" value={trials} min={4} max={60} step={2} onChange={setTrials} />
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
              <th>Analysis</th>
              <th>Effect of c</th>
              <th>SE</th>
              <th>df</th>
              <th>p</th>
            </tr>
          </thead>
          <tbody>
            {res.rows.map((r, k) => (
              <tr key={k}>
                <td>{r.label}</td>
                <td>{r.estimate.toFixed(1)} ms</td>
                <td>{r.se.toFixed(1)}</td>
                <td>{r.df.toFixed(0)}</td>
                <td>{pFmt(r.p)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="demo-readout">
        <span>
          SE the design really has: <b>{res.trueSE.toFixed(1)}</b>
        </span>
        <span>
          estimated τ: <b>{res.tauHat.toFixed(0)} ms</b>
          {res.fit.singular ? ' (singular fit)' : ''}
        </span>
        <span>
          estimated σ: <b>{res.sigmaHat.toFixed(0)} ms</b>
        </span>
        <span>
          ICC: <b>{res.icc.toFixed(2)}</b> (true {((tau * tau) / (tau * tau + SIGMA * SIGMA)).toFixed(2)})
        </span>
      </div>
    </div>
  );
}
