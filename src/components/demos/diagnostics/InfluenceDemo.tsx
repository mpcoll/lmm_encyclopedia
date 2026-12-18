import { useMemo, useState } from 'react';
import { Slider, linearScale, niceTicks } from '../ui';
import { mulberry32, normal } from '../../../lib/lmm/random';
import { coefTable } from '../../../lib/lmm/inference';
import { qT2 } from '../../../lib/lmm/distributions';
import { leaveOneGroupOut } from '../../../lib/lmm/influence';
import { r1 } from './plots';

/**
 * One participant with an extreme effect: its own raw effect and conditional mode, the fixed effect of condition with
 * each participant left out in turn, and Cook's distance per participant. All 17 fits (full + 16 deletions) run live.
 */
const S = 16;
const N = 20; // trials per participant, 10 per condition
const EFFECT = 30;
const SLOPE_SD = 20;
const SIGMA = 80;

function simulate(extreme: number, seed: number) {
  const z = normal(mulberry32(4100 + seed));
  const y: number[] = [];
  const c: number[] = [];
  const subj: string[] = [];
  const raw: number[] = [];
  for (let j = 0; j < S; j++) {
    const u0 = 60 * z();
    const slope = j === 0 ? extreme : EFFECT + SLOPE_SD * z();
    let sA = 0;
    let sB = 0;
    for (let t = 0; t < N; t++) {
      const cv = t % 2 === 0 ? -0.5 : 0.5;
      const v = 500 + u0 + slope * cv + SIGMA * z();
      y.push(v);
      c.push(cv);
      subj.push(`p${String(j + 1).padStart(2, '0')}`);
      if (cv > 0) sB += v;
      else sA += v;
    }
    raw.push((sB - sA) / (N / 2));
  }
  return { data: { y, c, subj }, raw };
}

export default function InfluenceDemo() {
  const [extreme, setExtreme] = useState(250);
  const [seed, setSeed] = useState(1);

  const res = useMemo(() => {
    const { data, raw } = simulate(extreme, seed);
    const { full, deletions } = leaveOneGroupOut('y ~ c + (1 + c | subj)', data, 'subj', {}, [1]);
    const tabFull = coefTable(full)[1];
    const fullCI = qT2(0.05, tabFull.df) * tabFull.se;
    const del = deletions.map((d) => {
      const t = coefTable(d.fit)[1];
      return { level: d.level, est: t.estimate, se: t.se, half: qT2(0.05, t.df) * t.se, p: t.p, cooks: d.cooks, slopeSD: d.fit.varcorr[0].sd[1] };
    });
    const blupSlope = full.ranef[0].values.map((v) => full.beta[1] + v[1]);
    return { full, tabFull, fullCI, del, raw, blupSlope };
  }, [extreme, seed]);

  const W = 680;
  const m = { top: 14, right: 14, bottom: 44, left: 64 };
  const step = (W - m.left - m.right) / S;
  const xOf = (j: number) => r1(m.left + step * (j + 0.5));
  const labels = res.del.map((d) => d.level);

  // Panel 1: raw effects and conditional modes of the slope.
  const H1 = 250;
  const v1 = [...res.raw, ...res.blupSlope];
  const d1: [number, number] = [Math.min(-40, ...v1) - 10, Math.max(80, ...v1) + 10];
  const sy1r = linearScale(d1, [H1 - m.bottom, m.top]);
  const sy1 = (v: number) => r1(sy1r(v));

  // Panel 2: leave-one-out estimates with 95% CIs.
  const H2 = 250;
  const v2 = res.del.flatMap((d) => [d.est - d.half, d.est + d.half]);
  const d2: [number, number] = [Math.min(-10, ...v2) - 5, Math.max(...v2) + 5];
  const sy2r = linearScale(d2, [H2 - m.bottom, m.top]);
  const sy2 = (v: number) => r1(sy2r(v));

  // Panel 3: Cook's distance.
  const H3 = 200;
  const maxD = Math.max(4 / S, ...res.del.map((d) => d.cooks)) * 1.1;
  const sy3r = linearScale([0, maxD], [H3 - m.bottom, m.top]);
  const sy3 = (v: number) => r1(sy3r(v));
  const without = res.del[0];
  const fmtP = (p: number) => (p < 0.001 ? '< 0.001' : p.toFixed(3));

  const xAxis = (H: number) => (
    <>
      {labels.map((l, j) => (
        <text key={l} x={xOf(j)} y={H - m.bottom + 14} className="tick" textAnchor="middle" style={j === 0 ? { fill: 'var(--text)', fontWeight: 600 } : undefined}>
          {l}
        </text>
      ))}
    </>
  );

  return (
    <div>
      <div className="demo-controls">
        <Slider label="True effect of participant p01" value={extreme} min={-150} max={350} step={10} unit="ms" onChange={setExtreme} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.4rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample
        </button>
      </div>

      <p className="demo-panel-title" style={{ marginTop: '0.6rem' }}>
        Each participant's effect: raw difference of means and conditional mode of the model
      </p>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H1}`} role="img" aria-label="Raw effects and conditional modes per participant">
        {niceTicks(d1[0], d1[1], 5).map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy1(v)} y2={sy1(v)} className={v === 0 ? 'axis' : 'grid'} />
            <text x={m.left - 6} y={sy1(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        <line x1={m.left} x2={W - m.right} y1={sy1(res.full.beta[1])} y2={sy1(res.full.beta[1])} stroke="var(--text)" strokeDasharray="5 4" />
        {res.raw.map((v, j) => (
          <g key={j}>
            <line x1={xOf(j)} x2={xOf(j)} y1={sy1(v)} y2={sy1(res.blupSlope[j])} stroke="var(--text-muted)" strokeDasharray="2 2" />
            <circle cx={xOf(j) - 3} cy={sy1(v)} r={3.4} fill="var(--bg-elev)" stroke="var(--text-muted)" strokeWidth={1.4} />
            <circle cx={xOf(j) + 3} cy={sy1(res.blupSlope[j])} r={3.6} fill={j === 0 ? 'var(--c-pitfall)' : 'var(--accent)'} />
          </g>
        ))}
        {xAxis(H1)}
        <text transform={`translate(16 ${(m.top + H1 - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Effect of condition (ms)
        </text>
        <text x={(m.left + W - m.right) / 2} y={H1 - 8} className="label" textAnchor="middle">
          Participant
        </text>
      </svg>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>open circle: raw difference B − A</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>filled: fixed effect + conditional mode of the slope</span>
        <span style={{ ['--sw' as string]: 'var(--text)' }}>dashed: estimated fixed effect (all participants)</span>
      </div>

      <p className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Fixed effect of condition with one participant left out (95% CI)
      </p>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H2}`} role="img" aria-label="Leave-one-participant-out estimates of the fixed effect">
        {niceTicks(d2[0], d2[1], 5).map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy2(v)} y2={sy2(v)} className={v === 0 ? 'axis' : 'grid'} />
            <text x={m.left - 6} y={sy2(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        <rect x={m.left} width={W - m.left - m.right} y={sy2(res.tabFull.estimate + res.fullCI)} height={Math.max(0, sy2(res.tabFull.estimate - res.fullCI) - sy2(res.tabFull.estimate + res.fullCI))} fill="var(--accent)" opacity={0.1} />
        <line x1={m.left} x2={W - m.right} y1={sy2(res.tabFull.estimate)} y2={sy2(res.tabFull.estimate)} stroke="var(--text)" strokeDasharray="5 4" />
        {res.del.map((d, j) => (
          <g key={d.level}>
            <line x1={xOf(j)} x2={xOf(j)} y1={sy2(d.est - d.half)} y2={sy2(d.est + d.half)} stroke={j === 0 ? 'var(--c-pitfall)' : 'var(--accent)'} strokeWidth={1.6} />
            <circle cx={xOf(j)} cy={sy2(d.est)} r={3.6} fill={j === 0 ? 'var(--c-pitfall)' : 'var(--accent)'} />
          </g>
        ))}
        {xAxis(H2)}
        <text transform={`translate(16 ${(m.top + H2 - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Estimate without this participant (ms)
        </text>
        <text x={(m.left + W - m.right) / 2} y={H2 - 8} className="label" textAnchor="middle">
          Participant left out
        </text>
      </svg>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text)' }}>dashed line and band: estimate and 95% CI with all participants</span>
      </div>

      <p className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Cook's distance for the effect of condition, per participant
      </p>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H3}`} role="img" aria-label="Cook's distance per participant">
        {niceTicks(0, maxD, 4).map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy3(v)} y2={sy3(v)} className={v === 0 ? 'axis' : 'grid'} />
            <text x={m.left - 6} y={sy3(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        <line x1={m.left} x2={W - m.right} y1={sy3(4 / S)} y2={sy3(4 / S)} stroke="var(--text-muted)" strokeDasharray="4 3" />
        <text x={W - m.right - 4} y={sy3(4 / S) - 5} className="tick" textAnchor="end">
          4 / 16 (a rough flag)
        </text>
        {res.del.map((d, j) => (
          <rect key={d.level} x={xOf(j) - step * 0.3} width={step * 0.6} y={sy3(d.cooks)} height={Math.max(0, sy3(0) - sy3(d.cooks))} fill={j === 0 ? 'var(--c-pitfall)' : 'var(--accent)'} opacity={0.75} />
        ))}
        {xAxis(H3)}
        <text transform={`translate(16 ${(m.top + H3 - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Cook's distance
        </text>
      </svg>

      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th></th>
              <th>Effect of condition</th>
              <th>SE</th>
              <th>p</th>
              <th>Slope SD</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>All 16 participants</td>
              <td>{res.tabFull.estimate.toFixed(1)} ms</td>
              <td>{res.tabFull.se.toFixed(1)}</td>
              <td>{fmtP(res.tabFull.p)}</td>
              <td>{res.full.varcorr[0].sd[1].toFixed(1)} ms</td>
            </tr>
            <tr>
              <td>Without p01</td>
              <td>{without.est.toFixed(1)} ms</td>
              <td>{without.se.toFixed(1)}</td>
              <td>{fmtP(without.p)}</td>
              <td>{without.slopeSD.toFixed(1)} ms</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
