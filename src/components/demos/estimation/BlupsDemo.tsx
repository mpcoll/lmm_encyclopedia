import { useMemo, useState } from 'react';
import { Slider, linearScale, niceTicks } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * Conditional modes (BLUPs) of a random-intercept model, against the truth and the raw group means. Participants
 * have different numbers of trials, so their shrinkage differs. Error bars are ±1.96 conditional SDs (lme4's
 * condVar). The table contrasts the estimated between-participant SD with the SD of the conditional modes.
 */
const K = 24;
const SIGMA = 100;

export default function BlupsDemo() {
  const [tau, setTau] = useState(40);
  const [maxTrials, setMaxTrials] = useState(40);
  const [seed, setSeed] = useState(1);

  const res = useMemo(() => {
    const z = normal(mulberry32(1000 + seed));
    const n = Array.from({ length: K }, (_, j) => Math.round(2 + ((maxTrials - 2) * j) / (K - 1)));
    const truth = Array.from({ length: K }, () => tau * z());
    const y: number[] = [];
    const g: string[] = [];
    const sums = new Array(K).fill(0);
    for (let j = 0; j < K; j++)
      for (let i = 0; i < n[j]; i++) {
        const v = 500 + truth[j] + SIGMA * z();
        y.push(v);
        g.push(`p${String(j + 1).padStart(2, '0')}`);
        sums[j] += v;
      }
    const fit = lmer('y ~ 1 + (1 | g)', { y, g });
    const tauHat = fit.varcorr[0].sd[0];
    const s2 = fit.sigma ** 2;
    const blup = fit.ranef[0].values.map((r) => r[0]);
    const condVar = n.map((nj) => (tauHat > 0 ? 1 / (nj / s2 + 1 / (tauHat * tauHat)) : 0));
    const raw = sums.map((s, j) => s / n[j] - fit.beta[0]);
    const sd = (v: number[]) => {
      const m = v.reduce((a, b) => a + b, 0) / v.length;
      return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1));
    };
    const meanSq = Math.sqrt(blup.reduce((a, b, j) => a + b * b + condVar[j], 0) / K);
    return { n, truth, blup, condVar, raw, fit, tauHat, sdTruth: sd(truth), sdBlup: sd(blup), sdRaw: sd(raw), meanSq };
  }, [tau, maxTrials, seed]);

  const W = 680;
  const H = 320;
  const m = { top: 14, right: 14, bottom: 46, left: 56 };
  const all = [...res.raw, ...res.truth, ...res.blup.map((b, j) => b + 1.96 * Math.sqrt(res.condVar[j])), ...res.blup.map((b, j) => b - 1.96 * Math.sqrt(res.condVar[j]))];
  const lim = Math.max(40, ...all.map(Math.abs)) * 1.05;
  const sy = linearScale([-lim, lim], [H - m.bottom, m.top]);
  const step = (W - m.left - m.right) / K;
  const xOf = (j: number) => m.left + step * (j + 0.5);

  return (
    <div>
      <div className="demo-controls">
        <Slider label="True between-participant SD" value={tau} min={0} max={100} step={5} unit="ms" onChange={setTau} />
        <Slider label="Most trials per participant" value={maxTrials} min={4} max={100} step={2} onChange={setMaxTrials} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.4rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of participants
        </button>
      </div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Raw means, conditional modes and true effects of 24 participants">
        {niceTicks(-lim, lim, 6).map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className={v === 0 ? 'axis' : 'grid'} />
            <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {res.n.map((nj, j) => {
          const x = xOf(j);
          const half = 1.96 * Math.sqrt(res.condVar[j]);
          return (
            <g key={j}>
              <line x1={x} x2={x} y1={sy(res.raw[j])} y2={sy(res.blup[j])} stroke="var(--text-muted)" strokeWidth={0.8} strokeDasharray="2 2" />
              <line x1={x + 4} x2={x + 4} y1={sy(res.blup[j] - half)} y2={sy(res.blup[j] + half)} stroke="var(--accent)" strokeWidth={1.4} />
              <circle cx={x + 4} cy={sy(res.blup[j])} r={3.4} fill="var(--accent)" />
              <circle cx={x - 3} cy={sy(res.raw[j])} r={3.2} fill="var(--bg-elev)" stroke="var(--text-muted)" strokeWidth={1.3} />
              <path d={`M${x - 3},${sy(res.truth[j]) - 3.5} l7,7 m0,-7 l-7,7`} stroke="var(--text)" strokeWidth={1.4} />
              {(j % 3 === 0 || j === K - 1) && (
                <text x={x} y={H - m.bottom + 15} className="tick" textAnchor="middle">
                  {nj}
                </text>
              )}
            </g>
          );
        })}
        <text x={(m.left + W - m.right) / 2} y={H - 8} className="label" textAnchor="middle">
          Participants, ordered by number of trials (labels: trials)
        </text>
        <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Deviation from the mean (ms)
        </text>
      </svg>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>conditional mode (BLUP) ± 1.96 conditional SD</span>
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>open circle: raw mean minus the estimated intercept</span>
        <span style={{ ['--sw' as string]: 'var(--text)' }}>cross: true participant effect</span>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Spread across the 24 participants</th>
              <th>SD (ms)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>True participant effects (this sample)</td>
              <td>{res.sdTruth.toFixed(1)}</td>
            </tr>
            <tr>
              <td>Estimated between-participant SD (REML: the variance component)</td>
              <td>{res.tauHat.toFixed(1)}</td>
            </tr>
            <tr>
              <td>Raw means: too spread out (include trial noise)</td>
              <td>{res.sdRaw.toFixed(1)}</td>
            </tr>
            <tr>
              <td>Conditional modes: too narrow (shrunk)</td>
              <td>{res.sdBlup.toFixed(1)}</td>
            </tr>
            <tr>
              <td>√ mean(conditional mode² + conditional variance)</td>
              <td>{res.meanSq.toFixed(1)}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
