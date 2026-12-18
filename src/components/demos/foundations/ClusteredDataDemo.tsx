import { useMemo, useState } from 'react';
import { Slider, linearScale, niceTicks, fmt } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * Same spread, different structure. Twelve simulated participants, each with the same number of trials; the total SD
 * of a trial is fixed at 100 ms and the ICC slider moves variance between "who the participant is" and "trial-to-trial
 * noise". Left: every trial, grouped by participant. Right: pairs of trials from the same participant, whose
 * correlation is the ICC. The readout turns the ICC into a design effect and an effective number of observations.
 */
const N_SUBJ = 12;
const MAX_TRIALS = 40;
const TOTAL_SD = 100;
const MEAN = 500;

export default function ClusteredDataDemo() {
  const [icc, setIcc] = useState(0.3);
  const [trials, setTrials] = useState(10);
  const [seed, setSeed] = useState(4);

  // Standardized draws fixed by the seed, rescaled by the sliders, so the dots move smoothly.
  const z = useMemo(() => {
    const g = normal(mulberry32(1000 + seed));
    const subj = Array.from({ length: N_SUBJ }, () => g());
    const trial = Array.from({ length: N_SUBJ }, () => Array.from({ length: MAX_TRIALS }, () => g()));
    return { subj, trial };
  }, [seed]);

  const res = useMemo(() => {
    const tau = TOTAL_SD * Math.sqrt(icc);
    const sigma = TOTAL_SD * Math.sqrt(1 - icc);
    const y = z.subj.map((zs, s) => z.trial[s].slice(0, trials).map((zt) => MEAN + tau * zs + sigma * zt));
    const means = y.map((v) => v.reduce((a, b) => a + b, 0) / v.length);
    // Pairs of trials (1, 2), (3, 4), ... from the same participant.
    const pairs: [number, number][] = [];
    y.forEach((v) => {
      for (let k = 0; k + 1 < v.length; k += 2) pairs.push([v[k], v[k + 1]]);
    });
    const mx = pairs.reduce((a, p) => a + p[0], 0) / pairs.length;
    const my = pairs.reduce((a, p) => a + p[1], 0) / pairs.length;
    let sxy = 0;
    let sxx = 0;
    let syy = 0;
    for (const [a, b] of pairs) {
      sxy += (a - mx) * (b - my);
      sxx += (a - mx) ** 2;
      syy += (b - my) ** 2;
    }
    const r = sxy / Math.sqrt(sxx * syy);
    // Random-intercept model fitted by REML: the estimated ICC.
    const data = {
      y: y.flat(),
      subj: y.flatMap((v, s) => v.map(() => `s${String(s + 1).padStart(2, '0')}`)),
    };
    const fit = lmer('y ~ 1 + (1 | subj)', data);
    const tauHat = fit.varcorr[0].sd[0];
    const iccHat = tauHat ** 2 / (tauHat ** 2 + fit.sigma ** 2);
    const n = N_SUBJ * trials;
    const de = 1 + (trials - 1) * icc;
    return { y, means, pairs, r, iccHat, singular: fit.singular, n, de, tau, sigma };
  }, [z, icc, trials]);

  const all = res.y.flat();
  const lo = Math.min(...all, 250);
  const hi = Math.max(...all, 750);
  const ticks = niceTicks(lo, hi, 5);

  // Left panel: trials by participant.
  const W = 420;
  const H = 300;
  const m = { top: 14, right: 10, bottom: 40, left: 52 };
  const sy = linearScale([lo, hi], [H - m.bottom, m.top]);
  const sx = linearScale([-0.5, N_SUBJ - 0.5], [m.left, W - m.right]);
  const jitter = (s: number, k: number) => ((((s * 37 + k * 17) % 23) / 22 - 0.5) * 0.5);

  // Right panel: pairs.
  const mp = { top: 14, right: 12, bottom: 40, left: 52 };
  const Wp = 340;
  const px = linearScale([lo, hi], [mp.left, Wp - mp.right]);
  const py = linearScale([lo, hi], [H - mp.bottom, mp.top]);

  const seTrials = TOTAL_SD / Math.sqrt(res.n);
  const seTrue = Math.sqrt((res.tau ** 2 + res.sigma ** 2 / trials) / N_SUBJ);

  return (
    <div>
      <div className="demo-pair">
        <div>
          <p className="demo-panel-title">Every trial, grouped by participant</p>
          <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Response times of every trial, one column per participant, with each participant's mean">
            {ticks.map((v) => (
              <g key={v}>
                <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
                <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
                  {v}
                </text>
              </g>
            ))}
            <line x1={m.left} x2={W - m.right} y1={sy(MEAN)} y2={sy(MEAN)} stroke="var(--c-choose)" strokeDasharray="4 3" strokeWidth={1.2} />
            {res.y.map((v, s) => (
              <g key={s}>
                {v.map((yy, k) => (
                  <circle key={k} cx={sx(s + jitter(s, k))} cy={sy(yy)} r={2.4} fill="var(--text-muted)" opacity={0.55} />
                ))}
                <line x1={sx(s) - 11} x2={sx(s) + 11} y1={sy(res.means[s])} y2={sy(res.means[s])} stroke="var(--accent)" strokeWidth={3} />
                <text x={sx(s)} y={H - m.bottom + 15} className="tick" textAnchor="middle">
                  {s + 1}
                </text>
              </g>
            ))}
            <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
              Participant
            </text>
            <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
              Response time (ms)
            </text>
          </svg>
        </div>
        <div>
          <p className="demo-panel-title">
            Two trials from the same participant: r = {res.r.toFixed(2)} ({res.pairs.length} pairs)
          </p>
          <svg className="demo-plot" viewBox={`0 0 ${Wp} ${H}`} role="img" aria-label="Scatter plot of pairs of trials from the same participant">
            {ticks.map((v) => (
              <g key={v}>
                <line x1={mp.left} x2={Wp - mp.right} y1={py(v)} y2={py(v)} className="grid" />
                <line x1={px(v)} x2={px(v)} y1={mp.top} y2={H - mp.bottom} className="grid" />
                <text x={mp.left - 6} y={py(v) + 4} className="tick" textAnchor="end">
                  {v}
                </text>
                <text x={px(v)} y={H - mp.bottom + 15} className="tick" textAnchor="middle">
                  {v}
                </text>
              </g>
            ))}
            {res.pairs.map(([a, b], k) => (
              <circle key={k} cx={px(a)} cy={py(b)} r={2.6} fill="var(--accent)" opacity={0.6} />
            ))}
            <text x={(mp.left + Wp - mp.right) / 2} y={H - 6} className="label" textAnchor="middle">
              Trial 1 of a pair (ms)
            </text>
            <text transform={`translate(14 ${(mp.top + H - mp.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
              Trial 2 of the pair (ms)
            </text>
          </svg>
        </div>
      </div>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>participant mean</span>
        <span style={{ ['--sw' as string]: 'var(--c-choose)' }}>population mean (500 ms)</span>
        <span>dots: single trials</span>
      </div>
      <div className="demo-controls">
        <Slider label="ICC (share of variance between participants)" value={icc} min={0} max={0.9} step={0.05} format={(v) => v.toFixed(2)} onChange={setIcc} />
        <Slider label="Trials per participant" value={trials} min={2} max={MAX_TRIALS} step={2} onChange={setTrials} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of participants
        </button>
      </div>
      <div className="demo-readout">
        <span>
          True SDs: between participants <b>{res.tau.toFixed(0)} ms</b>, within <b>{res.sigma.toFixed(0)} ms</b>
        </span>
        <span>
          ICC estimated by a random-intercept model: <b>{res.iccHat.toFixed(2)}</b>
          {res.singular ? ' (singular fit: between-participant variance estimated at 0)' : ''}
        </span>
      </div>
      <div className="demo-readout">
        <span>
          Observations: <b>{res.n}</b>
        </span>
        <span>
          Design effect 1 + (m − 1) × ICC: <b>{fmt(res.de, 2)}</b>
        </span>
        <span>
          Worth about <b>{fmt(res.n / res.de, 2)}</b> independent observations
        </span>
        <span>
          SE of the overall mean: <b>{seTrials.toFixed(1)} ms</b> if trials were independent, <b>{seTrue.toFixed(1)} ms</b> in truth
        </span>
      </div>
    </div>
  );
}
