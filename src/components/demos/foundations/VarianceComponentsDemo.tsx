import { useMemo, useState } from 'react';
import { Slider, linearScale, niceTicks } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * Between- and within-participant variance in a random-intercept model, y = 500 + u_j + e_ij. Each column of dots is
 * one participant's trials; the bar is their observed mean. A live lmer fit of y ~ 1 + (1 | subj) estimates the two
 * variance components; the bars below compare them with the truth, and with the naive variance of participant means.
 */
const MU = 500;
const J = 12;

export default function VarianceComponentsDemo() {
  const [tau, setTau] = useState(50);
  const [sigma, setSigma] = useState(100);
  const [n, setN] = useState(10);
  const [seed, setSeed] = useState(1);

  const res = useMemo(() => {
    const z = normal(mulberry32(300 + seed));
    const zu = Array.from({ length: J }, () => z());
    const ze = Array.from({ length: J }, () => Array.from({ length: 60 }, () => z()));
    const subj: string[] = [];
    const y: number[] = [];
    const parts = zu.map((u, j) => {
      const truth = MU + tau * u;
      const ys = ze[j].slice(0, n).map((e) => truth + sigma * e);
      ys.forEach((v) => {
        subj.push(`s${String(j + 1).padStart(2, '0')}`);
        y.push(v);
      });
      return { truth, ys, mean: ys.reduce((a, b) => a + b, 0) / n };
    });
    const fit = lmer('y ~ 1 + (1 | subj)', { y, subj });
    const means = parts.map((p) => p.mean);
    const gm = means.reduce((a, b) => a + b, 0) / J;
    const varMeans = means.reduce((a, b) => a + (b - gm) ** 2, 0) / (J - 1);
    return { parts, fit, varMeans, order: parts.map((_, j) => j).sort((a, b) => parts[a].mean - parts[b].mean) };
  }, [tau, sigma, n, seed]);

  const tauHat = res.fit.varcorr[0].sd[0];
  const sigHat = res.fit.sigma;
  const icc = (t: number, s: number) => (t * t) / (t * t + s * s);
  const iccTrue = icc(tau, sigma);
  const iccHat = icc(tauHat, sigHat);
  const deff = 1 + (n - 1) * iccHat;

  // ---- Strip plot ----
  const W = 640;
  const H = 300;
  const m = { top: 12, right: 16, bottom: 34, left: 56 };
  const all = res.parts.flatMap((p) => p.ys);
  const lo = Math.min(...all) - 10;
  const hi = Math.max(...all) + 10;
  const sy = linearScale([lo, hi], [H - m.bottom, m.top]);
  const colW = (W - m.left - m.right) / J;
  const cx = (k: number) => m.left + colW * (k + 0.5);
  const jitter = (i: number) => ((((i * 7919) % 23) / 22) - 0.5) * colW * 0.5;

  // ---- Variance bars ----
  const bars = [
    { label: 'True', between: tau * tau, within: sigma * sigma },
    { label: 'Estimated (lmer)', between: tauHat * tauHat, within: sigHat * sigHat },
  ];
  const BW = 640;
  const BH = 120;
  const bm = { top: 8, right: 70, bottom: 30, left: 120 };
  const vmax = Math.max(...bars.map((b) => b.between + b.within), res.varMeans) * 1.05;
  const bx = linearScale([0, vmax], [bm.left, BW - bm.right]);
  const rowH = 26;
  const by = (i: number) => bm.top + i * (rowH + 8);

  return (
    <div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Trials of twelve participants, with each participant's mean">
        {niceTicks(lo, hi, 5).map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        <line x1={m.left} x2={W - m.right} y1={sy(res.fit.beta[0])} y2={sy(res.fit.beta[0])} stroke="var(--c-choose)" strokeDasharray="5 3" strokeWidth={1.3} />
        {res.order.map((j, k) => {
          const p = res.parts[j];
          return (
            <g key={j}>
              {p.ys.map((v, i) => (
                <circle key={i} cx={cx(k) + jitter(i + j * 61)} cy={sy(v)} r={2.2} fill="var(--text-muted)" opacity={0.55} />
              ))}
              <line x1={cx(k) - colW * 0.36} x2={cx(k) + colW * 0.36} y1={sy(p.mean)} y2={sy(p.mean)} stroke="var(--accent)" strokeWidth={2.5} />
            </g>
          );
        })}
        <text x={(m.left + W - m.right) / 2} y={H - 8} className="label" textAnchor="middle">
          Participants, ordered by their observed mean
        </text>
        <text transform={`translate(16 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Response time (ms)
        </text>
      </svg>
      <div className="demo-readout">
        <span>● one trial</span>
        <span style={{ color: 'var(--accent)' }}>▬ participant&apos;s mean</span>
        <span style={{ color: 'var(--c-choose)' }}>┄ estimated overall mean</span>
      </div>

      <svg className="demo-plot" viewBox={`0 0 ${BW} ${BH}`} role="img" aria-label="Between- and within-participant variance, true and estimated" style={{ marginTop: '0.4rem' }}>
        {bars.map((b, i) => (
          <g key={b.label}>
            <text x={bm.left - 8} y={by(i) + rowH / 2 + 4} className="tick" textAnchor="end">
              {b.label}
            </text>
            <rect x={bx(0)} y={by(i)} width={bx(b.between) - bx(0)} height={rowH} fill="var(--accent)" />
            <rect x={bx(b.between)} y={by(i)} width={bx(b.between + b.within) - bx(b.between)} height={rowH} fill="var(--accent)" opacity={0.25} />
            <text x={bx(b.between + b.within) + 6} y={by(i) + rowH / 2 + 4} className="tick">
              ICC {icc(Math.sqrt(b.between), Math.sqrt(b.within)).toFixed(2)}
            </text>
          </g>
        ))}
        <g>
          <text x={bm.left - 8} y={by(2) + 12} className="tick" textAnchor="end">
            Var. of the 12 means
          </text>
          <rect x={bx(0)} y={by(2) + 3} width={Math.max(0, bx(res.varMeans) - bx(0))} height={12} fill="var(--c-math)" opacity={0.8} />
        </g>
        <text x={(bm.left + BW - bm.right) / 2} y={BH - 4} className="label" textAnchor="middle">
          Variance (ms²): solid = between participants (τ²), light = within (σ²)
        </text>
      </svg>
      <div className="demo-readout">
        <span>
          estimated τ <b>{tauHat.toFixed(1)}</b> ms (true {tau}) · estimated σ <b>{sigHat.toFixed(1)}</b> ms (true {sigma})
          {res.fit.singular ? ' · singular fit: τ estimated as 0' : ''}
        </span>
        <span>
          estimated ICC <b>{iccHat.toFixed(2)}</b> (true {iccTrue.toFixed(2)})
        </span>
        <span>
          variance of the {J} observed means <b>{Math.round(res.varMeans)}</b> ms², against estimated τ² <b>{Math.round(tauHat * tauHat)}</b> and τ² + σ²/n{' '}
          <b>{Math.round(tauHat * tauHat + (sigHat * sigHat) / n)}</b>
        </span>
        <span>
          design effect 1 + (n − 1) × ICC = <b>{deff.toFixed(1)}</b>: the {J * n} trials carry about as much information about the overall mean as{' '}
          <b>{Math.round((J * n) / deff)}</b> independent ones
        </span>
      </div>
      <div className="demo-controls">
        <Slider label="Between-participant SD (τ)" unit="ms" min={0} max={150} step={5} value={tau} onChange={setTau} />
        <Slider label="Within-participant SD (σ)" unit="ms" min={10} max={200} step={10} value={sigma} onChange={setSigma} />
        <Slider label="Trials per participant (n)" min={2} max={60} step={1} value={n} onChange={setN} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of participants
        </button>
      </div>
    </div>
  );
}
