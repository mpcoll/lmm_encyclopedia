import { useMemo, useState } from 'react';
import { Slider, Segmented, linearScale, niceTicks } from '../ui';
import { mulberry32, normal } from '../../../lib/lmm/random';
import { groupStats, onewayLogLik, profileSigma } from '../../../lib/lmm/onewayLik';

/**
 * The likelihood surface of a random-intercept model over its two variance parameters. Top: the relative likelihood
 * of every combination of between-participant SD τ and residual SD σ for one simulated dataset (darker = more likely),
 * with the maximum, the truth, and the ridge of best σ for each τ. Bottom: the profile log-likelihood of τ (the ridge's
 * height), with the 95% likelihood-ratio interval. ML or REML.
 */
const MU = 500;
const SIGMA = 60;
const N_TRIALS = 6;
const TAU_MAX = 150;
const S_LO = 30;
const S_HI = 100;
const CUT = 1.92; // half the 95% quantile of chi-square(1)

export default function LikelihoodDemo() {
  const [J, setJ] = useState(10);
  const [tau, setTau] = useState(40);
  const [seed, setSeed] = useState(1);
  const [method, setMethod] = useState<'ML' | 'REML'>('REML');

  const res = useMemo(() => {
    const z = normal(mulberry32(800 + seed));
    const y: number[] = [];
    const g: number[] = [];
    for (let j = 0; j < 40; j++) {
      const u = z();
      const e = Array.from({ length: N_TRIALS }, () => z());
      if (j >= J) continue;
      e.forEach((v) => {
        y.push(MU + tau * u + SIGMA * v);
        g.push(j);
      });
    }
    const groups = groupStats(y, g);
    const REML = method === 'REML';
    // Profile over σ on a fine τ grid.
    const taus = Array.from({ length: 301 }, (_, i) => (i / 300) * TAU_MAX);
    const prof = taus.map((t) => profileSigma(groups, t, REML, 5, 400));
    let best = 0;
    prof.forEach((p, i) => {
      if (p.logLik > prof[best].logLik) best = i;
    });
    // Refine the maximum between the neighbouring grid points (golden section on τ).
    let a = taus[Math.max(0, best - 1)];
    let b = taus[Math.min(taus.length - 1, best + 1)];
    for (let it = 0; it < 60; it++) {
      const c = a + (b - a) / 3;
      const d = b - (b - a) / 3;
      if (profileSigma(groups, c, REML, 5, 400).logLik >= profileSigma(groups, d, REML, 5, 400).logLik) b = d;
      else a = c;
    }
    const tauHat = (a + b) / 2;
    const top = profileSigma(groups, tauHat, REML, 5, 400);
    const rel = prof.map((p) => p.logLik - top.logLik);
    // 95% profile interval: where the profile is within 1.92 of its maximum.
    const inside = rel.map((r) => r >= -CUT);
    let lo = NaN;
    let hi = NaN;
    for (let i = 0; i < taus.length; i++) {
      if (!inside[i]) continue;
      if (Number.isNaN(lo)) lo = i === 0 ? 0 : taus[i - 1] + ((taus[i] - taus[i - 1]) * (-CUT - rel[i - 1])) / (rel[i] - rel[i - 1]);
      hi = i === taus.length - 1 ? Infinity : taus[i] + ((taus[i + 1] - taus[i]) * (rel[i] + CUT)) / (rel[i] - rel[i + 1]);
    }
    // Surface on a grid.
    const nt = 60;
    const ns = 40;
    const cells: { t: number; s: number; r: number }[] = [];
    for (let i = 0; i < nt; i++) {
      for (let k = 0; k < ns; k++) {
        const t = ((i + 0.5) / nt) * TAU_MAX;
        const s = S_LO + ((k + 0.5) / ns) * (S_HI - S_LO);
        cells.push({ t, s, r: Math.exp(onewayLogLik(groups, t, s, REML) - top.logLik) });
      }
    }
    return { taus, prof, rel, tauHat, sigmaHat: top.sigma, logLik: top.logLik, lo, hi, cells, nt, ns };
  }, [J, tau, seed, method]);

  const W = 640;
  const H1 = 280;
  const m = { top: 12, right: 16, bottom: 40, left: 56 };
  const sx = linearScale([0, TAU_MAX], [m.left, W - m.right]);
  const sy1 = linearScale([S_LO, S_HI], [H1 - m.bottom, m.top]);
  const cw = (W - m.left - m.right) / res.nt;
  const ch = (H1 - m.top - m.bottom) / res.ns;
  const ridge = res.taus
    .map((t, i) => [t, res.prof[i].sigma] as const)
    .filter(([, s]) => s >= S_LO && s <= S_HI)
    .map(([t, s], i) => `${i ? 'L' : 'M'}${sx(t).toFixed(1)},${sy1(s).toFixed(1)}`)
    .join('');

  const H2 = 220;
  const YMIN = -6;
  const sy2 = linearScale([YMIN, 0.3], [H2 - m.bottom, m.top]);
  // Stop the curve where it leaves the plotted range, rather than drawing it along the bottom edge.
  const profPath = res.taus
    .map((t, i) => [t, res.rel[i]] as const)
    .filter(([, r]) => r >= YMIN)
    .map(([t, r], i) => `${i ? 'L' : 'M'}${sx(t).toFixed(1)},${sy2(r).toFixed(1)}`)
    .join('');
  const hiShown = Math.min(TAU_MAX, res.hi);
  const fmtCi = (v: number) => (v === Infinity ? `above ${TAU_MAX}` : v.toFixed(1));
  const atZero = res.tauHat < 0.05;

  return (
    <div>
      <Segmented
        label="Likelihood"
        options={[
          { value: 'REML', label: 'REML' },
          { value: 'ML', label: 'ML' },
        ]}
        value={method}
        onChange={setMethod}
      />
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H1}`} role="img" aria-label="Relative likelihood of each combination of between-participant SD and residual SD">
        {res.cells.map((c, i) => (
          <rect key={i} x={sx(c.t) - cw / 2} y={sy1(c.s) - ch / 2} width={cw + 0.4} height={ch + 0.4} fill="var(--accent)" opacity={0.92 * c.r} />
        ))}
        {niceTicks(0, TAU_MAX, 6).map((v) => (
          <g key={`x${v}`}>
            <line x1={sx(v)} x2={sx(v)} y1={m.top} y2={H1 - m.bottom} className="grid" opacity={0.5} />
            <text x={sx(v)} y={H1 - m.bottom + 16} className="tick" textAnchor="middle">
              {v}
            </text>
          </g>
        ))}
        {niceTicks(S_LO, S_HI, 4).map((v) => (
          <g key={`y${v}`}>
            <line x1={m.left} x2={W - m.right} y1={sy1(v)} y2={sy1(v)} className="grid" opacity={0.5} />
            <text x={m.left - 6} y={sy1(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        <path d={ridge} fill="none" stroke="var(--text-muted)" strokeWidth={1.2} strokeDasharray="4 3" />
        <path d={`M${sx(tau)} ${sy1(SIGMA) - 6}l-5 9h10z`} fill="var(--c-decide)" stroke="var(--bg-elev)" strokeWidth={1} />
        <path
          d={`M${sx(res.tauHat) - 6} ${sy1(res.sigmaHat)}h12M${sx(res.tauHat)} ${sy1(res.sigmaHat) - 6}v12`}
          stroke="var(--text)"
          strokeWidth={2.2}
        />
        <text x={(m.left + W - m.right) / 2} y={H1 - 6} className="label" textAnchor="middle">
          Between-participant SD τ (ms)
        </text>
        <text transform={`translate(16 ${(m.top + H1 - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Residual SD σ (ms)
        </text>
      </svg>
      <div className="demo-readout">
        <span>darker = more likely (relative to the maximum)</span>
        <span>+ maximum</span>
        <span style={{ color: 'var(--c-decide)' }}>▲ true values</span>
        <span>┄ best σ for each τ (the profile)</span>
      </div>

      <svg className="demo-plot" viewBox={`0 0 ${W} ${H2}`} role="img" aria-label="Profile log-likelihood of the between-participant SD" style={{ marginTop: '0.5rem' }}>
        {Number.isFinite(res.lo) && (
          <rect x={sx(res.lo)} y={m.top} width={Math.max(0, sx(hiShown) - sx(res.lo))} height={H2 - m.top - m.bottom} fill="var(--accent)" opacity={0.1} />
        )}
        {[0, -2, -4, -6].map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy2(v)} y2={sy2(v)} className="grid" />
            <text x={m.left - 6} y={sy2(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {niceTicks(0, TAU_MAX, 6).map((v) => (
          <text key={v} x={sx(v)} y={H2 - m.bottom + 16} className="tick" textAnchor="middle">
            {v}
          </text>
        ))}
        <line x1={m.left} x2={W - m.right} y1={sy2(-CUT)} y2={sy2(-CUT)} stroke="var(--text-muted)" strokeDasharray="5 3" />
        <text x={W - m.right - 4} y={sy2(-CUT) - 5} className="tick" textAnchor="end">
          −1.92: edge of the 95% interval
        </text>
        <line x1={sx(tau)} x2={sx(tau)} y1={m.top} y2={H2 - m.bottom} stroke="var(--c-decide)" strokeWidth={1.2} strokeDasharray="2 3" />
        <path d={profPath} fill="none" stroke="var(--accent)" strokeWidth={2} />
        <text x={(m.left + W - m.right) / 2} y={H2 - 6} className="label" textAnchor="middle">
          Between-participant SD τ (ms)
        </text>
        <text transform={`translate(16 ${(m.top + H2 - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          log L − max log L
        </text>
      </svg>
      <div className="demo-readout">
        <span>
          {method} estimates: τ <b>{res.tauHat.toFixed(1)}</b> ms (true {tau}), σ <b>{res.sigmaHat.toFixed(1)}</b> ms (true {SIGMA})
          {atZero ? ' · maximum on the boundary τ = 0 (a singular fit)' : ''}
        </span>
        <span>
          95% profile-likelihood interval for τ (shaded): <b>{fmtCi(res.lo)}</b> to <b>{fmtCi(res.hi)}</b> ms
        </span>
        <span style={{ color: 'var(--c-decide)' }}>┊ true τ</span>
        <span>
          {method === 'REML' ? 'REML log-likelihood' : 'log-likelihood'} at the maximum <b>{res.logLik.toFixed(2)}</b>
        </span>
      </div>
      <div className="demo-controls">
        <Slider label="Participants" min={4} max={40} step={1} value={J} onChange={setJ} />
        <Slider label="True between-participant SD (τ)" unit="ms" min={0} max={100} step={5} value={tau} onChange={setTau} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of participants
        </button>
      </div>
    </div>
  );
}
