import { useMemo, useState, type CSSProperties } from 'react';
import { Slider, Segmented, LinePlot, linearScale, niceTicks } from '../ui';
import { lmer, type LmerFit } from '../../../lib/lmm/fit';
import { mulberry32, normal } from '../../../lib/lmm/random';
import { nsBasis, nsKnots, polyBasis } from '../../../lib/lmm/splines';

/**
 * Polynomials vs natural splines for a curved practice/fatigue effect. Twelve simulated participants do 200 trials;
 * RT falls quickly over the first trials and then creeps up. For each sample, rt ~ basis(trial) + (1 | subj) is fitted
 * by ML with polynomials of degree 1-8 and natural splines with 1-8 df (the same column spaces as R's poly() and
 * splines::ns()); the plot shows the chosen fit and the AIC of all sixteen.
 */
const N_SUBJ = 12;
const N_TRIAL = 200;
const truth = (t: number) => 450 + 120 * Math.exp(-t / 25) + 0.25 * t;
const MAX_K = 8;

type Family = 'poly' | 'ns';

function simulate(seed: number) {
  const rnd = normal(mulberry32(seed));
  const rt: number[] = [];
  const trial: number[] = [];
  const subj: string[] = [];
  for (let s = 0; s < N_SUBJ; s++) {
    const u = 40 * rnd();
    for (let t = 1; t <= N_TRIAL; t++) {
      rt.push(truth(t) + u + 60 * rnd());
      trial.push(t);
      subj.push(`s${s + 1}`);
    }
  }
  return { rt, trial, subj };
}

function fitBasis(d: ReturnType<typeof simulate>, family: Family, k: number) {
  const B = family === 'poly' ? polyBasis(d.trial, k) : nsBasis(d.trial, k);
  const data: Record<string, ArrayLike<number> | string[]> = { rt: d.rt, subj: d.subj };
  B.forEach((c, j) => (data[`b${j + 1}`] = c));
  const fit: LmerFit = lmer(`rt ~ ${B.map((_, j) => `b${j + 1}`).join(' + ')} + (1 | subj)`, data, { REML: false });
  // Population curve at trials 1..200: the first participant's rows hold every trial once.
  const curve = Array.from({ length: N_TRIAL }, (_, t) => fit.beta[0] + B.reduce((s, c, j) => s + fit.beta[j + 1] * c[t], 0));
  return { AIC: fit.AIC, curve };
}

export default function NonlinearDemo() {
  const [family, setFamily] = useState<Family>('ns');
  const [k, setK] = useState(3);
  const [seed, setSeed] = useState(3);

  const d = useMemo(() => simulate(seed), [seed]);
  const res = useMemo(() => {
    const fits = { poly: [] as ReturnType<typeof fitBasis>[], ns: [] as ReturnType<typeof fitBasis>[] };
    for (let j = 1; j <= MAX_K; j++) {
      fits.poly.push(fitBasis(d, 'poly', j));
      fits.ns.push(fitBasis(d, 'ns', j));
    }
    // Means over participants in bins of 10 trials.
    const bins = Array.from({ length: N_TRIAL / 10 }, (_, b) => {
      let s = 0;
      let n = 0;
      d.rt.forEach((v, i) => {
        if (Math.floor((d.trial[i] - 1) / 10) === b) {
          s += v;
          n++;
        }
      });
      return { x: b * 10 + 5.5, y: s / n };
    });
    const minAIC = Math.min(...fits.poly.map((f) => f.AIC), ...fits.ns.map((f) => f.AIC));
    return { fits, bins, minAIC };
  }, [d]);
  const knots = useMemo(() => nsKnots(d.trial, k), [d, k]);

  const cur = res.fits[family][k - 1];
  const W = 640;
  const H = 280;
  const m = { top: 14, right: 16, bottom: 40, left: 60 };
  const sx = linearScale([0, N_TRIAL + 1], [m.left, W - m.right]);
  const ys = [...res.bins.map((b) => b.y), ...cur.curve, truth(1)];
  const lo = Math.min(...ys) - 10;
  const hi = Math.max(...ys) + 10;
  const sy = linearScale([lo, hi], [H - m.bottom, m.top]);
  const path = (f: (t: number) => number) => Array.from({ length: N_TRIAL }, (_, i) => `${i ? 'L' : 'M'}${sx(i + 1).toFixed(1)},${sy(f(i + 1)).toFixed(1)}`).join('');
  const ks = Array.from({ length: MAX_K }, (_, j) => j + 1);
  const dAIC = (f: Family) => res.fits[f].map((x) => x.AIC - res.minAIC);
  const cap = 60;

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Curve"
          options={[
            { value: 'poly', label: 'Polynomial' },
            { value: 'ns', label: 'Natural spline' },
          ]}
          value={family}
          onChange={setFamily}
        />
        <Slider label={family === 'poly' ? 'Degree' : 'Degrees of freedom'} value={k} min={1} max={MAX_K} step={1} onChange={setK} />
      </div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Mean reaction time across 200 trials with the true curve and the fitted curve">
        {niceTicks(lo, hi, 5).map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {niceTicks(0, N_TRIAL, 8).map((v) => (
          <text key={v} x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">
            {v}
          </text>
        ))}
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
          Trial
        </text>
        <text x={14} y={(m.top + H - m.bottom) / 2} className="label" textAnchor="middle" transform={`rotate(-90 14 ${(m.top + H - m.bottom) / 2})`}>
          Reaction time (ms)
        </text>
        {res.bins.map((b, i) => (
          <circle key={i} cx={sx(b.x)} cy={sy(b.y)} r={3} fill="var(--text-muted)" opacity={0.7} />
        ))}
        <path d={path(truth)} fill="none" stroke="var(--text-muted)" strokeWidth={1.5} strokeDasharray="5 4" />
        <path d={path((t) => cur.curve[t - 1])} fill="none" stroke="var(--accent)" strokeWidth={2.2} />
        {family === 'ns' &&
          knots.map((t, i) => (
            <line key={i} x1={sx(t)} x2={sx(t)} y1={H - m.bottom} y2={H - m.bottom - 8} stroke="var(--c-decide)" strokeWidth={2} />
          ))}
      </svg>
      <div className="demo-legend">
        <span style={{ '--sw': 'var(--accent)' } as CSSProperties}>fitted average curve</span>
        <span style={{ '--sw': 'var(--text-muted)' } as CSSProperties}>true curve (dashed); dots: means of 10-trial bins</span>
        {family === 'ns' && <span style={{ '--sw': 'var(--c-decide)' } as CSSProperties}>knots (ticks on the axis)</span>}
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of participants
        </button>
      </div>
      <h4>AIC of every curve (ML fits; lower is better)</h4>
      <LinePlot
        x={ks}
        series={[
          { y: dAIC('poly').map((v) => Math.min(v, cap)), label: 'polynomial', color: 'var(--c-pitfall)', dashed: true },
          { y: dAIC('ns').map((v) => Math.min(v, cap)), label: 'natural spline', color: 'var(--accent)' },
        ]}
        dots={[{ x: k, y: Math.min(cur.AIC - res.minAIC, cap), color: family === 'poly' ? 'var(--c-pitfall)' : 'var(--accent)' }]}
        xLabel="Degree or degrees of freedom (number of trial columns)"
        yLabel={`AIC − best (capped at ${cap})`}
        yDomain={[0, cap]}
        height={200}
      />
      <div className="demo-legend">
        <span style={{ '--sw': 'var(--c-pitfall)' } as CSSProperties}>polynomial (dashed)</span>
        <span style={{ '--sw': 'var(--accent)' } as CSSProperties}>natural spline (solid)</span>
      </div>
      <div className="demo-readout">
        <span>
          This fit: <b>{k + 1}</b> fixed effects, AIC <b>{cur.AIC.toFixed(1)}</b>, <b>{(cur.AIC - res.minAIC).toFixed(1)}</b> above the best of the sixteen
        </span>
      </div>
    </div>
  );
}
