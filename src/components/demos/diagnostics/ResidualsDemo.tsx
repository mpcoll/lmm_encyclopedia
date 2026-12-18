import { useMemo, useState } from 'react';
import { Checkbox, Segmented } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { mulberry32, normal } from '../../../lib/lmm/random';
import { lmmResiduals, lowess, marginalFitted, qqNormal, sd } from '../../../lib/lmm/diagnostics';
import { Scatter, extent, qqLine } from './plots';

/**
 * Residual plots of a model fitted live, with switches that inject one misspecification at a time (or several), so
 * the reader learns the pattern each one leaves: a curve against the predictor, a wider spread in one condition, a
 * bent QQ plot, tilted lines in per-participant panels.
 */
const S = 20;
const LEVELS = [-1, -0.6, -0.2, 0.2, 0.6, 1];
const REPS = 2; // trials per intensity × condition cell
const MEAN_X2 = LEVELS.reduce((a, x) => a + x * x, 0) / LEVELS.length;

interface Flags {
  curve: boolean;
  hetero: boolean;
  skew: boolean;
  omitSlope: boolean;
}

function simulate(flags: Flags, seed: number) {
  const rand = mulberry32(5000 + seed);
  const z = normal(rand);
  const y: number[] = [];
  const x: number[] = [];
  const c: number[] = [];
  const subj: string[] = [];
  for (let j = 0; j < S; j++) {
    const u0 = 50 * z();
    const u1 = 30 * z();
    for (const xv of LEVELS)
      for (const cv of [-0.5, 0.5])
        for (let r = 0; r < REPS; r++) {
          const sigma = flags.hetero ? (cv > 0 ? 80 : 32) : 60;
          const e = flags.skew ? sigma * (-Math.log(1 - rand()) - 1) : sigma * z();
          const curve = flags.curve ? 100 * (xv * xv - MEAN_X2) : 0;
          y.push(500 + u0 + (40 + u1) * xv + 30 * cv + curve + e);
          x.push(xv);
          c.push(cv);
          subj.push(`p${String(j + 1).padStart(2, '0')}`);
        }
  }
  return { y, x, c, subj };
}

const jitter = (i: number) => ((Math.sin(i * 12.9898) * 43758.5453) % 1) * 0.22;

export default function ResidualsDemo() {
  const [flags, setFlags] = useState<Flags>({ curve: false, hetero: false, skew: false, omitSlope: false });
  const [type, setType] = useState<'conditional' | 'marginal'>('conditional');
  const [seed, setSeed] = useState(1);
  const set = (k: keyof Flags) => (v: boolean) => setFlags((f) => ({ ...f, [k]: v }));

  const res = useMemo(() => {
    const data = simulate(flags, seed);
    const formula = flags.omitSlope ? 'y ~ x + c + (1 | subj)' : 'y ~ x + c + (1 + x | subj)';
    const fit = lmer(formula, data);
    const r = lmmResiduals(fit, type);
    const fitted = type === 'conditional' ? fit.fitted : marginalFitted(fit);
    const smooth = lowess(fitted, r, 2 / 3, 0);
    const byX = LEVELS.map((lv) => {
      const v = r.filter((_, i) => data.x[i] === lv);
      return v.reduce((a, b) => a + b, 0) / v.length;
    });
    const qq = qqNormal(r);
    const idx = (cond: number) => data.c.flatMap((v, i) => (v === cond ? [i] : []));
    const A = idx(-0.5);
    const B = idx(0.5);
    return { data, fit, formula, r, fitted, smooth, byX, qq, A, B, sdA: sd(A.map((i) => r[i])), sdB: sd(B.map((i) => r[i])) };
  }, [flags, type, seed]);

  const { data, r, fitted, A, B } = res;
  const yd = extent(r);
  const lim = Math.max(Math.abs(yd[0]), Math.abs(yd[1])) * 1.05;
  const rDomain: [number, number] = [-lim, lim];
  const colA = 'var(--accent)';
  const colB = 'var(--c-pitfall)';
  const panels = Array.from({ length: 8 }, (_, k) => `p${String(k + 1).padStart(2, '0')}`);
  const ql = qqLine(res.qq.sample);
  const byCond = (vals: (i: number) => number) => [
    { x: A.map(vals), y: A.map((i) => r[i]), color: colA },
    { x: B.map(vals), y: B.map((i) => r[i]), color: colB, shape: 'ring' as const },
  ];

  return (
    <div>
      <div className="demo-controls">
        <div>
          <div className="demo-sub">What is wrong with the model</div>
          <Checkbox label="True effect of intensity is curved" checked={flags.curve} onChange={set('curve')} />
          <Checkbox label="Noise larger in condition B" checked={flags.hetero} onChange={set('hetero')} />
          <Checkbox label="Skewed noise" checked={flags.skew} onChange={set('skew')} />
          <Checkbox label="Model leaves out the participant slope" checked={flags.omitSlope} onChange={set('omitSlope')} />
        </div>
        <Segmented
          label="Residuals"
          options={[
            { value: 'conditional', label: 'Conditional: fixed + random effects' },
            { value: 'marginal', label: 'Marginal: fixed effects only' },
          ]}
          value={type}
          onChange={setType}
        />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.4rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample
        </button>
      </div>
      <p className="demo-note">
        Fitted model: <code>{res.formula}</code>
      </p>
      <div className="demo-pair">
        <div>
          <p className="demo-panel-title">Residuals vs fitted values</p>
          <Scatter
            series={byCond((i) => fitted[i])}
            lines={[{ x: res.smooth.x, y: res.smooth.y, color: 'var(--text)', width: 2 }]}
            hline={0}
            yDomain={rDomain}
            xLabel="Fitted value (ms)"
            yLabel="Residual (ms)"
          />
        </div>
        <div>
          <p className="demo-panel-title">Residuals vs the predictor (intensity)</p>
          <Scatter
            series={byCond((i) => data.x[i] + jitter(i) * 0.3 + (data.c[i] > 0 ? 0.035 : -0.035))}
            lines={[{ x: LEVELS, y: res.byX, color: 'var(--text)', width: 2 }]}
            hline={0}
            xDomain={[-1.2, 1.2]}
            yDomain={rDomain}
            xLabel="Stimulus intensity"
            yLabel="Residual (ms)"
          />
        </div>
        <div>
          <p className="demo-panel-title">Residuals by condition</p>
          <Scatter
            series={byCond((i) => (data.c[i] > 0 ? 1 : 0) + jitter(i))}
            hline={0}
            xDomain={[-0.55, 1.45]}
            xTicks={[
              { v: 0, label: 'A' },
              { v: 1, label: 'B' },
            ]}
            yDomain={rDomain}
            xLabel="Condition"
            yLabel="Residual (ms)"
          >
            {(sx, sy) => (
              <g>
                {[
                  { k: 0, s: res.sdA },
                  { k: 1, s: res.sdB },
                ].map(({ k, s }) => (
                  <g key={k}>
                    <line x1={sx(k - 0.36)} x2={sx(k - 0.36)} y1={sy(-s)} y2={sy(s)} stroke="var(--text)" strokeWidth={2} />
                    <text x={sx(k)} y={sy(rDomain[0]) - 6} className="tick" textAnchor="middle" style={{ fill: 'var(--text)' }}>
                      SD {s.toFixed(0)}
                    </text>
                  </g>
                ))}
              </g>
            )}
          </Scatter>
        </div>
        <div>
          <p className="demo-panel-title">Normal QQ plot of the residuals</p>
          <Scatter
            series={[{ x: res.qq.theoretical, y: res.qq.sample, color: 'var(--accent)' }]}
            abline={ql}
            yDomain={rDomain}
            xLabel="Normal quantile"
            yLabel="Residual (ms)"
          />
        </div>
      </div>
      <p className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Residuals vs intensity, first 8 participants
      </p>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', gap: '0.1rem' }}>
        {panels.map((p) => {
          const rows = data.subj.flatMap((s, i) => (s === p ? [i] : []));
          const xs = rows.map((i) => data.x[i]);
          const rs = rows.map((i) => r[i]);
          const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
          const my = rs.reduce((a, b) => a + b, 0) / rs.length;
          const slope = xs.reduce((a, x, i) => a + (x - mx) * (rs[i] - my), 0) / xs.reduce((a, x) => a + (x - mx) ** 2, 0);
          return (
            <Scatter
              key={p}
              compact
              title={p}
              width={170}
              height={140}
              series={[{ x: xs, y: rs, color: 'var(--accent)', r: 1.8 }]}
              lines={[{ x: [-1, 1], y: [my - slope * (1 + mx), my + slope * (1 - mx)], color: 'var(--text)', width: 1.4 }]}
              hline={0}
              xDomain={[-1.15, 1.15]}
              yDomain={rDomain}
              xLabel="Intensity"
              yLabel="Residual"
              ariaLabel={`Residuals against intensity for participant ${p}`}
            />
          );
        })}
      </div>
      <p className="demo-note">
        Each panel: x is stimulus intensity (−1 to 1), y the residual (ms, same scale as above); the line is a least-squares
        fit within the panel.
      </p>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: colA }}>condition A (filled)</span>
        <span style={{ ['--sw' as string]: colB }}>condition B (open)</span>
        <span style={{ ['--sw' as string]: 'var(--text)' }}>
          lowess smoother (residuals vs fitted); mean residual per intensity; ±1 residual SD (condition panel)
        </span>
      </div>
      <div className="demo-readout">
        <span>
          Residual SD in A <b>{res.sdA.toFixed(1)}</b> ms, in B <b>{res.sdB.toFixed(1)}</b> ms (ratio <b>{(res.sdB / res.sdA).toFixed(2)}</b>)
        </span>
        <span>
          Estimated σ <b>{res.fit.sigma.toFixed(1)}</b> ms; participant intercept SD <b>{res.fit.varcorr[0].sd[0].toFixed(1)}</b> ms
        </span>
      </div>
    </div>
  );
}
