import { useMemo, useState } from 'react';
import { Checkbox, Segmented, Slider, linearScale, niceTicks } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { mulberry32, normal } from '../../../lib/lmm/random';
import { condVarRanef, qqNormal, sd } from '../../../lib/lmm/diagnostics';
import { Scatter, r1 } from './plots';

/**
 * Checking the random effects: a caterpillar plot of the conditional modes with ±1.96 conditional SDs, and a normal QQ
 * plot of the conditional modes beside the true effects. The true participant effects come from a normal, a
 * two-subgroup, a skewed distribution, or a normal with one extreme participant; the model always assumes a normal.
 */
const K = 30;
const TAU = 50;
const SIGMA = 100;

type Shape = 'normal' | 'bimodal' | 'skewed' | 'outlier';

function trueEffects(shape: Shape, seed: number): number[] {
  const rand = mulberry32(900 + seed);
  const z = normal(rand);
  return Array.from({ length: K }, (_, j) => {
    if (shape === 'bimodal') return TAU * ((j % 2 === 0 ? -0.9 : 0.9) + 0.44 * z()); // SD of the mixture ≈ 1
    if (shape === 'skewed') return TAU * (-Math.log(1 - rand()) - 1);
    if (shape === 'outlier' && j === 0) return 4 * TAU;
    return TAU * z();
  });
}

export default function RanefDiagnosticsDemo() {
  const [shape, setShape] = useState<Shape>('bimodal');
  const [n, setN] = useState(10);
  const [seed, setSeed] = useState(1);
  const [showTruth, setShowTruth] = useState(true);

  const res = useMemo(() => {
    const truth = trueEffects(shape, seed);
    const z = normal(mulberry32(31 + seed * 7));
    const y: number[] = [];
    const g: string[] = [];
    for (let j = 0; j < K; j++)
      for (let i = 0; i < n; i++) {
        y.push(500 + truth[j] + SIGMA * z());
        g.push(`p${String(j + 1).padStart(2, '0')}`);
      }
    const fit = lmer('y ~ 1 + (1 | g)', { y, g });
    const [cv] = condVarRanef(fit);
    const blup = cv.values.map((v) => v[0]);
    const csd = cv.condVar.map((V) => Math.sqrt(V[0][0]));
    // Truth centred on the estimated intercept, so both are deviations from the same reference.
    const truthDev = truth.map((t) => t + 500 - fit.beta[0]);
    const order = blup.map((_, j) => j).sort((a, b) => blup[a] - blup[b]);
    return { fit, blup, csd, truthDev, order, qqB: qqNormal(blup), qqT: qqNormal(truthDev), tauHat: fit.varcorr[0].sd[0] };
  }, [shape, n, seed]);

  const all = [...res.truthDev, ...res.blup.map((b, j) => b + 1.96 * res.csd[j]), ...res.blup.map((b, j) => b - 1.96 * res.csd[j])];
  const lim = Math.max(...all.map(Math.abs)) * 1.05;
  const W = 680;
  const H = 300;
  const m = { top: 12, right: 14, bottom: 42, left: 56 };
  const sx = (rank: number) => r1(m.left + ((W - m.left - m.right) * (rank + 0.5)) / K);
  const syRaw = linearScale([-lim, lim], [H - m.bottom, m.top]);
  const sy = (v: number) => r1(syRaw(v));

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="True distribution of participant effects"
          options={[
            { value: 'normal', label: 'Normal' },
            { value: 'bimodal', label: 'Two subgroups' },
            { value: 'skewed', label: 'Skewed' },
            { value: 'outlier', label: 'One extreme participant' },
          ]}
          value={shape}
          onChange={setShape}
        />
        <Slider label="Trials per participant" value={n} min={2} max={100} step={2} onChange={setN} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.4rem', display: 'flex', gap: '1rem', alignItems: 'center', flexWrap: 'wrap' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sample of participants
        </button>
        <Checkbox label="Show the true effects" checked={showTruth} onChange={setShowTruth} />
      </div>
      <p className="demo-panel-title" style={{ marginTop: '0.6rem' }}>
        Caterpillar plot: conditional modes ± 1.96 conditional SD, sorted
      </p>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Conditional modes of 30 participants, sorted, with intervals">
        {niceTicks(-lim, lim, 6).map((v) => (
          <g key={v}>
            <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className={v === 0 ? 'axis' : 'grid'} />
            <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {res.order.map((j, rank) => {
          const x = sx(rank);
          const h = 1.96 * res.csd[j];
          return (
            <g key={j}>
              <line x1={x} x2={x} y1={sy(res.blup[j] - h)} y2={sy(res.blup[j] + h)} stroke="var(--accent)" strokeWidth={1.4} />
              <circle cx={x} cy={sy(res.blup[j])} r={3.3} fill="var(--accent)" />
              {showTruth && <path d={`M${x - 3.5},${sy(res.truthDev[j]) - 3.5} l7,7 m0,-7 l-7,7`} stroke="var(--text)" strokeWidth={1.4} />}
            </g>
          );
        })}
        <text x={(m.left + W - m.right) / 2} y={H - 12} className="label" textAnchor="middle">
          Participants, sorted by conditional mode
        </text>
        <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Intercept deviation (ms)
        </text>
      </svg>
      <div className="demo-pair">
        <div>
          <p className="demo-panel-title">Normal QQ plot of the conditional modes</p>
          <Scatter
            series={[{ x: res.qqB.theoretical, y: res.qqB.sample, color: 'var(--accent)', r: 3.2, opacity: 0.8 }]}
            abline={{ a: 0, b: res.tauHat }}
            yDomain={[-lim, lim]}
            xLabel="Normal quantile"
            yLabel="Conditional mode (ms)"
          />
        </div>
        <div>
          <p className="demo-panel-title">Normal QQ plot of the true effects</p>
          {showTruth ? (
            <Scatter
              series={[{ x: res.qqT.theoretical, y: res.qqT.sample, color: 'var(--text)', r: 3, opacity: 0.6 }]}
              abline={{ a: 0, b: TAU }}
              yDomain={[-lim, lim]}
              xLabel="Normal quantile"
              yLabel="True effect (ms)"
            />
          ) : (
            <p className="demo-note">Hidden: in real data you see only the left panel.</p>
          )}
        </div>
      </div>
      <p className="demo-note">Dashed lines: a normal distribution with the estimated SD (left) and with the true SD of 50 ms (right).</p>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>conditional mode (BLUP) ± 1.96 conditional SD</span>
        {showTruth && <span style={{ ['--sw' as string]: 'var(--text)' }}>cross: true participant effect</span>}
      </div>
      <div className="demo-readout">
        <span>
          Estimated between-participant SD <b>{res.tauHat.toFixed(1)}</b> ms
        </span>
        <span>
          SD of the conditional modes <b>{sd(res.blup).toFixed(1)}</b> ms
        </span>
        <span>
          SD of the true effects <b>{sd(res.truthDev).toFixed(1)}</b> ms
        </span>
        <span>
          Typical conditional SD <b>{(res.csd.reduce((a, b) => a + b, 0) / K).toFixed(1)}</b> ms
        </span>
      </div>
    </div>
  );
}
