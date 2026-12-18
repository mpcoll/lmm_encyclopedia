import { useMemo, useState } from 'react';
import { Segmented } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { mulberry32, normal } from '../../../lib/lmm/random';
import { quantile } from '../../../lib/lmm/diagnostics';
import { simulateResiduals } from '../../../lib/lmm/simresid';
import { Histogram, Scatter } from './plots';

/**
 * DHARMa-style scaled residuals for a linear mixed model fitted live: simulate many datasets from the fitted model,
 * place each observation among its simulated values, and look at the distribution of these ranks. Uniform if the
 * model is right; a hump or a U, a tilt, or a pattern against the predictions if it is not.
 */
const S = 20;
const T = 20;

type Truth = 'correct' | 'hetero' | 'skewed' | 'heavy';

function simulate(truth: Truth, seed: number) {
  const rand = mulberry32(777 + seed);
  const z = normal(rand);
  const y: number[] = [];
  const c: number[] = [];
  const subj: string[] = [];
  for (let j = 0; j < S; j++) {
    const u0 = 50 * z();
    for (let t = 0; t < T; t++) {
      const cv = t % 2 === 0 ? -0.5 : 0.5;
      let e: number;
      if (truth === 'hetero') e = (cv > 0 ? 130 : 50) * z();
      else if (truth === 'skewed') e = 100 * (-Math.log(1 - rand()) - 1);
      else if (truth === 'heavy') {
        const chi = z() ** 2 + z() ** 2 + z() ** 2;
        e = (100 * z()) / Math.sqrt(chi / 3) / Math.sqrt(3);
      } else e = 100 * z();
      y.push(500 + u0 + 40 * cv + e);
      c.push(cv);
      subj.push(`p${String(j + 1).padStart(2, '0')}`);
    }
  }
  return { y, c, subj };
}

export default function ScaledResidualsDemo() {
  const [truth, setTruth] = useState<Truth>('hetero');
  const [sim, setSim] = useState<'conditional' | 'unconditional'>('conditional');
  const [nsim, setNsim] = useState<'100' | '250' | '1000'>('250');
  const [seed, setSeed] = useState(1);

  const res = useMemo(() => {
    const data = simulate(truth, seed);
    const fit = lmer('y ~ c + (1 | subj)', data);
    const out = simulateResiduals(fit, Number(nsim), seed, sim === 'conditional');
    const u = out.u;
    const n = u.length;
    const sorted = [...u].sort((a, b) => a - b);
    const expected = sorted.map((_, i) => (i + 0.5) / n);
    const uA = u.filter((_, i) => data.c[i] < 0);
    const uB = u.filter((_, i) => data.c[i] > 0);
    // Scaled residuals against the rank of the model prediction (as DHARMa's plotResiduals), with binned quartiles.
    const pred = fit.fitted;
    const ord = pred.map((_, i) => i).sort((a, b) => pred[a] - pred[b]);
    const rankPred = new Array(n);
    ord.forEach((i, r) => (rankPred[i] = (r + 0.5) / n));
    const nb = 8;
    const bins = Array.from({ length: nb }, (_, b) => ord.slice(Math.floor((b * n) / nb), Math.floor(((b + 1) * n) / nb)).map((i) => u[i]));
    const mid = bins.map((_, b) => (b + 0.5) / nb);
    const q = (p: number) => bins.map((v) => quantile(v, p));
    return { u, uA, uB, sorted, expected, rankPred, mid, q25: q(0.25), q50: q(0.5), q75: q(0.75), ks: out.ks, disp: out.dispersion, data };
  }, [truth, sim, nsim, seed]);

  const fmtP = (p: number) => (p < 0.001 ? '< 0.001' : p.toFixed(3));
  const A = res.data.c.flatMap((v, i) => (v < 0 ? [i] : []));
  const B = res.data.c.flatMap((v, i) => (v > 0 ? [i] : []));

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="How the data were generated (the model is always y ~ c + (1 | subj), normal noise)"
          options={[
            { value: 'correct', label: 'As the model assumes' },
            { value: 'hetero', label: 'Noise larger in condition B' },
            { value: 'skewed', label: 'Skewed noise' },
            { value: 'heavy', label: 'Heavy-tailed noise' },
          ]}
          value={truth}
          onChange={setTruth}
        />
        <div>
          <Segmented
            label="Simulate from the fitted model"
            options={[
              { value: 'conditional', label: 'Same participants (conditional)' },
              { value: 'unconditional', label: 'New participants (unconditional)' },
            ]}
            value={sim}
            onChange={setSim}
          />
          <Segmented
            label="Simulations per observation"
            options={[
              { value: '100', label: '100' },
              { value: '250', label: '250' },
              { value: '1000', label: '1000' },
            ]}
            value={nsim}
            onChange={setNsim}
          />
        </div>
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.4rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New dataset
        </button>
      </div>
      <div className="demo-pair">
        <div>
          <p className="demo-panel-title">Scaled residuals, condition A</p>
          <Histogram values={res.uA} domain={[0, 1]} bins={10} density hline={1} yMax={2.6} xLabel="Scaled residual" />
        </div>
        <div>
          <p className="demo-panel-title">Scaled residuals, condition B</p>
          <Histogram values={res.uB} domain={[0, 1]} bins={10} density hline={1} yMax={2.6} color="var(--c-pitfall)" xLabel="Scaled residual" />
        </div>
        <div>
          <p className="demo-panel-title">Uniform QQ plot (all observations)</p>
          <Scatter
            series={[{ x: res.expected, y: res.sorted, color: 'var(--accent)', r: 1.6, opacity: 0.6 }]}
            abline={{ a: 0, b: 1 }}
            xDomain={[0, 1]}
            yDomain={[0, 1]}
            xLabel="Expected (uniform)"
            yLabel="Observed scaled residual"
          />
        </div>
        <div>
          <p className="demo-panel-title">Scaled residuals vs predicted (rank)</p>
          <Scatter
            series={[
              { x: A.map((i) => res.rankPred[i]), y: A.map((i) => res.u[i]), color: 'var(--accent)', r: 1.6, opacity: 0.4 },
              { x: B.map((i) => res.rankPred[i]), y: B.map((i) => res.u[i]), color: 'var(--c-pitfall)', r: 1.6, shape: 'ring', opacity: 0.5 },
            ]}
            lines={[
              { x: res.mid, y: res.q25, color: 'var(--text)', width: 1.6 },
              { x: res.mid, y: res.q50, color: 'var(--text)', width: 2.2 },
              { x: res.mid, y: res.q75, color: 'var(--text)', width: 1.6 },
            ]}
            xDomain={[0, 1]}
            yDomain={[0, 1]}
            xLabel="Model prediction (rank-transformed)"
            yLabel="Scaled residual"
          >
            {(sx, sy) => (
              <g>
                {[0.25, 0.5, 0.75].map((v) => (
                  <line key={v} x1={sx(0)} x2={sx(1)} y1={sy(v)} y2={sy(v)} stroke="var(--text-muted)" strokeDasharray="4 3" />
                ))}
              </g>
            )}
          </Scatter>
        </div>
      </div>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text)' }}>dashed: what a correct model gives (uniform density 1; identity; quartiles 0.25, 0.5, 0.75)</span>
        <span style={{ ['--sw' as string]: 'var(--text)' }}>solid: quartiles of the scaled residuals in 8 bins of the prediction</span>
      </div>
      <div className="demo-readout">
        <span>
          Kolmogorov–Smirnov test of uniformity: D = <b>{res.ks.D.toFixed(3)}</b>, p <b>{fmtP(res.ks.p)}</b>
        </span>
        <span>
          Dispersion (observed / simulated spread): <b>{res.disp.ratio.toFixed(2)}</b>, p <b>{fmtP(res.disp.p)}</b>
        </span>
      </div>
    </div>
  );
}
