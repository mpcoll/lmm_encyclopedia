import { useMemo, useState } from 'react';
import { Segmented } from '../ui';
import { lmer, simulate } from '../../../lib/lmm/fit';
import { mulberry32, normal } from '../../../lib/lmm/random';
import { mean, quantile, sd, skewness, splitBy } from '../../../lib/lmm/diagnostics';
import { Histogram, Scatter } from './plots';

/**
 * A predictive check for a frequentist LMM: simulate new datasets from the fitted model (lme4's simulate(), new
 * participants each time) and compare them with the observed data, as a whole distribution and through test
 * statistics chosen to target what the model might get wrong. The response times are log-normal and participants
 * differ in how variable they are; the model is a Gaussian LMM on RT or on log RT.
 */
const S = 20;
const T = 40;
const NSIM = 200;
const GRID = Array.from({ length: 121 }, (_, i) => 150 + i * 12.5); // 150 to 1650 ms

type ModelKind = 'rt' | 'log';
type Stat = 'skew' | 'sdOfSds' | 'slow' | 'min';

const statLabel: Record<Stat, string> = {
  skew: 'Skewness of all RTs',
  sdOfSds: 'SD across participants of their RT SDs (ms)',
  slow: 'Share of RTs above 1000 ms',
  min: 'Fastest RT (ms)',
};

function simulateData(seed: number) {
  const rand = mulberry32(2024 + seed);
  const z = normal(rand);
  const y: number[] = [];
  const c: number[] = [];
  const subj: string[] = [];
  for (let j = 0; j < S; j++) {
    const u0 = 0.15 * z();
    const scale = 0.28 * Math.exp(0.3 * z()); // participants differ in variability
    for (let t = 0; t < T; t++) {
      const cv = t % 2 === 0 ? -0.5 : 0.5;
      y.push(Math.exp(6.3 + u0 + 0.08 * cv + scale * z()));
      c.push(cv);
      subj.push(`p${String(j + 1).padStart(2, '0')}`);
    }
  }
  return { y, c, subj };
}

function statistic(y: ArrayLike<number>, subj: string[], s: Stat): number {
  if (s === 'skew') return skewness(y);
  if (s === 'slow') {
    let k = 0;
    for (let i = 0; i < y.length; i++) if (y[i] > 1000) k++;
    return k / y.length;
  }
  if (s === 'min') return Math.min(...Array.from(y));
  const groups = splitBy(Array.from(y), subj);
  return sd([...groups.values()].map((v) => sd(v)));
}

function kde(y: ArrayLike<number>, bw: number): number[] {
  const n = y.length;
  const k = 1 / (n * bw * Math.sqrt(2 * Math.PI));
  return GRID.map((g) => {
    let s = 0;
    for (let i = 0; i < n; i++) {
      const u = (g - y[i]) / bw;
      if (Math.abs(u) < 5) s += Math.exp(-0.5 * u * u);
    }
    return s * k;
  });
}

export default function PredictiveCheckDemo() {
  const [kind, setKind] = useState<ModelKind>('rt');
  const [stat, setStat] = useState<Stat>('skew');
  const [seed, setSeed] = useState(1);

  const base = useMemo(() => {
    const data = simulateData(seed);
    const fit = kind === 'log' ? lmer('y ~ c + (1 | subj)', { ...data, y: data.y.map(Math.log) }) : lmer('y ~ c + (1 | subj)', data);
    const back = (v: ArrayLike<number>) => (kind === 'log' ? Array.from(v, Math.exp) : Array.from(v));
    const sims = Array.from({ length: NSIM }, (_, s) => back(simulate(fit, 50000 + s)));
    const bw = 0.9 * Math.min(sd(data.y), (quantile(data.y, 0.75) - quantile(data.y, 0.25)) / 1.34) * data.y.length ** -0.2;
    return { data, fit, sims, bw, obsDens: kde(data.y, bw), simDens: sims.slice(0, 30).map((v) => kde(v, bw)) };
  }, [kind, seed]);

  const res = useMemo(() => {
    const obs = statistic(base.data.y, base.data.subj, stat);
    const simStats = base.sims.map((v) => statistic(v, base.data.subj, stat));
    const pGreater = simStats.filter((v) => v >= obs).length / simStats.length;
    return { obs, simStats, pGreater };
  }, [base, stat]);

  const lo = Math.min(res.obs, ...res.simStats);
  const hi = Math.max(res.obs, ...res.simStats);
  const padd = (hi - lo) * 0.08 || Math.abs(hi) * 0.1 || 0.1;
  const fmtStat = (v: number) => (stat === 'slow' ? `${(100 * v).toFixed(1)}%` : stat === 'skew' ? v.toFixed(2) : v.toFixed(0));
  const yMaxDens = Math.max(...base.obsDens, ...base.simDens.flat()) * 1.08;

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Fitted model"
          options={[
            { value: 'rt', label: 'Gaussian LMM on RT' },
            { value: 'log', label: 'Gaussian LMM on log RT' },
          ]}
          value={kind}
          onChange={setKind}
        />
        <Segmented
          label="Test statistic"
          options={[
            { value: 'skew', label: 'Skewness' },
            { value: 'sdOfSds', label: 'Spread of participant SDs' },
            { value: 'slow', label: 'Share > 1000 ms' },
            { value: 'min', label: 'Fastest RT' },
          ]}
          value={stat}
          onChange={setStat}
        />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.4rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New dataset
        </button>
      </div>
      <div className="demo-pair">
        <div>
          <p className="demo-panel-title">Observed RT distribution and 30 simulated datasets</p>
          <Scatter
            series={[]}
            lines={[
              ...base.simDens.map((d) => ({ x: GRID, y: d, color: 'var(--accent)', width: 0.8 })),
              { x: GRID, y: base.obsDens, color: 'var(--text)', width: 2.4 },
            ]}
            xDomain={[GRID[0], GRID[GRID.length - 1]]}
            yDomain={[0, yMaxDens]}
            xLabel="Response time (ms)"
            yLabel="Density"
            ariaLabel="Density of observed and simulated response times"
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--text)' }}>observed</span>
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>simulated from the fitted model</span>
          </div>
        </div>
        <div>
          <p className="demo-panel-title">{statLabel[stat]}: {NSIM} simulated datasets vs observed</p>
          <Histogram
            values={res.simStats}
            domain={[lo - padd, hi + padd]}
            bins={25}
            vlines={[{ x: res.obs, label: `observed ${fmtStat(res.obs)}` }]}
            xLabel={statLabel[stat]}
            yLabel="Simulated datasets"
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          Share of simulated datasets with a statistic at least as large as observed: <b>{res.pGreater.toFixed(3)}</b>
        </span>
        <span>
          Simulated mean <b>{fmtStat(mean(res.simStats))}</b>, observed <b>{fmtStat(res.obs)}</b>
        </span>
      </div>
    </div>
  );
}
