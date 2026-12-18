import { useMemo, useState } from 'react';
import { Slider, niceTicks, linearScale, fmt } from '../ui';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * How fast pseudoreplication inflates false positives. Two groups of animals (a between-animal treatment, no true
 * effect), several cells measured per animal. For each number of cells per animal, many experiments are simulated and
 * analysed twice: a t test that treats every cell as independent, and a t test on the animal means.
 *
 * Simulation shortcut (exact, not an approximation): both tests depend on the data only through the animal means and
 * the pooled within-animal sum of squares. Animal means are N(0, τ² + σ²/m); the within-animal sum of squares is
 * σ² χ² with (animals)(m − 1) df, independent of the means. So each experiment costs a few draws, whatever m is.
 */
const M_GRID = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100];
const REF_ICCS = [0.01, 0.05, 0.2, 0.5];
const NSIM = 4000;
const SIGMA_TOTAL = 1; // results do not depend on the scale

/** Gamma(shape, 1) by Marsaglia and Tsang (shape ≥ 1). */
function gamma(shape: number, z: () => number, u: () => number): number {
  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x: number;
    let v: number;
    do {
      x = z();
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const uu = u();
    if (uu < 1 - 0.0331 * x ** 4) return d * v;
    if (Math.log(uu) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

/** Two-sided p < .05 for a t statistic, with large-df normal shortcut for speed; df is always ≥ 4 here. */
const T_CRIT: Record<number, number> = {};
function tCrit(df: number): number {
  if (T_CRIT[df]) return T_CRIT[df];
  // Cornish–Fisher expansion of the t quantile around the normal one (accurate to ~1e-4 for df ≥ 4).
  const zq = 1.959963984540054;
  const g1 = (zq ** 3 + zq) / 4;
  const g2 = (5 * zq ** 5 + 16 * zq ** 3 + 3 * zq) / 96;
  const g3 = (3 * zq ** 7 + 19 * zq ** 5 + 17 * zq ** 3 - 15 * zq) / 384;
  const g4 = (79 * zq ** 9 + 776 * zq ** 7 + 1482 * zq ** 5 - 1920 * zq ** 3 - 945 * zq) / 92160;
  const q = zq + g1 / df + g2 / df ** 2 + g3 / df ** 3 + g4 / df ** 4;
  T_CRIT[df] = q;
  return q;
}

/** False-positive rates of the cell-level and the animal-level t test. */
function rates(nPerGroup: number, m: number, icc: number, seed: number): { naive: number; agg: number } {
  const rand = mulberry32(seed);
  const z = normal(rand);
  const tau2 = icc * SIGMA_TOTAL;
  const sig2 = (1 - icc) * SIGMA_TOTAL;
  const sdMean = Math.sqrt(tau2 + sig2 / m);
  const k = 2 * nPerGroup;
  const dfWithin = k * (m - 1);
  const dfNaive = k * m - 2;
  const dfAgg = k - 2;
  const cNaive = tCrit(dfNaive);
  const cAgg = tCrit(dfAgg);
  let naive = 0;
  let agg = 0;
  const means = new Float64Array(k);
  for (let r = 0; r < NSIM; r++) {
    for (let j = 0; j < k; j++) means[j] = sdMean * z();
    let mA = 0;
    let mB = 0;
    for (let j = 0; j < nPerGroup; j++) {
      mA += means[j];
      mB += means[nPerGroup + j];
    }
    mA /= nPerGroup;
    mB /= nPerGroup;
    let ssBetween = 0; // sum over animals of (animal mean − group mean)²
    for (let j = 0; j < nPerGroup; j++) {
      ssBetween += (means[j] - mA) ** 2 + (means[nPerGroup + j] - mB) ** 2;
    }
    const diff = mB - mA;
    // Animal-level t test (pooled variance of the animal means).
    const s2Agg = ssBetween / dfAgg;
    if (Math.abs(diff) / Math.sqrt(s2Agg * (2 / nPerGroup)) > cAgg) agg++;
    // Cell-level t test: pooled variance of all cells around their group mean.
    const ssWithin = dfWithin > 0 ? sig2 * 2 * gamma(dfWithin / 2, z, rand) : 0;
    const s2Naive = (ssWithin + m * ssBetween) / dfNaive;
    if (Math.abs(diff) / Math.sqrt(s2Naive * (2 / (nPerGroup * m))) > cNaive) naive++;
  }
  return { naive: naive / NSIM, agg: agg / NSIM };
}

export default function PseudoreplicationDemo() {
  const [nPerGroup, setN] = useState(6);
  const [icc, setIcc] = useState(0.1);
  const [mIndex, setMIndex] = useState(6);
  const m = M_GRID[mIndex];

  const curves = useMemo(() => {
    const iccs = [...REF_ICCS.filter((v) => Math.abs(v - icc) > 1e-9), icc];
    return iccs.map((v, j) => ({
      icc: v,
      selected: j === iccs.length - 1,
      pts: M_GRID.map((mm, k) => rates(nPerGroup, mm, v, 7919 * (k + 1) + Math.round(v * 1000) + 31 * nPerGroup)),
    }));
  }, [nPerGroup, icc]);

  const sel = curves[curves.length - 1];
  const here = sel.pts[mIndex];
  const de = 1 + (m - 1) * icc;

  const W = 640;
  const H = 320;
  const mg = { top: 16, right: 74, bottom: 44, left: 56 };
  const lx = (v: number) => Math.log10(v);
  const sx = linearScale([lx(1), lx(100)], [mg.left, W - mg.right]);
  const ymax = Math.max(0.3, Math.ceil(Math.max(...curves.flatMap((c) => c.pts.map((p) => p.naive))) * 10 + 0.5) / 10);
  const sy = linearScale([0, ymax], [H - mg.bottom, mg.top]);
  const yt = niceTicks(0, ymax, 5);
  const path = (pts: number[]) => pts.map((p, k) => `${k ? 'L' : 'M'}${sx(lx(M_GRID[k])).toFixed(1)},${sy(p).toFixed(1)}`).join('');
  // Direct labels at the right end, nudged apart so they do not overlap.
  const labels = curves
    .map((c) => ({ c, y: sy(c.pts[c.pts.length - 1].naive) }))
    .sort((a, b) => a.y - b.y);
  for (let i = 1; i < labels.length; i++) if (labels[i].y - labels[i - 1].y < 13) labels[i].y = labels[i - 1].y + 13;

  return (
    <div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="False-positive rate of a t test on cells against the number of cells per animal, for several ICCs">
        {yt.map((v) => (
          <g key={v}>
            <line x1={mg.left} x2={W - mg.right} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={mg.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {Math.round(v * 100)}%
            </text>
          </g>
        ))}
        {[1, 2, 5, 10, 20, 50, 100].map((v) => (
          <text key={v} x={sx(lx(v))} y={H - mg.bottom + 16} className="tick" textAnchor="middle">
            {v}
          </text>
        ))}
        <line x1={mg.left} x2={W - mg.right} y1={sy(0.05)} y2={sy(0.05)} stroke="var(--c-decide)" strokeDasharray="4 3" strokeWidth={1.3} />
        {curves.map((c) => (
          <path
            key={c.icc}
            d={path(c.pts.map((p) => p.naive))}
            fill="none"
            stroke={c.selected ? 'var(--c-pitfall)' : 'var(--text-muted)'}
            strokeWidth={c.selected ? 2.4 : 1.1}
            opacity={c.selected ? 1 : 0.6}
          />
        ))}
        <path d={path(sel.pts.map((p) => p.agg))} fill="none" stroke="var(--c-choose)" strokeWidth={2} strokeDasharray="6 3" />
        {labels.map(({ c, y }) => (
          <text key={c.icc} x={W - mg.right + 6} y={y + 4} className="tick" style={c.selected ? { fill: 'var(--text)', fontWeight: 600 } : undefined}>
            ICC {c.icc < 0.1 ? c.icc.toFixed(2) : String(Math.round(c.icc * 100) / 100)}
          </text>
        ))}
        <line x1={sx(lx(m))} x2={sx(lx(m))} y1={mg.top} y2={H - mg.bottom} stroke="var(--text-muted)" strokeDasharray="2 3" />
        <circle cx={sx(lx(m))} cy={sy(here.naive)} r={5} fill="var(--c-pitfall)" stroke="var(--bg-elev)" strokeWidth={1.5} />
        <circle cx={sx(lx(m))} cy={sy(here.agg)} r={4.5} fill="var(--c-choose)" stroke="var(--bg-elev)" strokeWidth={1.5} />
        <text x={(mg.left + W - mg.right) / 2} y={H - 6} className="label" textAnchor="middle">
          Cells measured per animal (log scale)
        </text>
        <text transform={`translate(14 ${(mg.top + H - mg.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          False-positive rate
        </text>
      </svg>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>t test on cells, selected ICC (thin grey lines: other ICCs)</span>
        <span style={{ ['--sw' as string]: 'var(--c-choose)' }}>t test on animal means (dashed)</span>
        <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>nominal 5%</span>
      </div>
      <div className="demo-controls">
        <Slider label="ICC (similarity of cells within an animal)" value={icc} min={0} max={0.6} step={0.01} format={(v) => v.toFixed(2)} onChange={setIcc} />
        <Slider label="Cells per animal" value={mIndex} min={0} max={M_GRID.length - 1} step={1} format={(k) => String(M_GRID[k])} onChange={setMIndex} />
        <Slider label="Animals per group" value={nPerGroup} min={3} max={20} step={1} onChange={setN} />
      </div>
      <div className="demo-readout">
        <span>
          Analysed as <b>{2 * nPerGroup * m}</b> independent cells; really <b>{2 * nPerGroup}</b> animals
        </span>
        <span>
          Design effect: <b>{fmt(de, 2)}</b>
        </span>
        <span>
          False positives: t test on cells <b>{(100 * here.naive).toFixed(1)}%</b>, on animal means <b>{(100 * here.agg).toFixed(1)}%</b>
        </span>
      </div>
    </div>
  );
}
