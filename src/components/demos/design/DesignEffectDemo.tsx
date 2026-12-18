import { useMemo, useState } from 'react';
import { Segmented, Slider } from '../ui';
import CurvePlot, { type Curve } from './CurvePlot';
import { designEffect, designEffectWithin } from '../../../lib/lmm/designmath';
import { mulberry32, normal } from '../../../lib/lmm/random';
import { pNormUpper } from '../../../lib/lmm/distributions';

/**
 * Design effect and effective sample size. J clusters of m observations. For a predictor that varies between
 * clusters (half of the clusters treated), Deff = 1 + (m − 1) ICC; for a ±0.5 predictor that varies within clusters
 * (half of each cluster's observations in each condition), Deff = 1 + (m − 1) ρ₁ − ρ₀, where ρ₀ is the share of the
 * total variance due to cluster intercepts and ρ₁ the share due to cluster slopes. The check simulates datasets and
 * compares the true variance of the estimate with the variance ordinary regression reports.
 */
type Mode = 'between' | 'within';
const M_GRID = Array.from({ length: 100 }, (_, k) => Math.pow(200, k / 99)); // 1 … 200, log-spaced
const NSIM = 2000;

export default function DesignEffectDemo() {
  const [mode, setMode] = useState<Mode>('between');
  const [icc, setIcc] = useState(0.1);
  const [rho1, setRho1] = useState(0.02);
  const [m, setM] = useState(20);
  const [J, setJ] = useState(30);
  const [check, setCheck] = useState<{ key: string; deff: number; fp: number } | null>(null);
  const [running, setRunning] = useState(false);

  const r1 = Math.min(rho1, 0.95 - icc);
  const deffOf = (mm: number) => (mode === 'between' ? designEffect(mm, icc) : designEffectWithin(mm, icc, r1));
  const key = JSON.stringify({ mode, icc, r1, m, J });

  const res = useMemo(() => {
    const curves: Curve[] = [
      { x: M_GRID, y: M_GRID.map((mm) => (J * mm) / deffOf(mm)), label: 'effective N', color: 'var(--accent)', width: 2.4 },
    ];
    const deff = deffOf(m);
    const limit = mode === 'between' ? (icc > 0 ? J / icc : Infinity) : r1 > 0 ? J / r1 : Infinity;
    return { curves, deff, nEff: (J * m) / deff, limit, fpOLS: 2 * pNormUpper(1.959964 / Math.sqrt(deff)) };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, icc, r1, m, J]);

  const runCheck = () => {
    setRunning(true);
    setTimeout(() => {
      const z = normal(mulberry32(1));
      const tau0 = Math.sqrt(icc);
      const tau1 = 2 * Math.sqrt(mode === 'within' ? r1 : 0);
      const sigma = Math.sqrt(1 - icc - (mode === 'within' ? r1 : 0));
      const est: number[] = [];
      let olsVar = 0;
      let rej = 0;
      const n = J * m;
      const x = new Float64Array(n);
      const y = new Float64Array(n);
      for (let r = 0; r < NSIM; r++) {
        let k = 0;
        for (let j = 0; j < J; j++) {
          const u0 = tau0 * z();
          const u1 = tau1 * z();
          for (let i = 0; i < m; i++) {
            const c = mode === 'between' ? (j % 2 ? 0.5 : -0.5) : i % 2 ? 0.5 : -0.5;
            x[k] = c;
            y[k] = u0 + u1 * c + sigma * z();
            k++;
          }
        }
        // Ordinary regression of y on x, as if all n observations were independent.
        let mx = 0;
        let my = 0;
        for (let i = 0; i < n; i++) {
          mx += x[i];
          my += y[i];
        }
        mx /= n;
        my /= n;
        let sxx = 0;
        let sxy = 0;
        for (let i = 0; i < n; i++) {
          sxx += (x[i] - mx) ** 2;
          sxy += (x[i] - mx) * (y[i] - my);
        }
        const b = sxy / sxx;
        let rss = 0;
        for (let i = 0; i < n; i++) rss += (y[i] - my - b * (x[i] - mx)) ** 2;
        const v = rss / (n - 2) / sxx;
        est.push(b);
        olsVar += v;
        if (Math.abs(b / Math.sqrt(v)) > 1.959964) rej++;
      }
      const mean = est.reduce((a, b) => a + b, 0) / NSIM;
      const vTrue = est.reduce((a, b) => a + (b - mean) ** 2, 0) / (NSIM - 1);
      setCheck({ key, deff: vTrue / (olsVar / NSIM), fp: rej / NSIM });
      setRunning(false);
    }, 20);
  };

  const yTop = Math.max(...res.curves[0].y, 10) * 1.1;
  return (
    <div>
      <Segmented
        label="The predictor you test"
        options={[
          { value: 'between', label: 'Varies between clusters (or the overall mean)' },
          { value: 'within', label: 'Varies within clusters' },
        ]}
        value={mode}
        onChange={(v) => setMode(v)}
      />
      <p className="demo-panel-title" style={{ marginTop: '0.7rem' }}>
        Effective sample size with {J} clusters
      </p>
      <CurvePlot
        ariaLabel="Effective sample size against the number of observations per cluster"
        curves={res.curves}
        xDomain={[1, 200]}
        logX
        yDomain={[0, yTop]}
        xLabel="Observations per cluster (m, log scale)"
        yLabel="Observations"
        hlines={Number.isFinite(res.limit) && res.limit < yTop ? [{ y: res.limit, label: `limit as m grows: ${Math.round(res.limit)}`, color: 'var(--text-muted)', below: true }] : []}
        markers={[{ x: m, y: res.nEff }]}
        height={270}
        labelSpace={90}
        yFormat={(v) => (v >= 1000 ? `${v / 1000}k` : String(v))}
      />
      <div className="demo-readout">
        <span>
          N = <b>{J * m}</b> observations
        </span>
        <span>
          design effect <b>{res.deff.toFixed(2)}</b>
        </span>
        <span>
          effective N = <b>{Math.round(res.nEff)}</b>
        </span>
        <span>
          regression ignoring clusters: SE off by ×<b>{Math.sqrt(res.deff).toFixed(2)}</b>, false positives ≈ <b>{(100 * res.fpOLS).toFixed(1)}%</b>
        </span>
      </div>
      <div className="demo-controls">
        <Slider label="ICC (intercept share ρ₀)" value={icc} min={0} max={0.6} step={0.01} format={(v) => v.toFixed(2)} onChange={setIcc} />
        {mode === 'within' && (
          <Slider label="Slope share ρ₁" value={rho1} min={0} max={0.2} step={0.005} format={(v) => v.toFixed(3)} onChange={setRho1} />
        )}
        <Slider label="Observations per cluster (m)" value={m} min={2} max={200} step={2} onChange={setM} />
        <Slider label="Clusters (J)" value={J} min={4} max={100} step={2} onChange={setJ} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.7rem' }}>
        <button type="button" className="demo-button arena-go" onClick={runCheck} disabled={running}>
          {running ? 'Simulating…' : `Check by simulation (${NSIM} datasets)`}
        </button>
        {check && (
          <span className={check.key === key ? 'demo-note' : 'demo-note arena-stale'}>
            Simulated design effect <b>{check.deff.toFixed(2)}</b> (Monte Carlo ±{(1.96 * check.deff * Math.sqrt(2 / (NSIM - 1))).toFixed(2)}; formula{' '}
            {res.deff.toFixed(2)}); regression ignoring clusters rejected a true
            null in <b>{(100 * check.fp).toFixed(1)}%</b> of datasets.{check.key !== key && ' Settings changed: run again.'}
          </span>
        )}
      </div>
    </div>
  );
}
