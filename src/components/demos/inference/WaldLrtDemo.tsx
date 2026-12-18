import { useMemo, useState } from 'react';
import { Slider } from '../ui';
import { qT2 } from '../../../lib/lmm/distributions';
import { PvalueRunner, type PvalueRep } from '../../../lib/lmm/pvalues';
import type { SimSpec } from '../../../lib/lmm/montecarlo';
import { useChunkedRuns } from '../estimation/useChunkedRuns';
import { RateDots, pct } from './pvalueParts';

/**
 * Wald z and likelihood-ratio tests with few participants: the share of simulated experiments in which each rejects
 * "no effect", next to a small-sample t test (Satterthwaite) for reference.
 */
const NSIM = 400;

export default function WaldLrtDemo() {
  const [K, setK] = useState(6);
  const [slopeSD, setSlopeSD] = useState(50);
  const [effect, setEffect] = useState(0);

  const spec: SimSpec = {
    nSubj: K,
    nItem: 0,
    reps: 10,
    layout: 'within',
    beta: [500, effect],
    subj: { int: 60, slope: slopeSD, cor: 0 },
    item: { int: 0, slope: 0, cor: 0 },
    sigma: 100,
  };
  const key = JSON.stringify(spec);
  const runner = useMemo(() => new PvalueRunner(spec, { full: 'y ~ c + (1 + c | subj)', reduced: 'y ~ 1 + (1 + c | subj)' }), [key]); // eslint-disable-line react-hooks/exhaustive-deps
  const { results, done } = useChunkedRuns<PvalueRep>(key, NSIM, (r) => runner.replicate(1 + r));

  const ok = results.filter((r) => r.converged);
  const count = (f: (r: PvalueRep) => number) => {
    const ps = ok.map(f).filter(Number.isFinite);
    return { k: ps.filter((p) => p < 0.05).length, n: ps.length };
  };
  // The LRT statistic from its p-value (χ² with 1 df is the square of a standard normal).
  const stats = ok
    .map((r) => r.lrt)
    .filter((p) => Number.isFinite(p) && p > 0)
    .map((p) => qT2(Math.min(p, 1 - 1e-12), 1e7) ** 2)
    .sort((a, b) => a - b);
  const q95 = stats.length >= 50 ? stats[Math.floor(0.95 * (stats.length - 1))] : NaN;
  const power = effect > 0;

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Number of participants" value={K} min={3} max={30} step={1} onChange={setK} />
        <Slider label="Between-participant SD of the effect" value={slopeSD} min={0} max={80} step={10} unit="ms" onChange={setSlopeSD} />
        <Slider label="True effect" value={effect} min={0} max={80} step={10} unit="ms" onChange={setEffect} />
      </div>
      <RateDots
        power={power}
        rows={[
          { label: 'Wald z (t treated as normal)', ...count((r) => r.wald) },
          { label: 'Likelihood-ratio test (ML, χ²)', ...count((r) => r.lrt) },
          { label: 'Satterthwaite t (for reference)', ...count((r) => r.satterthwaite) },
        ]}
      />
      <div className="demo-readout">
        <span>
          Experiments: <b>{results.length}</b>
          {done ? '' : ` of ${NSIM}…`}
        </span>
        {!power && (
          <span>
            95th percentile of the LRT statistic: <b>{Number.isFinite(q95) ? q95.toFixed(2) : '–'}</b> (χ² with 1 df: 3.84)
          </span>
        )}
        <span>
          Singular fits: <b>{pct(ok.length ? ok.filter((r) => r.singular).length / ok.length : NaN, 0)}</b>
        </span>
      </div>
    </div>
  );
}
