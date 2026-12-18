import { useMemo, useState } from 'react';
import { Slider, Segmented } from '../ui';
import { buildDesign } from '../../../lib/lmm/design';
import { LmerModel } from '../../../lib/lmm/fit';
import { groupLayout, simulateGroups, fixedPart, type GroupSpec } from './simgroups';
import { useChunkedRuns } from './useChunkedRuns';
import StripHistogram from './StripHistogram';

/**
 * ML vs REML: many simulated random-intercept datasets, each fitted both ways. The histograms show the sampling
 * distribution of the estimated between-group SD; the table shows the average estimated variance against the truth.
 */
const TAU = 50;
const SIGMA = 100;
const NSIM = 500;

export default function MLRemlDemo() {
  const [groups, setGroups] = useState(5);
  const [perGroup, setPerGroup] = useState(10);
  const [cov, setCov] = useState<'0' | '3' | '6'>('0');

  const spec: GroupSpec = { groups, perGroup, tau: TAU, sigma: SIGMA, covariates: Number(cov) };
  const key = JSON.stringify(spec);
  const models = useMemo(() => {
    const design = buildDesign(`y ~ ${fixedPart(spec)} + (1 | g)`, groupLayout(spec));
    return { reml: LmerModel.fromDesign(design, true), ml: LmerModel.fromDesign(design, false) };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  // An intercept and p − 1 group-level predictors need more than p groups, or nothing is left to estimate the variance.
  const identifiable = groups > Number(cov) + 1;
  const { results: all, done } = useChunkedRuns(identifiable ? key : 'none', identifiable ? NSIM : 0, (r) => {
    const { y } = simulateGroups(spec, 1 + r);
    const fr = models.reml.withResponse(y).fit('reml');
    const fm = models.ml.withResponse(y).fit('ml');
    return { ml: fm.varcorr[0].sd[0], reml: fr.varcorr[0].sd[0], sml: fm.sigma, sreml: fr.sigma };
  });
  const results = identifiable ? all : [];

  const stats = (v: number[]) => {
    const n = v.length || 1;
    const meanVar = v.reduce((s, x) => s + x * x, 0) / n;
    const sorted = [...v].sort((a, b) => a - b);
    return {
      meanVar,
      bias: meanVar / (TAU * TAU) - 1,
      median: sorted[Math.floor(sorted.length / 2)] ?? NaN,
      zero: v.filter((x) => x < 1e-3).length / n,
    };
  };
  const ml = results.map((r) => r.ml);
  const reml = results.map((r) => r.reml);
  const sML = stats(ml);
  const sREML = stats(reml);
  const sigML = results.reduce((s, r) => s + r.sml * r.sml, 0) / (results.length || 1);
  const sigREML = results.reduce((s, r) => s + r.sreml * r.sreml, 0) / (results.length || 1);
  const rootMean = (x: number) => Math.sqrt(x);
  const pct = (x: number) => `${x >= 0 ? '+' : '−'}${Math.abs(100 * x).toFixed(0)}%`;

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Number of groups" value={groups} min={3} max={40} step={1} onChange={setGroups} />
        <Slider label="Observations per group" value={perGroup} min={2} max={30} step={1} onChange={setPerGroup} />
      </div>
      <Segmented
        label="Group-level predictors in the fixed effects (true effects 0)"
        options={[
          { value: '0', label: 'None' },
          { value: '3', label: '3 predictors' },
          { value: '6', label: '6 predictors' },
        ]}
        value={cov}
        onChange={setCov}
      />
      <StripHistogram
        rows={[
          { label: 'ML', values: ml, color: 'var(--text-muted)', marker: { value: rootMean(sML.meanVar), label: '√(mean variance)' } },
          { label: 'REML', values: reml, color: 'var(--accent)', marker: { value: rootMean(sREML.meanVar), label: '√(mean variance)' } },
        ]}
        domain={[0, 160]}
        bins={32}
        zeroBelow={1e-3}
        truth={{ value: TAU, label: `true SD = ${TAU}` }}
        xLabel="Estimated between-group SD"
      />
      <p className="demo-note">
        {!identifiable
          ? `With ${groups} groups, an intercept and ${cov} group-level predictors fit the group means exactly: there is nothing left to estimate the between-group variance from. Add groups.`
          : done
            ? `${NSIM} simulated datasets, each fitted by ML and by REML.`
            : `Fitting… ${results.length} of ${NSIM} datasets.`}
      </p>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Method</th>
              <th>Mean estimated variance τ̂² (truth {TAU * TAU})</th>
              <th>Bias of τ̂²</th>
              <th>Median τ̂</th>
              <th>Estimates at 0 (singular)</th>
              <th>Bias of σ̂²</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>ML</td>
              <td>{results.length ? sML.meanVar.toFixed(0) : '–'}</td>
              <td>{results.length ? pct(sML.bias) : '–'}</td>
              <td>{results.length ? sML.median.toFixed(1) : '–'}</td>
              <td>{results.length ? `${(100 * sML.zero).toFixed(0)}%` : '–'}</td>
              <td>{results.length ? pct(sigML / (SIGMA * SIGMA) - 1) : '–'}</td>
            </tr>
            <tr>
              <td>REML</td>
              <td>{results.length ? sREML.meanVar.toFixed(0) : '–'}</td>
              <td>{results.length ? pct(sREML.bias) : '–'}</td>
              <td>{results.length ? sREML.median.toFixed(1) : '–'}</td>
              <td>{results.length ? `${(100 * sREML.zero).toFixed(0)}%` : '–'}</td>
              <td>{results.length ? pct(sigREML / (SIGMA * SIGMA) - 1) : '–'}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
