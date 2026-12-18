import { useMemo, useState } from 'react';
import { Slider, Segmented } from '../ui';
import { buildDesign } from '../../../lib/lmm/design';
import { LmerModel } from '../../../lib/lmm/fit';
import { groupLayout, simulateGroups, type GroupSpec } from './simgroups';
import { useChunkedRuns } from './useChunkedRuns';
import StripHistogram from './StripHistogram';

/**
 * The singular-fit explorer: many simulated datasets from a model whose variance (or slope variance) is set by the
 * reader, each fitted by REML. Histograms of the estimated SD (and, for the slope model, the estimated correlation)
 * show the pile of estimates on the boundary.
 */
const NSIM = 200;
const SIGMA = 100;
const INT_SD = 50;
type Kind = 'int' | 'slope';

export default function SingularExplorer() {
  const [kind, setKind] = useState<Kind>('int');
  const [groups, setGroups] = useState(8);
  const [perGroup, setPerGroup] = useState(10);
  const [sd, setSd] = useState(25);

  const spec: GroupSpec =
    kind === 'int' ? { groups, perGroup, tau: sd, sigma: SIGMA } : { groups, perGroup, tau: INT_SD, sigma: SIGMA, effect: 0, slopeSD: sd };
  const formula = kind === 'int' ? 'y ~ 1 + (1 | g)' : 'y ~ c + (1 + c | g)';
  const key = JSON.stringify({ spec, formula });
  const model = useMemo(
    () => LmerModel.fromDesign(buildDesign(formula, groupLayout(spec)), true),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [key],
  );
  const { results, done } = useChunkedRuns(key, NSIM, (r) => {
    const f = model.withResponse(simulateGroups(spec, 1 + r).y).fit(formula);
    const vc = f.varcorr[0];
    return { sd: kind === 'int' ? vc.sd[0] : vc.sd[1], r: kind === 'int' ? NaN : vc.sd[1] > 0 ? vc.corr[1][0] : NaN, singular: f.singular };
  });

  const n = results.length || 1;
  const nSing = results.filter((x) => x.singular).length;
  const sdAt0 = results.filter((x) => x.sd < 1e-3).length;
  const rAt1 = results.filter((x) => Math.abs(x.r) > 0.99).length;
  const maxSd = Math.max(120, sd * 2.2);
  const what = kind === 'int' ? 'between-group SD' : 'slope SD';

  return (
    <div>
      <Segmented
        label="Model"
        options={[
          { value: 'int', label: 'Random intercept: y ~ 1 + (1 | g)' },
          { value: 'slope', label: 'Intercept and slope: y ~ c + (1 + c | g)' },
        ]}
        value={kind}
        onChange={(v) => {
          setKind(v);
          setSd(v === 'int' ? 25 : 20);
        }}
      />
      <div className="demo-controls">
        <Slider label="Number of groups" value={groups} min={3} max={40} step={1} onChange={setGroups} />
        <Slider label="Observations per group" value={perGroup} min={2} max={30} step={2} onChange={setPerGroup} />
        <Slider label={`True ${what}`} value={sd} min={0} max={100} step={5} onChange={setSd} />
      </div>
      <StripHistogram
        rows={[{ label: 'REML estimates', values: results.map((x) => x.sd), color: 'var(--accent)' }]}
        domain={[0, maxSd]}
        bins={30}
        zeroBelow={1e-3}
        truth={{ value: sd, label: `truth = ${sd}` }}
        xLabel={`Estimated ${what} (REML)`}
        rowHeight={120}
      />
      {kind === 'slope' && (
        <StripHistogram
          rows={[{ label: 'REML estimates', values: results.map((x) => x.r).filter(Number.isFinite), color: 'var(--c-decide)' }]}
          domain={[-1, 1]}
          bins={40}
          truth={{ value: 0, label: 'truth = 0' }}
          xLabel="Estimated intercept–slope correlation (fits with a slope SD above 0)"
          rowHeight={100}
        />
      )}
      <div className="demo-readout">
        <span>
          Datasets fitted: <b>{results.length}</b>
          {done ? '' : ` of ${NSIM}…`}
        </span>
        <span>
          Singular fits: <b>{((100 * nSing) / n).toFixed(0)}%</b>
        </span>
        <span>
          {what} estimated at 0: <b>{((100 * sdAt0) / n).toFixed(0)}%</b>
        </span>
        {kind === 'slope' && (
          <span>
            correlation at ±1: <b>{((100 * rAt1) / n).toFixed(0)}%</b>
          </span>
        )}
      </div>
    </div>
  );
}
