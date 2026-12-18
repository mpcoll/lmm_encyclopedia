import { useMemo, useState } from 'react';
import { Slider } from '../ui';
import { buildDesign } from '../../../lib/lmm/design';
import { LmerModel, type LmerFit } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { pT2 } from '../../../lib/lmm/distributions';
import { blmerFit } from '../../../lib/lmm/penalized';
import { groupLayout, simulateGroups, type GroupSpec } from './simgroups';
import { useChunkedRuns } from './useChunkedRuns';
import StripHistogram from './StripHistogram';

/**
 * Fixes for a troubled (often singular) maximal model, applied to the same simulated datasets: another optimizer,
 * dropping the correlation, dropping the slope, simplifying until the fit is not singular, and a weak prior on the
 * covariance matrix (blme's default). Shows false positives or power, singular fits, standard errors and the
 * estimated slope SD.
 */
const NSIM = 300;
const INT_SD = 50;
const SIGMA = 100;

const ROWS = [
  { key: 'max', label: 'Maximal: (1 + c | subj)' },
  { key: 'bfgs', label: 'Maximal, other optimizer' },
  { key: 'zcp', label: 'No correlation: (1 + c || subj)' },
  { key: 'int', label: 'No slope: (1 | subj)' },
  { key: 'sel', label: 'Simplify until not singular' },
  { key: 'prior', label: 'Weak prior (blme default)' },
] as const;
type Key = (typeof ROWS)[number]['key'];
interface One {
  p: number;
  se: number;
  singular: boolean;
  slopeSD: number;
}
type Res = Record<Key, One> & { optDiff: number; selStep: number };

const one = (f: LmerFit, p: number, se: number, slopeSD: number): One => ({ p, se, singular: f.singular, slopeSD });

export default function CompareFixesDemo() {
  const [groups, setGroups] = useState(10);
  const [perGroup, setPerGroup] = useState(10);
  const [slopeSD, setSlopeSD] = useState(20);
  const [effect, setEffect] = useState(0);

  const spec: GroupSpec = { groups, perGroup, tau: INT_SD, sigma: SIGMA, effect, slopeSD };
  const key = JSON.stringify(spec);
  const models = useMemo(() => {
    const layout = { ...groupLayout(spec) };
    layout.subj = layout.g;
    return {
      max: LmerModel.fromDesign(buildDesign('y ~ c + (1 + c | subj)', layout), true),
      zcp: LmerModel.fromDesign(buildDesign('y ~ c + (1 + c || subj)', layout), true),
      int: LmerModel.fromDesign(buildDesign('y ~ c + (1 | subj)', layout), true),
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  const { results, done } = useChunkedRuns<Res>(key, NSIM, (r) => {
    const y = simulateGroups(spec, 1 + r).y;
    const sat = (f: LmerFit) => coefTable(f, 'satterthwaite', 2)[1];
    const fMax = models.max.withResponse(y).fit('max');
    const fB = models.max.withResponse(y).fit('max', undefined, { method: 'bfgs' });
    const fZ = models.zcp.withResponse(y).fit('zcp');
    const fI = models.int.withResponse(y).fit('int');
    const fP = blmerFit(models.max.withResponse(y), 'prior');
    const sMax = sat(fMax);
    const sB = sat(fB);
    const sZ = sat(fZ);
    const sI = sat(fI);
    // blme reports no df: the test uses a t distribution with K − 1 df, the df of the between-participant comparison.
    const tP = fP.beta[1] / fP.se[1];
    const max = one(fMax, sMax.p, sMax.se, fMax.varcorr[0].sd[1]);
    const zcp = one(fZ, sZ.p, sZ.se, fZ.varcorr[1].sd[0]);
    const int = one(fI, sI.p, sI.se, 0);
    const selStep = !fMax.singular ? 0 : !fZ.singular ? 1 : 2;
    return {
      max,
      bfgs: one(fB, sB.p, sB.se, fB.varcorr[0].sd[1]),
      zcp,
      int,
      sel: [max, zcp, int][selStep],
      prior: one(fP, pT2(tP, groups - 1), fP.se[1], fP.varcorr[0].sd[1]),
      optDiff: Math.abs(fB.beta[1] - fMax.beta[1]) / fMax.se[1],
      selStep,
    };
  });

  const n = results.length;
  const pct = (k: number) => (n ? `${((100 * k) / n).toFixed(1)}%` : '–');
  const med = (v: number[]) => {
    const s = [...v].sort((a, b) => a - b);
    return s.length ? s[s.length >> 1] : NaN;
  };
  const optSame = results.filter((x) => x.optDiff < 0.01).length;
  const steps = [0, 1, 2].map((s) => results.filter((x) => x.selStep === s).length);

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Participants" value={groups} min={4} max={40} step={1} onChange={setGroups} />
        <Slider label="Trials per participant" value={perGroup} min={4} max={40} step={2} onChange={setPerGroup} />
        <Slider label="Slope SD" value={slopeSD} min={0} max={80} step={5} onChange={setSlopeSD} />
        <Slider label="True effect" value={effect} min={0} max={100} step={10} onChange={setEffect} />
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Fix</th>
              <th>Singular fits</th>
              <th>{effect === 0 ? 'False positives (p < .05)' : 'Power (p < .05)'}</th>
              <th>Median SE of c</th>
              <th>Median slope SD</th>
            </tr>
          </thead>
          <tbody>
            {ROWS.map((row) => {
              const v = results.map((x) => x[row.key]);
              return (
                <tr key={row.key}>
                  <td>{row.label}</td>
                  <td>{pct(v.filter((x) => x.singular).length)}</td>
                  <td>{pct(v.filter((x) => x.p < 0.05).length)}</td>
                  <td>{n ? med(v.map((x) => x.se)).toFixed(1) : '–'}</td>
                  <td>{!n ? '–' : row.key === 'int' ? '(none)' : row.key === 'sel' ? 'mixed' : med(v.map((x) => x.slopeSD)).toFixed(1)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <StripHistogram
        rows={[
          { label: 'Maximal (REML)', values: results.map((x) => x.max.slopeSD), color: 'var(--accent)' },
          { label: 'Weak prior', values: results.map((x) => x.prior.slopeSD), color: 'var(--c-decide)' },
        ]}
        domain={[0, Math.max(120, 2.5 * slopeSD)]}
        bins={30}
        zeroBelow={1e-3}
        truth={{ value: slopeSD, label: `truth = ${slopeSD}` }}
        xLabel="Estimated slope SD"
        rowHeight={90}
      />
      <div className="demo-readout">
        <span>
          Datasets: <b>{n}</b>
          {done ? '' : ` of ${NSIM}…`}
        </span>
        <span>
          Other optimizer gave the same estimate of c (within 0.01 SE): <b>{pct(optSame)}</b>
        </span>
        <span>
          Simplifying stopped at: maximal <b>{pct(steps[0])}</b>, no correlation <b>{pct(steps[1])}</b>, no slope <b>{pct(steps[2])}</b>
        </span>
      </div>
    </div>
  );
}
