import { useMemo, useState } from 'react';
import { Slider, linearScale, niceTicks } from '../ui';
import { buildDesign } from '../../../lib/lmm/design';
import { LmerModel } from '../../../lib/lmm/fit';
import { coefTable } from '../../../lib/lmm/inference';
import { fixedGroupsTest, pairedGroupTest } from '../../../lib/lmm/sitetests';
import { groupLayout, simulateGroups, type GroupSpec } from './simgroups';
import { useChunkedRuns } from './useChunkedRuns';
import StripHistogram from './StripHistogram';

/**
 * Few sites: the same simulated datasets analysed five ways (maximal LMM with Satterthwaite or Wald z tests,
 * random-intercept LMM, fixed site intercepts, a t test on the per-site differences), with the share of datasets in
 * which each rejects "no average effect", and the REML estimates of the between-site SD of the effect.
 */
const NSIM = 300;
const PER = 20;
const INT_SD = 50;
const SIGMA = 100;

const METHODS = [
  { key: 'maxSat', label: 'LMM (1 + c | site), Satterthwaite', question: 'Average effect over the population of sites' },
  { key: 'maxWald', label: 'LMM (1 + c | site), Wald z', question: 'The same, with a normal reference distribution (SE taken as known)' },
  { key: 'intSat', label: 'LMM (1 | site), Satterthwaite', question: 'The same, assuming the effect does not vary between sites' },
  { key: 'fixed', label: 'Fixed site intercepts: y ~ site + c', question: 'Average effect in these sites only' },
  { key: 'paired', label: 'One difference per site, t test', question: 'Average effect over the population of sites (K − 1 df)' },
] as const;
type Key = (typeof METHODS)[number]['key'];
type Row = Record<Key, { p: number; se: number }> & { slopeSD: number; singular: boolean };

export default function FewGroupsDemo() {
  const [groups, setGroups] = useState(5);
  const [slopeSD, setSlopeSD] = useState(25);
  const [effect, setEffect] = useState(0);

  const spec: GroupSpec = { groups, perGroup: PER, tau: INT_SD, sigma: SIGMA, effect, slopeSD };
  const key = JSON.stringify(spec);
  const models = useMemo(() => {
    const layout = groupLayout(spec);
    return {
      max: LmerModel.fromDesign(buildDesign('y ~ c + (1 + c | g)', layout), true),
      int: LmerModel.fromDesign(buildDesign('y ~ c + (1 | g)', layout), true),
      gi: Array.from({ length: groups * PER }, (_, r) => Math.floor(r / PER)),
      c: layout.c as number[],
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  const { results, done } = useChunkedRuns<Row>(key, NSIM, (r) => {
    const y = simulateGroups(spec, 1 + r).y;
    const fm = models.max.withResponse(y).fit('max');
    const fi = models.int.withResponse(y).fit('int');
    const sat = coefTable(fm, 'satterthwaite', 2)[1];
    const wald = coefTable(fm, 'wald')[1];
    const si = coefTable(fi, 'satterthwaite', 2)[1];
    const fx = fixedGroupsTest(y, models.gi, models.c);
    const pr = pairedGroupTest(y, models.gi, models.c);
    return {
      maxSat: { p: sat.p, se: sat.se },
      maxWald: { p: wald.p, se: wald.se },
      intSat: { p: si.p, se: si.se },
      fixed: { p: fx.p, se: fx.se },
      paired: { p: pr.p, se: pr.se },
      slopeSD: fm.varcorr[0].sd[1],
      singular: fm.singular,
    };
  });

  const n = results.length;
  const rates = METHODS.map((m) => {
    const k = results.filter((x) => x[m.key].p < 0.05).length;
    const rate = n ? k / n : NaN;
    const half = n ? 1.96 * Math.sqrt(Math.max(rate * (1 - rate), 1 / n) / n) : 0;
    const ses = results.map((x) => x[m.key].se).sort((a, b) => a - b);
    return { ...m, rate, lo: Math.max(0, rate - half), hi: Math.min(1, rate + half), medSE: ses.length ? ses[ses.length >> 1] : NaN };
  });
  const nSing = results.filter((x) => x.singular).length;

  // Dot chart of rejection rates.
  const W = 640;
  const m = { top: 14, right: 70, bottom: 40, left: 250 };
  const rowH = 30;
  const H = m.top + m.bottom + METHODS.length * rowH;
  const xmax = effect === 0 ? Math.max(0.2, Math.ceil(Math.max(0, ...rates.map((r) => r.hi || 0)) * 10) / 10) : 1;
  const sx = linearScale([0, xmax], [m.left, W - m.right]);
  const ticks = niceTicks(0, xmax, 5);

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Number of sites" value={groups} min={3} max={20} step={1} onChange={setGroups} />
        <Slider label="Between-site SD of the effect" value={slopeSD} min={0} max={60} step={5} onChange={setSlopeSD} />
        <Slider label="True average effect" value={effect} min={0} max={80} step={10} onChange={setEffect} />
      </div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Share of datasets in which each analysis rejects no average effect">
        {ticks.map((t) => (
          <g key={t}>
            <line className="grid" x1={sx(t)} x2={sx(t)} y1={m.top} y2={H - m.bottom} />
            <text className="tick" x={sx(t)} y={H - m.bottom + 16} textAnchor="middle">
              {Math.round(t * 100)}%
            </text>
          </g>
        ))}
        {effect === 0 && (
          <g>
            <line x1={sx(0.05)} x2={sx(0.05)} y1={m.top - 4} y2={H - m.bottom} stroke="var(--text-muted)" strokeDasharray="4 3" />
            <text className="tick" x={sx(0.05) + 4} y={m.top + 2} textAnchor="start">
              nominal 5%
            </text>
          </g>
        )}
        {rates.map((r, i) => {
          const y = m.top + (i + 0.5) * rowH;
          const ok = Number.isFinite(r.rate);
          return (
            <g key={r.key}>
              <text className="label" x={m.left - 10} y={y + 4} textAnchor="end">
                {r.label}
              </text>
              {ok && (
                <>
                  <line x1={sx(r.lo)} x2={sx(r.hi)} y1={y} y2={y} stroke="var(--accent)" strokeWidth={1.5} />
                  <circle cx={sx(r.rate)} cy={y} r={4.5} fill="var(--accent)" />
                  <text className="tick" x={sx(r.hi) + 6} y={y + 4} textAnchor="start" fill="var(--text)">
                    {(100 * r.rate).toFixed(1)}%
                  </text>
                </>
              )}
            </g>
          );
        })}
        <text className="label" x={(m.left + W - m.right) / 2} y={H - 6} textAnchor="middle">
          {effect === 0 ? 'Datasets with p < .05 (false positives: the true average effect is 0)' : 'Datasets with p < .05 (power)'}
        </text>
      </svg>
      <StripHistogram
        rows={[{ label: 'REML estimates', values: results.map((x) => x.slopeSD), color: 'var(--c-decide)' }]}
        domain={[0, Math.max(100, 2.5 * slopeSD)]}
        bins={30}
        zeroBelow={1e-3}
        truth={{ value: slopeSD, label: `truth = ${slopeSD}` }}
        xLabel="Estimated between-site SD of the effect, model (1 + c | site)"
        rowHeight={100}
      />
      <div className="demo-readout">
        <span>
          Datasets: <b>{n}</b>
          {done ? '' : ` of ${NSIM}…`}
        </span>
        <span>
          Singular maximal fits: <b>{n ? ((100 * nSing) / n).toFixed(0) : '–'}%</b>
        </span>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Analysis</th>
              <th>Question it answers</th>
              <th>p &lt; .05</th>
              <th>Median SE of the effect</th>
            </tr>
          </thead>
          <tbody>
            {rates.map((r) => (
              <tr key={r.key}>
                <td>{r.label}</td>
                <td>{r.question}</td>
                <td>{Number.isFinite(r.rate) ? `${(100 * r.rate).toFixed(1)}%` : '–'}</td>
                <td>{Number.isFinite(r.medSE) ? r.medSE.toFixed(1) : '–'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
