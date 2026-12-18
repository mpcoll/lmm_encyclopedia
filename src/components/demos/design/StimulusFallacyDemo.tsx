import { useMemo, useState } from 'react';
import { Slider } from '../ui';
import CurvePlot, { type Curve } from './CurvePlot';
import { betweenItemsVariance, itemsAsFixedFalsePositive } from '../../../lib/lmm/designmath';

/**
 * The language-as-fixed-effect fallacy in numbers. Clark's design: every participant sees every item once and each
 * item belongs to one condition. Left: false-positive rate of an analysis that ignores the items (a by-participant t
 * test; a participants-only mixed model behaves the same) as the number of participants grows. Right: the true
 * standard error of the condition effect, which cannot fall below the item floor 2τ_item/√m, and the standard error
 * the items-ignored analysis believes in.
 */
const SIGMA = 100;
const S_GRID = Array.from({ length: 99 }, (_, k) => 4 + 2 * k); // 4 … 200
const CONTEXT_ITEMS = [8, 16, 32, 64];
const pct = (v: number) => `${(100 * v).toFixed(v < 0.1 ? 1 : 0)}%`;

export default function StimulusFallacyDemo() {
  const [itemSD, setItemSD] = useState(40);
  const [nItem, setNItem] = useState(16);
  const [slopeSD, setSlopeSD] = useState(30);
  const [nSubj, setNSubj] = useState(24);

  const res = useMemo(() => {
    const spec = (S: number, m: number) => ({ nSubj: S, nItem: m, itemSD, subjSlopeSD: slopeSD, sigma: SIGMA });
    const fpCurves: Curve[] = [
      ...CONTEXT_ITEMS.filter((m) => m !== nItem).map((m) => ({
        x: S_GRID,
        y: S_GRID.map((S) => itemsAsFixedFalsePositive(spec(S, m))),
        label: `${m} items`,
        color: 'var(--text-muted)',
        faint: true,
        width: 1.2,
      })),
      { x: S_GRID, y: S_GRID.map((S) => itemsAsFixedFalsePositive(spec(S, nItem))), label: `${nItem} items`, color: 'var(--c-pitfall)', width: 2.4 },
    ];
    const trueSE = S_GRID.map((S) => Math.sqrt(betweenItemsVariance(spec(S, nItem)).total));
    const assumedSE = S_GRID.map((S) => {
      const v = betweenItemsVariance(spec(S, nItem));
      return Math.sqrt(v.participants + v.residual);
    });
    const here = betweenItemsVariance(spec(nSubj, nItem));
    return {
      fpCurves,
      seCurves: [
        { x: S_GRID, y: trueSE, label: 'true SE', color: 'var(--accent)', width: 2.4 },
        { x: S_GRID, y: assumedSE, label: 'SE if items ignored', color: 'var(--c-pitfall)', dashed: true, width: 2 },
      ] as Curve[],
      floor: (2 * itemSD) / Math.sqrt(nItem),
      fp: itemsAsFixedFalsePositive(spec(nSubj, nItem)),
      trueSE: Math.sqrt(here.total),
      assumedSE: Math.sqrt(here.participants + here.residual),
      seMax: Math.max(trueSE[0], assumedSE[0]),
    };
  }, [itemSD, nItem, slopeSD, nSubj]);

  const seTop = Math.max(10, Math.ceil(res.seMax / 10) * 10);
  return (
    <div>
      <div>
        <div>
          <p className="demo-panel-title">False positives when items are ignored</p>
          <CurvePlot
            ariaLabel="False-positive rate of the by-participant analysis against the number of participants, for several numbers of items"
            curves={res.fpCurves}
            xDomain={[4, 200]}
            yDomain={[0, 1]}
            xLabel="Participants"
            yLabel="False-positive rate (α = .05)"
            yFormat={(v) => `${Math.round(v * 100)}%`}
            hlines={[{ y: 0.05, label: 'nominal 5%' }]}
            markers={[{ x: nSubj, y: res.fp, color: 'var(--c-pitfall)' }]}
            height={260}
            labelSpace={70}
          />
        </div>
        <div>
          <p className="demo-panel-title" style={{ marginTop: '0.8rem' }}>Standard error of the condition effect ({nItem} items)</p>
          <CurvePlot
            ariaLabel="True standard error of the condition effect and the standard error assumed when items are ignored, against the number of participants"
            curves={res.seCurves}
            xDomain={[4, 200]}
            yDomain={[0, seTop]}
            xLabel="Participants"
            yLabel="Standard error (ms)"
            hlines={res.floor > 0 ? [{ y: res.floor, label: `item floor 2τ/√m = ${res.floor.toFixed(1)} ms`, color: 'var(--text-muted)', below: true }] : []}
            markers={[{ x: nSubj, y: res.trueSE }]}
            height={260}
            labelSpace={130}
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          With <b>{nSubj}</b> participants and <b>{nItem}</b> items ({nItem / 2} per condition): items ignored → false positives{' '}
          <b>{pct(res.fp)}</b>
        </span>
        <span>
          true SE <b>{res.trueSE.toFixed(1)}</b> ms, SE the analysis assumes <b>{res.assumedSE.toFixed(1)}</b> ms
        </span>
      </div>
      <div className="demo-controls">
        <Slider label="Item intercept SD (τ)" value={itemSD} min={0} max={100} step={5} unit="ms" onChange={setItemSD} />
        <Slider label="Items (half per condition)" value={nItem} min={4} max={80} step={4} onChange={setNItem} />
        <Slider label="Participant slope SD" value={slopeSD} min={0} max={100} step={5} unit="ms" onChange={setSlopeSD} />
        <Slider label="Participants (marked point)" value={nSubj} min={4} max={200} step={2} onChange={setNSubj} />
      </div>
    </div>
  );
}
