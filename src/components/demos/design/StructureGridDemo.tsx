import { useMemo, useState } from 'react';
import { Segmented } from '../ui';
import { relation } from '../../../lib/lmm/designcheck';

/**
 * Who contributes data with whom: a participants × items grid for three designs (fully crossed, partially crossed,
 * items nested in participants). The relation between the two factors is computed from the long-format rows with
 * `relation()`, the same check readers can run on their own data.
 */
type DesignKey = 'crossed' | 'partial' | 'nested';
const NS = 6;
const NI = 12;

function rows(design: DesignKey): { subj: string[]; item: string[] } {
  const subj: string[] = [];
  const item: string[] = [];
  const add = (s: number, i: number, times = 1) => {
    for (let k = 0; k < times; k++) {
      subj.push(`P${s + 1}`);
      item.push(`i${String(i + 1).padStart(2, '0')}`);
    }
  };
  for (let s = 0; s < NS; s++) {
    if (design === 'crossed') for (let i = 0; i < NI; i++) add(s, i);
    else if (design === 'partial') for (let k = 0; k < 6; k++) add(s, (2 * s + k) % NI);
    else for (let k = 0; k < 2; k++) add(s, 2 * s + k, 3);
  }
  return { subj, item };
}

const TEXT: Record<DesignKey, { what: string; formula: string; note: string }> = {
  crossed: {
    what: 'Every participant sees every item (e.g. all 12 words, in different conditions across counterbalancing lists).',
    formula: 'y ~ cond + (1 + cond | subj) + (1 + cond | item)',
    note: 'Each observation belongs to one participant and one item, and the two factors combine freely: crossed random effects. The item effects are shared by all participants, so they must be modelled alongside the participant effects.',
  },
  partial: {
    what: 'Each participant sees a different subset of 6 of the 12 items (e.g. items rotated across lists, or a random draw per participant).',
    formula: 'y ~ cond + (1 + cond | subj) + (1 + cond | item)',
    note: 'Still crossed: each item is seen by several participants and each participant sees several items. lme4 needs no special syntax for partial crossing; the variance components are estimated from whichever combinations occur.',
  },
  nested: {
    what: 'Each participant has their own items, never seen by anyone else (e.g. each rates 2 personal photographs 3 times; cells recorded in one animal).',
    formula: 'y ~ cond + (1 + cond | subj) + (1 | subj:item)',
    note: 'Items are nested in participants: an item belongs to exactly one participant. With unique item codes, (1 | subj) + (1 | item) is the same model. The item variance can only be separated from the residual because each item is measured more than once.',
  },
};

export default function StructureGridDemo() {
  const [design, setDesign] = useState<DesignKey>('crossed');
  const { counts, rel, nRows } = useMemo(() => {
    const d = rows(design);
    const counts = Array.from({ length: NS }, () => new Array(NI).fill(0));
    d.subj.forEach((s, r) => counts[Number(s.slice(1)) - 1][Number(d.item[r].slice(1)) - 1]++);
    return { counts, rel: relation(d.item, d.subj), nRows: d.subj.length };
  }, [design]);

  const cell = 34;
  const m = { top: 30, left: 70, right: 10, bottom: 10 };
  const W = m.left + NI * cell + m.right;
  const H = m.top + NS * cell + m.bottom;
  const kindText =
    rel.kind === 'nested' ? 'items nested in participants' : rel.kind === 'crossed' ? 'fully crossed' : rel.kind === 'partially crossed' ? 'partially crossed' : rel.kind;

  return (
    <div>
      <Segmented
        label="Design"
        options={[
          { value: 'crossed', label: 'Everyone sees every item' },
          { value: 'partial', label: 'Each sees a subset' },
          { value: 'nested', label: 'Each has their own items' },
        ]}
        value={design}
        onChange={setDesign}
      />
      <p className="demo-note" style={{ marginTop: '0.5rem' }}>
        {TEXT[design].what}
      </p>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Grid of participants by items; filled cells mark the combinations that occur in the data" style={{ maxWidth: 560 }}>
        {Array.from({ length: NI }, (_, i) => (
          <text key={`c${i}`} x={m.left + i * cell + cell / 2} y={m.top - 8} className="tick" textAnchor="middle">
            i{i + 1}
          </text>
        ))}
        {counts.map((row, s) => (
          <g key={s}>
            <text x={m.left - 8} y={m.top + s * cell + cell / 2 + 4} className="tick" textAnchor="end">
              P{s + 1}
            </text>
            {row.map((n, i) => (
              <g key={i}>
                <rect
                  x={m.left + i * cell + 2}
                  y={m.top + s * cell + 2}
                  width={cell - 4}
                  height={cell - 4}
                  rx={4}
                  fill={n > 0 ? 'var(--accent)' : 'none'}
                  opacity={n > 0 ? 0.75 : 1}
                  stroke="var(--border)"
                />
                {n > 1 && (
                  <text x={m.left + i * cell + cell / 2} y={m.top + s * cell + cell / 2 + 4} className="tick" textAnchor="middle" style={{ fill: 'var(--bg-elev)', fontWeight: 700 }}>
                    ×{n}
                  </text>
                )}
              </g>
            ))}
          </g>
        ))}
      </svg>
      <div className="demo-readout">
        <span>
          Rows in long format: <b>{nRows}</b>
        </span>
        <span>
          Combinations observed: <b>{Math.round(rel.filled * 100)}%</b> of {rel.nOuter} × {rel.nInner}
        </span>
        <span>
          Check on the data: <b>{kindText}</b>
        </span>
      </div>
      <p className="demo-note" style={{ marginTop: '0.5rem' }}>
        Model: <code>{TEXT[design].formula}</code>
      </p>
      <p className="demo-note">{TEXT[design].note}</p>
    </div>
  );
}
