import { useMemo, useState } from 'react';
import { Checkbox } from '../ui';
import { levelCounts, withinSplit } from '../../../lib/lmm/designcheck';

/**
 * Wide to long, cell by cell. A wide table (one row per participant, one column per wave) and its long version (one row
 * per observation). Selecting a score in either table highlights the same observation in the other. Two switches show
 * what the usual checks catch: keeping missing waves as empty rows, and a duplicated row from a data-entry error.
 */
const WIDE = [
  { id: 'P01', group: 'therapy', scores: [52, 49, 44, 41] as (number | null)[] },
  { id: 'P02', group: 'waitlist', scores: [47, 48, 46, 47] as (number | null)[] },
  { id: 'P03', group: 'therapy', scores: [58, 51, null, 45] as (number | null)[] },
];

interface LongRow {
  id: string;
  group: string;
  wave: number;
  score: number | null;
  src: [number, number];
  dup?: boolean;
}

const sel = { background: 'color-mix(in srgb, var(--accent) 18%, transparent)', outline: '2px solid var(--accent)' };

export default function LongFormatDemo() {
  const [keepNA, setKeepNA] = useState(false);
  const [dup, setDup] = useState(false);
  const [picked, setPicked] = useState<[number, number] | null>([1, 2]);

  const { rows, checks } = useMemo(() => {
    const rows: LongRow[] = [];
    WIDE.forEach((w, i) =>
      w.scores.forEach((s, t) => {
        if (s === null && !keepNA) return;
        rows.push({ id: w.id, group: w.group, wave: t, score: s, src: [i, t] });
        if (dup && i === 1 && t === 1) rows.push({ id: w.id, group: w.group, wave: t, score: 84, src: [i, t], dup: true });
      }),
    );
    const keys = rows.map((r) => `${r.id}|${r.wave}`);
    const dupKeys = keys.filter((k, i) => keys.indexOf(k) !== i);
    const counts = levelCounts(rows.map((r) => r.id));
    const groupSplit = withinSplit(rows.map((r) => r.group), rows.map((r) => r.id));
    const nMissing = rows.filter((r) => r.score === null).length;
    return { rows, checks: { dupKeys, counts, groupSplit, nMissing } };
  }, [keepNA, dup]);

  const isPicked = (src: [number, number]) => picked !== null && picked[0] === src[0] && picked[1] === src[1];

  return (
    <div>
      <div className="demo-sub">Wide: one row per participant (click a score)</div>
      <div className="arena-table-wrap">
        <table className="demo-table" style={{ fontFamily: 'var(--font-mono)', fontSize: '0.8rem' }}>
          <thead>
            <tr>
              <th>id</th>
              <th>group</th>
              {[0, 1, 2, 3].map((t) => (
                <th key={t}>score_w{t}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {WIDE.map((w, i) => (
              <tr key={w.id}>
                <td>{w.id}</td>
                <td>{w.group}</td>
                {w.scores.map((s, t) => (
                  <td
                    key={t}
                    tabIndex={0}
                    className="focus-ring"
                    onClick={() => setPicked([i, t])}
                    onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && setPicked([i, t])}
                    style={{ cursor: 'pointer', ...(isPicked([i, t]) ? sel : {}) }}
                  >
                    {s === null ? 'NA' : s}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="demo-sub">Long: one row per observation ({rows.length} rows)</div>
      <div className="arena-table-wrap">
        <table className="demo-table" style={{ fontFamily: 'var(--font-mono)', fontSize: '0.8rem' }}>
          <thead>
            <tr>
              <th>id</th>
              <th>group</th>
              <th>wave</th>
              <th>score</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, k) => (
              <tr
                key={k}
                tabIndex={0}
                onClick={() => setPicked(r.src)}
                onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && setPicked(r.src)}
                style={{ cursor: 'pointer', ...(isPicked(r.src) ? sel : {}), ...(r.dup ? { color: 'var(--c-pitfall)', fontWeight: 700 } : {}) }}
              >
                <td>{r.id}</td>
                <td>{r.group}</td>
                <td>{r.wave}</td>
                <td>{r.score === null ? 'NA' : r.score}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div style={{ marginTop: '0.6rem' }}>
        <Checkbox label="Keep missing waves as rows with NA" checked={keepNA} onChange={setKeepNA} />
        <Checkbox label="Introduce a data-entry error (a second row for P02, wave 1)" checked={dup} onChange={setDup} />
      </div>
      <div className="demo-sub">Checks before modelling</div>
      <ul className="demo-note" style={{ margin: '0.2rem 0 0', paddingLeft: '1.2rem' }}>
        <li>
          One row per participant and wave:{' '}
          {checks.dupKeys.length ? (
            <b style={{ color: 'var(--c-pitfall)' }}>fails ({checks.dupKeys.join(', ').replace('|', ', wave ')} appears twice)</b>
          ) : (
            <b>passes</b>
          )}
        </li>
        <li>
          Rows per participant: {checks.counts.min} to {checks.counts.max} ({checks.counts.levels} participants)
        </li>
        <li>
          Missing outcomes: {checks.nMissing}
          {checks.nMissing > 0 ? ' (the model will drop these rows; harmless, but count them)' : ''}
        </li>
        <li>
          <code>group</code> constant within participants: <b>{checks.groupSplit.kind === 'between' ? 'yes' : 'no: a coding error?'}</b>
        </li>
      </ul>
    </div>
  );
}
