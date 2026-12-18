import { useMemo, useState } from 'react';
import { Slider, Segmented } from '../ui';
import { lmer } from '../../../lib/lmm/fit';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * Crossed random effects as a picture: every participant (row) responds once to every item (column), and each
 * response is 500 ms + the participant's deviation + the item's deviation + noise. The matrix shows the responses;
 * sorting rows and columns by their means reveals the two sources of variation. Two models are fitted live: crossed
 * random intercepts for participants and items, and random intercepts for participants only.
 */
const N_SUBJ = 16;
const N_ITEM = 12;
type Order = 'raw' | 'sorted';

export default function CrossedDemo() {
  const [sdSubj, setSdSubj] = useState(60);
  const [sdItem, setSdItem] = useState(40);
  const [sigma, setSigma] = useState(50);
  const [order, setOrder] = useState<Order>('raw');
  const [seed, setSeed] = useState(1);

  // Standardized draws depend on the seed only, so moving a slider rescales the same participants and items.
  const z = useMemo(() => {
    const g = normal(mulberry32(1000 + seed));
    return {
      subj: Array.from({ length: N_SUBJ }, () => g()),
      item: Array.from({ length: N_ITEM }, () => g()),
      noise: Array.from({ length: N_SUBJ * N_ITEM }, () => g()),
    };
  }, [seed]);

  const res = useMemo(() => {
    const y: number[] = [];
    const subj: string[] = [];
    const item: string[] = [];
    for (let s = 0; s < N_SUBJ; s++)
      for (let i = 0; i < N_ITEM; i++) {
        y.push(500 + sdSubj * z.subj[s] + sdItem * z.item[i] + sigma * z.noise[s * N_ITEM + i]);
        subj.push(`s${String(s + 1).padStart(2, '0')}`);
        item.push(`i${String(i + 1).padStart(2, '0')}`);
      }
    const data = { y, subj, item };
    const crossed = lmer('y ~ 1 + (1 | subj) + (1 | item)', data);
    const subjOnly = lmer('y ~ 1 + (1 | subj)', data);
    const sdOf = (fit: typeof crossed, g: string) => fit.varcorr.find((v) => v.group === g)?.sd[0];
    const rowMean = Array.from({ length: N_SUBJ }, (_, s) => y.slice(s * N_ITEM, (s + 1) * N_ITEM).reduce((a, b) => a + b, 0) / N_ITEM);
    const colMean = Array.from({ length: N_ITEM }, (_, i) => {
      let t = 0;
      for (let s = 0; s < N_SUBJ; s++) t += y[s * N_ITEM + i];
      return t / N_SUBJ;
    });
    return {
      y,
      rowMean,
      colMean,
      rows: [
        { label: '(1 | subj) + (1 | item)', subj: sdOf(crossed, 'subj'), item: sdOf(crossed, 'item'), sigma: crossed.sigma, se: crossed.se[0] },
        { label: '(1 | subj) only', subj: sdOf(subjOnly, 'subj'), item: undefined, sigma: subjOnly.sigma, se: subjOnly.se[0] },
      ],
    };
  }, [z, sdSubj, sdItem, sigma]);

  const rowOrder = Array.from({ length: N_SUBJ }, (_, s) => s);
  const colOrder = Array.from({ length: N_ITEM }, (_, i) => i);
  if (order === 'sorted') {
    rowOrder.sort((a, b) => res.rowMean[a] - res.rowMean[b]);
    colOrder.sort((a, b) => res.colMean[a] - res.colMean[b]);
  }
  const lo = Math.min(...res.y);
  const hi = Math.max(...res.y);
  const shade = (v: number) => 0.06 + 0.94 * ((v - lo) / (hi - lo || 1));

  const W = 680;
  const cell = 22;
  const m = { top: 40, left: 70 };
  const gridW = cell * N_ITEM;
  const gridH = cell * N_SUBJ;
  const meanX = m.left + gridW + 14;
  const H = m.top + gridH + 64;
  const legendX = meanX + 90;
  const sd = (v: number | undefined) => (v === undefined ? '–' : `${v.toFixed(0)} ms`);

  return (
    <div>
      <Segmented
        label="Rows and columns"
        options={[
          { value: 'raw', label: 'In order of ID' },
          { value: 'sorted', label: 'Sorted by their means' },
        ]}
        value={order}
        onChange={setOrder}
      />
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Matrix of responses: participants in rows, items in columns">
        <text x={m.left + gridW / 2} y={14} className="label" textAnchor="middle">
          Items (columns)
        </text>
        {colOrder.map((i, k) => (
          <text key={i} x={m.left + cell * (k + 0.5)} y={m.top - 8} className="tick" textAnchor="middle">
            {i + 1}
          </text>
        ))}
        <text x={14} y={m.top + gridH / 2} className="label" textAnchor="middle" transform={`rotate(-90 14 ${m.top + gridH / 2})`}>
          Participants (rows)
        </text>
        {rowOrder.map((s, r) => (
          <g key={s}>
            <text x={m.left - 8} y={m.top + cell * (r + 0.5) + 4} className="tick" textAnchor="end">
              {s + 1}
            </text>
            {colOrder.map((i, k) => (
              <rect
                key={i}
                x={m.left + cell * k}
                y={m.top + cell * r}
                width={cell - 1}
                height={cell - 1}
                fill="var(--accent)"
                fillOpacity={shade(res.y[s * N_ITEM + i])}
              >
                <title>{`Participant ${s + 1}, item ${i + 1}: ${res.y[s * N_ITEM + i].toFixed(0)} ms`}</title>
              </rect>
            ))}
            <text x={meanX} y={m.top + cell * (r + 0.5) + 4} className="tick">
              {res.rowMean[s].toFixed(0)}
            </text>
          </g>
        ))}
        <text x={meanX} y={m.top - 8} className="tick">
          row mean
        </text>
        {colOrder.map((i, k) => (
          <text
            key={i}
            x={m.left + cell * (k + 0.5)}
            y={m.top + gridH + 10}
            className="tick"
            textAnchor="end"
            transform={`rotate(-90 ${m.left + cell * (k + 0.5) + 4} ${m.top + gridH + 10})`}
          >
            {res.colMean[i].toFixed(0)}
          </text>
        ))}
        <text x={m.left + gridW / 2} y={H - 4} className="tick" textAnchor="middle">
          column means (ms)
        </text>
        <defs>
          <linearGradient id="crossed-legend" x1="0" x2="0" y1="1" y2="0">
            <stop offset="0" stopColor="var(--accent)" stopOpacity={0.06} />
            <stop offset="1" stopColor="var(--accent)" stopOpacity={1} />
          </linearGradient>
        </defs>
        <rect x={legendX} y={m.top} width={14} height={gridH / 2} fill="url(#crossed-legend)" stroke="var(--border)" />
        <text x={legendX + 20} y={m.top + 9} className="tick">
          {hi.toFixed(0)} ms (slowest)
        </text>
        <text x={legendX + 20} y={m.top + gridH / 2} className="tick">
          {lo.toFixed(0)} ms (fastest)
        </text>
        <text x={legendX} y={m.top + gridH / 2 + 22} className="tick">
          one response per cell
        </text>
      </svg>
      <div className="demo-controls">
        <Slider label="Participant SD" value={sdSubj} min={0} max={100} step={5} unit="ms" onChange={setSdSubj} />
        <Slider label="Item SD" value={sdItem} min={0} max={100} step={5} unit="ms" onChange={setSdItem} />
        <Slider label="Trial noise SD" value={sigma} min={10} max={150} step={10} unit="ms" onChange={setSigma} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New participants and items
        </button>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Model (fixed part: y ~ 1)</th>
              <th>Participant SD</th>
              <th>Item SD</th>
              <th>Residual SD</th>
              <th>SE of the mean</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>True values</td>
              <td>{sdSubj} ms</td>
              <td>{sdItem} ms</td>
              <td>{sigma} ms</td>
              <td>{Math.sqrt((sdSubj * sdSubj) / N_SUBJ + (sdItem * sdItem) / N_ITEM + (sigma * sigma) / (N_SUBJ * N_ITEM)).toFixed(1)} ms</td>
            </tr>
            {res.rows.map((r) => (
              <tr key={r.label}>
                <td>
                  <code>{r.label}</code>
                </td>
                <td>{sd(r.subj)}</td>
                <td>{r.item === undefined ? 'not in model' : sd(r.item)}</td>
                <td>{sd(r.sigma)}</td>
                <td>{r.se.toFixed(1)} ms</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
