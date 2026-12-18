import { linearScale, niceTicks } from '../ui';

/**
 * Stacked histograms that share one x axis, one row per series, with a reference line (the truth) and a marker for
 * each row's mean. Used by the estimation demos to compare sampling distributions of estimates.
 */
export interface StripRow {
  label: string;
  values: number[];
  color?: string;
  /** Mark this value on the row (e.g. the mean of the estimates). */
  marker?: { value: number; label: string };
}

export default function StripHistogram(props: {
  rows: StripRow[];
  domain: [number, number];
  bins?: number;
  truth?: { value: number; label: string };
  xLabel: string;
  /** Values below this are counted in a separate "at zero" bar at the left edge. */
  zeroBelow?: number;
  width?: number;
  rowHeight?: number;
}) {
  const { rows, domain, bins = 30, truth, xLabel, zeroBelow, width = 640, rowHeight = 86 } = props;
  const W = width;
  const m = { top: 10, right: 16, bottom: 40, left: 120 };
  const H = m.top + m.bottom + rows.length * rowHeight;
  const sx = linearScale(domain, [m.left, W - m.right]);
  const bw = (domain[1] - domain[0]) / bins;
  const counts = rows.map((r) => {
    const c = new Array(bins).fill(0);
    let zero = 0;
    for (const v of r.values) {
      if (!Number.isFinite(v)) continue;
      if (zeroBelow !== undefined && v < zeroBelow) {
        zero++;
        continue;
      }
      const k = Math.min(bins - 1, Math.max(0, Math.floor((v - domain[0]) / bw)));
      c[k]++;
    }
    return { c, zero, n: r.values.length };
  });
  const maxC = Math.max(1, ...counts.flatMap((x) => [...x.c, x.zero]));
  const ticks = niceTicks(domain[0], domain[1], 6);
  const zeroW = Math.max(3, sx(domain[0] + bw) - sx(domain[0]) - 1);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Histograms of ${xLabel}`}>
      {ticks.map((v) => (
        <g key={v}>
          <line x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} className="grid" />
          <text x={sx(v)} y={H - m.bottom + 15} className="tick" textAnchor="middle">
            {v}
          </text>
        </g>
      ))}
      {rows.map((r, i) => {
        const y0 = m.top + (i + 1) * rowHeight - 8;
        const hScale = (rowHeight - 22) / maxC;
        const col = r.color ?? 'var(--accent)';
        const { c, zero, n } = counts[i];
        return (
          <g key={r.label}>
            <line x1={m.left} x2={W - m.right} y1={y0} y2={y0} className="axis" />
            <text x={m.left - 10} y={y0 - (rowHeight - 22) / 2} className="label" textAnchor="end" style={{ fill: 'var(--text)' }}>
              {r.label}
            </text>
            <text x={m.left - 10} y={y0 - (rowHeight - 22) / 2 + 14} className="tick" textAnchor="end">
              {n} estimates
            </text>
            {c.map((k, b) =>
              k > 0 ? (
                <rect key={b} x={sx(domain[0] + b * bw) + 0.5} y={y0 - k * hScale} width={Math.max(1, sx(domain[0] + (b + 1) * bw) - sx(domain[0] + b * bw) - 1)} height={k * hScale} fill={col} opacity={0.55} />
              ) : null,
            )}
            {zeroBelow !== undefined && zero > 0 && (
              <g>
                <rect x={sx(domain[0]) - zeroW / 2} y={y0 - zero * hScale} width={zeroW} height={zero * hScale} fill="var(--text)" opacity={0.75} />
                <text
                  x={sx(domain[0]) + zeroW / 2 + 4}
                  y={Math.max(y0 - zero * hScale - 4, m.top + i * rowHeight + 12)}
                  className="tick"
                  style={{ paintOrder: 'stroke', stroke: 'var(--bg-elev)', strokeWidth: 3, strokeLinejoin: 'round' }}
                >
                  {`${Math.round((100 * zero) / Math.max(1, n))}% at 0`}
                </text>
              </g>
            )}
            {r.marker && Number.isFinite(r.marker.value) && (
              <g>
                <path d={`M${sx(r.marker.value)},${y0 + 1} l-5,8 l10,0 z`} fill="var(--text)" />
                <text x={sx(r.marker.value) + 8} y={y0 + 9} className="tick" style={{ fill: 'var(--text)' }}>
                  {r.marker.label}
                </text>
              </g>
            )}
          </g>
        );
      })}
      {truth && (
        <g>
          <line x1={sx(truth.value)} x2={sx(truth.value)} y1={m.top} y2={H - m.bottom} stroke="var(--text)" strokeWidth={1.5} strokeDasharray="4 3" />
          <text x={sx(truth.value) + 4} y={m.top + 10} className="tick" style={{ fill: 'var(--text)' }}>
            {truth.label}
          </text>
        </g>
      )}
      <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
        {xLabel}
      </text>
    </svg>
  );
}
