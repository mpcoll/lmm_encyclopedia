/**
 * Small SVG plots shared by the demos of the "Checking the model" section: a scatter plot with optional smoother and
 * reference lines (residual plots, QQ plots), and a histogram with optional overlaid lines (scaled residuals,
 * predictive checks).
 */
import type { ReactNode } from 'react';
import { linearScale, niceTicks } from '../ui';

export interface ScatterSeries {
  x: ArrayLike<number>;
  y: ArrayLike<number>;
  color?: string;
  /** 'dot' (filled) or 'ring' (open). */
  shape?: 'dot' | 'ring';
  r?: number;
  opacity?: number;
  label?: string;
}

export interface PlotLine {
  x: number[];
  y: number[];
  color?: string;
  dashed?: boolean;
  width?: number;
  label?: string;
}

/** Coordinates rounded to 0.1 px, so server-rendered and hydrated markup agree despite tiny floating-point differences. */
export const r1 = (v: number) => Math.round(v * 10) / 10;

const pad = (d: [number, number], f = 0.05): [number, number] => {
  const s = d[1] - d[0] || Math.abs(d[0]) || 1;
  return [d[0] - f * s, d[1] + f * s];
};

export function extent(...arrays: ArrayLike<number>[]): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const a of arrays)
    for (let i = 0; i < a.length; i++) {
      const v = a[i];
      if (!Number.isFinite(v)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  return lo <= hi ? [lo, hi] : [0, 1];
}

export function Scatter(props: {
  series: ScatterSeries[];
  lines?: PlotLine[];
  hline?: number;
  /** A reference line y = a + b x (e.g. the identity in a QQ plot). */
  abline?: { a: number; b: number };
  xDomain?: [number, number];
  yDomain?: [number, number];
  xLabel: string;
  yLabel: string;
  title?: string;
  width?: number;
  height?: number;
  ariaLabel?: string;
  /** Fewer ticks and smaller margins for small multiples. */
  compact?: boolean;
  /** Custom x ticks (e.g. condition names). */
  xTicks?: { v: number; label: string }[];
  children?: (sx: (v: number) => number, sy: (v: number) => number) => ReactNode;
}) {
  const { series, lines = [], hline, abline, xLabel, yLabel, title, width = 420, height = 300, compact } = props;
  const W = width;
  const H = height;
  const m = compact ? { top: title ? 18 : 6, right: 6, bottom: 22, left: 34 } : { top: title ? 24 : 10, right: 12, bottom: 42, left: 54 };
  const xd = props.xDomain ?? pad(extent(...series.map((s) => s.x)));
  const yd = props.yDomain ?? pad(extent(...series.map((s) => s.y), ...lines.map((l) => l.y)));
  const sx0 = linearScale(xd, [m.left, W - m.right]);
  const sx = (v: number) => r1(sx0(v));
  const syR = linearScale(yd, [H - m.bottom, m.top]);
  const syRaw = (v: number) => r1(syR(v));
  const sy = (v: number) => Math.max(m.top, Math.min(H - m.bottom, syRaw(v)));
  const xt = props.xTicks ?? niceTicks(xd[0], xd[1], compact ? 3 : 5).map((v) => ({ v, label: String(v) }));
  const yt = niceTicks(yd[0], yd[1], compact ? 3 : 5);
  const path = (l: PlotLine) => l.x.map((x, i) => `${i ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(l.y[i]).toFixed(1)}`).join('');
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={props.ariaLabel ?? `${yLabel} against ${xLabel}`}>
      {title && (
        <text x={m.left} y={compact ? 12 : 15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>
          {title}
        </text>
      )}
      {yt.map((v) => (
        <g key={`y${v}`}>
          <line x1={m.left} x2={W - m.right} y1={syRaw(v)} y2={syRaw(v)} className="grid" />
          <text x={m.left - 5} y={syRaw(v) + 4} className="tick" textAnchor="end">
            {v}
          </text>
        </g>
      ))}
      {xt.map(({ v, label }) => (
        <g key={`x${v}`}>
          <line x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} className="grid" />
          <text x={sx(v)} y={H - m.bottom + 14} className="tick" textAnchor="middle">
            {label}
          </text>
        </g>
      ))}
      <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} className="axis" />
      {hline !== undefined && hline >= yd[0] && hline <= yd[1] && (
        <line x1={m.left} x2={W - m.right} y1={sy(hline)} y2={sy(hline)} stroke="var(--text-muted)" strokeWidth={1} />
      )}
      {abline && (
        <line
          x1={sx(xd[0])}
          x2={sx(xd[1])}
          y1={syRaw(abline.a + abline.b * xd[0])}
          y2={syRaw(abline.a + abline.b * xd[1])}
          stroke="var(--text-muted)"
          strokeWidth={1}
          strokeDasharray="4 3"
          clipPath="none"
        />
      )}
      {series.map((s, k) => {
        const col = s.color ?? 'var(--accent)';
        const r = s.r ?? (compact ? 1.8 : 2.4);
        const out: ReactNode[] = [];
        for (let i = 0; i < s.x.length; i++) {
          const yv = s.y[i];
          if (!Number.isFinite(yv) || !Number.isFinite(s.x[i])) continue;
          out.push(
            s.shape === 'ring' ? (
              <circle key={i} cx={sx(s.x[i])} cy={sy(yv)} r={r} fill="none" stroke={col} strokeWidth={1} opacity={s.opacity ?? 0.7} />
            ) : (
              <circle key={i} cx={sx(s.x[i])} cy={sy(yv)} r={r} fill={col} opacity={s.opacity ?? 0.45} />
            ),
          );
        }
        return <g key={k}>{out}</g>;
      })}
      {lines.map((l, i) => (
        <path key={i} d={path(l)} fill="none" stroke={l.color ?? 'var(--text)'} strokeWidth={l.width ?? 1.8} strokeDasharray={l.dashed ? '5 4' : undefined} />
      ))}
      {props.children?.(sx, sy)}
      {!compact && (
        <>
          <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
            {xLabel}
          </text>
          <text transform={`translate(13 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
            {yLabel}
          </text>
        </>
      )}
    </svg>
  );
}

/** Histogram of values with optional extra bar sets (drawn as outlines) and vertical markers. */
export function Histogram(props: {
  values: ArrayLike<number>;
  domain: [number, number];
  bins?: number;
  color?: string;
  /** Normalize to densities so different-sized samples can be overlaid. */
  density?: boolean;
  /** Lines drawn on the density/count scale (e.g. a reference density, or simulated densities). */
  lines?: PlotLine[];
  vlines?: { x: number; label?: string; color?: string; dashed?: boolean }[];
  /** A horizontal reference level (e.g. the uniform density 1, or the expected count). */
  hline?: number;
  xLabel: string;
  yLabel?: string;
  title?: string;
  width?: number;
  height?: number;
  yMax?: number;
}) {
  const { values, domain, bins = 20, color = 'var(--accent)', density, lines = [], vlines = [], hline, xLabel, title, width = 420, height = 260 } = props;
  const W = width;
  const H = height;
  const m = { top: title ? 24 : 12, right: 12, bottom: 42, left: 50 };
  const bw = (domain[1] - domain[0]) / bins;
  const counts = new Array(bins).fill(0);
  let n = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) continue;
    n++;
    const k = Math.min(bins - 1, Math.max(0, Math.floor((v - domain[0]) / bw)));
    counts[k]++;
  }
  const h = counts.map((c) => (density ? c / Math.max(1, n) / bw : c));
  const yMax = props.yMax ?? Math.max(1e-9, ...h, ...lines.flatMap((l) => l.y), hline ?? 0) * 1.1;
  const sx0 = linearScale(domain, [m.left, W - m.right]);
  const sy0 = linearScale([0, yMax], [H - m.bottom, m.top]);
  const sx = (v: number) => r1(sx0(v));
  const sy = (v: number) => r1(sy0(v));
  const xt = niceTicks(domain[0], domain[1], 5);
  const yt = niceTicks(0, yMax, 4);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Histogram of ${xLabel}`}>
      {title && (
        <text x={m.left} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>
          {title}
        </text>
      )}
      {yt.map((v) => (
        <g key={`y${v}`}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 5} y={sy(v) + 4} className="tick" textAnchor="end">
            {v}
          </text>
        </g>
      ))}
      {xt.map((v) => (
        <text key={`x${v}`} x={sx(v)} y={H - m.bottom + 14} className="tick" textAnchor="middle">
          {v}
        </text>
      ))}
      {h.map((v, k) =>
        v > 0 ? (
          <rect key={k} x={sx(domain[0] + k * bw) + 0.5} y={sy(v)} width={Math.max(1, sx(domain[0] + (k + 1) * bw) - sx(domain[0] + k * bw) - 1)} height={sy(0) - sy(v)} fill={color} opacity={0.5} />
        ) : null,
      )}
      <line x1={m.left} x2={W - m.right} y1={sy(0)} y2={sy(0)} className="axis" />
      {hline !== undefined && <line x1={m.left} x2={W - m.right} y1={sy(hline)} y2={sy(hline)} stroke="var(--text)" strokeWidth={1.2} strokeDasharray="5 4" />}
      {lines.map((l, i) => (
        <path
          key={i}
          d={l.x.map((x, j) => `${j ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(Math.min(l.y[j], yMax)).toFixed(1)}`).join('')}
          fill="none"
          stroke={l.color ?? 'var(--text)'}
          strokeWidth={l.width ?? 1.5}
          strokeDasharray={l.dashed ? '5 4' : undefined}
          opacity={l.width !== undefined && l.width < 1 ? 0.6 : 1}
        />
      ))}
      {vlines.map((v, i) => (
        <g key={i}>
          <line x1={sx(v.x)} x2={sx(v.x)} y1={m.top} y2={H - m.bottom} stroke={v.color ?? 'var(--text)'} strokeWidth={1.8} strokeDasharray={v.dashed ? '4 3' : undefined} />
          {v.label && (
            <text x={sx(v.x) + (sx(v.x) > W - 120 ? -4 : 4)} y={m.top + 10 + 13 * i} className="tick" textAnchor={sx(v.x) > W - 120 ? 'end' : 'start'} style={{ fill: 'var(--text)' }}>
              {v.label}
            </text>
          )}
        </g>
      ))}
      <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
        {xLabel}
      </text>
      <text transform={`translate(13 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
        {props.yLabel ?? (density ? 'Density' : 'Count')}
      </text>
    </svg>
  );
}

/** Points of a normal QQ line through the quartiles (R's qqline). */
export function qqLine(sample: number[]): { a: number; b: number } {
  // sample must be sorted
  const q = (v: number[], p: number) => {
    const h = (v.length - 1) * p;
    const lo = Math.floor(h);
    return v[lo] + (h - lo) * (v[Math.ceil(h)] - v[lo]);
  };
  const x1 = -0.6744897501960817;
  const x2 = 0.6744897501960817;
  const y1 = q(sample, 0.25);
  const y2 = q(sample, 0.75);
  const b = (y2 - y1) / (x2 - x1);
  return { a: y1 - b * x1, b };
}
